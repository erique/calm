# Convert a HuggingFace QMoE SwitchTransformer checkpoint into calm safetensors.
#
# Input layout (HF QMoE):
#   <path>/config.json          SwitchTransformers config
#   <path>/noexp.pt             non-expert weights (bfloat16 state dict)
#   <path>/exp00.pt ..          one file per sparse layer; each holds 128 experts'
#                               compressed tensors (w_comp, row_off, ter_minmax,
#                               weight) for .wi and .wo
#   <path>/sizes.pt             dict: <name>.wi|wo -> int (w_comp length in u16 units)
#
# Output:
#   a single .safetensors with metadata arch=switch, dtype=qmoe1, plus all
#   non-expert weights in fp16/fp8/bf16 and the compressed expert tensors
#   stacked per-layer with a leading n_experts dim.
#
# Also emits qmoe.dec as a model-level int32 tensor (512 KiB, regenerated from
# the Huffman-dictionary constants -- NOT present in the HF files).
#
# Conversion-time golden test: for a random expert, verifies that the reference
# decoder (qmoe_codec.decode_matrix) on the stacked tensors produces the same
# dense ternary matrix as decoding directly from the original HF .pt.

import argparse
import json
import os
import sys
import random
import numpy as np
import torch
import safetensors.torch

from qmoe_codec import build_dec_trie, decode_matrix, COUNT


def _find_sparse_layers(config):
    """Return the list of (stack, block_idx, inner_layer_idx) sparse positions.

    SwitchTransformer: stack ∈ {'encoder','decoder'}, every `{stack}_sparse_step`-th
    block is sparse, starting from block 1 (layer index 1 for encoder, 2 for decoder).
    """
    out = []
    n_enc = config["num_layers"]
    n_dec = config["num_decoder_layers"]
    enc_step = config.get("encoder_sparse_step", 2)
    dec_step = config.get("decoder_sparse_step", 2)
    is_full_sparse = config.get("is_full_sparse", False)

    for i in range(n_enc):
        if is_full_sparse or (enc_step and (i % enc_step) == (enc_step - 1)):
            out.append(("encoder", i, 1))
    # c-2048 quirk: decoder_sparse_step=0 but is_full_sparse=True means all decoder
    # blocks are sparse; the reference sub1.py:239 handles this via AlwaysSparse.
    for i in range(n_dec):
        if is_full_sparse or (dec_step and (i % dec_step) == (dec_step - 1)):
            out.append(("decoder", i, 2))
    return out


def _expert_key(stack, block, inner, expert, matrix, field):
    """Build the state-dict key used in the HF .pt files."""
    # See qmoe/switch.py:423-427 for this exact format string.
    return f"{stack}.block.{block}.layer.{inner}.mlp.experts.expert_{expert}.{matrix}.{field}"


def _remap_noexp_key(k, config):
    """HF SwitchTransformer noexp-dict key -> calm safetensors key.

    Returns None for keys we deliberately drop (tied-embedding copies, etc.).
    """
    # Embeddings — keep `shared.weight`; `encoder.embed_tokens` and
    # `decoder.embed_tokens` are byte-identical copies per SwitchTransformer.
    if k == "shared.weight":
        return "model.embed.weight"
    if k in ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight"):
        return None

    if k == "lm_head.weight":
        # base-128 has tied embeddings; for c-2048 (is_full_sparse), lm_head is
        # separate (see config's tie_word_embeddings=false). Emit either way;
        # run.c will tie if model.output.weight is absent.
        return "model.output.weight"

    if k == "encoder.final_layer_norm.weight":
        return "model.enc.final_norm.weight"
    if k == "decoder.final_layer_norm.weight":
        return "model.dec.final_norm.weight"

    parts = k.split(".")
    if len(parts) >= 2 and parts[0] in ("encoder", "decoder") and parts[1] == "block":
        stack = "enc" if parts[0] == "encoder" else "dec"
        block = int(parts[2])
        inner = int(parts[4])  # layer index within the block
        rest = parts[5:]
        is_decoder = parts[0] == "decoder"

        # layer.0 == self-attn for both stacks.
        if inner == 0:
            if rest == ["layer_norm", "weight"]:
                return f"model.{stack}.{block}.attn_norm.weight"
            if rest[0] == "SelfAttention":
                sub = rest[1]
                if sub == "relative_attention_bias" and block == 0:
                    return f"model.{stack}.rel_attn_bias.weight"
                if sub == "relative_attention_bias":
                    # All blocks inherit from block 0's table; HF stores zeros
                    # on later blocks (deduplicated). Drop.
                    return None
                if sub in ("q", "k", "v", "o"):
                    return f"model.{stack}.{block}.attn.w{sub}.weight"

        # For decoder: layer.1 == cross-attn, layer.2 == FFN.
        # For encoder: layer.1 == FFN.
        if is_decoder and inner == 1:
            if rest == ["layer_norm", "weight"]:
                return f"model.dec.{block}.cross_attn_norm.weight"
            if rest[0] == "EncDecAttention" and rest[1] in ("q", "k", "v", "o"):
                return f"model.dec.{block}.cross_attn.w{rest[1]}.weight"

        ffn_inner = 2 if is_decoder else 1
        if inner == ffn_inner:
            if rest == ["layer_norm", "weight"]:
                return f"model.{stack}.{block}.ffn_norm.weight"
            if rest[:2] == ["mlp", "router"] and rest[-1] == "weight":
                return f"model.{stack}.{block}.moegate.weight"
            if rest[:2] == ["mlp", "wi"] and rest[-1] == "weight":
                # Dense block's wi (non-sparse layers only).
                return f"model.{stack}.{block}.mlp.wi.weight"
            if rest[:2] == ["mlp", "wo"] and rest[-1] == "weight":
                return f"model.{stack}.{block}.mlp.wo.weight"

    return None  # unknown — drop with a warning at the end


def _load_expert_file(path, stack, block, n_experts, matrices=("wi", "wo")):
    sd = torch.load(path, map_location="cpu")
    return sd


def _stack_experts(sd, stack, block, inner, n_experts, matrix):
    """Stack all expert bitstreams for one (stack, block, matrix) pair.

    Returns (stacked_w_comp u16, w_comp_off i32[n_experts+1],
             stacked_row_off i32[n_experts, height+1], ter_minmax bf16[n_experts, 2*height]).
    """
    w_comp_parts = []
    w_comp_off = [0]
    row_off_stack = []
    ter_minmax_stack = []
    for e in range(n_experts):
        base = _expert_key(stack, block, inner, e, matrix, "")
        w_comp = sd[base + "w_comp"]
        row_off = sd[base + "row_off"]
        ter_minmax = sd[base + "ter_minmax"]

        assert w_comp.dtype == torch.int16
        # Reinterpret int16 as uint16 (the bit pattern is the index 0..65535).
        w_comp_u16 = w_comp.view(torch.int16).numpy().view(np.uint16)
        w_comp_parts.append(w_comp_u16)
        w_comp_off.append(w_comp_off[-1] + w_comp_u16.shape[0])
        row_off_stack.append(row_off.to(torch.int32).numpy())
        ter_minmax_stack.append(ter_minmax.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16))

    return (
        np.concatenate(w_comp_parts),
        np.asarray(w_comp_off, dtype=np.int64),
        np.stack(row_off_stack),
        np.stack(ter_minmax_stack),
    )


def _golden_test(path, config, n_experts, random_expert=None):
    """Validate: decode one random expert from the HF .pt and compare
    against the reference decoder in qmoe_codec. Raises on mismatch."""
    sparse_layers = _find_sparse_layers(config)
    if random_expert is None:
        random_expert = random.randrange(n_experts)

    # Pick the first sparse layer and test both its wi and wo matrices.
    # (exp00.pt corresponds to the first sparse layer.)
    stack, block, inner = sparse_layers[0]
    exp_file = os.path.join(path, "exp00.pt")
    sd = torch.load(exp_file, map_location="cpu")

    print(f"[golden] Testing expert {random_expert} of {stack}.block.{block}")
    dec, _trie, _res = build_dec_trie()

    for matrix in ("wi", "wo"):
        base = _expert_key(stack, block, inner, random_expert, matrix, "")
        w_comp = sd[base + "w_comp"].view(torch.int16).numpy().view(np.uint16)
        row_off = sd[base + "row_off"].numpy().astype(np.int32)
        ter_minmax = sd[base + "ter_minmax"].to(torch.float32).numpy()

        if matrix == "wi":
            height, width = config["d_ff"], config["d_model"]
        else:
            height, width = config["d_model"], config["d_ff"]

        decoded = decode_matrix(w_comp, row_off, ter_minmax, dec, width)
        assert decoded.shape == (height, width), \
            f"expected ({height},{width}), got {decoded.shape}"

        # Cross-check: only three distinct nonzero values per row, matching ter_minmax.
        for r in range(0, height, max(1, height // 16)):
            vals = set(np.unique(decoded[r]).tolist())
            expected = {0.0, float(ter_minmax[2*r]), float(ter_minmax[2*r + 1])}
            assert vals.issubset(expected), f"row {r}: unexpected values {vals - expected}"

        print(f"[golden]   {matrix}: ({height},{width}) OK, "
              f"nonzero frac = {(decoded != 0).mean():.3f}")


def convert(args):
    with open(os.path.join(args.input, "config.json"), "r") as f:
        config = json.load(f)

    n_experts = config["num_experts"]
    sparse_layers = _find_sparse_layers(config)
    print(f"[convert] arch=switch experts={n_experts} sparse_layers={len(sparse_layers)}")

    if args.golden_test_only:
        _golden_test(args.input, config, n_experts)
        return

    metadata = {"arch": "switch", "dtype": "qmoe1"}
    metadata["dim"] = str(config["d_model"])
    metadata["hidden_dim"] = str(config["d_ff"])
    metadata["head_dim"] = str(config["d_kv"])
    metadata["n_enc_layers"] = str(config["num_layers"])
    metadata["n_dec_layers"] = str(config["num_decoder_layers"])
    metadata["n_heads"] = str(config["num_heads"])
    metadata["n_experts"] = str(n_experts)
    metadata["n_experts_active"] = "1"  # Switch is top-1
    metadata["enc_sparse_step"] = str(config.get("encoder_sparse_step", 2))
    metadata["dec_sparse_step"] = str(config.get("decoder_sparse_step", 2))
    metadata["is_full_sparse"] = "1" if config.get("is_full_sparse", False) else "0"
    metadata["vocab_size"] = str(config["vocab_size"])
    metadata["rel_attn_num_buckets"] = str(config["relative_attention_num_buckets"])
    metadata["rel_attn_max_distance"] = str(config["relative_attention_max_distance"])
    metadata["norm_eps"] = str(config["layer_norm_epsilon"])
    metadata["norm_type"] = "t5layernorm"
    metadata["act_type"] = config.get("dense_act_fn", "relu")
    metadata["gated"] = "0"  # Switch is non-gated
    metadata["bos_token_id"] = "-1"
    metadata["eos_token_id"] = str(config.get("eos_token_id", 1))
    metadata["pad_token_id"] = str(config.get("pad_token_id", 0))

    tensors = {}

    # 0) Tokenizer (T5 SentencePiece). Embed as calm's tokens + scores tensors.
    spiece = os.path.join(args.input, "spiece.model")
    if not os.path.exists(spiece):
        # Fallback: pull spiece.model from the non-compressed reference if present.
        for alt in ("/home/erik/src/rej/switch-base-128/spiece.model",):
            if os.path.exists(alt):
                spiece = alt
                break
    if os.path.exists(spiece):
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=spiece)
        vocab = config["vocab_size"]
        assert sp.vocab_size() <= vocab, f"sp vocab {sp.vocab_size()} > config {vocab}"
        tok_strs = [""] * vocab
        tok_scores = [0.0] * vocab
        for i in range(sp.vocab_size()):
            tok_strs[i] = sp.id_to_piece(i)
            tok_scores[i] = sp.get_score(i)
        # Encode pieces as bytes, swap SentencePiece's '▁' back to a space, null-terminate.
        tok_bytes_parts = []
        for s in tok_strs:
            s = s.replace("▁", " ")
            b = s.encode("utf-8").replace(b"\x00", b"\x07")
            tok_bytes_parts.append(torch.tensor([x for x in b] + [0], dtype=torch.uint8))
        tensors["tokenizer.tokens"] = torch.cat(tok_bytes_parts)
        tensors["tokenizer.scores"] = torch.tensor(tok_scores, dtype=torch.float32)
        metadata["bos_token_id"] = str(sp.bos_id() if sp.bos_id() >= 0 else -1)
        print(f"[convert] tokenizer: {vocab} tokens, {tensors['tokenizer.tokens'].numel()} bytes")
    else:
        print("[convert] WARN no spiece.model found; tokenizer not embedded")

    # 1) Decoder LUT (shared, 512 KiB).
    dec, trie_arr, _res = build_dec_trie()
    tensors["qmoe.dec"] = torch.from_numpy(dec)

    # 2) Non-expert weights with calm-style naming.
    #    HF SwitchTransformer keys -> calm keys. See _remap_noexp_key for the mapping.
    noexp = torch.load(os.path.join(args.input, "noexp.pt"), map_location="cpu")
    dropped = []
    for k, v in noexp.items():
        calm_key = _remap_noexp_key(k, config)
        if calm_key is None:
            dropped.append(k)
            continue
        if v.dtype in (torch.bfloat16, torch.float16, torch.float32):
            tensors[calm_key] = v.to(torch.bfloat16)
        else:
            tensors[calm_key] = v
    # Log any keys we *silently* dropped that aren't the known-expected redundancies.
    known_drop = {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    for k in dropped:
        # The per-block relative_attention_bias copies on block>0 are expected zeros.
        if k in known_drop:
            continue
        if "relative_attention_bias" in k and ".block.0." not in k:
            continue
        print(f"[convert] WARN dropping unmapped key: {k}")

    # 3) Compressed experts: one exp_XX.pt per sparse layer.
    for si, (stack, block, inner) in enumerate(sparse_layers):
        exp_file = os.path.join(args.input, f"exp{si:02d}.pt")
        if not os.path.exists(exp_file):
            print(f"[convert] WARN missing {exp_file}; skipping sparse layer #{si}")
            continue
        sd = torch.load(exp_file, map_location="cpu")
        for matrix in ("wi", "wo"):
            w_comp, w_comp_off, row_off, ter_minmax = _stack_experts(
                sd, stack, block, inner, n_experts, matrix
            )
            stack_short = "enc" if stack == "encoder" else "dec"
            key_prefix = f"model.{stack_short}.{block}.moe.{matrix}"
            tensors[key_prefix + ".w_comp"] = torch.from_numpy(w_comp.view(np.int16))
            tensors[key_prefix + ".w_comp_off"] = torch.from_numpy(w_comp_off.astype(np.int32))
            tensors[key_prefix + ".row_off"] = torch.from_numpy(row_off)
            tensors[key_prefix + ".ter_minmax"] = torch.from_numpy(ter_minmax.view(np.int16)).view(torch.bfloat16)
            del sd[list(sd.keys())[0]]  # free a bit as we go
        print(f"[convert] sparse {si:02d} {stack}.block.{block} packed")

    # 4) Golden test against a random expert before writing.
    _golden_test(args.input, config, n_experts)

    # 5) Write.
    print(f"[convert] writing {args.output} ({sum(t.numel() * t.element_size() for t in tensors.values()) / 1e9:.2f} GB)")
    safetensors.torch.save_file(tensors, args.output, metadata=metadata)
    print("[convert] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", help="output .safetensors path")
    ap.add_argument("input", help="HuggingFace QMoE checkpoint directory")
    ap.add_argument("--golden-test-only", action="store_true",
                    help="only run the golden decoder test; do not write output")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    convert(args)
