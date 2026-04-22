# End-to-end CPU runner for a QMoE-compressed SwitchTransformer checkpoint.
#
# Uses HuggingFace transformers for the Switch architecture (encoder/decoder,
# T5 attention, norms, router) and monkey-patches in a CPU Sub1Linear that
# calls our codec's numpy matvec in place of qmoe's CUDA sub1matvec.
#
# Goal: produce logits for the first decoder step and compare against the
# uncompressed reference (loaded from google/switch-base-128). If our codec
# is correct, the logits should be close-but-not-identical (ternary quant
# error only).
#
# This is slow (pure-python per-token matvec) but validates end-to-end.

import argparse
import copy
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qmoe_codec import build_dec_trie, matvec


# Global LUT: regenerated once from sub1.py constants.
_DEC = None
def _dec():
    global _DEC
    if _DEC is None:
        _DEC, _, _ = build_dec_trie()
    return _DEC


class Sub1Linear(nn.Module):
    """CPU drop-in for qmoe.sub1.Sub1Linear — uses our numpy codec."""

    def __init__(self, height, comp_size):
        super().__init__()
        self.register_buffer('w_comp', torch.zeros(comp_size, dtype=torch.int16))
        self.register_buffer('row_off', torch.zeros(height + 1, dtype=torch.int32))
        self.register_buffer('ter_minmax', torch.zeros(2 * height, dtype=torch.bfloat16))
        # HF Switch requires a `.weight` attribute to exist; keep it as an empty
        # sentinel — the real weights live in w_comp.
        self.register_buffer('weight', torch.zeros(0, dtype=torch.bfloat16))

    def forward(self, x):
        # x: (n_tokens, d_in). Return: (n_tokens, d_out = height).
        w_comp_u16 = self.w_comp.view(torch.int16).numpy().view(np.uint16)
        row_off_np = self.row_off.numpy().astype(np.int32)
        ter_np = self.ter_minmax.to(torch.float32).numpy()
        dec = _dec()
        width = int(x.shape[-1])
        height = row_off_np.shape[0] - 1

        flat = x.reshape(-1, width).to(torch.float32)
        out = np.zeros((flat.shape[0], height), dtype=np.float32)
        for i in range(flat.shape[0]):
            out[i] = matvec(flat[i].numpy(), w_comp_u16, row_off_np, ter_np, dec, width)
        out_t = torch.from_numpy(out).to(x.dtype)
        return out_t.reshape(*x.shape[:-1], height)


def _replace_expert_linears(model, config, n_experts):
    """Walk the model and swap every expert Linear for a Sub1Linear."""
    swapped = 0

    def walk(module, name=""):
        nonlocal swapped
        for attr in ("wi", "wo"):
            tmp = getattr(module, attr, None)
            if isinstance(tmp, nn.Linear) and "expert" in name:
                # Input/output dims tell us which shape this is.
                inf, ouf = tmp.in_features, tmp.out_features
                # We size comp_size=0 and overwrite w_comp below.
                new = Sub1Linear(height=ouf, comp_size=0)
                setattr(module, attr, new)
                swapped += 1
        for nm, ch in module.named_children():
            walk(ch, name + "." + nm if name else nm)

    walk(model)
    return swapped


def load_compressed_model(path):
    config = transformers.SwitchTransformersConfig.from_pretrained(path)

    # Build empty model with LinearShell to avoid allocating huge non-expert linears
    # we'll overwrite anyway.
    class LinearShell(nn.Module):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            super().__init__()
            self._in, self._out, self._bias = in_features, out_features, bias
            self.weight = None

    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    linear_orig = nn.Linear
    setattr(nn, "Linear", LinearShell)
    with transformers.modeling_utils.no_init_weights():
        model = transformers.SwitchTransformersForConditionalGeneration(config)
    setattr(nn, "Linear", linear_orig)

    # Rebuild real Linear layers for non-expert attrs, Sub1Linear for experts.
    sizes = torch.load(os.path.join(path, "sizes.pt"))

    def init_model(module, name=""):
        for attr in dir(module):
            tmp = getattr(module, attr)
            if isinstance(tmp, LinearShell):
                if "expert" not in name:
                    setattr(module, attr, nn.Linear(tmp._in, tmp._out, tmp._bias))
                else:
                    inf = config.d_model if attr == "wi" else config.d_ff
                    ouf = config.d_ff if attr == "wi" else config.d_model
                    comp_key = name + "." + attr
                    comp_size = sizes[comp_key]
                    setattr(module, attr, Sub1Linear(ouf, comp_size))
        for nm, ch in module.named_children():
            init_model(ch, name + "." + nm if name else nm)

    with transformers.modeling_utils.no_init_weights():
        init_model(model)

    # Load non-expert weights from noexp.pt.
    sd = model.state_dict()
    noexp = torch.load(os.path.join(path, "noexp.pt"), map_location="cpu")
    for k, v in noexp.items():
        if k in sd:
            sd[k][:] = v.to(sd[k].dtype)

    # Load expert tensors from exp*.pt.
    for fn in sorted(os.listdir(path)):
        if fn.startswith("exp") and fn.endswith(".pt"):
            exp = torch.load(os.path.join(path, fn), map_location="cpu")
            for k, v in exp.items():
                if k in sd:
                    sd[k][:] = v

    torch.set_default_dtype(default_dtype)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qmoe_path", help="switch-base-128_qmoe directory")
    ap.add_argument("--ref-path", default=None,
                    help="uncompressed reference (optional) for logit diff")
    ap.add_argument("--prompt", default="translate English to German: Hello")
    ap.add_argument("--tokenizer", default=None,
                    help="path to dir with spiece.model (defaults to qmoe_path)")
    args = ap.parse_args()

    tok_dir = args.tokenizer or args.qmoe_path
    # Fall back to reference dir for tokenizer if qmoe dir lacks it.
    if not os.path.exists(os.path.join(tok_dir, "spiece.model")) and args.ref_path:
        tok_dir = args.ref_path
    tok = transformers.T5Tokenizer.from_pretrained(tok_dir)

    print(f"[qmoe] loading {args.qmoe_path}…")
    model = load_compressed_model(args.qmoe_path)
    print("[qmoe] loaded; running first decoder step…")

    inputs = tok(args.prompt, return_tensors="pt")
    with torch.no_grad():
        enc = model.get_encoder()(inputs.input_ids)
        dec_ids = torch.tensor([[0]])
        out = model(encoder_outputs=enc, decoder_input_ids=dec_ids)
        logits = out.logits[0, 0].float()

    top5 = torch.topk(logits, 5)
    print("[qmoe] top-5 next-token logits:")
    for lg, idx in zip(top5.values.tolist(), top5.indices.tolist()):
        print(f"  {idx:5d} {tok.decode([idx])!r:20s} logit={lg:.3f}")

    if args.ref_path:
        print(f"\n[ref]  loading {args.ref_path}…")
        ref = transformers.SwitchTransformersForConditionalGeneration.from_pretrained(
            args.ref_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        ref.eval()
        with torch.no_grad():
            re = ref.get_encoder()(inputs.input_ids)
            rr = ref(encoder_outputs=re, decoder_input_ids=dec_ids)
            rlogits = rr.logits[0, 0].float()
        rt = torch.topk(rlogits, 5)
        print("[ref]  top-5 next-token logits:")
        for lg, idx in zip(rt.values.tolist(), rt.indices.tolist()):
            print(f"  {idx:5d} {tok.decode([idx])!r:20s} logit={lg:.3f}")
        diff = (logits - rlogits).abs()
        print(f"\n[diff] max_abs={diff.max().item():.3f} "
              f"top-1 match: {top5.indices[0].item() == rt.indices[0].item()}")


if __name__ == "__main__":
    main()
