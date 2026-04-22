# Dump one compressed expert from a HF QMoE checkpoint into a flat binary
# consumed by src/qmoe_bench.cu. See the comment block in qmoe_bench.cu for
# the exact binary layout.

import argparse
import os
import struct
import numpy as np
import torch

from qmoe_codec import (
    build_dec_trie, decode_matrix, matvec,
    decode_matrix_to_trits, encode_row_chunked,
)


MAGIC = 0x514D4F45   # 'QMOE'  (baseline bitstream)
MAGIC_CHUNKED = 0x514D4F43  # 'QMOC'  (chunked variant)


def dump(args):
    sd = torch.load(args.expert_pt, map_location="cpu")

    # Key naming: "{stack}.block.{b}.layer.{l}.mlp.experts.expert_{e}.{wi|wo}.{field}".
    # Expect caller to point at one expert via prefix:
    #   --prefix encoder.block.1.layer.1.mlp.experts.expert_0.wi
    prefix = args.prefix
    w_comp = sd[prefix + ".w_comp"].view(torch.int16).numpy().view(np.uint16)
    row_off = sd[prefix + ".row_off"].numpy().astype(np.int32)
    ter_minmax = sd[prefix + ".ter_minmax"].to(torch.bfloat16)
    ter_raw = ter_minmax.view(torch.int16).numpy().view(np.uint16)
    ter_f32 = ter_minmax.to(torch.float32).numpy()

    height = row_off.shape[0] - 1
    if args.width is None:
        raise SystemExit("--width required (d_model or d_ff depending on matrix)")
    width = args.width

    dec, _trie, _res = build_dec_trie()

    # Sanity: decode and spot-check shape.
    decoded = decode_matrix(w_comp, row_off, ter_f32, dec, width)
    assert decoded.shape == (height, width), f"bad decode shape {decoded.shape}"
    print(f"[dump] decoded {decoded.shape} ok, nonzero_frac={(decoded != 0).mean():.3f}")

    # Build x with the same deterministic recipe the CUDA bench uses (so the
    # reference y is a valid golden for it). See qmoe_bench.cu:main.
    x = np.empty(width, dtype=np.float32)
    for i in range(width):
        x[i] = ((i * 2654435761) & 0xFFFFFFFF) % 65537 / 32768.0 - 1.0

    y_ref = matvec(x, w_comp, row_off, ter_f32, dec, width)
    print(f"[dump] y_ref: min={y_ref.min():.4f} max={y_ref.max():.4f} "
          f"mean={y_ref.mean():.4f} |y|_inf={np.abs(y_ref).max():.4f}")

    if args.chunk_trits:
        # Re-encode into the chunked variant (qmoe1c). Requires decoding the
        # matrix into trits first, then per-row chunked encode.
        C = args.chunk_trits
        if C % 2 != 0:
            raise SystemExit("--chunk-trits must be even")
        n_chunks = (width + C - 1) // C
        _, trie_arr, _ = build_dec_trie()
        trits = decode_matrix_to_trits(w_comp, row_off, dec, width)

        # Stacked layout: flattened w_comp + per-row (n_chunks+1) offsets.
        all_codes = []
        chunk_off = np.zeros((height, n_chunks + 1), dtype=np.int32)
        for r in range(height):
            codes, choff = encode_row_chunked(trits[r], trie_arr, C)
            # Offsets in the stacked stream start at len(all_codes).
            chunk_off[r] = choff + len(all_codes)
            all_codes.extend(codes.tolist())
        codes_flat = np.asarray(all_codes, dtype=np.uint16)
        print(f"[dump] chunked C={C} n_chunks/row={n_chunks}  "
              f"codes {w_comp.size} -> {codes_flat.size} "
              f"({100 * (codes_flat.size / w_comp.size - 1):+.2f}%)")

        with open(args.out, "wb") as f:
            # Chunked binary: magic=QMOC, chunk_trits, n_chunks, then per-row
            # chunk_off[n_chunks+1], codes, ter_minmax, dec, y_ref.
            f.write(struct.pack("<IIIIIIII",
                                MAGIC_CHUNKED, height, width,
                                int(codes_flat.size), 1, 1, C, n_chunks))
            f.write(codes_flat.tobytes())
            f.write(chunk_off.tobytes())
            f.write(ter_raw.tobytes())
            f.write(dec.astype(np.int32).tobytes())
            f.write(y_ref.astype(np.float32).tobytes())
    else:
        with open(args.out, "wb") as f:
            # Baseline binary v2: magic=QMOE, height, width, w_comp_len,
            # dec_copy, has_yref, w_comp, row_off, ter_minmax, dec, y_ref.
            f.write(struct.pack("<IIIIII", MAGIC, height, width, int(w_comp.size), 1, 1))
            f.write(w_comp.tobytes())
            f.write(row_off.tobytes())
            f.write(ter_raw.tobytes())
            f.write(dec.astype(np.int32).tobytes())
            f.write(y_ref.astype(np.float32).tobytes())

    total = os.path.getsize(args.out)
    print(f"[dump] wrote {args.out} ({total/1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("expert_pt", help="path to expXX.pt")
    ap.add_argument("--prefix", required=True,
                    help="key prefix, e.g. encoder.block.1.layer.1.mlp.experts.expert_0.wi")
    ap.add_argument("--width", type=int, required=True,
                    help="row width: d_model for wo, d_ff for wi")
    ap.add_argument("--out", default="expert.bin")
    ap.add_argument("--chunk-trits", type=int, default=0,
                    help="if set, emit the chunked variant (qmoe1c) with chunks of this many trits")
    args = ap.parse_args()
    dump(args)
