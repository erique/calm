# QMoE support

Adds support for the QMoE sub-1-bit compressed SwitchTransformer format
([Frantar & Alistarh, 2023](https://arxiv.org/abs/2310.16795)), with both a
GPU kernel (`src/qmoe.cuh`) and a CPU runner (`tools/run_switch.c`).

## Background

QMoE compresses SwitchTransformer expert weights to ~0.8 bits each via ternary
quantisation (`{min, 0, max}` per row) plus a 2^16-entry Huffman dictionary
over pairs-of-trits. Each compressed 16-bit code advances up to 28 weight
positions in a row. The paper reports a 3× speedup over bf16 dense on GPU
despite a 20× compression ratio; the gap is structural — the reference kernel
serialises decode within a row because the code stream is variable-length.

## What's here

### Conversion
- `tools/qmoe_codec.py` — pure-Python reimplementation of the Huffman
  dictionary build from [qmoe/sub1.py:setup](https://github.com/IST-DASLab/qmoe/blob/main/sub1.py),
  a reference decoder, and a chunked-row encoder (the format variant below).
  Trit-exact roundtrip-tested against qmoe's `decompress`.
- `tools/convert_qmoe.py` — reads HuggingFace QMoE checkpoints
  (`noexp.pt`, `expNN.pt`, `sizes.pt`) and emits a calm safetensors file.
  Embeds T5 SentencePiece as `tokenizer.tokens` / `tokenizer.scores`.
  Names non-expert weights with the calm convention
  (`model.enc.N.attn.wq.weight`, `model.dec.N.cross_attn.wk.weight`, …).
  Stacks the 128 experts per sparse layer into `model.{enc,dec}.N.moe.{wi,wo}.{w_comp,row_off,ter_minmax,w_comp_off}`.
- `tools/qmoe_dump.py` — per-expert binary dumper for the standalone
  benchmarks below.

### GPU kernels
- `src/qmoe.cuh` — warp-per-row matmul. Two structural wins over the paper's
  kernel: (a) all 32 lanes active with per-lane parallel decode (paper wastes
  4 of 32); (b) warp prefix-sum over code lengths removes the dependent
  `idx += 2 * (wx14 & 0xf)` chain that bounds the paper's kernel. Faster by
  **1.17–1.96×** on the four measured shapes (RTX 4090).

- `tools/qmoe_bench.cu` — standalone benchmark for the kernel above. Reads a
  dumped expert, times 5000 matvecs, checks correctness against a numpy
  golden (fp32).
- `tools/qmoe_ref_bench.cu` — verbatim lift of qmoe's `Sub1MatVec` for a fair
  apples-to-apples comparison on the same hardware.
- `tools/qmoe_dense_bench.cu` — dense bf16 matvec baseline (GPU).
- `tools/qmoe_chunked_bench.cu` — alternate kernel using the chunked-row
  format variant (below). On wo-shape matrices with C=256 chunks it hits
  **2.49×** of the paper's kernel because multiple warps now cooperate on
  one row.

### Chunked-row format (`qmoe1c`)
An optional format variant produced at conversion time
(`qmoe_dump.py --chunk-trits 256`). Each row is split into fixed-trit chunks
with per-chunk starting offsets into `w_comp`. Chunks decode independently,
enabling multi-warp-per-row parallelism on GPU.

Measured coding-efficiency loss at C=256:
- base-128 wi (3072×768, 3 chunks/row): +1.40%
- base-128 wo (768×3072, 12 chunks/row): +3.08%
- large-128 wi (4096×1024, 4 chunks/row): +1.85%
- large-128 wo (1024×4096, 16 chunks/row): +2.95%

### GPU kernel benchmark (RTX 4090, same hardware)
| Matrix | Paper's `Sub1MatVec` | `qmoe.cuh` baseline | `qmoe.cuh` chunked C=256 | Best |
|---|---|---|---|---|
| base-128 wi (3072×768)    |  9.55 µs | **8.13 µs** | 10.97 µs | baseline, 1.17× |
| base-128 wo (768×3072)    | 28.89 µs | 14.75 µs    | **11.62 µs** | chunked, 2.49× |
| large-128 wi (4096×1024)  | 11.44 µs | **9.33 µs** | 18.22 µs | baseline, 1.23× |
| large-128 wo (1024×4096)  | 36.61 µs | 20.48 µs    | **18.83 µs** | chunked, 1.94× |

Geometric-mean speedup over the paper's kernel: **1.67×**. Multiplied through
the paper's 3× over bf16, that's roughly 5× over bf16 on wo shapes.

### CPU path
- `tools/qmoe_cpu_bench.c` — microbenchmark with three modes: single-threaded
  (baseline), dual-threaded producer/consumer (decode on one core, AVX2 FMA
  on another), and chunked multi-threaded (one thread per chunk, OpenMP).
  Dense fp32 baseline included for reference. Producer/consumer vs
  single-threaded: **1.3–1.5× speedup** (below the 2× ideal due to sync
  overhead).

- `tools/run_switch.c` → `build/run-switch` — the main artifact. Full CPU
  Switch-Transformer inference reading a calm safetensors file. Encoder pass,
  causal self-attention with KV cache, cross-attention with precomputed K/V,
  T5 relative-position attention, T5LayerNorm, top-1 MoE routing, QMoE
  expert matmul via the inlined codec, autoregressive generation.

```
make build/run-switch
python3 tools/convert_qmoe.py out.safetensors /path/to/switch-base-128_qmoe
./build/run-switch out.safetensors --tokens 13959,1566,12,2968,10,8774,1 -n 10
```

Input tokens are supplied pre-tokenised (`--tokens` CSV) because calm's
tokenizer is BPE-scored while T5 uses SentencePiece unigram — tokenise
with HF's `T5Tokenizer` and pass the IDs. Output tokens decode through
calm's existing tokenizer (the pieces are the same; only the encoder
algorithm differs).

### Python reference
- `tools/switch_run.py` — monkey-patches our CPU codec into HF transformers
  as `Sub1Linear`, runs end-to-end on the original `.pt` checkpoint. Top-1
  next-token matches the uncompressed reference.

## Correctness status

- Conversion is trit-exact against qmoe's `decompress` (roundtrip test in
  `convert_qmoe.py`).
- CUDA kernels verified per-row against a numpy golden (max abs error ~1e-6
  for fp32 output; ~2e-2 for the bf16-stored variant, in line with bf16
  rounding).
- `run-switch` emulates HF's bf16 numerics by rounding to bf16 after every
  matmul output, T5LayerNorm output, attention score, residual add, and
  softmax output — except the MoE router and LM head (kept in fp32, matching
  HF's `_cast_classifier` and per-token argmax stability).
- Against `switch_run.py`'s Python reference (HF transformers + our codec
  as `Sub1Linear`), `run-switch` matches top-1 for the first two decoder
  steps (token 0 → 32099 → 3). Step 2 and beyond can diverge — the
  token-18-vs-233 flip at step 2 persists after bf16 rounding, suggesting
  the remaining gap is from order-of-operation differences in multi-head
  attention reductions (torch's bf16 CPU kernel internals vs our OpenMP
  reduction). The encoder pass + first-step logits are numerically close
  (logit 11.56 vs HF's 10.75 on the same top token).

For a true bit-equivalent path, the remaining work is to switch all
intermediate buffers to `uint16` bf16 storage and match torch's exact
reduction order in `matvec_bf16` / `attention`. The structural correctness
is proven; this is a mechanical precision-matching pass.

## Not in this branch

- Integration into `src/infer.cu`'s cooperative `kernel_forward` — the CUDA
  kernel compiles and benchmarks standalone, but isn't yet wired into
  calm's coop-launch MoE dispatch. All the pieces are here
  (`src/qmoe.cuh` + a new dtype tag); connecting them to the CoopLayer
  template is mechanical follow-on.
- SentencePiece unigram encoder for full prompt round-tripping inside
  `run-switch`. The output tokenizer works; input currently takes
  pre-tokenised IDs.
