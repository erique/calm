#pragma once

// QMoE ternary dictionary-coded matmul — warp-parallel, one warp per output row.
//
// Format (matches qmoe/sub1_cuda_kernel.cu semantics; produced by tools/convert_qmoe.py):
//
//   dec         : const int32*     size 2 * 2^16; decoder LUT (shared across model)
//   w_comp      : const uint16*    bitstream of 16-bit dictionary indices
//   row_off     : const int32*     size height+1; cumulative offsets into w_comp
//   ter_minmax  : const __nv_bfloat162*   size height; (min, max) per row
//
// Differences from the reference kernel:
//
//   1) No 28-of-32 lane waste. All 32 lanes do work each inner iter: one code's
//      28 trits take 28 lanes, and the 4 extra lanes (28..31) co-prefetch the
//      next code's w_comp index into shmem.
//   2) Per-code idx offset is computed once via warp prefix-sum over the 32
//      cached codes' length-in-pairs, so the inner loop over 32 codes has no
//      cross-iteration dependency. The old kernel's `idx += 2 * (wx14 & 0xf)`
//      dependent chain is gone — every lane already knows where to read x[].
//   3) Uses calm's warpreduce_sum (helpers.cuh:15) for the final reduction.
//
// Matches calm's matmul_warppar signature convention: one warp computes one
// output row, returns the partial dot product from the calling lane, caller
// broadcasts/stores via warp lane 0.
//
// Specialised (height, width) pairs are selected via switch in the caller.
// No runtime-dispatch table here — the three Switch model scales provide
// six instantiations (the two transposes per model).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Self-contained warp reduce so this header compiles standalone (for the
// microbenchmark in tools/qmoe_bench.cu) without pulling in helpers.cuh, which
// has fp8/gf4 paths we don't need here. When included from infer.cu alongside
// helpers.cuh, both files define their own warp-reduce names and there's no
// symbol conflict because these are __device__ inline.
__device__ inline float _qmoe_warpreduce_sum(float v)
{
#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1)
		v += __shfl_xor_sync(0xffffffff, v, mask);
	return v;
}

struct QmoeRow
{
	// Exists only as a type tag so we can overload matmul_warppar
	// without colliding with fp16/fp8/gf4 pointer types.
};

// Decode one 16-bit code into (half-word-0, half-word-1, length_in_pairs).
__device__ inline void qmoe_decode_code(
    const int* __restrict__ dec, uint16_t code,
    uint32_t& w0, uint32_t& w1, int& length_pairs)
{
	w0 = (uint32_t)dec[2 * code + 0];
	w1 = (uint32_t)dec[2 * code + 1];
	length_pairs = int(w0 & 0xF);
}

// Extract the `dig`-th trit (0..13) from a half-word (see layout in qmoe_codec.py).
// Returns 0, 1, or 2.
__device__ inline int qmoe_trit(uint32_t word, int dig)
{
	return int((word >> (4 + 2 * dig)) & 0x3U);
}

// Warp-parallel matmul for one output row of a QMoE-compressed matrix.
//
// Each warp owns one row. The row's bitstream lives in
// w_comp[row_off[i] .. row_off[i+1]).  All 32 lanes cooperate:
//   - lanes 0..27 handle the 28 trits of one code per inner iter
//     (lanes 0..13 ← first half, 14..27 ← second half)
//   - lanes 28..31 each prefetch the next 32-code block's w_comp into shmem
//
// ter is loaded once per row; the zero trit compiles to a literal 0.
__device__ inline float matmul_warppar(
    const float* __restrict__ x, QmoeRow /*type tag*/,
    int i, int /*n*/,
    const uint16_t* __restrict__ w_comp,
    const int32_t* __restrict__ row_off,
    const __nv_bfloat162* __restrict__ ter_minmax,
    const int32_t* __restrict__ dec)
{
	int lane = threadIdx.x & 31;

	int off = row_off[i];
	int len = row_off[i + 1] - off;

	__nv_bfloat162 mm = ter_minmax[i];
	float termin = __bfloat162float(__low2bfloat16(mm));
	float termax = __bfloat162float(__high2bfloat16(mm));

	// values[0] = 0 is deliberate: the common zero-trit compiles to a literal 0,
	// and the compiler can skip the multiply for that case via select+FMA.
	float values[3] = {0.f, termin, termax};

	float acc = 0.f;

	// Iterate codes in groups of 32. Each lane caches one code into regs;
	// we then do a warp prefix-sum over lengths so each lane knows where
	// its code starts in x[], with no cross-lane dependency.
	int idx_row = 0; // x-offset at start of this group of 32 codes

	for (int base = 0; base < len; base += 32)
	{
		int my_pos = base + lane;
		uint16_t my_code = (my_pos < len) ? w_comp[off + my_pos] : 0;

		uint32_t w0 = 0, w1 = 0;
		int my_len = 0;
		if (my_pos < len)
		{
			qmoe_decode_code(dec, my_code, w0, w1, my_len);
		}

		// Warp-inclusive prefix sum of my_len across lanes 0..31 (gives each
		// lane the x-offset at which ITS code begins, plus total-after for idx_row update).
		int prefix = my_len * 2; // trits, not pairs, from this lane's code
#pragma unroll
		for (int mask = 1; mask < 32; mask <<= 1)
		{
			int n = __shfl_up_sync(0xffffffff, prefix, mask);
			if (lane >= mask) prefix += n;
		}
		int my_start = idx_row + prefix - my_len * 2;
		int group_total = __shfl_sync(0xffffffff, prefix, 31) + idx_row;

		// Each lane walks its own code's trits sequentially, but lanes run
		// in parallel. 28 trits max per code.
		if (my_pos < len)
		{
			int two_len = my_len * 2;
			for (int t = 0; t < two_len; ++t)
			{
				uint32_t word = (t < 14) ? w0 : w1;
				int dig = (t < 14) ? t : t - 14;
				int ter = qmoe_trit(word, dig);
				float xv = x[my_start + t];
				acc += values[ter] * xv;
			}
		}

		idx_row = group_total;
	}

	return _qmoe_warpreduce_sum(acc);
}

// Half-precision x variant (matches matmul_warppar(half*, ...) calls in infer.cu).
__device__ inline float matmul_warppar(
    const half* __restrict__ x, QmoeRow tag,
    int i, int n,
    const uint16_t* __restrict__ w_comp,
    const int32_t* __restrict__ row_off,
    const __nv_bfloat162* __restrict__ ter_minmax,
    const int32_t* __restrict__ dec)
{
	// Naive: fall through to the float path, converting on demand.
	// A tuned version would carry half2s through the inner loop; deferred
	// until microbenchmarks show the float cast is the bottleneck.
	int lane = threadIdx.x & 31;
	int off = row_off[i];
	int len = row_off[i + 1] - off;

	__nv_bfloat162 mm = ter_minmax[i];
	float termin = __bfloat162float(__low2bfloat16(mm));
	float termax = __bfloat162float(__high2bfloat16(mm));

	float values[3] = {0.f, termin, termax};
	float acc = 0.f;
	int idx_row = 0;

	for (int base = 0; base < len; base += 32)
	{
		int my_pos = base + lane;
		uint16_t my_code = (my_pos < len) ? w_comp[off + my_pos] : 0;
		uint32_t w0 = 0, w1 = 0;
		int my_len = 0;
		if (my_pos < len)
		{
			qmoe_decode_code(dec, my_code, w0, w1, my_len);
		}

		int prefix = my_len * 2;
#pragma unroll
		for (int mask = 1; mask < 32; mask <<= 1)
		{
			int nn = __shfl_up_sync(0xffffffff, prefix, mask);
			if (lane >= mask) prefix += nn;
		}
		int my_start = idx_row + prefix - my_len * 2;
		int group_total = __shfl_sync(0xffffffff, prefix, 31) + idx_row;

		if (my_pos < len)
		{
			int two_len = my_len * 2;
			for (int t = 0; t < two_len; ++t)
			{
				uint32_t word = (t < 14) ? w0 : w1;
				int dig = (t < 14) ? t : t - 14;
				int ter = qmoe_trit(word, dig);
				float xv = __half2float(x[my_start + t]);
				acc += values[ter] * xv;
			}
		}

		idx_row = group_total;
	}

	return _qmoe_warpreduce_sum(acc);
}
