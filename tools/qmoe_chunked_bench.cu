// GPU benchmark for the chunked QMoE format. Each thread block handles
// BLOCKHEIGHT rows; within each row, K warps cooperate, one per chunk. Cross-
// chunk reduction per row via shared memory. Unlike the baseline kernel
// (one-warp-per-row, serial-decode-in-row), this gives K× more parallelism for
// the wo-shape matrices (1024x4096, 16 chunks/row at C=256).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_OK(x) do { cudaError_t _err = (x); if (_err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
    exit(1); } } while (0)

__device__ inline float warpreduce_sum(float v) {
#pragma unroll
	for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
	return v;
}

// Kernel template specialized on (height, width, chunk_trits, K).
// K = n_chunks per row, BLOCKHEIGHT = rows per block.
// Warps per block = BLOCKHEIGHT * K. Block threads = BLOCKHEIGHT * K * 32.
template <int HEIGHT, int WIDTH, int C, int K, int BLOCKHEIGHT>
__global__ void chunked_matvec(
    const uint16_t* __restrict__ w_comp,
    const int32_t* __restrict__ chunk_off,  // (HEIGHT, K+1) flat
    const __nv_bfloat162* __restrict__ ter_minmax,
    const int32_t* __restrict__ dec,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y)
{
	extern __shared__ float smem[];
	float* x_shared = smem;                               // WIDTH floats
	float* partials = smem + WIDTH;                       // BLOCKHEIGHT * K partials

	// Coalesced load of x into shared memory.
	for (int i = threadIdx.x; i < WIDTH; i += blockDim.x)
		x_shared[i] = __bfloat162float(x[i]);
	__syncthreads();

	int tid = threadIdx.x;
	int warp = tid / 32;
	int lane = tid & 31;

	// Each warp handles one (local_row, chunk) pair.
	int local_row = warp / K;
	int chunk     = warp % K;
	int global_row = blockIdx.x * BLOCKHEIGHT + local_row;
	if (global_row >= HEIGHT) return;

	// Chunk boundaries in w_comp.
	const int32_t* choff_r = chunk_off + (size_t)global_row * (K + 1);
	int lo = choff_r[chunk];
	int hi = choff_r[chunk + 1];
	int tr_lo = chunk * C;
	int tr_hi = (tr_lo + C < WIDTH) ? tr_lo + C : WIDTH;
	int chunk_trits = tr_hi - tr_lo;

	// Load per-row scales (broadcast — all K chunks of same row read same ter).
	__nv_bfloat162 mm = ter_minmax[global_row];
	float termin = __bfloat162float(__low2bfloat16(mm));
	float termax = __bfloat162float(__high2bfloat16(mm));
	float values[3] = {0.f, termin, termax};

	// Each lane handles its own codes in parallel (like the baseline kernel).
	// With up to ~20-30 codes per chunk, 32 lanes cover it comfortably.
	float acc = 0.f;
	int idx_in_chunk = 0;  // running trit offset inside this chunk

	for (int base = lo; base < hi; base += 32)
	{
		int my_pos = base + lane;
		uint32_t my_code = (my_pos < hi) ? (uint32_t)w_comp[my_pos] : 0u;

		uint32_t w0 = 0, w1 = 0;
		int my_len = 0;
		if (my_pos < hi)
		{
			w0 = (uint32_t)dec[2 * my_code + 0];
			w1 = (uint32_t)dec[2 * my_code + 1];
			my_len = (int)(w0 & 0xF);
		}

		// Warp prefix sum over my_len*2 to get per-lane trit offset.
		int prefix = my_len * 2;
#pragma unroll
		for (int mask = 1; mask < 32; mask <<= 1)
		{
			int v = __shfl_up_sync(0xffffffff, prefix, mask);
			if (lane >= mask) prefix += v;
		}
		int my_start = idx_in_chunk + prefix - my_len * 2;
		int group_total = __shfl_sync(0xffffffff, prefix, 31) + idx_in_chunk;

		if (my_pos < hi)
		{
			int two_len = my_len * 2;
			for (int t = 0; t < two_len; ++t)
			{
				// Clamp to chunk_trits — the final chunk may be partial or have
				// an encoder-side zero pad for odd widths.
				int trit_pos = my_start + t;
				if (trit_pos >= chunk_trits) break;
				uint32_t word = (t < 14) ? w0 : w1;
				int dig = (t < 14) ? t : t - 14;
				int ter = (int)((word >> (4 + 2 * dig)) & 0x3u);
				float xv = x_shared[tr_lo + trit_pos];
				acc += values[ter] * xv;
			}
		}
		idx_in_chunk = group_total;
	}

	acc = warpreduce_sum(acc);
	if (lane == 0) partials[local_row * K + chunk] = acc;
	__syncthreads();

	// Lane 0 of warp 0 in each (local_row, chunk=0) reduces K chunks for this row.
	if (chunk == 0 && lane == 0)
	{
		float total = 0.f;
		for (int k = 0; k < K; ++k) total += partials[local_row * K + k];
		y[global_row] = __float2bfloat16(total);
	}
}

struct QmoeChunkedExpert {
	uint32_t H, W, w_comp_len, chunk_trits, K;
	uint16_t* w_comp;
	int32_t* chunk_off;
	__nv_bfloat162* ter_minmax;
	int32_t* dec;
	float* y_ref;
};

static void* d_alloc(size_t s) { void* p; CUDA_OK(cudaMalloc(&p, s)); return p; }

static void load_chunked(const char* path, QmoeChunkedExpert& e)
{
	FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
	uint32_t magic;
	fread(&magic, 4, 1, f);
	if (magic != 0x514D4F43U) { fprintf(stderr, "not a QMOC file (magic=%08x)\n", magic); exit(1); }
	uint32_t dec_copy, has_yref;
	fread(&e.H, 4, 1, f); fread(&e.W, 4, 1, f); fread(&e.w_comp_len, 4, 1, f);
	fread(&dec_copy, 4, 1, f); fread(&has_yref, 4, 1, f);
	fread(&e.chunk_trits, 4, 1, f); fread(&e.K, 4, 1, f);

	size_t wc = (size_t)e.w_comp_len * 2;
	size_t co = (size_t)e.H * (e.K + 1) * 4;
	size_t tr = (size_t)e.H * 4;
	size_t de = (size_t)2 * 65536 * 4;

	uint16_t* h_wc = (uint16_t*)malloc(wc);
	int32_t* h_co = (int32_t*)malloc(co);
	uint16_t* h_tr = (uint16_t*)malloc(tr);
	int32_t* h_de = (int32_t*)malloc(de);
	fread(h_wc, 1, wc, f); fread(h_co, 1, co, f); fread(h_tr, 1, tr, f); fread(h_de, 1, de, f);
	if (has_yref) { e.y_ref = (float*)malloc((size_t)e.H * 4); fread(e.y_ref, 1, (size_t)e.H * 4, f); }
	else e.y_ref = NULL;
	fclose(f);

	e.w_comp = (uint16_t*)d_alloc(wc); cudaMemcpy(e.w_comp, h_wc, wc, cudaMemcpyHostToDevice);
	e.chunk_off = (int32_t*)d_alloc(co); cudaMemcpy(e.chunk_off, h_co, co, cudaMemcpyHostToDevice);
	e.ter_minmax = (__nv_bfloat162*)d_alloc(tr); cudaMemcpy(e.ter_minmax, h_tr, tr, cudaMemcpyHostToDevice);
	e.dec = (int32_t*)d_alloc(de); cudaMemcpy(e.dec, h_de, de, cudaMemcpyHostToDevice);
	free(h_wc); free(h_co); free(h_tr); free(h_de);

	printf("[load] CHUNKED H=%u W=%u L=%u C=%u K=%u\n",
	       e.H, e.W, e.w_comp_len, e.chunk_trits, e.K);
}

template<int H, int W, int C, int K, int BH>
double run(QmoeChunkedExpert& e, const __nv_bfloat16* dx, __nv_bfloat16* dy, int iters)
{
	int warps_per_block = BH * K;
	int threads = warps_per_block * 32;
	int blocks = (H + BH - 1) / BH;
	size_t shmem = (size_t)W * sizeof(float) + (size_t)BH * K * sizeof(float);

	for (int i = 0; i < 50; ++i)
		chunked_matvec<H, W, C, K, BH><<<blocks, threads, shmem>>>(
		    e.w_comp, e.chunk_off, e.ter_minmax, e.dec, dx, dy);
	CUDA_OK(cudaDeviceSynchronize());

	cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
	cudaEventRecord(t0);
	for (int i = 0; i < iters; ++i)
		chunked_matvec<H, W, C, K, BH><<<blocks, threads, shmem>>>(
		    e.w_comp, e.chunk_off, e.ter_minmax, e.dec, dx, dy);
	cudaEventRecord(t1); CUDA_OK(cudaEventSynchronize(t1));
	float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
	return (double)ms * 1e3 / iters;
}

int main(int argc, char** argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s expert.bin [iters]\n", argv[0]); return 1; }
	int iters = argc > 2 ? atoi(argv[2]) : 5000;
	QmoeChunkedExpert e = {};
	load_chunked(argv[1], e);

	__nv_bfloat16* d_x = (__nv_bfloat16*)d_alloc((size_t)e.W * 2);
	__nv_bfloat16* d_y = (__nv_bfloat16*)d_alloc((size_t)e.H * 2);
	__nv_bfloat16* h_x = (__nv_bfloat16*)malloc((size_t)e.W * 2);
	for (uint32_t i = 0; i < e.W; ++i) {
		uint32_t h = (i * 2654435761u) % 65537u;
		h_x[i] = __float2bfloat16((float)h / 32768.f - 1.f);
	}
	cudaMemcpy(d_x, h_x, (size_t)e.W * 2, cudaMemcpyHostToDevice); free(h_x);

	double us = 0;
	// Specialise on observed (H, W, C, K) combinations.
	if      (e.H == 3072 && e.W == 768  && e.chunk_trits == 256 && e.K == 3)  us = run<3072,  768, 256,  3, 8>(e, d_x, d_y, iters);
	else if (e.H == 3072 && e.W == 768  && e.chunk_trits == 128 && e.K == 6)  us = run<3072,  768, 128,  6, 4>(e, d_x, d_y, iters);
	else if (e.H ==  768 && e.W == 3072 && e.chunk_trits == 256 && e.K == 12) {
		printf("[tune] trying BH=1,2,4\n");
		double us1 = run< 768, 3072, 256, 12, 1>(e, d_x, d_y, iters);
		double us2 = run< 768, 3072, 256, 12, 2>(e, d_x, d_y, iters);
		double us4 = 999; // BH=4 → 48 warps/block = 1536 threads, over 1024-thread limit
		printf("[tune] BH=1: %.2f us   BH=2: %.2f us   BH=4: skipped (over 1024 threads)\n", us1, us2);
		us = (us1 < us2) ? us1 : us2;
	}
	else if (e.H == 4096 && e.W == 1024 && e.chunk_trits == 256 && e.K == 4)  us = run<4096, 1024, 256,  4, 8>(e, d_x, d_y, iters);
	else if (e.H == 4096 && e.W == 1024 && e.chunk_trits == 128 && e.K == 8)  us = run<4096, 1024, 128,  8, 4>(e, d_x, d_y, iters);
	else if (e.H == 1024 && e.W == 4096 && e.chunk_trits == 256 && e.K == 16) {
		printf("[tune] trying BH=1,2\n");
		double us1 = run<1024, 4096, 256, 16, 1>(e, d_x, d_y, iters);
		double us2 = run<1024, 4096, 256, 16, 2>(e, d_x, d_y, iters);
		printf("[tune] BH=1: %.2f us   BH=2: %.2f us\n", us1, us2);
		us = (us1 < us2) ? us1 : us2;
	}
	else { fprintf(stderr, "no config for (%u, %u, C=%u, K=%u)\n", e.H, e.W, e.chunk_trits, e.K); return 1; }

	// Correctness vs numpy golden.
	if (e.y_ref) {
		__nv_bfloat16* h_y = (__nv_bfloat16*)malloc((size_t)e.H * 2);
		cudaMemcpy(h_y, d_y, (size_t)e.H * 2, cudaMemcpyDeviceToHost);
		double max_abs = 0; int bad = 0;
		for (uint32_t r = 0; r < e.H; ++r) {
			float got = __bfloat162float(h_y[r]);
			double d = fabs((double)got - (double)e.y_ref[r]);
			if (d > max_abs) max_abs = d;
			if (d > 0.25) ++bad;
		}
		printf("[check] max_abs=%.3f  bad=%d/%u\n", max_abs, bad, e.H);
		free(h_y);
	}

	double macs = (double)e.H * e.W;
	printf("[chunked] iters=%d  time/iter=%.2f us  MACs=%.2f GMAC/s\n",
	       iters, us, macs / (us * 1e-6) / 1e9);
	return 0;
}
