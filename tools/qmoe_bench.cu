// Standalone microbenchmark for the QMoE matmul kernel.
//
// Links against calm/src/qmoe.cuh only (no safetensors, no infer.cu).
// Reads a compressed expert from a binary dump produced by qmoe_dump.py
// (tools/qmoe_dump.py; see step 2b in the plan), runs 10k mat*vec timings,
// reports GB/s and TMAC/s for our kernel.
//
// Build (stand-alone):
//   nvcc -O3 -std=c++17 -arch=sm_89 -o qmoe_bench qmoe_bench.cu
//
// Input file format v2 (little-endian, packed):
//   u32 magic = 0x514D4F45 ('QMOE')
//   u32 height
//   u32 width
//   u32 w_comp_len    // u16 count
//   u32 dec_copy      // 1 if dec follows, 0 if we regenerate
//   u32 has_yref      // 1 if y_ref[height] trails the dec block
//   u16 w_comp[w_comp_len]
//   i32 row_off[height + 1]
//   u16 ter_minmax_bf16[2 * height]    // packed bfloat16 as raw bits
//   i32 dec[2 * 65536]                 // present iff dec_copy==1
//   f32 y_ref[height]                  // present iff has_yref==1; numpy-computed golden

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "../src/qmoe.cuh"

#define CUDA_OK(x) do { cudaError_t _err = (x); if (_err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
    exit(1); } } while (0)

struct QmoeExpert
{
	uint32_t height;
	uint32_t width;
	uint32_t w_comp_len;
	uint16_t* w_comp;
	int32_t* row_off;
	__nv_bfloat162* ter_minmax;
	int32_t* dec;
	float* y_ref;        // host-side golden (may be NULL)
};

static void* d_alloc(size_t size)
{
	void* p = nullptr;
	CUDA_OK(cudaMalloc(&p, size));
	return p;
}

static QmoeExpert load_expert(const char* path)
{
	FILE* f = fopen(path, "rb");
	if (!f) { fprintf(stderr, "open %s\n", path); exit(1); }

	uint32_t magic, height, width, w_comp_len, dec_copy, has_yref;
	if (fread(&magic, 4, 1, f) != 1 || magic != 0x514D4F45U)
	{
		fprintf(stderr, "bad magic\n"); exit(1);
	}
	if (fread(&height, 4, 1, f) != 1) exit(1);
	if (fread(&width, 4, 1, f) != 1) exit(1);
	if (fread(&w_comp_len, 4, 1, f) != 1) exit(1);
	if (fread(&dec_copy, 4, 1, f) != 1) exit(1);
	if (fread(&has_yref, 4, 1, f) != 1) exit(1);

	printf("[load] height=%u width=%u w_comp_len=%u dec_copy=%u has_yref=%u\n",
	       height, width, w_comp_len, dec_copy, has_yref);

	QmoeExpert e;
	e.height = height;
	e.width = width;
	e.w_comp_len = w_comp_len;

	size_t w_comp_bytes = (size_t)w_comp_len * sizeof(uint16_t);
	size_t row_off_bytes = (size_t)(height + 1) * sizeof(int32_t);
	size_t ter_bytes = (size_t)height * sizeof(__nv_bfloat162);
	size_t dec_bytes = (size_t)2 * 65536 * sizeof(int32_t);

	uint16_t* h_w_comp = (uint16_t*)malloc(w_comp_bytes);
	int32_t* h_row_off = (int32_t*)malloc(row_off_bytes);
	uint16_t* h_ter_raw = (uint16_t*)malloc(2 * (size_t)height * sizeof(uint16_t));
	int32_t* h_dec = (int32_t*)malloc(dec_bytes);

	if (fread(h_w_comp, 1, w_comp_bytes, f) != w_comp_bytes) exit(1);
	if (fread(h_row_off, 1, row_off_bytes, f) != row_off_bytes) exit(1);
	if (fread(h_ter_raw, 1, 2 * (size_t)height * sizeof(uint16_t), f) != 2 * (size_t)height * sizeof(uint16_t)) exit(1);
	if (dec_copy)
	{
		if (fread(h_dec, 1, dec_bytes, f) != dec_bytes) exit(1);
	}
	else
	{
		fprintf(stderr, "dec_copy=0 not yet supported in bench; regenerate via tools/qmoe_dump.py\n");
		exit(1);
	}
	e.y_ref = nullptr;
	if (has_yref)
	{
		e.y_ref = (float*)malloc((size_t)height * sizeof(float));
		if (fread(e.y_ref, 1, (size_t)height * sizeof(float), f) != (size_t)height * sizeof(float)) exit(1);
	}
	fclose(f);

	e.w_comp = (uint16_t*)d_alloc(w_comp_bytes);
	e.row_off = (int32_t*)d_alloc(row_off_bytes);
	e.ter_minmax = (__nv_bfloat162*)d_alloc(ter_bytes);
	e.dec = (int32_t*)d_alloc(dec_bytes);

	CUDA_OK(cudaMemcpy(e.w_comp, h_w_comp, w_comp_bytes, cudaMemcpyHostToDevice));
	CUDA_OK(cudaMemcpy(e.row_off, h_row_off, row_off_bytes, cudaMemcpyHostToDevice));
	// ter_minmax in file is packed [min_0, max_0, min_1, max_1, ...]; that's exactly the
	// bfloat162 memory layout we want.
	CUDA_OK(cudaMemcpy(e.ter_minmax, h_ter_raw, ter_bytes, cudaMemcpyHostToDevice));
	CUDA_OK(cudaMemcpy(e.dec, h_dec, dec_bytes, cudaMemcpyHostToDevice));

	free(h_w_comp); free(h_row_off); free(h_ter_raw); free(h_dec);
	return e;
}

// One warp per output row; block co-loads x into shared memory once.
__global__ void bench_kernel(
    const float* __restrict__ x_global,
    float* __restrict__ y,
    int height, int width,
    const uint16_t* __restrict__ w_comp,
    const int32_t* __restrict__ row_off,
    const __nv_bfloat162* __restrict__ ter_minmax,
    const int32_t* __restrict__ dec)
{
	extern __shared__ float x_shared[];

	// Coalesced load of x into shared memory (all threads participate).
	for (int i = threadIdx.x; i < width; i += blockDim.x)
		x_shared[i] = x_global[i];
	__syncthreads();

	int warp_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
	if (warp_id >= height) return;

	float acc = matmul_warppar(x_shared, QmoeRow(), warp_id, width,
	                            w_comp, row_off, ter_minmax, dec);

	if ((threadIdx.x & 31) == 0)
		y[warp_id] = acc;
}

int main(int argc, char** argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s expert.bin [iters]\n", argv[0]); return 1; }
	int iters = argc > 2 ? atoi(argv[2]) : 10000;

	QmoeExpert e = load_expert(argv[1]);

	float* d_x = (float*)d_alloc(e.width * sizeof(float));
	float* d_y = (float*)d_alloc(e.height * sizeof(float));

	// Random x in [-1, 1]; host-side, upload once.
	float* h_x = (float*)malloc(e.width * sizeof(float));
	for (uint32_t i = 0; i < e.width; ++i) h_x[i] = (i * 2654435761u % 65537) / 32768.f - 1.f;
	CUDA_OK(cudaMemcpy(d_x, h_x, e.width * sizeof(float), cudaMemcpyHostToDevice));
	free(h_x);

	int threads = 1024;
	int blocks = (e.height + (threads / 32) - 1) / (threads / 32);
	size_t shmem_bytes = (size_t)e.width * sizeof(float);

	cudaEvent_t t0, t1;
	cudaEventCreate(&t0); cudaEventCreate(&t1);

	// Warmup.
	for (int i = 0; i < 100; ++i)
		bench_kernel<<<blocks, threads, shmem_bytes>>>(d_x, d_y, e.height, e.width, e.w_comp, e.row_off, e.ter_minmax, e.dec);
	CUDA_OK(cudaDeviceSynchronize());

	// Correctness check against the numpy golden if present.
	if (e.y_ref)
	{
		float* h_y = (float*)malloc((size_t)e.height * sizeof(float));
		CUDA_OK(cudaMemcpy(h_y, d_y, (size_t)e.height * sizeof(float), cudaMemcpyDeviceToHost));
		double max_abs = 0, max_rel = 0;
		int bad = 0;
		for (uint32_t r = 0; r < e.height; ++r)
		{
			double diff = fabs((double)h_y[r] - (double)e.y_ref[r]);
			double rel = diff / (fabs((double)e.y_ref[r]) + 1e-6);
			if (diff > max_abs) max_abs = diff;
			if (rel > max_rel) max_rel = rel;
			// fp32 rounding over ~width accumulations: ~1e-4 abs is fine
			if (diff > 1e-3 && rel > 1e-3) ++bad;
		}
		printf("[check] max_abs=%.2e max_rel=%.2e bad_rows=%d/%u\n",
		       max_abs, max_rel, bad, e.height);
		if (bad > 0)
		{
			fprintf(stderr, "[check] FAIL: %d rows disagree with numpy reference\n", bad);
			for (uint32_t r = 0; r < e.height && r < 8; ++r)
			{
				fprintf(stderr, "  row %u: cuda=%.6f  ref=%.6f\n", r, h_y[r], e.y_ref[r]);
			}
			return 1;
		}
		free(h_y);
	}

	cudaEventRecord(t0);
	for (int i = 0; i < iters; ++i)
		bench_kernel<<<blocks, threads, shmem_bytes>>>(d_x, d_y, e.height, e.width, e.w_comp, e.row_off, e.ter_minmax, e.dec);
	cudaEventRecord(t1);
	CUDA_OK(cudaEventSynchronize(t1));

	float ms = 0.f;
	cudaEventElapsedTime(&ms, t0, t1);
	double per_iter_us = (double)ms * 1e3 / iters;

	size_t hbm_bytes = (size_t)e.w_comp_len * 2       // w_comp u16
	                 + (size_t)(e.height + 1) * 4     // row_off
	                 + (size_t)e.height * 4           // ter_minmax bfloat162
	                 + (size_t)e.width * 4;           // x
	size_t l2_bytes = (size_t)2 * e.w_comp_len * 4;   // dec LUT reads (approx)
	double macs = (double)e.height * e.width;

	printf("[bench] iters=%d  time/iter=%.2f us  HBM/iter=%.2f KB  L2-dec/iter=%.2f KB\n",
	       iters, per_iter_us, hbm_bytes / 1024.0, l2_bytes / 1024.0);
	printf("[bench] HBM=%.2f GB/s  L2-dec=%.2f GB/s  MACs=%.2f GMAC/s\n",
	       hbm_bytes / (per_iter_us * 1e-6) / 1e9,
	       l2_bytes / (per_iter_us * 1e-6) / 1e9,
	       macs / (per_iter_us * 1e-6) / 1e9);

	return 0;
}
