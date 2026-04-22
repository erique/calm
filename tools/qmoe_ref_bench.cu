// Benchmark the PAPER'S reference Sub1MatVec kernel, lifted verbatim from
// qmoe/sub1_cuda_kernel.cu, with the torch::Tensor wrapper stripped so we
// don't need torch-cuda installed.
//
// Shares the .bin format with qmoe_bench.cu (tools/qmoe_dump.py).
// This is the apples-to-apples comparison point for calm/src/qmoe.cuh.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_OK(x) do { cudaError_t _err = (x); if (_err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
    exit(1); } } while (0)

// --- Reference kernel, identical to qmoe/sub1_cuda_kernel.cu:135 ---

template <
  const int blockheight,
  const int warps,
  const int height,
  const int width
>
__global__ void Sub1MatVec(
  const            int* __restrict__ dec,
  const         ushort* __restrict__ w_comp,
  const            int* __restrict__ row_off,
  const __nv_bfloat162* __restrict__ ter_minmax,
  const  __nv_bfloat16* __restrict__ x,
         __nv_bfloat16* __restrict__ y
) {
  int thread = threadIdx.x;
  int warp = thread / 32;
  int thread_in_warp = thread % 32;

  __shared__ float x_shared[width + 28];
  for (int i = thread; i < width; i += 32 * warps)
    x_shared[i] = __bfloat162float(x[i]);
  if (thread < 28)
    x_shared[width + thread] = 0;

  int num = thread_in_warp / 14;
  int dig = thread_in_warp % 14;

  __shared__ float deq[3][warps * 32];
  deq[0][thread] = 0;

  __shared__ int w_comp_block[warps][32];

  int startrow = blockheight * blockIdx.x;
  for (int row = startrow + warp; row < startrow + blockheight; row += warps) {
    if (row >= height) {
      __syncthreads();
      continue;
    }
    int off = row_off[row];
    int len = row_off[row + 1] - off;
    deq[1][thread] = __bfloat162float(ter_minmax[row].x);
    deq[2][thread] = __bfloat162float(ter_minmax[row].y);
    __syncthreads();

    float res = 0;
    int idx = 0;

    for (int i = 0; i < len; i += 32) {
      if (i + thread_in_warp < len)
        w_comp_block[warp][thread_in_warp] = w_comp[off + i + thread_in_warp];

      int filled = 32;
      if (len - i < 32)
        filled = len - i;

      if (thread_in_warp < 28) {
        for (int j = 0; j < filled; j++) {
          int enc = w_comp_block[warp][j];
          int wx14 = dec[2 * enc + num];
          int ter = (wx14 >> (4 + 2 * dig)) & 0x3;
          float w = deq[ter][thread];
          res += w * x_shared[idx + thread_in_warp];
          idx += 2 * (wx14 & 0xf);
        }
      }
    }

    for (int i = 16; i > 0; i /= 2)
      res += __shfl_down_sync(0xffffffff, res, i);
    if (thread_in_warp == 0)
      y[row] += __float2bfloat16(res);
  }
}

// --- Harness ---

struct QmoeExpert { uint32_t height, width, w_comp_len;
                    uint16_t* w_comp; int32_t* row_off;
                    __nv_bfloat162* ter_minmax; int32_t* dec; float* y_ref; };

static void* d_alloc(size_t s) { void* p; CUDA_OK(cudaMalloc(&p, s)); return p; }

static void load_expert(const char* path, QmoeExpert& e)
{
	FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
	uint32_t magic, dec_copy, has_yref;
	if (fread(&magic, 4, 1, f) != 1 || magic != 0x514D4F45U) { fprintf(stderr, "bad magic\n"); exit(1); }
	fread(&e.height, 4, 1, f); fread(&e.width, 4, 1, f);
	fread(&e.w_comp_len, 4, 1, f); fread(&dec_copy, 4, 1, f); fread(&has_yref, 4, 1, f);

	size_t w_comp_bytes = (size_t)e.w_comp_len * 2;
	size_t row_off_bytes = (size_t)(e.height + 1) * 4;
	size_t ter_bytes = (size_t)e.height * 4;
	size_t dec_bytes = (size_t)2 * 65536 * 4;
	uint16_t* h_w_comp = (uint16_t*)malloc(w_comp_bytes);
	int32_t*  h_row_off = (int32_t*)malloc(row_off_bytes);
	uint16_t* h_ter_raw = (uint16_t*)malloc(ter_bytes);
	int32_t*  h_dec = (int32_t*)malloc(dec_bytes);
	fread(h_w_comp, 1, w_comp_bytes, f);
	fread(h_row_off, 1, row_off_bytes, f);
	fread(h_ter_raw, 1, ter_bytes, f);
	fread(h_dec, 1, dec_bytes, f);
	e.y_ref = NULL;
	if (has_yref) { e.y_ref = (float*)malloc((size_t)e.height * 4); fread(e.y_ref, 1, (size_t)e.height * 4, f); }
	fclose(f);
	e.w_comp = (uint16_t*)d_alloc(w_comp_bytes); cudaMemcpy(e.w_comp, h_w_comp, w_comp_bytes, cudaMemcpyHostToDevice);
	e.row_off = (int32_t*)d_alloc(row_off_bytes); cudaMemcpy(e.row_off, h_row_off, row_off_bytes, cudaMemcpyHostToDevice);
	e.ter_minmax = (__nv_bfloat162*)d_alloc(ter_bytes); cudaMemcpy(e.ter_minmax, h_ter_raw, ter_bytes, cudaMemcpyHostToDevice);
	e.dec = (int32_t*)d_alloc(dec_bytes); cudaMemcpy(e.dec, h_dec, dec_bytes, cudaMemcpyHostToDevice);
	free(h_w_comp); free(h_row_off); free(h_ter_raw); free(h_dec);
	printf("[load] height=%u width=%u w_comp_len=%u\n", e.height, e.width, e.w_comp_len);
}

// Reference launch table matching qmoe/sub1_cuda_kernel.cu:82-87.
// Returns time/iter in us after `iters` runs (event-timed).
template<int BH, int W, int H, int WD>
double run(QmoeExpert& e, const __nv_bfloat16* dx, __nv_bfloat16* dy, int iters)
{
	dim3 blocks((H + BH - 1) / BH, 1);
	dim3 threads(W * 32);
	for (int i = 0; i < 50; ++i) {
		cudaMemset(dy, 0, (size_t)H * sizeof(__nv_bfloat16));
		Sub1MatVec<BH, W, H, WD><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, dx, dy);
	}
	CUDA_OK(cudaDeviceSynchronize());
	cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
	cudaEventRecord(t0);
	for (int i = 0; i < iters; ++i) {
		cudaMemset(dy, 0, (size_t)H * sizeof(__nv_bfloat16));
		Sub1MatVec<BH, W, H, WD><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, dx, dy);
	}
	cudaEventRecord(t1); CUDA_OK(cudaEventSynchronize(t1));
	float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
	return (double)ms * 1e3 / iters;
}

int main(int argc, char** argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s expert.bin [iters]\n", argv[0]); return 1; }
	int iters = argc > 2 ? atoi(argv[2]) : 5000;
	QmoeExpert e = {};
	load_expert(argv[1], e);

	__nv_bfloat16* d_x = (__nv_bfloat16*)d_alloc((size_t)e.width * 2);
	__nv_bfloat16* d_y = (__nv_bfloat16*)d_alloc((size_t)e.height * 2);
	__nv_bfloat16* h_x = (__nv_bfloat16*)malloc((size_t)e.width * 2);
	for (uint32_t i = 0; i < e.width; ++i)
	{
		uint32_t h = (i * 2654435761u) % 65537u;
		float f = (float)h / 32768.f - 1.f;
		h_x[i] = __float2bfloat16(f);
	}
	cudaMemcpy(d_x, h_x, (size_t)e.width * 2, cudaMemcpyHostToDevice); free(h_x);

	double us = 0;
	if (e.height == 3072 && e.width == 768)       us = run<10, 10, 3072, 768>(e, d_x, d_y, iters);
	else if (e.height == 768 && e.width == 3072)  us = run<38, 32, 768, 3072>(e, d_x, d_y, iters);
	else if (e.height == 4096 && e.width == 1024) us = run<13, 13, 4096, 1024>(e, d_x, d_y, iters);
	else if (e.height == 1024 && e.width == 4096) us = run<50, 32, 1024, 4096>(e, d_x, d_y, iters);
	else if (e.height == 2080 && e.width == 6144) us = run<26, 26, 2080, 6144>(e, d_x, d_y, iters);
	else if (e.height == 6144 && e.width == 2080) us = run<75, 32, 6144, 2080>(e, d_x, d_y, iters);
	else { fprintf(stderr, "no launch config for (%u, %u)\n", e.height, e.width); return 1; }

	// Correctness vs numpy golden.
	if (e.y_ref)
	{
		__nv_bfloat16* h_y = (__nv_bfloat16*)malloc((size_t)e.height * 2);
		cudaMemset(d_y, 0, (size_t)e.height * 2);
		cudaMemcpy(d_y, h_y, 0, cudaMemcpyHostToDevice);  // keep compiler happy
		// re-run once to get final y
		dim3 blocks, threads;
		if (e.height == 3072) { blocks = dim3((e.height + 9) / 10); threads = dim3(10 * 32); Sub1MatVec<10, 10, 3072, 768><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, d_x, d_y); }
		else if (e.height == 768)  { blocks = dim3((e.height + 37) / 38); threads = dim3(32 * 32); Sub1MatVec<38, 32, 768, 3072><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, d_x, d_y); }
		else if (e.height == 4096) { blocks = dim3((e.height + 12) / 13); threads = dim3(13 * 32); Sub1MatVec<13, 13, 4096, 1024><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, d_x, d_y); }
		else if (e.height == 1024) { blocks = dim3((e.height + 49) / 50); threads = dim3(32 * 32); Sub1MatVec<50, 32, 1024, 4096><<<blocks, threads>>>(e.dec, e.w_comp, e.row_off, e.ter_minmax, d_x, d_y); }
		cudaMemcpy(h_y, d_y, (size_t)e.height * 2, cudaMemcpyDeviceToHost);
		double max_abs = 0; int bad = 0;
		for (uint32_t r = 0; r < e.height; ++r)
		{
			float got = __bfloat162float(h_y[r]);
			double d = fabs((double)got - (double)e.y_ref[r]);
			if (d > max_abs) max_abs = d;
			if (d > 0.25) ++bad;  // bf16 accumulation is noisy
		}
		printf("[check] max_abs=%.3f (bf16 accum, expected ~0.05-0.2)  bad=%d/%u\n",
		       max_abs, bad, e.height);
		free(h_y);
	}

	double macs = (double)e.height * e.width;
	size_t hbm = (size_t)e.w_comp_len * 2 + (size_t)(e.height + 1) * 4
	             + (size_t)e.height * 4 + (size_t)e.width * 2;
	printf("[ref] iters=%d  time/iter=%.2f us  HBM=%.2f GB/s  MACs=%.2f GMAC/s\n",
	       iters, us, hbm / (us * 1e-6) / 1e9, macs / (us * 1e-6) / 1e9);
	return 0;
}
