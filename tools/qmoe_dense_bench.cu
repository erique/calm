// Dense bf16 mat*vec baseline — the "what we're beating" number from the QMoE
// paper. Decompresses the matrix once, stores as bf16, then benchmarks.
//
// Same .bin input as qmoe_bench.cu so numbers are apples-to-apples.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_OK(x) do { cudaError_t _err = (x); if (_err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_err), __FILE__, __LINE__); \
    exit(1); } } while (0)

// Decompress one row (ternary dictionary) the same way qmoe_codec.py does.
static void decode_row_cpu(const uint16_t* w_comp, int lo, int hi,
                           const int32_t* dec, float termin, float termax,
                           float* out)
{
	float vals[3] = {0.f, termin, termax};
	int pos = 0;
	for (int c = lo; c < hi; ++c) {
		uint32_t code = w_comp[c];
		uint32_t w0 = (uint32_t)dec[2 * code + 0];
		uint32_t w1 = (uint32_t)dec[2 * code + 1];
		int lp = (int)(w0 & 0xF);
		for (int t = 0; t < 2 * lp; ++t) {
			uint32_t word = (t < 14) ? w0 : w1;
			int dig = (t < 14) ? t : t - 14;
			int ter = (int)((word >> (4 + 2 * dig)) & 0x3u);
			out[pos++] = vals[ter];
		}
	}
}

// Warp-per-row bf16 dense matvec, calm-helpers-inspired.
__global__ void dense_matvec(
    const __nv_bfloat16* __restrict__ W,   // row-major (height, width)
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int height, int width)
{
	extern __shared__ __nv_bfloat16 xs[];
	for (int i = threadIdx.x; i < width; i += blockDim.x)
		xs[i] = x[i];
	__syncthreads();

	int warp_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
	if (warp_id >= height) return;
	int lane = threadIdx.x & 31;

	float acc = 0.f;
	for (int j = lane * 2; j < width; j += 32 * 2) {
		__nv_bfloat162 w = *(const __nv_bfloat162*)&W[(size_t)warp_id * width + j];
		__nv_bfloat162 xi = *(const __nv_bfloat162*)&xs[j];
		acc += __bfloat162float(__low2bfloat16(w))  * __bfloat162float(__low2bfloat16(xi));
		acc += __bfloat162float(__high2bfloat16(w)) * __bfloat162float(__high2bfloat16(xi));
	}
	for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, m);
	if (lane == 0) y[warp_id] = __float2bfloat16(acc);
}

static uint16_t bf16_of_f32(float f) { __nv_bfloat16 b = __float2bfloat16(f); return *(uint16_t*)&b; }

int main(int argc, char** argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s expert.bin [iters]\n", argv[0]); return 1; }
	int iters = argc > 2 ? atoi(argv[2]) : 5000;

	FILE* f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
	uint32_t magic, H, W_, L, dec_copy, has_yref;
	if (fread(&magic, 4, 1, f) != 1 || magic != 0x514D4F45U) { fprintf(stderr, "bad magic\n"); return 1; }
	fread(&H, 4, 1, f); fread(&W_, 4, 1, f); fread(&L, 4, 1, f); fread(&dec_copy, 4, 1, f); fread(&has_yref, 4, 1, f);

	uint16_t* w_comp = (uint16_t*)malloc((size_t)L * 2);
	int32_t* row_off = (int32_t*)malloc((size_t)(H + 1) * 4);
	uint16_t* ter_raw = (uint16_t*)malloc((size_t)H * 4);
	int32_t* dec = (int32_t*)malloc((size_t)2 * 65536 * 4);
	fread(w_comp, 1, (size_t)L * 2, f);
	fread(row_off, 1, (size_t)(H + 1) * 4, f);
	fread(ter_raw, 1, (size_t)H * 4, f);
	fread(dec, 1, (size_t)2 * 65536 * 4, f);
	fclose(f);

	// Decompress to host bf16 buffer.
	size_t hW = (size_t)H * W_;
	__nv_bfloat16* h_W = (__nv_bfloat16*)malloc(hW * 2);
	float* row_f32 = (float*)malloc((size_t)W_ * 4);
	for (uint32_t r = 0; r < H; ++r) {
		uint16_t t0b = ter_raw[2*r], t1b = ter_raw[2*r+1];
		uint32_t tf0 = (uint32_t)t0b << 16, tf1 = (uint32_t)t1b << 16;
		float termin, termax;
		memcpy(&termin, &tf0, 4); memcpy(&termax, &tf1, 4);
		decode_row_cpu(w_comp, row_off[r], row_off[r+1], dec, termin, termax, row_f32);
		for (uint32_t j = 0; j < W_; ++j) h_W[(size_t)r * W_ + j] = __float2bfloat16(row_f32[j]);
	}
	free(row_f32); free(w_comp); free(row_off); free(ter_raw); free(dec);

	// Upload.
	__nv_bfloat16* d_W; CUDA_OK(cudaMalloc(&d_W, hW * 2));
	CUDA_OK(cudaMemcpy(d_W, h_W, hW * 2, cudaMemcpyHostToDevice));
	__nv_bfloat16* d_x; CUDA_OK(cudaMalloc(&d_x, (size_t)W_ * 2));
	__nv_bfloat16* d_y; CUDA_OK(cudaMalloc(&d_y, (size_t)H * 2));

	__nv_bfloat16* h_x = (__nv_bfloat16*)malloc((size_t)W_ * 2);
	for (uint32_t i = 0; i < W_; ++i) {
		uint32_t h = (i * 2654435761u) % 65537u;
		h_x[i] = __float2bfloat16((float)h / 32768.f - 1.f);
	}
	CUDA_OK(cudaMemcpy(d_x, h_x, (size_t)W_ * 2, cudaMemcpyHostToDevice));
	free(h_x); free(h_W);

	int threads = 1024;
	int blocks = (H + (threads / 32) - 1) / (threads / 32);
	size_t shmem = (size_t)W_ * 2;

	for (int i = 0; i < 50; ++i) dense_matvec<<<blocks, threads, shmem>>>(d_W, d_x, d_y, H, W_);
	CUDA_OK(cudaDeviceSynchronize());

	cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
	cudaEventRecord(t0);
	for (int i = 0; i < iters; ++i) dense_matvec<<<blocks, threads, shmem>>>(d_W, d_x, d_y, H, W_);
	cudaEventRecord(t1); CUDA_OK(cudaEventSynchronize(t1));
	float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
	double us = (double)ms * 1e3 / iters;
	size_t hbm = hW * 2 + (size_t)W_ * 2;
	double macs = (double)H * W_;
	printf("[dense-bf16] height=%u width=%u  time/iter=%.2f us  HBM=%.2f GB/s  MACs=%.2f GMAC/s\n",
	       H, W_, us, hbm / (us * 1e-6) / 1e9, macs / (us * 1e-6) / 1e9);
	return 0;
}
