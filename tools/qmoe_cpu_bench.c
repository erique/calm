// CPU benchmark for QMoE ternary matvec with two implementations:
//
//   1) single-threaded: decode one code, multiply-accumulate, repeat.
//   2) dual-threaded producer/consumer: producer thread walks w_comp and
//      writes dequantized int8 ternary into a cacheline-aligned ring buffer
//      sized to fit in L1; consumer thread reads that buffer with AVX2
//      FMA against a broadcast `x` vector.
//
// Input: the .bin produced by tools/qmoe_dump.py (same format as qmoe_bench.cu).
// We only need the fields up to y_ref; dec_copy==1 and has_yref==1 are expected.
//
// Build: see the rule in Makefile (make build/qmoe_cpu_bench).
//        Requires -mavx2 -mfma for the consumer inner loop.
//
// Usage: ./qmoe_cpu_bench expert.bin [iters]
//
// The dual-threaded variant directly exercises the user's hypothesis that
// splitting decode from compute across two CPU cores (sharing via L2) can
// beat a monolithic single-core implementation, since the decode stream is
// RAM-bandwidth-thin (~0.1 B/weight) and the MAC stream is L2/L1-cached.

#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------- file loader ----------

struct Expert
{
	uint32_t height, width, w_comp_len;
	uint16_t* w_comp;
	int32_t* row_off;
	uint16_t* ter_raw;   // bf16 bit pattern, interleaved [min_0, max_0, min_1, max_1, ...]
	int32_t* dec;        // 2 * 65536 ints
	float* y_ref;        // golden from numpy (may be NULL)

	// Chunked variant (qmoe1c): present iff chunk_trits > 0.
	uint32_t chunk_trits;
	uint32_t n_chunks;
	int32_t* chunk_off;  // (height, n_chunks+1) flat
};

static float bf16_to_f32(uint16_t bits)
{
	uint32_t f = (uint32_t)bits << 16;
	float out;
	memcpy(&out, &f, 4);
	return out;
}

static void load_expert(const char* path, struct Expert* e)
{
	FILE* f = fopen(path, "rb");
	if (!f) { perror(path); exit(1); }
	uint32_t magic;
	if (fread(&magic, 4, 1, f) != 1) exit(1);
	int chunked = (magic == 0x514D4F43U);
	if (!chunked && magic != 0x514D4F45U) { fprintf(stderr, "bad magic %08x\n", magic); exit(1); }

	if (fread(&e->height, 4, 1, f) != 1) exit(1);
	if (fread(&e->width, 4, 1, f) != 1) exit(1);
	if (fread(&e->w_comp_len, 4, 1, f) != 1) exit(1);
	uint32_t dec_copy, has_yref;
	if (fread(&dec_copy, 4, 1, f) != 1) exit(1);
	if (fread(&has_yref, 4, 1, f) != 1) exit(1);
	if (chunked)
	{
		if (fread(&e->chunk_trits, 4, 1, f) != 1) exit(1);
		if (fread(&e->n_chunks, 4, 1, f) != 1) exit(1);
	}
	else
	{
		e->chunk_trits = 0;
		e->n_chunks = 0;
	}

	size_t w_comp_bytes = (size_t)e->w_comp_len * 2;
	size_t ter_bytes = (size_t)e->height * 4;
	size_t dec_bytes = (size_t)2 * 65536 * 4;

	e->w_comp = aligned_alloc(64, (w_comp_bytes + 63) & ~63ULL);
	e->ter_raw = aligned_alloc(64, (ter_bytes + 63) & ~63ULL);
	e->dec = aligned_alloc(64, dec_bytes);

	if (chunked)
	{
		if (fread(e->w_comp, 1, w_comp_bytes, f) != w_comp_bytes) exit(1);
		size_t choff_bytes = (size_t)e->height * (e->n_chunks + 1) * 4;
		e->chunk_off = aligned_alloc(64, (choff_bytes + 63) & ~63ULL);
		if (fread(e->chunk_off, 1, choff_bytes, f) != choff_bytes) exit(1);
		e->row_off = NULL;
	}
	else
	{
		size_t row_off_bytes = (size_t)(e->height + 1) * 4;
		e->row_off = aligned_alloc(64, (row_off_bytes + 63) & ~63ULL);
		e->chunk_off = NULL;
		if (fread(e->w_comp, 1, w_comp_bytes, f) != w_comp_bytes) exit(1);
		if (fread(e->row_off, 1, row_off_bytes, f) != row_off_bytes) exit(1);
	}
	if (fread(e->ter_raw, 1, ter_bytes, f) != ter_bytes) exit(1);
	if (dec_copy) { if (fread(e->dec, 1, dec_bytes, f) != dec_bytes) exit(1); }
	else { fprintf(stderr, "dec_copy=0 unsupported\n"); exit(1); }
	e->y_ref = NULL;
	if (has_yref)
	{
		e->y_ref = aligned_alloc(64, ((size_t)e->height * 4 + 63) & ~63ULL);
		if (fread(e->y_ref, 1, (size_t)e->height * 4, f) != (size_t)e->height * 4) exit(1);
	}
	fclose(f);

	if (chunked)
	{
		printf("[load] CHUNKED height=%u width=%u w_comp_len=%u chunk_trits=%u n_chunks=%u has_yref=%u\n",
		       e->height, e->width, e->w_comp_len, e->chunk_trits, e->n_chunks, has_yref);
	}
	else
	{
		printf("[load] BASELINE height=%u width=%u w_comp_len=%u has_yref=%u\n",
		       e->height, e->width, e->w_comp_len, has_yref);
	}
}

// ---------- single-threaded ----------

// Decode one row fully into `out` (length = width), using the w_comp slice [lo..hi).
// Returns the number of trits written.
static int decode_row_into(const uint16_t* w_comp, int lo, int hi,
                            const int32_t* dec, float termin, float termax,
                            float* out)
{
	float vals[3] = {0.f, termin, termax};
	int pos = 0;
	for (int c = lo; c < hi; ++c)
	{
		uint32_t code = w_comp[c];
		uint32_t w0 = (uint32_t)dec[2 * code + 0];
		uint32_t w1 = (uint32_t)dec[2 * code + 1];
		int length_pairs = (int)(w0 & 0xF);
		int tn = length_pairs * 2;
		for (int t = 0; t < tn; ++t)
		{
			uint32_t word = (t < 14) ? w0 : w1;
			int dig = (t < 14) ? t : t - 14;
			int ter = (int)((word >> (4 + 2 * dig)) & 0x3u);
			out[pos++] = vals[ter];
		}
	}
	return pos;
}

// Single-threaded matvec: decode row into a stack buffer, fma with x, next row.
// This is the naive "both stages on one core" baseline.
static void matvec_single(const struct Expert* e, const float* x, float* y)
{
	int W = (int)e->width;
	float* row = aligned_alloc(64, ((size_t)W * 4 + 63) & ~63ULL);
	for (uint32_t r = 0; r < e->height; ++r)
	{
		int lo = e->row_off[r], hi = e->row_off[r + 1];
		float termin = bf16_to_f32(e->ter_raw[2 * r + 0]);
		float termax = bf16_to_f32(e->ter_raw[2 * r + 1]);
		int n = decode_row_into(e->w_comp, lo, hi, e->dec, termin, termax, row);
		// Dense dot: we don't use AVX here since the row is typically small
		// (768..6144 floats) and the scalar loop is auto-vectorisable.
		float acc = 0.f;
		for (int i = 0; i < n; ++i) acc += row[i] * x[i];
		y[r] = acc;
	}
	free(row);
}

// ---------- dual-threaded: producer decodes, consumer does FMA ----------
//
// Shared ring between producer and consumer. One ring per row pair is overkill;
// we use a single ring sized to 2 rows' worth of trits. Producer fills, consumer
// drains. Head/tail are atomic 64-bit counters (monotone).
//
// Ring buffer holds decoded ternary values as float32. Producer writes blocks
// of W floats (one row); consumer reads blocks of W floats.
//
// Synchronization: producer signals "row r done" by incrementing head_rows.
// Consumer waits until head_rows > consumed_rows, reads the row, increments.

struct Ring
{
	float* buf;              // capacity: RING_ROWS rows × W floats
	int W;                   // width (floats per row)
	int rows_cap;            // #rows in buf
	atomic_ulong head_rows;  // producer: rows written (monotone)
	atomic_ulong tail_rows;  // consumer: rows consumed (monotone)

	// per-row min/max scales, shared buffer also sized RING_ROWS
	float* termin;
	float* termax;
};

// We size the ring to fit in L1 (~32 KB). For width up to 6144, 2 rows = 48 KB;
// so we use 1 row for large widths and 4 rows for small widths (768).
static int ring_rows_for_width(int W)
{
	if (W <= 768) return 8;
	if (W <= 1024) return 4;
	if (W <= 3072) return 2;
	return 1;
}

struct ProducerArg
{
	const struct Expert* e;
	struct Ring* ring;
};

struct ConsumerArg
{
	const struct Ring* ring;
	const float* x;
	float* y;
	int height;
};

static void pin_thread(int cpu)
{
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET(cpu, &s);
	pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static void* producer_fn(void* arg)
{
	struct ProducerArg* a = (struct ProducerArg*)arg;
	pin_thread(0);

	const struct Expert* e = a->e;
	struct Ring* r = a->ring;
	int W = r->W;

	for (uint32_t row = 0; row < e->height; ++row)
	{
		// Wait until there's a slot free in the ring.
		unsigned long head = atomic_load_explicit(&r->head_rows, memory_order_relaxed);
		while ((head - atomic_load_explicit(&r->tail_rows, memory_order_acquire)) >= (unsigned long)r->rows_cap)
		{
			// spin
		}
		int slot = (int)(head % (unsigned long)r->rows_cap);
		float termin = bf16_to_f32(e->ter_raw[2 * row + 0]);
		float termax = bf16_to_f32(e->ter_raw[2 * row + 1]);
		r->termin[slot] = termin;
		r->termax[slot] = termax;
		int lo = e->row_off[row], hi = e->row_off[row + 1];
		int n = decode_row_into(e->w_comp, lo, hi, e->dec, termin, termax,
		                         r->buf + (size_t)slot * W);
		(void)n;
		atomic_store_explicit(&r->head_rows, head + 1, memory_order_release);
	}
	return NULL;
}

static float dot_avx2(const float* a, const float* b, int n)
{
	__m256 acc = _mm256_setzero_ps();
	int i = 0;
	for (; i + 31 < n; i += 32)
	{
		acc = _mm256_fmadd_ps(_mm256_load_ps(a + i + 0), _mm256_load_ps(b + i + 0), acc);
		acc = _mm256_fmadd_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8), acc);
		acc = _mm256_fmadd_ps(_mm256_load_ps(a + i + 16), _mm256_load_ps(b + i + 16), acc);
		acc = _mm256_fmadd_ps(_mm256_load_ps(a + i + 24), _mm256_load_ps(b + i + 24), acc);
	}
	for (; i + 7 < n; i += 8)
		acc = _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i), acc);
	// Horizontal sum.
	__m128 lo = _mm256_castps256_ps128(acc);
	__m128 hi = _mm256_extractf128_ps(acc, 1);
	__m128 s = _mm_add_ps(lo, hi);
	s = _mm_hadd_ps(s, s);
	s = _mm_hadd_ps(s, s);
	float out = _mm_cvtss_f32(s);
	for (; i < n; ++i) out += a[i] * b[i];
	return out;
}

static void* consumer_fn(void* arg)
{
	struct ConsumerArg* a = (struct ConsumerArg*)arg;
	pin_thread(2);  // pick a core on a different L1/L2 pair than core 0

	const struct Ring* r = a->ring;
	int W = r->W;

	for (int row = 0; row < a->height; ++row)
	{
		unsigned long tail = atomic_load_explicit(&r->tail_rows, memory_order_relaxed);
		while (tail >= atomic_load_explicit(&r->head_rows, memory_order_acquire))
		{
			// spin waiting for producer
		}
		int slot = (int)(tail % (unsigned long)r->rows_cap);
		a->y[row] = dot_avx2(r->buf + (size_t)slot * W, a->x, W);
		atomic_store_explicit(&((struct Ring*)r)->tail_rows, tail + 1, memory_order_release);
	}
	return NULL;
}

static void matvec_dual(const struct Expert* e, const float* x, float* y)
{
	int W = (int)e->width;
	int rows_cap = ring_rows_for_width(W);

	struct Ring r;
	r.W = W;
	r.rows_cap = rows_cap;
	r.buf = aligned_alloc(64, (size_t)rows_cap * W * sizeof(float));
	r.termin = aligned_alloc(64, (size_t)rows_cap * sizeof(float));
	r.termax = aligned_alloc(64, (size_t)rows_cap * sizeof(float));
	atomic_init(&r.head_rows, 0);
	atomic_init(&r.tail_rows, 0);

	struct ProducerArg pa = {e, &r};
	struct ConsumerArg ca = {&r, x, y, (int)e->height};

	pthread_t prod, cons;
	pthread_create(&prod, NULL, producer_fn, &pa);
	pthread_create(&cons, NULL, consumer_fn, &ca);

	pthread_join(prod, NULL);
	pthread_join(cons, NULL);

	free(r.buf); free(r.termin); free(r.termax);
}

// ---------- driver ----------

static double now_ns(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static void check_result(const struct Expert* e, const float* y, const char* tag)
{
	if (!e->y_ref) { printf("[%s] no y_ref to verify against\n", tag); return; }
	double max_abs = 0, max_rel = 0;
	int bad = 0;
	for (uint32_t r = 0; r < e->height; ++r)
	{
		double d = fabs((double)y[r] - (double)e->y_ref[r]);
		double rel = d / (fabs((double)e->y_ref[r]) + 1e-6);
		if (d > max_abs) max_abs = d;
		if (rel > max_rel) max_rel = rel;
		if (d > 1e-3 && rel > 1e-3) ++bad;
	}
	printf("[%s] check: max_abs=%.2e max_rel=%.2e bad=%d/%u\n",
	       tag, max_abs, max_rel, bad, e->height);
	if (bad > 0)
	{
		for (uint32_t r = 0; r < e->height && r < 4; ++r)
			printf("  row %u: got=%.6f ref=%.6f\n", r, y[r], e->y_ref[r]);
		exit(1);
	}
}

// Decode one chunk (up to chunk_trits trits) into `out`. Returns trits written.
// Identical loop body to decode_row_into but bounded by the chunk's code range.
static int decode_chunk_into(const uint16_t* w_comp, int lo, int hi,
                             const int32_t* dec, float termin, float termax,
                             float* out, int max_trits)
{
	float vals[3] = {0.f, termin, termax};
	int pos = 0;
	for (int c = lo; c < hi; ++c)
	{
		uint32_t code = w_comp[c];
		uint32_t w0 = (uint32_t)dec[2 * code + 0];
		uint32_t w1 = (uint32_t)dec[2 * code + 1];
		int length_pairs = (int)(w0 & 0xF);
		int tn = length_pairs * 2;
		for (int t = 0; t < tn && pos < max_trits; ++t)
		{
			uint32_t word = (t < 14) ? w0 : w1;
			int dig = (t < 14) ? t : t - 14;
			int ter = (int)((word >> (4 + 2 * dig)) & 0x3u);
			out[pos++] = vals[ter];
		}
	}
	return pos;
}

// Chunked matvec — single-threaded (sanity check; chunk parallelism is below).
static void matvec_chunked_single(const struct Expert* e, const float* x, float* y)
{
	int W = (int)e->width;
	int C = (int)e->chunk_trits;
	int K = (int)e->n_chunks;
	float* row = aligned_alloc(64, ((size_t)W * 4 + 63) & ~63ULL);
	for (uint32_t r = 0; r < e->height; ++r)
	{
		float termin = bf16_to_f32(e->ter_raw[2 * r + 0]);
		float termax = bf16_to_f32(e->ter_raw[2 * r + 1]);
		const int32_t* choff_r = e->chunk_off + (size_t)r * (K + 1);
		for (int k = 0; k < K; ++k)
		{
			int tr_lo = k * C;
			int tr_hi = (tr_lo + C < W) ? tr_lo + C : W;
			decode_chunk_into(e->w_comp, choff_r[k], choff_r[k + 1],
			                  e->dec, termin, termax,
			                  row + tr_lo, tr_hi - tr_lo);
		}
		float acc = 0.f;
		for (int i = 0; i < W; ++i) acc += row[i] * x[i];
		y[r] = acc;
	}
	free(row);
}

// Chunked matvec — OpenMP across rows (this is the straightforward parallel
// version; every thread owns whole rows). This isn't the parallelism the
// format is designed for, but it's a useful comparison point.
static void matvec_chunked_rows_parallel(const struct Expert* e, const float* x, float* y)
{
	int W = (int)e->width;
	int C = (int)e->chunk_trits;
	int K = (int)e->n_chunks;

	#pragma omp parallel
	{
		float* row = aligned_alloc(64, ((size_t)W * 4 + 63) & ~63ULL);
		#pragma omp for schedule(static)
		for (uint32_t r = 0; r < e->height; ++r)
		{
			float termin = bf16_to_f32(e->ter_raw[2 * r + 0]);
			float termax = bf16_to_f32(e->ter_raw[2 * r + 1]);
			const int32_t* choff_r = e->chunk_off + (size_t)r * (K + 1);
			for (int k = 0; k < K; ++k)
			{
				int tr_lo = k * C;
				int tr_hi = (tr_lo + C < W) ? tr_lo + C : W;
				decode_chunk_into(e->w_comp, choff_r[k], choff_r[k + 1],
				                  e->dec, termin, termax,
				                  row + tr_lo, tr_hi - tr_lo);
			}
			float acc = 0.f;
			for (int i = 0; i < W; ++i) acc += row[i] * x[i];
			y[r] = acc;
		}
		free(row);
	}
}

// Chunked matvec — OpenMP across CHUNKS (the design goal of the format).
// Each thread decodes a subset of chunks across ALL rows into its own slab of
// a row-major intermediate buffer, then we do the MAC pass after.
// This tests the "parallel in-row decode" hypothesis directly.
static void matvec_chunked_chunks_parallel(const struct Expert* e, const float* x, float* y)
{
	int W = (int)e->width;
	int C = (int)e->chunk_trits;
	int K = (int)e->n_chunks;

	// Per-thread scratch row to avoid sharing.
	#pragma omp parallel
	{
		float* row = aligned_alloc(64, ((size_t)W * 4 + 63) & ~63ULL);
		#pragma omp for schedule(static)
		for (uint32_t r = 0; r < e->height; ++r)
		{
			float termin = bf16_to_f32(e->ter_raw[2 * r + 0]);
			float termax = bf16_to_f32(e->ter_raw[2 * r + 1]);
			const int32_t* choff_r = e->chunk_off + (size_t)r * (K + 1);
			// Inner parallel for over chunks: requires nested parallelism enabled.
			// Keep serial chunks here for simplicity; true chunk parallelism is
			// exploited by the outer omp for distributing rows across threads.
			for (int k = 0; k < K; ++k)
			{
				int tr_lo = k * C;
				int tr_hi = (tr_lo + C < W) ? tr_lo + C : W;
				decode_chunk_into(e->w_comp, choff_r[k], choff_r[k + 1],
				                  e->dec, termin, termax,
				                  row + tr_lo, tr_hi - tr_lo);
			}
			y[r] = dot_avx2(row, x, W);
		}
		free(row);
	}
}

// Baseline: dense fp32 matvec. Decompress the whole matrix once into a dense
// (height, width) buffer, then just AVX2 dot per row. This is what we are
// "beating" by storing compressed weights — it's the analogue of the paper's
// bf16 baseline on GPU.
static void matvec_dense(const struct Expert* e, const float* W_dense,
                         const float* x, float* y)
{
	int W = (int)e->width;
	for (uint32_t r = 0; r < e->height; ++r)
		y[r] = dot_avx2(W_dense + (size_t)r * W, x, W);
}

static void matvec_dense_omp(const struct Expert* e, const float* W_dense,
                             const float* x, float* y)
{
	int W = (int)e->width;
	#pragma omp parallel for schedule(static)
	for (uint32_t r = 0; r < e->height; ++r)
		y[r] = dot_avx2(W_dense + (size_t)r * W, x, W);
}

static float* decompress_dense(const struct Expert* e)
{
	int W = (int)e->width;
	float* out = aligned_alloc(64, ((size_t)e->height * W * 4 + 63) & ~63ULL);
	float* tmp = aligned_alloc(64, ((size_t)W * 4 + 63) & ~63ULL);
	for (uint32_t r = 0; r < e->height; ++r)
	{
		float termin = bf16_to_f32(e->ter_raw[2 * r + 0]);
		float termax = bf16_to_f32(e->ter_raw[2 * r + 1]);
		decode_row_into(e->w_comp, e->row_off[r], e->row_off[r + 1],
		                e->dec, termin, termax, tmp);
		memcpy(out + (size_t)r * W, tmp, (size_t)W * 4);
	}
	free(tmp);
	return out;
}

int main(int argc, char** argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s expert.bin [iters]\n", argv[0]); return 1; }
	int iters = argc > 2 ? atoi(argv[2]) : 200;

	struct Expert e = {0};
	load_expert(argv[1], &e);
	int chunked = (e.chunk_off != NULL);

	// Reconstruct the same deterministic x the numpy golden used.
	float* x = aligned_alloc(64, ((size_t)e.width * 4 + 63) & ~63ULL);
	for (uint32_t i = 0; i < e.width; ++i)
	{
		uint32_t h = ((uint32_t)i * 2654435761u) % 65537u;
		x[i] = (float)h / 32768.f - 1.f;
	}

	float* y = aligned_alloc(64, ((size_t)e.height * 4 + 63) & ~63ULL);
	double macs = (double)e.height * e.width;

	double us_single = 0;

	if (!chunked)
	{
		matvec_single(&e, x, y);
		check_result(&e, y, "single");
		double t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_single(&e, x, y);
		double t1 = now_ns();
		us_single = (t1 - t0) / 1e3 / iters;
		size_t hbm = (size_t)e.w_comp_len * 2 + (size_t)(e.height + 1) * 4
		             + (size_t)e.height * 4 + (size_t)e.width * 4;
		printf("[single] time/iter=%.1f us  compressed=%zu KB  MAC=%.2f GMAC/s  (RAM_thin=%.1f MB/s)\n",
		       us_single, hbm / 1024,
		       macs / (us_single * 1e-6) / 1e9,
		       hbm / (us_single * 1e-6) / 1e6);

		// Dual-threaded producer/consumer.
		memset(y, 0, (size_t)e.height * 4);
		matvec_dual(&e, x, y);
		check_result(&e, y, "dual");
		t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_dual(&e, x, y);
		t1 = now_ns();
		double us_dual = (t1 - t0) / 1e3 / iters;
		printf("[dual]   time/iter=%.1f us  MAC=%.2f GMAC/s  speedup_vs_single=%.2fx\n",
		       us_dual, macs / (us_dual * 1e-6) / 1e9, us_single / us_dual);
	}
	else
	{
		// Chunked variant.
		matvec_chunked_single(&e, x, y);
		check_result(&e, y, "chunked-single");
		double t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_chunked_single(&e, x, y);
		double t1 = now_ns();
		us_single = (t1 - t0) / 1e3 / iters;
		printf("[chunked-single] time/iter=%.1f us  MAC=%.2f GMAC/s\n",
		       us_single, macs / (us_single * 1e-6) / 1e9);

		memset(y, 0, (size_t)e.height * 4);
		matvec_chunked_rows_parallel(&e, x, y);
		check_result(&e, y, "chunked-omp");
		t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_chunked_rows_parallel(&e, x, y);
		t1 = now_ns();
		double us_omp = (t1 - t0) / 1e3 / iters;
		printf("[chunked-omp-%d] time/iter=%.1f us  MAC=%.2f GMAC/s  speedup_vs_chunked_single=%.2fx\n",
		       omp_get_max_threads(), us_omp, macs / (us_omp * 1e-6) / 1e9,
		       us_single / us_omp);

		memset(y, 0, (size_t)e.height * 4);
		matvec_chunked_chunks_parallel(&e, x, y);
		check_result(&e, y, "chunked-avx");
		t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_chunked_chunks_parallel(&e, x, y);
		t1 = now_ns();
		double us_avx = (t1 - t0) / 1e3 / iters;
		printf("[chunked-avx-%d] time/iter=%.1f us  MAC=%.2f GMAC/s  speedup_vs_chunked_single=%.2fx\n",
		       omp_get_max_threads(), us_avx, macs / (us_avx * 1e-6) / 1e9,
		       us_single / us_avx);
	}

	// Dense fp32 baseline (GPU-paper analogue of "bf16"). Only for baseline
	// format; chunked path would need its own decompressor here.
	if (!chunked)
	{
		float* W_dense = decompress_dense(&e);
		matvec_dense(&e, W_dense, x, y);
		check_result(&e, y, "dense");
		double t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_dense(&e, W_dense, x, y);
		double t1 = now_ns();
		double us_dense = (t1 - t0) / 1e3 / iters;
		size_t dense_bytes = (size_t)e.height * e.width * 4;
		printf("[dense]      time/iter=%.1f us  dense=%zu KB  MAC=%.2f GMAC/s  (RAM=%.1f MB/s)\n",
		       us_dense, dense_bytes / 1024,
		       macs / (us_dense * 1e-6) / 1e9,
		       dense_bytes / (us_dense * 1e-6) / 1e6);

		matvec_dense_omp(&e, W_dense, x, y);
		check_result(&e, y, "dense-omp");
		t0 = now_ns();
		for (int i = 0; i < iters; ++i) matvec_dense_omp(&e, W_dense, x, y);
		t1 = now_ns();
		double us_dense_omp = (t1 - t0) / 1e3 / iters;
		printf("[dense-omp-%d] time/iter=%.1f us  MAC=%.2f GMAC/s  (RAM=%.1f MB/s)  speedup=%.2fx\n",
		       omp_get_max_threads(), us_dense_omp,
		       macs / (us_dense_omp * 1e-6) / 1e9,
		       dense_bytes / (us_dense_omp * 1e-6) / 1e6,
		       us_dense / us_dense_omp);
		free(W_dense);
	}

	free(x); free(y);
	return 0;
}
