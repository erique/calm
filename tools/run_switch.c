// Full CPU runner for QMoE-compressed SwitchTransformer in calm.
//
// Builds as a second calm binary: ./build/run-switch <model.safetensors> -i "prompt"
//
// Reuses calm's src/tensors.c (safetensors mmap) and src/tokenizer.c
// (SentencePiece BPE scoring). Everything else — encoder, decoder, cross-
// attention, T5 relative-position attention, T5LayerNorm, top-1 MoE routing
// with QMoE-compressed expert matmul, KV caching — is here.
//
// CPU only. Activations are fp32; non-expert weights are bf16; experts are
// decoded on demand via the QMoE dictionary codec.

#define _GNU_SOURCE
#include <assert.h>
#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../src/tensors.h"
#include "../src/tokenizer.h"

// ---------- bf16 helpers ----------

static inline float bf16_to_f32(uint16_t bits) {
	uint32_t f = (uint32_t)bits << 16;
	float out;
	memcpy(&out, &f, 4);
	return out;
}

// Round fp32 → bf16 → fp32 (truncation, matching HF's torch.bfloat16 semantics).
// We apply this after every matmul output and residual add so intermediates
// follow HF's bf16-storage regime — otherwise fp32 accumulator differences
// compound through MoE routing's argmax and flip expert selection at edges.
static inline float bf16_round(float x) {
	uint32_t bits;
	memcpy(&bits, &x, 4);
	// round-to-nearest-even (matches PyTorch's bf16 cast)
	uint32_t rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
	float out;
	memcpy(&out, &rounded, 4);
	return out;
}

static inline void bf16_round_inplace(float* x, size_t n) {
	for (size_t i = 0; i < n; ++i) x[i] = bf16_round(x[i]);
}

// ---------- QMoE codec (C port, threaded matvec) ----------

static void qmoe_decode_row(
    const uint16_t* w_comp, int lo, int hi, const int32_t* dec,
    float termin, float termax, float* out)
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

static void qmoe_matvec(
    const uint16_t* w_comp, const int32_t* row_off,
    const uint16_t* ter_minmax, const int32_t* dec,
    const float* x, float* y, int height, int width)
{
	#pragma omp parallel
	{
		float* scratch = (float*)aligned_alloc(64, ((size_t)width * 4 + 63) & ~63ULL);
		#pragma omp for schedule(static)
		for (int r = 0; r < height; ++r) {
			float termin = bf16_to_f32(ter_minmax[2 * r + 0]);
			float termax = bf16_to_f32(ter_minmax[2 * r + 1]);
			qmoe_decode_row(w_comp, row_off[r], row_off[r + 1], dec, termin, termax, scratch);
			float acc = 0.f;
			for (int j = 0; j < width; ++j) acc += scratch[j] * x[j];
			y[r] = bf16_round(acc);
		}
		free(scratch);
	}
}

// ---------- dense bf16 matmul ----------

static void matvec_bf16(const uint16_t* W, const float* x, float* y, int height, int width) {
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < height; ++r) {
		float acc = 0.f;
		const uint16_t* Wr = W + (size_t)r * width;
		for (int j = 0; j < width; ++j) acc += bf16_to_f32(Wr[j]) * x[j];
		// Round to bf16 to match HF's storage precision — without this, fp32
		// accumulator drift flips MoE routing argmax at edges.
		y[r] = bf16_round(acc);
	}
}

// fp32 matvec used only for the MoE router. HF's SwitchTransformersTop1Router
// calls `self._cast_classifier()` to run the router in fp32 regardless of the
// model's dtype — the Switch paper recommends this for routing stability and
// HF follows it. If we bf16-round here, argmax flips at close top-2 edges.
static void matvec_bf16_router(const uint16_t* W, const float* x, float* y, int height, int width) {
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < height; ++r) {
		float acc = 0.f;
		const uint16_t* Wr = W + (size_t)r * width;
		for (int j = 0; j < width; ++j) acc += bf16_to_f32(Wr[j]) * x[j];
		y[r] = acc;  // no bf16 round — router stays fp32
	}
}

static void matmul_bf16(const uint16_t* W, const float* X, float* Y,
                         int n_tokens, int height, int width) {
	for (int t = 0; t < n_tokens; ++t)
		matvec_bf16(W, X + (size_t)t * width, Y + (size_t)t * height, height, width);
}

// ---------- T5LayerNorm ----------

static void t5_layernorm(float* y, const float* x, const float* scale, int dim, float eps) {
	float ss = 0.f;
	for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
	float inv = 1.0f / sqrtf(ss / dim + eps);
	for (int i = 0; i < dim; ++i) y[i] = bf16_round(x[i] * inv * scale[i]);
}

// Unpack bf16 weight tensor into fp32.
static float* unpack_bf16(const uint16_t* src, size_t n) {
	float* out = (float*)aligned_alloc(64, ((n * 4 + 63) & ~63ULL));
	for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
	return out;
}

// ---------- T5 relative position bias ----------

static int t5_rel_bucket(int rel, int bidirectional, int num_buckets, int max_distance) {
	int n = -rel;
	int ret = 0;
	if (bidirectional) {
		num_buckets /= 2;
		if (n > 0) ret += num_buckets;
		n = n < 0 ? -n : n;
	} else {
		n = n < 0 ? 0 : n;
	}
	int max_exact = num_buckets / 2;
	int is_small = n < max_exact;
	int val_if_large = max_exact + (int)(
	    logf((float)n / (float)max_exact) / logf((float)max_distance / (float)max_exact)
	    * (float)(num_buckets - max_exact)
	);
	if (val_if_large >= num_buckets) val_if_large = num_buckets - 1;
	return ret + (is_small ? n : val_if_large);
}

static void t5_rel_bias(
    float* bias, const float* table,
    int q_len, int k_len, int n_heads,
    int num_buckets, int max_distance, int bidirectional, int q_offset)
{
	for (int q = 0; q < q_len; ++q) {
		for (int k = 0; k < k_len; ++k) {
			int bucket = t5_rel_bucket(k - (q + q_offset), bidirectional, num_buckets, max_distance);
			for (int h = 0; h < n_heads; ++h)
				bias[(q * k_len + k) * n_heads + h] = table[bucket * n_heads + h];
		}
	}
}

// ---------- attention ----------

static void attention(
    float* out,
    const float* Q, const float* K, const float* V, const float* bias,
    int q_len, int k_len, int n_heads, int head_dim, int causal, int q_offset)
{
	float scale = 1.0f / sqrtf((float)head_dim);
	#pragma omp parallel for collapse(2) schedule(static)
	for (int q = 0; q < q_len; ++q) {
		for (int h = 0; h < n_heads; ++h) {
			float* o = out + (q * n_heads + h) * head_dim;
			float scores[8192];  // cap; kv-cache grows linearly
			if (k_len > 8192) { fprintf(stderr, "k_len too large\n"); exit(1); }
			const float* Qh = Q + (q * n_heads + h) * head_dim;
			float smax = -FLT_MAX;
			for (int k = 0; k < k_len; ++k) {
				if (causal && k > q + q_offset) { scores[k] = -1e30f; continue; }
				const float* Kh = K + (k * n_heads + h) * head_dim;
				float s = 0.f;
				for (int d = 0; d < head_dim; ++d) s += Qh[d] * Kh[d];
				s = bf16_round(s);            // Q·K is a bf16 matmul output in HF
				s *= scale;
				if (bias) s += bias[(q * k_len + k) * n_heads + h];
				scores[k] = bf16_round(s);    // score cast back to bf16 before softmax
				if (scores[k] > smax) smax = scores[k];
			}
			float sum = 0.f;
			for (int k = 0; k < k_len; ++k) { scores[k] = expf(scores[k] - smax); sum += scores[k]; }
			float inv = 1.f / sum;
			for (int d = 0; d < head_dim; ++d) o[d] = 0.f;
			for (int k = 0; k < k_len; ++k) {
				float w = scores[k] * inv;
				const float* Vh = V + (k * n_heads + h) * head_dim;
				for (int d = 0; d < head_dim; ++d) o[d] += w * Vh[d];
			}
			for (int d = 0; d < head_dim; ++d) o[d] = bf16_round(o[d]);
		}
	}
}

// ---------- Switch model ----------

struct SwitchConfig {
	int dim, hidden_dim, head_dim, n_heads;
	int n_enc_layers, n_dec_layers;
	int enc_sparse_step, dec_sparse_step;
	int is_full_sparse;
	int n_experts;
	int rel_attn_num_buckets, rel_attn_max_distance;
	float norm_eps;
	int vocab_size;
	int eos_token_id, pad_token_id;
	int max_seq_len;  // KV cap for the decoder
};

static void read_config(struct Tensors* t, struct SwitchConfig* c) {
	c->dim = atoi(tensors_metadata(t, "dim"));
	c->hidden_dim = atoi(tensors_metadata(t, "hidden_dim"));
	c->head_dim = atoi(tensors_metadata(t, "head_dim"));
	c->n_heads = atoi(tensors_metadata(t, "n_heads"));
	c->n_enc_layers = atoi(tensors_metadata(t, "n_enc_layers"));
	c->n_dec_layers = atoi(tensors_metadata(t, "n_dec_layers"));
	c->enc_sparse_step = atoi(tensors_metadata(t, "enc_sparse_step"));
	c->dec_sparse_step = atoi(tensors_metadata(t, "dec_sparse_step"));
	c->is_full_sparse = atoi(tensors_metadata(t, "is_full_sparse"));
	c->n_experts = atoi(tensors_metadata(t, "n_experts"));
	c->rel_attn_num_buckets = atoi(tensors_metadata(t, "rel_attn_num_buckets"));
	c->rel_attn_max_distance = atoi(tensors_metadata(t, "rel_attn_max_distance"));
	c->norm_eps = atof(tensors_metadata(t, "norm_eps"));
	c->vocab_size = atoi(tensors_metadata(t, "vocab_size"));
	c->eos_token_id = atoi(tensors_metadata(t, "eos_token_id"));
	c->pad_token_id = atoi(tensors_metadata(t, "pad_token_id"));
	c->max_seq_len = 512;
}

static int is_sparse_block(const struct SwitchConfig* c, int stack_is_enc, int block) {
	if (c->is_full_sparse) return 1;
	int step = stack_is_enc ? c->enc_sparse_step : c->dec_sparse_step;
	if (step == 0) return 0;
	return ((block + 1) % step) == 0;
}

static struct Tensor* req_tensor(struct Tensors* t, const char* name, int layer) {
	struct Tensor* tt = tensors_find(t, name, layer);
	if (!tt) { fprintf(stderr, "missing: %s (layer=%d)\n", name, layer); exit(1); }
	return tt;
}
static const uint16_t* req_bf16(struct Tensors* t, const char* name, int layer) {
	struct Tensor* tt = req_tensor(t, name, layer);
	if (tt->dtype != dt_bf16) { fprintf(stderr, "not bf16: %s\n", name); exit(1); }
	return (const uint16_t*)tt->data;
}

// Expert matmul via QMoE codec.
static void expert_qmoe_matvec(
    struct Tensors* t, const int32_t* dec_lut,
    int enc_stack, int block, const char* side,
    int expert, int height, int width,
    const float* x, float* y)
{
	char n_comp[128], n_off[128], n_ter[128], n_wco[128];
	const char* stack = enc_stack ? "enc" : "dec";
	snprintf(n_comp, sizeof(n_comp), "model.%s.%%d.moe.%s.w_comp", stack, side);
	snprintf(n_off,  sizeof(n_off),  "model.%s.%%d.moe.%s.row_off", stack, side);
	snprintf(n_ter,  sizeof(n_ter),  "model.%s.%%d.moe.%s.ter_minmax", stack, side);
	snprintf(n_wco,  sizeof(n_wco),  "model.%s.%%d.moe.%s.w_comp_off", stack, side);

	struct Tensor* t_comp = req_tensor(t, n_comp, block);
	struct Tensor* t_off  = req_tensor(t, n_off,  block);
	struct Tensor* t_ter  = req_tensor(t, n_ter,  block);
	struct Tensor* t_wco  = req_tensor(t, n_wco,  block);

	const int32_t*  off_table = (const int32_t*)t_wco->data;
	const uint16_t* w_comp = (const uint16_t*)t_comp->data + off_table[expert];
	const int32_t*  row_off = (const int32_t*)t_off->data + (size_t)expert * (height + 1);
	const uint16_t* ter_minmax = (const uint16_t*)t_ter->data + (size_t)expert * 2 * height;

	qmoe_matvec(w_comp, row_off, ter_minmax, dec_lut, x, y, height, width);
}

// Dense MLP (non-sparse block) FFN: wo(ReLU(wi(x)))
static void dense_ffn(struct Tensors* t, int enc_stack, int block, int n_tokens,
                      int dim, int hidden_dim, const float* xb, float* out)
{
	char nw_wi[64], nw_wo[64];
	const char* stack = enc_stack ? "enc" : "dec";
	snprintf(nw_wi, sizeof(nw_wi), "model.%s.%%d.mlp.wi.weight", stack);
	snprintf(nw_wo, sizeof(nw_wo), "model.%s.%%d.mlp.wo.weight", stack);
	const uint16_t* wi = req_bf16(t, nw_wi, block);
	const uint16_t* wo = req_bf16(t, nw_wo, block);
	for (int i = 0; i < n_tokens; ++i) {
		float* inter = aligned_alloc(64, hidden_dim * sizeof(float));
		matvec_bf16(wi, xb + (size_t)i * dim, inter, hidden_dim, dim);
		for (int k = 0; k < hidden_dim; ++k) if (inter[k] < 0) inter[k] = 0.f;
		matvec_bf16(wo, inter, out + (size_t)i * dim, dim, hidden_dim);
		free(inter);
	}
}

// MoE FFN: router → top-1 expert → wi/wo through our codec.
static void moe_ffn(struct Tensors* t, const int32_t* dec_lut,
                    int enc_stack, int block, int n_tokens,
                    int dim, int hidden_dim, int n_experts,
                    const float* xb, float* out)
{
	char nw_gate[64];
	const char* stack = enc_stack ? "enc" : "dec";
	snprintf(nw_gate, sizeof(nw_gate), "model.%s.%%d.moegate.weight", stack);
	const uint16_t* mg = req_bf16(t, nw_gate, block);

	for (int tok = 0; tok < n_tokens; ++tok) {
		float* logits = aligned_alloc(64, n_experts * sizeof(float));
		matvec_bf16_router(mg, xb + (size_t)tok * dim, logits, n_experts, dim);
		int best = 0; float bs = logits[0];
		for (int e = 1; e < n_experts; ++e) if (logits[e] > bs) { bs = logits[e]; best = e; }
		float mv = logits[0];
		for (int e = 1; e < n_experts; ++e) if (logits[e] > mv) mv = logits[e];
		float sum = 0.f;
		for (int e = 0; e < n_experts; ++e) sum += expf(logits[e] - mv);
		float prob = expf(logits[best] - mv) / sum;
		free(logits);

		float* inter = aligned_alloc(64, hidden_dim * sizeof(float));
		expert_qmoe_matvec(t, dec_lut, enc_stack, block, "wi", best,
		                   hidden_dim, dim, xb + (size_t)tok * dim, inter);
		for (int k = 0; k < hidden_dim; ++k) if (inter[k] < 0) inter[k] = 0.f;
		float* o = out + (size_t)tok * dim;
		expert_qmoe_matvec(t, dec_lut, enc_stack, block, "wo", best,
		                   dim, hidden_dim, inter, o);
		for (int k = 0; k < dim; ++k) o[k] *= prob;
		free(inter);
	}
}

// Encoder block: pre-attn norm → self-attn (bidirectional) → residual → pre-FFN norm → FFN → residual
static void encoder_block(
    float* hidden, int n_tokens,
    const struct SwitchConfig* c, struct Tensors* t, int32_t* dec_lut,
    int block, const float* rel_bias)
{
	int dim = c->dim, n_h = c->n_heads, hd = c->head_dim;
	int qkv_dim = n_h * hd;

	float* xb = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	const uint16_t* w_an = req_bf16(t, "model.enc.%d.attn_norm.weight", block);
	float* an = unpack_bf16(w_an, dim);
	for (int i = 0; i < n_tokens; ++i)
		t5_layernorm(xb + (size_t)i * dim, hidden + (size_t)i * dim, an, dim, c->norm_eps);
	free(an);

	const uint16_t* w_q = req_bf16(t, "model.enc.%d.attn.wq.weight", block);
	const uint16_t* w_k = req_bf16(t, "model.enc.%d.attn.wk.weight", block);
	const uint16_t* w_v = req_bf16(t, "model.enc.%d.attn.wv.weight", block);
	const uint16_t* w_o = req_bf16(t, "model.enc.%d.attn.wo.weight", block);
	float* Q = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	float* K = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	float* V = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	matmul_bf16(w_q, xb, Q, n_tokens, qkv_dim, dim);
	matmul_bf16(w_k, xb, K, n_tokens, qkv_dim, dim);
	matmul_bf16(w_v, xb, V, n_tokens, qkv_dim, dim);
	float* ao = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	attention(ao, Q, K, V, rel_bias, n_tokens, n_tokens, n_h, hd, 0, 0);
	free(Q); free(K); free(V);
	float* proj = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	matmul_bf16(w_o, ao, proj, n_tokens, dim, qkv_dim);
	free(ao);
	for (size_t i = 0; i < (size_t)n_tokens * dim; ++i) hidden[i] = bf16_round(hidden[i] + proj[i]);
	free(proj);

	const uint16_t* w_fn = req_bf16(t, "model.enc.%d.ffn_norm.weight", block);
	float* fn = unpack_bf16(w_fn, dim);
	for (int i = 0; i < n_tokens; ++i)
		t5_layernorm(xb + (size_t)i * dim, hidden + (size_t)i * dim, fn, dim, c->norm_eps);
	free(fn);

	float* ffn = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	memset(ffn, 0, (size_t)n_tokens * dim * sizeof(float));
	if (is_sparse_block(c, 1, block))
		moe_ffn(t, dec_lut, 1, block, n_tokens, dim, c->hidden_dim, c->n_experts, xb, ffn);
	else
		dense_ffn(t, 1, block, n_tokens, dim, c->hidden_dim, xb, ffn);

	for (size_t i = 0; i < (size_t)n_tokens * dim; ++i) hidden[i] = bf16_round(hidden[i] + ffn[i]);
	free(ffn); free(xb);
}

// ---------- Decoder with KV cache ----------
//
// Per-layer KV cache: self-attn K,V (grows with pos), cross-attn K,V (computed once, frozen).
// cross K/V depend only on encoder output, so we compute them once after encoder.

struct DecCache {
	// Each [n_layers, max_seq_len, n_heads, head_dim] for self-attn
	float* self_k;
	float* self_v;
	int pos;
	// [n_layers, enc_len, n_heads, head_dim] cross K/V, precomputed
	float* cross_k;
	float* cross_v;
	int enc_len;
};

static struct DecCache* alloc_cache(const struct SwitchConfig* c, int enc_len) {
	struct DecCache* dc = (struct DecCache*)calloc(1, sizeof(*dc));
	int qkv = c->n_heads * c->head_dim;
	dc->self_k = (float*)aligned_alloc(64, (size_t)c->n_dec_layers * c->max_seq_len * qkv * sizeof(float));
	dc->self_v = (float*)aligned_alloc(64, (size_t)c->n_dec_layers * c->max_seq_len * qkv * sizeof(float));
	dc->cross_k = (float*)aligned_alloc(64, (size_t)c->n_dec_layers * enc_len * qkv * sizeof(float));
	dc->cross_v = (float*)aligned_alloc(64, (size_t)c->n_dec_layers * enc_len * qkv * sizeof(float));
	dc->pos = 0;
	dc->enc_len = enc_len;
	return dc;
}

static void free_cache(struct DecCache* dc) {
	free(dc->self_k); free(dc->self_v); free(dc->cross_k); free(dc->cross_v); free(dc);
}

// Precompute cross-attn K and V for all decoder blocks (once per encoder pass).
static void precompute_cross_kv(
    const float* enc_h, int enc_len,
    const struct SwitchConfig* c, struct Tensors* t, struct DecCache* dc)
{
	int dim = c->dim, qkv = c->n_heads * c->head_dim;
	// HF Switch runs cross-attn on the LAYER-NORMED encoder output — but actually
	// cross_attn_norm is applied to the DECODER hidden, not the encoder. Cross K/V
	// are computed from the raw encoder final output. No extra norm here.
	for (int b = 0; b < c->n_dec_layers; ++b) {
		const uint16_t* w_k = req_bf16(t, "model.dec.%d.cross_attn.wk.weight", b);
		const uint16_t* w_v = req_bf16(t, "model.dec.%d.cross_attn.wv.weight", b);
		float* K = dc->cross_k + (size_t)b * enc_len * qkv;
		float* V = dc->cross_v + (size_t)b * enc_len * qkv;
		matmul_bf16(w_k, enc_h, K, enc_len, qkv, dim);
		matmul_bf16(w_v, enc_h, V, enc_len, qkv, dim);
	}
}

// One autoregressive decoder step. Takes a single token, returns logits[vocab_size].
static float* decoder_step(
    int token, const struct SwitchConfig* c, struct Tensors* t, int32_t* dec_lut,
    struct DecCache* dc,
    const uint16_t* embed_table, const float* rel_bias_table,
    float* out_logits)
{
	int dim = c->dim, n_h = c->n_heads, hd = c->head_dim;
	int qkv = n_h * hd;
	int pos = dc->pos;
	if (pos >= c->max_seq_len) { fprintf(stderr, "max_seq_len reached\n"); exit(1); }

	// Embed the decoder token
	float* x = aligned_alloc(64, dim * sizeof(float));
	for (int d = 0; d < dim; ++d)
		x[d] = bf16_to_f32(embed_table[(size_t)token * dim + d]);

	for (int b = 0; b < c->n_dec_layers; ++b) {
		// --- self-attention ---
		const uint16_t* w_an = req_bf16(t, "model.dec.%d.attn_norm.weight", b);
		float* an = unpack_bf16(w_an, dim);
		float* xb = aligned_alloc(64, dim * sizeof(float));
		t5_layernorm(xb, x, an, dim, c->norm_eps);
		free(an);

		const uint16_t* w_q = req_bf16(t, "model.dec.%d.attn.wq.weight", b);
		const uint16_t* w_k = req_bf16(t, "model.dec.%d.attn.wk.weight", b);
		const uint16_t* w_v = req_bf16(t, "model.dec.%d.attn.wv.weight", b);
		const uint16_t* w_o = req_bf16(t, "model.dec.%d.attn.wo.weight", b);

		float* q = aligned_alloc(64, qkv * sizeof(float));
		float* k = aligned_alloc(64, qkv * sizeof(float));
		float* v = aligned_alloc(64, qkv * sizeof(float));
		matvec_bf16(w_q, xb, q, qkv, dim);
		matvec_bf16(w_k, xb, k, qkv, dim);
		matvec_bf16(w_v, xb, v, qkv, dim);

		// Append to self-attn KV cache
		float* Kcache = dc->self_k + (size_t)b * c->max_seq_len * qkv;
		float* Vcache = dc->self_v + (size_t)b * c->max_seq_len * qkv;
		memcpy(Kcache + (size_t)pos * qkv, k, qkv * sizeof(float));
		memcpy(Vcache + (size_t)pos * qkv, v, qkv * sizeof(float));
		free(k); free(v);

		// Compute rel-bias for this decoder position against [0..pos]
		int k_len = pos + 1;
		float* rbias = aligned_alloc(64, (size_t)k_len * n_h * sizeof(float));
		t5_rel_bias(rbias, rel_bias_table, 1, k_len, n_h,
		            c->rel_attn_num_buckets, c->rel_attn_max_distance, 0, pos);

		float* ao = aligned_alloc(64, qkv * sizeof(float));
		attention(ao, q, Kcache, Vcache, rbias, 1, k_len, n_h, hd, 1, pos);
		free(q); free(rbias);

		float* proj = aligned_alloc(64, dim * sizeof(float));
		matvec_bf16(w_o, ao, proj, dim, qkv);
		free(ao);
		for (int i = 0; i < dim; ++i) x[i] = bf16_round(x[i] + proj[i]);
		free(proj);

		// --- cross-attention ---
		const uint16_t* w_cn = req_bf16(t, "model.dec.%d.cross_attn_norm.weight", b);
		float* cn = unpack_bf16(w_cn, dim);
		t5_layernorm(xb, x, cn, dim, c->norm_eps);
		free(cn);

		const uint16_t* w_cq = req_bf16(t, "model.dec.%d.cross_attn.wq.weight", b);
		const uint16_t* w_co = req_bf16(t, "model.dec.%d.cross_attn.wo.weight", b);
		float* cq = aligned_alloc(64, qkv * sizeof(float));
		matvec_bf16(w_cq, xb, cq, qkv, dim);
		float* cK = dc->cross_k + (size_t)b * dc->enc_len * qkv;
		float* cV = dc->cross_v + (size_t)b * dc->enc_len * qkv;
		float* catt = aligned_alloc(64, qkv * sizeof(float));
		attention(catt, cq, cK, cV, NULL, 1, dc->enc_len, n_h, hd, 0, 0);
		free(cq);
		float* cproj = aligned_alloc(64, dim * sizeof(float));
		matvec_bf16(w_co, catt, cproj, dim, qkv);
		free(catt);
		for (int i = 0; i < dim; ++i) x[i] = bf16_round(x[i] + cproj[i]);
		free(cproj);

		// --- FFN / MoE ---
		const uint16_t* w_fn = req_bf16(t, "model.dec.%d.ffn_norm.weight", b);
		float* fn = unpack_bf16(w_fn, dim);
		t5_layernorm(xb, x, fn, dim, c->norm_eps);
		free(fn);

		float* fo = aligned_alloc(64, dim * sizeof(float));
		memset(fo, 0, dim * sizeof(float));
		if (is_sparse_block(c, 0, b))
			moe_ffn(t, dec_lut, 0, b, 1, dim, c->hidden_dim, c->n_experts, xb, fo);
		else
			dense_ffn(t, 0, b, 1, dim, c->hidden_dim, xb, fo);
		for (int i = 0; i < dim; ++i) x[i] = bf16_round(x[i] + fo[i]);
		free(fo); free(xb);
	}

	// Final decoder norm
	const uint16_t* w_df = req_bf16(t, "model.dec.final_norm.weight", 0);
	float* df = unpack_bf16(w_df, dim);
	float* xn = aligned_alloc(64, dim * sizeof(float));
	t5_layernorm(xn, x, df, dim, c->norm_eps);
	free(df); free(x);

	// Scale for tied embedding (T5 divides by sqrt(dim))
	float scale = 1.0f / sqrtf((float)dim);
	for (int i = 0; i < dim; ++i) xn[i] *= scale;

	// LM head
	const uint16_t* head = req_bf16(t, "model.output.weight", 0);
	matvec_bf16_router(head, xn, out_logits, c->vocab_size, dim);  // fp32 logits for cleaner argmax
	free(xn);

	dc->pos = pos + 1;
	return out_logits;
}

// ---------- driver ----------

static long ms_now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec * 1000L + t.tv_nsec / 1000000;
}

int main(int argc, char** argv) {
	const char* model_path = NULL;
	const char* prompt = "translate English to German: Hello";
	const char* tokens_csv = NULL;
	int max_new_tokens = 16;
	for (int i = 1; i < argc; ++i) {
		if (!strcmp(argv[i], "-i") && i + 1 < argc) prompt = argv[++i];
		else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_new_tokens = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_csv = argv[++i];
		else if (!model_path) model_path = argv[i];
	}
	if (!model_path) {
		fprintf(stderr, "usage: %s model.safetensors [-i \"prompt\" | --tokens N,N,…] [-n N]\n"
		                "       calm's tokenizer is BPE; T5 uses SentencePiece unigram which\n"
		                "       isn't compatible. Use --tokens with IDs pre-tokenized via:\n"
		                "         python3 -c 'import transformers;t=transformers.T5Tokenizer.from_pretrained(\".../switch-base-128\"); import sys; ids=t(sys.argv[1],return_tensors=\"pt\").input_ids[0].tolist(); print(\",\".join(str(i) for i in ids))' \"your prompt\"\n",
		                argv[0]);
		return 1;
	}

	struct Tensors tensors = {0};
	if (tensors_open(&tensors, model_path) != 0) {
		fprintf(stderr, "failed to open %s\n", model_path); return 1;
	}
	struct SwitchConfig c;
	read_config(&tensors, &c);
	fprintf(stderr, "arch=%s dtype=%s dim=%d hidden=%d n_enc=%d n_dec=%d experts=%d vocab=%d\n",
	        tensors_metadata(&tensors, "arch"), tensors_metadata(&tensors, "dtype"),
	        c.dim, c.hidden_dim, c.n_enc_layers, c.n_dec_layers, c.n_experts, c.vocab_size);

	// Tokenizer from embedded tokens+scores
	struct Tensor* tok_tt = req_tensor(&tensors, "tokenizer.tokens", 0);
	struct Tensor* scr_tt = req_tensor(&tensors, "tokenizer.scores", 0);
	struct Tokenizer tok;
	tokenizer_init(&tok, (char*)tok_tt->data, (float*)scr_tt->data,
	               -1, c.eos_token_id, c.vocab_size, tok_tt->shape[0]);

	// Encode prompt — prefer pre-tokenized IDs (calm's BPE tokenizer doesn't
	// match T5 SentencePiece unigram).
	int* tokens = NULL; int n_prompt = 0;
	if (tokens_csv) {
		int cap = 32;
		tokens = (int*)malloc(cap * sizeof(int));
		const char* p = tokens_csv;
		while (*p) {
			int x = atoi(p);
			if (n_prompt >= cap) { cap *= 2; tokens = (int*)realloc(tokens, cap * sizeof(int)); }
			tokens[n_prompt++] = x;
			while (*p && *p != ',') ++p;
			if (*p == ',') ++p;
		}
	} else {
		tokens = (int*)malloc(tokenizer_bound((int)strlen(prompt)) * sizeof(int));
		n_prompt = tokenizer_encode(&tok, (char*)prompt, 0, tokens);
		// T5 expects </s> (eos) at end
		if (n_prompt == 0 || tokens[n_prompt - 1] != c.eos_token_id)
			tokens[n_prompt++] = c.eos_token_id;
	}
	fprintf(stderr, "[prompt] %d tokens: ", n_prompt);
	for (int i = 0; i < n_prompt && i < 16; ++i) fprintf(stderr, "%d ", tokens[i]);
	fprintf(stderr, "%s\n", n_prompt > 16 ? "..." : "");

	int32_t* dec_lut = (int32_t*)req_tensor(&tensors, "qmoe.dec", 0)->data;
	const uint16_t* embed = req_bf16(&tensors, "model.embed.weight", 0);

	// Encoder pass
	long t0 = ms_now();
	float* enc_h = aligned_alloc(64, (size_t)n_prompt * c.dim * sizeof(float));
	for (int t = 0; t < n_prompt; ++t)
		for (int d = 0; d < c.dim; ++d)
			enc_h[t * c.dim + d] = bf16_to_f32(embed[(size_t)tokens[t] * c.dim + d]);

	const uint16_t* rab_enc = req_bf16(&tensors, "model.enc.rel_attn_bias.weight", 0);
	float* rab_enc_f = unpack_bf16(rab_enc, c.rel_attn_num_buckets * c.n_heads);
	float* enc_bias = aligned_alloc(64, (size_t)n_prompt * n_prompt * c.n_heads * sizeof(float));
	t5_rel_bias(enc_bias, rab_enc_f, n_prompt, n_prompt, c.n_heads,
	            c.rel_attn_num_buckets, c.rel_attn_max_distance, 1, 0);
	free(rab_enc_f);

	for (int b = 0; b < c.n_enc_layers; ++b)
		encoder_block(enc_h, n_prompt, &c, &tensors, dec_lut, b, enc_bias);
	free(enc_bias);

	const uint16_t* w_ef = req_bf16(&tensors, "model.enc.final_norm.weight", 0);
	float* ef = unpack_bf16(w_ef, c.dim);
	for (int i = 0; i < n_prompt; ++i) {
		float tmp[c.dim];
		t5_layernorm(tmp, enc_h + (size_t)i * c.dim, ef, c.dim, c.norm_eps);
		memcpy(enc_h + (size_t)i * c.dim, tmp, c.dim * sizeof(float));
	}
	free(ef);
	long t_enc = ms_now() - t0;
	fprintf(stderr, "[enc] %d tokens in %ld ms\n", n_prompt, t_enc);

	// Alloc decoder cache + cross KV
	struct DecCache* dc = alloc_cache(&c, n_prompt);
	precompute_cross_kv(enc_h, n_prompt, &c, &tensors, dc);
	free(enc_h);

	// Decoder rel-bias table (unidirectional)
	const uint16_t* rab_dec = req_bf16(&tensors, "model.dec.rel_attn_bias.weight", 0);
	float* rab_dec_f = unpack_bf16(rab_dec, c.rel_attn_num_buckets * c.n_heads);

	// Autoregressive loop
	long t_dec = ms_now();
	float* logits = aligned_alloc(64, c.vocab_size * sizeof(float));
	int prev = -1;
	int cur = c.pad_token_id;   // decoder_start_token_id for T5 = pad (0)
	for (int step = 0; step < max_new_tokens; ++step) {
		decoder_step(cur, &c, &tensors, dec_lut, dc, embed, rab_dec_f, logits);
		int best = 0; float bs = logits[0];
		for (int v = 1; v < c.vocab_size; ++v) if (logits[v] > bs) { bs = logits[v]; best = v; }
		char* piece = tokenizer_decode(&tok, prev, best);
		printf("%s", piece); fflush(stdout);
		if (getenv("SWITCH_TRACE")) fprintf(stderr, "[step %d] %d -> %d logit=%.3f\n", step, cur, best, bs);
		prev = cur; cur = best;
		if (cur == c.eos_token_id) break;
	}
	printf("\n");
	long t_dec_tot = ms_now() - t_dec;
	fprintf(stderr, "[dec] %d steps in %ld ms (%.2f tok/s)\n",
	        dc->pos, t_dec_tot, (double)dc->pos / t_dec_tot * 1000);

	free(logits); free(rab_dec_f);
	free_cache(dc);
	tokenizer_free(&tok);
	tensors_close(&tensors);
	free(tokens);
	return 0;
}
