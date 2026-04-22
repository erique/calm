// CPU Switch-Transformer forward pass over a calm-QMoE safetensors file.
//
// Takes the .safetensors produced by convert_qmoe.py and a fixed, pre-tokenised
// prompt (via --tokens N,N,N,…). Runs the full encoder + one decoder step
// and prints top-5 logits. No tokenizer, no sampler — this is the correctness
// proof for the C port of Switch, not a chat binary.
//
// Honors calm's `tensors.c` for safetensors I/O. Builds stand-alone with:
//
//   gcc -O3 -march=native -mavx2 -mfma -fopenmp -I../src \
//       -o /tmp/switch_forward tools/switch_forward.c src/tensors.c -lm
//
// Design choices (pragmatic):
//   * bf16 storage for non-expert weights (matches convert_qmoe.py's layout)
//   * fp32 activations throughout
//   * T5LayerNorm (RMSNorm with scale, no bias, no mean-centering)
//   * T5 relative-position attention via the rel_attn_bias lookup table
//   * QMoE ternary dictionary decode for expert matrices (reuses the codec
//     arithmetic from tools/qmoe_codec.py, inlined here in C)
//   * Top-1 expert routing (Switch default)
//   * No KV cache for the decoder — we only do one autoregressive step here
//     to verify correctness against switch_run.py

#define _GNU_SOURCE
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/tensors.h"

// ---------- dtypes ----------

static inline float bf16_to_f32(uint16_t bits) {
	uint32_t f = (uint32_t)bits << 16;
	float out;
	memcpy(&out, &f, 4);
	return out;
}

// ---------- tensors helpers ----------

static const uint16_t* get_bf16(struct Tensors* t, const char* name, int layer, int n_expected) {
	struct Tensor* tt = tensors_find(t, name, layer);
	if (!tt) {
		fprintf(stderr, "missing tensor: %s (layer=%d)\n", name, layer);
		exit(1);
	}
	if (tt->dtype != dt_bf16) {
		fprintf(stderr, "wrong dtype for %s: %d\n", name, (int)tt->dtype);
		exit(1);
	}
	if (n_expected > 0 && (int)(tt->size / 2) != n_expected) {
		fprintf(stderr, "wrong size for %s: %zu bytes, expected %d bf16\n",
		        name, tt->size, n_expected);
		exit(1);
	}
	return (const uint16_t*)tt->data;
}

static struct Tensor* get_tensor(struct Tensors* t, const char* name, int layer) {
	struct Tensor* tt = tensors_find(t, name, layer);
	if (!tt) {
		fprintf(stderr, "missing tensor: %s (layer=%d)\n", name, layer);
		exit(1);
	}
	return tt;
}

// ---------- QMoE codec (C port of qmoe_codec.py) ----------

// Decode one row's worth of compressed codes into dense floats scaled by termin/termax.
// Writes up to `width` trits into `out`.
static void qmoe_decode_row(
    const uint16_t* w_comp, int lo, int hi,
    const int32_t* dec,
    float termin, float termax,
    float* out)
{
	float vals[3] = {0.f, termin, termax};
	int pos = 0;
	for (int c = lo; c < hi; ++c) {
		uint32_t code = w_comp[c];
		uint32_t w0 = (uint32_t)dec[2 * code + 0];
		uint32_t w1 = (uint32_t)dec[2 * code + 1];
		int length_pairs = (int)(w0 & 0xF);
		for (int t = 0; t < 2 * length_pairs; ++t) {
			uint32_t word = (t < 14) ? w0 : w1;
			int dig = (t < 14) ? t : t - 14;
			int ter = (int)((word >> (4 + 2 * dig)) & 0x3u);
			out[pos++] = vals[ter];
		}
	}
}

// Compressed expert matmul: y[height] = W_compressed @ x[width].
static void qmoe_matvec(
    const uint16_t* w_comp, const int32_t* row_off,
    const uint16_t* ter_minmax, const int32_t* dec,
    const float* x, float* y,
    int height, int width)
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
			y[r] = acc;
		}
		free(scratch);
	}
}

// ---------- dense matmul / vector ops ----------

// y = W @ x   where W is bf16 row-major (height, width).
static void matvec_bf16(const uint16_t* W, const float* x, float* y, int height, int width) {
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < height; ++r) {
		float acc = 0.f;
		const uint16_t* Wr = W + (size_t)r * width;
		for (int j = 0; j < width; ++j) acc += bf16_to_f32(Wr[j]) * x[j];
		y[r] = acc;
	}
}

// y = W @ X   where X is fp32 row-major (n_tokens, width).  Output shape (n_tokens, height).
static void matmul_bf16(const uint16_t* W, const float* X, float* Y,
                         int n_tokens, int height, int width) {
	for (int t = 0; t < n_tokens; ++t) {
		matvec_bf16(W, X + (size_t)t * width, Y + (size_t)t * height, height, width);
	}
}

// T5LayerNorm: y[i] = x[i] * scale[i] / sqrt(mean(x^2) + eps)   (no mean-centering, no bias)
static void t5_layernorm(float* y, const float* x, const float* scale, int dim, float eps) {
	float ss = 0.f;
	for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
	float inv = 1.0f / sqrtf(ss / dim + eps);
	for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * scale[i];
}

// Unpack a bf16 weight tensor into a fp32 cached copy (so we don't repeatedly convert).
static float* unpack_bf16(const uint16_t* src, size_t n) {
	float* out = (float*)aligned_alloc(64, ((n * 4 + 63) & ~63ULL));
	for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
	return out;
}

static void matvec_f32(const float* W, const float* x, float* y, int height, int width) {
	#pragma omp parallel for schedule(static)
	for (int r = 0; r < height; ++r) {
		float acc = 0.f;
		const float* Wr = W + (size_t)r * width;
		for (int j = 0; j < width; ++j) acc += Wr[j] * x[j];
		y[r] = acc;
	}
}

// ---------- T5 relative position bias ----------
//
// T5's bucketing: for a (q_pos, k_pos) pair, compute a bucket index in
// [0, num_buckets), then look up the learned bias [num_buckets, n_heads].
// HF's implementation is in `transformers.models.t5.modeling_t5:_relative_position_bucket`.

static int t5_rel_bucket(int rel, int bidirectional, int num_buckets, int max_distance) {
	int n = -rel;                    // k - q  (HF uses relative_position = mem - query)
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

// Compute bias[q_len, k_len, n_heads] from a [num_buckets, n_heads] table.
// Flat layout: bias[(q * k_len + k) * n_heads + h].
static void t5_rel_bias(
    float* bias, const float* table,
    int q_len, int k_len, int n_heads,
    int num_buckets, int max_distance, int bidirectional)
{
	for (int q = 0; q < q_len; ++q) {
		for (int k = 0; k < k_len; ++k) {
			int bucket = t5_rel_bucket(k - q, bidirectional, num_buckets, max_distance);
			for (int h = 0; h < n_heads; ++h) {
				bias[(q * k_len + k) * n_heads + h] = table[bucket * n_heads + h];
			}
		}
	}
}

// ---------- attention ----------
//
// Generic multi-head attention: Q @ K^T + bias → softmax → @ V.
// Q : (q_len, n_heads, head_dim)
// K,V : (k_len, n_heads, head_dim)
// bias : (q_len, k_len, n_heads) or NULL
// mask : "causal" to mask k > q (for decoder self-attn), else NULL
// out : (q_len, n_heads * head_dim)
static void attention(
    float* out,
    const float* Q, const float* K, const float* V, const float* bias,
    int q_len, int k_len, int n_heads, int head_dim, int causal)
{
	float scale = 1.0f / sqrtf((float)head_dim);
	// Scores: we reuse a stack-allocated buffer per (q, h).
	for (int q = 0; q < q_len; ++q) {
		for (int h = 0; h < n_heads; ++h) {
			float* o = out + (q * n_heads + h) * head_dim;
			float scores[4096];  // cap k_len at 4096; generous
			if (k_len > 4096) { fprintf(stderr, "attention k_len too large\n"); exit(1); }
			// scores[k] = Q[q,h,:] · K[k,h,:] (+ bias)
			const float* Qh = Q + (q * n_heads + h) * head_dim;
			float smax = -FLT_MAX;
			for (int k = 0; k < k_len; ++k) {
				if (causal && k > q) { scores[k] = -1e30f; continue; }
				const float* Kh = K + (k * n_heads + h) * head_dim;
				float s = 0.f;
				for (int d = 0; d < head_dim; ++d) s += Qh[d] * Kh[d];
				s *= scale;
				if (bias) s += bias[(q * k_len + k) * n_heads + h];
				scores[k] = s;
				if (s > smax) smax = s;
			}
			float sum = 0.f;
			for (int k = 0; k < k_len; ++k) {
				scores[k] = expf(scores[k] - smax);
				sum += scores[k];
			}
			float inv = 1.f / sum;
			for (int d = 0; d < head_dim; ++d) o[d] = 0.f;
			for (int k = 0; k < k_len; ++k) {
				float w = scores[k] * inv;
				const float* Vh = V + (k * n_heads + h) * head_dim;
				for (int d = 0; d < head_dim; ++d) o[d] += w * Vh[d];
			}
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
}

static int is_sparse_block(const struct SwitchConfig* c, int stack_is_enc, int block) {
	if (c->is_full_sparse) return 1;
	int step = stack_is_enc ? c->enc_sparse_step : c->dec_sparse_step;
	if (step == 0) return 0;
	return ((block + 1) % step) == 0;   // matches convert_qmoe.py:_find_sparse_layers
}

// Compute one block of the encoder (self-attn + FFN/MoE).
// hidden[n_tokens, dim] is updated in place.
static void encoder_block(
    float* hidden, int n_tokens,
    const struct SwitchConfig* c, struct Tensors* t, int32_t* dec_lut,
    int block, const float* rel_bias /* may be NULL for block>0 */)
{
	int dim = c->dim, n_h = c->n_heads, hd = c->head_dim;
	int qkv_dim = n_h * hd;

	// Pre-attention LayerNorm → xb
	float* xb = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	const uint16_t* w_an = get_bf16(t, "model.enc.%d.attn_norm.weight", block, dim);
	float* an_f = unpack_bf16(w_an, dim);
	for (int i = 0; i < n_tokens; ++i)
		t5_layernorm(xb + (size_t)i * dim, hidden + (size_t)i * dim, an_f, dim, c->norm_eps);

	// Q, K, V projections  (all shape [qkv_dim, dim])
	const uint16_t* w_q = get_bf16(t, "model.enc.%d.attn.wq.weight", block, qkv_dim * dim);
	const uint16_t* w_k = get_bf16(t, "model.enc.%d.attn.wk.weight", block, qkv_dim * dim);
	const uint16_t* w_v = get_bf16(t, "model.enc.%d.attn.wv.weight", block, qkv_dim * dim);
	const uint16_t* w_o = get_bf16(t, "model.enc.%d.attn.wo.weight", block, dim * qkv_dim);
	float* Q = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	float* K = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	float* V = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	matmul_bf16(w_q, xb, Q, n_tokens, qkv_dim, dim);
	matmul_bf16(w_k, xb, K, n_tokens, qkv_dim, dim);
	matmul_bf16(w_v, xb, V, n_tokens, qkv_dim, dim);

	// Self-attention (non-causal for encoder). rel_bias is only present on block 0
	// (HF reuses block-0's learned table for every later block).
	float* att_out = aligned_alloc(64, (size_t)n_tokens * qkv_dim * sizeof(float));
	attention(att_out, Q, K, V, rel_bias, n_tokens, n_tokens, n_h, hd, 0);
	free(Q); free(K); free(V);

	// Output projection + residual
	float* proj = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	matmul_bf16(w_o, att_out, proj, n_tokens, dim, qkv_dim);
	free(att_out);
	for (size_t i = 0; i < (size_t)n_tokens * dim; ++i) hidden[i] += proj[i];
	free(proj);

	// FFN norm
	const uint16_t* w_fn = get_bf16(t, "model.enc.%d.ffn_norm.weight", block, dim);
	float* fn_f = unpack_bf16(w_fn, dim);
	for (int i = 0; i < n_tokens; ++i)
		t5_layernorm(xb + (size_t)i * dim, hidden + (size_t)i * dim, fn_f, dim, c->norm_eps);
	free(fn_f);
	free(an_f);

	int sparse = is_sparse_block(c, 1, block);
	float* ffn_out = aligned_alloc(64, (size_t)n_tokens * dim * sizeof(float));
	memset(ffn_out, 0, (size_t)n_tokens * dim * sizeof(float));

	if (!sparse) {
		// Dense FFN: hidden_dim intermediate, ReLU.
		const uint16_t* wi = get_bf16(t, "model.enc.%d.mlp.wi.weight", block, c->hidden_dim * dim);
		const uint16_t* wo = get_bf16(t, "model.enc.%d.mlp.wo.weight", block, dim * c->hidden_dim);
		for (int i = 0; i < n_tokens; ++i) {
			float* inter = aligned_alloc(64, c->hidden_dim * sizeof(float));
			matvec_bf16(wi, xb + (size_t)i * dim, inter, c->hidden_dim, dim);
			for (int k = 0; k < c->hidden_dim; ++k) if (inter[k] < 0) inter[k] = 0.f;  // ReLU
			matvec_bf16(wo, inter, ffn_out + (size_t)i * dim, dim, c->hidden_dim);
			free(inter);
		}
	} else {
		// Sparse: route each token to its single expert.
		// moegate: (n_experts, dim). Top-1 via argmax.
		const uint16_t* mg = get_bf16(t, "model.enc.%d.moegate.weight", block, c->n_experts * dim);
		struct Tensor* t_wi_comp = get_tensor(t, "model.enc.%d.moe.wi.w_comp", block);
		struct Tensor* t_wi_off = get_tensor(t, "model.enc.%d.moe.wi.row_off", block);
		struct Tensor* t_wi_ter = get_tensor(t, "model.enc.%d.moe.wi.ter_minmax", block);
		struct Tensor* t_wi_wco = get_tensor(t, "model.enc.%d.moe.wi.w_comp_off", block);
		struct Tensor* t_wo_comp = get_tensor(t, "model.enc.%d.moe.wo.w_comp", block);
		struct Tensor* t_wo_off = get_tensor(t, "model.enc.%d.moe.wo.row_off", block);
		struct Tensor* t_wo_ter = get_tensor(t, "model.enc.%d.moe.wo.ter_minmax", block);
		struct Tensor* t_wo_wco = get_tensor(t, "model.enc.%d.moe.wo.w_comp_off", block);

		// shapes: wi.row_off [n_experts, d_ff+1], wi.w_comp_off [n_experts+1]
		int h_wi = c->hidden_dim;                  // per-expert wi output dim
		int h_wo = dim;                             // per-expert wo output dim
		int n_exp = c->n_experts;

		for (int tok = 0; tok < n_tokens; ++tok) {
			// Router
			float* logits = aligned_alloc(64, n_exp * sizeof(float));
			matvec_bf16(mg, xb + (size_t)tok * dim, logits, n_exp, dim);
			int best = 0; float bscore = logits[0];
			for (int e = 1; e < n_exp; ++e) if (logits[e] > bscore) { bscore = logits[e]; best = e; }

			// Softmax prob of the selected expert (Switch multiplies its output by this)
			float maxv = logits[0];
			for (int e = 1; e < n_exp; ++e) if (logits[e] > maxv) maxv = logits[e];
			float sum = 0.f;
			for (int e = 0; e < n_exp; ++e) sum += expf(logits[e] - maxv);
			float prob = expf(logits[best] - maxv) / sum;
			free(logits);

			// Expert slice offsets into stacked w_comp (int32 per convert_qmoe.py)
			const int32_t* wi_off_table = (const int32_t*)t_wi_wco->data;
			const int32_t* wo_off_table = (const int32_t*)t_wo_wco->data;
			const uint16_t* wi_comp = (const uint16_t*)t_wi_comp->data + wi_off_table[best];
			const int32_t*  wi_off  = (const int32_t*)t_wi_off->data + (size_t)best * (h_wi + 1);
			const uint16_t* wi_ter  = (const uint16_t*)t_wi_ter->data + (size_t)best * 2 * h_wi;
			const uint16_t* wo_comp = (const uint16_t*)t_wo_comp->data + wo_off_table[best];
			const int32_t*  wo_off  = (const int32_t*)t_wo_off->data + (size_t)best * (h_wo + 1);
			const uint16_t* wo_ter  = (const uint16_t*)t_wo_ter->data + (size_t)best * 2 * h_wo;

			float* inter = aligned_alloc(64, h_wi * sizeof(float));
			qmoe_matvec(wi_comp, wi_off, wi_ter, dec_lut,
			            xb + (size_t)tok * dim, inter, h_wi, dim);
			for (int k = 0; k < h_wi; ++k) if (inter[k] < 0) inter[k] = 0.f;
			float* out = ffn_out + (size_t)tok * dim;
			qmoe_matvec(wo_comp, wo_off, wo_ter, dec_lut,
			            inter, out, h_wo, h_wi);
			for (int k = 0; k < dim; ++k) out[k] *= prob;  // Switch expert-prob scaling
			free(inter);
		}
	}
	// Residual
	for (size_t i = 0; i < (size_t)n_tokens * dim; ++i) hidden[i] += ffn_out[i];
	free(ffn_out);
	free(xb);
}

// One decoder step: process a single decoder input token against the encoded
// source. No KV-cache — this is the 1-step correctness harness.
static void decoder_block(
    float* dec_hidden, int dec_len,        // [dec_len, dim]
    const float* enc_hidden, int enc_len,   // [enc_len, dim]
    const struct SwitchConfig* c, struct Tensors* t, int32_t* dec_lut,
    int block,
    const float* self_rel_bias /* [dec_len, dec_len, n_heads] or NULL */)
{
	int dim = c->dim, n_h = c->n_heads, hd = c->head_dim;
	int qkv_dim = n_h * hd;

	// --- Self-attention ---
	float* xb = aligned_alloc(64, (size_t)dec_len * dim * sizeof(float));
	const uint16_t* w_an = get_bf16(t, "model.dec.%d.attn_norm.weight", block, dim);
	float* an_f = unpack_bf16(w_an, dim);
	for (int i = 0; i < dec_len; ++i)
		t5_layernorm(xb + (size_t)i * dim, dec_hidden + (size_t)i * dim, an_f, dim, c->norm_eps);
	free(an_f);

	const uint16_t* w_q = get_bf16(t, "model.dec.%d.attn.wq.weight", block, qkv_dim * dim);
	const uint16_t* w_k = get_bf16(t, "model.dec.%d.attn.wk.weight", block, qkv_dim * dim);
	const uint16_t* w_v = get_bf16(t, "model.dec.%d.attn.wv.weight", block, qkv_dim * dim);
	const uint16_t* w_o = get_bf16(t, "model.dec.%d.attn.wo.weight", block, dim * qkv_dim);
	float* Q = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	float* K = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	float* V = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	matmul_bf16(w_q, xb, Q, dec_len, qkv_dim, dim);
	matmul_bf16(w_k, xb, K, dec_len, qkv_dim, dim);
	matmul_bf16(w_v, xb, V, dec_len, qkv_dim, dim);
	float* att_out = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	attention(att_out, Q, K, V, self_rel_bias, dec_len, dec_len, n_h, hd, 1);
	free(Q); free(K); free(V);
	float* proj = aligned_alloc(64, (size_t)dec_len * dim * sizeof(float));
	matmul_bf16(w_o, att_out, proj, dec_len, dim, qkv_dim);
	free(att_out);
	for (size_t i = 0; i < (size_t)dec_len * dim; ++i) dec_hidden[i] += proj[i];
	free(proj);

	// --- Cross-attention (dec_hidden queries, enc_hidden keys/values) ---
	const uint16_t* w_cn = get_bf16(t, "model.dec.%d.cross_attn_norm.weight", block, dim);
	float* cn_f = unpack_bf16(w_cn, dim);
	for (int i = 0; i < dec_len; ++i)
		t5_layernorm(xb + (size_t)i * dim, dec_hidden + (size_t)i * dim, cn_f, dim, c->norm_eps);
	free(cn_f);

	const uint16_t* w_cq = get_bf16(t, "model.dec.%d.cross_attn.wq.weight", block, qkv_dim * dim);
	const uint16_t* w_ck = get_bf16(t, "model.dec.%d.cross_attn.wk.weight", block, qkv_dim * dim);
	const uint16_t* w_cv = get_bf16(t, "model.dec.%d.cross_attn.wv.weight", block, qkv_dim * dim);
	const uint16_t* w_co = get_bf16(t, "model.dec.%d.cross_attn.wo.weight", block, dim * qkv_dim);
	float* cQ = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	float* cK = aligned_alloc(64, (size_t)enc_len * qkv_dim * sizeof(float));
	float* cV = aligned_alloc(64, (size_t)enc_len * qkv_dim * sizeof(float));
	matmul_bf16(w_cq, xb, cQ, dec_len, qkv_dim, dim);
	matmul_bf16(w_ck, enc_hidden, cK, enc_len, qkv_dim, dim);
	matmul_bf16(w_cv, enc_hidden, cV, enc_len, qkv_dim, dim);
	float* catt = aligned_alloc(64, (size_t)dec_len * qkv_dim * sizeof(float));
	// cross-attention has no relative-position bias in Switch (HF sets it to 0)
	attention(catt, cQ, cK, cV, NULL, dec_len, enc_len, n_h, hd, 0);
	free(cQ); free(cK); free(cV);
	float* cproj = aligned_alloc(64, (size_t)dec_len * dim * sizeof(float));
	matmul_bf16(w_co, catt, cproj, dec_len, dim, qkv_dim);
	free(catt);
	for (size_t i = 0; i < (size_t)dec_len * dim; ++i) dec_hidden[i] += cproj[i];
	free(cproj);

	// --- FFN / MoE ---
	const uint16_t* w_fn = get_bf16(t, "model.dec.%d.ffn_norm.weight", block, dim);
	float* fn_f = unpack_bf16(w_fn, dim);
	for (int i = 0; i < dec_len; ++i)
		t5_layernorm(xb + (size_t)i * dim, dec_hidden + (size_t)i * dim, fn_f, dim, c->norm_eps);
	free(fn_f);

	int sparse = is_sparse_block(c, 0, block);
	float* ffn_out = aligned_alloc(64, (size_t)dec_len * dim * sizeof(float));
	memset(ffn_out, 0, (size_t)dec_len * dim * sizeof(float));

	if (!sparse) {
		const uint16_t* wi = get_bf16(t, "model.dec.%d.mlp.wi.weight", block, c->hidden_dim * dim);
		const uint16_t* wo = get_bf16(t, "model.dec.%d.mlp.wo.weight", block, dim * c->hidden_dim);
		for (int i = 0; i < dec_len; ++i) {
			float* inter = aligned_alloc(64, c->hidden_dim * sizeof(float));
			matvec_bf16(wi, xb + (size_t)i * dim, inter, c->hidden_dim, dim);
			for (int k = 0; k < c->hidden_dim; ++k) if (inter[k] < 0) inter[k] = 0.f;
			matvec_bf16(wo, inter, ffn_out + (size_t)i * dim, dim, c->hidden_dim);
			free(inter);
		}
	} else {
		const uint16_t* mg = get_bf16(t, "model.dec.%d.moegate.weight", block, c->n_experts * dim);
		struct Tensor* t_wi_comp = get_tensor(t, "model.dec.%d.moe.wi.w_comp", block);
		struct Tensor* t_wi_off = get_tensor(t, "model.dec.%d.moe.wi.row_off", block);
		struct Tensor* t_wi_ter = get_tensor(t, "model.dec.%d.moe.wi.ter_minmax", block);
		struct Tensor* t_wi_wco = get_tensor(t, "model.dec.%d.moe.wi.w_comp_off", block);
		struct Tensor* t_wo_comp = get_tensor(t, "model.dec.%d.moe.wo.w_comp", block);
		struct Tensor* t_wo_off = get_tensor(t, "model.dec.%d.moe.wo.row_off", block);
		struct Tensor* t_wo_ter = get_tensor(t, "model.dec.%d.moe.wo.ter_minmax", block);
		struct Tensor* t_wo_wco = get_tensor(t, "model.dec.%d.moe.wo.w_comp_off", block);
		int h_wi = c->hidden_dim, h_wo = dim, n_exp = c->n_experts;

		for (int tok = 0; tok < dec_len; ++tok) {
			float* logits = aligned_alloc(64, n_exp * sizeof(float));
			matvec_bf16(mg, xb + (size_t)tok * dim, logits, n_exp, dim);
			int best = 0; float bscore = logits[0];
			for (int e = 1; e < n_exp; ++e) if (logits[e] > bscore) { bscore = logits[e]; best = e; }
			float maxv = logits[0];
			for (int e = 1; e < n_exp; ++e) if (logits[e] > maxv) maxv = logits[e];
			float sum = 0.f;
			for (int e = 0; e < n_exp; ++e) sum += expf(logits[e] - maxv);
			float prob = expf(logits[best] - maxv) / sum;
			free(logits);

			const int32_t* wi_off_table = (const int32_t*)t_wi_wco->data;
			const int32_t* wo_off_table = (const int32_t*)t_wo_wco->data;
			const uint16_t* wi_comp = (const uint16_t*)t_wi_comp->data + wi_off_table[best];
			const int32_t*  wi_off  = (const int32_t*)t_wi_off->data + (size_t)best * (h_wi + 1);
			const uint16_t* wi_ter  = (const uint16_t*)t_wi_ter->data + (size_t)best * 2 * h_wi;
			const uint16_t* wo_comp = (const uint16_t*)t_wo_comp->data + wo_off_table[best];
			const int32_t*  wo_off  = (const int32_t*)t_wo_off->data + (size_t)best * (h_wo + 1);
			const uint16_t* wo_ter  = (const uint16_t*)t_wo_ter->data + (size_t)best * 2 * h_wo;

			float* inter = aligned_alloc(64, h_wi * sizeof(float));
			qmoe_matvec(wi_comp, wi_off, wi_ter, dec_lut,
			            xb + (size_t)tok * dim, inter, h_wi, dim);
			for (int k = 0; k < h_wi; ++k) if (inter[k] < 0) inter[k] = 0.f;
			float* out = ffn_out + (size_t)tok * dim;
			qmoe_matvec(wo_comp, wo_off, wo_ter, dec_lut, inter, out, h_wo, h_wi);
			for (int k = 0; k < dim; ++k) out[k] *= prob;
			free(inter);
		}
	}
	for (size_t i = 0; i < (size_t)dec_len * dim; ++i) dec_hidden[i] += ffn_out[i];
	free(ffn_out);
	free(xb);
}

// ---------- driver ----------

static int* parse_ids(const char* s, int* out_n) {
	int cap = 32, n = 0;
	int* out = (int*)malloc(cap * sizeof(int));
	const char* p = s;
	while (*p) {
		int x = atoi(p);
		if (n >= cap) { cap *= 2; out = (int*)realloc(out, cap * sizeof(int)); }
		out[n++] = x;
		while (*p && *p != ',') ++p;
		if (*p == ',') ++p;
	}
	*out_n = n;
	return out;
}

int main(int argc, char** argv) {
	const char* model_path = NULL;
	const char* enc_tokens_s = NULL;
	const char* dec_tokens_s = "0";  // decoder_start_token_id
	for (int i = 1; i < argc; ++i) {
		if (!strcmp(argv[i], "--enc") && i + 1 < argc) enc_tokens_s = argv[++i];
		else if (!strcmp(argv[i], "--dec") && i + 1 < argc) dec_tokens_s = argv[++i];
		else if (!model_path) model_path = argv[i];
	}
	if (!model_path || !enc_tokens_s) {
		fprintf(stderr, "usage: %s model.safetensors --enc N,N,… [--dec N,…]\n", argv[0]);
		return 1;
	}

	struct Tensors tensors = {0};
	int rc = tensors_open(&tensors, model_path);
	if (rc != 0) {
		fprintf(stderr, "failed to open %s (rc=%d: %s)\n", model_path, rc,
		        rc == -1 ? "open/mmap failed" : "tensors_parse failed");
		return 1;
	}
	struct SwitchConfig c;
	read_config(&tensors, &c);
	printf("[conf] arch=%s dtype=%s dim=%d hidden_dim=%d head_dim=%d n_heads=%d\n",
	       tensors_metadata(&tensors, "arch"), tensors_metadata(&tensors, "dtype"),
	       c.dim, c.hidden_dim, c.head_dim, c.n_heads);
	printf("[conf] n_enc=%d n_dec=%d n_exp=%d sparse_step_enc=%d dec=%d full=%d\n",
	       c.n_enc_layers, c.n_dec_layers, c.n_experts,
	       c.enc_sparse_step, c.dec_sparse_step, c.is_full_sparse);

	int32_t* dec_lut = (int32_t*)get_tensor(&tensors, "qmoe.dec", 0)->data;

	// Embedding: model.embed.weight [vocab, dim] bf16
	const uint16_t* embed = get_bf16(&tensors, "model.embed.weight", 0, c.vocab_size * c.dim);

	// Encoder: embed the source tokens
	int enc_len = 0;
	int* enc_ids = parse_ids(enc_tokens_s, &enc_len);
	int dec_len = 0;
	int* dec_ids = parse_ids(dec_tokens_s, &dec_len);
	printf("[tokens] enc_len=%d dec_len=%d\n", enc_len, dec_len);

	float* enc_h = aligned_alloc(64, (size_t)enc_len * c.dim * sizeof(float));
	for (int t = 0; t < enc_len; ++t)
		for (int d = 0; d < c.dim; ++d)
			enc_h[t * c.dim + d] = bf16_to_f32(embed[(size_t)enc_ids[t] * c.dim + d]);

	// Encoder relative-position bias (block 0 only has the table).
	const uint16_t* rab_enc = get_bf16(&tensors, "model.enc.rel_attn_bias.weight", 0,
	                                    c.rel_attn_num_buckets * c.n_heads);
	float* rab_enc_f = unpack_bf16(rab_enc, c.rel_attn_num_buckets * c.n_heads);
	float* enc_bias = aligned_alloc(64, (size_t)enc_len * enc_len * c.n_heads * sizeof(float));
	t5_rel_bias(enc_bias, rab_enc_f, enc_len, enc_len, c.n_heads,
	            c.rel_attn_num_buckets, c.rel_attn_max_distance, 1);
	free(rab_enc_f);

	fprintf(stderr, "[enc] %d blocks × %d tokens\n", c.n_enc_layers, enc_len);
	for (int b = 0; b < c.n_enc_layers; ++b) {
		encoder_block(enc_h, enc_len, &c, &tensors, dec_lut, b, enc_bias);
	}
	free(enc_bias);

	// Encoder final norm
	const uint16_t* w_ef = get_bf16(&tensors, "model.enc.final_norm.weight", 0, c.dim);
	float* ef_f = unpack_bf16(w_ef, c.dim);
	for (int i = 0; i < enc_len; ++i) {
		float tmp[c.dim];
		t5_layernorm(tmp, enc_h + (size_t)i * c.dim, ef_f, c.dim, c.norm_eps);
		memcpy(enc_h + (size_t)i * c.dim, tmp, c.dim * sizeof(float));
	}
	free(ef_f);

	// Decoder embedding
	float* dec_h = aligned_alloc(64, (size_t)dec_len * c.dim * sizeof(float));
	for (int t = 0; t < dec_len; ++t)
		for (int d = 0; d < c.dim; ++d)
			dec_h[t * c.dim + d] = bf16_to_f32(embed[(size_t)dec_ids[t] * c.dim + d]);

	// Decoder self-attention relative-position bias (causal, unidirectional)
	const uint16_t* rab_dec = get_bf16(&tensors, "model.dec.rel_attn_bias.weight", 0,
	                                    c.rel_attn_num_buckets * c.n_heads);
	float* rab_dec_f = unpack_bf16(rab_dec, c.rel_attn_num_buckets * c.n_heads);
	float* dec_bias = aligned_alloc(64, (size_t)dec_len * dec_len * c.n_heads * sizeof(float));
	t5_rel_bias(dec_bias, rab_dec_f, dec_len, dec_len, c.n_heads,
	            c.rel_attn_num_buckets, c.rel_attn_max_distance, 0);
	free(rab_dec_f);

	fprintf(stderr, "[dec] %d blocks × %d tokens\n", c.n_dec_layers, dec_len);
	for (int b = 0; b < c.n_dec_layers; ++b) {
		decoder_block(dec_h, dec_len, enc_h, enc_len, &c, &tensors, dec_lut, b, dec_bias);
	}
	free(dec_bias);
	free(enc_h);

	// Decoder final norm
	const uint16_t* w_df = get_bf16(&tensors, "model.dec.final_norm.weight", 0, c.dim);
	float* df_f = unpack_bf16(w_df, c.dim);
	for (int i = 0; i < dec_len; ++i) {
		float tmp[c.dim];
		t5_layernorm(tmp, dec_h + (size_t)i * c.dim, df_f, c.dim, c.norm_eps);
		memcpy(dec_h + (size_t)i * c.dim, tmp, c.dim * sizeof(float));
	}
	free(df_f);

	// LM head: model.output.weight [vocab, dim].
	// HF Switch-base-128 halves the hidden states by 1/sqrt(dim) before the head
	// when tie_word_embeddings=True. Our config has tied weights (base-128).
	float scale = 1.0f / sqrtf((float)c.dim);
	for (int i = 0; i < dec_len; ++i)
		for (int d = 0; d < c.dim; ++d)
			dec_h[i * c.dim + d] *= scale;

	const uint16_t* head = get_bf16(&tensors, "model.output.weight", 0, c.vocab_size * c.dim);
	float* logits = aligned_alloc(64, (size_t)dec_len * c.vocab_size * sizeof(float));
	matmul_bf16(head, dec_h, logits, dec_len, c.vocab_size, c.dim);
	free(dec_h);

	// Print top-5 logits for the last decoder position.
	float* last = logits + (size_t)(dec_len - 1) * c.vocab_size;
	int top_idx[5] = {-1, -1, -1, -1, -1};
	float top_val[5] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
	for (int v = 0; v < c.vocab_size; ++v) {
		float x = last[v];
		for (int k = 0; k < 5; ++k) {
			if (x > top_val[k]) {
				for (int m = 4; m > k; --m) { top_val[m] = top_val[m-1]; top_idx[m] = top_idx[m-1]; }
				top_val[k] = x; top_idx[k] = v;
				break;
			}
		}
	}
	printf("\n[top5] next-token logits:\n");
	for (int k = 0; k < 5; ++k) printf("  %6d  logit=%.3f\n", top_idx[k], top_val[k]);

	free(logits);
	free(enc_ids); free(dec_ids);
	tensors_close(&tensors);
	return 0;
}
