// llama-graph.cpp
//
// Compute graph construction for the transformer forward pass.
//
// A "compute graph" is a directed acyclic graph (DAG) of tensor operations.
// Each node is a (tensor, operation) pair. Building the graph is separate from
// executing it: during build we describe WHAT to compute; the scheduler later
// decides WHERE (CPU or GPU) and IN WHAT ORDER (respecting data dependencies).
//
// The two phases:
//   1. Build (this file)  — append op nodes to gf
//   2. Execute (runtime)  — ggml_backend_sched_graph_compute_async(sched, gf)

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"

#include <cassert>
#include <cmath>

// ═════════════════════════════════════════════════════════════════════════════
// llm_graph_result
// ═════════════════════════════════════════════════════════════════════════════

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();
}

void llm_graph_result::reset() {
    inputs       = {};
    t_inp_tokens = nullptr;
    t_logits     = nullptr;

    buf_compute_meta.resize(
        ggml_tensor_overhead() * max_nodes +
        ggml_graph_overhead_custom(max_nodes, false));

    ggml_init_params p = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };
    ctx_compute.reset(ggml_init(p));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

// set_inputs — populate all input tensors from the current ubatch and KV state
//
// Called after ggml_backend_sched_alloc_graph() (which allocates device memory
// for every graph node) and before ggml_backend_sched_graph_compute_async().
void llm_graph_result::set_inputs(
        const llama_ubatch           * ubatch,
        const llama_kv_cache_context * mctx,
        bool                           causal_attn) {

    // token IDs → embedding lookup
    ggml_backend_tensor_set(inputs.tokens, ubatch->token, 0,
        ubatch->n_tokens * ggml_element_size(inputs.tokens));

    // KV cache scatter indices: slot index for each token (same for K and V)
    mctx->set_input_kv_idxs(inputs.kv_idxs, ubatch);

    // Causal attention mask: 0 = attend, -inf = blocked
    mctx->set_input_kq_mask(inputs.kq_mask_f32, ubatch, causal_attn);
}

void llm_graph_result::set_outputs() {
    if (t_logits) {
        ggml_set_output(t_logits);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// llm_graph_context constructor
// ═════════════════════════════════════════════════════════════════════════════

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    hparams      (params.hparams),
    cparams      (params.cparams),
    ubatch       (params.ubatch),
    n_embd       (hparams.n_embd),
    n_layer      (hparams.n_layer),
    n_ctx        (cparams.n_ctx),
    n_head       (hparams.n_head()),
    n_embd_head  (hparams.n_embd_head()),
    norm_rms_eps (hparams.f_norm_rms_eps),
    n_tokens     (ubatch.n_tokens),
    sched        (params.sched),
    backend_cpu  (params.backend_cpu),
    mctx         (params.mctx),
    res          (params.res),
    ctx0         (res->ctx_compute.get()),
    gf           (res->gf)
{}

// ═════════════════════════════════════════════════════════════════════════════
// build_attn_mha — scaled dot-product multi-head attention
//
//   scores  = softmax( Q · K^T / sqrt(head_dim) + mask )
//   output  = scores · V
//   reshape → [n_embd, n_tokens]
//
// Two implementations, selected by cparams.flash_attn:
//   Flash attention — fused CUDA/SYCL kernel via ggml_flash_attn_ext
//   Scalar          — three separate ggml ops: matmul, softmax, matmul
// ═════════════════════════════════════════════════════════════════════════════

ggml_tensor * llm_graph_context::build_attn_mha(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * kq_mask,
              float   kq_scale,
                int   il) const {

    // Permute from [head_dim, n_head, n_tokens/n_kv] to [head_dim, n_tokens/n_kv, n_head]
    // so that each head's vectors are contiguous for the batch matmul.
    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    if (cparams.flash_attn) {
        // Flash attention: fused kernel over Q·K^T·V in one pass.
        // Requires F16 K and V; mask cast to F16 as a graph node.
        if (k->type == GGML_TYPE_F32) k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        if (v->type == GGML_TYPE_F32) v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        ggml_tensor * mask_f16 = ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);

        cur = ggml_flash_attn_ext(ctx0, q, k, v, mask_f16, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        // Flatten [head_dim, n_tokens, n_head, 1] → [n_embd, n_tokens]
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    } else {
        // Scalar attention: Q·K^T → softmax → ·V
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);  // [n_kv, n_tokens, n_head]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);

        // V is stored non-transposed [head_dim, n_kv, n_head] after permute.
        // The matmul needs [n_kv, head_dim], so transpose before computing.
        v = ggml_cont(ctx0, ggml_transpose(ctx0, v));

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);  // [head_dim, n_tokens, n_head]
        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);

        if (!cparams.offload_kqv) {
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);
    return cur;
}

// ═════════════════════════════════════════════════════════════════════════════
// build_transformer — complete decoder forward pass
//
// The sequence below matches the standard GPT-2/LLaMA architecture:
//
//   Input tokens
//   └── embedding lookup              (tok_embd table)
//       └── for each layer:
//           ├── RMSNorm
//           ├── Q = hidden · Wq
//           ├── K = hidden · Wk        ← also written to KV cache
//           ├── V = hidden · Wv        ← also written to KV cache
//           ├── attention(Q, K_cache, V_cache)
//           ├── output projection      (Wo)
//           ├── residual add
//           ├── RMSNorm
//           ├── SwiGLU FFN             (Wgate, Wup, Wdown)
//           └── residual add
//       └── final RMSNorm
//       └── logits projection          (output weight)
//
// Output: res->t_logits = [n_vocab, n_tokens]
//
// Note: logits are produced for ALL token positions, not just the last one.
// The caller (llama_context::run_batch) copies the rows it needs.
// ═════════════════════════════════════════════════════════════════════════════

void llm_graph_context::build_transformer(const llama_model & model) {

    // ── 1. Token embedding ────────────────────────────────────────────────────
    //
    // tokens: I32 [n_tokens]          — integer token IDs, one per input position.
    // cur:    F32 [n_embd, n_tokens]  — the dense embedding for each token.
    //
    // ggml_get_rows does: cur[i] = tok_embd[ tokens[i] ]
    ggml_tensor * tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens);
    res->inputs.tokens = tokens;
    res->t_inp_tokens  = tokens;

    ggml_tensor * cur = ggml_get_rows(ctx0, model.tok_embd, tokens);
    ggml_build_forward_expand(gf, cur);

    // ── 2. KV cache input nodes ───────────────────────────────────────────────
    //
    // k_idxs / v_idxs: flat indices into the KV cache tensors that tell ggml
    //   WHERE to scatter each new K/V vector.  Allocated here as graph input
    //   nodes; actual index values are written by set_inputs() at runtime.
    //
    // kq_mask_f32: causal attention mask shaped [n_kv, n_tokens].
    //   Entries are 0.0 (allow attention) or -infinity (block attention).
    //   The mask is F32; if flash_attn is enabled it is cast to F16 here as
    //   a graph node (the cast is free — done by the GPU kernel).
    //
    const auto   n_kv    = mctx->get_n_kv();

    // kv_idxs[i] = which cache slot token i writes its K/V into.
    // K and V use the same indices because they are stored in the same layout.
    ggml_tensor * kv_idxs = mctx->build_input_kv_idxs(ctx0, ubatch);
    res->inputs.kv_idxs = kv_idxs;

    // kq_mask: [n_kv, n_tokens, 1, 1] — 0.0 = attend, -inf = blocked.
    // Always written as F32. build_attn_mha casts to F16 for flash attention.
    ggml_tensor * kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    ggml_set_input(kq_mask);
    ggml_set_name(kq_mask, "kq_mask");
    res->inputs.kq_mask_f32 = kq_mask;
    res->inputs.kq_mask     = kq_mask;

    // Scale factor for Q·K^T: 1/sqrt(head_dim) keeps the dot products in a
    // range where softmax produces meaningful gradients.
    const float kq_scale = 1.0f / sqrtf((float)n_embd_head);

    // ── 3. Transformer layer loop ─────────────────────────────────────────────

    for (int il = 0; il < (int)n_layer; ++il) {
        const llama_layer & layer = model.layers[il];
        ggml_tensor * residual;

        // ── Pre-attention RMSNorm ─────────────────────────────────────────────
        //
        // RMSNorm(x) = x / rms(x) * weight,  rms(x) = sqrt(mean(x²) + ε)
        //
        // The norm is applied to the current hidden state before projecting to
        // Q/K/V.  The residual is saved before the norm (pre-norm architecture).
        residual = cur;
        cur = ggml_rms_norm(ctx0, cur, norm_rms_eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        // ── Q, K, V projections ───────────────────────────────────────────────
        //
        // Each projection is a matrix multiply of the normalized hidden state.
        //
        //   Q = cur · Wq   [n_embd × n_tokens] → [n_embd, n_tokens]
        //   K = cur · Wk   (same shape)
        //   V = cur · Wv   (same shape)
        //
        // Reshaped to [head_dim, n_head, n_tokens] for multi-head attention.
        ggml_tensor * Q = ggml_mul_mat(ctx0, layer.wq, cur);
        ggml_tensor * K = ggml_mul_mat(ctx0, layer.wk, cur);
        ggml_tensor * V = ggml_mul_mat(ctx0, layer.wv, cur);

        Q = ggml_reshape_3d(ctx0, Q, n_embd_head, n_head, n_tokens);
        K = ggml_reshape_3d(ctx0, K, n_embd_head, n_head, n_tokens);
        V = ggml_reshape_3d(ctx0, V, n_embd_head, n_head, n_tokens);

        // Force Q, K, V into the forward graph before the cache writes so the
        // scheduler computes them before scatter (cpy_k/cpy_v depend on them).
        ggml_build_forward_expand(gf, Q);
        ggml_build_forward_expand(gf, K);
        ggml_build_forward_expand(gf, V);

        // ── KV cache update ───────────────────────────────────────────────────
        //
        // Scatter the new K and V vectors into their reserved cache slots.
        // kv_idxs[i] is the flat cache slot index for token i.
        // After this write, K_full and V_full contain all past + current tokens.
        ggml_build_forward_expand(gf, mctx->cpy_k(ctx0, K, kv_idxs, il));
        ggml_build_forward_expand(gf, mctx->cpy_v(ctx0, V, kv_idxs, il));

        ggml_tensor * K_full = mctx->get_k(ctx0, il);
        ggml_tensor * V_full = mctx->get_v(ctx0, il);

        // ── Attention ─────────────────────────────────────────────────────────
        //
        // softmax( Q · K_full^T / sqrt(head_dim) + kq_mask ) · V_full
        // Returns [n_embd, n_tokens].
        cur = build_attn_mha(Q, K_full, V_full, kq_mask, kq_scale, il);

        // ── Output projection ─────────────────────────────────────────────────
        cur = ggml_mul_mat(ctx0, layer.wo, cur);

        // ── Residual connection ───────────────────────────────────────────────
        cur = ggml_add(ctx0, cur, residual);

        // ── Pre-FFN RMSNorm ───────────────────────────────────────────────────
        residual = cur;
        cur = ggml_rms_norm(ctx0, cur, norm_rms_eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        // ── SwiGLU FFN ────────────────────────────────────────────────────────
        //
        //   gate = silu( cur · Wgate )      element-wise gating
        //   up   = cur · Wup               value branch
        //   out  = (gate ⊙ up) · Wdown     project back to n_embd
        //
        // silu(x) = x * sigmoid(x)
        ggml_tensor * gate = ggml_silu(ctx0, ggml_mul_mat(ctx0, layer.ffn_gate, cur));
        ggml_tensor * up   = ggml_mul_mat(ctx0, layer.ffn_up, cur);
        cur = ggml_mul_mat(ctx0, layer.ffn_down, ggml_mul(ctx0, gate, up));

        // ── Residual connection ───────────────────────────────────────────────
        cur = ggml_add(ctx0, cur, residual);
    }

    // ── 4. Final RMSNorm ──────────────────────────────────────────────────────
    cur = ggml_rms_norm(ctx0, cur, norm_rms_eps);
    cur = ggml_mul(ctx0, cur, model.output_norm);

    // ── 5. Logits projection ──────────────────────────────────────────────────
    //
    // Project the final hidden state to vocabulary size.
    // Output shape: [n_vocab, n_tokens]
    //
    // Each column cur[:, i] is a distribution over the next token at position i
    // (unnormalized; apply softmax to get probabilities).
    cur = ggml_mul_mat(ctx0, model.output, cur);

    ggml_build_forward_expand(gf, cur);
    res->t_logits = cur;
}
