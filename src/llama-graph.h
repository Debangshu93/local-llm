#pragma once

// llama-graph.h — compute graph construction for the transformer forward pass.
//
// Removed from the upstream llama.cpp graph layer:
//   encoder / cross-attention, MoE, LoRA, control vectors, pooling,
//   embedding extraction, backend sampling, MTP, graph reuse,
//   M-RoPE, recurrent state, attention sinks, multi-head latent attention,
//   V-less cache, hadamard rotation, all FFN variants except SwiGLU,
//   all norm variants except RMSNorm, output filtering (out_ids),
//   tensor naming callback (cb / llm_graph_cb).

#include "llama-batch.h"
#include "llama-hparams.h"

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

struct llama_cparams;
class  llama_kv_cache_context;
struct llama_model;

// ─────────────────────────────────────────────────────────────────────────────
// llm_graph_inputs — input tensor handles for one forward pass
//
// Allocated as graph nodes during build_transformer(); populated with
// runtime data by set_inputs() before each execution.
// ─────────────────────────────────────────────────────────────────────────────
struct llm_graph_inputs {
    ggml_tensor * tokens      = nullptr; // I32 [n_tokens]       — token IDs
    ggml_tensor * kv_idxs    = nullptr;  // I64 [n_tokens]       — cache slot index for each token (K and V share)
    ggml_tensor * kq_mask_f32 = nullptr; // F32 [n_kv, n_tokens] — causal mask (written per batch)
    ggml_tensor * kq_mask     = nullptr; // F16 [n_kv, n_tokens] — F16 cast for flash attention
};

// ─────────────────────────────────────────────────────────────────────────────
// llm_graph_params — everything build_transformer() needs, bundled for passing
// ─────────────────────────────────────────────────────────────────────────────
struct llm_graph_params {
    llama_hparams hparams;
    llama_cparams cparams;
    llama_ubatch  ubatch; // intentional copy — params may outlive the call site

    ggml_backend_sched_t sched;
    ggml_backend_t       backend_cpu;

    const llama_kv_cache_context * mctx;

    llm_graph_result * res;
};

// ─────────────────────────────────────────────────────────────────────────────
// llm_graph_result — owns the ggml graph and all graph-build state
//
// One instance lives on llama_context and is reused across decode calls.
// reset() re-initialises it for a new graph build.
//
// Lifecycle per decode step:
//   reset()      — clear previous graph, allocate fresh ctx_compute
//   build_transformer() — fill gf with op nodes; set inputs/t_logits
//   set_outputs() — mark t_logits so the scheduler keeps it accessible
//   set_inputs()  — write token IDs, KV indices, attention mask into device buffers
//   [execute]
// ─────────────────────────────────────────────────────────────────────────────
struct llm_graph_result {
    explicit llm_graph_result(int64_t max_nodes);

    void reset();

    // Write runtime data into the pre-allocated input tensors.
    void set_inputs(
        const llama_ubatch           * ubatch,
        const llama_kv_cache_context * mctx,
        bool                           causal_attn);

    // Mark t_logits for the scheduler so results are readable after compute.
    void set_outputs();

    llm_graph_inputs inputs;
    ggml_tensor * t_inp_tokens = nullptr; // I32 [n_tokens]
    ggml_tensor * t_logits     = nullptr; // F32 [n_vocab, n_tokens]

    ggml_context_ptr     ctx_compute;
    std::vector<uint8_t> buf_compute_meta;
    ggml_cgraph *        gf        = nullptr;
    int64_t              max_nodes = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

// ─────────────────────────────────────────────────────────────────────────────
// llm_graph_context — graph builder; one instance per decode call
//
// Constructed from llm_graph_params. The only public entry points are:
//
//   build_transformer(model)  — writes the complete forward pass into gf
//   build_attn_mha(...)       — multi-head attention (called inside the loop)
//
// ctx0 and gf are aliases into res->ctx_compute and res->gf.
// ─────────────────────────────────────────────────────────────────────────────
struct llm_graph_context {
    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_ctx;        // user context size (for KV mask sizing)
    const int64_t n_head;
    const int64_t n_embd_head;  // head dimension = n_embd / n_head

    const float   norm_rms_eps;
    const int64_t n_tokens;

    ggml_backend_sched_t sched;       // for tensor→backend pinning in build_attn_mha
    ggml_backend_t       backend_cpu; // used when !offload_kqv to keep KQV on host

    const llama_kv_cache_context * mctx;

    llm_graph_result * res;
    ggml_context * ctx0 = nullptr; // alias → res->ctx_compute
    ggml_cgraph  * gf   = nullptr; // alias → res->gf

    explicit llm_graph_context(const llm_graph_params & params);

    // Full decoder forward pass: embedding → N×layer → logits.
    // Sets res->t_logits on completion; shape [n_vocab, n_tokens].
    void build_transformer(const llama_model & model);

    // Scaled dot-product multi-head attention (two modes: flash / scalar).
    //
    //   flash  (cparams.flash_attn=true)  — ggml_flash_attn_ext, fused GPU kernel
    //   scalar (cparams.flash_attn=false) — matmul → softmax → matmul
    //
    // Inputs:  q [head_dim, n_head, n_tokens]
    //          k [head_dim, n_head, n_kv]    — full KV cache view
    //          v [head_dim, n_head, n_kv]    — full KV cache view
    // Returns: [n_embd, n_tokens]
    ggml_tensor * build_attn_mha(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * kq_mask,
              float   kq_scale,
                int   il) const;
};
