#pragma once

#include "llama.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"

#include "ggml-cpp.h"

#include <vector>

// Non-owning view into a contiguous buffer.
template<typename T>
struct buffer_view {
    T *    data = nullptr;
    size_t size = 0;
};

struct llama_model;
class llama_batch_allocr;

// ─────────────────────────────────────────────────────────────────────────────
// llama_context — owns the backend scheduler, KV cache, and execution loop
//
// Inference lifecycle:
//
//   Construction:
//     initialize_backends()    — discover and init GPU + CPU backends
//     initialize_scheduler()   — create ggml scheduler + gf_res container
//     initialize_kv_cache()    — allocate KV tensor storage
//     reserve_scheduler()      — prime scheduler with worst-case graph
//
//   Prompt ingestion:
//     ctx.prefill(prompt_batch)
//         → init_batch()        allocate KV slots for N prompt tokens
//         → build_graph()       construct ggml DAG for this microbatch
//         → execute_graph()     dispatch to CPU/GPU, block until done
//         → copy logits to host
//
//   Autoregressive decode loop:
//     while (token != eos) {
//         ctx.decode_token(single_token_batch)
//         logits = ctx.get_logits_ith(0)
//         token  = argmax(logits)
//     }
// ─────────────────────────────────────────────────────────────────────────────

struct llama_context {
    llama_context(const llama_model & model, llama_context_params params);
    ~llama_context() = default;

    void synchronize();

    // ── Inference ────────────────────────────────────────────────────────────

    // prefill: process all prompt tokens, fill KV cache.
    // Set logits[i]=true in the batch only for tokens you need output from
    // (typically just the last prompt token).
    int prefill(const llama_batch & batch);

    // decode_token: run one generation step.
    // Input: a single new token with logits[0]=true.
    // After this call, get_logits_ith(0) holds the next-token distribution.
    int decode_token(const llama_batch & batch);

    // decode: generic batch processing (used by prefill and decode_token).
    int decode(const llama_batch & batch);

    // ── Logits ────────────────────────────────────────────────────────────────

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // ── Thread and abort control ──────────────────────────────────────────────

    void attach_threadpool(ggml_threadpool_t tp, ggml_threadpool_t tp_batch);
    void detach_threadpool();
    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);
    void set_abort_callback(bool (*callback)(void * data), void * data);
    void set_causal_attn(bool value);

    // ── Accessors ─────────────────────────────────────────────────────────────

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;
    ggml_backend_sched_t  get_sched()   const;
    llama_kv_cache *      get_memory()  const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;
    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    uint32_t graph_max_nodes() const;

private:
    // ── Setup helpers (called from constructor) ───────────────────────────────

    void initialize_backends();   // discover GPU + CPU, build backend_ptrs/buft
    void initialize_scheduler();  // create ggml scheduler + allocate gf_res
    void initialize_kv_cache();   // allocate KV tensor storage

    // Prime the scheduler with a worst-case graph so it can pre-size its scratch
    // buffers. Must be called after both initialize_scheduler and initialize_kv_cache.
    void reserve_scheduler();

    // ── Core execution pipeline ───────────────────────────────────────────────

    // Shared implementation for prefill() and decode_token().
    int run_batch(const llama_batch & batch_inp);

    // Build the ggml compute graph for one microbatch:
    //   1. model.build_graph()              — create the op DAG
    //   2. ggml_backend_sched_alloc_graph() — assign ops to CPU/GPU
    //   3. gf_res->set_inputs(&ubatch)      — copy runtime data into input tensors
    // Returns null on allocation failure.
    ggml_cgraph * build_graph(
        const llama_ubatch           & ubatch,
        const llama_kv_cache_context * mctx);

    // Run the scheduled graph.
    // batched=true  → prefill path: use n_threads_batch and threadpool_batch
    // batched=false → decode path:  use n_threads and threadpool
    ggml_status execute_graph(ggml_cgraph * gf, bool batched);

    // ── Output buffer ─────────────────────────────────────────────────────────

    // Ensure the host output buffer can hold n_out logit rows.
    void alloc_output_buffer(uint32_t n_out);

    // ── Graph params helpers ──────────────────────────────────────────────────

    llm_graph_params make_graph_params(
        const llama_ubatch           & ubatch,
        const llama_kv_cache_context * mctx) const;

    // ── Members ───────────────────────────────────────────────────────────────

    const llama_model & model;
    llama_cparams       cparams;

    std::unique_ptr<llama_kv_cache>     memory;
    std::unique_ptr<llama_batch_allocr> balloc;

    // GPU backends listed before CPU; scheduler prefers earlier entries.
    ggml_backend_t                           backend_cpu = nullptr;
    std::vector<ggml_backend_ptr>            backends;
    std::vector<ggml_backend_t>              backend_ptrs;
    std::vector<ggml_backend_buffer_type_t>  backend_buft;

    ggml_backend_sched_ptr sched;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    // Cached per-backend thread-count setters (avoid repeated dynamic lookup).
    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    // Logit output buffer: [n_tokens][n_vocab] float32, host-side.
    // Holds logits for every token in the last processed batch.
    buffer_view<float>      logits = {nullptr, 0};
    ggml_backend_buffer_ptr buf_output;

    // output_ids[batch_pos] = row in logits buffer, or -1 if no output for that token.
    std::vector<int32_t> output_ids;

    llm_graph_result_ptr gf_res;
};
