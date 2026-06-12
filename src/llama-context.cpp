// llama-context.cpp
//
// Inference context: owns backends, scheduler, KV cache, and the execution loop.
//
// Inference lifecycle:
//
//   Construction
//     initialize_backends()    — GPU first, then CPU fallback
//     initialize_scheduler()   — create ggml scheduler + graph result container
//     initialize_kv_cache()    — allocate KV tensor storage
//     reserve_scheduler()      — prime scheduler with worst-case graph
//
//   Prefill (prompt ingestion)
//     prefill(batch)
//       → init_batch()          allocate KV slots for all prompt tokens
//       → for each microbatch:
//           build_graph()       construct the ggml op DAG
//           execute_graph()     dispatch to CPU/GPU, block until done
//           copy logits → host output buffer
//
//   Decode loop (autoregressive generation)
//     decode_token(batch)
//       → same pipeline, but batch is a single new token

#include "llama-context.h"

#include "llama.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────────────────────
// Default parameters
// ─────────────────────────────────────────────────────────────────────────────

llama_context_params llama_context_default_params() {
    return {
        /*.n_ctx            =*/ 512,
        /*.n_batch          =*/ 2048,
        /*.n_ubatch         =*/ 512,
        /*.n_seq_max        =*/ 1,
        /*.n_threads        =*/ GGML_DEFAULT_N_THREADS,
        /*.n_threads_batch  =*/ GGML_DEFAULT_N_THREADS,
        /*.offload_kqv      =*/ true,
    };
}

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────

llama_context::llama_context(
        const llama_model       & model,
              llama_context_params params) :
    model(model),
    balloc(std::make_unique<llama_batch_allocr>())
{
    const auto & hparams = model.hparams;

    cparams.n_seq_max       = std::max(1u, params.n_seq_max);
    cparams.n_threads       = params.n_threads;
    cparams.n_threads_batch = params.n_threads_batch;
    cparams.causal_attn     = hparams.causal_attn;
    cparams.n_ctx           = params.n_ctx;

    cparams.n_batch  = std::min(cparams.n_ctx, params.n_batch);
    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch);

    // Pad context length to 256 tokens for cache-line-friendly KV tensor shapes.
    cparams.n_ctx     = GGML_PAD(cparams.n_ctx, 256);
    cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx / cparams.n_seq_max, 256);

    cparams.offload_kqv = params.offload_kqv;
    cparams.kv_unified  = true;
    cparams.flash_attn  = true;   // V cache stored non-transposed; FA path is simpler

    initialize_backends();
    initialize_scheduler();
    initialize_kv_cache();
    reserve_scheduler();  // must come after both initialize_scheduler and initialize_kv_cache
}

// ─────────────────────────────────────────────────────────────────────────────
// initialize_backends
//
// Builds the ordered list of backends the scheduler can dispatch ops to.
// GPU backends come first so they are preferred; CPU is always last as a
// fallback for ops not supported by any GPU.
//
// Per-backend set_n_threads function pointers are looked up once and cached
// to avoid repeated dynamic symbol resolution during inference.
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::initialize_backends() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        if (b) {
            LLAMA_LOG_INFO("%s: using GPU backend: %s\n", __func__,
                ggml_backend_dev_name(dev));
            backends.emplace_back(b);
        }
    }

    backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    backends.emplace_back(backend_cpu);

    for (auto & backend : backends) {
        auto * dev = ggml_backend_get_device(backend.get());
        auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto fn = (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (fn) {
                set_n_threads_fns.emplace_back(backend.get(), fn);
            }
        }
        backend_ptrs.push_back(backend.get());
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend.get()));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// initialize_scheduler
//
// The ggml backend scheduler assigns each op in the compute graph to a backend
// (CPU or GPU) at graph-build time and inserts host↔device data transfers at
// backend boundaries. This is the mechanism that makes ops run on GPU while
// weight tensors live in GPU memory.
//
// graph_max_nodes() provides an upper bound on graph size used to pre-size
// internal scheduler arrays. The actual scratch-buffer reservation happens in
// reserve_scheduler(), which needs the KV cache to be initialized first.
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::initialize_scheduler() {
    sched.reset(ggml_backend_sched_new(
        backend_ptrs.data(),
        backend_buft.data(),
        (int)backend_ptrs.size(),
        graph_max_nodes(),
        /*parallel=*/   false,
        /*op_offload=*/ true
    ));
    if (!sched) {
        throw std::runtime_error("failed to create backend scheduler");
    }

    gf_res.reset(new llm_graph_result(graph_max_nodes()));
}

// ─────────────────────────────────────────────────────────────────────────────
// initialize_kv_cache
//
// The KV cache stores key and value vectors for every token ever processed.
// On each decode step, the new token attends over all cached positions.
//
// F16 storage (half-float) uses half the memory of F32 with negligible
// accuracy loss for typical models.
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::initialize_kv_cache() {
    memory.reset(model.create_memory(GGML_TYPE_F16, GGML_TYPE_F16, cparams));
    if (!memory) {
        throw std::runtime_error("failed to create KV cache");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// reserve_scheduler
//
// ggml requires that ggml_backend_sched_reserve() be called before the first
// graph execution. It measures the scratch buffer sizes needed for the
// worst-case graph and pre-allocates them so no allocation happens at decode time.
//
// We build a dummy ubatch of maximum size (n_ubatch tokens × n_seq_max
// sequences) and use memory->init_full() to simulate a full KV cache,
// giving the scheduler a representative upper-bound graph to measure against.
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::reserve_scheduler() {
    const uint32_t n_seqs   = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t tps      = n_tokens / std::max(n_seqs, 1u);

    gf_res->reset();
    ggml_backend_sched_reset(sched.get());

    llama_batch_allocr dummy;
    llama_ubatch ubatch = dummy.ubatch_reserve(tps, n_seqs);

    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i]         = (llama_seq_id)i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &seq_ids[i];
        ubatch.output[i]   = 1;
    }

    auto mctx_full     = memory->init_full();
    const auto gparams = make_graph_params(ubatch, mctx_full.get());
    ggml_cgraph * gf   = model.build_graph(gparams);

    if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        throw std::runtime_error("failed to reserve backend compute buffers");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Accessors
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::synchronize() {
    ggml_backend_sched_synchronize(sched.get());
}

const llama_model   & llama_context::get_model()   const { return model;   }
const llama_cparams & llama_context::get_cparams() const { return cparams; }
ggml_backend_sched_t  llama_context::get_sched()   const { return sched.get();  }
llama_kv_cache *      llama_context::get_memory()  const { return memory.get(); }

uint32_t llama_context::n_ctx()     const { return cparams.n_ctx;     }
uint32_t llama_context::n_ctx_seq() const { return cparams.n_ctx_seq; }
uint32_t llama_context::n_batch()   const { return cparams.n_batch;   }
uint32_t llama_context::n_ubatch()  const { return cparams.n_ubatch;  }
uint32_t llama_context::n_seq_max() const { return cparams.n_seq_max; }
uint32_t llama_context::n_threads()       const { return cparams.n_threads;       }
uint32_t llama_context::n_threads_batch() const { return cparams.n_threads_batch; }

// ─────────────────────────────────────────────────────────────────────────────
// Thread and abort control
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::attach_threadpool(
        ggml_threadpool_t tp, ggml_threadpool_t tp_batch) {
    threadpool       = tp;
    threadpool_batch = tp_batch ? tp_batch : tp;
}

void llama_context::detach_threadpool() {
    threadpool       = nullptr;
    threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(
        bool (*callback)(void * data), void * data) {
    abort_callback      = callback;
    abort_callback_data = data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * fn = (ggml_backend_set_abort_callback_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (fn) {
                fn(backend.get(), abort_callback, abort_callback_data);
            }
        }
    }
}

void llama_context::set_causal_attn(bool value) {
    cparams.causal_attn = value;
}

// ─────────────────────────────────────────────────────────────────────────────
// Logit output
// ─────────────────────────────────────────────────────────────────────────────

float * llama_context::get_logits() {
    return logits.data;
}

// get_logits_ith(i): return the logit row for batch position i.
//
// i is a batch position (not an output index). output_ids[i] gives the row
// in the logits buffer that corresponds to batch position i.
//
// Example: a 4-token batch with logits[3]=true
//   output_ids = {-1, -1, -1, 0}
//   get_logits_ith(3) → logits.data + 0*n_vocab  (the only output row)
float * llama_context::get_logits_ith(int32_t i) {
    if (!logits.data) {
        LLAMA_LOG_ERROR("%s: no logits available\n", __func__);
        return nullptr;
    }
    if (i < 0 || (size_t)i >= output_ids.size() || output_ids[i] < 0) {
        LLAMA_LOG_ERROR("%s: invalid logit index %d\n", __func__, i);
        return nullptr;
    }
    return logits.data + (size_t)output_ids[i] * model.vocab.n_tokens();
}

// ─────────────────────────────────────────────────────────────────────────────
// prefill — process the prompt
//
// Example:
//   tokens: ["The", "capital", "of", "France", "is"]   positions: [0,1,2,3,4]
//   Set batch.logits[4] = 1 to get the next-token distribution after "is".
//
//   After prefill:
//     KV cache contains positions 0–4 for this sequence.
//     get_logits_ith(4) returns the distribution over next tokens.
// ─────────────────────────────────────────────────────────────────────────────

int llama_context::prefill(const llama_batch & batch) {
    return run_batch(batch);
}

// ─────────────────────────────────────────────────────────────────────────────
// decode_token — generate the next token
//
// Called in a loop after prefill:
//
//   llama_pos pos = prompt_len;
//   while (token != eos) {
//       batch = { .n_tokens=1, .token=[token], .pos=[pos], .logits=[1] }
//       ctx.decode_token(batch)
//       logits = ctx.get_logits_ith(0)
//       token  = argmax(logits)
//       pos++
//   }
//
// Each call appends one K/V entry to the cache and produces one logit row.
// ─────────────────────────────────────────────────────────────────────────────

int llama_context::decode_token(const llama_batch & batch) {
    return run_batch(batch);
}

// decode: generic entry point exposed as the C API.
int llama_context::decode(const llama_batch & batch_inp) {
    return run_batch(batch_inp);
}

// ─────────────────────────────────────────────────────────────────────────────
// run_batch — core execution pipeline
//
// Steps:
//   1. Validate the batch; auto-fill missing pos/seq_id fields.
//   2. Allocate the host logit output buffer.
//   3. Allocate KV cache slots (init_batch splits into microbatches).
//   4. For each microbatch:
//        a. mctx->apply()    — commit KV slot assignments
//        b. build_graph()    — construct the ggml op DAG
//        c. execute_graph()  — dispatch to CPU/GPU
//        d. copy logit rows from GPU to host output buffer
//   5. Build batch_pos → output_row mapping for get_logits_ith().
//
// Return values:
//    0   success
//    1   no KV slot available (reduce batch size or increase context)
//    2   aborted by callback
//   -1   invalid batch
//   -2   allocation failure
//   -3   compute failure
// ─────────────────────────────────────────────────────────────────────────────

int llama_context::run_batch(const llama_batch & batch_inp) {
    const auto & vocab    = model.vocab;
    const auto & hparams  = model.hparams;
    const int64_t n_vocab = vocab.n_tokens();

    // ── Step 1: validate batch ───────────────────────────────────────────────
    if (!balloc->init(batch_inp, vocab, memory.get(),
                      cparams.n_seq_max, /*output_all=*/false)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // Always produce logits for all tokens. This avoids the ggml_get_rows
    // output-filtering node in the graph and keeps the logits tensor shape a
    // simple [n_vocab, n_tokens]. get_logits_ith(i) returns row i directly.
    const uint32_t n_out = n_tokens;

    output_ids.assign(n_tokens, -1);

    // ── Step 2: allocate output buffer ───────────────────────────────────────
    alloc_output_buffer(n_out);

    // ── Step 3: allocate KV cache slots ──────────────────────────────────────
    // init_batch reserves KV slots for all tokens and partitions the batch
    // into microbatches of at most n_ubatch tokens.
    auto mctx = memory->init_batch(*balloc, cparams.n_ubatch);
    switch (mctx->get_status()) {
        case LLAMA_KV_STATUS_SUCCESS:
            break;
        case LLAMA_KV_STATUS_FAILED_PREPARE:
            LLAMA_LOG_WARN("%s: no KV slot for %u tokens "
                           "(reduce batch size or increase context)\n", __func__, n_tokens);
            return 1;
        default:
            LLAMA_LOG_ERROR("%s: KV cache error (status %d)\n",
                __func__, (int)mctx->get_status());
            return -2;
    }

    // ── Step 4: process each microbatch ──────────────────────────────────────
    int64_t out_row = 0;  // next free row in the logits output buffer

    do {
        const auto & ubatch = mctx->get_ubatch();

        // Commit KV slot assignments for this microbatch.
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply KV cache state\n", __func__);
            return -3;
        }

        // Build → Execute.
        ggml_cgraph * gf = build_graph(ubatch, mctx.get());
        if (!gf) {
            return -2;
        }

        const bool        batched = (ubatch.n_tokens > 1);  // prefill vs. decode path
        const ggml_status status  = execute_graph(gf, batched);
        if (status == GGML_STATUS_ABORTED) return  2;
        if (status != GGML_STATUS_SUCCESS)  return -3;

        // Copy all logit rows for this microbatch from GPU to the host output buffer.
        // The graph produces logits for every token, so copy ubatch.n_tokens rows.
        // ggml_backend_tensor_get_async is non-blocking; synchronize() completes it.
        auto * t_logits = gf_res->t_logits;
        if (logits.data && t_logits) {
            auto * be = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            float * out_ptr = logits.data + out_row * n_vocab;
            ggml_backend_tensor_get_async(be, t_logits, out_ptr, 0,
                                          ubatch.n_tokens * n_vocab * sizeof(float));
        }
        out_row += ubatch.n_tokens;

    } while (mctx->next());

    // ── Step 5: batch_pos → output_row mapping ───────────────────────────────
    // Since every token position produces a logit row, the mapping is trivial:
    // row i in the logits buffer = batch position i.
    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = (int32_t)i;
    }

    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// build_graph — construct the ggml compute graph for one microbatch
//
// Three phases:
//   1. model.build_graph()              — create the DAG of ggml ops
//   2. ggml_backend_sched_alloc_graph() — assign ops to CPU/GPU, pre-allocate
//                                         all intermediate tensor buffers
//   3. gf_res->set_inputs()             — write token IDs, KV scatter indices,
//                                         and the attention mask into device buffers
//
// Returns null on allocation failure.
// ─────────────────────────────────────────────────────────────────────────────

ggml_cgraph * llama_context::build_graph(
        const llama_ubatch           & ubatch,
        const llama_kv_cache_context * mctx) {

    gf_res->reset();
    ggml_backend_sched_reset(sched.get());

    const auto gparams = make_graph_params(ubatch, mctx);
    ggml_cgraph * gf   = model.build_graph(gparams);
    if (!gf) {
        LLAMA_LOG_ERROR("%s: model.build_graph() failed\n", __func__);
        return nullptr;
    }

    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_alloc_graph() failed\n", __func__);
        return nullptr;
    }

    gf_res->set_inputs(&ubatch, mctx, cparams.causal_attn);
    return gf;
}

// ─────────────────────────────────────────────────────────────────────────────
// execute_graph — run the compute graph on CPU/GPU
//
// "batched" selects which thread configuration to use:
//   true  — prefill (many tokens):  n_threads_batch, threadpool_batch
//   false — decode  (one token):    n_threads,       threadpool
//
// The async variant returns immediately; synchronize() is needed before
// reading results. llama_get_logits_ith calls synchronize() automatically.
// ─────────────────────────────────────────────────────────────────────────────

ggml_status llama_context::execute_graph(ggml_cgraph * gf, bool batched) {
    const int32_t   n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t      tp = batched ? threadpool_batch         : threadpool;

    if (backend_cpu) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        using set_tp_fn = void (*)(ggml_backend_t, ggml_threadpool_t);
        auto * set_tp = (set_tp_fn)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_tp) {
            set_tp(backend_cpu, tp);
        }
    }

    for (const auto & fn : set_n_threads_fns) {
        fn.second(fn.first, n_threads);
    }

    return ggml_backend_sched_graph_compute_async(sched.get(), gf);
}

// ─────────────────────────────────────────────────────────────────────────────
// Output buffer management
// ─────────────────────────────────────────────────────────────────────────────

void llama_context::alloc_output_buffer(uint32_t n_out) {
    const int64_t n_vocab = model.vocab.n_tokens();
    const size_t  need    = (size_t)n_out * n_vocab * sizeof(float);
    const size_t  have    = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;

    if (need > have) {
        if (buf_output) {
            synchronize();
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(
            ggml_backend_cpu_buffer_type(), need));
        if (!buf_output) {
            LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB output buffer\n",
                __func__, need / (1024.0 * 1024.0));
            logits.data = nullptr;
            return;
        }
    }

    if (buf_output) {
        ggml_backend_buffer_clear(buf_output.get(), 0);
        logits.data = (float *)ggml_backend_buffer_get_base(buf_output.get());
        logits.size = (size_t)n_out * n_vocab;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Graph parameter helpers
// ─────────────────────────────────────────────────────────────────────────────

uint32_t llama_context::graph_max_nodes() const {
    // Upper bound: ~5 node groups per transformer layer per batch token.
    return std::max(8192u, 5u * model.hparams.n_layer * cparams.n_batch);
}

llm_graph_params llama_context::make_graph_params(
        const llama_ubatch           & ubatch,
        const llama_kv_cache_context * mctx) const {
    return {
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.mctx        =*/ mctx,
        /*.res         =*/ gf_res.get(),
    };
}


