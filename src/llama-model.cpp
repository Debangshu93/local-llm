// llama-model.cpp
//
// Model lifecycle: load hyperparameters, vocabulary, and weight tensors from a
// GGUF file, then create the KV cache and dispatch graph construction.
//
// Loading pipeline:
//   load_hparams()  — read n_embd, n_layer, n_head, etc. from GGUF
//   load_vocab()    — read token strings and special IDs from GGUF
//   load_tensors()  — register every weight tensor, allocate buffer, load data

#include "llama-model.h"
#include "llama-impl.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"
#include "llama-kv-cache.h"
#include "models/models.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Factory — constructs the single supported architecture.
// ─────────────────────────────────────────────────────────────────────────────

llama_model * llama_model_create(
    llama_model_loader & ml,
    const llama_model_params & params) {
    return new llama_model_tiny(params);
}

// ─────────────────────────────────────────────────────────────────────────────
// load_hparams — read transformer shape from GGUF key-value metadata
//
// GGUF stores hyperparameters as typed key-value pairs at the start of the
// file. We read only the scalars we actually use for graph construction.
// ─────────────────────────────────────────────────────────────────────────────

void llama_model::load_hparams(llama_model_loader & ml) {
    hparams.n_ctx_train = ml.read_u32("llm.context_length");
    hparams.n_embd      = ml.read_u32("llm.embedding_length");
    hparams.n_layer     = ml.read_u32("llm.block_count");

    ml.try_read_u32("llm.attention.head_count",             hparams.n_attn_heads);
    ml.try_read_u32("llm.feed_forward_length",              hparams.n_ffn_dim);
    ml.try_read_f32("llm.attention.layer_norm_rms_epsilon", hparams.f_norm_rms_eps);

    load_arch_hparams(ml);
}

// ─────────────────────────────────────────────────────────────────────────────
// load_vocab — read tokenizer tables from GGUF
// ─────────────────────────────────────────────────────────────────────────────

void llama_model::load_vocab(llama_model_loader & ml) {
    vocab.load(ml);
}

// ─────────────────────────────────────────────────────────────────────────────
// load_tensors — register every weight tensor, allocate backend buffer, load data
//
// Three sub-steps:
//   1. Select backend: GPU if available (and n_gpu_layers != 0), else CPU.
//   2. Register tensors: call load_arch_tensors(), which calls ml.register_tensor()
//      for each weight. This verifies shapes but does not allocate memory yet.
//   3. Load: ml.load(buft) allocates one contiguous buffer for all registered
//      tensors and reads their weight bytes from the file.
// ─────────────────────────────────────────────────────────────────────────────

bool llama_model::load_tensors(llama_model_loader & ml) {
    layers.resize(hparams.n_layer);

    // ── sub-step 1: select backend ───────────────────────────────────────────
    // Use the first non-CPU device when GPU offload is requested.
    ggml_backend_buffer_type_t weight_buft = ggml_backend_cpu_buffer_type();
    if (params.n_gpu_layers != 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                weight_buft = ggml_backend_dev_buffer_type(dev);
                break;
            }
        }
    }

    // ── sub-step 2: register tensors ─────────────────────────────────────────
    // load_arch_tensors() calls ml.register_tensor(name, shape) for every weight.
    // After this call the model struct (tok_embd, layers[i].wq, …) holds valid
    // ggml_tensor* pointers — but with null data until sub-step 3.
    load_arch_tensors(ml);

    // ── sub-step 3: allocate buffer and load data ────────────────────────────
    // ml.load() allocates one contiguous backend buffer for all registered tensors
    // and reads their bytes from the GGUF file.
    auto result = ml.load(weight_buft);

    // Transfer ownership to the model so tensors remain valid during inference.
    std::vector<ggml_backend_buffer_ptr> bufs;
    bufs.emplace_back(std::move(result.buf));
    ctxs_bufs.emplace_back(std::move(result.ctx), std::move(bufs));

    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// create_memory — allocate the KV cache
//
// The KV cache stores key and value vectors for all past tokens so that each
// new decode step can attend over the full context without recomputing them.
// ─────────────────────────────────────────────────────────────────────────────

llama_kv_cache * llama_model::create_memory(
        ggml_type type_k,
        ggml_type type_v,
        const llama_cparams & cparams) const {
    return new llama_kv_cache(*this, type_k, type_v, cparams.offload_kqv, cparams.n_ctx_seq, 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// build_graph — dispatch graph construction to the architecture-specific builder
// ─────────────────────────────────────────────────────────────────────────────

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> ctx = build_arch_graph(params);
    ctx->res->set_outputs();
    return ctx->res->gf;
}

llama_model_params llama_model_default_params() {
    return {
        /*.devices      =*/ nullptr,
        /*.n_gpu_layers =*/ -1,
    };
}
