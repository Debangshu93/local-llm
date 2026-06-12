#pragma once

#include "llama.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-vocab.h"

#include <memory>
#include <string>
#include <vector>

struct llama_cparams;
struct llama_ubatch;
struct llama_model_loader;
class  llama_kv_cache;

// Weight tensors for one transformer layer.
struct llama_layer {
    struct ggml_tensor * attn_norm = nullptr; // RMSNorm scale before attention

    struct ggml_tensor * wq = nullptr; // Q projection  [n_embd, n_embd]
    struct ggml_tensor * wk = nullptr; // K projection  [n_embd, n_embd]
    struct ggml_tensor * wv = nullptr; // V projection  [n_embd, n_embd]
    struct ggml_tensor * wo = nullptr; // output proj   [n_embd, n_embd]

    struct ggml_tensor * ffn_norm = nullptr; // RMSNorm scale before FFN

    struct ggml_tensor * ffn_gate = nullptr; // SwiGLU gate   [n_embd, n_ff]
    struct ggml_tensor * ffn_up   = nullptr; // SwiGLU value  [n_embd, n_ff]
    struct ggml_tensor * ffn_down = nullptr; // SwiGLU output [n_ff,   n_embd]
};

// ─────────────────────────────────────────────────────────────────────────────
// llama_model — base class for the transformer model
//
// Loading pipeline (sequential, implemented in llama-model.cpp):
//   1. load_hparams()   — read n_embd, n_layer, etc. from GGUF
//   2. load_vocab()     — read token strings from GGUF
//   3. load_tensors()   — allocate backend buffers, copy weight data
//
// Architecture-specific work is delegated via three pure virtual methods:
//   load_arch_hparams  — any extra hparams the derived model needs
//   load_arch_tensors  — declare which weight tensors exist (calls ml.register_tensor)
//   build_arch_graph   — construct the forward-pass compute graph
//
// Only one architecture is supported: llama_model_tiny (models/tiny_model.cpp).
// ─────────────────────────────────────────────────────────────────────────────
struct llama_model {
    llama_hparams hparams = {};
    llama_vocab   vocab;

    struct ggml_tensor * tok_embd    = nullptr;
    struct ggml_tensor * output_norm = nullptr;
    struct ggml_tensor * output      = nullptr;

    // Keeps the ggml contexts and backend buffers alive for the model's lifetime.
    // Populated by load_tensors(); freed when the model is destroyed.
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    std::vector<llama_layer> layers;

    explicit llama_model(const llama_model_params & params);
    virtual ~llama_model() = default;

    // Non-virtual — shared implementation in llama-model.cpp.
    void            load_hparams (llama_model_loader & ml);
    void            load_vocab   (llama_model_loader & ml);
    bool            load_tensors (llama_model_loader & ml);
    
    llama_kv_cache * create_memory(ggml_type type_k, ggml_type type_v, const llama_cparams & cparams) const;
    ggml_cgraph *   build_graph  (const llm_graph_params & params) const;

    // Pure virtual — implemented by llama_model_tiny.
    virtual void load_arch_hparams(llama_model_loader & ml) = 0;
    virtual void load_arch_tensors(llama_model_loader & ml) = 0;
    virtual std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const = 0;

protected:
    llama_model_params params;
};

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params);
