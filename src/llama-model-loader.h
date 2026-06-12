#pragma once

// llama-model-loader.h
//
// GGUF file loading for the educational transformer runtime.
//
// Four conceptual phases:
//
//   1. Open file       — constructor parses the GGUF header
//   2. Read metadata   — typed accessors for scalar key-value pairs
//   3. Register tensors — declare which weights to load (shape-verified)
//   4. Load weights    — allocate one backend buffer, copy data from file
//
// Usage (from load_arch_tensors):
//
//   tok_embd         = ml.register_tensor("token_embedding",       {n_embd, n_vocab});
//   layer.wq         = ml.register_tensor("blk.0.attention_wq",    {n_embd, n_embd});
//   ...
//   auto [ctx, buf]  = ml.load(weight_buft);   ← allocate + read all at once

#include "llama.h"
#include "llama-impl.h"
#include "ggml-cpp.h"

#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

struct llama_model_loader {
    // ── Phase 1: open file ────────────────────────────────────────────────────
    // Parses the GGUF header into `metadata` and builds tensor descriptors.
    // Weight data is NOT read here — that happens in load().
    explicit llama_model_loader(const std::string & path);

    // ── Phase 2: metadata access ───────────────────────────────────────────────
    // Read a scalar from the GGUF key-value section by its literal key name.
    // Throws std::runtime_error if the key is missing.
    uint32_t    read_u32   (const char * key) const;
    float       read_f32   (const char * key) const;
    std::string read_string(const char * key) const;
    // Returns false instead of throwing when key is absent (for optional keys).
    bool try_read_u32(const char * key, uint32_t    & out) const;
    bool try_read_f32(const char * key, float       & out) const;

    // Raw GGUF context: used by llama_vocab::load() to iterate token string arrays.
    struct gguf_context * metadata = nullptr;

    // ── Phase 3: register tensors ─────────────────────────────────────────────
    // Declare a weight tensor: look it up in the file, verify `shape` matches,
    // and return a ggml_tensor* descriptor. Data is filled during load().
    // Throws if the tensor is absent or its shape differs from what was declared.
    struct ggml_tensor * register_tensor(
            const std::string            & name,
            std::initializer_list<int64_t> shape);

    // ── Phase 4: load weights ─────────────────────────────────────────────────
    // Allocates one backend buffer (CPU or GPU) for all registered tensors
    // and reads their weight bytes from the file.
    //
    // Returns ownership of the ggml context and the backend buffer.
    // The caller (llama_model::load_tensors) stores them in ctxs_bufs
    // so their lifetime matches the model's lifetime.
    struct loaded_weights {
        ggml_context_ptr        ctx;  // tensor metadata (used by compute graph)
        ggml_backend_buffer_ptr buf;  // weight data (CPU RAM or GPU VRAM)
    };
    loaded_weights load(ggml_backend_buffer_type_t buft);

private:
    gguf_context_ptr meta_ptr;   // owns the gguf_context
    ggml_context    *meta_ctx;   // ggml tensors from gguf_init (ALL file tensors)
    ggml_context_ptr work_ctx;   // ggml tensors we actually registered
    std::ifstream    file;       // open file handle for data reads
};
