#pragma once

#include "llama.h"

#include <cstdint>

#define LLAMA_MAX_SEQ 256

// Runtime parameters for one inference context.
// Derived from llama_context_params and model hparams during construction.
struct llama_cparams {
    uint32_t n_ctx;           // total context length in tokens
    uint32_t n_ctx_seq;       // context per sequence
    uint32_t n_batch;         // max tokens per llama_decode call
    uint32_t n_ubatch;        // max tokens per microbatch (internal split unit)
    uint32_t n_seq_max;       // max concurrent sequences
    int32_t  n_threads;       // threads for single-token decode
    int32_t  n_threads_batch; // threads for multi-token prefill

    bool causal_attn; // true for decoder-only (GPT-style) models
    bool offload_kqv; // offload KV cache tensors to GPU
    bool flash_attn;  // use flash attention kernel
    bool kv_unified;  // single flat KV buffer layout (vs per-layer)
};
