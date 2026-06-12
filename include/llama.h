#pragma once

// llama.h — shared data types for the educational transformer runtime.
//
// This file contains only struct and typedef definitions.
// There are no function declarations here.
//
// Use the objects directly:
//
//   llama_model * model = load_model("model.gguf", params);
//   llama_context ctx(*model, ctx_params);
//
//   ctx.prefill(batch);
//   ctx.decode_token(next_batch);
//
//   float * logits = ctx.get_logits_ith(0);

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#define LLAMA_TOKEN_NULL  -1

typedef int32_t llama_pos;
typedef int32_t llama_token;
typedef int32_t llama_seq_id;


// ─────────────────────────────────────────────────────────────────────────────
// llama_batch — a group of tokens to process in one forward pass
//
// One batch may span multiple sequences. The scheduler will split it into
// microbatches of at most n_ubatch tokens internally.
//
//   token   : token IDs [n_tokens]
//   pos     : position of each token in its sequence (NULL → auto-tracked)
//   seq_id  : which sequence each token belongs to (NULL → all to sequence 0)
//   logits  : set logits[i] nonzero to get the output distribution for token i
// ─────────────────────────────────────────────────────────────────────────────
struct llama_batch {
    int32_t      n_tokens;
    llama_token  * token;
    llama_pos    * pos;
    int32_t      * n_seq_id;
    llama_seq_id ** seq_id;
    int8_t       * logits;
};

// Allocate a batch for n_tokens_alloc tokens, each assigned to up to n_seq_max sequences.
struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t n_seq_max);
void               llama_batch_free(struct llama_batch batch);

// ─────────────────────────────────────────────────────────────────────────────
// llama_model_params — controls GPU offloading during model weight loading
// ─────────────────────────────────────────────────────────────────────────────
struct llama_model_params {
    ggml_backend_dev_t * devices;  // nullptr = use all available devices
    int32_t n_gpu_layers;          // layers to store in VRAM (< 0 = all)
};

// ─────────────────────────────────────────────────────────────────────────────
// llama_context_params — controls context window size and threading
// ─────────────────────────────────────────────────────────────────────────────
struct llama_context_params {
    uint32_t n_ctx;            // context window length in tokens
    uint32_t n_batch;          // max tokens per decode() call
    uint32_t n_ubatch;         // max tokens per internal microbatch
    uint32_t n_seq_max;        // max concurrent sequences
    int32_t  n_threads;        // threads for single-token decode
    int32_t  n_threads_batch;  // threads for multi-token prefill
    bool offload_kqv;          // move KV cache tensors to GPU
};

// ─────────────────────────────────────────────────────────────────────────────
// Backend and model lifecycle
// ─────────────────────────────────────────────────────────────────────────────

// Load all hardware backends (CPU, CUDA, Metal, …) into the ggml registry.
// Call once before creating any model.
void llama_backend_init();

// Release quantization tables.  Call once at program exit.
void llama_backend_free();

struct llama_model;

// Parse a GGUF file and return a ready-to-use model, or nullptr on failure.
// Caller owns the returned pointer; free with `delete model`.
llama_model * llama_model_load_from_file(const char * path, llama_model_params params);
