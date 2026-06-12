#pragma once

#include <cstdint>

// Hyperparameters for the educational transformer.
//
// All values are uniform across layers — no per-layer variation.
// Accessor methods with a layer-index parameter are kept for API
// compatibility with llama-kv-cache.cpp; they ignore the index.

struct llama_hparams {
    bool     no_alloc    = false;
    uint32_t n_ctx_train = 2048;  // context length the model was trained on
    uint32_t n_embd      = 512;   // hidden-state (embedding) dimension
    uint32_t n_layer     = 4;     // number of transformer blocks
    float    f_norm_rms_eps = 1e-5f; // RMSNorm epsilon
    bool     causal_attn = true;

    // Stored values for attention and FFN (same for every layer).
    uint32_t n_attn_heads = 8;    // number of Q/K/V attention heads
    uint32_t n_ffn_dim    = 2048; // FFN intermediate ("hidden") dimension

    // ── Simple derived quantities ────────────────────────────────────────────

    // Per-head dimension (Q, K, and V all share the same size).
    uint32_t n_embd_head() const { return n_embd / n_attn_heads; }

    // ── Layer-indexed accessors (index ignored — uniform across all layers) ──
    // These exist so llama-kv-cache.cpp and llama-context.cpp compile without
    // changes. A student reading the transformer code can treat them as plain
    // scalars.

    uint32_t n_head   (uint32_t = 0) const { return n_attn_heads; }
    uint32_t n_head_kv(uint32_t = 0) const { return n_attn_heads; } // no GQA
    uint32_t n_ff     (uint32_t = 0) const { return n_ffn_dim; }

    uint32_t n_embd_head_k(uint32_t = 0) const { return n_embd_head(); }
    uint32_t n_embd_head_v(uint32_t = 0) const { return n_embd_head(); }

    // Full-attention KV dimension = head_dim × n_heads = n_embd.
    uint32_t n_embd_k_gqa(uint32_t = 0) const { return n_embd; }
    uint32_t n_embd_v_gqa(uint32_t = 0) const { return n_embd; }

    // KV cache metadata (all layers participate, no variable sizes).
    uint32_t n_layer_kv          ()             const { return n_layer; }
    bool     has_kv              (uint32_t)     const { return true; }
    bool     is_n_embd_v_gqa_variable()         const { return false; }
    uint32_t n_embd_v_gqa_max    ()             const { return n_embd; }
    bool     is_mla              ()             const { return false; }
    uint32_t n_rot               (uint32_t = 0) const { return n_embd_head(); }
    uint32_t n_gqa               (uint32_t = 0) const { return 1; }

    // Used by llama_context.cpp and the public C API.
    uint32_t n_embd_inp() const { return n_embd; }
    uint32_t n_embd_out() const { return n_embd; }

    // Each token carries one position scalar (no multi-dim positions).
    uint32_t n_pos_per_embd() const { return 1; }
};
