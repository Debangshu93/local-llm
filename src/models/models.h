#pragma once

#include "llama-model.h"
#include "llama-graph.h"
#include "llama-model-loader.h"

#include <memory>

// ─────────────────────────────────────────────────────────────────────────────
// llama_model_tiny
//
// The single supported architecture: a minimal educational transformer.
//   token_embd → n_layer×(RMSNorm+MHA+SwiGLU FFN) → output_norm → lm_head
//
// No RoPE, no GQA, no MoE. Every parameter is uniform across all layers.
// Tensor names are literal strings (no generated GGUF name templates).
// ─────────────────────────────────────────────────────────────────────────────
struct llama_model_tiny : public llama_model {
    explicit llama_model_tiny(const struct llama_model_params & params)
        : llama_model(params) {}

    // Read architecture-specific hyperparameters from GGUF (e.g. n_attn_heads).
    void load_arch_hparams(llama_model_loader & ml) override;

    // Register all weight tensors with the model loader.
    void load_arch_tensors(llama_model_loader & ml) override;

    // Inner class: constructs the forward-pass compute graph.
    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(
            const llm_graph_params & params) const override;
};
