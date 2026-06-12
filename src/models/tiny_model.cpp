// models/tiny_model.cpp
//
// Minimal educational transformer runtime.
//
// This file is meant to be readable in one sitting. It teaches three things:
//   1. tiny_vocab     — what a vocabulary is and how tokenization works
//   2. load_arch_tensors — the complete list of weight tensors in the model
//   3. graph constructor — how the forward-pass compute graph is built
//
// Architecture (uniform across all layers — no per-layer variation):
//   token_embd → n_layer × (RMSNorm + MultiHeadAttn + SwiGLU FFN) → output_norm → lm_head
//
// Demo configuration (matches the hardcoded values in llama_hparams defaults):
//   n_embd  = 128   hidden-state dimension
//   n_head  = 4     number of attention heads (head_dim = 128/4 = 32)
//   n_ff    = 512   FFN intermediate dimension
//   n_layer = 1     one transformer block
//
// No positional encoding: attention is position-unaware (pure content-based).
// No RoPE, no GQA, no MoE, no sliding-window attention, no multimodal layers.

#include "models.h"

#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// tiny_vocab — a self-contained pedagogical vocabulary
//
// Production llama.cpp uses llama_vocab, which supports BPE, SentencePiece,
// and WordPiece tokenizers loaded from GGUF. tiny_vocab shows the essential
// concept: a bidirectional map between token strings and integer IDs.
//
// Encoding: split on whitespace → each word becomes one token ID.
// Decoding: join IDs back with spaces.
//
// Example:
//   tiny_vocab vocab;
//   vocab.add("hello"); vocab.add("world");
//
//   std::vector<int> ids = vocab.encode("hello world");  // → {0, 1}
//   std::string text     = vocab.decode(ids);            // → "hello world"
// ─────────────────────────────────────────────────────────────────────────────

struct tiny_vocab {
    std::vector<std::string>            id_to_token;  // index → word string
    std::unordered_map<std::string,int> token_to_id;  // word string → index

    void add(const std::string & token) {
        token_to_id[token] = (int)id_to_token.size();
        id_to_token.push_back(token);
    }

    // Split text on whitespace. Unknown words map to -1 (out-of-vocabulary).
    std::vector<int> encode(const std::string & text) const {
        std::istringstream stream(text);
        std::vector<int> ids;
        std::string word;
        while (stream >> word) {
            auto it = token_to_id.find(word);
            ids.push_back(it != token_to_id.end() ? it->second : -1);
        }
        return ids;
    }

    // Join IDs back to text. Unknown IDs render as "<unk>".
    std::string decode(const std::vector<int> & ids) const {
        std::string out;
        for (int i = 0; i < (int)ids.size(); ++i) {
            if (i) out += ' ';
            if (ids[i] < 0 || ids[i] >= (int)id_to_token.size()) {
                out += "<unk>";
            } else {
                out += id_to_token[ids[i]];
            }
        }
        return out;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// load_arch_hparams — architecture-specific hyperparameter loading
//
// The base class load_hparams() already reads n_embd, n_layer, n_attn_heads,
// n_ffn_dim, and f_norm_rms_eps from the GGUF file. Nothing extra is needed
// for the tiny model architecture.
// ─────────────────────────────────────────────────────────────────────────────

void llama_model_tiny::load_arch_hparams(llama_model_loader & /*ml*/) {}

// ─────────────────────────────────────────────────────────────────────────────
// load_arch_tensors — the complete catalogue of tensors in a tiny_model file
//
// ml.register_tensor(name, shape):
//   - finds the tensor in the GGUF index by its literal name
//   - verifies the stored shape matches what we declared here
//   - returns a ggml_tensor* descriptor (data is loaded later by load_tensors)
//
// Reading this function tells you everything that must be in the GGUF file:
//
//   "token_embedding"         — global embedding table     [n_embd, n_vocab]
//   "blk.<il>.norm1"          — pre-attention RMSNorm      [n_embd]
//   "blk.<il>.attention_wq"   — Q projection               [n_embd, n_embd]
//   "blk.<il>.attention_wk"   — K projection               [n_embd, n_embd]
//   "blk.<il>.attention_wv"   — V projection               [n_embd, n_embd]
//   "blk.<il>.attention_wo"   — output projection          [n_embd, n_embd]
//   "blk.<il>.norm2"          — pre-FFN RMSNorm            [n_embd]
//   "blk.<il>.ffn_gate"       — SwiGLU gate   [n_embd, n_ff]
//   "blk.<il>.ffn_up"         — SwiGLU value  [n_embd, n_ff]
//   "blk.<il>.ffn_down"       — SwiGLU output [n_ff,   n_embd]
//   "norm_final"              — final RMSNorm              [n_embd]
//   "output_projection"       — LM head                   [n_embd, n_vocab]
//
// With n_layer=1 the per-layer names resolve to "blk.0.attention_wq" etc.
// ─────────────────────────────────────────────────────────────────────────────

void llama_model_tiny::load_arch_tensors(llama_model_loader & ml) {
    const int64_t n_embd  = hparams.n_embd;
    const int64_t n_ff    = hparams.n_ff();
    const int64_t n_vocab = vocab.n_tokens();

    // Global embedding table: one row per vocabulary token.
    tok_embd = ml.register_tensor("token_embedding", {n_embd, n_vocab});

    // Per-layer tensors. With n_layer=1 this loop runs exactly once.
    for (int il = 0; il < (int)hparams.n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        llama_layer & layer = layers[il];

        layer.attn_norm = ml.register_tensor(b + "norm1",        {n_embd});

        layer.wq = ml.register_tensor(b + "attention_wq", {n_embd, n_embd});
        layer.wk = ml.register_tensor(b + "attention_wk", {n_embd, n_embd});
        layer.wv = ml.register_tensor(b + "attention_wv", {n_embd, n_embd});
        layer.wo = ml.register_tensor(b + "attention_wo", {n_embd, n_embd});

        layer.ffn_norm = ml.register_tensor(b + "norm2",    {n_embd});
        layer.ffn_gate = ml.register_tensor(b + "ffn_gate", {n_embd, n_ff});
        layer.ffn_up   = ml.register_tensor(b + "ffn_up",   {n_embd, n_ff});
        layer.ffn_down = ml.register_tensor(b + "ffn_down", {  n_ff, n_embd});
    }

    output_norm = ml.register_tensor("norm_final",         {n_embd});
    output      = ml.register_tensor("output_projection",  {n_embd, n_vocab});
}

// ─────────────────────────────────────────────────────────────────────────────
// graph — the forward-pass compute graph
//
// build_transformer() constructs the full DAG of ggml operations:
//
//   x = embedding_lookup(input_ids)            [n_embd, n_tokens]
//   for each layer:
//     residual = x
//     x = rms_norm(x, layer.attn_norm)
//     x = multi_head_attention(x, layer.wq/wk/wv, layer.wo)
//     x = x + residual                         ← attention residual connection
//     residual = x
//     x = rms_norm(x, layer.ffn_norm)
//     x = swiglu_ffn(x, layer.ffn_gate, layer.ffn_up, layer.ffn_down)
//     x = x + residual                         ← FFN residual connection
//   x = rms_norm(x, output_norm)
//   logits = x @ output_projection.T           [n_vocab, n_tokens]
//
// "Build" ≠ "execute": this function creates ggml tensor nodes and edges.
// The actual matrix multiplications run when ggml_backend_graph_compute()
// is called on the resulting graph.
// ─────────────────────────────────────────────────────────────────────────────

llama_model_tiny::graph::graph(
        const llama_model      & model,
        const llm_graph_params & params)
    : llm_graph_context(params) {
    build_transformer(model);
}

std::unique_ptr<llm_graph_context> llama_model_tiny::build_arch_graph(
        const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}
