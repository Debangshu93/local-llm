#pragma once

// llama-vocab.h
//
// Vocabulary: a bidirectional mapping between token IDs (integers) and token
// strings, loaded from the "tokenizer.ggml.tokens" array in the GGUF file.
//
// The full llama.cpp vocabulary supported BPE, SentencePiece, WordPiece, and
// RWKV tokenizers (4112 lines). For the educational runtime only the data
// needed by the rest of the pipeline is kept:
//
//   - n_tokens()       — vocabulary size (used to size logits buffers)
//   - token_to_piece() — token ID → text string (used in debug logs / C API)
//   - load()           — populate from GGUF
//   - token_bos/eos()  — special token IDs
//   - tokenize()       — text → token IDs (simple word-boundary lookup)
//   - token_to_piece() — token → char buffer (C API, for writing pieces out)
//
// Tokenization algorithm: whitespace split, then exact-match lookup in
// token_to_id. Returns -1 for any word not found in the vocabulary.
// Real BPE/SPM algorithms are not needed for the demo forward pass.

#include "llama.h"

#include <string>
#include <unordered_map>
#include <vector>

struct llama_model_loader;

struct llama_vocab {
    struct token_data {
        std::string text;
        float       score = 0.0f;
    };

    // Primary storage: one entry per token ID.
    std::vector<token_data>             id_to_token;
    // Reverse map for tokenization (word → id).
    std::unordered_map<std::string,int> token_to_id;

    // Special tokens (read from GGUF; defaults are LLaMA-style 1/2).
    llama_token special_bos_id = 1;
    llama_token special_eos_id = 2;

    // ── loading ──────────────────────────────────────────────────────────────

    void load(llama_model_loader & ml);

    // ── queries ───────────────────────────────────────────────────────────────

    uint32_t n_tokens() const { return (uint32_t)id_to_token.size(); }

    // Returns the text of a token by ID (empty string if out of range).
    const std::string & token_to_piece(llama_token id) const;

    llama_token token_bos() const { return special_bos_id; }
    llama_token token_eos() const { return special_eos_id; }

    // ── tokenization / detokenization ────────────────────────────────────────
    // (mirrors the public C API — see include/llama.h)

    int32_t tokenize(
                   const char * text,
                      int32_t   text_len,
                  llama_token * tokens,
                      int32_t   n_tokens_max,
                         bool   add_special,
                         bool   parse_special) const;

    int32_t token_to_piece(
                  llama_token   token,
                         char * buf,
                      int32_t   length,
                      int32_t   lstrip,
                         bool   special) const;

private:
    static const std::string EMPTY;
};
