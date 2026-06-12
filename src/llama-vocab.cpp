// llama-vocab.cpp
//
// Minimal vocabulary implementation for the educational transformer runtime.
//
// The original llama-vocab.cpp was 4112 lines and implemented BPE, SentencePiece,
// WordPiece, RWKV, and UGM tokenizers, plus regex pre-tokenization for ~50
// different model families. All of that is gone.
//
// What remains:
//   load()          — read the token string array from the GGUF file
//   n_tokens()      — vocabulary size (inlined in the header)
//   token_to_piece  — token ID → text string, two overloads
//   tokenize        — text → token IDs via whitespace split + exact-match lookup
//
// The C-API functions declared in include/llama.h are thin wrappers at the
// bottom of this file.

#include "llama-vocab.h"
#include "llama-model-loader.h"
#include "llama-impl.h"
#include "gguf.h"

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

const std::string llama_vocab::EMPTY;

// ─────────────────────────────────────────────────────────────────────────────
// load — populate id_to_token and token_to_id from GGUF
//
// GGUF stores the vocabulary as three parallel arrays:
//   "tokenizer.ggml.tokens"     — one string per token (required)
//   "tokenizer.ggml.scores"     — float score per token (optional, used by SPM)
//   "tokenizer.ggml.bos_token_id" / "tokenizer.ggml.eos_token_id" — special IDs
//
// The token string at index i is the text for token ID i.
// ─────────────────────────────────────────────────────────────────────────────

void llama_vocab::load(llama_model_loader & ml) {
    struct gguf_context * ctx = ml.metadata;

    const int token_idx = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (token_idx == -1) {
        throw std::runtime_error("cannot find tokenizer vocab in model file");
    }

    const uint32_t n = gguf_get_arr_n(ctx, token_idx);

    // Scores are optional (SentencePiece uses them; GPT-style models typically don't).
    const int score_idx = gguf_find_key(ctx, "tokenizer.ggml.scores");
    const float * scores = (score_idx != -1)
        ? (const float *)gguf_get_arr_data(ctx, score_idx)
        : nullptr;

    id_to_token.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        std::string word = gguf_get_arr_str(ctx, token_idx, i);
        if (word.empty()) {
            LLAMA_LOG_WARN("%s: empty token at index %u\n", __func__, i);
            word = "[EMPTY_" + std::to_string(i) + "]";
        }
        token_to_id[word]   = (int)i;
        id_to_token[i].text  = std::move(word);
        id_to_token[i].score = scores ? scores[i] : 0.0f;
    }

    // Special token IDs — fall back to defaults (1 / 2) if not present in file.
    {
        int idx = gguf_find_key(ctx, "tokenizer.ggml.bos_token_id");
        if (idx >= 0) special_bos_id = (llama_token)gguf_get_val_u32(ctx, idx);

        idx = gguf_find_key(ctx, "tokenizer.ggml.eos_token_id");
        if (idx >= 0) special_eos_id = (llama_token)gguf_get_val_u32(ctx, idx);
    }

    LLAMA_LOG_INFO("%s: loaded vocab with %u tokens (bos=%d, eos=%d)\n",
                   __func__, n, special_bos_id, special_eos_id);
}

// ─────────────────────────────────────────────────────────────────────────────
// token_to_piece — return the text string for a given token ID
// ─────────────────────────────────────────────────────────────────────────────

const std::string & llama_vocab::token_to_piece(llama_token id) const {
    if (id < 0 || (uint32_t)id >= id_to_token.size()) {
        return EMPTY;
    }
    return id_to_token[id].text;
}

// ─────────────────────────────────────────────────────────────────────────────
// tokenize — split text on whitespace, look up each word in token_to_id
//
// This is the simplest possible tokenizer: each whitespace-delimited word
// must be an exact entry in the vocabulary. Words not in the vocabulary
// produce token ID -1 (unknown). Real models use BPE/SPM to split unknown
// words into known sub-word tokens, but that is not needed here.
//
// Returns the token count on success, or -(required count) if the output
// buffer is too small (mirrors the contract of the production tokenizer).
// ─────────────────────────────────────────────────────────────────────────────

int32_t llama_vocab::tokenize(
        const char * text, int32_t text_len,
        llama_token * tokens, int32_t n_tokens_max,
        bool /*add_special*/, bool /*parse_special*/) const {

    std::vector<llama_token> result;
    std::istringstream ss(std::string(text, (size_t)text_len));
    std::string word;
    while (ss >> word) {
        auto it = token_to_id.find(word);
        result.push_back(it != token_to_id.end() ? (llama_token)it->second : -1);
    }

    const int32_t n = (int32_t)result.size();
    if (n > n_tokens_max) {
        return -n;
    }
    for (int32_t i = 0; i < n; ++i) {
        tokens[i] = result[i];
    }
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// token_to_piece (buffer overload) — write the token's text into a char buffer
//
// Does NOT write a null terminator (matches the production API contract).
// Returns the number of bytes written, or -(required bytes) if buf is too small.
// ─────────────────────────────────────────────────────────────────────────────

int32_t llama_vocab::token_to_piece(
        llama_token token, char * buf, int32_t length,
        int32_t /*lstrip*/, bool /*special*/) const {
    const std::string & text = token_to_piece(token);
    const int32_t n = (int32_t)text.size();
    if (n > length) {
        return -n;
    }
    memcpy(buf, text.data(), n);
    return n;
}

