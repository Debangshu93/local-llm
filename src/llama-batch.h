#pragma once

// llama-batch.h — user batch validation, filling, and microbatch splitting.
//
// The public llama_batch API is sparse: fields may be null meaning
// "auto-generate from context."  llama_batch_allocr resolves all nulls,
// validates the result against the KV cache, then partitions the batch into
// microbatches via split_simple().
//
// Pipeline:
//
//   User provides llama_batch (token IDs + optional pos/seq_id/logits)
//       ↓
//   llama_batch_allocr::init()  — fill nulls, validate positions vs. KV cache
//       ↓
//   split_reset() + split_simple() loop — one llama_ubatch per graph execution
//       ↓
//   KV cache slot allocation + graph build + execute

#include "llama.h"
#include "llama-cparams.h"

class llama_kv_cache;
class llama_vocab;

#include <array>
#include <bitset>
#include <memory>
#include <set>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// llama_ubatch — token data for one microbatch
//
// Microbatching bounds GPU peak memory.  The QK^T attention intermediate
// scales as n_tokens × n_kv × n_head × sizeof(float), so capping n_tokens
// to n_ubatch keeps it tractable.  Each microbatch still reads the full KV
// cache; only Q is limited to n_ubatch tokens.
//
// Fields read by the KV cache and graph builder:
//   n_tokens          — tokens in this microbatch
//   token[i]          — vocabulary index of token i
//   pos[i]            — sequence position of token i
//   n_seq_id[i]       — how many sequences own token i (> 1 for prefix sharing)
//   seq_id[i][s]      — sequence IDs owning token i
//   output[i]         — 1 = produce logits for this position
// ─────────────────────────────────────────────────────────────────────────────
struct llama_ubatch {
    uint32_t n_tokens;     // total tokens
    uint32_t n_seq_tokens; // tokens per sequence group (always 1 from split_simple)
    uint32_t n_seqs;       // sequence groups (equals n_tokens from split_simple)

    //                          // size               | val
    llama_token  *  token;      // [n_tokens]         | token id
    llama_pos    *  pos;        // [n_tokens]         | sequence position
    int32_t      *  n_seq_id;   // [n_tokens]         | sequences owning this token
    llama_seq_id ** seq_id;     // [n_tokens][s]      | sequence ids
    int8_t       *  output;     // [n_tokens]         | 1 = produce logits

    struct data_t {
        std::vector<llama_token>    token;
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id *> seq_id;      // pointers into seq_id_data
        std::vector<int8_t>         output;

        std::vector<llama_seq_id>   seq_id_data; // backing store for seq_id pointers
    };

    // Owns the vectors above when produced by split_simple() or ubatch_reserve().
    std::shared_ptr<data_t> data;
};

// ─────────────────────────────────────────────────────────────────────────────
// llama_batch_allocr — fills, validates, and splits a user llama_batch
// ─────────────────────────────────────────────────────────────────────────────
class llama_batch_allocr {
public:
    llama_batch_allocr();

    // Validate and fill the batch.  Returns false on any error.
    // memory: if non-null, used to enforce position continuity vs. the KV cache.
    bool init(
            const llama_batch    & batch_inp,
            const llama_vocab    & vocab,
            const llama_kv_cache * memory,
            uint32_t               n_seq_max,
            bool                   output_all);

    const llama_batch & get_batch()     const;
    uint32_t            get_n_tokens()  const;
    uint32_t            get_n_outputs() const;
    uint32_t            get_n_used()    const;

    std::vector<int32_t> & get_out_ids();

    // Min/max position seen for each sequence in the current batch.
    // Used by the KV cache position-continuity check.
    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // Reset the split cursor.  Call once before the microbatch loop.
    void split_reset();

    // Return the next microbatch of at most n_ubatch tokens.
    // Returns n_tokens == 0 when the full batch has been consumed.
    llama_ubatch split_simple(uint32_t n_ubatch);

    // Build a worst-case dummy ubatch for ggml_backend_sched_reserve().
    llama_ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

private:
    void clear();

    // Build an owned llama_ubatch from the selected batch indices.
    llama_ubatch ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs);

    llama_batch           batch;

    uint32_t n_seq_max = 0;
    uint32_t n_outputs = 0;

    std::array<llama_seq_id, 1> seq_id_0 = {{ 0 }}; // default when batch.seq_id is null

    // Storage for auto-generated fields (nulls resolved by init()).
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<int8_t>         output;

    using pos_set_t = std::set<llama_pos>;
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // seq_pos[s]: set of all positions for sequence s in this batch.
    // Enables O(1) seq_pos_min/max and the KV cache continuity check.
    std::vector<pos_set_t> seq_pos;

    // seq_set[i]: bitmask of sequence IDs owning token i.
    // Used for the non-decreasing-position validation in init().
    std::vector<seq_set_t> seq_set;

    std::vector<int32_t> out_ids; // output token indices in split order

    uint32_t        n_used = 0;
    std::vector<bool> used;       // used[i]: token i has been assigned to a microbatch
};
