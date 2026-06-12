#include "llama-batch.h"
#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-vocab.h"

#include <cassert>

// ─────────────────────────────────────────────────────────────────────────────
// llama_batch_allocr
// ─────────────────────────────────────────────────────────────────────────────

llama_batch_allocr::llama_batch_allocr() {
    seq_pos.resize(LLAMA_MAX_SEQ);
}

bool llama_batch_allocr::init(
        const llama_batch    & batch_inp,
        const llama_vocab    & vocab,
        const llama_kv_cache * memory,
        uint32_t               n_seq_max,
        bool                   output_all) {
    clear();

    batch = batch_inp;

    GGML_ASSERT(batch.n_tokens > 0);

    // ── Validate input batch ─────────────────────────────────────────────────

    if (n_seq_max > LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %d > %d\n", __func__, n_seq_max, LLAMA_MAX_SEQ);
        return false;
    }

    if (batch.token) {
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (batch.token[i] < 0 || (uint32_t) batch.token[i] >= vocab.n_tokens()) {
                LLAMA_LOG_ERROR("%s: invalid token[%d] = %d\n", __func__, i, batch.token[i]);
                return false;
            }
        }
    }

    if (batch.seq_id) {
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
                if (batch.seq_id[i][s] < 0 || batch.seq_id[i][s] >= (llama_seq_id) n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id[%d][%d] = %d >= %d\n",
                            __func__, i, s, batch.seq_id[i][s], (llama_seq_id) n_seq_max);
                    return false;
                }
            }
        }
    }

    // ── Auto-generate missing fields ─────────────────────────────────────────

    if (!batch.n_seq_id) {
        n_seq_id.resize(batch.n_tokens);
        for (int32_t i = 0; i < batch.n_tokens; i++) {
            n_seq_id[i] = seq_id_0.size();
        }
        batch.n_seq_id = n_seq_id.data();
    }

    if (!batch.seq_id) {
        seq_id.resize(batch.n_tokens + 1);
        seq_id[batch.n_tokens] = nullptr;
        for (int32_t i = 0; i < batch.n_tokens; i++) {
            seq_id[i] = seq_id_0.data();
        }
        batch.seq_id = seq_id.data();
    }

    if (!batch.pos) {
        pos.resize(batch.n_tokens);

        // Start each sequence at (last cached position + 1), or 0 if empty.
        llama_pos p0[LLAMA_MAX_SEQ];
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            p0[s] = memory ? memory->seq_pos_max(s) + 1 : 0;
        }

        for (int32_t i = 0; i < batch.n_tokens; i++) {
            const llama_seq_id sid = batch.seq_id[i][0];
            pos[i] = p0[sid];
            for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
                p0[batch.seq_id[i][s]] = pos[i] + 1;
            }
        }

        batch.pos = pos.data();
    }

    if (!batch.logits) {
        if (output_all) {
            output.resize(batch.n_tokens, true);
        } else {
            output.resize(batch.n_tokens, false);
            output[output.size() - 1] = true;
        }
        batch.logits = output.data();
    } else if (output_all) {
        bool warn = false;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (batch.logits[i] == 0) warn = true;
        }
        if (warn) {
            LLAMA_LOG_WARN("%s: output_all requested but some tokens not marked as outputs -> overriding\n", __func__);
            output.resize(batch.n_tokens, true);
            batch.logits = output.data();
        }
    }

    // ── Compute stats ────────────────────────────────────────────────────────

    this->n_seq_max = n_seq_max;

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        n_outputs += batch.logits[i] != 0;
    }

    // Build per-token sequence-membership bitsets and per-sequence position sets.
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        seq_set_t cur;
        for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
            const llama_seq_id sid = batch.seq_id[i][s];
            cur.set(sid);
            seq_pos[sid].insert(batch.pos[i]);
        }
        seq_set.push_back(cur);
    }

    // ── Consistency checks ───────────────────────────────────────────────────

    // Enforce KV cache continuity: the batch must begin exactly one position
    // past the last cached position for each sequence.  A gap would expose
    // empty cache slots to attention; an overlap would silently corrupt cached
    // K/V data for those positions.
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (seq_pos[s].empty()) continue;

        const llama_pos p0 = memory ? memory->seq_pos_max(s) : -1;

        if (p0 >= 0 && seq_pos_min(s) != p0 + 1) {
            LLAMA_LOG_ERROR(
                    "%s: sequence %d positions are not consecutive:\n"
                    " - last cached position for sequence %d: %d\n"
                    " - first batch position for sequence %d: %d\n"
                    " required: batch_start = cached_max + 1\n",
                    __func__, s, s, p0, s, seq_pos_min(s));
            return false;
        }

        if (seq_pos_max(s) - seq_pos_min(s) + 1 > (int) seq_pos[s].size()) {
            LLAMA_LOG_ERROR("%s: sequence %d positions are not continuous\n", __func__, s);
            return false;
        }
    }

    // Enforce non-decreasing positions within each sequence and consistent
    // sequence-set membership (a token's sequence set cannot change mid-sequence).
    {
        seq_set_t cur_seq_set[LLAMA_MAX_SEQ];
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            cur_seq_set[s].set(); // all bits: accept any initial token
        }

        llama_pos cur_seq_pos[LLAMA_MAX_SEQ];
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            cur_seq_pos[s] = -1;
        }

        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            const llama_pos p = batch.pos[i];

            for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
                const llama_seq_id sid = batch.seq_id[i][s];

                cur_seq_set[sid] &= seq_set[i];

                if (cur_seq_set[sid].none()) {
                    LLAMA_LOG_ERROR("%s: sequence %d belongs to incompatible sequence sets\n",
                            __func__, sid);
                    return false;
                }

                if (p < cur_seq_pos[sid]) {
                    LLAMA_LOG_ERROR("%s: sequence %d positions are decreasing\n", __func__, sid);
                    return false;
                }

                cur_seq_pos[sid] = p;
            }
        }
    }

    split_reset();

    return true;
}

llama_ubatch llama_batch_allocr::ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs) {
    const uint32_t n_tokens = n_seq_tokens * n_seqs;

    clear();
    split_reset();

    auto udata = std::make_shared<llama_ubatch::data_t>();

    udata->token   .resize(n_tokens);
    udata->pos     .resize(n_tokens);
    udata->n_seq_id.resize(n_tokens);
    udata->seq_id  .resize(n_tokens);
    udata->output  .resize(n_tokens);

    llama_ubatch res {
        /*.n_tokens     =*/ n_tokens,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seqs       =*/ n_seqs,
        /*.token        =*/ udata->token.data(),
        /*.pos          =*/ udata->pos.data(),
        /*.n_seq_id     =*/ udata->n_seq_id.data(),
        /*.seq_id       =*/ udata->seq_id.data(),
        /*.output       =*/ udata->output.data(),
        /*.data         =*/ std::move(udata),
    };

    return res;
}

// ── Accessors ────────────────────────────────────────────────────────────────

const llama_batch & llama_batch_allocr::get_batch()     const { return batch; }
uint32_t            llama_batch_allocr::get_n_tokens()  const { return batch.n_tokens; }
uint32_t            llama_batch_allocr::get_n_outputs() const { return n_outputs; }
uint32_t            llama_batch_allocr::get_n_used()    const { return n_used; }

std::vector<int32_t> & llama_batch_allocr::get_out_ids() { return out_ids; }

llama_pos llama_batch_allocr::seq_pos_min(llama_seq_id seq_id) const {
    return seq_pos[seq_id].empty() ? -1 : *seq_pos[seq_id].begin();
}

llama_pos llama_batch_allocr::seq_pos_max(llama_seq_id seq_id) const {
    return seq_pos[seq_id].empty() ? -1 : *seq_pos[seq_id].rbegin();
}

// ── Microbatch splitting ─────────────────────────────────────────────────────

void llama_batch_allocr::split_reset() {
    out_ids.clear();
    n_used = 0;
    used.clear();
    used.resize(get_n_tokens(), false);
}

// Partition the batch into microbatches of at most n_ubatch tokens.
//
// Processes tokens left to right.  Returns an empty ubatch (n_tokens == 0)
// once all tokens have been consumed.
//
// Why microbatching: the QK^T intermediate during attention is
//   [n_kv, n_tokens, n_head] — scaling as O(n_tokens × n_kv).
// Capping n_tokens ≤ n_ubatch keeps this tensor from overflowing GPU memory
// during prefill without changing the output (each microbatch still reads
// the full KV cache).
llama_ubatch llama_batch_allocr::split_simple(uint32_t n_ubatch) {
    uint32_t cur_idx = 0;
    while (cur_idx < used.size() && used[cur_idx]) {
        ++cur_idx;
    }

    if (cur_idx >= used.size()) {
        return {}; // all tokens consumed
    }

    std::vector<int32_t> idxs;

    while (true) {
        idxs.push_back(cur_idx);
        used[cur_idx] = true;
        ++n_used;
        ++cur_idx;

        if (cur_idx >= used.size()) break;
        if (idxs.size() >= n_ubatch)  break;
    }

    return ubatch_add(idxs, idxs.size());
}

// ── Internal helpers ─────────────────────────────────────────────────────────

void llama_batch_allocr::clear() {
    n_outputs = 0;

    batch = {};

    pos     .clear();
    n_seq_id.clear();
    seq_id  .clear();
    output  .clear();

    for (auto & cur : seq_pos) {
        cur.clear();
    }

    seq_set.clear();
}

// Build an owned llama_ubatch from the selected token indices.
llama_ubatch llama_batch_allocr::ubatch_add(
        const std::vector<int32_t> & idxs, uint32_t n_seqs) {
    const uint32_t n_tokens = idxs.size();

    assert(n_tokens % n_seqs == 0);

    auto udata = std::make_shared<llama_ubatch::data_t>();

    udata->token   .resize(n_tokens);
    udata->pos     .resize(n_tokens);
    udata->n_seq_id.resize(n_tokens);
    udata->seq_id  .resize(n_tokens);
    udata->output  .resize(n_tokens);

    udata->seq_id_data.reserve(n_tokens);

    for (size_t i = 0; i < idxs.size(); ++i) {
        udata->token[i]     = batch.token[idxs[i]];
        udata->pos[i]       = batch.pos[idxs[i]];
        udata->n_seq_id[i]  = batch.n_seq_id[idxs[i]];
        udata->output[i]    = batch.logits[idxs[i]];

        for (int s = 0; s < udata->n_seq_id[i]; ++s) {
            udata->seq_id_data.push_back(batch.seq_id[idxs[i]][s]);
        }

        if (udata->output[i]) {
            out_ids.push_back(idxs[i]);
        }
    }

    // Assign seq_id[i] to point into the flat seq_id_data buffer.
    llama_seq_id * ptr = udata->seq_id_data.data();
    for (size_t i = 0; i < idxs.size(); ++i) {
        udata->seq_id[i] = ptr;
        ptr += udata->n_seq_id[i];
    }

    llama_ubatch res {
        /*.n_tokens     =*/ n_tokens,
        /*.n_seq_tokens =*/ n_tokens / n_seqs,
        /*.n_seqs       =*/ n_seqs,
        /*.token        =*/ udata->token.data(),
        /*.pos          =*/ udata->pos.data(),
        /*.n_seq_id     =*/ udata->n_seq_id.data(),
        /*.seq_id       =*/ udata->seq_id.data(),
        /*.output       =*/ udata->output.data(),
        /*.data         =*/ std::move(udata),
    };

    return res;
}

// ─────────────────────────────────────────────────────────────────────────────
// Public C API
// ─────────────────────────────────────────────────────────────────────────────

struct llama_batch llama_batch_get_one(llama_token * tokens, int32_t n_tokens) {
    return {
        /*n_tokens =*/ n_tokens,
        /*token    =*/ tokens,
        /*pos      =*/ nullptr,
        /*n_seq_id =*/ nullptr,
        /*seq_id   =*/ nullptr,
        /*logits   =*/ nullptr,
    };
}

struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t n_seq_max) {
    llama_batch batch = {
        /*n_tokens =*/ 0,
        /*token    =*/ nullptr,
        /*pos      =*/ nullptr,
        /*n_seq_id =*/ nullptr,
        /*seq_id   =*/ nullptr,
        /*logits   =*/ nullptr,
    };

    batch.token    = (llama_token *)    malloc(sizeof(llama_token)      * n_tokens_alloc);
    batch.pos      = (llama_pos *)      malloc(sizeof(llama_pos)        * n_tokens_alloc);
    batch.n_seq_id = (int32_t *)        malloc(sizeof(int32_t)          * n_tokens_alloc);
    batch.seq_id   = (llama_seq_id **) malloc(sizeof(llama_seq_id *)   * (n_tokens_alloc + 1));
    for (int i = 0; i < n_tokens_alloc; ++i) {
        batch.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id) * n_seq_max);
    }
    batch.seq_id[n_tokens_alloc] = nullptr;
    batch.logits = (int8_t *) malloc(sizeof(int8_t) * n_tokens_alloc);

    return batch;
}

void llama_batch_free(struct llama_batch batch) {
    free(batch.token);
    free(batch.pos);
    free(batch.n_seq_id);
    if (batch.seq_id) {
        for (int i = 0; batch.seq_id[i] != nullptr; ++i) {
            free(batch.seq_id[i]);
        }
        free(batch.seq_id);
    }
    free(batch.logits);
}
