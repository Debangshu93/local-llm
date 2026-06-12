#pragma once

// llama-kv-cache.h — per-token K/V storage for transformer attention.
//
// The KV cache holds the key and value vectors produced by each transformer
// layer for every past token.  When decoding token t+1, attention attends over
// the cached K and V from tokens 0..t without recomputing them.
//
// Layout (per layer):
//
//   layers[il].k : F16 [n_embd, kv_size]   — n_embd = head_dim × n_head
//   layers[il].v : F16 [n_embd, kv_size]
//
// Each row is one slot.  A slot holds the K (or V) vector for one token.
// Slots are identified by a flat index 0..kv_size-1.
//
// Slot allocation:
//   cells         — occupancy + sequence metadata for each slot
//   head          — ring-buffer cursor: next position to search from
//
// A cell can hold data for multiple sequence IDs (prefix sharing).
// seq_cp() marks source cells as also belonging to the destination sequence,
// so both sequences can attend the shared prefix without copying any data.
//
// Graph integration:
//   kv_idxs[i] = slot index for token i   (scatter-writes K and V)
//   kq_mask[j, i] = 0 or -inf             (controls attention visibility)

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"

#include <memory>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// llama_kv_status — result of init_batch()
// ─────────────────────────────────────────────────────────────────────────────
enum llama_kv_status {
    LLAMA_KV_STATUS_SUCCESS        = 0,
    LLAMA_KV_STATUS_FAILED_PREPARE = 1,  // cache too full; evict with seq_rm()
    LLAMA_KV_STATUS_FAILED_COMPUTE = 2,  // graph execution failed
};

class llama_kv_cache_context;

struct llama_cparams;
struct llama_hparams;
struct llama_model;

// ─────────────────────────────────────────────────────────────────────────────
// llama_kv_cache
// ─────────────────────────────────────────────────────────────────────────────
class llama_kv_cache {
public:
    // Slot assignment for one microbatch.
    // idxs[i] = which cache slot token i will write its K/V into.
    struct slot_info {
        std::vector<uint32_t> idxs;

        bool     empty() const { return idxs.empty(); }
        size_t   size()  const { return idxs.size(); }
        uint32_t head()  const { GGML_ASSERT(!idxs.empty()); return idxs[0]; }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    llama_kv_cache(
        const llama_model & model,
              ggml_type     type_k,
              ggml_type     type_v,
              bool          offload,
              uint32_t      kv_size,
              uint32_t      n_pad);

    ~llama_kv_cache() = default;

    // ── Batch lifecycle ───────────────────────────────────────────────────────

    // Split the batch into microbatches and reserve KV slots.
    // Returns a context; check get_status() before iterating.
    std::unique_ptr<llama_kv_cache_context> init_batch(
            llama_batch_allocr & balloc,
            uint32_t             n_ubatch);

    // Return a fully-occupied context for ggml_backend_sched_reserve().
    // This builds the worst-case graph so the scheduler can pre-allocate.
    std::unique_ptr<llama_kv_cache_context> init_full();

    // ── Sequence management ───────────────────────────────────────────────────

    void clear(bool data);

    // Remove tokens in [p0, p1) from seq_id.  p0 < 0 = start, p1 < 0 = end.
    bool seq_rm  (llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // Mark all cells occupied by seq_id_src in [p0, p1) as also belonging to
    // seq_id_dst.  No data is copied — both sequences share the same slots.
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);

    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // ── Cache metadata ────────────────────────────────────────────────────────

    uint32_t  get_size() const;
    ggml_type type_k()   const;
    ggml_type type_v()   const;

    // Number of cache slots to present to attention.
    // Padded to a multiple of n_pad (min 256) so the graph shape stays
    // constant across decode steps, enabling ggml graph reuse.
    uint32_t get_n_kv() const;

    // ── Graph build API ───────────────────────────────────────────────────────

    // Return a [head_dim, n_head, n_kv] view of layer il's K (or V) cache.
    // The graph reads this to attend over all past tokens.
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const;

    // Scatter k_cur / v_cur into the reserved slots.
    // cur shape: [head_dim, n_head, n_tokens].  kv_idxs: [n_tokens].
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * kv_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * kv_idxs, int32_t il) const;

    // ── Input tensor API ─────────────────────────────────────────────────────

    // Allocate a [n_tokens] I64 input tensor for slot indices.
    // K and V use the same indices (non-transposed V layout).
    ggml_tensor * build_input_kv_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    // Fill dst with sinfo.idxs — called at runtime before each graph execution.
    void set_input_kv_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;

    // ── Internal slot management (also used by llama_kv_cache_context) ────────

    // Find empty slots for one microbatch.  Non-contiguous search (ring buffer).
    slot_info find_slot(const llama_ubatch & ubatch) const;

    // Write token metadata into the reserved slots.
    // Called from context::apply() just before graph execution.
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    // Find slots for all ubatches without permanently modifying the cache.
    // Uses speculative apply + restore so each ubatch avoids slots claimed by
    // earlier ubatches in the same batch.
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

private:
    const llama_model  & model;
    const llama_hparams & hparams;

    struct kv_layer {
        ggml_tensor * k;
        ggml_tensor * v;
    };

    // n_pad: graph shape is rounded up to a multiple of max(n_pad, 256)
    const uint32_t n_pad;

    // ggml contexts + allocated backend buffers (one entry per buffer type)
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // Ring-buffer search cursor.  Points to the slot to try next in find_slot.
    uint32_t head = 0;

    // Per-slot occupancy and sequence membership.
    llama_kv_cells cells;

    // One K/V tensor pair per transformer layer.
    std::vector<kv_layer> layers;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;
};

// ─────────────────────────────────────────────────────────────────────────────
// llama_kv_cache_context — ephemeral state for one batch's slot assignments.
//
// Drives the microbatch loop in llama_context::run_batch():
//
//   mctx = kv->init_batch(balloc, n_ubatch)
//   do {
//       mctx->apply()           // commit slot assignments; update n_kv
//       build_graph(*mctx)      // build ggml DAG from slot info
//       execute_graph()
//   } while (mctx->next())
//
// Separating this from llama_kv_cache makes the distinction clear:
//   llama_kv_cache  — persistent K/V data that lives across requests
//   llama_kv_cache_context — which slots the current batch is using
// ─────────────────────────────────────────────────────────────────────────────
class llama_kv_cache_context {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    explicit llama_kv_cache_context(llama_kv_status status);  // error path

    explicit llama_kv_cache_context(llama_kv_cache * kv);     // init_full path

    llama_kv_cache_context(                                    // init_batch path
            llama_kv_cache *            kv,
            slot_info_vec_t             sinfos,
            std::vector<llama_ubatch>   ubatches);

    ~llama_kv_cache_context() = default;

    // Advance to the next microbatch.  Returns false when all are processed.
    bool next();

    // Commit slot assignments and update n_kv.
    // Must be called before build_graph() for each microbatch.
    bool apply();

    llama_kv_status       get_status() const;
    const llama_ubatch  & get_ubatch() const;
    uint32_t              get_n_kv()   const;

    // ── Forwarding wrappers (add current slot info to each kv-> call) ─────────

    ggml_type type_k() const;
    ggml_type type_v() const;

    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * kv_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * kv_idxs, int32_t il) const;

    ggml_tensor * build_input_kv_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void          set_input_kv_idxs  (ggml_tensor  * dst, const llama_ubatch * ubatch) const;

    void set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;

private:
    llama_kv_status status;

    llama_kv_cache * kv = nullptr;

    size_t i_cur = 0;               // index of the current microbatch

    slot_info_vec_t           sinfos;
    std::vector<llama_ubatch> ubatches;

    // How many cache slots to expose to attention for the current microbatch.
    // Kept as a field so get_n_kv() is O(1) after apply() sets it.
    uint32_t n_kv = 0;
};
