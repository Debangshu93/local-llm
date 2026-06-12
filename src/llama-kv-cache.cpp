// llama-kv-cache.cpp — key/value cache for transformer attention.
//
// See llama-kv-cache.h for the data layout and overall design.

#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
              ggml_type     type_k,
              ggml_type     type_v,
              bool          offload,
              uint32_t      kv_size,
              uint32_t      n_pad)
    : model(model), hparams(model.hparams), n_pad(n_pad) {

    GGML_ASSERT(kv_size % std::max(n_pad, 1u) == 0);

    cells.resize(kv_size);

    // Each layer gets its own K and V tensor: [n_embd, kv_size].
    // n_embd = head_dim × n_head encodes all heads in one flat row.
    //
    // Using a map keyed by buffer type groups layers that land on the same
    // device into a single allocation, avoiding one allocation per layer.
    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_cmp> ctx_map;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) return it->second.get();

        ggml_init_params p = {
            /*.mem_size   =*/ size_t(2u * hparams.n_layer * ggml_tensor_overhead()),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(p);
        if (!ctx) return nullptr;
        ctx_map.emplace(buft, ctx);
        return ctx;
    };

    // Resolve the KV buffer type once: GPU if offloading, CPU otherwise.
    // All layers use the same device — the simplified model has no per-layer routing.
    ggml_backend_buffer_type_t kv_buft = ggml_backend_cpu_buffer_type();
    if (offload) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                kv_buft = ggml_backend_dev_buffer_type(dev);
                LLAMA_LOG_DEBUG("%s: KV cache on device: %s\n", __func__, ggml_backend_dev_name(dev));
                break;
            }
        }
    }

    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
        const uint32_t n_embd_k = hparams.n_embd_k_gqa();
        const uint32_t n_embd_v = hparams.n_embd_v_gqa();

        ggml_context * ctx = ctx_for_buft(kv_buft);
        if (!ctx) throw std::runtime_error("failed to create ggml context for kv cache");

        ggml_tensor * k = ggml_new_tensor_2d(ctx, type_k, n_embd_k, kv_size);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, type_v, n_embd_v, kv_size);
        ggml_format_name(k, "cache_k_l%d", il);
        ggml_format_name(v, "cache_v_l%d", il);

        layers.push_back({ k, v });
    }

    // Allocate one backend buffer per device and zero-initialise to avoid NaNs.
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf;
        if (model.hparams.no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, 0);
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t))
                t->buffer = buf;
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        }
        if (!buf) throw std::runtime_error("failed to allocate buffer for kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n",
            __func__, ggml_backend_buffer_name(buf),
            ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);

        ggml_backend_buffer_clear(buf, 0);
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }

    LLAMA_LOG_INFO("%s: size = %7.2f MiB (%u slots, %u layers), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n",
        __func__,
        (float)(size_k_bytes() + size_v_bytes()) / (1024.f * 1024.f),
        kv_size, (uint32_t)layers.size(),
        ggml_type_name(type_k), (float)size_k_bytes() / (1024.f * 1024.f),
        ggml_type_name(type_v), (float)size_v_bytes() / (1024.f * 1024.f));
}

// ─────────────────────────────────────────────────────────────────────────────
// Sequence management
// ─────────────────────────────────────────────────────────────────────────────

void llama_kv_cache::clear(bool data) {
    cells.reset();
    head = 0;
    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    if (seq_id >= 0) {
        GGML_ASSERT(seq_id < LLAMA_MAX_SEQ);
        uint32_t new_head = cells.size();
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) continue;
            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) new_head = i;
            }
        }
        if (new_head != cells.size() && new_head < head) head = new_head;
    } else {
        // seq_id == -1: remove all sequences
        uint32_t new_head = cells.size();
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) continue;
            cells.rm(i);
            if (new_head == cells.size()) new_head = i;
        }
        if (new_head != cells.size() && new_head < head) head = new_head;
    }
    return true;
}

// Copy the KV state of seq_id_src in [p0, p1) into seq_id_dst.
//
// With a single unified cache there is no data to copy: cells already hold
// the K/V tensors for every slot.  We just tag those cells with seq_id_dst
// so the attention mask exposes them to the new sequence.  Both sequences
// then share the same physical cache slots (prefix sharing).
void llama_kv_cache::seq_cp(
        llama_seq_id seq_id_src, llama_seq_id seq_id_dst,
        llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) return;

    GGML_ASSERT(seq_id_src >= 0 && seq_id_src < LLAMA_MAX_SEQ);
    GGML_ASSERT(seq_id_dst >= 0 && seq_id_dst < LLAMA_MAX_SEQ);

    if (p0 < 0) p0 = 0;
    if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) continue;
        if (cells.seq_has(i, seq_id_src)) cells.seq_add(i, seq_id_dst);
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);
    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);
    return cells.seq_pos_max(seq_id);
}

// ─────────────────────────────────────────────────────────────────────────────
// Batch lifecycle
// ─────────────────────────────────────────────────────────────────────────────

std::unique_ptr<llama_kv_cache_context> llama_kv_cache::init_batch(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch) {

    balloc.split_reset();

    std::vector<llama_ubatch> ubatches;
    while (true) {
        auto ubatch = balloc.split_simple(n_ubatch);
        if (ubatch.n_tokens == 0) break;
        ubatches.push_back(std::move(ubatch));
    }

    if (balloc.get_n_used() < balloc.get_n_tokens()) {
        return std::make_unique<llama_kv_cache_context>(LLAMA_KV_STATUS_FAILED_PREPARE);
    }

    auto sinfos = prepare(ubatches);
    if (sinfos.empty()) {
        return std::make_unique<llama_kv_cache_context>(LLAMA_KV_STATUS_FAILED_PREPARE);
    }

    return std::make_unique<llama_kv_cache_context>(this, std::move(sinfos), std::move(ubatches));
}

std::unique_ptr<llama_kv_cache_context> llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

// ─────────────────────────────────────────────────────────────────────────────
// Slot allocation
// ─────────────────────────────────────────────────────────────────────────────

// Find n_tokens empty slots in the ring buffer.
//
// Starts from `head` (the last position we searched from).  If there are more
// free slots before head than we need, restart from 0 to keep the cache
// compact.  Returns an empty slot_info if the cache is too full.
llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    if (n_tokens > cells.size()) {
        LLAMA_LOG_ERROR("%s: n_tokens=%u > cache size=%u\n", __func__, n_tokens, cells.size());
        return {};
    }

    slot_info res;
    res.idxs.reserve(n_tokens);

    uint32_t cur = head;
    if (cur > cells.get_used() + 2 * n_tokens) cur = 0;  // restart for compactness

    uint32_t n_tested = 0;

    while (res.idxs.size() < n_tokens) {
        if (cur >= cells.size()) cur = 0;
        if (n_tested >= cells.size()) return {};  // cache full

        if (cells.is_empty(cur)) res.idxs.push_back(cur);
        cur++;
        n_tested++;
    }

    return res;
}

// Write token metadata (position, sequence IDs) into the reserved slots.
// The actual K/V tensor data is written later by cpy_k / cpy_v graph nodes.
void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    assert(sinfo.size() == (size_t) ubatch.n_tokens);

    for (uint32_t i = 0; i < sinfo.size(); ++i) {
        const uint32_t idx = sinfo.idxs[i];

        // If this slot was occupied (e.g. reuse of evicted token), clear it first.
        if (!cells.is_empty(idx)) cells.rm(idx);

        cells.pos_set(idx, ubatch.pos[i]);
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            cells.seq_add(idx, ubatch.seq_id[i][s]);
        }
    }

    head = sinfo.idxs.back() + 1;
}

// Find slots for all ubatches without permanently modifying the cache.
//
// Each ubatch is placed speculatively so that find_slot for ubatch[i+1] sees
// the slots claimed by ubatch[i] as occupied.  After finding all placements,
// the speculative changes are rolled back — apply_ubatch is called for real
// from context::apply() just before each graph execution.
llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(
        const std::vector<llama_ubatch> & ubatches) {

    struct state_t {
        slot_info                sinfo;
        uint32_t                 head_old;
        llama_kv_cells           cells_snapshot; // partial snapshot of the slots we changed
    };

    std::vector<state_t> states;
    slot_info_vec_t res;
    bool success = true;

    for (const auto & ubatch : ubatches) {
        auto sinfo = find_slot(ubatch);
        if (sinfo.empty()) { success = false; break; }

        states.push_back({ sinfo, head, cells.cp(sinfo.idxs) });
        apply_ubatch(sinfo, ubatch);
        res.push_back(std::move(sinfo));
    }

    // Restore the cache to its state before prepare() (reverse order).
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        cells.set(it->sinfo.idxs, it->cells_snapshot);
        head = it->head_old;
    }

    return success ? res : slot_info_vec_t{};
}

// ─────────────────────────────────────────────────────────────────────────────
// Cache metadata
// ─────────────────────────────────────────────────────────────────────────────

uint32_t llama_kv_cache::get_size() const { return cells.size(); }

ggml_type llama_kv_cache::type_k() const { return layers[0].k->type; }
ggml_type llama_kv_cache::type_v() const { return layers[0].v->type; }

uint32_t llama_kv_cache::get_n_kv() const {
    // Round up to the next multiple of n_pad_cur (min 256).
    // This keeps the attention tensor shape constant across decode steps so
    // ggml can reuse the compiled compute graph without reallocation.
    const uint32_t n_pad_cur = std::max(n_pad, 256u);
    return std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(cells.used_max_p1(), n_pad_cur)));
}

// ─────────────────────────────────────────────────────────────────────────────
// Graph build API
// ─────────────────────────────────────────────────────────────────────────────

// Return a [head_dim, n_head, n_kv] view of the K cache for layer il.
// Attention reads all n_kv slots regardless of which are occupied —
// the kq_mask zeroes out empty/wrong-sequence slots.
ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    auto * k = layers[il].k;
    const uint32_t head_dim = hparams.n_embd_head_k();
    const uint32_t n_head   = hparams.n_head_kv();
    const uint32_t n_embd   = k->ne[0];  // head_dim * n_head

    return ggml_view_3d(ctx, k,
        head_dim, n_head, n_kv,
        ggml_row_size(k->type, head_dim),
        ggml_row_size(k->type, n_embd),
        0);
}

// Return a [head_dim, n_head, n_kv] view of the V cache for layer il.
// Identical layout to K — both are stored as [n_embd, kv_size].
ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv) const {
    auto * v = layers[il].v;
    const uint32_t head_dim = hparams.n_embd_head_v();
    const uint32_t n_head   = hparams.n_head_kv();
    const uint32_t n_embd   = v->ne[0];

    return ggml_view_3d(ctx, v,
        head_dim, n_head, n_kv,
        ggml_row_size(v->type, head_dim),
        ggml_row_size(v->type, n_embd),
        0);
}

// Scatter k_cur [head_dim, n_head, n_tokens] into the K cache at the reserved slots.
// ggml_set_rows writes row i of k_cur into row kv_idxs[i] of the cache tensor.
ggml_tensor * llama_kv_cache::cpy_k(
        ggml_context * ctx,
        ggml_tensor  * k_cur,
        ggml_tensor  * kv_idxs,
        int32_t        il) const {
    auto * k = layers[il].k;
    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);

    // Merge [head_dim, n_head] into one [n_embd] row for scatter.
    const int64_t n_embd   = k_cur->ne[0] * k_cur->ne[1];
    const int64_t n_tokens = k_cur->ne[2];
    auto * flat = ggml_view_2d(ctx, k_cur, n_embd, n_tokens, k_cur->nb[2], 0);
    return ggml_set_rows(ctx, k, flat, kv_idxs);
}

// Scatter v_cur [head_dim, n_head, n_tokens] into the V cache at the reserved slots.
// Identical to cpy_k — V is stored in the same non-transposed layout.
ggml_tensor * llama_kv_cache::cpy_v(
        ggml_context * ctx,
        ggml_tensor  * v_cur,
        ggml_tensor  * kv_idxs,
        int32_t        il) const {
    auto * v = layers[il].v;
    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);

    const int64_t n_embd   = v_cur->ne[0] * v_cur->ne[1];
    const int64_t n_tokens = v_cur->ne[2];
    auto * flat = ggml_view_2d(ctx, v_cur, n_embd, n_tokens, v_cur->nb[2], 0);
    return ggml_set_rows(ctx, v, flat, kv_idxs);
}

// ─────────────────────────────────────────────────────────────────────────────
// Input tensor API
// ─────────────────────────────────────────────────────────────────────────────

ggml_tensor * llama_kv_cache::build_input_kv_idxs(
        ggml_context * ctx, const llama_ubatch & ubatch) const {
    auto * kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ubatch.n_tokens);
    ggml_set_input(kv_idxs);
    return kv_idxs;
}

void llama_kv_cache::set_input_kv_idxs(
        ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    GGML_ASSERT((int64_t) sinfo.size() == ubatch->n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int64_t * data = (int64_t *) dst->data;
    for (uint32_t i = 0; i < sinfo.size(); ++i) {
        data[i] = sinfo.idxs[i];
    }
}

// Build the KQ attention mask.
//
// dst shape: F32 [n_kv, n_tokens] — one row per output token.
//
// A token attends to cached slot j only when all three conditions hold:
//   1. Slot j is occupied (not empty).
//   2. Slot j belongs to the same sequence as the token.
//   3. In causal mode, the cached position is no later than the token's position.
//      Non-causal attention (e.g. encoder cross-attention) skips condition 3.
//
// Entry value:
//    0.0  — attend (slot is visible to this token)
//   -inf  — block  (slot is invisible; softmax drives it to weight 0)
void llama_kv_cache::set_input_kq_mask(
        ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const uint32_t n_tokens = ubatch->n_tokens;
    const int64_t  n_kv     = dst->ne[0];
    float        * data     = (float *) dst->data;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const llama_pos    pos_i  = ubatch->pos[i];

        for (int64_t j = 0; j < n_kv; ++j) {
            // Condition 1: slot must be occupied.
            // Condition 2: slot must belong to this sequence.
            // Condition 3: slot position must not exceed the current token (causal).
            const bool visible =
                !cells.is_empty(j) &&
                cells.seq_has(j, seq_id) &&
                (!causal_attn || cells.pos_get(j) <= pos_i);

            data[i * n_kv + j] = visible ? 0.0f : -INFINITY;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Size helpers
// ─────────────────────────────────────────────────────────────────────────────

size_t llama_kv_cache::size_k_bytes() const {
    size_t n = 0;
    for (const auto & layer : layers) n += ggml_nbytes(layer.k);
    return n;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t n = 0;
    for (const auto & layer : layers) n += layer.v ? ggml_nbytes(layer.v) : 0;
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// llama_kv_cache_context
// ─────────────────────────────────────────────────────────────────────────────

llama_kv_cache_context::llama_kv_cache_context(llama_kv_status status)
    : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(llama_kv_cache * kv)
    : status(LLAMA_KV_STATUS_SUCCESS), kv(kv) {
    // Dummy slot info covering one token — graph shape is all that matters here.
    sinfos.resize(1);
    sinfos[0].idxs.push_back(0);
    n_kv = kv->get_size();
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache *            kv,
        slot_info_vec_t             sinfos,
        std::vector<llama_ubatch>   ubatches)
    : status(LLAMA_KV_STATUS_SUCCESS), kv(kv),
      sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {}

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_KV_STATUS_SUCCESS);
    return ++i_cur < ubatches.size();
}

bool llama_kv_cache_context::apply() {
    assert(status == LLAMA_KV_STATUS_SUCCESS);
    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv = kv->get_n_kv();
    return true;
}

llama_kv_status      llama_kv_cache_context::get_status() const { return status; }
const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_KV_STATUS_SUCCESS);
    return ubatches[i_cur];
}
uint32_t llama_kv_cache_context::get_n_kv() const { return n_kv; }

ggml_type llama_kv_cache_context::type_k() const { return kv->type_k(); }
ggml_type llama_kv_cache_context::type_v() const { return kv->type_v(); }

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv);
}
ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv);
}
ggml_tensor * llama_kv_cache_context::cpy_k(
        ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * kv_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, kv_idxs, il);
}
ggml_tensor * llama_kv_cache_context::cpy_v(
        ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * kv_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, kv_idxs, il);
}
ggml_tensor * llama_kv_cache_context::build_input_kv_idxs(
        ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_kv_idxs(ctx, ubatch);
}
void llama_kv_cache_context::set_input_kv_idxs(
        ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_kv_idxs(dst, ubatch, sinfos[i_cur]);
}
void llama_kv_cache_context::set_input_kq_mask(
        ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn);
}
