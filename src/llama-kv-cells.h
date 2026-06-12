#pragma once

// llama-kv-cells.h — per-slot metadata for the KV cache.
//
// The KV cache consists of a fixed array of slots.  Each slot holds the K and V
// vectors for one token position.  llama_kv_cells tracks the metadata for those
// slots — which positions they hold and which sequences own them.
//
// slot state:
//   empty  — pos[i] == -1, seq[i] == 0
//   in use — pos[i] >= 0,  seq[i] has at least one bit set
//
// A slot can belong to multiple sequences simultaneously (prefix sharing).
// seq_cp() sets additional sequence bits on a slot without copying any data.

#include "llama.h"

#include <bitset>
#include <cassert>
#include <map>
#include <set>
#include <vector>

class llama_kv_cells {
public:
    void reset() {
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i] = -1;
            seq[i].reset();
        }
        used.clear();
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
        }
    }

    uint32_t size() const { return pos.size(); }

    void resize(uint32_t n) {
        pos.resize(n);
        seq.resize(n);
        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        return pos[i] == -1;
    }

    uint32_t get_used() const { return used.size(); }

    // index of the first occupied slot (0 if none)
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // index of the last occupied slot + 1 (0 if none)
    // used by get_n_kv() to determine the attention window size
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
    }

    // ── Snapshot / restore (used by prepare()) ───────────────────────────────
    //
    // Sparse snapshot of cells at the given slot indices.
    // prepare() saves a snapshot before speculatively filling slots, then
    // restores it to roll back the speculative changes.
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;
        res.resize(idxs.size());
        for (uint32_t j = 0; j < idxs.size(); ++j) {
            res.pos[j] = pos[idxs[j]];
            res.seq[j] = seq[idxs[j]];
        }
        return res;
    }

    // Restore the slots at idxs[] to the state captured by cp().
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());
        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const uint32_t idx = idxs[j];

            // Update the occupancy set.
            if (pos[idx] == -1 && other.pos[j] != -1) used.insert(idx);
            if (pos[idx] != -1 && other.pos[j] == -1) used.erase(idx);

            // Update the position→count maps for all sequences.
            if (pos[idx] != -1) seq_pos_rm(idx);
            pos[idx] = other.pos[j];
            seq[idx] = other.seq[j];
            if (pos[idx] != -1) seq_pos_add(idx);
        }
    }

    // ── Cell lifecycle ────────────────────────────────────────────────────────

    // Remove a non-empty cell from all sequences.
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();
        pos[i] = -1;
        used.erase(i);
    }

    // Remove seq_id from cell i.  Returns true if the cell is now empty.
    // Call only if the cell contains seq_id.
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, pos[i]);

        if (seq[i].none()) {
            pos[i] = -1;
            used.erase(i);
            return true;
        }
        return false;
    }

    // Number of sequences sharing cell i.
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);
        return seq[i].count();
    }

    // Returns true if cell i belongs to seq_id.
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);
        return seq[i].test(seq_id);
    }

    // Add seq_id to a non-empty cell that does not yet contain it.
    // Used by seq_cp() to implement prefix sharing without data copies.
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, pos[i]);
    }

    // Return the single sequence ID of cell i.
    // Call only for cells that belong to exactly one sequence.
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) return s;
        }
        return -1;
    }

    // ── Position queries ──────────────────────────────────────────────────────

    // Minimum position held by seq_id across all slots (-1 if not present).
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);
        if (seq_pos[seq_id].empty()) return -1;
        return seq_pos[seq_id].begin()->first;
    }

    // Maximum position held by seq_id across all slots (-1 if not present).
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);
        if (seq_pos[seq_id].empty()) return -1;
        return seq_pos[seq_id].rbegin()->first;
    }

    // Position stored in cell i.  Call only for non-empty cells.
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);
        return pos[i];
    }

    // True if cell i is non-empty and its position is within [p0, p1).
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());
        return pos[i] >= p0 && pos[i] < p1;
    }

    // Write position p into an empty cell.
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;
        used.insert(i);
    }

private:
    // Indices of occupied slots — maintained for O(1) get_used() and O(log n)
    // used_min()/used_max_p1() queries.
    std::set<uint32_t> used;

    // pos[i]: token position stored in slot i, or -1 if empty.
    std::vector<llama_pos> pos;

    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // seq[i]: bitmask of which sequence IDs occupy slot i.
    std::vector<seq_set_t> seq;

    // seq_pos[s]: maps position → reference count for sequence s.
    // Maintained so seq_pos_min()/seq_pos_max() are O(log n) via begin()/rbegin().
    // A position can appear more than once (e.g. repeated positions in vision inputs
    // or when prefix-shared slots are counted from multiple sequences).
    std::map<llama_pos, int> seq_pos[LLAMA_MAX_SEQ];

    void seq_pos_dec(llama_seq_id s, llama_pos p) {
        auto it = seq_pos[s].find(p);
        assert(it != seq_pos[s].end());
        if (--it->second == 0) seq_pos[s].erase(it);
    }

    void seq_pos_inc(llama_seq_id s, llama_pos p) {
        seq_pos[s][p]++;
    }

    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) seq_pos_dec(s, pos[i]);
        }
    }

    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) seq_pos_inc(s, pos[i]);
        }
    }
};
