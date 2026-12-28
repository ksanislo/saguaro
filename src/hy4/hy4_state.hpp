// src/hy4/hy4_state.hpp - a conversation's state as the model host keeps it (Options::external_state): what a position
// takes in each part and where a layer's rows start.  The engine binds its layers by it and models/hy4 declares the
// parts by it.  (No GPU: models/hy4/tests/hy4_spec_test.cpp.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hy4 {

// the tokens before a position the Engram lookup reads: a ring by position (an n-gram has at most 8 tokens)
inline constexpr int kStateTail = 8;

struct StateShape {
    size_t row_b = 0;            // a latent row's bytes
    size_t pool_b = 0;           // a pooled key's value's bytes
    int ix_dim = 0, kpool = 1;
    int64_t ring = 0;            // the rings' rows
    std::vector<int> swa;        // a trunk layer: 1 sliding window, 0 indexed

    // (unit 6) the drafter's state: hring - the trunk's last states the MTP block reads a position later (ring
    // rows of n_embd F32) - and the MTP block's own rows, laid out as an indexed trunk layer's (a latent row a
    // position, pooled keys a group, the value | gate ring) or, where the block is a sliding-window layer, its
    // latent rows as a ring's.  draft false where the conversation carries no drafter's state: the engine with
    // no MTP block ignores the view's draft pointers, and the family declares no draft parts.
    bool draft = false;
    bool mtp_swa = false;        // the MTP block is a sliding-window layer (its latent rows are a ring's)
    size_t hring_b = 0;          // ring x n_embd x 4
    size_t mtp_kv_b = 0;         // the block's latent rows: a ring's bytes (mtp_swa) or latent_cell() a position
    size_t mtp_pool_b = 0;       // pool_cell() a position (0 when mtp_swa)
    size_t mtp_ring_b = 0;       // the value | gate ring's bytes, 256-rounded as ring_bytes (0 when mtp_swa)

    int indexed() const {
        int n = 0;
        for (int s : swa) n += s ? 0 : 1;
        return n;
    }
    // the bytes of one position in one indexed layer's run
    size_t latent_cell() const { return row_b; }
    size_t pool_cell() const { return (size_t) ix_dim * pool_b / (size_t) kpool; }
    bool whole() const { return kpool > 0 && ((size_t) ix_dim * pool_b) % (size_t) kpool == 0; }
    // a layer's ring in the fixed part (256-byte steps, as the engine's own buffers)
    size_t ring_bytes(int il) const {
        const size_t b = (size_t) ring * (swa[(size_t) il] ? row_b : 2 * (size_t) ix_dim * pool_b);
        return (b + 255) & ~(size_t) 255;
    }
    size_t ring_at(int il) const {
        size_t at = 0;
        for (int i = 0; i < il; ++i) at += ring_bytes(i);
        return at;
    }
    size_t rings_bytes() const { return ring_at((int) swa.size()); }
};

// the rings' rows for a context, a chunk and a slack
inline int64_t state_ring(int64_t max_ctx, int n_swa, int slack, int chunk) {
    const int64_t r = (int64_t) n_swa + (slack > chunk ? slack : chunk);
    return r < max_ctx ? r : max_ctx;
}

// one conversation's memory for a call: `cells` positions a run in latent and pool
struct StateView {
    uint8_t* latent = nullptr;
    uint8_t* pool = nullptr;
    uint8_t* rings = nullptr;
    const int32_t* tail = nullptr;   // (host) token at position p in slot p % kStateTail
    // (unit 6) the drafter's state, as StateShape's draft fields lay it out: hring (the trunk's last states, ring
    // rows of n_embd F32) and the MTP block's rows (its latent rows, its pooled keys, its value | gate ring).
    // Null where the conversation carries none; the engine binds them when its MTP block is loaded and refuses
    // a bind that lacks them then (their absence is a refusal of the drafters, not a silent zero).
    uint8_t* hring = nullptr;
    size_t hring_bytes = 0;
    uint8_t* mtp_kv = nullptr;       // the block's latent rows: a ring's (mtp_swa) or a row a position
    size_t mtp_kv_bytes = 0;
    uint8_t* mtp_pool = nullptr;     // its pooled indexer keys, a row a completed group (0 bytes when mtp_swa)
    size_t mtp_pool_bytes = 0;
    uint8_t* mtp_ivg = nullptr;      // its value | gate ring rows (0 bytes when mtp_swa)
    size_t mtp_ivg_bytes = 0;
    // (unit 6) the drafter's mark and the conversation's tokens, as the family's seat helper carries them:
    // mtp_done - the MTP block's rows in this view are valid up to position mtp_done, contiguous from 0 (the
    // engine's own mtp_done, per conversation: bind_state names it, clamped to the position it binds; a mark
    // above it claims rows the conversation never reached).  -1: none known, the engine binds 0 (the next
    // pass re-derives what the rings still hold, as a fresh conversation's first draft does).  The family
    // carries it in SeqView::mark - the Store keeps that through parks and saves (QFN's RoPE level rides the
    // same slot, models/qfn/qfn_host_engine.cpp).  text - the conversation's tokens [0, text_n), host memory:
    // the engine's catch-up rows (draft(), mtp_catch_up) read the tokens the 8-slot tail does not reach.
    // Null: the tail's 8, as before.
    int64_t mtp_done = -1;
    const int32_t* text = nullptr;
    int64_t text_n = 0;
    int64_t cells = 0;
    size_t latent_bytes = 0, pool_bytes = 0, rings_bytes = 0;   // what the three hold
};

// whether a view holds `cells` positions of this shape and pos is one of them
inline bool state_holds(const StateShape& s, const StateView& v, int64_t pos, std::string& err) {
    const size_t nix = (size_t) s.indexed();
    auto runs = [&](const uint8_t* p, size_t have, size_t cell) {   // (by division: no product to overflow)
        return nix == 0 || cell == 0 || (p != nullptr && have / nix / cell >= (size_t) v.cells);
    };
    if (!s.whole() || v.cells < 0 || v.tail == nullptr || pos < 0 || pos > v.cells) {
        err = "position " + std::to_string(pos) + " of a state of " + std::to_string(v.cells) + " positions";
        return false;
    }
    if (!runs(v.latent, v.latent_bytes, s.latent_cell()) || !runs(v.pool, v.pool_bytes, s.pool_cell()) ||
        v.rings == nullptr || v.rings_bytes < s.rings_bytes()) {
        err = "the conversation's memory is smaller than its " + std::to_string(v.cells) + " positions (latent " +
              std::to_string(v.latent_bytes) + ", ix_pool " + std::to_string(v.pool_bytes) + ", rings " +
              std::to_string(v.rings_bytes) + " bytes; the rings take " + std::to_string(s.rings_bytes()) + ")";
        return false;
    }
    // (unit 6) the drafter's state: hring and the MTP block's rows, when the shape carries them
    if (s.draft) {
        const bool ok = v.hring != nullptr && v.hring_bytes >= s.hring_b && v.mtp_kv != nullptr &&
                        v.mtp_kv_bytes >= (s.mtp_swa ? s.mtp_kv_b : (size_t) v.cells * s.mtp_kv_b) &&
                        (s.mtp_swa || ((v.mtp_pool != nullptr && v.mtp_pool_bytes >= (size_t) v.cells * s.mtp_pool_b) &&
                                       (v.mtp_ivg != nullptr && v.mtp_ivg_bytes >= s.mtp_ring_b)));
        if (!ok) {
            err = "the conversation's memory carries no drafter's state (hring " + std::to_string(s.hring_b) +
                  " bytes, the MTP block's rows beside it)";
            return false;
        }
    }
    return true;
}

// n tokens from position pos on into a tail (the last kStateTail stay)
inline void tail_put(int32_t* tail, int64_t pos, const int32_t* ids, size_t n) {
    for (size_t i = n > (size_t) kStateTail ? n - kStateTail : 0; i < n; ++i) tail[(pos + (int64_t) i) % kStateTail] = ids[i];
}

}  // namespace hy4
