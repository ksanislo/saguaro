// include/saguaro_qfn/kernels/sm61_batch_attn.hpp - a decode window of several --batch slots on Pascal: a sparse-attention
// layer's block scores, K/V fetch and attention in one launch each for every slot's rows, in place of one of each per
// row.  The setting sm61_batch_attn, off by default.
//
// Bit for bit the launches it replaces (qsa_block_scores, kv_stream_resolve, qsa_decode_attn_batch, a row a call); the
// top-k between them (qsa_block_topk) already takes rows of several slots.  Each function returns false when it does not
// take the window; it has launched nothing then and the caller runs today's launches.  Without the fetch the attention
// must go row by row too: today a row attends right after its own fetch, before the next row's can evict its blocks.
#pragma once

#include "saguaro_qfn/kernels/kv_stream.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels::batch_attn {

constexpr int kMaxRows = 8;    // a window's rows (kAttnRowsMax)
constexpr int kMaxSlots = 8;

/// The card rule is attn_p40's and scores_p40's own: a Pascal card (compute capability 6.x), both settings on.  Only the
/// P40 (6.1) is measured.  `cc_major` 0: the query failed.  Always false in an AMD build.
constexpr bool takes_card(bool sm61_batch_attn, bool attn_p40, bool scores_p40, int cc_major) {
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
    (void) sm61_batch_attn; (void) attn_p40; (void) scores_p40; (void) cc_major;
    return false;
#else
    return sm61_batch_attn && attn_p40 && scores_p40 && cc_major == 6;
#endif
}

/// The windows taken: 2 to 8 slots with at least one row each, 8 rows at most together.  One slot alone keeps today's
/// launches (its rows share a launch already).
constexpr bool takes_window(const int* ntok, int slots) {
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
    (void) ntok; (void) slots;
    return false;
#else
    if (slots < 2 || slots > kMaxSlots) return false;
    int rows = 0;
    for (int i = 0; i < slots; ++i) {
        if (ntok[i] < 1) return false;
        rows += ntok[i];
    }
    return rows <= kMaxRows;
#endif
}

/// The K/V taken: int8 codes, FP32 indexer keys (the formats of attn_p40 and scores_p40), every slot of the window alike.
constexpr bool takes_kv(int fmt, bool fp16_keys) {
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
    (void) fmt; (void) fp16_keys;
    return false;
#else
    return fmt == kKvInt8 && !fp16_keys;
#endif
}

/// The window of blocks a slot streams with (`n_slots`; 0: its K/V is resident) holds every block its rows can name, and
/// the 1,024 a sweep of kv_stream_resolve looks at.  The engine maps 5,120 at least, enough for 8 rows of Qwen4-35B-A3B.
constexpr bool takes_blocks(int64_t n_slots, int ntok, int64_t cap, int64_t page_size) {
#if defined(SAGUARO_USE_HIP) || defined(__HIPCC__)
    (void) n_slots; (void) ntok; (void) cap; (void) page_size;
    return false;
#else
    return n_slots == 0 || (n_slots >= 1024 && n_slots >= ntok * (cap / page_size + 2));
#endif
}

/// Why a window is not taken, for the engine's count: a refusal by these rules is not a window left behind.
enum class Refusal { kNone, kRows, kKv, kBlocks };

/// One layer of a window's slots.  Rows [first[i], first[i] + ntok[i]) of every row array are slot i's, slot after slot.
struct Slots {
    int n = 0;
    int first[kMaxSlots] = {}, ntok[kMaxSlots] = {};
    const float* pooled[kMaxSlots] = {};   ///< the slot's indexer keys
    const float* dead[kMaxSlots] = {};
    QsaAttnPools pools[kMaxSlots];
    KvStreamMap map[kMaxSlots];            ///< n_slots 0: the slot's K/V is fully resident, nothing to fetch
    KvHostPools host[kMaxSlots];
};

/// takes_card for the current device and the settings in force, asked once per device.
bool on();

/// The first rule of the three above that `slots` breaks.  kNone: scores, fetch and attend take it.
Refusal refusal(const Slots& slots, int64_t cap, const QsaShapes& s);

/// Every row's block scores: one kernel launch.
bool scores(const Slots& slots, const float* q_idx, const int32_t* steps, int64_t max_blocks, const QsaShapes& s,
            float* scores, void* stream);

/// Every block that a slot's rows chose, resident together: two kernel launches (the maps, the copies), none when no slot
/// streams.  Refused when a slot's window of blocks is smaller than its rows could name (ntok * (cap / page_size + 2)).
bool fetch(const Slots& slots, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, void* stream);

/// Every row's attention over its own slot's K/V: two kernel launches (the chunks, their merge).
bool attend(const Slots& slots, const float* q, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
            float* scratch, float* attn, void* stream);

}  // namespace strata::kernels::batch_attn
