// include/saguaro_qfn/kernels/sm61_batch_gdn.hpp - a decode window of several --batch slots on Pascal: the GatedDeltaNet
// recurrence, its convolution and the commit of both in one launch for every slot, in place of one per slot (the
// commit: per slot and layer).  The setting sm61_batch_gdn, off by default.
//
// Bit for bit the launches it replaces (gdn_conv_l2_multi, gdn_step_norm_multi, gdn_conv_commit).  Each function
// returns false when it does not take the window; it has launched nothing then and the caller runs today's launches.
#pragma once

#include "saguaro_qfn/kernels/verify_kernels.hpp"

#include <cstdint>

namespace strata::kernels::batch_gdn {

constexpr int kMaxRows = 8;    // a window's rows (kVerifyMaxT; gdn_step_p40's GP_MAXT)
constexpr int kMaxSlots = 8;   // GdnGroups' arrays

/// The card rule is gdn_step_p40's own: a Pascal card (compute capability 6.x) with the gdn_p40 setting on.
/// `cc_major` 0: the query failed.  Always false in an AMD build.  Only the P40 (6.1) is measured; 6.0 is untested.
constexpr bool takes_card(bool sm61_batch_gdn, bool gdn_p40, int cc_major) {
#if defined(SAGUARO_USE_HIP)
    (void) sm61_batch_gdn; (void) gdn_p40; (void) cc_major;
    return false;
#else
    return sm61_batch_gdn && gdn_p40 && cc_major == 6;
#endif
}

/// The windows taken: 2 to 8 slots with at least one row each, 8 rows at most together.  One slot alone keeps today's
/// launches (its commit is one launch over all layers already, and its windows overlap on two cards).
constexpr bool takes_window(const int* ntok, int slots) {
#if defined(SAGUARO_USE_HIP)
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

/// takes_card for the current device and the settings in force; false beside a diagnostic switch that picks other recurrence
/// kernels (SAGUARO_GDN_SPLIT=1, SAGUARO_GDN_COMMIT_SPLIT=0, SAGUARO_DBG_GDN=1).
bool on();

/// One layer's convolution: one kernel launch for every slot's rows.  groups.state[i] is slot i's state of this layer, its
/// history `conv_off` floats in; rows [first[i], first[i] + ntok[i]) of `qkv` and `h` are the slot's.  The histories are read only.
bool conv(const GdnGroups& groups, int64_t conv_off, const float* qkv, const float* conv_w, float* h, int channels,
          int qk_heads, float eps, void* stream);

/// One layer's recurrence: one kernel launch, every row's output, the states read only.
bool step(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta, const float* z,
          const float* gamma, float eps, float* y, int h_k, int h_v, void* stream);

/// The commit of `n_layers` layers of every slot: two kernel launches (the histories, the recurrence).  Slot i keeps its
/// first *groups.keep[i] rows; groups.state[i] is its state of the first layer, layer l's `l * state_stride` floats on.
bool commit(const GdnGroups& groups, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
            const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride, int conv_channels,
            int h_k, int h_v, int n_layers, void* stream);

}  // namespace strata::kernels::batch_gdn
