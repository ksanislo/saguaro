// include/strata/core/compiled_geo.hpp - the one place the compiled engine's sizes are written.
//
// The default build is Qwen3.8-Flash-Next's shape.  -DSAGUARO_GEO_QWEN4=ON (CMake) compiles the same sources a second
// time for Qwen4-35B-A3B (saguaro-qfn-qwen4): same graph, smaller widths.  Every per-file constexpr block and derived
// literal of the compiled path reads these; with the define off each evaluates to the value it had before.
// Dependency-free on purpose: CUDA, HIP, Metal-host and CPU sources include it.
#pragma once

namespace strata::geo {

#if defined(SAGUARO_GEO_QWEN4)
inline constexpr bool kQwen4 = true;
inline constexpr int kN = 2048;        // n_embd
inline constexpr int kLayers = 40;     // the trunk (the GGUF's blk.40 is the MTP/NextN block)
inline constexpr int kNHead = 16;      // query heads
inline constexpr int kVHeads = 32;     // GDN value heads
inline constexpr int kLR = 256;        // hc_lr
inline constexpr int kNE = 256;        // routed experts
inline constexpr int kTopK = 8;        // experts per token
inline constexpr int kFF = 512;        // expert and shared expert FF
inline constexpr int kPleRow = 128;    // embedding_length_per_layer_input
#else
inline constexpr bool kQwen4 = false;
inline constexpr int kN = 2560;
inline constexpr int kLayers = 48;
inline constexpr int kNHead = 24;
inline constexpr int kVHeads = 48;
inline constexpr int kLR = 320;
inline constexpr int kNE = 512;
inline constexpr int kTopK = 10;
inline constexpr int kFF = 640;
inline constexpr int kPleRow = 160;
#endif

// the same in both shapes
inline constexpr int kHC = 4;          // hyper-connection streams
inline constexpr int kNKV = 2;         // KV heads
inline constexpr int kHD = 256;        // attention head width
inline constexpr int kRot = 64;        // rope slice
inline constexpr int kS = 128;         // GDN state (key and value head width)
inline constexpr int kHK = 16;         // GDN key heads
inline constexpr int kConv = 4;        // GDN conv kernel
inline constexpr int kVocab = 248320;

// derived
inline constexpr int kG = kNHead / kNKV;          // query heads per KV head: 12 / 8
inline constexpr int kZV = kS * kVHeads;          // GDN value dim: 6144 / 4096
inline constexpr int kC = 2 * kS * kHK + kZV;     // GDN conv channels (q|k|v): 10240 / 8192
inline constexpr int kHCD = kHC * kN;             // hc_dim: 10240 / 8192
inline constexpr int kQG = 2 * kNHead * kHD;      // attn_q rows (query + output gate): 12288 / 8192
inline constexpr int kQW = kNHead * kHD;          // the query (and attn_output input) width: 6144 / 4096
inline constexpr int kQsaLayers = kLayers / 4;    // full-attention layers: 12 / 10
inline constexpr int kGdnLayers = kLayers - kQsaLayers;   // 36 / 30

static_assert(kNHead % kNKV == 0 && kN % 256 == 0 && kFF % 128 == 0 && kLR % 32 == 0 && kPleRow % 32 == 0,
              "compiled_geo: the kernels tile these in 32s, 128s and 256s");
#if !defined(SAGUARO_GEO_QWEN4)
static_assert(kG == 12 && kZV == 6144 && kC == 10240 && kHCD == 10240 && kQG == 12288, "Flash-Next's derived sizes");
#else
static_assert(kG == 8 && kZV == 4096 && kC == 8192 && kHCD == 8192 && kQG == 8192, "Qwen4-35B-A3B's derived sizes");
#endif

}  // namespace strata::geo

// the kernel-side names path B's QSA / MoE kernels use (qsa_*_attn.cu, qsa_pattn.cu, native_flash_attn.cu, native_moe.cu);
// plain literals because those files test them in #if.  Checked against kG / kTopK below.
#if !defined(SAGUARO_QSA_G)
#if defined(SAGUARO_GEO_QWEN4)
#define SAGUARO_QSA_G 8
#else
#define SAGUARO_QSA_G 12
#endif
#endif
#if !defined(SAGUARO_MOE_K)
#if defined(SAGUARO_GEO_QWEN4)
#define SAGUARO_MOE_K 8
#else
#define SAGUARO_MOE_K 10
#endif
#endif
static_assert(SAGUARO_QSA_G == strata::geo::kG && SAGUARO_MOE_K == strata::geo::kTopK, "compiled_geo: the kernel macros");
