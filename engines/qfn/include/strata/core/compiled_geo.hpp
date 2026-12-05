// include/strata/core/compiled_geo.hpp - the one place the engine's model sizes are written.
//
// Two shapes: Qwen3.8-Flash-Next's and Qwen4-35B-A3B's (same graph, smaller widths).  The Metal build
// (SAGUARO_GEO_RUNTIME) runs both from one binary: the sizes are variables set once at load from the model file
// (select()).  The CUDA / HIP builds still fix them at compile time: Flash-Next's, or Qwen4-35B-A3B's under
// -DSAGUARO_GEO_QWEN4=ON (saguaro-qfn-qwen4).  Dependency-free on purpose: CUDA, HIP, Metal-host and CPU sources include it.
#pragma once

namespace strata::geo {

#if defined(SAGUARO_GEO_RUNTIME)
#define SAGUARO_GEO_VAR inline        // (a size: a variable select() sets at load)
/// A size derived from the shape, computed on each read: the runtime build's stand-in for a derived constexpr.
template <class T>
struct Derived {
    T (*f)();
    constexpr Derived(T (*g)()) : f(g) {}
    operator T() const { return f(); }
};
#define SAGUARO_GEO_DERIVED(T, name, expr) inline constexpr ::strata::geo::Derived<T> name{[]() -> T { return (expr); }}
#define SAGUARO_GEO_ALIAS(name, var) inline int& name = var
#define SAGUARO_GEO_CONST const          // (a local copy of a size)
#else
#define SAGUARO_GEO_VAR inline constexpr
#define SAGUARO_GEO_DERIVED(T, name, expr) inline constexpr T name = (expr)
#define SAGUARO_GEO_ALIAS(name, var) inline constexpr int name = var
#define SAGUARO_GEO_CONST constexpr
#endif

#if defined(SAGUARO_GEO_QWEN4) && !defined(SAGUARO_GEO_RUNTIME)
SAGUARO_GEO_VAR bool kQwen4 = true;
SAGUARO_GEO_VAR int kN = 2048;        // n_embd
SAGUARO_GEO_VAR int kLayers = 40;     // the trunk (the GGUF's blk.40 is the MTP/NextN block)
SAGUARO_GEO_VAR int kNHead = 16;      // query heads
SAGUARO_GEO_VAR int kVHeads = 32;     // GDN value heads
SAGUARO_GEO_VAR int kLR = 256;        // hc_lr
SAGUARO_GEO_VAR int kNE = 256;        // routed experts
SAGUARO_GEO_VAR int kTopK = 8;        // experts per token
SAGUARO_GEO_VAR int kFF = 512;        // expert and shared expert FF
SAGUARO_GEO_VAR int kPleRow = 128;    // embedding_length_per_layer_input
#else   // (Flash-Next's: the compiled default, and the runtime build's until select())
SAGUARO_GEO_VAR bool kQwen4 = false;
SAGUARO_GEO_VAR int kN = 2560;
SAGUARO_GEO_VAR int kLayers = 48;
SAGUARO_GEO_VAR int kNHead = 24;
SAGUARO_GEO_VAR int kVHeads = 48;
SAGUARO_GEO_VAR int kLR = 320;
SAGUARO_GEO_VAR int kNE = 512;
SAGUARO_GEO_VAR int kTopK = 10;
SAGUARO_GEO_VAR int kFF = 640;
SAGUARO_GEO_VAR int kPleRow = 160;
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

// derived (the runtime build starts at Flash-Next's: constant initialization, no static-init order to mind)
#if defined(SAGUARO_GEO_RUNTIME)
inline int kG = 12, kZV = 6144, kC = 10240, kHCD = 10240, kQG = 12288, kQW = 6144, kQsaLayers = 12, kGdnLayers = 36;
#else
inline constexpr int kG = kNHead / kNKV;          // query heads per KV head: 12 / 8
inline constexpr int kZV = kS * kVHeads;          // GDN value dim: 6144 / 4096
inline constexpr int kC = 2 * kS * kHK + kZV;     // GDN conv channels (q|k|v): 10240 / 8192
inline constexpr int kHCD = kHC * kN;             // hc_dim: 10240 / 8192
inline constexpr int kQG = 2 * kNHead * kHD;      // attn_q rows (query + output gate): 12288 / 8192
inline constexpr int kQW = kNHead * kHD;          // the query (and attn_output input) width: 6144 / 4096
inline constexpr int kQsaLayers = kLayers / 4;    // full-attention layers: 12 / 10
inline constexpr int kGdnLayers = kLayers - kQsaLayers;   // 36 / 30
#endif

// the larger of the two shapes (Flash-Next's), for what is sized at compile time in either build
inline constexpr int kMaxN = 2560, kMaxLayers = 48, kMaxNHead = 24, kMaxVHeads = 48, kMaxLR = 320, kMaxNE = 512,
                     kMaxTopK = 10, kMaxFF = 640, kMaxPleRow = 160;

#if defined(SAGUARO_GEO_RUNTIME)
/// The shape a model file takes; select() is called once at load, before anything reads the sizes.
inline void select(bool qwen4) {
    kQwen4 = qwen4;
    kN = qwen4 ? 2048 : 2560;
    kLayers = qwen4 ? 40 : 48;
    kNHead = qwen4 ? 16 : 24;
    kVHeads = qwen4 ? 32 : 48;
    kLR = qwen4 ? 256 : 320;
    kNE = qwen4 ? 256 : 512;
    kTopK = qwen4 ? 8 : 10;
    kFF = qwen4 ? 512 : 640;
    kPleRow = qwen4 ? 128 : 160;
    kG = kNHead / kNKV;
    kZV = kS * kVHeads;
    kC = 2 * kS * kHK + kZV;
    kHCD = kHC * kN;
    kQG = 2 * kNHead * kHD;
    kQW = kNHead * kHD;
    kQsaLayers = kLayers / 4;
    kGdnLayers = kLayers - kQsaLayers;
}
#endif

#if !defined(SAGUARO_GEO_RUNTIME)
static_assert(kNHead % kNKV == 0 && kN % 256 == 0 && kFF % 128 == 0 && kLR % 32 == 0 && kPleRow % 32 == 0,
              "compiled_geo: the kernels tile these in 32s, 128s and 256s");
#if !defined(SAGUARO_GEO_QWEN4)
static_assert(kG == 12 && kZV == 6144 && kC == 10240 && kHCD == 10240 && kQG == 12288, "Flash-Next's derived sizes");
#else
static_assert(kG == 8 && kZV == 4096 && kC == 8192 && kHCD == 8192 && kQG == 8192, "Qwen4-35B-A3B's derived sizes");
#endif
#endif

}  // namespace strata::geo

#if !defined(SAGUARO_GEO_RUNTIME)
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
#endif
