// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"

#include "strata/core/emulate.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}  // namespace

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    std::vector<std::pair<std::string, std::string>> t;
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    if (mj == 8 && mn == 6) {
        if (off("SAGUARO_SM86_PERF")) return t;
        t = {
            // 148-nv, RTX 3060 + RTX A4000 (IQ3_XXS, default flags, 8 pairs): the stack +9.6% / +14.6% (8/8 each), identity gate IDENTICAL.
            // Each is in because removing it from the full stack cost speed on a card (drop-one, 4 rounds) and saved none on the other.
            {"SAGUARO_ADAPT_NOWAIT", "1"},        // A4000 -6.3 points when removed (with ADAPT_LAG), 3060 -0.8
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_CPU_IQ_ALL_EXACT1", "1"},   // A4000 -3.3, 3060 -0.6
            {"SAGUARO_SIDE_MIXER", "2"},          // A4000 -1.2, 3060 -2.3
            {"SAGUARO_ATTN_DAILY", "1"},          // -1.2, -1.3
            {"SAGUARO_GR_UP75", "1"},             // -0.9, -1.8
            {"SAGUARO_GU_SWIGLU", "1"},           // -0.8, -1.4
            {"SAGUARO_QSA_ROWS", "1"},            // -0.5, -1.2
            {"SAGUARO_B6_MMVQ_ROWS", "1"},        // A4000 0, 3060 -1.7
        };
    } else if (mj == 7 && mn == 5) {
        // Turing (Tesla T4 / RTX 20): ON by default since K1 - the live 4x T4 box has run this table through its config's
        // env (tools/qfn_fit.py T4_ENV) since 0.1.45, and every member is exact (drop one with NAME=0).  The candidate
        // switches apply to Flash-Next's UD-Q4_K_XL / Q8_0 packs on CUDA (the sm_86 / sm_60 tables' plus the K-quant
        // expert kernels); a card-by-card A/B (the A/B of the "no table measured yet" days) stays open on the manager's
        // T4 with SAGUARO_SM75_STACK=0.
        if (off("SAGUARO_SM75_STACK")) return t;
        t = {
            {"SAGUARO_ADAPT_NOWAIT", "1"},
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_SIDE_MIXER", "2"},
            {"SAGUARO_ATTN_DAILY", "1"},
            {"SAGUARO_QSA_ROWS", "1"},
            {"SAGUARO_KQ_SPLIT", "1"},       // Q4_K / Q5_K / Q8_0 experts decoded once per window, not once per entry
            {"SAGUARO_EXPERT_V2K", "1"},     // UD-Q4_K_XL's Q4_K|Q5_K gate/up + Q5_1|Q8_0 down: 4 rows a warp, activations in LDS
            {"SAGUARO_SM75_Q8ROWS1", "1"},   // dense Q8_0 GEMVs: one row per block at n_out >= 2048 (sm_86's rule)
            {"SAGUARO_MMQ_DIRECT", "1"},     // K3: prompt MMQ reads resident experts in place, no per-chunk gather
                                             // (bitwise; the live T4 configs' env since 11-13, Qwen4's K-quant types
                                             // all in strata_kq_tab; a build without SAGUARO_MMQ_TAB ignores it)
        };
    } else if (mj == 6 && mn == 0) {
        if (off("SAGUARO_SM60_PERF")) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"SAGUARO_ADAPT_NOWAIT", "1"},        // -10 points when removed (with ADAPT_LAG)
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_SIDE_MIXER", "2"},          // -1.8
            {"SAGUARO_FUSE_WAIT", "2"},           // -1.6
            {"SAGUARO_B6_MMVQ_ROWS", "1"},        // -1.3
            {"SAGUARO_FUSE_DECODE", "1"},         // -1.3
            {"SAGUARO_GR_UP75", "1"},             // -1.2
        };
    } else if (mj == 6 && mn == 1) {
        // Pascal GP102 (Tesla P40 / P4, GTX 10): the key is here, the table is EMPTY - nothing has been measured on a
        // P40 yet (ref/REPORT-a2-p40-qfn-audit.md item 1: the sm_60 stack above never fires on 6.1).  The sweep
        // tools/card_tests/p40_sweep.sh measures the candidates (the sm_60 stack's seven: SAGUARO_ADAPT_NOWAIT, ADAPT_LAG,
        // SIDE_MIXER, FUSE_WAIT, B6_MMVQ_ROWS, FUSE_DECODE, GR_UP75, plus QSA_ROWS, ATTN_V3, ARGMAX_ROWS_SM61,
        // SM61_Q8ROWS1, PATTN_SM60 and GDN_CHUNK), interleaved on/off with a noise arm; a switch joins this table only
        // when it is faster there AND its greedy tokens equal the default's (PATTN_SM60 by qsa_pattn_parity; GDN_CHUNK
        // changes bits and needs tools/qfn/kl.py, so it never joins an exact table).  A member is dropped with NAME=0.
        if (off("SAGUARO_SM61_DEFAULTS")) return t;   // =0 turns the table off, as the other tables' switches do
        t = {};   // EMPTY until the P40 sweep fills it
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor) {
    std::vector<std::string> set;
    for (const auto& kv : nv_default_env(major, minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
        const bool sm61 = mj == 6 && mn == 1;
        const char* arch = mj == 8 ? "sm_86 (Ampere)" : mj == 7 ? "sm_75 (Turing)"
                       : sm61 ? "sm_61 (Pascal GP102)" : "sm_60 (Pascal)";
        const char* off_name = mj == 8 ? "SAGUARO_SM86_PERF" : mj == 7 ? "SAGUARO_SM75_STACK"
                             : sm61 ? "SAGUARO_SM61_DEFAULTS" : "SAGUARO_SM60_PERF";
        std::fprintf(stderr, "saguaro: %s: %zu exact speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
                     arch, set.size(), off_name);
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (SAGUARO_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("SAGUARO_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("SAGUARO_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"SAGUARO_SPEC_ADAPT_EVERY", "2"}, {"SAGUARO_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}  // namespace strata::core
