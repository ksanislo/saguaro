// tests/ik2_metal_engine_test.cpp - the Metal engine's host end to end on the CPU ops (the ref): a synthetic
// inkling2_loop GGUF small enough to build here - sliding and full layers, the looped core with its passes and
// gates, NVFP4 experts with per-expert scales and Q8_0 experts without - prompt + greedy decode.  Checks the
// pipeline's plumbing (determinism, finite values, in-range tokens): the arithmetic itself is ik2_metal_ref_test's
// job, and the MSL kernels get measured against the same ref on the Mac (the port plan's validation 2).
#include "../src/ik2/metal/ik2_metal_engine.hpp"
#include "gguf_synth.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

// the model: 4 layers (core 2..4, 2 passes -> 6 visits), block 2, heads 4 / kv 2 of D 16, E 3 pick 2, F 64
struct ModelDims {
    int C = 64, H = 4, KV = 2, D = 16, E = 3, K = 2, F = 64;
    int n_layer = 4, block = 2, core0 = 2, core1 = 4, n_pass = 2, rank = 4;
    int window = 16, d_rel = 4, extent = 12, extent_swa = 16;
    int vocab = 48, rows = 64;
};

void write_model(const std::string& path, std::string& err) {
    const ModelDims m;
    const uint64_t C = m.C, H = m.H, KV = m.KV, D = m.D, E = m.E, F = m.F, rank = m.rank, d_rel = m.d_rel;
    const uint64_t HD = H * D, KD = KV * D, HR = H * d_rel, ext_swa = m.extent_swa, ext = m.extent;
    gguf_synth::Writer w;
    gguf_synth::Rng r;
    auto T = [&](const std::string& n, std::vector<uint64_t> ne, int ty, size_t els) {
        w.tensor(n, std::move(ne), ty, gguf_synth::blocks(ty, els, r));
    };
    auto F32 = [&](const std::string& n, std::vector<uint64_t> ne, size_t els) {
        std::vector<float> v(els);
        for (auto& x : v) x = r.f() * 0.5f;
        w.tensor(n, std::move(ne), ik2::gguf::kF32, w.f32s(v));
    };
    w.kv_str("general.architecture", "inkling2_loop");
    const std::string a = "inkling2_loop.";
    w.kv_num(a + "block_count", m.n_layer);
    w.kv_num(a + "embedding_length", m.C);
    w.kv_num(a + "attention.head_count", m.H);
    w.kv_num(a + "attention.head_count_kv", m.KV);
    w.kv_num(a + "attention.key_length", m.D);
    w.kv_num(a + "expert_count", m.E);
    w.kv_num(a + "expert_used_count", m.K);
    w.kv_num(a + "expert_feed_forward_length", m.F);
    w.kv_num(a + "attention.sliding_window", m.window);
    w.kv_num(a + "d_rel", m.d_rel);
    w.kv_num(a + "rel_extent", m.extent);
    w.kv_num(a + "rel_extent_swa", m.extent_swa);
    w.kv_num(a + "attn_res.block_size", m.block);
    w.kv_num(a + "unpadded_vocab_size", m.rows);
    w.kv_num(a + "attention.layer_norm_rms_epsilon", 1e-5);
    w.kv_num(a + "expert_weights_scale", 8.0);
    w.kv_num(a + "qk_clip_threshold", 28.0);
    w.kv_num(a + "rel_clip_threshold", 12.0);
    w.kv_num(a + "log_scaling_alpha", 0.3);
    w.kv_num(a + "log_scaling_n_floor", 8.0);
    w.kv_num(a + "mlp_gate_softcap", 4.0);
    w.kv_num(a + "mlp_up_softcap", 25.0);
    w.kv_num(a + "final_logit_softcapping", 30.0);
    w.kv_num(a + "num_loops", m.n_pass);
    w.kv_num(a + "loop.core_start", m.core0);
    w.kv_num(a + "loop.core_end", m.core1);
    w.kv_num(a + "loop.gate_rank", m.rank);
    w.kv_i32_arr(a + "attention.sliding_window_pattern", {1, 0, 1, 0});
    T("token_embd.weight", {C, (uint64_t) m.vocab}, ik2::gguf::kQ8_0, (size_t) C * m.vocab);
    T("output.weight", {C, (uint64_t) m.rows}, ik2::gguf::kQ8_0, (size_t) C * m.rows);
    F32("token_embd_norm.weight", {C}, C);
    F32("output_norm.weight", {C}, C);
    F32("output_res_query.weight", {C}, C);
    for (int l = 0; l < m.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool sl = (l == 0 || l == 2);
        T(b + "attn_q.weight", {C, HD}, ik2::gguf::kQ8_0, (size_t) C * HD);
        T(b + "attn_k.weight", {C, KD}, ik2::gguf::kQ8_0, (size_t) C * KD);
        T(b + "attn_v.weight", {C, KD}, ik2::gguf::kQ8_0, (size_t) C * KD);
        T(b + "attn_rel.weight", {C, HR}, ik2::gguf::kQ8_0, (size_t) C * HR);
        T(b + "attn_gate.weight", {C, HD}, ik2::gguf::kQ8_0, (size_t) C * HD);
        T(b + "attn_output.weight", {HD, C}, ik2::gguf::kQ8_0, (size_t) HD * C);
        F32(b + "attn_sink_proj.weight", {C, H}, (size_t) H * C);
        F32(b + "attn_q_clip.weight", {HD}, HD);
        F32(b + "attn_rel_clip.weight", {HR}, HR);
        F32(b + "attn_rel_bias.weight", {d_rel, sl ? ext_swa : ext}, (size_t) (sl ? ext_swa : ext) * d_rel);
        if (l > 0) F32(b + "attn_res_query.weight", {C, 3}, (size_t) 3 * C);
        F32(b + "ffn_res_query.weight", {C}, C);
        if (sl) F32(b + "attn_norm.weight", {C}, C);
        else {
            F32(b + "attn_q_inp_norm.weight", {C}, C);
            F32(b + "attn_k_inp_norm.weight", {C}, C);
            F32(b + "attn_v_inp_norm.weight", {C}, C);
        }
        F32(b + "ffn_norm.weight", {C}, C);
        T(b + "attn_k_conv.weight", {4, KD}, ik2::gguf::kF32, (size_t) KD * 4);
        T(b + "attn_v_conv.weight", {4, KD}, ik2::gguf::kF32, (size_t) KD * 4);
        T(b + "attn_post_conv.weight", {4, C}, ik2::gguf::kF32, (size_t) C * 4);
        T(b + "ffn_post_conv.weight", {4, C}, ik2::gguf::kF32, (size_t) C * 4);
        if (!sl) {
            F32(b + "attn_k_conv_proj.weight", {C, KV * 4}, (size_t) KV * 4 * C);
            F32(b + "attn_v_conv_proj.weight", {C, KV * 4}, (size_t) KV * 4 * C);
        }
        F32(b + "ffn_gate_inp.weight", {C, E}, (size_t) E * C);
        {   // exp_probs_b.bias
            std::vector<float> v(m.E);
            for (auto& x : v) x = r.f() * 0.2f;
            w.tensor(b + "exp_probs_b.bias", {E}, ik2::gguf::kF32, w.f32s(v));
        }
        // experts: NVFP4 with .scale below layer 3, Q8_0 without at 3
        const int ty = l < 3 ? ik2::gguf::kNVFP4 : ik2::gguf::kQ8_0;
        T(b + "ffn_gate_up_exps.weight", {C, 2 * F, E}, ty, (size_t) E * 2 * F * C);
        T(b + "ffn_down_exps.weight", {F, C, E}, ty, (size_t) E * C * F);
        if (ty == ik2::gguf::kNVFP4) {
            std::vector<float> sc(m.E);
            for (auto& x : sc) x = 0.25f * (float) (1 + (r.next() % 4));
            w.tensor(b + "ffn_gate_up_exps.scale", {E}, ik2::gguf::kF32, w.f32s(sc));
            w.tensor(b + "ffn_down_exps.scale", {E}, ik2::gguf::kF32, w.f32s(sc));
        }
        if (l >= m.core0 && l < m.core1) {
            static const char* mod[4] = {"q", "k", "v", "ffn"};
            for (int mm = 0; mm < 4; ++mm) {
                const std::string p = b + "loop_" + mod[mm] + "_ctrl_";
                F32(p + "down.weight", {2 * C, rank}, (size_t) rank * 2 * C);
                F32(p + "forget.weight", {rank, C}, (size_t) C * rank);
                F32(p + "gain.weight", {rank, C}, (size_t) C * rank);
            }
            F32(b + "loop_msg_query.weight", {C, 4}, 4 * C);
        }
    }
    if (!w.write(path, err)) return;
}

ik2::metal::Engine::Out run_once(const std::string& path) {
    std::string err;
    ik2::gguf::File f;
    if (!f.open(path, err)) { std::printf("open: %s\n", err.c_str()); ++g_fail; return {}; }
    ik2::metal::Ik2Config c;
    if (!ik2::metal::parse_config(f, c, err)) { std::printf("config: %s\n", err.c_str()); ++g_fail; return {}; }
    ik2::metal::CpuOps ops;
    ik2::metal::Engine eng;
    if (!eng.load(f, c, 40, ops, err)) { std::printf("load: %s\n", err.c_str()); ++g_fail; return {}; }
    return eng.generate({7, 13, 29}, 3, true);
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "ik2_metal_engine_synth.gguf").string();
    std::string err;
    write_model(path, err);
    if (!err.empty()) { std::printf("FAIL synth: %s\n", err.c_str()); return 1; }
    const auto a = run_once(path);
    const auto b = run_once(path);
    expect(g_fail == 0, "pipeline ran (open, config, load)");
    expect(a.tokens.size() == 3, "three greedy tokens");
    bool in_range = true, all_finite = true;
    for (int t : a.tokens) in_range = in_range && t >= 0 && t < 64;
    for (float v : a.last_logits) all_finite = all_finite && std::isfinite(v);
    expect(in_range, "tokens inside the head's rows");
    expect(a.last_logits.size() == 64, "logits read back");
    expect(all_finite, "the softcapped logits are finite");
    bool cap_ok = true;
    for (float v : a.last_logits) cap_ok = cap_ok && std::fabs(v) <= 30.0001f;
    expect(cap_ok, "logits within the softcap");
    expect(a.tokens == b.tokens, "greedy decode is deterministic");
    expect(a.last_logits == b.last_logits, "the logits match run to run");
    std::printf("ik2_metal_engine_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
