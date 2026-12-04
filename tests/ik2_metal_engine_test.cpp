// tests/ik2_metal_engine_test.cpp - the Metal engine's host end to end on the CPU ops (the ref): a synthetic
// inkling2_loop GGUF small enough to build here - sliding and full layers, the looped core with its passes and
// gates, NVFP4 experts with per-expert scales and Q8_0 experts without - prompt + greedy decode.  Checks the
// pipeline's plumbing (determinism, finite values, in-range tokens): the arithmetic itself is ik2_metal_ref_test's
// job, and the MSL kernels get measured against the same ref on the Mac (the port plan's validation 2).
#include "../src/ik2/metal/ik2_metal_engine.hpp"
#include "ik2_synth_model.hpp"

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

// a restore point: a prompt, its point, 12 more tokens (the sliding visits' ring of 24 wraps), back to the point and
// 5 other tokens - the logits bit for bit those of the same 25 tokens read from scratch
bool snap_round_trip(const std::string& path) {
    std::string err;
    ik2::gguf::File f;
    ik2::metal::Ik2Config c;
    if (!f.open(path, err) || !ik2::metal::parse_config(f, c, err)) return false;
    ik2::metal::CpuOps ops;
    ik2::metal::Engine a, b;
    if (!a.load(f, c, 40, ops, err) || !b.load(f, c, 40, ops, err)) return false;
    std::vector<int> p(20), q = {3, 9, 27, 81 % 64, 5}, junk(12, 11);
    for (int i = 0; i < 20; ++i) p[(size_t) i] = (i * 7 + 1) % 64;
    a.prompt(p.data(), 20);
    ik2::metal::Engine::Snap s;
    a.snap_save(s);
    a.prompt(junk.data(), 12);
    a.snap_load(s);
    a.prompt(q.data(), 5);
    const std::vector<float> la(a.head_logits(), a.head_logits() + a.n_rows());
    std::vector<int> pq = p;
    pq.insert(pq.end(), q.begin(), q.end());
    b.prompt(pq.data(), 25);
    const std::vector<float> lb(b.head_logits(), b.head_logits() + b.n_rows());
    return s.pos == 20 && a.pos() == 25 && la == lb && !s.b.empty();
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "ik2_metal_engine_synth.gguf").string();
    std::string err;
    ik2_synth::write_model(path, err);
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
    expect(snap_round_trip(path), "a restore point: back to it and on, the same logits as from scratch");
    std::printf("ik2_metal_engine_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
