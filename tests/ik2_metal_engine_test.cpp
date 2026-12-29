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

#if defined(_WIN32)
#include <process.h>   // _getpid: the unique temp-file name (the CRT's own)
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>   // the temp name's getpid; the sweep below is POSIX-only
#include <cctype>     // isdigit: the sweep's pid parse
#include <cerrno>     // errno: the sweep's pid answer
#include <csignal>    // kill: the sweep's pid answer
#include <cstdlib>    // strtol, atexit: the sweep's pid parse, the file's removal
#define TEST_GETPID() ::getpid()
#endif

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
    ik2::metal::ModelFile f;
    if (!f.open(path, err)) { std::printf("open: %s\n", err.c_str()); ++g_fail; return {}; }
    ik2::metal::Ik2Config c;
    if (!ik2::metal::parse_config(f, c, err)) { std::printf("config: %s\n", err.c_str()); ++g_fail; return {}; }
    ik2::metal::CpuOps ops;
    ik2::metal::Engine eng;
    if (!eng.load(f, c, 40, ops, err)) { std::printf("load: %s\n", err.c_str()); ++g_fail; return {}; }
    return eng.generate({7, 13, 29}, 3, true);
}


// The run's synthetic file, removed when the run ends any way but a signal (atexit runs on the early returns
// too); a run killed before that leaves the file for the next run's sweep below: the same name, the pid in it
// gone (kill(pid, 0)'s answer, as engines/qfn/metal's window.cpp asks) - and the fixed name runs before this
// one carried a pid: only this test ever made it, and no run makes it now.  A running twin's pid is alive:
// never another's file.
std::string g_temp_file;
void remove_temp_file() {
    if (!g_temp_file.empty()) std::filesystem::remove(g_temp_file);
}
#ifndef _WIN32
void sweep_stale_temp_files(const std::string& prefix, const std::string& legacy) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path(), ec)) {
        const std::string name = e.path().filename().string();
        if (name == legacy) {
            std::filesystem::remove(e.path(), ec);
            continue;
        }
        if (name.rfind(prefix, 0) != 0) continue;
        const std::string rest = name.substr(prefix.size());
        size_t i = 0;
        while (i < rest.size() && std::isdigit(static_cast<unsigned char>(rest[i]))) ++i;
        if (i == 0) continue;
        const long pid = std::strtol(rest.substr(0, i).c_str(), nullptr, 10);
        if (pid <= 0) continue;
        if (pid != (long) TEST_GETPID() && (kill((pid_t) pid, 0) == 0 || errno == EPERM)) continue;
        std::filesystem::remove(e.path(), ec);
    }
}
#else
inline void sweep_stale_temp_files(const std::string&, const std::string&) {}   // (no cheap pid answer here)
#endif

}  // namespace

int main() {
    sweep_stale_temp_files("ik2_metal_engine_synth-", "ik2_metal_engine_synth.gguf");
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("ik2_metal_engine_synth-" + std::to_string((long) TEST_GETPID()) + ".gguf")).string();
    g_temp_file = path;
    std::atexit(remove_temp_file);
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
    std::printf("ik2_metal_engine_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
