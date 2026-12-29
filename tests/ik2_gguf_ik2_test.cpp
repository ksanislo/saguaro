// tests/ik2_gguf_ik2_test.cpp - the Metal engine's old GGUF reader, frozen at tests/ref/gguf_ik2.hpp (PLAN-p8
// item 5; the engine reads through GgufSource now) against a synthetic file: metadata including arrays (the
// sliding_window_pattern the smaller readers refuse), tensor infos, block-geometry byte counts, the aligned data
// section's bytes back out of the mapping, and the refusals.
#include "ref/gguf_ik2.hpp"
#include "gguf_synth.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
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
    sweep_stale_temp_files("ik2_gguf_ik2_synth-", "ik2_gguf_ik2_synth.gguf");
    std::string err;
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("ik2_gguf_ik2_synth-" + std::to_string((long) TEST_GETPID()) + ".gguf")).string();
    g_temp_file = path;
    std::atexit(remove_temp_file);
    {
        gguf_synth::Writer w;
        gguf_synth::Rng r;
        w.kv_str("general.architecture", "inkling2_loop");
        w.kv_num("inkling2_loop.embedding_length", 2304.0);
        w.kv_u32("general.alignment", 32);
        w.kv_i32_arr("inkling2_loop.attention.sliding_window_pattern", {1, 0, 1, 0});
        w.tensor("token_embd.weight", {64, 32}, ik2::gguf::kQ8_0, gguf_synth::blocks(ik2::gguf::kQ8_0, 64 * 32, r));
        w.tensor("blk.0.ffn_gate_up_exps.weight", {64, 128, 3}, ik2::gguf::kNVFP4,
                 gguf_synth::blocks(ik2::gguf::kNVFP4, 64 * 128 * 3, r));
        w.tensor("blk.0.ffn_gate_up_exps.scale", {3}, ik2::gguf::kF32, w.f32s({1.0f, 0.5f, 2.0f}));
        w.tensor("tiny", {16}, ik2::gguf::kF32, w.f32s({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
        if (!w.write(path, err)) {
            std::printf("FAIL synth: %s\n", err.c_str());
            return 1;
        }
    }
    ik2::gguf::File f;
    if (!f.open(path, err)) {
        std::printf("FAIL open: %s\n", err.c_str());
        return 1;
    }
    expect(f.meta.size() == 4, "four metadata keys");
    if (const auto* v = f.get("general.architecture")) expect(v->str == "inkling2_loop", "architecture string");
    else expect(false, "architecture present");
    if (const auto* v = f.get("inkling2_loop.attention.sliding_window_pattern")) {
        expect(v->is_array() && v->items.size() == 4, "array read");
        expect(v->items[1].num == 0 && v->items[2].num == 1, "array values");
    } else expect(false, "array present");
    expect(f.get("inkling2_loop.embedding_length")->num == 2304.0, "number");
    if (const auto* ti = f.info("tiny")) {
        expect(ti->bytes == 64 && ti->ne.size() == 1 && ti->ne[0] == 16, "tiny tensor info");
        const float* d = (const float*) f.data_of(*ti);
        expect(d[0] == 1.0f && d[15] == 16.0f, "tiny data round trip");
    } else expect(false, "tiny present");
    if (const auto* ti = f.info("blk.0.ffn_gate_up_exps.weight")) {
        const size_t els = 64 * 128 * 3;
        expect(ti->bytes == els / 64 * 36, "NVFP4 byte count");
        expect(ti->elements() == els, "element count");
        expect((f.data_of(*ti) - (const uint8_t*) f.mapped()) % 32 == 0, "data section is aligned");
    } else expect(false, "expert tensor present");
    expect(f.info("nope") == nullptr, "missing tensor is null");
    f.close();
    {   // refusals: an unknown tensor type names the tensor
        gguf_synth::Writer w;
        w.tensor("bad", {16}, 999, std::vector<uint8_t>(8));
        std::vector<uint8_t> raw;
        std::string e2;
        expect(!w.build(raw, e2) && e2.find("bad") != std::string::npos, "unknown type refused, names it");
    }
    std::printf("ik2_gguf_ik2_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
