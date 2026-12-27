// tools/vision/gguf_meta_test.cpp - strata-vision opens a GGUF whose weight tensors have types llama.cpp does not know.
//
// Writes a small GGUF by hand (a tokenizer, two tensors of the Strata-private types TQK6 = 145 and TQK7 = 146, and split
// keys that point at shards which are not there), then checks that
//   - llama.cpp itself cannot load it (the reason the picture reader used to say "cannot open the text model"),
//   - strata_open_text_model() can, and sees the same vocabulary,
//   - a Qwen4 file's pre-tokenizer ("qwen4", which this llama.cpp does not know) is rewritten in the copy to "qwen35"
//     (llama.cpp PR 33626: the same pre-tokenizer type), so the model opens on the first try - no "unknown
//     pre-tokenizer type" error at the start (issue #4),
//   - the try that stays (vision-start-144 item 2): a pre-tokenizer this llama.cpp does not know fails the first
//     try with its two ERROR lines, which the mechanism captures instead of printing (the tool says the one plain
//     line after the retry), and a real failure - a file that is not there - is captured for nothing: it stays said.
// Exit code 0 = all checks passed.
#include "gguf_meta.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Out {
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) { const auto* c = (const uint8_t*) p; b.insert(b.end(), c, c + n); }
    template <class T> void num(T v) { raw(&v, sizeof v); }
    void str(const std::string& s) { num<uint64_t>(s.size()); raw(s.data(), s.size()); }
    void kv_str(const std::string& k, const std::string& v) { str(k); num<uint32_t>(GGUF_TYPE_STRING); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); num<uint32_t>(GGUF_TYPE_UINT32); num<uint32_t>(v); }
    void kv_strs(const std::string& k, const std::vector<std::string>& v) {
        str(k); num<uint32_t>(GGUF_TYPE_ARRAY); num<uint32_t>(GGUF_TYPE_STRING); num<uint64_t>(v.size());
        for (const auto& s : v) str(s);
    }
    void kv_i32s(const std::string& k, const std::vector<int32_t>& v) {
        str(k); num<uint32_t>(GGUF_TYPE_ARRAY); num<uint32_t>(GGUF_TYPE_INT32); num<uint64_t>(v.size());
        raw(v.data(), v.size() * 4);
    }
};

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// The tool's log callback in the test's seat (strata_vision.cpp's quiet_log): everything is recorded; the lines the
// mechanism captures (strata_gguf::capture on, expected_quiet) go to quiet_seen as well - the test pins what the
// start would have said (vision-start-144 item 2: an expected failure is one plain line or none, an unexpected one
// stays loud).
std::vector<std::string> seen, quiet_seen;
void record_log(ggml_log_level, const char* text, void*) {
    std::string line(text);
    seen.push_back(line);
    if (strata_gguf::capture && strata_gguf::expected_quiet(line)) quiet_seen.push_back(line);
}

bool write_fixture(const std::string& path, size_t& n_vocab, bool split, const std::string& pre = "default") {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.push_back(std::string("t") + std::to_string(i));
    tokens.push_back("<|endoftext|>");
    n_vocab = tokens.size();
    std::vector<int32_t> types(tokens.size(), 1);
    types.back() = 3;
    Out o;
    o.raw("GGUF", 4);
    o.num<uint32_t>(3);
    o.num<uint64_t>(2);                       // two tensors
    const uint64_t n_kv = split ? 9 : 6;
    o.num<uint64_t>(n_kv);
    o.kv_str("general.architecture", "llama");
    o.kv_str("tokenizer.ggml.model", "gpt2");
    o.kv_str("tokenizer.ggml.pre", pre);
    o.kv_strs("tokenizer.ggml.tokens", tokens);
    o.kv_i32s("tokenizer.ggml.token_type", types);
    o.kv_strs("tokenizer.ggml.merges", {"t1 t2"});
    if (split) {
        o.kv_u32("split.no", 0);
        o.kv_u32("split.count", 2);
        o.kv_u32("split.tensors.count", 4);
    }
    // two tensors of types llama.cpp's ggml does not have (145 = TQK6, 146 = TQK7), 128 elements each
    for (int i = 0; i < 2; ++i) {
        o.str(i == 0 ? "blk.0.ffn_gate_exps.weight" : "blk.0.ffn_up_exps.weight");
        o.num<uint32_t>(1);
        o.num<uint64_t>(128);
        o.num<uint32_t>(145 + i);
        o.num<uint64_t>(i * 64);
    }
    while (o.b.size() % 32) o.b.push_back(0);
    o.b.resize(o.b.size() + 128, 0);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(o.b.data(), 1, o.b.size(), f) == o.b.size();
    std::fclose(f);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    llama_backend_init();
    llama_log_set(record_log, nullptr);
    // The matcher itself (vision-start-144 item 2): only the two expected lines, in order, and only while a
    // capture is on - an unexpected error, a second companion, or the backend's own line is not captured.
    strata_gguf::capture = true;
    check(!strata_gguf::expected_quiet("llama_model_load: error loading model: unknown architecture 'x'"),
          "an unexpected error is not captured (it stays loud)");
    check(strata_gguf::expected_quiet("llama_model_load: error loading model vocabulary: unknown pre-tokenizer type: 'x'"),
          "the pre-tokenizer line is captured");
    check(strata_gguf::expected_quiet("llama_model_load_from_file_impl: failed to load model"),
          "its companion right after is captured");
    check(!strata_gguf::expected_quiet("llama_model_load_from_file_impl: failed to load model"),
          "a second companion is not (the pair is spent - it stays loud)");
    check(!strata_gguf::expected_quiet("ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected"),
          "the backend's line is the plain build's own capture, not this matcher's");
    strata_gguf::capture = false;
    for (int split = 0; split < 2; ++split) {
        const std::string label = split ? " (a first shard whose other shards are missing)" : "";
        const std::string path = dir + "/strata-vision-gguf-test-" + std::to_string(split) + ".gguf";
        size_t n_vocab = 0;
        check(write_fixture(path, n_vocab, split == 1), ("wrote a GGUF with tensor types 145 and 146" + label).c_str());
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* plain = llama_model_load_from_file(path.c_str(), mp);
        std::printf("note  llama.cpp itself %s this file\n", plain ? "accepts" : "refuses");
        if (plain) llama_model_free(plain);
        std::string how;
        llama_model* m = strata_open_text_model(path, &how);
        check(m != nullptr, ("strata_open_text_model opens it (" + how + ")" + label).c_str());
        if (m) {
            check((size_t) llama_vocab_n_tokens(llama_model_get_vocab(m)) == n_vocab, "and sees the whole vocabulary");
            llama_model_free(m);
        }
        check(how.find("header only") == 0, "by reading the header, not the weights");
        std::remove(path.c_str());
    }
    // Qwen4's pre-tokenizer (issue #4): the pin does not know "qwen4" and used to print
    // "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'" on the first attempt, before the
    // "default" retry carried the load.  The copy now rewrites the name to "qwen35" - the pin's name for the same
    // pre-tokenizer type - so the first attempt succeeds.  The header copy holds no tensors, so a first-try open can
    // only mean the pre-tokenizer read: `how` stays "header only" (the retry would say "read as default").
    {
        const std::string path = dir + "/strata-vision-gguf-test-qwen4.gguf";
        size_t n_vocab = 0;
        check(write_fixture(path, n_vocab, false, "qwen4"), "wrote a GGUF whose pre-tokenizer is qwen4");
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* plain = llama_model_load_from_file(path.c_str(), mp);
        std::printf("note  llama.cpp itself %s this file\n", plain ? "accepts" : "refuses");
        if (plain) llama_model_free(plain);
        std::string how;
        llama_model* m = strata_open_text_model(path, &how);
        check(m != nullptr, ("strata_open_text_model opens it (" + how + ")").c_str());
        if (m) {
            check((size_t) llama_vocab_n_tokens(llama_model_get_vocab(m)) == n_vocab, "and sees the whole vocabulary");
            check(how == "header only", "on the first try: the qwen4 pre-tokenizer read as the pin's qwen35, no error printed");
            llama_model_free(m);
        }
        std::remove(path.c_str());
    }
    // The try that stays (vision-start-144 item 2): a pre-tokenizer this llama.cpp does not know - other than the
    // qwen4 the copy rewrites - fails the first try with its two ERROR lines: captured, not printed (the tool's
    // quiet_log captures them while strata_gguf::capture is on), and the retry as "default" carries the load.  The
    // one plain line after it is the tool's (strata_vision.cpp), not this test's.
    {
        const std::string path = dir + "/strata-vision-gguf-test-unknown-pre.gguf";
        size_t n_vocab = 0;
        check(write_fixture(path, n_vocab, false, "not-a-pre-of-this-reader"),
              "wrote a GGUF whose pre-tokenizer is not this reader's");
        seen.clear();
        quiet_seen.clear();
        std::string how;
        llama_model* m = strata_open_text_model(path, &how);
        check(m != nullptr, ("strata_open_text_model opens it on the retry (" + how + ")").c_str());
        if (m) {
            check((size_t) llama_vocab_n_tokens(llama_model_get_vocab(m)) == n_vocab, "and sees the whole vocabulary");
            check(how == "header only, its pre-tokenizer read as default", "the retry's own how, as before");
            llama_model_free(m);
        }
        bool only_expected = !quiet_seen.empty();
        for (const std::string& x : quiet_seen) {
            only_expected = only_expected && (x.find("unknown pre-tokenizer type") != std::string::npos
                                              || x.find("failed to load model") != std::string::npos);
        }
        check(only_expected && quiet_seen.front().find("unknown pre-tokenizer type") != std::string::npos,
              "the first try's expected ERROR lines are captured, not printed (and nothing else is)");
        std::remove(path.c_str());
    }
    // A real failure is still said (vision-start-144 item 2): a file that is not there gives no model, and the
    // mechanism captures nothing of it - the header copy fails first, so no try runs under the capture and the
    // loader's own lines stay loud.
    {
        quiet_seen.clear();
        std::string how;
        llama_model* m = strata_open_text_model(dir + "/does-not-exist.gguf", &how);
        check(m == nullptr, "a file that is not there gives no model");
        check(quiet_seen.empty(), "and nothing of it is captured: the failure stays said");
        check(how.find("header copy failed") == 0, ("the how says why (" + how + ")").c_str());
    }
    llama_backend_free();
    std::printf("%s\n", failures ? "GGUF-META FAIL" : "GGUF-META PASS");
    return failures ? 1 : 0;
}
