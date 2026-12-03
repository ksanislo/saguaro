// src/qwen35/q36_session_test.cpp - the q36 saved-conversation file: the state layout at this family's shape and
// the identity rules, on the host (no CUDA, no model).  The layout numbers are the real Qwen3.6-35B-A3B shape
// (2048 wide, 40 trunk layers in the 3:1 GDN / attention pattern, the in-file MTP block, 2 KV heads of 256,
// 8192 conv channels of length 4, 32 value heads with a 128x128 recurrent state); the identity rules are the ones
// the engine and the session folder match by (session_file.hpp).  CPU test, the qwen35_sampling_test way.
#include "strata/qwen35/session_file.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace q36 = strata::qwen35;

static int checks = 0, fails = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++fails; std::printf("FAIL: %s\n", what); }
}

static std::vector<uint8_t> slurp(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    std::vector<uint8_t> all;
    if (!f) return all;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    all.resize((size_t) (n < 0 ? 0 : n));
    if (n > 0 && std::fread(all.data(), 1, all.size(), f) != all.size()) all.clear();
    std::fclose(f);
    return all;
}

static q36::Q36Geom geom() {
    q36::Q36Geom g;
    g.ctx = 32768; g.n_layers = 40; g.n_attn = 11; g.n_gdn = 30;
    g.n_head_kv = 2; g.head_dim = 256;
    g.conv_channels = 8192; g.conv_len = 4;
    g.v_heads = 32; g.state_size = 128;
    g.n_embd = 2048; g.n_vocab = 248320; g.has_mtp = 1;
    return g;
}

int main() {
    const q36::Q36Geom g = geom();
    // ---- the state layout, pinned at this family's shape (alloc_session's sizes)
    const q36::Q36StateSizes z = q36_state_sizes(g);
    check(z.hlast == 2048ull * 4, "hlast = n_embd f32");
    check(z.conv_row == 8192ull * 3 * 4, "one GDN conv row = channels * (d_conv - 1) f32");
    check(z.s_row == 32ull * 128 * 128 * 4, "one GDN recurrent row = v_heads * state^2 f32");
    check(z.kv_cell == 11ull * 2 * 256 * 2 * 4, "one cell = 11 kv layers (10 + MTP) * 2 heads * 256 * K+V f32");
    check(q36_payload_bytes(g, 0) == z.hlast + 30ull * (z.conv_row + z.s_row), "payload at pos 0: seed + GDN rows");
    check(q36_payload_bytes(g, 1000) == z.hlast + 30ull * (z.conv_row + z.s_row) + z.kv_cell * 1000,
          "payload grows by one kv_cell per held cell");

    // ---- write / read round trip, with pictures
    q36::Q36SessionHeader h;
    h.id.model = 0x1122334455667788ull; h.id.config = 0x99aabbccddeeff00ull;
    h.geom = g;
    h.pos = 6; h.rdelta = 3;
    h.tokens = {1, 2, 3, 4, 5, 6};
    h.imgs = {{1, 2, 0xdeadbeefull}};
    const uint64_t pb = q36_payload_bytes(g, (uint64_t) h.pos);
    std::vector<uint8_t> payload((size_t) pb);
    uint64_t s = 12345;
    for (auto& b : payload) { s = s * 6364136223846793005ull + 1442695040888963407ull; b = (uint8_t) (s >> 33); }
    std::error_code ec;
    std::filesystem::remove_all("scratch/q36_session_test", ec);
    std::filesystem::create_directories("scratch/q36_session_test", ec);
    const std::string path = "scratch/q36_session_test/conv.sess";
    size_t bytes = 0;
    std::string err;
    const bool wrote = q36::q36_session_write(
        path, h, [&](const std::function<bool(const void*, size_t)>& sink) { return sink(payload.data(), payload.size()); },
        bytes, err);
    check(wrote, "the write succeeds");
    check(bytes == q36::q36_file_bytes(h, pb), "the file size is the layout's size");
    q36::Q36SessionFile f;
    q36::Q36SessionError kind = q36::Q36SessionError::none;
    const bool read = q36::q36_session_read(path, h.id, g, f, bytes, err, {}, &kind);
    check(read, "the read succeeds");
    check(f.h.pos == 6 && f.h.rdelta == 3, "position and rotary offset come back");
    check(f.h.tokens == h.tokens, "the held tokens come back");
    check(f.h.imgs == h.imgs, "the pictures come back");
    check(f.payload == payload, "the payload comes back byte for byte");
    check(kind == q36::Q36SessionError::none, "a good file reports no error kind");

    // ---- the identity rules: every refusal names its kind and leaves the caller's state alone
    q36::Q36Identity other = h.id; other.model ^= 1;
    q36::Q36SessionFile f2;
    check(!q36::q36_session_read(path, other, g, f2, bytes, err, {}, &kind) &&
          kind == q36::Q36SessionError::invalid, "another model's fingerprint is refused (invalid)");
    q36::Q36Geom g2 = g; g2.ctx = 16384;
    check(!q36::q36_session_read(path, h.id, g2, f2, bytes, err, {}, &kind) &&
          kind == q36::Q36SessionError::invalid, "another context is refused (invalid)");
    q36::Q36Geom g3 = g; g3.has_mtp = 0;
    check(!q36::q36_session_read(path, h.id, g3, f2, bytes, err, {}, &kind) &&
          kind == q36::Q36SessionError::invalid, "a file with the MTP block is refused by an engine without it");
    check(!q36::q36_session_read("scratch/q36_session_test/nope.sess", h.id, g, f2, bytes, err, {}, &kind) &&
          kind == q36::Q36SessionError::io, "a missing file is an io failure");
    {   // a foreign file: not a session file at all
        const std::string junk = "scratch/q36_session_test/junk.sess";
        std::FILE* jf = std::fopen(junk.c_str(), "wb");
        if (jf) { std::fwrite("hello world, not a session", 1, 26, jf); std::fclose(jf); }
        check(!q36::q36_session_read(junk, h.id, g, f2, bytes, err, {}, &kind) &&
              kind == q36::Q36SessionError::invalid, "a foreign file is refused (invalid)");
    }
    {   // one corrupted payload byte: the hash catches it
        const std::string bad = "scratch/q36_session_test/bad.sess";
        std::vector<uint8_t> all = slurp(path);
        check(!all.empty(), "the saved file can be read back whole");
        all[all.size() - 1] ^= 0x40;
        std::FILE* bf = std::fopen(bad.c_str(), "wb");
        if (bf) { std::fwrite(all.data(), 1, all.size(), bf); std::fclose(bf); }
        check(!q36::q36_session_read(bad, h.id, g, f2, bytes, err, {}, &kind) &&
              kind == q36::Q36SessionError::invalid, "a corrupted payload is refused (invalid)");
    }
    {   // a truncated file: refused, not half-read
        const std::string cut = "scratch/q36_session_test/cut.sess";
        std::vector<uint8_t> all = slurp(path);
        all.resize(all.size() - 7);
        std::FILE* cf = std::fopen(cut.c_str(), "wb");
        if (cf) { std::fwrite(all.data(), 1, all.size(), cf); std::fclose(cf); }
        check(!q36::q36_session_read(cut, h.id, g, f2, bytes, err, {}, &kind) &&
              kind == q36::Q36SessionError::invalid, "a truncated file is refused (invalid)");
    }
    {   // the read limits bound the counts before anything is allocated
        q36::Q36ReadLimits lim;
        lim.max_tokens = 5;
        check(!q36::q36_session_read(path, h.id, g, f2, bytes, err, lim, &kind) &&
              kind == q36::Q36SessionError::invalid, "a file over max_tokens is refused (invalid)");
        lim = q36::Q36ReadLimits{};
        lim.max_file_bytes = 100;
        check(!q36::q36_session_read(path, h.id, g, f2, bytes, err, lim, &kind) &&
              kind == q36::Q36SessionError::invalid, "a file over max_file_bytes is refused (invalid)");
    }

    // ---- the peek (the session-folder index): header, tokens and images without trusting the payload
    q36::Q36Peek pk;
    check(q36::q36_session_peek(path, h.id, g, pk, err, &kind) && pk.h.tokens == h.tokens && pk.bytes == bytes,
          "the peek answers the same identity and tokens");

    // ---- the cheap index read (--session-dir at startup): the same header rules, the payload left on disk
    q36::Q36SessionHeader ih;
    check(q36::q36_session_read_header(path, h.id, g, ih, err, {}, &kind) && ih.tokens == h.tokens &&
          ih.imgs == h.imgs && ih.pos == h.pos && ih.rdelta == h.rdelta,
          "the index read answers the header, the tokens and the pictures");
    check(!q36::q36_session_read_header(path, other, g, ih, err, {}, &kind) &&
          kind == q36::Q36SessionError::invalid, "the index read refuses another model's file");
    {   // a corrupted payload: the index read passes it by (it never reads the payload), the full read refuses it
        const std::string bad2 = "scratch/q36_session_test/bad2.sess";
        std::vector<uint8_t> all = slurp(path);
        all[all.size() - 1] ^= 0x40;
        std::FILE* bf = std::fopen(bad2.c_str(), "wb");
        if (bf) { std::fwrite(all.data(), 1, all.size(), bf); std::fclose(bf); }
        check(q36::q36_session_read_header(bad2, h.id, g, ih, err, {}, &kind),
              "the index read does not pay the payload: a corrupted payload passes it by");
        check(!q36::q36_session_read(bad2, h.id, g, f2, bytes, err, {}, &kind) &&
              kind == q36::Q36SessionError::invalid, "the full read still refuses the corrupted payload");
    }

    // ---- the match rule (the engine's match_len, host side): a proper start with the same pictures
    const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<q36::Q36ImgKey> imgs = {{1, 2, 0xdeadbeefull}};
    check(q36::q36_session_match(f.h, ids, imgs) == 6, "the held tokens are a proper start: 6 reused");
    check(q36::q36_session_match(f.h, h.tokens, imgs) == 0, "a prompt equal to the held tokens is not a continuation");
    std::vector<int32_t> other_ids = ids; other_ids[2] = 9;
    check(q36::q36_session_match(f.h, other_ids, imgs) == 0, "a rewritten token: nothing reused");
    std::vector<q36::Q36ImgKey> imgs2 = imgs; imgs2[0].hash ^= 1;
    check(q36::q36_session_match(f.h, ids, imgs2) == 0, "the same tokens with a different picture: nothing reused");
    q36::Q36SessionHeader mid = f.h;
    mid.pos = 2; mid.tokens = {1, 2}; mid.imgs.clear();   // the held run ends inside the picture at cell 1
    check(q36::q36_session_match(mid, ids, imgs) == 0, "a held run ending inside a picture cannot continue");
    q36::Q36SessionHeader empty = f.h;
    empty.pos = 0; empty.tokens.clear(); empty.imgs.clear();
    check(q36::q36_session_match(empty, ids, {}) == 0, "an empty conversation never matches");

    // ---- the fingerprint rules: same bytes same hash, changed size or head changes it
    {
        const std::string m1 = "scratch/q36_session_test/model1.gguf", m2 = "scratch/q36_session_test/model2.gguf";
        std::vector<uint8_t> mb(3u << 20, 7);
        mb[100] = 1; mb[mb.size() - 1] = 2;
        std::FILE* mf = std::fopen(m1.c_str(), "wb");
        if (mf) { std::fwrite(mb.data(), 1, mb.size(), mf); std::fclose(mf); }
        mb[mb.size() / 2] = 5;   // an edit in the middle, the size kept: NOT detected (the documented rule)
        mf = std::fopen(m2.c_str(), "wb");
        if (mf) { std::fwrite(mb.data(), 1, mb.size(), mf); std::fclose(mf); }
        std::string e1, e2;
        const uint64_t fp1 = q36::q36_model_fingerprint(m1, e1), fp2 = q36::q36_model_fingerprint(m2, e2);
        check(fp1 != 0 && fp1 == fp2, "a middle edit that keeps the size is not detected (documented)");
        mb.resize(mb.size() - 1);
        mf = std::fopen(m2.c_str(), "wb");
        if (mf) { std::fwrite(mb.data(), 1, mb.size(), mf); std::fclose(mf); }
        const uint64_t fp3 = q36::q36_model_fingerprint(m2, e2);
        check(fp3 != 0 && fp3 != fp1, "a different size fingerprints differently");
        check(q36::q36_model_fingerprint("scratch/q36_session_test/absent.gguf", e1) == 0 && !e1.empty(),
              "an unreadable model file says so");
    }
    // the config fingerprint: the shape, the backend and the engine version all enter it
    check(q36::q36_config_fingerprint(g, "cuda", "1.3") == q36::q36_config_fingerprint(g, "cuda", "1.3"),
          "the config fingerprint is stable");
    check(q36::q36_config_fingerprint(g, "cuda", "1.3") != q36::q36_config_fingerprint(g, "hip", "1.3"),
          "no cross-backend restore");
    check(q36::q36_config_fingerprint(g, "cuda", "1.3") != q36::q36_config_fingerprint(g2, "cuda", "1.3"),
          "the shape enters the config fingerprint");
    // the error names are the ones the server's SessionRefused.STATUS accepts
    check(std::strcmp(q36::q36_session_error_name(q36::Q36SessionError::invalid), "invalid") == 0 &&
          std::strcmp(q36::q36_session_error_name(q36::Q36SessionError::storage), "storage") == 0 &&
          std::strcmp(q36::q36_session_error_name(q36::Q36SessionError::memory), "memory") == 0 &&
          std::strcmp(q36::q36_session_error_name(q36::Q36SessionError::io), "io") == 0,
          "the error names match the server's kinds");

    if (fails) { std::printf("q36_session_test FAILED (%d of %d checks)\n", fails, checks); return 1; }
    std::printf("q36_session_test OK (%d checks)\n", checks);
    return 0;
}
