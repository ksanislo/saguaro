// src/qwen35 (include side): the q36 engine's saved conversations - one file holding one conversation's whole state
// at a completed turn, the way QFN keeps its session files (strata/core/conversation_file.hpp) but at this family's
// own shape: dense K/V cells (the attention layers plus the in-file MTP block's), the GDN conv + recurrent rows, the
// final hidden (the MTP seed), the position, the rotary offset, the held tokens and their pictures.  Pure host code:
// no CUDA, so the layout and the identity rules are testable on any CPU (src/qwen35/q36_session_test.cpp).
//
// The GDN recurrent state cannot be rewound, so a q36 file is ONE snapshot at the point it was taken and the only
// restore point it carries is that point - which is why the engine saves only at a completed turn (the live tokens
// end at a message boundary, where the next prompt continues) and a prompt that diverges before it reads from the
// start.  Checkpoints at message starts, the way QFN's chain marks them; one snapshot per file here.
//
// Format v1 is little-endian, fixed-width integers and IEEE-754 floats; a big-endian build is refused at compile
// time.  The hashes detect accidental corruption; they do not authenticate a file: restore trusted files only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#define Q36_FSYNC _commit
#define Q36_FILENO _fileno
#else
#include <fcntl.h>
#include <unistd.h>
#define Q36_FSYNC fsync
#define Q36_FILENO fileno
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "q36 session files are little-endian: this build cannot read or write them"
#endif

namespace strata::qwen35 {

// A picture in a saved conversation: its first cell, its rows, and the hash the identity rules compare it by
// (the engine's ImgKey, the same three fields).
struct Q36ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const Q36ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
    bool operator!=(const Q36ImgKey& o) const { return !(*this == o); }
};

// The shape a file is bound to: a file of another shape is refused at read, one checked field at a time, the way
// the family's load-time refusal works (core/family_layout.hpp).  `ctx` is part of it: the K/V cells are stored
// [0, pos) of a cache of exactly this context.
struct Q36Geom {
    int32_t ctx = 0, n_layers = 0, n_attn = 0, n_gdn = 0;   // n_attn counts the MTP block when has_mtp
    int32_t n_head_kv = 0, head_dim = 0;
    int32_t conv_channels = 0, conv_len = 0;                // ssm_conv_channels, ssm_d_conv
    int32_t v_heads = 0, state_size = 0;                    // ssm_v_heads, ssm_state_size
    int32_t n_embd = 0, n_vocab = 0;
    int32_t has_mtp = 0;
    bool operator==(const Q36Geom& o) const {
        return ctx == o.ctx && n_layers == o.n_layers && n_attn == o.n_attn && n_gdn == o.n_gdn &&
               n_head_kv == o.n_head_kv && head_dim == o.head_dim && conv_channels == o.conv_channels &&
               conv_len == o.conv_len && v_heads == o.v_heads && state_size == o.state_size && n_embd == o.n_embd &&
               n_vocab == o.n_vocab && has_mtp == o.has_mtp;
    }
    bool operator!=(const Q36Geom& o) const { return !(*this == o); }
};

// What the file is bound to besides the shape: a fingerprint of the model file it was computed with, and one of
// the engine settings that change what the saved bytes mean (the shape, the backend).  Sampling, seeds and draft
// tuning are not here: they change what is computed next, not what the saved cells hold (core's rule).
struct Q36Identity {
    uint64_t model = 0, config = 0;
    bool operator==(const Q36Identity& o) const { return model == o.model && config == o.config; }
    bool operator!=(const Q36Identity& o) const { return !(*this == o); }
};

// Why a session file operation failed, in QFN's categories (the server maps them to HTTP statuses the same way):
//   invalid   not a session file, corrupt, another model or shape, over the read limits, nothing to save
//   storage   no room on the disk
//   memory    the RAM preflight refused it, or an allocation failed
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder
enum class Q36SessionError { none, invalid, storage, memory, io };
inline const char* q36_session_error_name(Q36SessionError e) {
    switch (e) {
        case Q36SessionError::invalid: return "invalid";
        case Q36SessionError::storage: return "storage";
        case Q36SessionError::memory: return "memory";
        case Q36SessionError::io: return "io";
        default: return "none";
    }
}

// Non-cryptographic 64-bit hash with FNV-1a rounds and a final avalanche mix (its own stream, not XXH64):
// corruption and identity checks, not adversarial input.  Streaming and one-shot agree.
class Q36Hasher {
public:
    explicit Q36Hasher(uint64_t seed = 0) : h_(seed) {}
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h_ = (h_ ^ p[i]) * 0x100000001b3ull;
            h_ = (h_ << 13) | (h_ >> 51);
        }
    }
    uint64_t digest() const {
        uint64_t x = h_;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
        x ^= x >> 29; x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 32;
        return x;
    }
private:
    uint64_t h_;
};
inline uint64_t q36_hash64(const void* data, size_t n, uint64_t seed) {
    Q36Hasher h(seed);
    h.update(data, n);
    return h.digest();
}

// The sampled fingerprint of the model file: its size, its first and last MiB (core's session_model_fingerprint
// rule, one file).  An edit in the middle that keeps the size is not detected: model files must not change while
// sessions saved with them are kept.
inline uint64_t q36_model_fingerprint(const std::string& path, std::string& error) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { error = "cannot read the model file " + path; return 0; }
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); error = "cannot size the model file " + path; return 0; }
    const long long size = std::ftell(f);
    if (size < 0) { std::fclose(f); error = "cannot size the model file " + path; return 0; }
    Q36Hasher h(0x51364d4full);   // "Q36MO"
    const uint64_t sz = (uint64_t) size;
    h.update(&sz, 8);
    std::vector<uint8_t> buf((size_t) 1 << 20);
    std::fseek(f, 0, SEEK_SET);
    const size_t head = std::fread(buf.data(), 1, buf.size(), f);
    h.update(buf.data(), head);
    const long long tail_off = size > (long long) buf.size() ? size - (long long) buf.size() : 0;
    std::fseek(f, (long) tail_off, SEEK_SET);
    const size_t tail = std::fread(buf.data(), 1, buf.size(), f);
    h.update(buf.data(), tail);
    std::fclose(f);
    return h.digest();
}

// The config fingerprint: the shape, the backend ("cuda" or "hip": no cross-backend restore) and the engine build
// (a file is bound to one engine version).  Built by the engine from its own runtime.
inline uint64_t q36_config_fingerprint(const Q36Geom& geom, const char* backend, const char* engine_version) {
    Q36Hasher h(0x51364346ull);   // "Q36CF"
    const int32_t* gf = &geom.ctx;   // Q36Geom is 13 int32s, no padding
    h.update(gf, sizeof geom);
    h.update(backend, std::strlen(backend));
    h.update(engine_version, std::strlen(engine_version));
    return h.digest();
}

// ---- the state layout (bytes; the engine's alloc_session sizes, so a file and a session agree by construction)

struct Q36StateSizes {
    uint64_t hlast = 0;          // the final normed hidden (the MTP seed): n_embd f32
    uint64_t conv_row = 0;       // one GDN layer's conv state: conv_channels * (conv_len - 1) f32
    uint64_t s_row = 0;          // one GDN layer's recurrent state: v_heads * state_size^2 f32
    uint64_t kv_cell = 0;        // one cell of every attention layer's K and V (incl the MTP block): f32
};
inline Q36StateSizes q36_state_sizes(const Q36Geom& g) {
    Q36StateSizes z;
    z.hlast = (uint64_t) g.n_embd * 4;
    z.conv_row = (uint64_t) g.conv_channels * (uint64_t) (g.conv_len > 0 ? g.conv_len - 1 : 0) * 4;
    z.s_row = (uint64_t) g.v_heads * (uint64_t) g.state_size * (uint64_t) g.state_size * 4;
    z.kv_cell = (uint64_t) g.n_attn * (uint64_t) g.n_head_kv * (uint64_t) g.head_dim * 2 * 4;   // K and V
    return z;
}
// The payload: hlast, then per state index in the engine's order (the layers, then the MTP block) - an attention
// layer's K cells then V cells [0, pos), a GDN layer's conv row then its recurrent row.
inline uint64_t q36_payload_bytes(const Q36Geom& g, uint64_t pos) {
    const Q36StateSizes z = q36_state_sizes(g);
    return z.hlast + (uint64_t) g.n_gdn * (z.conv_row + z.s_row) + z.kv_cell * pos;
}

// ---- the file

constexpr char kQ36SessionMagic[8] = {'Q', '3', '6', 'S', 'E', 'S', 'S', '1'};
constexpr uint32_t kQ36SessionVersion = 1;
constexpr size_t kQ36ImgBytes = 24;   // cell i64, n i64, hash u64

struct Q36SessionHeader {
    Q36Identity id;
    Q36Geom geom;
    int64_t pos = 0;
    int32_t rdelta = 0;
    std::vector<int32_t> tokens;      // the held tokens: tokens.size() == pos
    std::vector<Q36ImgKey> imgs;      // the pictures among them
};

// Fixed part of the header, little-endian, in order: magic[8], u32 version, u64 id_model, u64 id_config,
// geom (13 x i32), i64 pos, i32 rdelta, u64 n_tokens, u64 n_imgs, u64 payload_bytes, u64 payload_hash,
// u64 header_hash (over every byte before it).  Then the tokens (i32 each), the images (24 bytes each),
// then the payload.
namespace detail {
inline void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
inline void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
inline uint32_t get32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << (8 * i);
    return v;
}
inline uint64_t get64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}
inline void geom_put(std::vector<uint8_t>& b, const Q36Geom& g) {
    const int32_t f[13] = {g.ctx, g.n_layers, g.n_attn, g.n_gdn, g.n_head_kv, g.head_dim, g.conv_channels,
                           g.conv_len, g.v_heads, g.state_size, g.n_embd, g.n_vocab, g.has_mtp};
    for (int32_t v : f) put32(b, (uint32_t) v);
}
inline void geom_get(const uint8_t* p, Q36Geom& g) {
    int32_t* f[13] = {&g.ctx, &g.n_layers, &g.n_attn, &g.n_gdn, &g.n_head_kv, &g.head_dim, &g.conv_channels,
                      &g.conv_len, &g.v_heads, &g.state_size, &g.n_embd, &g.n_vocab, &g.has_mtp};
    for (int i = 0; i < 13; ++i) f[i][0] = (int32_t) get32(p + 4 * (size_t) i);
}
constexpr size_t kFixedHeader = 8 + 4 + 8 + 8 + 13 * 4 + 8 + 4 + 8 + 8 + 8 + 8 + 8;
}  // namespace detail

inline std::vector<uint8_t> q36_session_header_bytes(const Q36SessionHeader& h, uint64_t payload_bytes,
                                                     uint64_t payload_hash) {
    std::vector<uint8_t> b;
    b.reserve(detail::kFixedHeader);
    for (char c : kQ36SessionMagic) b.push_back((uint8_t) c);
    detail::put32(b, kQ36SessionVersion);
    detail::put64(b, h.id.model);
    detail::put64(b, h.id.config);
    detail::geom_put(b, h.geom);
    detail::put64(b, (uint64_t) h.pos);
    detail::put32(b, (uint32_t) h.rdelta);
    detail::put64(b, (uint64_t) h.tokens.size());
    detail::put64(b, (uint64_t) h.imgs.size());
    detail::put64(b, payload_bytes);
    detail::put64(b, payload_hash);
    detail::put64(b, q36_hash64(b.data(), b.size(), 0x51364853ull));   // "Q36HS"
    return b;
}

// The whole file's size for a header (fixed part + tokens + images + payload).
inline uint64_t q36_file_bytes(const Q36SessionHeader& h, uint64_t payload_bytes) {
    return detail::kFixedHeader + 4ull * h.tokens.size() + kQ36ImgBytes * h.imgs.size() + payload_bytes;
}

// Optional knobs of a write.
struct Q36WriteOptions {
    // progress after every block handed to the OS (at most 16 MiB), and before a step that blocks in one call
    // ("flush", "publish"): the engine turns those into SESSION / SWAIT protocol lines.
    std::function<void(uint64_t done, uint64_t total)> progress;
    std::function<void(const char* phase, uint64_t bytes)> phase;
};

// The payload source: called once; it pushes the payload's bytes through `sink`, in the layout's order.  Its
// blocks may be any sizes; they must total q36_payload_bytes(geom, pos).
using Q36PayloadSource = std::function<bool(const std::function<bool(const void* data, size_t n)>& sink)>;

// Writes a temporary file beside `path` (created exclusively: never an existing file or link), flushes it, renames
// it over `path` and, on POSIX, flushes the folder.  A failure before the rename leaves any existing file at
// `path` untouched and removes only this call's temporary.  A failure of the folder flush after the rename returns
// false with `*published` true: the new file is at `path`, its directory entry may not survive a power loss.
inline bool q36_session_write(const std::string& path, const Q36SessionHeader& h, const Q36PayloadSource& payload,
                              size_t& bytes, std::string& error, const Q36WriteOptions& options = {},
                              bool* published = nullptr) {
    if (published) *published = false;
    const uint64_t pos = (uint64_t) (h.pos < 0 ? 0 : h.pos);
    if ((uint64_t) h.tokens.size() != pos) { error = "the header's token count is not its position"; return false; }
    const uint64_t payload_bytes = q36_payload_bytes(h.geom, pos);
    const uint64_t total = q36_file_bytes(h, payload_bytes);
    const std::string tmp = path + ".tmp";
    std::remove(tmp.c_str());   // a previous run killed mid-write may have left one: this call owns the name
    std::FILE* f = std::fopen(tmp.c_str(), "wbx");
    if (!f) { error = "cannot create " + tmp; return false; }
    bool ok = true;
    uint64_t sent = 0;
    auto put = [&](const void* d, size_t n) {
        if (ok && std::fwrite(d, 1, n, f) != n) { ok = false; error = "writing " + tmp + " failed"; }
        sent += n;
    };
    put(q36_session_header_bytes(h, payload_bytes, 0).data(), detail::kFixedHeader);
    for (int32_t t : h.tokens) {
        uint8_t b4[4];
        for (int i = 0; i < 4; ++i) b4[i] = (uint8_t) ((uint32_t) t >> (8 * i));
        put(b4, 4);
    }
    for (const Q36ImgKey& k : h.imgs) {
        uint8_t b24[kQ36ImgBytes];
        for (int i = 0; i < 8; ++i) b24[i] = (uint8_t) ((uint64_t) k.cell >> (8 * i));
        for (int i = 0; i < 8; ++i) b24[8 + i] = (uint8_t) ((uint64_t) k.n >> (8 * i));
        for (int i = 0; i < 8; ++i) b24[16 + i] = (uint8_t) (k.hash >> (8 * i));
        put(b24, kQ36ImgBytes);
    }
    // stream the payload: hash it, write it, report progress per 16 MiB moved
    Q36Hasher ph(0x51365059ull);   // "Q36PY"
    uint64_t seen = 0;
    if (ok && !payload) { error = "no payload source"; ok = false; }
    if (ok) {
        const bool rok = payload([&](const void* d, size_t n) {
            if (!ok) return false;
            ph.update(d, n);
            put(d, n);
            seen += n;
            if (options.progress && (seen >> 24) != ((seen - n) >> 24)) options.progress(sent, total);
            return ok;
        });
        if (!rok) { if (error.empty()) error = "the payload source failed"; ok = false; }
        if (ok && seen != payload_bytes) { error = "the payload source wrote the wrong byte count"; ok = false; }
    }
    if (ok) {   // patch the payload hash and the header hash: rewrite the fixed part at offset 0
        const std::vector<uint8_t> head2 = q36_session_header_bytes(h, payload_bytes, ph.digest());
        if (std::fseek(f, 0, SEEK_SET) != 0 || std::fwrite(head2.data(), 1, head2.size(), f) != head2.size())
            ok = false;
        else
            std::fseek(f, 0, SEEK_END);
    }
    if (ok) {
        if (options.phase) options.phase("flush", total);
        if (std::fflush(f) != 0) ok = false;
        if (ok && Q36_FSYNC(Q36_FILENO(f)) != 0) ok = false;
    }
    std::fclose(f);
    if (!ok) {
        std::remove(tmp.c_str());
        if (error.empty()) error = "writing " + tmp + " failed";
        return false;
    }
    if (options.phase) options.phase("publish", total);
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        error = "renaming " + tmp + " over " + path + " failed";
        std::remove(tmp.c_str());
        return false;
    }
    if (published) *published = true;
#if !defined(_WIN32)
    {   // flush the folder so the new name survives a power loss (POSIX; Windows has no folder flush)
        const size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) {
            const std::string dir = path.substr(0, slash);
            const int dfd = ::open(dir.c_str(), O_RDONLY);
            if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
        }
    }
#endif
    bytes = (size_t) total;
    return true;
}

// What a read checks before it allocates.  Every count is checked against the bytes left in the file and against
// these limits BEFORE its array is allocated.
struct Q36ReadLimits {
    uint64_t max_file_bytes = UINT64_MAX;
    uint64_t max_tokens = UINT64_MAX;
    uint64_t max_imgs = UINT64_MAX;
    std::function<void(uint64_t done, uint64_t total)> progress;
};

struct Q36SessionFile {
    Q36SessionHeader h;
    std::vector<uint8_t> payload;   // q36_payload_bytes(geom, pos) bytes, the engine's state order
};

namespace detail {
// The shared header path of every read: the two size checks, the fixed part, magic, version, header hash,
// identity, shape, counts against the limits, tokens and pictures.  On success the file is positioned just after
// the images and the payload's size and hash come back; on failure `*kind` says what kind it was.  One set of
// rules for the full read and for the cheap folder-index read alike.
inline bool read_validated_header(std::FILE* f, uint64_t size, const Q36Identity& id, const Q36Geom& geom,
                                  const Q36ReadLimits& limits, Q36SessionHeader& h, uint64_t& payload_bytes,
                                  uint64_t& payload_hash, std::string& error, Q36SessionError* kind) {
    auto fail = [&](Q36SessionError k, const std::string& why) {
        if (kind) *kind = k;
        error = why;
        return false;
    };
    if (size < (uint64_t) kFixedHeader) return fail(Q36SessionError::invalid, "too small to be a q36 session file");
    if (size > limits.max_file_bytes)
        return fail(Q36SessionError::invalid, "the file is over this engine's session limit");
    std::vector<uint8_t> fixed(kFixedHeader);
    if (std::fread(fixed.data(), 1, fixed.size(), f) != fixed.size())
        return fail(Q36SessionError::invalid, "truncated header");
    if (std::memcmp(fixed.data(), kQ36SessionMagic, 8) != 0)
        return fail(Q36SessionError::invalid, "not a q36 session file (magic)");
    if (get32(fixed.data() + 8) != kQ36SessionVersion)
        return fail(Q36SessionError::invalid, "unsupported q36 session file version");
    {   // header hash: over every fixed byte before the last 8
        const uint64_t want = get64(fixed.data() + kFixedHeader - 8);
        const uint64_t got = q36_hash64(fixed.data(), kFixedHeader - 8, 0x51364853ull);
        if (want != got) return fail(Q36SessionError::invalid, "the header hash does not match");
    }
    h.id.model = get64(fixed.data() + 12);
    h.id.config = get64(fixed.data() + 20);
    if (h.id != id) return fail(Q36SessionError::invalid, "this file was saved with another model or engine");
    geom_get(fixed.data() + 28, h.geom);
    if (h.geom != geom)
        return fail(Q36SessionError::invalid, "this file is of another shape (context, layers or state size)");
    h.pos = (int64_t) get64(fixed.data() + 28 + 52);
    h.rdelta = (int32_t) get32(fixed.data() + 28 + 60);
    const uint64_t n_tokens = get64(fixed.data() + 28 + 64);
    const uint64_t n_imgs = get64(fixed.data() + 36 + 64);
    payload_bytes = get64(fixed.data() + 44 + 64);
    payload_hash = get64(fixed.data() + 52 + 64);
    if (n_tokens > limits.max_tokens || n_imgs > limits.max_imgs)
        return fail(Q36SessionError::invalid, "the file's counts are over this engine's limits");
    if (h.pos < 0 || (uint64_t) h.pos != n_tokens || (uint64_t) h.pos > (uint64_t) geom.ctx)
        return fail(Q36SessionError::invalid, "the file's position does not match its tokens or context");
    if (payload_bytes != q36_payload_bytes(geom, (uint64_t) h.pos))
        return fail(Q36SessionError::invalid, "the file's payload size does not match its shape and position");
    if (size != kFixedHeader + 4ull * n_tokens + kQ36ImgBytes * n_imgs + payload_bytes)
        return fail(Q36SessionError::invalid, "the file size does not match its header");
    h.tokens.resize((size_t) n_tokens);
    if (n_tokens && std::fread(h.tokens.data(), 4, (size_t) n_tokens, f) != n_tokens)
        return fail(Q36SessionError::invalid, "truncated tokens");
    h.imgs.resize((size_t) n_imgs);
    for (uint64_t i = 0; i < n_imgs; ++i) {
        uint8_t b24[kQ36ImgBytes];
        if (std::fread(b24, 1, kQ36ImgBytes, f) != kQ36ImgBytes)
            return fail(Q36SessionError::invalid, "truncated images");
        h.imgs[(size_t) i].cell = (int64_t) get64(b24);
        h.imgs[(size_t) i].n = (int64_t) get64(b24 + 8);
        h.imgs[(size_t) i].hash = get64(b24 + 16);
        if (h.imgs[(size_t) i].cell < 0 || h.imgs[(size_t) i].n <= 0 ||
            h.imgs[(size_t) i].cell + h.imgs[(size_t) i].n > h.pos)
            return fail(Q36SessionError::invalid, "an image lies outside the file's tokens");
    }
    return true;
}
}  // namespace detail

// Full validation before `out` is replaced: magic, version, header hash, identity, shape, counts against the
// limits and the file size, payload size and hash.  On failure `out` is unchanged and `*kind` says what kind of
// failure it was.
inline bool q36_session_read(const std::string& path, const Q36Identity& id, const Q36Geom& geom,
                             Q36SessionFile& out, size_t& bytes, std::string& error,
                             const Q36ReadLimits& limits = {}, Q36SessionError* kind = nullptr) {
    auto fail = [&](Q36SessionError k, const std::string& why) {
        if (kind) *kind = k;
        error = why;
        return false;
    };
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail(Q36SessionError::io, "cannot open " + path);
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail(Q36SessionError::io, "cannot size " + path); }
    const long long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (size < 0) { std::fclose(f); return fail(Q36SessionError::io, "cannot size " + path); }
    Q36SessionFile next;
    uint64_t payload_bytes = 0, payload_hash = 0;
    if (!detail::read_validated_header(f, (uint64_t) size, id, geom, limits, next.h, payload_bytes, payload_hash,
                                       error, kind)) {
        std::fclose(f);
        return false;
    }
    next.payload.resize((size_t) payload_bytes);
    Q36Hasher ph(0x51365059ull);
    {   // read the payload in 16 MiB blocks, hashing and reporting progress as it comes
        uint64_t done = 0;
        std::vector<uint8_t> blk((size_t) 1 << 24);
        while (done < payload_bytes) {
            const size_t take = (size_t) std::min<uint64_t>(blk.size(), payload_bytes - done);
            if (std::fread(next.payload.data() + (size_t) done, 1, take, f) != take) {
                std::fclose(f);
                return fail(Q36SessionError::invalid, "truncated payload");
            }
            ph.update(next.payload.data() + (size_t) done, take);
            done += take;
            if (limits.progress) limits.progress(done, (uint64_t) size);
        }
    }
    std::fclose(f);
    if (ph.digest() != payload_hash) return fail(Q36SessionError::invalid, "the payload hash does not match");
    out = std::move(next);
    bytes = (size_t) size;
    if (kind) *kind = Q36SessionError::none;
    return true;
}

// What a session-folder index needs: the header, identity, shape, tokens and images (the payload is read too -
// one validation path, one set of rules).
struct Q36Peek {
    Q36SessionHeader h;
    uint64_t bytes = 0;
};
inline bool q36_session_peek(const std::string& path, const Q36Identity& id, const Q36Geom& geom, Q36Peek& out,
                             std::string& error, Q36SessionError* kind = nullptr) {
    Q36SessionFile f;
    size_t bytes = 0;
    if (!q36_session_read(path, id, geom, f, bytes, error, {}, kind)) return false;
    out.h = std::move(f.h);
    out.bytes = bytes;
    return true;
}

// The folder-index read: everything a match needs (identity, shape, tokens, pictures) validated exactly as a full
// read validates it, but the payload stays on disk - its hash is checked when the conversation is actually read
// back.  A folder of many files is indexed cheaply this way; only the one a prompt continues pays the payload.
inline bool q36_session_read_header(const std::string& path, const Q36Identity& id, const Q36Geom& geom,
                                    Q36SessionHeader& h, std::string& error,
                                    const Q36ReadLimits& limits = {}, Q36SessionError* kind = nullptr) {
    auto fail = [&](Q36SessionError k, const std::string& why) {
        if (kind) *kind = k;
        error = why;
        return false;
    };
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail(Q36SessionError::io, "cannot open " + path);
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail(Q36SessionError::io, "cannot size " + path); }
    const long long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (size < 0) { std::fclose(f); return fail(Q36SessionError::io, "cannot size " + path); }
    Q36SessionHeader g;
    uint64_t payload_bytes = 0, payload_hash = 0;
    const bool ok = detail::read_validated_header(f, (uint64_t) size, id, geom, limits, g, payload_bytes,
                                                  payload_hash, error, kind);
    std::fclose(f);
    if (!ok) return false;
    h = std::move(g);
    return true;
}

// The identity rule the engine and the session folder match by: the length of the file's held tokens when they are
// a proper start of `ids` with the same pictures, else 0 - the same rule as the engine's match_len over its live
// sessions (a held run that ends inside a picture cannot be continued: its embeddings are not in the state).
inline size_t q36_session_match(const Q36SessionHeader& h, const std::vector<int32_t>& ids,
                                const std::vector<Q36ImgKey>& imgs) {
    const size_t L = h.tokens.size();
    if (L == 0 || L >= ids.size()) return 0;
    if (std::memcmp(h.tokens.data(), ids.data(), L * 4) != 0) return 0;
    std::vector<Q36ImgKey> in_live;
    for (const Q36ImgKey& k : imgs) {
        if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
        else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
    }
    return in_live == h.imgs ? L : 0;
}

}  // namespace strata::qwen35
