// GL0.6's group-Comm test: the family's TP Comm (glm_tp_comm.hpp) over a FAKE device layer - the
// plan's "the fake backend runs PeerComm and HostBounce with 2 and 4 members, including a member
// stalling (no hang, logged per D-054)".  The fake's copies MOVE the bytes (a recording fake proves
// the call shape; this one proves the protocol: the push lands in the receiver's slot, the flag
// stamps, the member-order sum lands the same bits on every member).  The group is driven in the
// Comm's two phases - every member pushes, then every member completes - the concurrency the real
// per-card streams give for free (ik2's tp_push / tp_reduce split).  Held: the two link forms (Peer
// within a pair, HostBounce across sockets - mangonel's 2+2 mixed group included), the P2P fallback
// to the bounce, F32 and F16 sums bitwise against the test's own member-order transcription (F16 with
// DS4 ar_host_sum's clamp / rtne, exercised with a clamping partial and a NaN), the seq / slot parity
// across consecutive sums, the refusals (an over-wide sum, an odd dtype, a dead ring), the one-card
// group, and the stall: a member that never pushes is refused with a logged line and no hang, and a
// fresh group with the member in it then sums fine.
#include "glimmer/kernels/glm_tp.hpp"
#include "glimmer/kernels/glm_tp_comm.hpp"

#include "maya/kernels/f16_bits.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;
using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
// (the message part is optional: a bare CHECK(x) prints the condition, CHECK(x, fmt, ...) the
// message - glm_tp_check_msg's no-argument overload takes the empty __VA_ARGS__)
static void glm_tp_check_msg() {}
template <typename... A>
static void glm_tp_check_msg(const char* fmt, A... a) { std::fprintf(stderr, fmt, a...); }

#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s", __FILE__, __LINE__, #c); \
            glm_tp_check_msg(__VA_ARGS__);                             \
            std::fputc('\n', stderr);                                  \
        }                                                              \
    } while (0)

namespace {

/// The fake device layer (comm_test.cpp's shape, with one addition): every call recorded, peer
/// access a settable pair set, pins answered with malloc'd memory - and the copies MOVE the bytes,
/// so a group's slots and flags behave like memory the protocol can rely on.
struct FakeDevice final : ex::DeviceApi {
    struct Copy {
        void* dst;
        int dst_dev;
        const void* src;
        int src_dev;
        size_t bytes;
        ex::CopyKind kind;
    };
    std::vector<Copy> copies;
    int unpins = 0;
    int syncs = 0;
    std::map<std::pair<int, int>, bool> p2p;
    bool fail_pin = false;

    bool can_access_peer(int a, int b) override {
        const auto it = p2p.find({a, b});
        return it != p2p.end() && it->second;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, ex::CopyKind kind,
             ex::Stream s) override {
        (void) s;
        copies.push_back(Copy{dst, dst_dev, src, src_dev, bytes, kind});
        if (dst != nullptr && src != nullptr && bytes != 0) std::memcpy(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        if (fail_pin) return 2;
        *p = std::malloc(bytes);
        return 0;
    }
    void host_unpin(void* p) override {
        std::free(p);
        ++unpins;
    }
    void stream_sync(ex::Stream s) override {
        (void) s;
        ++syncs;
    }
};

/// One TP group: `size` members over one fake device layer, each member's recv slots and partial
/// buffer plain memory (the unified addressing the Comm's header names), one shared flags buffer
/// (host-visible memory, zeroed at init - DS4's ArGroup shape).  links[m][j] is member m's link to
/// member j (links[m][m] unused).
struct Group {
    int size = 0;
    int slots = 2;
    int64_t max_bytes = 0;
    FakeDevice dev;
    std::vector<std::vector<char>> recvs;   // [member]: slots * size * max_bytes
    std::vector<std::vector<float>> bufs;   // [member]: the partial (max_bytes / 4 floats)
    std::vector<uint64_t> flags;            // [size][slots], shared
    std::vector<void*> peer_ptrs;           // [size] the recvs' addresses (the config's peers_recv)
    std::vector<std::unique_ptr<GlmTpComm>> comms;

    void build(int size_, std::vector<std::vector<ex::CommKind>> links, int64_t max_bytes_, int slots_ = 2,
               size_t chunk = 16, bool fail_pin = false) {
        size = size_;
        max_bytes = max_bytes_;
        slots = slots_;
        dev.fail_pin = fail_pin;
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                if (a != b) dev.p2p[{a, b}] = links[a][b] == ex::CommKind::Peer;
        recvs.assign(size, std::vector<char>((size_t) slots * size * (size_t) max_bytes, 0));
        bufs.assign(size, std::vector<float>((size_t) max_bytes / 4, 0.0f));
        flags.assign((size_t) size * slots, 0);
        peer_ptrs.assign(size, nullptr);
        for (int j = 0; j < size; ++j) peer_ptrs[j] = recvs[j].data();
        comms.clear();
        for (int m = 0; m < size; ++m) {
            GlmTpCommConfig cfg;
            cfg.rank = m;
            cfg.size = size;
            cfg.devs.resize(size);
            for (int j = 0; j < size; ++j) cfg.devs[j] = j;
            cfg.links = links[m];
            cfg.devices = &dev;
            cfg.recv = recvs[m].data();
            cfg.peers_recv = peer_ptrs.data();
            cfg.flags = flags.data();
            cfg.max_bytes = max_bytes;
            cfg.slots = slots;
            cfg.bounce_chunk_bytes = chunk;
            cfg.bounce_ring_slots = 2;
            cfg.stall_polls = 64;
            comms.push_back(std::make_unique<GlmTpComm>(cfg));
        }
    }

    /// The group's all-reduce, in the two phases: every member pushes, then every member completes.
    /// `skip` (>= 0) is the stalled member - it never pushes, so its flag row never stamps.
    bool run_all(ex::DType dt, size_t bytes, int skip = -1) {
        bool ok = true;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->push_reduce(nullptr, bufs[m].data(), bytes, dt) && ok;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->complete_reduce(nullptr, bufs[m].data()) && ok;
        return ok;
    }
};

/// The test's own member-order F32 sum (the order fixed; the Comm must land these bits).
void sum_f32_ref(const std::vector<std::vector<float>>& parts, std::vector<float>& out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float a = parts[0][i];
        for (size_t j = 1; j < parts.size(); ++j) a += parts[j][i];
        out[i] = a;
    }
}

/// DS4 ar_host_sum's arithmetic, transcribed here from src/ds4/ds4_host_ar.cpp's contract (each
/// partial to F32 exactly, the adds in member order, the clamp with a NaN to -65504, rtne to FP16 -
/// the tree's numpy-oracle-verified converters do the two ends).
uint16_t sum_f16_ref(const std::vector<std::vector<uint16_t>>& parts, size_t i) {
    float v = maya::kernels::f32_from_f16(parts[0][i]);
    for (size_t j = 1; j < parts.size(); ++j) v += maya::kernels::f32_from_f16(parts[j][i]);
    v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
    return maya::kernels::f16_from_f32(v);
}

std::vector<ex::CommKind> all_links(int size, ex::CommKind k) {
    std::vector<ex::CommKind> row(size, k);
    return row;
}

/// stderr captured across `fn` (the stall case's D-054 log line is part of the contract).
template <typename F>
std::string capture_stderr(F fn) {
    std::fflush(stderr);
    int fds[2];
    if (pipe(fds) != 0) return "<pipe failed>";
    const int backup = dup(2);
    dup2(fds[1], 2);
    fn();
    std::fflush(stderr);
    dup2(backup, 2);
    close(backup);
    close(fds[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    close(fds[0]);
    return out;
}

struct Rng {
    uint64_t s = 0x243F6A8885A308D3ull;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = (z ^ (z >> 31)) * 0xD1342543EA966F93ull;
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
        return (float) (2.0 * u - 1.0);
    }
};

}  // namespace

int main() {
    // ---- the one-card group: every verb a no-op that succeeds (NullComm's case) ----
    {
        Group g;
        g.build(1, {all_links(1, ex::CommKind::None)}, 64);
        CHECK(g.comms[0]->valid());
        CHECK(g.comms[0]->kind() == ex::CommKind::None);
        g.bufs[0][0] = 3.0f;
        CHECK(g.comms[0]->all_reduce(nullptr, g.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(g.bufs[0][0] == 3.0f);
        CHECK(g.dev.copies.empty());
    }

    // ---- TP2, all-Peer, F32: the partials land in each other's slots, the sums are the member-
    // order sums bitwise, identical on both members ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
        Rng rng;
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) g.bufs[m][i] = rng.next() * (m == 0 ? 1.0f : 0.5f);
        std::vector<float> want(16);
        sum_f32_ref(g.bufs, want, 16);
        CHECK(g.run_all(ex::DType::Float32, 64));
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) CHECK(g.bufs[m][i] == want[i], "member %d element %zu", m, i);
        // the pushes were peer copies of the whole partial (no chunking on the Peer link)
        CHECK(g.dev.copies.size() == 2);
        for (const auto& c : g.dev.copies) {
            CHECK(c.kind == ex::CopyKind::DeviceToDevice);
            CHECK(c.bytes == 64);
        }
        CHECK(g.dev.syncs >= 2);
    }

    // ---- TP2, all-Peer, F16: DS4's arithmetic bitwise, a clamping partial and a NaN included ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
        // member 0: ordinary values; member 1: one huge (+70000 -> the clamp) and one NaN partial
        std::vector<uint16_t> p0(16), p1(16);
        Rng rng;
        for (int i = 0; i < 16; ++i) {
            p0[i] = maya::kernels::f16_from_f32(rng.next() * 4.0f);
            p1[i] = maya::kernels::f16_from_f32(rng.next() * 0.25f);
        }
        p1[3] = maya::kernels::f16_from_f32(70000.0f);   // over FP16's range: the clamp
        p1[7] = 0x7FC0u;                                 // a quiet NaN's FP16 bits, on the wire
        std::memcpy(g.bufs[0].data(), p0.data(), 32);
        std::memcpy(g.bufs[1].data(), p1.data(), 32);
        std::vector<std::vector<uint16_t>> parts = {p0, p1};
        CHECK(g.run_all(ex::DType::Float16, 32));
        for (int m = 0; m < 2; ++m) {
            const uint16_t* out = reinterpret_cast<const uint16_t*>(g.bufs[m].data());
            for (int i = 0; i < 16; ++i) CHECK(out[i] == sum_f16_ref(parts, (size_t) i), "member %d element %d", m, i);
        }
        // the NaN partial's sum went where DS4's says: -65504's bits, not a NaN's
        const uint16_t* out0 = reinterpret_cast<const uint16_t*>(g.bufs[0].data());
        CHECK(out0[7] == maya::kernels::f16_from_f32(-65504.0f));
    }

    // ---- TP4, mangonel's 2+2 mixed links: pairs Peer, across sockets HostBounce ----
    {
        Group g;
        // P2P within each socket pair only (mangonel's measured 2+2)
        std::vector<std::vector<ex::CommKind>> links(4);
        for (int m = 0; m < 4; ++m) {
            links[m].assign(4, ex::CommKind::HostBounce);
            for (int j = 0; j < 4; ++j)
                if (j != m) links[m][j] = (m / 2) == (j / 2) ? ex::CommKind::Peer : ex::CommKind::HostBounce;
        }
        g.build(4, links, 512, 2, 32);   // tiny chunks: the chunking is visible in the records
        Rng rng;
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) g.bufs[m][i] = rng.next();
        std::vector<float> want(32);
        sum_f32_ref(g.bufs, want, 32);
        CHECK(g.run_all(ex::DType::Float32, 128));
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) CHECK(g.bufs[m][i] == want[i], "member %d element %zu", m, i);
        // the link mix: one peer copy per member (its pair), the other two peers' pushes chunked
        size_t d2d = 0, d2h = 0, h2d = 0;
        for (const auto& c : g.dev.copies) {
            if (c.kind == ex::CopyKind::DeviceToDevice) ++d2d;
            else if (c.kind == ex::CopyKind::DeviceToHost) ++d2h;
            else ++h2d;
        }
        CHECK(d2d == 4);                  // 4 members x 1 in-pair peer each
        CHECK(d2h == 32 && h2d == 32);    // 4 members x 2 cross-socket peers x 4 chunks (128 B / 32 B)
        for (const auto& c : g.dev.copies)
            if (c.kind != ex::CopyKind::DeviceToDevice) CHECK(c.bytes <= 32);
        CHECK(g.comms[0]->kind() == ex::CommKind::HostBounce);   // the group spans a bounce
    }

    // ---- the P2P fallback: a Peer kind the device layer says no P2P to rides the bounce ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256, 2, 16);
        g.dev.p2p.clear();   // rebuild with the facts as they are: no pair has P2P
        g.comms.clear();
        for (int m = 0; m < 2; ++m) {
            GlmTpCommConfig cfg;
            cfg.rank = m;
            cfg.size = 2;
            cfg.devs = {0, 1};
            cfg.links = all_links(2, ex::CommKind::Peer);
            cfg.devices = &g.dev;
            cfg.recv = g.recvs[m].data();
            cfg.peers_recv = g.peer_ptrs.data();
            cfg.flags = g.flags.data();
            cfg.max_bytes = 256;
            cfg.slots = 2;
            cfg.bounce_chunk_bytes = 16;
            cfg.stall_polls = 64;
            g.comms.push_back(std::make_unique<GlmTpComm>(cfg));
        }
        CHECK(g.comms[0]->kind() == ex::CommKind::HostBounce);   // the downgrade shows in the kind
        g.bufs[0][0] = 1.0f;
        g.bufs[1][0] = 2.0f;
        CHECK(g.run_all(ex::DType::Float32, 4));
        CHECK(g.bufs[0][0] == 3.0f && g.bufs[1][0] == 3.0f);
        bool all_bounced = true;
        for (const auto& c : g.dev.copies)
            if (c.kind == ex::CopyKind::DeviceToDevice) all_bounced = false;
        CHECK(all_bounced);
    }

    // ---- the seq / slot parity: five consecutive sums, every one correct (no stale slot) ----
    {
        Group g;
        g.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                    all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                256);
        Rng rng;
        for (int k = 1; k <= 5; ++k) {
            std::vector<std::vector<float>> parts(4, std::vector<float>(8));
            for (int m = 0; m < 4; ++m)
                for (int i = 0; i < 8; ++i) {
                    g.bufs[m][i] = rng.next() * (float) k;
                    parts[m][i] = g.bufs[m][i];
                }
            std::vector<float> want(8);
            sum_f32_ref(parts, want, 8);
            CHECK(g.run_all(ex::DType::Float32, 32));
            for (int m = 0; m < 4; ++m)
                for (int i = 0; i < 8; ++i) CHECK(g.bufs[m][i] == want[i], "sum %d member %d element %d", k, m, i);
            CHECK(g.comms[0]->seq() == (uint64_t) k);
        }
    }

    // ---- the stall: a member that never pushes is refused, logged (D-054), and never hangs ----
    {
        Group g;
        g.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                    all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                256);
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 8; ++i) g.bufs[m][i] = 1.0f + (float) m;
        std::string log;
        bool ok[4] = {true, true, true, true};
        log = capture_stderr([&] {
            for (int m = 0; m < 4; ++m)
                if (m != 2) ok[m] = g.comms[m]->push_reduce(nullptr, g.bufs[m].data(), 32, ex::DType::Float32);
            for (int m = 0; m < 4; ++m)
                if (m != 2) ok[m] = g.comms[m]->complete_reduce(nullptr, g.bufs[m].data()) && ok[m];
        });
        for (int m = 0; m < 4; ++m)
            if (m != 2) CHECK(!ok[m], "member %d did not refuse the stalled group", m);
        CHECK(log.find("member 2 stalled") != std::string::npos);   // logged per D-054
        CHECK(log.find("D-054") != std::string::npos);
        // the stalled member's slots did receive the others' pushes (the copies moved bytes)
        size_t into2 = 0;
        for (const auto& c : g.dev.copies)
            if (c.dst_dev == 2) ++into2;
        CHECK(into2 == 3);
        // and a fresh group with all four members in it then sums fine (the protocol recovers)
        Group g2;
        g2.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                     all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                 256);
        for (int m = 0; m < 4; ++m) g2.bufs[m][0] = (float) (m + 1);
        CHECK(g2.run_all(ex::DType::Float32, 32));
        for (int m = 0; m < 4; ++m) CHECK(g2.bufs[m][0] == 10.0f);   // 1 + 2 + 3 + 4, every member
    }

    // ---- the refusals: an over-wide sum, an odd dtype, a dead ring, a bad config ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64);
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 65, ex::DType::Float32));   // over the slot
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 7, ex::DType::Float16));    // odd bytes
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 8, ex::DType::Float64));    // not a wire dtype
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 8, ex::DType::Int32));
        CHECK(!g.comms[0]->push_reduce(nullptr, nullptr, 8, ex::DType::Float32));
        CHECK(g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 0, ex::DType::Float32));     // 0 bytes: true
        CHECK(g.comms[0]->complete_reduce(nullptr, g.bufs[0].data()));
        CHECK(g.dev.copies.empty());                                                           // ...and nothing queued
        CHECK(!g.comms[0]->complete_reduce(nullptr, g.bufs[0].data()));                        // nothing pending now
        // the collectives the group does not carry answer false (the caller escalates)
        char buf[16];
        CHECK(!g.comms[0]->all_gather(nullptr, buf, buf, 8, ex::DType::Float32));
        CHECK(!g.comms[0]->send(nullptr, 1, buf, 8));
        CHECK(!g.comms[0]->recv(nullptr, 1, buf, 8));
        // a ring that will not pin leaves the Comm invalid (HostBounceComm's contract)
        Group dead;
        dead.build(2, {all_links(2, ex::CommKind::HostBounce), all_links(2, ex::CommKind::HostBounce)}, 64, 2, 16,
                   true);
        CHECK(!dead.comms[0]->valid());
        CHECK(!dead.comms[0]->all_reduce(nullptr, dead.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(dead.dev.copies.empty());
        // the parity rule: a group of more than one member refuses fewer than two slots
        Group tight;
        tight.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64, 1);
        CHECK(!tight.comms[0]->valid());
        // a bad rank / size is refused at construction
        GlmTpCommConfig bad;
        bad.rank = 5;
        bad.size = 2;
        CHECK(!GlmTpComm(bad).valid());
        // one outstanding reduce per member: a second push before the complete refuses
        Group g3;
        g3.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64);
        CHECK(g3.comms[0]->push_reduce(nullptr, g3.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(!g3.comms[0]->push_reduce(nullptr, g3.bufs[0].data(), 16, ex::DType::Float32));
    }

    if (g_fail == 0) {
        std::printf("glm_tp_comm_test: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "glm_tp_comm_test: %d checks, %d FAILURES\n", g_checks, g_fail);
    return 1;
}