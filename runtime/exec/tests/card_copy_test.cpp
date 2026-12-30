// @rule PLAT-3
// runtime/exec/tests/card_copy_test.cpp - exec::CardCopy's tests (PLAN-card-copies-145: one card-to-card
// copy for every engine; the design src/mm3/mm3_link.cuh carried, re-pointed here).  A FAKE device layer
// answers every call behind DeviceApi (device_api.hpp's card-copy verbs) and moves the bytes as the fake's
// unified memory - every buffer the test passes is real host memory, the fake's copy() memcpys - so the
// same bytes are checked on every path.  The plan's shapes: peers yes / no, the IOMMU on, one card, both
// directions at once, a failed peer copy falls back.  No GPU, no CUDA: the device layer is a vtable and
// the fake below records every call (the shape comm_test.cpp gives the Comms).
#include "saguaro/exec/card_copy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;

static int fails = 0;
static long checks = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        ++checks;                                                                            \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails;  \
    } while (0)

namespace {

using namespace ex;

/// The fake device layer for the card copies: every call recorded, the bytes moved as the fake's unified
/// memory (copy() memcpys between the test's host buffers), peer access a settable pair set, the IOMMU a
/// settable per-device answer, pins real allocations.  The peer copy's answer is settable (Ok / Refuse /
/// Corrupt - the PHB pair of #2666 returned success having moved nothing); a peer copy the pair has no
/// peer access for refuses, as the driver's does.
struct FakeCardDevice final : DeviceApi {
    struct Copy {
        void* dst;
        int dst_dev;
        const void* src;
        int src_dev;
        size_t bytes;
        CopyKind kind;
        Stream s;
    };
    struct Wait {
        Stream s;
        void* ev;
    };
    std::vector<Copy> copies;
    std::vector<Wait> waits;     // stream_wait calls, in order
    std::vector<Wait> records;   // event_record calls, in order
    std::vector<void*> pinned;   // the slots pinned so far, in order
    std::vector<void*> events;   // the handles created, in order
    std::vector<std::pair<int, int>> enabled;   // (current, peer) of each enable_peer / disable_peer
    int unpins = 0;
    int syncs = 0;
    int device_syncs = 0;
    int cur = 0;
    std::map<std::pair<int, int>, bool> p2p;
    std::map<int, bool> iommu;
    int fail_pin = false;
    int fail_copy_at = -1;   // the Nth copy (0-based) refuses; -1: none
    enum class D2D { Ok, Refuse, Corrupt } d2d = D2D::Ok;

    bool can_access_peer(int a, int b) override {
        const auto it = p2p.find({a, b});
        return it != p2p.end() && it->second;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        if (static_cast<int>(copies.size()) == fail_copy_at) return 7;
        if (kind == CopyKind::DeviceToDevice) {
            if (d2d == D2D::Refuse) return 7;
            // (the driver's shape: a peer copy needs both cards and the pair's peer access)
            if (src_dev < 0 || dst_dev < 0 || !can_access_peer(src_dev, dst_dev)) return 7;
            copies.push_back(Copy{dst, dst_dev, src, src_dev, bytes, kind, s});
            if (d2d == D2D::Corrupt) return 0;   // (#2666: success having moved nothing - dst keeps its bytes)
            std::memcpy(dst, src, bytes);        // (the fake's unified memory: every buffer is host memory)
            return 0;
        }
        copies.push_back(Copy{dst, dst_dev, src, src_dev, bytes, kind, s});
        std::memcpy(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        if (fail_pin) return 2;
        *p = std::malloc(bytes);
        pinned.push_back(*p);
        return 0;
    }
    void host_unpin(void* p) override {
        std::free(p);
        ++unpins;
    }
    void stream_sync(Stream s) override {
        (void) s;
        ++syncs;
    }
    int set_device(int dev) override {
        cur = dev;
        return 0;
    }
    int get_device(int* dev) override {
        *dev = cur;
        return 0;
    }
    int enable_peer(int peer) override {
        enabled.push_back({cur, peer});
        return 0;
    }
    int disable_peer(int peer) override {
        enabled.push_back({-cur - 2, peer});   // (a disable, marked: the current device negated and offset)
        return 0;
    }
    bool iommu_translates(int dev) override {
        const auto it = iommu.find(dev);
        return it != iommu.end() && it->second;
    }
    int stream_query(Stream s) override {
        (void) s;
        return 0;   // (the fake's immediate streams)
    }
    int device_sync() override {
        ++device_syncs;
        return 0;
    }
    int event_create(void** ev) override {
        *ev = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000) + events.size() * 0x10);
        events.push_back(*ev);
        return 0;
    }
    int event_record(void* ev, Stream s) override {
        records.push_back(Wait{s, ev});
        return 0;
    }
    int stream_wait(Stream s, void* ev) override {
        waits.push_back(Wait{s, ev});
        return 0;
    }
    void event_destroy(void* ev) override {
        (void) ev;
    }
    std::string error_string(int code) override { return "fake error " + std::to_string(code); }
    int last_error() override { return 0; }
    void clear_error() {}
};

Stream st0 = reinterpret_cast<Stream>(0x5000);
Stream st1 = reinterpret_cast<Stream>(0x5001);

/// The setup every two-card scenario shares: two cards, both directions used, a test buffer of each idle
/// until the first copy, the two streams.  tbuf / src / dst are the test's own host buffers (the fake's
/// memory).
struct Box {
    FakeCardDevice dev;
    std::vector<void*> tbuf = {nullptr, nullptr};
    std::vector<char> tbuf_mem;
    std::vector<int> devs = {0, 1};
    std::vector<char> used = {0, 1, 1, 0};
    std::vector<Stream> st = {st0, st1};
};

}  // namespace

int main() {
    const size_t piece = 4096;   // a half's bytes: small, so a copy is several pieces and the halves rotate

    // ---- peers yes: a tested peer copy both ways, the same bytes over the one call ----
    {
        Box box;
        box.tbuf_mem.assign(2 * (1 << 20), 0);
        box.tbuf[0] = box.tbuf_mem.data();
        box.tbuf[1] = box.tbuf_mem.data() + (1 << 20);
        box.dev.p2p[{0, 1}] = true;
        box.dev.p2p[{1, 0}] = true;
        std::string err;
        CardCopy cc;
        // (a large timing size: the host path's two memcpys against the driver's one must stay decisively
        //  slower on the fake, so the pick keeps the tested peer copy and the answer is not a coin flip)
        CHECK(cc.setup(box.dev, box.devs, box.used, box.tbuf, 1 << 20, box.st, false, false, 1 << 20, 1 << 16,
                       "TEST_HOST", err));
        CHECK(cc.of(0, 1) == CopyPath::Peer && cc.of(1, 0) == CopyPath::Peer);
        CHECK(cc.all_peer());
        CHECK(err.empty());
        CHECK(box.dev.enabled.size() == 2);   // peer access enabled both ways
        // (the setup's own copies - the test patterns and the pick's timing - are not this copy's)
        box.dev.copies.clear();
        std::vector<char> src(12345, 0xAB), dst(12345, 0);
        CHECK(cc.copy(0, src.data(), st0, 1, dst.data(), st1, src.size(), st1, err));
        CHECK(err.empty());
        size_t d2d = 0;
        for (const auto& c : box.dev.copies) {
            CHECK(c.kind == CopyKind::DeviceToDevice);
            CHECK(c.src == src.data() && c.src_dev == 0);
            CHECK(c.dst == dst.data() && c.dst_dev == 1);
            CHECK(c.bytes == src.size() && c.s == st1);   // the direct copy goes on the stream the caller names
            ++d2d;
        }
        CHECK(d2d == 1);
        CHECK(std::memcmp(dst.data(), src.data(), src.size()) == 0);   // the same bytes
    }

    // ---- peers no: the test copy the driver refuses, the pair goes through host memory, the same bytes ----
    {
        Box box;
        box.tbuf_mem.assign(2 * (1 << 20), 0);
        box.tbuf[0] = box.tbuf_mem.data();
        box.tbuf[1] = box.tbuf_mem.data() + (1 << 20);
        // (no pair marked: can_access_peer answers false, the test copy refuses)
        std::string err;
        CardCopy cc;
        CHECK(cc.setup(box.dev, box.devs, box.used, box.tbuf, 1 << 20, box.st, false, false, 1 << 20, piece,
                       "TEST_HOST", err));
        CHECK(cc.of(0, 1) == CopyPath::Host && cc.of(1, 0) == CopyPath::Host);
        CHECK(!cc.all_peer());
        CHECK(box.dev.enabled.empty());   // no peer access to enable
        CHECK(box.dev.pinned.size() == 4);   // two halves per destination
        box.dev.copies.clear();
        std::vector<char> src(12345, 0xCD), dst(12345, 0);
        CHECK(cc.copy(0, src.data(), st0, 1, dst.data(), st1, src.size(), st1, err));
        CHECK(err.empty());
        // (12345 over 4096-byte halves: 4 pieces, each device -> pinned -> device)
        size_t out = 0, in = 0;
        for (const auto& c : box.dev.copies) {
            if (c.kind == CopyKind::DeviceToHost) {
                CHECK(c.src_dev == 0 && c.dst_dev == -1);   // out of card 0 into a pinned slot
                CHECK(c.s == st0);
                ++out;
            } else {
                CHECK(c.kind == CopyKind::HostToDevice);
                CHECK(c.src_dev == -1 && c.dst_dev == 1);   // from a pinned slot into card 1
                CHECK(c.s == st1);
                ++in;
            }
        }
        CHECK(out == 4 && in == 4);
        CHECK(std::memcmp(dst.data(), src.data(), src.size()) == 0);   // the same bytes over the host path
    }

    // ---- the IOMMU on: no peer copy at all, the pair through host memory even with peer access ----
    {
        Box box;
        box.tbuf_mem.assign(2 * (1 << 20), 0);
        box.tbuf[0] = box.tbuf_mem.data();
        box.tbuf[1] = box.tbuf_mem.data() + (1 << 20);
        box.dev.p2p[{0, 1}] = true;
        box.dev.p2p[{1, 0}] = true;
        box.dev.iommu[0] = true;   // (card 0's DMA is translated: #1100)
        std::string err;
        CardCopy cc;
        CHECK(cc.setup(box.dev, box.devs, box.used, box.tbuf, 1 << 20, box.st, false, false, 1 << 20, piece,
                       "TEST_HOST", err));
        CHECK(cc.of(0, 1) == CopyPath::Host && cc.of(1, 0) == CopyPath::Host);
        CHECK(!cc.all_peer());
        CHECK(box.dev.enabled.empty());   // peer access never offered under a translating IOMMU
        CHECK(cc.say().find("IOMMU") != std::string::npos);
        box.dev.copies.clear();
        std::vector<char> src(1000, 0xEF), dst(1000, 0);
        CHECK(cc.copy(1, src.data(), st1, 0, dst.data(), st0, src.size(), st0, err));
        CHECK(std::memcmp(dst.data(), src.data(), src.size()) == 0);
    }

    // ---- one card: nothing to copy, setup answers, every pair Unused, a copy refuses ----
    {
        FakeCardDevice dev;
        std::vector<int> devs = {0};
        std::vector<char> used = {0};
        std::vector<void*> tbuf = {nullptr};
        std::vector<Stream> st = {st0};
        std::string err;
        CardCopy cc;
        CHECK(cc.setup(dev, devs, used, tbuf, 0, st, false, false, 0, 0, "TEST_HOST", err));
        CHECK(cc.of(0, 0) == CopyPath::Unused);
        CHECK(!cc.all_peer());
        CHECK(cc.say().empty());
        CHECK(dev.copies.empty() && dev.enabled.empty() && dev.pinned.empty() && dev.events.empty());
        std::vector<char> buf(16, 0);
        CHECK(!cc.copy(0, buf.data(), st0, 0, buf.data(), st0, 16, st0, err));   // a card copies to itself over nothing
        CHECK(dev.copies.empty());
    }

    // ---- both directions at once: the halves rotate per destination, the bytes land both ways ----
    {
        Box box;
        box.tbuf_mem.assign(2 * (1 << 20), 0);
        box.tbuf[0] = box.tbuf_mem.data();
        box.tbuf[1] = box.tbuf_mem.data() + (1 << 20);
        std::string err;
        CardCopy cc;
        CHECK(cc.setup(box.dev, box.devs, box.used, box.tbuf, 1 << 20, box.st, false, false, 1 << 20, piece,
                       "TEST_HOST", err));
        CHECK(cc.of(0, 1) == CopyPath::Host);
        box.dev.copies.clear();
        box.dev.waits.clear();
        box.dev.records.clear();
        const size_t n = 3 * piece;   // three pieces each way, no host wait between the two copies
        std::vector<char> src0(n, 0x11), src1(n, 0x22), dst0(n, 0), dst1(n, 0);
        CHECK(cc.copy(0, src0.data(), st0, 1, dst1.data(), st1, n, st1, err));
        CHECK(cc.copy(1, src1.data(), st1, 0, dst0.data(), st0, n, st0, err));
        CHECK(std::memcmp(dst1.data(), src0.data(), n) == 0);
        CHECK(std::memcmp(dst0.data(), src1.data(), n) == 0);
        // (the pinned slots: destination 1's two first (setup made 0->1's halves before 1->0's), then destination 0's)
        const void* d1_h0 = box.dev.pinned[0];
        const void* d1_h1 = box.dev.pinned[1];
        const void* d0_h0 = box.dev.pinned[2];
        const void* d0_h1 = box.dev.pinned[3];
        size_t i1 = 0, i0 = 0;
        for (const auto& c : box.dev.copies) {
            if (c.kind != CopyKind::DeviceToHost) continue;
            if (c.src_dev == 0) {   // 0 -> 1: destination 1's halves, rotating
                CHECK((c.dst == d1_h0 && i1 % 2 == 0) || (c.dst == d1_h1 && i1 % 2 == 1));
                ++i1;
            } else {                // 1 -> 0: destination 0's halves, rotating
                CHECK((c.dst == d0_h0 && i0 % 2 == 0) || (c.dst == d0_h1 && i0 % 2 == 1));
                ++i0;
            }
        }
        CHECK(i1 == 3 && i0 == 3);
        CHECK(!box.dev.waits.empty() && !box.dev.records.empty());   // the halves' events order the pieces
    }

    // ---- a failed peer copy falls back: the test copy arrives wrong, peer access drops, the host path carries ----
    {
        Box box;
        box.tbuf_mem.assign(2 * (1 << 20), 0);
        box.tbuf[0] = box.tbuf_mem.data();
        box.tbuf[1] = box.tbuf_mem.data() + (1 << 20);
        box.dev.p2p[{0, 1}] = true;
        box.dev.p2p[{1, 0}] = true;
        box.dev.d2d = FakeCardDevice::D2D::Corrupt;   // (#2666: the peer copy "succeeds" having moved nothing)
        std::string err;
        CardCopy cc;
        CHECK(cc.setup(box.dev, box.devs, box.used, box.tbuf, 1 << 20, box.st, false, false, 1 << 20, piece,
                       "TEST_HOST", err));
        CHECK(cc.of(0, 1) == CopyPath::Host && cc.of(1, 0) == CopyPath::Host);
        CHECK(!cc.all_peer());
        CHECK(cc.say().find("test copy arrived wrong") != std::string::npos);
        // (peer access enabled both ways at setup, then dropped when the test copy arrived wrong)
        size_t disables = 0;
        for (const auto& e : box.dev.enabled) disables += e.first < 0;
        CHECK(disables >= 2);
        box.dev.d2d = FakeCardDevice::D2D::Ok;
        box.dev.copies.clear();
        std::vector<char> src(9000, 0x77), dst(9000, 0);
        CHECK(cc.copy(0, src.data(), st0, 1, dst.data(), st1, src.size(), st1, err));
        CHECK(std::memcmp(dst.data(), src.data(), src.size()) == 0);   // the host path carries the same bytes
    }

    if (fails == 0) {
        std::printf("card_copy_test: %ld checks OK\n", checks);
        return 0;
    }
    std::fprintf(stderr, "card_copy_test: %ld checks, %d FAILURES\n", checks, fails);
    return 1;
}