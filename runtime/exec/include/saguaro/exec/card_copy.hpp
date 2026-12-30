// runtime/exec/include/saguaro/exec/card_copy.hpp - exec::CardCopy: the copies between the cards of one
// process (PLAN-card-copies-145: one card-to-card copy for every engine; the design src/mm3/mm3_link.cuh
// carried for maya-mm3's layer split and maya-ik2's two-GPU split, deleted with that file and re-pointed
// here - ref/REPORT-mm3-experts-145.md's deferred piece 1).  A pair copies peer to peer only where the
// driver offers peer access both ways, the IOMMU translates neither GPU's DMA (#1100: under a translating
// IOMMU the peer writes faulted, DMAR "PTE Write access is not set") and a test copy over the very call
// arrives intact (a PHB pair took peer copies and delivered 99.6% of the bytes wrong - QFN's peer_experts
// asks the same way, #2666); a pair without peer access takes the driver's copy, tested the same way (or
// ours when timed the shorter wait: pick_by_time); every other pair goes through pinned host memory - the
// same bytes, in pieces of two pinned halves (the source's stream copying a piece out once its half's last
// piece is in, the destination's copying it in once it is out).
//
// Every device call is behind the device layer (device_api.hpp), so the CPU test's fake device answers
// every one and pins the shapes below (card_copy_test.cpp): the current device, peer access enabling and
// its backing off, the IOMMU's answer, the test copy's pattern and read-back, the events and the stream
// waits, the two pinned halves.  The same bytes go over every path; the kinds, the messages and the
// pick-by-time arithmetic are mm3_link.cuh's, with its two settings (SAGUARO_LINK_PICK,
// SAGUARO_LINK_PICK_MARGIN) pinned to their defaults - the pick runs, the margin is 5 percent - and
// serve/server.py's DELETED_ENV_NAMES naming a config that still carries them.
//
// Header only; no toolkit here (the device layer carries it), so a CPU-only build compiles and tests it.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "saguaro/exec/device_api.hpp"

namespace saguaro::exec {

/// How a pair's bytes go from one card to the other (mm3_link.cuh's Kind, the shared part's spelling).
enum class CopyPath : uint8_t {
    Unused = 0,   // the pair carries no copy (setup did not mark it, or one card)
    Driver = 1,   // the driver's copy: cudaMemcpyPeerAsync, tested intact without peer access enabled
    Peer = 2,     // a peer copy: peer access enabled both ways, tested intact
    Host = 3,     // through pinned host memory, in two halves pipelined
};

/// The copies between the cards of one process: setup() decides each pair's path once at load (the peers
/// tested, the IOMMU's answer, the pick by time), copy() moves one buffer between two cards on the pair's
/// path.  The engines hold one for the process's lifetime (src/mm3's model, src/ik2's TwoGpu and its
/// EP / TP probes); copy() is the explicit shape the plan names - src device, buffer, stream -> dst
/// device, buffer, stream - plus the stream the direct copy goes on (the caller's ordering: mm3's two
/// sites issue it on the source's stream, the rest on the destination's; one fixed stream races at the
/// other's sites, so it stays the caller's, as mm3_link.cuh's copy() took it).
class CardCopy {
public:
    /// The members' devices; used[a * n + b]: a's bytes go to b; tbuf / tbytes: a buffer of each member
    /// idle until the first copy (the test copies go through them); st: each member's stream; max_bytes:
    /// the largest copy (a half is min(max_bytes, piece_bytes)); env_host: the setting the caller's force
    /// comes from, for the messages.  A pair copies peer to peer only where the driver offers peer access
    /// both ways, neither GPU's DMA is translated by the IOMMU and a test copy over the very call arrives
    /// intact; a pair without peer access takes the driver's copy, tested the same way (or the host path
    /// when pick_by_time times it the shorter wait); every other pair goes through pinned host memory.
    /// 0 bytes is the no-op that succeeds; a pair setup left Unused (or an unknown device) refuses.
    bool setup(DeviceApi& devices, const std::vector<int>& devs, const std::vector<char>& used,
               const std::vector<void*>& tbuf, size_t tbytes, const std::vector<Stream>& st, bool force_host,
               bool force_peer, size_t max_bytes, size_t piece_bytes, const char* env_host, std::string& err);

    /// a's bytes (src) to b (dst): a peer or driver copy on `s` (ordered after src's writer by the
    /// caller's events), or through host memory - out on `src_s` (a's stream, in order after src's
    /// writer), in on `dst_s` (b's stream; the work there after it sees the bytes).  The current device
    /// comes back as it was.
    bool copy(int src_dev, const void* src, Stream src_s, int dst_dev, void* dst, Stream dst_s, size_t bytes,
              Stream s, std::string& err);

    /// [a, b]'s path by the cards' device ids (mm3_link.cuh's of(), by device id not member index).
    CopyPath of(int dev_a, int dev_b) const {
        const int a = index_of(dev_a), b = index_of(dev_b);
        if (a < 0 || b < 0 || kind_.empty()) return CopyPath::Driver;
        return kind_[(size_t) a * n() + (size_t) b];
    }

    bool all_peer() const { return all_peer_; }   // every used pair a tested peer copy
    const std::string& say() const { return say_; }   // "CUDA0 -> CUDA1 peer copy (tested), ..."

private:
    struct Half {
        void* buf = nullptr;
        void* in = nullptr;    // (on the destination: this half's last piece copied in)
    };

    size_t n() const { return devs_.size(); }
    int index_of(int dev) const {
        for (size_t i = 0; i < devs_.size(); ++i)
            if (devs_[i] == dev) return (int) i;
        return -1;
    }

    // A pair without peer access: the driver's copy and ours both arrive (the tests in setup), and which
    // is the shorter WAIT is the machine's - a hand-off is a wait, not bandwidth.  Timed here on a chain
    // of copies the engine's own size, each after the one before (forward on the receiver's stream, back
    // on the sender's, as a layer's hand-offs follow each other): three pairs of chains, the middle of
    // each taken.  The pair goes through host memory when ours is the shorter by 5 percent in the middle
    // and in two of the three pairs.  (mm3_link.cuh's SAGUARO_LINK_PICK_MARGIN's default, pinned: the
    // setting is gone, the measurement stays.)  A pair used one way only, or without buffers, stays as
    // it is.
    bool pick_by_time(const std::vector<char>& used, const std::vector<void*>& tbuf, size_t piece_bytes,
                      const std::vector<Stream>& st, std::string& err);

    DeviceApi* api_ = nullptr;
    std::vector<int> devs_;           // each member's device
    std::vector<CopyPath> kind_;      // [a * n + b]: how a's bytes go to b
    std::vector<std::string> why_;    // [a * n + b]: why through host memory
    bool all_peer_ = false;           // every used pair a tested peer copy
    std::string say_;                 // "CUDA0 -> CUDA1 peer copy (tested), ..."
    std::vector<std::array<Half, 2>> half_;   // per destination
    std::vector<size_t> piece_;               // per destination: a half's bytes
    std::vector<int> hand_;                   // per destination: the half the next piece takes
    std::vector<void*> out_;                  // per source: its last piece copied out
};

// ---- the implementation ------------------------------------------------------------------------------------

inline bool CardCopy::setup(DeviceApi& devices, const std::vector<int>& devs, const std::vector<char>& used,
                            const std::vector<void*>& tbuf, size_t tbytes, const std::vector<Stream>& st,
                            bool force_host, bool force_peer, size_t max_bytes, size_t piece_bytes,
                            const char* env_host, std::string& err) {
    api_ = &devices;
    devs_ = devs;
    const size_t N = devs_.size();
    kind_.assign(N * N, CopyPath::Unused);
    why_.assign(N * N, std::string());
    half_.assign(N, {});
    piece_.assign(N, 0);
    hand_.assign(N, 0);
    out_.assign(N, nullptr);
    all_peer_ = false;
    say_.clear();
    if (N < 2) return true;
    const std::string hint = std::string(" (") + env_host + "=1 copies through host memory)";
    auto ck = [&](int e, const char* what) {
        if (e == 0) return true;
        err = std::string("copies between GPUs: ") + what + ": " + api_->error_string(e) + hint;
        return false;
    };
    std::vector<char> smmu(N, 0), peer(N * N, 0);
    for (size_t i = 0; i < N; ++i) smmu[i] = !force_host && !force_peer && api_->iommu_translates(devs_[i]);
    for (size_t a = 0; a < N; ++a)
        for (size_t b = 0; b < N; ++b) {
            if (a == b || !used[a * N + b]) continue;
            kind_[a * N + b] = CopyPath::Driver;
            if (force_host) why_[a * N + b] = std::string(env_host) + "=1";
            else if (smmu[a] || smmu[b]) why_[a * N + b] = "the IOMMU translates the GPUs' DMA";
        }
    // peer access both ways between two members with a copy that may be a peer one
    for (size_t a = 0; a < N; ++a)
        for (size_t b = a + 1; b < N; ++b) {
            const bool f = used[a * N + b] && why_[a * N + b].empty(), r = used[b * N + a] && why_[b * N + a].empty();
            if (!f && !r) continue;
            int ab = api_->can_access_peer(devs_[a], devs_[b]) ? 1 : 0, ba = api_->can_access_peer(devs_[b], devs_[a]) ? 1 : 0;
            api_->clear_error();
            if (!ab || !ba) continue;
            if (!ck(api_->set_device(devs_[a]), "set device")) return false;
            const int e1 = api_->enable_peer(devs_[b]);
            api_->clear_error();
            if (!ck(api_->set_device(devs_[b]), "set device")) return false;
            const int e2 = api_->enable_peer(devs_[a]);
            api_->clear_error();
            const bool ok1 = e1 == 0;   // (the layer answers 0 for AlreadyEnabled too: the pair is ready either way)
            const bool ok2 = e2 == 0;
            if (ok1 && ok2) peer[a * N + b] = peer[b * N + a] = 1;
            else {   // (half enabled: back off, the driver's copy then)
                if (ok1) (void) api_->set_device(devs_[a]), (void) api_->disable_peer(devs_[b]);
                if (ok2) (void) api_->set_device(devs_[b]), (void) api_->disable_peer(devs_[a]);
                api_->clear_error();
            }
        }
    // a test copy over each remaining pair's own call, between the members' own buffers
    const size_t nb = std::min<size_t>((size_t) 4 << 20, tbytes) & ~(size_t) 3;
    std::vector<uint32_t> pat(nb / 4), back(nb / 4);
    std::vector<char> zero(nb, 0);   // (the destination's memset, as an H2D copy: no memset verb to add)
    for (size_t a = 0; a < N; ++a)
        for (size_t b = 0; b < N; ++b) {
            if (a == b || !used[a * N + b] || !why_[a * N + b].empty()) continue;
            if (!tbuf[a] || !tbuf[b] || nb == 0) {
                why_[a * N + b] = "no buffers to test a copy";
                continue;
            }
            for (size_t i = 0; i < pat.size(); ++i)
                pat[i] = (uint32_t) (i * 2654435761u) ^ (0x9e3779b9u + (uint32_t) (a * 64 + b));
            if (!ck(api_->set_device(devs_[a]), "set device") ||
                !ck(api_->copy(tbuf[a], devs_[a], pat.data(), -1, nb, CopyKind::HostToDevice, st[a]), "the test pattern"))
                return false;
            api_->stream_sync(st[a]);   // (the pattern in before the destination is cleared and the copy run)
            if (!ck(api_->set_device(devs_[b]), "set device") ||
                !ck(api_->copy(tbuf[b], devs_[b], zero.data(), -1, nb, CopyKind::HostToDevice, st[b]), "memset"))
                return false;
            api_->stream_sync(st[b]);
            const int ce = api_->copy(tbuf[b], devs_[b], tbuf[a], devs_[a], nb, CopyKind::DeviceToDevice, st[b]);
            int se = 0;
            if (ce == 0) {
                const auto t0 = std::chrono::steady_clock::now();
                while ((se = api_->stream_query(st[b])) == kStreamNotReady &&
                       std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20))
                    std::this_thread::yield();
                if (se == kStreamNotReady) {
                    err = "a test copy from GPU " + std::to_string(devs_[a]) + " to GPU " + std::to_string(devs_[b]) +
                          " did not finish in 20 s (copies between GPUs hang on this PC: " + env_host +
                          "=1 copies through host memory)";
                    return false;
                }
            }
            api_->clear_error();
            size_t wrong = pat.size();
            if (ce == 0 && se == 0 &&
                api_->copy(back.data(), -1, tbuf[b], devs_[b], nb, CopyKind::DeviceToHost, st[b]) == 0) {
                api_->stream_sync(st[b]);
                wrong = 0;
                for (size_t i = 0; i < pat.size(); ++i) wrong += back[i] != pat[i];
            }
            api_->clear_error();
            if (wrong == 0) continue;
            char m[160];
            if (ce != 0 || se != 0) {
                const std::string w = api_->error_string(ce != 0 ? ce : se);
                std::snprintf(m, sizeof m, "a test copy failed: %s", w.c_str());
            } else {
                std::snprintf(m, sizeof m, "a test copy arrived wrong: %zu of %zu words", wrong, pat.size());
            }
            why_[a * N + b] = m;
            if (peer[a * N + b]) {   // (peer access off between the two: neither way a peer copy then)
                (void) api_->set_device(devs_[a]), (void) api_->disable_peer(devs_[b]);
                (void) api_->set_device(devs_[b]), (void) api_->disable_peer(devs_[a]);
                api_->clear_error();
                peer[a * N + b] = peer[b * N + a] = 0;
                if (used[b * N + a] && why_[b * N + a].empty()) why_[b * N + a] = "peer access dropped (the other way's test copy)";
            }
        }
    for (size_t i = 0; i < N; ++i) {   // (the GPUs still sound after the tests: a fault there is sticky)
        if (!ck(api_->set_device(devs_[i]), "set device")) return false;
        const int e = api_->device_sync();
        if (e != 0) {
            err = "GPU " + std::to_string(devs_[i]) + " after the test copies between GPUs: " + api_->error_string(e) + hint;
            return false;
        }
    }
    // (a pair the driver would copy, both ways: the shorter wait is measured - pick_by_time)
    if (!pick_by_time(used, tbuf, std::min(piece_bytes, tbytes), st, err)) {
        std::fprintf(stderr, "INFO %s; keeping the driver's copy\n", err.c_str());
        err.clear();
    }
    all_peer_ = true;
    for (size_t a = 0; a < N; ++a)
        for (size_t b = 0; b < N; ++b) {
            if (kind_[a * N + b] == CopyPath::Unused) continue;
            const bool host = !why_[a * N + b].empty();
            kind_[a * N + b] = host ? CopyPath::Host : peer[a * N + b] ? CopyPath::Peer : CopyPath::Driver;
            all_peer_ = all_peer_ && kind_[a * N + b] == CopyPath::Peer;
            say_ += (say_.empty() ? "" : ", ") + std::string("GPU ") + std::to_string(devs_[a]) + " -> GPU " +
                    std::to_string(devs_[b]) + (host ? " through host memory (" + why_[a * N + b] + ")"
                                                     : peer[a * N + b] ? " peer copy (tested)" : " driver copy (tested)");
            if (!host) continue;
            if (!out_[a]) {
                if (!ck(api_->set_device(devs_[a]), "set device") || !ck(api_->event_create(&out_[a]), "an event"))
                    return false;
            }
            if (!half_[b][0].buf) {
                piece_[b] = std::max<size_t>(256, std::min(max_bytes, piece_bytes));
                if (!ck(api_->set_device(devs_[b]), "set device")) return false;
                for (auto& h : half_[b]) {
                    if (api_->host_pin(&h.buf, piece_[b]) != 0) {
                        api_->clear_error();
                        err = "copies between GPUs through host memory: " + std::to_string(piece_[b] >> 10) +
                              " KiB pinned did not come";
                        return false;
                    }
                    if (!ck(api_->event_create(&h.in), "an event")) return false;
                }
            }
        }
    return true;
}

inline bool CardCopy::pick_by_time(const std::vector<char>& used, const std::vector<void*>& tbuf,
                                   size_t piece_bytes, const std::vector<Stream>& st, std::string& err) {
    const size_t N = devs_.size();
    const size_t nb = std::max<size_t>(256, std::min<size_t>((size_t) 4 << 20, piece_bytes));
    auto fail = [&](const char* what) {
        const int e = api_->last_error();
        api_->clear_error();
        err = std::string("copies between GPUs, timed: ") + what + ": " + api_->error_string(e);
        return false;
    };
    int cur = -1;
    (void) api_->get_device(&cur);
    void* half[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    void* in[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    void* out[2] = {nullptr, nullptr};
    void* done[2] = {nullptr, nullptr};
    auto cleanup = [&]() {
        for (int d = 0; d < 2; ++d) {
            for (int k = 0; k < 2; ++k) {
                if (half[d][k]) api_->host_unpin(half[d][k]);
                if (in[d][k]) api_->event_destroy(in[d][k]);
            }
            if (out[d]) api_->event_destroy(out[d]);
            if (done[d]) api_->event_destroy(done[d]);
        }
        if (cur >= 0) (void) api_->set_device(cur);
        api_->clear_error();
        return true;
    };
    // one chain: `iters` round trips of nb bytes between tbuf[a] and tbuf[b], the driver's copy or ours
    // (copy()'s host path, one piece: the same calls in the same order); a round trip's time in `us`
    auto round_trip = [&](size_t a, size_t b, bool host, int iters, double& us) -> bool {
        // (an event belongs to the device current when it is made, and is recorded on that device's stream only)
        if (!done[0] &&
            (api_->set_device(devs_[b]) != 0 || api_->event_create(&done[0]) != 0 ||
             api_->set_device(devs_[a]) != 0 || api_->event_create(&done[1]) != 0))
            return fail("an event for the timing");
        if (host && !half[0][0])
            for (int d = 0; d < 2; ++d) {
                if (api_->set_device(devs_[d ? a : b]) != 0)
                    return fail("an event for the timing");
                for (int k = 0; k < 2; ++k)
                    if (api_->host_pin(&half[d][k], nb) != 0 || api_->event_create(&in[d][k]) != 0)
                        return fail("a pinned half for the timing");
            }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            const int k = i & 1;
            for (int d = 0; d < 2; ++d) {   // (0: a's bytes to b, then 1: b's back)
                const size_t s = d ? b : a, r = d ? a : b;
                const Stream ss = st[s], sr = st[r];
                if (!host) {
                    if (api_->set_device(devs_[r]) != 0 ||
                        api_->copy(tbuf[r], devs_[r], tbuf[s], devs_[s], nb, CopyKind::DeviceToDevice, sr) != 0)
                        return fail("the driver's copy");
                } else {
                    if (api_->set_device(devs_[s]) != 0) return fail("a copy out");
                    if (!out[d] && api_->event_create(&out[d]) != 0)
                        return fail("an event for the timing");
                    if (api_->stream_wait(ss, in[d][k]) != 0 ||
                        api_->copy(half[d][k], -1, tbuf[s], devs_[s], nb, CopyKind::DeviceToHost, ss) != 0 ||
                        api_->event_record(out[d], ss) != 0)
                        return fail("a copy out");
#if defined(_WIN32)
                    (void) api_->stream_query(ss);   // (Windows + AMD start queued work only at a host wait: start it now)
#endif
                    if (api_->set_device(devs_[r]) != 0 || api_->stream_wait(sr, out[d]) != 0 ||
                        api_->copy(tbuf[r], devs_[r], half[d][k], -1, nb, CopyKind::HostToDevice, sr) != 0 ||
                        api_->event_record(in[d][k], sr) != 0)
                        return fail("a copy in");
                }
                // (the receiver's stream done with the bytes before the way back, as the engine's kernels are)
                if (api_->event_record(done[d], sr) != 0 || api_->set_device(devs_[s]) != 0 ||
                    api_->stream_wait(ss, done[d]) != 0)
                    return fail("an event for the timing");
            }
        }
        api_->stream_sync(st[a]);   // (the device layer's stream_sync answers nothing; a sync's fault is
        api_->stream_sync(st[b]);   //  sticky and the copies' setup checks the devices after the tests)
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        return true;
    };
    for (size_t a = 0; a < N; ++a)
        for (size_t b = a + 1; b < N; ++b) {
            if (!used[a * N + b] || !used[b * N + a] || !why_[a * N + b].empty() || !why_[b * N + a].empty()) continue;
            if (!tbuf[a] || !tbuf[b] || !st[a] || !st[b]) continue;
            double warm = 50.0;
            if (!round_trip(a, b, false, 8, warm) || !round_trip(a, b, true, 8, warm)) return cleanup(), false;
            const int iters = (int) std::max(32.0, std::min(2048.0, 3000.0 / std::max(warm, 0.5)));
            double td[3], th[3];
            for (int r = 0; r < 3; ++r)
                if (!round_trip(a, b, false, iters, td[r]) || !round_trip(a, b, true, iters, th[r]))
                    return cleanup(), false;
            int shorter = 0;
            for (int r = 0; r < 3; ++r) shorter += th[r] < td[r];
            std::sort(td, td + 3), std::sort(th, th + 3);
            const double margin = 0.05;   // (SAGUARO_LINK_PICK_MARGIN's default, pinned: the setting is gone)
            if (!(th[1] < td[1] * (1.0 - margin) && shorter >= 2)) continue;
            char m[160];
            std::snprintf(m, sizeof m, "measured: %.0f us a round trip against %.0f us by the driver", th[1], td[1]);
            why_[a * N + b] = why_[b * N + a] = m;
        }
    return cleanup();
}

inline bool CardCopy::copy(int src_dev, const void* src, Stream src_s, int dst_dev, void* dst, Stream dst_s,
                           size_t bytes, Stream s, std::string& err) {
    if (bytes == 0) return true;
    const int a = index_of(src_dev), b = index_of(dst_dev);
    if (a < 0 || b < 0 || kind_.empty()) {
        err = "a copy between GPUs: GPU " + std::to_string(src_dev) + " -> GPU " + std::to_string(dst_dev) +
              " is not a pair the copies were set up for";
        return false;
    }
    const CopyPath p = kind_[(size_t) a * n() + (size_t) b];
    if (p == CopyPath::Unused) {
        err = "a copy between GPUs: GPU " + std::to_string(src_dev) + " -> GPU " + std::to_string(dst_dev) +
              " carries no copy";
        return false;
    }
    auto ck = [&](int e) {
        if (e == 0) return true;
        err = std::string("a copy between GPUs: ") + api_->error_string(e);
        return false;
    };
    if (p != CopyPath::Host) return ck(api_->copy(dst, dst_dev, src, src_dev, bytes, CopyKind::DeviceToDevice, s));
    int cur = -1;
    (void) api_->get_device(&cur);
    const char* s8 = (const char*) src;
    char* d8 = (char*) dst;
    const size_t pb = piece_[(size_t) b];
    for (size_t off = 0; off < bytes; off += pb) {
        const size_t nb = std::min(pb, bytes - off);
        Half& h = half_[(size_t) b][(size_t) hand_[(size_t) b]];
        hand_[(size_t) b] ^= 1;
        if (!ck(api_->set_device(src_dev)) || !ck(api_->stream_wait(src_s, h.in)) ||
            !ck(api_->copy(h.buf, -1, s8 + off, src_dev, nb, CopyKind::DeviceToHost, src_s)) ||
            !ck(api_->event_record(out_[(size_t) a], src_s)))
            return false;
#if defined(_WIN32)
        (void) api_->stream_query(src_s);   // (Windows + AMD start queued work only at a host wait: start it now)
#endif
        if (!ck(api_->set_device(dst_dev)) || !ck(api_->stream_wait(dst_s, out_[(size_t) a])) ||
            !ck(api_->copy(d8 + off, dst_dev, h.buf, -1, nb, CopyKind::HostToDevice, dst_s)) ||
            !ck(api_->event_record(h.in, dst_s)))
            return false;
    }
    if (cur >= 0) (void) api_->set_device(cur);
    return true;
}

}  // namespace saguaro::exec