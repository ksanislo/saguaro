// models/glimmer/kernels/glm_tp_comm.hpp - the family's TP group Comm (GL0.6, Q7): the all-reduce a
// layer's two sum points run (after o_proj, after ffn_down), behind the runtime's exec::Comm
// (runtime/exec/comm.hpp - "a family-local Comm behind exec::Comm"; P9 replaces the implementation,
// not the family).  The link shapes are the plan's two, per pair (the runtime's pick_comm picks them
// from the same facts): PeerComm's - a partial is one peer copy into the receiver's per-source slot
// within a socket pair (ik2's --tp push); HostBounce's - chunked through pinned host slots across
// sockets or without P2P (the runtime's HostBounceComm staging, mangonel's 2+2).  A 4-member group
// over two sockets carries both shapes at once (mangonel's TP4).
//
// The protocol is ik2's and DS4's fused, both from our tree (D-043: nothing lifted):
//   * every member pushes its partial into EVERY other member's receive slot for it - recv[slot]
//     [from], slot = seq % slots (two slots by parity, ik2's rule: a copy into a peer's slot k % 2
//     follows that peer's add of sum k - 2, so no slot is rewritten before it has landed);
//   * delivery is a seq flag per (member, slot) in host-visible memory (DS4's ArGroup shape): a
//     member stamps its own row after its pushes have landed (its stream synced), and every reader
//     polls the others' rows >= seq;
//   * the sum runs in MEMBER ORDER (glm_tp_sum_f32 / glm_tp_sum_f16, glm_tp_sum.inc's one body) - the
//     order fixed, so every member lands the same bits and the replicated parts stay identical (ik2's
//     invariant); F32 partials sum in F32 (ik2's tp_sum4_kernel), F16 partials with DS4's host-mapped
//     all-reduce's arithmetic bit for bit (ar_host_sum).
//
// The collective is two phases, as both sources run it (ik2's tp_push then tp_reduce; DS4's
// allreduce_host's copy-out-then-wait-then-read-back): push_reduce moves the partial and stamps the
// flag, complete_reduce waits for the peers and sums.  all_reduce (the exec::Comm verb) is the two
// back to back for the one-call case; the phases are public so a driver - and the single-threaded CPU
// test's fake, where every member is one thread - can push for the whole group before any completes,
// which is the concurrency the real per-card streams give for free.  One reduce is outstanding per
// member at a time (the pipelining of several is the engine's / P9's, around these two verbs).
//
// A stalled member never hangs a step (D-054): the wait is a bounded poll budget (stall_polls); on
// exhaustion the Comm logs one line per stalled member and refuses (false - the caller's refusal,
// PLAT-5), and the step ends with these numbers.  The flags buffer is the caller's (zeroed at init,
// DS4's "all flags to first_seq - 1"); on a real box across sockets it is host-mapped per DS4's
// HostReducer and the device-side ordering (fences, events) is the engine's / P9's wiring - this
// library owns the protocol, the slots, the sums and the refusal, not the driver's fences.
//
// The verbs the group carries: all_reduce only.  all_gather / send / recv answer false (not this
// Comm's - the point-to-point stage hand-off stays the runtime's per-pair make_comm, and the head's
// vocab all-gather (GL0.5) rides the same slots when that job lands).
#pragma once

#include "glimmer/kernels/glm_tp.hpp"

#include "saguaro/exec/comm.hpp"
#include "saguaro/exec/comm_impl.hpp"

#include <cstdio>
#include <vector>

namespace glimmer::kernels {

/// What the Comm builds from (the runtime's CommConfig's shape: the device layer, the group's device
/// ids and per-peer link kinds, the slots, the flags and the shapes).
struct GlmTpCommConfig {
    int rank = -1;
    int size = 1;
    std::vector<int> devs;                        ///< [size] the group's device ids; devs[rank] is this member's
    std::vector<saguaro::exec::CommKind> links;   ///< [size] the per-peer link kind (links[rank] ignored); a Peer
                                                  ///  kind the device layer says has no P2P downgrades to the bounce
                                                  ///  (make_comm's fallback, per pair)
    saguaro::exec::DeviceApi* devices = nullptr;  ///< the copies + the pins (device_api(); a CPU test's fake)
    void* recv = nullptr;                         ///< this member's slots: recv[slot * size + from], each max_bytes
    void** peers_recv = nullptr;                  ///< [size] every member's slot array, same layout - unified
                                                  ///  addressing (peer access enabled, the probe's job)
    uint64_t* flags = nullptr;                    ///< host-visible [size][slots]: flags[from * slots + slot] is the
                                                  ///  seq that member's push of that slot delivered (zeroed at init)
    int64_t max_bytes = 0;                        ///< one receive slot's capacity
    int slots = 2;                                ///< the parity depth (ik2's two-slot rule; a group of
                                                  ///  more than one member refuses fewer than two)
    size_t bounce_chunk_bytes = 8ull << 20;       ///< the bounce ring's slot size (CommConfig's figure)
    size_t bounce_ring_slots = 2;                 ///< the ring's depth (ping-pong)
    int64_t stall_polls = 1024;                   ///< the bounded wait budget before a stalled member is refused
};

/// One member of a TP group's Comm (Q7's family-local PeerComm / HostBounce, behind exec::Comm).
/// size == 1 is the one-card case (NullComm's own); the verbs otherwise answer false while invalid.
class GlmTpComm final : public saguaro::exec::Comm {
public:
    explicit GlmTpComm(const GlmTpCommConfig& cfg) {
        using saguaro::exec::CommKind;
        if (cfg.rank < 0 || cfg.size < 1 || cfg.size > (int) kGlmTpMax) return;
        if ((int) cfg.devs.size() != cfg.size || (int) cfg.links.size() != cfg.size) return;
        if (cfg.max_bytes <= 0 || cfg.stall_polls < 1) return;
        if (cfg.size > 1 && cfg.slots < 2) return;   // the parity rule needs two slots (the header's note)
        slots_ = cfg.slots < 1 ? 1 : cfg.slots;
        rank_ = cfg.rank;
        size_ = cfg.size;
        max_bytes_ = (size_t) cfg.max_bytes;
        stall_polls_ = cfg.stall_polls;
        chunk_ = cfg.bounce_chunk_bytes;
        ring_slots_ = cfg.bounce_ring_slots < 1 ? 1 : cfg.bounce_ring_slots;
        devs_ = cfg.devs;
        links_ = cfg.links;
        devices_ = cfg.devices;
        recv_ = cfg.recv;
        peers_recv_ = cfg.peers_recv;
        flags_ = cfg.flags;
        if (size_ == 1) {
            valid_ = true;
            return;
        }
        if (devices_ == nullptr || recv_ == nullptr || peers_recv_ == nullptr || flags_ == nullptr) return;
        for (int j = 0; j < size_; ++j)
            if (peers_recv_[j] == nullptr) return;
        // the per-pair fallback: a Peer kind without P2P is the bounce (make_comm's one sentence)
        bool bounce = false;
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (links_[j] != CommKind::Peer && links_[j] != CommKind::HostBounce) return;
            if (links_[j] == CommKind::Peer && !devices_->can_access_peer(devs_[rank_], devs_[j]))
                links_[j] = CommKind::HostBounce;
            if (links_[j] == CommKind::HostBounce) bounce = true;
        }
        if (bounce) {
            ring_.assign(ring_slots_, nullptr);
            for (void*& sl : ring_) {
                sl = nullptr;
                valid_ = devices_->host_pin(&sl, chunk_) == 0;
                if (!valid_) break;
            }
            if (!valid_) {
                for (void* sl : ring_)
                    if (sl != nullptr) devices_->host_unpin(sl);
                ring_.clear();
                return;
            }
        }
        valid_ = true;
    }
    ~GlmTpComm() override {
        for (void* sl : ring_)
            if (sl != nullptr) devices_->host_unpin(sl);
    }
    GlmTpComm(const GlmTpComm&) = delete;
    GlmTpComm& operator=(const GlmTpComm&) = delete;

    saguaro::exec::CommKind kind() const override {
        using saguaro::exec::CommKind;
        if (size_ == 1) return CommKind::None;
        for (int j = 0; j < size_; ++j)
            if (j != rank_ && links_[j] == CommKind::HostBounce) return CommKind::HostBounce;
        return CommKind::Peer;
    }
    bool valid() const { return valid_; }
    int rank() const { return rank_; }
    int size() const { return size_; }
    uint64_t seq() const { return seq_; }

    /// This member's partial -> the group's sum, in place, in member order (the verbs' contract: true
    /// when THIS link carried the op).  false on a refusal: an invalid Comm, a dtype or a size the
    /// slots do not carry, a link that refused, or a stalled member (logged, D-054 - never a hang).
    bool all_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf, size_t bytes,
                    saguaro::exec::DType dt) override {
        if (!push_reduce(s, buf, bytes, dt)) return false;
        return complete_reduce(s, buf);
    }

    /// Phase 1: this member's partial out to every peer's receive slot for it, then the flag stamped
    /// (the stream synced first, so the stamp says the pushes have landed).  `buf` holds the partial;
    /// the pending reduce's seq / slot / dtype / width are kept for complete_reduce.
    bool push_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf, size_t bytes,
                     saguaro::exec::DType dt) {
        if (!valid_) return false;
        if (size_ == 1) return true;   // a group of one has nothing to move (NullComm's case)
        if (pending_) return false;    // one outstanding reduce per member (the header's note)
        if (buf == nullptr) return false;
        // the sums carry F32 and F16 (the plan's two wire dtypes); anything else is refused before a
        // byte moves - a late refusal here would leave the group's flags and slots mid-sum
        if (dt != saguaro::exec::DType::Float32 && dt != saguaro::exec::DType::Float16) return false;
        const size_t per = saguaro::exec::dtype_bytes(dt);
        if (per == 0 || bytes % per != 0 || bytes > (size_t) max_bytes_) return false;
        if (bytes == 0) {
            pending_ = true;
            pending_bytes_ = 0;
            return true;
        }
        const uint64_t seq = ++seq_;
        const int slot = (int) (seq % (uint64_t) slots_);
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (!push(s, j, buf, bytes, slot)) return false;
        }
        // our pushes have landed (the stream's order); the stamp is a store into host-visible memory
        devices_->stream_sync(s);
        flags_[(size_t) rank_ * (size_t) slots_ + (size_t) slot] = seq;
        pending_slot_ = slot;
        pending_dt_ = dt;
        pending_bytes_ = bytes;
        pending_ = true;
        return true;
    }

    /// Phase 2: wait for every peer's flag for the pending reduce (bounded - a stalled member is
    /// refused and logged, D-054, never hung on), then sum the members' partials in member order into
    /// `buf` (the in-place form ik2's tp_reduce runs - p[rank] is x itself).
    bool complete_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf) {
        if (!valid_) return false;
        if (size_ == 1) return true;
        if (!pending_) return false;
        if (pending_bytes_ == 0) {
            pending_ = false;
            return true;
        }
        if (buf == nullptr) return false;
        const int slot = pending_slot_;
        const uint64_t seq = seq_;   // the pending reduce is the last pushed (one outstanding per member)
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (!wait_peer(j, slot, seq)) {
                std::fprintf(stderr,
                             "glimmer tp: member %d stalled: the all-reduce's seq %llu slot %d has not been "
                             "delivered within %lld polls - refused; this step ends with these numbers (D-054)\n",
                             j, (unsigned long long) seq, slot, (long long) stall_polls_);
                pending_ = false;
                return false;
            }
        }
        const size_t per = saguaro::exec::dtype_bytes(pending_dt_);
        const int64_t n = (int64_t) (pending_bytes_ / per);
        if (pending_dt_ == saguaro::exec::DType::Float32) {
            GlmTpPartsF32 parts{};
            for (int j = 0; j < size_; ++j)
                parts.p[j] = j == rank_ ? static_cast<const float*>(buf)
                                        : reinterpret_cast<const float*>(slot_at(slot, j));
            glm_tp_sum_f32(parts, size_, static_cast<float*>(buf), n, s);
        } else {
            GlmTpPartsF16 parts{};
            for (int j = 0; j < size_; ++j)
                parts.p[j] = j == rank_ ? static_cast<const uint16_t*>(buf)
                                        : reinterpret_cast<const uint16_t*>(slot_at(slot, j));
            glm_tp_sum_f16(parts, size_, static_cast<uint16_t*>(buf), n, s);
        }
        pending_ = false;
        return true;
    }

private:
    char* slot_at(int slot, int from) {
        return static_cast<char*>(recv_) + ((size_t) slot * (size_t) size_ + (size_t) from) * max_bytes_;
    }

    /// One member's partial out to peer j's slot for it: the peer copy (ik2's tp_push) or the chunked
    /// bounce through the pinned ring (HostBounceComm's move shape, the dst an explicit slot).
    bool push(saguaro::exec::Stream s, int j, saguaro::exec::Buffer buf, size_t bytes, int slot) {
        using namespace saguaro::exec;
        char* const dst = static_cast<char*>(peers_recv_[j]) +
                          ((size_t) slot * (size_t) size_ + (size_t) rank_) * max_bytes_;
        const int ld = devs_[rank_], rd = devs_[j];
        if (links_[j] == CommKind::Peer) {
            return devices_->copy(dst, rd, buf, ld, bytes, CopyKind::DeviceToDevice, s) == 0;
        }
        const BouncePlan bp = bounce_plan(bytes, chunk_);
        if (bp.chunks == 0) return false;
        for (size_t c = 0; c < bp.chunks; ++c) {
            const size_t off = c * chunk_;
            const size_t len = c + 1 == bp.chunks ? bp.tail_bytes : chunk_;
            void* const sl = ring_[c % ring_.size()];
            if (devices_->copy(sl, -1, static_cast<const char*>(buf) + off, ld, len, CopyKind::DeviceToHost, s) != 0)
                return false;
            if (devices_->copy(dst + off, rd, sl, -1, len, CopyKind::HostToDevice, s) != 0) return false;
        }
        return true;
    }

    /// The bounded wait: the peer's flag row has reached our seq, or the budget is spent (the caller's
    /// refusal - D-054's logged end, never a hang).  No sleep here: the budget is polls, and the real
    /// box's device-side wait (fences, events) is the engine's / P9's wiring around this protocol.
    bool wait_peer(int j, int slot, uint64_t seq) {
        const uint64_t* const f = flags_ + (size_t) j * (size_t) slots_ + (size_t) slot;
        for (int64_t t = 0; t < stall_polls_; ++t)
            if (*f >= seq) return true;
        return false;
    }

    int rank_ = 0;
    int size_ = 1;
    int slots_ = 2;
    int64_t max_bytes_ = 0;
    int64_t stall_polls_ = 0;
    size_t chunk_ = 0;
    size_t ring_slots_ = 0;
    uint64_t seq_ = 0;
    bool valid_ = false;
    bool pending_ = false;
    int pending_slot_ = 0;
    saguaro::exec::DType pending_dt_ = saguaro::exec::DType::Float32;
    size_t pending_bytes_ = 0;
    std::vector<int> devs_;
    std::vector<saguaro::exec::CommKind> links_;
    saguaro::exec::DeviceApi* devices_ = nullptr;
    void* recv_ = nullptr;
    void** peers_recv_ = nullptr;
    uint64_t* flags_ = nullptr;
    std::vector<void*> ring_;
};

}  // namespace glimmer::kernels