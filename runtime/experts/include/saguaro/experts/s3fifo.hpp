// runtime/experts/include/saguaro/experts/s3fifo.hpp - experts::S3Fifo: the expert cache's eviction
// DECISIONS as pure host policy (PLAN-ik2-policy-145 step 1; map D1's shared half).  Ported from the
// Inkling engine's expert cache (src/ik2/ik2_main.cu's ExpertCache, the S3-FIFO rows of 1.4.x) so the
// rule lives in one place for every family: which slot a miss takes, the probation / main queues,
// the ghost window, the saturating frequency demotion, and the lend / give-back books - all over
// plain slot numbers and an opaque item id.  No device call, no engine, no GPU: the caller owns the
// slot's bytes and answers "is this slot's copy still in flight" through the Hooks it gives; when
// every candidate was in flight the policy asks the hook to settle (the caller's device sync) once
// and tries again, and a second failure is the caller's decision (the engine's is to die).
//
// The rule, as the engine ran it (the port keeps every order and every bound):
//   - a hit remembers the tick and bumps a saturating access counter (kMaxFreq);
//   - a miss takes a free slot, else a victim: the probation queue first when it is over its cap
//     (a fifth of the slots) or the main queue is empty, else the main queue first; a slot used
//     this tick is pinned and requeued, a slot with a copy still in flight is pinned and requeued,
//     a slot with access history is demoted (the counter steps down, to the back of a queue) instead
//     of evicted, and only a cold slot with no history goes;
//   - the scan rule (a long prefill's pass, once the cache is full): the most recently taken
//     probation slot that is free to go, so a streaming pass takes turns in a few slots and the
//     rest of the cache stays for the next pass;
//   - a victim's item enters the ghost window (its slot's queue counter at the eviction); an item
//     whose ghost is within the window of slots comes back with one point of history and lands in
//     the main queue - a ghost gets a second chance;
//   - lend / give_back: the last k slots can stand lent out as scratch (a long prefill's staging) -
//     out of the queues and the books, their items dropped - and come back as cache slots.
//
// What is deliberately NOT here: the slot's bytes (the caller's), the item's address (the caller's
// table), the copy machinery (the caller's streams), and the pool sizing - how many slots a size
// class gets out of a budget is the engine's planning (its layers, its profile's picks a byte), not
// the eviction rule; this class takes the slot count as given.
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace saguaro::experts {

class S3Fifo {
public:
    static constexpr uint8_t kMaxFreq = 7;   // the access counter saturates here

    // What the caller gives (function pointers, not callbacks that allocate: the eviction path runs
    // per miss).  in_flight: is the copy queued onto `slot` still in flight?  Must not wait - a
    // cheap check the caller's own landed-mark allows.  settle: let the in-flight copies land (the
    // caller's device sync); called at most once per acquire, only when every candidate was in
    // flight.  Either may be null (no copy is ever in flight / nothing to settle).  `user` is
    // handed back to both.
    struct Hooks {
        bool (*in_flight)(void* user, int slot) = nullptr;
        void (*settle)(void* user) = nullptr;
        void* user = nullptr;
    };

    // The books for `n_slots` slots: every slot free, the probation cap a fifth of them (at least
    // one), the ghost window empty.  Call once per pool; n_slots is the pool's size from here on.
    void init(int n_slots);

    int n_slots() const { return n_slots_; }
    int n_active() const { return n_active_; }   // slots in use as cache; [n_active, n_slots) are lent out
    int prob_cap() const { return prob_cap_; }

    // A hit: the slot was used at `t`; its access counter steps up (saturating at kMaxFreq).
    void note_hit(int slot, uint64_t t);

    // A slot for `item` at tick `t`, and the item it evicts (the victim; -1: a free slot was there).
    // `prefill`: a pass that streams whole layers - no ghost is recorded for the victim and none
    // given to `item` (the engine's prefill rule).  `scan`: the streaming pass's victim rule (the
    // most recent free probation slot).  False: no slot could be freed - every candidate was in
    // flight even after settle, or there is nothing to evict; the caller decides what that means.
    // On true, the books carry `item` in the slot (history, queue, tick) and the victim is out of
    // them - the caller un-places the victim itself (its own index of items).
    bool acquire(int item, uint64_t t, bool prefill, bool scan, const Hooks& hooks,
                 int& slot, int& victim);

    // The slot's lazy-copy mark: the caller stamps a queued copy's sequence here, and its in_flight
    // hook reads it back against the caller's landed mark.
    uint64_t& sseq_ref(int slot) { return sseq_[(size_t) slot]; }

    // The books, for the paths that move slots whole (a card's own mirror syncs owner and freq
    // across; a give-way truncates; a compaction moves a slot's marks down): the caller reads and
    // writes them through these, never around them.
    std::vector<int>& owner() { return owner_; }   // slot -> item, -1 free
    const std::vector<int>& owner() const { return owner_; }
    std::vector<uint8_t>& freq() { return freq_; }   // slot -> access counter
    const std::vector<uint8_t>& freq() const { return freq_; }
    const std::vector<uint64_t>& used() const { return used_; }   // slot -> last tick
    const std::vector<uint64_t>& sseq() const { return sseq_; }   // slot -> lazy copy sequence
    int owner_at(int slot) const { return owner_[(size_t) slot]; }
    void set_owner(int slot, int item) { owner_[(size_t) slot] = item; }

    // One slot out of the queues and the owner book; the item it held comes back (-1: none).  The
    // marks (used / sseq / freq) stay until clear_marks says so.
    int detach(int slot);
    void clear_marks(int slot);   // used = sseq = freq = 0: the slot's history is gone
    // A slot's marks move down to another slot (a compaction's survivor move); the source's marks
    // clear.  The queue links stay - the caller resets the queues around the move (the engine's
    // compaction resets every queue after it).
    void move_marks(int src, int dst);

    // The last k slots out of the queues and the books (a give-way's scratch): their items come back
    // (the caller un-places them), n_active steps down by k, the free list rebuilds.  k <= 0 or
    // k > n_active: nothing, empty.
    std::vector<int> detach_last(int k);
    void give_back();   // n_active back to n_slots, the free list rebuilt

    // The pool's size moves (the engine's give / take paths).  resize_to: the books to `n` slots
    // (new ones free), n_active to `n`, the free list rebuilt - the queues and their links stay
    // (the caller took the given slots out with detach first).  reset_and_resize: every queue link
    // and head reset too - the tier that cannot refill again stands on its free list alone.
    void resize_to(int n);
    void reset_and_resize(int n);

    // The caller replaced the owner and freq books from the card's own (a device-side cache ran
    // while the host's books were aside): the queues rebuild from them, the next victims starting
    // at `hand`, every tick and lazy mark reset, the access counter clamped to kMaxFreq, the free
    // list rebuilt.
    void requeue(int hand);

    // The free list from the free slots under n_active (a slot is free when it holds no item and
    // sits in no queue).
    void rebuild_free();

private:
    static constexpr uint8_t kProb = 1, kMain = 2;   // the queue a slot sits in (0: none)

    void push_back(uint8_t q, int s);
    int pop_front(uint8_t q);
    void unlink(int s);
    bool in_flight(const Hooks& hooks, int slot) const;
    int evict_from_prob(uint64_t t, bool& saw_busy, const Hooks& hooks);
    int evict_from_main(uint64_t t, bool& saw_busy, const Hooks& hooks);
    int evict_scan(uint64_t t, const Hooks& hooks);

    int n_slots_ = 0, n_active_ = 0, prob_cap_ = 0;
    std::vector<int> owner_;         // slot -> item (l * E + e in the engine's index), -1 if free
    std::vector<uint64_t> used_;     // slot -> last tick
    std::vector<uint64_t> sseq_;     // slot -> lazy copy sequence (0: none)
    std::vector<uint8_t> qid_;       // 0: free, kProb: probation, kMain: main
    std::vector<uint8_t> freq_;      // saturating access counter [0..kMaxFreq]
    std::vector<int> prev_, next_;   // the queues' links (the free list reuses next_)
    int prob_head_ = -1, prob_tail_ = -1, prob_sz_ = 0;
    int main_head_ = -1, main_tail_ = -1, main_sz_ = 0;
    int free_head_ = -1;
    uint64_t ghost_seq_ = 1;
    std::unordered_map<int, uint64_t> ghosts_;   // item -> ghost_seq_ when evicted (0: never)
};

}  // namespace saguaro::experts