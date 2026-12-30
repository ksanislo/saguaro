// runtime/experts/src/s3fifo.cpp - experts::S3Fifo's implementation (the header's contract).  Pure
// host policy: no device call, no engine, no threading of its own.  Every order and every bound is
// the engine's expert cache's (src/ik2/ik2_main.cu's ExpertCache at the port's base), so a replay
// of the same lookups gives the same slots, the same victims and the same queue order as the old
// code did (runtime/experts/tests/s3fifo_test.cpp pins that against the old code kept in the test).
#include "saguaro/experts/s3fifo.hpp"

namespace saguaro::experts {

void S3Fifo::init(int n_slots) {
    n_slots_ = n_slots;
    n_active_ = n_slots;
    prob_cap_ = std::max(1, n_slots / 5);
    owner_.assign((size_t) n_slots, -1);
    used_.assign((size_t) n_slots, 0);
    sseq_.assign((size_t) n_slots, 0);
    qid_.assign((size_t) n_slots, 0);
    freq_.assign((size_t) n_slots, 0);
    prev_.assign((size_t) n_slots, -1);
    next_.assign((size_t) n_slots, -1);
    for (int s = 0; s < n_slots - 1; ++s) next_[(size_t) s] = s + 1;
    free_head_ = n_slots > 0 ? 0 : -1;
    prob_head_ = prob_tail_ = main_head_ = main_tail_ = -1;
    prob_sz_ = main_sz_ = 0;
    ghost_seq_ = 1;
    ghosts_.clear();
}

void S3Fifo::note_hit(int slot, uint64_t t) {
    used_[(size_t) slot] = t;
    if (freq_[(size_t) slot] < kMaxFreq) ++freq_[(size_t) slot];
}

bool S3Fifo::in_flight(const Hooks& hooks, int slot) const {
    return hooks.in_flight && hooks.in_flight(hooks.user, slot);
}

int S3Fifo::evict_from_prob(uint64_t t, bool& saw_busy, const Hooks& hooks) {
    const int n = prob_sz_;
    for (int i = 0; i < n; ++i) {
        const int s = pop_front(kProb);
        if (used_[(size_t) s] >= t) {
            push_back(kProb, s);
            continue;
        }
        if (in_flight(hooks, s)) {
            saw_busy = true;
            push_back(kProb, s);
            continue;
        }
        if (freq_[(size_t) s] > 0) {
            freq_[(size_t) s] = std::min<uint8_t>(freq_[(size_t) s] - 1, 1);
            push_back(kMain, s);
            continue;
        }
        return s;
    }
    return -1;
}

int S3Fifo::evict_from_main(uint64_t t, bool& saw_busy, const Hooks& hooks) {
    int pinned_run = 0;
    while (main_sz_ > 0 && pinned_run < main_sz_) {
        const int s = pop_front(kMain);
        if (used_[(size_t) s] >= t) {
            ++pinned_run;
            push_back(kMain, s);
            continue;
        }
        if (in_flight(hooks, s)) {
            saw_busy = true;
            ++pinned_run;
            push_back(kMain, s);
            continue;
        }
        pinned_run = 0;
        if (freq_[(size_t) s] > 0) {
            --freq_[(size_t) s];
            push_back(kMain, s);
            continue;
        }
        return s;
    }
    return -1;
}

// A pass that streams nearly every item in order (a long prefill), once the cache is full: the
// victim is the most recently taken probation slot that is free to go (in practice the item of the
// layer just computed), not the oldest.  Under the usual order such a pass, larger than the cache,
// evicts the items of the layers it is about to reach, and the next pass finds none of them; like
// this, the streamed items take turns in a few slots and the rest of the cache stays.
int S3Fifo::evict_scan(uint64_t t, const Hooks& hooks) {
    for (int s = prob_tail_; s >= 0; s = prev_[(size_t) s]) {
        if (used_[(size_t) s] >= t) continue;
        if (in_flight(hooks, s)) continue;
        unlink(s);
        return s;
    }
    return -1;
}

bool S3Fifo::acquire(int item, uint64_t t, bool prefill, bool scan, const Hooks& hooks,
                     int& slot, int& victim) {
    int s = -1;
    if (free_head_ >= 0) {
        s = free_head_;
        free_head_ = next_[(size_t) s];
        next_[(size_t) s] = prev_[(size_t) s] = -1;
    } else {
        if (scan) {
            s = evict_scan(t, hooks);
        }
        if (s < 0) {
            for (int attempt = 0; attempt < 2; ++attempt) {
                bool saw_busy = false;
                s = -1;
                if (prob_sz_ > prob_cap_ || main_sz_ == 0) {
                    s = evict_from_prob(t, saw_busy, hooks);
                    if (s < 0) s = evict_from_main(t, saw_busy, hooks);
                } else {
                    s = evict_from_main(t, saw_busy, hooks);
                    if (s < 0) {
                        const int prev_main = main_sz_;
                        s = evict_from_prob(t, saw_busy, hooks);
                        if (s < 0 && main_sz_ > prev_main) s = evict_from_main(t, saw_busy, hooks);
                    }
                }
                if (s >= 0) break;
                if (attempt == 0 && saw_busy && hooks.settle) {
                    hooks.settle(hooks.user);   // let the in-flight copies land, then try once more
                    continue;
                }
                break;
            }
        }
    }
    if (s < 0) return false;
    victim = owner_[(size_t) s] >= 0 ? owner_[(size_t) s] : -1;
    if (!prefill) {
        if (victim >= 0) ghosts_[victim] = ghost_seq_;
        ++ghost_seq_;
    }
    const auto g = ghosts_.find(item);
    const bool is_ghost = !prefill && g != ghosts_.end() &&
                          (ghost_seq_ - g->second) <= (uint64_t) n_slots_;
    owner_[(size_t) s] = item;
    used_[(size_t) s] = t;
    sseq_[(size_t) s] = 0;
    freq_[(size_t) s] = is_ghost ? 1 : 0;
    push_back(is_ghost ? kMain : kProb, s);
    slot = s;
    return true;
}

void S3Fifo::push_back(uint8_t q, int s) {
    qid_[(size_t) s] = q;
    prev_[(size_t) s] = -1;
    next_[(size_t) s] = -1;
    int& hd = q == kProb ? prob_head_ : main_head_;
    int& tl = q == kProb ? prob_tail_ : main_tail_;
    int& sz = q == kProb ? prob_sz_ : main_sz_;
    if (tl < 0) hd = tl = s;
    else next_[(size_t) tl] = s, prev_[(size_t) s] = tl, tl = s;
    ++sz;
}

int S3Fifo::pop_front(uint8_t q) {
    int& hd = q == kProb ? prob_head_ : main_head_;
    int& tl = q == kProb ? prob_tail_ : main_tail_;
    int& sz = q == kProb ? prob_sz_ : main_sz_;
    const int s = hd;
    if (s < 0) return -1;
    hd = next_[(size_t) s];
    if (hd >= 0) prev_[(size_t) hd] = -1;
    else tl = -1;
    prev_[(size_t) s] = next_[(size_t) s] = -1;
    qid_[(size_t) s] = 0;
    --sz;
    return s;
}

void S3Fifo::unlink(int s) {
    const int q = qid_[(size_t) s];
    if (!q) return;
    int& hd = q == kProb ? prob_head_ : main_head_;
    int& tl = q == kProb ? prob_tail_ : main_tail_;
    int& sz = q == kProb ? prob_sz_ : main_sz_;
    if (prev_[(size_t) s] >= 0) next_[(size_t) prev_[(size_t) s]] = next_[(size_t) s];
    else hd = next_[(size_t) s];
    if (next_[(size_t) s] >= 0) prev_[(size_t) next_[(size_t) s]] = prev_[(size_t) s];
    else tl = prev_[(size_t) s];
    prev_[(size_t) s] = next_[(size_t) s] = -1;
    qid_[(size_t) s] = 0;
    --sz;
}

void S3Fifo::rebuild_free() {
    free_head_ = -1;
    for (int s = n_active_ - 1; s >= 0; --s)
        if (owner_[(size_t) s] < 0 && qid_[(size_t) s] == 0)
            next_[(size_t) s] = free_head_, prev_[(size_t) s] = -1, free_head_ = s;
}

int S3Fifo::detach(int slot) {
    unlink(slot);
    const int it = owner_[(size_t) slot];
    owner_[(size_t) slot] = -1;
    return it;
}

void S3Fifo::clear_marks(int slot) {
    used_[(size_t) slot] = 0, sseq_[(size_t) slot] = 0, freq_[(size_t) slot] = 0;
}

void S3Fifo::move_marks(int src, int dst) {
    owner_[(size_t) dst] = owner_[(size_t) src], used_[(size_t) dst] = used_[(size_t) src],
    sseq_[(size_t) dst] = sseq_[(size_t) src], freq_[(size_t) dst] = freq_[(size_t) src];
    owner_[(size_t) src] = -1, used_[(size_t) src] = 0, sseq_[(size_t) src] = 0, freq_[(size_t) src] = 0;
}

std::vector<int> S3Fifo::detach_last(int k) {
    std::vector<int> items;
    if (k <= 0 || k > n_active_) return items;
    const int s0 = n_active_ - k;
    for (int s = s0; s < n_active_; ++s) {
        unlink(s);
        if (owner_[(size_t) s] >= 0) items.push_back(owner_[(size_t) s]);
        owner_[(size_t) s] = -1;
        used_[(size_t) s] = 0, sseq_[(size_t) s] = 0, freq_[(size_t) s] = 0;
    }
    n_active_ = s0;
    rebuild_free();
    return items;
}

void S3Fifo::give_back() {
    n_active_ = n_slots_;
    rebuild_free();
}

void S3Fifo::resize_to(int n) {
    owner_.resize((size_t) n, -1);
    used_.resize((size_t) n, 0);
    sseq_.resize((size_t) n, 0);
    qid_.resize((size_t) n, 0);
    freq_.resize((size_t) n, 0);
    prev_.resize((size_t) n, -1);
    next_.resize((size_t) n, -1);
    n_slots_ = n;
    n_active_ = n;
    rebuild_free();
}

void S3Fifo::reset_and_resize(int n) {
    for (int s = 0; s < n_slots_; ++s) prev_[(size_t) s] = next_[(size_t) s] = -1, qid_[(size_t) s] = 0;
    prob_head_ = prob_tail_ = main_head_ = main_tail_ = -1;
    prob_sz_ = main_sz_ = 0;
    owner_.resize((size_t) n, -1);
    used_.resize((size_t) n, 0);
    sseq_.resize((size_t) n, 0);
    qid_.resize((size_t) n, 0);
    freq_.resize((size_t) n, 0);
    prev_.resize((size_t) n, -1);
    next_.resize((size_t) n, -1);
    n_slots_ = n;
    n_active_ = n;
    rebuild_free();
}

void S3Fifo::requeue(int hand) {
    prob_head_ = prob_tail_ = main_head_ = main_tail_ = -1;
    prob_sz_ = main_sz_ = 0;
    for (int s = 0; s < n_slots_; ++s) {
        used_[(size_t) s] = 0, sseq_[(size_t) s] = 0, qid_[(size_t) s] = 0,
        prev_[(size_t) s] = next_[(size_t) s] = -1;
        freq_[(size_t) s] = std::min<uint8_t>(freq_[(size_t) s], kMaxFreq);
    }
    for (int i = 0; i < n_slots_; ++i) {   // (from the clock's hand on: the next victims go first here too)
        const int s = (int) (((size_t) hand + (size_t) i) % (size_t) n_slots_);
        if (owner_[(size_t) s] >= 0) push_back(freq_[(size_t) s] ? kMain : kProb, s);
    }
    rebuild_free();
}

}  // namespace saguaro::experts