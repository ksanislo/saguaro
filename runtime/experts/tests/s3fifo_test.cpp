// runtime/experts/tests/s3fifo_test.cpp - PLAN-ik2-policy-145 step 3: the eviction decisions' replay.
// 100,000 lookups - 50,000 uniform-random and 50,000 skewed (Zipf) - over three size classes, with
// a give (lend) and a take back (give_back) inside both, through the OLD engine's code (kept in
// this test alone, as the reference: src/ik2/ik2_main.cu's ExpertCache at ik2-policy-145's base -
// its queues, its ghost book, its demotion, its scan rule, its busy retry, order for order) and
// through the shared experts::S3Fifo: same hits, same victims, same order (the slot each lookup
// took), and the same books at the end.
//
// No GPU, no engine, no file I/O (the other experts tests' shape).  The lazy-copy ring is the
// device's, so the test stands in for it: every 101st miss stamps its slot's copy mark (a queued
// copy in flight), batches land on a fixed schedule (every 50th op the landed mark steps up one,
// as the ring's events land in order), and a settle - what the engine does with a stream sync when
// every candidate was in flight - lands them all.  Both sides read the SAME landed mark, so the
// decisions are compared under the same in-flight answers; what is compared is the policy, not the
// device.
#include "saguaro/experts/s3fifo.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

// ---- the stand-in for the engine's lazy-copy ring (ik2_main.cu's g_seq_next / g_seq_done) ----
struct Flight {
    uint64_t seq = 1;    // the next copy's sequence (the engine's g_seq_next)
    uint64_t done = 0;   // every copy with a sequence <= done has landed (the engine's g_seq_done)
};
Flight g_flight;

// The engine's settle: the stream synchronised, the landed mark brought up to the last queued batch.
void flight_settle() { g_flight.done = g_flight.seq - 1; }

// ---- the old code, kept in the test alone as the reference --------------------------------------
// Every function below is src/ik2/ik2_main.cu's ExpertCache at the port's base, with the pool's
// device fields (the bytes, the range) left out - the decisions are what is compared.  The one
// stand-in: the old busy check polls the ring (lazy_poll) inside itself; here the batches land on
// the test's fixed schedule and both sides read the same landed mark, so the check is the same
// question asked of the same answer.
struct OldPool {
    int n_slots = 0, prob_cap = 0;
    int n_active = 0;
    std::vector<int> owner;       // slot -> expert idx (l * E + e), -1 if free
    std::vector<uint64_t> used;   // slot -> last tick
    std::vector<uint64_t> sseq;   // slot -> lazy batch seq (0: none)
    std::vector<uint8_t> qid;     // 0=free, 1=prob, 2=main
    std::vector<uint8_t> freq;    // saturating access counter [0..kMaxFreq]
    std::vector<int> prev, next;
    int prob_head = -1, prob_tail = -1, prob_sz = 0;
    int main_head = -1, main_tail = -1, main_sz = 0;
    int free_head = -1;
    uint64_t ghost_seq = 1;
};

struct OldCache {
    static constexpr uint8_t kMaxFreq = 7;
    std::vector<OldPool> pools;
    std::vector<int> loc;              // the engine's item -> slot (its l * E + e, here the item id)
    std::vector<uint64_t> ghost_at;    // the engine's global ghost book (items are per-pool here)

    static void push_back(OldPool& P, int q, int s) {
        P.qid[s] = (uint8_t) q;
        P.prev[s] = -1;
        P.next[s] = -1;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (tl < 0) hd = tl = s;
        else P.next[tl] = s, P.prev[s] = tl, tl = s;
        ++sz;
    }
    static int pop_front(OldPool& P, int q) {
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        const int s = hd;
        if (s < 0) return -1;
        hd = P.next[s];
        if (hd >= 0) P.prev[hd] = -1;
        else tl = -1;
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
        return s;
    }
    static void unlink(OldPool& P, int s) {
        const int q = P.qid[s];
        if (!q) return;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s];
        else hd = P.next[s];
        if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s];
        else tl = P.prev[s];
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
    }
    static void rebuild_free(OldPool& P) {
        P.free_head = -1;
        for (int s = P.n_active - 1; s >= 0; --s)
            if (P.owner[s] < 0 && P.qid[s] == 0) P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
    }
    static int evict_from_prob(OldPool& P, uint64_t t, bool& saw_busy_lazy) {
        const int n = P.prob_sz;
        for (int i = 0; i < n; ++i) {
            const int s = pop_front(P, 1);
            if (P.used[s] >= t) {
                push_back(P, 1, s);
                continue;
            }
            if (P.sseq[s] > g_flight.done) {   // (the ring's poll is the test's landing schedule)
                saw_busy_lazy = true;
                push_back(P, 1, s);
                continue;
            }
            if (P.freq[s] > 0) {
                P.freq[s] = std::min<uint8_t>(P.freq[s] - 1, 1);
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_from_main(OldPool& P, uint64_t t, bool& saw_busy_lazy) {
        int pinned_run = 0;
        while (P.main_sz > 0 && pinned_run < P.main_sz) {
            const int s = pop_front(P, 2);
            if (P.used[s] >= t) {
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            if (P.sseq[s] > g_flight.done) {
                saw_busy_lazy = true;
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            pinned_run = 0;
            if (P.freq[s] > 0) {
                --P.freq[s];
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_scan(OldPool& P, uint64_t t) {
        for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
            if (P.used[s] >= t) continue;
            if (P.sseq[s] > g_flight.done) continue;
            unlink(P, s);
            return s;
        }
        return -1;
    }
    int alloc_slot(OldPool& P, uint64_t t, bool scan) {
        if (P.free_head >= 0) {
            const int s = P.free_head;
            P.free_head = P.next[s];
            P.next[s] = P.prev[s] = -1;
            return s;
        }
        if (scan) {
            const int s = evict_scan(P, t);
            if (s >= 0) return s;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool saw_busy_lazy = false;
            int s = -1;
            if (P.prob_sz > P.prob_cap || P.main_sz == 0) {
                s = evict_from_prob(P, t, saw_busy_lazy);
                if (s < 0) s = evict_from_main(P, t, saw_busy_lazy);
            } else {
                s = evict_from_main(P, t, saw_busy_lazy);
                if (s < 0) {
                    const int prev_main = P.main_sz;
                    s = evict_from_prob(P, t, saw_busy_lazy);
                    if (s < 0 && P.main_sz > prev_main) s = evict_from_main(P, t, saw_busy_lazy);
                }
            }
            if (s >= 0) return s;
            if (attempt == 0 && saw_busy_lazy) {
                flight_settle();   // (the engine's cudaStreamSynchronize + landed-mark bring-up)
                continue;
            }
            break;
        }
        std::fprintf(stderr, "s3fifo_test: the old code found no slot (the workload broke a rule)\n");
        std::exit(1);
    }
    // The engine's get(), its decisions only: the hit's tick and counter, the miss's victim, its
    // ghost record, the ghost window and the insert.  Returns the slot; *hit / *victim as the plan
    // compares them.
    int get(int c, int item, uint64_t t, bool prefill, bool scan, bool& hit, int& victim) {
        OldPool& P = pools[(size_t) c];
        if (loc[(size_t) item] >= 0) {
            hit = true;
            const int s = loc[(size_t) item];
            P.used[s] = t;
            if (P.freq[s] < kMaxFreq) ++P.freq[s];
            return s;
        }
        hit = false;
        const int best = alloc_slot(P, t, scan);
        victim = -1;
        if (P.owner[best] >= 0) {
            const int old_idx = P.owner[best];
            victim = old_idx;
            loc[old_idx] = -1;
            if (!prefill) ghost_at[old_idx] = P.ghost_seq;
        }
        if (!prefill) ++P.ghost_seq;
        const bool is_ghost = !prefill && ghost_at[item] != 0 && (P.ghost_seq - ghost_at[item]) <= (uint64_t) P.n_slots;
        P.owner[best] = item;
        P.used[best] = t;
        P.sseq[best] = 0;
        P.freq[best] = is_ghost ? 1 : 0;
        push_back(P, is_ghost ? 2 : 1, best);
        loc[item] = best;
        return best;
    }
    // The engine's lend / give_back (its bytes stand in for by the test's slot numbers alone).
    std::vector<int> lend(int c, int k) {
        OldPool& P = pools[(size_t) c];
        std::vector<int> dropped;
        if (k <= 0 || k > P.n_active) return dropped;
        const int s0 = P.n_active - k;
        for (int s = s0; s < P.n_active; ++s) {
            unlink(P, s);
            if (P.owner[s] >= 0) { dropped.push_back(P.owner[s]); loc[P.owner[s]] = -1; P.owner[s] = -1; }
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_active = s0;
        rebuild_free(P);
        return dropped;
    }
    void give_back(int c) {
        OldPool& P = pools[(size_t) c];
        P.n_active = P.n_slots;
        rebuild_free(P);
    }
    void init(int c, int n_slots) {
        OldPool P;
        P.n_slots = n_slots;
        P.prob_cap = std::max(1, n_slots / 5);
        P.n_active = n_slots;
        P.owner.assign((size_t) n_slots, -1);
        P.used.assign((size_t) n_slots, 0);
        P.sseq.assign((size_t) n_slots, 0);
        P.qid.assign((size_t) n_slots, 0);
        P.freq.assign((size_t) n_slots, 0);
        P.prev.assign((size_t) n_slots, -1);
        P.next.assign((size_t) n_slots, -1);
        for (int s = 0; s < n_slots - 1; ++s) P.next[(size_t) s] = s + 1;
        P.free_head = n_slots > 0 ? 0 : -1;
        pools[(size_t) c] = std::move(P);
    }
};

// ---- the new side: the engine's driver shape over the shared policy ----------------------------
bool new_in_flight(void* v, int slot) {
    auto& F = *static_cast<saguaro::experts::S3Fifo*>(v);
    return F.sseq_ref(slot) > g_flight.done;
}
void new_settle(void*) { flight_settle(); }

struct NewCache {
    std::vector<saguaro::experts::S3Fifo> fifos;
    std::vector<int> loc;

    int get(int c, int item, uint64_t t, bool prefill, bool scan, bool& hit, int& victim) {
        saguaro::experts::S3Fifo& F = fifos[(size_t) c];
        if (loc[(size_t) item] >= 0) {
            hit = true;
            const int s = loc[(size_t) item];
            F.note_hit(s, t);
            return s;
        }
        hit = false;
        const saguaro::experts::S3Fifo::Hooks hooks{&new_in_flight, &new_settle, &F};
        int best = -1;
        victim = -1;
        if (!F.acquire(item, t, prefill, scan, hooks, best, victim)) {
            std::fprintf(stderr, "s3fifo_test: the shared policy found no slot (the workload broke a rule)\n");
            std::exit(1);
        }
        if (victim >= 0) loc[victim] = -1;
        loc[item] = best;
        return best;
    }
    std::vector<int> lend(int c, int k) {
        saguaro::experts::S3Fifo& F = fifos[(size_t) c];
        const std::vector<int> dropped = F.detach_last(k);
        for (const int it : dropped) loc[(size_t) it] = -1;
        return dropped;
    }
    void give_back(int c) { fifos[(size_t) c].give_back(); }
    void init(int c, int n_slots) { fifos[(size_t) c].init(n_slots); }
};

// ---- the workload -------------------------------------------------------------------------------
struct ClassDef {
    int n_slots = 0;
    int n_items = 0;
    int base = 0;   // the class's first item id (the classes' items are disjoint, as the engine's pools' are)
};
const ClassDef kClasses[3] = {{48, 200, 0}, {96, 400, 200}, {24, 100, 600}};
const int kNItems = 700;
const int kOps = 50000;   // per workload; the plan's 100,000 lookups are the two together

struct Op {
    int c = 0, item = 0;
    uint64_t t = 0;
    bool prefill = false, scan = false;
};

// A fixed-seed LCG (the other experts tests' shape): reproducible, no <random> dependence.
struct Lcg {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint64_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return s; }
    int below(int n) { return (int) ((next() >> 33) % (uint64_t) n); }
    double unit() { return (double) (next() >> 11) / 9007199254740992.0; }
};

// The Zipf weights over one class's items (weight 1/(i+1), the skewed half of the plan's workloads):
// the cumulative sums and the total, built once.
struct Zipf {
    std::vector<double> cum;
    double total = 0;
    explicit Zipf(int n_items) {
        cum.resize((size_t) n_items);
        for (int i = 0; i < n_items; ++i) { total += 1.0 / (i + 1); cum[(size_t) i] = total; }
    }
    int pick(double x) const {
        const double target = x * total;
        for (size_t i = 0; i < cum.size(); ++i)
            if (cum[i] >= target) return (int) i;
        return (int) cum.size() - 1;
    }
};

// The lend / give events, the same ops in both workloads (the plan's "with give and take back").
struct Event {
    int op = 0, c = 0, k = 0;
    bool back = false;
};
const Event kEvents[] = {
    {20000, 1, 24, false}, {24000, 1, 0, true},
    {30000, 0, 24, false}, {33000, 0, 0, true},
    {40000, 2, 4, false},  {44000, 2, 0, true},
};

void run_workload(const char* name, bool skewed) {
    OldCache old;
    NewCache neu;
    old.pools.resize(3);
    neu.fifos.resize(3);
    old.loc.assign(kNItems, -1);
    neu.loc.assign(kNItems, -1);
    old.ghost_at.assign(kNItems, 0);
    Zipf zipf[3] = {Zipf(kClasses[0].n_items), Zipf(kClasses[1].n_items), Zipf(kClasses[2].n_items)};
    for (int c = 0; c < 3; ++c) {
        old.init(c, kClasses[c].n_slots);
        neu.init(c, kClasses[c].n_slots);
    }
    Lcg rng;
    if (skewed) rng.s = 0x5DEECE66Dull;   // a different stream from the uniform run
    g_flight = Flight{};
    uint64_t misses = 0, hits = 0;
    int bad = 0;
    for (int op = 0; op < kOps; ++op) {
        // the ring's landing schedule: every 50th op one queued batch has landed (in order)
        if (op % 50 == 0 && g_flight.done + 1 < g_flight.seq) ++g_flight.done;
        Op o;
        o.t = (uint64_t) op / 4;   // four lookups a tick: the tick's own slots stay pinned, as the engine's do
        if (op >= 6000 && op < 6500) {
            // a streaming prefill's pass: whole layers in order, the scan rule on, no ghosts (the engine's prefill)
            o.prefill = true, o.scan = true;
            o.c = ((op - 6000) / 250) % 3;
            const ClassDef& cd = kClasses[(size_t) o.c];
            o.item = cd.base + (op - 6000) % cd.n_items;
        } else if (op >= 16000 && op < 16250) {
            // a prefill's pass without the scan rule
            o.prefill = true, o.scan = false;
            o.c = ((op - 16000) / 250) % 3;
            const ClassDef& cd = kClasses[(size_t) o.c];
            o.item = cd.base + rng.below(cd.n_items);
        } else {
            o.c = rng.below(3);
            const ClassDef& cd = kClasses[(size_t) o.c];
            o.item = cd.base + (skewed ? zipf[(size_t) o.c].pick(rng.unit()) : rng.below(cd.n_items));
        }
        bool hit_o = false, hit_n = false;
        int victim_o = -1, victim_n = -1;
        const int slot_o = old.get(o.c, o.item, o.t, o.prefill, o.scan, hit_o, victim_o);
        const int slot_n = neu.get(o.c, o.item, o.t, o.prefill, o.scan, hit_n, victim_n);
        if (hit_o) ++hits; else ++misses;
        if (hit_o != hit_n || slot_o != slot_n || victim_o != victim_n) {
            if (bad < 5)
                std::fprintf(stderr, "%s: op %d class %d item %d t %llu prefill %d scan %d:"
                                     " old (hit %d slot %d victim %d) new (hit %d slot %d victim %d)\n",
                             name, op, o.c, o.item, (unsigned long long) o.t, (int) o.prefill, (int) o.scan,
                             (int) hit_o, slot_o, victim_o, (int) hit_n, slot_n, victim_n);
            ++bad;
        }
        // every 101st miss leaves a copy in flight on the slot it took (the engine's lazy batch)
        if (!hit_o && misses % 101 == 0) {
            old.pools[(size_t) o.c].sseq[(size_t) slot_o] = g_flight.seq;
            neu.fifos[(size_t) o.c].sseq_ref(slot_n) = g_flight.seq;
            ++g_flight.seq;
        }
        for (const Event& e : kEvents)
            if (e.op == op) {
                old.lend(e.c, e.k);
                neu.lend(e.c, e.k);
                if (e.back) {
                    old.give_back(e.c);
                    neu.give_back(e.c);
                }
            }
    }
    // the books at the end: where every item stands, and every slot's owner
    for (int i = 0; i < kNItems; ++i)
        if (old.loc[i] != neu.loc[i]) {
            std::fprintf(stderr, "%s: item %d stands old slot %d, new slot %d\n", name, i, old.loc[i], neu.loc[i]);
            ++bad;
        }
    for (size_t c = 0; c < old.pools.size(); ++c)
        for (int s = 0; s < old.pools[c].n_slots; ++s)
            if (old.pools[c].owner[s] != neu.fifos[c].owner()[s]) {
                std::fprintf(stderr, "%s: pool %zu slot %d's owner old %d, new %d\n", name, c, s,
                             old.pools[c].owner[s], neu.fifos[c].owner()[s]);
                ++bad;
            }
    std::printf("%s: %d lookups, %llu hits, %llu misses, %d mismatches\n", name, kOps,
                (unsigned long long) hits, (unsigned long long) misses, bad);
    if (bad) std::exit(1);
}

}  // namespace

int main() {
    run_workload("uniform", false);
    run_workload("skewed", true);
    std::printf("experts_s3fifo_test: OK (100,000 lookups: same hits, same victims, same order)\n");
    return 0;
}