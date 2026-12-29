// src/ling/ling_expert_tier.hpp - Ling's experts on the shared expert tiers (runtime/experts,
// docs/design/EXPERTS-ON-HOST.md), the host-side half of unit 3 (PLAN-ling-experts-144): the ExpertLayout the
// loader's own tensor numbers fill in, and the ExpertSource - the RAM store and the drive's read cache - in
// place of the per-block host_blobs copies and the per-shard DirectGgufReader.  Host code only: the pool's
// copies (the Mover) and the load's wiring are the engine's (ling_model.cu); tests/ling_expert_tier_test.cpp
// drives this without a card.  The old program (saguaro-ling, Options::host_state off) never reaches it.
#pragma once

#include "ling_gguf.hpp"
#include "saguaro/experts/ram_budget.hpp"
#include "saguaro/experts/ram_refill.hpp"
#include "saguaro/experts/tier_need.hpp"
#include "saguaro/experts/tiered_source.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ling {

// The shared expert code's namespace (runtime/experts), as the engines reach it.
namespace experts = saguaro::experts;

// One expert's parts each start at a multiple of this - Layer::tr / Layer::blob's rule (gate, up, down).
inline constexpr uint64_t kExpertAlign = 256;

// The experts' layout: layer i is the model's MoE layer `first + i` (the dense lead has none); each layer's
// parts are the gate, up and down tensors at their file offsets and per-expert strides, as the loader reads
// them (eg_stride / eu_stride / ed_stride).  Throws with the reason on a file without the three tensors.
inline experts::ExpertLayout expert_layout(const GgufSet& gf, const Config& c, int first) {
    experts::ExpertLayout x;
    x.files = gf.paths();
    x.n_expert = (int64_t) c.n_expert;
    x.align = kExpertAlign;
    const char* roles[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (int il = first; il < c.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        std::vector<experts::ExpertPart> parts;
        for (const char* role : roles) {
            const maya::TensorInfo* t = nullptr;
            for (const maya::TensorInfo& ti : gf.tensors())
                if (ti.name == b + role) {
                    t = &ti;
                    break;
                }
            if (t == nullptr) throw std::runtime_error("GGUF: no " + b + role + " for the experts' layout");
            const uint64_t bytes = tensor_bytes(*t);
            if (bytes == 0 || bytes % (uint64_t) c.n_expert != 0)
                throw std::runtime_error("GGUF: " + b + role + ": not a whole number of bytes an expert");
            experts::ExpertPart p;
            p.file = gf.file_of(*t);
            p.offset = gf.tensor_file_offset(*t);   // (the file tier reads whole files: the offset is of the file)
            p.stride = bytes / (uint64_t) c.n_expert;
            p.bytes = p.stride;
            parts.push_back(p);
        }
        x.layers.push_back(std::move(parts));
    }
    return x;
}

// The drive's read cache: whole slots of the largest expert's size, a fixed number the plan books (the other
// families book Placement::expert_file_bytes the same way - models/nemochonk's nc_spec.hpp).  A constant, not
// the lane's thread count, so that the family's booking and the engine's opening are the one number.
inline constexpr int kExpertCacheSlots = 16;

// The cache's bytes for a model whose largest expert is `max_blob` - what the family books in its Placement and
// the engine opens with (the one number).
inline uint64_t expert_file_bytes(uint64_t max_blob) {
    return (uint64_t) kExpertCacheSlots * ((max_blob + experts::kPage - 1) / experts::kPage * experts::kPage);
}

// The drive's read cache, sized by what must come from the drive (PLAN-ling-drive-experts-144 step 2).  While RAM
// and the cards hold every expert the cache is touched only by a give-way's read-back, so kExpertCacheSlots (16)
// whole slots stand - the figure the family books.  When experts must come from the drive, the cache takes a share
// of the RAM so that the hot ones stay: saguaro-ling's SSD tier read the drive's experts through the OS page cache
// - a share of RAM that yields at need - and bounded the experts' RAM at min(booking, free less an 8 GiB spare)
// (ling_model.cu's own ram_budget, ram_cap_gib's auto).  The share here is that same room - what is free less the
// spare and the store's own budget, in whole slots - never below the 16-slot floor and never above the
// drive-resident experts (a cache larger than the drive's own share holds nothing the store has not already).
// `ram_for_experts` is the store's budget, `cards_hold_bytes` what the VRAM slots hold, `all_expert_bytes` the
// model's experts whole, `free_ram` what is free for the tiers (the engine's avail: free less the host's room).
// The result is what the engine opens with; expert_ram_budget (tier_need.hpp) then gives the store only what is
// left of `free_ram` after this cache, so the two never pass the RAM there is - the plan's RAM never over the cap.
inline uint64_t drive_cache_bytes(uint64_t max_blob, uint64_t ram_for_experts, uint64_t cards_hold_bytes,
                                  uint64_t all_expert_bytes, uint64_t free_ram) {
    const uint64_t slot = (max_blob + experts::kPage - 1) / experts::kPage * experts::kPage;
    if (slot == 0) return 0;
    const uint64_t held = cards_hold_bytes + ram_for_experts;   // (what RAM and the cards hold between them)
    if (held >= all_expert_bytes) return (uint64_t) kExpertCacheSlots * slot;   // (every expert: 16 slots stand)
    const uint64_t spare = 8ull << 30;   // (saguaro-ling's ram_spare)
    const uint64_t room = free_ram > spare + ram_for_experts ? free_ram - spare - ram_for_experts : 0;
    const uint64_t drive = all_expert_bytes > held ? all_expert_bytes - held : 0;
    uint64_t slots = room / slot;
    const uint64_t drive_slots = drive / slot;   // (no sense caching past the drive's own share)
    if (slots > drive_slots) slots = drive_slots;
    if (slots < (uint64_t) kExpertCacheSlots) slots = (uint64_t) kExpertCacheSlots;
    return slots * slot;
}

// Serving a layer whose cold experts outnumber the drive cache's slots, in parts (PLAN-ling-drive-experts-144
// step 1): `entries` split so that each part's COLD experts - those `is_cold` marks, i.e. the ones not in the RAM
// store that TieredSource::begin must hold in the cache - number at most `slots`, and every token's entries stay
// in ONE part.  Keeping a token whole is what makes the parts bit-identical to a single call with every expert in
// memory: hy4::cpu_experts (and par::cpu_experts_parity) zero the output and add each token's weighted rows in
// their entries' order, so a token summed within one part sees exactly the entries, and the order, it would have
// seen in one call.  Returns each part's entry indices into `entries`, parts in order, every index exactly once.
// A token whose own cold experts exceed `slots` forms a part on its own (it cannot be served any smaller).
// Pure - the caller reads, computes and releases part by part; tests/ling_expert_tier_test drives it without a card.
template <class Entry>
inline std::vector<std::vector<size_t>> split_cold_parts(
        const std::vector<Entry>& entries, const std::function<bool(int)>& is_cold, int64_t slots) {
    std::vector<std::vector<size_t>> parts;
    if (entries.empty()) return parts;
    // The tokens in first-appearance order, each with its entry indices in order.
    std::vector<std::vector<size_t>> by_token;
    std::unordered_map<int, size_t> tok_of;
    for (size_t i = 0; i < entries.size(); ++i) {
        const int t = entries[i].t;
        const auto it = tok_of.find(t);
        if (it == tok_of.end()) {
            tok_of[t] = by_token.size();
            by_token.push_back({i});
        } else {
            by_token[it->second].push_back(i);
        }
    }
    std::vector<int> part_cold;   // the part being built: its cold experts, deduplicated, in first-seen order
    std::vector<size_t> cur;      // the part's entry indices
    for (const auto& grp : by_token) {
        std::vector<int> grp_cold;   // the token group's cold experts, deduplicated
        for (size_t idx : grp) {
            const int e = entries[idx].e;
            if (is_cold(e) && std::find(grp_cold.begin(), grp_cold.end(), e) == grp_cold.end()) grp_cold.push_back(e);
        }
        int64_t union_size = (int64_t) part_cold.size();
        for (int e : grp_cold)
            if (std::find(part_cold.begin(), part_cold.end(), e) == part_cold.end()) ++union_size;
        if (!cur.empty() && union_size > slots) {   // the group does not fit: the part is full, start the next
            parts.push_back(std::move(cur));
            cur.clear();
            part_cold.clear();
        }
        for (size_t idx : grp) cur.push_back(idx);
        for (int e : grp_cold)
            if (std::find(part_cold.begin(), part_cold.end(), e) == part_cold.end()) part_cold.push_back(e);
    }
    if (!cur.empty()) parts.push_back(std::move(cur));
    return parts;
}

// The expert pool's slot mechanics, host side (unit 3 step 3): what a give-way and a take-back do to one
// layer's tables (Layer::h_slot / Layer::h_owner / Layer::n_res) - the engine's PoolMover (ling_model.cu) and
// tests/ling_expert_tier_test.cpp both ride on these, so the decision and the tables move together.
//
// Giving an expert's slot back: false when the expert is not in a slot or the layer is at its floor (never
// below a route's experts + 2 spares).  The table stays contiguous - the top slot's expert moves into the
// freed one - and n_res shrinks by one.
inline bool pool_drop_slot(std::vector<int>& h_slot, std::vector<int>& h_owner, int& n_res, int e, int floor_slots) {
    if (n_res <= floor_slots || e < 0 || (size_t) e >= h_slot.size()) return false;
    const int s = h_slot[(size_t) e];
    if (s < 0 || s >= n_res) return false;
    const int top = n_res - 1;
    if (s != top) {
        const int te = h_owner[(size_t) top];
        if (te >= 0 && te < (int) h_slot.size()) {
            h_slot[(size_t) te] = s;
            h_owner[(size_t) s] = te;
        }
    }
    h_slot[(size_t) e] = -1;
    --n_res;
    h_owner.resize(std::max<size_t>(1, (size_t) n_res), -1);
    return true;
}

// Taking a slot for an expert: the slot's index (n_res - 1 after), or -1 when the expert already stands or
// the table is at its capacity or the load's size.  h_owner grows to hold the slot.
inline int pool_take_slot(std::vector<int>& h_slot, std::vector<int>& h_owner, int& n_res, int e, int capacity,
                          int n_res_load) {
    if (e < 0 || (size_t) e >= h_slot.size() || h_slot[(size_t) e] >= 0) return -1;
    if (n_res >= capacity || n_res >= n_res_load) return -1;
    h_owner.resize(std::max((size_t) n_res + 1, (size_t) n_res_load), -1);
    h_slot[(size_t) e] = n_res;
    h_owner[(size_t) n_res] = e;
    ++n_res;
    return n_res - 1;
}

// The experts' tiers behind one source: the RAM store (by expert, hottest first - host_blobs' place) and the
// drive's read cache (the shards' place).  Every byte through OsHostMem, so the host's ledger sees it.
class HostExpertTier {
public:
    HostExpertTier() = default;
    ~HostExpertTier() { close(); }
    HostExpertTier(const HostExpertTier&) = delete;
    HostExpertTier& operator=(const HostExpertTier&) = delete;

    // Opens the files, checks the layout against their sizes, fills the RAM store with `ranked` (hottest first)
    // while the budget lasts and takes the drive's read cache of `cache_bytes`.  `ram_budget` is what was asked
    // for (the host's grant); what is free now less the tiers' own must clamps it (ram_budget.hpp's rule - the
    // conversations come first).  `free_ram`: the RAM that can still be taken (the host's book when it has one).
    // `ledger`: the host's ledger, for the bytes' note (null: nothing is noted).  `room`: what the store may
    // take now - the host's expert_room() when it has one (the conversations' promises less what they hold);
    // ~0: no limit.  False with the reason; the tier is then closed and holds nothing.
    bool open(const experts::ExpertLayout& layout, const std::vector<experts::RamStore::Pair>& ranked,
              uint64_t ram_budget, uint64_t cache_bytes, const std::vector<int>& layer_node,
              const std::function<uint64_t()>& free_ram, int lane_threads, std::string& err,
              saguaro::mem::Ledger* ledger = nullptr, uint64_t room = ~uint64_t{0},
              saguaro::mem::Backend* pins = nullptr) {
        close();
        experts::FileOptions f;
        f.cache_bytes = cache_bytes;
        f.threads = std::max(2, lane_threads);
        f.wait_ms = 10000;
        experts::RamOptions r;
        r.budget = ram_budget;
        r.layer_node = layer_node;
        r.threads = std::max(2, std::min(lane_threads, 4));
        // The grant is a share of the machine's RAM; what is free at the load may be less (EXPERTS-ON-HOST),
        // and the conversations' promises come off what is free (the host's book's expert_room).
        const uint64_t avail = std::min(free_ram ? free_ram() : ~uint64_t{0}, room);
        r.budget = experts::expert_ram_budget(r.budget, avail, 0, 0, experts::tier_need(layout, f, r, {}, 0));
        // (as QFN: a store that got all it asked for is pinned whole and the cards read it in place; one that was cut
        //  stays pageable, so that it can give way)
        if (pins != nullptr && r.budget >= ram_budget) r.pin_bytes = r.budget;
        mem_ = std::make_unique<experts::OsHostMem>(pins, ledger, free_ram);
        src_ = std::make_unique<experts::TieredSource>(layout, *mem_);
        if (!src_->open(ranked, f, r, err)) {
            close();
            return false;
        }
        ram_budget_ = r.budget;
        // What a give-way took is read in again beside the steps, once the memory is free (ram_refill.hpp).
        refill_ = std::make_unique<experts::RamRefill>(*src_, src_->ram().bytes());
        return true;
    }

    void close() {
        refill_.reset();
        src_.reset();
        mem_.reset();
    }

    // read_expert_blob's way: one expert's bytes into `dst` - the RAM store's copy when it has one, else the
    // drive's read through the cache.  `ram` receives where it came from (the stats the old reader counted).
    bool read(int64_t layer, int64_t expert, uint8_t* dst, bool* ram, std::string& err) {
        experts::Batch b;
        const int32_t e = (int32_t) expert;
        if (!src_->acquire(layer, &e, 1, b, err)) return false;
        if (!b.ready(0)) {
            err = err.empty() ? "the expert's bytes never landed" : err;
            return false;
        }
        std::memcpy(dst, b.blobs[0].p, (size_t) b.blobs[0].bytes);
        if (ram != nullptr) *ram = b.blobs[0].from == experts::Tier::Ram;
        return true;
    }

    // The lane's way: n experts of one layer held in one Batch - their places stay until the Batch is released,
    // and a give-way waits for it (source.hpp's rule).  The store's copies are read in place; the drive's are
    // read through the cache's slots.
    bool acquire(int64_t layer, const int32_t* ids, int64_t n, experts::Batch& out, std::string& err) {
        return src_->acquire(layer, ids, n, out, err);
    }

    // The RAM tier gives way (the host's give_ram, the give-way table's rank 5): the coldest experts' bytes
    // back, never the pinned part; a read serves them from the drive from then on.  `giving` marks a give under
    // way (a refill stops at its next step); `refill` at a quiet point reads what went back in again, on its
    // own thread, as far as `room` allows (false: nothing was given back, or a refill is under way).
    uint64_t give_ram(uint64_t want) { return src_->give_way(want); }
    void giving() {
        if (refill_) refill_->giving();
    }
    bool refill(uint64_t held, uint64_t room) { return refill_ && refill_->quiet(held, room); }

    experts::TieredSource& source() { return *src_; }
    const experts::ExpertLayout& layout() const { return src_->layout(); }
    uint64_t ram_budget() const { return ram_budget_; }
    uint64_t ram_bytes() const { return src_->ram().bytes(); }
    int64_t ram_count() const { return src_->ram().count(); }
    uint64_t pinned_bytes() const { return src_->ram().pinned_bytes(); }
    // The expert's bytes when they are pinned (they do not move then), else null.
    const uint8_t* pinned(int64_t layer, int64_t expert) const {
        bool pin = false;
        const uint8_t* p = src_->ram().find(layer, expert, &pin);
        return pin ? p : nullptr;
    }
    uint64_t cache_bytes() const { return src_->files().bytes(); }
    int64_t cache_slots() const { return src_->files().slots(); }
    const std::string& ram_note() const { return src_->ram().note(); }
    experts::SourceStats stats() const { return src_->stats(); }
    bool open_ok() const { return src_ != nullptr; }

private:
    std::unique_ptr<experts::OsHostMem> mem_;
    std::unique_ptr<experts::TieredSource> src_;
    std::unique_ptr<experts::RamRefill> refill_;
    uint64_t ram_budget_ = 0;
};

}  // namespace ling