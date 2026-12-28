// models/ik2/ik2_experts.cpp - see ik2_experts.hpp.
#include "ik2/ik2_experts.hpp"


#include <algorithm>
#include <cstdio>
#include <map>

namespace saguaro::model::ik2 {

bool expert_layout(const std::string& pack, const Geometry& g, experts::ExpertLayout& out, std::string& err) {
    auto src = artifact::GgufSource::create(pack, err);
    if (!src) return false;
    std::map<std::string, artifact::TensorRef> by;
    for (const artifact::TensorRef& t : src->tensors()) by[t.name] = t;
    out = {};
    out.n_expert = g.c.E;
    std::map<std::string, int> files;
    for (int l = 0; l < g.c.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".ffn_";
        const bool fused = by.count(b + "gate_up_exps.weight") != 0;
        std::vector<experts::ExpertPart> parts;
        for (const char* role : fused ? std::vector<const char*>{"gate_up", "down"} : std::vector<const char*>{"gate", "up", "down"}) {
            const auto it = by.find(b + role + "_exps.weight");
            if (it == by.end()) {
                err = "no " + b + role + "_exps.weight";
                return false;
            }
            const artifact::TensorRef& t = it->second;
            const uint64_t bytes = tensor_bytes(t);
            if (!bytes || bytes % (uint64_t) g.c.E) {
                err = t.name + ": not a whole number of bytes an expert";
                return false;
            }
            const auto f = files.emplace(t.file, (int) out.files.size());
            if (f.second) out.files.push_back(t.file);
            const uint64_t one = bytes / (uint64_t) g.c.E;
            artifact::MappedView at;   // (TensorRef::offset counts from the shard's data section, a part's from its file)
            if (!src->map(t, at)) {
                err = src->error();
                return false;
            }
            parts.push_back({f.first->second, at.file_offset, one, one});
        }
        out.layers.push_back(parts);
    }
    return true;
}

static uint64_t whole_pages(uint64_t b) { return (b + experts::kPage - 1) / experts::kPage * experts::kPage; }

static uint64_t ram_free() { return maya::platform::host_ram_to_size_from().bytes; }

static uint64_t ram_need(const experts::ExpertLayout& x) {
    uint64_t all = 0;
    for (int64_t l = 0; l < x.n_layers(); ++l) all += whole_pages(x.blob_bytes(l)) * (uint64_t) x.n_expert;
    return all;
}

bool HostExperts::fits(const experts::ExpertLayout& x, std::string& err, const std::function<uint64_t()>& available,
                       const maya::platform::RamProbePaths& paths) {
    maya::platform::HostRamFigure ram{0, true};
    if (available) ram.bytes = available();
    else ram = maya::platform::host_ram_to_size_from(paths);
    const uint64_t all = ram_need(x), have = ram.bytes;
    if (have >= all + kRamHeadroom) return true;
    char m[280];
    std::snprintf(m, sizeof m, "the experts need %.1f GiB of RAM and %.1f GiB for the system, %.1f GiB are %s (experts on "
                  "the drive: a later unit)", all / 1073741824.0, kRamHeadroom / 1073741824.0, have / 1073741824.0,
                  ram.known ? "free" : "assumed: this system's free RAM is unknown");
    err = m;
    return false;
}

bool HostExperts::open(const std::string& pack, const Geometry& g, std::string& err, std::function<uint64_t()> available,
                       mem::Ledger* ledger, bool drive, uint64_t budget) {
    layers_.clear();
    src_.reset();
    mem_.reset();
    table_.clear();
    hold_.reset();
    refill_.reset();
    note_.clear();
    experts::ExpertLayout x;
    if (!expert_layout(pack, g, x, err)) return false;
    // (ik2-drive: no refusal for a RAM that cannot hold them all - the store takes what it can and the rest stays
    // on the drive, read through miss())
    if (!drive && !fits(x, err, available)) return false;
    if (take(std::move(x), err, std::move(available), ledger, drive, budget)) return true;
    layers_.clear();
    src_.reset();
    mem_.reset();
    table_.clear();
    return false;
}

bool HostExperts::take(experts::ExpertLayout x, std::string& err, std::function<uint64_t()> available, mem::Ledger* ledger,
                       bool drive, uint64_t budget) {
    std::vector<experts::RamStore::Pair> order;   // (layer by layer: the engine finds an expert by its layer's stride)
    for (int32_t l = 0; l < (int32_t) x.n_layers(); ++l)
        for (int32_t e = 0; e < (int32_t) x.n_expert; ++e) order.push_back({l, e});
    if (!available) available = ram_free;
    mem_ = std::make_unique<experts::OsHostMem>(nullptr, ledger, std::move(available));
    src_ = std::make_unique<experts::TieredSource>(std::move(x), *mem_);
    experts::RamOptions ro;
    ro.budget = ram_need(src_->layout());
    // (ik2-drive: the plan's grant bounds the store - it never takes past what was granted, the rest stays on the
    // drive (RamStore::load's own shrinking takes it down to what the RAM and the grant hold))
    if (drive && budget > 0 && budget < ro.budget) ro.budget = budget;
    experts::FileOptions fo;
    // (ik2-drive: the staging the drive's reads land in - whole slots of the largest expert, what the plan books
    // beside the store; the store itself takes what the RAM holds and no more, RamStore::load's own shrinking)
    fo.cache_bytes = drive ? drive_slots() * experts::file_slot_bytes(src_->layout())
                           : experts::file_slot_bytes(src_->layout());   // (otherwise the least it takes: nothing reads through it here)
    if (!src_->open(order, fo, ro, err)) return false;
    const experts::ExpertLayout& y = src_->layout();
    if (drive) {
        note_ = src_->ram().note();
        build_table();
        // (ik2-drive) what the RAM and the grant could not hold stays on the drive, read through miss(); the store's own
        // note (a RAM that could not hold them all) says it already, so this is for the budget's share alone)
        const int64_t gone = (int64_t) (y.n_layers() * y.n_expert) - src_->ram().count();
        if (gone > 0 && note_.empty())
            note_ = std::to_string(gone) + " of " + std::to_string(y.n_layers() * y.n_expert) +
                    " experts stay on the drive, read through the host";
        // (ik2-drive step 2: what a give-way took is read in again at a quiet point, as QFN's repin thread does
        // (qfn_expert_host.cpp:191) and NemoChonk's ram_refill_ does - full: what the load held, never past it)
        refill_ = std::make_unique<experts::RamRefill>(*src_, src_->ram().bytes());
        return true;
    }
    if (src_->ram().count() != (int64_t) order.size()) {
        err = "the experts in RAM: " + src_->ram().note();
        return false;
    }
    for (int64_t l = 0; l < y.n_layers(); ++l) {
        ::ik2::host::HostLayer h;
        h.base = src_->ram().find(l, 0);
        h.stride = (size_t) whole_pages(y.blob_bytes(l));
        h.bytes = (size_t) y.blob_bytes(l);
        for (int64_t e = 0; e < y.n_expert; ++e)
            if (src_->ram().find(l, e) != h.base + (size_t) e * h.stride) {
                err = "the experts in RAM are not one after another in layer " + std::to_string(l);
                return false;
            }
        layers_.push_back(h);
    }
    return true;
}

// (ik2-drive) The miss path (NcExperts::put's tier_->acquire, nc_experts.cpp:185-193): a standing copy is answered
// by its place, a gone one is read from the pack file into a staging slot.  The hold covers the answer until the
// next call - the engine's copy of it has landed by then (it waits for the copy's event before asking again).
bool HostExperts::miss(int layer, int expert, const uint8_t** out, std::string& err) {
    *out = nullptr;
    if (!src_) { err = "the experts' store is not open"; return false; }
    if (!src_->layout().holds(layer, expert)) { err = "there is no expert " + std::to_string(expert) + " in layer " + std::to_string(layer); return false; }
    hold_.reset();   // (the last answer's slot goes back: its copy landed)
    hold_ = std::make_unique<experts::Batch>();
    const int32_t es[1] = {(int32_t) expert};
    if (!src_->acquire(layer, es, 1, *hold_, err)) { hold_.reset(); return false; }
    *out = hold_->blobs[0].p;
    return true;
}

// (ik2-drive step 2) The store gives its RAM back, coldest first (RamStore::give_way, ram_store.cpp:248); an expert
// a reader holds is not given - the fence waits for it (NcExperts::give_ram's ram_refill_->giving() first,
// nc_experts.cpp:870-877).
uint64_t HostExperts::give_ram(uint64_t want) {
    if (!src_ || want == 0) return 0;
    if (refill_) refill_->giving();
    const uint64_t got = src_->give_way(want);
    build_table();   // (a given expert's place is gone: the table says null from here on, never a discarded page)
    return got;
}

uint64_t HostExperts::take_back_ram(uint64_t room, std::string& err) {
    if (!src_) return 0;
    const uint64_t got = src_->take_back(room, err);
    if (got) build_table();   // (a restored expert stands again)
    return got;
}

void HostExperts::quiet(uint64_t held, uint64_t room) {
    if (refill_) (void) refill_->quiet(held, room);
}

// (ik2-drive) table() again from the store: find() is null for a place that is gone or leaving, so a give-way's given
// experts read null here on and a take-back's restored ones stand.  The refill thread restores without this - the
// engine's miss() answers a stale null from the store (a RAM hit), so a stale null is a wasted miss, never a wrong byte.
void HostExperts::build_table() {
    if (!src_) return;
    const experts::ExpertLayout& y = src_->layout();
    table_.assign((size_t) (y.n_layers() * y.n_expert), nullptr);
    for (int64_t l = 0; l < y.n_layers(); ++l)
        for (int64_t e = 0; e < y.n_expert; ++e) table_[(size_t) (l * y.n_expert + e)] = src_->ram().find(l, e);
}

}  // namespace saguaro::model::ik2
