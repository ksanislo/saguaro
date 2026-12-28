// models/ik2/ik2_experts.hpp - the routed experts in host memory for a card that does not hold them all: runtime/experts'
// RAM store with the layout the engine's GPU fetch reads (a layer's experts one after another at one stride). No device:
// the engine registers the layers with the driver itself.
//
// (ik2-drive: SAGUARO_IK2_HOST_DRIVE - the store may hold only part of them.  The rest reads from the pack file through
// the file tier's staging slots (miss()), a give-way returns the store's RAM (give_ram, RamStore::give_way - an expert a
// reader holds is never given), and RamRefill reads what was given back in again at a quiet point (quiet).  The engine
// then serves every expert through the host - no page that may be given away is registered - so table() carries the
// standing copies' places, null for a gone one.)
#pragma once

#include "saguaro/experts/ram_refill.hpp"
#include "saguaro/experts/tiered_source.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/platform/host_ram.hpp"
#include "src/ik2/ik2_host.hpp"

#include "ik2_spec.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

// Every layer's experts by file, offset and stride, in the slot's order: gate, up, down (gate_up is one tensor, an
// expert's gate rows then its up rows).
bool expert_layout(const std::string& pack, const Geometry& g, experts::ExpertLayout& out, std::string& err);

class HostExperts {
public:
    // Whether they fit in the RAM there is, before anything is read or allocated; false + err with both figures.
    // `available` null: the machine's own reading (`paths`: a test's files), and where that is unknown kUnknownHostRam.
    static bool fits(const experts::ExpertLayout& x, std::string& err, const std::function<uint64_t()>& available,
                     const maya::platform::RamProbePaths& paths = {});
    // All of them read into RAM, or false + err (not enough free RAM: said with both figures).
    // A failure leaves nothing held.
    // `available`: the RAM that may still be taken, bytes (null: the machine's own reading). `ledger`: the host's (may be null).
    // `drive` (ik2-drive): the store takes what the RAM holds and the rest stays on the drive (no refusal, no
    // whole-store requirement); the staging slots are taken beside it and table() says where every standing copy is.
    // `budget` (ik2-drive, 0: no bound): the plan's grant - the store never takes past it.
    bool open(const std::string& pack, const Geometry& g, std::string& err, std::function<uint64_t()> available = nullptr,
              mem::Ledger* ledger = nullptr, bool drive = false, uint64_t budget = 0);
    const std::vector<::ik2::host::HostLayer>& layers() const { return layers_; }
    const experts::ExpertLayout& layout() const { return src_->layout(); }

    // (ik2-drive) [n_layer * n_expert]: a standing copy's place, null where the copy is gone (miss() reads it).
    const std::vector<const uint8_t*>& table() const { return table_; }
    // (ik2-drive) The miss path: an expert whose RAM copy stands is answered by its place; one whose copy is gone is
    // read from the pack file into a staging slot and answered there.  False + err when the read failed - the answer
    // ends with it, never with wrong numbers.  The pointer stays valid until the next call (one hold at a time).
    bool miss(int layer, int expert, const uint8_t** out, std::string& err);
    // (ik2-drive) Gives the store's RAM back, coldest first (never an expert a reader holds); the bytes that went back.
    uint64_t give_ram(uint64_t want);
    // (ik2-drive) Reads what was given back in again, hottest first, up to `room` bytes.
    uint64_t take_back_ram(uint64_t room, std::string& err);
    // (ik2-drive) At a quiet point: what was given back is read in again as far as the room allows (RamRefill's thread).
    void quiet(uint64_t held, uint64_t room);
    int64_t ram_held() const { return src_ ? src_->ram().bytes() : 0; }        // the store's bytes that can be served
    uint64_t cache_held() const { return src_ ? src_->files().bytes() : 0; }   // the staging's bytes
    uint64_t ram_available() const { return mem_ ? mem_->available() : 0; }
    const std::string& note() const { return note_; }

private:
    bool take(experts::ExpertLayout x, std::string& err, std::function<uint64_t()> available, mem::Ledger* ledger,
              bool drive, uint64_t budget);
    // (ik2-drive) table() again from the store: a give-way's given experts read null from here on (their places are
    // gone), a take-back's restored ones stand.  Called after every change of what stands.
    void build_table();
    std::unique_ptr<experts::OsHostMem> mem_;   // before src_: the store gives its memory back through it
    std::unique_ptr<experts::TieredSource> src_;
    std::vector<::ik2::host::HostLayer> layers_;
    std::vector<const uint8_t*> table_;                  // (ik2-drive)
    std::unique_ptr<experts::Batch> hold_;               // (ik2-drive) the miss path's hold, one at a time
    std::unique_ptr<experts::RamRefill> refill_;         // (ik2-drive)
    std::string note_;                                   // (ik2-drive) what the store says of what stayed on the drive
};

}  // namespace saguaro::model::ik2
