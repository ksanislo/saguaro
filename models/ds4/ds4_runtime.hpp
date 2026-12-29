// models/ds4/ds4_runtime.hpp - the DS4 family's Model on the model host: today's engine (src/ds4, its kernels, its
// experts between VRAM, RAM and the CPU lane) with the conversations' state in the host's regions
// (maya::ds4::Options::host_state). Every call attaches its rows' regions to an engine conversation, so the engine
// keeps nothing of a conversation between calls. Served so far: one card, one token a row a step, and - with
// SAGUARO_DS4_HOST_DRAFT on (unit 4) - verify windows of several cells a row the host's own verdict commits over the
// DSpark drafter; pictures through the pack's own vision tower (ds4-pictures-144 unit 6, ds4_tower.hpp); everything
// else is refused by name (docs/design/DS4-ON-HOST.md has the units left).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::ds4 {

// (DS4_HOST_DRAFT, unit 4) the DSpark drafter over the engine's draft()/draft blocks: it drafts a row's next
// tokens from the conversation's own drafter rings (the state's drafter_rings part).  Defined in
// ds4_runtime.cpp, over Ds4Model::Impl (a friend of Ds4Model below); null unless the switch is on and the
// pack carries the blocks.
class Ds4Drafter;

class Ds4Model final : public Model {
public:
    explicit Ds4Model(const ModelConfig& cfg);
    ~Ds4Model() override;
    Ds4Model(const Ds4Model&) = delete;
    Ds4Model& operator=(const Ds4Model&) = delete;

    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    // (unit 4) the conversations' kept cells after a step: a width-1 step's state is already the engine's, a
    // verify window's is committed here (Model::spec_commit with the host's own acceptance).  1 cell a row is
    // always kept, so a row that took no draft still commits its token.
    Status keep(int lane, std::span<const int> cells) override;
    spec::ModelDrafter* drafter() override;   // (unit 4) the DSpark drafter; null without the switch or the blocks
    // (ds4-pictures-144 unit 6) the seat adapter over the engine's vision tower (ds4_tower.hpp): the host's
    // picture step encodes a request's pictures through it.  Null without a tower (the pack carries none, or the
    // engine's load_vision failed): the host serves text only.
    vision::Tower* tower() override;
    int read_chunk() const override;
    // (host-late-prompt-144) a read gives way to a request that came while it was under way - the host's own
    // ordering only (reads_yield): the engine's feed() ends at a chunk on the stop flag alone (set_yield, wired
    // to it at bind); wiring ReadCtx::yield into it was left out on purpose, because the engine's yield can
    // report fed()=0 when the flag is seen before the first chunk (no Ling ReadFeed "blk > 0" guard) and the
    // host reads a stopped call with done 0 and no parts as a cancel - the engine's first-chunk guard is the
    // follow-up that would let a read also end inside a chunk (ds4_runtime.cpp's reads_yield says it all).
    bool reads_yield() const override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    int64_t expert_ram_held() const override;   // (what the load copied: none when they did not all fit)
    void set_stop_flag(const std::atomic<bool>* flag) override;

private:
    friend class Ds4Drafter;   // (unit 4) the drafter reaches the load's Impl: its engine, pack, layout, regions
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::ds4
