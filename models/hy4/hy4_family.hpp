// models/hy4/hy4_family.hpp - Hy4-Flash behind the model host's interface, over today's engine (src/hy4): the host's
// Store owns the conversations, every call points the engine at one (hy4::Model::bind_state).
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::hy4fam {

void register_hy4();
ModelSpec describe_config(const ModelConfig& cfg);

class Hy4Family final : public Model {
public:
    explicit Hy4Family(const ModelConfig& cfg);
    ~Hy4Family() override;

    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    int read_chunk() const override;
    // (host-late-prompt-144) a read gives way to a request that came while it was under way: the host goes on with
    // the read that has the least left, so a short late prompt is answered after this chunk instead of waiting for the
    // whole read.  One prefill call is the engine's one Tc block (read_chunk kChunk == the engine's prefill_chunk),
    // and run_row looks at the stop flag before the call (hy4_run.hpp:25) - a ReadCtx::yield wired there could end a
    // call with done 0, which the host reads as a cancel.  The block is already one short chunk, so the host's
    // ordering is this family's fix; cutting the block smaller is the engine's (the plan's "do not cut it smaller").
    bool reads_yield() const override { return true; }
    // The host's stop flag (a quit, or the cancel of the chat being read): a read's prefill looks at it before its
    // chunk (between the chunks) and ends the read there (unit 2; the engine's chunk is this call's whole chunk).
    void set_stop_flag(const std::atomic<bool>* flag) override;
    // (unit 4, design 6.4) the expert VRAM gives way to a growing chat: the host's budget asks for what a chat's
    // growth needs (give_way), a quiet point takes back what the chats no longer fill (take_back), and the loop's
    // idle counts the routes and moves the experts (quiet).  One card on this path (bind checked): 0 for another;
    // SAGUARO_HY4_GIVE_WAY=1 gates the give-way itself - off: 0, the defaults as before
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    void quiet() override;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace saguaro::model::hy4fam
