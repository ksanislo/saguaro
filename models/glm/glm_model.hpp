// models/glm/glm_model.hpp - the GLM-5.3-Flash family's Model on the shared host: today's engine
// (maya::core::Glm5Model) with the conversations' state in the host's memory (src/core/glm_host.cu). Served: a text
// read, pictures (unit 6, glm-pictures-144: the external vision-glm program behind tower() over the config's mmproj,
// its rows seated at the image tokens' places by prefill), a step of one token a row (all rows together, a lane a
// card: the next group starts while later cards still work on the one before), the expert pool giving way, and - when
// the config wants them (ModelConfig::draft) and the pack carries the NextN block - the verify windows and the block's
// drafts (Model::drafter() over host_draft_run, the kept rows through Model::keep). A read runs beside the
// steps on the prompt path's View (Model::read_begin, unit 7: a thread of its own, the row's mark written at its end).
// Refused by name: EXL3 packs.
// docs/design/GLM-ON-HOST.md has the rest, in order.
#pragma once

#include "saguaro/model/model.hpp"

#include <memory>
#include <span>

namespace saguaro::model::glm {

class GlmModel final : public Model {
public:
    explicit GlmModel(const ModelConfig& cfg);
    ~GlmModel() override;
    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    // A read under way beside the steps (unit 7): prefill() cut in two - the read on the prompt path's View, on a
    // thread of its own, while the steps go on; read_finish() waits for it and carries its Status
    bool reads_beside() const override;
    Status read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    bool read_landed() override;
    Status read_finish() override;
    Status decode(const Step& step, StepOut& out) override;
    int lanes() const override;
    Status begin(int lane, const Step& step, StepOut& out) override;
    bool landed(int lane) override;
    Status finish(int lane) override;
    Status keep(int lane, std::span<const int> cells) override;
    spec::ModelDrafter* drafter() override;
    // (unit 6, glm-pictures-144) the picture tower: the external vision-glm program over the config's mmproj
    // (glm_tower.hpp), null when the config names none (the family serves text only, as unit 1 declared it)
    vision::Tower* tower() override;
    int64_t expert_ram_held() const override;
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    int read_chunk() const override;
    // (host-late-prompt-144) a read gives way to a request that came while it was under way: the host goes on with
    // the read that has the least left, so a short late prompt is answered after this chunk instead of waiting for the
    // whole read.  Only the host's ordering: a chunk's prompt-path kernels are not interrupted (glm_prefill.cu:4654,
    // "a running kernel is not interrupted"), so the chunk - the engine's smallest block, a whole pass over the
    // experts it streams - runs to its end and the read ends at the call's end; ReadCtx::yield has no block inside the
    // chunk to end at.  Cutting the chunk smaller is the engine's (the plan's "do not cut it smaller").
    bool reads_yield() const override { return true; }

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

std::unique_ptr<Model> make_model(const ModelConfig& cfg);
// the registry entry, called once by the binary that serves it (app/model_host/main.cpp)
void register_glm();

}  // namespace saguaro::model::glm
