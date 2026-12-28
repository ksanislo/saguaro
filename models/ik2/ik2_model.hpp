// models/ik2/ik2_model.hpp - the Inkling 2 family's Model over today's engine (src/ik2/ik2_host.hpp): its load, its
// prompt pass and its one-token step, on state the runtime owns (ik2_spec.hpp's parts).
#pragma once

#include "saguaro/model/model.hpp"
#include "src/ik2/ik2_host.hpp"

#include "ik2_experts.hpp"
#include "ik2_spec.hpp"

#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

std::unique_ptr<Model> make_model(const ModelConfig& cfg);
void register_ik2();

// A conversation's parts as the engine's visits, [member x n_visit + visit]; empty + err when a region is not where or
// as large as the declaration says. `need`: the positions the call reaches.
std::vector<::ik2::host::VisitState> visit_states(const Geometry& g, int tp, int64_t ctx, const KvView& kv, int64_t need,
                                                  std::string& err);

// Whether the RAM holds the experts where the plan's slots leave some off the card (true where they do not).
bool ram_for_experts(const ModelConfig& cfg, const Geometry& g, const ModelSpec& s, std::string& err,
                     const std::function<uint64_t()>& available = nullptr);

class Ik2Model final : public Model {
public:
    explicit Ik2Model(const ModelConfig& cfg);
    Status bind(const BindInput& in) override;
    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override;
    Status decode(const Step& step, StepOut& out) override;
    // The family's drafter (ARCH 8's spec::Drafter for the model host): the DSpark head's wrapper
    // (ik2_spark.hpp) where a drafter pack was named (ModelConfig::mtp_pack) and the engine's load took one,
    // else the prompt-lookup drafter over the runtime's SuffixDrafter (ik2_lookup.hpp); nullptr where
    // ModelConfig::drafter is off.  The host asks it only with --draft above 0, and a refusal decodes without
    // drafts - a drafter error never ends an answer.
    spec::ModelDrafter* drafter() override;
    int read_chunk() const override { return kChunk; }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_ = flag; }

private:
    Status run(std::span<const SeqView> rows, std::span<const int32_t> tokens, sample::LogitsWindow* w, const std::atomic<bool>* stop);
    // A decode step of width > 1 (a verify window: docs/design/IK2-ON-HOST.md unit 2): each row's tokens through the
    // engine's block path (ik2_host.hpp's window()), every cell's logits to the step's window, the conversation's
    // draft_meta read for its last window and written with this one's, so a partly accepted window's conv tail is
    // rolled back by the next call.
    Status run_window(const Step& step, StepOut& out);

    ModelConfig cfg_;
    Geometry geo_;
    std::string why_;   // what keeps this pack or layout off the host
    int tp_ = 1;
    int64_t ctx_ = 0;
    bool bound_ = false;
    HostExperts experts_;   // filled only when the card does not hold them all; outlives the engine's thread's use of it
    std::unique_ptr<spec::ModelDrafter> lookup_;   // the prompt lookup (ik2_lookup.hpp), where cfg wants one
    std::unique_ptr<spec::ModelDrafter> spark_;    // the DSpark head's wrapper (ik2_spark.hpp), where a pack was named
    const std::atomic<bool>* stop_ = nullptr;
};

}  // namespace saguaro::model::ik2
