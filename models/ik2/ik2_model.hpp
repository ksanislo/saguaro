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

// (ik2-joined) The conversation's last verify window (the draft_meta part, ik2_spec.hpp's DraftMeta): null where the
// conversation does not have the part - an older layout that never had a window, and none is read or written.  run()
// hands the engine the row's win_base / win_n (a call whose pos falls inside the window has its convs rolled back
// first, ik2_host.hpp's Row contract) and clears it after the call, so a width-1 step between two windows never
// leaves a stale record for the next one (NemoChonk clears its window at every begin, nc_model.cpp:1215-1216).
// run_window is the strict one: a window step fails by name without the part.
DraftMeta* window_meta(const SeqView& r);
void clear_window_meta(DraftMeta* m);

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
    int read_chunk() const override { return geo_.chunk; }
    // A read and the answers take turns of about a second (the engine binds one state a call).
    double read_turn_ms() const override { return 1000; }
    // (host-late-prompt-144) a read gives way to a request that came while it was under way: the host goes on with
    // the read that has the least left, so a short late prompt is answered after this chunk instead of waiting for the
    // whole read.  Only the host's ordering: one prefill call is one g_hchunk pass (the engine's chunk is the family's
    // read_chunk), and the engine's in_passes reads its stop flag before the first pass too (ik2_hosted_call.hpp:108),
    // so a ReadCtx::yield wired into it could end a call with done 0 - which the host reads as a cancel.  Cutting the
    // pass smaller is the engine's (the plan's "do not cut it smaller"); the host's ordering is this family's fix.
    bool reads_yield() const override { return true; }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_ = flag; }
    // (ik2-give, unit 3 step 6: the host's CardBudget rounds to slots and asks; the engine's units are larger,
    // so a request above zero gives one unit more and the answer is what was really given - the bytes mapped
    // fell / rose by.  The plan needs no new field.)
    uint64_t give_way(int dev, uint64_t bytes) override;
    uint64_t take_back(int dev, uint64_t bytes) override;
    // (ik2-pictures-144: the family's picture encoder - Ik2Tower (ik2_tower.hpp), the external reader
    // vision-glm behind the vision::Tower seat, where the config names the mmproj (cfg.mmproj); nullptr
    // without it, as the base class's.  Built at bind(), before the engine's load: a missing file is named
    // there, not at the first picture.)
    vision::Tower* tower() override;
    // (ik2-drive: the give-way table's rank 5 - the experts' RAM store gives `bytes` back, coldest first, at a quiet
    // point (the engine's thread, no step under way); what was given back is read in again at the steps' quiet points
    // (RamRefill).  0 without SAGUARO_IK2_HOST_DRIVE, as the base class's.)
    uint64_t give_ram(uint64_t bytes) override;
    bool expert_ram_noted() const override { return true; }   // (its drive store notes itself)
    int64_t expert_ram_held() const override;      // (ik2-drive) what the store holds now (the plan books it)
    uint64_t expert_cache_held() const override;   // (ik2-drive) the drive's read cache beside it

private:
    // `pics` (ik2-pictures-144): the read's pictures' rows at their positions, intersected with the rows' tokens
    // by prefill() (ik2_host.hpp's Row::pics); empty for a text read and for every decode.
    Status run(std::span<const SeqView> rows, std::span<const int32_t> tokens, sample::LogitsWindow* w,
               const std::atomic<bool>* stop, std::span<const ::ik2::host::Picture> pics = {});
    // (ik2-drive) the engine's drive source: the store's table, its miss path and its give (step 1-2)
    bool drive_source(::ik2::host::DriveSource& ds, std::string& why, mem::Ledger* ledger);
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
    bool drive_ = false;   // (ik2-drive) SAGUARO_IK2_HOST_DRIVE at the bind
    HostExperts experts_;   // filled only when the card does not hold them all; outlives the engine's thread's use of it
    std::unique_ptr<spec::ModelDrafter> lookup_;   // the prompt lookup (ik2_lookup.hpp), where cfg wants one
    std::unique_ptr<spec::ModelDrafter> spark_;    // the DSpark head's wrapper (ik2_spark.hpp), where a pack was named
    std::unique_ptr<vision::Tower> tower_;         // (ik2-pictures-144) the picture reader (ik2_tower.hpp), where cfg.mmproj names one
    const std::atomic<bool>* stop_ = nullptr;
};

}  // namespace saguaro::model::ik2
