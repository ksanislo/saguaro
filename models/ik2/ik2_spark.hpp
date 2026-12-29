// models/ik2/ik2_spark.hpp - ik2's DSpark drafter behind spec::ModelDrafter (docs/design/IK2-ON-HOST.md unit 2,
// step 3): the engine's ik2::draft (src/ik2/ik2_draft.cu - the official checkpoint's mtp block or a GGUF of it)
// through ik2_host.hpp's draft() call, named by ModelConfig::mtp_pack and loaded with the engine (Config::draft).
//
// Widths, sampling and acceptance are the HOST's: the host's DraftWidth picks the step's width, its picker accepts,
// and the wrapper only supplies proposals - the drafter's best tokens after the anchor, no noise (a sampled request's
// draws are the host's; the host verifies drafts as point masses, its q of 1.0 standing). A drafter error never ends
// an answer: propose() fails, and the host's loop decodes without drafts (runtime/sched's host_loop.cpp's refusal
// path). The drafter's context is one cache in the engine (the engine's rule since the CLI: a drafter's state is one
// conversation's), so a row the engine cannot draft for now gets no drafts (n = 0) - never an error.
#pragma once

#include "saguaro/model/model.hpp"
#include "src/ik2/ik2_host.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

class SparkDrafter final : public spec::ModelDrafter {
public:
    DraftKind kind() const override { return DraftKind::dspark; }
    // The DSpark block drafts 7 (ik2_draft.hpp's kBlock - 1); the family's verify window takes kWindowMax tokens at
    // most (run_window refuses a wider step), so the most is the window's - the two are the same 7, and the window's
    // is the one that must hold (a suffix drafter's wider reach would drive decode() into a refusal mid-answer).
    int max_drafts() const override { return ::ik2::host::kWindowMax - 1; }
    // Measured on a T4: always 7 took 62-88 ms a step against ~25 for one token, 23-35 tok/s with ~1.3 drafts kept.
    bool width_by_cost() const override { return true; }

    // The host's loop thread only (the model's other calls are; ik2 keeps one lane).
    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (out.tokens.size() < reqs.size() * (size_t) out.stride || out.n.size() < reqs.size())
            return Status::fail("ik2: the draft output's buffers are smaller than the requests");
        if (reqs.empty()) return {};
#ifdef IK2_MODEL_ENGINE
        std::vector<::ik2::host::DraftRow> rows(reqs.size());
        for (size_t i = 0; i < reqs.size(); ++i) {
            rows[i].conv = reqs[i].row.conv;
            rows[i].anchor = reqs[i].anchor;
            rows[i].pos = reqs[i].row.pos;
            rows[i].max_drafts = std::min(reqs[i].max_drafts, max_drafts());
        }
        std::vector<int> n(reqs.size(), 0);
        std::string err;
        if (!::ik2::host::draft(rows, out.tokens.data(), out.stride, n.data(), err))
            return Status::fail("ik2: " + err);   // (the host's refusal path: the answer goes on without drafts)
        for (size_t i = 0; i < reqs.size(); ++i) out.n[i] = n[i];
        return {};
#else
        (void) reqs;
        (void) out;
        return Status::fail("ik2: this build has no Inkling 2 kernels (it needs CUDA or HIP; the Metal engine is a later unit)");
#endif
    }
};

}  // namespace saguaro::model::ik2