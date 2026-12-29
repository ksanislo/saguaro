// models/ik2/tests/ik2_lookup_test.cpp - the family's drafters (ik2-draft-144's steps 2 / 3): the prompt lookup's
// proposals over the runtime's SuffixDrafter - one index a conversation, synced to the host's text every round -
// the DSpark wrapper's shape and its refusals without the engine, and the model's drafter() wiring. No GPU.
#include "../../../tests/ik2_synth_model.hpp"

#include "ik2/ik2_lookup.hpp"
#include "ik2/ik2_model.hpp"
#include "ik2/ik2_spark.hpp"

#include <cstdio>
#include <filesystem>
#include <vector>
#include <unistd.h>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what);
}

// one conversation's round the way the host's loop asks it: `text` is what the store has fed (the prompt then
// every accepted token), `anchor` the last sampled token, `max_drafts` the room the step leaves
static Status one_round(fam::LookupDrafter& d, uint64_t conv, std::span<const int32_t> text, int32_t anchor, int max_drafts,
                    std::vector<int32_t>& tok, std::vector<int>& n, int stride = 8) {
    tok.assign((size_t) stride, -1);
    n.assign(1, -1);
    spec::DraftReq q;
    q.row.conv = conv;
    q.anchor = anchor;
    q.max_drafts = max_drafts;
    q.text = text.first(text.size() - 1);   // (as the host gives it: the tokens before the anchor)
    expect(text.back() == anchor, "the text here ends with the anchor");
    q.request = conv;
    spec::DraftOut out{tok, {}, n, stride, nullptr};
    return d.propose(std::span<const spec::DraftReq>(&q, 1), out);
}

static void check_lookup() {
    fam::LookupDrafter d(7, 4096);
    expect(d.kind() == DraftKind::lookup, "the prompt lookup's kind is lookup");
    expect(d.max_drafts() == 7, "the family's most: the verify window's 8 tokens less the anchor");

    // a repeated tail: the tokens after the earlier 1,2,3 are the drafts (the continuation runs on past them)
    const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3};
    std::vector<int32_t> tok;
    std::vector<int> n;
    expect(one_round(d, 1, hist, 3, 7, tok, n).ok, "a round is ok");
    expect(n[0] == 7 && tok[0] == 4 && tok[6] == 2, "the drafts are the earlier occurrence's continuation");

    // the room of the request caps the proposals
    expect(one_round(d, 2, hist, 3, 3, tok, n).ok && n[0] == 3 && tok[0] == 4, "max_drafts caps the proposals");

    // nothing repeated: no drafts, and the round is still ok (the host decodes without them)
    const std::vector<int32_t> once = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    expect(one_round(d, 3, once, 11, 7, tok, n).ok && n[0] == 0, "no match: no drafts, no error");

    // the text grows within an answer (the accepted tokens): the index extends and keeps proposing right
    std::vector<int32_t> grown = hist;
    grown.insert(grown.end(), {4, 5});
    expect(one_round(d, 1, grown, 5, 7, tok, n).ok && n[0] > 0 && tok[0] == 6, "a grown text proposes on");

    // ... and a text that is no longer an extension (a conversation restored elsewhere) resets the index
    const std::vector<int32_t> other = {9, 8, 7, 6, 5, 4, 3, 2, 1, 9, 8, 7};
    expect(one_round(d, 1, other, 7, 7, tok, n).ok && n[0] > 0 && tok[0] == 6, "a rebuilt index proposes on");

    // two conversations in one call: each its own index, neither the other's drafts
    {
        std::vector<int32_t> t(16, 0);
        std::vector<int> nn(2, -1);
        const std::vector<int32_t> a = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3}, b = {11, 12, 13, 14, 15, 16, 17, 18, 11, 12, 13};
        spec::DraftReq q[2];
        q[0].row.conv = 10, q[0].anchor = 3, q[0].max_drafts = 7, q[0].text = std::span<const int32_t>(a).first(a.size() - 1);
        q[1].row.conv = 11, q[1].anchor = 13, q[1].max_drafts = 7, q[1].text = std::span<const int32_t>(b).first(b.size() - 1);
        spec::DraftOut out{t, {}, nn, 8, nullptr};
        expect(d.propose(std::span<const spec::DraftReq>(q, 2), out).ok, "two conversations in one call");
        expect(nn[0] == 7 && t[0] == 4 && nn[1] == 7 && t[8] == 14, "each conversation's own continuation");
    }

    // the output's buffers: smaller than the requests, refused by name
    {
        std::vector<int32_t> few(4, 0);
        std::vector<int> nn(1, 0);
        spec::DraftReq q;
        q.row.conv = 1, q.max_drafts = 7, q.text = hist;
        spec::DraftOut out{few, {}, nn, 8, nullptr};
        expect(!d.propose(std::span<const spec::DraftReq>(&q, 1), out).ok, "a small token buffer is refused");
        std::vector<int32_t> t(8, 0);
        spec::DraftOut out2{t, {}, {}, 8, nullptr};
        expect(!d.propose(std::span<const spec::DraftReq>(&q, 1), out2).ok, "a small n buffer is refused");
    }

    // past the entry cap the least recently asked conversation's index goes; coming back it rebuilds right
    for (uint64_t c = 100; c < 200; ++c)
        expect(one_round(d, c, hist, 3, 7, tok, n).ok, "a round per conversation");
    expect(one_round(d, 1, hist, 3, 7, tok, n).ok && n[0] == 7 && tok[0] == 4, "an evicted conversation rebuilds");
}

static void check_spark() {
    fam::SparkDrafter d;
    expect(d.kind() == DraftKind::dspark, "the DSpark wrapper's kind is dspark");
    expect(d.max_drafts() == 7, "the DSpark wrapper's most is the block's 7 (the window's room)");
    // a propose without the engine: refused, never a crash - the host's refusal path decodes without drafts
    std::vector<int32_t> tok(8, 0);
    std::vector<int> n(1, -1);
    spec::DraftReq q;
    q.row.conv = 1, q.anchor = 3, q.max_drafts = 7, q.row.pos = 10;
    spec::DraftOut out{tok, {}, n, 8, nullptr};
    const Status st = d.propose(std::span<const spec::DraftReq>(&q, 1), out);
#ifdef IK2_MODEL_ENGINE
    expect(!st.ok, "a propose before the engine's load is refused");
#else
    expect(!st.ok && st.message.find("no Inkling 2 kernels") != std::string::npos, "a CPU build's propose refuses by name");
#endif
    std::vector<int32_t> few(4, 0);
    spec::DraftOut out2{few, {}, n, 8, nullptr};
    expect(!d.propose(std::span<const spec::DraftReq>(&q, 1), out2).ok, "a small token buffer is refused");
}

static void check_wiring(const std::string& path) {
    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    fam::register_ik2();
    const Family* f = find_family("ik2");
    auto m = f->factory(cfg);
    expect(m->drafter() != nullptr, "the family has a drafter (ModelConfig::drafter on)");
    if (m->drafter()) {
        expect(m->drafter()->kind() == DraftKind::lookup, "the wired drafter is the prompt lookup");
        expect(m->drafter()->max_drafts() == 7, "the wired drafter's most is the window's");
        // the wired drafter proposes like the standalone one: the same text, the same drafts
        const std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3};
        std::vector<int32_t> tok;
        std::vector<int> n;
        fam::LookupDrafter alone(7, 4096);
        expect(one_round(alone, 1, hist, 3, 7, tok, n).ok, "the standalone round");
        std::vector<int32_t> t2(8, -1);
        std::vector<int> n2(1, -1);
        spec::DraftReq q;
        q.row.conv = 1, q.anchor = 3, q.max_drafts = 7, q.text = std::span<const int32_t>(hist).first(hist.size() - 1);
        spec::DraftOut out{t2, {}, n2, 8, nullptr};
        expect(m->drafter()->propose(std::span<const spec::DraftReq>(&q, 1), out).ok && n2[0] == n[0] &&
                   std::equal(tok.begin(), tok.begin() + n[0], t2.begin()),
               "the wired drafter proposes the standalone's tokens");
    }
    cfg.drafter = false;
    expect(f->factory(cfg)->drafter() == nullptr, "drafter off: no drafter");
    // the DSpark pack named: the family declares the kind (describe), and on a CPU build the lookup still serves
    // (the DSpark wrapper needs the engine's load, which a CPU build refuses)
    cfg.drafter = true;
    cfg.mtp_pack = path + ".dspark";
    const ModelSpec sd = f->describe(cfg);
    expect(sd.caps.drafts.size() == 1 && sd.caps.drafts[0] == DraftKind::dspark, "a drafter pack: the kind declared");
    auto ms = f->factory(cfg);
    expect(ms->drafter() != nullptr && ms->drafter()->kind() == DraftKind::lookup, "the CPU build's drafter is the lookup");
}

int main() {
    check_lookup();
    check_spark();
    std::string err;
    const std::string path =
        (std::filesystem::temp_directory_path() / ("ik2_lookup_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    expect(err.empty(), "the synthetic model is written");
    check_wiring(path);
    std::filesystem::remove(path);
    std::printf("ik2_lookup_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}