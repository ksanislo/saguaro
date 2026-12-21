// models/nemochonk/tests/model_place_fake_test.cpp - N1.2: the Model under a placement on gpu::fake (1 and 4 fake
// cards; the host kernels run on the fake's device memory, which is host memory underneath - so the layer walk,
// the stage hand-offs, the per-card uploads and the parts' cards are the real code, the arithmetic the CPU
// backend's).  Every placement's logits equal the single-card run's bit for bit (the layer split moves bytes, it
// computes nothing differently): a read with every position's logits, token-by-token decode, a 2-wide verify
// step with a rejected draft, two conversations in one step, the MTP draft chain.  Plus: each card holds its
// stage's weights and its blocks' parts (the fake's per-card free figure), the hand-offs carried the streams, a
// conversation whose parts sit on the wrong card is refused by name, a step's ScratchView carved in place, a
// step past the planned scratch refused (no growth on the step's path).
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace ex = saguaro::exec;
namespace fake = maya::gpu::fake;
namespace loader = nemochonk::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static uint64_t used(int dev) {
    size_t f = 0, t = 0;
    fake::mem_get_info(&f, &t, dev);
    return (uint64_t) (t - f);
}

static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    for (int i = 0; i < 4; ++i) {
        ex::DeviceFact d;
        d.id = i;
        d.name = "Tesla T4";
        d.vram_bytes = 15ull << 30;
        d.numa_node = i / 2;
        d.cc_major = 7;
        d.cc_minor = 5;
        t.devices.push_back(d);
    }
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    return t;
}

struct Out {
    std::vector<float> read, dec, verify, two, draft;
    std::vector<int32_t> drafted;
};

static sm::Status step(NcModel& m, const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                       std::vector<float>& lg, const sm::ScratchView& sv = {}) {
    const int V = (int) m.geo().V;
    lg.assign(rows.size() * (size_t) width * V, 0.0f);
    sm::HandleSet hs;
    sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks), sm::StepShape{(int) rows.size(), width},
               sv, hs};
    sm::StepOut out;
    out.logits.rows = lg.data();
    out.logits.n_rows = (int) rows.size();
    out.logits.width = width;
    out.logits.vocab = V;
    return m.decode(s, out);
}

static sm::SeqView at(const PartArena& a, uint64_t id, int64_t pos) {
    sm::SeqView v;
    v.conv = id;
    v.pos = pos;
    v.kv = a.kv();
    return v;
}

// the conversation script every placement runs
static Out script(NcModel& m, const std::vector<int32_t>& tok, const char* tag, const sm::ScratchView& sv = {}) {
    Out o;
    const int T = (int) tok.size(), P = T / 2, V = (int) m.geo().V;
    PartArena a, b;
    a.alloc(m.layout(), 64, m.part_devs());
    b.alloc(m.layout(), 64, m.part_devs());
    sm::Status st = m.prefill_logits(at(a, 1, 0), std::span<const int32_t>(tok.data(), (size_t) P), o.read);
    CHECK(st.ok, "%s: read: %s", tag, st.message.c_str());
    std::vector<float> lg;
    for (int t = P; t < T - 4 && st.ok; ++t) {
        st = step(m, {at(a, 1, t)}, {tok[(size_t) t]}, 1, lg, sv);
        CHECK(st.ok, "%s: decode %d: %s", tag, t, st.message.c_str());
        o.dec.insert(o.dec.end(), lg.begin(), lg.end());
    }
    // a 2-wide verify step whose second token is rejected, then the next step from inside the window
    const int64_t p = T - 4;
    st = step(m, {at(a, 1, p)}, {tok[(size_t) p], 7}, 2, lg, sv);
    CHECK(st.ok, "%s: verify: %s", tag, st.message.c_str());
    o.verify = lg;
    st = step(m, {at(a, 1, p + 1)}, {tok[(size_t) p + 1]}, 1, lg, sv);
    CHECK(st.ok, "%s: after the rollback: %s", tag, st.message.c_str());
    o.verify.insert(o.verify.end(), lg.begin(), lg.end());
    // two conversations in one step at different depths
    std::vector<float> rb;
    st = m.prefill_logits(at(b, 2, 0), std::span<const int32_t>(tok.data(), 5), rb);
    CHECK(st.ok, "%s: second read", tag);
    st = step(m, {at(a, 1, p + 2), at(b, 2, 5)}, {tok[(size_t) p + 2], tok[5]}, 1, lg, sv);
    CHECK(st.ok, "%s: two rows: %s", tag, st.message.c_str());
    o.two = lg;
    // the MTP draft chain
    if (m.drafter()) {
        std::vector<float> q;
        st = m.draft(at(a, 1, p + 3), tok[(size_t) p + 3], 2, o.drafted, &q, &o.draft);
        CHECK(st.ok && o.draft.size() == 2 * (size_t) V, "%s: draft: %s", tag, st.message.c_str());
    }
    return o;
}

static bool same(const Out& a, const Out& b) {
    return a.read == b.read && a.dec == b.dec && a.verify == b.verify && a.two == b.two && a.draft == b.draft &&
           a.drafted == b.drafted;
}

int main() {
    try {
        fake::Config fc;
        fc.device_count = 4;
        fc.vram_bytes = 1ull << 30;
        fc.numa_nodes = 2;
        fake::configure(fc);
        const nemochonk::ref::Golden g(nemochonk::ref::fixture("tiny-mx.ncg"));
        const std::vector<int32_t> tok = g.tokens();
        sm::ModelConfig cfg;
        cfg.pack = nemochonk::ref::fixture("tiny-mx.blk.gguf");
        const loader::Loaded L = loader::load(cfg.pack, "", "", "");
        const NcCosts costs = price(L);

        // ---- the reference: one card (card 0)
        Out ref;
        {
            NcModel m(cfg);
            CHECK(m.bind({}).ok, "single: bind");
            CHECK(m.placement().n() == 1 && m.placement().stages[0].dev == 0, "the default placement is card 0");
            CHECK(used(0) > 0 && used(1) == 0 && used(2) == 0 && used(3) == 0, "single: only card 0 holds bytes");
            ref = script(m, tok, "single");
            CHECK(!ref.read.empty() && !ref.dec.empty() && !ref.draft.empty(), "the reference ran");
            // a step's ScratchView carved in place: the same bits
            void* sp = nullptr;
            const uint64_t need = m.stage_scratch_bytes(0);
            CHECK(fake::malloc_device(&sp, need, 0) == 0, "the step's scratch");
            sm::ScratchView sv;
            sv.ptr = sp;
            sv.bytes = need;
            sv.dev = 0;
            const Out o = script(m, tok, "single+view", sv);
            CHECK(same(o, ref), "a step's ScratchView: the same logits");
            fake::free_device(sp);
        }
        for (int d = 0; d < 4; ++d) CHECK(used(d) == 0, "card %d empty after the model left", d);

        // ---- one card, not card 0
        {
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::single, {2}), mangonel(), NcPlaceOpts{}, &p).empty(), "card 2 placement");
            NcModel m(cfg, NcOptions{}, &p);
            CHECK(m.bind({}).ok, "card 2: bind");
            CHECK(used(2) > 0 && used(0) == 0, "card 2 holds the weights");
            const Out o = script(m, tok, "card2");
            CHECK(same(o, ref), "card 2: the single-card logits");
        }

        // ---- mangonel's plan: four stages, P2P / host bounce / P2P
        {
            loader::Geometry geo = L.geo;
            const ex::Plan plan = choose_plan(costs, geo, mangonel());
            NcPlacement p;
            const std::string why = place(costs, plan, mangonel(), NcPlaceOpts{{}, {20, 20}, {}}, &p);
            CHECK(why.empty() && p.n() == 4, "4 stages: %s", why.c_str());
            std::printf("%s\n", to_string(p).c_str());
            NcModel m(cfg, NcOptions{}, &p);
            const sm::Status st = m.bind({});
            CHECK(st.ok, "4 cards: bind: %s", st.message.c_str());
            const std::vector<uint64_t> sw = m.stage_weight_bytes();
            uint64_t sum = 0;
            for (int s = 0; s < 4; ++s) {
                CHECK(sw[(size_t) s] > 0, "stage %d holds weights", s);
                CHECK(used(s) >= sw[(size_t) s] + m.stage_scratch_bytes(s), "card %d holds its stage's weights + scratch", s);
                sum += sw[(size_t) s];
            }
            CHECK(sum == m.weight_device_bytes(), "the stages' weights add up");
            // the parts: each on its block's card
            PartArena a;
            a.alloc(m.layout(), 64, m.part_devs());
            const sm::KvView kv = a.kv();
            for (size_t i = 0; i < m.layout().parts.size(); ++i) {
                const PartDesc& d = m.layout().parts[i];
                if (d.tier == sm::Tier::host) continue;
                const int want = d.block >= 0 ? p.dev_of_block(d.block) : p.head_dev();
                CHECK(kv.parts[i].vram.dev == want, "part %s on card %d, wants %d", d.name.c_str(), kv.parts[i].vram.dev, want);
            }
            const Out o = script(m, tok, "4 cards");
            CHECK(same(o, ref), "4 cards: the single-card logits bit for bit");
            CHECK(m.handoff_bytes() > 0, "the hand-offs carried the streams");
            // a conversation whose parts sit on card 0 only is refused by name
            PartArena wrong;
            wrong.alloc(m.layout(), 64);
            std::vector<float> lg;
            const sm::Status sw0 = m.prefill_logits(at(wrong, 9, 0), std::span<const int32_t>(tok.data(), 3), lg);
            CHECK(!sw0.ok && sw0.message.find("is on card") != std::string::npos, "wrong cards refused: %s",
                  sw0.message.c_str());
        }

        // ---- two cards with an explicit cut over the host bounce (no P2P in the facts)
        {
            ex::TopologyFacts t = mangonel();
            t.links.p2p_gbs.clear();
            NcPlacement p;
            NcPlaceOpts o;
            o.cuts = {3};
            CHECK(place(costs, row_plan(NcLayout::layer_split, {1, 3}), t, o, &p).empty() && p.n() == 2 &&
                      p.stages[0].handoff == ex::CommKind::HostBounce,
                  "2 cards over the bounce");
            NcModel m(cfg, NcOptions{}, &p);
            CHECK(m.bind({}).ok, "2 cards: bind");
            const Out r = script(m, tok, "2 cards bounce");
            CHECK(same(r, ref), "2 cards over the host bounce: the single-card logits");
            CHECK(used(0) == 0 && used(2) == 0, "cards 0 and 2 unused");
        }

        // ---- the exec plan handed to bind (no family placement): its cards in stage order
        {
            ex::Plan plan = row_plan(NcLayout::layer_split, {0, 1, 2});
            NcModel m(cfg);
            sm::Model::BindInput in;
            in.exec = &plan;
            CHECK(m.bind(in).ok && m.placement().n() == 3, "bind from exec's plan: %d stages", m.placement().n());
            const Out r = script(m, tok, "exec plan");
            CHECK(same(r, ref), "exec's plan: the single-card logits");
        }

        // ---- a step past the planned scratch is refused, never grown
        {
            NcOptions o;
            o.max_rows = 1;
            NcModel m(cfg, o);
            CHECK(m.bind({}).ok, "max_rows 1: bind");
            PartArena a, b;
            a.alloc(m.layout(), 64, m.part_devs());
            b.alloc(m.layout(), 64, m.part_devs());
            std::vector<float> lg;
            const sm::Status s1 = step(m, {at(a, 1, 0), at(b, 2, 0)}, {tok[0], tok[1]}, 1, lg);
            CHECK(!s1.ok && s1.message.find("scratch") != std::string::npos, "two rows past a 1-row plan: %s",
                  s1.message.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_model_place_fake_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
