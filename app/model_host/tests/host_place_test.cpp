// app/model_host/tests/host_place_test.cpp - the model host's device set on CPU over gpu::fake's cards: the families'
// placement reports (NemoChonk and Glimmer on their tiny packs, one card and several), the per-card plan the host
// checks (runtime/mem's planner over the report), a refusal by the card that does not fit, the conversation store's
// parts allocated on their own cards (the fake's per-card free figure), and a family that places nothing kept to one
// card.
#include "../host_plan.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "toy_family.hpp"

#include "glimmer/glm_model.hpp"
#include "glimmer/glm_spec.hpp"
#include "glimmer/ref/fixture.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace fake = maya::gpu::fake;
using namespace saguaro;

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

uint64_t used(int dev) {
    size_t f = 0, t = 0;
    fake::mem_get_info(&f, &t, dev);
    return (uint64_t) (t - f);
}

void shape(int cards, size_t vram) {
    fake::Config fc;
    fc.device_count = cards;
    fc.vram_bytes = vram;
    fc.numa_nodes = 2;
    fake::configure(fc);
}

// the config the host builds: the cards, the facts (mangonel's pairs: two a node, P2P inside a pair)
sm::ModelConfig config(const std::string& pack, std::vector<int> devs, mem::PartMemory& m, const std::string& layout = "") {
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.devices = devs;
    cfg.parallel = 2;
    std::vector<int> numa;
    for (int d : devs) numa.push_back(d / 2);
    cfg.topology = app::topology_of(devs, numa, {{0, 1}, {2, 3}}, true, m);
    cfg.layout = layout;
    return cfg;
}

mem::PlanResult card_plan(const sm::ModelSpec& s, const std::vector<int>& devs, mem::PartMemory& m, int64_t ctx,
                          std::string* why = nullptr) {
    mem::ModelDemand d;
    const std::string w = app::card_demand(s, devs, 2, 4, &d);
    if (why) *why = w;
    mem::PlanConfig pc;
    pc.max_context = (uint64_t) ctx;
    pc.parallel = 2;
    return mem::plan(app::card_facts(devs, m, 64ull << 30), d, pc);
}

void nemochonk_cases() {
    const std::string pack = nemochonk::ref::fixture("tiny-mx.blk.gguf");
    shape(4, 1ull << 30);
    auto m = mem::make_device_part_memory();

    // one card: the placement is the single layout on it, every device part on it (no behaviour change)
    const sm::ModelSpec one = nemochonk::model::describe(config(pack, {0}, *m));
    CHECK(one.placement && one.placement->devices.size() == 1 && one.placement->devices[0].dev == 0,
          "nemochonk one card: one device in the report");
    CHECK(one.placement && one.placement->logits_dev == 0, "nemochonk one card: logits on card 0");
    {
        sm::ModelConfig plain;
        plain.pack = pack;
        const sm::ModelSpec old = nemochonk::model::describe(plain);
        CHECK(old.state.size() == one.state.size(), "nemochonk one card: the same parts as without facts");
        for (size_t i = 0; i < one.state.size() && i < old.state.size(); ++i)
            CHECK(one.state[i].name == old.state[i].name && one.state[i].bytes_per_cell == old.state[i].bytes_per_cell &&
                      one.state[i].fixed_bytes == old.state[i].fixed_bytes,
                  "nemochonk one card: part %zu unchanged", i);
        for (const sm::StatePart& p : one.state)
            CHECK(p.dev == (p.tiers == sm::Tier::host ? -1 : 0), "nemochonk one card: %s on card %d", p.name.c_str(), p.dev);
    }

    // four cards, exec::choose: four stages, the head (and MTP) on the last, each block's parts on its stage's card
    const std::vector<int> devs{0, 1, 2, 3};
    const sm::ModelSpec four = nemochonk::model::describe(config(pack, devs, *m));
    CHECK(four.placement && four.placement->devices.size() == 4, "nemochonk four cards: four stages (%zu)",
          four.placement ? four.placement->devices.size() : 0);
    if (four.placement && four.placement->devices.size() == 4) {
        const sm::Placement& pl = *four.placement;
        std::set<int> seen;
        int prev_end = 0;
        for (const sm::DevicePlace& d : pl.devices) {
            seen.insert(d.dev);
            CHECK(d.layers.begin == prev_end && d.layers.end > d.layers.begin, "nemochonk four: stages continue");
            prev_end = d.layers.end;
            CHECK(d.weight_bytes > 0 && d.work_bytes > 0, "nemochonk four: card %d has bytes", d.dev);
            CHECK(d.numa == d.dev / 2, "nemochonk four: card %d on node %d", d.dev, d.numa);
        }
        CHECK(seen.size() == 4, "nemochonk four: four distinct cards");
        CHECK(pl.logits_dev == pl.devices.back().dev, "nemochonk four: logits on the head's card");
        std::set<int> part_cards;
        for (const sm::StatePart& p : four.state) {
            if (p.tiers == sm::Tier::host) {
                CHECK(p.dev == -1, "nemochonk four: host part %s on the host", p.name.c_str());
                continue;
            }
            part_cards.insert(p.dev);
            if (p.layers.end > p.layers.begin) {   // a block's part: on the card that runs the block
                int want = -1;
                for (const sm::DevicePlace& d : pl.devices)
                    if (p.layers.begin >= d.layers.begin && p.layers.begin < d.layers.end) want = d.dev;
                if (want < 0) want = pl.devices.back().dev;   // the MTP block's: the last stage
                CHECK(p.dev == want, "nemochonk four: %s on card %d, its block's card is %d", p.name.c_str(), p.dev, want);
            }
        }
        CHECK(part_cards.size() > 1, "nemochonk four: the parts spread over the cards");

        // the per-card plan: every line its own card's report
        std::string why;
        const mem::PlanResult ok = card_plan(four, devs, *m, 4096, &why);
        CHECK(why.empty(), "nemochonk four: the demand builds (%s)", why.c_str());
        CHECK(ok.valid && ok.devices.size() == 4, "nemochonk four: the plan fits 1 GiB cards at 4096");
        for (size_t i = 0; i < ok.devices.size() && i < 4; ++i)
            CHECK(ok.devices[i].must >= pl.devices[i].weight_bytes + pl.devices[i].work_bytes,
                  "nemochonk four: card %zu's must holds its report", i);
        CHECK(ok.devices.size() == 4 && ok.devices[3].must > ok.devices[0].must,
              "nemochonk four: the head's card carries the logits window and the head");

        // a refusal: the same report on 48 MiB cards - a card that does not hold its stage names itself
        shape(4, 48ull << 20);
        auto small = mem::make_device_part_memory();
        const mem::PlanResult bad = card_plan(four, devs, *small, 4096);
        CHECK(!bad.valid, "nemochonk four on 48 MiB cards: refused");
        const std::string r = app::refusal(bad, devs);
        CHECK(r.find("card ") != std::string::npos && r.find("needs") != std::string::npos, "the refusal names the card: %s",
              r.c_str());
        std::fprintf(stderr, "[nemochonk] the refusal: %s\n", r.c_str());

        // a placement outside the set is the host's refusal, not a plan
        std::string w2;
        mem::ModelDemand d2;
        w2 = app::card_demand(four, {0, 1}, 2, 4, &d2);
        CHECK(!w2.empty(), "a placement on cards outside --devices is refused");
    }

    // the store: every part's region on its own card (the fake's per-card bytes)
    shape(4, 1ull << 30);
    {
        auto dm = mem::make_device_part_memory();
        conv::StoreConfig sc;
        sc.initial_cells = 64;
        sc.max_cells = 4096;
        sc.part_dev = app::part_devices(four, devs);
        conv::Store store(four, *dm, sc);
        std::vector<uint64_t> before;
        for (int d = 0; d < 4; ++d) before.push_back(used(d));
        std::string err;
        conv::Record* rec = store.create(1, err);
        CHECK(rec != nullptr, "nemochonk four: a conversation's parts allocate (%s)", err.c_str());
        if (rec) {
            std::vector<uint64_t> want(4, 0);
            for (size_t i = 0; i < four.state.size(); ++i) {
                const sm::StatePart& p = four.state[i];
                const sm::PartRegion& reg = p.tiers == sm::Tier::host ? rec->views[i].host : rec->views[i].vram;
                CHECK(reg.dev == sc.part_dev[i], "part %s's region on card %d (placed %d)", p.name.c_str(), reg.dev,
                      sc.part_dev[i]);
                if (reg.dev >= 0) want[(size_t) reg.dev] += reg.bytes;
            }
            for (int d = 0; d < 4; ++d)
                CHECK(used(d) - before[(size_t) d] >= want[(size_t) d] && want[(size_t) d] > 0,
                      "card %d holds its parts (%llu of %llu)", d, (unsigned long long) (used(d) - before[(size_t) d]),
                      (unsigned long long) want[(size_t) d]);
            CHECK(store.ensure_cells(*rec, 1000, err), "the parts grow on their cards");
            for (size_t i = 0; i < four.state.size(); ++i)
                if (four.state[i].tiers != sm::Tier::host) CHECK(rec->views[i].vram.dev == sc.part_dev[i], "grown on its card");
        }
    }

    // a layout the family does not know: the report carries no card and the reason
    const sm::ModelSpec odd = nemochonk::model::describe(config(pack, devs, *m, "tp-sideways"));
    CHECK(odd.placement && odd.placement->devices.empty() && !odd.placement->notes.empty(),
          "nemochonk: an unknown layout reports no card");
    std::string w3;
    mem::ModelDemand d3;
    w3 = app::card_demand(odd, devs, 2, 4, &d3);
    CHECK(w3.find("tp-sideways") != std::string::npos, "the host's refusal carries the family's reason: %s", w3.c_str());
}

void glimmer_cases() {
    const std::string pack = glimmer::ref::fixture("tiny-glimmer.gguf");
    shape(4, 1ull << 30);
    auto m = mem::make_device_part_memory();
    const sm::ModelSpec one = sm::glimmer::describe_config(config(pack, {0}, *m));
    CHECK(one.placement && one.placement->devices.size() == 1, "glimmer one card: one device");
    CHECK(one.state.size() >= 2 && one.state[0].name == "kv_global" && one.state[0].dev == 0, "glimmer one card: the kPart* order on card 0");
    for (const std::string lay : {"layer-split", "exec"}) {
        const std::vector<int> devs{0, 1, 2, 3};
        const sm::ModelSpec s = sm::glimmer::describe_config(config(pack, devs, *m, lay));
        CHECK(s.placement && !s.placement->devices.empty(), "glimmer %s: placed (%s)", lay.c_str(),
              s.placement && !s.placement->notes.empty() ? s.placement->notes[0].c_str() : "");
        if (!s.placement || s.placement->devices.empty()) continue;
        const sm::Placement& pl = *s.placement;
        CHECK(s.state.size() >= 2 * pl.devices.size(), "glimmer %s: two parts a member", lay.c_str());
        for (size_t mi = 0; mi < pl.devices.size() && 2 * mi + 1 < s.state.size(); ++mi) {
            CHECK(s.state[2 * mi].dev == pl.devices[mi].dev && s.state[2 * mi + 1].dev == pl.devices[mi].dev,
                  "glimmer %s: member %zu's parts on card %d", lay.c_str(), mi, pl.devices[mi].dev);
            CHECK(pl.devices[mi].weight_bytes > 0, "glimmer %s: member %zu has weights", lay.c_str(), mi);
        }
        std::string why;
        const mem::PlanResult r = card_plan(s, devs, *m, 1024, &why);
        CHECK(why.empty() && r.valid, "glimmer %s: the per-card plan fits (%s)", lay.c_str(), why.c_str());
        std::fprintf(stderr, "[glimmer %s] %s: %s", lay.c_str(), pl.layout.c_str(), app::card_lines(r, devs).c_str());
    }
}

void toy_cases() {
    // a family that places nothing: its parts on the set's first card, no per-card demand (the host keeps it to one)
    sm::ModelConfig cfg;
    const sm::ModelSpec s = toy::describe(cfg);
    CHECK(!s.placement, "the toy reports no placement");
    const std::vector<int> pd = app::part_devices(s, {3});
    for (size_t i = 0; i < pd.size(); ++i)
        CHECK(pd[i] == (s.state[i].tiers == sm::Tier::host ? -1 : 3), "toy part %zu on the first card", i);
    mem::ModelDemand d;
    CHECK(!app::card_demand(s, {0, 1}, 2, 1, &d).empty(), "no placement: no per-card demand");
}

}  // namespace

int main() {
    try {
        nemochonk_cases();
        glimmer_cases();
        toy_cases();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::fprintf(stderr, "host_place_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
