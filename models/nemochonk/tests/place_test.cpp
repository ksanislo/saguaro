// models/nemochonk/tests/place_test.cpp - N1.2: the family's placement, pure (nc_place.hpp): the pack's prices
// (the tiny file's tensor bytes add up, the experts per block), exec::choose's answer on the plan's topologies
// mapped to the family's stages (mangonel's 4 x T4 2+2: four stages, P2P within a pair, the host bounce across
// the sockets; mortar's one card; Paul's P40 + GTX 1080: the P40 alone), the cut by priced bytes on Nano's
// shape (every card a block, monotone, the bytes within one block of the room-weighted share, the head on the
// last), explicit cuts and their refusals, the CPU lane's groups per NUMA node, the per-stage memory.
#include "nemochonk/model/nc_place.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace nemochonk::model;
namespace ex = saguaro::exec;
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

static ex::DeviceFact card(int id, const char* name, uint64_t gib, int node, int ma, int mi) {
    ex::DeviceFact d;
    d.id = id;
    d.name = name;
    d.vram_bytes = gib << 30;
    d.numa_node = node;
    d.cc_major = ma;
    d.cc_minor = mi;
    return d;
}

static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    for (int i = 0; i < 4; ++i) t.devices.push_back(card(i, "Tesla T4", 15, i / 2, 7, 5));
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    return t;
}
static ex::TopologyFacts mortar() {
    ex::TopologyFacts t;
    t.devices.push_back(card(0, "AMD Radeon RX 9070 XT", 16, 0, 12, 1));
    return t;
}
static ex::TopologyFacts paul() {
    ex::TopologyFacts t;
    t.devices.push_back(card(0, "Tesla P40", 24, 0, 6, 1));
    t.devices.push_back(card(1, "NVIDIA GeForce GTX 1080", 8, 0, 6, 1));
    return t;
}

// Nano's shape in prices (section 3): 40 blocks, 8 DSA, 28 shortcut-MoE + 4 dense FFNs, the MTP block; BF16 dense
static NcCosts nano() {
    NcCosts c;
    c.n_trunk = 40;
    const uint64_t expert = 3342336;
    for (int b = 0; b < 40; ++b) {
        NcBlockCost bc;
        bc.block = b;
        bc.mixer = b % 5 == 4 ? 'd' : 'g';
        bc.ffn = b % 5 == 4 ? 'n' : (b % 10 == 0 ? 'd' : 'm');
        bc.dense = bc.mixer == 'g' ? 123000000ull : 57000000ull;
        if (bc.ffn == 'd') bc.dense += 150000000ull;
        if (bc.ffn == 'm') {
            bc.dense += 50000000ull + 12500000ull;
            bc.n_experts = 512;
            bc.expert_bytes = expert;
            bc.experts = expert * 512;
        }
        c.blocks.push_back(bc);
    }
    NcBlockCost m;
    m.block = 40;
    m.mtp = true;
    m.mixer = 'd';
    m.ffn = 'm';
    m.dense = 160000000ull;
    m.n_experts = 512;
    m.expert_bytes = expert;
    m.experts = expert * 512;
    c.blocks.push_back(m);
    c.head = 1610000000ull;
    c.embedding = 1610000000ull;
    return c;
}

static void prices() {
    const loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
    const NcCosts c = price(L);
    CHECK(c.n_trunk == 7 && c.blocks.size() == 8 && c.blocks.back().mtp, "tiny: %d trunk, %zu blocks", c.n_trunk,
          c.blocks.size());
    uint64_t sum = c.head + c.embedding, all = 0;
    for (const NcBlockCost& b : c.blocks) sum += b.dense + b.experts;
    for (const auto& [n, t] : L.tensors) all += tensor_bytes(*t);
    CHECK(sum == all, "the prices add up: %llu vs the file's %llu", (unsigned long long) sum, (unsigned long long) all);
    int moe = 0;
    for (const NcBlockCost& b : c.blocks)
        if (b.ffn == 'm') {
            ++moe;
            CHECK(b.n_experts == 16 && b.expert_bytes == 6528 && b.experts == 16 * 6528ull,
                  "block %d: %d experts of %llu B", b.block, b.n_experts, (unsigned long long) b.expert_bytes);
        } else {
            CHECK(b.experts == 0 && b.n_experts == 0, "block %d has no routed experts", b.block);
        }
    CHECK(moe == 4, "tiny: %d MoE blocks (3 trunk + the MTP)", moe);
}

static void check_cut(const NcPlacement& p, const NcCosts& c, const std::vector<uint64_t>& rooms, const char* tag) {
    CHECK(p.stages.front().b0 == 0 && p.stages.back().b1 == c.n_trunk, "%s: covers the trunk", tag);
    uint64_t total = c.trunk_bytes() + c.head;
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) total += b.dense + b.experts;
    double rs = 0;
    for (uint64_t r : rooms) rs += (double) r;
    uint64_t biggest = 0;
    for (const NcBlockCost& b : c.blocks) biggest = std::max<uint64_t>(biggest, b.dense + b.experts);
    for (int s = 0; s < p.n(); ++s) {
        const NcStage& st = p.stages[(size_t) s];
        CHECK(st.b1 > st.b0, "%s: stage %d has blocks", tag, s);
        if (s) CHECK(st.b0 == p.stages[(size_t) s - 1].b1, "%s: stage %d continues", tag, s);
        const NcStageNeed n = stage_need(p, c, s);
        const double share = (double) total * (double) rooms[(size_t) s] / rs;
        const double got = (double) (n.dense + n.experts);
        CHECK(std::abs(got - share) <= 2.0 * (double) biggest, "%s: stage %d holds %.2f GB, its share %.2f GB", tag, s,
              got / 1e9, share / 1e9);
    }
}

static void exec_rows() {
    const NcCosts c = nano();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    // ---- mangonel: exec's socket pairs (TP and EP off) cut one card a stage, links P2P / bounce / P2P
    {
        const ex::TopologyFacts t = mangonel();
        const ex::Plan plan = choose_plan(c, g, t);
        CHECK(std::string(plan.rule) == "socket-pairs", "mangonel's rule %s", plan.rule);
        NcPlacement p;
        const std::string why = place(c, plan, t, o, &p);
        CHECK(why.empty(), "mangonel: %s", why.c_str());
        CHECK(p.n() == 4 && p.layout == NcLayout::layer_split, "mangonel: %d stages", p.n());
        if (p.n() == 4) {
            for (int s = 0; s < 4; ++s) CHECK(p.stages[(size_t) s].dev == s, "stage %d on card %d", s, p.stages[(size_t) s].dev);
            CHECK(p.stages[0].handoff == ex::CommKind::Peer && p.stages[1].handoff == ex::CommKind::HostBounce &&
                      p.stages[2].handoff == ex::CommKind::Peer && p.stages[3].handoff == ex::CommKind::None,
                  "mangonel's hand-offs %s %s %s", ex::comm_name(p.stages[0].handoff), ex::comm_name(p.stages[1].handoff),
                  ex::comm_name(p.stages[2].handoff));
            check_cut(p, c, {15ull << 30, 15ull << 30, 15ull << 30, 15ull << 30}, "mangonel");
            CHECK(p.lane.size() == 2 && p.lane[0].node == 0 && p.lane[1].node == 1 && p.lane[0].threads == 19 &&
                      p.lane[0].stages == std::vector<int>({0, 1}) && p.lane[1].stages == std::vector<int>({2, 3}),
                  "mangonel's lane: %zu groups", p.lane.size());
            CHECK(p.stage_of_block(40) == 3 && p.dev_of_block(40) == 3 && p.head_dev() == 3, "the MTP block and the head last");
            CHECK(p.lane_node_of_stage(3) == 1, "stage 3's lane on node 1");
            std::printf("%s\n", to_string(p).c_str());
        }
    }
    // ---- mortar: one card
    {
        const ex::TopologyFacts t = mortar();
        NcPlacement p;
        const std::string why = place(c, choose_plan(c, g, t), t, NcPlaceOpts{{}, {16}, {}, {}, {}}, &p);
        CHECK(why.empty() && p.n() == 1 && p.layout == NcLayout::single && p.stages[0].b1 == 40, "mortar: %s", why.c_str());
        CHECK(p.lane.size() == 1 && p.lane[0].threads == 15, "mortar's lane");
        const NcStageNeed n = stage_need(p, c, 0);
        CHECK(n.moe_layers == 29 && n.expert_bytes == 3342336, "mortar's stage: %d MoE layers", n.moe_layers);
    }
    // ---- Paul: exec's peer tier; the family runs on the P40 alone and says so
    {
        const ex::TopologyFacts t = paul();
        const ex::Plan plan = choose_plan(c, g, t);
        CHECK(std::string(plan.rule) == "peer-tier", "Paul's rule %s", plan.rule);
        NcPlacement p;
        const std::string why = place(c, plan, t, o, &p);
        CHECK(why.empty() && p.n() == 1 && p.stages[0].dev == 0, "Paul: %s, %d stages", why.c_str(), p.n());
        bool noted = false;
        for (const std::string& s : p.notes) noted |= s.find("not used") != std::string::npos;
        CHECK(noted, "Paul's note names the unused 1080");
    }
    // ---- uneven rooms: the larger card takes more
    {
        ex::TopologyFacts t;
        t.devices = {card(0, "A", 8, -1, 7, 5), card(1, "B", 24, -1, 7, 5)};
        NcPlacement p;
        const std::string why = place(c, row_plan(NcLayout::layer_split, {0, 1}), t, NcPlaceOpts{}, &p);
        CHECK(why.empty() && p.n() == 2, "8 + 24: %s", why.c_str());
        if (p.n() == 2) {
            check_cut(p, c, {8ull << 30, 24ull << 30}, "8+24");
            CHECK(p.stages[0].handoff == ex::CommKind::HostBounce, "no P2P in the facts: the host bounce");
            CHECK(p.lane.size() == 1 && p.lane[0].node == 0, "unplaced cards: node 0's lane");
        }
    }
    // ---- explicit cuts, and the refusals
    {
        const ex::TopologyFacts t = mangonel();
        NcPlacement p;
        NcPlaceOpts eo;
        eo.cuts = {5, 20, 30};
        CHECK(place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty() && p.stages[1].b0 == 5 &&
                  p.stages[2].b0 == 20 && p.stages[3].b0 == 30,
              "explicit cuts");
        eo.cuts = {5, 5, 30};
        CHECK(!place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty(), "an empty stage refused");
        eo.cuts = {5};
        CHECK(!place(c, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, eo, &p).empty(), "a short cut refused");
        CHECK(!place(c, ex::Plan{}, t, NcPlaceOpts{}, &p).empty(), "an empty plan refused");
        NcCosts tiny = c;
        tiny.n_trunk = 3;
        CHECK(!place(tiny, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), t, NcPlaceOpts{}, &p).empty(),
              "more cards than blocks refused");
    }
    // ---- the cut on the tiny file: 4 cards over 7 blocks, every card a block
    {
        const loader::Loaded L = loader::load(nemochonk::ref::fixture("tiny-mx.blk.gguf"), "", "", "");
        const NcCosts tc = price(L);
        NcPlacement p;
        CHECK(place(tc, row_plan(NcLayout::layer_split, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p).empty() && p.n() == 4,
              "tiny over 4");
        if (p.n() == 4) check_cut(p, tc, {1, 1, 1, 1}, "tiny");
    }
}

// the host's cut by whole need (cut_by_need): the attention blocks' state at the serving shape (every fifth
// block's K/V) moves the cut where the bytes-only cut ignores it, and the cut found is the exact minimax one (a
// brute force over every monotone 4-way cut agrees on the worst card's need)
static void need_cut() {
    const NcCosts c = nano();
    std::vector<uint64_t> bal(41, 0);
    for (int b = 0; b < 40; ++b)
        if (b % 5 == 4) bal[(size_t) b] = b < 20 ? 3000000000ull : 0;   // (heavy state on the first half's attention)
    const std::vector<uint64_t> rooms(4, 0);
    const std::vector<int> by_bytes = cut_by_bytes(c, rooms), by_need = cut_by_need(c, rooms, bal);
    CHECK(by_need.size() == 3, "the need cut has 3 points");
    std::vector<double> w(40, 0);
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp) w[(size_t) b.block] = (double) (b.dense + b.experts + bal[(size_t) b.block]);
    double tail = (double) c.head;
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) tail += (double) (b.dense + b.experts);
    auto worst = [&](const std::vector<int>& cut) {
        double m = 0;
        int prev = 0;
        for (int i = 0; i < 4; ++i) {
            const int end = i < 3 ? cut[(size_t) i] : 40;
            double need = i == 3 ? tail : 0.0;
            for (int b = prev; b < end; ++b) need += w[(size_t) b];
            m = std::max(m, need);
            prev = end;
        }
        return m;
    };
    double best = 1e300;
    for (int a = 1; a < 38; ++a)
        for (int b = a + 1; b < 39; ++b)
            for (int d = b + 1; d < 40; ++d) best = std::min(best, worst({a, b, d}));
    CHECK(std::abs(worst(by_need) - best) < 2.0, "the need cut is the minimax one: %.0f vs %.0f", worst(by_need), best);
    CHECK(worst(by_need) < worst(by_bytes) - 1e9, "the state moves the cut: worst %.2f GB vs the bytes cut's %.2f GB",
          worst(by_need) / 1e9, worst(by_bytes) / 1e9);
    CHECK(by_need != by_bytes, "the cut moved");
    // through place(): the option takes the need cut, the cards and links unchanged
    const ex::TopologyFacts t = mangonel();
    NcPlaceOpts o;
    o.balance = bal;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    const std::string why = place(c, choose_plan(c, g, t), t, o, &p);
    CHECK(why.empty() && p.n() == 4, "place with the balance: %s", why.c_str());
    if (p.n() == 4)
        for (int i = 0; i < 3; ++i)
            CHECK(p.stages[(size_t) i].b1 == by_need[(size_t) i] && p.stages[(size_t) i].dev == i, "stage %d", i);
}

// the card build's split head (NcCosts::head_split): output.weight's vocab rows on every stage, the rest of the head
// and the logits tiles back on the last; the stages' sum is the head; the need cut sees each card's part
static void head_split() {
    NcCosts c = nano();
    c.head_w = 131072ull * 3264;   // (Q8_0 rows of 3072; the norm + hc_head_read stay on the last)
    c.head = c.head_w + 6000000ull;
    c.head_in = 3072;
    c.head_rows = 131072;
    c.head_type = 8;
    const ex::TopologyFacts t = mangonel();
    loader::Geometry g;
    g.dim = 3072;
    g.n_stream = 3;
    g.n_experts = 512;
    NcPlaceOpts o;
    o.cpus_per_node = {20, 20};
    NcPlacement p;
    CHECK(place(c, choose_plan(c, g, t), t, o, &p).empty() && p.n() == 4, "place unsplit");
    uint64_t sum = 0, last_one = 0;
    for (int s = 0; s < 4; ++s) sum += head_on(c, s, 4);
    last_one = stage_need(p, c, 3).dense;
    CHECK(sum == c.head && head_on(c, 0, 4) == 0, "unsplit: the head on the last card");
    CHECK(head_tiles(c, 0, 4, 32) == 0, "unsplit: no tiles");
    c.head_split = true;
    sum = 0;
    for (int s = 0; s < 4; ++s) sum += head_on(c, s, 4);
    CHECK(sum <= c.head && c.head - sum < 4096, "split: the stages hold the head (%llu of %llu)",
          (unsigned long long) sum, (unsigned long long) c.head);
    CHECK(head_on(c, 0, 4) == c.head_w / 4 && head_on(c, 3, 4) == c.head_w / 4 + 6000000ull, "split: a quarter each");
    CHECK(stage_need(p, c, 3).dense == last_one - c.head_w * 3 / 4, "split: the last card's need drops by 3/4 of the head");
    CHECK(head_tiles(c, 0, 4, 32) == 32ull * 4 * (3072 + 32768) &&
              head_tiles(c, 3, 4, 32) == 32ull * 4 * (3072 + 4 * 32768), "split: the tiles, the last card's backs");
    CHECK(head_on(c, 0, 1) == c.head, "split over one stage: the whole head");
}

int main() {
    try {
        prices();
        exec_rows();
        need_cut();
        head_split();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_place_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
