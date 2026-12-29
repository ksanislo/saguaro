// models/ik2/tests/ik2_spec_test.cpp - ik2-room-144: the plan's bookings under the give-way, over the synthetic model
// (tests/ik2_synth_model.hpp) and an ik2-shaped booking spec: the chunk auto_chunk takes, the expert cache's slots and
// the card's bytes left - for both cards (the P40 the auto-chunk rule was measured on and the RX 9070 XT the give-way
// was measured on), one and two chats, the give-way on and off.  No GPU.
#include "../../../app/model_host/host_plan.hpp"
#include "../../../tests/ik2_synth_model.hpp"
#include "ik2/ik2_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;
namespace app = saguaro::app;
namespace mem = saguaro::mem;

static int g_checks = 0, g_fail = 0;
#define CHECK(ok, ...) \
    do { \
        ++g_checks; \
        if (!(ok)) ++g_fail, std::fprintf(stderr, "FAIL %d: ", __LINE__), std::fprintf(stderr, __VA_ARGS__), std::fprintf(stderr, "\n"); \
    } while (0)

// The give-way's seat (SAGUARO_IK2_HOST_GIVE, on unless 0 - ik2_spec.hpp's host_give): unset for on, "0" for off.
static void give_on() { ::unsetenv("SAGUARO_IK2_HOST_GIVE"); }
static void give_off() { ::setenv("SAGUARO_IK2_HOST_GIVE", "0", 1); }

// ---- part A: the K/V the load really holds (kv_hold_bytes) -------------------------------------------------------

static void check_kv_hold(const fam::Geometry& g) {
    const int64_t ctx = 131072;   // the plan's context
    const int chunk = 4096;
    const uint64_t el = (uint64_t) std::max(1, fam::kv_value_bytes());
    const uint64_t row = (uint64_t) g.c.KV * g.c.D * el * 2;   // K and V of one visit's one row
    // Every full visit's K and V at `cells` rows and every sliding visit's ring at its full rows (the model's window
    // + the chunk's), computed a different way from the family's: g.n_full / g.n_slide are the visits by kind.
    const uint64_t full_row = (uint64_t) g.n_full * row;
    uint64_t want = (uint64_t) g.n_slide * (uint64_t) std::min<int64_t>(ctx, g.c.window + chunk) * row;
    // At the context the load's figure is the cache's - the give-off path, byte for byte.
    CHECK(fam::kv_hold_bytes(g, ctx, ctx, chunk) == fam::kv_cache_bytes(g, ctx, chunk),
          "at the context the two figures are one");
    // The load's cells: the Store's first size, what keep_now prices (ik2_model.cpp:51).
    const int64_t cells = fam::load_cells(ctx);
    CHECK(cells == 4096 && cells < ctx, "the load's cells are the Store's first size");
    want += full_row * (uint64_t) cells;
    CHECK(fam::kv_hold_bytes(g, ctx, cells, chunk) == want,
          "the K/V at the load's cells: the full visits at the cells, the rings at their rows");
    CHECK(fam::kv_hold_bytes(g, ctx, cells, chunk) < fam::kv_cache_bytes(g, ctx, chunk),
          "the load holds less than the context prices");
    // The rings stand fixed: the cells move the full visits' rows alone.
    CHECK(fam::kv_hold_bytes(g, ctx, 128, chunk) - fam::kv_hold_bytes(g, ctx, 64, chunk) == full_row * 64,
          "the cells move the full visits' rows alone");
    // The rings follow the chunk (part A: the bigger chunk's rings are in the plan either way).
    const uint64_t h4 = fam::kv_hold_bytes(g, ctx, cells, 4096), h8 = fam::kv_hold_bytes(g, ctx, cells, 8192);
    const uint64_t dring = (uint64_t) (std::min<int64_t>(ctx, g.c.window + 8192) - std::min<int64_t>(ctx, g.c.window + 4096));
    CHECK(h8 - h4 == (uint64_t) g.n_slide * dring * row, "the chunk's growth stands in the rings alone");
    CHECK(fam::ring_rows(g, ctx) == std::min<int64_t>(ctx, g.c.window + g.chunk),
          "the ring's rows are the model's window + the chunk");
}

// ---- part A: the chunk (auto_chunk), both cards, one and two chats ------------------------------------------------

// The demand auto_chunk weighs against the card (the rule's own figure, ik2_spec.hpp's auto_chunk): the weights, the
// K/V - at the context with the give-way off, at the load's cells with it on - the work buffers' growth past the base
// chunk, the other conversations' rings, the engine's reserve and its half-GiB spare.  Mirrored here (ik2_host_test's
// auto_demand, give-aware) to set a card's VRAM at a chunk's demand and check the rule's order and bounds; the byte
// figures are pinned by the K/V equalities above and the work buffers by ik2_host_test's.
static uint64_t auto_demand(const fam::Geometry& g, const ModelConfig& cfg, int64_t ctx, int c2) {
    const int64_t window = fam::window_cells(cfg, ctx);
    const int base = g.chunk;
    const uint64_t work0 = fam::work_bytes(g, ctx, 1, true, window);
    fam::Geometry gg = g;
    gg.chunk = c2;
    const uint64_t work1 = fam::work_bytes(gg, ctx, 1, true, window);
    uint64_t slide_vis = 0;
    for (int l = 0; l < g.c.n_layer; ++l)
        if (g.c.sliding[(size_t) l]) slide_vis += (l >= g.c.core0 && l < g.c.core1) ? (uint64_t) g.c.n_pass : 1;
    const uint64_t kv_row = (uint64_t) g.c.KV * g.c.D * (uint64_t) std::max(1, fam::kv_value_bytes()) * 2;
    const uint64_t others = cfg.parallel > 1 ? (uint64_t) (cfg.parallel - 1) : 0;
    const uint64_t ring1 = (uint64_t) std::min<int64_t>(ctx, g.c.window + c2) - (uint64_t) std::min<int64_t>(ctx, g.c.window + base);
    const uint64_t kv = fam::host_give() ? fam::kv_hold_bytes(g, ctx, fam::load_cells(ctx), c2)
                                         : fam::kv_cache_bytes(g, ctx, c2);
    return g.dense_bytes + g.expert_bytes + kv + fam::kReserve + (work1 - work0) + others * slide_vis * ring1 * kv_row +
           (1ull << 29);
}

static void check_auto_chunk(const fam::Geometry& g) {
    const int64_t ctx = 131072;   // the plan's context: the read that showed the parting (P40, 24.4K, --parallel 2)
    ModelConfig cfg;
    cfg.pack = "x", cfg.max_context = ctx, cfg.devices = {0};
    auto card = [&](uint64_t vram, int cc, int parallel) {
        ModelConfig c = cfg;
        c.topology.devices.resize(1);
        c.topology.devices[0].cc_major = cc;
        c.topology.devices[0].vram_bytes = vram;
        c.parallel = parallel;
        return c;
    };
    // The P40 (Pascal 6.1 - the card the engine's rule was measured on, ik2_main.cu:13215): one and two chats, the
    // give-way on and off.  With it on the K/V is priced at the load's cells, so the larger chunks fit where the
    // full context's price pushed them out - the plan's part A.
    for (int parallel : {1, 2}) {
        give_off();
        const uint64_t d4 = auto_demand(g, card(0, 6, parallel), ctx, 4096);
        const uint64_t d8 = auto_demand(g, card(0, 6, parallel), ctx, 8192);
        CHECK(d8 > d4, "the larger chunk demands more (%d chat(s))", parallel);
        give_on();
        const uint64_t n4 = auto_demand(g, card(0, 6, parallel), ctx, 4096);
        const uint64_t n8 = auto_demand(g, card(0, 6, parallel), ctx, 8192);
        CHECK(n4 < d4 && n8 < d8, "the load's K/V prices the chunks lower (%d chat(s))", parallel);
        // The card at the give-off 4096 demand, one byte short: off keeps the base chunk - the plan's regression,
        // two chats taking 2048 where the engine and --parallel 1 take 4096 - and on takes 4096 or more.
        ModelConfig c = card(d4 - 1, 6, parallel);
        give_off();
        CHECK(fam::auto_chunk(0, g, c) == 0, "give off, a byte short of the 4096 demand the base chunk stays (%d chat(s))",
              parallel);
        give_on();
        CHECK(fam::auto_chunk(0, g, c) >= 4096, "give on, the same card takes the 4096 chunk (%d chat(s))", parallel);
        // A card with room takes the largest chunk either way (the fix costs a roomy card nothing).
        ModelConfig big = card(1ull << 40, 6, parallel);
        give_off();
        CHECK(fam::auto_chunk(0, g, big) == 8192, "a card with room takes 8192, give off (%d chat(s))", parallel);
        give_on();
        CHECK(fam::auto_chunk(0, g, big) == 8192, "a card with room takes 8192, give on (%d chat(s))", parallel);
    }
    // The RX 9070 XT (16 GiB - the card the give-way was measured on): no Pascal, so the rule keeps the base chunk
    // whatever the give-way and the chats do (the gate precedes the price; the host reads no compute capability
    // there - 0 and 7+ alike keep it).
    for (int cc : {0, 7}) {
        for (int parallel : {1, 2}) {
            ModelConfig c = card(16ull << 30, cc, parallel);
            give_off();
            CHECK(fam::auto_chunk(0, g, c) == 0, "the 9070 XT keeps the base chunk, give off (cc %d, %d chat(s))", cc,
                  parallel);
            give_on();
            CHECK(fam::auto_chunk(0, g, c) == 0, "the 9070 XT keeps the base chunk, give on (cc %d, %d chat(s))", cc,
                  parallel);
        }
    }
    ModelConfig big = card(1ull << 40, 7, 2);
    give_on();
    CHECK(fam::auto_chunk(0, g, big) == 0, "the gate precedes the price: a roomy non-Pascal card keeps the base chunk");
}

// ---- part C + the flag: describe's cache slot size and cache_gives_at_load -----------------------------------------

static void check_describe(const fam::Geometry& g) {
    ModelConfig cfg;
    cfg.pack = "x", cfg.max_context = 4096, cfg.devices = {0};
    auto card = [&](int cc, uint64_t vram) {
        ModelConfig c = cfg;
        c.topology.devices.resize(1);
        c.topology.devices[0].cc_major = cc;
        c.topology.devices[0].vram_bytes = vram;
        return c;
    };
    // The P40 (6.1, 24 GiB) and the RX 9070 XT (no Pascal read, 16 GiB): the slot size and the flag follow the
    // give-way, not the card.  With it on the engine's offload pools stand in the largest expert's size (one pool,
    // ExpertCache::init's smart groups, ik2_main.cu:1812); with it off the average stays, as before.
    const uint64_t want_on = (g.expert_max + 255) / 256 * 256;
    CHECK(want_on >= g.expert_slot, "the largest expert's bytes stand at or above the average's");
    for (const auto& [cc, vram] : std::vector<std::pair<int, uint64_t>>{{6, 24ull << 30}, {0, 16ull << 30}}) {
        ModelConfig c = card(cc, vram);
        give_off();
        const DevicePlace d0 = fam::describe(g, c).placement->devices[0];
        CHECK(d0.cache_slot_bytes == g.expert_slot, "give off: a cache slot on average (cc %d)", cc);
        CHECK(!d0.cache_gives_at_load, "give off: the cache does not give way at load (cc %d)", cc);
        give_on();
        const DevicePlace d1 = fam::describe(g, c).placement->devices[0];
        CHECK(d1.cache_slot_bytes == want_on,
              "give on: ONE slot size - the largest expert's, rounded to 256 as the engine's pools are (cc %d)", cc);
        CHECK(d1.cache_gives_at_load, "give on: the card's cache gives way at load (cc %d)", cc);
        CHECK(d1.cache_slots == d0.cache_slots && d1.cache_min_slots == d0.cache_min_slots,
              "the slot counts stand (cc %d)", cc);
    }
}

// ---- the family's spec over a card with room: the cache stands full either way -------------------------------------

static void check_cache_fit_family(const fam::Geometry& g) {
    const int64_t ctx = 131072;
    ModelConfig cfg;
    cfg.pack = "x", cfg.max_context = ctx, cfg.devices = {0};
    cfg.topology.devices.resize(1);
    cfg.topology.devices[0].cc_major = 6;
    cfg.topology.devices[0].vram_bytes = 16ull << 30;
    // A card with room beside the load: every expert fits, and the cache stands full either way - part B's figure
    // changes nothing there (describe's tp == 1 block says it).  One and two chats, the give-way on and off.
    // (describe reads the give-way - the slot size and the flag - so the spec is built per give.)
    for (int chats : {1, 2}) {
        cfg.parallel = chats;
        for (const bool give : {false, true}) {
            if (give) give_on(); else give_off();
            const ModelSpec s = fam::describe(g, cfg);
            CHECK(s.placement && s.placement->devices.size() == 1, "the family places on the card (give %d)", (int) give);
            const int64_t all = s.placement->devices[0].cache_slots;
            CHECK(all == (int64_t) g.c.n_layer * g.c.E, "every expert is a cache slot (give %d)", (int) give);
            mem::ModelDemand dm;
            CHECK(app::card_demand(s, {0}, chats, 1, &dm, ctx).empty(),
                  "the demand says nothing (chats %d, give %d)", chats, (int) give);
            mem::MachineFacts f;
            f.ram_bytes = 64ull << 30;
            mem::DeviceFact df;
            df.vram_bytes = 16ull << 30;
            f.devices.push_back(df);
            app::ttm_facts(f, 0);
            mem::PlanConfig pc;
            pc.max_context = ctx;
            pc.parallel = chats;
            const mem::PlanResult r = mem::plan(f, dm, pc);
            CHECK(r.valid, "the plan holds (chats %d, give %d)", chats, (int) give);
            const auto load_state = app::load_state_bytes(s, {0}, chats, fam::load_cells(ctx));
            const app::CacheFit cfit = app::cache_fit(s, {0}, r, load_state);
            CHECK(cfit.slots[0] == all && cfit.full[0] == all, "every expert on the card (chats %d, give %d)", chats,
                  (int) give);
            CHECK(cfit.slot_bytes[0] == (give ? (g.expert_max + 255) / 256 * 256 : g.expert_slot),
                  "the slot size follows the give-way (chats %d, give %d)", chats, (int) give);
            // The host's bytes left past the must and the cache at load (host_main.cpp's state budget): the load's
            // state stands beside the cache.
            const uint64_t taken = r.devices[0].must + app::cache_bytes(cfit)[0];
            CHECK(r.devices[0].capacity > taken, "the load's state stands beside the cache (chats %d, give %d)", chats,
                  (int) give);
            // No load_state: the cache at load is the one at full length.
            const app::CacheFit bare = app::cache_fit(s, {0}, r);
            CHECK(bare.slots[0] == all && bare.full[0] == all, "no load_state: the cache stands full (chats %d, give %d)",
                  chats, (int) give);
        }
    }
}

// ---- part B: the booking at the plan's scale, an ik2-shaped spec ----------------------------------------------------

// An ik2-shaped booking spec (expert_ram_test's pattern): the family's shape at the plan's own scale - the RX 9070
// XT's load line (ref/ikhost-mortar.log: the must, the load's state, the stream stage, the cache's slots) - where the
// synthetic model's experts (a 100 KB cache against the stage's 2 MiB floor) can never be short.  The booking is the
// family's (DevicePlace::cache_gives_at_load, the transient in the must); the figures are the test's own - the plan's
// table in the REPORT carries the real ones.
struct Booking {
    ModelSpec s;
    int64_t all = 0;
    uint64_t slot_on = 0, slot_off = 0, stream = 0;
};

static Booking booking_spec(bool give) {
    Booking b;
    b.all = 3072;
    b.slot_on = 4478976;   // the largest expert's bytes, rounded to 256 - the engine's pool (4.3 MiB on the log)
    b.slot_off = 3999744;  // a cache slot on average - the plan's pre-fix figure
    b.stream = 268435456;  // the fetch stage (0.25 GiB; the log's 0.29)
    b.s.info.vocab = 1;
    b.s.placement.emplace();
    DevicePlace d;
    d.dev = 0;
    d.weight_bytes = 1342177280;   // 1.25 GiB
    d.work_bytes = 1342177280;     // 1.25 GiB
    d.scratch_bytes = 268435456;   // 0.25 GiB
    d.cache_slots = b.all;
    d.cache_min_slots = 3;
    d.cache_slot_bytes = give ? b.slot_on : b.slot_off;
    d.cache_stream_bytes = b.stream;   // the family declares no width: the whole stage, cache_fit's else branch
    d.cache_gives_at_load = give;      // the family's flag (describe sets it from host_give; check_describe pins it)
    b.s.placement->devices.push_back(d);
    StatePart kv;
    kv.name = "kv_global";
    kv.tiers = Tier::vram;
    kv.bytes_per_cell = 16384;   // the K/V a cell of a chat costs (the real model's scale)
    kv.dev = 0;
    b.s.state.push_back(kv);
    return b;
}

// cache_fit's single card, mirrored (host_plan.hpp's cache_fit): the stage booked when the card is short of every
// expert (the family declares no width: the whole stage), the slots at load past the must less the growth transient
// the give-way covers and the load's state, never below the whole need.
struct Want {
    int64_t slots = 0, full = 0;
    uint64_t stream = 0, at_load = 0;
};

static Want want_booking(const mem::PlanResult& r, int64_t all, uint64_t slot_bytes, uint64_t stream_declared,
                         const std::vector<uint64_t>& load_state, bool gives) {
    const mem::DeviceLine& l = r.devices[0];
    auto slots_in = [&](uint64_t need, uint64_t st) {
        const uint64_t room = l.capacity > need + st ? l.capacity - need - st : 0;
        return std::min<int64_t>(all, (int64_t) (room / slot_bytes));
    };
    Want w;
    w.full = slots_in(l.need, 0);
    if (w.full < all) {
        w.stream = stream_declared;
        w.full = slots_in(l.need, w.stream);
    }
    w.at_load = load_state.empty() ? l.need : l.must + load_state[0];
    if (gives && !load_state.empty()) w.at_load -= std::min(w.at_load, l.transient);
    w.at_load = std::min(w.at_load, l.need);
    w.slots = std::max(w.full, slots_in(w.at_load, w.stream));
    return w;
}

static void check_cache_fit_booking() {
    const int64_t ctx = 131072;
    const int64_t cells0 = fam::load_cells(ctx);   // the host's cells0 (host_main.cpp:591)
    constexpr uint64_t GiB = 1ull << 30;
    // The RX 9070 XT's room (the log's 15.46 GiB of 15.9, rounded to 15.5) and a 24 GiB P40's (23.5).
    const uint64_t xt = (15ull << 30) + (512ull << 20), p40 = (23ull << 30) + (512ull << 20);
    struct Result {
        mem::PlanResult r;
        app::CacheFit c;
        std::vector<uint64_t> load_state;
        Want w;
        uint64_t slot = 0, stream = 0;
        int64_t all = 0;
    };
    auto run = [&](uint64_t vram, int chats, bool give) {
        Result out;
        if (give) give_on(); else give_off();
        const Booking b = booking_spec(give);
        out.all = b.all, out.slot = give ? b.slot_on : b.slot_off, out.stream = b.stream;
        mem::ModelDemand dm;
        CHECK(app::card_demand(b.s, {0}, chats, 1, &dm, ctx).empty(), "the demand says nothing");
        mem::MachineFacts f;
        f.ram_bytes = 64ull << 30;
        mem::DeviceFact df;
        df.vram_bytes = vram;
        f.devices.push_back(df);
        app::ttm_facts(f, 0);
        mem::PlanConfig pc;
        pc.max_context = ctx;
        pc.parallel = chats;
        out.r = mem::plan(f, dm, pc);
        CHECK(out.r.valid, "the plan holds (%.1f GiB card, %d chats, give %d)", (double) vram / GiB, chats, (int) give);
        out.load_state = app::load_state_bytes(b.s, {0}, chats, cells0);
        out.c = app::cache_fit(b.s, {0}, out.r, out.load_state);
        out.w = want_booking(out.r, out.all, out.slot, out.stream, out.load_state, give);
        // The booking is cache_fit's, mirrored to the byte.
        CHECK(out.c.slots[0] == out.w.slots && out.c.full[0] == out.w.full && out.c.stream[0] == out.w.stream,
              "the booking is mirrored (%.1f GiB card, %d chats, give %d)", (double) vram / GiB, chats, (int) give);
        CHECK(out.c.slot_bytes[0] == out.slot && out.c.floor[0] == 3,
              "the slot size and the floor (%.1f GiB card, %d chats, give %d)", (double) vram / GiB, chats, (int) give);
        // No load_state: the cache at load is the one at full length.
        const app::CacheFit bare = app::cache_fit(b.s, {0}, out.r);
        CHECK(bare.slots[0] == out.w.full && bare.full[0] == out.w.full,
              "no load_state: the cache at load is the full-length one (%.1f GiB card, %d chats, give %d)",
              (double) vram / GiB, chats, (int) give);
        return out;
    };
    // The host's bytes left past the must and the cache at load (host_main.cpp's state budget, clamped at 0).
    const auto state = [](const Result& x) {
        const uint64_t taken = x.r.devices[0].must + app::cache_bytes(x.c)[0];
        return x.r.devices[0].capacity > taken ? x.r.devices[0].capacity - taken : 0;
    };
    // The RX 9070 XT's room and a 24 GiB P40's: one and two chats, the give-way on and off - the chunk's sibling
    // figures: the cache's slots and the card's bytes left.
    for (const auto& [name, vram] : std::vector<std::pair<const char*, uint64_t>>{
             {"RX 9070 XT", xt}, {"P40", p40}}) {
        for (int chats : {1, 2}) {
            const Result off = run(vram, chats, false);
            const Result on = run(vram, chats, true);
            const uint64_t bytes_off = app::cache_bytes(off.c)[0];
            const uint64_t bytes_on = app::cache_bytes(on.c)[0];
            if (vram == xt) {
                // The short card: the give-way's room.  The cache stands past the load's take, the growth's
                // transient comes back to it, and the card is fuller than the whole must beside it left.
                CHECK(bytes_on > bytes_off, "%s: the card is fuller with the give-way on (%d chats)", name, chats);
                CHECK(state(on) <= state(off), "%s: the bytes left do not grow with the give-way on (%d chats)", name,
                      chats);
                // Never below what the first chat's start needs without a give: the load's state stands in full -
                // the cache stands past the must less the transient, and the load's state beside it.
                const mem::DeviceLine& l = off.r.devices[0];
                CHECK(bytes_on + (l.must - l.transient) + off.load_state[0] <= l.capacity,
                      "%s: the cache never stands the load's take off the card (%d chats)", name, chats);
                // What comes later is taken back from the experts: the cache gives way as the chats grow.
                CHECK(on.c.slots[0] > on.c.full[0], "%s: the cache gives way as the chats grow (%d chats)", name,
                      chats);
                CHECK(off.c.slots[0] > off.c.full[0], "%s: the give-way stood before this branch too (%d chats)",
                      name, chats);
            } else {
                // The roomy card (24 GiB): every expert fits at the load either way - the cache stands full, and
                // the figure changes nothing there but the slot's size (part C: the engine's pools at the largest).
                CHECK(off.c.slots[0] == off.c.all[0] && off.c.full[0] == off.c.all[0],
                      "%s: every expert on the card at the load, give off (%d chats)", name, chats);
                CHECK(on.c.slots[0] == on.c.all[0] && on.c.full[0] == on.c.all[0],
                      "%s: every expert on the card at the load, give on (%d chats)", name, chats);
                CHECK(bytes_on > bytes_off, "%s: the pools stand in the largest expert's bytes either way (%d chats)",
                      name, chats);
                CHECK(state(on) < state(off) && state(off) > 0,
                      "%s: the bytes left shrink by the pools' size alone (%d chats)", name, chats);
            }
        }
    }
    give_on();
}

// describe() over a pack that will not read: the empty shape with the load's own words as the placement's
// note, so the host reports the error and not "reports no placement" (issue #65, #67)
static void check_bad_pack() {
    ModelConfig cfg;
    cfg.pack = (std::filesystem::temp_directory_path() / "ik2_no_such_pack.gguf").string();
    cfg.max_context = 4096, cfg.devices = {0};
    const ModelSpec s = fam::describe_config(cfg);
    CHECK(s.state.empty(), "a pack that will not read declares nothing");
    CHECK(s.placement && s.placement->layout == "none" && !s.placement->notes.empty() &&
              s.placement->notes[0].find("ik2:") != std::string::npos,
          "the load's error rides the placement's note, so the host says it and not 'reports no placement'");
}

int main() {
    ::unsetenv("SAGUARO_IK2_KV");   // the engine's loop books no FP8 rows on the fused path the host runs
    std::string err;
    const std::string path =
        (std::filesystem::temp_directory_path() / ("ik2_spec_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    CHECK(err.empty(), "the synthetic model is written");
    fam::Geometry g;
    const bool read = fam::read_geometry(path, g, err);
    CHECK(read, "the geometry reads: %s", err.c_str());
    std::filesystem::remove(path);
    if (g_fail) {
        std::printf("ik2_spec_test: %d checks, %d failed\n", g_checks, g_fail);
        return 1;
    }
    check_kv_hold(g);
    check_auto_chunk(g);
    check_describe(g);
    check_cache_fit_family(g);
    check_cache_fit_booking();
    check_bad_pack();
    ::unsetenv("SAGUARO_IK2_HOST_GIVE");
    std::printf("ik2_spec_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0;
}