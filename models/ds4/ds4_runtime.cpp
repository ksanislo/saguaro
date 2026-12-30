// models/ds4/ds4_runtime.cpp - the DS4 family's Model over today's engine (ds4_runtime.hpp).
#include "ds4_runtime.hpp"

#include "ds4/ds4_pack.hpp"
#include "ds4/ds4_room.hpp"
#include "ds4/ds4_tower.hpp"
#include "ds4_settings.hpp"
#include "ds4_model.hpp"
#include "ds4_startup.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace saguaro::model::ds4 {

struct Ds4Model::Impl {
    ModelConfig cfg;
    Pack pack;
    StateLayout lay;
    std::string why;   // the pack does not read, or its shape is not served
    ModelSpec spec;
    maya::ds4::Model engine;
    bool bound = false;
    const std::atomic<bool>* stop = nullptr;
    // (ds4-read-yield-145) the read under way's ReadCtx::yield (another request came): the engine's yield flag
    // (bind's set_yield) reads it beside `stop`, so a read gives way at a chunk of the engine's own.  Set for the
    // duration of prefill()'s feed() only (under engine_mu), null between calls.
    const std::atomic<bool>* read_yield = nullptr;
    CacheRoom room;    // of the plan's experts, what the engine left free for the conversations
    // (ds4-pictures-144 unit 6) the engine's own mutex.  The engine is single-threaded by origin: every call
    // (feed, step, seq_attach, encode_image, ...) touches the device's streams, the prompt buffers and the lend
    // state, and none of those is guarded inside.  The host's picture step runs the tower's encode on its own
    // thread beside every other row's reads and steps (runtime/sched's pic_turn/encode_loop), so encode_image
    // and prefill/decode/keep/draft would otherwise race.  Every engine call site below takes this mutex for the
    // duration of its engine section, which keeps the engine single-threaded; the seat's encoder (the tower's
    // callback) takes it too, around Model::encode_image.  No call site nests, so there is no deadlock.
    std::mutex engine_mu;
    // (ds4-pictures-144 unit 6) the seat adapter over the engine's tower, when the pack carries one and the
    // engine loaded it (bind).  The host's picture step encodes through it (Model::tower()).  Null without a
    // tower: the host serves text only.
    std::unique_ptr<Ds4Tower> tower;
    // (DS4_HOST_DRAFT, unit 4) the DSpark drafter over the engine's draft()/draft blocks, and the verify windows
    // of the last step of more than one cell a row: their tail buffers, until the host's verdict (keep()) commits
    // each one with the cells it kept.  Empty without the switch or the pack's blocks.
    std::unique_ptr<Ds4Drafter> drafter;
    int spec_windows = 0;
    std::vector<int32_t*> spec_tails;

    int engine_dev() const { return cfg.devices.empty() ? 0 : cfg.devices[0]; }

    // One card's regions of a conversation, in host_state()'s order.
    Status regions(const SeqView& row, int64_t end, maya::ds4::HostState& h, int32_t*& tail) const {
        const auto parts = row.kv.parts;
        if (parts.size() != spec.state.size())
            return Status::fail("ds4: a row of " + std::to_string(parts.size()) + " state parts, the model has " +
                                std::to_string(spec.state.size()));
        if (row.pos < 0 || end > engine.max_context())
            return Status::fail("ds4: positions " + std::to_string(row.pos) + " .. " + std::to_string(end) +
                                " are past the context of " + std::to_string(engine.max_context()));
        for (size_t i = 0; i < parts.size(); ++i) {
            const StatePart& p = spec.state[i];
            const PartRegion& r = p.tiers == Tier::host ? parts[i].host : parts[i].vram;
            if (r.base == nullptr || (p.fixed_bytes ? r.bytes < p.fixed_bytes : r.cells < end))
                return Status::fail("ds4: conversation " + std::to_string(row.conv) + "'s part " + p.name +
                                    " does not reach position " + std::to_string(end));
        }
        // (ds4-layer-split-145 F1) Multi-card: host_state_multi emits one rings part per card, each containing
        // the contiguous rings of its own layers.  Find the right rings part for each layer and calculate the
        // offset within that part.
        const bool multi_card = spec.placement && spec.placement->devices.size() > 1;
        size_t at = 0;
        if (multi_card) {
            std::vector<std::pair<uint8_t*, LayerRange>> card_rings;
            while (at < parts.size() && spec.state[at].name == "rings") {
                card_rings.push_back({(uint8_t*) parts[at].vram.base, spec.state[at].layers});
                ++at;
            }
            for (size_t i = 0; i < lay.win_at.size(); ++i) {
                uint8_t* rings_base = nullptr;
                int rings_first_layer = 0;
                for (const auto& pr : card_rings) {
                    if ((int) i >= pr.second.begin && (int) i < pr.second.end) {
                        rings_base = pr.first;
                        rings_first_layer = pr.second.begin;
                        break;
                    }
                }
                if (rings_base == nullptr)
                    return Status::fail("ds4: layer " + std::to_string(i) + " has no rings part");
                const uint64_t offset = lay.win_at[i] - lay.win_at[rings_first_layer];
                h.win.push_back(rings_base + offset);
                if (lay.comp_bytes[i]) {
                    const uint64_t kv_off = lay.kv_at[i] - lay.win_at[rings_first_layer];
                    const uint64_t score_off = lay.score_at[i] - lay.win_at[rings_first_layer];
                    h.c_kv.push_back((float*) (rings_base + kv_off));
                    h.c_score.push_back((float*) (rings_base + score_off));
                } else {
                    h.c_kv.push_back(nullptr);
                    h.c_score.push_back(nullptr);
                }
            }
        } else {
            auto* rings = (uint8_t*) parts[at++].vram.base;
            for (size_t i = 0; i < lay.win_at.size(); ++i) {
                h.win.push_back(rings + lay.win_at[i]);
                h.c_kv.push_back(lay.comp_bytes[i] ? (float*) (rings + lay.kv_at[i]) : nullptr);
                h.c_score.push_back(lay.comp_bytes[i] ? (float*) (rings + lay.score_at[i]) : nullptr);
            }
        }
        for (size_t j = 0; j < lay.sources.size(); ++j) h.ckv.push_back((uint8_t*) parts[at++].vram.base);
        for (const auto& s : lay.sources) h.ik.push_back(s.ik ? (uint8_t*) parts[at++].vram.base : nullptr);
        if (lay.tail > 0) ++at;   // (the Engram's tail: host memory, the last part before the drafter's)
        tail = lay.tail > 0 ? (int32_t*) parts[at - 1].host.base : nullptr;
        // (DS4_HOST_DRAFT, unit 4) the DSpark blocks' rings, last (host_state()'s order): one window ring a block,
        // card memory the engine points the blocks' rows at (HostState::dwin).  Their size was checked above.
        if (lay.drafter_rings > 0) {
            const uint8_t* const base = (const uint8_t*) parts[at++].vram.base;
            for (int i = 0; i < lay.drafter_rings; ++i)
                h.dwin.push_back((uint8_t*) base + (size_t) i * lay.drafter_ring_bytes);
        }
        return {};
    }
    Status attach(int slot, const SeqView& row, int64_t end, int32_t*& tail) {
        maya::ds4::HostState h;
        if (Status s = regions(row, end, h, tail); !s.ok) return s;
        std::string err;
        const int n = (int) std::min<int64_t>(lay.tail, row.pos);
        if (!engine.seq_attach(slot, h, row.pos, tail, n, err)) return Status::fail("ds4: " + err);
        return {};
    }
    Status window(const sample::LogitsWindow& w, int rows) const {
        if (w.rows == nullptr || w.n_rows < rows || w.width < 1 || w.vocab != spec.info.vocab)
            return Status::fail("ds4: the logits window (" + std::to_string(w.n_rows) + " rows of " +
                                std::to_string(w.vocab) + ") is not this step's");
        return {};
    }
};

// (DS4_HOST_DRAFT, unit 4) the DSpark drafter: the engine's draft() over a conversation's own drafter rings (the
// state's `drafter_rings` part, which seq_attach points the blocks' rows at), one conversation at a time - the
// engine's own rule for draft() ("one conversation drafts exactly as before").  The widths, the sampling and the
// acceptance are the host's (host_loop.cpp); this offers the engine's argmax chain and its confidences and nothing
// else.  The old program's draft loop (src/ds4/ds4_main.cpp) is untouched.
class Ds4Drafter final : public spec::ModelDrafter {
public:
    explicit Ds4Drafter(Ds4Model::Impl& m) : m_(m) {}
    DraftKind kind() const override { return DraftKind::dspark; }
    // The engine's block, cut to what a step of every conversation the engine serves can verify: an even share of
    // the engine's verify window per conversation (ds4_pack.hpp's draft_width - saguaro-ds4's own round takes it the
    // same way), and ModelConfig::draft cuts it further when the host was told.  0: no drafts fit, the host offers none.
    int max_drafts() const override {
        return draft_width(m_.engine.draft_block(), m_.cfg.draft, m_.engine.verify_max(), m_.engine.seq_count());
    }
    // (the host's DraftWidth weighs the width: the engine's confidences go out as the drafts' probabilities)
    bool width_by_cost() const override { return true; }
    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        Ds4Model::Impl& p = m_;
        if (!p.bound) return Status::fail("ds4: not bound");
        // (ds4-pictures-144 unit 6) the engine's mutex: a draft (seq_attach, seq_bind, draft) runs beside the
        // encoder thread's encode_image, and the engine is single-threaded by origin (Impl::engine_mu).
        std::lock_guard<std::mutex> lk(p.engine_mu);
        std::fill(out.n.begin(), out.n.end(), 0);
        const int most = max_drafts();
        for (size_t k = 0; k < reqs.size(); ++k) {
            const spec::DraftReq& q = reqs[k];
            const int want = std::min({q.max_drafts, most, out.stride});
            if (want <= 0) continue;
            maya::ds4::HostState h;
            int32_t* tail = nullptr;
            if (Status s = p.regions(q.row, q.row.pos + 1, h, tail); !s.ok) return s;
            std::string err;
            const int n = (int) std::min<int64_t>(p.lay.tail, q.row.pos);
            if (!p.engine.seq_attach((int) k, h, q.row.pos, tail, n, err)) return Status::fail("ds4: " + err);
            p.engine.seq_bind((int) k);
            std::vector<int> d;
            std::vector<float> c;
            // temperature 0: the engine's argmax chain (its own draws stay off - the host verifies point masses),
            // cut to `want`; no confidence cut of the engine's (the host's DraftWidth weighs the width instead)
            if (!p.engine.draft(q.anchor, d, c, err, 0.0f, 1.0f, 0, 0.0f, 0, 0, want, 0.0f, 0.0f, 0))
                return Status::fail("ds4: " + err);
            const int got = (int) std::min<size_t>(d.size(), (size_t) want);
            for (int j = 0; j < got; ++j) {
                out.tokens[k * (size_t) out.stride + (size_t) j] = d[(size_t) j];
                // the drafter's confidence that its draft holds: what DraftRates measures acceptance against
                // (host_loop.cpp's observe_row).  q stays a point mass where the span is empty (exact match).
                if (!out.q.empty() && k * (size_t) out.stride + (size_t) j < out.q.size() && (size_t) j < c.size())
                    out.q[k * (size_t) out.stride + (size_t) j] = c[(size_t) j];
            }
            out.n[k] = got;
        }
        return {};
    }

private:
    Ds4Model::Impl& m_;
};

Ds4Model::Ds4Model(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) {
    Impl& p = *p_;
    p.cfg = cfg;
    p.spec = describe_host(cfg);
    if (p.spec.placement && p.spec.placement->devices.empty())
        p.why = p.spec.placement->notes.empty() ? "ds4: no placement" : p.spec.placement->notes.front();
    else if (!read_pack(cfg.pack, p.pack, p.why) || !state_layout(p.pack, p.lay, p.why))
        p.why = "ds4: " + p.why;
}

Ds4Model::~Ds4Model() = default;

Status Ds4Model::bind(const BindInput& in) {
    Impl& p = *p_;
    if (!p.why.empty()) return Status::fail(p.why);
    if (p.cfg.tp > 1) return Status::fail("ds4: tensor parallelism is not on the model host yet");
    // saguaro-ds4's own start-up, at this call: the host's CUDA start is before it, so a CUDA_MODULE_LOADING set here
    // comes too late (only DS4_MODULE_WARM and DS4_READ_HELP want one, both off)
    maya::ds4::startup_env();
    maya::ds4::Options o;
    o.pack = p.cfg.pack;
    o.max_context = p.cfg.max_context > 0 ? p.cfg.max_context : p.pack.g.trained_context;
    o.gpus = p.cfg.devices.empty() ? std::vector<int>{0} : p.cfg.devices;
    o.seqs = std::max(1, p.cfg.parallel);
    // (DS4_HOST_DRAFT, unit 4) the DSpark blocks load with the drafter on: their rings ride in the state's
    // `drafter_rings` part (HostState::dwin), which state_layout() sized under the same switch, so the two agree or
    // the check below refuses.  Off without it: no blocks, no rings, no drafter (as before).
    // (ds4-pictures-144 unit 6) the vision tower loads with the pack's own declaration: read_pack sized the vision
    // facts under the engine's condition for having one (ds4_pack.hpp), so spec.vision stands as the pack declared
    // it and o.vision follows.  A tower that cannot load leaves the engine reading text (ds4_model.cu's load_vision
    // path: it warns, releases, img_tok = -1), and the seat below is not made (image_token() < 0).
    o.dspark = p.lay.drafter_rings > 0, o.lookup = false, o.vision = p.spec.vision.has_value();
    maya::ds4::startup_profile(o, nullptr);
    o.profile_readonly = true;
    maya::ds4::startup_arch_defaults();
    maya::ds4::startup_reserve(o);
    // what the host allocates on the card after this load stays free of experts: every row's fixed parts, the per-cell
    // parts at the context (the plan's figure where there is one) with the largest one's copy while it grows, and
    // the logits window (the rows and a read's own cell)
    uint64_t fixed = 0, cell = 0, widest = 0;
    for (const StatePart& s : p.spec.state) {
        if (s.tiers == Tier::host) continue;
        fixed += s.fixed_bytes, cell += s.bytes_per_cell, widest = std::max(widest, s.bytes_per_cell);
    }
    uint64_t cells = cell * (uint64_t) o.max_context;
    if (in.plan != nullptr && !in.plan->devices.empty()) cells = std::max(cells, in.plan->devices[0].guarantee);
    o.host_state = true;
    o.host_ram_bytes = p.cfg.expert_ram_bytes;
    o.host_state_bytes = (int64_t) (fixed * (uint64_t) o.seqs + cells + widest * (uint64_t) o.max_context / 2 +
                                    (uint64_t) (o.seqs + 1) * (uint64_t) p.spec.info.vocab * 4 + (128ull << 20));
    const Work w = work_of(p.pack, p.lay, o.max_context, vram_of(p.cfg), p.cfg.parallel);
    o.host_chunk = (int) w.rows;
    if (!p.cfg.cache_slots.empty() && p.cfg.cache_slots[0] >= 0)
        o.host_cache_bytes = p.cfg.cache_slots[0] * (int64_t) p.pack.expert_max;
    // (DS4_HOST_GIVE_WAY, unit 2: the take room - the plan's cache gives way between the load and the full
    // context (ModelConfig::cache_take_bytes, the host's plan sizes it); the engine's tail band is sized to it.
    // The switch is the engine's (DS4_HOST_GIVE_WAY), off until measured; 0: the take does not stand.)
    if (!p.cfg.cache_take_bytes.empty() && p.cfg.cache_take_bytes[0] > 0)
        o.host_take_bytes = p.cfg.cache_take_bytes[0];
    // (ds4-tiers-145 step 1, DS4-ON-HOST.md unit 7) the family's own settings for the experts' tiers: the RAM/SSD
    // store's three flags with the engine's own meaning (models/ds4/ds4_settings.hpp; the serve/ port writes them
    // into the config's env, serve/families/ds4.py).  Empty settings leave the engine's defaults, as before; a
    // value the engine's flag never took is refused here by name.
    {
        std::string why;
        if (!expert_settings(p.cfg, o, why)) return Status::fail("ds4: " + why);
    }
    // (ds4-layer-split-145 step 2) the layer split: the plan's per-card layer ranges as the engine's split
    // (Options::split, per-GPU layer counts; SAGUARO_DS4_SPLIT still stands over it).  One card: no split, the load's
    // own rule over each GPU's free memory, as before.  Several cards: tp 1 - each card its own group, the layer
    // split only (tensor parallelism is not on the host, above) - and the plan's counts, in the order of o.gpus.
    if (p.spec.placement && p.spec.placement->devices.size() > 1) {
        o.tp = 1;
        o.split.clear();
        for (const DevicePlace& d : p.spec.placement->devices)
            o.split.push_back(d.layers.end - d.layers.begin);
    }
    std::string err;
    if (!p.engine.load(o, err)) return Status::fail("ds4: " + err);
    // the state the host was told about is the state the engine reads
    const maya::ds4::HostLayout h = p.engine.host_layout();
    bool same = h.win_bytes == p.lay.win_bytes && h.ckv_row == p.lay.ckv_row && h.ik_row == p.lay.ik_row &&
                h.tail == p.lay.tail && h.sources.size() == p.lay.sources.size() &&
                h.drafter_rings == p.lay.drafter_rings &&
                h.drafter_ring_bytes == (size_t) p.lay.drafter_ring_bytes &&
                std::equal(h.comp_bytes.begin(), h.comp_bytes.end(), p.lay.comp_bytes.begin(), p.lay.comp_bytes.end());
    for (size_t j = 0; same && j < h.sources.size(); ++j)
        same = h.sources[j].layer == p.lay.sources[j].layer && h.sources[j].ratio == p.lay.sources[j].ratio &&
               h.sources[j].ik == p.lay.sources[j].ik;
    if (!same) return Status::fail("ds4: the engine's conversation state is not laid out as the host was told");
    // (ds4-read-yield-145) the engine's yield, on either flag: the host's stop (as before) and the read's own
    // ReadCtx::yield (Impl::read_yield, another request came).  The engine's read holds a yield until one of its
    // chunks is through (ReadYield::takes, src/ds4/ds4_read_yield.hpp), so a call that gives way always reports
    // tokens read.
    p.engine.set_yield([this] {
        return (p_->stop != nullptr && p_->stop->load(std::memory_order_relaxed)) ||
               (p_->read_yield != nullptr && p_->read_yield->load(std::memory_order_relaxed));
    });
    // (ds4-pictures-144 unit 6) the seat adapter over the engine's tower, when the pack declares one AND the
    // engine loaded it (image_token() >= 0: a tower that could not load leaves the engine reading text, its
    // load_vision path warns, releases and sets img_tok = -1 - ds4_model.cu).  The encoder is the engine's own
    // Model::encode_image, seated behind the engine's mutex (Impl::engine_mu): the host's picture step runs it on
    // its own thread beside every other row's reads and steps (runtime/sched's pic_turn/encode_loop), and the
    // engine is single-threaded by origin.  The capture is `this` (the Ds4Model), not the local Impl reference:
    // the seat outlives this call.  The plan's loan and the tower's room are the same figures (vision_room_max,
    // ds4_vision.cuh) - a drift says so, by name (as mm3's seat, models/mm3/mm3_runtime.cpp).
    if (p.spec.vision.has_value() && p.engine.image_token() >= 0) {
        Ds4SpanEncoder encode = [this](const uint8_t* rgb, int width, int height, std::vector<uint16_t>& span,
                                       std::string& err) {
            std::lock_guard<std::mutex> lk(p_->engine_mu);
            return p_->engine.encode_image(rgb, width, height, span, err);
        };
        p.tower = std::make_unique<Ds4Tower>(std::move(encode), p.engine.dim(), p.spec.vision->peak_bytes,
                                             p.spec.vision->tokens_per_picture, p.engine.vision_device());
        if (p.engine.vision_room() != p.spec.vision->peak_bytes)
            std::fprintf(stderr, "[ds4] NOTE: the vision loan planned (%llu MiB) differs from the tower's room (%llu MiB)\n",
                         (unsigned long long) (p.spec.vision->peak_bytes >> 20),
                         (unsigned long long) (p.engine.vision_room() >> 20));
    }
    // the plan's figures against the load's own (the ring's size is the measured link's: its most is what is planned)
    if (p.spec.placement && !p.spec.placement->devices.empty()) {
        const DevicePlace& d = p.spec.placement->devices[0];
        const maya::ds4::Model::HostUse u = p.engine.host_use();
        const uint64_t used = u.buffers + u.caches;
        const double mib = 1048576.0;
        std::fprintf(stderr, "[ds4] planned / loaded: weights %.1f / %.1f MiB, buffers %.1f / %.1f MiB (the ring %.1f of "
                             "them)%s; experts %.1f GiB on the card, %.1f GiB copied into RAM\n",
                     (double) d.weight_bytes / mib, (double) u.weights / mib, (double) d.work_bytes / mib, (double) used / mib,
                     (double) u.ring / mib, used > d.work_bytes + (16u << 20) ? " - MORE than planned (src/ds4/ds4_work_mem.hpp)" : "",
                     (double) u.experts / mib / 1024, (double) u.ram_experts / mib / 1024);
        if (o.host_cache_bytes >= 0) {
            const uint64_t planned = (uint64_t) std::min(p.cfg.cache_slots[0], p.pack.experts) * p.pack.expert_max;
            p.room.init(p.pack.expert_max, planned, u.experts);
            // (ds4-read-yield-145 step 2) with the give-way on the chunk is priced at the load's cells, the chats
            // growing from there into the experts' room; off, every chat stands at the whole context
            const std::string priced = host_give_way() ? "priced at the load's cells (the give-way on: the chats' "
                                                         "K/V grows from there into the experts' room)"
                                                       : "priced at every chat's whole context";
            std::fprintf(stderr, "[ds4] the plan's experts at the load %.1f GiB: %.1f GiB of it stays free for the growing "
                                 "conversations; prompt chunks of at most %d tokens, their buffers %s, %s\n",
                         (double) planned / mib / 1024, (double) p.room.left / mib / 1024, o.host_chunk,
                         w.lends ? "in expert slots" : "booked as the engine's own", priced.c_str());
        }
    }
    p.bound = true;
    // (DS4_HOST_DRAFT, unit 4) the one load line the switch asks for (ref/RULES.md): what is on, what it costs a
    // conversation, and how wide a step may be - the engine's verify window shared by the conversations it serves
    if (o.dspark) {
        p.drafter = std::make_unique<Ds4Drafter>(p);
        std::fprintf(stderr, "[ds4] the DSpark drafter is on (SAGUARO_DS4_HOST_DRAFT): %d blocks, %d tokens a step at "
                             "most (%d of them a block; the engine's verify window of %d rows shared by %d "
                             "conversations), %.1f MiB of rings a conversation; the widths, the sampling and the "
                             "acceptance are the host's\n",
                     h.drafter_rings, p.drafter->max_drafts(), p.engine.draft_block(), p.engine.verify_max(), o.seqs,
                     (double) p.lay.drafter_rings_bytes / (1 << 20));
    }
    // (ds4-pictures-144 unit 6) the one load line the pictures ask for (ref/RULES.md): whether the tower is on,
    // the loan an encode takes and the tokens a picture carries at most - the engine's own figures, as loaded.
    const std::string pics =
        p.tower ? "pictures on (the engine's tower: a loan of " + std::to_string(p.spec.vision->peak_bytes >> 20) +
                      " MiB of card during an encode, " + std::to_string(p.spec.vision->tokens_per_picture) +
                      " tokens a picture at most)"
                : "no pictures";
    std::fprintf(stderr, "[ds4] on the model host: one card, %d rows, %lld tokens of context, %.1f MiB kept for the "
                         "conversations and the logits; %s, %s\n",
                 o.seqs, (long long) o.max_context, (double) o.host_state_bytes / (1 << 20),
                 o.dspark ? "the DSpark drafter" : "no drafter", pics.c_str());
    // (host-options-audit-144 step 4) what the CPU lane runs, at the load: the routed experts the card does not hold
    // are its work (Options::cpu_threads stays 0 here - the engine's own rule, as the old program's default), and
    // with none of them off the card the lane has nothing to run; one plain line says so and why
    const maya::ds4::Model::Tiers tiers = p.engine.tiers();
    if (tiers.cpu == 0)
        std::fprintf(stderr, "[ds4] the CPU lane has no work: every routed expert is on the card\n");
    else
        std::fprintf(stderr, "[ds4] the CPU lane: %d routed experts off the card (%.1f GB), computed on the host's "
                             "cores\n",
                     tiers.cpu, tiers.cpu_blob * (double) tiers.cpu / 1e9);
    return {};
}

Status Ds4Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    Impl& p = *p_;
    if (!p.bound) return Status::fail("ds4: not bound");
    if (chunk.empty()) return Status::fail("ds4: an empty prefill chunk");
    if (ctx.logits != nullptr)
        if (Status s = p.window(*ctx.logits, 1); !s.ok) return s;
    // (ds4-pictures-144 unit 6) the read's picture rows as the engine's images: BF16 [span][dim], at each
    // picture's absolute `start` (the engine's image_row looks them up by position while the span is fed, and
    // routes with the image bias and takes no part in the Engram n-grams).  The conversion is pure (no engine),
    // so it runs before the mutex; the engine's rows are BF16 and the host's are f32 (ds4_f32_to_bf16, exact for
    // the rows the tower answered).  set_images below is unconditional - an empty set clears the last prompt's
    // pictures - so a read's chunks, and another row's reads between them, carry the right rows whichever way the
    // loop interleaves (as mm3's seat, models/mm3/mm3_runtime.cpp's seat_images).
    std::vector<maya::ds4::Image> imgs;
    imgs.reserve(ctx.pictures.size());
    const int dim = p.engine.dim();
    for (const PictureRows& q : ctx.pictures) {
        if (q.n_embd != dim)
            return Status::fail("ds4: the picture rows are " + std::to_string(q.n_embd) + "-wide, the model's " +
                                "embedding is " + std::to_string(dim) + "-wide");
        if (q.n < 1 || q.rows == nullptr) return Status::fail("ds4: a picture carries no rows");
        auto rows = std::make_shared<std::vector<uint16_t>>();
        rows->resize((size_t) q.n * (size_t) q.n_embd);
        for (size_t i = 0; i < rows->size(); ++i) (*rows)[i] = ds4_f32_to_bf16(q.rows[i]);
        imgs.push_back(maya::ds4::Image{q.pos, std::move(rows)});
    }
    // (ds4-pictures-144 unit 6) the engine's mutex: the whole engine section - seat the images, attach, bind,
    // feed, settle, tail, logits - runs beside the encoder thread's encode_image, and the engine is
    // single-threaded by origin (Impl::engine_mu).  No call site nests, so there is no deadlock.
    std::lock_guard<std::mutex> lk(p.engine_mu);
    p.engine.set_images(std::move(imgs));
    int32_t* tail = nullptr;
    if (Status s = p.attach(0, row, row.pos + (int64_t) chunk.size(), tail); !s.ok) return s;
    p.engine.seq_bind(0);
    // (ds4-read-yield-145) the read gives way at a chunk of the engine's own when another request came: the flag
    // is the read's own (ReadCtx::yield) for the length of this call - the engine polls it only inside feed()'s
    // run of chunks, and it is cleared the moment that returns, so no later call can see a pointer this one owned.
    // The engine holds a yield until one of its chunks is through (ReadYield::takes), so the call it ends on
    // always reports tokens read and the host does not take it for a cancel (host_loop.cpp read_ended).
    p.read_yield = ctx.yield;
    std::string err;
    const bool fed = p.engine.feed(chunk.data(), (int) chunk.size(), ctx.logits != nullptr ? 1 : 0, err) &&
                     p.engine.host_settle(true, err);
    p.read_yield = nullptr;
    if (!fed) return Status::fail("ds4: " + err);
    if (tail != nullptr) p.engine.seq_tail(0, tail, p.lay.tail);
    Status s;
    s.done = p.engine.fed();
    s.stopped = s.done < (int64_t) chunk.size();
    if (s.stopped || ctx.logits == nullptr) return s;
    if (!p.engine.logits_row(0, const_cast<float*>(ctx.logits->cell_at(0, 0)),
                             ctx.logits->where == sample::Where::kDevice, err))
        return Status::fail("ds4: " + err);
    return s;
}

Status Ds4Model::decode(const Step& step, StepOut& out) {
    Impl& p = *p_;
    if (!p.bound) return Status::fail("ds4: not bound");
    p.spec_windows = 0, p.spec_tails.clear();   // (a step's windows await this step's keep())
    const int W = step.shape.width;
    const int n = (int) step.rows.size();
    if (W < 1) return Status::fail("ds4: a step of " + std::to_string(W) + " cells a row");
    if (n < 1 || n > p.engine.seq_count() || step.tokens.size() < (size_t) n * (size_t) W)
        return Status::fail("ds4: a step of " + std::to_string(n) + " rows, 1 to " +
                            std::to_string(p.engine.seq_count()) + " are served");
    if (Status s = p.window(out.logits, n); !s.ok) return s;
    if (out.logits.width != W)
        return Status::fail("ds4: the logits window is " + std::to_string(out.logits.width) +
                            " cells a row, the step is " + std::to_string(W));
    // (ds4-pictures-144 unit 6) the engine's mutex: the step's engine section - attach (seq_attach), bind,
    // step/step_multi, settle, tail, logits - runs beside the encoder thread's encode_image, and the engine is
    // single-threaded by origin (Impl::engine_mu).  The checks above are pure (seq_count/verify_max are getters);
    // the lock covers every engine call below, on both the one-cell and the verify-window path.
    std::lock_guard<std::mutex> lk(p.engine_mu);
    std::vector<int> seqs((size_t) n);
    std::vector<int32_t*> tails((size_t) n, nullptr);
    for (int i = 0; i < n; ++i) {
        const SeqView& row = step.rows[(size_t) i];
        seqs[(size_t) i] = i;
        if (Status s = p.attach(i, row, row.pos + W, tails[(size_t) i]); !s.ok) return s;
    }
    std::string err;
    if (W == 1) {
        bool ok;
        if (n == 1) {   // (a lone chat: the engine's own one-token step, as saguaro-ds4 takes it)
            p.engine.seq_bind(0);
            ok = p.engine.step(step.tokens[0], true, err);
        } else {
            ok = p.engine.step_multi(seqs.data(), step.tokens.data(), n, err);
        }
        if (!ok || !p.engine.host_settle(false, err)) return Status::fail("ds4: " + err);
        for (int i = 0; i < n; ++i) {
            if (tails[(size_t) i] != nullptr) p.engine.seq_tail(i, tails[(size_t) i], p.lay.tail);
            if (!p.engine.logits_row(i, const_cast<float*>(out.logits.cell_at(i, 0)),
                                     out.logits.where == sample::Where::kDevice, err))
                return Status::fail("ds4: " + err);
        }
        return {};
    }
    // (DS4_HOST_DRAFT, unit 4) a verify window, the host's own verdict to come (keep()).  Every row's whole width
    // goes to the engine: the host repeats a row's last cell past its drafts (host_loop.cpp) and this family cannot
    // tell a repeat from a draft, so the window is the step's shape and keep() undoes what the host did not keep.
    // Causal attention leaves the rows a host reads (0 .. its accepted drafts) untouched by the repeats behind them
    // (src/ds4/ds4_model.cu's attn_multi: row t attends rows 0 .. t of its own conversation), so those logits are
    // what a window of exactly the row's cells would have given.  The rows in all must fit the engine's verify
    // window: max_drafts() keeps the host's widths inside it (an even share of it per conversation) and this refuses
    // a shape past it rather than run one the engine's backups do not cover.
    if ((int64_t) n * W > p.engine.verify_max())
        return Status::fail("ds4: a step of " + std::to_string(n) + " rows of " + std::to_string(W) +
                            " cells is past the engine's verify window of " + std::to_string(p.engine.verify_max()) +
                            " rows");
    std::vector<int> lens((size_t) n, W);
    std::vector<const int32_t*> toks((size_t) n);
    for (int i = 0; i < n; ++i) toks[(size_t) i] = step.tokens.data() + (size_t) i * (size_t) W;
    if (!p.engine.step_multi_spec(seqs.data(), toks.data(), lens.data(), n, err) ||
        !p.engine.host_settle(false, err))
        return Status::fail("ds4: " + err);
    p.spec_windows = n, p.spec_tails = tails;
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < W; ++c)
            if (!p.engine.logits_row(i * W + c, const_cast<float*>(out.logits.cell_at(i, c)),
                                     out.logits.where == sample::Where::kDevice, err))
                return Status::fail("ds4: " + err);
    return {};
}

Status Ds4Model::keep(int lane, std::span<const int> cells) {
    Impl& p = *p_;
    if (p.spec_windows <= 0) return {};   // (a step of one cell a row: what it ran is what the conversation keeps)
    if (lane != 0 || (int) cells.size() != p.spec_windows)
        return Status::fail("ds4: keep() of " + std::to_string(cells.size()) + " cells on lane " +
                            std::to_string(lane) + ", the step had " + std::to_string(p.spec_windows));
    // (ds4-pictures-144 unit 6) the engine's mutex: the verdict's engine calls (spec_commit, seq_tail) run beside
    // the encoder thread's encode_image, and the engine is single-threaded by origin (Impl::engine_mu).  This
    // only runs after a verify-window step (the DSpark drafter, DS4_HOST_DRAFT); a one-cell step's keep() returned
    // above, so without the drafter there is nothing here to serialize.
    std::lock_guard<std::mutex> lk(p.engine_mu);
    std::string err;
    for (int i = 0; i < p.spec_windows; ++i) {
        // (the host sampled and accepted from the window's logits itself, so this is the engine's rollback and
        // drafter seeding with the host's verdict: the first `cells[i]` rows are the conversation's state, the rest
        // undone, and the blocks' rings seeded with the kept rows - the next propose() drafts from what was kept)
        if (!p.engine.spec_commit(i, cells[(size_t) i], err)) return Status::fail("ds4: " + err);
        // (the Engram's look-back rides with the regions: the tail of what the host kept, not of the window)
        if (p.spec_tails[(size_t) i] != nullptr)
            p.engine.seq_tail(i, p.spec_tails[(size_t) i], p.lay.tail);
    }
    p.spec_windows = 0, p.spec_tails.clear();
    return {};
}

spec::ModelDrafter* Ds4Model::drafter() { return p_->drafter.get(); }

// (ds4-pictures-144 unit 6) the seat over the engine's tower (bind made it when the pack carries one and the
// engine loaded it); null without, so the host's picture step serves text only.
vision::Tower* Ds4Model::tower() { return p_->tower.get(); }

int Ds4Model::read_chunk() const { return p_->bound ? p_->engine.prompt_chunk() : 0; }

// (ds4-read-yield-145) a read gives way to a request that came while it was under way: the host ends its turn and
// goes on with the read that has the least left, so a short late prompt is answered after this chunk instead of
// waiting for the whole read.  Two flags end the engine's feed() at a chunk (set_yield, bind): the host's stop and
// the read's own ReadCtx::yield (prefill hands it to the engine for the length of its call).  The engine's read
// holds a yield until one of its chunks is through - Ling's `blk > 0` guard, src/ling/ling_host_seam.hpp:51, ported
// as ReadYield::takes (src/ds4/ds4_read_yield.hpp) - so a call that gives way always reports tokens read, and the
// host does not read it for the cancel it reads a done-0 stopped call as (host_loop.cpp read_ended).  Several cards
// stop at the one chunk every device reaches (the run's own halt point).  Where the host's read chunk is the
// engine's chunk - the usual case, the host asking read_chunk() - a call is one engine chunk and there is nothing
// inside it to give way at; the host's own ordering (this) is what serves that case.
bool Ds4Model::reads_yield() const { return p_->bound; }

uint64_t Ds4Model::give_way(int dev, uint64_t bytes) {
    if (dev != p_->engine_dev()) return 0;
    // (ds4-elastic-arena-145 step 3) The engine's mutex for the whole call (ds4-pictures-144 unit 6's engine_mu):
    // host_give moves the tail's granules and the driver's experts - the same memory an encode in flight borrows -
    // so the give-way waits out the engine section in flight instead of moving memory under it
    // (docs/design/DS4-ON-HOST.md's "The mutex, and the gap beside it", the gap closed).  Nothing of the seat is
    // called from inside the engine section (CacheRoom's give is bookkeeping, host_give is the engine's own), so no
    // call site nests and the wait stays bounded by that section, not a deadlock.
    std::lock_guard<std::mutex> lk(p_->engine_mu);
    // (DS4_HOST_GIVE_WAY unit 2 step 5) CacheRoom first - the room the plan left the conversations free from the
    // load, no expert moving - then the engine's experts: host_give takes the tail's granules and hands them to the
    // driver for whatever CacheRoom could not cover.  The give-way answers the first card only (unit 5 covers
    // several), and that is the engine's device 0 (it loads cfg.devices in order).  Off without the engine's take
    // (DS4_HOST_GIVE_WAY, Options::host_take_bytes): host_give answers 0 and this is the CacheRoom alone, as before.
    uint64_t moved = p_->room.give(bytes);
    if (moved < bytes) moved += p_->engine.host_give(0, bytes - moved);
    return moved;
}

uint64_t Ds4Model::take_back(int dev, uint64_t bytes) {
    if (dev != p_->engine_dev()) return 0;
    // (ds4-elastic-arena-145 step 3) The engine's mutex, as give_way's: host_take regrows the given granules and
    // moves the experts back - the same memory an encode in flight reads - so the pair serializes with it and with
    // each other.
    std::lock_guard<std::mutex> lk(p_->engine_mu);
    // (DS4_HOST_GIVE_WAY unit 2 step 5) The other way round: the engine's experts first (host_take makes the given
    // granules again and gives them back to the tail, the experts to VRAM), then CacheRoom (the room the
    // conversations hand back regrown to at most the load's).
    uint64_t taken = p_->engine.host_take(0, bytes);
    if (taken < bytes) taken += p_->room.take(bytes - taken);
    return taken;
}

int64_t Ds4Model::expert_ram_held() const { return p_->bound ? (int64_t) p_->engine.host_use().ram_experts : -1; }
void Ds4Model::set_stop_flag(const std::atomic<bool>* flag) { p_->stop = flag; }

}  // namespace saguaro::model::ds4
