// models/ling/ling_spec.hpp - Ling-3.2-air (bailingmoe3) as a family of the model host: what a GGUF's headers say, the
// state a conversation holds, what every card carries.  Host code, no device; the geometry and the file set are the
// engine's own reader (src/ling/ling_gguf.hpp).
//
// A conversation's state on the layer split's cards s (the engine's own rows; K/V "f16", its default, or "q8"):
//   mla_lat.b   per cell   MLA layer b: kv_lora FP16; q8: kv_lora INT8 and an FP16 scale per 32.  A part a layer: a growing
//                          chat then moves one layer's rows at a time, and the plan books one layer's old rows beside them
//   mla_kpe.s   per cell   one run per MLA layer of the card: n_rot FP16
//   kda.s       fixed      per KDA layer of the card: state [H, dh, dh] F32, then conv history [3, DI, d_conv - 1] F32
//   rope.<ctx>  per cell   host, only for a context past the trained one: the rope level of the position's k_pe rows
//                          (RowLevel).  Per cell and not in meta, as a rollback takes meta back but not the rows; named
//                          for the context, as the YaRN factor is context / trained context
//   meta        fixed      host: the positions the recurrent state stands at, and the conversation's M-RoPE rope
//                          delta (StateMeta; the delta is 0 for a conversation that never read a picture)
//
// With a drafter (the pack carries the MTP block, the config wants one and the head card has room for it) three more
// parts, on the block's card - the last of the split, where the engine loads it (ling-draft-144 step 1):
//   mtp_lat     per cell   the MTP block's own lat rows - one run a cell, strided by absolute position as the
//                          engine writes them (src/ling/ling_kernels.cu: lat + p * lat_row_bytes)
//   mtp_kpe     per cell   the MTP block's own k_pe rows - one run a cell, strided by absolute position the same
//                          way (k_pe + p * n_rot); the block's K/V is two parts, not one interleaved cell, because
//                          the engine indexes each as its own contiguous array (REVIEW-RESULT finding 2)
//   mtp_h       fixed      the ring of hidden rows its step reads (kMtpRing rows of n_embd floats), a chat's own
#pragma once

#include "ling_gguf.hpp"
#include "ling_expert_tier.hpp"   // (unit 3: the experts' tiers - the drive's read cache's one figure)
#include "ling_host_seam.hpp"
#include "ling_vision_host.hpp"
#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::model::ling {

inline constexpr const char* kFamily = "ling";
inline constexpr const char* kArchitecture = "bailingmoe3";
inline constexpr int kWindow = 4;          // ling::Model::kMaxWin: its buffers hold a window of four
inline constexpr int kPrefillBatch = 32;   // ling::Model::kPfBatch: experts a prompt stage buffer holds

// (ling-batch-144) The shared step's switch (ref/RULES.md: every change behind its own switch, OFF until
// measured): SAGUARO_LING_SHARED_STEP - a step of several rows runs in one forward (the engine's host_bind_rows /
// step_rows: every row's attention on its own state, every layer's expert work grouped over all the rows'
// tokens); unset or 0: the rows run one after another, as before.  The engine allocates the multi-row buffers and
// the plan books them with it on - describe and bind read the same switch in the same process.
inline bool shared_step_on() {
    const char* e = std::getenv("SAGUARO_LING_SHARED_STEP");
    return e != nullptr && e[0] != '0';
}

// (ling-batch-144 step 3) The host's turn figure for reads beside answers (Model::read_turn_ms): a read call of
// about this many milliseconds' tokens, then decoding of its own time (host_main's rule: beside_ms, decode_share
// 1, beside_least 1024).  1000: a chat beside a 43K read on two T4 23 tok/s, the read 50 s; with 0, the host's own
// share, 2.3 tok/s and 87 s (a step after a read finds the pool full of the read's experts).  The engine binds one state a call, so a read and a step cannot run at once: the family says so
// (reads_beside() stays false) and gives the host its figure.
inline double read_turn_ms_env() {
    const char* e = std::getenv("SAGUARO_LING_READ_TURN_MS");
    return e == nullptr ? 1000.0 : std::atof(e);
}
inline constexpr int kPmapRing = 8;        // ling::Model::kPfPmapRing
inline constexpr int kMtpRing = 256;       // ling::Model::MtpWeights::kRing: the hidden ring's rows

enum RowLevel : uint8_t { kPlain = 0, kYarn = 1, kMixed = 2 };   // kMixed: a call failed while it turned the rows

struct StateMeta {
    int64_t len = 0;   // positions in the KDA states (0: none; a call at 0 clears them)
    // reserved[0]: the conversation's M-RoPE rope delta (ling-pictures-144 unit 5).  A picture's span consumes
    // one text position for many image rows; the delta says where the rope counter stands beside the positions,
    // and every later chunk and step continues from it (the old program keeps it per conversation: snap.rope_delta).
    // 0: a conversation that never read a picture - plain rope.
    int64_t reserved[7] = {};
};

// The in-call hold on a conversation's meta part: bind_row() sets the sentinel (len = -1) while a call runs, and
// every exit of the call puts the conversation's own length back.  A call that writes no new trunk rows - a draft -
// puts back where the conversation stood (REVIEW-RESULT-ling-draft-144 finding 1: a sentinel left behind makes the
// same step's decode refuse the chat, and the chat dies).  The guard makes the put-back unmissable: it runs on
// every exit, a failure included.  (run() and keep() restore by hand: a call that fails half way leaves the
// sentinel standing on purpose - only a call at 0 is taken after it.)
struct MetaGuard {
    StateMeta* meta = nullptr;
    int64_t len = 0;
    ~MetaGuard() {
        if (meta) meta->len = len;
    }
};

struct LayerFacts {
    uint64_t dense = 0;   // bytes on the card, as the loader keeps them (float matrices become Q8_0)
    uint64_t slack = 0;   // the allocations' rounding
    uint64_t blob = 0;    // one routed expert (0: a dense layer)
    std::string quant;    // its gate/up/down types
};

// The MTP (drafter) block: the block next after the trunk's (blk.<n_layers>), when the pack carries one.  Priced
// as the trunk's layers are (ling-draft-144 step 1).
struct MtpFacts {
    bool present = false;      // nextn_predict_layers >= 1 and the block's tensors are in the file
    uint64_t dense = 0, slack = 0, blob = 0;
    std::string quant;
};

struct Facts {
    ::ling::Config c;
    std::string name;
    int64_t vocab = 0;
    uint64_t emb = 0, head = 0;    // token_embd; output_norm + output
    uint64_t max_blob = 0;
    std::vector<LayerFacts> layers;
    MtpFacts mtp;
};

// One allocation's rounding (host_plan.hpp's alloc_slack: whole 2 MiB pages from 1 MiB on).
inline uint64_t round_up(uint64_t b) {
    const uint64_t g = b >= (1ull << 20) ? (2ull << 20) : 512;
    return (b + g - 1) / g * g - b;
}
inline uint64_t align256(uint64_t n) { return (n + 255) & ~255ull; }

// The bytes a dense tensor takes on the card (load_layer_weights): norms, biases and convolutions F32 as they are, an
// F16 router F32, any other float matrix Q8_0 (34 bytes per 32 values), a block type as stored.
inline uint64_t dense_bytes(const maya::TensorInfo& t) {
    const bool flt = t.type == 0 || t.type == 1 || t.type == 30;
    if (!flt) return ::ling::tensor_bytes(t);
    if (t.name.find("ffn_gate_inp.") != std::string::npos) return t.type == 1 ? t.elements() * 4 : ::ling::tensor_bytes(t);
    const bool raw = t.shape.size() < 2 || t.name.find("conv1d") != std::string::npos ||
                     t.name.find("_norm.") != std::string::npos || t.name == "token_embd.weight" ||
                     t.name.find("ssm_a") != std::string::npos || t.name.find("bias") != std::string::npos;
    return raw ? ::ling::tensor_bytes(t) : t.elements() / 32 * 34;
}

// Throws (std::runtime_error) with the reason on a file the engine would refuse.
inline Facts read_facts(const std::string& path) {
    const ::ling::GgufSet g(path);
    const maya::MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != kArchitecture) throw std::runtime_error("GGUF: not a bailingmoe3 file (" + path + ")");
    Facts f;
    f.c = ::ling::parse_config(g);
    f.name = std::filesystem::path(path).filename().string();
    f.layers.resize((size_t) f.c.n_layers);
    std::vector<uint64_t> role((size_t) f.c.n_layers * 3, 0);
    std::vector<std::string> types((size_t) f.c.n_layers * 3);
    std::vector<uint64_t> mtp_role(3, 0);
    std::vector<std::string> mtp_types(3);
    bool mtp_seen = false;
    for (const maya::TensorInfo& t : g.tensors()) {
        if (t.name == "token_embd.weight") {
            if (t.shape.size() != 2) throw std::runtime_error("GGUF: unexpected token_embd shape");
            f.vocab = (int64_t) t.shape[1];
            f.emb = dense_bytes(t);
            continue;
        }
        if (t.name == "output.weight" || t.name == "output_norm.weight") {
            f.head += dense_bytes(t);
            continue;
        }
        if (t.name.rfind("blk.", 0) != 0) continue;
        const int il = std::stoi(t.name.substr(4));
        if (il < 0 || il > f.c.n_layers) continue;
        const bool mtp = il == f.c.n_layers;   // the drafter's block, next after the trunk's
        if (mtp && f.c.n_nextn < 1) continue;
        LayerFacts* l = mtp ? nullptr : &f.layers[(size_t) il];
        const char* names[3] = {"ffn_gate_exps.", "ffn_up_exps.", "ffn_down_exps."};
        int r = -1;
        for (int k = 0; k < 3; ++k)
            if (t.name.find(names[k]) != std::string::npos) r = k;
        if (r >= 0) {
            uint64_t& slot = mtp ? mtp_role[(size_t) r] : role[(size_t) il * 3 + (size_t) r];
            slot = ::ling::tensor_bytes(t) / (uint64_t) std::max(1, f.c.n_expert);
            (mtp ? mtp_types[(size_t) r] : types[(size_t) il * 3 + (size_t) r]) = t.type_name();
            continue;
        }
        const uint64_t b = dense_bytes(t);
        if (mtp) {
            mtp_seen = true;
            f.mtp.dense += b;
            f.mtp.slack += round_up(b);
        } else {
            l->dense += b;
            l->slack += round_up(b);
        }
    }
    if (f.vocab <= 0 || f.head == 0) throw std::runtime_error("GGUF: no token_embd / output tensor in " + path);
    for (int il = 0; il < f.c.n_layers; ++il) {
        LayerFacts& l = f.layers[(size_t) il];
        if (l.dense == 0) throw std::runtime_error("GGUF: no tensors for block " + std::to_string(il));
        if (il < f.c.n_dense_lead) continue;
        const uint64_t* r = &role[(size_t) il * 3];
        if (!r[0] || !r[1] || !r[2]) throw std::runtime_error("GGUF: no routed experts in block " + std::to_string(il));
        l.blob = align256(align256(align256(r[0]) + r[1]) + r[2]);   // (Layer::tr / Layer::blob)
        const std::string* q = &types[(size_t) il * 3];
        l.quant = q[0] == q[1] && q[1] == q[2] ? q[0] : q[0] + "/" + q[1] + "/" + q[2];
        f.max_blob = std::max(f.max_blob, l.blob);
    }
    if (mtp_seen && mtp_role[0] && mtp_role[1] && mtp_role[2]) {
        f.mtp.present = true;
        f.mtp.blob = align256(align256(align256(mtp_role[0]) + mtp_role[1]) + mtp_role[2]);
        f.mtp.quant = mtp_types[0] == mtp_types[1] && mtp_types[1] == mtp_types[2] ? mtp_types[0]
                                                                                    : mtp_types[0] + "/" + mtp_types[1] +
                                                                                          "/" + mtp_types[2];
        f.max_blob = std::max(f.max_blob, f.mtp.blob);
    }
    return f;
}

// ---- the layer split -----------------------------------------------------------------------------------------------

// Where every trunk layer's state lies in one conversation's regions; empty, or why a region does not serve `end` cells.
struct LayerState {
    uint8_t *lat = nullptr, *k_pe = nullptr, *state = nullptr, *conv = nullptr;
};

// Card i of n: the engine's default split (its MoE layers shared evenly, the dense lead on the first card).
inline std::vector<LayerRange> split_layers(const ::ling::Config& c, int n) {
    std::vector<LayerRange> r;
    const int moe = std::max(0, c.n_layers - c.n_dense_lead);
    for (int i = 0; i < n; ++i)
        r.push_back({i == 0 ? 0 : c.n_dense_lead + moe * i / n, c.n_dense_lead + moe * (i + 1) / n});
    return r;
}

struct StageShape {
    int kda = 0, mla = 0, moe = 0;
};
inline StageShape stage_shape(const ::ling::Config& c, LayerRange r) {
    StageShape s;
    for (int il = r.begin; il < r.end; ++il) {
        ++(c.kda[il] ? s.kda : s.mla);
        s.moe += il >= c.n_dense_lead;
    }
    return s;
}

inline uint64_t kda_state_bytes(const ::ling::Config& c) { return (uint64_t) c.n_head * c.kda_head * c.kda_head * 4; }
inline uint64_t kda_conv_bytes(const ::ling::Config& c) { return 3ull * c.d_inner() * (c.d_conv - 1) * 4; }
inline uint64_t kda_layer_bytes(const ::ling::Config& c) { return align256(kda_state_bytes(c)) + align256(kda_conv_bytes(c)); }

inline uint64_t lat_row_bytes(const ::ling::Config& c, bool q8) {
    return q8 ? (uint64_t) c.kv_lora + (uint64_t) (c.kv_lora / 32) * 2 : (uint64_t) c.kv_lora * 2;
}

// The drafter's own buffers on the block's card (ling::Model's MtpWeights): the embedding row it builds, the two
// quantised halves of it, the row it hands the output head and the small ones.  The ring of hidden rows is NOT here:
// it is the conversation's own state part (mtp_h), booked per conversation.
inline uint64_t mtp_work_bytes(const ::ling::Config& c) {
    const uint64_t E = c.n_embd;
    return E * 4 + 2 * E + (2 * E / 32) * 4 + E * 4 + (256 << 10);
}

inline uint64_t mtp_ring_bytes(const ::ling::Config& c) { return (uint64_t) kMtpRing * c.n_embd * 4; }

// What the block's prompt catch-up holds while it reads (src/ling/ling_model.cu's mtp_prefill_prompt: the embedding
// rows, their two quantised halves, the hidden rows and the row the eh_proj multiplies - a chunk's worth, allocated
// for the call and freed at its end).  Booked, not resident: the read must not find the card short.
inline uint64_t mtp_read_bytes(const ::ling::Config& c, int64_t chunk) {
    return (uint64_t) std::max<int64_t>(1, chunk) * (uint64_t) c.n_embd * 20;
}

// Where the parts stand in ModelSpec::state (-1: none); `meta` is the last part.
struct PartIndex {
    struct Card {
        int kpe = -1, kda = -1;
    };
    std::vector<Card> cards;
    std::vector<int> lat;   // per layer
    int rope = -1, meta = -1;
    int mtp_lat = -1, mtp_kpe = -1, mtp_h = -1;   // the drafter's three parts (-1: no drafter)
};

inline std::vector<StatePart> state_parts(const ::ling::Config& c, const std::vector<LayerRange>& split,
                                          const std::vector<int>& devices, bool q8, int64_t ctx, PartIndex* index = nullptr,
                                          bool drafter = false) {
    std::vector<StatePart> out;
    PartIndex ix;
    ix.lat.assign((size_t) c.n_layers, -1);
    for (size_t s = 0; s < split.size(); ++s) {
        const StageShape sh = stage_shape(c, split[s]);
        const auto part = [&](const char* name) {
            StatePart p;
            p.name = name + ("." + std::to_string(s));
            p.tiers = Tier::vram;
            p.layers = split[s];
            p.dev = s < devices.size() ? devices[s] : kAnyDevice;
            return p;
        };
        PartIndex::Card at;
        if (sh.mla > 0) {
            for (int il = split[s].begin; il < split[s].end; ++il) {
                if (c.kda[il]) continue;
                StatePart lat = part("mla_lat");
                lat.name = "mla_lat." + std::to_string(il);
                lat.layers = {il, il + 1};
                lat.bytes_per_cell = lat_row_bytes(c, q8);
                ix.lat[(size_t) il] = (int) out.size(), out.push_back(lat);
            }
            StatePart kpe = part("mla_kpe");
            kpe.bytes_per_cell = (uint64_t) sh.mla * c.n_rot * 2;
            kpe.blocks = sh.mla;
            at.kpe = (int) out.size(), out.push_back(kpe);
        }
        if (sh.kda > 0) {
            StatePart kda = part("kda");
            kda.fixed_bytes = (uint64_t) sh.kda * kda_layer_bytes(c);
            at.kda = (int) out.size(), out.push_back(kda);
        }
        ix.cards.push_back(at);
    }
    if (drafter) {
        // The drafter's parts, on the block's card: the last of the split, where the engine loads the block.  Its
        // K/V is two per-cell parts - the lat rows and the k_pe rows - because the engine strides each as its own
        // contiguous array by absolute position (src/ling/ling_kernels.cu's kv write: lat + p * lat_row_bytes,
        // k_pe + p * n_rot); one interleaved cell would overlap itself from position 1 (REVIEW-RESULT finding 2).
        const int dev = devices.empty() ? kAnyDevice : devices.back();
        StatePart lat;
        lat.name = "mtp_lat";
        lat.tiers = Tier::vram;
        lat.layers = {c.n_layers, c.n_layers + 1};
        lat.dev = dev;
        lat.bytes_per_cell = lat_row_bytes(c, q8);
        ix.mtp_lat = (int) out.size(), out.push_back(lat);
        StatePart kpe;
        kpe.name = "mtp_kpe";
        kpe.tiers = Tier::vram;
        kpe.layers = {c.n_layers, c.n_layers + 1};
        kpe.dev = dev;
        kpe.bytes_per_cell = (uint64_t) c.n_rot * 2;
        ix.mtp_kpe = (int) out.size(), out.push_back(kpe);
        StatePart h;
        h.name = "mtp_h";
        h.tiers = Tier::vram;
        h.layers = {c.n_layers, c.n_layers + 1};
        h.dev = dev;
        h.fixed_bytes = mtp_ring_bytes(c);
        ix.mtp_h = (int) out.size(), out.push_back(h);
    }
    if (ctx > c.ctx_train) {
        StatePart r;
        r.name = "rope." + std::to_string(ctx);
        r.tiers = Tier::host;
        r.bytes_per_cell = 1;
        ix.rope = (int) out.size(), out.push_back(r);
    }
    ix.meta = (int) out.size();
    if (index) *index = ix;
    StatePart m;
    m.name = "meta";
    m.tiers = Tier::host;
    m.fixed_bytes = sizeof(StateMeta);
    out.push_back(m);
    return out;
}

inline std::string layer_states(const ::ling::Config& c, const std::vector<LayerRange>& split, const PartIndex& ix,
                                const KvView& kv, int64_t end, std::vector<LayerState>* out) {
    out->assign((size_t) c.n_layers, LayerState{});
    if ((int) kv.parts.size() != ix.meta + 1) return "ling: the conversation's parts are not this family's";
    for (size_t s = 0; s < split.size(); ++s) {
        const PartIndex::Card& at = ix.cards[s];
        int m = 0, k = 0;
        for (int il = split[s].begin; il < split[s].end; ++il) {
            LayerState& l = (*out)[(size_t) il];
            if (c.kda[il]) {
                const PartRegion& r = kv.parts[(size_t) at.kda].vram;
                l.state = (uint8_t*) r.base + (uint64_t) k++ * kda_layer_bytes(c);
                l.conv = l.state + align256(kda_state_bytes(c));
                if (!r.base || r.bytes < (uint64_t) k * kda_layer_bytes(c)) return "ling: the KDA states' region is short";
                continue;
            }
            const PartView &a = kv.parts[(size_t) ix.lat[(size_t) il]], &b = kv.parts[(size_t) at.kpe];
            if (a.split || b.split) return "ling: K/V in the host tier is not served";
            if (!a.vram.base || !b.vram.base || a.vram.cells < end || b.vram.cells < end)
                return "ling: the K/V region holds " + std::to_string(std::min(a.vram.cells, b.vram.cells)) + " cells, the call needs " +
                       std::to_string(end);
            l.lat = (uint8_t*) a.vram.base;
            l.k_pe = (uint8_t*) b.vram.base + (uint64_t) m * (uint64_t) b.vram.cells * c.n_rot * 2;
            ++m;
        }
    }
    if (ix.rope >= 0) {
        const PartRegion& r = kv.parts[(size_t) ix.rope].host;
        if (!r.base || r.cells < end) return "ling: the rope levels' region is short";
    }
    return {};
}

// The drafter's three regions of one conversation: the MTP block's lat rows, its k_pe rows and its ring of hidden
// rows.  `end`: the positions the call writes; `ring`: the size the family declared.  Each K/V part is the engine's
// own contiguous array, strided by absolute position.  Empty: the family declared no drafter, or a region is short.
struct DrafterState {
    uint8_t* lat = nullptr;
    uint16_t* k_pe = nullptr;
    float* hring = nullptr;
};

inline std::string drafter_states(const PartIndex& ix, const KvView& kv, int64_t end, uint64_t ring, DrafterState* out) {
    *out = {};
    if (ix.mtp_lat < 0 || ix.mtp_kpe < 0 || ix.mtp_h < 0) return "ling: this conversation has no drafter's parts";
    if ((int) kv.parts.size() != ix.meta + 1) return "ling: the conversation's parts are not this family's";
    const PartRegion& a = kv.parts[(size_t) ix.mtp_lat].vram;
    const PartRegion& k = kv.parts[(size_t) ix.mtp_kpe].vram;
    const PartRegion& r = kv.parts[(size_t) ix.mtp_h].vram;
    if (!a.base || a.cells < end)
        return "ling: the drafter's lat rows region holds " + std::to_string(a.cells) + " cells, the call needs " +
               std::to_string(end);
    if (!k.base || k.cells < end)
        return "ling: the drafter's k_pe rows region holds " + std::to_string(k.cells) + " cells, the call needs " +
               std::to_string(end);
    if (!r.base || r.bytes < ring) return "ling: the drafter's ring of hidden rows is short";
    out->lat = (uint8_t*) a.base;
    out->k_pe = (uint16_t*) k.base;
    out->hring = (float*) r.base;
    return {};
}

// The rope level of a conversation's stored rows [0, pos).
inline RowLevel row_level(const PartIndex& ix, const KvView& kv, int64_t pos) {
    if (ix.rope < 0 || pos <= 0) return kPlain;
    return (RowLevel) *(const uint8_t*) kv.parts[(size_t) ix.rope].host.base;   // (all of them stand at one level)
}
inline void set_row_level(const PartIndex& ix, const KvView& kv, int64_t from, int64_t to, RowLevel v) {
    if (ix.rope >= 0 && to > from) std::memset((uint8_t*) kv.parts[(size_t) ix.rope].host.base + from, v, (size_t) (to - from));
}

// The rope half of bind_row()'s put-back, for a call that turns the rows and writes no new trunk rows of its own -
// the drafter's seam and keep()'s commit.  bind_row() marks the conversation's rope level kMixed over [0, pos)
// while such a call runs (those are the rows the call may move to the other level); once the call is done they
// stand at the level the engine is at.  run() puts that back by hand over the span it wrote, and a call that fails
// half way leaves it standing on purpose; these two owe it on every exit, a failure included, because a draft's
// error must not end the answer and a kMixed left standing is refused by bind_row() itself - the same step's
// decode dies with it (REVIEW-RESULT-ling-draft-144 finding 1).  `raised` reads the engine's rope level once the
// call is done.  The guard runs on every exit, so the put-back is unmissable, as MetaGuard's is for meta.len.
struct RopeGuard {
    const PartIndex* ix = nullptr;
    const KvView* kv = nullptr;
    bool turns = false;   // bind_row() turned the rows and marked them: only then is there a put-back
    int64_t pos = 0;      // the call's start: the marked span is [0, pos)
    std::function<bool()> raised;
    ~RopeGuard() {
        if (turns && ix && kv && raised) set_row_level(*ix, *kv, 0, pos, raised() ? kYarn : kPlain);
    }
};

// ---- the engine's buffers on a card (ling::Model's constructor), priced from the geometry --------------------------

struct Bytes {
    uint64_t sum = 0, slack = 0;
    void add(uint64_t b) { sum += b, slack += round_up(b); }
};

inline constexpr int64_t kPointEvery = 16384;   // a read's restore points, and a lone read's longest call

// Positions a prompt chunk takes: the engine's thresholds, on what a card has left beside its dense weights.
inline int prefill_chunk(uint64_t room_bytes, int64_t ctx) {
    const uint64_t g = room_bytes >> 30;
    const int p = room_bytes == 0 ? 1024 : g < 3 ? 128 : g < 6 ? 256 : g < 10 ? 512 : g < 14 ? 1024 : 2048;
    return (int) std::max<int64_t>(1, std::min<int64_t>(p, ctx));
}

// (ling-batch-144 step 1) `rows`: the shared step's rows (1 without the switch - the buffers as before).  With
// it the engine's window buffers hold rows x kWindow tokens (one forward for a step of several rows) and the KDA
// layers' conv-tail backups and window scratch stand a row each until keep(); the plan books the same.
inline Bytes work_bytes(const Facts& f, LayerRange r, bool last, int cards, int P, int64_t ctx, int rows = 1) {
    const ::ling::Config& c = f.c;
    const uint64_t W = (uint64_t) std::max(1, rows) * kWindow, E = c.n_embd, H = c.n_head, DI = c.d_inner(), KL = c.kv_lora, R = c.n_rot, FE = c.n_ff_exp;
    const uint64_t QH = c.qk_head, QN = c.qk_nope, VH = c.v_head, SH = c.n_ff_shexp, FF = c.n_ff, NE = c.n_expert, NU = c.n_used;
    const uint64_t M = std::max(DI, H * VH), eh = std::max(W * 16 * FE, W * FF);
    const StageShape sh = stage_shape(c, r);
    Bytes b;
    // decode
    for (int i = 0; i < 6; ++i) b.add(W * E * 4);   // x, cur, out, shout, moe, d_cpu_out
    b.add(E * 4), b.add(W * E), b.add(W * E / 8), b.add(W * M), b.add(W * M / 8);
    for (int i = 0; i < 9; ++i) b.add(W * DI * 4);
    b.add(W * H * 4), b.add(DI * 4), b.add(W * H * QH * 4), b.add(W * (KL + R) * 4);
    b.add(W * H * KL * 4), b.add(W * H * KL * 4), b.add(W * H * VH * 4), b.add(W * H * 4);
    b.add(W * H * QN), b.add(W * H * QN / 8), b.add(W * H * KL), b.add(W * H * KL / 8);
    b.add(std::max<uint64_t>(128, W * 64) * H * (KL + 4) * 4);   // mla_part (mla_dec_wmma_part_bytes)
    b.add(W * 2 * std::max(FF, SH) * 4), b.add(eh * 4), b.add(W * SH * 4), b.add(W * 16 * E * 4), b.add(W * NE * 4);
    b.add(eh), b.add(eh / 8), b.add(W * SH), b.add(W * SH / 8), b.add(2 * W * E), b.add(2 * W * E / 8);
    b.add(::ling::seam::kBlasWorkspace);
    if (ctx > c.ctx_train) b.add(256);                                            // d_rope
    b.add((uint64_t) ctx * 4);                                                    // d_iota
    b.add(std::max<uint64_t>(NU * 2, 16) * f.max_blob);                           // fxs.stage
    if (last) b.add(W * (uint64_t) f.vocab * 4);
    b.add(256 << 10);                                                             // the small ones together
    // a KDA layer's window scratch, a MoE layer's tables (ling-batch-144 step 1: the conv tail's backup stands a
    // row each with the shared step; the window's q/k/v are the W-scaled term below; the rec's state_tmp stays one)
    for (int i = 0; i < sh.kda; ++i)
        b.add((uint64_t) std::max(1, rows) * kda_conv_bytes(c)), b.add(kda_state_bytes(c)),
            b.add((6 * W * DI + W * H) * 4), b.add(H * 4);
    for (int i = 0; i < sh.moe; ++i) b.add(NE * 4), b.add(NE * 4), b.add(NE * 4), b.add(NE * 8);
    if (P > 1) {
        const uint64_t p = (uint64_t) P, bq = std::min<uint64_t>(p, 256), bk = 1024;
        for (int i = 0; i < (cards > 1 ? 5 : 4); ++i) b.add(p * E * 4);           // pf_x, pf_cur, pf_out, pf_moe, pf_pipe_x
        b.add(p * std::max({DI, FF, H * VH}) * 2);
        b.add(std::max({H * QH * E, FF * E, H * KL * QN, H * VH * KL, DI * E}) * 2);   // pf_w16
        const uint64_t kda = p * (8 * DI + H) * 4 + 4096;
        const uint64_t mla_old = p * (H * QH * 6 + (KL + R) * 4 + H * KL * 10 + H * VH * 4 + H * 4) + 4096;
        const uint64_t mla_til = p * (H * QH * 4 + (KL + R) * 4 + H * 4 + H * (QN + R) * 2 + H * VH * 4 + H * 8) +
                                 H * KL * (QN + VH) * 2 + bk * (KL * 2 + H * (QN + VH) * 2) + H * bq * bk * 6 + 65536;
        const uint64_t ffn = p * 2 * std::max(FF, SH) * 4 + 4096;
        const uint64_t moe = p * (NE * 4 + NU * FE * 2 + NU * E * 4) + 4096;
        b.add(std::max({kda, mla_old, mla_til, ffn, moe}));                       // pf_tmp
        for (int i = 0; i < 4; ++i) b.add(p * NU * 4);
        b.add(p * 4), b.add((NE + 1) * 4), b.add(NE * 4), b.add(NE * 4);          // pf_tok_ids, pf_bounds, pf_pmap
        for (int i = 0; i < 2; ++i) b.add((uint64_t) kPrefillBatch * f.max_blob);
    }
    return b;
}

// The engine's pinned RAM for a card's buffers, beside the experts' copies.  `rows`: the shared step's rows
// (ling-batch-144 step 1 - the CPU lane's host copies stand the step's tokens, rows x kWindow).
inline uint64_t pinned_bytes(const Facts& f, int cards, int P, int rows = 1) {
    const ::ling::Config& c = f.c;
    const uint64_t W = (uint64_t) std::max(1, rows) * kWindow, E = c.n_embd, NE = c.n_expert, NU = c.n_used, p = (uint64_t) P;
    uint64_t b = 2 * W * E * 4 + (64 << 10);                                                      // h_cur, h_cpu_out, the small ones
    b += 2ull * kPrefillBatch * f.max_blob + kPmapRing * NE * 4 + p * NU * 8;                     // h_pf_stage, h_pf_pmap, h_pf_ids, h_pf_w
    return cards > 1 ? b + p * E * 4 : b;                                                         // h_xfer
}

// What a card gives out after the load, outside the engine's own buffers: the prompt kernels' rows at the first read
// (src/ds4/ds4_iq.cu light_buf: 512 experts x 16 rows x 8192, INT8 and a scale per 32), exact; the recorded step of each
// chat and the kernels' code, not measured; on AMD the libraries' own memory as Hy4 charges it (src/hy4/hy4_plan.hpp).
inline uint64_t late_bytes(int rows, bool hip) {
    const uint64_t light = 512ull * 16 * 8192 + 512ull * 16 * 1024;
    return light + (hip ? 320ull << 20 : 144ull << 20) + (uint64_t) std::max(1, rows) * (8ull << 20);
}

// What the engine keeps of its experts per layer when the conversations ask for room (pool_give_gpu's floor).
inline int pool_floor(const ::ling::Config& c) { return std::min(std::max(1, c.n_used + 2), c.n_expert); }

// The shape a config asks for; bind() loads the same one.
struct Shape {
    std::vector<int> devices;
    std::vector<LayerRange> split;
    int64_t ctx = 0;
    int chunk = 0;
    bool q8 = false;   // the K/V rows' format
    bool drafter = false;   // the MTP block loads and drafts (make_shape's rule)
    uint64_t head_room = 0;   // the head card's VRAM less its dense weights (0: the topology does not describe it)
};
inline constexpr int64_t kMaxContext = 1 << 20;   // the longest saguaro-ling is offered with (families/ling.py CONTEXTS)

// The drafter on: the pack carries the MTP block, the config wants one (the host's usual switch, ModelConfig::drafter)
// and the head card has room for the block beside the trunk's.  A card the topology does not describe is taken at its
// word - the planner refuses a plan whose bytes do not fit (ling-draft-144 step 4).
inline bool drafter_on(const Facts& f, const ModelConfig& cfg, uint64_t head_room) {
    if (!f.mtp.present || !cfg.drafter || cfg.draft == 0) return false;   // (--draft 0: its 512 experts and buffers
                                                                          //  leave the pool room, 20 % of a T4's)
    const uint64_t need = f.mtp.dense + f.mtp.slack + mtp_work_bytes(f.c);
    return head_room == 0 || head_room >= need;
}

// One cache slot's price: the card's average expert - its experts' bytes over its slots, rounded up (the
// average hy4_spec.hpp:505-506 takes, ik2_spec.hpp's expert_slot the same over the layers).  The engine keeps
// the same share of every layer's experts, so the card's experts are a pool of average slots, not of the
// largest one: the plan books the slots at this figure and the engine's pool budget is priced with the one
// figure (ling_host.cu's bind).  Before, the plan priced every slot at the largest expert while the engine
// filled its pool with the layers' own sizes, and the two met as "5825 of 20480 slots" against "12680 of
// 40960" (the engine's own count was also double - src/ling/ling_model.cu's total_experts; ling-plan-figures-144
// step 1).  `drafter`: the MTP block's own experts ride the card's slots (placement_of's last card).
inline uint64_t avg_slot_bytes(const Facts& f, LayerRange r, bool drafter) {
    const StageShape sh = stage_shape(f.c, r);
    const uint64_t NE = (uint64_t) f.c.n_expert;
    uint64_t b = 0;
    for (int il = r.begin; il < r.end; ++il) b += f.layers[(size_t) il].blob * NE;
    int64_t slots = (int64_t) sh.moe * (int64_t) NE;
    if (drafter) {
        b += f.mtp.blob * NE;
        slots += (int64_t) NE;
    }
    return slots > 0 ? (b + (uint64_t) slots - 1) / (uint64_t) slots : 0;
}

inline std::string make_shape(const Facts& f, const ModelConfig& cfg, Shape* out) {
    Shape s;
    s.devices = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    s.ctx = cfg.max_context > 0 ? cfg.max_context : f.c.ctx_train;
    const int64_t longest = std::max<int64_t>(kMaxContext, f.c.ctx_train);
    if (s.ctx > longest) return "ling: a context of " + std::to_string(s.ctx) + " is past the longest served, " + std::to_string(longest);
    for (size_t i = 0; i < s.devices.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (s.devices[i] == s.devices[j]) return "ling: card " + std::to_string(s.devices[i]) + " is named twice";
    if (!cfg.kv.empty() && cfg.kv != "f16" && cfg.kv != "q8") return "ling: K/V format '" + cfg.kv + "' (f16 or q8)";
    s.q8 = cfg.kv == "q8";
    if (!cfg.layout.empty() && cfg.layout != "single" && cfg.layout != "layer-split")
        return "ling: layout '" + cfg.layout + "' is not on the model host (single, layer-split)";
    if (cfg.tp > 1) return "ling: tensor parallel is not on the model host yet (saguaro-ling --tp serves it)";
    const int moe = std::max(0, f.c.n_layers - f.c.n_dense_lead);
    if ((int) s.devices.size() > std::max(1, moe)) return "ling: more cards than MoE layers";
    s.split = split_layers(f.c, (int) s.devices.size());
    uint64_t room = 0, head_left = 0;
    for (size_t i = 0; i < s.devices.size(); ++i) {
        uint64_t dense = (i == 0 ? f.emb : 0) + (i + 1 == s.devices.size() ? f.head : 0), vram = 0;
        for (int il = s.split[i].begin; il < s.split[i].end; ++il) dense += f.layers[(size_t) il].dense;
        // (ling-plan-figures-144 step 3: the chunk and the drafter are priced off the card's MEASURED FREE room -
        //  topology_of's vram_free_bytes, the figure the plan's capacity is - not its total: a desktop's 1-2 GiB
        //  is not the family's to book (ports-hip-paths-144's MEDIUM finding).  0: not known, the total stands)
        for (const exec::DeviceFact& d : cfg.topology.devices)
            if (d.id == s.devices[i]) vram = d.vram_free_bytes ? d.vram_free_bytes : d.vram_bytes;
        if (vram == 0) continue;
        const uint64_t left = vram > dense ? vram - dense : 1;
        if (i + 1 == s.devices.size()) head_left = left;
        room = room == 0 ? left : std::min(room, left);
    }
    s.chunk = prefill_chunk(room, s.ctx);
    s.head_room = head_left;
    s.drafter = drafter_on(f, cfg, head_left);
    *out = std::move(s);
    return {};
}

inline Placement placement_of(const Facts& f, const Shape& s, const ModelConfig& cfg) {
    Placement p;
    const size_t n = s.devices.size();
    p.layout = n == 1 ? "single" : "layer-split";
    for (size_t i = 0; i < n; ++i) {
        const LayerRange r = s.split[(size_t) i];
        const StageShape sh = stage_shape(f.c, r);
        const bool last = i + 1 == n;
        DevicePlace d;
        d.dev = s.devices[(size_t) i];
        for (const exec::DeviceFact& t : cfg.topology.devices)
            if (t.id == d.dev) d.numa = t.numa_node;
        d.layers = r;
        d.role = "stage " + std::to_string(i) + " blocks " + std::to_string(r.begin) + "-" + std::to_string(r.end) + (last ? " + head" : "");
        const auto dense = [&](uint64_t b) { d.weight_bytes += b, d.slack_bytes += round_up(b); };
        if (i == 0) dense(f.emb);
        if (last) dense(f.head);
        for (int il = r.begin; il < r.end; ++il) {
            d.weight_bytes += f.layers[(size_t) il].dense;
            d.slack_bytes += f.layers[(size_t) il].slack;
        }
        if (last && s.drafter) {   // (the MTP block loads on the last card, as the engine does it)
            d.weight_bytes += f.mtp.dense;
            d.work_bytes += mtp_work_bytes(f.c) + mtp_read_bytes(f.c, s.chunk);
            d.slack_bytes += f.mtp.slack;
        }
        // (ling-batch-144 step 1) The shared step's rows (the switch, the same the engine allocates with): the
        // window buffers and the KDA scratch stand that many rows' tokens; without it, one row's, as before.
        const int rows = shared_step_on() ? std::max(1, cfg.parallel) : 1;
        const Bytes w = work_bytes(f, r, last, n, s.chunk, s.ctx, rows);
        d.work_bytes += w.sum;
        d.slack_bytes += w.slack + (uint64_t) sh.moe * (2ull << 20);   // (the expert pool: each layer's run on whole granules)
#if defined(MAYA_USE_HIP)
        d.scratch_bytes = late_bytes(cfg.parallel, true);
#else
        d.scratch_bytes = late_bytes(cfg.parallel, false);
#endif
        d.host_bytes = pinned_bytes(f, n, s.chunk, rows);
        // (ling-plan-figures-144 step 1: a slot is the card's average expert, avg_slot_bytes - not every slot at
        // the largest; the drafter's block's own experts ride the same price on the last card)
        const bool mtp_here = last && s.drafter;
        d.cache_slot_bytes = avg_slot_bytes(f, r, mtp_here);
        d.cache_slots = (int64_t) sh.moe * f.c.n_expert + (mtp_here ? f.c.n_expert : 0);
        d.cache_min_slots = (int64_t) sh.moe * pool_floor(f.c) + (mtp_here ? pool_floor(f.c) : 0);
        p.devices.push_back(d);
    }
    p.logits_dev = s.devices.back();
    p.notes.push_back("ling: prompt chunks of " + std::to_string(s.chunk) + ", " + (s.q8 ? "INT8" : "FP16") + " K/V" +
                      (s.ctx > f.c.ctx_train ? ", YaRN once a chat passes " + std::to_string(f.c.ctx_train) : "") +
                      (s.drafter
                           ? ", the MTP block drafts"
                           : (f.mtp.present && cfg.drafter ? ", no room for the MTP block on the head card: no drafter"
                                                           : ", no drafter")));
    // The RAM store's ask: every expert at its real size (the ceiling - the ask itself).  The store's grant is
    // the experts OFF the card: grant_expert_ram's out path (planner.hpp:245-260) takes the ask past what the
    // cards hold, the real number on the card from the plan's own cache (host_main.cpp re-grants with
    // cards_experts, cache_fit's full-context slots).  Not the whole ask: expert_ram_whole = true booked every
    // expert in RAM where 14 GiB were free - the P40's plan asked 26.51 GiB and left the conversations 0.49 GiB
    // while the engine's store took 12.65 GiB (ling-plan-figures-144 step 2).  What the grant does not hold is
    // read from the drive.
    for (const LayerFacts& l : f.layers) p.expert_ram_bytes += l.blob * (uint64_t) f.c.n_expert;
    // (unit 3 step 4: the drive's read cache behind the experts - 16 whole slots of the largest expert, the floor
    //  ::ling::expert_file_bytes gives, as nemochonk books its own (models/nemochonk/model/nc_spec.hpp:208).
    //  PLAN-ling-drive-experts-144 step 2: this is the figure that stands while RAM and the cards hold every
    //  expert; the engine sizes the cache it actually opens from the load's own RAM facts - a share of the RAM
    //  when experts must come from the drive (::ling::drive_cache_bytes, src/ling/ling_expert_tier.hpp, called
    //  at ling_model.cu's tier open) - bounded by the host's expert room, so the store and the cache together
    //  never pass the RAM there is.  The plan books the floor; the machine's RAM is known only at the load.)
    p.expert_file_bytes = ::ling::expert_file_bytes(f.max_blob);
    return p;
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = kArchitecture;
    return s;
}

inline ModelSpec describe(const Facts& f, const ModelConfig& cfg) {
    ModelSpec s = empty_spec();
    s.info.name = f.name;
    s.info.trained_context = f.c.ctx_train;
    s.info.vocab = f.vocab;
    s.info.layers = f.c.n_layers;
    s.caps.keep_read = true;
    s.caps.layer_pause = false;
    s.caps.kv_formats = {"f16", "q8"};
    s.caps.parallel = {ParallelMode::layer_split, ParallelMode::cpu_lane};
    // the vision fact (host-pictures-141 step 2, ling-pictures-144 unit 5): the mmproj the config names sizes
    // the loan and the tokens-per-picture rule (the seat's contract); absent or unreadable: the family serves
    // no pictures for this pack and the host's handshake reports images off - bind refuses a file that is there
    // but broken, by name (the engine loads the same mmproj at bind)
    if (!cfg.mmproj.empty()) {
        std::string verr;
        uint64_t peak = 0;
        int tokens = 0;
        if (vision_facts(cfg.mmproj, peak, tokens, verr) && peak > 0 && tokens > 0) {
            s.caps.images = true;
            VisionSpec v;
            v.peak_bytes = peak;
            v.tokens_per_picture = tokens;
            v.served = true;
            v.on_card = true;   // (ling::VisionTower computes on a card: its peak is a loan of VRAM)
            s.vision = v;
        }
    }
    s.det = DeterminismClass::E1;
    s.point_every = kPointEvery;   // (Qwen's grid, qfn_spec.hpp: also what a closed thinking or an edited turn goes back to)
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (std::string_view(row.family) == kFamily) s.answer_reserve = row.cells;
    uint64_t dense = 0;
    for (int il = 0; il < f.c.n_layers; ++il) {
        const LayerFacts& l = f.layers[(size_t) il];
        dense += l.dense;
        if (!l.blob) continue;
        s.experts.push_back({{il, il + 1}, f.c.n_expert, l.blob, l.quant, l.blob * (uint64_t) f.c.n_used});
    }
    s.must.push_back({"trunk", dense, "", {0, f.c.n_layers}});
    s.must.push_back({"embedding", f.emb, "", {0, 0}});
    s.must.push_back({"head", f.head, "", {0, 0}});
    Shape sh;
    const std::string why = make_shape(f, cfg, &sh);
    if (sh.drafter) s.caps.drafts = {DraftKind::mtp};
    if (!why.empty()) {
        s.caps.drafts.clear();   // (a pack that will not read declares nothing it cannot serve)
        s.state = state_parts(f.c, split_layers(f.c, 1), {}, false, f.c.ctx_train);
        s.placement = Placement{};
        s.placement->layout = "none";
        s.placement->notes.push_back(why);
        return s;
    }
    s.state = state_parts(f.c, sh.split, sh.devices, sh.q8, sh.ctx, nullptr, sh.drafter);
    s.placement = placement_of(f, sh, cfg);
    return s;
}

// ARCH 3's describe(): total - a pack that will not read declares an empty spec, bind() names the error.
inline ModelSpec describe_config(const ModelConfig& cfg) {
    try {
        return describe(read_facts(cfg.pack), cfg);
    } catch (const std::exception&) {
        return empty_spec();
    }
}

}  // namespace saguaro::model::ling
