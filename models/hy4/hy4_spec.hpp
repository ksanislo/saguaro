// models/hy4/hy4_spec.hpp - the Hy4-Flash family's declaration: the pack read (a packed folder, or the GGUF's header),
// the conversation's parts, the experts and the one-card placement.  Pure: no device, no weights mapped.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"
#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "hy4_pack.hpp"
#include "hy4_scratch.hpp"
#include "hy4_state.hpp"
#include "hy4_vision.hpp"   // (unit 7: the tower's pure facts - vision_in_pack / vision_geometry / vision_room_max /
                            //  vision_tokens_per_picture - that describe()'s picture fact reads)

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace saguaro::model::hy4fam {

inline constexpr const char* kFamily = "hy4";
inline constexpr const char* kArch = "hy_v4_flash";

// The prompt chunk of this path (the engine's kChunkBase): the rings' slack is one chunk, since a checkpoint copies them
// whole.  Today's engine keeps 16384 positions for its rewinds.
inline constexpr int kChunk = 1024;

struct Geometry {
    ::hy4::Pack pack;        // the text files (or the GGUF header's same keys): nothing mapped
    bool folder = false;     // a packed folder: what bind() needs
    std::string name;
};

// The GGUF header as the pack's keys (tools/hy4/pack_gguf.py's geometry(), the same names).
inline bool read_gguf(const std::string& path, ::hy4::Pack& pk, std::string& err) {
    const maya::GgufFile f(path);
    const maya::MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->s != kArch) {
        err = path + ": general.architecture is not " + kArch;
        return false;
    }
    const std::string pre = std::string(kArch) + ".";
    auto num = [&](const char* k, double d) {
        const maya::MetaValue* v = f.get(pre + k);
        return v && v->is_num() ? v->num() : d;
    };
    auto put = [&](const char* key, double v) {
        char b[40];
        std::snprintf(b, sizeof b, "%.17g", v);
        pk.kv[key] = b;
    };
    // a list a block: the key's array, or its one value for every block; `fill` past its end
    auto list = [&](const char* k, int n, double one, double fill, bool flag) {
        std::vector<double> v;
        maya::MetaValue m;
        if (f.get_full(pre + k, m) && !m.is_num())
            for (const maya::MetaValue& x : m.items) v.push_back(x.num());
        else v.assign((size_t) n, num(k, one));
        v.resize((size_t) n, fill);
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) {
            char b[40];
            std::snprintf(b, sizeof b, "%s%.9g", i ? "," : "", flag ? (v[i] != 0 ? 1.0 : 0.0) : v[i]);
            s += b;
        }
        return s;
    };
    const int n_all = (int) num("block_count", 0), mtp = (int) num("nextn_predict_layers", 0);
    if (n_all < 1 || n_all > 4096 || mtp < 0 || mtp >= n_all) {
        err = path + ": " + std::to_string(n_all) + " blocks, " + std::to_string(mtp) + " of them drafters";
        return false;
    }
    pk.kv["arch"] = kArch;
    put("n_layer", n_all - mtp);
    put("n_mtp", mtp);
    const maya::MetaValue* toks = f.get("tokenizer.ggml.tokens");
    put("n_vocab", num("vocab_size", toks ? (double) toks->count : 0));
    const double embd = num("embedding_length", 0), lat = num("expert_latent_length", 0);
    put("n_expert_latent", lat > 0 ? lat : embd);
    static constexpr struct { const char* key; const char* gguf; double def; } kNum[] = {
        {"n_embd", "embedding_length", 0}, {"context_length", "context_length", 0},
        {"n_ff", "feed_forward_length", 0}, {"n_dense_lead", "leading_dense_block_count", 0},
        {"n_expert", "expert_count", 0}, {"n_expert_used", "expert_used_count", 0},
        {"n_ff_exp", "expert_feed_forward_length", 0}, {"n_expert_shared", "expert_shared_count", 1},
        {"expert_weights_scale", "expert_weights_scale", 1}, {"expert_weights_norm", "expert_weights_norm", 0},
        {"rms_eps", "attention.layer_norm_rms_epsilon", 0}, {"q_lora", "attention.q_lora_rank", 0},
        {"kv_lora", "attention.kv_lora_rank", 0}, {"k_mla", "attention.key_length_mla", 0},
        {"v_mla", "attention.value_length_mla", 0}, {"rope_dim", "rope.dimension_count", 0},
        {"rope_base", "rope.freq_base", 0}, {"rope_base_swa", "rope.freq_base_swa", 0},
        {"n_swa", "attention.sliding_window", 0}, {"ix_heads", "attention.indexer.head_count", 0},
        {"ix_dim", "attention.indexer.key_length", 0}, {"ix_top_k", "attention.indexer.top_k", 0},
        {"ix_kpool", "attention.indexer.kpool", 0}, {"ix_select_tail", "attention.indexer.kpool_select_tail", 0},
        {"hc", "hyper_connection.count", 0}, {"hc_eps", "hyper_connection.epsilon", 0},
        {"hc_magnitude", "hyper_connection.magnitude", 1}};
    for (const auto& k : kNum) put(k.key, num(k.gguf, k.def));
    pk.kv["swiglu_limit"] = list("swiglu_clamp_exp", n_all, 0, 0, false);
    pk.kv["heads"] = list("attention.head_count", n_all, 0, 0, false);
    pk.kv["swa"] = list("attention.sliding_window_pattern", n_all, 0, 0, true);
    pk.kv["indexer"] = list("attention.indexer.types", n_all, 0, 1, true);
    if (maya::MetaValue m; f.get_full(pre + "ple.layers", m) && !m.is_num() && !m.items.empty()) {
        pk.eg.modules = (int) m.items.size();
        pk.eg.vocab = (int) pk.num("n_vocab");
        pk.eg.ngram = (int) num("ple.ngram_size", 0);
        pk.eg.heads = (int) num("ple.heads_per_ngram", 0);
        pk.eg.head_dim = (int) num("embedding_length_per_layer_input", 0);
    }
    for (const maya::TensorInfo& t : f.tensors()) {
        ::hy4::Tensor x;
        x.name = t.name;
        x.type = t.type_name();
        x.off = f.data_start() + t.offset;
        for (uint64_t d : t.shape) x.ne.push_back((int64_t) d);
        int el = 0, by = 0;
        if (!maya::block_geometry(t.type, el, by)) {
            if (t.name.rfind("per_layer_token_embd", 0) == 0) continue;   // (the n-gram table's F8: read from the file)
            err = path + ": " + t.name + " is of a type (" + std::to_string(t.type) + ") the reader does not size";
            return false;
        }
        x.bytes = (size_t) (t.elements() / (uint64_t) el * (uint64_t) by);
        pk.t[x.name] = std::move(x);
    }
    return true;
}

inline bool read_geometry(const std::string& pack, Geometry& out, std::string& err) {
    std::error_code ec;
    out.name = std::filesystem::path(pack).filename().string();
    if (std::filesystem::is_directory(pack, ec)) {
        out.folder = true;
        if (!out.pack.read(pack, err)) return false;
        const std::string model = std::filesystem::path(out.pack.model_dir).filename().string();
        if (!model.empty()) out.name = model;
    } else {
        try {
            if (!read_gguf(pack, out.pack, err)) return false;
        } catch (const std::exception& e) {
            err = std::string("reading ") + pack + ": " + e.what();
            return false;
        }
        out.pack.dir = pack;
    }
    if (!out.pack.geo(err)) return false;
    // the Engram's sizes (its tables stay unread): an n-gram longer than the tail part's 8 tokens cannot be served
    bool engram = out.pack.eg.modules != 0;   // (the GGUF header's)
    if (out.folder) {
        std::ifstream f(::hy4::Pack::engram_path(pack), std::ios::binary);
        engram = (bool) f;
        if (f && !out.pack.engram_sizes(f, err)) return false;
    }
    if (engram) {
        const ::hy4::Engram& e = out.pack.eg;
        if (e.ngram < 2 || e.ngram > ::hy4::kStateTail) {
            err = pack + ": the Engram looks up n-grams of " + std::to_string(e.ngram) + " tokens, a conversation keeps its last " +
                  std::to_string(::hy4::kStateTail);
            return false;
        }
        if (!out.pack.engram_runs(err)) return false;
        if (e.vocab < 1 || e.modules < 1 || e.modules > out.pack.g.n_layer) {
            err = pack + ": an Engram of " + std::to_string(e.modules) + " layers and " + std::to_string(e.vocab) + " tokens";
            return false;
        }
    }
    // what the parts need beyond the engine's own checks: whole bytes a position in the pools
    if (((size_t) out.pack.g.ix_dim * 4) % (size_t) out.pack.g.ix_kpool != 0) {
        err = pack + ": indexer keys of " + std::to_string(out.pack.g.ix_dim) + " values over groups of " +
              std::to_string(out.pack.g.ix_kpool) + " positions: not whole bytes a position";
        return false;
    }
    return true;
}

// The engine's context: whole groups of pooled positions (Impl::load's rounding).
inline int64_t state_context(const ::hy4::Geo& g, int64_t max_context) {
    const int64_t ctx = max_context > 0 && max_context < g.context ? max_context : g.context;
    return (ctx + g.ix_kpool - 1) / g.ix_kpool * g.ix_kpool;
}

// (unit 6) The MTP block's gate: the pack carries one MTP block (the engine loads blk.<n_layer> as its draft -
// tools/hy4/pack_gguf.py's with_mtp makes one) and the block is an indexed layer, as every Hy4-Flash pack's is
// (pack_gguf.py's geometry: "the MTP block always owns an indexer: the hy_v4_flash layout").  A sliding-window
// block would need its latent rows as a ring's part rather than rows by position - none the tooling makes;
// `why` says where the gate is not.
inline bool mtp_block(const ::hy4::Geo& g, std::string& why) {
    if (g.n_mtp == 0) {
        why = "the pack carries no MTP block";
        return false;
    }
    if (g.n_mtp > 1) {
        why = "the pack carries " + std::to_string(g.n_mtp) + " MTP blocks, the model host serves one";
        return false;
    }
    const int mtp = g.n_layer;
    if (g.swa[(size_t) mtp] != 0) {
        why = "the MTP block is a sliding-window layer (the host's parts lay its rows out by position)";
        return false;
    }
    if (g.indexer[(size_t) mtp] == 0 || g.ix_top_k <= 0) {
        why = "the MTP block is a full-attention layer without an indexer";
        return false;
    }
    return true;
}

// (unit 6) The gate for the whole family: drafting is asked (the family's drafter on and the host's --draft above 0,
// 0 by default - off until a card run measures it) and the pack carries the MTP block as an indexed layer
// (mtp_block).  describe() declares the parts by it, bind() loads the engine and the drafter by it - one gate for the
// declaration and the load (mm3's draft_switch's shape, mm3_spec.hpp).  `why` says where the gate is not (asked and
// absent; empty where drafting was not asked).
inline bool draft_on(const ModelConfig& cfg, const ::hy4::Geo& g, std::string& why) {
    if (!cfg.drafter || cfg.draft <= 0) return false;
    return mtp_block(g, why);
}

// (unit 6) The MTP block's room on the card where drafting is on - the engine's own plan's figures (its
// mtp_plan_bytes, hy4_model.cu): the block's tensors as layer_bytes counts them (its files' bytes, 256 a tensor -
// BF16 ones are rounded to Q8_0 at load, hy4_plan.hpp's mtp_block_bytes) plus a prompt chunk of its pass's rows
// (mtp_rows_bytes: five F32 rows a token).  Beside them the drafts' head where the block adds one: output.weight
// re-coded Q4_K (144 bytes a block of 256 values, ggml's Q4_K - draft_head_q4k) where the head is BF16 and its
// rows whole blocks; the head itself stays booked as the family's weights() books it.  0 where the pack carries
// no block.  The block's own rows are a conversation's state parts (booked per conversation with them) and its
// pinned embeddings (h_emb) host bytes - the caller adds them where it books those.
inline uint64_t mtp_room(const ::hy4::Pack& pk, int64_t chunk) {
    const ::hy4::Geo& g = pk.g;
    if (g.n_mtp != 1) return 0;
    const std::string pre = "blk." + std::to_string(g.n_layer) + ".";
    double layer = 0, kept = 0;
    for (const auto& [n, t] : pk.t)
        if (n.compare(0, pre.size(), pre) == 0) {
            layer += (double) t.bytes + 256;
            if (t.type != "BF16" && t.type != "F32" && t.type != "F16") kept += (double) t.bytes + 256;
        }
    double r = ::hy4::mtp_block_bytes(layer, kept) + ::hy4::mtp_rows_bytes(chunk, g.n_embd);
    const ::hy4::Tensor* ot = pk.get("output.weight");
    if (ot && ot->type == "BF16" && g.n_embd % 256 == 0)
        r += (double) g.n_vocab * ((double) g.n_embd / 256.0) * 144.0;
    return (uint64_t) r;
}

// The state's shape at a context: F16 rows and F32 pools (Options::kv 0).  `draft`: the conversation carries the
// drafter's state (unit 6) - the MTP block's geometry fills StateShape's draft fields (the gate's block is an
// indexed layer: rows by position, pooled keys by group, the value | gate ring).
inline ::hy4::StateShape state_shape(const ::hy4::Geo& g, int64_t max_context, bool draft = false) {
    const int64_t ctx = state_context(g, max_context);
    ::hy4::StateShape s;
    s.row_b = (size_t) g.kv_row() * 2;
    s.pool_b = 4;
    s.ix_dim = g.ix_dim;
    s.kpool = g.ix_kpool;
    s.ring = ::hy4::state_ring(ctx, g.n_swa, kChunk, kChunk);
    s.swa.assign(g.swa.begin(), g.swa.begin() + g.n_layer);
    if (draft) {
        const auto r256 = [](size_t b) { return (b + 255) & ~(size_t) 255; };
        s.draft = true;
        s.mtp_swa = false;   // (the gate refuses a sliding-window block: mtp_block)
        s.hring_b = (size_t) s.ring * (size_t) g.n_embd * 4;
        s.mtp_kv_b = s.latent_cell();
        s.mtp_pool_b = s.pool_cell();
        s.mtp_ring_b = r256((size_t) s.ring * 2 * (size_t) g.ix_dim * s.pool_b);
    }
    return s;
}

// The parts, in this order (docs/design/HY4-ON-HOST.md 2).
enum Part { kLatent, kPool, kRings, kTail, kParts };

// (unit 6) The drafter's parts, after the conversation's (docs/design/HY4-ON-HOST.md 2: `hring` the trunk's last
// states, then the MTP block's rows as an indexed layer's): declared with the conversation's where the pack
// carries the MTP block and drafting is on (mtp_block's gate); parts_of() says how many a call carries.
enum DraftPart { kHring, kMtpLatent, kMtpPool, kMtpRing, kDraftParts = 4 };

inline int parts_of(bool draft) { return kParts + (draft ? kDraftParts : 0); }

inline std::vector<StatePart> state_parts(const ::hy4::Geo& g, const ::hy4::StateShape& s, int dev) {
    const int nix = s.indexed();
    const LayerRange all{0, g.n_layer};
    std::vector<StatePart> p((size_t) kParts);
    p[kLatent].name = "latent";
    p[kLatent].bytes_per_cell = s.latent_cell() * (uint64_t) nix;
    p[kLatent].blocks = nix;
    p[kPool].name = "ix_pool";
    p[kPool].bytes_per_cell = s.pool_cell() * (uint64_t) nix;
    p[kPool].blocks = nix;
    p[kRings].name = "rings";
    p[kRings].fixed_bytes = s.rings_bytes();
    p[kTail].name = "tail";
    p[kTail].tiers = Tier::host;
    p[kTail].fixed_bytes = ::hy4::kStateTail * sizeof(int32_t);
    for (StatePart& x : p) x.layers = all, x.dev = x.tiers == Tier::host ? -1 : dev;
    // (unit 6) the drafter's parts: hring fixed (the rings' rows - a restore's slack is one chunk, as the rings'),
    // the MTP block's latent rows and pooled keys per cell (an indexed layer's, one run), its value | gate ring
    // fixed.  A fixed part's layers are not read per cell (mm3's dspark_ring's note, mm3_spec.hpp) - the whole
    // range as the trunk's.
    if (s.draft) {
        p.resize((size_t) kParts + kDraftParts);
        StatePart& h = p[(size_t) kParts + kHring];
        h.name = "hring";
        h.fixed_bytes = s.hring_b;
        StatePart& ml = p[(size_t) kParts + kMtpLatent];
        ml.name = "mtp_latent";
        ml.bytes_per_cell = s.mtp_kv_b;
        StatePart& mp = p[(size_t) kParts + kMtpPool];
        mp.name = "mtp_pool";
        mp.bytes_per_cell = s.mtp_pool_b;
        StatePart& mr = p[(size_t) kParts + kMtpRing];
        mr.name = "mtp_ring";
        mr.fixed_bytes = s.mtp_ring_b;
        for (int i = kParts; i < kParts + (int) kDraftParts; ++i)
            p[(size_t) i].layers = all, p[(size_t) i].dev = dev;
    }
    return p;
}

struct Weights {
    std::vector<WeightGroup> must;      // on the card
    std::vector<ExpertGroup> experts;
    uint64_t must_bytes = 0, expert_bytes = 0;
    int64_t slots = 0;
};

// The card's weights as the engine's plan counts them (hy4_model.cu dense_bytes / expert_bytes): 256 bytes of rounding a
// matrix, a trunk BF16 matrix twice (F32 on the card), 768 an expert.  The token embeddings and the n-gram table stay in
// the file.  The vision tower (unit 7) is no card weight either: its weights stay in host memory (the pack's mapping)
// and an encode copies them to the card a stage at a time - its device room is the vision loan (describe()'s
// VisionSpec::peak_bytes), booked by the host's plan, not here.  The MTP block (unit 6) is not here either: its room is
// booked by mtp_room() where drafting is on, as the engine's plan books it (mtp_plan_bytes).
inline Weights weights(const ::hy4::Pack& pk) {
    const ::hy4::Geo& g = pk.g;
    Weights w;
    std::vector<uint64_t> dense((size_t) g.n_layer, 0), exps((size_t) g.n_layer, 0);
    std::vector<std::string> quant((size_t) g.n_layer);
    uint64_t head = 0;
    for (const auto& [n, t] : pk.t) {
        if (n.rfind("blk.", 0) == 0) {
            const int il = std::atoi(n.c_str() + 4);
            if (il < 0 || il >= g.n_layer) continue;
            if (n.find("_exps.") != std::string::npos) {
                exps[(size_t) il] += t.bytes;
                if (n.find("gate_exps") != std::string::npos) quant[(size_t) il] = t.type;
            } else {
                dense[(size_t) il] += t.bytes * (t.type == "BF16" ? 2 : 1) + 256;
            }
        } else if (n.rfind("output", 0) == 0) {
            head += t.bytes + 256;
        }
    }
    for (int il = 0; il < g.n_layer; ++il) {
        w.must.push_back({"blk." + std::to_string(il), dense[(size_t) il], "", {il, il + 1}});
        w.must_bytes += dense[(size_t) il];
        if (il < g.n_dense_lead || exps[(size_t) il] == 0) continue;
        const uint64_t each = exps[(size_t) il] / (uint64_t) g.n_expert + 768;
        w.experts.push_back({{il, il + 1}, g.n_expert, each, quant[(size_t) il], 0});
        w.expert_bytes += each * (uint64_t) g.n_expert;
        w.slots += g.n_expert;
    }
    w.must.push_back({"output", head, "", {g.n_layer, g.n_layer}});
    w.must_bytes += head;
    return w;
}

// The largest routed expert as the engine's plan counts it.
inline uint64_t largest_expert(const Weights& w) {
    uint64_t b = 0;
    for (const ExpertGroup& e : w.experts) b = std::max(b, e.bytes_per_expert);
    return b;
}

// The card's buffers beside the weights: the engine's own sum for the step's (hy4_scratch.hpp), what the first request
// still allocates, and a prompt's staging slots for the experts that are not on the card.  The dense prompt span at its
// base, or at the one HY4_DENSE_MAX names: the engine takes a longer one by itself only from room its plan leaves over.
inline uint64_t work_bytes(const ::hy4::Pack& pk, const Weights& w, int64_t max_context) {
    auto num = [](const char* name) {
        const char* v = std::getenv(name);
        return v ? std::atoi(v) : 0;
    };
    ::hy4::ScratchIn in;
    in.T = (size_t) kChunk;
    const int sub = num("SAGUARO_HY4_ATTN_SUB");
    in.A = sub > 0 && sub < kChunk ? (size_t) sub : in.T;
    in.max_ctx = state_context(pk.g, max_context);
    in.dense_max = (size_t) std::max(::hy4::kScrDenseBase, std::min(::hy4::kScrDenseTop, num("SAGUARO_HY4_DENSE_MAX")) / 8 * 8);
    in.lat16 = num("SAGUARO_HY4_LAT16") != 0;
#if defined(MAYA_USE_HIP)
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    return ::hy4::scratch_bytes(pk.g, pk.eg, in) + ::hy4::first_use_bytes(in.T, hip) + largest_expert(w) * ::hy4::kScrStage;
}

// The environment's switches that would make the engine other than declared: said before the load, not after it.
inline bool env_fits(const ::hy4::Geo& g, int64_t max_context, const ::hy4::StateShape& s, std::string& err) {
    if (const char* e = std::getenv("SAGUARO_HY4_RING_SLACK"); e && *e) {
        const int64_t ring = ::hy4::state_ring(state_context(g, max_context), g.n_swa, std::max(0, std::atoi(e)), kChunk);
        if (ring != s.ring) {
            err = std::string("SAGUARO_HY4_RING_SLACK=") + e + " makes rings of " + std::to_string(ring) +
                  " positions, the conversations' have " + std::to_string(s.ring) + ": unset it on this path";
            return false;
        }
    }
    if (const char* e = std::getenv("SAGUARO_HY4_PSTREAM"); e && std::atoi(e) != 0) {
        err = "SAGUARO_HY4_PSTREAM keeps pinned copies of the experts in RAM that the host's plan does not count: "
              "unset it on this path";
        return false;
    }
    return true;
}

// The RAM the CPU lane may take for copies of its experts re-coded at 4 bits (hy4_model.cu q4x_start: the IQ2_XXS form only,
// nine quarters of its bytes at most, a quarter of the machine's RAM, SAGUARO_HY4_Q4X=0 none, SAGUARO_HY4_Q4X_GB at most).
// The experts themselves are read through the page cache, which gives way by itself: not booked.
inline uint64_t copies_bytes(const Weights& w, uint64_t ram_total) {
    const char* mode = std::getenv("SAGUARO_HY4_Q4X");
    if (mode && std::atoi(mode) != 1 && std::atoi(mode) != 2) return 0;
    uint64_t b = 0;
    for (const ExpertGroup& e : w.experts) {
        if (e.quant != "IQ2_XXS") return 0;   // (every layer of the form, or none)
        b += e.bytes_per_expert * (uint64_t) e.n / 4 * 9;
    }
    uint64_t most = ram_total / 4;
    if (const char* gb = std::getenv("SAGUARO_HY4_Q4X_GB")) most = (uint64_t) (std::max(0.0, std::atof(gb)) * 1e9);
    return std::min(b, most);
}

inline int64_t answer_reserve_cells() {
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve)
        if (std::string_view(kFamily) == row.family) return row.cells;
    return 32768;
}

// (unit 2, SAGUARO_HY4_DEV_LOGITS=1) The logits window stays on the card: the placement says so and the host puts
// its window (and its picker) on the head's card; the engine's copy then runs card to card.  Off until measured on
// a card: the window in host memory, the picks on the host, as unit 1 had it.
inline bool dev_logits_on() {
    const char* e = std::getenv("SAGUARO_HY4_DEV_LOGITS");
    return e != nullptr && std::atoi(e) == 1;
}

// (unit 3, SAGUARO_HY4_ROWS=1) The decode step's rows run in one window over the conversations' memory each (the
// engine's forward_rows); off: the rows one after the other, as unit 1 had it.  Off until measured on a card.
inline bool rows_on() {
    const char* e = std::getenv("SAGUARO_HY4_ROWS");
    return e != nullptr && std::atoi(e) == 1;
}

// (hy4-joined-144) The host family's joined pass: a step's rows - several chats' - run in ONE window over the
// conversations' memory each (the engine's forward_rows, unit 3), as the other host families run a step's rows
// (ik2's joined pass, the SAGUARO_IK2_HOST_JOIN path's; ds4's engine window over the rows).  A chat alone takes
// the same path: one row is the window the single-conversation path runs.  Off (default) until measured on a
// card: the rows one after the other, as unit 1 had it.  SAGUARO_HY4_ROWS (unit 3's own switch) enables the same
// pass; with the drafter on the step's rows run one after the other whichever is on (the engine's forward_rows
// refuses the drafter's hring - the joined pass cannot carry the drafts, hy4_model.cu's refusal).
inline bool join_on() {
    const char* e = std::getenv("SAGUARO_HY4_HOST_JOIN");
    return e != nullptr && std::atoi(e) == 1;
}

// (unit 4, SAGUARO_HY4_GIVE_WAY=1) The expert VRAM gives way to the chats' growth: the load keeps the chats' memory
// at their first cells (the Store's initial_cells) and reserves each layer's expert slots in blocks behind one range
// each; a growing chat asks the engine for the room back (Model::give_vram) and a quiet point takes it back
// (Model::take_vram).  Off until measured on a card: the defaults - the full context kept out of the experts at the
// load, Impl::give_way freeing whole layers when an allocation fails.
inline bool give_way_on() {
    const char* e = std::getenv("SAGUARO_HY4_GIVE_WAY");
    return e != nullptr && std::atoi(e) == 1;
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = kArch;
    s.answer_reserve = answer_reserve_cells();
    return s;
}

inline ModelSpec describe(const Geometry& geo, const ModelConfig& cfg) {
    const ::hy4::Geo& g = geo.pack.g;
    ModelSpec s = empty_spec();
    s.info.name = geo.name;
    s.info.trained_context = g.context;
    s.info.vocab = g.n_vocab;
    s.info.layers = g.n_layer;
    s.caps.parallel = {ParallelMode::cpu_lane};
    s.det = DeterminismClass::E1;   // (an expert's sums differ in rounding between the card and the CPU)
    // (unit 6) the MTP block's drafts: the host asks (--draft above 0, 0 by default - off until a card run
    // measures it) and the pack carries the block as an indexed layer (mtp_block's gate).  Then the conversation's
    // parts carry the drafter's state (hring and the MTP block's rows) and the plan books the block's room on the
    // card; without it the parts, the caps and the room are as unit 5 left them.  One gate for the declaration
    // here and the load in bind() (mm3's draft_switch's shape, mm3_spec.hpp).
    const bool draft_asked = cfg.drafter && cfg.draft > 0;
    std::string mtp_why;
    const bool have_mtp = draft_on(cfg, g, mtp_why);
    const ::hy4::StateShape shape = state_shape(g, cfg.max_context, have_mtp);
    if (have_mtp) s.caps.drafts = {DraftKind::mtp};
    const int dev = cfg.devices.empty() ? 0 : cfg.devices.front();
    s.state = state_parts(g, shape, dev);
    Weights w = weights(geo.pack);
    uint64_t work = work_bytes(geo.pack, w, cfg.max_context);
    if (have_mtp) work += mtp_room(geo.pack, kChunk);
    s.scratch = [work](const StepShape&) { return work; };
    Placement p;
    if (cfg.devices.size() > 1) {
        p.notes.push_back("hy4: several cards are not on this path yet (docs/design/HY4-ON-HOST.md, unit 5): name one");
    } else if (!cfg.layout.empty() && cfg.layout != "single" && cfg.layout != "exec") {
        p.notes.push_back("hy4: layout '" + cfg.layout + "': this path has 'single'");
    } else {
        p.layout = "single";
        DevicePlace d;
        d.dev = dev;
        d.role = "every layer";
        d.layers = {0, g.n_layer};
        d.weight_bytes = w.must_bytes;
        d.work_bytes = work;
        d.host_bytes = ::hy4::pinned_bytes(g, geo.pack.eg, (size_t) kChunk, largest_expert(w), geo.pack.has("engram_scales")) +
                       // (unit 6) the MTP block's pinned embeddings (h_emb, Impl::load: a chunk's rows of n_embd
                       // F32 - the block dequantises its tokens' embeddings there)
                       (have_mtp ? (uint64_t) kChunk * (uint64_t) g.n_embd * 4 : 0);
        // the engine keeps the same share of every layer's experts, so a slot is the average expert
        d.cache_slots = w.slots;
        d.cache_slot_bytes = w.slots ? (w.expert_bytes + (uint64_t) w.slots - 1) / (uint64_t) w.slots : 0;
        d.cache_min_slots = 0;
        p.devices.push_back(d);
        p.expert_ram_bytes = copies_bytes(w, ::mm3::os::ram_total());
        p.logits_dev = dev_logits_on() ? dev : -1;
        p.notes.push_back("routed experts without a slot run on the CPU from the model's file (page cache)");
        if (p.logits_dev >= 0)
            p.notes.push_back("the logits window stays on the card (SAGUARO_HY4_DEV_LOGITS=1): the picks run there too");
    }
    // (unit 6) the drafter's notes: what is asked and not there says why, by name (mm3's shape); what is on says
    // what a conversation keeps and where the block's room is booked
    if (draft_asked && !have_mtp)
        p.notes.push_back("hy4: --draft " + std::to_string(cfg.draft) + " asked and " + mtp_why +
                          " - serving text only");
    else if (have_mtp) {
        const uint64_t cells = (uint64_t) state_context(g, cfg.max_context);
        const uint64_t per_conv = shape.hring_b + shape.mtp_ring_b +
                                  (shape.mtp_kv_b + shape.mtp_pool_b) * cells;
        p.notes.push_back("MTP drafts: hring and the MTP block's rows " + std::to_string(per_conv >> 20) +
                          " MB a conversation at this context on card " + std::to_string(dev) +
                          ", the block's room booked on that card");
    }
    // (unit 7, hy4-pictures-144: the tower in the pack itself - the host's picture fact: the loan of VRAM an encode
    // takes (the engine's tower's room, hy4_vision.hpp's vision_room_max) and the tokens-per-picture rule the
    // picture step counts (vision_tokens_per_picture).  The tower is the pack's own (in_pack: hy4.txt's vision.*
    // keys and the mmproj file's tensors), the family's Model encodes them (served: the engine's ::hy4::Vision
    // behind the family's Hy4Tower), and it computes on a card (on_card: the loan is VRAM).  A pack whose tower's
    // geometry is unexpected serves text only, saying why, by name (mm3's shape, mm3_spec.hpp).)
    if (::hy4::vision_in_pack(geo.pack)) {
        ::hy4::VisionGeo vg;
        std::string verr;
        if (::hy4::vision_geometry(geo.pack, vg, verr)) {
            s.caps.images = true;
            VisionSpec v;
            v.peak_bytes = ::hy4::vision_room_max(vg);
            v.tokens_per_picture = (int) ::hy4::vision_tokens_per_picture(vg);
            v.served = true;   // (the engine's tower encodes: the family's Hy4Tower)
            v.on_card = true;
            v.in_pack = true;
            s.vision = v;
            p.notes.push_back("the pack's vision tower serves pictures: a picture's room " +
                              std::to_string(v.peak_bytes >> 20) + " MB of VRAM lent while one is read, up to " +
                              std::to_string(vg.max_pixels) + " pixels a picture");
        } else {
            p.notes.push_back("hy4: the pack's vision tower is not served: " + verr);
        }
    }
    s.placement = std::move(p);
    s.must = std::move(w.must);
    s.experts = std::move(w.experts);
    return s;
}

}  // namespace saguaro::model::hy4fam
