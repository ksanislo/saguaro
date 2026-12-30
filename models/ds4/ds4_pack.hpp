// models/ds4/ds4_pack.hpp - a DS4 pack's sizes from its text headers (<pack>/ds4.txt + tensors.txt; no weight is
// read) and the declaration the model host gets from them (describe_host): the conversation's state as the engine lays
// it out per layer (src/ds4/ds4_model.hpp's HostLayout; Ds4Model::bind compares the two and refuses a difference), the
// weights and the routed experts of the one card served so far. Pure host code.
#pragma once

#include "ds4/ds4_spec.hpp"
#include "../../src/ds4/ds4_vision.cuh"
#include "../../src/ds4/ds4_work_mem.hpp"
#include "saguaro/exec/choose.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace saguaro::model::ds4 {

// (DS4_HOST_DRAFT, unit 4) the drafter's switch: SAGUARO_DS4_HOST_DRAFT=1 offers the DSpark drafter on the
// model host - the blocks' rings as a conversation's state (the `drafter_rings` part), Model::drafter(), and
// verify windows the host drives (widths, sampling and acceptance are the host's; nothing of the old draft
// loop).  Off by default; the old program (saguaro-ds4) never sets Options::host_state, so the engine's
// host-mode drafter paths stay dark without it.  bind() (ds4_runtime.cpp) says the one load line when on.
inline bool host_draft_on() {
    const char* v = std::getenv("SAGUARO_DS4_HOST_DRAFT");
    return v != nullptr && std::atoi(v) != 0;
}

// (DS4_HOST_DRAFT, unit 4) how many drafts a row of a step may offer.  The engine runs a step's verify windows
// through one forward of at most Model::verify_max() rows in all (src/ds4/ds4_model.cu's step_runs), and a row's
// window is the step's whole width - the host repeats a row's last cell past its drafts (host_loop.cpp) and this
// family cannot tell a repeat from a draft - so every conversation of a step gets an even share of that window:
// saguaro-ds4's own round takes it the same way (src/ds4/ds4_main.cpp: share = m.verify_max() / nn).  `told` is
// ModelConfig::draft (-1: the drafter's own most), `block` the engine's Model::draft_block().  0: no drafts fit and
// the host offers none; ds4_runtime.cpp's max_drafts() answers it and decode() refuses a step past the window.
inline int draft_width(int block, int told, int verify_max, int seqs) {
    int d = block;
    if (told >= 0) d = std::min(d, told);
    return std::max(0, std::min(d, verify_max / std::max(1, seqs) - 1));
}

struct Pack {
    Geometry g;
    std::string arch, format;
    int window = 0, engram_ngram = 0, engram_heads = 0, engram_hd = 0;
    int mtp_blocks = 0;               // the DSpark blocks the tensors hold
    uint64_t dense_bytes = 0;         // the trunk's tensors but the routed experts
    uint64_t expert_bytes = 0;        // every routed expert of the trunk
    uint64_t expert_max = 0;          // the largest one (a cache slot)
    uint64_t mtp_bytes = 0;           // the drafter's blocks, experts included (unit 4 loads them on the host)
    uint64_t host_bytes = 0;          // the token embedding and the Engram tables: never on the card
    int64_t experts = 0;              // the routed experts counted
    maya::ds4::WorkGeo work;          // what the engine's own buffers are sized by (ctx: describe_host's)
    maya::ds4::VisionGeo vision;      // (unit 6) the tower's geometry as load_vision reads it (valid: g.vision)
};

// "layers.<il>.ffn.experts.<e>.<role>" -> il, e
inline bool expert_name(const std::string& n, int& il, int& e) {
    int at = 0;
    return std::sscanf(n.c_str(), "layers.%d.ffn.experts.%d.%n", &il, &e, &at) == 2 && at > 0;
}

// The pack's sizes. False + err: a header missing, a tensor line that does not parse, experts missing.
inline bool read_pack(const std::string& dir, Pack& p, std::string& err) {
    std::vector<std::pair<std::string, std::string>> kv;
    if (!parse_ds4_txt(dir, kv, err)) return false;
    p.g = geometry_from_ds4_txt(dir, err);
    if (!err.empty()) return false;
    std::string d = dir;   // (the pack is the folder <model>/maya-ds4: the model's name is the folder above it)
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    const size_t cut = d.find_last_of('/');
    p.g.name = d.substr(cut == std::string::npos ? 0 : cut + 1);
    if (p.g.name == "maya-ds4" && cut != std::string::npos && cut > 0) {
        const size_t up = d.find_last_of('/', cut - 1);
        p.g.name = d.substr(up == std::string::npos ? 0 : up + 1, cut - (up == std::string::npos ? 0 : up + 1));
    }
    p.arch = get_str(kv, "arch");
    p.format = get_str(kv, "format");
    p.window = (int) get_num(kv, "sliding_window");
    if (std::ifstream e(dir + "/engram.bin", std::ios::binary); e) {   // (the engine's source of the look-back)
        char magic[4] = {};
        int32_t hdr[6] = {};
        e.read(magic, 4);
        e.read((char*) hdr, sizeof hdr);
        if (!e || std::memcmp(magic, "DSE1", 4) != 0 || hdr[2] < 0 || hdr[2] > 64) {
            err = dir + "/engram.bin: unreadable (not DSE1)";
            return false;
        }
        p.engram_ngram = hdr[2], p.engram_heads = std::max(0, hdr[3]), p.engram_hd = std::max(0, hdr[4]);
    } else if (p.arch != "ernie55") {
        err = dir + "/engram.bin: not found";
        return false;
    }
    const double factor = std::atof(get_str(kv, "rope_scaling.factor", "1").c_str());
    if (factor > 1) p.g.trained_context = (int64_t) ((double) p.g.trained_context * factor);

    {
        maya::ds4::WorkGeo& w = p.work;
        auto n = [&](const char* k) { return (size_t) std::max<int64_t>(0, (int64_t) get_num(kv, k)); };
        w.vocab = n("vocab_size"), w.dim = n("hidden_size"), w.hc = n("hc_mult"), w.heads = n("num_attention_heads");
        w.hd = n("head_dim"), w.q_lora = n("q_lora_rank"), w.o_lora = n("o_lora_rank"), w.o_groups = n("o_groups");
        w.ff = n("moe_intermediate_size"), w.win = n("sliding_window"), w.ix_heads = n("index_n_heads");
        w.ix_hd = n("index_head_dim"), w.ix_topk = n("index_topk"), w.cand_topk = n("candidate_topk_blocks");
        w.cand_blk = n("candidate_block_size"), w.cand_src = !get_str(kv, "candidate_source_layer_id").empty() &&
                                                             std::atoi(get_str(kv, "candidate_source_layer_id").c_str()) >= 0;
        w.eg_layers = p.engram_ngram > 0 ? split_ints(get_str(kv, "engram_layer_ids")).size() : 0;
        w.eg_cols = (size_t) (std::max(1, p.engram_ngram) - 1) * (size_t) p.engram_heads, w.eg_hd = (size_t) p.engram_hd;
    }

    std::ifstream f(dir + "/tensors.txt");
    if (!f) {
        err = dir + "/tensors.txt: not found";
        return false;
    }
    std::vector<uint64_t> eb((size_t) std::max(0, p.g.layers) * (size_t) std::max(0, p.g.n_experts), 0);
    std::string line;
    int no = 0;
    bool has_vw = false;   // (unit 6) the tower's defining tensor, vision.patch_embed.proj.weight (load_vision's own)
    while (std::getline(f, line)) {
        ++no;
        std::istringstream ss(line);
        std::string t, name, type;
        long long file = -1;
        unsigned long long off = 0, bytes = 0;
        if (!(ss >> t) || t != "t") continue;
        if (!(ss >> name >> type >> file >> off >> bytes)) {
            err = dir + "/tensors.txt line " + std::to_string(no) + ": not `t <name> <type> <file> <offset> <bytes>`";
            return false;
        }
        int il = 0, e = 0;
        if (name == "vision.patch_embed.proj.weight") has_vw = true;
        else if (name.rfind("mtp.", 0) == 0) {
            p.mtp_bytes += bytes;
            p.mtp_blocks = std::max(p.mtp_blocks, std::atoi(name.c_str() + 4) + 1);
        } else if (expert_name(name, il, e)) {
            if (il < 0 || il >= p.g.layers || e < 0 || e >= p.g.n_experts) {
                err = dir + "/tensors.txt line " + std::to_string(no) + ": " + name + " is past ds4.txt's " +
                      std::to_string(p.g.layers) + " layers of " + std::to_string(p.g.n_experts) + " experts";
                return false;
            }
            eb[(size_t) il * (size_t) p.g.n_experts + (size_t) e] += bytes;
        } else if (name.find(".engram.embed.") != std::string::npos || name == "embed.weight") {
            p.host_bytes += bytes;      // (the Engram tables: read from the files; the embedding: host rows)
        } else if (name.rfind("vision.", 0) != 0 && name.rfind("aligner.", 0) != 0 && name.rfind("image_", 0) != 0) {
            p.dense_bytes += bytes;     // (the tower's are its own program's)
        }
    }
    for (int il = 0; il < p.g.layers; ++il)
        for (int e = 0; e < p.g.n_experts; ++e) {
            const uint64_t b = eb[(size_t) il * (size_t) p.g.n_experts + (size_t) e];
            if (b == 0) {
                if (il < p.g.dense_layers) continue;
                err = dir + "/tensors.txt: layer " + std::to_string(il) + " expert " + std::to_string(e) + " is not in it";
                return false;
            }
            p.expert_bytes += b, p.expert_max = std::max(p.expert_max, b), ++p.experts;
        }
    if (p.dense_bytes == 0) {
        err = dir + "/tensors.txt: no weights";
        return false;
    }
    // (ds4-pictures-144 unit 6) the pack's vision tower's facts, under the engine's own condition for having one
    // (load_vision, ds4_model.cu:13685-13690: the layers, the image token, the patch embedding's tensor) and its
    // geometry's keys and defaults (the same lines: the tower's dim / heads / inter / patch / merge / theta /
    // max_tokens, the aligner's out the text model's width).  The room one encode lays itself out in
    // (vision_room_max, ds4_vision.cuh - the engine's load's carve re-derived) is the plan's loan; the pinned
    // weights (vision_host_bytes) book as host bytes.  A pack whose tower's keys are broken serves text only,
    // as the engine reads it (load_vision's "none" or its refusal).
    if (p.g.vision) {
        // (the engine's Pack::num reads ds4.txt's numbers with atof, ds4_model.cu:542 - a float key like
        // rope_theta's 10000.0 reads the same here)
        const auto num = [&](const char* k, double def) {
            const std::string v = get_str(kv, k);
            return v.empty() ? def : std::atof(v.c_str());
        };
        const int64_t vl = (int64_t) num("vision.num_hidden_layers", 0);
        const int64_t tok = (int64_t) num("image_token_id", -1);
        const int64_t vd = (int64_t) num("vision.hidden_size", 1024);
        const int64_t vh = (int64_t) num("vision.num_attention_heads", 16);
        p.vision.layers = (int) vl;
        p.vision.dim = (int) vd;
        p.vision.heads = (int) vh;
        p.vision.inter = (int) (int64_t) num("vision.intermediate_size", 2816);
        p.vision.patch = (int) (int64_t) num("vision.patch_size", 14);
        p.vision.merge = (int) (int64_t) num("vision.downsample_ratio", 3);
        p.vision.theta = (float) num("vision.rope_theta", 10000.0);
        p.vision.max_tokens = (int) (int64_t) num("vision.max_image_tokens", 1024);
        p.vision.out = (int) p.work.dim;   // (load_vision: vg.out = g.dim - the text model's width)
        const int64_t hd = vh > 0 ? vd / vh : 0;
        const bool covered = vl > 0 && tok >= 0 && has_vw && hd * vh == vd && hd % 4 == 0 && p.vision.patch > 0 &&
                             p.vision.merge > 0 && p.vision.max_tokens >= 5;
        if (covered) {
            p.g.vision_peak_bytes = (int64_t) maya::ds4::vision_room_max(p.vision);
            p.g.vision_host_bytes = (int64_t) maya::ds4::vision_host_bytes(p.vision);
            p.g.vision_tokens_per_picture = p.vision.max_tokens;
        } else {
            p.g.vision = false;   // (the engine reads the pack as text: no tower, no fact)
        }
    }
    p.g.has_drafter = p.g.has_drafter && p.mtp_blocks > 0;
    p.g.weights_bytes_per_layer = p.g.layers > 0 ? (int64_t) (p.dense_bytes / (uint64_t) p.g.layers) : 0;
    p.g.expert_bytes = (int64_t) p.expert_max;
    return true;
}

// ---- the conversation's state as the engine lays it out (one card, the trunk) ------------------------------

// The window ring's row (kKvFp8: d codes, d/32 scales, padded to 16; ds4_kernels.cuh's kv_row_bytes).
constexpr uint64_t win_row_bytes(int d) { return d <= 0 ? 0 : ((uint64_t) d + (uint64_t) d / 32 + 15) / 16 * 16; }

struct StateLayout {
    struct Source {
        int layer = 0, ratio = 1;
        bool ik = false;   // an indexer layer reads this source: its index keys are kept
    };
    std::vector<Source> sources;
    uint64_t win_bytes = 0;                // a layer's window ring
    std::vector<uint64_t> comp_bytes;      // [layer] a compressor's partial group, kv and score each (0: none)
    uint64_t ckv_row = 0, ik_row = 0;      // a row a completed group of `ratio` positions
    int tail = 0;                          // the Engram's look-back, tokens
    // the rings part: per layer win, kv, score, each on a 256-byte boundary
    std::vector<uint64_t> win_at, kv_at, score_at;
    uint64_t rings_bytes = 0;
    // (DS4_HOST_DRAFT, unit 4) the DSpark blocks' rings: one window ring a block a conversation
    // (window x win_row_bytes(head_dim), as the engine lays each out), 0 when the drafter is off or the pack
    // carries no blocks.  The `drafter_rings` part is this many bytes, fixed.
    int drafter_rings = 0;
    uint64_t drafter_ring_bytes = 0;
    uint64_t drafter_rings_bytes = 0;
};

// A cell's share of a source's rows: rows [0, pos / ratio) end within pos cells.
constexpr uint64_t cell_bytes(uint64_t row, int ratio) { return (row + (uint64_t) ratio - 1) / (uint64_t) ratio; }

inline bool state_layout(const Pack& p, StateLayout& s, std::string& err) {
    const Geometry& g = p.g;
    if (g.layers <= 0 || (int) g.compress_ratios.size() < g.layers || g.head_dim <= 0 || p.window <= 0) {
        err = "ds4.txt: num_hidden_layers, compress_ratios (one a layer), head_dim and sliding_window are needed";
        return false;
    }
    auto has = [](const std::vector<int>& v, int il) { return std::find(v.begin(), v.end(), il) != v.end(); };
    s.win_bytes = (uint64_t) p.window * win_row_bytes(g.head_dim);
    s.ckv_row = ckv_row_bytes(g.head_dim), s.ik_row = ik_row_bytes(g.index_head_dim);
    s.tail = std::max(0, p.engram_ngram - 1);
    uint64_t at = 0;
    auto put = [&at](uint64_t bytes) {
        const uint64_t a = at;
        at += (bytes + 255) / 256 * 256;
        return a;
    };
    for (int il = 0; il < g.layers; ++il) {
        const int r = g.compress_ratios[(size_t) il];
        const bool src = has(g.kv_source_layers, il);
        if (src && r < 1) {
            err = "layer " + std::to_string(il) + ": a KV source of compress ratio " + std::to_string(r);
            return false;
        }
        if (src) s.sources.push_back({il, r, false});
        if (r > 0 && (s.sources.empty() || s.sources.back().ratio != r)) {
            err = "layer " + std::to_string(il) + ": compress ratio " + std::to_string(r) +
                  " without a KV source of that ratio before it";
            return false;
        }
        if (r > 0 && has(g.index_source_layers, il)) s.sources.back().ik = true;
        const uint64_t comp = src && r > 1 ? (uint64_t) r * (uint64_t) g.head_dim * 4 : 0;
        s.comp_bytes.push_back(comp);
        s.win_at.push_back(put(s.win_bytes));
        s.kv_at.push_back(comp ? put(comp) : 0);
        s.score_at.push_back(comp ? put(comp) : 0);
    }
    s.rings_bytes = at;
    // (DS4_HOST_DRAFT, unit 4) the DSpark blocks' rings: the engine lays one window ring a block a
    // conversation out (g.win rows of win_rb() = kv_row_bytes(kKvFp8, head_dim)); sized here the same way.
    // Gated on the switch so the layout matches what bind() loads (the engine carries no blocks without it).
    if (host_draft_on() && g.has_drafter && p.mtp_blocks > 0) {
        s.drafter_rings = p.mtp_blocks;
        s.drafter_ring_bytes = (uint64_t) p.window * win_row_bytes(g.head_dim);
        s.drafter_rings_bytes = (uint64_t) p.mtp_blocks * s.drafter_ring_bytes;
    }
    return true;
}

// The state parts, in the order Ds4Model reads them: rings, a kv part a source, an index part a source that keeps
// keys, the Engram's tail (host; absent without an Engram), and - with the drafter on (DS4_HOST_DRAFT, unit 4) -
// the DSpark blocks' rings (the drafter_rings part, last; card memory the engine points the blocks' rows at).
inline std::vector<StatePart> host_state(const Pack& p, const StateLayout& s, int dev) {
    std::vector<StatePart> v;
    auto part = [&](std::string name, uint64_t cell, uint64_t fixed, int il) {
        StatePart q;
        q.name = std::move(name);
        q.tiers = Tier::vram;
        q.bytes_per_cell = cell, q.fixed_bytes = fixed;
        q.layers = il < 0 ? LayerRange{0, p.g.layers} : LayerRange{il, il + 1};
        q.dev = dev;
        v.push_back(q);
    };
    part("rings", 0, s.rings_bytes, -1);
    for (const auto& c : s.sources) part("kv." + std::to_string(c.layer), cell_bytes(s.ckv_row, c.ratio), 0, c.layer);
    for (const auto& c : s.sources)
        if (c.ik) part("index_keys." + std::to_string(c.layer), cell_bytes(s.ik_row, c.ratio), 0, c.layer);
    if (s.tail > 0) {
        part("engram_tail", 0, (uint64_t) s.tail * 4, -1);
        v.back().tiers = Tier::host;
        v.back().dev = kAnyDevice;
    }
    if (s.drafter_rings > 0) part("drafter_rings", 0, s.drafter_rings_bytes, -1);   // (unit 4: card, like the rings)
    return v;
}

// The engine's own buffers beside the weights, by its own sizes (src/ds4/ds4_work_mem.hpp). The prompt path's rows lie
// in expert slots where the pack is a GGUF and the card's room for experts holds them twice; else they are its own.
struct Work {
    uint64_t window = 0, chunk = 0, ring = 0, multi = 0, own_kv = 0;   // (own_kv: the load's own small conversation)
    uint64_t lane = 0;      // the pulls' slots, only on a card that does not hold every expert
    uint64_t pinned = 0;    // host: the embedding as BF16 rows, a prompt chunk's rows, the stages
    uint64_t engram = 0;    // host: the Engram rows' cache (plain RAM)
    uint64_t vision = 0;    // (ds4-pictures-144 unit 6) host: the vision tower's pinned weights (0: no tower)
    uint64_t spec = 0;      // (DS4_HOST_DRAFT, unit 4) card: the verify windows' backups, with the drafter on
    size_t rows = 0;        // the prompt chunk planned: the engine takes no longer one (Options::host_chunk)
    bool lends = false;     // its rows lie in expert slots
    uint64_t card() const { return window + chunk + ring + multi + own_kv + spec; }
    uint64_t host() const { return pinned + engram + vision; }
};
inline constexpr int64_t kOwnKvPositions = 4096;     // (ds4_model.cu's kHostScratch)

inline constexpr int64_t kLoadCells = 4096;

// (ds4-read-yield-145 step 2) The load's cells: what a conversation holds when the read starts - the host's Store
// begins every chat at min(ctx, 4096) (host_main.cpp's cells0 / StoreConfig::initial_cells) and it grows from
// there.  With the give-way on the experts give their room back to the growing chats (SAGUARO_DS4_HOST_GIVE_WAY,
// unit 2), so the load's cells - not the whole context - are what the card really holds beside the experts at the
// load.
inline int64_t load_cells(int64_t ctx) { return std::max<int64_t>(1, std::min<int64_t>(ctx, kLoadCells)); }

// (ds4-read-yield-145 step 2) SAGUARO_DS4_HOST_GIVE_WAY, the engine's own switch (src/ds4/ds4_model.cu's
// host_give_way_env reads it through saguaro_env, so the name carries the prefix; unset or 0 the only off, off
// until measured on a card).  The family reads it the same way, so the plan prices the load the way the engine
// sizes it - as ik2's host_give() does for its own (ik2_spec.hpp).
inline bool host_give_way() {
    const char* v = std::getenv("SAGUARO_DS4_HOST_GIVE_WAY");
    return v != nullptr && std::atoi(v) != 0;
}

// vram 0: not known, the rows booked as the engine's own
inline Work work_of(const Pack& p, const StateLayout& s, int64_t ctx, uint64_t vram, int chats = 1) {
    maya::ds4::WorkGeo g = p.work;
    g.ctx = (size_t) std::max<int64_t>(1, ctx);
    const bool files = p.format == "gguf";   // (its experts read in place: only then may they lend, and stream)
    const auto on = [](const char* k) { const char* v = std::getenv(k); return v == nullptr || std::atoi(v) != 0; };
    Work w;
    w.window = maya::ds4::window_work_bytes(g);
    w.ring = maya::ds4::ring_work_bytes((size_t) p.expert_max);
    w.multi = maya::ds4::multi_work_bytes(g, (size_t) s.ckv_row, (size_t) s.ik_row);
    w.own_kv = s.rings_bytes;
    for (const auto& c : s.sources) {
        const uint64_t rows = (uint64_t) std::min<int64_t>((ctx + c.ratio - 1) / c.ratio, kOwnKvPositions / c.ratio) + 1;
        w.own_kv += (rows * s.ckv_row + 255) / 256 * 256 + (c.ik ? (rows * s.ik_row + 255) / 256 * 256 : 0);
    }
    w.lane = files ? 16 * ((p.expert_max + 255) / 256 * 256) : 0;
    // (DS4_HOST_DRAFT, unit 4) the verify windows' backups, with the drafter on.  The engine allocates them at the
    // load once spec_bufs() stands (src/ds4/ds4_model.cu's layer_state, :8522 and :8631): a trunk layer's ring
    // backups (kWin rows of a ring row), and on a KV source of ratio > 1 its compressor's snapshot (a ratio group a
    // conversation) and its rows (kWin of them) - and the DSpark blocks' own window rings, which seq_attach points
    // at the host's `drafter_rings` part instead.  Booked so the plan's work_bytes is what the load really takes:
    // ds4_runtime.cpp's bind compares the two and says a difference (ref/RULES.md's "book every new buffer").  The
    // head device's own few stay out - d.tap's rows of the hidden state, d_confv, d_ints, d_specq (:5528-5530),
    // under a MiB between them; `taken` below stays as it was (it never carried the blocks' weights either), so the
    // prompt chunk's rows are planned as before.
    if (s.drafter_rings > 0) {
        using namespace maya::ds4::work_mem;
        const uint64_t hd = (uint64_t) p.g.head_dim, kwin = W;
        const auto round256 = [](uint64_t b) { return (b + 255) / 256 * 256; };
        Sum sum;
        sum.add((size_t) p.g.layers, round256(kwin * win_row_bytes(p.g.head_dim)));   // the trunk layers' ring backups
        for (const auto& c : s.sources)
            if (c.ratio > 1) {
                sum.add((size_t) 2 * c.ratio * hd * (size_t) std::max(1, chats), 4);   // c_snap
                sum.add((size_t) 2 * kwin * hd, 4);                                   // c_rows
            }
        sum.add((size_t) s.drafter_rings, round256(s.drafter_ring_bytes));   // the blocks' own window rings
        w.spec = sum.n;
    }
    // what the card has for experts, as bind() keeps it free: every chat's whole context's K/V with the give-way
    // off (the worst case, and what bind()'s host_state_bytes reserves), the load's cells with it on - the chats
    // grow from there and the experts give their room back as they do (unit 2), so the read chunk is priced off
    // the load's too (ds4-read-yield-145 step 2: the documented "shorter chunk than saguaro-ds4, slower long
    // reads" was this price)
    const bool give = host_give_way();
    const uint64_t slabs = maya::ds4::chunk_work_bytes(g, (size_t) vram, 0);
    const uint64_t n = (uint64_t) std::max(1, chats);
    const auto taken_at = [&](int64_t cells_at) {
        uint64_t cells = 0;
        for (const auto& c : s.sources)
            cells += (uint64_t) (cells_at / c.ratio + 1) * (s.ckv_row + (c.ik ? s.ik_row : 0));
        return p.dense_bytes + w.window + slabs + w.ring + w.multi + w.own_kv + w.lane + n * (s.rings_bytes + cells) +
               (n + 1) * g.vocab * 4;
    };
    const auto pick_of = [&](uint64_t taken) {
        maya::ds4::ChunkPick q;
        if (files && on("SAGUARO_DS4_BORROW") && on("SAGUARO_DS4_FLOW") && vram > taken)
            q = maya::ds4::chunk_pick(g, (size_t) vram, (size_t) (vram - taken));
        return q;
    };
    uint64_t taken = taken_at(give ? load_cells(ctx) : ctx);
    maya::ds4::ChunkPick pick = pick_of(taken);
    // (the chunk's buffers must still fit when the chats have grown) With the give-way on the rows must lie in the
    // experts' slots - saguaro-ds4's lent buffers (SAGUARO_DS4_BORROW): the engine borrows the tail for the run's
    // rows and hands it back after (Impl::borrow_begin / borrow_end, its loan guard giving the conversations'
    // given granules back first), the room the give-way already manages.  Where they cannot lend, the chunk keeps
    // the whole context's price and its own buffers, booked as before - the worst case, never a chunk the grown
    // chats' room cannot stand.
    if (give && !pick.lends) pick = pick_of(taken = taken_at(ctx));
    w.rows = pick.rows, w.lends = pick.lends;
    w.chunk = w.lends ? slabs : maya::ds4::chunk_work_bytes(g, (size_t) vram, w.rows);
    w.pinned = (uint64_t) g.vocab * g.dim * 2 + maya::ds4::chunk_pinned_bytes(g, w.rows) +
               maya::ds4::staging_pinned_bytes(g, (size_t) s.ckv_row, (size_t) s.ik_row, s.sources.size(), w.rows,
                                               (size_t) p.expert_max, files);
    w.engram = maya::ds4::engram_cache_bytes(g);
    // (ds4-pictures-144 unit 6) the vision tower's pinned weights (read_pack sized them from the engine's own
    // carve, vision_host_bytes): host RAM the load's cudaHostAlloc takes, booked as the plan's host bytes
    // (ref/RULES.md's "book every new buffer").  0 without a tower.
    w.vision = (uint64_t) std::max<int64_t>(0, p.g.vision_host_bytes);
    return w;
}

// The card's memory, as the host said it (0: it did not): the measured free room when the host measured it
// (topology_of's vram_free_bytes - the figure the plan's capacity is, ling-plan-figures-144 step 4; the prompt
// chunk's buffers are priced off it, the way Ling's are), else the total
inline uint64_t vram_of(const ModelConfig& cfg) {
    const int dev = cfg.devices.empty() ? 0 : cfg.devices[0];
    for (const auto& f : cfg.topology.devices)
        if (f.id == dev) return f.vram_free_bytes ? f.vram_free_bytes : f.vram_bytes;
    return 0;
}

// (ds4-layer-split-145 step 2) the card's free room, as the plan prices it (exec's plan_room_bytes: the measured
// free bytes when the host measured them, else the total).  0: neither known.
inline uint64_t room_of(const ModelConfig& cfg, int dev) {
    for (const auto& f : cfg.topology.devices)
        if (f.id == dev) return exec::plan_room_bytes(f);
    return 0;
}

// (ds4-layer-split-145 step 2) the family's per-layer costs for the layer split, from the pack's own bytes - what
// exec::split_by_costs prices a card's share against its room.  weights: the layer's dense tensors - the pack
// carries one dense total, so the even share stands per layer (a pack that prices its layers unevenly is the
// engine's load-time split's business, src/ds4/ds4_model.cu's per-Layer dense_bytes); experts: the routed
// experts' share - none on the leading dense layers (first_k_dense_replace), the expert total over the MoE
// layers else; kv_per_token: a KV source's compressed rows and index keys a position (the state layout's rows
// over the ratio) - every other layer's K/V is its window ring, fixed and bounded, which the room's host state
// already carries.  head: the last card's - the head matrix rides in the dense total, so only the engine's own
// vocab*4 logits rows and its 16 MiB reserve are booked here; tail: the first card's - the DSpark blocks (the
// drafter rides the first GPU, as the engine's split puts them).  The engram's look-back is host memory (its
// part is Tier::host), never on a card, so it is not priced.  Pure host code.
inline exec::LayerCosts host_layer_costs(const Pack& p, const StateLayout& s, int64_t ctx, bool draft) {
    exec::LayerCosts c;
    const int nl = p.g.layers;
    if (nl <= 0) return c;
    const uint64_t dense_layer = p.dense_bytes / (uint64_t) nl;
    const int dense_layers = std::max(0, std::min(p.g.dense_layers, nl));
    const int moe_layers = nl - dense_layers;
    const uint64_t expert_layer = moe_layers > 0 ? p.expert_bytes / (uint64_t) moe_layers : 0;
    c.weights.assign((size_t) nl, dense_layer);
    c.experts.assign((size_t) nl, 0);
    for (int i = dense_layers; i < nl; ++i) c.experts[static_cast<size_t>(i)] = expert_layer;
    c.kv_per_token.assign((size_t) nl, 0);
    for (const auto& src : s.sources) {
        if (src.layer < 0 || src.layer >= nl) continue;
        uint64_t kv = cell_bytes(s.ckv_row, src.ratio);
        if (src.ik) kv += cell_bytes(s.ik_row, src.ratio);
        c.kv_per_token[static_cast<size_t>(src.layer)] = kv;
    }
    c.head = (uint64_t) std::max<int64_t>(0, p.g.vocab) * 4 + (16ull << 20);
    c.tail = draft ? p.mtp_bytes : 0;
    c.ctx = ctx;
    return c;
}

// (ds4-layer-split-145 step 2) the conversation's state over several cards: every part on the card that runs its
// layer (StatePart::dev), the way host_state() lays it out for one card but per card.  The rings part - one window
// ring a layer, a compressor's partial group and rows a KV source - splits by card (each card the rings of its
// own layers); a KV source's rows and index keys sit on its source layer's card; the drafter's rings on the
// first card (where the blocks are); the Engram's tail stays host memory (Tier::host, kAnyDevice).  The Store
// reads the parts by position and places each on its dev (runtime/conv's store.cpp), so the split needs no name
// of its own.  `card_of_layer[il]` is the index into `devices` of the card running layer il.
inline std::vector<StatePart> host_state_multi(const Pack& p, const StateLayout& s,
                                               const std::vector<int>& card_of_layer,
                                               const std::vector<int>& devices) {
    std::vector<StatePart> v;
    const int nl = p.g.layers;
    const int ncards = static_cast<int>(devices.size());
    if (nl <= 0 || ncards <= 0) return v;
    auto part = [&](std::string name, uint64_t cell, uint64_t fixed, int dev, LayerRange lr) {
        StatePart q;
        q.name = std::move(name);
        q.tiers = Tier::vram;
        q.bytes_per_cell = cell, q.fixed_bytes = fixed;
        q.layers = lr;
        q.dev = dev;
        v.push_back(q);
    };
    // the rings: each card the window rings, compressors' partial groups and rows of its own layers
    std::vector<uint64_t> ring((size_t) nl, 0);
    for (int il = 0; il < nl; ++il) {
        uint64_t b = (s.win_bytes + 255) / 256 * 256;
        if (s.comp_bytes.empty() || static_cast<int>(s.comp_bytes.size()) <= il) {
            // no per-layer compressor figure: the window ring alone
        } else if (s.comp_bytes[static_cast<size_t>(il)] > 0) {
            b += 2 * ((s.comp_bytes[static_cast<size_t>(il)] + 255) / 256 * 256);
        }
        ring[static_cast<size_t>(il)] = b;
    }
    for (int c = 0; c < ncards; ++c) {
        uint64_t rb = 0;
        int cb = nl, ce = 0;
        for (int il = 0; il < nl; ++il) {
            if (card_of_layer[static_cast<size_t>(il)] == c) {
                rb += ring[static_cast<size_t>(il)];
                cb = std::min(cb, il);
                ce = std::max(ce, il + 1);
            }
        }
        if (rb > 0 && ce > cb) part("rings", 0, rb, devices[static_cast<size_t>(c)], LayerRange{cb, ce});
    }
    // a KV source's compressed rows and index keys: on the source layer's card
    for (const auto& src : s.sources) {
        if (src.layer < 0 || src.layer >= nl) continue;
        const int c = card_of_layer[static_cast<size_t>(src.layer)];
        part("kv." + std::to_string(src.layer), cell_bytes(s.ckv_row, src.ratio), 0,
             devices[static_cast<size_t>(c)], LayerRange{src.layer, src.layer + 1});
    }
    for (const auto& src : s.sources) {
        if (!src.ik || src.layer < 0 || src.layer >= nl) continue;
        const int c = card_of_layer[static_cast<size_t>(src.layer)];
        part("index_keys." + std::to_string(src.layer), cell_bytes(s.ik_row, src.ratio), 0,
             devices[static_cast<size_t>(c)], LayerRange{src.layer, src.layer + 1});
    }
    // the Engram's look-back: host memory, never a card (as host_state()'s)
    if (s.tail > 0) {
        part("engram_tail", 0, (uint64_t) s.tail * 4, kAnyDevice, LayerRange{0, nl});
        v.back().tiers = Tier::host;
        v.back().dev = kAnyDevice;
    }
    // the drafter's rings: the first card, where the blocks are (as host_state()'s, card memory)
    if (s.drafter_rings > 0) part("drafter_rings", 0, s.drafter_rings_bytes, devices[0], LayerRange{0, nl});
    return v;
}

// What the host is told. A pack that does not read, or a shape not served yet, declares no placement but its reason
// (Placement::notes): the plan says it, bind() refuses with it.  (ds4-layer-split-145 step 2) several cards named
// are a layer split, not a refusal: the family's per-layer costs (host_layer_costs) against each card's free room
// through exec's rule (exec::split_by_costs) cut the layers contiguously, every part of the conversation's state
// lands on the card that runs its layer (host_state_multi), the head on the last card's.  The layout row: "single"
// one card, "layer-split" the cards named split by that rule, "" / "exec" the same default (DS4's exec plan is a
// layer split - tensor parallel and the peer tier are later units, refused by name).
inline ModelSpec describe_host(const ModelConfig& cfg) {
    Pack p;
    StateLayout lay;
    std::string why;
    const bool ok = read_pack(cfg.pack, p, why) && (p.arch != "ernie55" || (why = "ERNIE-5.5's MLA caches are not on the model host yet", false)) &&
                    state_layout(p, lay, why);
    Geometry g = p.g;
    // (DS4_HOST_DRAFT, unit 4) the drafter is offered only with the switch on and the pack's DSpark blocks;
    // state_layout() has already sized the blocks' rings into lay (the same gate), so host_state() emits the
    // drafter_rings part with it.  (ds4-pictures-144 unit 6) the pictures ride with the pack's own tower: read_pack
    // has sized the vision facts (the loan of VRAM an encode takes, the tokens-per-picture rule, the tower's pinned
    // weights) under the engine's own condition for having one, so g.vision stands as the pack declared it.
    const bool draft = ok && host_draft_on() && g.has_drafter;
    g.has_drafter = draft;
    ModelSpec s = describe(g);
    s.caps = Caps{};
    s.caps.keep_read = true;
    // (ds4-pictures-144 unit 6) the host serves the pack's own tower's pictures: the announcement's images cap
    // (host_main.cpp's caps["images"], read off spec.vision) follows the fact, and this follows with it so the
    // --describe JSON says the same (GLM's and IK2's host declarations set it the same way).  False without a tower.
    s.caps.images = g.vision;
    if (draft) s.caps.drafts = {DraftKind::dspark};
    s.state.clear();
    Placement pl;
    pl.layout = "single";   // (ds4-layer-split-145 F4) the base set this before the ok check; the refusal
                            // path left it empty where it printed "single" (cosmetic, but a host line
                            // printing the layout would print an empty string)
    if (!ok) {
        pl.notes.push_back("ds4: " + why);
        s.placement = pl;
        return s;
    }
    // (ds4-layer-split-145 step 2) the layout row, refused by name when the host does not run it yet
    std::string layout = cfg.layout;
    if (layout.empty()) layout = "exec";
    if (layout != "single" && layout != "layer-split" && layout != "exec") {
        pl.notes.push_back("ds4: the layout '" + layout + "' is not on the model host yet (the layer split is)");
        s.placement = pl;
        return s;
    }
    const int named = static_cast<int>(cfg.devices.size());
    const int first = cfg.devices.empty() ? 0 : cfg.devices[0];
    int use = layout == "single" ? std::min(1, named) : named;
    if (use < 1) use = 1;
    const int nuse = std::min(use, named);
    std::vector<int> cards;
    cards.reserve(static_cast<size_t>(nuse));
    for (int i = 0; i < nuse; ++i) cards.push_back(cfg.devices[static_cast<size_t>(i)]);
    if (cards.empty()) cards.push_back(first);
    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : p.g.trained_context;
    const int nl = p.g.layers;
    // (ds4-layer-split-145 step 2) the split: the family's per-layer costs against each card's free room, through
    // exec's rule.  One card: every layer on it (no cuts).
    std::vector<int> cuts;
    const exec::LayerCosts costs = host_layer_costs(p, lay, ctx, draft);
    if (cards.size() > 1) {
        std::vector<uint64_t> rooms;
        for (int dev : cards) rooms.push_back(room_of(cfg, dev));
        cuts = exec::split_by_costs(costs, rooms);
    }
    // the layers each card runs, and which card each layer is on
    std::vector<LayerRange> ranges(cards.size(), LayerRange{0, 0});
    std::vector<int> card_of_layer(static_cast<size_t>(std::max(0, nl)), 0);
    {
        int prev = 0;
        for (size_t i = 0; i < cards.size(); ++i) {
            const int end = i < cuts.size() ? cuts[i] : nl;
            ranges[i] = LayerRange{prev, end};
            for (int il = prev; il < end; ++il) card_of_layer[static_cast<size_t>(il)] = static_cast<int>(i);
            prev = end;
        }
        if (prev < nl && !cards.empty()) ranges.back() = LayerRange{ranges.back().begin, nl};
    }
    // the conversation's state, every part on the card that runs its layer
    s.state = cards.size() > 1 ? host_state_multi(p, lay, card_of_layer, cards) : host_state(p, lay, first);
    if (!s.must.empty()) s.must[0].bytes = p.dense_bytes / (uint64_t) std::max(1, nl);
    pl.layout = cards.size() > 1 ? "layer-split" : "single";
    for (size_t i = 0; i < cards.size(); ++i) {
        const int dev = cards[i];
        DevicePlace d;
        d.dev = dev;
        d.layers = ranges[i];
        const int a = ranges[i].begin, b = ranges[i].end;
        // the weights the family uploads to it: its layers' dense tensors (the head matrix rides in the pack's
        // dense total, as read_pack books it) and - the first card - the DSpark blocks (DS4_HOST_DRAFT unit 4:
        // their bytes are booked as weights that must stay, so the plan's card room accounts for them; the
        // blocks' rings book apart, as the drafter_rings part's fixed bytes).  The routed experts are a cache
        // (cache_slots below), not weights that must stay, as on the one card.
        uint64_t wb = 0;
        for (int il = a; il < b; ++il) wb += costs.weights[static_cast<size_t>(il)];
        if (i == 0) wb += costs.tail;
        d.role = cards.size() == 1 ? "every layer" : "layer " + std::to_string(a) + "-" + std::to_string(b);
        d.weight_bytes = wb;
        const Work w = work_of(p, lay, ctx, room_of(cfg, dev), cfg.parallel);
        d.work_bytes = w.card();
        d.host_bytes = w.host();   // (unit 6) the embedding, the stages, the Engram cache - and the tower's pinned weights
        d.cache_stream_bytes = w.lane;
        d.cache_slot_bytes = p.expert_max;
        // the experts the host sized for this card (ModelConfig::cache_slots, one per devices entry; -1 / empty:
        // every routed expert the family's default)
        int64_t slots = p.experts;
        if (static_cast<int>(i) < static_cast<int>(cfg.cache_slots.size()) && cfg.cache_slots[static_cast<size_t>(i)] >= 0)
            slots = cfg.cache_slots[static_cast<size_t>(i)];
        d.cache_slots = slots;
        pl.devices.push_back(d);
    }
    // the experts past the cards are copied into RAM at the load: with them up to two spare slots a layer, and a GiB for the
    // few more the engine's own fill of the card may leave out of it (copy_experts copies all of them or none)
    pl.expert_ram_bytes = p.expert_bytes + 2ull * (uint64_t) std::max(0, nl) * p.expert_max + (1ull << 30);
    pl.logits_dev = cards.back();   // the head writes the logits window on the last card's
    s.placement = pl;
    return s;
}

}  // namespace saguaro::model::ds4
