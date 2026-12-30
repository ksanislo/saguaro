// models/mm3/tests/mm3_spec_test.cpp - the MiniMax-M3.1 declaration over a made-up small GGUF-style pack (6 layers, 8
// experts, 2 KB of names and a sparse file): geometry, state parts, placement, refusals, and the parts' runs as the
// engine's per-layer caches.  No GPU, no engine.
#include "mm3/mm3_runtime.hpp"
#include "mm3/mm3_spec.hpp"

#include "mm3_model.hpp"   // (HostKv and host_kv_fault - the checks of a caller's caches, Model::set_host_kv asks first)
#include "mm3_pool.hpp"    // (the resident region's slot tables - the give-way's and the take-back's mechanics)

#include "saguaro/experts/residency.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include "../../app/model_host/host_plan.hpp"   // (unit 4: the host's picture_facts - the pack's own tower is served without an mmproj file)

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

namespace sm = saguaro::model;
namespace fam = saguaro::model::mm3;
namespace mem = saguaro::mem;   // (mm3-joined-144 step 3: the planner's figures - card_demand's demand and plan())

static int g_checks = 0, g_failures = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

constexpr int kLayers = 6, kDense = 1, kExperts = 8, kDim = 256, kFf = 256, kVocab = 300;
constexpr int64_t kTrained = 65536;

// the pack: mm3.txt, tensors.txt, one file of zeros that holds every tensor.  vision: 0 none, 1 the pack's own
// tower (a small one: 64 wide, 8 heads, patch 14, merge 2, 3136 pixels at most), 2 its keys without the image
// tokens' (a geometry the tower refuses), 3 its keys without its tensor (no tower in the pack).  draft: 0 the pack
// carries no DSpark draft, >0 that many draft layers (unit 5: the ring's state part and the draft's booked bytes).
static std::string write_pack(const std::filesystem::path& dir, bool short_file = false, int topk = 16, int vision = 0,
                              int draft = 0) {
    std::filesystem::create_directories(dir);
    std::ofstream m(dir / "mm3.txt"), t(dir / "tensors.txt");
    std::string moe, sparse;
    for (int i = 0; i < kLayers; ++i) {
        moe += std::string(i ? "," : "") + (i < kDense ? "0" : "1");
        sparse += i ? ",1" : "1";
    }
    m << "hidden_size " << kDim << "\nnum_hidden_layers " << kLayers << "\nnum_attention_heads 64\nnum_key_value_heads 4\n"
      << "head_dim 128\nrotary_dim 64\nvocab_size " << kVocab << "\nnum_local_experts " << kExperts
      << "\nnum_experts_per_tok 4\nintermediate_size " << kFf << "\ndense_intermediate_size 512\nshared_intermediate_size 256\n"
      << "rope_theta 10000000.0\nrms_norm_eps 1e-06\nrouted_scaling_factor 2.0\nswiglu_alpha 1.702\nswiglu_limit 7.0\n"
      << "max_position_embeddings " << kTrained << "\nmoe_layer_freq " << moe
      << "\nsparse_attention_config.sparse_attention_freq " << sparse
      << "\nsparse_attention_config.sparse_num_index_heads 4\nsparse_attention_config.sparse_index_dim 128\n"
      << "sparse_attention_config.sparse_topk_blocks " << topk << "\nsparse_attention_config.sparse_block_size 128\n"
      << "sparse_attention_config.sparse_local_block 1\nbos_token_id 1\neos_token_id 2\nformat gguf\nquant_name tiny-mm3\n"
      << "model_dir " << dir.string() << "\n";
    if (draft) {   // (unit 5: the DSpark draft - draft_ring_geometry reads num_hidden_layers, the window here and the
                   // KV heads and head dim above; the plan's booking reads the block and the target layers the draft
                   // taps.  A small window keeps the ring's bytes small; the target layers are this pack's MoE layers.)
        m << "dspark.num_hidden_layers " << draft << "\ndspark.dflash.sliding_window 128\n"
          << "dspark.dspark_block_size 7\ndspark.dspark_target_layer_ids 1,4\n"
          << "dspark.dspark_ffn_hidden_size 256\ndspark.dspark_markov_rank 16\n";
    }
    uint64_t off = 0;
    t << "file 0 weights.bin\n";
    auto add = [&](const std::string& n, const char* ty, uint64_t bytes, int a, int b) {
        t << "t " << n << " " << ty << " 0 " << off << " " << bytes << " " << a;
        if (b) t << " " << b;
        t << "\n";
        off += bytes;
    };
    const uint64_t q8 = kDim / 32 * 34;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", "F32", kDim * 4, kDim, 0);
        add(p + "self_attn.q_proj.weight", "Q8_0", 8192 * q8, 8192, kDim);
        add(p + "self_attn.index_q_proj.weight", "Q8_0", 512 * q8, 512, kDim);
        if (l < kDense) {
            add(p + "mlp.gate_proj.weight", "Q8_0", 512 * q8, 512, kDim);
            continue;
        }
        for (int e = 0; e < kExperts; ++e)
            for (const char* r : {"w1", "w3", "w2"})   // (the last layer's experts larger: the slot is the largest's)
                add(p + "block_sparse_moe.experts." + std::to_string(e) + "." + r + ".weight", "IQ2_XXS",
                    l == kLayers - 1 ? 20000 : 17000, kFf, kDim);
    }
    add("language_model.lm_head.weight", "Q8_0", (uint64_t) kVocab * q8, kVocab, kDim);
    if (vision) {
        m << "vision.hidden_size 64\nvision.num_attention_heads 8\nvision.intermediate_size 128\n"
          << "vision.num_hidden_layers 2\nvision.patch_size 14\nvision.temporal_patch_size 2\n"
          << "vision.spatial_merge_size 2\nvision.projector_hidden_size 128\nvision.max_pixels 3136\n";
        if (vision != 2) m << "vision.image_token 3\nvision.image_start 1\nvision.image_end 2\n";
        m << "vision.image_mean 0.48145466,0.4578275,0.40821073\n"
          << "vision.image_std 0.26862954,0.26130258,0.27577711\n";
        if (vision != 3) add("vision_tower.vision_model.pre_layrnorm.weight", "F32", 64 * 4, 64, 0);
    }
    std::ofstream(dir / "weights.bin").put(0);
    std::filesystem::resize_file(dir / "weights.bin", short_file ? off - 1 : off);
    return dir.string();
}

static sm::ModelConfig config(const std::string& pack, std::vector<int> devs) {
    sm::ModelConfig c;
    c.pack = pack;
    c.devices = std::move(devs);
    c.max_context = 8192;
    c.parallel = 2;
    for (int d : c.devices) {
        saguaro::exec::DeviceFact f;
        f.id = d;
        f.vram_bytes = 16ull << 30;
        f.numa_node = d / 2;
        c.topology.devices.push_back(f);
    }
    return c;
}

static void test_declaration(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0}));
    CHECK(s.info.family == "mm3" && s.info.name == "tiny-mm3" && s.info.layers == kLayers && s.info.vocab == kVocab);
    CHECK(s.info.trained_context == kTrained && s.answer_reserve == 32768);
    CHECK(s.caps.kv_host_tier && !s.caps.images && s.caps.drafts.empty() && !s.vision);
    CHECK(s.state.size() == 5);
    uint64_t cell = 0;
    for (const sm::StatePart& p : s.state) {
        CHECK(p.blocks == kLayers && p.bytes_per_cell % p.blocks == 0 && p.fixed_bytes == 0 && p.dev == 0);
        cell += p.bytes_per_cell;
        CHECK(p.tiers == (p.name == "index.0" ? sm::Tier::vram : sm::Tier::both));
    }
    // (today's cache: K and V int8 with an F32 scale a row of 128, 4 KV heads, and a 128-value BF16 index key)
    CHECK(cell == (uint64_t) kLayers * (2 * 4 * (128 + 4) + 256));
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == -1);
    const sm::DevicePlace& d = s.placement->devices[0];
    CHECK(d.cache_slot_bytes == 3 * ::mm3::up(20000));
    CHECK(d.cache_slots == (kLayers - kDense) * kExperts && d.cache_min_slots == kLayers - kDense);
    CHECK(s.experts.size() == (size_t) (kLayers - kDense) && s.experts[0].bytes_per_expert == 3 * ::mm3::up(17000));
    // the RAM the experts may take: every one of them at its own size (the last layer's are larger), pinned, none twice
    CHECK(s.placement->expert_ram_bytes == kExperts * ((uint64_t) (kLayers - kDense - 1) * 3 * ::mm3::up(17000) + 3 * ::mm3::up(20000)) &&
          s.placement->expert_ram_pinned && !s.placement->expert_ram_whole);
    const uint64_t q8 = kDim / 32 * 34;
    CHECK(d.weight_bytes == kLayers * (kDim * 4 + (8192 + 512) * q8) + 512 * q8 + kVocab * q8 + kDim * 4);
}

static void test_placement(const std::string& pack) {
    const sm::ModelSpec one = fam::describe_family(config(pack, {0}));
    const sm::ModelSpec s = fam::describe_family(config(pack, {2, 3}));
    CHECK(s.placement && s.placement->devices.size() == 2 && s.state.size() == 10);
    if (!s.placement || s.placement->devices.size() != 2) return;
    const auto& d = s.placement->devices;
    CHECK(d[0].dev == 2 && d[1].dev == 3 && d[0].numa == 1);
    CHECK(d[0].layers.begin == 0 && d[0].layers.end == d[1].layers.begin && d[1].layers.end == kLayers);
    CHECK(d[0].weight_bytes + d[1].weight_bytes == one.placement->devices[0].weight_bytes);
    CHECK(d[0].cache_slots + d[1].cache_slots == one.placement->devices[0].cache_slots);
    uint64_t a = 0, b = 0;
    for (const auto& p : one.state) a += p.bytes_per_cell;
    std::set<std::string> names;
    for (size_t i = 0; i < s.state.size(); ++i) {
        b += s.state[i].bytes_per_cell;
        names.insert(s.state[i].name);
        CHECK(s.state[i].dev == (i < 5 ? 2 : 3));
    }
    CHECK(a == b && names.size() == 10);
    // a longer context: larger block-score buffers, the same weights
    sm::ModelConfig c = config(pack, {2, 3});
    c.max_context = 65536;
    const sm::ModelSpec l = fam::describe_family(c);
    CHECK(l.placement->devices[0].work_bytes > d[0].work_bytes);
    // past 32K also the gather slots: all 512 blocks of 1,056 bytes a position, and none without the wide read
    CHECK(d[0].read_bytes == 0 && l.placement->devices[0].read_bytes == 512ull * 128 * 1056 + 513 * 4 + 6 * fam::kPage);
    c.wide_read = false;
    const sm::ModelSpec w = fam::describe_family(c);
    CHECK(w.placement->devices[0].read_bytes == 0);
    CHECK(w.placement->devices[0].work_bytes + l.placement->devices[0].read_bytes == l.placement->devices[0].work_bytes);
}

static void test_refusals(const std::string& pack, const std::string& broken) {
    auto why = [](const sm::ModelConfig& c) {
        const sm::ModelSpec s = fam::describe_family(c);
        return s.placement && s.placement->devices.empty() && !s.placement->notes.empty() ? s.placement->notes.front() : std::string();
    };
    sm::ModelConfig c = config(pack, {0});
    CHECK(why(c).empty());
    c.parallel = 9;
    CHECK(why(c).find("at most 8 conversations") != std::string::npos);
    c = config(pack, {0});
    c.draft = 3;
    CHECK(why(c).empty());   // (unit 5: the DSpark draft is on the model host - --draft 3 is no refusal; this keyless
                             // pack earns the "serving text only" note (test_dspark), which is no refusal either)
    c.draft = 0;
    c.lookup = true;
    CHECK(why(c).find("prompt lookup") != std::string::npos);
    c.lookup = false;
    c.draft = -1;   // (off: the switch wants --draft above 0)
    CHECK(why(c).empty());
    c = config(pack, {0});
    c.tp = 2;
    CHECK(why(c).find("tensor parallel") != std::string::npos);
    c = config(pack, {0});
    c.layout = "tp-stages";
    CHECK(why(c).find("no layout") != std::string::npos);
    c = config(pack, {0});
    c.topology.devices[0].cc_major = 6;
    CHECK(why(c).find("7.0") != std::string::npos);
    CHECK(why(config(pack, {0, 1, 2, 3, 4, 5, 6, 7})).find("name fewer cards") != std::string::npos);
    CHECK(why(config(broken, {0})).find("outside its file") != std::string::npos);
    CHECK(why(config(pack + "-none", {0})).find("mm3.txt") != std::string::npos);
    // (mm3-stages-144 unit 6: the pipeline's logits come back to the host, so the stages and the card-window switches
    //  together are refused by name - stages alone is served)
    setenv("SAGUARO_MM3_STAGES", "1", 1);
    CHECK(why(config(pack, {0})).empty());
    setenv("SAGUARO_MM3_DEV_LOGITS", "1", 1);
    CHECK(why(config(pack, {0})).find("are not combined yet") != std::string::npos);
    unsetenv("SAGUARO_MM3_DEV_LOGITS");
    CHECK(why(config(pack, {0})).empty());
    unsetenv("SAGUARO_MM3_STAGES");
    CHECK(fam::stages_on());   // (on by default; the card window alone turns it off, no refusal)
    setenv("SAGUARO_MM3_DEV_LOGITS", "1", 1);
    CHECK(!fam::stages_on() && why(config(pack, {0})).empty());
    unsetenv("SAGUARO_MM3_DEV_LOGITS");
    setenv("SAGUARO_MM3_STAGES", "0", 1);
    CHECK(!fam::stages_on());
    unsetenv("SAGUARO_MM3_STAGES");
}

static void test_caches(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0, 1}));
    constexpr int64_t kCells = 512;
    std::vector<std::vector<uint8_t>> mem;
    std::vector<sm::PartView> parts;
    for (const sm::StatePart& p : s.state) {
        mem.emplace_back((size_t) (p.bytes_per_cell * kCells));
        sm::PartView v;
        v.vram = {mem.back().data(), mem.back().size(), kCells, p.dev};
        parts.push_back(v);
    }
    std::vector<::mm3::HostKv> kv;
    std::string err;
    CHECK(fam::layer_caches(s, sm::KvView{parts}, 0, kCells, kv, err) && kv.size() == (size_t) kLayers);
    // every layer's runs are filled whole with a mark of their own: no byte is missed and none is shared
    int mark = 0;
    const size_t rows = (size_t) kCells * 4;
    for (const ::mm3::HostKv& h : kv) {
        uint8_t* at[5] = {h.kc, h.ks, h.vc, h.vs, (uint8_t*) h.ic};
        const size_t n[5] = {rows * 128, rows * 4, rows * 128, rows * 4, (size_t) kCells * 256};
        for (int i = 0; i < 5; ++i) {
            CHECK(at[i] != nullptr);
            if (at[i] == nullptr) return;
            ++mark;
            bool clean = true;
            for (size_t b = 0; b < n[i]; ++b) clean &= at[i][b] == 0, at[i][b] = (uint8_t) mark;
            CHECK(clean);
        }
    }
    bool full = true;
    for (const auto& m : mem)
        for (uint8_t b : m) full &= b != 0;
    CHECK(full);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, kCells + 1, kv, err) && err.find("does not hold") != std::string::npos);
    parts[3].split = 128;   // (one part slid, the others not)
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, kCells, kv, err));
    parts.pop_back();
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, 1, kv, err) && err.find("state parts") != std::string::npos);
}

// A window: positions [0, 300) in the host regions, [300, 428) on the card.  Every row the engine would read (the host
// pointer below the split, the card's from it on) is the row the runtime put there.
static void test_window(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0, 1}));
    constexpr int64_t kSplit = 300, kWin = 128, kHostCells = 512, kAll = kSplit + kWin;
    std::vector<std::vector<uint8_t>> mem;
    mem.reserve(2 * s.state.size());
    std::vector<sm::PartView> parts;
    auto mark = [](size_t part, int block, int64_t pos) { return (uint8_t) (1 + (part * 37 + (size_t) block * 11 + (size_t) pos * 3) % 251); };
    for (size_t i = 0; i < s.state.size(); ++i) {
        const sm::StatePart& p = s.state[i];
        const bool both = p.tiers == sm::Tier::both;
        const int64_t first = both ? kSplit : 0, cells = both ? kWin : kAll;
        const size_t row = p.bytes_per_cell / (size_t) p.blocks;
        sm::PartView v;
        auto fill = [&](int64_t cap, int64_t from, int64_t n) {
            mem.emplace_back((size_t) cap * p.bytes_per_cell);
            for (int b = 0; b < p.blocks; ++b)
                for (int64_t c = 0; c < n; ++c)
                    std::fill_n(mem.back().begin() + (ptrdiff_t) (((size_t) b * (size_t) cap + (size_t) c) * row), row, mark(i, b, from + c));
            return mem.back().data();
        };
        v.vram = {fill(cells, first, cells), (uint64_t) cells * p.bytes_per_cell, cells, p.dev};
        if (both) v.host = {fill(kHostCells, 0, kSplit), (uint64_t) kHostCells * p.bytes_per_cell, kHostCells, -1};
        v.split = first;
        parts.push_back(v);
    }
    std::vector<::mm3::HostKv> kv;
    std::string err;
    CHECK(fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll, kv, err));
    bool right = kv.size() == (size_t) kLayers;
    for (size_t i = 0; right && i < s.state.size(); ++i) {
        const sm::StatePart& p = s.state[i];
        const size_t row = p.bytes_per_cell / (size_t) p.blocks;
        for (int b = 0; b < p.blocks; ++b) {
            const ::mm3::HostKv& h = kv[(size_t) (p.layers.begin + b)];
            const uint8_t* card[5] = {h.kc, h.ks, h.vc, h.vs, (const uint8_t*) h.ic};
            const uint8_t* old[5] = {h.hkc, h.hks, h.hvc, h.hvs, nullptr};
            for (int64_t c = 0; c < kAll; ++c) {
                const bool host = c < h.split && old[i % 5] != nullptr;
                const uint8_t* at = (const uint8_t*) ((uintptr_t) (host ? old[i % 5] : card[i % 5]) + (size_t) c * row);
                right = right && h.split == kSplit && at[0] == mark(i, b, c) && at[row - 1] == mark(i, b, c);
            }
        }
    }
    CHECK(right);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit - 1, kAll, kv, err) && err.find("below the K/V window") != std::string::npos);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll + 1, kv, err));
    parts[0].host.cells = kSplit - 1;
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll, kv, err));
}

// A chat in the runtime's own store with a window of 256 of 2,048 positions: read in chunks, decoded, rewound, parked and
// brought back.  Each call writes its positions through the engine's pointers; every earlier one must still be there.
static void test_store(const std::string& pack) {
    sm::ModelConfig cfg = config(pack, {0, 1});
    cfg.max_context = 2048;
    const sm::ModelSpec s = fam::describe_family(cfg);
    const auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 64;
    sc.max_cells = 2048;
    sc.window_cells = 256;
    sc.host_step_cells = 128;
    for (const sm::StatePart& p : s.state) sc.part_dev.push_back(p.dev);
    saguaro::conv::Store store(s, *mem, sc);
    std::string err;
    saguaro::conv::Record* rec = store.create(0, err);
    CHECK(rec != nullptr);
    if (!rec) return;
    std::vector<::mm3::HostKv> kv;
    static constexpr size_t kRow[5] = {512, 16, 512, 16, 256};
    auto cell = [&](int li, int part, int64_t c) {
        const ::mm3::HostKv& h = kv[(size_t) li];
        const uint8_t* card[5] = {h.kc, h.ks, h.vc, h.vs, (const uint8_t*) h.ic};
        const uint8_t* old[5] = {h.hkc, h.hks, h.hvc, h.hvs, nullptr};
        return (uint8_t*) ((uintptr_t) (part < 4 && c < h.split ? old[part] : card[part]) + (size_t) c * kRow[part]);
    };
    auto val = [](int li, int part, int64_t c, int turn) { return (uint8_t) ((li * 41 + part * 17 + (int) c * 7 + turn * 101) & 255); };
    std::vector<int> turn_of(2048, 0);
    auto holds = [&](int64_t n) {
        bool ok = true;
        for (int li = 0; ok && li < kLayers; ++li)
            for (int part = 0; ok && part < 5; ++part)
                for (int64_t c = 0; ok && c < n; ++c) {
                    const uint8_t* at = cell(li, part, c);
                    const uint8_t w = val(li, part, c, turn_of[(size_t) c]);
                    ok = at[0] == w && at[kRow[part] / 2] == w && at[kRow[part] - 1] == w;
                }
        return ok;
    };
    auto call = [&](int64_t pos, int64_t n, int turn) {
        if (!store.unslide(*rec, pos, err) || !store.ensure_cells(*rec, pos + n, err)) return false;
        if (!fam::layer_caches(s, store.kv(*rec), pos, pos + n, kv, err) || !holds(pos)) return false;
        for (int64_t c = pos; c < pos + n; ++c) {
            turn_of[(size_t) c] = turn;
            for (int li = 0; li < kLayers; ++li)
                for (int part = 0; part < 5; ++part) std::fill_n(cell(li, part, c), kRow[part], val(li, part, c, turn));
        }
        rec->fed.assign((size_t) (pos + n), 7);
        return holds(pos + n);
    };
    bool ok = true;
    int64_t pos = 0;
    for (; ok && pos < 1000; pos += 100) ok = call(pos, 100, 1);
    for (; ok && pos < 1300; ++pos) ok = call(pos, 1, 1);
    if (!ok) std::fprintf(stderr, "at %lld: %s\n", (long long) pos, err.c_str());
    CHECK(ok && kv[0].split > 1000 && store.stats().grows > 0);
    ok = call(500, 100, 2) && call(600, 1, 2);   // (an edited message: back below the window)
    CHECK(ok && kv[0].split < 500 && store.stats().unslides == 1);
    for (pos = 601; ok && pos < 1601; pos += 100) ok = call(pos, 100, 3);
    CHECK(ok);
    CHECK(store.park(*rec, err) && store.make_resident(*rec, err) && call(1601, 50, 4));
}

// (mm3-experts-145 step 1) The give-way and the take-back ride on the shared residency: a fake card's regions as the
// engine's (res_ids / res_slot, the keep floor, the load's cap), the policy's coldest-first give_up through the
// engine's slot mechanics (mm3_pool.hpp), and the take-back's hottest-first order over the given pairs.
namespace {
struct FakeRegion {   // one layer's resident region: the engine's tables, the blob, the floor, the load's cap
    std::vector<int> res_ids, res_slot;
    size_t blob = 0, keep = 1;
    size_t cap = 0;
};
class FakeMover final : public saguaro::experts::Mover {
public:
    explicit FakeMover(std::vector<FakeRegion>& rs) : r_(rs) {}
    bool upload(int64_t layer, int64_t expert, int) override {
        FakeRegion& r = r_[(size_t) layer];
        if (r.res_slot[(size_t) expert] >= 0) return true;   // (already stands: the seeding's look)
        return ::mm3::res_take_slot(r.res_ids, r.res_slot, (int) expert, r.cap);
    }
    bool drop(int64_t layer, int64_t expert) override {
        FakeRegion& r = r_[(size_t) layer];
        return ::mm3::res_drop_slot(r.res_ids, r.res_slot, (int) expert, r.keep);
    }
    void compute_on_cpu(int64_t, int64_t) override {}
    std::vector<FakeRegion>& r_;
};
}  // namespace

static void test_take() {
    namespace ex = saguaro::experts;
    constexpr size_t MB = 1u << 20;
    // two layers of four experts: 3 MB and 5 MB a blob, four slots each (the load's cap), one kept (the floor)
    std::vector<FakeRegion> regions(2);
    regions[0].blob = 3 * MB;
    regions[1].blob = 5 * MB;
    for (auto& r : regions) {
        r.cap = 4;
        r.keep = 1;
        r.res_slot.assign(4, -1);
    }
    for (int e = 0; e < 4; ++e) {   // (the load's placement: every expert stands)
        CHECK(::mm3::res_take_slot(regions[0].res_ids, regions[0].res_slot, e, 4));
        CHECK(::mm3::res_take_slot(regions[1].res_ids, regions[1].res_slot, e, 4));
    }
    CHECK(!::mm3::res_take_slot(regions[0].res_ids, regions[0].res_slot, 0, 4));   // (already stands)
    CHECK(!::mm3::res_take_slot(regions[0].res_ids, regions[0].res_slot, 9, 4));   // (outside the layer)
    ex::Facts f;
    f.geo.n_layers = 2;
    f.geo.n_expert = 4;
    f.geo.layer_bytes = {3 * MB, 5 * MB};
    f.layer_card = {0, 0};
    ex::CardOffer co;
    co.dev = 0;
    for (int i = 0; i < 4; ++i) co.slot_bytes.push_back(3 * MB);
    for (int i = 0; i < 4; ++i) co.slot_bytes.push_back(5 * MB);
    f.cards.push_back(std::move(co));
    ex::Usage u;
    u.n_layers = 2;
    u.n_expert = 4;
    u.saved = {10, 11, 12, 13, 20, 21, 22, 23};   // (the profile's counts: the coldest is layer 0's expert 0)
    ex::Residency res(f, u);
    FakeMover mv(regions);
    res.place_at_load(mv);   // (the load's look: everything that stands is Vram)
    CHECK(res.tier(0, 0) == ex::Tier::Vram && res.tier(1, 3) == ex::Tier::Vram);
    // more than may leave (the floor: three a layer): all that may, coldest first, and the answer says how much
    const ex::GiveResult all = res.give_up(0, 40 * MB, mv);
    CHECK(!all.complete() && all.freed == 24 * MB && all.given.size() == 6);
    CHECK(all.given.front() == std::make_pair((int32_t) 0, (int32_t) 0));   // (the coldest: layer 0's expert 0)
    CHECK(all.given.back() == std::make_pair((int32_t) 1, (int32_t) 2));    // (layer 1's expert 2 - expert 3 kept)
    CHECK(regions[0].res_ids.size() == 1 && regions[0].res_ids[0] == 3);    // (the kept one, the table contiguous)
    CHECK(regions[1].res_ids.size() == 1 && regions[1].res_ids[0] == 3);
    for (const auto& r : regions)
        for (size_t s = 0; s < r.res_ids.size(); ++s) CHECK(r.res_slot[(size_t) r.res_ids[s]] == (int) s);
    // the take-back refills hottest-first over the given pairs, while they fit `want`
    CHECK(res.take_back(0, 10 * MB, mv) == 10 * MB);   // (layer 1's two hottest: 5 + 5 MB)
    CHECK(regions[1].res_ids.size() == 3 && res.tier(1, 2) == ex::Tier::Vram && res.tier(1, 0) == ex::Tier::File);
    CHECK(res.take_back_order(0).size() == 4);         // (the four that may still come back)
    CHECK(res.take_back(0, 40 * MB, mv) == 14 * MB);   // (the rest: 5 + 3 + 3 + 3 MB)
    CHECK(regions[0].res_ids.size() == 4 && regions[1].res_ids.size() == 4);
    CHECK(res.take_back_order(0).empty());
}

// A bad layer behind good ones is found before any layer is written (Model::set_host_kv asks this first).
// (split-free-room-145 step 2) The split prices each card at its measured free room (card_vram -> exec::plan_room_bytes).
// Cards with EQUAL free room keep exactly today's split: stages_of with the free figure set equal to the total gives
// the same stages (or the same refusal) as with the free figure unknown (0 - the total stands, today's path).  Pinned
// at 1, 2 and 4 cards; where the split answers, the layers are covered and rise, so the pin is not vacuous.
static void test_free_room_split(const std::string& pack) {
    std::string err;
    const auto sh = fam::read_shape(pack, err);
    CHECK(sh != nullptr);   // (the split test reads the pack)
    if (!sh) return;
    for (int n : {1, 2, 4}) {
        auto build = [&](uint64_t free_bytes) {
            sm::ModelConfig c;
            c.pack = pack;
            c.max_context = 8192;
            c.parallel = 2;
            for (int i = 0; i < n; ++i) {
                c.devices.push_back(i);
                saguaro::exec::DeviceFact f;
                f.id = i;
                f.vram_bytes = 16ull << 30;
                f.vram_free_bytes = free_bytes;
                f.numa_node = i / 2;
                c.topology.devices.push_back(f);
            }
            return c;
        };
        std::string why_f, why_t;
        const std::vector<fam::Stage> sf = fam::stages_of(*sh, build(16ull << 30), 8192, why_f);
        const std::vector<fam::Stage> st = fam::stages_of(*sh, build(0), 8192, why_t);
        CHECK(why_f == why_t);   // (equal free room keeps today's split: the refusal, if any)
        CHECK(sf.size() == st.size());   // (... the stages)
        bool same = sf.size() == st.size();
        for (size_t i = 0; same && i < sf.size(); ++i)
            same = sf[i].dev == st[i].dev && sf[i].begin == st[i].begin && sf[i].end == st[i].end;
        CHECK(same);   // (... the layer ranges)
        if (!sf.empty()) {   // (where the split answers: every card a layer, the ranges cover 0..kLayers and rise)
            CHECK(sf.size() == (size_t) n);
            bool covers = sf.front().begin == 0 && sf.back().end == kLayers;
            for (size_t i = 1; i < sf.size(); ++i)
                covers = covers && sf[i].begin == sf[i - 1].end && sf[i].end > sf[i].begin;
            CHECK(covers);
        }
    }
}

// (split-free-room-145 step 3) L1's failing case: two cards, A 16 GiB total / 2 free, B 16/16.  Before, the split
// was balanced by the totals (50/50) and the plan's per-card check - which prices a card at its FREE room - refused
// A's half as SHORT although a free-priced split would have fit.  Now the split prices A at its 2 GiB free and gives
// it a smaller share, so the case is plannable and loadable on paper: the placement's per-card weights fit the cards'
// free room, and card_demand + mem::plan over the free room answer valid.
static void test_free_room_failing_case(const std::string& pack) {
    std::string err;
    const auto sh = fam::read_shape(pack, err);
    CHECK(sh != nullptr);
    if (!sh) return;
    sm::ModelConfig c;
    c.pack = pack;
    c.max_context = 8192;
    c.parallel = 2;
    for (int i = 0; i < 2; ++i) {
        c.devices.push_back(i);
        saguaro::exec::DeviceFact f;
        f.id = i;
        f.vram_bytes = 16ull << 30;
        f.vram_free_bytes = i == 0 ? (2ull << 30) : (16ull << 30);   // (A: 2 free, B: 16 free)
        f.numa_node = 0;
        c.topology.devices.push_back(f);
    }
    const sm::ModelSpec s = fam::describe_family(c);
    CHECK(s.placement && s.placement->devices.size() == 2);
    if (!s.placement || s.placement->devices.size() != 2) return;
    const auto& d = s.placement->devices;
    const int a_layers = d[0].layers.end - d[0].layers.begin;
    const int b_layers = d[1].layers.end - d[1].layers.begin;
    std::printf("mm3 failing case: A %d layers / B %d layers, A must %llu B must %llu\n", a_layers, b_layers,
                (unsigned long long) d[0].weight_bytes, (unsigned long long) d[1].weight_bytes);
    CHECK(a_layers > 0 && b_layers > 0);
    CHECK(a_layers < b_layers);            // (A's share is smaller - the split is priced by the free room)
    CHECK(2 * a_layers < kLayers);         // (... less than half of the 6: not the total-balanced 3 / 3)
    CHECK(d[0].weight_bytes <= (2ull << 30) && d[1].weight_bytes <= (16ull << 30));   // (the weights fit the free room)
    mem::ModelDemand dem;
    const std::string why = saguaro::app::card_demand(s, {0, 1}, 2, 1, &dem, 8192, 0);
    CHECK(why.empty());
    mem::MachineFacts facts;
    for (int i = 0; i < 2; ++i) {
        mem::DeviceFact df;
        df.vram_bytes = i == 0 ? (2ull << 30) : (16ull << 30);   // (the plan's capacity is the free room)
        facts.devices.push_back(df);
    }
    facts.ram_bytes = 64ull << 30;
    mem::PlanConfig pc;
    pc.parallel = 2;
    pc.max_context = 8192;
    const mem::PlanResult r = mem::plan(facts, dem, pc);
    std::printf("mm3 failing case plan: valid %d, dev0 must %llu ok %d, dev1 must %llu ok %d\n", (int) r.valid,
                (unsigned long long)(r.devices.empty() ? 0 : r.devices[0].must), (int)(r.devices.empty() ? 0 : r.devices[0].ok),
                (unsigned long long)(r.devices.size() < 2 ? 0 : r.devices[1].must), (int)(r.devices.size() < 2 ? 0 : r.devices[1].ok));
    CHECK(r.valid);
    CHECK(r.devices.size() == 2 && r.devices[0].ok && r.devices[1].ok);
    CHECK(r.devices[0].must < r.devices[1].must);   // (A's must is smaller - the split gave it less)
}

static void test_host_kv_fault() {
    uint8_t b[4];
    uint16_t ic[1];
    std::vector<::mm3::HostKv> v(3, ::mm3::HostKv{b, b, b, b, ic});
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).empty());
    v[2].ks = nullptr;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false) == "layer 2 has no memory for its caches");
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), true, false).empty());   // (BF16 K has no scales)
    v[2].ks = b;
    v[1].split = 7;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).find("layer 1 has no host rows below position 7") == 0);
    v[1].hkc = v[1].hks = v[1].hvc = v[1].hvs = b;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).empty());
    CHECK(!::mm3::host_kv_fault(v.data(), v.size(), false, true).empty());   // (no BF16 window)
}

// Without a window no gather slots are booked; the attention's parts are booked at the knob's splits.
static void test_booking(const std::string& pack) {
    {   // the gather slots: none once the host has settled on no window
        sm::ModelConfig c = config(pack, {0});
        c.max_context = 65536;
        auto read = [&](int64_t window) {
            c.kv_window = window;
            return fam::describe_family(c).placement->devices[0].read_bytes;
        };
        CHECK(read(-1) > 0 && read(32768) == read(-1) && read(0) == 0);
    }
    auto work = [&] { return fam::describe_family(config(pack, {0})).placement->devices[0].work_bytes; };
    const uint64_t base = work();
    setenv("SAGUARO_MM3_ATTN_SPLIT", "8", 1);
    CHECK(base - work() == 8ull * 16 * 4 * 16 * 130 * 4);
    setenv("SAGUARO_MM3_ATTN_SPLIT", "64", 1);
    CHECK(work() == base);   // (at most the 16 blocks this pack keeps)
    const std::string wide = write_pack(std::filesystem::path(pack).parent_path() / "wide", false, 64);
    auto wide_work = [&] { return fam::describe_family(config(wide, {0})).placement->devices[0].work_bytes; };
    const uint64_t w64 = wide_work();
    unsetenv("SAGUARO_MM3_ATTN_SPLIT");
    CHECK(w64 - wide_work() == 48ull * 16 * 4 * 16 * 130 * 4);
}

// unit 3 (docs/design/MM3-ON-HOST.md's item 2): the family's own settings - the host's config names them
// (ModelConfig::settings), else the family's environment, then the default.  A setting the config names wins
// over the environment; the environment answers where the config is silent, as before.
static void test_settings(const std::string& pack) {
    sm::ModelConfig c = config(pack, {0});
    c.settings["chunk"] = "256";
    c.settings["staging"] = "20";
    c.settings["profile"] = "/tmp/mm3_spec_test_profile.bin";
    const auto has = [](const sm::ModelSpec& s, const char* what) {
        for (const std::string& n : s.placement->notes)
            if (n.find(what) != std::string::npos) return true;
        return false;
    };
    const sm::ModelSpec s = fam::describe_family(c);
    CHECK(has(s, "prompt chunk 256 tokens, 20 staging slots"));   // (the config's setting, not the default's)
    CHECK(has(s, "expert profile /tmp/mm3_spec_test_profile.bin"));
    setenv("SAGUARO_MM3_CHUNK", "512", 1);
    CHECK(has(fam::describe_family(config(pack, {0})), "prompt chunk 512 tokens"));   // (the environment, where the config is silent)
    CHECK(has(s, "prompt chunk 256 tokens"));   // (the config's setting still wins over the environment's)
    unsetenv("SAGUARO_MM3_CHUNK");
}

// unit 4 (mm3-pictures-144): the pack's own tower.  describe() serves the vision fact (the loan of VRAM the
// largest picture's encode takes, the tokens-per-picture rule, the flags) and the host's picture_facts keeps
// it without an mmproj file; the loan's arithmetic is pinned against an independent hand count of the
// engine's carve (src/mm3's Vision Impl::layout's figures).  A pack whose tower's keys are broken serves text
// only, the note saying why, by name.
static void test_vision(const std::string& pack) {
    const std::string vpack = write_pack(std::filesystem::path(pack).parent_path() / "vision", false, 16, 1);
    const sm::ModelSpec s = fam::describe_family(config(vpack, {0}));
    CHECK(s.caps.images);
    CHECK(s.vision.has_value());
    if (!s.vision) return;
    CHECK(s.vision->served && s.vision->on_card && s.vision->in_pack);
    CHECK(s.vision->tokens_per_picture == 4);   // (3136 pixels / 28^2)
    // (the loan, hand-counted the way the engine's Impl does it: the fixed part, two stage slots and the
    // picture's carve, each piece 256-byte aligned - D 64, P 3x2x14x14, the projector 128, out 256 (the pack's
    // hidden_size), the MLP 128, N 16 patches at most, W max(128, 128, 256), the RoPE's one frequency)
    const size_t D = 64, P = 3 * 2 * 14 * 14, Pj = 128, O = 256, F = 128, W = 256, N = 16;
    auto al = [](size_t n) { return (n + 255) & ~(size_t) 255; };
    size_t pre = 0;
    pre = al(pre) + D * P * 4;                     // the patch embedding
    pre = al(pre) + D * 4; pre = al(pre) + D * 4;  // the pre-layernorm's weight and bias
    pre = al(pre) + 4;                             // the RoPE's frequencies ((8 / 3) / 2 = 1, F32)
    pre = al(pre) + Pj * 4; pre = al(pre) + O * 4;   // the projector's biases
    pre = al(pre) + Pj * 4; pre = al(pre) + O * 4;   // the merge MLP's biases
    size_t stage = 0;
    for (int i = 0; i < 4; ++i) stage = al(stage) + D * 4;                   // the four layernorms
    stage = al(stage) + D * D * 2; stage += D * D * 2; stage += D * D * 2;   // wqkv (k and v right after)
    stage = al(stage) + D * 4; stage += D * 4; stage += D * 4;               // bqkv (its biases right after)
    stage = al(stage) + D * D * 2;                                           // wo
    stage = al(stage) + D * 4;                                               // bo
    stage = al(stage) + F * D * 2; stage = al(stage) + F * 4;
    stage = al(stage) + D * F * 2; stage = al(stage) + D * 4;                // the MLP
    const size_t slot = std::max(al(stage), al(Pj * (D * 2)));   // ... or the first projector matrix's rows
    size_t off = 0;
    off += al(pre) + al(slot) + al(slot);
    off += al(N * P * 4) + al(N * D * 4) + al(N * 3 * D * 4);
    off += al((size_t) 4 * N * N * 4) + al(N * D * 4);
    off += al(N * W * 4) + al((N / 4) * O * 4) + al(N * W * 2) + al(N * 3 * 4);
    off += al((size_t) 32 << 20);   // cuBLAS's workspace
    CHECK(s.vision->peak_bytes == off);
    // (the host's picture_facts: the pack's own tower is served without an mmproj file; a tower that is not
    // the pack's own is not - the config's mmproj names it)
    sm::ModelSpec kept = s;
    saguaro::app::picture_facts(kept, false);
    CHECK(kept.vision.has_value());
    sm::ModelSpec dropped = s;
    dropped.vision->in_pack = false;
    saguaro::app::picture_facts(dropped, false);
    CHECK(!dropped.vision.has_value());
    // (a broken tower: keys without the image tokens' - text only, the note saying why, by name)
    const sm::ModelSpec bad = fam::describe_family(
        config(write_pack(std::filesystem::path(pack).parent_path() / "vision_broken", false, 16, 2), {0}));
    CHECK(!bad.vision.has_value() && !bad.caps.images);
    bool named = false;
    for (const std::string& n : bad.placement->notes)
        if (n.find("the pack's vision tower is not served") != std::string::npos) named = true;
    CHECK(named);
    // (the tower's keys without its tensor: no tower in the pack, no fact, no note)
    const sm::ModelSpec none = fam::describe_family(
        config(write_pack(std::filesystem::path(pack).parent_path() / "vision_none", false, 16, 3), {0}));
    CHECK(!none.vision.has_value() && !none.caps.images);
}

// unit 5 (mm3-dspark-144): the DSpark draft on the model host.  With --draft and a pack that carries the draft,
// describe() declares the ring as one fixed state part on the head card (the last stage), caps the family a dspark
// drafter, books the draft's own device bytes (its matrices and its taps) on the head card's work, and layer_caches
// leaves the ring out of the per-layer caches - the draft binds it apart.  A pack without the draft serves text only,
// the note saying so.  No GPU, no engine.
static void test_dspark(const std::string& pack) {
    const std::filesystem::path dir = std::filesystem::path(pack).parent_path();
    const std::string dpack = write_pack(dir / "dspark", false, 16, 0, 1);   // (one draft layer)
    // (the ring the pack's keys declare - n_layers 1, the 4 KV heads and 128 head dim above, the 128 window - and a
    //  hand count of its bytes: one layer's K run then V run, ring rows of kv x BF16)
    ::mm3::DraftRing r;
    CHECK(::mm3::draft_ring_fill(1, 4, 128, 128, r));
    CHECK(r.window == 128 && r.n_layers == 1 && r.kv == 512 && r.ring == 192 && r.row_bytes == 1024);
    CHECK(r.bytes == 2 * (128 + 64) * (4 * 128 * 2));

    sm::ModelConfig c = config(dpack, {0, 1});
    c.draft = 3;
    const sm::ModelSpec s = fam::describe_family(c);
    // (no refusal: the draft is on the host now - without unit 5 --draft 3 was refused here, so this and the part
    // checks below are the ones that fail on a revert)
    CHECK(s.placement && !s.placement->devices.empty());
    if (!s.placement || s.placement->devices.empty()) return;
    const sm::StatePart* rp = nullptr;
    for (const sm::StatePart& p : s.state)
        if (p.name == "dspark_ring") rp = &p;
    CHECK(rp != nullptr);
    CHECK(!s.state.empty() && s.state.back().name == "dspark_ring");   // (the ring is the last state part)
    if (!rp) return;
    CHECK(rp->bytes_per_cell == 0 && rp->fixed_bytes == r.bytes && rp->fixed_bytes > 0);
    CHECK(rp->tiers == sm::Tier::vram && rp->blocks == 1);
    CHECK(rp->layers.begin == 0 && rp->layers.end == kLayers);   // (a fixed part's layers are not read per cell)
    CHECK(rp->dev == s.placement->devices.back().dev);           // (the head card: the draft lives there)
    CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::dspark);
    // (the draft's own device bytes are booked on the head card's work - the ring itself is the state part above,
    // which the planner books per conversation - over exactly what the same pack books with the draft off)
    std::string err;
    const auto shape = fam::read_shape(dpack, err);
    CHECK(shape != nullptr);
    if (shape) {
        sm::ModelConfig off = config(dpack, {0, 1});   // (draft stays -1: no ring, no draft bytes booked)
        const sm::ModelSpec s0 = fam::describe_family(off);
        if (s0.placement && s0.placement->devices.size() == 2) {
            const int T = fam::chunk_tokens(c);
            const uint64_t booked = ::mm3::draft_plan_bytes(shape->pk, T, true) + ::mm3::draft_taps_bytes(shape->pk, T);
            CHECK(booked > 0);
            CHECK(s.placement->devices.back().work_bytes - s0.placement->devices.back().work_bytes == booked);
        }
    }
    // (layer_caches leaves the ring out: with it among the parts, the per-layer caches still come out whole - without
    // unit 5's skip, the ring's zero-row part fails here with "does not hold positions")
    {
        constexpr int64_t kCells = 512;
        std::vector<std::vector<uint8_t>> mem;
        std::vector<sm::PartView> parts;
        for (const sm::StatePart& p : s.state) {
            sm::PartView v;
            if (p.bytes_per_cell == 0) {
                mem.emplace_back((size_t) p.fixed_bytes);
                v.vram = {mem.back().data(), p.fixed_bytes, 0, p.dev};   // (a fixed part: one region, no cells)
            } else {
                mem.emplace_back((size_t) (p.bytes_per_cell * kCells));
                v.vram = {mem.back().data(), mem.back().size(), kCells, p.dev};
            }
            parts.push_back(v);
        }
        std::vector<::mm3::HostKv> kv;
        CHECK(fam::layer_caches(s, sm::KvView{parts}, 0, kCells, kv, err) && kv.size() == (size_t) kLayers);
    }
    // (a pack without the draft: --draft 3 serves text only, the note saying so, and nothing is capped or declared)
    sm::ModelConfig kc = config(pack, {0, 1});
    kc.draft = 3;
    const sm::ModelSpec keyless = fam::describe_family(kc);
    CHECK(keyless.placement && !keyless.placement->devices.empty());
    CHECK(keyless.caps.drafts.empty());
    bool noted = false;
    if (keyless.placement)
        for (const std::string& n : keyless.placement->notes)
            if (n.find("serving text only") != std::string::npos) noted = true;
    CHECK(noted);
    for (const sm::StatePart& p : keyless.state)
        CHECK(p.name != "dspark_ring");
}

// (mm3-joined-144 step 2) the draft ring is never rebuilt: park carries it whole (part_to_host over the fixed
// part, store.cpp's park), restore carries it back whole (fill_views over the parked bytes), and the checkpoint
// and the undo keep its bytes whole too (each_fixed covers every fixed part, the ring included).  A chat parked,
// restored or rolled back with drafts on finds its ring exactly as it left it - no rebuild, and no window where
// drafts are off for one.  Pinned here on the runtime's own store: the ring's bytes after every move.
static void test_ring_moves(const std::string& pack) {
    const std::filesystem::path dir = std::filesystem::path(pack).parent_path();
    const std::string dpack = write_pack(dir / "ring_moves", false, 16, 0, 1);
    sm::ModelConfig c = config(dpack, {0, 1});
    c.draft = 3;
    c.max_context = 2048;
    const sm::ModelSpec s = fam::describe_family(c);
    int ring = -1;
    for (size_t i = 0; i < s.state.size(); ++i)
        if (s.state[i].name == "dspark_ring") ring = (int) i;
    CHECK(ring >= 0 && s.state[(size_t) ring].fixed_bytes > 0);
    if (ring < 0) return;
    const uint64_t fixed = s.state[(size_t) ring].fixed_bytes;
    const auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 64;
    sc.max_cells = 2048;
    for (const sm::StatePart& p : s.state) sc.part_dev.push_back(p.dev);
    saguaro::conv::Store store(s, *mem, sc);
    std::string err;
    saguaro::conv::Record* rec = store.create(0, err);
    CHECK(rec != nullptr);
    if (!rec) return;
    auto ring_at = [&]() -> uint8_t* {
        const sm::PartRegion& v = store.kv(*rec).parts[(size_t) ring].vram;
        CHECK(v.base != nullptr && v.bytes >= fixed && v.cells == 0);
        return (uint8_t*) v.base;
    };
    auto fill = [&](int turn) {
        uint8_t* at = ring_at();
        if (!at) return;
        for (uint64_t b = 0; b < fixed; ++b) at[b] = (uint8_t) (turn * 37 + b % 251);
    };
    auto holds = [&](int turn) {
        const uint8_t* at = ring_at();
        if (!at) return false;
        for (uint64_t b = 0; b < fixed; ++b)
            if (at[b] != (uint8_t) (turn * 37 + b % 251)) return false;
        return true;
    };
    fill(1);
    CHECK(holds(1));
    CHECK(store.park(*rec, err) && store.make_resident(*rec, err) && holds(1));   // (parked and back: the ring whole)
    fill(2);
    const std::vector<int32_t> prompt = {1, 2, 3};
    CHECK(store.checkpoint(*rec, prompt, err));
    fill(3);
    CHECK(store.restore_checkpoint(*rec, err) && holds(2));   // (rolled back to the reply start: the ring as it stood there)
    CHECK(rec->fed == prompt);
    rec->fed = {1, 2, 3, 4, 5};   // (the tokens decoded past the checkpoint)
    fill(4);
    CHECK(store.keep_undo(*rec));
    fill(5);
    store.go_back(*rec);   // (the device fault's way back: the ring as the undo kept it)
    CHECK(holds(4) && rec->fed.size() == 5);
    CHECK(store.stats().parks == 1 && store.stats().restores == 1);
}

// (mm3-joined-144 step 3) the plan books the ring, the DSpark pack, the tower's room and the expert pool each
// ONCE - drafting on and off, pictures on and off.  card_demand's figures against a hand count: the ring's
// fixed bytes once per conversation at R conversations with its allocation's rounding (the delta of drafting
// on against off, less the draft's own device bytes counted from the pack's keys - test_dspark's count), the
// draft's booking on the head card the same with the tower present and without, the loan once in the demand
// and once in the planner's first card (kept against dropped, the same spec), the expert RAM once (the
// demand's figure is the family's, never rows- or draft- or tower-multiplied).
static void test_booked_once(const std::string& pack) {
    const std::filesystem::path dir = std::filesystem::path(pack).parent_path();
    const std::string dpack = write_pack(dir / "booked_ds", false, 16, 0, 1);   // (the draft, no tower)
    const std::string vpack = write_pack(dir / "booked_v", false, 16, 1, 1);    // (the tower and the draft)
    ::mm3::DraftRing r;
    CHECK(::mm3::draft_ring_fill(1, 4, 128, 128, r));
    const uint64_t ring = r.bytes;   // (the hand count: 2 x (window + block) rows x 4 KV heads x 128 x BF16)

    // (the draft's own device bytes, counted from the pack's keys the way test_dspark counts them)
    std::string err;
    const auto shape = fam::read_shape(dpack, err);
    CHECK(shape != nullptr);
    uint64_t draft_work = 0;
    if (shape) {
        sm::ModelConfig tc = config(dpack, {0, 1});
        tc.draft = 3;
        const int T = fam::chunk_tokens(tc);
        draft_work = ::mm3::draft_plan_bytes(shape->pk, T, true) + ::mm3::draft_taps_bytes(shape->pk, T);
    }
    CHECK(draft_work > 0);

    const auto demand = [&](const std::string& p, int draft, mem::ModelDemand& out) {
        sm::ModelConfig c = config(p, {0, 1});
        c.draft = draft;
        c.max_context = 2048;
        sm::ModelSpec s = fam::describe_family(c);
        saguaro::app::picture_facts(s, false);
        CHECK(saguaro::app::card_demand(s, {0, 1}, 2, 1, &out, 2048, 0).empty());
        return s;
    };
    mem::ModelDemand d_ds, d_nod, d_v, d_nv;
    const sm::ModelSpec s_ds = demand(dpack, 3, d_ds);    // (draft on, no tower)
    const sm::ModelSpec s_nod = demand(dpack, -1, d_nod);   // (draft off, no tower)
    const sm::ModelSpec s_v = demand(vpack, 3, d_v);      // (draft on, tower)
    const sm::ModelSpec s_nv = demand(vpack, -1, d_nv);   // (draft off, tower)

    // (the ring: one fixed state part on the head card; drafting off, none - and none booked)
    int rings = 0;
    const sm::StatePart* rp = nullptr;
    for (const sm::StatePart& p : s_v.state)
        if (p.name == "dspark_ring") ++rings, rp = &p;
    CHECK(rings == 1 && rp != nullptr && rp->fixed_bytes == ring && rp->dev == 1);
    for (const sm::StatePart& p : s_nod.state)
        CHECK(p.name != "dspark_ring");

    // (the head card's (card 1's) must: the delta of drafting on against off is the ring at 2 conversations
    // with its rounding, plus the draft's own device bytes - nothing else; the same delta with the tower
    // present, so the draft's booking does not depend on it)
    const uint64_t slack = saguaro::app::alloc_slack(ring);
    CHECK(d_ds.device_must_bytes[1] - d_nod.device_must_bytes[1] == ring * 2 + slack * 2 + draft_work);
    CHECK(d_v.device_must_bytes[1] - d_nv.device_must_bytes[1] == d_ds.device_must_bytes[1] - d_nod.device_must_bytes[1]);

    // (the tower's room: once in the demand - the tower's peak - and the planner counts it into the first
    // card's must exactly once: kept against dropped, the same spec's demand otherwise identical)
    CHECK(s_v.vision.has_value() && s_nv.vision.has_value());
    CHECK(d_v.vision_loan_bytes > 0 && d_v.vision_loan_bytes == s_v.vision->peak_bytes);
    CHECK(d_nv.vision_loan_bytes > 0 && d_nv.vision_loan_bytes == s_nv.vision->peak_bytes);   // (the tower's room, drafting off too)
    CHECK(d_ds.vision_loan_bytes == 0 && d_nod.vision_loan_bytes == 0);   // (no tower in the pack: no loan)
    sm::ModelSpec dropped = s_v;
    dropped.vision->in_pack = false;
    saguaro::app::picture_facts(dropped, false);
    CHECK(!dropped.vision);
    mem::ModelDemand dd;
    CHECK(saguaro::app::card_demand(dropped, {0, 1}, 2, 1, &dd, 2048, 0).empty());
    mem::MachineFacts facts;
    for (int i = 0; i < 2; ++i) {
        mem::DeviceFact df;
        df.vram_bytes = 16ull << 30;
        facts.devices.push_back(df);
    }
    facts.ram_bytes = 64ull << 30;
    mem::PlanConfig pc;
    pc.parallel = 2;
    pc.max_context = 2048;
    const mem::PlanResult pv = mem::plan(facts, d_v, pc);
    const mem::PlanResult pd = mem::plan(facts, dd, pc);
    CHECK(pv.devices.size() == 2 && pd.devices.size() == 2);
    if (pv.devices.size() == 2 && pd.devices.size() == 2) {
        CHECK(pv.devices[0].must - pd.devices[0].must == d_v.vision_loan_bytes);   // (card 0: the loan once)
        CHECK(pv.devices[1].must == pd.devices[1].must);   // (the head card: no loan there - the draft is not the loan)
    }

    // (the expert pool: once - the demand's figure is the family's placement's, the same with every switch
    // and in both packs)
    for (const mem::ModelDemand* d : {&d_ds, &d_nod, &d_v, &d_nv, &dd})
        CHECK(d->expert_ram_bytes > 0 && d->expert_ram_bytes == d_ds.expert_ram_bytes);
}

// (mm3-joined-144 step 4, unit 8) SAGUARO_MM3_DEV_LOGITS: off - the default, and any value but 1 - the placement
// says what it always said, logits_dev -1: the window in host memory, the picks on the host, as every unit before
// had it.  On (=1): the window stays on the head's card (the last stage's, where the head's rows and the draft
// are) and the note says so, by name.  This is the declaration the host's plan and its picker read
// (host_main.cpp's head_dev, host_loop.cpp's window); the engine's card-to-card copy and the picker's run are
// the card's side of the switch (the report's card list).
static void test_dev_logits(const std::string& pack) {
    const std::filesystem::path dir = std::filesystem::path(pack).parent_path();
    const std::string dpack = write_pack(dir / "devlog", false, 16, 0, 1);
    unsetenv("SAGUARO_MM3_DEV_LOGITS");
    const auto spec_with = [&](int draft) {
        sm::ModelConfig c = config(dpack, {0, 1});
        c.draft = draft;
        return fam::describe_family(c);
    };
    const int head = [&] {
        const sm::ModelSpec s = spec_with(3);
        CHECK(s.placement && !s.placement->devices.empty());
        return s.placement ? (int) s.placement->devices.back().dev : -2;   // (the head card: the last stage's)
    }();
    const auto dev_of = [&](int draft) {
        const sm::ModelSpec s = spec_with(draft);
        return s.placement ? (int) s.placement->logits_dev : -2;
    };
    CHECK(dev_of(3) == -1);   // (the default: host memory)
    CHECK(dev_of(-1) == -1);
    setenv("SAGUARO_MM3_DEV_LOGITS", "0", 1);
    CHECK(dev_of(3) == -1);   // (only 1 turns it on)
    setenv("SAGUARO_MM3_DEV_LOGITS", "1", 1);
    CHECK(dev_of(3) == head);
    CHECK(dev_of(-1) == head);   // (drafting off too: the window is the target's)
    const sm::ModelSpec on = spec_with(3);
    bool noted = false;
    if (on.placement)
        for (const std::string& n : on.placement->notes)
            if (n.find("the logits window stays on the card " + std::to_string(head)) != std::string::npos &&
                n.find("SAGUARO_MM3_DEV_LOGITS=1") != std::string::npos)
                noted = true;
    CHECK(noted);
    unsetenv("SAGUARO_MM3_DEV_LOGITS");
    CHECK(dev_of(3) == -1);   // (and off again where it was unset)
}

// (mm3-index-elastic-145) The sparse attention's index keys grow with the conversation behind
// SAGUARO_MM3_INDEX_GROWS - the old engine's elastic index (el_pos) ported to the model host.  Off (the default,
// ref/RULES.md:7, off until measured on a card): the index part is Tier::vram kept for the whole context and the plan
// books its whole-context footprint in the card's guarantee, byte for byte as every unit before.  On: the index part
// is StatePart::grows - the plan leaves its whole-context footprint out of the guarantee (only the growth's transient
// stands), the placement says so by name, and the layer split prices it at the load's cells; the experts give way as
// the region grows (the give-way this family already wires) and the full context stays reachable.
static void test_index_grows(const std::string& pack) {
    const auto part = [](const sm::ModelSpec& s, const char* name) -> const sm::StatePart* {
        for (const sm::StatePart& p : s.state)
            if (p.name == name) return &p;
        return nullptr;
    };
    const auto noted = [](const sm::ModelSpec& s) {
        if (!s.placement) return false;
        for (const std::string& n : s.placement->notes)
            if (n.find("SAGUARO_MM3_INDEX_GROWS") != std::string::npos) return true;
        return false;
    };

    // ---- the declaration: off keeps the index at the whole context and marks nothing growing, on marks it growing
    unsetenv("SAGUARO_MM3_INDEX_GROWS");
    sm::ModelConfig c = config(pack, {0});
    c.max_context = 131072;
    const sm::ModelSpec off = fam::describe_family(c);
    CHECK(off.placement && !off.placement->devices.empty());
    CHECK(part(off, "index.0") && part(off, "index.0")->tiers == sm::Tier::vram && !part(off, "index.0")->grows);
    for (const sm::StatePart& p : off.state)
        if (p.name != "index.0") CHECK(!p.grows);
    CHECK(!noted(off));

    setenv("SAGUARO_MM3_INDEX_GROWS", "1", 1);
    const sm::ModelSpec on = fam::describe_family(c);
    CHECK(part(on, "index.0") && part(on, "index.0")->tiers == sm::Tier::vram && part(on, "index.0")->grows);
    CHECK(part(on, "index.0")->bytes_per_cell == part(off, "index.0")->bytes_per_cell);
    CHECK(part(on, "index.0")->blocks == part(off, "index.0")->blocks);
    for (const sm::StatePart& p : on.state)
        if (p.name != "index.0") CHECK(!p.grows);
    CHECK(noted(on));
    // (only the flag and the note differ: the same part, the same one-card placement, the same state count)
    CHECK(on.placement && on.placement->devices.size() == off.placement->devices.size());
    CHECK(on.placement->devices[0].weight_bytes == off.placement->devices[0].weight_bytes);
    CHECK(on.state.size() == off.state.size());

    // ---- the plan's figures: the index's whole-context footprint leaves the card's guarantee - 16 and 24 GB, 1 and
    // 2 chats, at 131072, at the trained 65536 and at the menu's 1048576 - the model's own reach
    // (docs/models/minimax-m3.1-flash.md:55; the review's nit N1: the plan's "the model's full context" read both
    // ways, the figures scale linearly in the context, so the menu's reach is pinned too).  The must (weights,
    // buffers, the growth's transient) is untouched; the need drops by exactly the rows x context x index bytes
    // the whole-context booking held.
    const uint64_t ix = part(on, "index.0")->bytes_per_cell;
    CHECK(ix > 0);
    for (uint64_t card_gib : {16u, 24u}) {
        for (int rows : {1, 2}) {
            for (int64_t cx : {(int64_t) 131072, kTrained, (int64_t) 1048576}) {
                mem::ModelDemand d_off{}, d_on{};
                CHECK(saguaro::app::card_demand(off, {0}, rows, 1, &d_off, cx, 0).empty());
                CHECK(saguaro::app::card_demand(on, {0}, rows, 1, &d_on, cx, 0).empty());
                CHECK(d_off.device_kv_bytes_per_token.size() == 1 && d_on.device_kv_bytes_per_token.size() == 1);
                CHECK(d_off.device_kv_bytes_per_token[0] - d_on.device_kv_bytes_per_token[0] == ix);
                CHECK(d_off.device_must_bytes == d_on.device_must_bytes);
                mem::MachineFacts facts;
                mem::DeviceFact df;
                df.vram_bytes = card_gib << 30;
                facts.devices.push_back(df);
                facts.ram_bytes = 64ull << 30;
                mem::PlanConfig pc;
                pc.parallel = rows;
                pc.max_context = (uint64_t) cx;
                const mem::PlanResult r_off = mem::plan(facts, d_off, pc);
                const mem::PlanResult r_on = mem::plan(facts, d_on, pc);
                CHECK(r_off.devices.size() == 1 && r_on.devices.size() == 1);
                if (r_off.devices.size() != 1 || r_on.devices.size() != 1) continue;
                const uint64_t drop = (uint64_t) rows * (uint64_t) cx * ix;
                CHECK(r_off.devices[0].guarantee - r_on.devices[0].guarantee == drop);
                CHECK(r_off.devices[0].need - r_on.devices[0].need == drop);
            }
        }
    }
    unsetenv("SAGUARO_MM3_INDEX_GROWS");

    // ---- growth over the line and a restored long chat: the Store grows the index region past the load's cells,
    // and a park and a bring-back keep it resident at the grown size
    {
        sm::ModelConfig gc = config(pack, {0, 1});
        gc.max_context = 2048;
        const sm::ModelSpec s = fam::describe_family(gc);
        const auto pmem = saguaro::mem::make_host_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 64;
        sc.max_cells = 2048;
        for (const sm::StatePart& p : s.state) sc.part_dev.push_back(p.dev);
        saguaro::conv::Store store(s, *pmem, sc);
        std::string err;
        saguaro::conv::Record* rec = store.create(0, err);
        CHECK(rec != nullptr);
        if (rec) {
            const int ix_part = 4;   // (k, k_scale, v, v_scale, index: the index is the fifth part of a stage)
            CHECK(ix_part < (int) s.state.size() && s.state[(size_t) ix_part].name == "index.0");
            CHECK(store.ensure_cells(*rec, 1500, err));
            CHECK(store.kv(*rec).parts[(size_t) ix_part].vram.cells >= 1500);
            CHECK(store.stats().grows > 0);
            // (the long chat's tokens: park copies the index by fed, and the bring-back sizes the region by it -
            // store.cpp's part_to_host and make_resident - so a fed record comes back at the grown size)
            rec->fed.assign((size_t) 1500, 7);
            CHECK(store.park(*rec, err) && store.make_resident(*rec, err));
            CHECK(store.kv(*rec).parts[(size_t) ix_part].vram.cells >= 1500);
        }
    }

    // ---- give and take back: a conversation growing past the plan's budget makes the card's expert cache give way
    // (at most down to its floor), and a quiet point takes it back - the CardBudget over this family's cache, the
    // give-way the host wires at load (host_main.cpp's book_as_used)
    {
        setenv("SAGUARO_MM3_INDEX_GROWS", "1", 1);
        sm::ModelConfig gc = config(pack, {0});
        gc.max_context = 8192;
        const sm::ModelSpec s = fam::describe_family(gc);
        unsetenv("SAGUARO_MM3_INDEX_GROWS");
        mem::ModelDemand d;
        CHECK(saguaro::app::card_demand(s, {0}, 1, 1, &d, 8192, 0).empty());
        mem::MachineFacts facts;
        mem::DeviceFact df;
        df.vram_bytes = 16ull << 30;
        facts.devices.push_back(df);
        facts.ram_bytes = 64ull << 30;
        mem::PlanConfig pc;
        pc.parallel = 1;
        pc.max_context = 8192;
        const mem::PlanResult r = mem::plan(facts, d, pc);
        CHECK(r.devices.size() == 1);
        if (r.devices.size() != 1) return;
        const std::vector<uint64_t> load_state = saguaro::app::load_state_bytes(s, {0}, 1, 64);
        const saguaro::app::CacheFit f = saguaro::app::cache_fit(s, {0}, r, load_state);
        CHECK(f.any && f.slot_bytes[0] > 0 && f.slots[0] > f.floor[0]);
        if (!f.any || f.slot_bytes[0] == 0 || f.slots[0] <= f.floor[0]) return;
        const std::vector<uint64_t> cb = saguaro::app::cache_bytes(f);
        const uint64_t taken = r.devices[0].must + cb[0];
        const uint64_t state = r.devices[0].capacity > taken ? r.devices[0].capacity - taken : 0;
        saguaro::app::CardBudget budget;
        budget.init({0}, {state}, f);
        uint64_t gave = 0, took = 0;
        budget.give_way = [&](int, uint64_t b) { gave += b; return b; };
        budget.take_back = [&](int, uint64_t b) { took += b; return b; };
        const uint64_t want = f.slot_bytes[0] * 2;   // (a growth past the budget: two slots' worth)
        budget.make_room(0, state, want, false);
        CHECK(gave > 0 && gave <= (f.slots[0] - f.floor[0]) * f.slot_bytes[0]);
        CHECK(budget.given[0] == gave);
        CHECK(budget.quiet(0, state) == 0);   // (a quiet point right after a give-way: a growth is under way)
        CHECK(budget.quiet(0, state, true) > 0);
        CHECK(took > 0 && took <= gave);
    }
}

static void test_registry(const std::string& pack) {
    fam::register_mm3();
    const sm::Family* f = sm::find_family("mm3");
    CHECK(f != nullptr);
    if (!f) return;
    const auto m = f->factory(config(pack, {0}));
    CHECK(m != nullptr);
    sm::ReadCtx ctx;
    const int32_t tok = 1;
    const sm::Status st = m->prefill(sm::SeqView{}, std::span<const int32_t>(&tok, 1), ctx);
    CHECK(!st.ok && st.message.rfind("mm3: ", 0) == 0);   // (unbound, or a build without the engine: by name)
}

// (PLAN-ds4-pack-path-144 step 2: mm3.txt's model_dir stale - the model's folder moved, or was copied: the shards
// are taken from beside the pack by name and size, a truncated copy is no shard, and the named folder's own file
// stays the load's to refuse - the "outside its file" check above)
static void test_pack_path(const std::filesystem::path& dir) {
    const std::filesystem::path root = dir / "pack_path";
    std::filesystem::remove_all(root);
    const std::filesystem::path pack = root / "moved" / "maya-mm3";
    std::filesystem::create_directories(pack);
    {
        std::ofstream m(pack / "mm3.txt");
        m << "model_dir " << (root / "gone").string() << "\n";
    }
    {
        std::ofstream t(pack / "tensors.txt");
        t << "file 0 shard.gguf\n"
          << "t w F32 0 0 4096 1024\n";
    }
    {
        std::ofstream f(root / "moved" / "shard.gguf", std::ios::binary);
        f.seekp(4095);
        f.put(0);
    }
    ::mm3::Pack pk;
    std::string err;
    CHECK(pk.load(pack.string(), err));
    CHECK(err.empty());
    CHECK(pk.paths.size() == 1 && std::filesystem::path(pk.paths[0]) == root / "moved" / "shard.gguf");
    CHECK(pk.map[0] != nullptr && pk.map_bytes[0] == 4096);
    const ::mm3::Tensor* w = pk.get("w");
    CHECK(w != nullptr && w->bytes == 4096 && pk.data(*w)[0] == 0);   // (the mapping reads through)
    // a truncated copy beside the pack is no shard: the load fails, naming the path it tried first
    {
        std::ofstream f(root / "moved" / "shard.gguf", std::ios::binary);
        f.seekp(4094);
        f.put(0);
    }
    ::mm3::Pack pk2;
    CHECK(!pk2.load(pack.string(), err));
    CHECK(err.find("cannot open or map") != std::string::npos);
    CHECK(err.find((root / "gone" / "shard.gguf").string()) != std::string::npos);
    std::filesystem::remove_all(root);
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("mm3_spec_test." + std::to_string(std::filesystem::hash_value(std::filesystem::current_path())));
    std::filesystem::remove_all(dir);
    const std::string pack = write_pack(dir / "pack"), broken = write_pack(dir / "short", true);
    test_declaration(pack);
    test_placement(pack);
    test_free_room_split(pack);
    test_free_room_failing_case(pack);
    test_refusals(pack, broken);
    test_caches(pack);
    test_window(pack);
    test_store(pack);
    test_take();
    test_host_kv_fault();
    test_booking(pack);
    test_settings(pack);
    test_vision(pack);
    test_dspark(pack);
    test_ring_moves(pack);
    test_booked_once(pack);
    test_dev_logits(pack);
    test_index_grows(pack);
    test_registry(pack);
    test_pack_path(dir);
    std::filesystem::remove_all(dir);
    std::printf("mm3_spec_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
