// models/glm/tests/glm_kvwindow_test.cpp - the K/V window's declaration and plan (unit 5): the placed spec's kv part
// is the windowed one (Tier::both, caps.kv_host_tier) while the indexer's pooled keys, the drafter's rows and the
// rings stay in VRAM, the host's plan books a windowed part as its window of cells on the card with the rest of
// the K/V in the host tier, and the window's layout arithmetic (glm_kv_window.hpp - the bounds row_regions and
// host_open check, the -split offsets, the two-tier reads' base choice) holds to its one description. CPU only: a
// made-up pack folder (the shape glm_host_pack_test writes), no GPU, no engine.
#include "glm/glm_model.hpp"
#include "glm/glm_pack.hpp"

#include "../../../app/model_host/host_plan.hpp"
#include "saguaro/core/glm_kv_window.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace gs = saguaro::model::glm;
namespace app = saguaro::app;
namespace mem = saguaro::mem;
using namespace saguaro::model;

static int g_failures = 0, g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

static void put32(std::ostream& o, uint32_t x) { o.write((const char*) &x, 4); }
static void put64(std::ostream& o, uint64_t x) { o.write((const char*) &x, 8); }
static void putstr(std::ostream& o, const std::string& s) {
    put64(o, s.size());
    o.write(s.data(), (std::streamsize) s.size());
}

struct T {
    std::string name;
    uint32_t type;   // 0 F32, 8 Q8_0
    std::vector<uint64_t> dims;
};

static void write_gguf(const std::string& path, const std::map<std::string, uint32_t>& u32s,
                       const std::vector<uint32_t>& head_kv, const std::vector<T>& tensors) {
    std::ofstream f(path, std::ios::binary);
    put32(f, 0x46554747u);
    put32(f, 3);
    put64(f, tensors.size());
    put64(f, u32s.empty() ? 0 : u32s.size() + 2);
    if (!u32s.empty()) {
        putstr(f, "general.architecture");
        put32(f, 8);
        putstr(f, "glm5next");
        for (const auto& [k, v] : u32s) {
            putstr(f, "glm5next." + k);
            put32(f, 4);
            put32(f, v);
        }
        putstr(f, "glm5next.attention.head_count_kv");
        put32(f, 9);
        put32(f, 4);
        put64(f, head_kv.size());
        for (uint32_t v : head_kv) put32(f, v);
    }
    uint64_t off = 0;
    for (const T& t : tensors) {
        putstr(f, t.name);
        put32(f, (uint32_t) t.dims.size());
        uint64_t n = 1;
        for (uint64_t d : t.dims) {
            put64(f, d);
            n *= d;
        }
        put32(f, t.type);
        put64(f, off);
        off += ((t.type == 8 ? n / 32 * 34 : n * 4) + 31) / 32 * 32;
    }
    const uint64_t at = (uint64_t) f.tellp();
    const std::string zeros((size_t) ((32 - at % 32) % 32 + off), '\0');
    f.write(zeros.data(), (std::streamsize) zeros.size());
}

// the shape glm_host_pack_test writes: 6 trunk layers (even ones DSA), 1 dense, a NextN block; 16 experts, 2 a token;
// kv_lora 32 (a 64-byte latent row), the indexer's 16-byte pooled row a position
static std::string write_pack(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    fs::remove_all(root);
    fs::create_directories(root / "pack");
    const std::map<std::string, uint32_t> m = {
        {"embedding_length", 64}, {"attention.head_count", 4}, {"attention.kv_lora_rank", 32}, {"kda.head_dim", 8},
        {"ssm.conv_kernel", 4}, {"attention.indexer.key_length", 16}, {"attention.indexer.kpool", 4},
        {"attention.indexer.top_k", 8}, {"hyper_connection.count", 4}, {"expert_count", 16}, {"expert_used_count", 2},
        {"expert_feed_forward_length", 32}, {"leading_dense_block_count", 1}, {"vocab_size", 320}, {"block_count", 7},
        {"nextn_predict_layers", 1}, {"context_length", 65536}};
    std::vector<T> a = {{"token_embd.weight", 8, {64, 320}}, {"output.weight", 8, {64, 320}}, {"output_norm.weight", 0, {64}}};
    std::vector<T> b;
    std::string index = "# name served kind\n";
    for (const T& t : a) index += t.name + " s " + (t.type == 8 ? "0" : "1") + "\n";
    for (int il = 0; il < 7; ++il) {
        b.push_back({"blk." + std::to_string(il) + ".attn_q.weight", 8, {64, (uint64_t) (32 * (il + 1))}});
        index += b.back().name + " s 0\n";
    }
    write_gguf((root / "Tiny-GLM-00001-of-00002.gguf").string(), m, {4, 0, 4, 0, 4, 0, 4}, a);
    write_gguf((root / "Tiny-GLM-00002-of-00002.gguf").string(), {}, {}, b);
    std::ofstream(root / "pack" / "index.txt") << index;
    std::ofstream ne(root / "pack" / "native_experts.txt");
    ne << "# layer gu_type d_type gu_off gu_bytes; absolute offsets in Tiny-GLM-00001-of-00002.gguf, 16 experts\n";
    for (int il = 1; il < 6; ++il) ne << il << " 8 8 4096 " << (il < 3 ? 1000 : 2000) << " 0 0\n";
    return (root / "pack").string();
}

int main() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "glm_kvwindow_test";
    // (ref/RULES.md 12-28: a test removes every folder and file it makes in /tmp, also when it fails - the guard
    // takes the folder down on every way out, a throw between here and the end included)
    struct Guard {
        std::filesystem::path root;
        ~Guard() {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
    } guard{root};
    const std::string dir = write_pack(root);
    unsetenv("SAGUARO_GLM_KV_INT8");

    gs::Pack p;
    std::string err;
    CHECK(gs::read_pack(dir, p, err));
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());

    // ---- the declaration: the kv part is the windowed one, the rest stays in VRAM ------------------------------
    ModelConfig cfg;
    cfg.pack = dir;
    cfg.devices = {0};
    cfg.max_context = 32768;
    {
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.placement && s.state.size() == 3);   // kv, indexer, rings (the config asks for no drafts)
        const StatePart& kv = s.state[0];
        CHECK(kv.name == "kv" && kv.tiers == Tier::both && kv.bytes_per_cell == 3 * 64 && kv.blocks == 3);
        CHECK(s.state[1].name == "indexer" && s.state[1].tiers == Tier::vram);
        CHECK(s.state[2].name == "rings" && s.state[2].tiers == Tier::vram && s.state[2].bytes_per_cell == 0);
        CHECK(s.caps.kv_host_tier && !s.caps.read_beside && !s.caps.images);
        // (the window is the host's to settle: the declaration does not name one - the Store slides only with
        // StoreConfig::window_cells, and split is 0 without it)
    }
    {   // the drafts on: the fourth ("drafter") part stays in VRAM (the NextN block stands on the head card alone)
        ModelConfig c = cfg;
        c.draft = 2;
        const ModelSpec s = gs::describe_config(c);
        CHECK(s.state.size() == 4);
        CHECK(s.state[0].tiers == Tier::both);
        CHECK(s.state[3].name == "drafter" && s.state[3].tiers == Tier::vram && s.state[3].bytes_per_cell == 64);
    }
    {   // several cards: every DSA card's kv part is windowed, a card without a DSA layer declares none
        ModelConfig c = cfg;
        c.devices = {2, 0, 1};
        c.layout = "1,2";   // the middle card holds a KDA layer alone (no per-cell parts)
        const ModelSpec s = gs::describe_config(c);
        int both = 0;
        for (const StatePart& x : s.state)
            if (x.tiers == Tier::both) {
                ++both;
                CHECK(x.name.rfind("kv.", 0) == 0);
            }
        CHECK(both == 2);   // the cards holding DSA layers (0 and 2), not the middle one
    }

    // ---- the plan: a windowed part is booked as its window of cells on the card, the rest in the host tier -----
    const int64_t ctx = 32768, W = 8192;
    const uint64_t kv_cell = 3 * 64, ix_cell = 3 * 16;
    {
        const ModelSpec s = gs::describe_config(cfg);
        mem::ModelDemand d0, d1;
        CHECK(app::card_demand(s, {0}, 2, 1, &d0, ctx).empty());   // no window: every cell in VRAM
        CHECK(app::card_demand(s, {0}, 2, 1, &d1, ctx, W).empty());
        CHECK(d0.kv_resident_cells == 0 && d0.device_window_bytes_per_token.empty());
        CHECK(d0.device_kv_bytes_per_token[0] == kv_cell + ix_cell);
        CHECK(d0.kv_bytes_per_token == 0);   // (no window: nothing is in the host tier)
        CHECK(d1.kv_resident_cells == (uint64_t) W);
        CHECK(d1.device_window_bytes_per_token[0] == kv_cell && d1.device_pinned_bytes_per_token[0] == kv_cell);
        CHECK(d1.device_kv_bytes_per_token[0] == ix_cell);   // (the indexer stays whole in VRAM)
        CHECK(d1.kv_bytes_per_token == kv_cell);   // (the pinned total: the windowed part's whole K/V, the indexer's is on the card)
        CHECK(d1.device_must_bytes[0] < d0.device_must_bytes[0]);   // (the window leaves the card the rest of the K/V)
    }
    {   // a window at or above the context is no window (the whole context fits the card's window)
        const ModelSpec s = gs::describe_config(cfg);
        mem::ModelDemand d;
        CHECK(app::card_demand(s, {0}, 2, 1, &d, ctx, ctx).empty());
        CHECK(d.kv_resident_cells == 0 && d.device_kv_bytes_per_token[0] == kv_cell + ix_cell);
    }
    // ---- item 2 (glm-joined-144): drafter, window staging and tower each booked once, all on and all off ---------
    {   // all on: the drafter's rows and the indexer's (with the drafter's pooled key's run) whole in VRAM, the
        //        windowed kv part as its window on the card with its whole K/V in the host tier, the tower's loan
        ModelConfig c = cfg;
        c.draft = 2;
        ModelSpec s = gs::describe_config(c);
        CHECK(s.state.size() == 4);                       // kv, indexer, rings, drafter
        VisionSpec v;                                     // the tower's loan, a known figure (the config's mmproj sets it)
        v.peak_bytes = 2ull << 30;
        v.tokens_per_picture = 4096;
        v.served = true;
        v.on_card = true;
        s.vision = v;
        s.caps.images = true;
        const uint64_t ix_d = 4 * 16;                     // the indexer's runs past the trunk's: the drafter's pooled key
        mem::ModelDemand d;
        CHECK(app::card_demand(s, {0}, 2, 1, &d, ctx, W).empty());
        CHECK(d.kv_resident_cells == (uint64_t) W);
        CHECK(d.device_window_bytes_per_token[0] == kv_cell);   // the window staging on the card
        CHECK(d.device_pinned_bytes_per_token[0] == kv_cell);   // its whole K/V in the host tier
        CHECK(d.kv_bytes_per_token == kv_cell);
        CHECK(d.device_kv_bytes_per_token[0] == ix_d + 64);     // the indexer (drafter's pooled key's run) and the drafter's rows
        CHECK(d.vision_loan_bytes == v.peak_bytes);             // the tower's loan, once
        // (each part in one place only: the windowed kv in the window, the indexer and drafter in the whole VRAM -
        //  no part counted in two of the demand's places)
        CHECK(d.device_window_bytes_per_token[0] + d.device_kv_bytes_per_token[0] == kv_cell + ix_d + 64);
    }
    {   // all off: no drafter part, no window, no tower - nothing booked for any of them
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.state.size() == 3);                       // (the config asks for no drafts: no drafter part)
        CHECK(!s.vision.has_value());
        mem::ModelDemand d;
        CHECK(app::card_demand(s, {0}, 2, 1, &d, ctx).empty());
        CHECK(d.kv_resident_cells == 0 && d.device_window_bytes_per_token.empty());
        CHECK(d.vision_loan_bytes == 0);
        CHECK(d.device_kv_bytes_per_token[0] == kv_cell + ix_cell);   // (kv + indexer whole in VRAM, the drafter's not there)
    }

    // ---- the window's layout (glm_kv_window.hpp - the one description row_regions, host_open and the two-tier
    // reads hold to): the bounds per branch, the -split offsets re-derived, the base choice -------------------------
    {
        namespace wc = maya::core;
        const int64_t S = 40, W = 16, H = 64, X = 96;   // the split, the card's window, the host region, the indexer
        const std::string who = "glm: card 0's ";
        const int vram_base = 1, host_base = 2;   // (fake bases: pointers as integers, never touched)
        auto view = [&](int64_t split, int64_t vc, int64_t hc, const void* vb, const void* hb, bool both) {
            wc::WindowView w;
            w.split = split;
            w.vram_cells = vc;
            w.host_cells = hc;
            w.vram = vb;
            w.host = hb;
            w.indexer_cells = X;
            w.both = both;
            return w;
        };
        CHECK(wc::window_why(view(S, W, H, &vram_base, &host_base, true), who).empty());   // (the window holds)
        CHECK(wc::window_why(view(0, X, 0, &vram_base, nullptr, false), who).empty());     // (split 0: no window)
        CHECK(!wc::window_why(view(-1, W, H, &vram_base, &host_base, true), who).empty());   // a negative split
        CHECK(!wc::window_why(view(S, W, H, &vram_base, &host_base, false), who).empty());  // (not Tier::both)
        CHECK(!wc::window_why(view(S, W, S - 1, &vram_base, &host_base, true), who).empty());   // host short of split
        CHECK(!wc::window_why(view(S, W, H, &vram_base, nullptr, true), who).empty());     // (no host region)
        CHECK(!wc::window_why(view(S, 0, H, nullptr, &host_base, true), who).empty());     // (no VRAM window)
        CHECK(!wc::window_why(view(S, X - S + 1, H, &vram_base, &host_base, true), who).empty());   // past indexer
        CHECK(!wc::window_why(view(0, W, 0, &vram_base, nullptr, false), who).empty());    // (split 0, caches differ)
        // the refusal names the numbers (as the load line's discipline says what it is)
        CHECK(wc::window_why(view(-1, W, H, &vram_base, &host_base, true), who).find("-1") != std::string::npos);
        CHECK(wc::window_why(view(S, X - S + 1, H, &vram_base, &host_base, true), who).find(std::to_string(X)) !=
              std::string::npos);
    }
    {   // the offsets re-derived (host_open's): the card's run offset by -split, the host's absolute - every
        // position of the conversation lands in its run's bytes, at the cell the reads index
        namespace wc = maya::core;
        const int64_t row = 64, S = 40, W = 16, H = 64;
        for (int64_t run = 0; run < 3; ++run) {
            const int64_t card = wc::window_card_run(run, W, row, S);   // run * W * row - S * row
            const int64_t hostb = wc::window_host_run(run, H, row);     // run * H * row
            CHECK(card == run * W * row - S * row && hostb == run * H * row);
            for (int64_t p = 0; p < S + W; ++p) {
                const int64_t tier = wc::window_tier(p, S), cell = wc::window_cell(p, S);
                // the card's base moved up by split rows, so an absolute position indexes it the same way
                const int64_t at = tier == 0 ? hostb + cell * row : card + p * row;
                CHECK(tier == 0 ? (at >= hostb && at < hostb + H * row && cell == p)
                                : (at >= card + S * row && at < card + (S + W) * row && cell == p - S));
            }
            // split 0 (and the window's cells == the context's) reduces to the offset before the window
            CHECK(wc::window_card_run(run, W, row, 0) == run * W * row);
            CHECK(wc::window_tier(7, 0) == 1 && wc::window_cell(7, 0) == 7);
        }
    }
    {   // the base choice (window_base - lat_base in glm_fast.cu / glm_batch.cu): the host's below the split,
        // the card's at or above it, lat alone without a window (the fake bases are integers, never touched)
        namespace wc = maya::core;
        const uint16_t* const lat = (const uint16_t*) (intptr_t) 0x1000;
        const uint16_t* const host = (const uint16_t*) (intptr_t) 0x2000;
        CHECK(wc::window_base(lat, host, 40, 0) == host);
        CHECK(wc::window_base(lat, host, 40, 39) == host);   // (the last cell below the split)
        CHECK(wc::window_base(lat, host, 40, 40) == lat);    // (the first cell at it)
        CHECK(wc::window_base(lat, host, 40, 1000) == lat);
        CHECK(wc::window_base(lat, (const uint16_t*) nullptr, 40, 3) == lat);   // (no host tier: the card's alone)
        CHECK(wc::window_base(lat, host, 0, 3) == lat);       // (no window: the card's alone)
        CHECK(wc::window_base(lat, host, 0, 1000) == lat);
    }

    std::printf("glm_kvwindow_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}