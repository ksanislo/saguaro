// models/glm/tests/glm_draft_test.cpp - the drafts' plan (unit 4 of docs/design/GLM-ON-HOST.md): with the config
// asking for drafts, the placed spec books the window's record in the fixed part, the fourth ("drafter") part on
// the card holding the NextN block, the block's pooled keys' run in that card's indexer part, the window's and the
// drafts' working buffers, and the drafts' cap - and with drafts off every figure is the one the declaration made
// before. CPU only: a made-up pack folder (glm_host_pack_test's shape), placed and declared, no GPU, no engine.
#include "glm/glm_model.hpp"
#include "glm/glm_pack.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace gs = saguaro::model::glm;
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

// 6 trunk layers (even ones DSA), 1 dense, a NextN block; 16 experts, 2 a token (glm_host_pack_test's pack)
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

// The fixed part's bytes, re-derived from the geometry the way the engine's host_part adds them (glm_host.cu):
// the residual pair, the KDA layers' states and conv history, the DSA layers' two indexer rings, the window's
// record with `drafts` on (each recurrent layer's states before the window + its rows' KDA inputs; the NextN
// part's two indexer rings + the window rows' trunk hidden states), the position mark.
static uint64_t want_fixed(const gs::Geometry& g, int l0, int l1, int64_t ctx, int drafts) {
    const int64_t ring = std::min<int64_t>(ctx, gs::kIndexRing);
    const int64_t DI = g.d_inner();
    int64_t floats = (int64_t) 2 * g.hc * g.n_embd;
    int n_kda = 0;
    for (int il = l0; il < l1; ++il) {
        if (g.head_kv[(size_t) il] == 0) {
            floats += DI * g.kda_head_dim + 3 * DI * (g.d_conv - 1);
            ++n_kda;
        } else {
            floats += 2 * g.idx_key * ring;
        }
    }
    if (drafts > 0) {
        const int64_t W = 1 + drafts;
        const int64_t run = DI * g.kda_head_dim + 3 * DI * (g.d_conv - 1);
        const int64_t kin = W * (3 * DI + 2 * g.kda_head_dim + g.n_head);
        if (n_kda > 0) floats += (int64_t) n_kda * (run + kin);
        if (l1 == g.layers) floats += 2 * g.idx_key * ring + W * g.n_embd;
    }
    return (uint64_t) floats * 4 + gs::kStateMark;
}

// host_draft_alloc's working buffers on a card, re-derived (glm_host.cu): the window's rows (rows_max() at most:
// their residual pairs, embeddings, hops), the commit's replay scratch with KDA layers, the NextN card's draft
// rows (host_rows slots), chain state and embeddings.
static uint64_t want_work(const gs::Geometry& g, int drafts, bool kda, bool block) {
    const int64_t E = g.n_embd, hcE = (int64_t) g.hc * g.n_embd, DI = g.d_inner();
    const int64_t R = gs::kStepRows, S = 1;   // (cfg.parallel's default: one row a step)
    uint64_t b = (uint64_t) R * 2 * (uint64_t) hcE * 4 + (uint64_t) R * (uint64_t) E * 4 +
                 (uint64_t) R * (uint64_t) hcE * 4;
    if (kda) b += 8ull * 5 * (uint64_t) DI * 4;
    if (block)
        b += (uint64_t) S * (uint64_t) E * 4 * 3 + (uint64_t) S * (uint64_t) ((2 * E / 32) * 36) +
             (uint64_t) (1 + drafts) * (uint64_t) E * 4 + (uint64_t) E * 4;
    return b;
}

int main() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "glm_draft_test";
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
    const gs::Geometry& g = p.geometry;
    CHECK(g.has_drafter && g.nextn == 1);   // (the pack carries the NextN block)
    const int64_t ctx = 32768;

    ModelConfig cfg;
    cfg.pack = dir;
    cfg.devices = {0};
    cfg.max_context = ctx;

    {   // drafts off (the default): the declaration is the one the family made before - three parts, no cap
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.state.size() == 3 && s.state[0].name == "kv" && s.state[1].name == "indexer" &&
              s.state[2].name == "rings");
        CHECK(s.caps.drafts.empty());
        CHECK(s.state[2].fixed_bytes == want_fixed(g, 0, g.layers, ctx, 0));
        CHECK(s.state[1].blocks == g.dsa_layers() && s.state[1].bytes_per_cell ==
                  (uint64_t) g.dsa_layers() * gs::pool_row_bytes(g));
    }
    {   // drafts on: the record in the fixed part, the fourth part, the block's pooled keys' run, the cap
        ModelConfig d = cfg;
        d.draft = 3;
        const ModelSpec s = gs::describe_config(d);
        CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == DraftKind::mtp);
        CHECK(s.state.size() == 4);
        CHECK(s.state[0].name == "kv" && s.state[1].name == "indexer" && s.state[2].name == "rings" &&
              s.state[3].name == "drafter");
        // the fourth part: the NextN block's own latent rows, one a position
        CHECK(s.state[3].bytes_per_cell == gs::kv_row_bytes(g) && s.state[3].fixed_bytes == 0 &&
              s.state[3].blocks == 1 && s.state[3].dev == 0);
        // the block's pooled keys ride in the indexer part's run past the trunk's: one run more
        CHECK(s.state[1].blocks == g.dsa_layers() + 1 &&
              s.state[1].bytes_per_cell == (uint64_t) (g.dsa_layers() + 1) * gs::pool_row_bytes(g));
        CHECK(s.state[0].blocks == g.dsa_layers());   // (the latent rows stay the trunk's)
        // the fixed part carries the window's record
        CHECK(s.state[2].fixed_bytes == want_fixed(g, 0, g.layers, ctx, 3));
        CHECK(s.state[2].fixed_bytes > want_fixed(g, 0, g.layers, ctx, 0));
    }
    {   // the working buffers are booked against the pool's spare, on every card with KDA layers / the block
        std::vector<gs::Card> off, on;
        CHECK(gs::place(cfg, p, off).empty() && off.size() == 1);
        ModelConfig d = cfg;
        d.draft = 3;
        CHECK(gs::place(d, p, on).empty() && on.size() == 1);
        CHECK(on[0].fixed == want_fixed(g, 0, g.layers, ctx, 3) && off[0].fixed == want_fixed(g, 0, g.layers, ctx, 0));
        const uint64_t want = want_work(g, 3, true, true);
        CHECK(on[0].work == off[0].work + want);
        CHECK(want > 0 && off[0].weights == on[0].weights);
    }
    {   // over several cards: the fourth part and the extra indexer run on the card holding the NextN block alone
        ModelConfig d = cfg;
        d.draft = 3;
        d.devices = {2, 0, 1};
        d.layout = "2,3";
        const ModelSpec s = gs::describe_config(d);
        CHECK(s.placement && s.placement->devices.size() == 3 && s.placement->layout == "layer-split");
        // three parts a card, plus the drafter's on the last: kv/indexer/rings x3 + drafter
        CHECK(s.state.size() == 3 * 3 + 1);
        const StatePart& dr = s.state.back();
        CHECK(dr.name.rfind("drafter", 0) == 0 && dr.dev == 1 && dr.bytes_per_cell == gs::kv_row_bytes(g));
        // the cards' layers: [0,2) dev 2, [2,3) dev 0, [3,6) dev 1; head_kv {4,0} {4} {0,4,0}
        int drafter_parts = 0;
        for (const StatePart& x : s.state)
            if (x.name.rfind("drafter", 0) == 0) ++drafter_parts;
        CHECK(drafter_parts == 1);
        for (const StatePart& x : s.state) {
            if (x.name.rfind("indexer", 0) != 0) continue;
            const int want_blocks = x.dev == 1 ? 2 : 1;   // (the block's pooled keys' run on dev 1's card alone)
            CHECK(x.blocks == want_blocks);
        }
        // the fixed parts carry their cards' records: dev 0's card has no KDA layer (no record there), the
        // last card's also the block's rings and hidden states
        const StatePart& r0 = s.state[2];   // rings.0, dev 2, layers [0,2)
        const StatePart& r1 = s.state[5];   // rings.1, dev 0, layers [2,3)
        const StatePart& r2 = s.state[8];   // rings.2, dev 1, layers [3,6)
        CHECK(r0.fixed_bytes == want_fixed(g, 0, 2, ctx, 3));
        CHECK(r1.fixed_bytes == want_fixed(g, 2, 3, ctx, 3));
        CHECK(r2.fixed_bytes == want_fixed(g, 3, 6, ctx, 3));
    }
    {   // a last card without a DSA layer has nowhere for the block's pooled keys: the plan refuses it
        ModelConfig d = cfg;
        d.draft = 3;
        d.devices = {0, 1};
        d.layout = "5";   // [0,5) and [5,6): layer 5 is a KDA layer (head_kv 0)
        const ModelSpec s = gs::describe_config(d);
        CHECK(s.placement && s.placement->layout == "none" && !s.placement->notes.empty());
        CHECK(s.placement->notes.back().find("NextN") != std::string::npos);
    }
    {   // the width the family serves is capped at rows_max() - 1 (the engine's host_drafts clamp): asking for
        // more books the same as asking for the cap - tested through describe_config, so this file compiles
        // against the declaration's headers alone
        ModelConfig big = cfg;
        big.draft = 100;
        ModelConfig cap = cfg;
        cap.draft = gs::kStepRows - 1;   // (7: rows_max() - 1)
        const ModelSpec sb = gs::describe_config(big), sc = gs::describe_config(cap);
        CHECK(sb.state.size() == 4 && sc.state.size() == 4);
        CHECK(sb.state[2].fixed_bytes == sc.state[2].fixed_bytes);
        CHECK(sb.state[2].fixed_bytes == want_fixed(g, 0, g.layers, ctx, gs::kStepRows - 1));
        std::vector<gs::Card> wb, wc;
        CHECK(gs::place(big, p, wb).empty() && gs::place(cap, p, wc).empty());
        CHECK(wb[0].work == wc[0].work && wb[0].fixed == wc[0].fixed);
        // ... and no drafter at all when the config's drafter is off, however many drafts it asks for
        ModelConfig node = cfg;
        node.draft = 3;
        node.drafter = false;
        const ModelSpec sn = gs::describe_config(node);
        CHECK(sn.state.size() == 3 && sn.caps.drafts.empty());
        CHECK(sn.state[2].fixed_bytes == want_fixed(g, 0, g.layers, ctx, 0));
    }

    gs::register_glm();
    std::printf("glm_draft_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}