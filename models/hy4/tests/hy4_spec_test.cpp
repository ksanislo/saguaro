// models/hy4/tests/hy4_spec_test.cpp - the Hy4 family without a card: a small made-up model as a packed folder and as a
// GGUF header (the same declaration from both), the parts' sizes and layout, the placement, the refusals, and the parts
// through the host's Store (growth, checkpoint, save and load).
#include "hy4/hy4_family.hpp"
#include "hy4/hy4_draft.hpp"
#include "hy4/hy4_run.hpp"
#include "hy4/hy4_spec.hpp"
#include "hy4/hy4_tower.hpp"   // (unit 7: the seat adapter over the engine's tower, tested here with a fake engine)
#include "hy4_model.hpp"   // (Options and external_refusal: no GPU header in it)

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace hf = saguaro::model::hy4fam;
namespace fs = std::filesystem;

static int checks = 0, failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        ++checks;                                                           \
        if (!(c)) {                                                         \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                   \
    } while (0)

struct T {
    const char* name;
    uint32_t type;
    const char* tn;
    std::vector<uint64_t> ne;
    uint64_t bytes;
};
// layer 0 dense and indexed, 1 and 2 sliding window, 3 indexed; 8 experts of Q8_0
static std::vector<T> tensors() {
    std::vector<T> t = {{"token_embd.weight", 0, "F32", {256, 1000}, 1024000},
                        {"output.weight", 0, "F32", {256, 1000}, 1024000},
                        {"output_norm.weight", 0, "F32", {256}, 1024},
                        {"blk.0.attn_q_a.weight", 30, "BF16", {256, 64}, 32768},
                        {"blk.0.ffn_up.weight", 0, "F32", {256, 512}, 524288}};
    static const std::string names[3][3] = {
        {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"},
        {"blk.2.ffn_gate_exps.weight", "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"},
        {"blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"}};
    for (const auto& l : names)
        for (const std::string& n : l) t.push_back({n.c_str(), 8, "Q8_0", {256, 256, 8}, 256 / 32 * 34 * 256 * 8});
    return t;
}

static void write_folder(const fs::path& d, const std::string& arch, int kpool, int mtp = 0, int mtp_swa = 0) {
    fs::create_directories(d);
    const std::string tail = mtp ? (mtp_swa ? ",1" : ",0") : "";
    std::ofstream(d / "hy4.txt")
        << "arch " << arch << "\nn_layer 4\nn_mtp " << mtp << "\nn_embd 256\nn_vocab 1000\ncontext_length 65536\nn_ff 512\n"
        << "n_dense_lead 1\nn_expert 8\nn_expert_used 2\nn_ff_exp 256\nn_expert_latent 256\nswiglu_limit 0.0,0.0,0.0,0.0"
        << (mtp ? ",0.0" : "") << "\n"
        << "rms_eps 1e-05\nq_lora 64\nkv_lora 512\nk_mla 128\nv_mla 64\nrope_dim 64\nrope_base 10000.0\n"
        << "rope_base_swa 10000.0\nn_swa 512\nheads 64,64,64,64" << (mtp ? ",64" : "") << "\nswa 0,1,1,0" << tail
        << "\nindexer 1,0,0,1" << (mtp ? ",1" : "") << "\nix_heads 4\nix_dim 128\n"
        << "ix_top_k 64\nix_kpool " << kpool << "\nix_select_tail 1\nhc 2\nhc_eps 1e-06\nhc_magnitude 1.0\nbos 1\neos 2\n"
        << "model_dir /nowhere/Hy4-Tiny\n";
    std::ofstream t(d / "tensors.txt");
    t << "file 0 tiny.gguf\n";
    uint64_t off = 0;
    for (const T& x : tensors()) {
        t << "t " << x.name << " " << x.tn << " 0 " << off << " " << x.bytes;
        for (uint64_t n : x.ne) t << " " << n;
        t << "\n";
        off += x.bytes;
    }
}

// (unit 7, hy4-pictures-144) a pack that carries the vision tower: write_folder's base plus the vision.* keys
// hy4.txt reads and the patch-embedding tensor vision_in_pack looks for.  good writes a geometry that runs (out_dim
// matching the tiny model's n_embd 256, the image tokens present); bad leaves the image tokens out (they default to
// -1, so vision_geometry fails and the family serves text only, saying why, by name).  The rest are the released
// geometry's defaults - patch 16, merge 2 (factor 32), max_pixels 4194304 - so 8192 tokens a picture at the most.
static void add_vision(const fs::path& d, bool good = true) {
    {
        std::ofstream h(d / "hy4.txt", std::ios::app);
        h << "vision.dim 1152\nvision.out_dim 256\n";
        if (good) h << "vision.image_token 120120\nvision.image_start 120118\nvision.image_end 120119\n";
    }
    {
        std::ofstream t(d / "tensors.txt", std::ios::app);
        t << "t v.patch_embd.weight 0 0 0 3538944 1152 3 16 16\n";
    }
}

// (unit 7) the seat's file formats, the tower's own copies (models/hy4/hy4_tower.cpp's img1_read and the SVE1 head
// it writes, runtime/sched's img1.hpp's transcription): an IMG1 blob's pictures and an SVE1 answer's records, so the
// fake-card test writes a blob and reads the answer back the way the host does.
struct PicSpec {
    int64_t start;
    int32_t w, h;
};
static void write_img1(const fs::path& p, const std::vector<PicSpec>& pics, uint8_t fill = 7) {
    std::ofstream f(p, std::ios::binary);
    const int32_t magic = 0x31474d49;   // "IMG1"
    const int32_t count = (int32_t) pics.size();
    f.write((const char*) &magic, 4);
    f.write((const char*) &count, 4);
    for (const PicSpec& q : pics) {
        f.write((const char*) &q.start, 8);
        f.write((const char*) &q.w, 4);
        f.write((const char*) &q.h, 4);
        const std::vector<uint8_t> rgb((size_t) q.w * q.h * 3, fill);
        f.write((const char*) rgb.data(), (std::streamsize) rgb.size());
    }
}
struct SveRec {
    int32_t n_tokens = 0, nx = 0, ny = 0, out_dim = 0;
    std::vector<float> rows;
};
static bool read_sve1(const fs::path& p, std::vector<SveRec>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    while (f.peek() != EOF) {
        int32_t head[5];
        f.read((char*) head, 20);
        if (!f || head[0] != 0x31455653) return false;   // "SVE1"
        SveRec r;
        r.n_tokens = head[1];
        r.nx = head[2];
        r.ny = head[3];
        r.out_dim = head[4];
        r.rows.assign((size_t) r.n_tokens * (size_t) r.out_dim, 0.0f);
        f.read((char*) r.rows.data(), (std::streamsize) r.rows.size() * 4);
        if (!f) return false;
        out.push_back(std::move(r));
    }
    return true;
}

// a GGUF of the same model: the header, and a data section of zeros (sparse)
static void write_gguf(const fs::path& p, const std::string& arch) {
    std::string b;
    auto raw = [&](const void* v, size_t n) { b.append((const char*) v, n); };
    auto u32 = [&](uint32_t v) { raw(&v, 4); };
    auto u64 = [&](uint64_t v) { raw(&v, 8); };
    auto str = [&](const std::string& s) { u64(s.size()), b += s; };
    uint64_t n_kv = 0;
    std::string head;
    auto kU = [&](const std::string& k, uint32_t v) { str("hy_v4_flash." + k), u32(4), u32(v), ++n_kv; };
    auto kF = [&](const std::string& k, float v) { str("hy_v4_flash." + k), u32(6), raw(&v, 4), ++n_kv; };
    auto kA = [&](const std::string& k, std::vector<uint32_t> v) {
        str("hy_v4_flash." + k), u32(9), u32(4), u64(v.size());
        for (uint32_t x : v) u32(x);
        ++n_kv;
    };
    str("general.architecture"), u32(8), str(arch), ++n_kv;
    kU("block_count", 4), kU("embedding_length", 256), kU("vocab_size", 1000), kU("context_length", 65536);
    kU("feed_forward_length", 512), kU("leading_dense_block_count", 1), kU("expert_count", 8), kU("expert_used_count", 2);
    kU("expert_feed_forward_length", 256), kU("expert_latent_length", 256), kF("attention.layer_norm_rms_epsilon", 1e-5f);
    kU("attention.q_lora_rank", 64), kU("attention.kv_lora_rank", 512), kU("attention.key_length_mla", 128);
    kU("attention.value_length_mla", 64), kU("rope.dimension_count", 64), kF("rope.freq_base", 10000);
    kF("rope.freq_base_swa", 10000), kU("attention.sliding_window", 512), kU("attention.head_count", 64);
    kA("attention.sliding_window_pattern", {0, 1, 1, 0}), kA("attention.indexer.types", {1, 0, 0, 1});
    kU("attention.indexer.head_count", 4), kU("attention.indexer.key_length", 128), kU("attention.indexer.top_k", 64);
    kU("attention.indexer.kpool", 16), kU("attention.indexer.kpool_select_tail", 1), kU("hyper_connection.count", 2);
    kF("hyper_connection.epsilon", 1e-6f), kF("hyper_connection.magnitude", 1);
    uint64_t off = 0;
    const std::vector<T> ts = tensors();
    for (const T& x : ts) {
        str(x.name), u32((uint32_t) x.ne.size());
        for (uint64_t n : x.ne) u64(n);
        u32(x.type), u64(off);
        off = (off + x.bytes + 31) / 32 * 32;
    }
    std::string h = "GGUF";
    const uint32_t ver = 3;
    const uint64_t nt = ts.size();
    h.append((const char*) &ver, 4).append((const char*) &nt, 8).append((const char*) &n_kv, 8);
    {
        std::ofstream f(p, std::ios::binary);
        f << h << b;
    }
    fs::resize_file(p, (h.size() + b.size() + 31) / 32 * 32 + off);
}

static bool same(const sm::ModelSpec& a, const sm::ModelSpec& b) {
    if (a.state.size() != b.state.size() || a.must.size() != b.must.size() || a.experts.size() != b.experts.size()) return false;
    for (size_t i = 0; i < a.state.size(); ++i)
        if (a.state[i].bytes_per_cell != b.state[i].bytes_per_cell || a.state[i].fixed_bytes != b.state[i].fixed_bytes ||
            a.state[i].blocks != b.state[i].blocks)
            return false;
    for (size_t i = 0; i < a.must.size(); ++i)
        if (a.must[i].bytes != b.must[i].bytes) return false;
    return a.info.vocab == b.info.vocab && a.info.trained_context == b.info.trained_context &&
           a.placement->devices[0].cache_slot_bytes == b.placement->devices[0].cache_slot_bytes &&
           a.placement->devices[0].work_bytes == b.placement->devices[0].work_bytes;
}

// engram.bin's sizes alone: all the declaration reads of it
static void write_engram(const fs::path& d, int ngram, int modules = 2, int heads = 2, int dim = 64) {
    const int32_t h[7] = {1000, modules, ngram, heads, dim, 0, 4096};
    std::ofstream(d / "engram.bin", std::ios::binary).write("HYE1", 4).write((const char*) h, sizeof h);
}

// an engine that reads the tail as bind_state does and says what the Engram's n-grams would see
struct FakeEngine {
    bool forward_ok = true, settle_ok = true;
    int binds = 0;
    std::vector<int32_t> seen;   // the 7 tokens before the position of the last forward
    int64_t pos = 0;
    const int32_t* tail = nullptr;
    // (unit 3's one call: what forward_rows was given)
    int row_calls = 0, rows_seen = 0, want_seen = 0;
    bool dev_seen = false;
    std::vector<int64_t> positions;
    // (unit 6's drafter: what the family's templates ask of the engine - the last bind_state's view's drafter's
    //  mark and text, the draft's and the catch-up's calls)
    int64_t mark_seen = -99;
    const int32_t* text_seen = nullptr;
    int64_t text_n_seen = 0;
    int draft_calls = 0, catch_calls = 0;
    int draft_tok = 0, draft_n = 0, draft_floor_seen = -1;
    int64_t draft_pos = 0, catch_upto = 0;
    int forward_want = 0;
    bool draft_ok = true, catch_ok = true;
    bool bind_state(const ::hy4::StateView& v, int64_t p, std::string&) {
        ++binds;
        tail = v.tail;
        pos = p;
        mark_seen = v.mtp_done;
        text_seen = v.text;
        text_n_seen = v.text_n;
        return true;
    }
    bool forward(const int*, int, int64_t, int want, float*, std::string& e, bool = false) {
        forward_want = want;
        seen.clear();
        for (int64_t p = std::max<int64_t>(0, pos - 7); p < pos; ++p) seen.push_back(tail[p % 8]);
        if (!forward_ok) e = "forward";
        return forward_ok;
    }
    bool draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& c, std::string& e,
               int base = -1, float sure = 0.0f) {
        ++draft_calls;
        draft_tok = tok;
        draft_pos = pos;
        draft_n = n;
        draft_floor_seen = (int) floor;
        if (!draft_ok) {
            e = "draft";
            return false;
        }
        d.clear();
        c.clear();
        for (int i = 0; i < n; ++i) {
            d.push_back(tok + 1000 + i);
            c.push_back(0.9f);
        }
        return true;
    }
    bool mtp_catch_up(int64_t upto, std::string& e) {
        ++catch_calls;
        catch_upto = upto;
        if (!catch_ok) {
            e = "catch";
            return false;
        }
        return true;
    }
    bool forward_rows(std::span<const ::hy4::RowCall> rows, const int*, int want, float*, bool dev, std::string& e) {
        ++row_calls;
        rows_seen = (int) rows.size();
        want_seen = want;
        dev_seen = dev;
        positions.clear();
        for (const ::hy4::RowCall& r : rows) positions.push_back(r.pos);
        if (!forward_ok) e = "forward";
        return forward_ok;
    }
    bool settle(std::string& e) {
        if (!settle_ok) e = "settle";
        return settle_ok;
    }
    // (unit 4's give-way: what the family's templates ask of the engine)
    int give_calls = 0, take_calls = 0, answered_calls = 0, idle_calls = 0;
    int give_dev = -1, take_dev = -1;
    int64_t answered_end = -99;
    uint64_t give_bytes = 0, take_bytes = 0;
    uint64_t give_vram(int dev, uint64_t b) { ++give_calls; give_dev = dev; give_bytes = b; return b; }
    uint64_t take_vram(int dev, uint64_t b) { ++take_calls; take_dev = dev; take_bytes = b; return b; }
    void answered(int64_t e) { ++answered_calls; answered_end = e; }
    void idle() { ++idle_calls; }
};

static bool refuses(const sm::ModelConfig& cfg, const char* word) {
    hf::Hy4Family m(cfg);
    const sm::Status s = m.bind({});
    if (s.ok || s.message.find(word) == std::string::npos) std::fprintf(stderr, "  bind said: %s\n", s.message.c_str());
    return !s.ok && s.message.find(word) != std::string::npos;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("hy4_spec_test_" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    write_folder(dir / "pack", "hy_v4_flash", 16);
    write_gguf(dir / "tiny.gguf", "hy_v4_flash");
    write_gguf(dir / "other.gguf", "llama");
    write_folder(dir / "odd", "hy_v4_flash", 1);

    sm::ModelConfig cfg;
    cfg.pack = (dir / "pack").string();
    cfg.max_context = 4096;
    cfg.devices = {0};
    const sm::ModelSpec s = hf::describe_config(cfg);

    // ---- the declaration, by numbers worked out by hand
    CHECK(s.info.family == "hy4" && s.info.name == "Hy4-Tiny" && s.info.vocab == 1000 && s.info.layers == 4);
    CHECK(s.info.trained_context == 65536 && s.answer_reserve == 32768 && s.rewind == 0);
    CHECK(!s.caps.images && s.caps.drafts.empty() && !s.vision);
    CHECK(s.state.size() == 4);
    if (s.state.size() != 4) return 1;
    CHECK(s.state[0].bytes_per_cell == 2 * (512 + 64) * 2 && s.state[0].blocks == 2 && s.state[0].dev == 0);
    CHECK(s.state[1].bytes_per_cell == 2 * 128 * 4 / 16 && s.state[1].blocks == 2);
    const uint64_t ring = 512 + 1024;
    CHECK(s.state[2].fixed_bytes == 2 * ring * 1152 + 2 * ring * 2 * 128 * 4 && s.state[2].bytes_per_cell == 0);
    CHECK(s.state[3].fixed_bytes == 32 && s.state[3].tiers == sm::Tier::host && s.state[3].dev == -1);
    CHECK(s.must.size() == 5 && s.must[0].bytes == 2 * 32768 + 256 + 524288 + 256 && s.must[1].bytes == 0);
    CHECK(s.must[4].bytes == 1024000 + 1024 + 512);
    CHECK(s.experts.size() == 3 && s.experts[0].n == 8 && s.experts[0].quant == "Q8_0");
    CHECK(s.experts[0].bytes_per_expert == 3 * 557056 / 8 + 768);
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == -1);
    CHECK(s.placement->devices[0].cache_slots == 24 && s.placement->devices[0].cache_slot_bytes == 3 * 557056 / 8 + 768);
    CHECK(s.placement->devices[0].work_bytes > (160ull << 20));
    CHECK(s.placement->expert_ram_bytes == 0);   // (Q8_0 experts: no 4-bit copies)
    {   // the copies of IQ2_XXS experts: nine quarters of them, at most a quarter of the RAM
        hf::Weights w;
        w.experts.push_back({{1, 3}, 8, 1000, "IQ2_XXS", 0});
        CHECK(hf::copies_bytes(w, 1ull << 40) == 18000 && hf::copies_bytes(w, 4000) == 1000);
        w.experts.push_back({{3, 4}, 8, 1000, "Q8_0", 0});
        CHECK(hf::copies_bytes(w, 1ull << 40) == 0);
    }

    // ---- the GGUF's header says the same; a small context has small rings
    sm::ModelConfig gc = cfg;
    gc.pack = (dir / "tiny.gguf").string();
    CHECK(same(s, hf::describe_config(gc)));
    sm::ModelConfig shorter = cfg;
    shorter.max_context = 1000;   // (rounded up to whole groups: 1008)
    CHECK(hf::describe_config(shorter).state[2].fixed_bytes == 2 * ((1008 * 1152 + 255) / 256 * 256) + 2 * 1008 * 1024);

    // ---- unit 6: the MTP block's drafts - the drafter's parts and the plan's room, with drafting on and off
    {
        write_folder(dir / "mtp", "hy_v4_flash", 16, 1);
        write_folder(dir / "mtpswa", "hy_v4_flash", 16, 1, 1);
        const uint64_t ring6 = 512 + 1024;   // (the tiny model's rings, as above)
        sm::ModelConfig mc = cfg;
        mc.pack = (dir / "mtp").string();
        mc.draft = 2;
        const sm::ModelSpec sd = hf::describe_config(mc);
        // (on: the drafter's parts after the conversation's - hring and the MTP block's rows as an indexed
        //  layer's; the caps name the kind; the plan books the block's room and its pinned embeddings)
        CHECK(sd.state.size() == 8);
        if (sd.state.size() == 8) {
            CHECK(sd.state[4].name == "hring" && sd.state[4].fixed_bytes == ring6 * 256 * 4 &&
                  sd.state[4].bytes_per_cell == 0 && sd.state[4].dev == 0 && sd.state[4].tiers == sm::Tier::vram);
            CHECK(sd.state[5].name == "mtp_latent" && sd.state[5].bytes_per_cell == 1152 &&
                  sd.state[5].fixed_bytes == 0 && sd.state[5].blocks == 1 && sd.state[5].dev == 0);
            CHECK(sd.state[6].name == "mtp_pool" && sd.state[6].bytes_per_cell == 32 &&
                  sd.state[6].fixed_bytes == 0 && sd.state[6].blocks == 1);
            CHECK(sd.state[7].name == "mtp_ring" &&
                  sd.state[7].fixed_bytes == ((ring6 * 2 * 128 * 4 + 255) / 256 * 256) &&
                  sd.state[7].bytes_per_cell == 0);
            CHECK(sd.caps.drafts.size() == 1 && sd.caps.drafts[0] == sm::DraftKind::mtp);
        }
        CHECK(sd.placement && sd.placement->devices.size() == 1);
        if (sd.placement && sd.placement->devices.size() == 1) {
            // (the block's room: no blk.4 tensors in this pack, so the block's own bytes are none and the pass's
            //  rows are a chunk of five F32 rows a token; the head is F32 here, so no drafts' head beside it)
            CHECK(sd.placement->devices[0].work_bytes ==
                  s.placement->devices[0].work_bytes + 1024ull * 256 * 5 * 4);
            CHECK(sd.placement->devices[0].host_bytes == s.placement->devices[0].host_bytes + 1024ull * 256 * 4);
        }
        bool noted = false;
        for (const std::string& n : sd.placement->notes) noted |= n.find("MTP drafts") != std::string::npos;
        CHECK(noted);
        // (off: --draft 0 - the parts, the caps and the room as unit 5 left them)
        sm::ModelConfig m0 = cfg;
        m0.pack = (dir / "mtp").string();
        const sm::ModelSpec s0 = hf::describe_config(m0);
        CHECK(s0.state.size() == 4 && s0.caps.drafts.empty());
        CHECK(s0.placement->devices[0].work_bytes == s.placement->devices[0].work_bytes &&
              s0.placement->devices[0].host_bytes == s.placement->devices[0].host_bytes);
        // (asked and not there: a pack without the block says why, by name, and serves text only)
        const sm::ModelSpec s1 = hf::describe_config(cfg);   // (cfg asks nothing; ask it on the plain pack)
        sm::ModelConfig m1 = cfg;
        m1.draft = 3;
        const sm::ModelSpec s2 = hf::describe_config(m1);
        CHECK(s2.state.size() == 4 && s2.caps.drafts.empty());
        bool why = false;
        for (const std::string& n : s2.placement->notes) why |= n.find("carries no MTP block") != std::string::npos;
        CHECK(why && s1.state.size() == 4);
        // (asked and the block is a sliding-window layer's: refused by name too - the parts lay its rows by position)
        sm::ModelConfig m2 = cfg;
        m2.pack = (dir / "mtpswa").string();
        m2.draft = 1;
        const sm::ModelSpec s3 = hf::describe_config(m2);
        CHECK(s3.state.size() == 4 && s3.caps.drafts.empty());
        bool w2 = false;
        for (const std::string& n : s3.placement->notes)
            w2 |= n.find("sliding-window layer") != std::string::npos;
        CHECK(w2);
        // (the gate itself: one block, an indexed one)
        std::string w3;
        hf::Geometry gg;
        std::string ge;
        CHECK(hf::read_geometry((dir / "mtp").string(), gg, ge) && hf::mtp_block(gg.pack.g, w3) && w3.empty());
        hf::Geometry gs;
        CHECK(hf::read_geometry((dir / "mtpswa").string(), gs, ge) && !hf::mtp_block(gs.pack.g, w3) &&
              w3.find("sliding-window") != std::string::npos);
        hf::Geometry gp0;
        CHECK(hf::read_geometry(cfg.pack, gp0, ge) && !hf::mtp_block(gp0.pack.g, w3) &&
              w3.find("no MTP block") != std::string::npos);
        // (the room's arithmetic: the engine's plan's figures - mtp_rows_bytes for the pass's rows)
        CHECK(hf::mtp_room(gg.pack, 1024) == 1024ull * 256 * 5 * 4);
        CHECK(hf::mtp_room(gp0.pack, 1024) == 0);
    }

    // ---- unit 7 (hy4-pictures-144): the picture fact - a pack that carries the tower declares it (the host's
    //  picture step reads caps.images and the VisionSpec), and the loan and the tokens-per-picture are the tower's
    //  own figures: hy4_vision.hpp's vision_room_max / vision_tokens_per_picture, the same the engine's room_for
    //  books (the carve is Vision::Impl::layout's, term for term)
    {
        // (the released geometry's figures, straight from the header: a picture one factor wide at the pixel bound
        //  carries 2 * max_pixels / factor^2 = 8192 rows at the most - the worst case the room is sized against, a
        //  square picture of it carrying only 64 * 65 = 4160 - and the room of the largest picture is the carve at
        //  N = max_pixels / patch^2 = 16384 patches and oh = N / merge^2 = 4096 block rows)
        ::hy4::VisionGeo rg;
        CHECK(::hy4::vision_tokens_per_picture(rg) == 8192);
        CHECK(::hy4::vision_room(rg, 16384, 4096) == 869188096ull);
        CHECK(::hy4::vision_room_max(rg) == 869188096ull);   // (room_max is the room at the largest picture)
        CHECK(64 * 65 < ::hy4::vision_tokens_per_picture(rg));

        // (the pack: write_folder's base plus the tower's keys and the patch-embedding tensor.  out_dim 256 matches
        //  the tiny model's n_embd so the geometry runs; the rest are the released defaults, so 8192 tokens here too)
        write_folder(dir / "vis", "hy_v4_flash", 16);
        add_vision(dir / "vis");
        sm::ModelConfig vc = cfg;
        vc.pack = (dir / "vis").string();
        const sm::ModelSpec sv = hf::describe_config(vc);
        CHECK(sv.caps.images && sv.vision.has_value());
        hf::Geometry vgeo;
        std::string ge;
        ::hy4::VisionGeo vg;
        CHECK(hf::read_geometry(vc.pack, vgeo, ge));
        CHECK(::hy4::vision_in_pack(vgeo.pack) && ::hy4::vision_geometry(vgeo.pack, vg, ge));
        if (sv.vision) {
            CHECK(sv.vision->served && sv.vision->on_card && sv.vision->in_pack);
            CHECK(sv.vision->tokens_per_picture == 8192);
            CHECK(sv.vision->peak_bytes == ::hy4::vision_room_max(vg));   // (the loan the plan books is the tower's room)
        }
        bool noted = false;
        for (const std::string& n : sv.placement->notes)
            noted |= n.find("vision tower serves pictures") != std::string::npos;
        CHECK(noted);

        // (the tower carried but its geometry one saguaro-hy4 does not run - the image tokens left out, so they
        //  default to -1: text only, and the placement says why, by name)
        write_folder(dir / "visbad", "hy_v4_flash", 16);
        add_vision(dir / "visbad", false);
        sm::ModelConfig bc = cfg;
        bc.pack = (dir / "visbad").string();
        const sm::ModelSpec sb = hf::describe_config(bc);
        CHECK(!sb.caps.images && !sb.vision);
        bool why = false;
        for (const std::string& n : sb.placement->notes)
            why |= n.find("vision tower is not served") != std::string::npos;
        CHECK(why);
    }

    // ---- unit 6's drafter's seat: the proposal over the conversation's bound state (its mark and tokens riding
    //  the view), the verify window that commits nothing, and the kept cells committed at keep() - the tail, the
    //  book and the mark (SeqView::mark, which the Store carries) all standing at the kept end
    {
        hf::Geometry geo;
        std::string ge;
        CHECK(hf::read_geometry((dir / "mtp").string(), geo, ge));
        const ::hy4::StateShape sh = hf::state_shape(geo.pack.g, cfg.max_context, true);
        const int64_t cells = 64;
        std::vector<uint8_t> lat((size_t) 2 * cells * sh.latent_cell()), pool((size_t) 2 * cells * sh.pool_cell()),
            rings(sh.rings_bytes()), hring(sh.hring_b), ml((size_t) cells * sh.mtp_kv_b),
            mp((size_t) cells * sh.mtp_pool_b), mr(sh.mtp_ring_b);
        std::vector<int32_t> tail(8, -1);
        std::vector<sm::PartView> parts((size_t) hf::parts_of(true));
        parts[hf::kLatent].vram = {lat.data(), lat.size(), cells, 0};
        parts[hf::kPool].vram = {pool.data(), pool.size(), cells, 0};
        parts[hf::kRings].vram = {rings.data(), rings.size(), 0, 0};
        parts[hf::kTail].host = {tail.data(), 32, 0};
        parts[(size_t) hf::kParts + hf::kHring].vram = {hring.data(), hring.size(), 0, 0};
        parts[(size_t) hf::kParts + hf::kMtpLatent].vram = {ml.data(), ml.size(), cells, 0};
        parts[(size_t) hf::kParts + hf::kMtpPool].vram = {mp.data(), mp.size(), cells, 0};
        parts[(size_t) hf::kParts + hf::kMtpRing].vram = {mr.data(), mr.size(), 0, 0};
        int32_t mark = 0;
        sm::SeqView row;
        row.conv = 7;
        row.kv.parts = parts;
        row.mark = &mark;
        FakeEngine en;
        hf::DraftBook book;
        hf::Hy4Drafter<FakeEngine> dr(&en, sh, 0, 3, book);
        CHECK(dr.kind() == sm::DraftKind::mtp && dr.max_drafts() == 3 && dr.max_drafts_beside() == 3);
        // (the proposal: the request's tokens and the mark ride the view; the engine's draft over them; the drafts
        //  and their probabilities out; the mark follows the anchor and the book takes the request's tokens)
        const std::vector<int32_t> t = {100, 101, 102, 103, 104};
        sm::spec::DraftReq q;
        q.row = row;
        q.row.pos = 5;
        q.anchor = 105;
        q.max_drafts = 2;
        q.text = t;
        q.request = 1;
        std::vector<int32_t> dtok(3, 0);
        std::vector<float> dq(3, 1.0f);
        std::vector<int> dn(1, 9);
        sm::spec::DraftOut out{dtok, dq, dn, 3, nullptr};
        std::vector<sm::spec::DraftReq> rq{q};
        CHECK(dr.propose(rq, out).ok && out.n[0] == 2);
        CHECK(dtok[0] == 1105 && dtok[1] == 1106 && dq[0] == 0.9f && dq[1] == 0.9f);
        CHECK(en.draft_calls == 1 && en.draft_tok == 105 && en.draft_pos == 5 && en.draft_n == 2 &&
              en.draft_floor_seen == 0);
        CHECK(en.mark_seen == 0 && en.text_n_seen == 5 && en.text_seen == t.data());
        CHECK(mark == 6 && book.find(7) && book.find(7)->size() == 5);   // (the mark followed the anchor: pos + 1)
        // (the next proposal of the same answer: the mark stands at the anchor's position, the catch-up finds the
        //  block's rows valid to there)
        const std::vector<int32_t> t2 = {100, 101, 102, 103, 104, 105, 1105};
        q.row.pos = 7;
        q.anchor = 1106;
        q.text = t2;
        rq[0] = q;   // (the request the drafter is asked with - the copy made at the first proposal is stale)
        CHECK(dr.propose(rq, out).ok && out.n[0] == 2);
        CHECK(en.draft_pos == 7 && en.mark_seen == 6 && mark == 8);
        // (the verify window: every cell's logits out, nothing of it committed here - the tail and the mark stay)
        const std::vector<int32_t> win = {1106, 2106, 2107};
        row.pos = 7;
        std::vector<float> lg((size_t) 3 * 1000, 0.0f);
        const std::vector<int32_t> tail_before = tail;
        const int64_t mark_before = mark;
        CHECK(hf::run_window(en, sh, row, win, lg.data(), false, t2.data(), (int64_t) t2.size(), mark).ok);
        CHECK(en.forward_want == 3 && en.pos == 7);
        CHECK(tail == tail_before && mark == mark_before);   // (the host has not chosen yet)
        // (the host kept two of the three: the tail and the book take the kept cells' tokens, the block's rows
        //  follow to the kept end and the mark - which the Store carries - stands at it)
        hf::WindowLog log;
        log.rows = {row};
        log.tokens = win;
        log.width = 3;
        const std::vector<int> kept{2};
        std::string ke;
        CHECK(hf::keep_window(en, sh, log, kept, book, ke).ok);
        CHECK(en.catch_calls == 1 && en.catch_upto == 9);   // (the block's rows to the kept end: 7 + 2)
        CHECK(mark == 9);
        CHECK(tail[7 % 8] == 1106 && tail[8 % 8] == 2106 && tail[9 % 8] == -1);
        CHECK(book.find(7) && book.find(7)->size() == 9);
        CHECK(en.mark_seen == 8 && en.text_n_seen == 9);   // (the commit bound at the kept end, the book's tokens)
        // (a keep() that does not match the step it commits is refused)
        const std::vector<int> wide{4};
        CHECK(!hf::keep_window(en, sh, log, wide, book, ke).ok);
        // (review F2) a width-1 step right after the partial refusal: the rejected cell's host-side state is gone -
        // its token (2107, the window's third cell) in neither the tail nor the book, and nowhere in the tail the
        // next forward reads - and the next step binds at the kept end with the mark there (keep_window's catch-up
        // above re-derived the block's rows to it, so no catch-up is owed again).  The trunk rows the rejected cell
        // wrote are written again by this call (the engine's contract, hy4_run.hpp's run_window); that they leave
        // nothing readable needs a card - REPORT's card command.
        row.pos = 9;
        std::vector<float> lg1(1000, 0.0f);
        const std::vector<int32_t> one = {3106};
        const std::vector<int32_t> book_t = *book.find(7);
        CHECK(hf::run_window(en, sh, row, one, lg1.data(), false, book_t.data(), (int64_t) book_t.size(),
                             book.mark_of(row)).ok);
        CHECK(en.forward_want == 1 && en.pos == 9 && en.catch_calls == 1);   // (a width-1 step, at the kept end)
        CHECK(en.mark_seen == 9 && en.text_n_seen == 9 && en.text_seen == book_t.data());   // (the kept-end mark)
        CHECK(tail[9 % 8] == -1 && book.find(7) && book.find(7)->size() == 9);   // (the refused cell's token: nowhere)
        bool refused_seen = false;
        for (int32_t x : en.seen) refused_seen = refused_seen || x == 2107;
        CHECK(!refused_seen);   // (the tail the forward reads holds no refused-cell token)
        // (a drafter that cannot run turns off once: the counts zeroed, the answer goes on, the engine not asked again)
        FakeEngine en2;
        en2.draft_ok = false;
        hf::DraftBook book2;
        hf::Hy4Drafter<FakeEngine> dr2(&en2, sh, 0, 3, book2);
        int32_t mark2 = 5;
        sm::SeqView row2 = row;
        row2.conv = 8;
        row2.mark = &mark2;
        row2.pos = 5;
        sm::spec::DraftReq q2;
        q2.row = row2;
        q2.anchor = 105;
        q2.max_drafts = 2;
        q2.text = t;
        std::vector<sm::spec::DraftReq> rq2{q2};
        std::vector<int> dn2(1, 9);
        sm::spec::DraftOut out2{dtok, dq, dn2, 3, nullptr};
        CHECK(dr2.propose(rq2, out2).ok && out2.n[0] == 0 && mark2 == 5);
        CHECK(dr2.propose(rq2, out2).ok && out2.n[0] == 0 && en2.draft_calls == 1);   // (off: not asked again)
        CHECK(book2.find(8) == nullptr);
        // (the card's wait failing at the commit ends the call there - the host drops that row)
        FakeEngine en3;
        en3.catch_ok = false;
        hf::DraftBook book3;
        row.pos = 7;
        hf::WindowLog log3;
        log3.rows = {row};
        log3.tokens = win;
        log3.width = 3;
        CHECK(!hf::keep_window(en3, sh, log3, kept, book3, ke).ok);
        CHECK(en3.catch_calls == 1);
    }

    // ---- unit 6's step 4: drafting beside several chats, after park and restore, after a give-way.  The drafter's
    //  mark is each row's SeqView::mark (the Store carries it) and the book's tokens are keyed by conversation, so
    //  one chat's turns never move another's; a restored conversation's mark stands at its fed's end, so the block's
    //  gap is empty and the proposal needs no catch-up; and a give-way moves the engine's experts, not the chats'
    //  state.  Each of these fails without step 2's change (the mark and the text riding the view, the book keyed by
    //  conversation): a drafter that kept one mark or one token vector for all chats would mix them up here.
    {
        hf::Geometry geo;
        std::string ge;
        CHECK(hf::read_geometry((dir / "mtp").string(), geo, ge));
        const ::hy4::StateShape sh = hf::state_shape(geo.pack.g, cfg.max_context, true);
        const int64_t cells = 64;
        // (one conversation's state: its own parts, tail and mark - filled in place so the row's mark pointer stays)
        struct Conv {
            std::vector<uint8_t> lat, pool, rings, hring, ml, mp, mr;
            std::vector<int32_t> tail;
            std::vector<sm::PartView> parts;
            int32_t mark = 0;
            sm::SeqView row;
        };
        auto fill = [&](Conv& c, uint64_t conv) {
            c.lat.assign((size_t) 2 * cells * sh.latent_cell(), 0);
            c.pool.assign((size_t) 2 * cells * sh.pool_cell(), 0);
            c.rings.assign(sh.rings_bytes(), 0);
            c.hring.assign(sh.hring_b, 0);
            c.ml.assign((size_t) cells * sh.mtp_kv_b, 0);
            c.mp.assign((size_t) cells * sh.mtp_pool_b, 0);
            c.mr.assign(sh.mtp_ring_b, 0);
            c.tail.assign(8, -1);
            c.parts.assign((size_t) hf::parts_of(true), sm::PartView{});
            c.parts[hf::kLatent].vram = {c.lat.data(), c.lat.size(), cells, 0};
            c.parts[hf::kPool].vram = {c.pool.data(), c.pool.size(), cells, 0};
            c.parts[hf::kRings].vram = {c.rings.data(), c.rings.size(), 0, 0};
            c.parts[hf::kTail].host = {c.tail.data(), 32, 0};
            c.parts[(size_t) hf::kParts + hf::kHring].vram = {c.hring.data(), c.hring.size(), 0, 0};
            c.parts[(size_t) hf::kParts + hf::kMtpLatent].vram = {c.ml.data(), c.ml.size(), cells, 0};
            c.parts[(size_t) hf::kParts + hf::kMtpPool].vram = {c.mp.data(), c.mp.size(), cells, 0};
            c.parts[(size_t) hf::kParts + hf::kMtpRing].vram = {c.mr.data(), c.mr.size(), 0, 0};
            c.mark = 0;
            c.row.conv = conv;
            c.row.kv.parts = c.parts;
            c.row.mark = &c.mark;
        };
        Conv A, B;
        fill(A, 7);
        fill(B, 9);
        FakeEngine en;
        hf::DraftBook book;
        hf::Hy4Drafter<FakeEngine> dr(&en, sh, 0, 3, book);
        std::vector<int32_t> dtok(3, 0);
        std::vector<float> dq(3, 1.0f);
        std::vector<int> dn(1, 9);
        sm::spec::DraftOut out{dtok, dq, dn, 3, nullptr};
        // (beside several chats: A proposes at 5 over its tokens, then B proposes at 6 over its own - A's mark and
        //  book stand, the book keyed by conversation)
        const std::vector<int32_t> tA = {100, 101, 102, 103, 104};
        const std::vector<int32_t> tB = {200, 201, 202, 203, 204, 205};
        sm::spec::DraftReq qA;
        qA.row = A.row;
        qA.row.pos = 5;
        qA.anchor = 105;
        qA.max_drafts = 2;
        qA.text = tA;
        std::vector<sm::spec::DraftReq> rqA{qA};
        CHECK(dr.propose(rqA, out).ok && out.n[0] == 2);
        CHECK(A.mark == 6 && book.find(7) && book.find(7)->size() == 5);
        sm::spec::DraftReq qB;
        qB.row = B.row;
        qB.row.pos = 6;
        qB.anchor = 206;
        qB.max_drafts = 2;
        qB.text = tB;
        std::vector<sm::spec::DraftReq> rqB{qB};
        CHECK(dr.propose(rqB, out).ok && out.n[0] == 2);
        CHECK(B.mark == 7 && book.find(9) && book.find(9)->size() == 6);
        CHECK(A.mark == 6 && book.find(7) && book.find(7)->size() == 5);   // (A's turns stand through B's)
        CHECK(en.mark_seen == 0 && en.text_seen == tB.data());             // (B's own - new, its tokens - rode the bind)
        // (A's window, kept two of three: A's tail, book and mark follow to the kept end; B stands)
        A.row.pos = 7;
        const std::vector<int32_t> winA = {105, 1105, 1106};
        std::vector<float> lgA((size_t) 3 * 1000, 0.0f);
        CHECK(hf::run_window(en, sh, A.row, winA, lgA.data(), false, tA.data(), (int64_t) tA.size(), A.mark).ok);
        hf::WindowLog logA;
        logA.rows = {A.row};
        logA.tokens = winA;
        logA.width = 3;
        const std::vector<int> keptA{2};
        std::string ke;
        CHECK(hf::keep_window(en, sh, logA, keptA, book, ke).ok);
        CHECK(A.mark == 9 && book.find(7) && book.find(7)->size() == 7);   // (5 + the 2 kept cells)
        CHECK(B.mark == 7 && book.find(9) && book.find(9)->size() == 6);   // (B untouched by A's keep)
        CHECK(A.tail[7 % 8] == 105 && A.tail[8 % 8] == 1105);
        // (A proposes again: its own mark (9) and tokens ride, not B's)
        const std::vector<int32_t> tA2 = {100, 101, 102, 103, 104, 105, 1105, 1106, 2106};
        qA.row = A.row;
        qA.row.pos = 9;
        qA.anchor = 2107;
        qA.text = tA2;
        rqA[0] = qA;
        CHECK(dr.propose(rqA, out).ok && out.n[0] == 2);
        CHECK(en.mark_seen == 9 && en.text_seen == tA2.data());   // (A's own, after B's turns)
        CHECK(A.mark == 10 && B.mark == 7);
        // (park and restore: a host restart with a fresh engine - the Store carried the mark to the fed's end, so the
        //  block's gap is empty and the proposal needs no catch-up tokens)
        FakeEngine en_r;
        hf::DraftBook book_r;
        hf::Hy4Drafter<FakeEngine> dr_r(&en_r, sh, 0, 3, book_r);
        book_r.tokens_of(7) = tA2;
        A.row.pos = 9;
        A.mark = 9;   // (the Store's mark: at the fed's end)
        qA.row = A.row;
        qA.anchor = 2107;
        qA.text = tA2;
        std::vector<sm::spec::DraftReq> rqR{qA};
        CHECK(dr_r.propose(rqR, out).ok && out.n[0] == 2);
        CHECK(en_r.mark_seen == 9 && en_r.text_n_seen == 9 && en_r.draft_pos == 9);   // (the restored mark, the fed)
        // (the restart that zeroes the mark: the gap is the whole context - the engine re-derives it from the trunk's
        //  states and the fed's tokens; the drafter still proposes, carrying all of them)
        FakeEngine en_z;
        hf::DraftBook book_z;
        hf::Hy4Drafter<FakeEngine> dr_z(&en_z, sh, 0, 3, book_z);
        A.mark = 0;
        qA.text = tA2;
        std::vector<sm::spec::DraftReq> rqZ{qA};
        CHECK(dr_z.propose(rqZ, out).ok && out.n[0] == 2);
        CHECK(en_z.mark_seen == 0 && en_z.text_n_seen == 9);   // (the zeroed mark, the full fed)
        // (a give-way: the experts give way to the chats' growth and take back at the quiet point - the chat's mark
        //  and the book stand, and the next proposal is the conversation's own)
        FakeEngine en_g;
        hf::DraftBook book_g;
        hf::Hy4Drafter<FakeEngine> dr_g(&en_g, sh, 0, 3, book_g);
        A.mark = 0;
        qA.row = A.row;
        qA.row.pos = 5;
        qA.anchor = 105;
        qA.text = tA;
        std::vector<sm::spec::DraftReq> rqG{qA};
        CHECK(dr_g.propose(rqG, out).ok && out.n[0] == 2);
        const int32_t mark_g = A.mark;   // (6: the drafter's mark before the give-way)
        CHECK(hf::give_way_to(en_g, 0, 0, 1u << 20, true) == (1u << 20) && en_g.give_calls == 1);
        CHECK(hf::take_back_to(en_g, 0, 0, 1u << 19, true) == (1u << 19) && en_g.take_calls == 1);
        CHECK(A.mark == mark_g && book_g.find(7) && book_g.find(7)->size() == 5);   // (the give-way moved the experts)
        qA.row = A.row;
        qA.anchor = 1106;
        qA.text = tA2;
        rqG[0] = qA;
        CHECK(dr_g.propose(rqG, out).ok && out.n[0] == 2);
        CHECK(en_g.mark_seen == mark_g);   // (the conversation's own mark survived the give-way)
    }

    // ---- the plan's figures
    {   // the card's buffers: the engine's sum (a number of its old in-class one), the first request's, 128 staging slots
        hf::Geometry geo;
        std::string err;
        CHECK(hf::read_geometry(cfg.pack, geo, err));
        ::hy4::ScratchIn in;
        in.max_ctx = 4096;
        const size_t base = ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in);
        CHECK(base == 762549504u);
        const uint64_t slot = 3 * 557056 / 8 + 768, first = (72ull << 20) + (1024 * 24 * 17 + 17 * 1024 + 256) * 4 + 65536;
        CHECK(s.placement->devices[0].work_bytes == base + first + 128 * slot);
        // HY4_ATTN_SUB: fewer attention rows, and the decoded matrices' cache (80 Mi F16 values) beside them
        in.A = 256;
        const size_t sub = ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in);
        CHECK(sub == 601914880u);
        ::setenv("SAGUARO_HY4_ATTN_SUB", "256", 1);
        CHECK(hf::describe_config(cfg).placement->devices[0].work_bytes == sub + first + 128 * slot);
        ::unsetenv("SAGUARO_HY4_ATTN_SUB");
        in.A = 1024, in.dense_max = 16384;
        ::setenv("SAGUARO_HY4_DENSE_MAX", "16384", 1);
        CHECK(hf::describe_config(cfg).placement->devices[0].work_bytes ==
              ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in) + first + 128 * slot);
        ::unsetenv("SAGUARO_HY4_DENSE_MAX");
        // the pinned host memory: h_x, h_eg (one byte), h_valid + h_pos, h_ids + h_w, h_lat + h_cpu, the bounce, the maps
        CHECK(s.placement->devices[0].host_bytes == 1024 * (4 * 2 * 256 + 1 + 16 + 128 + 2 * 4 * 256) + 128 * slot + 64);
    }

    // ---- what is not there yet, by name
    sm::ModelConfig two = cfg;
    two.devices = {0, 1};
    const sm::ModelSpec s2 = hf::describe_config(two);
    CHECK(s2.placement && s2.placement->devices.empty() && s2.placement->notes.front().find("several cards") != std::string::npos);
    sm::ModelConfig tp = cfg;
    tp.layout = "tp-stages";
    CHECK(hf::describe_config(tp).placement->devices.empty());
    for (const char* bad : {"other.gguf", "odd", "missing"}) {
        sm::ModelConfig b = cfg;
        b.pack = (dir / bad).string();
        const sm::ModelSpec bs = hf::describe_config(b);
        CHECK(bs.state.empty());
        // the load's own words ride the placement's note (layout "none", no card), so the host reports the
        // error and not "reports no placement" (issue #65, #67)
        CHECK(bs.placement && bs.placement->layout == "none" && bs.placement->devices.empty() &&
              !bs.placement->notes.empty() && bs.placement->notes.front().find("hy4:") != std::string::npos);
        CHECK(refuses(b, "hy4: "));
    }
    ::unsetenv("SAGUARO_HY4_HOST");
    CHECK(refuses(cfg, "SAGUARO_HY4_HOST"));
    ::setenv("SAGUARO_HY4_HOST", "1", 1);
    CHECK(refuses(gc, "packed folder"));
    CHECK(refuses(two, "one card"));
    sm::ModelConfig dr = cfg;
    dr.draft = 2;
    // (unit 6: --draft on a pack without the block is no longer refused - the placement's note says why and the
    //  start serves text only; this build has no GPU engine at all, which is what bind says now)
    CHECK(refuses(dr, "no GPU engine"));
    // (switches of the environment: before the load, and only where they change something)
    ::setenv("SAGUARO_HY4_RING_SLACK", "2048", 1);
    CHECK(refuses(cfg, "SAGUARO_HY4_RING_SLACK=2048"));
    ::setenv("SAGUARO_HY4_RING_SLACK", "512", 1);   // (under a chunk: the same rings)
    CHECK(refuses(cfg, "no GPU engine"));
    ::unsetenv("SAGUARO_HY4_RING_SLACK");
    ::setenv("SAGUARO_HY4_PSTREAM", "1", 1);
    CHECK(refuses(cfg, "SAGUARO_HY4_PSTREAM"));
    ::unsetenv("SAGUARO_HY4_PSTREAM");
    // (the Engram's sizes: declared up to 8 tokens an n-gram, refused past it - the engine's load is not needed to say so)
    write_folder(dir / "eg", "hy_v4_flash", 16);
    sm::ModelConfig eg = cfg;
    eg.pack = (dir / "eg").string();
    for (int n : {8, 12, 1}) {
        write_engram(dir / "eg", n);
        CHECK(hf::describe_config(eg).state.empty() == (n != 8));
        CHECK(refuses(eg, n == 8 ? "no GPU engine" : "n-grams of"));
    }
    write_engram(dir / "eg", 3, 2, 2, 40);   // (rows of no whole 32)
    CHECK(refuses(eg, "Engram geometry"));
    write_engram(dir / "eg", 3);             // (h_eg: 2 layers x 4 columns x 64 bytes a token, not 1)
    CHECK(hf::describe_config(eg).placement->devices[0].host_bytes == s.placement->devices[0].host_bytes + 1024 * 511);
    sm::ModelConfig vi = cfg;
    vi.mmproj = "x.gguf";
    // (unit 7: --mmproj is refused by name - the vision tower is the pack's own, and --mmproj names a file beside
    //  the pack this path does not read)
    CHECK(refuses(vi, "--mmproj"));
    CHECK(refuses(cfg, "no GPU engine"));   // (this program is built without the engine)
    {
        hf::Hy4Family m(cfg);
        const int32_t tok = 1;
        sm::ReadCtx rc;
        CHECK(!m.prefill(sm::SeqView{}, {&tok, 1}, rc).ok);
        CHECK(m.read_chunk() == 1024);
    }

    // ---- the engine's guard: the adapter's options pass, each other one does not
    {
        ::hy4::Options ok;
        ok.gpus = {0}, ok.tp = 0, ok.kv = 0, ok.kv_streaming = 0, ok.kv_spill = 0, ok.vision = false;
        CHECK(::hy4::external_refusal(ok) == nullptr);
        auto no = [&](auto set) {
            ::hy4::Options o = ok;
            set(o);
            return ::hy4::external_refusal(o) != nullptr;
        };
        using O = ::hy4::Options;
        CHECK(no([](O& o) { o.gpus = {0, 1}; }) && no([](O& o) { o.gpus.clear(); }) && no([](O& o) { o.tp = -1; }));
        CHECK(no([](O& o) { o.tp = 2; }) && no([](O& o) { o.layer_split = {4}; }) && no([](O& o) { o.kv = -1; }));
        CHECK(no([](O& o) { o.kv_streaming = -1; }) && no([](O& o) { o.kv_resident = 4096; }) && no([](O& o) { o.kv_spill = -1; }));
        // (unit 6: the MTP block's rows are a conversation's state - o.mtp rides with them; DFly2 keeps its own
        //  rows and is still refused.  unit 7: o.vision passes too - the pack's tower runs under external_state,
        //  describe() declares it and bind() loads it; a picture the room will not hold ends that request alone)
        CHECK(!no([](O& o) { o.mtp = true; }) && no([](O& o) { o.dfly2 = true; }) && !no([](O& o) { o.vision = true; }));
        CHECK(no([](O& o) { o.snap_every = 4096; }));
    }

    // ---- one call: memory shorter than it says is refused before the engine, and a failed call changes no history
    {
        const ::hy4::StateShape sh = [&] {
            hf::Geometry geo;
            std::string err;
            CHECK(hf::read_geometry(cfg.pack, geo, err));
            return hf::state_shape(geo.pack.g, cfg.max_context);
        }();
        const int64_t cells = 64;
        std::vector<uint8_t> lat(2 * 64 * sh.latent_cell()), pool(2 * 64 * sh.pool_cell()), rings(sh.rings_bytes());
        std::vector<int32_t> tail(8, -1), ids(20);
        for (int i = 0; i < 20; ++i) ids[(size_t) i] = 100 + i;
        std::vector<sm::PartView> parts((size_t) hf::kParts);
        parts[hf::kLatent].vram = {lat.data(), lat.size(), cells};
        parts[hf::kPool].vram = {pool.data(), pool.size(), cells};
        parts[hf::kRings].vram = {rings.data(), rings.size(), 0};
        parts[hf::kTail].host = {tail.data(), 32, 0};
        sm::SeqView row;
        row.kv.parts = parts;
        FakeEngine en;
        auto run = [&](int64_t pos, size_t n) {
            row.pos = pos;
            return hf::run_row(en, sh, row, std::span<const int32_t>(ids).subspan((size_t) pos, n), nullptr);
        };
        for (int part : {hf::kLatent, hf::kPool, hf::kRings}) {
            --parts[(size_t) part].vram.bytes;
            CHECK(!run(0, 1).ok && en.binds == 0);
            ++parts[(size_t) part].vram.bytes;
        }
        CHECK(run(0, 10).ok && en.binds == 1);
        const std::vector<int32_t> before = tail, hist = {103, 104, 105, 106, 107, 108, 109};
        for (int bad = 0; bad < 2; ++bad) {   // (the forward fails; the forward passes and the card's wait fails)
            en.forward_ok = bad != 0, en.settle_ok = bad != 1;
            const sm::Status st = run(10, 6);
            CHECK(!st.ok && st.message.find(bad ? "settle" : "forward") != std::string::npos && tail == before);
        }
        en.forward_ok = en.settle_ok = true;
        CHECK(run(10, 6).ok && en.seen == hist);   // (the same call again: the true tokens before it)
        CHECK(run(16, 1).ok && en.seen == std::vector<int32_t>({109, 110, 111, 112, 113, 114, 115}));
        // (a step whose second row failed: the first one's token stands in a slot no n-gram at its position reads)
        CHECK(run(16, 1).ok && en.seen == std::vector<int32_t>({109, 110, 111, 112, 113, 114, 115}));
    }

    // ---- unit 2's and unit 3's switches: off by default, and each only says what it changes (SAGUARO_HY4_DEV_LOGITS
    //  the placement's logits_dev, SAGUARO_HY4_ROWS the rows' one window)
    {
        CHECK(s.placement->logits_dev == -1 && !hf::dev_logits_on() && !hf::rows_on());
        ::setenv("SAGUARO_HY4_DEV_LOGITS", "1", 1);
        const sm::ModelSpec sd = hf::describe_config(cfg);
        bool noted = false;
        for (const std::string& n : sd.placement->notes) noted |= n.find("SAGUARO_HY4_DEV_LOGITS") != std::string::npos;
        CHECK(sd.placement->logits_dev == 0 && noted);
        ::setenv("SAGUARO_HY4_DEV_LOGITS", "0", 1);
        CHECK(!hf::dev_logits_on() && hf::describe_config(cfg).placement->logits_dev == -1);
        ::unsetenv("SAGUARO_HY4_DEV_LOGITS");
        ::setenv("SAGUARO_HY4_ROWS", "1", 1);
        CHECK(hf::rows_on() && !hf::dev_logits_on());
        ::setenv("SAGUARO_HY4_ROWS", "0", 1);
        CHECK(!hf::rows_on());
        ::unsetenv("SAGUARO_HY4_ROWS");
    }

    // ---- unit 2's stop flag: a set flag ends a read's call before it runs - Status::stopped, done 0, and the engine
    //  untouched (no bind, no forward); the next call with the flag down runs as usual
    {
        const ::hy4::StateShape sh = [&] {
            hf::Geometry geo;
            std::string err;
            CHECK(hf::read_geometry(cfg.pack, geo, err));
            return hf::state_shape(geo.pack.g, cfg.max_context);
        }();
        const int64_t cells = 64;
        std::vector<uint8_t> lat(2 * 64 * sh.latent_cell()), pool(2 * 64 * sh.pool_cell()), rings(sh.rings_bytes());
        std::vector<int32_t> tail(8, -1), ids(4, 55);
        std::vector<sm::PartView> parts((size_t) hf::kParts);
        parts[hf::kLatent].vram = {lat.data(), lat.size(), cells};
        parts[hf::kPool].vram = {pool.data(), pool.size(), cells};
        parts[hf::kRings].vram = {rings.data(), rings.size(), 0};
        parts[hf::kTail].host = {tail.data(), 32, 0};
        sm::SeqView row;
        row.kv.parts = parts;
        row.pos = 0;
        FakeEngine en;
        std::atomic<bool> stop{false};
        const auto one = [&] { return hf::run_row(en, sh, row, std::span<const int32_t>(ids).subspan(0, 1), nullptr, false, &stop); };
        CHECK(one().ok && en.binds == 1);
        stop = true;
        const sm::Status st = one();
        CHECK(st.ok && st.stopped && st.done == 0 && en.binds == 1);   // (the engine untouched: still one bind)
        stop = false;
        CHECK(one().ok && en.binds == 2);
    }

    // ---- unit 3: the step's rows in ONE engine call: one forward_rows for all of them at their own positions, each
    //  row's tail written only once the card has finished, and a failure leaves every row where it was
    {
        const ::hy4::StateShape sh = [&] {
            hf::Geometry geo;
            std::string err;
            CHECK(hf::read_geometry(cfg.pack, geo, err));
            return hf::state_shape(geo.pack.g, cfg.max_context);
        }();
        const int64_t cells = 64;
        std::vector<uint8_t> lat(2 * 64 * sh.latent_cell()), pool(2 * 64 * sh.pool_cell()), rings(sh.rings_bytes());
        std::vector<int32_t> tails[3] = {std::vector<int32_t>(8, -1), std::vector<int32_t>(8, -1), std::vector<int32_t>(8, -1)};
        std::vector<sm::PartView> parts((size_t) hf::kParts);
        parts[hf::kLatent].vram = {lat.data(), lat.size(), cells};
        parts[hf::kPool].vram = {pool.data(), pool.size(), cells};
        parts[hf::kRings].vram = {rings.data(), rings.size(), 0};
        std::vector<sm::PartView> row_parts[3];
        std::vector<sm::SeqView> rows(3);
        for (int r = 0; r < 3; ++r) {
            row_parts[r] = parts;
            row_parts[r][hf::kTail].host = {tails[r].data(), 32, 0};
            rows[r].kv.parts = row_parts[r];
            rows[r].pos = (int64_t) r * 3;   // (0, 3, 6: a row's own history length)
        }
        const int32_t toks[3] = {7, 8, 9};
        std::vector<float> lg(3 * 1000);
        FakeEngine en;
        // (a row whose memory is shorter than it says is refused before the engine)
        --row_parts[1][hf::kLatent].vram.bytes;
        CHECK(!hf::run_rows(en, sh, rows, toks, lg.data()).ok && en.row_calls == 0);
        ++row_parts[1][hf::kLatent].vram.bytes;
        // (the failure rule: nothing of it ran, every tail stands)
        en.forward_ok = false;
        CHECK(!hf::run_rows(en, sh, rows, toks, lg.data()).ok);
        en.forward_ok = true;
        CHECK(hf::run_rows(en, sh, rows, toks, lg.data()).ok);
        CHECK(en.row_calls == 2 && en.rows_seen == 3 && en.want_seen == 3);   // (the failed call reached the engine too)
        CHECK(en.positions == std::vector<int64_t>({0, 3, 6}));
        CHECK(tails[0][0] == 7 && tails[1][3] == 8 && tails[2][6] == 9);
        CHECK(hf::run_rows(en, sh, rows, toks, lg.data(), true).ok && en.dev_seen);
    }

    // ---- hy4-joined-144: the family's joined pass (SAGUARO_HY4_HOST_JOIN): the switch reads =1 only, and the
    //  pass runs the step's rows - 1, 2 and 4 chats' - in ONE engine call at their own positions.  A chat that
    //  leaves mid-answer and a chat that reads beside the joined steps keep their own history: nothing of a joined
    //  step reaches a conversation that is not in it, and a read's chunks (run_row, one conversation at a time)
    //  leave the reader's tail and position for the next joined step to build on
    {
        CHECK(!hf::join_on());
        ::setenv("SAGUARO_HY4_HOST_JOIN", "1", 1);
        CHECK(hf::join_on());
        ::setenv("SAGUARO_HY4_HOST_JOIN", "0", 1);
        CHECK(!hf::join_on());
        ::unsetenv("SAGUARO_HY4_HOST_JOIN");
        CHECK(!hf::join_on());

        const ::hy4::StateShape sh = [&] {
            hf::Geometry geo;
            std::string err;
            CHECK(hf::read_geometry(cfg.pack, geo, err));
            return hf::state_shape(geo.pack.g, cfg.max_context);
        }();
        const int64_t cells = 64;
        std::vector<uint8_t> lat(2 * 64 * sh.latent_cell()), pool(2 * 64 * sh.pool_cell()), rings(sh.rings_bytes());
        std::vector<int32_t> tails[5] = {std::vector<int32_t>(8, -1), std::vector<int32_t>(8, -1),
                                         std::vector<int32_t>(8, -1), std::vector<int32_t>(8, -1),
                                         std::vector<int32_t>(8, -1)};
        std::vector<sm::PartView> base_parts((size_t) hf::kParts);
        base_parts[hf::kLatent].vram = {lat.data(), lat.size(), cells};
        base_parts[hf::kPool].vram = {pool.data(), pool.size(), cells};
        base_parts[hf::kRings].vram = {rings.data(), rings.size(), 0};
        std::vector<std::vector<sm::PartView>> row_parts(5);   // (kept alive: the rows' views are spans over them)
        std::vector<sm::SeqView> rows(5);
        for (int r = 0; r < 5; ++r) {
            row_parts[r] = base_parts;
            row_parts[r][hf::kTail].host = {tails[r].data(), 32, 0};
            rows[r].kv.parts = row_parts[r];
            rows[r].pos = (int64_t) r * 5;   // (0, 5, 10, 15, 20: each chat's own history length)
        }
        FakeEngine en;
        std::vector<float> lg(5 * 1000);
        // (4 rows: the step's chats in ONE call, each at its own position, its tail written once)
        {
            std::vector<sm::SeqView> step(rows.begin(), rows.begin() + 4);
            const int32_t toks[4] = {21, 22, 23, 24};
            CHECK(hf::run_rows(en, sh, step, toks, lg.data()).ok);
            CHECK(en.row_calls == 1 && en.rows_seen == 4 && en.want_seen == 4);
            CHECK(en.positions == std::vector<int64_t>({0, 5, 10, 15}));
            CHECK(tails[0][0] == 21 && tails[1][5] == 22 && tails[2][2] == 23 && tails[3][7] == 24);
        }
        // (1 row: a chat alone takes the joined pass too - the window the single-conversation path runs)
        {
            rows[0].pos = 1;
            std::vector<sm::SeqView> step(rows.begin(), rows.begin() + 1);
            const int32_t toks1[1] = {31};
            CHECK(hf::run_rows(en, sh, step, toks1, lg.data()).ok);
            CHECK(en.row_calls == 2 && en.rows_seen == 1 && en.want_seen == 1);
            CHECK(en.positions == std::vector<int64_t>({1}));
            CHECK(tails[0][1] == 31);
        }
        // (2 rows: two of the four chats step together)
        {
            rows[1].pos = 6, rows[3].pos = 16;
            std::vector<sm::SeqView> step{rows[1], rows[3]};
            const int32_t toks[2] = {41, 42};
            CHECK(hf::run_rows(en, sh, step, toks, lg.data()).ok);
            CHECK(en.row_calls == 3 && en.rows_seen == 2 && en.want_seen == 2);
            CHECK(en.positions == std::vector<int64_t>({6, 16}));
            CHECK(tails[1][6] == 41 && tails[3][0] == 42);
        }
        // (one leaves in the middle: chat 3's answer ends - the next joined step names the three that go on, and
        //  nothing of it reaches the one that left: its tail keeps the token it last had and no slot moves)
        {
            rows[0].pos = 2, rows[1].pos = 7, rows[2].pos = 11;
            std::vector<sm::SeqView> step{rows[0], rows[1], rows[2]};
            const int32_t toks[3] = {51, 52, 53};
            CHECK(hf::run_rows(en, sh, step, toks, lg.data()).ok);
            CHECK(en.row_calls == 4 && en.rows_seen == 3 && en.want_seen == 3);
            CHECK(en.positions == std::vector<int64_t>({2, 7, 11}));
            CHECK(tails[0][2] == 51 && tails[1][7] == 52 && tails[2][3] == 53);
            CHECK(tails[3][7] == 24 && tails[3][0] == 42 && tails[3][4] == -1);   // (the left chat's history stands)
        }
        // (one in a read: chat 4 reads its prompt in two chunks - run_row, one conversation at a time - between
        //  the joined steps; its tail holds the read's last 8 tokens, and the next joined step takes it at the
        //  prompt's end without moving another chat's history)
        {
            const std::vector<int32_t> prompt = {200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214};
            rows[4].pos = 0;
            CHECK(hf::run_row(en, sh, rows[4], std::span<const int32_t>(prompt).subspan(0, 10), nullptr).ok);
            CHECK(tails[4][0] == 208 && tails[4][1] == 209 && tails[4][2] == 202 && tails[4][7] == 207);
            rows[4].pos = 10;
            CHECK(hf::run_row(en, sh, rows[4], std::span<const int32_t>(prompt).subspan(10, 5), nullptr).ok);
            CHECK(tails[4][2] == 210 && tails[4][6] == 214 && tails[4][7] == 207);   // (the read's last 8 stand)
            // (the joined step beside the read: the reader joins at its prompt's end, the three go on)
            rows[0].pos = 3, rows[1].pos = 8, rows[2].pos = 12, rows[4].pos = 15;
            std::vector<sm::SeqView> step{rows[0], rows[1], rows[2], rows[4]};
            const int32_t toks[4] = {61, 62, 63, 64};
            CHECK(hf::run_rows(en, sh, step, toks, lg.data()).ok);
            CHECK(en.row_calls == 5 && en.rows_seen == 4 && en.want_seen == 4);
            CHECK(en.positions == std::vector<int64_t>({3, 8, 12, 15}));
            CHECK(tails[0][3] == 61 && tails[1][0] == 62 && tails[2][4] == 63 && tails[4][7] == 64);
            CHECK(tails[3][7] == 24 && tails[3][0] == 42);   // (the left chat: still standing)
        }
    }

    // ---- unit 4's give-way (SAGUARO_HY4_GIVE_WAY): the switch off by default; the family's half asks the engine
    //  for the one card only and only with it on - another card's ask is 0 and the engine untouched - and the
    //  loop's idle counts the routes (answered(-1): every row fed, no drafts on this path) and moves the experts
    {
        CHECK(!hf::give_way_on());
        ::setenv("SAGUARO_HY4_GIVE_WAY", "1", 1);
        CHECK(hf::give_way_on());
        ::setenv("SAGUARO_HY4_GIVE_WAY", "0", 1);
        CHECK(!hf::give_way_on());
        ::unsetenv("SAGUARO_HY4_GIVE_WAY");
        FakeEngine en;
        CHECK(hf::give_way_to(en, 0, 0, 100, false) == 0 && en.give_calls == 0);   // (the switch off: 0)
        CHECK(hf::take_back_to(en, 0, 0, 100, false) == 0 && en.take_calls == 0);
        CHECK(hf::give_way_to(en, 0, 0, 100, true) == 100 && en.give_calls == 1);   // (the one card: the ask, the bytes)
        CHECK(en.give_dev == 0 && en.give_bytes == 100);
        CHECK(hf::take_back_to(en, 0, 0, 60, true) == 60 && en.take_calls == 1);
        CHECK(en.take_dev == 0 && en.take_bytes == 60);
        CHECK(hf::give_way_to(en, 0, 1, 100, true) == 0 && en.give_calls == 1);   // (another card: 0, untouched)
        CHECK(hf::take_back_to(en, 0, 1, 100, true) == 0 && en.take_calls == 1);
        hf::quiet_to(en);
        CHECK(en.answered_calls == 1 && en.answered_end == -1 && en.idle_calls == 1);
    }

    // ---- the parts in the Store: a row written at one size is found at the next, by the engine's own addressing
    {
        ::hy4::StateShape sh;
        hf::Geometry geo;
        std::string err;
        CHECK(hf::read_geometry(cfg.pack, geo, err));
        sh = hf::state_shape(geo.pack.g, cfg.max_context);
        CHECK(sh.rings_bytes() == s.state[2].fixed_bytes && sh.ring_at(1) == ring * 1024 && sh.indexed() == 2);
        auto mem = saguaro::mem::make_host_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 40;   // (no multiple of the 16 positions a group has)
        sc.max_cells = 4096;
        sc.dir = (dir / "sessions").string();
        sc.identity = saguaro::conv::spec_identity(s, cfg.pack);
        fs::create_directories(sc.dir);
        saguaro::conv::Store st(s, *mem, sc);
        saguaro::conv::Record* r = st.create(0, err);
        CHECK(r != nullptr);
        if (!r) return 1;
        const size_t lc = sh.latent_cell(), pr = (size_t) sh.ix_dim * sh.pool_b;
        auto lat = [&](saguaro::conv::Record& q, int run, int64_t p) {
            return (uint8_t*) q.views[0].vram.base + ((size_t) run * (size_t) q.views[0].vram.cells + (size_t) p) * lc;
        };
        auto pool = [&](saguaro::conv::Record& q, int run, int64_t grp) {
            return (uint8_t*) q.views[1].vram.base + (size_t) run * (size_t) q.views[1].vram.cells * sh.pool_cell() + (size_t) grp * pr;
        };
        auto pat = [](int run, int64_t p, int kind) { return (uint8_t) (run * 91 + p * 7 + kind * 31 + 1); };
        auto write = [&](saguaro::conv::Record& q, int64_t a, int64_t b) {
            for (int run = 0; run < 2; ++run) {
                for (int64_t p = a; p < b; ++p) std::memset(lat(q, run, p), pat(run, p, 0), lc);
                for (int64_t g = a / 16; g < b / 16; ++g) std::memset(pool(q, run, g), pat(run, g, 1), pr);
            }
        };
        auto good = [&](saguaro::conv::Record& q, int64_t n) {
            for (int run = 0; run < 2; ++run) {
                for (int64_t p = 0; p < n; ++p)
                    if (lat(q, run, p)[0] != pat(run, p, 0) || lat(q, run, p)[lc - 1] != pat(run, p, 0)) return false;
                for (int64_t g = 0; g < n / 16; ++g)
                    if (pool(q, run, g)[0] != pat(run, g, 1) || pool(q, run, g)[pr - 1] != pat(run, g, 1)) return false;
            }
            return true;
        };
        CHECK(st.ensure_cells(*r, 37, err));
        write(*r, 0, 37);
        r->fed.assign(37, 5);
        CHECK(good(*r, 37));
        CHECK(st.ensure_cells(*r, 300, err) && r->views[0].vram.cells == r->views[1].vram.cells);
        CHECK(good(*r, 37));
        write(*r, 37, 300);
        r->fed.assign(300, 5);
        CHECK(good(*r, 300));
        // the fixed parts: the rings and the tail, back at the checkpoint
        CHECK(r->views[2].vram.base && r->views[3].host.base && r->views[3].host.bytes >= 32);
        std::memset(r->views[2].vram.base, 3, sh.rings_bytes());
        std::memset(r->views[3].host.base, 4, 32);
        CHECK(st.checkpoint(*r, std::vector<int32_t>(300, 5), err));
        std::memset(r->views[2].vram.base, 9, sh.rings_bytes());
        std::memset(r->views[3].host.base, 9, 32);
        CHECK(st.restore_checkpoint(*r, err));
        auto fixed = [&](saguaro::conv::Record& q) {
            const uint8_t *a = (const uint8_t*) q.views[2].vram.base, *b = (const uint8_t*) q.views[3].host.base;
            return a[0] == 3 && a[sh.rings_bytes() - 1] == 3 && b[0] == 4 && b[31] == 4;
        };
        CHECK(fixed(*r) && good(*r, 300));
        CHECK(st.park(*r, err) && st.make_resident(*r, err) && good(*r, 300) && fixed(*r));
        CHECK(st.save(*r, err));
        saguaro::conv::Store st2(s, *mem, sc);
        CHECK(st2.load_dir() == 1);
        for (saguaro::conv::Record* q : st2.records()) CHECK(st2.make_resident(*q, err) && good(*q, 300) && fixed(*q));
        CHECK(::hy4::state_ring(1000, 512, 1024, 1024) == 1000 && ::hy4::state_ring(4096, 512, 0, 1024) == 1536);
    }

    // (PLAN-ds4-pack-path-144 step 2: hy4.txt's model_dir stale (/nowhere/Hy4-Tiny) - the shard is taken from
    // beside the pack by name and size; a truncated copy is no shard, and the load fails naming the path it
    // tried first)
    {
        ::hy4::Pack pk;
        std::string err;
        CHECK(pk.load((dir / "pack").string(), err));
        CHECK(err.empty());
        CHECK(pk.paths.size() == 1 && fs::path(pk.paths[0]) == dir / "tiny.gguf");
        CHECK(pk.map[0] != nullptr && pk.map_bytes[0] > 0);
        const ::hy4::Tensor* te = pk.get("token_embd.weight");
        CHECK(te != nullptr && pk.map_bytes[0] >= (size_t) te->off + (size_t) te->bytes);
        write_folder(dir / "sp" / "packp", "hy_v4_flash", 16);
        {
            std::ofstream f(dir / "sp" / "tiny.gguf", std::ios::binary);
            f.seekp(1023);
            f.put(0);
        }
        ::hy4::Pack pk2;
        CHECK(!pk2.load((dir / "sp" / "packp").string(), err));
        CHECK(err.find("cannot open or map") != std::string::npos);
        CHECK(err.find("/nowhere/Hy4-Tiny/tiny.gguf") != std::string::npos);
    }
    // ---- unit 7 (hy4-pictures-144): the seat's file logic on the fake card - Hy4Tower over a fake TowerEngine,
    //  the answers the engine's Model::encode_image would give.  This build has no GPU engine, so the seat is
    //  tested here with a fake: the IMG1 read, the per-picture encode, the SVE1 answer and the refusal / abandon
    //  checks are the family's, and they are the same whichever way the answers come (the plan's "tests on the
    //  fake card").  Hy4's tower lives behind the engine's Model (models/hy4/hy4_tower.hpp's TowerEngine seam,
    //  whose methods are not virtual), which is why this seat is testable on CPU at all.
    {
        ::hy4::VisionGeo tg;
        tg.out_dim = 256;   // (small for the test; the released tower's rows are 3072 wide)
        hf::TowerEngine te;
        te.geo = &tg;
        te.room_bytes = 1234567;
        te.device = 2;
        int enc_calls = 0;
        bool refuse_next = false;
        te.encode = [&](const uint8_t*, int w, int h, std::vector<float>& rows, std::string&) {
            ++enc_calls;
            if (refuse_next) return false;
            const int64_t f = tg.factor();
            const int64_t nt = (int64_t)(h / f) * ((int64_t)(w / f) + 1);   // (Hy4's rule: a newline row each)
            rows.assign((size_t)(nt * tg.out_dim), 0.0f);
            for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float)(i % 100000);
            return true;
        };
        hf::Hy4Tower tw(std::move(te));
        CHECK(tw.peak_bytes() == 1234567);
        CHECK(tw.device() == 2);
        CHECK(tw.on_gpu());
        CHECK(tw.tokens_per_picture() == 8192);   // (the released max_pixels / factor^2 * 2, as describe() declares)
        const sm::vision::PlacePlan pp = tw.place(sm::vision::PlaceFacts{});
        CHECK(pp.gpu && pp.park_bytes == 0);   // (the card, no park: a picture the room will not hold ends alone)

        // (two pictures, in prompt order: 64x64 -> (64/32)*(64/32+1) = 6 rows, 96x32 -> (32/32)*(96/32+1) = 4)
        const fs::path blob = dir / "tower.img1";
        write_img1(blob, {PicSpec{10, 64, 64}, PicSpec{50, 96, 32}});
        const fs::path sve = dir / "tower.sve1";
        std::string err;
        CHECK(tw.encode(blob.string(), sve.string(), err));
        CHECK(enc_calls == 2);
        std::vector<SveRec> recs;
        CHECK(read_sve1(sve, recs));
        CHECK(recs.size() == 2);
        if (recs.size() == 2) {
            CHECK(recs[0].n_tokens == 6 && recs[0].nx == 2 && recs[0].ny == 2 && recs[0].out_dim == 256);
            CHECK(recs[0].rows.size() == 6 * 256 && recs[0].rows[0] == 0.0f && recs[0].rows[1] == 1.0f &&
                  recs[0].rows[255] == 255.0f && recs[0].rows[256] == 256.0f);
            CHECK(recs[1].n_tokens == 4 && recs[1].nx == 3 && recs[1].ny == 1 && recs[1].out_dim == 256);
            CHECK(recs[1].rows.size() == 4 * 256);
        }

        // (the engine's tower refuses a picture: the encode fails and the partial answer is removed)
        refuse_next = true;
        const fs::path sve2 = dir / "tower2.sve1";
        CHECK(!tw.encode(blob.string(), sve2.string(), err));
        CHECK(!fs::exists(sve2));

        // (no tower loaded: the encode refuses by name, and the seat says text only)
        hf::TowerEngine none;
        none.geo = nullptr;
        hf::Hy4Tower tw0(std::move(none));
        std::string err0;
        CHECK(!tw0.encode(blob.string(), (dir / "tower0.sve1").string(), err0));
        CHECK(err0.find("no vision tower") != std::string::npos);
        CHECK(!tw0.on_gpu() && tw0.device() == -1 && tw0.tokens_per_picture() == 1);

        // (not an IMG1 blob, and abandoned before the file is opened: both fail, neither leaves an answer)
        const fs::path bad = dir / "bad.img1";
        {
            std::ofstream bf(bad, std::ios::binary);
            const int32_t m = 0x12345678;
            bf.write((const char*) &m, 4);
        }
        std::string errb;
        CHECK(!tw.encode(bad.string(), (dir / "bad.sve1").string(), errb));
        const std::atomic<bool> ab{true};
        std::string erra;
        CHECK(!tw.encode(blob.string(), (dir / "ab.sve1").string(), erra, &ab));
        CHECK(!fs::exists(dir / "ab.sve1"));
    }

    fs::remove_all(dir);
    std::printf("hy4_spec_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
