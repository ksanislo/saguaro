// models/ds4/tests/ds4_pack_test.cpp - the pack's sizes and the model host's declaration (ds4_pack.hpp) on a made-up
// pack written here, and that state through the host's Store: grown, parked, saved, loaded by a second store, every
// byte back. No card, no engine, no model file. `--write DIR` only writes the pack (saguaro-model-fake --plan's test).
#include "ds4/ds4_model_host.hpp"
#include "ds4/ds4_pack.hpp"
#include "ds4/ds4_room.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
namespace sm = saguaro::model;
namespace ds4 = saguaro::model::ds4;

static int checks = 0, failures = 0;
#define CHECK(c) (++checks, (c) ? (void) 0 : (void) (++failures, std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c)))

struct Shape {
    const char* arch = "";
    const char* ratios = "0,2,2,1,1,0";   // six layers and none past them
    int skip_expert = -1;                 // layer 2's expert left out
    bool engram = true;
    // (ds4-pictures-144 unit 6) a pack that carries the engine's vision tower: the vision.* keys + image_token_id
    // in ds4.txt and the tower's tensors in tensors.txt.  vision_skip_defining leaves out the tower's defining
    // tensor (vision.patch_embed.proj.weight) - the keys alone, which the engine reads as no tower.
    bool vision = false;
    bool vision_skip_defining = false;
};

static void write_pack(const std::string& dir, const Shape& sh = {}) {
    fs::create_directories(dir);
    std::ofstream g(dir + "/ds4.txt");
    if (sh.arch[0]) g << "arch " << sh.arch << "\n";
    g << "vocab_size 1000\nhidden_size 1024\nnum_hidden_layers 6\nhead_dim 512\nindex_head_dim 128\nsliding_window 128\n"
         "n_routed_experts 4\nnum_experts_per_tok 2\ncompress_ratios " << sh.ratios << "\nkv_source_layer_ids 1,3\n"
         "index_source_layer_ids 2\nrope_scaling.original_max_position_embeddings 65536\nrope_scaling.factor 16\n"
         "dspark_block_size 5\nengram_layer_ids 1\n";
    // (unit 6) the tower's geometry, as load_vision reads it (ds4_model.cu:13685-13690).  rope_theta is a float
    // key (the engine's Pack::num reads it with atof, :542).  D 64, heads 4 (hd 16), I 128, 2 layers, patch 14,
    // merge 3, max_tokens 64; the aligner's out is the text model's width (hidden_size 1024).
    if (sh.vision)
        g << "vision.num_hidden_layers 2\nvision.hidden_size 64\nvision.num_attention_heads 4\n"
             "vision.intermediate_size 128\nvision.patch_size 14\nvision.downsample_ratio 3\n"
             "vision.max_image_tokens 64\nvision.rope_theta 10000.0\nimage_token_id 128001\n";
    std::ofstream t(dir + "/tensors.txt");
    unsigned long long off = 0;
    auto put = [&](const std::string& n, unsigned long long bytes) {
        t << "t " << n << " Q8_0 0 " << off << " " << bytes << " 1 " << bytes << "\n";
        off += bytes;
    };
    t << "file 0 made-up.gguf\n";
    put("embed.weight", 5000);
    put("layers.1.engram.embed.weight", 7000);
    put("head.weight", 9000);
    put("vision.patch.weight", 11000);
    // (unit 6) the tower's defining tensor - read_pack's has_vw, load_vision's own condition for a tower
    if (sh.vision && !sh.vision_skip_defining) put("vision.patch_embed.proj.weight", 1000000);
    for (int il = 0; il < 6; ++il) {
        put("layers." + std::to_string(il) + ".attn.wq_a.weight", 1u << 20);
        for (int e = 0; e < 4; ++e) {
            if (il == 2 && e == sh.skip_expert) continue;
            for (int w = 1; w <= 3; ++w)
                put("layers." + std::to_string(il) + ".ffn.experts." + std::to_string(e) + ".w" + std::to_string(w) + ".weight",
                    (1u << 20) + (il == 5 ? 4096u : 0u));
        }
    }
    put("mtp.0.attn.wq_a.weight", 3000);
    put("mtp.0.ffn.experts.0.w1.weight", 500);
    if (sh.engram) {
        std::ofstream b(dir + "/engram.bin", std::ios::binary);
        const int32_t hdr[6] = {1000, 1, 4, 1, 8, 0};
        b.write("DSE1", 4);
        b.write((const char*) hdr, sizeof hdr);
    }
}

static const sm::StatePart* part(const sm::ModelSpec& s, const std::string& n) {
    for (const sm::StatePart& p : s.state)
        if (p.name == n) return &p;
    return nullptr;
}

static void refuses(const std::string& dir, const Shape& sh, const char* word, std::vector<int> devs = {0}) {
    fs::remove_all(dir);
    write_pack(dir, sh);
    sm::ModelConfig cfg;
    cfg.pack = dir, cfg.devices = std::move(devs);
    const sm::ModelSpec s = ds4::describe_host(cfg);
    const bool named = s.placement && s.placement->devices.empty() && s.placement->notes.size() == 1 &&
                       s.placement->notes[0].find(word) != std::string::npos;
    if (!named) std::fprintf(stderr, "  said: %s\n", s.placement && !s.placement->notes.empty() ? s.placement->notes[0].c_str() : "(nothing)");
    CHECK(named);
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--write") == 0) {
        write_pack(argv[2]);
        return 0;
    }
    const std::string root = (fs::temp_directory_path() / ("ds4_pack_test_" + std::to_string((long) ::getpid()))).string();
    const std::string dir = root + "/Made-Up/maya-ds4";
    write_pack(dir);

    // ---- the sizes
    ds4::Pack p;
    std::string err;
    CHECK(ds4::read_pack(dir, p, err));
    CHECK(err.empty());
    CHECK(p.g.name == "Made-Up");
    CHECK(p.g.trained_context == 1048576);
    CHECK(p.dense_bytes == 6ull * (1u << 20) + 9000);
    CHECK(p.host_bytes == 12000);
    CHECK(p.experts == 24);
    CHECK(p.expert_bytes == 72ull * (1u << 20) + 12ull * 4096);
    CHECK(p.expert_max == 3ull * ((1u << 20) + 4096));
    CHECK(p.mtp_bytes == 3500 && p.mtp_blocks == 1);
    CHECK(p.engram_ngram == 4);

    // ---- the layout: only the KV source an indexer layer reads keeps index keys
    ds4::StateLayout l;
    CHECK(ds4::state_layout(p, l, err));
    CHECK(l.sources.size() == 2);
    CHECK(l.sources[0].layer == 1 && l.sources[0].ratio == 2 && l.sources[0].ik);
    CHECK(l.sources[1].layer == 3 && l.sources[1].ratio == 1 && !l.sources[1].ik);
    CHECK(l.win_bytes == 128u * 528u);
    CHECK(l.ckv_row == 288 && l.ik_row == 80 && l.tail == 3);
    CHECK(l.comp_bytes[1] == 4096 && l.comp_bytes[3] == 0 && l.comp_bytes[0] == 0);
    CHECK(l.rings_bytes == 6u * 67584u + 2u * 4096u);
    for (size_t i = 0; i < l.win_at.size(); ++i) CHECK(l.win_at[i] % 256 == 0);
    CHECK(l.kv_at[1] == l.win_at[1] + 67584 && l.score_at[1] == l.kv_at[1] + 4096 && l.win_at[2] == l.score_at[1] + 4096);
    // rows [0, floor(pos / ratio)) lie within pos cells, whatever the ratio
    for (int r = 1; r <= 7; ++r)
        for (int64_t pos = 0; pos < 200; ++pos) CHECK((uint64_t) (pos / r) * 288 <= (uint64_t) pos * ds4::cell_bytes(288, r));

    // ---- the declaration
    sm::ModelConfig cfg;
    cfg.pack = dir, cfg.devices = {0}, cfg.parallel = 2;
    const sm::ModelSpec s = ds4::describe_host(cfg);
    CHECK(s.info.family == "ds4" && s.info.vocab == 1000 && s.info.layers == 6);
    CHECK(s.state.size() == 5);
    CHECK(part(s, "rings") && part(s, "rings")->fixed_bytes == l.rings_bytes);
    CHECK(part(s, "kv.1") && part(s, "kv.1")->bytes_per_cell == 144);
    CHECK(part(s, "kv.3") && part(s, "kv.3")->bytes_per_cell == 288);
    CHECK(part(s, "index_keys.1") && part(s, "index_keys.1")->bytes_per_cell == 40);
    CHECK(part(s, "index_keys.3") == nullptr);
    CHECK(part(s, "engram_tail") && part(s, "engram_tail")->tiers == sm::Tier::host && part(s, "engram_tail")->fixed_bytes == 12);
    CHECK(s.caps.drafts.empty() && !s.caps.images && !s.caps.read_beside && s.caps.parallel.empty());
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == 0);
    CHECK(s.placement->devices[0].cache_slots == 24 && s.placement->devices[0].cache_slot_bytes == p.expert_max);
    CHECK(s.placement->devices[0].weight_bytes == p.dense_bytes);

    // ---- (DS4_HOST_DRAFT, unit 4) the drafter's switch: with SAGUARO_DS4_HOST_DRAFT=1 and the pack's DSpark
    // blocks, the declaration offers the drafter - the blocks' rings as a state part (drafter_rings, fixed,
    // card), caps.drafts names dspark, and the blocks' bytes are booked as weights that stay.  Without the
    // switch (the block above) none of it: the drafter is unit 4's, off until measured.  The ring's bytes are
    // the engine's own layout re-derived: one window ring a block (sliding_window x win_row_bytes(head_dim)).
    {
        const uint64_t ring = 128ull * ds4::win_row_bytes(512);   // (128 x 528 = 67584, as the trunk ring's row)
        CHECK(ring == 67584);
        // off: no drafter part, no drafts cap (the declaration above said state.size() == 5, caps.drafts empty)
        CHECK(part(s, "drafter_rings") == nullptr);
        setenv("SAGUARO_DS4_HOST_DRAFT", "1", 1);
        ds4::StateLayout l2;
        CHECK(ds4::state_layout(p, l2, err));
        CHECK(l2.drafter_rings == p.mtp_blocks && p.mtp_blocks == 1);   // (the fixture carries mtp.0.*)
        CHECK(l2.drafter_ring_bytes == ring && l2.drafter_rings_bytes == ring);
        CHECK(l2.rings_bytes == l.rings_bytes && l2.sources.size() == l.sources.size());   // (the trunk layout unchanged)
        const sm::ModelSpec s2 = ds4::describe_host(cfg);
        CHECK(s2.state.size() == 6);
        const sm::StatePart* dr = part(s2, "drafter_rings");
        CHECK(dr != nullptr);
        if (dr) {
            CHECK(dr->tiers == sm::Tier::vram && dr->bytes_per_cell == 0);   // (fixed, card - like the rings)
            CHECK(dr->fixed_bytes == ring);
        }
        CHECK(s2.caps.drafts.size() == 1 && s2.caps.drafts[0] == sm::DraftKind::dspark);
        CHECK(s2.placement->devices[0].weight_bytes == p.dense_bytes + p.mtp_bytes);
        // the part's bytes are the plan's: a conversation's fixed state books drafter_rings (host_plan.hpp:172)
        CHECK(s2.caps.keep_read);
        // (unit 4) the plan books the verify windows' backups too (ref/RULES.md: book every new buffer): with the
        // drafter on the engine's spec_bufs() stands and the load allocates a trunk layer's ring backups, the KV
        // sources' compressor snapshot and rows, and the blocks' own window rings.  work_of() says them, and the
        // declaration's work_bytes - the figure bind() compares the load's own against - carries them.
        const ds4::Work woff = ds4::work_of(p, l, 1048576, 0, 2);
        const ds4::Work won = ds4::work_of(p, l2, 1048576, 0, 2);
        CHECK(woff.spec == 0 && won.spec > 0);
        CHECK(won.card() == woff.card() + won.spec);
        CHECK(s2.placement->devices[0].work_bytes == woff.card() + won.spec);
        {   // the three terms, from the layout's own published figures (kWin is the engine's 16, ds4_kernels.cuh:22)
            const uint64_t hd = 512, kwin = 16;   // (the fixture: head_dim 512; kWin, ds4_kernels.cuh:22)
            uint64_t want = (uint64_t) p.g.layers * ((kwin * ds4::win_row_bytes(512) + 255) / 256 * 256);
            uint64_t srcs = 0;
            for (const auto& c : l2.sources)
                if (c.ratio > 1) {
                    ++srcs;
                    // c_snap: 2 x ratio x head_dim floats a conversation, c_rows: 2 x kWin x head_dim
                    want += (2 * (uint64_t) c.ratio * hd * 2 * 4 + 255) / 256 * 256 + (2 * kwin * hd * 4 + 255) / 256 * 256;
                }
            want += (ring + 255) / 256 * 256;   // (one block's ring: l2.drafter_rings of them)
            CHECK(srcs > 0);
            CHECK(won.spec == want);
            // the snapshot is a conversation's worth each: two chats book twice what one does
            CHECK(ds4::work_of(p, l2, 1048576, 0, 1).spec < won.spec);
        }
        unsetenv("SAGUARO_DS4_HOST_DRAFT");
        // off again: the declaration is the block above's (no drafter part), the switch reads clean
        const sm::ModelSpec s3 = ds4::describe_host(cfg);
        CHECK(s3.state.size() == 5 && part(s3, "drafter_rings") == nullptr && s3.caps.drafts.empty());
        CHECK(s3.placement->devices[0].weight_bytes == p.dense_bytes);
    }

    // ---- (DS4_HOST_DRAFT, unit 4) the drafter's width.  The engine runs a step's verify windows through one
    // forward of at most verify_max() rows in all, and a row's window is the step's whole width (the host repeats
    // its last cell past its drafts, and this family cannot tell a repeat from a draft), so a row's share is an
    // even one of that window - ds4_runtime.cpp's max_drafts() answers it and decode() refuses a step past it.
    // Without the share (the block's own most) a step of several conversations asks for more rows than the
    // engine's backups cover: the property below is what fails, and what step_runs enforces at run time.
    {
        CHECK(ds4::draft_width(5, -1, 16, 1) == 5);   // (a lone chat: the block whole - 16/1 - 1 = 15 does not cut it)
        CHECK(ds4::draft_width(5, -1, 16, 2) == 5);   // (2 conversations x 6 rows = 12, inside 16)
        CHECK(ds4::draft_width(5, -1, 16, 3) == 4);   // (the share is 16/3 - 1 = 4: 3 x 5 = 15)
        CHECK(ds4::draft_width(5, -1, 16, 4) == 3);   // (4 x 4 = 16, exactly the window)
        CHECK(ds4::draft_width(5, -1, 16, 8) == 1);
        CHECK(ds4::draft_width(5, 2, 16, 1) == 2);    // (ModelConfig::draft cuts it further)
        CHECK(ds4::draft_width(0, -1, 16, 1) == 0);   // (no blocks loaded)
        CHECK(ds4::draft_width(-1, -1, 16, 1) == 0);
        // more conversations than the window has rows: no drafts at all (a width-1 step of them is past the window
        // too - the engine's own limit, not the drafter's)
        CHECK(ds4::draft_width(5, -1, 16, 16) == 0 && ds4::draft_width(5, -1, 16, 17) == 0);
        CHECK(ds4::draft_width(5, -1, 16, 64) == 0 && ds4::draft_width(5, 0, 16, 1) == 0);
        // the property both decode() and step_runs need: every conversation of a step, at the width this answers,
        // is inside the engine's verify window - and the answer never goes past the block or what the host told
        for (int block : {0, 1, 3, 5, 8, 16})
            for (int told : {-1, 0, 1, 4, 32})
                for (int vm : {16, 32})
                    for (int seqs : {1, 2, 3, 4, 7, 8, 16}) {
                        const int w = ds4::draft_width(block, told, vm, seqs);
                        CHECK(w >= 0);
                        CHECK(w <= block);
                        CHECK(told < 0 || w <= told);
                        CHECK((int64_t) seqs * (w + 1) <= vm);
                    }
    }

    // ---- (ds4-pictures-144 unit 6) the pack's own vision tower: read_pack reads its geometry under the engine's
    // own condition for a tower (load_vision, ds4_model.cu:13685-13690 - the layers, the image token, the patch
    // embedding's tensor) and sizes the facts from the engine's carve re-derived pure (vision_room_max /
    // vision_host_bytes, ds4_vision.cuh): the room one encode lays itself out in (the plan's loan of VRAM), the
    // tower's pinned weights (host bytes the load's cudaHostAlloc takes), and a picture's span at most.  The figures
    // are an independent hand count of the carve at the fixture's geometry - D 64, heads 4 (head_dim 16), I 128,
    // 2 layers, patch 14, merge 3, max_tokens 64, the aligner's out the text model's 1024 - pinned here so the
    // arithmetic is checked, not copied.  describe_host declares the fact (s.vision, caps.images) and the plan books
    // the pinned weights (work.vision) inside the host total.  A pack whose tower's defining tensor is missing
    // reads as text only, as the engine's load_vision reads it.
    {
        Shape vsh;
        vsh.vision = true;
        const std::string vdir = root + "/Vision/maya-ds4";
        write_pack(vdir, vsh);

        ds4::Pack vp;
        CHECK(ds4::read_pack(vdir, vp, err));
        CHECK(err.empty());
        CHECK(vp.g.vision);
        // the geometry as load_vision reads it (vision.rope_theta is a float key, read with atof as the engine's Pack::num does)
        CHECK(vp.vision.layers == 2 && vp.vision.dim == 64 && vp.vision.heads == 4 && vp.vision.inter == 128);
        CHECK(vp.vision.patch == 14 && vp.vision.merge == 3 && vp.vision.max_tokens == 64);
        CHECK(vp.vision.out == 1024);                       // (load_vision: vg.out = g.dim - the text model's width)
        CHECK(vp.vision.theta == 10000.0f);
        // the facts, against the hand count of the carve: cells 61, max_n 549, qb 22912, slot_n 4194304, y_n 524288,
        // qkv_n 484218, the room 112980480; host_n 1720320, pre 82688, the pinned weights 3523328
        CHECK(maya::ds4::vision_room_max(vp.vision) == 112980480);
        CHECK(maya::ds4::vision_host_bytes(vp.vision) == 3523328);
        CHECK(vp.g.vision_peak_bytes == 112980480);
        CHECK(vp.g.vision_host_bytes == 3523328);
        CHECK(vp.g.vision_tokens_per_picture == 64);

        // the declaration carries the fact
        sm::ModelConfig vcfg;
        vcfg.pack = vdir, vcfg.devices = {0};
        const sm::ModelSpec vs = ds4::describe_host(vcfg);
        CHECK(vs.info.family == "ds4");
        CHECK(vs.caps.images);
        CHECK(vs.vision.has_value());
        if (vs.vision) {
            CHECK(vs.vision->served && vs.vision->on_card && vs.vision->in_pack);
            CHECK(vs.vision->peak_bytes == 112980480);
            CHECK(vs.vision->tokens_per_picture == 64);
        }
        // the plan books the tower's pinned weights as host bytes, inside the host total (work_of's 4-arg form
        // matches describe_host's, as the trunk's own block above checks)
        ds4::StateLayout vl;
        CHECK(ds4::state_layout(vp, vl, err));
        const ds4::Work wv = ds4::work_of(vp, vl, 1048576, 0);
        CHECK(wv.vision == 3523328);
        CHECK(vs.placement && vs.placement->devices.size() == 1);
        if (vs.placement && !vs.placement->devices.empty())
            CHECK(vs.placement->devices[0].host_bytes == wv.host());

        // a pack whose tower's defining tensor is missing reads as text only, as the engine reads it
        Shape vsk;
        vsk.vision = true, vsk.vision_skip_defining = true;
        const std::string kdir = root + "/VisionNoKey/maya-ds4";
        write_pack(kdir, vsk);
        ds4::Pack vk;
        CHECK(ds4::read_pack(kdir, vk, err));
        CHECK(err.empty());
        CHECK(!vk.g.vision);                               // (has_vw false: the coverage guard fails)
        CHECK(vk.g.vision_peak_bytes == 0 && vk.g.vision_host_bytes == 0);
        sm::ModelConfig kcfg;
        kcfg.pack = kdir, kcfg.devices = {0};
        const sm::ModelSpec vks = ds4::describe_host(kcfg);
        CHECK(!vks.caps.images && !vks.vision.has_value());
    }

    // ---- the engine's own buffers: V4.1-Flash's numbers, each sum's known terms and what they grow with
    {
        maya::ds4::WorkGeo g;
        g.vocab = 129280, g.dim = 5120, g.hc = 4, g.heads = 64, g.hd = 512, g.q_lora = 1280, g.o_lora = 1024, g.o_groups = 8;
        g.ff = 2304, g.win = 128, g.ix_heads = 32, g.ix_hd = 128, g.ix_topk = 512, g.cand_topk = 2048, g.cand_blk = 8;
        g.cand_src = true, g.eg_layers = 2, g.eg_cols = 24, g.eg_hd = 256, g.ctx = 1048576;
        const size_t w1m = maya::ds4::window_work_bytes(g), c1m = maya::ds4::chunk_work_bytes(g, 24ull << 30, 0);
        const size_t c8k = maya::ds4::chunk_work_bytes(g, 24ull << 30, 8192);
        CHECK(w1m > 16ull * 1048640 * 4 && w1m < 256ull << 20);          // (the indexer's scores, a row a context long)
        CHECK(c1m > 32ull * 1048640 * 4 && c1m < 1024ull << 20);
        CHECK(c8k - c1m > 8192ull * 4 * 5120 * 4);                       // (the streams' rows)
        CHECK(maya::ds4::chunk_work_bytes(g, 0, 0) < c1m);               // (a small card: the small slabs)
        g.ctx = 131072;
        CHECK(maya::ds4::window_work_bytes(g) < w1m);
        CHECK(maya::ds4::ring_work_bytes(11u << 20) == 36ull * (11u << 20) && maya::ds4::ring_work_bytes(0) == 0);
        CHECK(maya::ds4::ring_work_bytes(300u << 20) == 4ull * (300u << 20));
        const ds4::Work w = ds4::work_of(p, l, 1048576, 0);
        CHECK(s.placement->devices[0].work_bytes == w.card() && s.placement->devices[0].host_bytes == w.host());
        // (ling-plan-figures-144 step 4) vram_of reads the measured free room when the host measured it
        // (topology_of's vram_free_bytes - the prompt chunk's buffers are priced off it, the way Ling's are),
        // else the total (0: unknown)
        {
            sm::ModelConfig t = cfg;
            saguaro::exec::DeviceFact f;
            f.id = 0;
            f.vram_bytes = 24ull << 30;
            t.topology.devices = {f};
            CHECK(ds4::vram_of(t) == 24ull << 30);
            f.vram_free_bytes = 8ull << 30;
            t.topology.devices = {f};
            CHECK(ds4::vram_of(t) == 8ull << 30);
        }
        // (at the experts' own sizes, not the largest one's)
        CHECK(s.placement->expert_ram_bytes == p.expert_bytes + 2ull * (uint64_t) p.g.layers * p.expert_max + (1ull << 30) &&
              p.expert_bytes <= (uint64_t) p.experts * p.expert_max && !s.placement->expert_ram_whole);

        // a GGUF's prompt rows: in the expert slots where the card's room holds them twice, else the engine's own, booked
        ds4::Pack q = p;
        q.format = "gguf", q.work = g, q.dense_bytes = 5440ull << 20, q.expert_max = 11u << 20;
        const uint64_t rows8k = maya::ds4::chunk_work_bytes(g, 24ull << 30, 8192) - maya::ds4::chunk_work_bytes(g, 24ull << 30, 0);
        const ds4::Work wide = ds4::work_of(q, l, 131072, 24ull << 30), tight = ds4::work_of(q, l, 131072, 9ull << 30);
        CHECK(wide.lends && wide.rows > 8192 && !tight.lends && tight.rows == 8192);
        CHECK(tight.chunk > rows8k && wide.chunk < rows8k);
        CHECK(!ds4::work_of(q, l, 131072, 0).lends);                      // (a card not known: its own)
        q.format = "exl3";
        CHECK(!ds4::work_of(q, l, 131072, 24ull << 30).lends && ds4::work_of(q, l, 131072, 24ull << 30).chunk > rows8k);
        q.format = "gguf";
        const size_t slab = maya::ds4::chunk_work_bytes(g, 0, 0), r16 = maya::ds4::chunk_work_bytes(g, 0, 16384) - slab;
        CHECK(maya::ds4::chunk_pick(g, 0, 2 * r16, 0).rows == 16384 && maya::ds4::chunk_pick(g, 0, 2 * r16 - 1, 0).rows == 8192);

        // (ds4-read-yield-145 step 2) the read chunk's price, by card size and by chats: with the give-way on
        // (SAGUARO_DS4_HOST_GIVE_WAY) the conversations' K/V is booked at the load's cells - the chats grow from there and
        // the experts give their room back (unit 2) - so the chunk is priced off those cells and its rows lie in
        // the experts' slots (the lent buffers, SAGUARO_DS4_BORROW); with it off, and wherever the rows cannot
        // lend, every chat stands at the whole context and the chunk is the worst case it always was.
        {
            CHECK(ds4::load_cells(131072) == 4096 && ds4::load_cells(4096) == 4096 && ds4::load_cells(1024) == 1024 &&
                  ds4::load_cells(0) == 1);
            CHECK(!ds4::host_give_way());
            setenv("SAGUARO_DS4_HOST_GIVE_WAY", "0", 1);
            CHECK(!ds4::host_give_way());
            setenv("SAGUARO_DS4_HOST_GIVE_WAY", "1", 1);
            CHECK(ds4::host_give_way());
            unsetenv("SAGUARO_DS4_HOST_GIVE_WAY");
            CHECK(!ds4::host_give_way());   // (the switch reads clean again: every check below runs both ways)
            const uint64_t slabs24 = maya::ds4::chunk_work_bytes(g, 24ull << 30, 0);
            int raised = 0, cards = 0;
            for (int64_t ctx : {131072, 1048576}) {   // (the audited context, and 1M where the K/V is the room's master)
                for (uint64_t vram : {6ull, 8ull, 10ull, 12ull, 16ull, 20ull, 24ull, 32ull}) {
                    for (int chats : {1, 2, 8}) {
                        const uint64_t v = vram << 30;
                        maya::ds4::WorkGeo gg = q.work;
                        gg.ctx = (size_t) ctx;   // (work_of's own: chunk_work_bytes reads g.ctx)
                        unsetenv("SAGUARO_DS4_HOST_GIVE_WAY");
                        const ds4::Work off = ds4::work_of(q, l, ctx, v, chats);
                        setenv("SAGUARO_DS4_HOST_GIVE_WAY", "1", 1);
                        const ds4::Work on = ds4::work_of(q, l, ctx, v, chats);
                        unsetenv("SAGUARO_DS4_HOST_GIVE_WAY");
                        CHECK(on.rows >= off.rows);                 // (the room the give-way frees is never less)
                        CHECK(on.lends >= off.lends);
                        if (on.rows > off.rows || (on.lends && !off.lends)) ++raised;
                        if (on.lends) CHECK(on.chunk == maya::ds4::chunk_work_bytes(gg, v, 0));   // (its rows are the experts')
                        if (!on.lends) CHECK(on.chunk == maya::ds4::chunk_work_bytes(gg, v, on.rows));   // (its own)
                        if (!off.lends && !on.lends) {               // (a card that cannot lend either way: the price stands)
                            CHECK(on.rows == off.rows && on.chunk == off.chunk);
                            ++cards;
                        }
                    }
                }
            }
            CHECK(raised > 0);   // (a card where the load's cells take a longer chunk, or the rows into the experts')
            CHECK(cards > 0);
            CHECK(slabs24 > 0);
        }

        // in host RAM: a third set of the chunk's rows, the ring's stage, the Engram rows' cache
        CHECK(wide.pinned > (uint64_t) g.vocab * g.dim * 2 + maya::ds4::chunk_pinned_bytes(g, wide.rows) + wide.rows * g.dim * 2 +
                                maya::ds4::ring_work_bytes(q.expert_max));
        CHECK(wide.engram == 256ull << 20);
        g.eg_layers = 0;
        CHECK(maya::ds4::engram_cache_bytes(g) == 0);

        // a window's bytes at no sizes: the fixed terms alone, 3 KiB of them the expert groups' and the counters
        CHECK(maya::ds4::window_work_bytes(maya::ds4::WorkGeo{}) == 229632 + 3072);
    }

    // ---- the experts' room on the card: what is free past the reserve, within the plan's slots
    CHECK(maya::ds4::expert_room(10e9, 2e9, 1.0, -1) == 8e9 && maya::ds4::expert_room(10e9, 2e9, 1.0, 5000000000) == 5e9);
    CHECK(maya::ds4::expert_room(10e9, 2e9, 0.5, 5000000000) == 4e9 && maya::ds4::expert_room(1e9, 2e9, 1.0, 5) == 0);

    // ---- the plan's experts the engine did not take: given to the growing conversations, and back
    {
        ds4::CacheRoom r;
        r.init(10, 100, 57);                                              // (43 free: four whole slots)
        CHECK(r.left == 40 && r.give(1) == 10 && r.give(25) == 30 && r.give(5) == 0);
        CHECK(r.take(9) == 0 && r.take(25) == 20 && r.take(100) == 20 && r.take(100) == 0 && r.left == 40);
        r.init(10, 50, 60);
        CHECK(r.give(10) == 0);
        ds4::CacheRoom none;
        CHECK(none.give(10) == 0 && none.take(10) == 0);
    }

    // ---- what is not served says so
    const std::string bad = root + "/bad";
    refuses(bad, {"ernie55"}, "ERNIE");
    refuses(bad, {"", "0,2,2,1,1,0", 3}, "layer 2 expert 3");
    refuses(bad, {"", "2,2,2,1,1,0"}, "without a KV source");
    refuses(bad, {"", "0,2,2"}, "compress_ratios");
    refuses(bad, {"", "0,2,2,1,1,0", -1, false}, "engram.bin");
    cfg.pack = root + "/nowhere";
    const sm::ModelSpec none = ds4::describe_host(cfg);
    CHECK(none.state.empty() && none.placement && none.placement->devices.empty() && !none.placement->notes.empty());
    cfg.pack = dir;

    // ---- (ds4-layer-split-145 step 2) a layout the host does not run yet is refused by name; the layer split is
    {
        const std::string ldir = root + "/layout";
        fs::remove_all(ldir);
        write_pack(ldir + "/Made-Up/maya-ds4");
        sm::ModelConfig lc;
        lc.pack = ldir + "/Made-Up/maya-ds4";
        lc.devices = {0};
        lc.layout = "tp-stages";
        const sm::ModelSpec ls = ds4::describe_host(lc);
        CHECK(ls.placement && ls.placement->devices.empty() && ls.placement->notes.size() == 1 &&
              ls.placement->notes[0].find("tp-stages") != std::string::npos);
        // "single" with several cards named still runs one card
        lc.devices = {0, 1};
        lc.layout = "single";
        const sm::ModelSpec ss = ds4::describe_host(lc);
        CHECK(ss.placement && ss.placement->devices.size() == 1 && ss.placement->layout == "single");
        CHECK(ss.placement && ss.placement->devices.size() == 1 && ss.placement->devices[0].dev == 0);
    }

    // ---- (ds4-layer-split-145 step 2) two cards named are a layer split, not a refusal: the family's per-layer
    // costs against each card's room through exec's rule cut the six layers contiguously, every state part on the
    // card that runs its layer, the head on the last card's.  No card of any kind: the rooms are the facts here.
    {
        const std::string sdir = root + "/split";
        fs::remove_all(sdir);
        write_pack(sdir + "/Made-Up/maya-ds4");
        sm::ModelConfig sc;
        sc.pack = sdir + "/Made-Up/maya-ds4";
        sc.devices = {0, 1};
        saguaro::exec::DeviceFact f0, f1;
        f0.id = 0, f0.vram_bytes = 16ull << 30;
        f1.id = 1, f1.vram_bytes = 16ull << 30;
        sc.topology.devices = {f0, f1};
        const sm::ModelSpec s = ds4::describe_host(sc);
        CHECK(s.placement && s.placement->devices.size() == 2);
        CHECK(s.placement && s.placement->layout == "layer-split");
        if (s.placement && s.placement->devices.size() == 2) {
            const sm::DevicePlace& d0 = s.placement->devices[0];
            const sm::DevicePlace& d1 = s.placement->devices[1];
            CHECK(d0.dev == 0 && d1.dev == 1);
            CHECK(d0.layers.begin == 0 && d1.layers.end == 6);          // the whole model, in order
            CHECK(d0.layers.end == d1.layers.begin);                     // contiguous
            CHECK(d0.layers.end > d0.layers.begin && d1.layers.end > d1.layers.begin);   // a layer each
            CHECK(d0.weight_bytes + d1.weight_bytes == p.dense_bytes);   // the dense weights, split (drafter off)
            CHECK(s.placement->logits_dev == 1);                         // the head on the last card's
        }
        // the state: the rings split per card, a KV source's rows on its source layer's card
        int rings = 0;
        for (const sm::StatePart& q : s.state)
            if (q.name == "rings") ++rings;
        CHECK(rings == 2);                                               // one a card
        // each card's rings part carries that card's layer range
        for (const sm::DevicePlace& d : s.placement->devices) {
            bool found = false;
            for (const sm::StatePart& q : s.state)
                if (q.name == "rings" && q.dev == d.dev && q.layers.begin == d.layers.begin) found = true;
            CHECK(found);
        }
        // the KV sources are layers 1 and 3: each part on the card whose range holds its layer
        for (const sm::StatePart& q : s.state) {
            if (q.name.rfind("kv.", 0) != 0) continue;
            const int layer = std::atoi(q.name.c_str() + 3);
            bool on_right = false;
            for (const sm::DevicePlace& d : s.placement->devices)
                if (q.dev == d.dev && layer >= d.layers.begin && layer < d.layers.end) on_right = true;
            CHECK(on_right);
        }
    }

    // ---- (ds4-layer-split-145 step 4) the fake-card layer split over 1, 2, 3 and 4 cards: the split at the
    // borders - contiguous layer ranges covering the whole model, a layer each card at least, the head on the
    // last card's - and unequal cards: the bigger free room takes more layers (exec's cost rule), not an even
    // cut.  Six layers in the pack; the rooms are the facts here (vram_bytes), as in the two-card test above.
    {
        const std::string cdir = root + "/cards";
        fs::remove_all(cdir);
        write_pack(cdir + "/Made-Up/maya-ds4");
        const std::string cpack = cdir + "/Made-Up/maya-ds4";
        auto cfg_for = [&](const std::vector<int>& devs, const std::vector<uint64_t>& rooms) {
            sm::ModelConfig c;
            c.pack = cpack;
            c.devices = devs;
            for (size_t i = 0; i < devs.size(); ++i) {
                saguaro::exec::DeviceFact f;
                f.id = devs[i];
                f.vram_bytes = rooms[i];
                c.topology.devices.push_back(f);
            }
            return c;
        };
        // 1, 2, 3 and 4 cards: the split's borders - contiguous, covering, a layer each card at least
        for (int nc : {1, 2, 3, 4}) {
            std::vector<int> devs;
            std::vector<uint64_t> rooms;
            for (int i = 0; i < nc; ++i) {
                devs.push_back(i);
                rooms.push_back(16ull << 30);
            }
            const sm::ModelSpec s = ds4::describe_host(cfg_for(devs, rooms));
            CHECK(s.placement && s.placement->devices.size() == static_cast<size_t>(nc));
            if (!s.placement || s.placement->devices.size() != static_cast<size_t>(nc)) continue;
            CHECK(s.placement->layout == (nc > 1 ? "layer-split" : "single"));
            CHECK(s.placement->logits_dev == devs.back());   // the head on the last card's
            uint64_t wsum = 0;
            for (int i = 0; i < nc; ++i) {
                const sm::DevicePlace& d = s.placement->devices[static_cast<size_t>(i)];
                CHECK(d.dev == devs[static_cast<size_t>(i)]);
                CHECK(d.layers.end > d.layers.begin);   // a layer each (nc <= 6 layers)
                wsum += d.weight_bytes;
                if (i > 0)
                    CHECK(d.layers.begin == s.placement->devices[static_cast<size_t>(i) - 1].layers.end);   // contiguous
            }
            CHECK(s.placement->devices.front().layers.begin == 0);
            CHECK(s.placement->devices.back().layers.end == 6);   // the whole model, covered
            CHECK(wsum == p.dense_bytes);                         // the dense weights, split (drafter off)
        }
        // unequal cards: 8 GiB against 24 GiB - the bigger room takes strictly more layers than an even 3 / 3 cut
        {
            const sm::ModelSpec s = ds4::describe_host(cfg_for({0, 1}, {8ull << 30, 24ull << 30}));
            CHECK(s.placement && s.placement->devices.size() == 2);
            if (s.placement && s.placement->devices.size() == 2) {
                const int l0 = s.placement->devices[0].layers.end - s.placement->devices[0].layers.begin;
                const int l1 = s.placement->devices[1].layers.end - s.placement->devices[1].layers.begin;
                CHECK(l0 >= 1 && l1 >= 1);
                CHECK(l1 > l0);   // the bigger room's card runs more
                CHECK(l0 + l1 == 6);
            }
        }
        // the border: more cards than layers - one layer a card for the first six, the rest empty
        {
            std::vector<int> devs;
            std::vector<uint64_t> rooms;
            for (int i = 0; i < 7; ++i) {
                devs.push_back(i);
                rooms.push_back(16ull << 30);
            }
            const sm::ModelSpec s = ds4::describe_host(cfg_for(devs, rooms));
            CHECK(s.placement && s.placement->devices.size() == 7);
            if (s.placement && s.placement->devices.size() == 7) {
                for (int i = 0; i < 6; ++i)
                    CHECK(s.placement->devices[static_cast<size_t>(i)].layers.end -
                          s.placement->devices[static_cast<size_t>(i)].layers.begin == 1);   // one layer a card
                CHECK(s.placement->devices[6].layers.begin == 6 && s.placement->devices[6].layers.end == 6);
            }
        }
    }

    // ---- the registration; without the engine's objects bind refuses by name
    ds4::register_ds4();
    const sm::Family* fam = sm::find_family("ds4");
    CHECK(fam != nullptr);
    if (fam) {
        const sm::Status st = fam->factory(cfg)->bind({});
        CHECK(!st.ok && st.message.find("built without the DeepSeek-V4.1 engine") != std::string::npos);
    }

    // ---- the state through the host's Store
    {
        auto mem = saguaro::mem::make_host_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 16, sc.max_cells = 4096;
        sc.dir = root + "/sessions";
        sc.identity = saguaro::conv::spec_identity(s, dir);
        fs::create_directories(sc.dir);
        const int64_t used = 301;   // (odd: inside a compressor's group)
        std::vector<std::vector<uint8_t>> want;
        auto live = [&](saguaro::conv::Record& r, size_t i, size_t& n) {
            const sm::StatePart& q = s.state[i];
            const sm::PartRegion& reg = q.tiers == sm::Tier::host ? r.views[i].host : r.views[i].vram;
            n = q.fixed_bytes ? (size_t) q.fixed_bytes : (size_t) used * q.bytes_per_cell;
            return (uint8_t*) reg.base;
        };
        auto same = [&](saguaro::conv::Record& r) {
            bool ok = true;
            for (size_t i = 0; i < s.state.size(); ++i) {
                size_t n = 0;
                const uint8_t* b = live(r, i, n);
                ok = ok && b != nullptr && n == want[i].size() && std::memcmp(b, want[i].data(), n) == 0;
            }
            return ok;
        };
        {
            saguaro::conv::Store st(s, *mem, sc);
            saguaro::conv::Record* r = st.create(0, err);
            CHECK(r != nullptr);
            if (r == nullptr) return 1;
            CHECK(st.ensure_cells(*r, 100, err));
            r->fed.assign((size_t) used, 7);
            CHECK(st.ensure_cells(*r, used, err));
            for (size_t i = 0; i < s.state.size(); ++i) {
                size_t n = 0;
                uint8_t* b = live(*r, i, n);
                for (size_t k = 0; k < n; ++k) b[k] = (uint8_t) (k * 31 + i * 7 + (k >> 8));
                want.emplace_back(b, b + n);
            }
            CHECK(st.park(*r, err));
            CHECK(st.make_resident(*r, err));
            CHECK(same(*r));
            CHECK(st.save(*r, err));
        }
        saguaro::conv::Store st2(s, *mem, sc);
        CHECK(st2.load_dir() == 1);
        for (auto& kv : st2.records()) {
            saguaro::conv::Record& r = *kv;
            CHECK(st2.make_resident(r, err));
            CHECK((int64_t) r.fed.size() == used);
            CHECK(same(r));
        }
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("ds4_pack_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
