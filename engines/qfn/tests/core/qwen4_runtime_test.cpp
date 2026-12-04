// tests/core/qwen4_runtime_test.cpp - Qwen4 on synthetic GGUFs: no model, no GPU.
//
//   * the geometry table (core/geometry_table.hpp): Flash-Next's shape -> the compiled engine (PLE or not), Qwen4-35B-A3B
//     and a dense Qwen4 (no experts, feed_forward_length) -> the runtime driver, an unlisted shape inside the runtime
//     limits -> runtime without a row, a shape outside them -> refused with the file's dims; the compiled guard as before;
//   * the layout tables on tiny Qwen4 files (MoE and dense): complete passes, a missing dense FFN tensor is named;
//   * the QSA selection as the select kernel computes it == llama.cpp's cell rule (random and tied scores, every
//     position class: dense, exact budget, partial last block);
//   * the hyper-connection mixer's identities (a zero injection is a plain residual add);
//   * pictures: the driver's layout / PLE ids / rotary positions / pooled-key positions against llama.cpp's rules written
//     out from their sources (mtmd_image_tokens_get_decoder_pos + get_n_pos, llm_graph_input_qwen4exp_ple::set_input,
//     ggml_mrope_cache_init's IMROPE, llama_memory_hybrid_idx_context::set_input_kpool's pool order and npos).
#include "gguf_fixture.hpp"

#include "strata/core/geometry_table.hpp"
#include "strata/qwen35/q4_ref.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::GeometryPath;
using strata::core::ModelGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-qwen4-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Q4 {   // a qwen4exp file's metadata values (0: the key is left out)
    uint64_t layers = 40, embd = 2048, heads = 16, heads_kv = 2, key = 256, experts = 512, used = 10, ff = 512, ff_sh = 512,
             dense_ff = 0, conv = 4, state = 128, groups = 16, v_heads = 32, interval = 4, hc = 4, hc_lr = 320,
             idx_heads = 4, idx_key = 256, top_k = 2048, ratio = 4, rot = 64, ple = 0, nextn = 0, ple_eos = 248044;
};

std::vector<fixture::Kv> metadata(const Q4& d, uint64_t vocab) {
    const std::string p = "qwen4exp.";
    std::vector<fixture::Kv> kv = {fixture::str("general.architecture", "qwen4exp"),
                                   fixture::u32(p + "block_count", d.layers + d.nextn),
                                   fixture::u32(p + "embedding_length", d.embd),
                                   fixture::u32(p + "attention.head_count", d.heads),
                                   fixture::u32(p + "attention.head_count_kv", d.heads_kv),
                                   fixture::u32(p + "attention.key_length", d.key),
                                   fixture::u32(p + "attention.value_length", d.key),
                                   fixture::u32(p + "ssm.conv_kernel", d.conv),
                                   fixture::u32(p + "ssm.state_size", d.state),
                                   fixture::u32(p + "ssm.group_count", d.groups),
                                   fixture::u32(p + "ssm.time_step_rank", d.v_heads),
                                   fixture::u32(p + "ssm.inner_size", d.state * d.v_heads),
                                   fixture::u32(p + "full_attention_interval", d.interval),
                                   fixture::u32(p + "hyper_connection.count", d.hc),
                                   fixture::u32(p + "hyper_connection.low_rank", d.hc_lr),
                                   fixture::u32(p + "attention.indexer.head_count", d.idx_heads),
                                   fixture::u32(p + "attention.indexer.key_length", d.idx_key),
                                   fixture::u32(p + "attention.indexer.top_k", d.top_k),
                                   fixture::u32(p + "rope.dimension_count", d.rot)};
    if (d.experts) {
        kv.push_back(fixture::u32(p + "expert_count", d.experts));
        kv.push_back(fixture::u32(p + "expert_used_count", d.used));
        kv.push_back(fixture::u32(p + "expert_feed_forward_length", d.ff));
        kv.push_back(fixture::u32(p + "expert_shared_feed_forward_length", d.ff_sh));
    }
    if (d.dense_ff) kv.push_back(fixture::u32(p + "feed_forward_length", d.dense_ff));
    if (d.nextn) kv.push_back(fixture::u32(p + "nextn_predict_layers", d.nextn));
    if (d.ple) {
        kv.push_back(fixture::u32s(p + "ple.layers", std::vector<uint64_t>(d.ple, 1)));
        kv.push_back(fixture::u32(p + "ple.ngram_size", 3));
        kv.push_back(fixture::u32(p + "ple.heads_per_ngram", 8));
        kv.push_back(fixture::u32(p + "ple.conv_kernel", 4));
        kv.push_back(fixture::u32(p + "embedding_length_per_layer_input", 160));
        kv.push_back(fixture::u32(p + "ple.eos_token_id", d.ple_eos));
    }
    std::vector<uint64_t> ratios;
    for (uint64_t l = 0; l < d.layers + d.nextn; ++l) ratios.push_back(l >= d.layers || l % d.interval == d.interval - 1 ? d.ratio : 0);
    kv.push_back(fixture::u32s(p + "attention.compress_ratios", ratios));
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

Q4 flash_next() {
    Q4 d;
    d.layers = 48;
    d.embd = 2560;
    d.heads = 24;
    d.v_heads = 48;
    d.ff = d.ff_sh = 640;
    d.idx_key = 128;
    d.ple = 1;
    return d;
}

struct Read {
    bool ok = false;
    std::string err;
    ModelGeometry g;
    int64_t k = 0;
    strata::core::GeometryChoice c;
};
Read read(const fs::path& dir, const Q4& d, const char* force = nullptr, uint64_t vocab = 8) {
    static int n = 0;
    const fs::path p = dir / ("q4-" + std::to_string(n++) + ".gguf");
    fixture::write(p, metadata(d, vocab), {});
    const strata::GgufFile f(p.string());
    Read r;
    r.ok = strata::core::geometry_from_gguf(f, r.g, r.k, r.err, false);
    if (r.ok) r.c = strata::core::choose_geometry(r.g, r.k, force);
    return r;
}

std::string layout_error(const fs::path& dir, const ModelGeometry& g, const Q4& d, const char* drop) {
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        if (drop && name == drop) return;
        ts.push_back({name, std::vector<uint64_t>(shape.begin(), shape.end()), 0, seed++});
    };
    for (const auto& w : strata::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    const fs::path p = dir / (std::string("tiny-") + (g.is_dense() ? "dense" : "moe") + (drop ? "-drop" : "") + ".gguf");
    fixture::write(p, metadata(d, (uint64_t) g.n_vocab), ts);
    const strata::GgufModel m({p.string()});
    std::string err;
    return strata::core::check_gguf_layout(m, g, err) ? std::string() : err;
}
}  // namespace

/// `--real SHARD`: a real file's dims, its engine path and the layout check (headers only; the day-one look at a Qwen4 GGUF).
int real_model(const std::string& any) {
    try {
        const strata::GgufModel m = strata::GgufModel::open(any);
        ModelGeometry g;
        int64_t k = 0;
        const strata::core::GeometryChoice c = strata::core::choose_geometry_for(m.meta(), g, k);
        std::printf("  %s\n  path: %s%s%s%s\n", strata::core::describe_geometry(g, k).c_str(),
                    strata::core::geometry_path_name(c.path), c.row ? std::string(" - row ").append(c.row->name).c_str() : "",
                    c.why.empty() ? "" : ": ", c.why.c_str());
        if (c.path == GeometryPath::Refused) return 1;
        std::string err;
        size_t n = 0;
        const bool ok = strata::core::check_gguf_layout(m, g, err, &n);
        std::printf("  layout: %s (%zu tensors checked)\n", ok ? "ok" : err.c_str(), n);
        return 0;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}


namespace pic {
namespace R = strata::qwen35::q4ref;
constexpr int32_t kPad = 248056;
// llama.cpp, literally: a picture of nx x ny cells at n_past -> each cell's (t, y, x); n_past advances by max(nx, ny);
// a text token at n_past -> [p, p, p] (llama_batch_allocr expands it).  Returns [cell][3] = t, y, x and the end position.
std::vector<int32_t> llama_positions(const std::vector<int32_t>& ids, const std::vector<R::PicGrid>& g, int64_t& end) {
    std::vector<int32_t> out;
    int64_t n_past = 0;
    size_t k = 0;
    for (size_t i = 0; i < ids.size();) {
        if (ids[i] != kPad) {
            out.insert(out.end(), {(int32_t) n_past, (int32_t) n_past, (int32_t) n_past});
            ++n_past;
            ++i;
            continue;
        }
        const R::PicGrid& p = g[k++];
        for (int64_t j = 0; j < p.n; ++j) {   // MTMD_POS_TYPE_MROPE: t = pos_0, x = pos_0 + i % nx, y = pos_0 + i / nx
            out.push_back((int32_t) n_past);
            out.push_back((int32_t) (n_past + j / p.nx));
            out.push_back((int32_t) (n_past + j % p.nx));
        }
        n_past += std::max(p.nx, p.ny);
        i += (size_t) p.n;
    }
    end = n_past;
    return out;
}
void run() {
    std::printf(" pictures\n");
    // two pictures (3 x 2 and 2 x 4) between text runs
    std::vector<int32_t> ids = {1, 2, 248053};
    for (int j = 0; j < 6; ++j) ids.push_back(kPad);
    ids.insert(ids.end(), {248054, 7, 248053});
    for (int j = 0; j < 8; ++j) ids.push_back(kPad);
    ids.insert(ids.end(), {248054, 9, 10, 11, 12, 13});
    const std::vector<R::PicGrid> g = {{6, 3, 2}, {8, 2, 4}};
    R::PicLayout lay;
    const std::string err = R::picture_layout(ids, kPad, g, lay);
    check(err.empty(), "layout: two pictures between text" + (err.empty() ? "" : ": " + err));
    int64_t end = 0;
    const std::vector<int32_t> ref = llama_positions(ids, g, end);
    check(lay.mrope == ref, "layout: every cell's (t, h, w) == mtmd's decoder positions (t, y, x)");
    check(lay.delta == (int32_t) (end - (int64_t) ids.size()),
          "layout: the text after the prompt continues at mtmd's n_past (cell + delta, delta " + std::to_string(lay.delta) + ")");
    bool rows = lay.start.size() == 2 && lay.start[0] == 3 && lay.start[1] == 12;
    for (size_t c = 0; c < ids.size(); ++c) {
        const int32_t want = c >= 3 && c < 9 ? (int32_t) (c - 3) : c >= 12 && c < 20 ? (int32_t) (6 + c - 12) : -1;
        rows = rows && lay.cell_row[c] == want;
    }
    check(rows, "layout: picture rows land on their <|image_pad|> cells in order, text cells take none");
    // the engine's picture map: one table over the context, every GPU's the same (a split's MTP block on the last
    // GPU reads the rows where the block runs); a chunk's forward takes its rows from the table at its first cell
    {
        const int64_t ctx = (int64_t) ids.size() + 16;
        const std::vector<int32_t> map = R::picture_map(lay.cell_row, ctx);
        bool tbl = map.size() == (size_t) ctx;
        for (size_t c = 0; c < ids.size() && tbl; ++c) tbl = tbl && map[c] == lay.cell_row[c];
        for (size_t c = ids.size(); c < (size_t) ctx; ++c) tbl = tbl && map[c] == -1;
        check(tbl, "picture map: the prompt's cell -> row over the context, -1 after (every GPU's the same table)");
        bool win = true;
        for (size_t c0 = 0; c0 < ids.size(); c0 += 5)
            for (size_t c = c0; c < std::min(c0 + (size_t) 5, ids.size()); ++c) win = win && map[c] == lay.cell_row[c];
        check(win, "picture map: a chunk's window (the table at its first cell) == the rows its cells take");
        const std::vector<int32_t> cut = R::picture_map(lay.cell_row, 4);
        check(cut.size() == 4 && cut[0] == lay.cell_row[0] && cut[3] == lay.cell_row[3],
              "picture map: a context shorter than the prompt keeps the prompt's first cells");
    }
    R::PicLayout bad;
    check(!R::picture_layout(ids, kPad, {{6, 3, 2}}, bad).empty(), "layout: more pictures in the prompt than rows -> error");
    check(!R::picture_layout(ids, kPad, {{6, 3, 2}, {8, 2, 4}, {4, 2, 2}}, bad).empty(), "layout: rows left over -> error");
    check(!R::picture_layout(ids, kPad, {{4, 2, 2}, {8, 2, 4}}, bad).empty(), "layout: a short picture run -> error");
    std::vector<int32_t> tail(ids.begin(), ids.begin() + 9);
    check(!R::picture_layout(tail, kPad, {{6, 3, 2}}, bad).empty(), "layout: a prompt ending in a picture -> error");

    // PLE: llama.cpp's tok_of (an embedding row -> ple.image_token_id) over a prompt whose picture cells carry another id
    const int32_t img = 248056, other = 5;
    std::vector<int32_t> sent = ids;
    for (size_t c = 0; c < sent.size(); ++c)
        if (lay.cell_row[c] >= 0) sent[c] = other;
    std::vector<int32_t> llama_ids = ids;   // what set_input hashes: the token, or img for an embedding row
    for (size_t c = 0; c < ids.size(); ++c)
        if (lay.cell_row[c] >= 0) llama_ids[c] = img;
    const int ngram = 3, per_gram = 2;
    const std::vector<uint64_t> mult = {1000003, 999983, 998743}, offs = {0, 100, 200, 300}, vocab = {97, 89, 83, 79};
    std::vector<int32_t> want_rows, got_rows, chunk_rows;
    R::ple_rows(llama_ids.data(), (int) llama_ids.size(), {}, ngram, per_gram, 248044, mult, offs, vocab, want_rows);
    // the driver: chunks of 5 cells, each chunk's ids fixed at its cells, the session's last tokens carried
    std::vector<int32_t> prev;
    for (size_t c0 = 0; c0 < sent.size(); c0 += 5) {
        const int T = (int) std::min<size_t>(5, sent.size() - c0);
        std::vector<int32_t> ch(sent.begin() + (long) c0, sent.begin() + (long) c0 + T);
        R::ple_picture_ids(ch.data(), T, lay.cell_row, (int64_t) c0, img);
        R::ple_rows(ch.data(), T, prev, ngram, per_gram, 248044, mult, offs, vocab, chunk_rows);
        got_rows.insert(got_rows.end(), chunk_rows.begin(), chunk_rows.end());
        prev.insert(prev.end(), ch.begin(), ch.end());
        prev.erase(prev.begin(), prev.end() - std::min<size_t>(prev.size(), ngram - 1));
    }
    check(got_rows == want_rows, "PLE: picture cells hash as ple.image_token_id, chunk by chunk == llama.cpp's rows");
    std::vector<int32_t> plain = {1, 2, 3};
    check(!R::ple_picture_ids(plain.data(), 3, lay.cell_row, 0, img) && plain[2] == 3, "PLE: text cells keep their ids");

    // IMROPE: sections 11 / 11 / 10 over the 32 rotary pairs (n_rot 64) -> stream pair % 3, the driver's rule
    const int sections[4] = {11, 11, 10, 0};
    bool imrope = true;
    for (int p = 0; p < 32; ++p) imrope = imrope && R::imrope_stream(p, sections) == p % 3;
    check(imrope, "IMROPE [11, 11, 10]: every pair of the 64 rotary dims takes stream pair % 3 (no e stream)");
    // the rotation itself: ggml's (theta per stream) == the driver's (tp[i % 3]) on a picture cell
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        const int n_rot = 64, half = 32;
        const float base = 1e7f;
        std::vector<float> v(n_rot);
        for (auto& x : v) x = U(rng);
        const int c = 15;   // a cell of the second picture
        int tp[3];
        R::rope_pos(c, &lay.mrope, lay.delta, tp);
        const int pl[4] = {ref[(size_t) c * 3], ref[(size_t) c * 3 + 1], ref[(size_t) c * 3 + 2], 0};
        float md = 0.f;
        for (int i = 0; i < half; ++i) {
            const float f = std::pow(base, -2.0f * (float) i / (float) n_rot);
            const float tg = (float) pl[R::imrope_stream(i, sections)] * f, td = (float) tp[i % 3] * f;
            const float a = v[(size_t) i], b = v[(size_t) i + half];
            md = std::max(md, std::fabs((a * std::cos(tg) - b * std::sin(tg)) - (a * std::cos(td) - b * std::sin(td))));
        }
        check(md == 0.f, "rotation of a picture cell: ggml's IMROPE == the driver's");
    }
    // text after the prompt (decode, no table): cell + delta == mtmd's position on all three streams
    bool after = true;
    for (int64_t c = (int64_t) ids.size(); c < (int64_t) ids.size() + 8; ++c) {
        int tp[3];
        R::rope_pos(c, nullptr, lay.delta, tp);
        after = after && tp[0] == end + (c - (int64_t) ids.size()) && tp[1] == tp[0] && tp[2] == tp[0];
    }
    check(after, "decode after a picture prompt: cell + delta == llama.cpp's n_past + k (t = h = w)");
    // the prompt's own text cells after the last picture: table == cell + delta (a pooled key may be rotated by either)
    bool same = true;
    for (int64_t c = 21; c < (int64_t) ids.size(); ++c) {
        int a[3], b[3];
        R::rope_pos(c, &lay.mrope, lay.delta, a);
        R::rope_pos(c, nullptr, lay.delta, b);
        same = same && a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    }
    check(same, "text cells after the last picture: the table's row == cell + delta");

    // QSA pools: llama.cpp orders a sequence's cells by (t, cell) and pools kpool of them in that order; the driver
    // pools cells b * R .. b * R + R - 1.  Equal here (t never decreases), and each pooled key's position = its first
    // member's (t, y, x) both ways.
    std::vector<int32_t> tcol;
    for (size_t c = 0; c < ids.size(); ++c) tcol.push_back(ref[c * 3]);
    const std::vector<int64_t> ord = R::llama_pool_order(tcol);
    bool order = true;
    for (size_t i = 0; i < ord.size(); ++i) order = order && ord[i] == (int64_t) i;
    check(order, "QSA pools: llama.cpp's (position, cell) order == cell order over pictures (ties keep the cell order)");
    const int Rb = 4;
    bool pool = true;
    for (size_t b = 0; (b + 1) * Rb <= ids.size(); ++b) {
        const int64_t first = ord[b * Rb];
        int tp[3];
        R::rope_pos((int64_t) (b * Rb), &lay.mrope, lay.delta, tp);
        pool = pool && tp[0] == ref[(size_t) first * 3] && tp[1] == ref[(size_t) first * 3 + 1] &&
               tp[2] == ref[(size_t) first * 3 + 2];
    }
    check(pool, "QSA pools: every pooled key rotated at its first member's (t, y, x), as set_input_kpool's npos");
}
}  // namespace pic

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("qwen4_runtime_test\n");
    TempDir d;
    {
        // the table
        check(strata::core::kGeometryRows[0].path == GeometryPath::Compiled &&
                  strata::core::compiled_geometry_mismatch(strata::core::kGeometryRows[0].g).empty(),
              "row 0 is the compiled shape");
        for (const auto& r : strata::core::kGeometryRows)
            check(strata::core::geometry_row(r.g) == &r, std::string("a row's own shape selects it: ") + r.name);
        const Read fn = read(d.path, flash_next());
        check(fn.ok && fn.c.path == GeometryPath::Compiled && fn.c.row == &strata::core::kGeometryRows[0],
              "Flash-Next's metadata -> the compiled engine, row 0" + (fn.ok ? "" : ": " + fn.err));
        Q4 nople = flash_next();
        nople.ple = 0;
        const Read np = read(d.path, nople);
        check(np.ok && np.c.path == GeometryPath::Compiled && np.g.n_ple_layers == 0,
              "a Qwen4 file of Flash-Next's size without PLE -> the compiled engine (PLE off)");
        const Read fr = read(d.path, nople, "runtime");
        check(fr.ok && fr.c.path == GeometryPath::Runtime && has(fr.c.why, "SAGUARO_QWEN4_PATH"),
              "SAGUARO_QWEN4_PATH=runtime moves it to the runtime driver");
        const Read fp = read(d.path, flash_next(), "runtime");
        check(fp.ok && fp.c.path == GeometryPath::Runtime, "... a file with PLE too (the runtime driver runs PLE)");
        // Flash-Next's size: PLE on / off x indexer 128 / 256
        for (int ple : {0, 1})
            for (uint64_t w : {128, 256}) {
                Q4 v = flash_next();
                v.ple = (uint64_t) ple;
                v.idx_key = w;
                const Read r = read(d.path, v);
                const GeometryPath want = GeometryPath::Compiled;   // both widths are compiled (round 3)
                check(r.ok && r.c.path == want && r.g.n_ple_layers == ple,
                      std::string("Flash-Next's size, PLE ") + (ple ? "on" : "off") + ", indexer " + std::to_string(w) +
                          " -> " + strata::core::geometry_path_name(want));
            }
        for (uint64_t hds : {4, 8, 16}) {
            Q4 v = flash_next();
            v.idx_key = 256;
            v.idx_heads = hds;
            const Read r = read(d.path, v);
            check(r.ok && r.c.path == GeometryPath::Compiled && (hds != 16 || (r.c.row && std::string(r.c.row->name).find("16 x 256") != std::string::npos)),
                  "Flash-Next's size, indexer " + std::to_string(hds) + " x 256 -> compiled" + (r.ok ? "" : ": " + r.err));
            fixture::write(d.path / "wide.gguf", metadata(v, 8), {});
            check(strata::check_architecture(strata::GgufFile((d.path / "wide.gguf").string())).empty(),
                  "  and the compiled engine's own guard takes it");
        }
        Q4 i12 = flash_next();
        i12.idx_heads = 12;
        const Read r12 = read(d.path, i12);
        check(r12.ok && r12.c.path == GeometryPath::Runtime, "an indexer the compiled kernels do not take (12 heads) -> runtime");
        Q4 pe = flash_next();
        pe.ple_eos = 7;
        const Read rpe = read(d.path, pe);
        check(rpe.ok && rpe.c.path == GeometryPath::Runtime && has(strata::core::compiled_geometry_mismatch(rpe.g), "ple.eos_token_id"),
              "another PLE end token -> runtime (the compiled PLE fixes it), naming the key");
        Q4 k8 = flash_next();
        k8.experts = 256;
        k8.used = 8;
        const Read r8 = read(d.path, k8);
        check(r8.ok && r8.c.path == GeometryPath::Runtime && has(strata::core::compiled_geometry_mismatch(r8.g), "expert_used_count is 8"),
              "Flash-Next's size with 256 experts top-8 -> runtime (the compiled prompt / verify paths take top-10), naming the key");
        Q4 k10 = flash_next();
        k10.experts = 256;
        const Read r10 = read(d.path, k10);
        check(r10.ok && r10.c.path == GeometryPath::Compiled, "256 experts top-10 (a pruned variant) stays compiled");
        Q4 two = flash_next();
        two.ple = 2;
        two.idx_key = 256;
        const Read tw = read(d.path, two);
        check(tw.ok && tw.c.path == GeometryPath::Refused && has(tw.c.why, "one PLE layer"), "two PLE layers -> refused");
        Q4 mtp = flash_next();
        mtp.nextn = 1;
        const Read fm = read(d.path, mtp);
        check(fm.ok && fm.g.n_layers == 48 && fm.c.path == GeometryPath::Compiled,
              "an in-file MTP block (block_count 49, compress_ratios 49 long) leaves the trunk at 48");
    }
    {
        // Qwen4-35B-A3B and the dense Qwen4
        const Read q = read(d.path, Q4{}, nullptr, 248320);
        check(q.ok && q.c.path == GeometryPath::Runtime && q.c.row && std::string(q.c.row->name) == "Qwen4-35B-A3B",
              "Qwen4-35B-A3B's metadata -> the runtime driver, its row" + (q.ok ? "" : ": " + q.err));
        check(q.g.n_embd == 2048 && q.g.n_layers == 40 && q.g.n_qsa_layers() == 10 && q.g.ssm_conv_channels == 8192 &&
                  q.g.n_expert == 512 && q.k == 10 && q.g.idx_key_dim == 256 && q.g.idx_block == 4 && q.g.idx_top_k == 2048 &&
                  q.g.n_ple_layers == 0 && q.g.n_vocab == 248320,
              "  hidden 2048, 40 layers (10 attention), conv 8192, 512 experts top-10, indexer 256 wide, block 4, budget 2048");
        fixture::write(d.path / "q35.gguf", metadata(Q4{}, 8), {});
        check(has(strata::check_architecture(strata::GgufFile((d.path / "q35.gguf").string())), "block_count = 40"),
              "  the compiled engine's guard still refuses it (its own message)");
        Q4 i16;
        i16.idx_heads = 16;
        const Read u = read(d.path, i16);
        check(u.ok && u.c.path == GeometryPath::Runtime && u.c.row == nullptr,
              "an unlisted shape inside the runtime limits (16 indexer heads) -> runtime, no row");
        Q4 dense;
        dense.experts = 0;
        dense.dense_ff = 12288;
        dense.embd = 5120;
        dense.layers = 64;
        dense.heads = 24;
        dense.heads_kv = 4;
        dense.v_heads = 48;
        dense.idx_heads = 16;
        const Read dn = read(d.path, dense);
        check(dn.ok && dn.g.is_dense() && dn.g.n_ff == 12288 && dn.k == 0 && dn.c.path == GeometryPath::Runtime,
              "a dense Qwen4 (no expert_count, feed_forward_length 12288) -> the runtime driver" + (dn.ok ? "" : ": " + dn.err));
        check(has(strata::core::compiled_geometry_mismatch(dn.g), "dense"), "  the compiled kernels say: dense");
        Q4 hd = Q4{};
        hd.key = 128;
        const Read h = read(d.path, hd);
        check(h.ok && h.c.path == GeometryPath::Refused && has(h.c.why, "attention heads of 256") && has(h.c.why, "hidden 2048"),
              "head width 128 -> refused with the file's dims: " + h.c.why.substr(0, 60) + "...");
        Q4 ple = Q4{};
        ple.ple = 1;
        const Read pl = read(d.path, ple);
        check(pl.ok && pl.c.path == GeometryPath::Runtime && pl.c.row, "Qwen4-35B-A3B with PLE -> the runtime driver, its row");
        // an irregular layer pattern
        std::vector<fixture::Kv> kv = metadata(Q4{}, 8);
        for (auto& k : kv)
            if (k.key == "qwen4exp.attention.compress_ratios") { k.arr[3] = 0; k.arr[2] = 4; }
        fixture::write(d.path / "irr.gguf", kv, {});
        ModelGeometry g;
        int64_t k = 0;
        std::string err;
        check(!strata::core::geometry_from_gguf(strata::GgufFile((d.path / "irr.gguf").string()), g, k, err, false) &&
                  has(err, "irregular"),
              "compress_ratios off the interval pattern is refused");
    }
    {
        // --print-path's line
        auto line = [&](const Q4& v, bool runtime, int& rc) {
            static int n = 0;
            const fs::path f = d.path / ("pp-" + std::to_string(n++) + ".gguf"), o = d.path / "pp.txt";
            fixture::write(f, metadata(v, 8), {});
            std::FILE* out = std::fopen(o.string().c_str(), "w");
            rc = strata::core::print_geometry_path(f.string(), runtime, out);
            std::fclose(out);
            std::FILE* in = std::fopen(o.string().c_str(), "r");
            char buf[2048] = {};
            const size_t got = std::fread(buf, 1, sizeof buf - 1, in);
            std::fclose(in);
            return std::string(buf, got);
        };
        int rc = 0;
        const std::string a = line(flash_next(), true, rc);
        check(rc == 0 && has(a, "\"path\": \"compiled\"") && has(a, "hidden 2560"), "--print-path: Flash-Next -> compiled");
        const std::string b = line(Q4{}, true, rc);
        check(rc == 0 && has(b, "\"path\": \"runtime\"") && has(b, "\"row\": \"Qwen4-35B-A3B\""), "--print-path: 35B-A3B -> runtime");
        const std::string c = line(Q4{}, false, rc);
        check(rc == 1 && has(c, "\"path\": \"refused\"") && has(c, "no runtime driver"), "--print-path: a build without the driver refuses it");
        Q4 wide = flash_next();
        wide.idx_key = 256;
        wide.idx_heads = 16;
        const std::string w = line(wide, true, rc);
        check(rc == 0 && has(w, "\"path\": \"compiled\"") && has(w, "16 x 256"),
              "--print-path: Flash-Next's size with PLE and a 16 x 256 indexer -> compiled (the setup builds its pack)");
        Q4 hd;
        hd.key = 128;
        const std::string e = line(hd, true, rc);
        check(rc == 1 && has(e, "attention heads of 256"), "--print-path: a refusal says why");
    }
    {
        // the layout tables, tiny files
        Q4 t;
        t.layers = 4;
        t.embd = 64;
        t.heads = 2;
        t.heads_kv = 1;
        t.key = 16;
        t.experts = 4;
        t.used = 2;
        t.ff = t.ff_sh = 32;
        t.state = 8;
        t.groups = 2;
        t.v_heads = 4;
        t.hc = 2;
        t.hc_lr = 8;
        t.idx_heads = 2;
        t.idx_key = 16;
        t.rot = 8;
        t.top_k = 8;
        const Read m = read(d.path, t, nullptr, 16);
        check(m.ok, "the tiny MoE file reads" + (m.ok ? "" : ": " + m.err));
        const std::string e1 = layout_error(d.path, m.g, t, nullptr);
        check(e1.empty(), "a complete tiny Qwen4 MoE file passes its layout" + (e1.empty() ? "" : ": " + e1));
        Q4 td = t;
        td.experts = 0;
        td.dense_ff = 48;
        const Read dn = read(d.path, td, nullptr, 16);
        const std::string e2 = layout_error(d.path, dn.g, td, nullptr);
        check(dn.ok && dn.g.is_dense() && e2.empty(), "a complete tiny dense Qwen4 file passes (ffn_gate / up / down)" + e2);
        const std::string e3 = layout_error(d.path, dn.g, td, "blk.2.ffn_down.weight");
        check(e3 == "missing blk.2.ffn_down.weight", "  a missing ffn_down is named: " + e3);
    }
    {
        // the QSA selection: the kernel's rule == llama.cpp's cell rule
        std::mt19937 rng(7);
        int cases = 0, same = 0;
        for (int R : {1, 2, 4, 8})
            for (int topk : {R * 1, R * 3, 16, 64}) {
                if (topk % R) continue;
                for (int n_kv = 1; n_kv <= 200; n_kv += (n_kv < 80 ? 1 : 7))
                    for (int tie = 0; tie < 2; ++tie) {
                        const int nb = n_kv / R;
                        std::vector<float> sc(nb);
                        for (float& v : sc) v = tie ? (float) (rng() % 4) : (float) (rng() % 100000) / 977.0f;
                        const auto a = strata::qwen35::q4ref::select_cells(sc, n_kv, R, topk);
                        const auto b = strata::qwen35::q4ref::llama_cells(sc, n_kv, R, topk);
                        ++cases;
                        const int want = n_kv / R <= topk / R ? n_kv : topk + n_kv % R;   // whole blocks + the tail
                        same += a == b && (int) a.size() == want;
                    }
            }
        check(same == cases, "selection: the kernel's rule matches llama.cpp master's on " + std::to_string(same) + " / " +
                                 std::to_string(cases) + " cases (dense, exact, partial block, ties)");
        std::vector<float> sc(10, 0.f);
        sc[2] = 5.f;
        const auto a = strata::qwen35::q4ref::select_cells(sc, 43, 4, 8);   // width 11: tail 3 + block 2 + 4 cells of block 0
        check(a == std::vector<int>({0, 1, 2, 3, 8, 9, 10, 11, 40, 41, 42}),
              "selection: the 3 tail cells, the best block, then the lowest of the tied blocks");
        std::vector<float> s21(21, 0.f);
        s21[2] = 5.f;
        const auto e = strata::qwen35::q4ref::select_cells(s21, 43, 2, 6);   // width 7: the tail cell, block 2, then blocks 0 and 1
        check(e == std::vector<int>({0, 1, 2, 3, 4, 5, 42}),
              "selection: R 2, budget 6: the tail, the best block, then the lowest tied ones");
        std::vector<float> s2(10, 0.f);
        s2[2] = 5.f;
        const auto f = strata::qwen35::q4ref::select_cells(s2, 43, 4, 4);   // width 7: tail 3 + 4 cells: block 2 whole
        const auto g = strata::qwen35::q4ref::select_cells(s2, 42, 4, 8);   // 2 whole blocks (2, then 0) + the 2 tail cells
        check(f == std::vector<int>({8, 9, 10, 11, 40, 41, 42}) && g == std::vector<int>({0, 1, 2, 3, 8, 9, 10, 11, 40, 41}),
              "selection: a budget of one block; whole blocks only, never a cut one (llama.cpp master's k-pool)");
    }
    {
        // the PLE rows: the window cut by an EOS or the sequence start, the session's earlier tokens carried
        const std::vector<uint64_t> mult = {3, 5, 7}, offs = {0, 100, 200, 300}, vocab = {97, 89, 83, 79};
        const int64_t eos = 9;
        std::vector<int32_t> a, b, c;
        const int32_t t1[] = {4, 6, 9, 2};
        strata::qwen35::q4ref::ple_rows(t1, 4, {}, 3, 2, eos, mult, offs, vocab, a);
        auto row = [&](int64_t c0, int64_t c1, int64_t c2, int n, int h) {
            uint64_t m = (uint64_t) c0 * 3 ^ (uint64_t) c1 * 5;
            if (n == 3) m ^= (uint64_t) c2 * 7;
            return (int32_t) (m % vocab[(size_t) h] + offs[(size_t) h]);
        };
        const bool start = a[0] == row(4, eos, 0, 2, 0) && a[2] == row(4, eos, eos, 3, 2);
        const bool mid = a[4] == row(6, 4, 0, 2, 0) && a[6] == row(6, 4, eos, 3, 2);
        const bool own_eos = a[8] == row(9, 6, 0, 2, 0) && a[10] == row(9, 6, 4, 3, 2);
        const bool after = a[12] == row(2, eos, 0, 2, 0) && a[14] == row(2, eos, eos, 3, 2);
        check(start && mid && own_eos && after, "PLE rows: the start and an EOS cut the window, the token's own EOS does not");
        const int32_t p1[] = {4, 6}, p2[] = {9, 2};
        strata::qwen35::q4ref::ple_rows(p1, 2, {}, 3, 2, eos, mult, offs, vocab, b);
        strata::qwen35::q4ref::ple_rows(p2, 2, {4, 6}, 3, 2, eos, mult, offs, vocab, c);
        b.insert(b.end(), c.begin(), c.end());
        check(a == b, "PLE rows: a prompt in two chunks gives the rows of one");
    }
    {
        // the mixer
        const int hc = 2, N = 4, lr = 3;
        std::vector<float> X = {1, 2, 3, 4, -1, 0, 1, 2}, norm(hc * N, 1.f), down(lr * hc * N, 0.f), up(hc * N * lr, 0.f),
                           inj(hc * hc * N, 0.f), w;
        const auto mixed = strata::qwen35::q4ref::hc_mix(X, hc, N, norm, down, up, inj, lr, 1e-6f, &w);
        // a zero gate is sigmoid 1/2: the mean of the normed streams, halved
        const float r0 = 1.0f / std::sqrt(30.f / 4 + 1e-6f), r1 = 1.0f / std::sqrt(6.f / 4 + 1e-6f);
        check(std::fabs(mixed[0] - 0.5f * (1 * r0 + -1 * r1) / 2) < 1e-6f, "mixer: a zero up-projection gates at one half");
        std::vector<float> Y = X;
        strata::qwen35::q4ref::hc_combine(Y, hc, N, {1, 1, 1, 1}, w);
        check(Y[0] == 2 && Y[4] == 0, "combine: a zero injection is a plain residual add on every stream");
    }
    pic::run();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
