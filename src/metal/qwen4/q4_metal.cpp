// saguaro-qwen4-metal: Qwen4 (arch qwen4exp) on Apple Metal, first cut.
//
// The model runs through libllama from its own, newer llama.cpp build (qwen4exp is not in the shared ggml pin); this
// program adds Saguaro's engine protocol on top: the q36 runtime driver's --serve lines (serve/qfn_engine.py drives it):
//   in : GEN <max_new> [key=value ...] <id,id,...>    one request on the control lines (T lines, then DONE)
//        BGEN <slot> <max_new> [keys] <ids>          with --batch N: the prompt read into that slot, its first token as T,
//                                                    DONE, BADM <slot> 0|1, then BT <slot> <id> per window until BDONE
//        STOP | PAUSE (the same cut) | BSTOP <slot> | BYIELD ... | QUIT
//        GENI / BGENI ... <file> <ids>               --vision: as GEN / BGEN, the prompt's <|image_pad|> runs read from
//                                                    vision-qfn's rows in <file> (img_keys=: the server's picture keys)
//        SAVE <path> | RESTORE <path>                 a conversation to / from a file (q4_saves.hpp), between requests
//   out: INFO batch_slots=N slot_cache=1, READY <ctx> stop pause keepread, PP, RDONE, T, DONE, BT, BDONE, BADM, ERR, RESUME,
//        SAVED / RESTORED <tokens> <bytes> <ms>, SERR <kind> 0 <why>, INFO ctx_source= / sess_event= (q36's), NOTE
// Conversations outlive their session: a displaced one parks in RAM (--conversation-cache-mib), every turn is saved to
// --session-dir, and a prompt read stops at its last <|im_start|> to keep a restore point (the next turn goes on there).
// --mtp N (the model file's MTP block, blk.40) or --mtp <MTP GGUF>: a request decoding alone drafts N tokens a step with
// llama.cpp's MTP draft context and verifies them in one window (greedy: the same text as without; sampled: one draw a
// row, in order); DONE's fields 6 / 7 are the drafts accepted / offered.  Batch slots (BGEN) decode one token a window.
// Memory plan (unified memory): everything on the GPU but the per-layer token table (mmapped, read a few rows a token)
// and the routed experts of the last layers that do not fit the Metal working set (computed on the CPU from the mmap).
// The K/V grows by steps (32K, 64K, ... --max-context; Builder): a step whose K/V needs the experts' room loads the model
// again with fewer layers' experts on the GPU, the conversations carried over; --no-kv-grow makes it all at load.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "q4_saves.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
constexpr double GiB = 1024.0 * 1024.0 * 1024.0;

// ------------------------------------------------------------------------------------------------ sampling (q36's)
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

void apply_penalties(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
}

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i)
        if ((r -= p[i]) <= 0) return idx[i];
    return idx[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ the memory plan
/// The routed-expert bytes of every layer (blk.N.ffn_{gate,up,down}_exps) and the other bytes the GPU holds, from the
/// GGUF headers (all shards).
struct FilePlan {
    std::vector<double> exp_bytes;   // by trunk layer
    double other_gpu = 0, cpu_tables = 0;
    double mtp_bytes = 0;            // the MTP block (blk.<n_trunk>): loaded only to draft with
    int n_layer_file = 0, n_trunk = 40;
    // the attention layers' K/V geometry (qwen4exp: every full_attention_interval-th layer; the rest are recurrent)
    int n_attn = 10, n_head_kv = 2, d_k = 256, d_v = 256, d_idx = 256;
    /// K/V bytes per token of one sequence (the indexer's keys kept at f16)
    double kv_per_token(double elt) const { return (double) n_attn * (n_head_kv * (d_k + d_v) * elt + d_idx * 2.0); }
};

FilePlan plan_of(const std::string& first) {
    FilePlan fp;
    std::vector<std::string> files{first};
    // "<stem>-00001-of-0000K.gguf": the other shards
    std::smatch m;
    if (std::regex_search(first, m, std::regex(R"(-00001-of-(\d{5})\.gguf$)"))) {
        const int k = std::atoi(m[1].str().c_str());
        for (int i = 2; i <= k; ++i) {
            char tail[64];
            std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, k);
            files.push_back(first.substr(0, (size_t) m.position(0)) + tail);
        }
    }
    const std::regex exps(R"(^blk\.(\d+)\.ffn_(gate|up|down)_exps\.)");
    for (const std::string& f : files) {
        gguf_init_params ip{true, nullptr};
        gguf_context* g = gguf_init_from_file(f.c_str(), ip);
        if (!g) continue;
        if (f == first) {
            auto u = [&](const char* k, int dflt) {
                const int64_t id = gguf_find_key(g, k);
                return id < 0 ? dflt : (int) gguf_get_val_u32(g, id);
            };
            const int blocks = u("qwen4exp.block_count", 41) - u("qwen4exp.nextn_predict_layers", 1);
            fp.n_trunk = blocks;
            const int every = std::max(1, u("qwen4exp.full_attention_interval", 4));
            fp.n_attn = blocks / every;
            fp.n_head_kv = u("qwen4exp.attention.head_count_kv", 2);
            fp.d_k = u("qwen4exp.attention.key_length", 256);
            fp.d_v = u("qwen4exp.attention.value_length", 256);
        }
        const int64_t n = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < n; ++i) {
            const std::string name = gguf_get_tensor_name(g, i);
            const double b = (double) gguf_get_tensor_size(g, i);
            std::smatch mm;
            if (name.rfind("blk." + std::to_string(fp.n_trunk) + ".", 0) == 0) {
                fp.mtp_bytes += b;
            } else if (std::regex_search(name, mm, exps)) {
                const int l = std::atoi(mm[1].str().c_str());
                if ((int) fp.exp_bytes.size() <= l) fp.exp_bytes.resize((size_t) l + 1, 0.0);
                fp.exp_bytes[(size_t) l] += b;
            } else if (name.rfind("per_layer_token_embd", 0) == 0) {
                fp.cpu_tables += b;
            } else {
                fp.other_gpu += b;
            }
        }
        gguf_free(g);
    }
    fp.n_layer_file = (int) fp.exp_bytes.size();
    return fp;
}

// ------------------------------------------------------------------------------------------------ pictures
/// One picture of a conversation (q4s::Pic, saved with it).  Positions as llama.cpp's mtmd for Qwen4-35B-A3B (IMROPE):
/// cell i at the picture's first position p takes (t, y, x) = (p, p + i / nx, p + i % nx); the text after it continues
/// at p + max(nx, ny).
using q4s::Pic;

/// A GENI request's pictures in prompt order and their rows (n_embd floats each).
struct PicReq {
    std::vector<Pic> pics;
    std::vector<float> rows;
    std::vector<size_t> off;   // each picture's first float in rows
};

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// Reads a vision-qfn file (records of int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt order) and lays
/// the pictures over the prompt's runs of `pad` (<|image_pad|>), as q36's picture_layout.  "" or the error.  keys: the
/// server's img_keys (hex), else each picture is keyed by its rows.
std::string read_pictures(const std::string& path, const std::vector<int32_t>& ids, int n_embd, int32_t pad,
                          const std::vector<std::string>& keys, PicReq& r) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    while (ve.empty()) {
        int32_t h[5];
        const size_t got = std::fread(h, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != n_embd) {
            ve = "bad embeddings file (expected vision-qfn records of width " + std::to_string(n_embd) + ")";
            break;
        }
        const size_t off = r.rows.size(), cnt = (size_t) h[1] * (size_t) n_embd;
        r.rows.resize(off + cnt);
        if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        Pic p;
        p.n = h[1];
        p.nx = h[2];
        p.ny = h[3];
        r.pics.push_back(p);
        r.off.push_back(off);
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    size_t k = 0;
    for (int64_t i = 0; i < (int64_t) ids.size();) {
        if (ids[(size_t) i] != pad) { ++i; continue; }
        if (k >= r.pics.size()) return "the prompt has more images than the embeddings file";
        Pic& p = r.pics[k];
        for (int64_t j = 0; j < p.n; ++j)
            if (i + j >= (int64_t) ids.size() || ids[(size_t) (i + j)] != pad)
                return "image " + std::to_string(k + 1) + " has " + std::to_string((long long) p.n) +
                       " rows but fewer <|image_pad|> tokens";
        p.start = i;
        const int64_t grid[3] = {p.n, p.nx, p.ny};
        p.key = fnv1a(grid, sizeof grid);
        p.key = keys.size() == r.pics.size() ? fnv1a(keys[k].data(), keys[k].size(), p.key)
                                             : fnv1a(r.rows.data() + r.off[k], (size_t) p.n * (size_t) n_embd * 4, p.key);
        i += p.n;
        ++k;
    }
    if (k != r.pics.size()) return "the embeddings file has more images than the prompt";
    if (!ids.empty() && ids.back() == pad) return "the prompt cannot end in an image";
    return "";
}

// ------------------------------------------------------------------------------------------------ the engine
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
};

struct Sess {
    std::vector<int32_t> live;   // the tokens in this sequence's state
    bool active = false;         // a batch slot decoding
    long long used = 0;
    std::vector<q4s::Point> points;   // restore points below (or at) live.size(), ascending
    std::string file;                 // its --session-dir file ("": the next save makes a new one)
    // a cut answer's next-token logits and the token it wrote from them (not in the state): the server continues it with
    // prompt + what it kept, which can be exactly the held tokens - nothing left to read
    std::vector<float> lg;
    int32_t lg_pick = -1;
    int64_t lg_at = -1;               // valid while live.size() == lg_at
    // MTP drafting: the draft K/V holds positions < dft_n, pend_h the state rows of dft_n .. live.size() - 1 (tokens from
    // live) not decoded there yet, hlast the target's row of the last live position (the next token's state; empty: zeros)
    int64_t dft_n = 0;
    std::vector<float> pend_h, hlast;
    std::map<int64_t, std::vector<float>> hpts;   // hlast at each restore point
    std::vector<Pic> pics;   // the pictures in live, ascending (--vision)
    /// The position of cell c (its K/V position, t): the cell itself until a picture, then shifted by the pictures before.
    llama_pos pos_of(int64_t c) const {
        int64_t shift = 0;
        for (const Pic& p : pics) {
            if (c >= p.start + p.n) shift += p.npos() - p.n;
            else if (c >= p.start) return (llama_pos) (p.start + shift);
            else break;
        }
        return (llama_pos) (c + shift);
    }
    /// Cell c inside a picture (not its first cell): no cut can land there.
    bool in_pic(int64_t c) const {
        for (const Pic& p : pics)
            if (c > p.start && c < p.start + p.n) return true;
        return false;
    }
};

// ------------------------------------------------------------------------------------------------ the K/V's steps
/// The model and its contexts, made again at another context step.  On Metal a buffer's whole size counts in the GPU's
/// working set once it is resident, untouched pages too, so the K/V grows by steps (32K, 64K, ... --max-context a
/// conversation) and the experts' placement follows each step: a step whose K/V needs their room loads the model again
/// (from the page cache) with the last layers' experts on the CPU.  --no-kv-grow: the whole context at load, as before.
struct Builder {
    // the working set kept free beside the compute buffer when growing: M2 Max, UD-Q4_K_XL, prompt reads ran with 23.47 GiB
    // of buffers and compute, failed at 23.8 (kIOGPUCommandBufferCallbackErrorOutOfMemory); 24.96 - 1.4 leaves 23.56
    static constexpr double GROW_MARGIN_GIB = 1.4;
    std::string model_path, mtp_gguf, kv = "f16";
    FilePlan fp;
    bool mtp_on = false, grow = true, fixed = false;   // fixed: --gpu-expert-layers N (every step keeps it)
    int n_slots = 1, chunk = 512, threads = 8, n_draft = 0, max_ctx = 32768;
    double gfree = 0, reserve_gib = 3.0, beside_gib = 0, drafter = 0;
    bool reserve_set = false;
    std::vector<int64_t> steps;
    std::map<int64_t, int> shed;   // layers taken off a step's plan after the GPU ran out of room there (and above)
    int layers = -1;
    llama_model* dmodel = nullptr;   // --mtp <MTP GGUF>: loaded once, kept across steps
    std::vector<std::string> pats;
    std::vector<llama_model_tensor_buft_override> ov;

    double elt() const { return kv == "q8_0" ? 34.0 / 32.0 : 2.0; }
    /// GiB of K/V for n tokens a conversation, as llama.cpp lays it out (the indexer's key in the K/V type), every slot
    /// and the drafter's layer
    double kv_gib(int64_t n) const {
        double per = (double) fp.n_attn * (fp.n_head_kv * (fp.d_k + fp.d_v) + fp.d_idx) * elt();
        if (mtp_on) per += per / fp.n_attn;
        return per * (double) n * n_slots / GiB;
    }
    /// llama.cpp's Metal compute buffer at n tokens a conversation (M2 Max, Qwen4-35B-A3B: 517 MiB at 32K, 526 at 64K,
    /// 640 at 128K, 1188 at 256K; the MTP draft context's one layer beside it)
    double compute_gib(int64_t n) const {
        return std::max(0.52, 0.09 + 0.535 * (double) n / 131072.0) * (mtp_on ? 1.25 : 1.0);
    }
    /// The layers whose experts the Metal working set holds beside a context of n tokens a conversation.
    int layers_for(int64_t n) const {
        if (fixed) return layers;
        double budget;
        if (grow) {
            const double res = reserve_set ? reserve_gib : compute_gib(n) + GROW_MARGIN_GIB;
            budget = gfree - fp.other_gpu - drafter - (res + beside_gib + kv_gib(n)) * GiB;
        } else {   // (the plan before growing: the indexer's key counted at f16, a flat reserve)
            double kv_guess = fp.kv_per_token(elt()) * (double) n * n_slots;
            if (mtp_on) kv_guess += kv_guess / fp.n_attn;
            budget = gfree - fp.other_gpu - drafter - (reserve_gib + beside_gib) * GiB - kv_guess;
        }
        int k = 0;
        for (double b : fp.exp_bytes) {
            if (budget < b) break;
            budget -= b;
            ++k;
        }
        // growing: with experts left on the CPU, a prompt chunk runs their layer on the GPU (llama.cpp's op offload copies
        // one layer's experts over), so that copy needs room too
        if (grow && !reserve_set && k < fp.n_layer_file)
            while (k > 0 && budget < *std::max_element(fp.exp_bytes.begin() + k, fp.exp_bytes.end())) budget += fp.exp_bytes[(size_t) --k];
        for (const auto& [c, d] : shed)
            if (c <= n) k -= d;
        return std::max(0, k);
    }
    /// The step a context of n tokens takes (the smallest that holds it); -1 past --max-context.
    int64_t step_for(int64_t n) const {
        for (int64_t s : steps)
            if (s >= n) return s;
        return -1;
    }
    /// The step for n tokens: the largest whose placement is that of the smallest step holding n (a later step up to
    /// it moves no expert); -1 past --max-context.
    int64_t settle(int64_t n) const {
        const int64_t c0 = step_for(n);
        if (c0 < 0 || fixed) return c0;   // (a fixed placement: the smallest step, the least K/V)
        const int l0 = layers_for(c0);
        int64_t c = c0;
        for (int64_t s : steps)
            if (s > c0 && layers_for(s) == l0) c = s;
        return c;
    }
    /// The model with the experts of layers 0 .. L-1 on the GPU (the rest and the per-layer token table on the CPU).
    llama_model* load(int L) {
        layers = L;
        pats.clear();
        ov.clear();
        pats.push_back(R"(^per_layer_token_embd\.)");
        if (L < fp.n_layer_file) {
            std::string alt;
            for (int l = L; l < fp.n_layer_file; ++l) alt += (alt.empty() ? "" : "|") + std::to_string(l);
            pats.push_back(R"(^blk\.()" + alt + R"()\.ffn_(gate|up|down)_exps\.)");
        }
        for (const std::string& s : pats) ov.push_back({s.c_str(), ggml_backend_cpu_buffer_type()});
        ov.push_back({nullptr, nullptr});
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        mp.tensor_buft_overrides = ov.data();
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;   // (the per-layer token table: read on demand, lazy_mode default)
        mp.load_mtp = mtp_on && mtp_gguf.empty();
        return llama_model_load_from_file(model_path.c_str(), mp);
    }
    llama_context_params cparams(int64_t n) const {
        llama_context_params cp = llama_context_default_params();
        cp.n_seq_max = (uint32_t) n_slots;
        cp.kv_unified = false;
        cp.n_ctx = (uint32_t) n * (uint32_t) n_slots;   // (per sequence: n_ctx / n_seq_max)
        cp.n_batch = (uint32_t) std::max(chunk, n_slots);
        cp.n_ubatch = cp.n_batch;
        cp.n_threads = threads;
        cp.n_threads_batch = threads;
        cp.no_perf = true;
        if (kv == "q8_0") { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
        // drafting: the recurrent layers keep the last window's inputs, so a verify window rolls back to its kept drafts
        cp.n_rs_seq = (uint32_t) n_draft;
        return cp;
    }
};

struct Engine {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 32768, n_sess = 1, n_vocab = 0, n_batch = 512;
    Builder* B = nullptr;
    int64_t cap = 0;   // the K/V made now, tokens a conversation (a step up to n_ctx)
    std::vector<Sess> sess;
    llama_batch batch{};
    long long clock = 0;

    // --mtp: the draft context (ctx_type MTP, paired with ctx) runs the MTP block over the target's hidden rows; n_draft
    // drafts a step for a request decoding alone
    llama_context* dctx = nullptr;
    llama_batch_ext* dbatch = nullptr;
    int n_draft = 0, n_embd_h = 0;
    std::vector<float> zeros_h;

    // --vision: pictures read as vision-qfn's rows (an embedding batch a chunk), <|image_pad|> their cells' token
    bool vision = false;
    llama_batch_ext* ibatch = nullptr;
    int n_embd_inp = 0;
    int32_t pad_id = 248056;

    llama_memory_t mem() const { return llama_get_memory(ctx); }
    void clear_seq(int s) {
        llama_memory_seq_rm(mem(), s, -1, -1);
        Sess& ss = sess[(size_t) s];
        ss.live.clear();
        ss.points.clear();
        ss.file.clear();
        ss.lg.clear();
        ss.lg_at = -1;
        ss.pics.clear();
        dft_reset(s);
    }

    // ---- the draft context's view of session s
    /// Its draft K/V dropped; drafting goes on from live's end with no history (a conversation restored from a file or
    /// the RAM cache, a batch slot's): the drafts are poorer for a while, never wrong (the target verifies them).
    void dft_reset(int s) {
        if (!dctx) return;
        Sess& ss = sess[(size_t) s];
        llama_memory_seq_rm(llama_get_memory(dctx), s, -1, -1);
        ss.dft_n = (int64_t) ss.live.size();
        ss.pend_h.clear();
        ss.hlast.clear();
        ss.hpts.clear();
    }
    size_t pend_rows(const Sess& ss) const { return ss.pend_h.size() / (size_t) n_embd_h; }
    /// The target just decoded the last n tokens of live for s (batch rows 0 .. n-1): the state rows of those the draft
    /// view lacks pend (a token a draft call already put there keeps its row).
    void dft_track(int s, int n) {
        if (!dctx) return;
        Sess& ss = sess[(size_t) s];
        const int64_t start = (int64_t) ss.live.size() - n, have = ss.dft_n + (int64_t) pend_rows(ss);
        if (have < start || have > (int64_t) ss.live.size()) {
            dft_reset(s);
            return;
        }
        for (int i = (int) (have - start); i < n; ++i) {
            const float* r = i == 0 ? (ss.hlast.empty() ? zeros_h.data() : ss.hlast.data()) : llama_get_embeddings_nextn_ith(ctx, i - 1);
            ss.pend_h.insert(ss.pend_h.end(), r, r + n_embd_h);
        }
        const float* r = llama_get_embeddings_nextn_ith(ctx, n - 1);
        ss.hlast.assign(r, r + n_embd_h);
    }
    /// The pending rows of s into the draft K/V.  False: a decode failed (the draft view starts over).
    bool dft_flush(int s) {
        Sess& ss = sess[(size_t) s];
        const size_t n = pend_rows(ss);
        size_t done = 0;
        while (done < n) {
            const size_t take = std::min<size_t>((size_t) n_batch, n - done);
            llama_batch_ext_clear(dbatch);
            for (size_t i = 0; i < take; ++i) dft_add(ss, s, done + i, false);
            if (llama_process(dctx, LLAMA_PROCESS_TYPE_DECODE, dbatch) != 0) {
                dft_reset(s);
                return false;
            }
            done += take;
        }
        ss.pend_h.clear();
        ss.dft_n += (int64_t) n;
        return true;
    }
    /// Pending row i of s into the draft batch.
    void dft_add(const Sess& ss, int s, size_t i, bool out) {
        const int64_t c = ss.dft_n + (int64_t) i;
        const llama_pos p = ss.pos_of(c);
        const int idx = llama_batch_ext_add_token(dbatch, s, ss.live[(size_t) c]);
        llama_batch_ext_set_pos(dbatch, idx, &p);
        llama_batch_ext_set_embd_state(dbatch, idx, {ss.pend_h.data() + i * (size_t) n_embd_h, 1, (size_t) n_embd_h});
        llama_batch_ext_set_output_logits(dbatch, idx, out);
    }
    /// Up to D greedy drafts after x (the next token, at position live.size(), not decoded yet).  The draft K/V keeps
    /// x's row (its state is the target's); the drafts' own rows are dropped (the target's rows replace them).
    int draft(int s, int32_t x, int D, std::vector<int32_t>& out) {
        out.clear();
        Sess& ss = sess[(size_t) s];
        if (ss.dft_n + (int64_t) pend_rows(ss) != (int64_t) ss.live.size()) dft_reset(s);
        if (pend_rows(ss) + 1 > (size_t) n_batch && !dft_flush(s)) return 0;
        const int64_t Pc = (int64_t) ss.live.size();
        const llama_pos P = ss.pos_of(Pc);
        // the first call: the pending rows, then (x, hlast) at P
        llama_batch_ext_clear(dbatch);
        const size_t np = pend_rows(ss);
        for (size_t i = 0; i < np; ++i) dft_add(ss, s, i, false);
        int last = llama_batch_ext_add_token(dbatch, s, x);
        llama_batch_ext_set_pos(dbatch, last, &P);
        const std::vector<float>& h0 = ss.hlast.empty() ? zeros_h : ss.hlast;
        llama_batch_ext_set_embd_state(dbatch, last, {h0.data(), 1, (size_t) n_embd_h});
        llama_batch_ext_set_output_logits(dbatch, last, true);
        if (llama_process(dctx, LLAMA_PROCESS_TYPE_DECODE, dbatch) != 0) {
            dft_reset(s);
            return 0;
        }
        ss.pend_h.clear();
        ss.dft_n = Pc + 1;
        std::vector<float> h;
        for (int d = 0; d < D; ++d) {
            const float* lg = llama_get_logits_ith(dctx, last);
            out.push_back((int32_t) (std::max_element(lg, lg + n_vocab) - lg));
            if (d + 1 == D) break;
            const float* r = llama_get_embeddings_nextn_ith(dctx, last);
            h.assign(r, r + n_embd_h);
            llama_batch_ext_clear(dbatch);
            const llama_pos p = P + 1 + d;
            last = llama_batch_ext_add_token(dbatch, s, out.back());
            llama_batch_ext_set_pos(dbatch, last, &p);
            llama_batch_ext_set_embd_state(dbatch, last, {h.data(), 1, (size_t) n_embd_h});
            llama_batch_ext_set_output_logits(dbatch, last, true);
            if (llama_process(dctx, LLAMA_PROCESS_TYPE_DECODE, dbatch) != 0) break;
        }
        llama_memory_seq_rm(llama_get_memory(dctx), s, P + 1, -1);
        return (int) out.size();
    }
    /// After a verify window [x, d1 .. dD] at P with a drafts accepted (live already cut to P + a + 1): the accepted
    /// drafts' state rows pend (the target's rows 0 .. a-1), row a is the next token's state.
    void dft_accepted(int s, int a) {
        Sess& ss = sess[(size_t) s];
        if (ss.dft_n + a != (int64_t) ss.live.size()) {
            dft_reset(s);
            return;
        }
        ss.pend_h.clear();
        for (int i = 0; i < a; ++i) {
            const float* r = llama_get_embeddings_nextn_ith(ctx, i);
            ss.pend_h.insert(ss.pend_h.end(), r, r + n_embd_h);
        }
        const float* r = llama_get_embeddings_nextn_ith(ctx, a);
        ss.hlast.assign(r, r + n_embd_h);
    }

    /// Sequence s's state to the host: whole (K/V, indexer keys, recurrent), or the recurrent part alone (a point).
    bool get_state(int s, std::vector<uint8_t>& out, bool partial) {
        llama_synchronize(ctx);
        const llama_state_seq_flags fl = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0;
        out.resize(llama_state_seq_get_size_ext(ctx, s, fl));
        const size_t n = llama_state_seq_get_data_ext(ctx, out.data(), out.size(), s, fl);
        out.resize(n);
        return n > 0;
    }
    /// A whole state into sequence s (emptied first); the caller sets live.
    bool load_state(int s, const std::vector<uint8_t>& st) {
        llama_memory_seq_rm(mem(), s, -1, -1);
        if (llama_state_seq_set_data_ext(ctx, st.data(), st.size(), s, 0) == 0) {
            llama_memory_seq_rm(mem(), s, -1, -1);
            return false;
        }
        return true;
    }
    /// Sequence s back to its restore point at p: the recurrent state put back, the cells from p on dropped.
    bool roll_to(int s, int64_t p) {
        Sess& ss = sess[(size_t) s];
        const q4s::Point* pt = nullptr;
        for (const q4s::Point& x : ss.points)
            if (x.pos == p) pt = &x;
        if (!pt || p > (int64_t) ss.live.size()) return false;
        if (p == (int64_t) ss.live.size()) return true;
        return roll_rs(s, p, pt->rs);
    }
    /// Sequence s to p (<= live) with the recurrent state rs (also when p is live's end: a failed decode may have left
    /// the state half-written).
    bool roll_rs(int s, int64_t p, const std::vector<uint8_t>& rs) {
        Sess& ss = sess[(size_t) s];
        if (p > (int64_t) ss.live.size()) return false;
        if (ss.in_pic(p)) { clear_seq(s); return false; }   // (points sit at turn tokens: never inside a picture)
        const llama_pos pp = ss.pos_of(p);
        if (llama_state_seq_set_data_ext(ctx, rs.data(), rs.size(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
            !llama_memory_seq_rm(mem(), s, pp, -1)) {
            clear_seq(s);
            return false;
        }
        dft_roll(s, p);   // (before live and pics change: its K/V cut at p's position)
        ss.live.resize((size_t) p);
        ss.pics.erase(std::remove_if(ss.pics.begin(), ss.pics.end(), [&](const Pic& x) { return x.start >= p; }), ss.pics.end());
        ss.points.erase(std::remove_if(ss.points.begin(), ss.points.end(), [&](const q4s::Point& x) { return x.pos > p; }),
                        ss.points.end());
        ss.lg.clear();
        ss.lg_at = -1;
        return true;
    }
    /// After a failed decode and recover(): session s back to its highest restore point at or below live (or `extra`, one
    /// the caller kept), its state put back.  Returns live's new size (0: nothing to go back to - the session cleared).
    int64_t rollback(int s, const q4s::Point* extra = nullptr) {
        Sess& ss = sess[(size_t) s];
        const int64_t P = (int64_t) ss.live.size();
        const q4s::Point* best = nullptr;
        for (const q4s::Point& x : ss.points)
            if (x.pos > 0 && x.pos <= P && (!best || x.pos > best->pos)) best = &x;
        if (extra && extra->pos > 0 && extra->pos <= P && (!best || extra->pos > best->pos)) best = extra;
        if (!best) { clear_seq(s); return 0; }
        const int64_t p = best->pos;
        if (!roll_rs(s, p, best->rs)) { clear_seq(s); return 0; }
        dft_reset(s);
        return p;
    }
    /// After a failed decode and recover(): session s holds its live tokens again - its last restore point, the tokens
    /// after it read again (a prompt's tail and the answer so far).  False: no point below (the session cleared).
    bool repair(int s) {
        Sess& ss = sess[(size_t) s];
        const std::vector<int32_t> keep = ss.live;
        if (keep.empty()) return false;
        int64_t top = 0;   // (the tokens read again must hold no picture)
        for (const q4s::Point& x : ss.points)
            if (x.pos <= (int64_t) keep.size()) top = std::max(top, x.pos);
        for (const Pic& pc : ss.pics)
            if (pc.start + pc.n > top) { clear_seq(s); return false; }
        const int64_t p = rollback(s);
        if (p <= 0) return false;
        const int64_t n = (int64_t) keep.size() - p;
        if (n > 0 && feed(s, keep.data() + p, n, [](int64_t) { return true; }) != n) {
            clear_seq(s);
            return false;
        }
        return true;
    }
    /// The draft view of s back to p (a restore point of live): its K/V cut there, the next state the point's.
    void dft_roll(int s, int64_t p) {
        if (!dctx) return;
        Sess& ss = sess[(size_t) s];
        if (ss.dft_n > p) {
            ss.pend_h.clear();
            ss.dft_n = p;
            if (!llama_memory_seq_rm(llama_get_memory(dctx), s, ss.pos_of(p), -1)) { dft_reset(s); return; }
        } else {
            ss.pend_h.resize((size_t) (p - ss.dft_n) * (size_t) n_embd_h);
        }
        auto it = ss.hpts.find(p);
        if (it != ss.hpts.end()) ss.hlast = it->second;
        else ss.hlast.clear();
        ss.hpts.erase(ss.hpts.upper_bound(p), ss.hpts.end());
    }
    /// Keep the logits the cut answer of session s wrote its last token `pick` from.
    void stash(int s, const float* row, int32_t pick) {
        Sess& ss = sess[(size_t) s];
        ss.lg.assign(row, row + n_vocab);
        ss.lg_pick = pick;
        ss.lg_at = (int64_t) ss.live.size();
    }

    /// Feed `n` tokens to sequence s from cell live.size(), the logits of the last one kept (row 0 of the next read
    /// of logits_last()).  each(done) after every chunk: false stops (never inside a picture).  pr: the request's
    /// pictures, whose cells are read from their rows.  Returns the tokens fed, -1 on a decode failure.
    int64_t feed(int s, const int32_t* t, int64_t n, const std::function<bool(int64_t)>& each, const PicReq* pr = nullptr) {
        int64_t done = 0;
        Sess& ss = sess[(size_t) s];
        while (done < n) {
            const int64_t c0 = (int64_t) ss.live.size();
            int64_t next = INT64_MAX;   // the next picture's first cell
            if (pr) {
                for (size_t k = 0; k < pr->pics.size(); ++k) {
                    const Pic& q = pr->pics[k];
                    if (q.start + q.n <= c0) continue;
                    if (q.start > c0) { next = q.start; break; }
                    if (q.start != c0 || done + q.n > n) return -1;   // (a read never starts or stops inside a picture)
                    const llama_pos p0 = ss.pos_of(c0);
                    const float* rows = pr->rows.data() + pr->off[k];
                    bool go = true;
                    for (int64_t j = 0; j < q.n;) {
                        const int take = (int) std::min<int64_t>(n_batch, q.n - j);
                        llama_batch_ext_clear(ibatch);
                        for (int i = 0; i < take; ++i) {
                            const int64_t r = j + i;
                            const int idx = llama_batch_ext_add_embd(ibatch, s, {rows + r * n_embd_inp, 1, (size_t) n_embd_inp});
                            const llama_pos ps[4] = {p0, p0 + (llama_pos) (r / q.nx), p0 + (llama_pos) (r % q.nx), 0};
                            if (idx < 0 || !llama_batch_ext_set_pos(ibatch, idx, ps)) return -1;
                        }
                        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, ibatch) != 0) return -1;
                        ss.live.insert(ss.live.end(), t + done, t + done + take);
                        done += take;
                        j += take;
                        if (j == q.n) {
                            ss.pics.push_back(q);
                            dft_reset(s);   // (the drafter's view starts after the picture: its cells are not text)
                        }
                        go = each(done) && go;
                    }
                    if (!go) return done;
                    break;
                }
                if ((int64_t) ss.live.size() != c0) continue;
            }
            const int take = (int) std::min<int64_t>({(int64_t) n_batch, n - done, next - c0});
            batch.n_tokens = take;
            const llama_pos p0 = ss.pos_of(c0);
            for (int i = 0; i < take; ++i) {
                batch.token[i] = t[done + i];
                batch.pos[i] = p0 + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = s;
                batch.logits[i] = (int8_t) (done + i == n - 1);
            }
            if (decode(batch) != 0) return -1;
            ss.live.insert(ss.live.end(), t + done, t + done + take);
            done += take;
            last_row = take - 1;
            if (dctx) {   // (a prompt's chunk goes into the draft K/V now; single tokens wait for the next draft call)
                dft_track(s, take);
                if (take > 1 || pend_rows(ss) >= 64) dft_flush(s);
            }
            if (!each(done)) break;
        }
        return done;
    }
    // ---- the K/V's steps (Builder)
    /// The contexts at c tokens a conversation: the target's, the drafter's (--mtp) and the batches made from them.
    bool open_contexts(int64_t c) {
        ctx = llama_init_from_model(model, B->cparams(c));
        if (!ctx) return false;
        if (B->mtp_on) {
            llama_context_params dc = B->cparams(c);
            dc.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            dc.ctx_other = ctx;
            dc.n_rs_seq = 0;
            dctx = llama_init_from_model(B->dmodel ? B->dmodel : model, dc);
            if (!dctx) { llama_free(ctx); ctx = nullptr; return false; }
            llama_set_embeddings_nextn(ctx, true, false);   // every row's hidden state (the drafter's input)
            llama_set_embeddings_nextn(dctx, true, true);
            dbatch = llama_batch_ext_init(dctx);
        }
        if (vision) ibatch = llama_batch_ext_init(ctx);
        cap = c;
        return true;
    }
    void close_contexts() {
        if (dbatch) llama_batch_ext_free(dbatch);
        if (ibatch) llama_batch_ext_free(ibatch);
        if (dctx) llama_free(dctx);
        if (ctx) llama_free(ctx);
        dbatch = ibatch = nullptr;
        dctx = nullptr;
        ctx = nullptr;
    }
    /// The K/V at step c, every held conversation carried over (its state through the host); the model loaded again
    /// when c's placement differs.  False: c could not be had (the old step is back, the conversations with it).
    bool rebuild(int64_t c) {
        const auto t0 = Clock::now();
        const int64_t old = cap;
        const int L0 = B->layers, L = B->layers_for(c);
        std::vector<std::vector<uint8_t>> st((size_t) n_sess);
        try {
            for (int s = 0; s < n_sess; ++s)
                if (!sess[(size_t) s].live.empty() && !get_state(s, st[(size_t) s], false)) return false;
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "saguaro-qwen4-metal: no RAM to carry the conversations to another K/V step\n");
            return false;
        }
        close_contexts();
        auto reload = [&](int l) {
            if (l == B->layers && model) return true;
            llama_model_free(model);
            model = B->load(l);
            return model != nullptr;
        };
        bool ok = reload(L) && open_contexts(c);
        if (!ok) {
            close_contexts();
            if (!reload(L0) || !open_contexts(old)) {
                std::fprintf(stderr, "saguaro-qwen4-metal: the K/V step %lld failed and the old one (%lld) could not be made "
                             "again; the engine stops\n", (long long) c, (long long) old);
                std::fflush(stderr);
                std::_Exit(1);
            }
        }
        vocab = llama_model_get_vocab(model);
        for (int s = 0; s < n_sess; ++s) {
            if (st[(size_t) s].empty()) continue;
            if (!load_state(s, st[(size_t) s])) {
                std::fprintf(stderr, "saguaro-qwen4-metal: session %d's conversation did not fit the new K/V; dropped\n", s);
                clear_seq(s);
            } else {
                dft_reset(s);   // (the draft K/V starts over: poorer drafts for a while, never wrong)
            }
        }
        std::fprintf(stderr, "saguaro-qwen4-metal: K/V %s %lld -> %lld tokens a conversation (%.1f GiB), the experts of %d "
                     "of %d layers on the GPU, in %.1f s\n", !ok ? "could not change:" : c > old ? "grew" : c < old ? "shrank" : "made again at",
                     (long long) old, (long long) (ok ? c : old), B->kv_gib(ok ? c : old), B->layers, B->fp.n_layer_file,
                     ms_since(t0) / 1000.0);
        if (ok) {
            std::printf("NOTE context %s %lldK tokens, the experts of %d of %d layers on the GPU (%.1f s)\n",
                        c > old ? "grew to" : c < old ? "shrank to" : "made again at", (long long) (c / 1024), B->layers, B->fp.n_layer_file,
                        ms_since(t0) / 1000.0);
            std::fflush(stdout);
        }
        return ok;
    }
    /// After a failed decode (a Metal command buffer out of memory leaves the backend unusable): the contexts made
    /// again at this step, growing on with the experts of one more layer on the CPU from here up (fixed: the same).
    void recover() {
        if (B->grow && !B->fixed && B->layers_for(cap) > 0 && !std::exchange(no_shed, false)) {
            ++B->shed[cap];
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode failed at %lld tokens a conversation (the GPU's working set "
                         "full?): one more layer's experts go to the CPU from this step up\n", (long long) cap);
            std::printf("NOTE the GPU ran out of room: the experts of one more layer moved to the CPU\n");
            std::fflush(stdout);
        }
        if (!rebuild(cap)) std::fprintf(stderr, "saguaro-qwen4-metal: the contexts could not be made again after a failure\n");
    }
    /// Room for n tokens in a conversation (a step up when needed).  False: past --max-context, or the step failed.
    bool room(int64_t n) {
        note_need(n);
        if (n <= cap) return true;
        const int64_t c = B->settle(n);
        return c > 0 && rebuild(c);
    }
    // the K/V step's hysteresis: the needs of the last shrink_idle_s seconds (SAGUARO_Q4M_KV_SHRINK_S) and the parked
    // conversations' (parked_need) keep a bigger step - a shrink and the grow after it stop every conversation 2-4 s
    double shrink_idle_s = 180.0;
    Clock::time_point kept_said{};
    std::deque<std::pair<Clock::time_point, int64_t>> needs;
    std::function<int64_t()> parked_need;
    void note_need(int64_t n) {
        const auto now = Clock::now();
        auto age = [&](Clock::time_point t) { return std::chrono::duration<double>(now - t).count(); };
        while (!needs.empty() && age(needs.front().first) > shrink_idle_s) needs.pop_front();
        if (!needs.empty() && needs.back().second >= n && age(needs.back().first) < 1.0) return;
        needs.emplace_back(now, n);
    }
    int64_t recent_need() const {
        int64_t m = 0;
        const auto now = Clock::now();
        for (const auto& [t, n] : needs)
            if (std::chrono::duration<double>(now - t).count() <= shrink_idle_s) m = std::max(m, n);
        return m;
    }
    /// Before a request reads: the step that holds it (n tokens) and every held conversation; a bigger one when it must,
    /// a smaller one when that puts more experts on the GPU - only once no parked conversation and nothing of the last
    /// shrink_idle_s seconds needs the bigger step (no shrink / grow flip-flop as conversations swap through the slots).
    bool fit_request(int64_t n) {
        int64_t want = n;
        for (const Sess& ss : sess) want = std::max<int64_t>(want, (int64_t) ss.live.size() + 1);
        const int64_t c = B->settle(want);
        if (c < 0) return false;
        note_need(want);
        if (c > cap) return rebuild(c);
        if (c < cap && B->grow && !B->fixed) {
            const int64_t keep = std::max({want, recent_need(), parked_need ? parked_need() : (int64_t) 0});
            const int64_t c2 = B->settle(std::min<int64_t>(keep, n_ctx));
            if (c2 > 0 && c2 < cap && B->layers_for(c2) > B->layers) rebuild(c2);   // (a failed shrink keeps cap)
            else if (B->layers_for(c) > B->layers && std::chrono::duration<double>(Clock::now() - kept_said).count() > 60.0 &&
                     (kept_said = Clock::now(), true))
                std::fprintf(stderr, "saguaro-qwen4-metal: K/V kept at %lld tokens a conversation (a conversation of up to "
                             "%lld tokens was held or parked in the last %.0f s)\n", (long long) cap, (long long) keep,
                             shrink_idle_s);
        }
        return true;
    }

    // SAGUARO_Q4M_TEST_FAIL=R:N[:keep] (tests): the N-th decode after the R-th request line fails once (the recovery
    // paths); keep: no layer shed for it, so the answer can be compared token for token
    long long fail_req = -1, fail_n = -1, n_req = 0, n_dec = 0;
    bool fail_keep = false, no_shed = false;
    int decode(llama_batch& b) {
        if (n_req == fail_req && ++n_dec == fail_n) {
            no_shed = fail_keep;
            std::fprintf(stderr, "saguaro-qwen4-metal: SAGUARO_Q4M_TEST_FAIL: request %lld's decode %lld fails\n", n_req, n_dec);
            return -1;
        }
        return llama_decode(ctx, b);
    }
    void next_request() {
        ++n_req;
        n_dec = 0;
    }

    int last_row = 0;
    const float* row(int i) { return llama_get_logits_ith(ctx, i); }
    bool is_eos(int t) const { return llama_vocab_is_eog(vocab, t); }
};

/// MiB of RAM the host can still give (free + inactive + purgeable pages); -1 when it does not say.
long long host_free_mib() {
#if defined(__APPLE__)
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &n) != KERN_SUCCESS) return -1;
    const long long pages = (long long) vs.free_count + vs.inactive_count + vs.purgeable_count + vs.speculative_count;
    return pages * (long long) vm_page_size >> 20;
#else
    return -1;
#endif
}

/// "a 1,234-token conversation" (the server's words for its log, as serve/qfn_engine.py session_event_text).
std::string conv_words(uint64_t n) {
    std::string d = std::to_string(n), o;
    for (size_t i = 0; i < d.size(); ++i) {
        if (i && (d.size() - i) % 3 == 0) o += ',';
        o += d[i];
    }
    const std::string head = o.substr(0, o.find(','));
    const bool an = d[0] == '8' || head == "11" || head == "18";
    return std::string(an ? "an " : "a ") + o + "-token conversation";
}

/// What keeps conversations past their session (q36's argument names): the RAM cache a displaced conversation parks in,
/// the folder every turn is saved to, the restore point a prompt read stops for (its last turn token).
struct SaveOpts {
    int64_t cache_mib = -1;   // -1 (auto): from the free RAM at each park (up to 8192), 0: off
    int cache_slots = 4;
    // the RAM floor: macOS counts the mapped model's pages as used, so its free + inactive figure runs 1-2.5 GB with
    // Qwen4-35B-A3B loaded on 32 GB; 768 refused 2 parks in 3 there (every turn is on disk too: RAM is only quicker)
    int64_t cache_min_free_mib = 512, cache_min_tokens = 0;   // (shorter conversations are neither parked nor saved)
    std::string dir;
    int64_t dir_gib = 0;     // 0: no cap but the disk's free room (statvfs before each write, q4s::Folder::cap_bytes)
    int dir_files = 1024;
    double exit_s = 10.0;
    int32_t turn_token = 248045;   // <|im_start|>
    bool turn_point = true;
};

/// One GEN / BGEN line, parsed.
struct Req {
    bool adm = false, geni = false;
    int slot = -1;
    long long max_new = 0;
    Sampling smp;
    std::vector<int32_t> ids;
    PicReq pr;
};

struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false, quit = false;
    // STOP / PAUSE: the cut of the request on the control lines (PAUSE armed only while one runs)
    std::atomic<bool> stop{false}, paused{false}, ctl_req{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;

    SaveOpts o;
    std::string ident;   // the files' identity: the model file, the K/V type, the vocabulary, the state layout
    struct Parked {
        q4s::Snap snap;
        std::string file;
        uint64_t used = 0;
        std::vector<float> lg;
        int32_t lg_pick = -1;
        int64_t lg_at = -1;
        uint64_t bytes() const { return snap.bytes() + lg.size() * 4; }
    };
    std::vector<Parked> parked;
    uint64_t parked_bytes = 0, park_clock = 0, park_evictions = 0;
    std::unique_ptr<q4s::Folder> folder;

    // ---- reads beside the slots (INFO slot_admit=1): a BGEN is queued (BQ <slot> 1) and read a chunk a step, the
    // decoding slots' windows run between its chunks; BRP / BRA / BRE on the slot's own lines
    /// Where a prompt's context comes from (plan_context): kind 1 a session, 2 a parked conversation, 3 a saved one.
    struct Place {
        int kind = 0, idx = -1;
        int64_t at = 0;
        std::string fname;
    };
    /// A --session-dir file read on a worker thread (the serve loop goes on; only the state load is its own).
    struct Fetch {
        std::string name;
        q4s::Snap snap;
        std::string err;
        bool ok = false;
        double ms = 0.0;
        std::atomic<bool> done{false};
        std::thread th;
    };
    std::vector<std::shared_ptr<Fetch>> fetches;   // (joined once done)
    std::shared_ptr<Fetch> start_fetch(const std::string& name) {
        auto f = std::make_shared<Fetch>();
        f->name = name;
        Fetch* fp = f.get();
        q4s::Folder* fo = folder.get();
        const int64_t mx = E.n_ctx;
        f->th = std::thread([this, fp, fo, mx] {
            const auto t0 = Clock::now();
            fp->ok = fo->fetch(fp->name, mx, fp->snap, fp->err);
            fp->ms = ms_since(t0);
            std::lock_guard<std::mutex> lk(mu);
            fp->done.store(true);
            cv.notify_all();
        });
        fetches.push_back(f);
        return f;
    }
    void reap_fetches() {
        for (auto it = fetches.begin(); it != fetches.end();) {
            if ((*it)->done.load()) {
                if ((*it)->th.joinable()) (*it)->th.join();
                it = fetches.erase(it);
            } else {
                ++it;
            }
        }
    }
    struct Read {
        Req q;
        int s = -1;
        enum St { OPEN, FETCHING, READING, DONE } st = OPEN;
        std::shared_ptr<Fetch> fetch;   // FETCHING: its saved conversation read off the serve thread
        Place pl;
        size_t reuse = 0;
        int64_t fresh = 0, got = 0;
        const char* where = "none";
        std::vector<float> kept;   // a cut answer continued at exactly its held tokens: the logits it left
        std::vector<int64_t> stops;
        q4s::Point base;   // base_point
        bool retried = false;
        Clock::time_point t_q, t0;
        double read_ms = 0.0, wait_ms = 0.0;   // its own chunks' time; queued before it started
        int64_t left() const { return (int64_t) q.ids.size() - (int64_t) reuse - got; }
    };
    std::vector<std::unique_ptr<Read>> reads;
    bool slot_admit = false;
    // the decoding slots' share of the time while a read runs (SAGUARO_Q4M_BESIDE_SHARE); credit: their window time owed
    double share = 0.55, credit = 0.0;
    bool async_fetch = true;   // a saved conversation read on a worker thread (SAGUARO_Q4M_ASYNC_RESTORE=0: on this one)
    int window_fails = 0;   // decode windows failed in a row
    int yield_want = -1;   // BYIELD <slot> during a solo read: the part read goes to that slot at the next chunk

    bool reading(int b) const {
        for (const auto& r : reads)
            if (r->s == b && r->st != Read::DONE) return true;
        return false;
    }

    Serve(Engine& e, const SaveOpts& so, std::string id) : E(e), slots((size_t) e.n_sess), o(so), ident(std::move(id)) {
        E.parked_need = [this] {
            int64_t m = 0;
            for (const Parked& p : parked) m = std::max<int64_t>(m, (int64_t) p.snap.tokens.size() + 1);
            return m;
        };
    }

    /// MiB the RAM cache may hold now: --conversation-cache-mib N as given; auto (-1): what the host can give at this
    /// moment beside what is parked already, less the floor, up to 8192 (taken at each park, not once at load).
    int64_t park_budget_mib(long long fr) const {
        if (o.cache_mib >= 0) return o.cache_mib;
        if (fr < 0) return 2048;
        return std::max<int64_t>(0, std::min<int64_t>(8192, fr + (int64_t) (parked_bytes >> 20) - o.cache_min_free_mib));
    }

    void note_line(const std::string& s) {   // (the line driver prints NOTE lines in its log)
        std::printf("NOTE %s\n", s.c_str());
        std::fflush(stdout);
    }

    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (taken by a solo read at its next chunk)
                yield_want = it->size() > 7 ? std::atoi(it->c_str() + 7) : -1;
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One decode window: one token of every active slot, in one llama_decode.
    bool window() {
        poll_control();
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        if (act.empty()) return true;
        int64_t need = 0;
        for (int b : act) need = std::max<int64_t>(need, (int64_t) E.sess[(size_t) b].live.size() + 2);
        E.note_need(need);
        if (need > E.cap && !E.room(std::min<int64_t>(need, E.n_ctx))) {   // (no bigger step: those slots end)
            for (auto it = act.begin(); it != act.end();) {
                const int b = *it;
                if ((int64_t) E.sess[(size_t) b].live.size() + 2 <= E.cap) { ++it; continue; }
                std::printf("BDONE %d %lld length %.1f\n", b, (long long) slots[(size_t) b].produced, ms_since(slots[(size_t) b].t0));
                slots[(size_t) b].active = false;
                E.sess[(size_t) b].active = false;
                --n_active;
                save_turn(b, ("slot" + std::to_string(b)).c_str());
                it = act.erase(it);
            }
            std::fflush(stdout);
            if (act.empty()) return true;
        }
        E.batch.n_tokens = (int) act.size();
        for (size_t r = 0; r < act.size(); ++r) {
            const int b = act[r];
            E.batch.token[r] = slots[(size_t) b].x;
            E.batch.pos[r] = E.sess[(size_t) b].pos_of((int64_t) E.sess[(size_t) b].live.size());
            E.batch.n_seq_id[r] = 1;
            E.batch.seq_id[r][0] = b;
            E.batch.logits[r] = 1;
        }
        if (E.decode(E.batch) != 0) {
            // the contexts made again (one more layer's experts on the CPU), each slot's conversation put back to its
            // last restore point plus what came after; its token goes in the next window.  Twice in a row: they end
            E.recover();
            const bool again = ++window_fails <= 1;
            int kept_n = 0;
            for (int b : act) {
                if (again && E.repair(b)) { ++kept_n; continue; }
                std::printf("BDONE %d %lld cancel %.1f\n", b, (long long) slots[(size_t) b].produced,
                            ms_since(slots[(size_t) b].t0));
                slots[(size_t) b].active = false;
                E.sess[(size_t) b].active = false;
                E.clear_seq(b);
                --n_active;
            }
            std::fflush(stdout);
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode window failed: %d of %zu slots carried over and go on\n", kept_n,
                         act.size());
            return false;
        }
        window_fails = 0;
        std::vector<int> ended;
        for (size_t r = 0; r < act.size(); ++r) {
            const int b = act[r];
            Slot& sl = slots[(size_t) b];
            Sess& ss = E.sess[(size_t) b];
            ss.live.push_back(sl.x);
            int y;
            const float* src = E.row((int) r);
            if (sl.smp.needs_logits()) {
                lg.assign(src, src + E.n_vocab);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = (int) (std::max_element(src, src + E.n_vocab) - src);
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = E.is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : (int64_t) ss.live.size() + 1 >= E.n_ctx ? "length" : nullptr;
            if (fin) {
                if (std::strcmp(fin, "cancel") == 0) E.stash(b, src, y);
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
                ended.push_back(b);
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
        for (int b : ended) save_turn(b, ("slot" + std::to_string(b)).c_str());
        return true;
    }

    // ---- saved conversations
    /// The place a held conversation (tokens t, points, pictures, a cut answer's lg_at) continues ids from: its end, a
    /// restore point, or (a cut answer) exactly ids.  Its pictures must be the request's (want) up to there: past the first
    /// one that is not, only the points at or before it count.
    static int64_t place_of(const Sess& ss, const std::vector<int32_t>& ids, const std::vector<Pic>& want) {
        return q4s::place_in(ss.live, q4s::point_pos(ss.points), ss.pics, ss.lg_at, ids, want);
    }
    static int64_t place_of(const Parked& p, const std::vector<int32_t>& ids, const std::vector<Pic>& want) {
        return q4s::place_in(p.snap.tokens, q4s::point_pos(p.snap.points), p.snap.pics, p.lg_at, ids, want);
    }
    /// A --session-dir file now belongs to session s alone (the others make new files at their next save).
    void own_file(int s, const std::string& f) {
        for (int i = 0; i < E.n_sess; ++i)
            if (i != s && E.sess[(size_t) i].file == f) E.sess[(size_t) i].file.clear();
        for (Parked& p : parked)
            if (p.file == f) p.file.clear();
    }

    /// Session s's conversation to the RAM cache (when it fits the budget and the RAM floor); the oldest give way.
    void park(int s) {
        Sess& ss = E.sess[(size_t) s];
        if (o.cache_mib == 0 || ss.live.empty() || (int64_t) ss.live.size() < o.cache_min_tokens) return;
        uint64_t pb = llama_state_seq_get_size(E.ctx, s) + ss.live.size() * 4 + ss.lg.size() * 4;
        for (const q4s::Point& p : ss.points) pb += p.rs.size();
        // the free RAM now (the parked ones the oldest-first eviction below would free count as free)
        long long fr = host_free_mib();
        const uint64_t budget = (uint64_t) park_budget_mib(fr) << 20;
        if (pb > budget) {
            std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (%llu MiB is over the %llu MiB budget; %lld MiB "
                         "free now)\n", (unsigned long long) (pb >> 20), (unsigned long long) (budget >> 20), fr);
            return;
        }
        auto floor_ok = [&] { return fr < 0 || fr - (long long) (pb >> 20) >= o.cache_min_free_mib; };
        while (!parked.empty() && (parked.size() >= (size_t) std::max(1, o.cache_slots) || parked_bytes + pb > budget ||
                                   !floor_ok())) {
            size_t old = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[old].used) old = i;
            q4s::sess_note("dropped", parked[old].snap.tokens.size(), parked[old].bytes(), 0, "budget");
            if (fr >= 0) fr += (long long) (parked[old].bytes() >> 20);
            parked_bytes -= parked[old].bytes();
            parked.erase(parked.begin() + (long) old);
            ++park_evictions;
        }
        if (!floor_ok()) {
            std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (RAM floor: %lld MiB free, %lld MiB kept free)\n",
                         fr, (long long) o.cache_min_free_mib);
            return;
        }
        const auto t0 = Clock::now();
        Parked p;
        try {
            if (!E.get_state(s, p.snap.state, false)) return;
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "saguaro serve: conversation cache: no RAM for the copy; skip parking\n");
            return;
        }
        p.snap.tokens = ss.live;
        p.snap.points = ss.points;
        p.snap.pics = ss.pics;
        p.file = ss.file;
        p.used = ++park_clock;
        if (ss.lg_at == (int64_t) ss.live.size()) {
            p.lg = ss.lg;
            p.lg_pick = ss.lg_pick;
            p.lg_at = ss.lg_at;
        }
        const double ms = ms_since(t0);
        parked_bytes += p.bytes();
        std::fprintf(stderr, "saguaro serve: conversation cache: parked %zu tokens in %.1f ms; parked=%zu bytes=%llu evictions=%llu "
                     "slot=%d\n", ss.live.size(), ms, parked.size() + 1, (unsigned long long) parked_bytes,
                     (unsigned long long) park_evictions, s);
        q4s::sess_note("parked", ss.live.size(), p.bytes(), ms, "ram");
        parked.push_back(std::move(p));
    }
    /// Session s's conversation is about to be replaced: parked unless the prompt continues it.
    void displace(int s, const std::vector<int32_t>& ids, const std::vector<Pic>& want) {
        if (E.sess[(size_t) s].live.empty() || place_of(E.sess[(size_t) s], ids, want) > 0) return;
        park(s);
    }

    /// A conversation into session s, standing at `at` (its end or one of its points).
    bool load_snap(int s, q4s::Snap&& sn, int64_t at) {
        Sess& ss = E.sess[(size_t) s];
        if (!E.room((int64_t) sn.tokens.size() + 1)) return false;   // (a K/V step up first, when it is longer)
        E.clear_seq(s);
        if (!E.load_state(s, sn.state)) return false;
        ss.live = std::move(sn.tokens);
        ss.points = std::move(sn.points);
        ss.pics = std::move(sn.pics);
        E.dft_reset(s);
        if (at < (int64_t) ss.live.size() && !E.roll_to(s, at)) return false;
        return true;
    }

    /// --session-dir: session s's conversation after a request, queued for the writer (a new file, or its own again).
    void save_turn(int s, const char* why) {
        if (!folder) return;
        Sess& ss = E.sess[(size_t) s];
        if (ss.live.empty() || ((int64_t) ss.live.size() < o.cache_min_tokens && ss.file.empty())) return;
        const auto t0 = Clock::now();
        q4s::Folder::Job j;
        try {
            if (!E.get_state(s, j.snap.state, false)) return;
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "saguaro serve: session dir: no RAM to copy the conversation; not saved\n");
            return;
        }
        j.snap.tokens = ss.live;
        j.snap.points = ss.points;
        j.snap.pics = ss.pics;
        if (ss.file.empty()) ss.file = q4s::Folder::new_name();
        own_file(s, ss.file);
        j.name = ss.file;
        j.why = why;
        j.capture_ms = ms_since(t0);
        folder->push(std::move(j));
    }

    /// Where the prompt's context comes from: a session's end or restore point (a request alone moves to the session
    /// holding it), a parked conversation (kind 2), a saved one (3); kind 0: none.
    Place plan_context(int s, bool adm, const std::vector<int32_t>& ids, const std::vector<Pic>& want) {
        Place pl;
        auto offer = [&](int k, int i, int64_t a) {
            if (a > pl.at) { pl.kind = k; pl.idx = i; pl.at = a; }
        };
        for (int pass = 0; pass < 2; ++pass)   // (the request's own session first: ties go to it)
            for (int i = 0; i < E.n_sess; ++i) {
                if ((pass == 0) != (i == s) || (i != s && (adm || E.sess[(size_t) i].active))) continue;
                offer(1, i, place_of(E.sess[(size_t) i], ids, want));
            }
        for (size_t i = 0; i < parked.size(); ++i) offer(2, (int) i, place_of(parked[i], ids, want));
        if (folder) {
            int64_t a = 0;
            const std::string f = folder->best(ids, want, a);
            if (a > pl.at) { pl.kind = 3; pl.idx = 0; pl.at = a; pl.fname = f; }
        }
        return pl;
    }
    /// Prepares session s from pl (kind 3: sn, the file read in read_ms) and returns the tokens reused.
    size_t use_place(int& s, const Place& pl, const std::vector<int32_t>& ids, const std::vector<Pic>& want,
                     const char*& where, q4s::Snap* sn = nullptr, double read_ms = 0.0) {
        where = "none";
        const int kind = pl.kind, idx = pl.idx;
        const int64_t at = pl.at;
        if (kind == 0) return 0;
        const auto t0 = Clock::now();
        if (kind == 1) {
            s = idx;
            if (at < (int64_t) E.sess[(size_t) s].live.size() && !E.roll_to(s, at)) return 0;
            where = "gpu";
            return (size_t) at;
        }
        if (kind == 2) {
            if (idx < 0 || idx >= (int) parked.size()) return 0;
            Parked p = std::move(parked[(size_t) idx]);
            parked.erase(parked.begin() + idx);
            parked_bytes -= p.bytes();
            displace(s, ids, want);
            const uint64_t pb = p.snap.bytes();
            if (!load_snap(s, std::move(p.snap), at)) {
                std::fprintf(stderr, "saguaro serve: conversation cache: a parked conversation did not load; read again\n");
                return 0;
            }
            Sess& ss = E.sess[(size_t) s];
            if (p.lg_at == at) {
                ss.lg = std::move(p.lg);
                ss.lg_pick = p.lg_pick;
                ss.lg_at = p.lg_at;
            }
            ss.file = p.file;
            if (!ss.file.empty()) own_file(s, ss.file);
            const double ms = ms_since(t0);
            std::fprintf(stderr, "saguaro serve: conversation cache: restored %lld tokens (live) in %.1f ms; parked=%zu bytes=%llu; "
                         "slot=%d\n", (long long) at, ms, parked.size(), (unsigned long long) parked_bytes, s);
            q4s::sess_note("restored", (uint64_t) at, pb, ms, "ram");
            char t[64];
            std::snprintf(t, sizeof t, " (%.1f s)", ms / 1000.0);
            note_line("switched to " + conv_words((uint64_t) at) + " parked in RAM" + t);
            where = "ram";
            return (size_t) at;
        }
        q4s::Snap own;
        if (!sn) {   // (read here, on this thread)
            std::string err;
            if (!folder->fetch(pl.fname, E.n_ctx, own, err)) {
                std::fprintf(stderr, "saguaro serve: session dir: %s: %s\n", pl.fname.c_str(), err.c_str());
                return 0;
            }
            read_ms = ms_since(t0);
            sn = &own;
        }
        q4s::sess_note("read", sn->tokens.size(), sn->bytes(), read_ms, "request");
        const uint64_t total = sn->tokens.size(), sb = sn->bytes();
        const size_t npics = sn->pics.size();
        displace(s, ids, want);
        if (!load_snap(s, std::move(*sn), at)) {
            std::fprintf(stderr, "saguaro serve: session dir: %s did not load; the prompt is read again\n", pl.fname.c_str());
            return 0;
        }
        E.sess[(size_t) s].file = pl.fname;
        own_file(s, pl.fname);
        const double ms = ms_since(t0) + (sn == &own ? 0.0 : read_ms);
        std::fprintf(stderr, "saguaro serve: read back a saved conversation of %llu tokens, %zu picture(s) (continued at %lld) in "
                     "%.1f s (the file read in %.1f s)\n", (unsigned long long) total, npics, (long long) at, ms / 1000.0,
                     read_ms / 1000.0);
        q4s::sess_note("restored", (uint64_t) at, sb, ms, "disk");
        char t[64];
        std::snprintf(t, sizeof t, " (%.1f s onto the GPU)", ms / 1000.0);
        note_line("switched to " + conv_words((uint64_t) at) + " from disk" + t);
        where = "disk";
        return (size_t) at;
    }

    /// The session a request alone takes when nothing holds its context: an empty one, else the least recently used.
    int pick_session() const {
        int free_empty = -1, lru = -1;
        for (int i = 0; i < E.n_sess; ++i) {
            const Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return free_empty >= 0 ? free_empty : lru;
    }

    // ---- `SAVE <path>` / `RESTORE <path>` between requests (serve/qfn_engine.py session_file): SAVED / RESTORED
    // <tokens> <bytes> <ms>; SERR <kind> 0 <reason> - a refusal that leaves the engine in step
    void session_cmd(const std::string& line) {
        const bool save = line.rfind("SAVE", 0) == 0;
        std::string path = line.substr(save ? 4 : 7);
        while (!path.empty() && (path.front() == ' ' || path.front() == '\t')) path.erase(path.begin());
        const auto t0 = Clock::now();
        auto refuse = [&](const char* kind, std::string why) {
            for (char& c : why)
                if (c == '\n' || c == '\r') c = ' ';
            std::fprintf(stderr, "saguaro serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(), why.c_str());
            std::printf("SERR %s 0 %s\n", kind, why.c_str());
            std::fflush(stdout);
        };
        if (path.empty()) return refuse("invalid", "missing path");
        if (E.n_sess > 1) return refuse("invalid", "session files are not taken with --batch (parallel conversations)");
        const int s = 0;
        Sess& ss = E.sess[0];
        if (save) {
            if (ss.live.empty()) return refuse("invalid", "no complete session to save");
            q4s::Snap sn;
            try {
                if (!E.get_state(s, sn.state, false)) return refuse("memory", "the sequence state could not be copied");
            } catch (const std::bad_alloc&) {
                return refuse("memory", "out of memory copying the session");
            }
            sn.tokens = ss.live;
            sn.points = ss.points;
            sn.pics = ss.pics;
            uint64_t bytes = 0;
            std::string err;
            if (!q4s::write_file(path, ident, (uint32_t) E.n_ctx, sn, bytes, err)) return refuse("io", err);
            std::printf("SAVED %zu %llu %.1f\n", sn.tokens.size(), (unsigned long long) bytes, ms_since(t0));
            std::fflush(stdout);
            return;
        }
        q4s::Snap sn;
        std::string err;
        if (!q4s::read_file(path, ident, E.n_ctx, sn, err)) return refuse("invalid", err);
        if (!ss.live.empty()) park(s);
        const size_t n = sn.tokens.size();
        const uint64_t b = sn.bytes();
        if (!load_snap(s, std::move(sn), (int64_t) n)) {
            E.clear_seq(s);
            return refuse("memory", "the K/V cells for the conversation could not be had");
        }
        std::printf("RESTORED %zu %llu %.1f\n", n, (unsigned long long) b, ms_since(t0));
        std::fflush(stdout);
    }

    void err(const char* msg) {
        std::printf("ERR %s\n", msg);
        std::fflush(stdout);
    }

    /// One verify window of session s: x (decided, not decoded) and its drafts through the target at once; picks[i] is
    /// what row i chooses, kept while it equals draft i (cut: x alone kept).  Returns the drafts accepted, -1 on a failure.
    int verify(int s, int32_t x, const std::vector<int32_t>& dr, std::vector<int32_t>& picks,
               const std::function<int32_t(int)>& choose, bool cut) {
        Sess& ss = E.sess[(size_t) s];
        const int D = (int) dr.size();
        const int64_t P = (int64_t) ss.live.size();
        const llama_pos Pp = ss.pos_of(P);
        E.batch.n_tokens = D + 1;
        for (int i = 0; i <= D; ++i) {
            E.batch.token[i] = i == 0 ? x : dr[(size_t) i - 1];
            E.batch.pos[i] = Pp + i;
            E.batch.n_seq_id[i] = 1;
            E.batch.seq_id[i][0] = s;
            E.batch.logits[i] = 1;
        }
        if (E.decode(E.batch) != 0) return -1;
        ss.live.push_back(x);
        ss.live.insert(ss.live.end(), dr.begin(), dr.end());
        picks.assign((size_t) D + 1, 0);
        int a = 0;
        for (;; ++a) {
            picks[(size_t) a] = choose(a);
            if (cut || a >= D || picks[(size_t) a] != dr[(size_t) a]) break;
        }
        // the target's state back to x and the kept drafts (the recurrent part from its snapshots: --mtp's n_rs_seq)
        if (a < D && !llama_memory_seq_rm(E.mem(), s, Pp + a + 1, -1)) { ss.live.resize((size_t) P); return -1; }
        ss.live.resize((size_t) (P + a + 1));
        E.dft_accepted(s, a);
        return a;
    }

    /// A GEN / GENI / BGEN / BGENI line into q; false (ERR printed) when it is refused.
    bool parse_req(const std::string& line, Req& q) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        q.adm = adm;
        q.geni = geni;
        if (geni && !E.vision) {
            err("this engine was started without --vision");
            return false;
        }
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            err("expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>");
            return false;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? 5 : 4) + (geni ? 1 : 0);
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            slot = (int) b;
            if (e1 == p || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || reading(slot) || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return false;
            }
            p = e1;
        }
        q.slot = slot;
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<std::string> img_keys;   // the server's key of each picture (hex), in prompt order
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                img_keys.clear();
                for (const char* q = v; *q;) {
                    const char* e = std::strchr(q, ',');
                    img_keys.emplace_back(q, e ? (size_t) (e - q) : std::strlen(q));
                    q = e ? e + 1 : q + std::strlen(q);
                }
            }
        }
        std::string emb;   // GENI: the request's embeddings file (vision-qfn's records, no space in the path)
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        q.ids = parse_ids(p);
        const std::vector<int32_t>& ids = q.ids;
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) { err("bad request: max_new or the ids"); return false; }
        if ((int64_t) ids.size() + max_new > E.n_ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.n_ctx);
            std::fflush(stdout);
            return false;
        }
        for (int32_t t : ids)
            if (t < 0 || t >= E.n_vocab) { err("a token id is outside the vocabulary"); return false; }
        if (geni) {
            const std::string ve = read_pictures(emb, ids, E.n_embd_inp, E.pad_id, img_keys, q.pr);
            if (!ve.empty()) { err(ve.c_str()); return false; }
        }
        q.max_new = max_new;
        q.smp = smp;
        return true;
    }

    void request(const std::string& line) {
        Req q;
        if (!parse_req(line, q)) return;
        const bool adm = q.adm, geni = q.geni;
        const int slot = q.slot;
        const long long max_new = q.max_new;
        const Sampling smp = q.smp;
        const std::vector<int32_t>& ids = q.ids;
        PicReq& pr = q.pr;
        stop.store(false);
        paused.store(false);
        ctl_req.store(true);   // (a PAUSE arms on the request holding the control lines, until it ends)
        struct CtlDone {
            std::atomic<bool>& f;
            ~CtlDone() { f.store(false); }
        } ctl_hold{ctl_req};
        // the held state continues only where the request extends it (the recurrent state cannot step back): a
        // session's end or restore point, a parked conversation, a saved one
        int s = adm ? slot : pick_session();
        const char* where = "none";
        size_t reuse = 0;
        {
            Place pl = plan_context(s, adm, ids, pr.pics);
            std::shared_ptr<Fetch> f;
            if (pl.kind == 3 && async_fetch) {   // the file read on a worker; the decoding slots go on meanwhile
                f = start_fetch(pl.fname);
                while (!f->done.load()) {
                    poll_control();
                    if (n_active > 0) {
                        window();
                    } else {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return f->done.load(); });
                    }
                }
                if (f->th.joinable()) f->th.join();
                if (!f->ok) {
                    std::fprintf(stderr, "saguaro serve: session dir: %s: %s\n", f->name.c_str(), f->err.c_str());
                    pl.kind = 0;
                }
            }
            reuse = use_place(s, pl, ids, pr.pics, where, f && f->ok ? &f->snap : nullptr, f ? f->ms : 0.0);
            reap_fetches();
        }
        Sess& ss = E.sess[(size_t) s];
        ss.used = ++E.clock;
        if (reuse == 0) {
            displace(s, ids, pr.pics);
            E.clear_seq(s);
        }
        // the K/V step for this read (and every held conversation); with nothing to read the kept logits must stay
        if (reuse < ids.size() || !ss.lg.empty()) {
            const int64_t want = (int64_t) ids.size() + std::min<long long>(max_new, 256);
            if (!E.fit_request(std::min<int64_t>(want, E.n_ctx))) {
                std::printf("ERR the context could not grow to %lld tokens on this machine (the engine's log says why)\n",
                            (long long) want);
                if (adm) std::printf("BADM %d 0\n", slot);
                std::fflush(stdout);
                return;
            }
        }
        std::printf("INFO ctx_source=%s ctx_reused=%zu ctx_prompt=%zu\nRESUME %zu\n", where, reuse, ids.size(), reuse);
        std::fflush(stdout);
        // a cut answer continued at exactly its held tokens: the logits it left pick the next token
        std::vector<float> kept;
        if (reuse == ids.size()) kept = std::move(ss.lg);
        ss.lg.clear();
        ss.lg_at = -1;
        const auto t0 = Clock::now();
        int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false, failed = false;
        ss.active = true;   // (pick_session must not take it while its own read lets windows run)
        int64_t got = 0;
        double beside_ms = 0.0;   // the slots' windows between its chunks: not this read's time (read_ms=)
        int yielded = -1;         // BYIELD: the slot the part read went to
        yield_want = -1;
        const q4s::Point base = base_point(s, reuse);
        auto tchunk = Clock::now();
        for (bool retried = false;; retried = true) {
            // the read, stopping at the restore point (the turn boundary the next turn goes on from) to keep it
            for (const int64_t end : stops_of(ids, (int64_t) reuse)) {
                const int64_t at = (int64_t) reuse + got;
                if (end <= at) continue;
                const int64_t k = E.feed(s, ids.data() + at, end - at, [&](int64_t d) -> bool {
                    const int64_t done = got + d;
                    // new_read= / read_ms=: this request's own tokens over its own read time (the server's read tok/s)
                    std::printf("PP %lld %lld %.0f %.1f new_read=%lld read_ms=%.1f rid=0\n", (long long) done, (long long) fresh,
                                ms_since(t0), (double) done / std::max(1e-9, ms_since(t0) / 1000.0), (long long) done,
                                std::max(0.0, ms_since(t0) - beside_ms));
                    std::fflush(stdout);
                    poll_control();
                    if (n_active > 0 && done < fresh) {   // the decoding slots' share of the time (as step())
                        const auto tw = Clock::now();
                        credit = std::min(credit + std::max(ms_since(tchunk) * share / (1.0 - share), 1e-3), 4000.0);
                        while (n_active > 0 && credit > 0.0) {
                            const auto t1 = Clock::now();
                            window();
                            credit -= ms_since(t1);
                        }
                        beside_ms += ms_since(tw);
                    }
                    tchunk = Clock::now();
                    if (stop.load() && done < fresh) { cancelled = true; return false; }
                    // BYIELD <ys>: a much shorter request waits; the part read goes to slot ys and this read ends
                    const int ys = yield_want;
                    yield_want = -1;
                    if (!adm && !geni && ys >= 0 && ys < E.n_sess && done < fresh &&
                        (ys == s || (!slots[(size_t) ys].active && !E.sess[(size_t) ys].active && !reading(ys)))) {
                        yielded = ys;
                        return false;
                    }
                    if (ys >= 0)
                        std::fprintf(stderr, "saguaro serve: BYIELD %d not taken at %lld of %lld\n", ys, (long long) done,
                                     (long long) fresh);
                    return true;
                }, geni ? &pr : nullptr);
                if (k < 0) { failed = true; break; }
                got += k;
                if (at + k == end && end < (int64_t) ids.size()) keep_point(s, end);
                if (cancelled || yielded >= 0) break;
            }
            // a read the GPU ran out of room for: once more from the start, with one more layer's experts on the CPU
            if (!failed || cancelled || retried || !E.B->grow || E.B->fixed) break;
            E.recover();   // (from the last good place: a restore point or the restored context, not token 0)
            const int64_t failed_at = (int64_t) reuse + got;
            const int64_t back = E.rollback(s, base.pos > 0 ? &base : nullptr);
            kept.clear();
            if (back >= (int64_t) reuse) got = back - (int64_t) reuse;
            else { reuse = (size_t) back; got = 0; }
            fresh = (int64_t) ids.size() - (int64_t) reuse;
            failed = false;
            std::fprintf(stderr, "saguaro serve: session %d: the prompt read failed at %lld of %zu tokens; it goes on from %lld\n",
                         s, (long long) failed_at, ids.size(), (long long) back);
        }
        ss.active = false;
        const double prompt_ms = ms_since(t0);
        if (failed) {
            E.clear_seq(s);
            E.recover();
            err("the prompt read failed (llama_decode); the context may be full");
            if (adm) { std::printf("BADM %d 0\n", slot); std::fflush(stdout); }
            return;
        }
        if (fresh > 0)   // the read's exact figures (QFN's RDONE): what the server's read tok/s is booked on
            std::printf("RDONE rid=0 new=%lld ms=%.1f\n", (long long) got, std::max(0.0, prompt_ms - beside_ms));
        char label[24] = "main";
        if (adm) std::snprintf(label, sizeof label, "slot%d", slot);
        if (yielded >= 0) {   // (the server sends this prompt again as BGEN <ys>: it goes on from the part read)
            const int64_t part = (int64_t) ss.live.size();
            const bool moved = move_sess(s, yielded);
            if (moved) std::printf("YIELDED %d %lld\n", yielded, (long long) part);
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            std::fflush(stdout);
            std::fprintf(stderr, "saguaro serve: session %d: prompt read gave way at %lld of %lld tokens%s\n", s, (long long) got,
                         (long long) fresh, moved ? (" (the part read waits in slot " + std::to_string(yielded) + ")").c_str()
                                                  : "; it could not move to the slot asked for");
            if (!moved) save_turn(s, label);
            return;
        }
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            if (paused.load())
                std::fprintf(stderr, "saguaro serve: session %d: prompt read paused at %lld of %lld tokens (the conversation "
                             "keeps what it read)\n", s, (long long) got, (long long) fresh);
            save_turn(s, label);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0;
        const char* finish = "length";
        int row = E.last_row;
        const float* src = nullptr;   // the logits the last token was picked from
        auto pick = [&]() {
            src = !kept.empty() ? kept.data() : E.row(row);
            if (smp.needs_logits()) {
                lg.assign(src, src + E.n_vocab);
                return sample(lg, smp, hist, rng);
            }
            return (int) (std::max_element(src, src + E.n_vocab) - src);
        };
        int nx = pick();
        if (adm) {
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = E.is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : (int64_t) ss.live.size() + 1 >= E.n_ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            if (fin && std::strcmp(fin, "cancel") == 0) E.stash(s, src, nx);
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            if (!cont) save_turn(s, label);
            std::fprintf(stderr, "saguaro batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        // false: the answer ends here.  A STOP / PAUSE lands at the next token the state does not hold yet: the drafts a
        // step kept all go out first, so the conversation stands at the last token written (q36's rule)
        auto emit = [&](int t, bool may_stop) {
            std::printf("T %d\n", t);
            std::fflush(stdout);
            ++produced;
            hist.push_back(t);
            if (E.is_eos(t)) { finish = "stop"; return false; }
            if (produced >= max_new) return false;
            if (may_stop && stop.load()) {   // (the state stands at the last token written; its logits stay)
                finish = "cancel";
                E.stash(s, src, t);
                return false;
            }
            return true;
        };
        std::vector<int32_t> drafts, picks;
        // row i of a verify window: the token it picks, the drafts before it in the history (one draw a row, in order)
        auto choose = [&](int i) -> int32_t {
            const float* r = E.row(i);
            if (!smp.needs_logits()) return (int32_t) (std::max_element(r, r + E.n_vocab) - r);
            for (int k = 0; k < i; ++k) hist.push_back(drafts[(size_t) k]);
            lg.assign(r, r + E.n_vocab);
            const int y = sample(lg, smp, hist, rng);
            hist.resize(hist.size() - (size_t) i);
            return y;
        };
        long long offered = 0, accepted = 0, n_steps = 0;
        double t_draft = 0, t_verify = 0;   // (SAGUARO_Q4M_MTP_TIMES=1: where a drafting step's time goes)
        // a failed step (the GPU out of room): the contexts made again with one more layer's experts on the CPU, the
        // conversation carried over and put back to its last restore point plus what came after, the step again (once)
        bool again = false;
        int fixes = 0;
        auto retry = [&]() {
            if (fixes++ > 0) return false;
            E.recover();
            const bool ok = E.repair(s);
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode step failed at %zu tokens: %s\n", ss.live.size(),
                         ok ? "the conversation carried over to the new contexts, the step again" : "no restore point to go back to");
            return ok;
        };
        for (;;) {
            if (!again && !emit(nx, true)) break;
            again = false;
            if ((int64_t) ss.live.size() + 1 >= E.n_ctx) break;
            if (!E.room(std::min<int64_t>((int64_t) ss.live.size() + E.n_draft + 2, E.n_ctx))) {
                std::fprintf(stderr, "saguaro-qwen4-metal: the K/V could not grow past %lld tokens; the answer ends here\n",
                             (long long) E.cap);
                break;
            }
            if (n_active > 0) window();
            kept.clear();
            // drafting alone (batch slots decoding: one token a window, as before)
            const int D = (int) std::min<long long>({(long long) E.n_draft, max_new - produced - 1,
                                                     (long long) E.n_ctx - (long long) ss.live.size() - 2});
            const auto tq0 = Clock::now();
            if (D > 0 && n_active == 0 && E.draft(s, nx, D, drafts) > 0) {
                const auto tq1 = Clock::now();
                const int a = verify(s, nx, drafts, picks, choose, stop.load());
                t_draft += std::chrono::duration<double, std::milli>(tq1 - tq0).count();
                t_verify += ms_since(tq1);
                ++n_steps;
                if (a < 0) {
                    if (retry()) { again = true; continue; }
                    failed = true;
                    break;
                }
                offered += (long long) drafts.size();
                accepted += a;
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i], false)) ended = true;
                if (ended) break;
                nx = picks[(size_t) a];
                src = E.row(a);
                continue;
            }
            const int32_t one = nx;
            if (E.feed(s, &one, 1, [](int64_t) { return true; }) < 0) {
                if (retry()) { again = true; continue; }
                failed = true;
                break;
            }
            row = E.last_row;
            nx = pick();
        }
        if (failed) {
            E.clear_seq(s);
            E.recover();
            finish = "cancel";
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode step failed; the answer ends here\n");
        }
        if (n_steps > 0 && std::getenv("SAGUARO_Q4M_MTP_TIMES"))
            std::fprintf(stderr, "saguaro-qwen4-metal: %lld drafting steps: drafts %.2f ms, verify %.2f ms a step\n", n_steps,
                         t_draft / (double) n_steps, t_verify / (double) n_steps);
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        if (paused.load() && std::strcmp(finish, "cancel") == 0)
            std::fprintf(stderr, "saguaro serve: session %d: answer paused at %lld tokens, the conversation kept\n", s, produced);
        save_turn(s, label);   // --session-dir: the turn on disk, after the answer went out
        std::fprintf(stderr, "saguaro serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
    }

    /// A restore point at `end` of session s (a read stopped there), with the drafter's state at it.
    void keep_point(int s, int64_t end) {
        Sess& ss = E.sess[(size_t) s];
        q4s::Point pt;
        pt.pos = end;
        if (E.get_state(s, pt.rs, true)) q4s::add_point(ss.points, std::move(pt));
        if (E.dctx) {   // (the draft state at the point: what a turn continued from there drafts with)
            ss.hpts[end] = ss.hlast;
            for (auto it = ss.hpts.begin(); it != ss.hpts.end();)
                it = std::any_of(ss.points.begin(), ss.points.end(), [&](const q4s::Point& x) { return x.pos == it->first; })
                     ? std::next(it) : ss.hpts.erase(it);
        }
    }
    /// The recurrent state at `reuse` (a restored context's end) when no restore point is there: a read that fails goes
    /// on from it after recover(), not from token 0 (a 1.4 s restore was once lost to a 619 s read).
    q4s::Point base_point(int s, size_t reuse) {
        q4s::Point b;
        const Sess& ss = E.sess[(size_t) s];
        if (reuse == 0 || !E.B->grow || E.B->fixed || reuse != ss.live.size()) return b;
        for (const q4s::Point& x : ss.points)
            if (x.pos == (int64_t) reuse) return b;
        if (E.get_state(s, b.rs, true)) b.pos = (int64_t) reuse;
        return b;
    }
    /// Where a read of ids from `from` stops before its end: the turn boundary (its restore point).
    std::vector<int64_t> stops_of(const std::vector<int32_t>& ids, int64_t from) const {
        std::vector<int64_t> v;
        const int64_t tc = o.turn_point ? q4s::turn_cut(ids, from, o.turn_token) : -1;
        if (tc > from && tc < (int64_t) ids.size()) v.push_back(tc);
        v.push_back((int64_t) ids.size());
        return v;
    }
    /// Session from's conversation into session to (BYIELD: the part read waits in the slot the server reserved); what
    /// `to` held parks first.
    bool move_sess(int from, int to) {
        if (from == to) return true;
        Sess& a = E.sess[(size_t) from];
        Sess& b = E.sess[(size_t) to];
        if (b.active || a.live.empty()) return false;
        std::vector<uint8_t> st;
        try {
            if (!E.get_state(from, st, false)) return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (!b.live.empty()) park(to);
        E.clear_seq(to);
        if (!E.load_state(to, st)) return false;
        b.live = a.live;
        b.points = a.points;
        b.pics = a.pics;
        b.file = a.file;
        b.used = a.used;
        E.dft_reset(to);
        a.file.clear();
        E.clear_seq(from);
        return true;
    }

    // ---- reads beside the slots (slot_admit)
    /// BGEN: queued at once (BQ <slot> 1), its context taken now, then read a chunk a step (step()).
    void admit(const std::string& line) {
        auto r = std::make_unique<Read>();
        if (!parse_req(line, r->q)) return;
        r->s = r->q.slot;
        r->t_q = Clock::now();
        slots[(size_t) r->s].stop = false;
        std::printf("BQ %d 1\n", r->s);
        std::fflush(stdout);
        E.sess[(size_t) r->s].active = true;   // (no solo request takes the session meanwhile)
        reads.push_back(std::move(r));
        open_read(*reads.back());
    }
    /// A read that ends before its slot decodes: refused (BRE) or cancelled (BRA 0; kept= what the slot holds of it).
    void drop_read(Read& r, bool refused, const std::string& why, int64_t kept = 0) {
        E.sess[(size_t) r.s].active = false;
        r.st = Read::DONE;
        if (refused) std::printf("BRE %d %s\n", r.s, why.c_str());
        else if (kept > 0) std::printf("BRA %d 0 %s kept=%lld\n", r.s, why.c_str(), (long long) kept);
        else std::printf("BRA %d 0 %s\n", r.s, why.c_str());
        std::fflush(stdout);
    }
    void open_read(Read& r) {
        r.pl = plan_context(r.s, true, r.q.ids, r.q.pr.pics);
        if (r.pl.kind == 3 && async_fetch) {   // the file read on a worker; the slots decode meanwhile (land_read)
            r.fetch = start_fetch(r.pl.fname);
            r.st = Read::FETCHING;
            return;
        }
        int s = r.s;
        r.reuse = use_place(s, r.pl, r.q.ids, r.q.pr.pics, r.where);
        ready_read(r);
    }
    /// Its file read: the state into the slot (the only part on this thread), then on as open_read.
    void land_read(Read& r) {
        Fetch& f = *r.fetch;
        if (f.th.joinable()) f.th.join();
        int s = r.s;
        if (f.ok) {
            r.reuse = use_place(s, r.pl, r.q.ids, r.q.pr.pics, r.where, &f.snap, f.ms);
        } else {
            std::fprintf(stderr, "saguaro serve: session dir: %s: %s\n", f.name.c_str(), f.err.c_str());
            r.reuse = 0;
        }
        r.fetch.reset();
        ready_read(r);
    }
    /// Its context in place: the K/V step for it, then READING (or its first token at once: nothing to read).
    void ready_read(Read& r) {
        const std::vector<int32_t>& ids = r.q.ids;
        Sess& ss = E.sess[(size_t) r.s];
        ss.used = ++E.clock;
        if (r.reuse == 0) {
            displace(r.s, ids, r.q.pr.pics);
            E.clear_seq(r.s);
        }
        if (r.reuse < ids.size() || !ss.lg.empty()) {
            const int64_t want = (int64_t) ids.size() + std::min<long long>(r.q.max_new, 256);
            if (!E.fit_request(std::min<int64_t>(want, E.n_ctx))) {
                drop_read(r, true, "the context could not grow to " + std::to_string(want) +
                                   " tokens on this machine (the engine's log says why)");
                return;
            }
        }
        std::printf("INFO ctx_source=%s ctx_reused=%zu ctx_prompt=%zu\n", r.where, r.reuse, ids.size());
        std::fflush(stdout);
        if (r.reuse == ids.size()) r.kept = std::move(ss.lg);
        ss.lg.clear();
        ss.lg_at = -1;
        r.fresh = (int64_t) (ids.size() - r.reuse);
        r.t0 = Clock::now();
        r.wait_ms = std::chrono::duration<double, std::milli>(r.t0 - r.t_q).count();
        r.stops = stops_of(ids, (int64_t) r.reuse);
        r.base = base_point(r.s, r.reuse);
        r.st = Read::READING;
        if (r.fresh == 0) finish_read(r);
    }
    void cancel_read(Read& r) {
        const int64_t kept = r.st == Read::READING ? (int64_t) E.sess[(size_t) r.s].live.size() : 0;
        std::fprintf(stderr, "saguaro batch: slot %d: its read was cancelled at %lld of %zu tokens%s\n", r.s, (long long) kept,
                     r.q.ids.size(), kept > 0 ? " (the slot keeps them)" : "");
        r.fetch.reset();   // (a file still being read is reaped once its thread ends)
        drop_read(r, false, "cancel", kept);
        if (kept > 0) save_turn(r.s, ("slot" + std::to_string(r.s)).c_str());
    }
    /// One chunk of r (up to its next stop); returns the chunk's time.
    double step_read(Read& r) {
        Sess& ss = E.sess[(size_t) r.s];
        const std::vector<int32_t>& ids = r.q.ids;
        const int64_t at = (int64_t) r.reuse + r.got;
        int64_t end = (int64_t) ids.size();
        for (int64_t x : r.stops)
            if (x > at) { end = x; break; }
        const auto t1 = Clock::now();
        const int64_t k = E.feed(r.s, ids.data() + at, end - at, [](int64_t) { return false; }, r.q.geni ? &r.q.pr : nullptr);
        const double ms = ms_since(t1);
        r.read_ms += ms;
        if (k < 0) {
            if (!r.retried && E.B->grow && !E.B->fixed) {   // once more, one more layer's experts on the CPU, from the
                r.retried = true;                            // last good place (a restore point or the restored context)
                E.recover();
                const int64_t back = E.rollback(r.s, r.base.pos > 0 ? &r.base : nullptr);
                r.kept.clear();
                if (back >= (int64_t) r.reuse) r.got = back - (int64_t) r.reuse;
                else { r.reuse = (size_t) back; r.got = 0; }
                r.fresh = (int64_t) ids.size() - (int64_t) r.reuse;
                r.stops = stops_of(ids, (int64_t) r.reuse);
                std::fprintf(stderr, "saguaro batch: slot %d: its read failed at %lld of %zu tokens; it goes on from %lld\n", r.s,
                             (long long) at, ids.size(), (long long) back);
                return ms;
            }
            E.clear_seq(r.s);
            E.recover();
            drop_read(r, true, "the prompt read failed (llama_decode); the context may be full");
            return ms;
        }
        r.got += k;
        if (at + k == end && end < (int64_t) ids.size()) keep_point(r.s, end);
        if (r.got >= r.fresh) {
            finish_read(r);
        } else {
            const double wall = ms_since(r.t0);
            std::printf("BRP %d %lld %zu %.0f %.1f new_read=%lld read_ms=%.1f\n", r.s, (long long) ss.live.size(), ids.size(),
                        wall, 1000.0 * (double) r.got / std::max(1e-9, r.read_ms), (long long) r.got, r.read_ms);
            std::fflush(stdout);
        }
        return ms;
    }
    /// The read done (its last chunk just ran: its logits are the last decode's): the first token, then the slot decodes.
    void finish_read(Read& r) {
        const std::vector<int32_t>& ids = r.q.ids;
        const int b = r.s;
        Sess& ss = E.sess[(size_t) b];
        Slot& sl = slots[(size_t) b];
        std::mt19937_64 rng(r.q.smp.seed);
        std::vector<int32_t> hist = ids;
        const float* src = !r.kept.empty() ? r.kept.data() : E.row(E.last_row);
        int nx;
        if (r.q.smp.needs_logits()) {
            lg.assign(src, src + E.n_vocab);
            nx = sample(lg, r.q.smp, hist, rng);
        } else {
            nx = (int) (std::max_element(src, src + E.n_vocab) - src);
        }
        const double prompt_ms = ms_since(r.t0);
        std::printf("BRA %d 1 prompt=%zu reused=%zu read_ms=%.1f wait_ms=%.1f\n", b, ids.size(), r.reuse, prompt_ms, r.wait_ms);
        std::printf("BT %d %d\n", b, nx);
        hist.push_back(nx);
        const char* fin = E.is_eos(nx) ? "stop" : sl.stop ? "cancel" : r.q.max_new <= 1 ? "length"
                          : (int64_t) ss.live.size() + 1 >= E.n_ctx ? "length" : nullptr;
        r.st = Read::DONE;
        if (fin) {
            if (std::strcmp(fin, "cancel") == 0) E.stash(b, src, nx);
            std::printf("BDONE %d 1 %s 0.0\n", b, fin);
            std::fflush(stdout);
            ss.active = false;
            save_turn(b, ("slot" + std::to_string(b)).c_str());
        } else {
            sl = Slot{};
            sl.active = true;
            sl.x = nx;
            sl.produced = 1;
            sl.max_new = r.q.max_new;
            sl.smp = r.q.smp;
            sl.rng = rng;
            sl.hist = std::move(hist);
            sl.t0 = Clock::now();
            ss.active = true;
            ++n_active;
            std::fflush(stdout);
        }
        std::fprintf(stderr, "saguaro batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s; "
                     "its own chunks %.0f ms = %.1f tok/s, queued %.0f ms)%s\n", b, ids.size(), r.reuse, (long long) r.fresh,
                     prompt_ms, prompt_ms > 0 ? 1000.0 * (double) r.fresh / prompt_ms : 0.0, r.read_ms,
                     r.read_ms > 0 ? 1000.0 * (double) r.fresh / r.read_ms : 0.0, r.wait_ms, fin ? ", done at once" : "");
    }
    /// The read to step next: the one with the least left (a short read goes ahead of a long one).
    Read* next_read() {
        Read* best = nullptr;
        for (auto& r : reads)
            if (r->st == Read::READING && (!best || r->left() < best->left())) best = r.get();
        return best;
    }
    /// One step of the serve loop: a chunk of the next read, or the decoding slots' windows while their share of the
    /// time is owed (credit: a chunk's time x share / (1 - share)).
    void step() {
        for (auto& r : reads)
            if (r->st != Read::DONE && slots[(size_t) r->s].stop) cancel_read(*r);
        for (auto& r : reads)
            if (r->st == Read::FETCHING && r->fetch->done.load()) land_read(*r);
        reap_fetches();
        reads.erase(std::remove_if(reads.begin(), reads.end(), [](const std::unique_ptr<Read>& r) { return r->st == Read::DONE; }),
                    reads.end());
        Read* r = next_read();
        if (r && (n_active == 0 || credit <= 0.0)) {
            const double ms = step_read(*r);
            credit = n_active > 0 ? std::min(credit + std::max(ms * share / (1.0 - share), 1e-3), 4000.0) : 0.0;
            return;
        }
        if (n_active > 0) {
            const auto tw = Clock::now();
            window();
            credit = r ? credit - ms_since(tw) : 0.0;
        }
    }

    /// The engine's end (QUIT, or the server's pipe closed): every queued save written (up to --session-dir-exit-s).
    int finish() {
        for (auto& f : fetches)
            if (f->th.joinable()) f->th.join();
        if (folder) folder->stop(o.exit_s);
        return 0;
    }

    int run() {
        // slot_admit: a BGEN is read beside the decoding slots, a chunk a step (SAGUARO_Q4M_SLOT_ADMIT=0: the old way,
        // the read on the control lines to its end)
        const char* sa = std::getenv("SAGUARO_Q4M_SLOT_ADMIT");
        slot_admit = E.n_sess > 1 && !(sa && std::atoi(sa) == 0);
        if (const char* v = std::getenv("SAGUARO_Q4M_BESIDE_SHARE")) share = std::atof(v);
        if (const char* v = std::getenv("SAGUARO_Q4M_ASYNC_RESTORE")) async_fetch = std::atoi(v) != 0;
        share = std::max(0.0, std::min(share, 0.95));
        if (E.n_sess > 1)
            std::printf("INFO batch_slots=%d slot_cache=1%s\n", E.n_sess, slot_admit ? " slot_admit=1 slot_keepread=1" : "");
        std::printf("INFO context=%d mtp=%d turbo=0\n", E.n_ctx, E.n_draft > 0 ? 1 : 0);   // (the Monitor; no live Turbo here)
        if (!o.dir.empty()) {   // --session-dir: what the folder holds, before the first request can continue it
            folder = std::make_unique<q4s::Folder>();
            folder->dir = o.dir;
            folder->ident = ident;
            folder->ctx = (uint32_t) E.n_ctx;
            folder->max_files = (size_t) std::max(1, o.dir_files);
            if (o.dir_gib > 0) folder->max_bytes = (uint64_t) o.dir_gib << 30;
            std::string e;
            if (!folder->open(e)) {
                std::fprintf(stderr, "saguaro serve: session dir: %s: conversations are not saved\n", e.c_str());
                folder.reset();
            } else {
                std::fprintf(stderr, "saguaro serve: session dir: up to %zu files and %.1f GiB now (the disk's free room, "
                             "taken again before each write)\n", folder->max_files, (double) folder->cap_bytes(0) / GiB);
            }
        }
        if (o.cache_mib != 0)
            std::printf("INFO park_slots=%d park_mib=%lld park_free_mib=%lld\n", o.cache_slots,
                        (long long) park_budget_mib(host_free_mib()), (long long) o.cache_min_free_mib);
        // `stop`: STOP ends the request on the control lines at its next token or chunk, the conversation keeping what
        // it read or wrote; `pause`: PAUSE is that cut; `keepread`: a cut prompt read keeps what it read
        std::printf("READY %d stop pause keepread\n", E.n_ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                if (l.rfind("PAUSE", 0) == 0) {   // (nothing to cut: swallowed)
                    if (ctl_req.load()) { paused.store(true); stop.store(true); }
                    continue;
                }
                if (l.rfind("RESUME", 0) == 0) continue;
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                const bool work = n_active > 0 || next_read() != nullptr;
                auto landed = [&] {
                    for (const auto& r : reads)
                        if (r->st == Read::FETCHING && r->fetch->done.load()) return true;
                    return false;
                };
                if (!work) cv.wait(lk, [&] { return eof || !lines.empty() || landed(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (!work && !landed()) {
                    if (eof) return finish();
                    continue;
                }
            }
            if (have && !dispatch(line)) return finish();
            step();
        }
    }
    /// One line off the control lines; false: QUIT.
    bool dispatch(const std::string& line) {
        if (line.empty()) return true;
        if (line == "QUIT") return false;
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
        } else if (line.rfind("BYIELD", 0) == 0) {   // (no read on the control lines to give way)
        } else if (slot_admit && line.rfind("BGEN", 0) == 0) {
            E.next_request();
            admit(line);
        } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
            E.next_request();
            request(line);
        } else if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            session_cmd(line);
        } else if (line.rfind("PARK", 0) == 0 || line.rfind("UNPARK", 0) == 0) {
            std::printf("ERR %s: conversations park themselves in RAM when displaced (--conversation-cache-mib)\n",
                        line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
        } else if (line.rfind("VRAM", 0) == 0) {
            std::printf("ERR VRAM: this engine has no elastic expert cache\n");
            std::fflush(stdout);
        } else {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
        }
        return true;
    }
};

int g_log_level = GGML_LOG_LEVEL_INFO;
void log_cb(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_CONT || level >= g_log_level) std::fputs(text, stderr);
}

int usage() {
    std::fprintf(stderr,
                 "usage: saguaro-qwen4-metal --serve --native <model.gguf> [--max-context N] [--batch N]\n"
                 "         [--gpu-expert-layers N|auto] [--reserve-gib G] [--beside-gib G] [--threads N] [--kv f16|q8_0] [--chunk N]\n"
                 "         [--no-kv-grow]   (the whole context's K/V at load; default: it grows by steps, 32K, 64K, ...)\n"
                 "         [--session-dir DIR [--session-dir-gib G] [--session-dir-files N] [--session-dir-exit-s S]]\n"
                 "         [--conversation-cache-mib M|auto] [--conversation-cache-slots N] [--conversation-cache-min-free-mib M]\n"
                 "         [--conversation-cache-min-tokens N]\n"
                 "         [--turn-token ID] [--no-turn-point]\n"
                 "         [--mtp N|MTP.gguf [--spec N]]   (drafting: N drafts from the model file's MTP block, or the MTP GGUF's)\n"
                 "         [--vision]   (pictures: GENI requests with vision-qfn's embeddings file)\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, kv = "f16";
    int ctx = 32768, batch_n = 0, gpu_exp_layers = -1, threads = 8, chunk = 512;
    double reserve_gib = 3.0, beside_gib = 0.0;
    bool serve_mode = false, vision = false, reserve_set = false, kv_grow = true;
    SaveOpts so;
    int n_draft = 0, spec_n = -1;
    std::string mtp_gguf;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "saguaro-qwen4-metal: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--serve") serve_mode = true;
        else if (a == "--native" || a == "--model") model_path = next();
        else if (a == "--max-context") ctx = std::atoi(next().c_str());
        else if (a == "--batch") batch_n = std::atoi(next().c_str());
        else if (a == "--gpu-expert-layers") { const std::string v = next(); gpu_exp_layers = v == "auto" ? -1 : std::atoi(v.c_str()); }
        else if (a == "--reserve-gib") { reserve_gib = std::atof(next().c_str()); reserve_set = true; }
        else if (a == "--beside-gib") beside_gib = std::max(0.0, std::atof(next().c_str()));   // (the picture reader's GPU memory)
        else if (a == "--no-kv-grow") kv_grow = false;   // the whole context's K/V at load (no steps)
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--kv") kv = next();
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--session-dir") so.dir = next();
        else if (a == "--session-dir-gib") so.dir_gib = std::max<int64_t>(1, std::atoll(next().c_str()));
        else if (a == "--session-dir-files") so.dir_files = std::max(1, std::atoi(next().c_str()));
        else if (a == "--session-dir-days") next();   // (q36's; the folder here is bounded by size and count)
        else if (a == "--session-dir-exit-s") so.exit_s = std::max(0.0, std::atof(next().c_str()));
        else if (a == "--conversation-cache-mib") { const std::string v = next(); so.cache_mib = v == "auto" ? -1 : std::max<int64_t>(0, std::atoll(v.c_str())); }
        else if (a == "--conversation-cache-slots") { const std::string v = next(); so.cache_slots = v == "auto" ? 4 : std::max(1, std::atoi(v.c_str())); }
        else if (a == "--conversation-cache-min-tokens") so.cache_min_tokens = std::max<int64_t>(0, std::atoll(next().c_str()));
        else if (a == "--conversation-cache-min-free-mib") so.cache_min_free_mib = std::max<int64_t>(0, std::atoll(next().c_str()));
        else if (a == "--turn-token") so.turn_token = std::atoi(next().c_str());
        else if (a == "--no-turn-point") so.turn_point = false;
        else if (a == "--mtp") {   // N drafts from the model file's MTP block (blk.40), or the MTP GGUF's path (3 drafts)
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) n_draft = std::atoi(v.c_str());
            else { mtp_gguf = v; if (n_draft == 0) n_draft = 3; }
        }
        else if (a == "--spec") spec_n = std::atoi(next().c_str());   // drafts a step (0: the block loaded, no drafts)
        else if (a == "--vision") vision = true;   // pictures (GENI): vision-qfn's rows with the mmproj (Qwen4-35B-A3B's mmproj-F16)
        else if (a == "--verbose") g_log_level = GGML_LOG_LEVEL_DEBUG;
        else if (a == "-h" || a == "--help") return usage();
        else { std::fprintf(stderr, "saguaro-qwen4-metal: unknown argument: %s\n", a.c_str()); return usage(); }
    }
    if (!serve_mode || model_path.empty()) return usage();
    const bool mtp_on = n_draft > 0 || !mtp_gguf.empty();   // the drafter loaded (--spec 0: and idle)
    if (spec_n >= 0) n_draft = spec_n;
    if (!mtp_on) n_draft = 0;
    n_draft = std::max(0, std::min(n_draft, 8));
    if (const char* v = std::getenv("SAGUARO_Q4M_GPU_EXPERT_LAYERS")) gpu_exp_layers = std::atoi(v);
    if (const char* v = std::getenv("SAGUARO_Q4M_KV_GROW")) kv_grow = std::atoi(v) != 0;
    const char* shrink_s = std::getenv("SAGUARO_Q4M_KV_SHRINK_S");
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    // ---- the plan: how many layers' experts the Metal working set holds, at each K/V step
    Builder B;
    B.model_path = model_path;
    B.mtp_gguf = mtp_gguf;
    B.kv = kv;
    B.fp = plan_of(model_path);
    if (B.fp.n_layer_file == 0) {
        std::fprintf(stderr, "saguaro-qwen4-metal: %s: no routed experts found (not a Qwen4 MoE GGUF?)\n", model_path.c_str());
        return 1;
    }
    if (kv != "f16" && kv != "q8_0") { std::fprintf(stderr, "saguaro-qwen4-metal: --kv f16 or q8_0\n"); return 2; }
    const FilePlan& fp = B.fp;
    size_t gfree = 0, gtotal = 0;
    if (ggml_backend_dev_t gd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(gd, &gfree, &gtotal);
    const int n_slots = std::max(1, batch_n);
    B.gfree = (double) gfree;
    B.mtp_on = mtp_on;
    B.grow = kv_grow;
    B.n_slots = n_slots;
    B.chunk = chunk;
    B.threads = threads;
    B.n_draft = n_draft;
    B.max_ctx = ctx;
    B.reserve_gib = reserve_gib;
    B.reserve_set = reserve_set;
    B.beside_gib = beside_gib;
    // the MTP block's weights (the model file's, or its own GGUF)
    if (mtp_on) B.drafter = mtp_gguf.empty() ? fp.mtp_bytes : [&] { const FilePlan g = plan_of(mtp_gguf); return g.other_gpu + g.mtp_bytes; }();
    if (kv_grow)
        for (int64_t c = 32768; c < ctx; c *= 2) B.steps.push_back(c);
    B.steps.push_back(ctx);
    if (gpu_exp_layers >= 0) {
        B.fixed = true;
        B.layers = std::min(gpu_exp_layers, fp.n_layer_file);
    }
    const int64_t cap0 = B.fixed ? B.steps[0] : B.settle(1);
    const int layers0 = B.layers_for(cap0);
    std::fprintf(stderr, "saguaro-qwen4-metal: Metal working set %.1f GiB: the other weights %.1f GiB, the drafter %.1f GiB, "
                 "%s, K/V %.1f GiB at %lld tokens -> the experts of layers 0-%d on the GPU (%d of %d), the rest on the CPU\n",
                 gfree / GiB, fp.other_gpu / GiB, B.drafter / GiB,
                 (kv_grow && !reserve_set ? "compute buffer and margin " + std::to_string(B.compute_gib(cap0) + Builder::GROW_MARGIN_GIB).substr(0, 4) + " GiB"
                                          : "reserve " + std::to_string(reserve_gib).substr(0, 4) + " GiB").c_str(),
                 kv_grow ? B.kv_gib(cap0) : fp.kv_per_token(B.elt()) * (double) ctx * n_slots / GiB, (long long) cap0,
                 layers0 - 1, layers0, fp.n_layer_file);
    if (kv_grow && B.steps.size() > 1) {   // the steps and the placement each takes (the K/V grows as a conversation does)
        std::string plan;
        for (int64_t c : B.steps)
            plan += (plan.empty() ? "" : ", ") + std::to_string(c / 1024) + "K: " + std::to_string(B.layers_for(c));
        std::fprintf(stderr, "saguaro-qwen4-metal: growing K/V: starts at %lldK tokens; the GPU's expert layers by step: %s\n",
                     (long long) (cap0 / 1024), plan.c_str());
    }
    llama_model* model = B.load(layers0);
    if (!model) { std::fprintf(stderr, "saguaro-qwen4-metal: the model did not load: %s\n", model_path.c_str()); return 1; }
    if (mtp_on && !mtp_gguf.empty()) {   // --mtp: the MTP GGUF's block, loaded once (the model file's comes with the model)
        llama_model_params dp = llama_model_default_params();
        dp.n_gpu_layers = 999;
        dp.load_mtp = true;
        B.dmodel = llama_model_load_from_file(mtp_gguf.c_str(), dp);
        if (!B.dmodel) { std::fprintf(stderr, "saguaro-qwen4-metal: the MTP GGUF did not load: %s\n", mtp_gguf.c_str()); return 1; }
    }
    if (mtp_on) {
        llama_model* dm = B.dmodel ? B.dmodel : model;
        if (llama_model_n_layer_nextn(dm) < 1) {
            std::fprintf(stderr, "saguaro-qwen4-metal: --mtp: %s has no MTP block\n", mtp_gguf.empty() ? model_path.c_str() : mtp_gguf.c_str());
            return 1;
        }
        if (llama_model_n_embd_out(dm) != llama_model_n_embd_out(model)) {
            std::fprintf(stderr, "saguaro-qwen4-metal: --mtp: the MTP block's row width does not match the model's\n");
            return 1;
        }
    }

    Engine E;
    E.B = &B;
    if (shrink_s) E.shrink_idle_s = std::max(0.0, std::atof(shrink_s));
    if (const char* v = std::getenv("SAGUARO_Q4M_TEST_FAIL")) {
        std::sscanf(v, "%lld:%lld", &E.fail_req, &E.fail_n);
        E.fail_keep = std::strstr(v, ":keep") != nullptr;
    }
    E.model = model;
    E.vision = vision;
    if (!E.open_contexts(cap0)) {
        std::fprintf(stderr, "saguaro-qwen4-metal: the context (%lld tokens x %d) could not be made\n", (long long) cap0, n_slots);
        return 1;
    }
    if (n_draft > 0 && llama_n_rs_seq(E.ctx) < (uint32_t) n_draft) {
        std::fprintf(stderr, "saguaro-qwen4-metal: --mtp: this llama.cpp cannot roll the recurrent state back; no drafts\n");
        n_draft = 0;
        B.n_draft = 0;
    }
    E.vocab = llama_model_get_vocab(model);
    E.n_vocab = llama_vocab_n_tokens(E.vocab);
    E.n_ctx = ctx;
    E.n_sess = n_slots;
    E.n_batch = (int) B.cparams(cap0).n_batch;
    E.sess.resize((size_t) n_slots);
    E.batch = llama_batch_init(E.n_batch, 0, 1);
    if (vision) {
        E.n_embd_inp = llama_model_n_embd_inp(model);
        llama_token pad[4];
        const char* mark = "<|image_pad|>";
        if (llama_tokenize(E.vocab, mark, (int32_t) std::strlen(mark), pad, 4, false, true) == 1) E.pad_id = pad[0];
        std::fprintf(stderr, "saguaro-qwen4-metal: pictures on (GENI): rows of %d, <|image_pad|> %d\n", E.n_embd_inp, E.pad_id);
    }
    if (E.dctx) {
        E.n_draft = n_draft;
        E.n_embd_h = llama_model_n_embd_out(model);
        E.zeros_h.assign((size_t) E.n_embd_h, 0.f);
        std::fprintf(stderr, "saguaro-qwen4-metal: drafting: %d MTP drafts a step from %s (a request decoding alone; batch "
                     "slots decode one token a window)\n", n_draft, mtp_gguf.empty() ? "the model file's block" : mtp_gguf.c_str());
    }
    std::fprintf(stderr, "saguaro-qwen4-metal: ready: context %d, %d slot%s, K/V %s, %d CPU threads, vocab %d\n", ctx, n_slots,
                 n_slots > 1 ? "s" : "", kv.c_str(), threads, E.n_vocab);
    // the identity a saved conversation must match: the model file, the K/V type, the vocabulary, libllama's state layout
    std::string ident = q4s::model_identity(model_path);
    char tail[96];
    std::snprintf(tail, sizeof tail, " kv=%s vocab=%d state=%d", kv.c_str(), E.n_vocab, LLAMA_STATE_SEQ_VERSION);
    ident += tail;
    if (n_draft > 0) ident += " rs=" + std::to_string(n_draft);   // (the recurrent state's layout keeps n_draft inputs)
    // a SIGTERM / SIGINT to the whole process group (the server stopping, Ctrl+C) must not end the engine before the
    // server's QUIT: the turns queued for --session-dir are written then (q36's rule; SIGKILL still ends it)
    std::signal(SIGTERM, SIG_IGN);
    std::signal(SIGINT, SIG_IGN);
    Serve sv(E, so, ident);
    const int rc = sv.run();
    llama_batch_free(E.batch);
    E.close_contexts();
    if (B.dmodel) llama_model_free(B.dmodel);
    llama_model_free(E.model);
    llama_backend_free();
    std::_Exit(rc);   // (the reader thread may still sit in getline)
}
