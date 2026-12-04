// saguaro-qwen4-metal: Qwen4 (arch qwen4exp) on Apple Metal, first cut.
//
// The model runs through libllama from its own, newer llama.cpp build (qwen4exp is not in the shared ggml pin); this
// program adds Saguaro's engine protocol on top: the q36 runtime driver's --serve lines (serve/qfn_engine.py drives it):
//   in : GEN <max_new> [key=value ...] <id,id,...>    one request on the control lines (T lines, then DONE)
//        BGEN <slot> <max_new> [keys] <ids>          with --batch N: the prompt read into that slot, its first token as T,
//                                                    DONE, BADM <slot> 0|1, then BT <slot> <id> per window until BDONE
//        STOP | PAUSE (the same cut) | BSTOP <slot> | BYIELD ... | QUIT
//        SAVE <path> | RESTORE <path>                 a conversation to / from a file (q4_saves.hpp), between requests
//   out: INFO batch_slots=N slot_cache=1, READY <ctx> stop pause keepread, PP, RDONE, T, DONE, BT, BDONE, BADM, ERR, RESUME,
//        SAVED / RESTORED <tokens> <bytes> <ms>, SERR <kind> 0 <why>, INFO ctx_source= / sess_event= (q36's), NOTE
// Conversations outlive their session: a displaced one parks in RAM (--conversation-cache-mib), every turn is saved to
// --session-dir, and a prompt read stops at its last <|im_start|> to keep a restore point (the next turn goes on there).
// Memory plan (unified memory): everything on the GPU but the per-layer token table (mmapped, read a few rows a token)
// and the routed experts of the last layers that do not fit the Metal working set (computed on the CPU from the mmap).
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
    std::vector<double> exp_bytes;   // by layer
    double other_gpu = 0, cpu_tables = 0;
    int n_layer_file = 0;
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
            if (std::regex_search(name, mm, exps)) {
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
};

struct Engine {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 32768, n_sess = 1, n_vocab = 0, n_batch = 512;
    std::vector<Sess> sess;
    llama_batch batch{};
    long long clock = 0;

    llama_memory_t mem() const { return llama_get_memory(ctx); }
    void clear_seq(int s) {
        llama_memory_seq_rm(mem(), s, -1, -1);
        Sess& ss = sess[(size_t) s];
        ss.live.clear();
        ss.points.clear();
        ss.file.clear();
        ss.lg.clear();
        ss.lg_at = -1;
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
        if (llama_state_seq_set_data_ext(ctx, pt->rs.data(), pt->rs.size(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
            !llama_memory_seq_rm(mem(), s, (llama_pos) p, -1)) {
            clear_seq(s);
            return false;
        }
        ss.live.resize((size_t) p);
        ss.points.erase(std::remove_if(ss.points.begin(), ss.points.end(), [&](const q4s::Point& x) { return x.pos > p; }),
                        ss.points.end());
        ss.lg.clear();
        ss.lg_at = -1;
        return true;
    }
    /// Keep the logits the cut answer of session s wrote its last token `pick` from.
    void stash(int s, const float* row, int32_t pick) {
        Sess& ss = sess[(size_t) s];
        ss.lg.assign(row, row + n_vocab);
        ss.lg_pick = pick;
        ss.lg_at = (int64_t) ss.live.size();
    }

    /// Feed `n` tokens to sequence s from position live.size(), the logits of the last one kept (row 0 of the next read
    /// of logits_last()).  each(done) after every chunk: false stops.  Returns the tokens fed, -1 on a decode failure.
    int64_t feed(int s, const int32_t* t, int64_t n, const std::function<bool(int64_t)>& each) {
        int64_t done = 0;
        while (done < n) {
            const int take = (int) std::min<int64_t>(n_batch, n - done);
            batch.n_tokens = take;
            const int64_t p0 = (int64_t) sess[(size_t) s].live.size();
            for (int i = 0; i < take; ++i) {
                batch.token[i] = t[done + i];
                batch.pos[i] = (llama_pos) (p0 + i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = s;
                batch.logits[i] = (int8_t) (done + i == n - 1);
            }
            if (llama_decode(ctx, batch) != 0) return -1;
            sess[(size_t) s].live.insert(sess[(size_t) s].live.end(), t + done, t + done + take);
            done += take;
            last_row = take - 1;
            if (!each(done)) break;
        }
        return done;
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
    int64_t cache_mib = -1;   // -1: from the free RAM once loaded (up to 4096), 0: off
    int cache_slots = 4;
    // the RAM floor: macOS counts the mapped model's pages as used, so its free + inactive figure runs ~1.5 GB with
    // Qwen4-35B-A3B UD-Q4_K_XL loaded on 32 GB - q36's 2560 would never park there
    int64_t cache_min_free_mib = 768, cache_min_tokens = 0;   // (shorter conversations are neither parked nor saved)
    std::string dir;
    int64_t dir_gib = 64;
    int dir_files = 64;
    double exit_s = 10.0;
    int32_t turn_token = 248045;   // <|im_start|>
    bool turn_point = true;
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

    Serve(Engine& e, const SaveOpts& so, std::string id) : E(e), slots((size_t) e.n_sess), o(so), ident(std::move(id)) {
        if (o.cache_mib < 0) {
            const long long fr = host_free_mib();
            o.cache_mib = fr < 0 ? 2048 : std::min<long long>(4096, fr / 2);
        }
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
            } else if (it->rfind("BYIELD", 0) == 0) {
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
        E.batch.n_tokens = (int) act.size();
        for (size_t r = 0; r < act.size(); ++r) {
            const int b = act[r];
            E.batch.token[r] = slots[(size_t) b].x;
            E.batch.pos[r] = (llama_pos) E.sess[(size_t) b].live.size();
            E.batch.n_seq_id[r] = 1;
            E.batch.seq_id[r][0] = b;
            E.batch.logits[r] = 1;
        }
        if (llama_decode(E.ctx, E.batch) != 0) {
            for (int b : act) {
                std::printf("BDONE %d %lld cancel %.1f\n", b, (long long) slots[(size_t) b].produced,
                            ms_since(slots[(size_t) b].t0));
                slots[(size_t) b].active = false;
                E.sess[(size_t) b].active = false;
                E.clear_seq(b);
                --n_active;
            }
            std::fflush(stdout);
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode window failed; its slots ended\n");
            return false;
        }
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
    /// The place session ss's conversation continues ids from: its end, a restore point, or (a cut answer) exactly ids.
    static int64_t place_of(const Sess& ss, const std::vector<int32_t>& ids) {
        if (ss.live.empty()) return 0;
        if (ss.lg_at == (int64_t) ss.live.size() && q4s::same_tokens(ss.live, ids)) return ss.lg_at;
        return q4s::best_place(ss.live, (int64_t) ss.live.size(), q4s::point_pos(ss.points), ids);
    }
    static int64_t place_of(const Parked& p, const std::vector<int32_t>& ids) {
        const auto& t = p.snap.tokens;
        if (p.lg_at == (int64_t) t.size() && q4s::same_tokens(t, ids)) return p.lg_at;
        return q4s::best_place(t, (int64_t) t.size(), q4s::point_pos(p.snap.points), ids);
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
        const long long fr = host_free_mib();
        if (fr >= 0 && fr - (long long) (pb >> 20) < o.cache_min_free_mib) {
            std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (RAM floor: %lld MiB free, %lld MiB kept free)\n",
                         fr, (long long) o.cache_min_free_mib);
            return;
        }
        if (pb > ((uint64_t) o.cache_mib << 20)) {
            std::fprintf(stderr, "saguaro serve: conversation cache: skip parking (%llu MiB is over the %lld MiB budget)\n",
                         (unsigned long long) (pb >> 20), (long long) o.cache_mib);
            return;
        }
        while (!parked.empty() && (parked.size() >= (size_t) std::max(1, o.cache_slots) ||
                                   parked_bytes + pb > ((uint64_t) o.cache_mib << 20))) {
            size_t old = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[old].used) old = i;
            q4s::sess_note("dropped", parked[old].snap.tokens.size(), parked[old].bytes(), 0, "budget");
            parked_bytes -= parked[old].bytes();
            parked.erase(parked.begin() + (long) old);
            ++park_evictions;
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
    void displace(int s, const std::vector<int32_t>& ids) {
        if (E.sess[(size_t) s].live.empty() || place_of(E.sess[(size_t) s], ids) > 0) return;
        park(s);
    }

    /// A conversation into session s, standing at `at` (its end or one of its points).
    bool load_snap(int s, q4s::Snap&& sn, int64_t at) {
        Sess& ss = E.sess[(size_t) s];
        E.clear_seq(s);
        if (!E.load_state(s, sn.state)) return false;
        ss.live = std::move(sn.tokens);
        ss.points = std::move(sn.points);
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
        if (ss.file.empty()) ss.file = q4s::Folder::new_name();
        own_file(s, ss.file);
        j.name = ss.file;
        j.why = why;
        j.capture_ms = ms_since(t0);
        folder->push(std::move(j));
    }

    /// Where the prompt's context comes from: a session's end or restore point (a request alone moves to the session
    /// holding it), a parked conversation, a saved one.  Prepares session s and returns the tokens reused.
    size_t take_context(int& s, bool adm, const std::vector<int32_t>& ids, const char*& where) {
        int kind = 0, idx = -1;
        int64_t at = 0;
        auto offer = [&](int k, int i, int64_t a) {
            if (a > at) { kind = k; idx = i; at = a; }
        };
        for (int pass = 0; pass < 2; ++pass)   // (the request's own session first: ties go to it)
            for (int i = 0; i < E.n_sess; ++i) {
                if ((pass == 0) != (i == s) || (i != s && (adm || E.sess[(size_t) i].active))) continue;
                offer(1, i, place_of(E.sess[(size_t) i], ids));
            }
        for (size_t i = 0; i < parked.size(); ++i) offer(2, (int) i, place_of(parked[i], ids));
        std::string fname;
        if (folder) {
            int64_t a = 0;
            fname = folder->best(ids, a);
            offer(3, 0, a);
        }
        where = "none";
        if (kind == 0) return 0;
        const auto t0 = Clock::now();
        if (kind == 1) {
            s = idx;
            if (at < (int64_t) E.sess[(size_t) s].live.size() && !E.roll_to(s, at)) return 0;
            where = "gpu";
            return (size_t) at;
        }
        if (kind == 2) {
            Parked p = std::move(parked[(size_t) idx]);
            parked.erase(parked.begin() + idx);
            parked_bytes -= p.bytes();
            displace(s, ids);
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
        q4s::Snap sn;
        std::string err;
        if (!folder->fetch(fname, E.n_ctx, sn, err)) {
            std::fprintf(stderr, "saguaro serve: session dir: %s: %s\n", fname.c_str(), err.c_str());
            return 0;
        }
        const double read_ms = ms_since(t0);
        q4s::sess_note("read", sn.tokens.size(), sn.bytes(), read_ms, "request");
        const uint64_t total = sn.tokens.size(), sb = sn.bytes();
        displace(s, ids);
        if (!load_snap(s, std::move(sn), at)) {
            std::fprintf(stderr, "saguaro serve: session dir: %s did not load; the prompt is read again\n", fname.c_str());
            return 0;
        }
        E.sess[(size_t) s].file = fname;
        own_file(s, fname);
        const double ms = ms_since(t0);
        std::fprintf(stderr, "saguaro serve: read back a saved conversation of %llu tokens (continued at %lld) in %.1f s\n",
                     (unsigned long long) total, (long long) at, ms / 1000.0);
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

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        if (line.rfind("GENI ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            err("this engine was started without --vision");
            return;
        }
        if (!adm && line.rfind("GEN ", 0) != 0) {
            err("expected: GEN <max_new> [key=value ...] <id,id,...>");
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? 5 : 4);
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            slot = (int) b;
            if (e1 == p || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
            p = e1;
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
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
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) { err("bad request: max_new or the ids"); return; }
        if ((int64_t) ids.size() + max_new > E.n_ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.n_ctx);
            std::fflush(stdout);
            return;
        }
        for (int32_t t : ids)
            if (t < 0 || t >= E.n_vocab) { err("a token id is outside the vocabulary"); return; }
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
        size_t reuse = take_context(s, adm, ids, where);
        Sess& ss = E.sess[(size_t) s];
        ss.used = ++E.clock;
        if (reuse == 0) {
            displace(s, ids);
            E.clear_seq(s);
        }
        std::printf("INFO ctx_source=%s ctx_reused=%zu ctx_prompt=%zu\nRESUME %zu\n", where, reuse, ids.size(), reuse);
        std::fflush(stdout);
        // a cut answer continued at exactly its held tokens: the logits it left pick the next token
        std::vector<float> kept;
        if (reuse == ids.size()) kept = std::move(ss.lg);
        ss.lg.clear();
        ss.lg_at = -1;
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false, failed = false;
        ss.active = true;   // (pick_session must not take it while its own read lets windows run)
        // the read, stopping at the restore point (the turn boundary the next turn goes on from) to keep it
        std::vector<int64_t> stops;
        const int64_t tc = o.turn_point ? q4s::turn_cut(ids, (int64_t) reuse, o.turn_token) : -1;
        if (tc > (int64_t) reuse && tc < (int64_t) ids.size()) stops.push_back(tc);
        stops.push_back((int64_t) ids.size());
        int64_t got = 0;
        double beside_ms = 0.0;   // the slots' windows between its chunks: not this read's time (read_ms=)
        for (const int64_t end : stops) {
            const int64_t at = (int64_t) reuse + got;
            if (end <= at) break;
            const int64_t k = E.feed(s, ids.data() + at, end - at, [&](int64_t d) -> bool {
                const int64_t done = got + d;
                // new_read= / read_ms=: this request's own tokens over its own read time (the server's read tok/s)
                std::printf("PP %lld %lld %.0f %.1f new_read=%lld read_ms=%.1f rid=0\n", (long long) done, (long long) fresh,
                            ms_since(t0), (double) done / std::max(1e-9, ms_since(t0) / 1000.0), (long long) done,
                            std::max(0.0, ms_since(t0) - beside_ms));
                std::fflush(stdout);
                poll_control();
                if (n_active > 0 && done < fresh) {
                    const auto tw = Clock::now();
                    window();
                    beside_ms += ms_since(tw);
                }
                if (stop.load() && done < fresh) { cancelled = true; return false; }
                return true;
            });
            if (k < 0) { failed = true; break; }
            got += k;
            if (cancelled) break;
            if (end < (int64_t) ids.size()) {
                q4s::Point pt;
                pt.pos = end;
                if (E.get_state(s, pt.rs, true)) q4s::add_point(ss.points, std::move(pt));
            }
        }
        ss.active = false;
        const double prompt_ms = ms_since(t0);
        if (failed) {
            E.clear_seq(s);
            err("the prompt read failed (llama_decode); the context may be full");
            if (adm) { std::printf("BADM %d 0\n", slot); std::fflush(stdout); }
            return;
        }
        if (fresh > 0)   // the read's exact figures (QFN's RDONE): what the server's read tok/s is booked on
            std::printf("RDONE rid=0 new=%lld ms=%.1f\n", (long long) got, std::max(0.0, prompt_ms - beside_ms));
        char label[24] = "main";
        if (adm) std::snprintf(label, sizeof label, "slot%d", slot);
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
        for (;;) {
            std::printf("T %d\n", nx);
            std::fflush(stdout);
            ++produced;
            hist.push_back(nx);
            if (E.is_eos(nx)) { finish = "stop"; break; }
            if (produced >= max_new) break;
            if (stop.load()) {   // (the state stands at the last token written; its logits stay for the continuation)
                finish = "cancel";
                E.stash(s, src, nx);
                break;
            }
            if ((int64_t) ss.live.size() + 1 >= E.n_ctx) break;
            if (n_active > 0) window();
            kept.clear();
            const int32_t one = nx;
            if (E.feed(s, &one, 1, [](int64_t) { return true; }) < 0) { failed = true; break; }
            row = E.last_row;
            nx = pick();
        }
        if (failed) {
            E.clear_seq(s);
            finish = "cancel";
            std::fprintf(stderr, "saguaro-qwen4-metal: a decode step failed; the answer ends here\n");
        }
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms, decode_ms,
                    finish, reuse, (long long) fresh);
        std::fflush(stdout);
        if (paused.load() && std::strcmp(finish, "cancel") == 0)
            std::fprintf(stderr, "saguaro serve: session %d: answer paused at %lld tokens, the conversation kept\n", s, produced);
        save_turn(s, label);   // --session-dir: the turn on disk, after the answer went out
        std::fprintf(stderr, "saguaro serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s) (%s)\n", s, ids.size(), reuse, (long long) fresh, prompt_ms,
                     prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced, decode_ms,
                     decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, finish);
    }

    /// The engine's end (QUIT, or the server's pipe closed): every queued save written (up to --session-dir-exit-s).
    int finish() {
        if (folder) folder->stop(o.exit_s);
        return 0;
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        std::printf("INFO context=%d mtp=0 turbo=0\n", E.n_ctx);   // (the Monitor: no drafting, no live Turbo here)
        if (!o.dir.empty()) {   // --session-dir: what the folder holds, before the first request can continue it
            folder = std::make_unique<q4s::Folder>();
            folder->dir = o.dir;
            folder->ident = ident;
            folder->ctx = (uint32_t) E.n_ctx;
            folder->max_files = (size_t) std::max(1, o.dir_files);
            folder->max_bytes = (uint64_t) std::max<int64_t>(1, o.dir_gib) << 30;
            std::string e;
            if (!folder->open(e)) {
                std::fprintf(stderr, "saguaro serve: session dir: %s: conversations are not saved\n", e.c_str());
                folder.reset();
            }
        }
        if (o.cache_mib != 0)
            std::printf("INFO park_slots=%d park_mib=%lld park_free_mib=%lld\n", o.cache_slots, (long long) o.cache_mib,
                        (long long) o.cache_min_free_mib);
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
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return finish();
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line == "QUIT") return finish();
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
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
            if (n_active > 0) window();
        }
    }
};

int g_log_level = GGML_LOG_LEVEL_INFO;
void log_cb(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_CONT || level >= g_log_level) std::fputs(text, stderr);
}

int usage() {
    std::fprintf(stderr,
                 "usage: saguaro-qwen4-metal --serve --native <model.gguf> [--max-context N] [--batch N]\n"
                 "         [--gpu-expert-layers N|auto] [--reserve-gib G] [--threads N] [--kv f16|q8_0] [--chunk N]\n"
                 "         [--session-dir DIR [--session-dir-gib G] [--session-dir-files N] [--session-dir-exit-s S]]\n"
                 "         [--conversation-cache-mib M|auto] [--conversation-cache-slots N] [--conversation-cache-min-free-mib M]\n"
                 "         [--conversation-cache-min-tokens N]\n"
                 "         [--turn-token ID] [--no-turn-point]\n"
                 "       --mtp / --vision are not in this first cut (accepted and ignored / refused)\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, kv = "f16";
    int ctx = 32768, batch_n = 0, gpu_exp_layers = -1, threads = 8, chunk = 512;
    double reserve_gib = 3.0;
    bool serve_mode = false;
    SaveOpts so;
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
        else if (a == "--reserve-gib") reserve_gib = std::atof(next().c_str());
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
        else if (a == "--mtp") { next(); std::fprintf(stderr, "saguaro-qwen4-metal: --mtp: no drafting in this first cut (ignored)\n"); }
        else if (a == "--vision") { std::fprintf(stderr, "saguaro-qwen4-metal: --vision: no pictures in this first cut (ignored; GENI is refused)\n"); }
        else if (a == "--verbose") g_log_level = GGML_LOG_LEVEL_DEBUG;
        else if (a == "-h" || a == "--help") return usage();
        else { std::fprintf(stderr, "saguaro-qwen4-metal: unknown argument: %s\n", a.c_str()); return usage(); }
    }
    if (!serve_mode || model_path.empty()) return usage();
    if (const char* v = std::getenv("SAGUARO_Q4M_GPU_EXPERT_LAYERS")) gpu_exp_layers = std::atoi(v);
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    // ---- the plan: how many layers' experts the Metal working set holds
    const FilePlan fp = plan_of(model_path);
    if (fp.n_layer_file == 0) {
        std::fprintf(stderr, "saguaro-qwen4-metal: %s: no routed experts found (not a Qwen4 MoE GGUF?)\n", model_path.c_str());
        return 1;
    }
    size_t gfree = 0, gtotal = 0;
    if (ggml_backend_dev_t gd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) ggml_backend_dev_memory(gd, &gfree, &gtotal);
    const int n_slots = std::max(1, batch_n);
    if (gpu_exp_layers < 0) {
        // the working set: the GPU's own tensors + the K/V and buffers (reserve, more with a longer context / more slots)
        const double kv_guess = fp.kv_per_token(kv == "q8_0" ? 34.0 / 32.0 : 2.0) * (double) ctx * n_slots;
        double budget = (double) gfree - fp.other_gpu - reserve_gib * GiB - kv_guess;
        int n = 0;
        for (double b : fp.exp_bytes) {
            if (budget < b) break;
            budget -= b;
            ++n;
        }
        gpu_exp_layers = n;
        std::fprintf(stderr, "saguaro-qwen4-metal: Metal working set %.1f GiB: the other weights %.1f GiB, reserve %.1f GiB, "
                     "K/V ~%.1f GiB -> the experts of layers 0-%d on the GPU (%d of %d), the rest on the CPU\n",
                     gfree / GiB, fp.other_gpu / GiB, reserve_gib, kv_guess / GiB, n - 1, n, fp.n_layer_file);
    }
    std::vector<std::string> pats;
    std::vector<llama_model_tensor_buft_override> ov;
    ggml_backend_buffer_type_t cpu = ggml_backend_cpu_buffer_type();
    pats.push_back(R"(^per_layer_token_embd\.)");
    if (gpu_exp_layers < fp.n_layer_file) {
        std::string alt;
        for (int l = gpu_exp_layers; l < fp.n_layer_file; ++l) alt += (alt.empty() ? "" : "|") + std::to_string(l);
        pats.push_back(R"(^blk\.()" + alt + R"()\.ffn_(gate|up|down)_exps\.)");
    }
    for (const std::string& s : pats) ov.push_back({s.c_str(), cpu});
    ov.push_back({nullptr, nullptr});

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = ov.data();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;   // (the per-layer token table: read on demand, lazy_mode default)
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "saguaro-qwen4-metal: the model did not load: %s\n", model_path.c_str()); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_seq_max = (uint32_t) n_slots;
    cp.kv_unified = false;
    cp.n_ctx = (uint32_t) ctx * (uint32_t) n_slots;   // (per sequence: n_ctx / n_seq_max)
    cp.n_batch = (uint32_t) std::max(chunk, n_slots);
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.no_perf = true;
    if (kv == "q8_0") { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    else if (kv != "f16") { std::fprintf(stderr, "saguaro-qwen4-metal: --kv f16 or q8_0\n"); return 2; }
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) { std::fprintf(stderr, "saguaro-qwen4-metal: the context (%d tokens x %d) could not be made\n", ctx, n_slots); return 1; }

    Engine E;
    E.model = model;
    E.ctx = lctx;
    E.vocab = llama_model_get_vocab(model);
    E.n_vocab = llama_vocab_n_tokens(E.vocab);
    E.n_ctx = ctx;
    E.n_sess = n_slots;
    E.n_batch = (int) cp.n_batch;
    E.sess.resize((size_t) n_slots);
    E.batch = llama_batch_init((int) cp.n_batch, 0, 1);
    std::fprintf(stderr, "saguaro-qwen4-metal: ready: context %d, %d slot%s, K/V %s, %d CPU threads, vocab %d\n", ctx, n_slots,
                 n_slots > 1 ? "s" : "", kv.c_str(), threads, E.n_vocab);
    // the identity a saved conversation must match: the model file, the K/V type, the vocabulary, libllama's state layout
    std::string ident = q4s::model_identity(model_path);
    char tail[96];
    std::snprintf(tail, sizeof tail, " kv=%s vocab=%d state=%d", kv.c_str(), E.n_vocab, LLAMA_STATE_SEQ_VERSION);
    ident += tail;
    // a SIGTERM / SIGINT to the whole process group (the server stopping, Ctrl+C) must not end the engine before the
    // server's QUIT: the turns queued for --session-dir are written then (q36's rule; SIGKILL still ends it)
    std::signal(SIGTERM, SIG_IGN);
    std::signal(SIGINT, SIG_IGN);
    Serve sv(E, so, ident);
    const int rc = sv.run();
    llama_batch_free(E.batch);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    std::_Exit(rc);   // (the reader thread may still sit in getline)
}
