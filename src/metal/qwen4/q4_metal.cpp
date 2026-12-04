// saguaro-qwen4-metal: Qwen4 (arch qwen4exp) on Apple Metal, first cut.
//
// The model runs through libllama from its own, newer llama.cpp build (qwen4exp is not in the shared ggml pin); this
// program adds Saguaro's engine protocol on top: the q36 runtime driver's --serve lines (serve/qfn_engine.py drives it):
//   in : GEN <max_new> [key=value ...] <id,id,...>    one request on the control lines (T lines, then DONE)
//        BGEN <slot> <max_new> [keys] <ids>          with --batch N: the prompt read into that slot, its first token as T,
//                                                    DONE, BADM <slot> 0|1, then BT <slot> <id> per window until BDONE
//        STOP | BSTOP <slot> | BYIELD ... | QUIT
//   out: INFO batch_slots=N slot_cache=1, READY <ctx> stop, PP, T, DONE, BT, BDONE, BADM, ERR
// Memory plan (unified memory): everything on the GPU but the per-layer token table (mmapped, read a few rows a token)
// and the routed experts of the last layers that do not fit the Metal working set (computed on the CPU from the mmap).
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>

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
};

struct Engine {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 32768, n_sess = 1, n_vocab = 0, n_batch = 512;
    std::vector<Sess> sess;
    llama_batch batch{};
    long long clock = 0;

    void clear_seq(int s) {
        llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1);
        sess[(size_t) s].live.clear();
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
    void logits_row(int i, std::vector<float>& lg) {
        const float* p = llama_get_logits_ith(ctx, i);
        lg.assign(p, p + n_vocab);
    }
    int greedy_row(int i) {
        const float* p = llama_get_logits_ith(ctx, i);
        return (int) (std::max_element(p, p + n_vocab) - p);
    }
    bool is_eos(int t) const { return llama_vocab_is_eog(vocab, t); }
};

struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false, quit = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess) {}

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
        for (size_t r = 0; r < act.size(); ++r) {
            const int b = act[r];
            Slot& sl = slots[(size_t) b];
            Sess& ss = E.sess[(size_t) b];
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                E.logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.greedy_row((int) r);
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = E.is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : (int64_t) ss.live.size() + 1 >= E.n_ctx ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
        return true;
    }

    size_t match_len(const Sess& ss, const std::vector<int32_t>& ids) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
        return L;
    }

    int pick_session(const std::vector<int32_t>& ids) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void err(const char* fmt, const char* a = nullptr) {
        std::printf("ERR ");
        std::printf(fmt, a);
        std::printf("\n");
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
        const int s = adm ? slot : pick_session(ids);
        Sess& ss = E.sess[(size_t) s];
        ss.used = ++E.clock;
        // the held state continues only when the request extends it (the recurrent state cannot step back)
        size_t reuse = match_len(ss, ids);
        if (reuse == 0 && !ss.live.empty()) E.clear_seq(s);
        if (reuse == 0) llama_memory_seq_rm(llama_get_memory(E.ctx), s, -1, -1);
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        ss.active = true;   // (pick_session must not take it while its own read lets windows run)
        const int64_t got = E.feed(s, ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            poll_control();
            if (n_active > 0 && done < fresh) window();
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        });
        ss.active = false;
        const double prompt_ms = ms_since(t0);
        if (got < 0) {
            E.clear_seq(s);
            err("the prompt read failed (llama_decode); the context may be full");
            if (adm) { std::printf("BADM %d 0\n", slot); std::fflush(stdout); }
            return;
        }
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0;
        const char* finish = "length";
        int row = E.last_row;
        auto pick = [&]() {
            if (smp.needs_logits()) {
                E.logits_row(row, lg);
                return sample(lg, smp, hist, rng);
            }
            return E.greedy_row(row);
        };
        int nx = pick();
        if (adm) {
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = E.is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : (int64_t) ss.live.size() + 1 >= E.n_ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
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
            std::fprintf(stderr, "saguaro batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        bool failed = false;
        for (;;) {
            std::printf("T %d\n", nx);
            std::fflush(stdout);
            ++produced;
            hist.push_back(nx);
            if (E.is_eos(nx)) { finish = "stop"; break; }
            if (produced >= max_new) break;
            if (stop.load()) { finish = "cancel"; break; }
            if ((int64_t) ss.live.size() + 1 >= E.n_ctx) break;
            if (n_active > 0) window();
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
        std::fprintf(stderr, "saguaro serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s) (%s)\n", s, ids.size(), reuse, (long long) fresh, prompt_ms,
                     prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced, decode_ms,
                     decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, finish);
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        std::printf("READY %d stop\n", E.n_ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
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
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line == "QUIT") return 0;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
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
                 "       --mtp / --vision are not in this first cut (accepted and ignored / refused)\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, kv = "f16";
    int ctx = 32768, batch_n = 0, gpu_exp_layers = -1, threads = 8, chunk = 512;
    double reserve_gib = 3.0;
    bool serve_mode = false;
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
    Serve sv(E);
    const int rc = sv.run();
    llama_batch_free(E.batch);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    std::_Exit(rc);   // (the reader thread may still sit in getline)
}
