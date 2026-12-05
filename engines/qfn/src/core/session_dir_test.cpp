// CPU-only tests for --session-dir (include/strata/core/session_dir.hpp): write-behind, supersede, claim, caps,
// fetch, preload, foreign files.  Built with -DSAGUARO_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model.
#include "strata/core/session_dir.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/progress.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

ConversationCheckpoint head(const std::vector<int32_t>& ids, uint8_t seed) {
    ConversationCheckpoint c;
    c.ids = ids;
    c.gdn = bytes_of(513, seed); c.ple = bytes_of(17, seed); c.tails = bytes_of(33, seed);
    c.dead = bytes_of(8, seed); c.block_pos = bytes_of(8, seed);
    c.used = seed;
    return c;
}

std::vector<int32_t> tokens(int32_t base, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + int32_t(i);
    return v;
}

// a conversation: `ids` live, checkpoints at 1/4 and 1/2 of it, one small K/V layer; `stages` later stage images
SavedConversation conv(const std::vector<int32_t>& ids, uint8_t seed, int stages = 0) {
    auto one = [&](int64_t lo, int64_t hi, uint8_t s) {
        SavedConversation c;
        for (size_t i = 0; i < c.geometry.size(); ++i) c.geometry[i] = int64_t(7 + i);
        c.layer_lo = lo; c.layer_hi = hi;
        c.cvec = false;   // (the default is true)
        c.live = head(ids, s);
        c.checkpoints = {head({ids.begin(), ids.begin() + ids.size() / 4}, s + 1),
                         head({ids.begin(), ids.begin() + ids.size() / 2}, s + 2)};
        ConversationKv kv;
        kv.format = 2; kv.cells = 64; kv.heads = 1; kv.head_dim = 8; kv.page_size = 64; kv.idx_dim = 4;
        kv.k.resize(1000 + s); kv.v.resize(900 + s);
        c.kv.push_back(std::move(kv));
        return c;
    };
    SavedConversation c = one(0, stages ? 10 : 48, seed);
    for (int k = 0; k < stages; ++k) c.stage_images.push_back(one(10 + 12 * k, 22 + 12 * k, uint8_t(seed + 10 * (k + 1))));
    return c;
}

// an image's K/V as the streamed sources write_now takes (the engine reads them off the GPU)
std::vector<SessionKvSource> sources_of(const SavedConversation& full) {
    std::vector<SessionKvSource> src;
    for (const auto& k : full.kv) {
        SessionKvSource x;
        x.format = k.format; x.cells = k.cells; x.heads = k.heads; x.head_dim = k.head_dim;
        x.page_size = k.page_size; x.pooled_rows = k.pooled_rows; x.idx_dim = k.idx_dim;
        const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        for (size_t i = 0; i < 5; ++i) x.sizes[i] = parts[i]->size();
        x.read = [parts](size_t part, size_t at, void* dst, size_t n) { return parts[part]->read(dst, at, n); };
        src.push_back(std::move(x));
    }
    return src;
}

size_t session_files(const fs::path& d) {
    size_t n = 0;
    for (const auto& e : fs::directory_iterator(d)) n += e.path().extension() == ".session";
    return n;
}

SessionDir::Options opts(const fs::path& d, const SessionFileIdentity& id, int stages = 0) {
    SessionDir::Options o;
    o.dir = d.string();
    o.id = id;
    o.write_delay = std::chrono::milliseconds(0);
    o.min_free_bytes = 0;
    o.append = false;   // (these scenarios are about the folder, on v1/v2 files; the appending files have their own below)
    if (std::getenv("SESSION_DIR_TEST_LOG")) o.log = [](const std::string& m) { std::fprintf(stderr, "  [dir] %s\n", m.c_str()); };
    for (int k = 0; k < stages; ++k) o.limits.stages.emplace_back();
    return o;
}
} // namespace

int main() {
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    // Q11: with SAGUARO_CKPT_SPREAD on (the default) a file carries the spread set; this suite pins the OFF rule
    // for its one-checkpoint expectations (the spread pick itself: conversation_file_test, conversation_cache_test)
    const fs::path dir = fs::temp_directory_path() / ("strata-sessiondir-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0xabcdef0123456789ull, 0x1122334455667788ull};

    const auto a = tokens(1000, 4000);
    auto a2v = a; for (int32_t t : tokens(9000, 500)) a2v.push_back(t);    // A, two turns later
    const auto b = tokens(50000, 3000);                                       // another conversation
    {
        SessionDir sd(opts(dir, id));
        sd.open();
        check(sd.files() == 0, "an empty folder");
        sd.write(std::make_shared<SavedConversation>(conv(a, 1)));
        sd.flush();
        check(sd.files() == 1 && session_files(dir) == 1, "a parked conversation is written");
        sd.write(std::make_shared<SavedConversation>(conv(a2v, 2)));
        sd.flush();
        check(sd.files() == 1 && session_files(dir) == 1, "the same conversation further on replaces its file");
        sd.write(std::make_shared<SavedConversation>(conv(b, 3)));
        sd.flush();
        check(sd.files() == 2, "another conversation gets its own file");

        auto prompt = a2v; prompt.push_back(77);
        int64_t t = 0;
        auto got = sd.fetch(prompt, {}, false, 0, t);
        check(got && got->live.ids == a2v && t == (int64_t) a2v.size(), "fetch: the conversation the prompt continues");
        check(!sd.fetch(prompt, {}, false, (int64_t) a2v.size(), t), "fetch: nothing when the cache already has as much");
        // the client rewrote the tail: the live tokens no longer match, the deepest checkpoint does
        auto rewritten = std::vector<int32_t>(a2v.begin(), a2v.begin() + 3000); rewritten.push_back(-5); rewritten.push_back(6);
        got = sd.fetch(rewritten, {}, false, 0, t);
        check(got && t == (int64_t) a2v.size() / 2, "fetch: from the deepest checkpoint after a rewritten tail");
        check(got->checkpoints.size() == 1, "files hold the deepest checkpoint only");
        check(!sd.fetch(tokens(70000, 100), {}, false, 0, t), "fetch: no match for an unknown conversation");
        check(!sd.fetch(prompt, {}, true, 0, t), "fetch: another steering mode does not match");

        // claim: a conversation taken back before its delayed write is never written
        SessionDir::Options slow = opts(dir, id);
        slow.write_delay = std::chrono::milliseconds(60000);
        SessionDir sd2(slow);
        sd2.open();
        auto c = std::make_shared<SavedConversation>(conv(tokens(80000, 2000), 4));
        sd2.write(c);
        sd2.claim(c.get());
        sd2.flush();
        check(session_files(dir) == 2, "claim drops a queued write");

        // claim during a running write: the write is cancelled at its next block, leaves no file (temporary or
        // published), and claim returns long before the write would have ended
        {
            std::atomic<bool> writing{false};
            std::atomic<int> blocks{0};
            SessionDir::Options moving = opts(dir, id);
            moving.write_delay = std::chrono::milliseconds(0);
            moving.write_block = [&] {
                writing = true;
                ++blocks;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            SessionDir sd3(moving);
            sd3.open();
            auto w = std::make_shared<SavedConversation>(conv(tokens(90000, 2000), 4));
            const size_t entries_before = std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
            sd3.write(w);
            while (!writing) std::this_thread::yield();
            const auto t0 = std::chrono::steady_clock::now();
            sd3.claim(w.get());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(ms < 1500.0, "claim stops a running write within about one block");
            check(blocks.load() <= 3, "the cancelled write stops at its next block");
            check(session_files(dir) == 2, "a cancelled write publishes no file");
            const size_t entries_after = std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
            check(entries_after == entries_before, "a cancelled write leaves no temporary file");
            check(std::strcmp(progress().where.load(), "request") == 0, "claim puts the stage back");
            // the same conversation written again later is not cancelled by the old claim (and leaves the folder as
            // the caps test below expects it: A, B and this one)
            auto w2 = std::make_shared<SavedConversation>(conv(tokens(90000, 2000), 4));   // (the same conversation again)
            sd3.write(w2);
            sd3.flush();
            check(session_files(dir) == 3, "a write after a cancelled one completes");
        }
    }
    // a parked conversation still inside its write delay at exit: written by flush, and by the destructor alone
    {
        SessionDir::Options slow = opts(dir, id);
        slow.write_delay = std::chrono::milliseconds(600000);
        const size_t before = session_files(dir);
        {
            SessionDir sd(slow);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(tokens(110000, 1500), 7)));
            check(session_files(dir) == before, "delay: not written yet");
            const auto t0 = std::chrono::steady_clock::now();
            sd.flush();
            check(session_files(dir) == before + 1 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30),
                  "flush writes a delayed image at once");
            sd.write(std::make_shared<SavedConversation>(conv(tokens(120000, 1500), 8)));
        }   // destructor only
        check(session_files(dir) == before + 2, "the destructor writes what is still queued");
        for (const auto& e : fs::directory_iterator(dir)) {   // leave the folder as the caps test expects it
            SessionPeek pk; std::string err;
            if (session_file_peek(e.path().string(), id, pk, err) && !pk.live.ids.empty() &&
                (pk.live.ids[0] == 110000 || pk.live.ids[0] == 120000)) fs::remove(e.path());
        }
    }
    // caps: the oldest file goes
    {
        SessionDir::Options o = opts(dir, id);
        o.max_files = 2;
        SessionDir sd(o);
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(tokens(90000, 1000), 5)));
        sd.flush();
        check(sd.files() == 2 && session_files(dir) == 2, "max_files drops the least recently used");
        int64_t t = 0;
        auto pb = b; pb.push_back(1);
        check(!sd.fetch(pb, {}, false, 0, t), "the dropped one was B: written after A, but A was RESUMED since");
        auto p = a2v; p.push_back(1);
        check(sd.fetch(p, {}, false, 0, t).has_value(), "A, resumed most recently before the new one, is kept");
    }
    // a restart: the index comes back from the folder, the preload reads the newest first
    {
        SessionDir::Options o = opts(dir, id);
        o.preload_bytes = 1ull << 30;
        o.preload_files = 1;
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 2, "reopen: both files indexed");
        sd.start_preload();
        std::vector<SavedConversation> pre;
        for (int i = 0; i < 200 && pre.empty(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            pre = sd.take_preloaded();
        }
        check(pre.size() == 1 && pre[0].live.ids == a2v, "preload: the most recently used file (A, resumed last), within its budget");
    }
    // a file of another identity is deleted at open
    {
        SessionDir sd(opts(dir, {id.model ^ 1, id.config}));
        sd.open();
        check(sd.files() == 0 && session_files(dir) == 0, "foreign files are deleted");
    }
    // a layer split: v2 files through the folder
    {
        SessionDir sd(opts(dir, id, 3));
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(a, 6, 3)));
        sd.flush();
        int64_t t = 0;
        auto p = a; p.push_back(3);
        auto got = sd.fetch(p, {}, false, 0, t);
        check(got && got->stage_images.size() == 3 && got->stage_images[2].checkpoints.size() == 1,
              "split: every stage comes back with its deepest checkpoint");
    }
    // low RAM: a conversation written NOW from streamed sources (no image copy), then fetched as a mapped view
    {
        SessionDir sd(opts(dir, id));
        sd.open();
        const SavedConversation full = conv(tokens(130000, 2500), 9);
        SavedConversation meta = full;
        meta.kv.clear();
        meta.checkpoints = {full.checkpoints[1]};   // the engine passes the deepest only
        const std::vector<SessionKvSource> src = sources_of(full);
        size_t b = 0;
        std::string err;
        const size_t before = sd.files();
        check(sd.write_now(meta, src, {}, b, err) && sd.files() == before + 1, "write_now: written and indexed");
        int64_t t = 0;
        auto p = full.live.ids; p.push_back(1);
        auto got = sd.fetch(p, {}, false, 0, t);
        check(got && got->live.ids == full.live.ids && got->kv.size() == 1 && got->kv[0].k.external() &&
              got->kv[0].k == full.kv[0].k, "write_now: fetched back as a mapped view with the same K/V");
    }
    // P125t: a read refused by the RAM admission (limits.admit) is TRANSIENT: fetch answers nothing (the request
    // rereads its prompt) instead of re-taking the kept entry and being refused again forever, the file stays in
    // the folder, and a later turn with the admission open reads it back
    {
        const fs::path d5 = fs::temp_directory_path() / ("strata-sessiondir-refused-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d5);
        const auto r = tokens(500000, 2500);
        auto rp = r; rp.push_back(9);
        {
            SessionDir sd(opts(d5, id));
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(r, 17)));
            sd.flush();
        }
        std::atomic<bool> short_ram{true};
        SessionDir::Options o = opts(d5, id);
        o.limits.admit = [&](uint64_t, std::string& why) {
            if (short_ram) { why = "no RAM to spare (test)"; return false; }
            return true;
        };
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 1, "refused: the kept file is indexed");
        int64_t t = 0;
        const auto t0 = std::chrono::steady_clock::now();
        auto got = sd.fetch(rp, {}, false, 0, t);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check(!got.has_value() && t == 0, "refused: fetch returns nothing, the request rereads the prompt");
        check(ms < 5000.0, "refused: fetch returns instead of re-admitting the kept file forever");
        check(sd.files() == 1 && session_files(d5) == 1, "refused: the file is kept, not deleted as unreadable");
        short_ram = false;
        got = sd.fetch(rp, {}, false, 0, t);
        check(got && got->live.ids == r && t == (int64_t) r.size(), "kept for a later turn: the open admission reads it back");
        fs::remove_all(d5);
    }
    // F5 (Qwen4-35B-A3B on an M2 Max, 12-04): saved straight from the GPU, the same conversation + 1 turn reads it
    // back from disk, though an older, longer log of it matches first and is refused for RAM (the whole log, 290 MiB)
    {
        const fs::path d6 = fs::temp_directory_path() / ("strata-sessiondir-direct-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d6);
        auto count = [&](const char* ext) {
            size_t n = 0;
            for (const auto& e : fs::directory_iterator(d6)) n += e.path().extension() == ext;
            return n;
        };
        const auto q = tokens(600000, 4000);                      // the long text, "Reply OK", its answer
        auto turn = q; for (int32_t x : tokens(610000, 300)) turn.push_back(x);   // + the next question
        auto older_ids = turn; older_ids.push_back(7); older_ids.push_back(8);     // + its answer, a round before
        auto with_kv = [](SavedConversation c) { c.kv[0].k.resize(256 << 10, 3); return c; };
        SessionDir::Options o = opts(d6, id);
        o.append = true;
        o.log_format.chunk_bytes = 4096;
        std::atomic<bool> short_ram{false};
        o.limits.admit = [&](uint64_t need, std::string& why) {   // room for a mapped file's copies, not a whole log
            if (short_ram && need > (64u << 10)) { why = "no RAM to spare (test)"; return false; }
            return true;
        };
        SessionDir sd(o);
        sd.open();
        SavedConversation older = with_kv(conv(older_ids, 31));
        older.checkpoints = {head({turn.begin(), turn.end() - 5}, 32)};   // the previous round's checkpoint
        sd.write(std::make_shared<SavedConversation>(std::move(older)));
        sd.flush();
        check(count(kSessionLogExt) == 1, "direct: the previous round's longer copy is a log");
        short_ram = true;
        const SavedConversation full = with_kv(conv(q, 33));
        SavedConversation meta = full;
        meta.kv.clear();
        meta.checkpoints = {full.checkpoints[1]};
        size_t b = 0;
        std::string err;
        check(sd.write_now(meta, sources_of(full), {}, b, err) && count(".session") == 1 && sd.files() == 2,
              "direct: written straight from the GPU beside the older log");
        int64_t t = 0;
        auto got = sd.fetch(turn, {}, false, 0, t);
        check(got && got->live.ids == q && t == (int64_t) q.size() && got->kv[0].k.external(),
              "direct: the next turn reads the copy written straight from the GPU, mapped");
        check(sd.files() == 2 && count(kSessionLogExt) == 1, "direct: the refused log is kept for a later turn");
        short_ram = false;
        got = sd.fetch(turn, {}, false, 0, t);
        check(got && t == (int64_t) turn.size() - 5, "direct: with RAM back, the log's deeper checkpoint wins");
        fs::remove_all(d6);
    }
    // F5: the floors as the engine sets them - a request's own mapped read needs 512 MiB free beyond its copies,
    // a whole .sessionlog read and the background preload keep the 2560 MiB floor
    {
        const fs::path d7 = fs::temp_directory_path() / ("strata-sessiondir-floors-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d7);
        const uint64_t MiB = 1ull << 20;
        std::atomic<uint64_t> free_ram{600 * MiB};
        auto floor_of = [&](uint64_t floor) {
            return [&free_ram, floor](uint64_t need, std::string& why) {
                if (conversation_memory_admit(free_ram.load(), need, floor)) return true;
                why = "under the floor (test)";
                return false;
            };
        };
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options o = opts(d7, id);
        o.limits.admit = floor_of(2560 * MiB);
        o.limits.admit_mapped = floor_of(512 * MiB);
        o.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        auto heard = [&](const char* what) {
            std::lock_guard<std::mutex> g(said_mu);
            for (const auto& m : said) if (m.find(what) != std::string::npos) return true;
            return false;
        };
        const auto m = tokens(700000, 2000), l = tokens(710000, 2000);
        auto mp = m; mp.push_back(1);
        auto lp = l; lp.push_back(1);
        {
            SessionDir::Options w = o;
            w.append = false;
            SessionDir sd(w);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(m, 41)));   // a .session, read mapped
            sd.flush();
            w.append = true;
            SessionDir sl(w);
            sl.open();
            sl.write(std::make_shared<SavedConversation>(conv(l, 42)));   // a .sessionlog, read whole
            sl.flush();
        }
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 2, "floors: a mapped file and a log");
        int64_t t = 0;
        free_ram = 400 * MiB;
        check(!sd.fetch(mp, {}, false, 0, t), "floors: a mapped request read is refused at 400 MiB free");
        free_ram = 600 * MiB;
        auto got = sd.fetch(mp, {}, false, 0, t);
        check(got && got->live.ids == m && got->kv[0].k.external(), "floors: a mapped request read is admitted at 600 MiB free");
        free_ram = 2500 * MiB;
        check(!sd.fetch(lp, {}, false, 0, t), "floors: a whole .sessionlog read is refused below 2560 MiB");
        free_ram = 3000 * MiB;
        check(sd.fetch(lp, {}, false, 0, t).has_value(), "floors: and read above it");
        {   // the preload keeps what it reads in RAM: the mapped file too keeps the 2560 MiB floor
            free_ram = 2500 * MiB;
            SessionDir::Options po = o;
            po.preload_bytes = 64 * MiB;
            po.preload_files = 4;
            SessionDir pd(po);
            pd.open();
            pd.start_preload();
            for (int i = 0; i < 500 && !heard("preload stopped"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(heard("preload stopped") && pd.take_preloaded().empty(), "floors: a preload is refused below 2560 MiB");
        }
        {
            free_ram = 3000 * MiB;
            SessionDir::Options po = o;
            po.preload_bytes = 64 * MiB;
            po.preload_files = 4;
            SessionDir pd(po);
            pd.open();
            pd.start_preload();
            std::vector<SavedConversation> pre;
            for (int i = 0; i < 500 && pre.size() < 2; ++i) {
                for (auto& x : pd.take_preloaded()) pre.push_back(std::move(x));
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check(pre.size() == 2, "floors: and preloads above it");
        }
        fs::remove_all(d7);
    }
    // age: a file not written or resumed for max_age is deleted at open
    {
        SessionDir::Options o = opts(dir, id);
        SessionDir sd(o);
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(tokens(170000, 2000), 14)));
        sd.flush();
        fs::path newest;
        for (const auto& e : fs::directory_iterator(dir))
            if (newest.empty() || fs::last_write_time(e.path()) > fs::last_write_time(newest)) newest = e.path();
        fs::last_write_time(newest, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8));
        const size_t n = session_files(dir);
        SessionDir::Options aged = opts(dir, id);
        aged.max_age = std::chrono::hours(24 * 7);
        SessionDir sd2(aged);
        sd2.open();
        check(session_files(dir) == n - 1 && !fs::exists(newest), "max_age: an 8-day-old file is deleted, the rest kept");
    }
    // the server's notes: an event per write / read / deletion (with its reason) and the folder's state as JSON
    {
        std::vector<std::string> notes;
        std::mutex nm;
        SessionDir::Options o = opts(dir, id);
        o.event = [&](const std::string& m) { std::lock_guard<std::mutex> lk(nm); notes.push_back(m); };
        SessionDir sd(o);
        sd.open();
        const auto q = tokens(180000, 3000);
        sd.write(std::make_shared<SavedConversation>(conv(q, 15)));
        sd.flush();
        auto q2 = q; for (int32_t t : tokens(181000, 200)) q2.push_back(t);
        sd.write(std::make_shared<SavedConversation>(conv(q2, 16)));
        sd.flush();
        auto pq = q2; pq.push_back(1);
        int64_t t = 0;
        check(sd.fetch(pq, {}, false, 0, t).has_value(), "notes: fetch for the read event");
        std::lock_guard<std::mutex> lk(nm);
        auto has = [&](const char* a, const char* b = nullptr) {
            for (const auto& n : notes) if (n.find(a) != std::string::npos && (!b || n.find(b) != std::string::npos)) return true;
            return false;
        };
        check(has("sess_event=opened"), "notes: opened");
        check(has("sess_event=wrote sess_tokens=3000", "sess_why=background"), "notes: a background write");
        check(has("sess_event=deleted", "sess_why=superseded"), "notes: the older copy replaced");
        check(has("sess_event=read sess_tokens=3200", "sess_why=request"), "notes: a read for a request");
        const std::string& last = notes.back();
        check(last.rfind("sess_json={\"files\":", 0) == 0 && last.find(' ') == std::string::npos &&
              last.find("\"conversations\":[{\"tokens\":3200") != std::string::npos,
              "notes: the state JSON, most recent first, no spaces");
    }
    // supersedes(): the rules on their own
    {
        SessionPeek older;
        older.live.ids = tokens(1, 100);
        older.deepest.ids = tokens(1, 60);
        auto live = head(tokens(1, 150), 1);
        check(SessionDir::supersedes(live, {}, older), "supersedes: a continuation");
        auto other = head(tokens(5000, 150), 1);
        check(!SessionDir::supersedes(other, {}, older), "supersedes: not another conversation");
        auto rewrite = head(tokens(1, 80), 1); rewrite.ids.push_back(-1);
        check(SessionDir::supersedes(rewrite, {head(tokens(1, 60), 2)}, older), "supersedes: the deepest checkpoint held");
        SessionPeek shared_root;
        shared_root.live.ids = tokens(1, 30);
        shared_root.live.ids.push_back(-9);
        shared_root.deepest.ids = tokens(1, 20);
        check(!SessionDir::supersedes(head(tokens(1, 150), 1), {head(tokens(1, 60), 2)}, shared_root),
              "supersedes: a branch whose deepest checkpoint the newer chain does not hold is kept");
    }
    // 4q: a conversation the cache evicted before its file was written is taken back from the writer, not read again
    {
        const fs::path d2 = dir / "evicted";
        fs::create_directories(d2);
        const auto e = tokens(120000, 3000);
        auto ep = e; ep.push_back(5);
        int64_t t = 0;
        {   // queued (inside write_delay), the cache let go of it: taken whole (every checkpoint), never written
            SessionDir::Options slow = opts(d2, id);
            slow.write_delay = std::chrono::milliseconds(600000);
            SessionDir sd(slow);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(e, 6)));   // (no reference kept: evicted)
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "best_tokens sees a queued image");
            check(sd.best_tokens(ep, {}, true) == 0, "best_tokens: another steering mode does not match");
            auto got = sd.fetch(ep, {}, false, 0, t);
            check(got && got->live.ids == e && t == (int64_t) e.size(), "fetch: an evicted queued conversation is taken back");
            check(sd.best_tokens(ep, {}, false) == 0, "best_tokens: nothing once it was taken");
            check(got->checkpoints.size() == 2, "taken back whole, every checkpoint");
            check(!got->kv.empty() && got->kv[0].k.size() == 1006, "its K/V moved out");
            sd.flush();
            check(session_files(d2) == 0, "a conversation taken back from the queue is not written");
            // its deepest checkpoint matches a rewritten tail too
            sd.write(std::make_shared<SavedConversation>(conv(e, 6)));
            auto rw = std::vector<int32_t>(e.begin(), e.begin() + 2000); rw.push_back(-3);
            got = sd.fetch(rw, {}, false, 0, t);
            check(got && t == (int64_t) e.size() / 2, "an evicted queued conversation serves a rewritten tail from a checkpoint");
            check(!sd.fetch(ep, {}, false, 0, t), "taken once");
            // still held by the cache: left alone (the cache gives it), and still written
            auto held = std::make_shared<SavedConversation>(conv(e, 6));
            sd.write(held);
            check(!sd.fetch(ep, {}, false, 0, t), "a queued conversation the cache still holds is not taken");
            sd.flush();
            check(session_files(d2) == 1, "and its write goes on");
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "best_tokens sees a file");
            // a file at least as long beats nothing: a queued image only wins when it continues further
            check(!sd.fetch(ep, {}, false, (int64_t) e.size(), t), "not taken when the caller already has as much");
        }
        fs::remove_all(d2);
        fs::create_directories(d2);
        {   // being written, the cache let go of it: the write is cancelled and the conversation taken back
            std::atomic<bool> writing{false};
            SessionDir::Options moving = opts(d2, id);
            moving.write_block = [&] {
                writing = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            SessionDir sd(moving);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(e, 7)));   // (evicted)
            while (!writing) std::this_thread::yield();
            const auto t0 = std::chrono::steady_clock::now();
            auto got = sd.fetch(ep, {}, false, 0, t);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(got && got->live.ids == e && got->checkpoints.size() == 2, "fetch: an evicted conversation being written is taken back");
            check(got->kv[0].k.size() == 1007, "the right image");
            check(ms < 1500.0, "within about one block");
            check(std::strcmp(progress().where.load(), "request") == 0, "fetch puts the stage back");
            sd.flush();
            const size_t n = std::distance(fs::directory_iterator(d2), fs::directory_iterator{});
            check(session_files(d2) == 0 && n == 0, "its write left no file");
        }
        fs::remove_all(d2);
    }
    {   // appending files (session_log.hpp): a conversation's next save extends its own file
        const fs::path d3 = fs::temp_directory_path() / ("strata-sessiondir-test-log-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d3);
        auto log_files = [&] {
            size_t n = 0;
            for (const auto& e : fs::directory_iterator(d3)) n += e.path().extension() == kSessionLogExt;
            return n;
        };
        // big enough for several chunks: a conversation's K/V grows with it, its start unchanged
        auto grown = [&](const std::vector<int32_t>& ids, uint8_t seed) {
            SavedConversation c = conv(ids, seed);
            c.kv[0].k.resize(ids.size() * 64);
            c.kv[0].k.visit(0, c.kv[0].k.size(), [&](uint8_t* p, size_t n, size_t at) {
                for (size_t i = 0; i < n; ++i) p[i] = uint8_t((at + i) * 131u >> 5);
                return true;
            });
            return c;
        };
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options lo = opts(d3, id);
        lo.append = true;
        lo.log_format.chunk_bytes = 4096;
        lo.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        auto heard = [&](const char* what) {
            std::lock_guard<std::mutex> g(said_mu);
            for (const auto& m : said) if (m.find(what) != std::string::npos) return true;
            return false;
        };
        {   // an old-format file in the folder is indexed, read, and replaced by the conversation's next save
            SessionDir::Options old = opts(d3, id);
            SessionDir sd(old);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(grown(b, 3)));
            sd.flush();
            check(session_files(d3) == 1 && log_files() == 0, "a v1 file, as an older engine left it");
        }
        {
            SessionDir sd(lo);
            sd.open();
            check(sd.files() == 1, "an old-format file is indexed beside the appending ones");
            auto bp = b; bp.push_back(5);
            int64_t t = 0;
            auto got = sd.fetch(bp, {}, false, 0, t);
            check(got && got->live.ids == b, "and read back");
            auto b2 = b; for (int32_t x : tokens(7000, 300)) b2.push_back(x);
            auto b2i = std::make_shared<SavedConversation>(grown(b2, 3));
            sd.write(b2i);
            sd.flush();
            check(session_files(d3) == 0 && log_files() == 1 && sd.files() == 1, "its next save is an appending file; the old one goes");
            check(sd.saved(b2i) == SessionDir::Saved::yes, "the image is on disk");

            auto ai = std::make_shared<SavedConversation>(grown(a, 1));
            sd.write(ai);
            sd.flush();
            check(log_files() == 2 && sd.files() == 2, "another conversation gets its own file");
            const fs::path a_file = [&] {
                for (const auto& e : fs::directory_iterator(d3)) {
                    SessionPeek pk; std::string err;
                    if (e.path().extension() == kSessionLogExt && session_log_peek(e.path().string(), id, pk, err) &&
                        pk.live.ids == a) return e.path();
                }
                return fs::path();
            }();
            const auto size1 = fs::file_size(a_file);
            auto a2i = std::make_shared<SavedConversation>(grown(a2v, 1));
            sd.write(a2i);
            sd.flush();
            check(log_files() == 2 && sd.files() == 2 && fs::exists(a_file), "the same conversation further on extends its file");
            check(heard("appended 4500 tokens"), "said as an append");
            check(fs::file_size(a_file) > size1 && fs::file_size(a_file) < size1 * 3 / 2, "by about what is new");
            check(sd.saved(a2i) == SessionDir::Saved::yes && sd.saved(ai) == SessionDir::Saved::yes,
                  "both the newer image and the one its file superseded count as saved");
            check(sd.saved(std::make_shared<SavedConversation>(grown(tokens(90000, 2000), 9))) == SessionDir::Saved::no,
                  "an image that was never written does not");
            auto prompt = a2v; prompt.push_back(77);
            got = sd.fetch(prompt, {}, false, 0, t);
            const SavedConversation want = grown(a2v, 1);
            check(got && got->live.ids == a2v && t == (int64_t) a2v.size() && got->kv[0].k == want.kv[0].k &&
                      !got->kv[0].k.external() && got->checkpoints.size() == 1, "fetch reads the extended file back whole");
        }
        {   // a restart finds the appending files; a damaged one is removed like any unreadable file
            { std::ofstream bad(d3 / "deadbeefdeadbeef.sessionlog"); bad << "not a session log"; }
            SessionDir sd(lo);
            sd.open();
            check(sd.files() == 2 && log_files() == 2, "the folder is indexed again, the damaged file dropped");
            auto prompt = a2v; prompt.push_back(77);
            int64_t t = 0;
            auto got = sd.fetch(prompt, {}, false, 0, t);
            check(got && got->live.ids == a2v, "and its conversations come back");
        }
        {   // RAM is wanted: a queued write starts at once instead of after its delay
            SessionDir::Options slow = lo;
            slow.write_delay = std::chrono::milliseconds(600000);
            SessionDir sd(slow);
            sd.open();
            auto ci = std::make_shared<SavedConversation>(grown(tokens(200000, 3000), 7));
            sd.write(ci);
            check(sd.saved(ci) == SessionDir::Saved::queued, "a parked image waits out the delay");
            check(sd.expedite() == 0, "an image the cache still holds is not moved up by the orphans' call");
            check(sd.expedite(ci.get()) == 1, "moved up by name");
            for (int i = 0; i < 500 && sd.saved(ci) != SessionDir::Saved::yes; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(sd.saved(ci) == SessionDir::Saved::yes && log_files() == 3, "it is on disk without the delay");
            auto di = std::make_shared<SavedConversation>(grown(tokens(300000, 3000), 8));
            sd.write(di);
            di.reset();   // the cache let go of it: only the write queue holds it
            check(sd.expedite() == 1, "an image only the queue holds is moved up");
            for (int i = 0; i < 500 && sd.files() != 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(sd.files() == 4 && log_files() == 4, "and written");
        }
        fs::remove_all(d3);
    }
    // P125d: the exit save is bounded - flush_until ends at its deadline with writes left, drop_queued gives up on
    // them (the conversations stay saved from their last turn), and the shutdown after that waits for nothing
    {
        const fs::path d4 = fs::temp_directory_path() / ("strata-sessiondir-exit-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d4);
        {
            SessionDir::Options stall = opts(d4, id);
            std::atomic<bool> writing{false};
            stall.write_block = [&] {   // a write far slower than the exit budget
                writing = true;
                std::this_thread::sleep_for(std::chrono::seconds(2));
            };
            {
                SessionDir sd(stall);
                sd.open();
                sd.write(std::make_shared<SavedConversation>(conv(tokens(400000, 1500), 21)));   // the running one
                sd.write(std::make_shared<SavedConversation>(conv(tokens(410000, 1500), 22)));   // stays queued
                while (!writing) std::this_thread::yield();
                const auto t0 = std::chrono::steady_clock::now();
                const bool done = sd.flush_until(t0 + std::chrono::milliseconds(200), "exit");
                check(!done, "flush_until: false when the deadline passed with writes still queued");
                check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1),
                      "flush_until waits only until the deadline");
                sd.drop_queued();
            }   // the destructor: the cancelled write stops at its next block, no file of its own is published
            check(session_files(d4) == 0, "a dropped exit save leaves no partial files behind");
        }
        fs::remove_all(d4);
    }
    fs::remove_all(dir);
    std::printf("session_dir_test: %d checks passed\n", checks);
    return 0;
}
