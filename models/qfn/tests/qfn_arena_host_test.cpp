// models/qfn/tests/qfn_arena_host_test.cpp - a Mac's expert arena under the model host (qfn_arena_host.hpp) on a toy macOS.
#include "qfn/qfn_arena_host.hpp"

#include <cstdio>

using saguaro::model::qfn::ArenaHost;
using saguaro::mem::PressureRequest;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), ++failures;
}

constexpr double GB = 1e9;

struct Mac {
    double phys = 32 * GB, arena = 10 * GB, full = 10 * GB, other = 16 * GB, least = 3 * GB, now = 0, gpu = 0, counted = 0, chats = 0;
    int level = 0;
    bool known = true;
    double free() const { return phys - other - counted; }   // (counted: the arena as macOS sees it, behind by a second)
    ArenaHost::Ops ops() {
        ArenaHost::Ops o;
        o.give = [this](uint64_t n) { const double g = std::min((double) n, arena - least); arena -= g; return (uint64_t) g; };
        o.grow = [this](uint64_t n) { const double g = std::min((double) n, full - arena); arena += g; return (uint64_t) g; };
        o.used = [this] { return (uint64_t) arena; };
        o.given = [this] { return (uint64_t) (full - arena); };
        o.cap_room = [this] { return (uint64_t) std::max(0.0, free() - 3 * GB); };
        o.room = [this](double& a, double& k) { a = free(), k = 4 * GB; return known; };
        o.pct = [this] { return 100 * free() / phys; };
        o.now_ms = [this] { return now; };
        o.level = [this] { return level; };
        o.gpu_at = [this] { return gpu; };
        o.chats = [this] { return (uint64_t) chats; };
        o.phys = (uint64_t) phys;
        o.log = [](std::string_view) {};
        return o;
    }
    void see() { counted = arena; }
};
static PressureRequest ask(double want) {
    PressureRequest r;
    r.where = saguaro::mem::Where::unified, r.dev = 0, r.want = (size_t) want, r.insist = true;
    return r;
}

int main() {
    {   // a chat's memory: 6 GB free, 4 stay with macOS
        Mac m;
        m.see();
        ArenaHost a(m.ops());
        check(a.short_of((uint64_t) (1 * GB)) == 0, "room for the chat: nothing is asked");
        check(a.short_of((uint64_t) (3 * GB)) == (uint64_t) (1 * GB), "what is missing past macOS's part");
        check(a.give_way((uint64_t) (1 * GB)) == (uint64_t) (1 * GB), "the arena gives it");
        check(a.short_of((uint64_t) (3 * GB)) == 0, "macOS does not see it yet: not asked twice");
        m.now = 2500, m.see();
        check(a.short_of((uint64_t) (3 * GB)) == 0, "... and once it does, not counted twice");
        check(a.short_of((uint64_t) (4 * GB)) == (uint64_t) (1 * GB), "the next chat's part");
        check(a.short_of((uint64_t) (90 * GB)) == (uint64_t) (9 * GB), "never more than the arena holds");
        check(a.give_way((uint64_t) (90 * GB)) == (uint64_t) (6 * GB) && a.give_way(1) == 0, "it stops at its least");
        m.other = 27 * GB, m.arena = 6 * GB, m.chats = 3 * GB, m.now += 5000, m.see();
        check(a.short_of((uint64_t) (0.04 * GB)) == (uint64_t) (0.04 * GB), "macOS short by far more: a small chat asks for its own bytes alone");
        m.known = false;
        check(a.short_of((uint64_t) (90 * GB)) == 0, "no figure from macOS: nothing asked");
    }
    {   // a new chat's parts, macOS short: one give for all of them; a chat that went pays for the next one
        Mac m;
        m.other = 27 * GB, m.arena = 6 * GB, m.see();
        ArenaHost a(m.ops());
        int gives = 0;
        const double parts[] = {40.0, 1.25, 5.0, 62.81, 0.28, 0.02, 4.0, 0.12};
        double one = 0;
        for (const double mib : parts) one += (double) (uint64_t) (mib * 1048576);
        const auto chat = [&] {
            for (const double mib : parts) {
                const uint64_t n = (uint64_t) (mib * 1048576);
                if (const uint64_t want = a.short_of(n)) ++gives, (void) a.give_way(want);
                m.chats += (double) n;
            }
        };
        chat();
        check(gives == 1 && 6 * GB - m.arena == (double) ArenaHost::kGiveLeast, "a new chat's eight parts take one give");
        chat();
        check(gives == 1 && 6 * GB - m.arena >= 2 * one, "a second one beside it fits what was given");
        for (int i = 0; i < 10; ++i) m.now += 5000, m.chats -= one, chat();
        check(gives == 1, "one goes, one comes: nothing more is asked");
        for (int i = 0; i < 3; ++i) chat();
        check(gives == 2, "chats past it: the arena gives again");
        m.chats -= 3 * one;
        m.chats -= one, m.other = 8 * GB;
        for (int i = 0; i < 60; ++i) m.now += 1000, m.gpu += 1, m.see(), a.tick();
        m.other = 27 * GB, m.see(), m.now += 5000;
        gives = 0, chat();
        check(gives == 0 && m.arena == m.full - (double) ArenaHost::kGiveLeast, "the arena grew back, but for the chats' part: nothing is asked");
        m.now += 5000, m.chats -= one, m.level = 1, a.post(ask(8e6)), m.gpu += 1, a.tick();
        gives = 0, chat();
        check(gives == 1, "macOS asked meanwhile: what the chat left is macOS's");
    }
    {   // the chat went: the arena comes back while answers run, and the host's budget books just that
        Mac m;
        m.see();
        ArenaHost a(m.ops());
        (void) a.give_way((uint64_t) (2 * GB));
        for (int i = 0; i < 20; ++i) m.now += 1000, m.see(), a.tick();
        check(m.arena == 8 * GB && a.take_back((uint64_t) (2 * GB)) == 0, "idle: it stays as it is");
        m.other = 8 * GB;
        for (int i = 0; i < 60; ++i) m.now += 1000, m.gpu += 1, m.see(), a.tick();
        check(m.arena == m.full, "answers run and memory is free: it is back at its size");
        check(a.take_back((uint64_t) (0.5 * GB)) == (uint64_t) (0.5 * GB), "booked up to what the host asks");
        check(a.take_back((uint64_t) (9 * GB)) == (uint64_t) (1.5 * GB) && a.take_back(1) == 0, "... each byte once");
    }
    {   // macOS warns
        Mac m;
        m.other = 20 * GB, m.see();
        ArenaHost a(m.ops());
        m.level = 1;
        a.post(ask(1 * GB)), a.post(ask(1 * GB));
        check(m.arena == 10 * GB, "the pressure thread only posts");
        m.now += 1000, m.gpu += 1, a.tick();
        check(m.arena < 10 * GB, "the next quiet moment gives");
        check(a.short_of((uint64_t) (2.5 * GB)) == (uint64_t) (4.5 * GB - (10 * GB - m.arena)), "a chat right after: what macOS's ask freed counts, though macOS does not show it yet");
        const double at = m.arena;
        for (int i = 0; i < 30; ++i) m.now += 1000, m.gpu += 1, m.see(), a.tick();
        check(m.arena == at, "nothing comes back while the warning stands");
    }
    {   // a warning that lasts, the arena at its least: an idle chat's cells go, once beside running answers
        Mac m;
        m.other = 26 * GB, m.arena = m.least, m.level = 1, m.see();
        int asked = 0, gone = 0;
        bool idle = true, saved = false;
        const saguaro::model::Model::IdleChats chats{[&](double s) { return idle && s == saguaro::mem::kUnifiedKvIdleS; },
                                                     [&](double) -> uint64_t {
                                                         ++asked;
                                                         if (!saved) return saved = true, 0;   // (its file first)
                                                         return ++gone, idle = false, m.other -= 8 * GB, (uint64_t) (8 * GB);
                                                     }};
        ArenaHost a(m.ops());
        for (int i = 0; i < 90; ++i) m.now += 1000, a.tick(chats);
        check(asked == 0, "no answer runs: the one chat of a single user stays");
        for (int i = 0; i < 50; ++i) m.now += 1000, m.gpu += 1, a.tick();
        for (int i = 0; i < 30; ++i) m.now += 1000, m.gpu += 1, a.tick(chats);
        check(asked == 2 && gone == 1, "asked, written, given");
        for (int i = 0; i < 300; ++i) m.now += 1000, m.gpu += 1, a.tick(chats);
        check(asked == 2, "none is left: not asked again");
        m.level = 0;
        for (int i = 0; i < 400; ++i) m.now += 1000, m.gpu += 1, m.see(), a.tick(chats);
        check(m.arena > m.least, "... and the arena grows into the room");
    }
    {   // switched off (SAGUARO_METAL_UNIFIED_DRAIN=0): only the chats move it
        Mac m;
        m.see();
        ArenaHost a(m.ops(), false);
        a.post(ask(1 * GB));
        for (int i = 0; i < 30; ++i) m.now += 1000, m.gpu += 1, a.tick();
        check(m.arena == 10 * GB && a.give_way((uint64_t) GB) == (uint64_t) GB, "without the drain");
    }
    std::printf("qfn_arena_host_test: %s\n", failures ? "FAILED" : "OK");
    return failures != 0;
}
