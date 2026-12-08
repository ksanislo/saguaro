// src/core/ple_auto_test.cpp - PLAN-ple-disk-stalls item 1: --ple-io auto's decision (include/strata/core/
// ple_auto.hpp), the pure half.  The engine's own half (generate.cpp: the facts read at start, the close and
// reopen, the one log line) needs the model and the card; this module drives the rule with synthetic facts only.
//
// CPU only, no model, no GPU, no temp file: the decision is a function of five numbers.  Run: ./ple_auto_test
#include "strata/core/ple_auto.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr uint64_t G = 1ull << 30;
constexpr uint64_t M = 1ull << 20;
namespace pa = strata::core::pleauto;

// The facts of a known machine: `available` GiB of free RAM, no tier, no committed K/V, unless said otherwise.
pa::Facts facts(uint64_t table_gib, uint64_t available_gib, uint64_t tier_gib = 0, uint64_t kv_gib = 0,
                uint32_t row_bytes = 90) {
    pa::Facts f;
    f.table_bytes = table_gib * G;
    f.row_bytes = row_bytes;
    f.available = available_gib * G;
    f.tier = tier_gib * G;
    f.kv = kv_gib * G;
    return f;
}
}  // namespace

int main() {
    // ---- unknown is never ram: an unreadable fact keeps direct with the cache the options carry -----------
    {
        pa::Facts f = facts(27, 94);
        f.table_bytes = 0;   // the table's size unreadable
        auto c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an unreadable table size keeps direct + the default cache");
        check(c.why.find("could not be read") != std::string::npos,
              "the unknown line says the facts could not be read");
        f = facts(27, 94);
        f.row_bytes = 0;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an unreadable row size keeps direct + the default cache");
        f = facts(27, 94);
        f.available = 0;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "unreadable MemAvailable keeps direct + the default cache");
        pa::Facts empty;   // every figure 0: unknown, direct
        c = pa::decide(empty);
        check(!c.ram && c.row_cache == pa::kDefaultRowCacheRows,
              "an all-unknown sample keeps direct + the default cache");
    }

    // ---- the room: MemAvailable less the expert tier, the committed K/V and the plan's 4 GiB --------------
    {
        // 94 GiB available, a 71 GiB tier and 10 GiB of committed K/V: the room is 9, not 90
        auto f = facts(9, 94, 71, 10);
        check(pa::decide(f).ram, "a 9 GiB table fits the 9 GiB room (tier and K/V taken out): ram");
        f = facts(10, 94, 71, 10);
        auto c = pa::decide(f);
        check(!c.ram, "a 10 GiB table does not fit the 9 GiB room: direct");
        check(c.why.find("expert tier") != std::string::npos && c.why.find("committed K/V") != std::string::npos,
              "the direct line names the tier and the K/V it subtracted");
        // the boundary is the room itself: at it, ram; one byte over, direct
        f = facts(46, 50);   // room = 50 - 4 = 46
        check(pa::decide(f).ram, "the table AT the room fits: ram (the rule is <=)");
        f.table_bytes += 1;
        check(!pa::decide(f).ram, "one byte over the room: direct");
        // no room at all: available at or under the margin
        f = facts(1, 4);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "MemAvailable at the margin leaves no room: direct at the floor");
        f = facts(1, 2);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "MemAvailable under the margin: direct at the floor");
        // saturating: absurd figures read as "no room", never wrap into "all of it"
        f.table_bytes = 27 * G;
        f.row_bytes = 90;
        f.available = 94 * G;
        f.tier = UINT64_MAX / 2;
        f.kv = UINT64_MAX / 2;
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "an overflowing tier + K/V reads as no room: direct at the floor");
    }

    // ---- the direct arm's cache: the room's eighth, in [65536, 1<<26] rows --------------------------------
    {
        // 12 GiB available, nothing taken: the room is 8 GiB; (8 GiB / 8) / 90 B = 11,930,464 rows
        auto f = facts(27, 12);
        auto c = pa::decide(f);
        check(!c.ram && c.row_cache == 11930464,
              "the cache is the room's eighth in rows (8 GiB room, 90 B rows: 11,930,464)");
        check(c.why.find("11930464") != std::string::npos, "the direct line says the cache it sized");
        // the ceiling: a huge room's eighth is past 1<<26 rows ((50 GiB / 8) / 90 B = 74,565,404); the table
        // is past the room too (100 GiB), so the arm is direct and the ceiling is what binds
        f = facts(100, 54);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == pa::kRowCacheCeilRows,
              "the cache stops at 1<<26 rows (the hit rate has saturated)");
        // the floor from below: a 32 MiB room's eighth is 46,603 rows - under the floor, the floor stands
        pa::Facts g;
        g.table_bytes = 27 * G;
        g.row_bytes = 90;
        g.available = 4 * G + 32 * M;
        c = pa::decide(g);
        check(!c.ram && c.row_cache == pa::kRowCacheFloorRows,
              "a tiny room's eighth is under the floor: the floor (65536) stands");
        // the cache grows with the room, exactly, while it is between the bounds (256 B rows: 64 vs 128 GiB of
        // room give 33,554,432 and 67,108,864 - the ceiling itself, so no clamping muddies the doubling)
        f = facts(1000, 68, 0, 0, 256);   // room 64
        c = pa::decide(f);
        const uint64_t r64 = c.row_cache;
        f = facts(1000, 132, 0, 0, 256);  // room 128
        c = pa::decide(f);
        check(r64 == 33554432 && c.row_cache == 67108864 && c.row_cache == 2 * r64,
              "the cache is the room's eighth, exactly, between the bounds");
        // the row size follows the table's format: the same room, 160 B rows (FP8), a smaller cache
        f = facts(48, 12, 0, 0, 160);
        c = pa::decide(f);
        check(!c.ram && c.row_cache == 6710886,
              "the cache is sized in the table's own row bytes (8 GiB room, 160 B rows: 6,710,886)");
    }

    // ---- the ram arm: the figures the two live models carry ------------------------------------------------
    {
        // Qwen4-35B-A3B, IQ4_NL: 160,003,584 rows x 72 B = 10.73 GiB - a 96 GB box with a 71 GiB tier and no
        // committed K/V yet has 94 - 71 - 4 = 19 GiB of room: it fits
        pa::Facts f;
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 94 * G;
        f.tier = 71 * G;
        auto c = pa::decide(f);
        check(c.ram, "Qwen4's 10.73 GiB IQ4_NL table fits a 96 GB box's 19 GiB room: ram");
        check(c.why.find("ram") != std::string::npos, "the ram line says ram");
        // Qwen3.8-Flash-Next, IQ4_NL: 320,001,536 rows x 90 B = 26.82 GiB - the same box: it does not
        f.table_bytes = 320001536ull * 90;
        f.row_bytes = 90;
        c = pa::decide(f);
        check(!c.ram, "Flash-Next's 26.82 GiB IQ4_NL table does not fit the same 19 GiB room: direct");
        // ... and on a box with the RAM for it (252 GB, no tier): it does
        f.available = 250 * G;
        f.tier = 0;
        c = pa::decide(f);
        check(c.ram, "Flash-Next's table on a 252 GB box with no tier: ram");
        // mangonel's production shape: Qwen4's table, --ple-io ram locked in 4.4 s - the room says ram
        f.table_bytes = 160003584ull * 72;
        f.row_bytes = 72;
        f.available = 146 * G;   // the box with 146 GB available of 12-07
        f.tier = 0;
        f.kv = 0;
        c = pa::decide(f);
        check(c.ram, "mangonel's shape (146 GB available, Qwen4's 10.73 GiB table): ram - the mode production runs by hand");
    }

    std::printf("ple_auto_test: %d checks passed\n", checks);
    return 0;
}