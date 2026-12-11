// slot_idle.hpp: when a --batch slot's idle stretch (SAGUARO_ELASTIC_IDLE) starts over.
#include "strata/program/slot_idle.hpp"

#include <cstdio>

using strata::program::SlotIdleSeen;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    SlotIdleSeen<int> s;
    CHECK(!s.see(0, false, 0, 0));          // decoding: no stretch
    CHECK(!s.see(5, true, 1, 100));         // done and kept: the stretch starts at 5
    CHECK(s.since == 5);
    CHECK(s.see(9, true, 1, 100));          // the same conversation: it goes on from 5
    CHECK(s.since == 5);
    CHECK(!s.see(12, true, 2, 100));        // another request served in between (new stamp): starts over
    CHECK(s.since == 12);
    CHECK(!s.see(13, true, 2, 140));        // it grew (decoded on): starts over
    CHECK(s.since == 13);
    CHECK(!s.see(20, false, 2, 140));       // not kept (dropped, reading, queued): no stretch
    CHECK(!s.see(21, true, 2, 140));        // kept again: a new stretch from 21
    CHECK(s.since == 21 && s.see(30, true, 2, 140));
    using strata::program::next_to_rest;
    using V = std::vector<strata::program::RestSlot>;
    CHECK(next_to_rest(V{}, false) == -1);
    CHECK(next_to_rest(V{{true, true, 5}, {true, true, 3}, {true, true, 9}}, false) == 1);    // the one used longest ago
    CHECK(next_to_rest(V{{true, true, 5}, {false, true, 3}, {true, false, 1}}, false) == 0);  // not a busy one, nor an empty one
    CHECK(next_to_rest(V{{true, true, 9}, {true, false, 3}}, false) == 0);                    // the newest too when someone needs it
    CHECK(next_to_rest(V{{true, true, 9}, {true, false, 3}}, true) == -1);                    // not just to tidy up
    CHECK(next_to_rest(V{{true, true, 9}, {true, true, 3}}, true) == 1);
    CHECK(next_to_rest(V{{true, true, 4}, {false, true, 9}}, true) == 0);                     // the newest one is at work
    using strata::program::fresh_chunks;
    CHECK(fresh_chunks(40, 4747, 1536, 2) == 40);      // a card with room: all of it
    CHECK(fresh_chunks(40, 1600, 1536, 2) == 32);      // what is above the part kept free, no more
    CHECK(fresh_chunks(40, 1536, 1536, 2) == 0 && fresh_chunks(40, 900, 1536, 2) == 0);   // a full card: none
    CHECK(fresh_chunks(0, 4747, 1536, 2) == 0 && fresh_chunks(-3, 4747, 1536, 2) == 0 && fresh_chunks(40, 4747, 0, 0) == 0);
    using strata::program::slot_settles;
    CHECK(slot_settles(2, false, false, -1, -1, -1));                                        // idle: cut to what it holds
    CHECK(!slot_settles(2, true, false, -1, -1, -1) && !slot_settles(2, false, true, -1, -1, -1));
    CHECK(!slot_settles(2, false, false, 2, -1, -1) && !slot_settles(2, false, false, -1, 2, -1));
    CHECK(!slot_settles(2, false, false, -1, -1, 2));   // an admission is restoring into it (rc4's crash, 12-11)
    CHECK(slot_settles(3, false, false, -1, -1, 2));    // the other idle ones still give
    if (fails == 0) std::printf("slot_idle_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
