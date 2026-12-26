# REPORT-host-idle-order-142

Base: `saguaro/q1-merge-142a` (cb7477162d). ELASTIC-HOST-PLAN step 2 of section 5
(idle split at `kRecentS`), checked against today's code first: `Record::idle_at` is
already stamped at turn end (`runtime/sched/src/host_loop.cpp:1521`, `:1562`), `busy` /
`save` / `fetch` already mark a chat being answered, saved or read, and `config::kRecentS`
is the compiled 120 s (`include/saguaro/config/tuning_table_generated.hpp:76`).
CPU only: no GPU test binary, engine or `nvidia-smi` was run. The give-way table
(step 1, `saguaro/q1-host-giveway-142`) was not touched.

## What changed

- `runtime/conv/include/saguaro/conv/store.hpp:108-113` — `StoreConfig::recent_split`
  (default off), `recent_s` defaulting to `config::kRecentS` (reusing the compiled value,
  not a retyped 120), and a test-only `clock` hook for the split's "now".
- `runtime/conv/src/store.cpp:223-241` — `Store::idle_device_pick()` replaces
  `lru_idle_device()`: with the split on, a record whose turn ended more than `recent_s`
  ago (rank 3, `idle_vram_old`) parks before one whose turn ended within it (rank 6,
  `idle_vram_recent`), least recently used (`stamp`) inside each group; the bar is
  strict, so exactly `recent_s` ago is still recent, and a record with no turn-end stamp
  (epoch) is recent. Never `self`, never `busy`, `save` or `fetch`.
- `runtime/conv/src/store.cpp:243`, `runtime/conv/src/store.cpp:1207` — both park
  paths use the picker: `park_for_room()` (shortfall / refused allocation) and
  `settle()`'s `--resident` pass. The `keep` / `keep_bytes` pass (save-or-drop, not a
  park) is unchanged.
- `app/model_host/host_main.cpp:955-960` — `SAGUARO_HOST_RECENT_S=1` turns the split
  on and prints one `[host] SAGUARO_HOST_RECENT_S is on: ...` line at load. Off (default):
  the plain LRU by `stamp`, unchanged.
- `docs/SETTINGS.md:338` — the switch's row.
- `runtime/conv/tests/store_test.cpp` — 10 new blocks with stamped turn-ends (fixed
  `clock`, ages relative to it): old before recent, stamp order inside the old group,
  all old, all recent, the exact 120 s bar (120 stays, 121 goes), switch off = plain
  LRU, busy never parks, saving never parks, unstamped is recent, and the shortfall
  path parks old first.

Decision written down: inside a group the order is the pre-existing `stamp` LRU, not
the turn-end time — that preserves today's order when the split is on except for the
group priority, and it is what makes the exact bar observable in a park (with
turn-end ordering, an old record always precedes an exactly-`recent_s` one anyway).

## Tests

Only the test module the plan names, `store_test`, one at a time:

- Direct `g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread` build of
  `runtime/conv/tests/store_test.cpp` + `store.cpp` + `session_io.cpp`: rc 0,
  `store_test: ok` (5 pre-existing blocks + 10 new blocks).
- CMake (`scratch/build`, `MAYA_BUILD_TESTS=ON`, CUDA/HIP OFF): `store_test` built,
  `ctest -R '^store_test$'` — 1/1 passed (0.23 s).
- `saguaro_host` built with `-j 6` (rc 0) to compile `app/model_host/host_main.cpp`
  with the switch; no test binary from it was run.

HIP/CUDA: no `.cu`/`.hip` file and no CUDA target was touched — `store.hpp`,
`store.cpp` and `host_main.cpp` are host C++ only, so no HIP syntax check and no CUDA
build apply.

## What still needs a card (manager only)

- `SAGUARO_HOST_RECENT_S=1` on a card with two chats in the agent-gap pattern
  (requests 5–60 s apart): the recent chat stays on the card while an idle-longer
  chat parks, and the recent chat's next turn restores without a re-read penalty
  beyond the usual park/restore.
- The 120 s value itself: unmeasured for this host (ELASTIC-HOST-PLAN open question
  b); the P0 agent-gap measurement should set it before the switch stays on.

## Open questions

- Whether the `keep` / `keep_bytes` leave pass should take the same group order
  (left LRU here: it saves to disk, it does not park).
- `recent_s` measurement (above); no other decision was needed to land the ordering.
