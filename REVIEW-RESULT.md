# Review: host-idle-order-142

FIX-FIRST

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; no SPEC rule ids apply to the files changed)

## Plan conformance (PLAN-host-idle-order-142.md, base cb7477162d)

1. Old chats park before recent ones, oldest (`stamp`) first inside each group, switch OFF until measured — done (2908230eb1): `runtime/conv/src/store.cpp:219-241` (`idle_device_pick`, strict `>` bar at `recent_s`, unstamped = recent), wired into both park paths at `runtime/conv/src/store.cpp:245` and `:1207`; switch `SAGUARO_HOST_RECENT_S` at `app/model_host/host_main.cpp:956-960` (default off, one load log line).
2. A chat being saved, read or answered is never parked — done for the park paths, but with a scope error (see Major 1): the `busy`/`save`/`fetch` exclusion in `runtime/conv/src/store.cpp:236` applies whether `recent_split` is on or off.
3. Tests with stamped turn ends: order, exact limit, all recent, all old, switch off changes nothing — done (ee1b08b8c8, 10 new blocks in `runtime/conv/tests/store_test.cpp:206-354`); the "switch off changes nothing" test (`:282-294`) pins only the `stamp` order, not the save/fetch guard — see Major 1.
4. REPORT with what changed (file:line), tests with counts, what still needs a card — done (a31ca9c8c4). Card items are manager-only (see below); none deferred here.

## Findings

### Major — feature OFF is not unchanged: `save` (and `fetch`) exclusion leaks out of the switch

`runtime/conv/src/store.cpp:236` skips `x->save || x->fetch` for every caller of `idle_device_pick`, i.e. also when `recent_split` is off (via `park_for_room` and `settle`'s `--resident` pass). Before this change both predecessors — `lru_idle_device` and `settle`'s `lru_idle` lambda — excluded only `busy`; a saving device record could be picked and `park()` would `claim()` it (`runtime/conv/src/store.cpp:771`). With the switch off, a saving LRU chat now stays on the card and the next LRU chat parks instead: observable behaviour change, contradicting `runtime/conv/include/saguaro/conv/store.hpp:102-104` ("Off: the plain LRU by `stamp`, as before"), `docs/SETTINGS.md:338` and `REPORT-host-idle-order-142.md:27` ("Off (default): the plain least-recently-used order, unchanged"). The new saving test (`runtime/conv/tests/store_test.cpp:324-339`) exercises this only with the split on.

Fix either way, then pin it: (a) gate the `save`/`fetch` exclusion on `recent_split` so the off path is byte-identical to before, or (b) keep the always-on guard as a deliberate change and correct the header comment, `docs/SETTINGS.md:338` and the REPORT, plus add an off+save test. `fetch` is dead code for this picker in any case — `Store::fetch` only runs for `Tier::file` records (`runtime/conv/src/store.cpp:854`) — so no read test is possible for a device park; say so rather than implying coverage.

### Minor

- `runtime/conv/src/store.cpp:1213`: the `--resident` pass still announces "the least recently used goes to RAM" when the recent split is on and an old, not LRU, chat parks. Wording only; make it switch-aware or drop the claim.

### Checked, no finding

- Picker ordering, strict `>` exact bar, unstamped (epoch `idle_at`) = recent, `self` exclusion, inside-group `stamp` LRU: correct (`runtime/conv/src/store.cpp:225-234`); `stamp` is a unique monotonic tick (`runtime/conv/include/saguaro/conv/store.hpp:255`).
- `idle_at` is stamped at turn end as claimed (`runtime/sched/src/host_loop.cpp:1521`, `:1562`); `config::kRecentS` (120 s) is reused, not retyped (`runtime/conv/include/saguaro/conv/store.hpp:109`, `include/saguaro/config/tuning_table_generated.hpp:76`).
- No locks added, no nested acquire, no stdout/stderr interleaving change (only the pre-existing `settle` line and the load-time switch line); `cfg_.clock` is called even when off but is stateless/empty in production and unused by the off branch.
- `keep`/`keep_bytes` leave pass untouched (`runtime/conv/src/store.cpp:1223-1257`), as the report states; the give-way table (step 1) is untouched.
- No generated file changed: `serve/qfn_engine.py` and `include/saguaro/config/tuning_table_generated.hpp` are untouched (the latter is only included). No secrets, no paths outside the repo in added lines.
- No product-name decisions (D-069): no card-name checks anywhere in the diff.
- HIP/CUDA: no `.cu`/`.hip` file changed and no `.cu` includes `saguaro/conv/store.hpp`, so no HIP syntax check and no CUDA build apply. Verified by diff inspection, not by a manager action.

## Tests run by reviewer (CPU only, plan-named module only)

- `ctest --test-dir scratch/build -R '^store_test$'`: 1/1 passed (0.20 s).
- Direct `g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread` build of `runtime/conv/tests/store_test.cpp` + `runtime/conv/src/store.cpp` + `runtime/conv/src/session_io.cpp`: rc 0, `store_test: ok`.
- `cmake --build scratch/build --target saguaro_host -j 6` (includes `app/model_host/host_main.cpp`): built clean.

## Still needs a card (manager only)

- `SAGUARO_HOST_RECENT_S=1` with two chats in the agent-gap pattern (5–60 s gaps): recent chat stays, longer-idle chat parks, restore without penalty beyond usual park/restore.
- The 120 s `recent_s` value itself (unmeasured; P0 agent-gap measurement).
