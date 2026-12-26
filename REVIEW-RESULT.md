# Review: host-idle-order-142 (re-review after FIX-FIRST fixes)

MERGE

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; no SPEC rule ids apply to the files changed)

## Plan conformance (PLAN-host-idle-order-142.md, base cb7477162d)

1. Chats idle longer than the recent time park before recent ones; oldest first inside each group; agent gaps 5–60 s not idle — done (2908230eb1): `runtime/conv/src/store.cpp:223-242` (`idle_device_pick`, strict `>` bar at `recent_s`, unstamped epoch = recent, `stamp` LRU inside each group), wired into `park_for_room` (`runtime/conv/src/store.cpp:245`) and `settle`'s `--resident` pass (`runtime/conv/src/store.cpp:1209`); switch `SAGUARO_HOST_RECENT_S` at `app/model_host/host_main.cpp:956-960`, default off, one load log line.
2. A chat being saved, read or answered is never parked — done for the split-on park paths (`runtime/conv/src/store.cpp:238`: `busy` always, plus `save`/`fetch` when `recent_split` is on). The prior FIX-FIRST Major (save/fetch exclusion leaking into the off path) is fixed (0352687375) by gating on `recent_split`, restoring byte-identical off behaviour; the Minor log wording is fixed (f253ed991f, `runtime/conv/src/store.cpp:1211-1217`).
3. Tests with stamped turn ends: order, exact limit, all recent, all old, switch off changes nothing — done (ee1b08b8c8 + fix 0352687375): 11 new blocks in `runtime/conv/tests/store_test.cpp:203-371` (default, order, all old, all recent, exact 120 s bar, off, off+saving, busy, saving, unstamped, shortfall path).
4. Finish with REPORT-host-idle-order-142.md: what changed (file:line), tests with counts, what still needs a card — done (a31ca9c8c4, plus FIX-REPORT.md 3fdd1f2368). Card items are manager-only; none deferred here.

## Findings

None outstanding. The two findings from the previous FIX-FIRST review are verified fixed above.

Checked, no finding:

- Picker ordering, strict `>` exact bar, unstamped = recent, `self` exclusion, inside-group `stamp` LRU: correct (`runtime/conv/src/store.cpp:225-233`).
- `idle_at` stamped at turn end as claimed (`runtime/sched/src/host_loop.cpp:1521`, `:1562`); `config::kRecentS` (120 s) reused, not retyped (`runtime/conv/include/saguaro/conv/store.hpp:110`, `include/saguaro/config/tuning_table_generated.hpp:76`).
- Off path: only the `cfg_.clock` read is added (empty in production, unused by the off branch); exclusion and ordering match the pre-change `lru_idle_device` / `settle` lambda. `fetch` can never fire for a device pick (`Store::fetch` only runs for `Tier::file`, `runtime/conv/src/store.cpp:854-855`); kept for symmetry inside the split-on branch only, as FIX-REPORT.md states.
- No locks added, no nested acquire, no stdout/stderr interleaving change; `keep`/`keep_bytes` leave pass untouched (`runtime/conv/src/store.cpp:1225-1254`); give-way table untouched.
- No generated file changed (`serve/qfn_engine.py` and `tuning_table_generated.hpp` untouched); no secrets, no paths outside the repo in added lines; no product-name decisions (D-069).
- HIP/CUDA: no `.cu`/`.hip` file changed and no `.cu` file includes `saguaro/conv/store.hpp` (grep verified); `store.hpp`, `store.cpp`, `host_main.cpp` and the test are host C++ only, so no HIP syntax check and no CUDA build apply — verified by diff inspection, not deferred to a manager action.

## Tests run by reviewer (CPU only, plan-named module only)

- `cmake --build scratch/build --target store_test -j 6` — built clean; `ctest --test-dir scratch/build -R '^store_test$' --output-on-failure` — 1/1 passed (0.20 s).
- `cmake --build scratch/build --target saguaro_host -j 6` — up to date / built clean (includes `app/model_host/host_main.cpp`); no binary run.

## Still needs a card (manager only)

- `SAGUARO_HOST_RECENT_S=1` with two chats in the agent-gap pattern (5–60 s gaps): recent chat stays, longer-idle chat parks, restore without penalty beyond usual park/restore.
- The 120 s `recent_s` value itself (unmeasured; P0 agent-gap measurement).
