# FIX-REPORT — host-idle-order-142 review fixes

Base for the review: `REVIEW-RESULT.md` (base `cb7477162d`). CPU only: no GPU
test binary, engine, or `nvidia-smi` was run. Only the plan-named test module,
`store_test`, was run. Commits: `0352687375` (Major), `f253ed991f` (Minor).

## Findings

### Major — `save` (and `fetch`) exclusion leaked out of the switch

Chosen fix: (a) gate the exclusion on `recent_split`, so the switch off is
byte-identical to the pre-change picker (`lru_idle_device`, which excluded
only `busy`). Option (b) — keeping the guard always on and rewriting the
header comment, `docs/SETTINGS.md` and the REPORT — was not taken: the
header, `docs/SETTINGS.md:338` and `REPORT-host-idle-order-142.md:27` all
promise "off: the plain LRU by `stamp`, as before", and plan step 3
("the switch off changes nothing") pins that; gating restores the promise
without changing any documented text.

- `runtime/conv/src/store.cpp:238` — the skip condition is now
  `x == self || x->busy || x->tier != Tier::device ||
  (cfg_.recent_split && (x->save || x->fetch))`.
- `runtime/conv/include/saguaro/conv/store.hpp:262-265` — the
  `idle_device_pick` comment now states the save/fetch exclusion is part of
  the split and that off keeps the pre-change picker.
- `runtime/conv/tests/store_test.cpp:318-336` — new `recent_off_saving`
  block: split off, a saving stamp LRU (`begin_save`, `resident` 2 of 3)
  parks, exactly as the pre-split picker picked it. This pins the off side
  the pre-existing saving test (`:300-316`, split on) did not cover.
- No change needed in `runtime/conv/include/saguaro/conv/store.hpp:103-109`,
  `docs/SETTINGS.md:338` or `REPORT-host-idle-order-142.md`: they already
  describe the off path as unchanged, which the code now matches.
- `fetch`: no read test was added, and none is possible for a device park —
  `Store::fetch` only runs for `Tier::file` records
  (`runtime/conv/src/store.cpp:852-854`), while the picker only picks
  `Tier::device` records. The `fetch` term is kept only for symmetry with
  `save` inside the split-on branch; it can never fire there.

### Minor — `--resident` log still claimed LRU with the split on

- `runtime/conv/src/store.cpp:1211-1217` — `settle()`'s `--resident` pass
  now prints "a chat goes to RAM" when `recent_split` is on (the pick is
  old-before-recent, not necessarily the stamp LRU) and keeps the
  "the least recently used goes to RAM" wording when the split is off.

No other findings: the review's "Checked, no finding" items needed no change,
and there were no other nits.

## Tests

- `cmake --build scratch/build --target store_test -j 6` — built clean.
- `ctest --test-dir scratch/build -R '^store_test$' --output-on-failure` —
  1/1 passed (0.19–0.20 s), after each fix commit. The module now has
  11 new recent-split blocks (the original 10 plus `recent_off_saving`).
- `cmake --build scratch/build --target saguaro_host -j 6` — built clean
  (one pre-existing unused-function warning in
  `runtime/serve/src/engine_server.cpp:51`, untouched by this branch).
  No binary from it was run.
- HIP/CUDA: no `.cu`/`.hip` file and no `.cu` include of
  `saguaro/conv/store.hpp` was touched — `store.cpp`, `store.hpp` and
  `store_test.cpp` are host C++ only, so no HIP syntax check and no CUDA
  build apply.

## What still needs a card (manager only)

Unchanged from the review; not run here and not deferred as a fix:

- `SAGUARO_HOST_RECENT_S=1` with two chats in the agent-gap pattern
  (5–60 s gaps): recent chat stays, longer-idle chat parks, restore without
  penalty beyond usual park/restore.
- The 120 s `recent_s` value itself (unmeasured; P0 agent-gap measurement).
