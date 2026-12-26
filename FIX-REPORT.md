# FIX-REPORT — host-wait-shortfall-142 (fix role, 12-25)

Fixes for REVIEW-RESULT.md's FIX-FIRST findings (F1, F3) and the earlier review's nits. No GPU
used for anything: no CUDA/HIP test binary run, no engine started, no nvidia-smi; only CPU builds
and CPU-only tests. Worktree-only; temp files under scratch/.

## FIX-FIRST findings

### F1 — serve/test_model_host.py still expected the old give / take-back wording — FIXED (c94879372c)

Commit 9e94366b78 relabelled the host's give / take-back lines as `mem.give` / `mem.take_back`
(app/model_host/host_plan.hpp:462-465, :481-482); the two assertions in
`HostFakeCardsTest.test_book_as_used_the_cache_gives_way` still read the old wording.

- serve/test_model_host.py:984: `card 1: the expert cache gave way [\d.]+ MiB` ->
  `card 1: mem\.give owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=\d+`
- serve/test_model_host.py:996: `card 1: the expert cache took back [\d.]+ MiB` ->
  `card 1: mem\.take_back owner=expert cache bytes=\d+ \([\d.]+ MiB\) for_conv=none`

Grep of the tree for other readers of the old wording (`gave way` / `took back` beside the host's
cache lines): none — the only two hits were these lines. (The other `gave way` / `took back`
matches are QFN/Metal/DS4 engine logs and their own tests, untouched by this branch; the owner
name `expert cache` is the default `CacheFit` name, host_plan.hpp:410, which the NemoChonk fake
uses; Glimmer's `host-held weights:` line is asserted in host_place_test.cpp's `budget_log_cases`,
already on the new wording.)

Ran serve/test_model_host.py whole (the review's ask), with ctest's `host_e2e_py` +
`host_fake_cards_py` environments (MODEL_HOST_TEST_TOY / _FAKE / _FAKE_PACK / _NC_RUN /
_GLM_BIN / _GLM_PACK, binaries built from scratch/build with the CPU-only configure; log:
scratch/test_model_host_fix.log). Last line:

    OK (skipped=7)

(Ran 52 tests in 134.083s; the 7 skips are the environment's: no jinja2 for the server half, and
the NemoChonk card-run class needs MODEL_HOST_TEST_BIN — a real card, the manager's.)
`test_book_as_used_the_cache_gives_way` itself: ok.

### F3 — SAGUARO_HOST_WAIT_ON_SHORTFALL documented nowhere — FIXED (f118d8cb00)

One row added to docs/SETTINGS.md's settings table (after `SAGUARO_SCHEMA_REFS`), in the house
shape (name | default | what it changes): off by default; `1` = a chat short of memory past its
card's cache floor holds its row and retries on the host's hold timer (500 ms in production)
instead of ending with a `memory` finish; only `length` at `max_cells`, a cancel, or a failure no
room can fix ends it; the start's one `[host] SAGUARO_HOST_WAIT_ON_SHORTFALL is on: ...` line.
Facts taken from the code and REPORT-host-wait-shortfall-142.md (host_main.cpp:931-935,
host_loop.cpp:558, host_loop.hpp:73-77). No host section existed in SETTINGS.md before; the row
joins the main table like every other switch. (serve/env_switches.py needs no change: its scan
covers src/ and engines/ only, and app/model_host is not in it — the branch's other host reads
confirm that: SAGUARO_STEP_LANES is likewise absent.)

## The earlier review's nits

- **Retry rides the 500 ms hold timer, not the quiet point** — NOT CHANGED, per the reviewer's own
  "No change needed": `on_quiet` only runs when no row is held (host_loop.cpp:191), so the hold
  timer is the only retry wake; the report's open question already flags it.
- **No time bound on a within-`max_cells` wait** — NOT CHANGED: matches the plan's own end-list
  and QFN's `grow_path`; the reviewer accepts it behind the off-by-default switch and asks the
  manager to confirm (card run below). A bound would be a new switch, a manager decision.
- **`mem.give` logs a bytes=0 line when the card refused (`got || failed`, host_plan.hpp:461)** —
  NOT CHANGED: pre-existing condition, and the line is the only record of a refusal that is not a
  floor refusal (the floor line fires only when `want > cap`); its `(the card refused it)` suffix
  explains the bytes=0. The reviewer labelled it cosmetic; dropping the line would lose the
  refusal record, so the cheap "fix" is the worse change.
- **No `rank` in the give line** — NOT CHANGED: rank needs the step-1 broker wiring
  (`CardBudget` is not the broker); PLAN item 2 requires only owner, bytes and the chat, and the
  report explains why no rank is invented.
- **"Glimmer and NemoChonk both covered" by owner-name string only, not the real family
  `give_way`/`take_back`** — NOT CHANGED: a family-level check is card-run territory (real cards,
  GPU); listed for the manager below.

## HIP / CUDA

- **HIP**: no file the branch changed (or the fixes touched) has a HIP part — all are host C++
  (app/model_host, runtime/sched, runtime/conv, their tests), one Python test and one doc — so no
  `hip_syntax_check.py` run was needed and none was configured (the review reached the same
  finding; the integration runs the toolchain sweep once).
- **CUDA**: the branch's C++ lands in `saguaro_host`; re-ran the review's configure's build
  (`cmake --build scratch/build-cuda -j 6 --target saguaro_host`, nvcc 13.1 at
  /usr/local/cuda-13.1/bin/nvcc, 6 jobs): `ninja: no work to do` — the tree is unchanged since
  the review's clean CUDA-enabled build of that target (REVIEW-RESULT.md, "Checked, no findings").
  No .cu source is touched, so no other CUDA target is implicated.

## Tests run here (CPU only, one at a time)

- serve/test_model_host.py whole (fake-card envs above): `OK (skipped=7)` — the review's F1 ask.
- `./scratch/build/host_loop_test`: `host_loop_test: OK` (both seats; plan's test module).
- `./scratch/build/host_place_test`: `host_place_test: 238 checks, 0 failed` (plan's test module).
- `cmake --build scratch/build-cuda -j 6 --target saguaro_host`: no work to do (see above).
- No C++ changed by the fixes, so no rebuild of the CPU targets was needed (the binaries predate
  only the Python/doc commits).

## GPU tests left to the manager (none run here)

From REPORT-host-wait-shortfall-142.md §"Card run the manager needs", plus the nit above:

1. `SAGUARO_HOST_WAIT_ON_SHORTFALL=1`, NemoChonk and Glimmer, on 4xT4 / 1xP40 / RX 9070 XT: two
   long chats past the cache floor — waits, no `memory` finishes, both complete `length` with
   tokens identical to the switch-off run; a chat held by foreign pressure then freed; a cancel
   while waiting; wait latency / starvation behaviour.
2. Switch off: the old `memory` end still happens (regression check).
3. Step 9 on both families: `mem.give` lines carry the right owner/bytes/`for_conv` through the
   real `give_way`/`take_back` (not only the generic format), and a quiet point after the chats
   shrink prints `mem.take_back`.

## Commits

- c94879372c — F1: serve/test_model_host.py's two assertions on the new mem.give / mem.take_back lines.
- f118d8cb00 — F3: docs/SETTINGS.md row for SAGUARO_HOST_WAIT_ON_SHORTFALL.