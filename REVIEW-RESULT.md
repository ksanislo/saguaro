# REVIEW-RESULT - bl4 re-review (MiniMax-M3.1 saved conversations with the DSpark drafter loaded)

Verdict: **MERGE** - the previous round's FIX-FIRST findings are all fixed and verified at HEAD
(`a98f1f999`): the HIGH (the propose() window clamp changing feature-OFF behaviour) is fixed at
`src/mm3/mm3_dspark.cu:445-451` so an ordinary run passes the base's full window again, the MEDIUM
(cross-window restore writing past the ring) is fixed at `src/mm3/mm3_model.cu:5203-5204` and
`src/mm3/mm3_dspark.cu:595-601`, and both cheap nits are taken at `src/mm3/mm3_model.cu:5495-5497`,
`:5306-5307` and `src/mm3/mm3_dspark.cu:541-544`. No new findings. The build is clean at HEAD, both
named CPU test modules pass, `tools/check_hip_compat.py` exits 0, and the feature-OFF path is
byte-identical to the base again. What remains is the manager's GPU batch (listed at the end - none
run here; no CUDA/HIP binary was executed, no engine started, no `nvidia-smi`).

Diff reviewed: `1bf3eb873..HEAD` - the four step commits (`323dca1db`, `2a25fb6da`, `db7ff47a4`,
`cadf31d95`), the previous review (`812125885`), the three fix commits (`254590807`, `490dd45b6`,
`36b61c04c`) and the fix report (`a98f1f999`), against `PLAN-bl4-mm3-saves-dspark.md`,
`REPORT-bl4-mm3-saves-dspark.md` and `FIX-REPORT.md`. Code over the base: 9 files, +464/-34.

## The previous round's findings, verified fixed

### HIGH (was: the clamp fired in the ordinary case) - FIXED, verified

`254590807`, `src/mm3/mm3_dspark.cu:445-451`. The room clamp now applies only when `fill_from > 0`
(a restore's nonzero run start); the empty-run case keeps `w = 0` (`fill_from > P`, `:446-447`); a run
from position 0 keeps `w = g.window` (`:445`, `:448` skips the clamp), exactly what the base passed
unconditionally (`git show 1bf3eb873:src/mm3/mm3_dspark.cu:394` - verified). The fix's premise holds:
every solo forward feeds the drafter's context (`src/mm3/mm3_model.cu:4836-4838` - `draftm && !rows`;
`--parallel` turns the drafter off with a NOTE, `src/mm3/mm3_model.cu:2199-2202`), so an ordinary run
always has `fill_from = 0` before any `propose`, and the initial/reset state is the empty case
(`kNoRun`, `src/mm3/mm3_dspark.cu:142-143`, `reset()` `:644-647` - both `> P`, so `w = 0`, and both
attention kernels emit 0 on an empty key range). With `fill_from > 0` the clamp keeps every `lo[t]`
at or above the run's first position (room = P - fill_from + 1 gives `lo[t] = fill_from + t`), and
when room >= window the kernel's own `max(0, ...)` already keeps reads at or above `fill_from`. So
draft tokens and DSpark acceptance on a run that never saves or restores are byte-identical to the
base with `SAGUARO_MM3_SLOT_DIR` unset - the brief's feature-OFF requirement - and the plan's card
batch acceptance-vs-un-restarted arms compare like with like again. The comment (`:437-444`) records
why the three cases split.

### MEDIUM (was: the geometry check omitted `window`) - FIXED, verified

`490dd45b6`. `hs.window == (uint64_t) dg.window` added at `src/mm3/mm3_model.cu:5204` (the review's
first option) and at `Draft::state_load`'s own re-check, `src/mm3/mm3_dspark.cu:597` (the API's
contract, named in the error at `:598-599`). A cross-window restore now takes the reset path
(`src/mm3/mm3_model.cu:5209-5210`) - the posture `REPORT-bl4-mm3-saves-dspark.md:113-115` promises -
instead of handing `state_load` an `m_use` past the ring. With the check, `m_use <= m_file <=
hs.rows <= hs.window` (the codec's own bound, `src/mm3/mm3_state_gate.hpp:95`) `== this run's
window < ring`, so `ring_runs`' "a span wraps at most once" assumption holds and no `cudaMemcpy`
(`src/mm3/mm3_dspark.cu:628`) can leave the `kc`/`vc` allocation. A same-pack restore is unaffected
(the window is the pack's `dspark.dflash.sliding_window`, default 4096, equal on both runs). The
clamp-at-ring alternative was not taken; placement is position-correct for any ring size, so nothing
is lost. The malformed-header case stays bounded: the geometry check runs before any `sbuf.resize`
(`src/mm3/mm3_dspark.cu:616`), so a corrupt file cannot drive a host allocation past the running
pack's geometry.

### Nits - FIXED as the review named them

- `park_end` and `park_begin`'s `bail` clear `dsegs`/`dsec_dst` (`src/mm3/mm3_model.cu:5495-5497`,
  `:5306-5307`). Ordering is sound: in `park_end` the clears follow the park-stream syncs and precede
  the `live.store(false, release)` (`:5498`), so a concurrent `park_begin` cannot take a half-torn
  job; in `bail` `live` was never set. `dhdr` deliberately stays - justified: `park_begin` does not
  clear it on any path either (its no-drafter path nulls `dsec_dst`/clears `dsegs` at
  `src/mm3/mm3_model.cu:5290-5291` and lets `park_state` overwrite `dhdr`), and stale header bytes
  are never read (the worker reads `dhdr` only behind the `live` acquire and only when `dsec_dst` is
  non-null, `src/mm3/mm3_model.cu:5421-5423`).
- The `state_span` suffix-alignment comment is in (`src/mm3/mm3_dspark.cu:541-544`): the span ends at
  the last position because `fill_to == n - 1` in every reachable state - which is what the restore's
  `pos0 = file_rows - m_file` (`src/mm3/mm3_dspark.cu:607`) relies on. The invariant checks out:
  every solo forward feeds (`src/mm3/mm3_model.cu:4836-4838`), a gap or backwards feed restarts the
  run (`src/mm3/mm3_dspark.cu:411-413`), and picture conversations are never saved
  (`src/mm3/mm3_main.cpp:440`).

### Noted, no change needed

- The clamp and the window check are device-side; no host test can observe them. The manager's list
  below covers their measurement (FIX-REPORT item 4 is the HIGH's direct A/B).
- `FIX-REPORT.md`'s "diff over `812125885`: 2 files, +27/-8" is accurate for `src/` (verified:
  `git diff 812125885..HEAD --stat -- src/`); `FIX-REPORT.md` itself (+106, commit `a98f1f999`) is
  outside the claimed scope.
- `FIX-REPORT.md` and `REVIEW-RESULT.md` are committed; `PLAN-*.md`, `REPORT-*.md` and
  `REVIEW-BRIEF.md` are excluded via the shared `info/exclude` and untracked - the plan's "never
  commit REPORT/PLAN files" (line 29) is honoured, and the review-cycle docs follow the house way the
  previous review commit (`812125885`) set. No attribution lines in any commit (grepped `%B` over
  `1bf3eb873..HEAD`).

## Checks that passed (re-run at HEAD, `a98f1f999`)

- **Build**: incremental `cmake --build scratch/build-bl4 --target maya-mm3 mm3_state_gate_test
  mm3_slots_test` at `nice -n 19`, `-j 39` - rc 0; the touched `.cu` objects
  (`mm3_dspark.cu.o`, `mm3_model.cu.o`) are newer than their sources (the coder's 10:01-10:02 build
  compiled the fixes; this run confirmed up-to-date), `saguaro-mm3` links (32.6 MB). No warning in
  any file the branch touches (the two pre-existing ones sit in `mm3_os.hpp` / `mm3_kernels.cu`,
  empty diff over the base).
- **Tests** (the plan's two modules, one at a time): `ctest --test-dir scratch/build-bl4 -R
  "mm3_state_gate"` - 1/1 Passed; `ctest ... -R "mm3_slots"` - 1/1 Passed. The state-gate test pins
  the rule (`tests/mm3_state_gate_test.cpp:28-29`), both notes (`:32-34`), the target sizes, the
  header round-trip, `dspark_section_bytes` following the header's `rows` (`:68-86`) and every
  `dspark_header_ok` refusal including `rows > window` (`:88-104`).
- **`tools/check_hip_compat.py`**: exit 0 - "every CUDA name and header the HIP build compiles has a
  mapping, no inline PTX, and no void* arithmetic" (the one SyntaxWarning is the tool's own,
  pre-existing; the tool is untouched by the branch).
- **Feature OFF byte-identical**: with `SAGUARO_MM3_SLOT_DIR` unset no save/park/section code runs
  (the SlotStore never fires); the only unconditional new path is the run bookkeeping in
  `context_finish` (two comparisons, no output, no device work) and the `propose` clamp, which now
  passes the base's window for every run from position 0. `state_ok_rule`'s change
  (`src/mm3/mm3_state_gate.hpp:34`) only affects a run that asks to save.
- **Locks/threads/stdout**: no new mutexes; the `ParkJob` section fields are staged on the serve
  thread before `live.store(release)` (`src/mm3/mm3_model.cu:5290-5294`, `:5328`) and read by the
  worker after the acquire (`:5334`, `:5421-5440`); the move ctor carries `dhdr`/`dsec_dst`/`dsegs`
  (`:565`); the draft's ring copies ride the head GPU's park stream behind its gate and `done[head]`
  is re-recorded after them on the same FIFO stream (`:5428-5445`), the wait loop covering every copy
  (`:5450-5458`). No new stdout lines anywhere in the diff (the only `printf` is the test's own "ok"),
  so no interleaving.
- **Generated files**: `serve/qfn_engine.py` and `src/mm3/mm3_main.cpp` untouched (empty diff), so
  the `serve/test_new_engines_ui.py:1022-1023` pins and the `env("MM3_SLOT_DIR")` count hold.
- **File/park layout**: unchanged from the previous review's verification - the park image is
  byte-identical to `state_save`'s output for the same n (per layer K/Ks/V/Vs/ic then the section
  header + rows, `src/mm3/mm3_model.cu:5370-5404`, `:5051-5085`, `park_state`
  `src/mm3/mm3_dspark.cu:648-667` vs `state_save` `:555-588`); `park_bytes` adds the same
  `state_bytes(n)` the caller leases (`src/mm3/mm3_model.cu:5226`, `src/mm3/mm3_main.cpp:707-715`),
  `park_begin` re-checks (`:5234-5238`). The restore caller closes the file right after `state_load`
  (`src/mm3/mm3_main.cpp:810-811`), so a reset path's unconsumed section bytes are harmless.
- **Docs**: the plan's two spots are present and match the new rule - `docs/SETTINGS.md:2109` (the
  slot family row, defaults off/1024/64/7 as `SlotStore` reads them, `src/mm3/mm3_main.cpp:500-502`)
  and `docs/FEATURES.md:481` - plus the `docs/DIVERGENCE.md:304-313` item-6 correction.
- **No paths outside the repo, no secrets**: the diff adds none; the `/opt/llm/var/<model>/sessions`
  example in the docs matches the file's existing style (a runtime path, not a build dependency).

## GPU tests left to the manager (none run here - no CUDA/HIP binary, no engine, no nvidia-smi)

All against `a98f1f999` (the fixes are in), on mangonel, MiniMax-M3.1-Flash-Maya-S solo with DSpark -
the plan's CARD BATCH plus the fix round's additions, as `FIX-REPORT.md:89-105` lists:

1. A 20K conversation, restart, continue: the restore line appears, greedy tokens equal an
   un-restarted run, and the "DSpark kept X of Y" line (`src/mm3/mm3_main.cpp:1273`) within a few % of
   the un-restarted run - with the HIGH fix in, the acceptance arms finally compare like with like.
2. An OLD file (no section) restores and drafts: window reset - weak drafts until `window` new
   positions, then normal.
3. The park-path restore (`SAGUARO_MM3_PARK_MB` on, eviction mid-run, read back) and a save after a
   restore (the short-run `state_span` rows path).
4. The HIGH fix's direct measurement: a short-conversation (< 4096 positions) acceptance A/B before
   vs after `254590807` - acceptance should move toward the un-restarted baseline's.
5. The MEDIUM's measurement, if a second DSpark pack with a different `sliding_window` exists for the
   same target: the cross-window restore - expected: the window resets (weak drafts, then normal), not
   corruption.
6. The HIP build of `maya-mm3` on a ROCm host (the compat check passed here; the compile was not run).