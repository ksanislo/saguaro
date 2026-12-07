# REPORT-int134b-nits — four small fixes from the Sonnet review of int-134b

Task: `PLAN-int134b-nits.md` (base: saguaro/int-134b, 33e11cb66; the review itself,
`plans/q1/int-134b/REVIEW-MERGES.md`, is not in the worktree nor in any branch's history I could find).
Small, exact changes; one commit per step; this report last.

No GPU was run anywhere in this task: no CUDA/HIP test binary, no engine run, no `nvidia-smi`. GPU code was
built (the plan's own sm_75 build) and the named CPU-only tests were run, one at a time. No attribution
lines; `git add` named the changed files only; `serve/qfn_engine.py` untouched (no `serve/` change, so no
re-extraction owed). The GPU runs are the manager's and are listed in §6.

## 0. The setup state (before step 1)

The worktree's branch `saguaro/q1-int134b-nits` was cut at 0c4602e87 — an **ancestor** of the plan's base
33e11cb66, 175 commits behind it. Fast-forwarded (`git merge --ff-only 33e11cb66`; clean tree, nothing
lost) so the plan's line references land where the review saw them. All four step commits sit on the true
base.

## 1. What changed

| Step | Commit | Files | What |
|---|---|---|---|
| 1 | `d01fd5541` | `docs/SETTINGS.md`, `engines/qfn/src/program/generate.cpp`, `engines/qfn/src/program/idle_reclaim_test.cpp`, `engines/qfn/CMakeLists.txt` | The qe1 x qe4 park bar's first-tick rule: **the engine already carries the plan's restored rule** (finding below); the stale "first tick" wording fixed in both places it sat, and the qe1 x qe4 shape added to qe1's CPU unit test |
| 2 | `4e299bcd9` | `docs/SETTINGS.md` | The `SAGUARO_DS4_READER_PIN` row drops "`DS4_READER_PIN` works too" — the code reads only the SAGUARO_ name |
| 3 | `37cd12e61` | `docs/SETTINGS.md`, `docs/HY4-FLASH.md` | Rows for `SAGUARO_HY4_RMS_SPLIT` and `SAGUARO_HY4_HC_SPLIT` (the base's CHANGELOG carried them; the docs did not) |
| 4 | `cd4db2933` | `engines/qfn/src/prefill/gemm.cu`, `tools/test_repeatable_switches.py` | `SAGUARO_GEMM_AUTOTUNE` found **not** bit-identical → gated off under `--repeatable`, reclassified NEUTRAL → REVIEW |
| — | this | `REPORT-int134b-nits.md` | This report (force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way) |

## 2. Step 1 — the qe1 x qe4 park bar: the fix was already in the base

The plan's finding: with `SAGUARO_VRAM_GIVEWAY=1` and `PARK_S=0` a kept slot parks on its FIRST sighting
(`idle_s = 0` passed when `see()` is false; bar 0 → `0 >= 0`). That was the state **before 2729cb7a2**
("qe batch merge: the first tick of a kept stretch is skipped, not idle 0 s - with qe4's park bar at 0 a
slot parked on the tick its reply ended (review: the Mac agent)"), which replaced
`const double idle_s = cont ? … : 0.0;` with `if (!cont) continue;`. 2729cb7a2 **is an ancestor of the
base** (the 84th line of the base's log), so the plan's "restore" needed no engine change: the guard sits at
`engines/qfn/src/program/generate.cpp:21192` in `eidle_tick`, exactly the rule the plan describes (a kept
slot's first tick is skipped; with a 0 bar it parks on the next tick, one 500 ms of continuity later —
`eidle_tick` runs at most every 500 ms).

What the step delivered instead:

- **The wording.** The rule's behaviour ("one more 500 ms tick of continuity first") contradicted two
  sentences that still said "first tick": `docs/SETTINGS.md`'s `SAGUARO_VRAM_GIVEWAY` row (the plan named
  this one) and the identical sentence in the comment above the bar in `generate.cpp` (the plan did not
  name it — disclosed; it is the same claim, three lines above the guard, and leaving it would have the
  comment contradict the code). Both now say a kept slot parks under pressure after one more 500 ms tick of
  continuity, the first tick of a kept stretch skipped, not idle yet.
- **The unit test** (the logic is reachable off-card — the decision is the pure `idle_reclaim` +
  `SlotIdleSeen` pair). `engines/qfn/src/program/idle_reclaim_test.cpp` (qe1's test) gains the qe1 x qe4
  section: a 0 bar passes at idle 0 (`idle_reclaim(0.0, …, timer 0.0) == Timer` — why the first tick must
  be skipped), and one kept slot driven tick by tick through `SlotIdleSeen` + `idle_reclaim` with the bar
  at 0 is `None` on its first sighting and `Timer` one 500 ms tick on; a stretch that stops being kept
  starts over. `CMakeLists.txt`'s comment for the test names the new section. The test compiles and passes
  CPU-only (`g++ -std=c++20 -I engines/qfn/include`, "idle_reclaim_test: all passed").

## 3. Step 2 — the DS4_READER_PIN row

`src/ds4/ds4_model.cu:5737` is the one and only `getenv` of the switch (`SAGUARO_DS4_READER_PIN`; no
fallback anywhere in `src/` — `READER_PIN` greps to that one read plus comments). The row's
"`DS4_READER_PIN` works too" promised a name the engine never reads; the sentence is gone. The rest of the
row (on by default, the pinning rule, the load's line, `0`: off) matches the code.

## 4. Step 3 — the HY4 split rows

Read from `src/hy4/hy4_kernels.cu` (the switches the base's own commit 33e11cb66 announced in the
CHANGELOG but no doc carried):

- **`SAGUARO_HY4_RMS_SPLIT`** (on; `0`: the one-block kernel as before) — upstream #1312 (port commit
  d6a1358ea). `rmsnorm()`'s split path (`rms_a` + `rms_b`) for up to 32 rows of 1024-4096 values (a
  decode's window): a row's squares summed in `rms_kernel`'s own order over eight warps (pass a, grid
  (4, rows) of 2 warps), then the 8 sums joined as `block_sum`'s second step and the row scaled and rounded
  as before (pass b; the same element a thread, so in place works). Needs `SAGUARO_HY4_RMS_AHEAD` (on).
  The same sums in the same order: the same bits (the kernel's own comment).
- **`SAGUARO_HY4_HC_SPLIT`** (on; `0`: the one-block kernel as before) — upstream #1310 (port commit
  944e5379a). `hc_pre()`'s split path (`hc_fin_a` + `hc_fin_b`): a token's sums made in `hc_fin`'s own
  order over four blocks of four warps (pass a), then the 16 sums joined and the row normed and int8-rounded
  as `hc_fin`'s end (pass b). The same products and sums in the same order: the same bits.

`docs/SETTINGS.md` gains two rows beside `SAGUARO_HY4_HOT` / `SAGUARO_HY4_SLOT_BG_GB`; `docs/HY4-FLASH.md`
gains a bullet after the #1122 token-window bullet. History note: 5536052f9 (Nov 29) had added the two
names to the old un-prefixed "token window's A/B switches" row and 7987caf84 reverted it two hours later in
the bulk-revert wave, no reason given — the new rows are the SAGUARO_-prefixed names beside the other HY4
rows and describe what the code does today. `tools.test_settings_doc` passes (5 tests OK): the two names are
engine-read, outside the test's serve/saguaro.py scan and its `ENGINE_CHECKED` list, so the rows add no
obligation there (see open question 4).

## 5. Step 4 — SAGUARO_GEMM_AUTOTUNE: found NOT bit-identical → gated off under --repeatable

The question: are the autotune's candidate kernels bitwise identical (`engines/qfn/src/prefill/gemm.cu`,
qe3)? **No — not provably, on any of the three candidate sets:**

- **HIP** (`autotune_sweep_hip`, gemm.cu:1752): up to 16 hipBLASLt heuristic solutions per shape against
  the plain hipBLAS call — different kernels (different tiling/accumulation per solution id); no
  bit-identity claim anywhere in the tree.
- **CUDA sm_70-7.4, BF16** (`autotune_sweep_cuda`, gemm.cu:1901): "cublas" (cuBLAS's BF16 GEMM) against
  "fp16tc" (bf16→fp16 conversion, then the FP16 GEMM) — different input formats and kernels; the dispatch's
  own comment (gemm.cu:1314-1319) calls it "the one card range with a choice", with no bit-identity claim.
- **pre-sm_75 Pascal, FP16** (gemm.cu:1904-1906): "fp16" against "fp32" — the one place a bitwise claim
  exists: `dense_f32_min_t`'s comment says the two agree bitwise only at and above its per-shape thresholds
  ("well above the T where the two stop agreeing bitwise"), and the sweep measures only inside that reach.
  But the claim is empirical, shape-limited, and its verification — `gemm_f32_parity` — is a GPU test never
  run in this tree (the qe3 review f05acfd1d lists it for the manager).
- The switch's own comment (gemm.cu:218-220) already says the sweep "changes which kernel answers a shape
  (across machines the answers can differ at near-ties - the reason the shipped hipBLASLt table was held
  back)", and the sweep is timing-based (2 warmups + 3 timed reps, the mean): a near-tie winner can flip
  between first starts. Under `--repeatable` — the same prompt, the same tokens, every start — a
  timing-picked kernel selection that can change bits must be off.

So, per the plan: **gated off and reclassified.**

- `engines/qfn/src/prefill/gemm.cu`: `autotune_switch()` (gemm.cu:237) returns false under
  `strata::program::repeatable()` (gemm.cu:242; `strata/program/repeatable.hpp` included) — the
  `generate.cpp:266` pattern. That one gate covers every functional path: `autotune_init` returns early
  (gemm.cu:309, the table never loads or sweeps, `mode` stays 0, so `autotune_winner` returns nullptr at
  all three dispatch sites — gemm.cu:531, :1319, :1440 — and the default routes run), and the HIP state's
  `lt_autotune` is false (gemm.cu:485). The ordering holds: `apply_repeatable` sets the flag at start
  (generate.cpp:3953) and the switch's static lambda first runs at `Gemm::init` (prefill init,
  generate.cpp:26876) — repeatable.hpp's documented contract ("the mode is decided once, at start, before
  any of those lambdas first runs").
- **Two pointers the plan got slightly wrong, disclosed:** (a) the gate at `generate.cpp:266` is
  `SAGUARO_ELASTIC_SLOTS_GIVE`'s (`elastic_give_env`), not VRAM_GIVEWAY's — `SAGUARO_VRAM_GIVEWAY` itself
  is not repeatable-gated and is NEUTRAL in the test (it changes timing, not bits); the same
  `repeatable()` pattern is what step 4 used. (b) `generate.cpp:5408` also reads the switch (to set the
  table's home beside the expert profile) and is left alone — inert without the switch (the path is never
  loaded or saved once `autotune_init` returns early); see open question 3.
- `tools/test_repeatable_switches.py`: `SAGUARO_GEMM_AUTOTUNE` moved NEUTRAL → REVIEW, the entry saying
  what the mode does with it ('forced off: the sweep changes which kernel answers a shape and its
  candidates are not bit-identical (autotune_switch, gemm.cu)'). The module's overlap/staleness/coverage
  checks all stay green (5 tests OK).

## 6. Verification — what ran, and the manager's GPU list

CPU-only, in this worktree:

- **The plan's QFN build**: `nice -n 19 tools/qfn/build.sh scratch/build-int134b-nits --arch 75` — the
  setup's probe took `/usr/local/cuda`'s nvcc with the default g++; the build's own getter fetched
  llama.cpp at the pin (3cf0325) into `third_party/` (gitignored; network was available); engine 8 files in
  12:45; binary `scratch/build-int134b-nits/qfn/saguaro-qfn` (108 MB), stamp `QFN-BUILD.json`
  (src a1f1a3d9a7d615ac, archs [75]). **No new warnings**: gemm.cu compiled clean; generate.cpp's one
  warning (unused variable `w` at :17526) is pre-existing (4f780fe71, the engine import); the log's other
  warning lines are the known pre-existing set (native_mmvq.cu 147, native_bf16.cu 32, iq_kernels.cu 32,
  …). The binary was compiled, never run.
- **`tools.test_settings_doc`**: 5 tests OK (run after step 3 and again at the end; repo root,
  `/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=`).
- **`tools.test_repeatable_switches`**: 5 tests OK (run after step 4 and again at the end; same python).
- **`idle_reclaim_test`** (step 1's extended test): `g++ -std=c++20 -I engines/qfn/include` compile + run,
  "idle_reclaim_test: all passed".

The manager's GPU list (none run here):

1. **Step 4's gate on a card**: with `SAGUARO_GEMM_AUTOTUNE=1` and `--repeatable`, the engine log must
   carry no "saguaro prefill: gemm autotune" line and the dispatch must run the default routes — observable
   on HIP with hipBLASLt or CUDA 7.0-7.4, where the sweep would otherwise measure; the reverse arm
   (switch on, no `--repeatable`) still sweeps and loads as before.
2. **Step 1's rule on a card** (optional — the qe4 give-way card batch's territory): with
   `SAGUARO_VRAM_GIVEWAY=1` and `SAGUARO_VRAM_GIVEWAY_PARK_S=0`, a kept slot parks ~500 ms after its first
   sighting (one tick of continuity), not on the tick its reply ended.
3. **The qe3 card batch** (pre-existing, not owed by this task, but step 4's finding rests on the same
   unverified claims): `gemm_f32_parity`, the P40 pre-75 build + A/B, the gfx1201 HIP build + table A/B,
   the KL/identity gates.
4. Any engine run of the sm_75 binary built here is the manager's (the build is compile-only proof).

## 7. Open questions

1. **Step 1's review finding vs the base**: the plan's "restore" was already in the base (2729cb7a2, the
   Mac agent's fix — its message describes exactly the plan's bug). The Sonnet review
   (`plans/q1/int-134b/REVIEW-MERGES.md`) is not in the worktree or any branch's history I could find; if
   its step-1 finding was written against a different merge state, the manager may want to re-check the
   review's other findings against this base the same way (verified-present beats assumed-absent).
2. **The plan's "~266" pointer** names VRAM_GIVEWAY but the gate there is ELASTIC_SLOTS_GIVE's; if the plan
   meant `SAGUARO_VRAM_GIVEWAY` itself should also be gated under `--repeatable`, that is a separate
   decision (it is NEUTRAL in the test today: the give-way changes timing, not bits).
3. **generate.cpp:5408** still reads `SAGUARO_GEMM_AUTOTUNE` under `--repeatable` to set the table's home
   (inert — the path is never loaded or saved). Left alone for the minimal change; gate it too if the
   manager wants belt-and-braces.
4. **The two new SETTINGS.md rows are not in `ENGINE_CHECKED`** (the plan did not ask; that list is for
   names the R3 audit verified). Adding them would make `tools.test_settings_doc` enforce the rows.
5. **The Nov-29 revert** (7987caf84) of the earlier doc row for these two switches gave no reason (it rode
   a bulk-revert wave). If it had a specific objection, the manager should say — the new rows describe what
   the code does today.
6. **CHANGELOG**: the base already carries the two HY4 switches (33e11cb66); this task adds no new
   user-facing behaviour beyond the repeatable gate. The CHANGELOG owed at release is the manager's (house
   pattern).

## 8. Disclosures

- No GPU run: no CUDA/HIP test binary, no engine, no server, no `nvidia-smi`; the build compiled GPU code
  (the plan's own step) and nothing ran on a card.
- Worktree only, with one slip: an early `ls /usr/local` during toolchain discovery listed a path outside
  the worktree (before I re-read the rule); nothing else outside was read, listed or written — the build's
  own probe and the plan's `.venv` python are the plan's commands. Temp files and command output are under
  `scratch/` (the build dir, the build log, the compiled test); `build-engine.log` at the root is the
  build tool's own output location (gitignored).
- The branch fast-forward of §0 (the worktree was cut 175 commits behind the plan's base).
- The report is force-added past the shared `info/exclude` that names `REPORT-*.md` (`git check-ignore`
  confirms the rule) — the house way. `PLAN-int134b-nits.md` stays uncommitted (untracked, the house
  pattern).
- `scratch/idle_reclaim_test` is the step-1 test's compiled binary (g++, CPU); the CMake target
  `idle_reclaim_test` builds the same source in any engine build tree.