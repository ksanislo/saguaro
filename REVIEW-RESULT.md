# REVIEW-RESULT — int134b-nits (four small fixes from the Sonnet review of int-134b)

VERDICT: MERGE

Reviewed `git diff 0c4602e872a2b4e86fc0faba7f5ae5af103576f6..HEAD` against `PLAN-int134b-nits.md` and
`REPORT-int134b-nits.md`, per `REVIEW-BRIEF.md`. Read-only: nothing edited but this file. CPU-only: no GPU
test binary, no engine run, no `nvidia-smi`; the two plan-named test modules and step 1's CPU unit test were
re-run here.

## 0. Scope of the diff (the fast-forward, disclosed)

The brief's range includes 175 commits the coder fast-forwarded onto the branch before step 1 (report §0/§8):
the worktree was cut at 0c4602e87, an **ancestor** of the plan's base 33e11cb66 (verified with
`git merge-base --is-ancestor`), and 33e11cb66 is exactly the tip of `saguaro/int-134b` — the plan's own base,
already reviewed (the plan's header: these four fixes come from that review). The fast-forward is clean
(`--ff-only`, nothing lost, report §0's claim verified). The task's own changes are `33e11cb66..HEAD`:
8 files, +244/−5 — reviewed in full below. The fast-forward range (137 files) was scanned for secrets and
out-of-repo paths: the `api_key` hits are config-handling code (`cfg["api_key"] = a.api_key`), not values; the
one machine-specific path (`serve/test_qwen4_segments.py:23`, a `/Users/ken/...` tokenizer dir) is skip-guarded
(`:47 skipUnless(TOK_DIR.is_dir(), ...)`) and is int-134b history, not this task's.

## 1. Step 1 (d01fd5541) — the qe1 x qe4 park bar: wording + test

The plan's "restore" was already in the base — verified, not assumed:

- The guard `if (!cont) continue;` sits at `engines/qfn/src/program/generate.cpp:21192`, added by 2729cb7a2
  ("the first tick of a kept stretch is skipped, not idle 0 s ..."), verified an ancestor of the base. The
  500 ms tick bound the comment claims is real: `eidle_tick` returns early when `now - eidle_last < 500 ms`
  (`generate.cpp:21168`). With the bar at 0 a kept slot is therefore `None` on its first sighting (`idle_s` 0
  would pass `0 >= 0`) and `Timer` one tick on — exactly the rule the plan describes.
- The step's actual diff to `generate.cpp` is the comment at `:21184-21185` (one line becoming two) — comment
  only, no behaviour change; the new wording matches the code (verified against the guard and the throttle).
  `docs/SETTINGS.md`'s `SAGUARO_VRAM_GIVEWAY` row gets the same corrected sentence — verified accurate.
- The new test section (`engines/qfn/src/program/idle_reclaim_test.cpp:54-73`) was hand-checked against the
  headers it drives: `SlotIdleSeen::see` (`engines/qfn/include/strata/program/slot_idle.hpp:16-24` — first
  sighting returns false and sets `since`; a stretch continues only on equal stamp and n) and `idle_reclaim`
  (`engines/qfn/include/strata/program/idle_reclaim.hpp:41-47` — `idle_s >= timer_s` passes at 0 >= 0). All
  six CHECKs are valid, and the tick-by-tick loop mirrors the engine's own shape (`see` → skip if false →
  `idle_s` from `since` → `idle_reclaim` with the bar, cf. `generate.cpp:21191-21199`). Recompiled here with
  `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`: clean, "idle_reclaim_test: all passed", exit 0.
  `engines/qfn/CMakeLists.txt:1815-1816` is a comment-only change naming the new section.
- The missing trailing newline in `idle_reclaim_test.cpp` is pre-existing (base 33e11cb66 ends the same way —
  byte-checked), not introduced here.

## 2. Step 2 (4e299bcd9) — the DS4_READER_PIN row

`src/ds4/ds4_model.cu:5737` is the one and only `getenv` of the switch in the tree (grep of `src/` for
`READER_PIN`: that read plus comments; no fallback anywhere), and it reads only the `SAGUARO_` name. Dropping
"`DS4_READER_PIN` works too" from `docs/SETTINGS.md:1031` makes the row match the code. Correct.

## 3. Step 3 (37cd12e61) — the two HY4 split rows

Both rows read correctly against `src/hy4/hy4_kernels.cu`:

- `SAGUARO_HY4_RMS_SPLIT` (`:3329`): on by default (`!(getenv && [0]=='0')`), `0` → the one-block
  `rms_kernel<<<rows, 256>>>` (`:3341`). The split path needs `ahead` (`SAGUARO_HY4_RMS_AHEAD`, on) and
  `rows <= 32 && n <= kRmsPer*256 && n >= 1024` — with `kRmsPer = 16` (`:483`) that is the docs' "32 or fewer
  rows of 1024 to 4096 values". Pass a is grid `(4, rows)` x 64 threads = eight warps (`:3334`); pass b is the
  same element a thread as `rms_kernel`, so in place works (`:3336`, kernel comment `:524-528`). The
  "same sums in the same order, the same bits" claim is the kernels' own, already vetted by the bl50 review
  (7fff03664).
- `SAGUARO_HY4_HC_SPLIT` (`:3371`): on by default, `0` → `hc_fin_kernel<false><<<T, 512>>>` (`:3385`). Pass a
  is grid `(16/kFinSplitW, T)` x `32*kFinSplitW` = four blocks of four warps (`:3377`, `kFinSplitW = 4` at
  `:743`); pass b norms and int8-rounds (`:3378-3380`, kernel comment `:737-742`). Upstream refs #1312/#1310
  match the base's history (d6a1358ea, 944e5379a).
- Placement as claimed: the `docs/SETTINGS.md` rows sit beside `SAGUARO_HY4_HOT` / `SAGUARO_HY4_SLOT_BG_GB`
  (`:299-300`); the `docs/HY4-FLASH.md` bullet (`:144-150`) follows the #1122 token-window bullet.
- `tools.test_settings_doc` re-run here: 5 tests OK. The two names are engine-read but outside the test's
  `ENGINE_CHECKED` list (a one-way check: listed → documented), so the rows add no obligation — the report's
  open question 4 is accurate.

## 4. Step 4 (cd4db2933) — SAGUARO_GEMM_AUTOTUNE gated off under --repeatable

The plan's question ("are the candidate kernels bitwise identical?") is answered **no**, and the answer
checks out against the sweep code:

- HIP (`autotune_sweep_hip`, `engines/qfn/src/prefill/gemm.cu:1752`): up to 16 hipBLASLt heuristic solutions
  per shape against the plain hipBLAS call (`:1748-1751`) — different kernels, no bit-identity claim.
- CUDA sm_70-7.4 BF16 (`autotune_sweep_cuda`, `:1876`): `"cublas"` against `"fp16tc"` (`:1901`) — different
  input formats and kernels; the dispatch's own comment calls it "the one card range with a choice"
  (`:1316-1318`), no claim.
- Pre-sm_75 Pascal FP16 (`:1904-1906`): `"fp16"` against `"fp32"` — the one bitwise claim in the tree is
  `dense_f32_min_t`'s empirical, shape-limited threshold comment (`:1080-1085`: "well above the T where the
  two stop agreeing bitwise"), verified only by `gemm_f32_parity`, a GPU test never run in this tree.
- The sweep is timing-based — 2 warmups + 3 timed reps, the mean (`kSweepWarmups = 2`, `kSweepReps = 3`,
  `:1673-1674`; the timing helper's comment `:1690-1691`) — so a near-tie winner can flip between first
  starts. Under `--repeatable` it must be off. The plan's instruction ("if NOT provably identical, gate the
  autotune off ... and reclassify; say which you found") is followed, and the report says which was found.

The gate itself:

- `autotune_switch()` (`gemm.cu:237`) returns false under `strata::program::repeatable()` (`:242`, include at
  `:6`) — the same pattern as the mode's other gates. It is gemm.cu's one read of the switch (`getenv` at
  `:243`); the only other `getenv` in the tree is `generate.cpp:5408` (the table's home), left alone and
  verified **inert** under the mode: `st.path` is read only inside `autotune_init` (`:327-351`) and the
  sweeps, and `autotune_sweep` is called only from `autotune_init` (`:343`) — both unreachable once the gate
  makes `autotune_init` return at `:309`. The report's open question 3 is accurate.
- Coverage of every functional path: `autotune_init` returns early (`:309`), `mode` stays 0, so
  `autotune_winner` returns nullptr at all three dispatch sites (`:531` HIP, `:1319` CUDA BF16, `:1440`
  Pascal — all through `:259-263`), and the HIP state's `lt_autotune` is false (`:485`). Default routes run.
- Ordering holds: `apply_repeatable` sets the flag at `generate.cpp:3953` (inside `main`, `:3047`), before
  `prefill.init` at `generate.cpp:26876` → `prefill.cpp:1777` `gemm.init_external` → `autotune_init`
  (`gemm.cu:913`/`:963`) — the first evaluation of the static lambda is after the mode is decided, per
  `repeatable.hpp:93-97`'s documented contract ("the mode is decided once, at start, before any of those
  lambdas first runs"). Both the `--repeatable` flag and `SAGUARO_REPEATABLE=1` arrive through the same
  `apply_repeatable` (`generate.cpp:3951-3953`), so the gate covers both.
- The plan's "~266" pointer named VRAM_GIVEWAY but `generate.cpp:266` is `SAGUARO_ELASTIC_SLOTS_GIVE`'s gate
  (verified: the `repeatable()` line inside `elastic_give_env` is exactly `:266`) — the report discloses this,
  correctly, and `SAGUARO_VRAM_GIVEWAY` stays NEUTRAL in the test (timing, not bits), consistent with
  `tools/test_repeatable_switches.py:89-90`.
- `tools/test_repeatable_switches.py`: the name moved NEUTRAL → REVIEW (`:61`, removed from NEUTRAL at the old
  `:83`), the entry matching the module's REVIEW semantics ("what --repeatable forces ... each entry saying
  which"). Re-run here: 5 tests OK (classification, overlap, both staleness checks, the mode's own entry).

## 5. Cross-cutting checks (the brief's list)

- **Feature OFF unchanged:** steps 1-3 are docs, comments and a test — no behaviour code. Step 4's gate
  short-circuits to the identical `getenv` result whenever `repeatable()` is false (the lambda's next line is
  the original read, `gemm.cu:243-244`); with the switch unset the result is false either way. No other
  behaviour path touched.
- **Locks:** the gate reads a lock-free function-local static (`repeatable.hpp:93-97`); `autotune_init` still
  takes `st.mu` *after* the switch check (`gemm.cu:309-311`) — no nested acquire of the non-reentrant mutex.
  No new locks anywhere.
- **Threads / stdout:** no new threads, no new stdout/stderr writes (the gate adds none; the sweep's lines are
  unchanged and unreachable under the mode). The static lambda's first evaluation is single-threaded at start
  (section 4), and C++11 magic-static init is thread-safe regardless.
- **Generated file:** `serve/qfn_engine.py` untouched — the diff has no `serve/` change, so the
  source+generator rule is not engaged (report §0's claim verified against the 8-file diff).
- **Tests that exercise the change:** see the infos below — the two coverage boundaries (the engine's guard
  line; the GPU gate) are inherent to off-card reach and disclosed, with the on-card checks listed for the
  manager.
- **No paths outside the repo, no secrets:** the task's diff carries none. The fast-forward scan is in §0.
- **Commit hygiene:** four step commits + the report commit, each naming only its changed files (per-commit
  `--stat` checked); no `Co-Authored-By` / `Claude-Session` / `Assisted-by` trailers on any of the five
  (trailers scanned); the report is force-added past the shared `info/exclude` that names `REPORT-*.md`
  (exclude line 28) — the house way; `PLAN-int134b-nits.md` stays untracked (exclude line 27).
- **The build:** the coder's sm_75 build artifacts are consistent with the committed tree —
  `scratch/build-int134b-nits/qfn/CMakeFiles/strata_prefill.dir/src/prefill/gemm.cu.o` (17:22) is newer than
  `gemm.cu` (17:09, the step-4 commit's content); `build-engine.log:650` shows gemm.cu compiled with no
  warnings; generate.cpp's one warning (unused `w` at `:17526`, log line 1922) is verified pre-existing — the
  base carries the identical line. The binary was compiled, never run (no GPU here).

## 6. Findings by severity

**Correctness bugs:** none.

**Nits:** none needing a change before merge.

**Infos (no action owed by this task):**

1. Step 1's test covers the pure decision pair (`idle_reclaim` + `SlotIdleSeen`), not the engine's
   `if (!cont) continue;` line itself (`generate.cpp:21192`) — that needs the engine. Disclosed (report §2);
   the on-card park timing is the manager's list item 2. The test mirrors the engine's shape exactly, so the
   coverage boundary is narrow.
2. Step 4's gate is GPU code with no CPU behavioural test — `tools/test_repeatable_switches.py` is a
   classification CI, not a gate test; the same shape as the mode's other gates (e.g. `elastic_give_env`,
   `generate.cpp:266`, also untested off-card). The on-card check is the manager's list item 1.
3. The plan's own two inaccuracies — the step-1 "restore" already in the base (2729cb7a2) and the "~266"
   pointer's switch name — are the plan's, disclosed and verified here (sections 1, 4). Report open question 1
   (re-check the Sonnet review's other findings against this base the same way) is a sound suggestion for the
   manager.
4. `generate.cpp:5408`'s table-home read still runs under `--repeatable` when the switch is set — inert
   (section 4), disclosed (report open question 3). Belt-and-braces gating is the manager's call.
5. The `docs/SETTINGS.md` RMS_SPLIT row omits the 1024-4096 value range (the `docs/HY4-FLASH.md` bullet
   carries it); a summary-row choice consistent with the table's other rows.
6. `serve/test_qwen4_segments.py:23`'s machine-specific tokenizer path (fast-forward range, skip-guarded at
   `:47`) — int-134b history, outside this task's scope, harmless.

## 7. GPU tests left for the manager (none run here)

The report §6 list, verified sensible:

1. Step 4's gate on a card: `SAGUARO_GEMM_AUTOTUNE=1` with `--repeatable` — no "saguaro prefill: gemm
   autotune" line in the engine log, default routes run (observable on HIP with hipBLASLt or CUDA 7.0-7.4);
   the reverse arm (switch on, no `--repeatable`) still sweeps and loads.
2. Step 1's rule on a card (optional, the qe4 give-way batch's territory): `SAGUARO_VRAM_GIVEWAY=1` with
   `SAGUARO_VRAM_GIVEWAY_PARK_S=0` — a kept slot parks ~500 ms after its first sighting, not on the tick its
   reply ended.
3. The qe3 card batch (pre-existing, not owed by this task, but step 4's finding rests on the same unverified
   claims): `gemm_f32_parity`, the P40 pre-75 build + A/B, the gfx1201 HIP build + table A/B, the KL/identity
   gates.
4. Any engine run of the sm_75 binary built here (compile-only proof).

## 8. What was re-run for this review (all CPU-only, in this worktree)

- `tools.test_settings_doc`: 5 tests OK (`/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=`, repo
  root).
- `tools.test_repeatable_switches`: 5 tests OK (same python, one at a time).
- `idle_reclaim_test` rebuilt from the committed source with `g++ -std=c++20 -Wall -Wextra`: clean, all
  passed (binary under `scratch/review-int134b-nits/`).
- No GPU test binary, no engine, no server, no `nvidia-smi`; the build artifacts were inspected, not run.