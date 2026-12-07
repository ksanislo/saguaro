# REVIEW-RESULT — burst-a (SAGUARO_BURST_EDIT, step A)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (HEAD `9a29e74d1`, branch
`saguaro/q1-burst-a`) against `PLAN-burst-a.md` and `REPORT-burst-a.md`. The change is correct, gated
behind `SAGUARO_BURST_EDIT` (default 0), byte-identical while off, and genuinely exercised by the
off-card unit tests, which I rebuilt from the current source and ran. No blocking finding. The only
items are one report-wording nit and one known, accepted artifact of the house workflow (the tracked
report tripping `tools/test_repo_tidy.py`), detailed below.

Scope of the diff (9 files): the forward cursor + re-lock in the suffix drafter
(`engines/qfn/include/strata/spec/suffix_drafter.hpp`, `engines/qfn/src/spec/suffix_drafter.cpp`), the
streak trigger in `DraftPolicy` (`engines/qfn/include/strata/spec/draft_policy.hpp`,
`engines/qfn/src/spec/draft_policy.cpp`), the engine wiring (`engines/qfn/src/program/generate.cpp`),
the two off-card unit tests, the NEUTRAL classification in `tools/test_repeatable_switches.py`, and the
report. No kernel changes; `--spec` stays capped at 8.

## Findings by severity

### HIGH — none.

### MEDIUM — none.

### LOW — none that are defects.

### NIT

1. **The streak's "full window" is the policy's cap (`o.spec`), not a hardcoded `kVerifyMaxT`; the
   report's "8 rows" is config-dependent.** `DraftPolicy::observe` counts a full window as
   `lookup && t >= max_t_` (`engines/qfn/src/spec/draft_policy.cpp:166`), where `max_t_` is the
   constructor argument. The engine builds the policy with `policy(S)` / `policy(o.spec)`
   (`engines/qfn/src/program/generate.cpp:14579`, `:27590`, `S = o.spec` at `:14567`), and `o.spec`
   defaults to 0 (`engines/qfn/src/program/generate.cpp:821`, plain decode — the spec/lookup path is
   off, so the feature does not run) and reaches 8 only via `o.spec = std::min(o.spec + 2, 8)` with
   `--spec >= 6` (`engines/qfn/src/program/generate.cpp:4019-4021`). The implementation's cap-relative
   choice is sound and tested ("full = the policy's own cap", `engines/qfn/src/spec/draft_policy_test.cpp`
   burst block), and greedy output is identical on vs off regardless, so this is not a correctness
   issue. But `REPORT-burst-a.md:31` ("the policy's cap, 8 rows / kVerifyMaxT in the engine's
   construction") and the plan's "full 8-row lookup windows" hold only for a production config whose
   `--spec` lands `o.spec` at 8; the report's open question 3 (`REPORT-burst-a.md:146-149`) half-acks
   this. Worth one clarifying clause; non-blocking.

## Notes (not defects, recorded for transparency)

1. **The tools suite's `test_no_task_files_tracked` fails on the final committed state — a known,
   accepted artifact, not a defect in the change.** `REPORT-burst-a.md` is tracked, and
   `tools/test_repo_tidy.py:12,16-22` flags any tracked `REPORT-/REVIEW-/PLAN-/FIX-REPORT/CARD-*.md`.
   The base `ec20e9978` passed this test (no tracked task files). This is the established house way:
   task reports are force-added past the ambient exclude "per the run instructions," and prior commits
   record that this "flags tools/test_repo_tidy.py" (`ab7ec6f63`, `7615c3b9e`, `9b3de928d`); a
   `REVIEW-RESULT.md` is likewise force-added past the shared exclude (`9c9192e63`, exclude line 42 —
   this file is committed the same way). The merge drops task files ("drop them at the merge",
   `tools/test_repo_tidy.py:2,22`). Consequently `REPORT-burst-a.md:99-100`'s "full suite re-run: Ran
   2371 tests - OK" reflects the code state *before* the report commit; on the final tree the single
   tools-suite failure is this repo-tidy guard. I re-ran the suite and confirmed that is the only
   failure. No action owed by the coder.

2. **The design source was unreadable, as disclosed.** `SURVEY-QFN.md` lives outside the worktree and
   was left unread (`REPORT-burst-a.md:40-47`, open question 1); the implementation follows the plan's
   own description (the +16 bonus, the 512-token window, the back-to-back-full-window streak) with the
   constants matching the plan. If the survey pinned different candidate semantics the constants would
   still be the plan's. Disclosed limitation, not a defect.

## Checks performed (the brief's list), with what I found

- **Correctness.** `SuffixDrafter::propose` (`engines/qfn/src/spec/suffix_drafter.cpp:74-92`): the
  re-lock bonus (`+kRelockBonus`) is applied only when `relock = burst_edit_ && burst_active_`, the
  candidate is a real match (`len >= min_match_`, and `min_match_ >= 3` per the constructor at
  `suffix_drafter.cpp:19`, so a hash collision or bigram can never win on it), `cursor_ >= 0`, and the
  candidate end `p` is strictly past the cursor and within `kRelockWindow` (512). Selection stays
  most-recent-first on ties (`score > best_score` strict). The cursor follows each real lock only while
  the switch is on (`suffix_drafter.cpp:92`, after the `best_len < min_match_` early return), and
  `reset()`/switch-off disarm it (`suffix_drafter.cpp:31`, `suffix_drafter.hpp:55`). A match 16+ longer
  still outranks the bonus (not a veto). `DraftPolicy`'s streak (`draft_policy.cpp:166`, reset on a
  chained window at `:263`) and `burst_active()` (`draft_policy.hpp:91`) are as described. The engine
  raises the drafter's gate from `policy.burst_active()` at all three solo propose sites — serial
  (`generate.cpp:25562`), pipelined `pick_lookup` (`generate.cpp:25091`, the follow-up `3df835f9a`, so
  a pipelined request cannot inherit a stale gate), and standalone spec loop (`generate.cpp:27757`) —
  and reads the switch at both single-sequence constructions (`generate.cpp:14585-14586`,
  `:27593-27594`). The batch/slot path is untouched. No correctness bug found.

- **Feature OFF byte-identical.** With the switch off, `relock` is false so `score == len` for every
  candidate and `best_score` tracks `best_len` exactly — the selection is identical to the pre-change
  `len > best_len` loop, and `cursor_` is never written (`suffix_drafter.cpp:92` is guarded by
  `burst_edit_`). `observe`'s streak update is guarded by `burst_edit_` (`draft_policy.cpp:166`), and
  `policy.burst_active()` is false, so the per-round `sfx.set_burst_active(false)` is a no-op. The
  unit tests confirm gate-down == switch-off byte-identity and randomized gate-down identity
  (`suffix_drafter_test.cpp` burst block). Confirmed.

- **Locks / threads / stdout interleaving.** The change adds no locks and no stdout writes. `sfx` and
  `policy` are touched only on the serve/spec loop's main thread; the concurrent adaptive tier
  (`adapt()`, `generate.cpp:13259` and `:27439`, spawned at `:25075`/`:25830`/`:27868`) never references
  `sfx` or `policy` (verified by reading both bodies), so there is no data race and no nested acquire of
  a non-reentrant lock. `SuffixDrafter`/`DraftPolicy` remain single-threaded, as before. No new stdout
  line-interleaving risk (the `SAGUARO_SPEC_TRACE` "T a sfx ms" line the report cites for the card A/B
  is pre-existing and untouched).

- **Generated file `serve/qfn_engine.py`.** Not in the diff (untouched), so nothing was hand-edited
  past a generator. In this worktree the file declares itself the source ("This file is the source:
  edit it directly", `serve/qfn_engine.py:1-3`), and the brief's generator paths
  (`engines/qfn/serve/server.py`, `tools/saguaro/extract_qfn_engine.py`) do not exist here. The serve
  layer builds the engine's environment generically (`env = dict(os.environ)`, `serve/qfn_engine.py:4052`,
  `:4284`), so `SAGUARO_BURST_EDIT` reaches the engine with no serve-layer change; the only
  switch-classification surface is `tools/test_repeatable_switches.py`, which the diff updates. No
  re-extract owed.

- **Tests really exercise the change.** They do, and are not vacuous. I rebuilt both spec unit tests
  from the current source (`g++ -std=c++20`, the `strata_spec` sources) and ran them:
  `suffix_drafter_test` **OK** and `draft_policy_test` **PASS** — the re-lock takes the unchanged text
  past the edit, the 512/513 window edge, a match 16+ longer still wins, `reset()`/switch-off disarm,
  randomized gate-down identity + re-lock soundness over edited histories; the streak's arming and its
  three endings, "full" relative to the policy's cap, no counting without the switch; and the on/off
  greedy-identity simulation over edit-shaped / copy / novel corpora, with the re-lock armed on 13 of the
  copy corpus's 24 rounds (so the identity check is meaningful). `tools.test_repeatable_switches`
  (the module the step-4 commit touches): **5 tests OK** — `SAGUARO_BURST_EDIT` is in NEUTRAL
  (`tools/test_repeatable_switches.py:125`), correctly placed alphabetically and consistent with the
  other spec A/B arms (`SAGUARO_SPEC_COST` at `:618`), and it is read by the tree so both the
  classified and not-stale guards pass.

- **No paths outside the repo, no secrets.** The functional diff (the 8 non-report files) contains no
  absolute/outside paths and no credential-like strings (strict grep over added lines). The only
  outside paths in the diff are in `REPORT-burst-a.md`'s prose as boundary disclosures — the unread
  survey path, the `/usr/local/cuda` toolchain the build invoked, and the `/opt/llm/saguaro/.venv`
  python (`REPORT-burst-a.md:152-156`) — which is appropriate, not a violation. The two new `getenv`
  reads are `SAGUARO_BURST_EDIT` only (`generate.cpp:14585`, `:27593`).

## Test runs (CPU-only, one at a time; no GPU touched)

- `suffix_drafter_test` — rebuilt from current source, **OK**.
- `draft_policy_test` — rebuilt from current source, **PASS** (burst block green; copy corpus 13/24 armed).
- `python -m unittest tools.test_repeatable_switches` — **5 tests OK**.
- `python -m unittest discover -s tools -p "test_*.py"` — **Ran 2371, 1 failure**
  (`test_repo_tidy.test_no_task_files_tracked`, the known artifact above; skipped=33). This is the only
  failure.
- `python -m unittest discover -s serve -p "test_*.py" -t .` — **Ran 1749, OK (skipped=24)**, matching
  the report. (The `ResourceWarning`s from `serve/telemetry.py` are pre-existing noise, exit 0.)
- `generate.cpp` compile: I removed the build tree's `generate.cpp.o` and recompiled it from the current
  source via the CMake makefile (`scratch/build-burst-a-sm75`): **compiles clean**; the sole warning is
  the pre-existing unused-variable at `engines/qfn/src/program/generate.cpp:17541`, which the report
  notes predates the branch. (This recompilation landed in the gitignored `scratch/` build tree.)

I ran none of the GPU work and no engine binary: the card A/B the plan leaves to the manager stands as
`REPORT-burst-a.md:106-127` lists it — (1) greedy identity on the card, `SAGUARO_BURST_EDIT=0` vs `=1`
(the `T` lines must match token for token), and (2) the `SAGUARO_SPEC_TRACE` speed A/B on edit-heavy
work — reusing or rebuilding `scratch/build-burst-a-sm75/saguaro-qfn`. House card rules apply.

## Bottom line

The burst-edit step A is a clean, switch-gated, default-off addition: the re-lock only reorders which
lookup window is drafted and the verify pass is exact, so greedy tokens are identical on vs off (the
design's contract, unit-tested off-card and not vacuous); the off path is byte-identical; no new
locks/threads/stdout; the generated serve file is correctly untouched; and the switch is classified.
Mergeable. The nit (the cap-relative "full window" vs the report's "8 rows") and the repo-tidy artifact
(the tracked report, the house way) are noted above; neither blocks the merge.