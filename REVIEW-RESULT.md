# REVIEW-RESULT.md - p3-delete-engine-refusals (round 22)

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (HEAD 8c961c3ba, 40 commits,
6 files, +728/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record -
the manager's original 16-line text, worktree-clean, zero diff vs HEAD) and REPORT-p3-delete-engine-refusals.md.
The round-22 fix pass (8c961c3ba) changed no code, plan, config or test (`git diff 3a7eef2e7..HEAD` is
FIX-REPORT.md only). The code tree is byte-identical to the state rounds 2-3 verified
(`git diff 77571511df..HEAD -- engines/ tools/ serve/ config/` is empty - re-run this round).

## The verdict's basis (unchanged ground, rounds 1-21)

The brief's binding plan-conformance rule: a required item missing or "deferred" by the coder is FIX-FIRST,
whatever the reason given. The plan's deletion list is largely deferred by the coder, and item 1's grep
post-condition is unmet. Every blocking reason was re-verified FIRST-HAND this round, not carried on trust:

1. **SAGUARO_ELASTIC_SLOTS_MIB** - reads remain at `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (both `std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`
   - the slot table's only sizing; re-read verbatim). No plan-supplied budget figure exists in the tree:
   `engines/qfn/src/plan/plan_main.cpp` re-scanned, 73 lines, 0 matches for budget/SAGUARO_ELASTIC.
   Deleting the reads now sizes the slots by nothing. Blocked on grow-path step 2's Broker (`4b736da5f0`,
   verified NOT an ancestor of base).
2. **give_floor** - def `generate.cpp:17856` (`const int64_t give_floor = 128;`), live uses re-counted
   (:18015, :18081-18082, :18170, :18300, :18309, :18583-18584, :19047, :19050, :19205-19206, :19415).
   It sizes the staging ring: `engines/qfn/src/program/evict_experts.hpp:11-13` ("the caller sizes and
   passes in (`staging_slots`) - never a compiled constant"), the engine's own comment `generate.cpp:18136`
   ("until p3-grow-path's Broker lands it is the routine floor"). Deleting it now leaves the ring unsized.
3. **give_tail + slot_admit_fit's refusal** - `give_tail` def `generate.cpp:19262`, grep: exactly 2
   occurrences in generate.cpp - the def and its only use at `:19408`, inside `slot_admit_fit`'s refusal
   `:19402-19408` (strings re-read verbatim: "no RAM is left to pin ... cells of context in slot",
   "no VRAM is left for", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for"). The strings drive
   the admission classifiers - `:22620`'s BRA ram/solo rule and `:30197-30217`'s adm_ram/adm_solo (`:30213`
   matching the budget literal) - all re-read - whose pins pass on their own literals
   (`serve/test_batch_admit_fallback.py:401` extracts the classifier's own lines, the fixture fed the
   engine's own error shapes as literals at `:414-418`, re-read). Deleting the strings without step 2's
   admission wait would silently disable a pinned classifier. Blocked together.
4. **The ram/vram finish words** outside the deleted slice - `generate.cpp:19796` (`slot_end(b, "vram",
   true)`, the YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram
   ? "vram" : "ram"`) - re-read, all live; grow-path's carried M2 ("the plan title not yet true engine-wide").
5. **Item 1's grep post-condition** - re-counted with the plan's exact strings
   (`scratch/rev22/grep_exact.txt`): 24 hits in 4 files - generate.cpp 21, verify.cpp:892 1,
   device_error.hpp:7 1, vram_park_pick.hpp:2 1. Every one is in the report's disclosed set, on a successor
   path whose replacement is not in base: the solo/restore/parked ERR paths and the two history comments
   (p3-delete-solo-session, `ref/P3-BREAKDOWN.md` Wave E), the expert-cache stderr and verify.cpp (p3-
   delete-qe-refusals, Wave F), the admit refusal and classifiers (grow-path step 2). The dependency chain
   `p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals` re-read in
   `ref/P3-BREAKDOWN.md`. The plan's "history comments ... you also drop" clause has NO remaining work on
   this branch: the deleted slice's own old wording is recorded by no comment anywhere
   (`scratch/rev22/history_comments.txt` - the only tree hit is the pin's own assertion literal), and the
   four comment-shaped hits that remain document refusals that are still LIVE (:26500/:26504's solo ERRs,
   the expert cache, vram_reclaim) - dropping them now would strip rationale from live code this job has not
   replaced.
6. **Ancestry re-verified** (`git merge-base --is-ancestor`): step 1's `e08d7e9453` and its nit `0f8b6d75a0`
   ARE ancestors of base `16db01c3af`; the Broker `4b736da5f0` and grow-path tip `f92329d0b3` are NOT.

The plan's governing constraint ("Delete only what the P3 paths have replaced; nothing new") makes the
coder's re-scope coherent, but a re-scope is not a conformance authority - the call is the manager's (the
round-4 self-taken re-scope `0d54e4c7e`/`dd110a103` was reverted in round 5, `8470d670e`, and the plan of
record remains the manager's original text - re-verified: `wc -l` 16, zero diff vs HEAD).

## Findings

### F1 (the verdict's basis) - required deletions deferred; item 1's post-condition unmet - to the manager

Rows 1/2/3/4/6 of the conformance table below are deferred and row 7 is missing. The coder's handling is
endorsed across rounds 6-22: every blocking reason is verified true, and landing the deletions here would
leave the staging ring unsized, size the slot table by nothing, silently disable the pinned admission
classifier and violate the plan's own constraint. The round-22 fix pass changed no code and re-verified
every claim first-hand - the correct handling of a review that carries no nits. A twenty-second coder round
cannot resolve a scope decision; nothing is added to the coder's plate. The manager's coherent options,
unchanged from rounds 6-21:

- **Option 1 - accept the re-scope:** the branch merges as it stands (this review's verification supports
  the slice it lands); the plan is amended in the manager's name and the remainder re-filed to grow-path
  step 2 / p3-delete-solo-session / p3-delete-qe-refusals. If accepted, this branch needs no further work.
- **Option 2 - require the deletions here:** fails on the verified costs above (ring unsized, slots sized
  by nothing, classifier pins passing on literals while the real classifier goes dead, plan's own
  constraint violated).
- **Option 3 - re-sequence the plan** behind grow-path step 2: outside this branch.

### Correctness - clean (no findings)

- The engine diff is ONE hunk, `generate.cpp:19535-19545` (`@@ -19535,13 +19535,11 @@`, -7/+5; hunk count
  re-run this round = 1) - the range's only code hunk. It is reachable only on the table-exhausted
  shortfall path: the happy path (:19509-19514), the `q == 2` early return (:19498-19505), the busy-card
  return (:19515) and the foreign-pressure wait (:19525-19526) all precede it unchanged (re-read). The
  deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls are pure atomic loads
  (`engines/qfn/src/core/layer.cpp:2501` `g_dev_failed.load()`, `:3031-3033` `g_host_failed.load()` -
  re-read), so dropping them has no other effect; the function's other use (the ram_reclaim loop's
  condition, `:19492`) is untouched. Step 1's BWAIT memory protocol line (:19534-19537) and `return 2`
  hold (:19543) are byte-identical. The deleted base tail matches the report's deleted list byte-exactly
  (base 19538-19544, re-read via `git show` - `scratch/rev22/base_tail.txt`).
- **Feature-OFF / behaviour:** no config knob, no allowlist change, no protocol-line change; the only
  behaviour change is on the shortfall path itself - the refusal stderr becomes a neutral hold stderr line.
  The server pumps engine stderr without scanning it (`serve/qfn_engine.py:1176-1184`, re-read) and the
  refusal vocabulary keys off ERR/BRE protocol lines and DONE/BDONE end words (`qfn_engine.py:350-369`,
  re-read) - nothing consumes the deleted stderr shape; every other path is byte-identical.
- **Locks/threads/stdout:** no lock acquire/release, no thread change, no stdout write - the changed line
  is a stderr fprintf replacing a stderr fprintf, same count and position, one line each. No interleaving
  concern.
- **Generated-file rule:** `serve/`, `config/`, `tools/saguaro/` 0-line diffs in the range (name-status: 6
  files, none of them generated) - `serve/qfn_engine.py` untouched; rule trivially satisfied.
- **Tests:** no test changed from answered to refused and no assertion weakened - the only test change in
  the range is the ADDED pin (name-status: `tools/test_delete_engine_refusals.py`, A). The pin (12 checks)
  pins the wait's presence per hold site (tail-specific) and the refusals' absence over `slot_grow_or_end`'s
  region extracted by `tools/engine_lines.py` over unique anchors (uniqueness itself pinned), plus a
  host-compiled fixture that RUNS the tail's own statements and asserts the run says wait, not refusal.
  Teeth re-probed with my own four mutations this round (`scratch/rev22/probe.py`, copies under
  `scratch/rev22/`, tree untouched, GENERATE_CPP repointed in-process): the base state BLOCKED by both
  classes (no CTX-1 tag - setUpClass errors), a re-added refusal CAUGHT by 6 checks, the tail's `return 2`
  deleted CAUGHT by 3, the BWAIT guard deleted CAUGHT by 3. The CTX-1 tag occurs exactly once in the current
  tree and ZERO times in base (both re-counted).
- **No out-of-tree paths, no secrets:** added-line scan - 0 matches for /tmp, /opt, /data, /home; 0 secret
  matches beyond benign "secrets"/"tokens" word-hits in review prose; the fixture's tempdir is under the
  repo's scratch/ via `tools/engine_lines.py:53-55`. **No attribution trailers:** scan over all 40 commit
  bodies - 0 matches for Co-Authored-By / Claude-Session / Assisted-by.

### Info (no action)

- **I1** - The stdout lint's 9 failures are all pre-existing on base: the 8 sibling `*_test.cpp` files have
  zero diff in the range (`git diff --name-only '*_test.cpp'` = 0, re-run), and `generate.cpp:4335-4341`
  (the `--plan-json` fputs dump, the lint's 4337/4339 hits) is byte-identical base vs HEAD
  (`scratch/rev22/base_4337.txt` vs `head_4337.txt`, re-run) and outside the single hunk. Owned by their
  jobs' lint allowlist work, not this branch.
- **I2** - The engine build/link remains unproven on CPU: `-fsyntax-only` (the coder's logs
  `scratch/p3er/syntax_base.txt` == `syntax_after3.txt` - 7 pre-existing STRATA_VERSION macro errors, none
  in the diff, verified identical this round; the quoted-macro run empty) and the fixture's compile-and-run
  are the only compile evidence. Listed as GPU/manager work below.
- **I3** - `tools/engine_lines.py`'s `-std=c++17` flag for the fixture build is a shared-harness matter
  (`serve/test_batch_admit_fallback.py` also consumes it); correctly left unchanged; carried for the
  harness owner. The new fixture is C++17-clean today (the pin re-ran green under it).
- **I4** - Every cited line number and spec citation verified first-hand this round: base 19538-19544,
  7847/17983, 17856, 19262, 19402-19408, 22620, 30197-30217, 19796/20471/29474, 4337/4339; CTX-1
  `ref/SPEC-saguaro.md:35`, MEM-8 `:56`, VER-3 `:290`, ERR-8 `:179`, section 7 Removed `:186-187`, ARCH 5.4
  `ref/ARCH-saguaro.md:582`, P3-BREAKDOWN Waves E/F rows and the dependency chain. (The brief's
  `plans/arch-next/SPEC-saguaro.md` is this worktree's `ref/SPEC-saguaro.md` - no `plans/` directory exists
  here.)

## Plan conformance

| # | PLAN item | Status |
|---|---|---|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (budgets from the plan, MEM-8) | missing - deferred; reads :7847/:17983 remain, no plan figure in the tree (F1, to the manager) |
| 2 | Delete `give_floor` and its uses (the floor is the staging ring) | missing - deferred; def :17856 + its live uses remain, sizing the staging ring (F1) |
| 3 | Delete `give_tail` | missing - deferred; def :19262, use :19408 inside slot_admit_fit's refusal remain (F1) |
| 4 | Delete `slot_admit_fit`'s refusal strings | missing - deferred; :19402-19408 remain, feeding classifiers :22620/:30197-30217 whose pins pass on their own literals (F1) |
| 5 | Delete `slot_grow_or_end`'s refusal strings and the ram/vram finish words of a slot | done for the replaced slice (`1d7ea3545`, base 19538-19544, verified byte-exact above); the finish words engine-wide (:19796/:20471/:29474) missing - deferred, grow-path's carried M2 (F1) |
| 6 | "A memory shortfall is a wait or a pause, nothing else" - engine-wide | missing - true of the replaced slice only; the deferred refusals above still refuse (F1) |
| 7 | Item 1: grep post-condition - no "no VRAM is left"/"no RAM is left" text remains in engines/qfn (history comments included); no env read of deleted names; update config/env_reads_allow.txt if owed | missing - 24 hits re-counted in 4 files (every one disclosed, on a successor path; the deleted slice's old wording is recorded by no comment - no remaining work on this branch for the history-comment clause); the allowlist clause is N/A (no env read of a deleted name was removed - check_env_ban rc 0, 3116/2263) |
| 8 | Item 2: a pinning test (engine-lines host test or source-independent check), tagged CTX-1 | done - `tools/test_delete_engine_refusals.py` (both plan forms, 12/12 green, CTX-1 tag), teeth re-probed this round |
| 9 | Run ONLY: that test + check_env_ban + the stdout lint | done - reproduced one at a time, CPU only: pin 12/12 rc 0 both forms (no skips - the fixture compiled and ran), check_env_ban rc 0 (3116/2263), stdout lint rc 1 with the same 9 pre-existing failures (I1) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - REPORT-p3-delete-engine-refusals.md (`64bc9c1e3`), deleted list with base line numbers verified byte-exact this round, "Rules checked" section present |

Rows 1/2/3/4/6/7 missing (deferred by the coder with reasons this review verified true first-hand) ->
FIX-FIRST on the brief's binding rule, escalated to the manager as the scope decision above. Rows 5 (slice),
8/9/10 done.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed
(ref/SPEC-saguaro.md:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582).

## GPU work owed (the manager's)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending ram/vram, the neutral hold line on stderr.
- The engine build/link on a card rig (I2 - unproven on CPU; `-fsyntax-only` and the fixture build are the
  only compile evidence).
- The blocked remainder when the scope call and grow-path step 2 / the re-filed jobs land: give_floor (with
  the staging ring's sizing), the SAGUARO_ELASTIC_SLOTS_MIB reads (against the plan's figure - none exists
  in the tree yet, with the `config/env_reads_allow.txt` update), give_tail, slot_admit_fit's refusal and
  its classifiers, the engine-wide ram/vram finish words; then item 1's grep closes with p3-delete-solo-
  session and p3-delete-qe-refusals.
- grow-path's own owed list (CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, pin_budget_test)
  stands independent of this job.

## Process

Review tooling only: no code, plan, config or test edited (REVIEW-RESULT.md the only file written);
named-path add, never `git add -A`; `tools/review_lint.py` run on this review. No GPU, no engine binary, no
nvidia-smi, no CUDA/HIP test binaries; relative paths only, worktree-contained; `scratch/rev22/` for the
logs (`engine_diff.txt`, `grep_exact.txt`, `history_comments.txt`, `base_tail.txt`, `base_4337.txt`,
`head_4337.txt`, `pin_standalone.txt`, `pin_module.txt`, `env_ban.txt`, `stdout_lint.txt`, `probe.py` +
`probe_*.cpp`); the plan's run list run one at a time; no cd, no cd .., no git stash, no pkill -f/pgrep -f;
no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.