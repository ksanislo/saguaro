# REVIEW-RESULT.md - p3-delete-engine-refusals (round 20): review of the round-19 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (983a723094; 36 commits, 6 files,
+706/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record - the
manager's original 16-line text; its history is exactly the round-4 re-scope `0d54e4c7e`, its acceptance
`dd110a103`, and the round-5 revert `8470d670e` restoring the original - `git log --follow` re-run this round)
and REPORT-p3-delete-engine-refusals.md. The round-19 fix pass (983a72309) landed NO code, plan, config or test
change (`git diff 36bcd9544..HEAD` is FIX-REPORT.md only, +80/-66) and answered round-19's findings by
re-verifying every blocking reason first-hand and leaving the scope call with the manager. Every finding and
every blocking reason below was re-verified first-hand this round, not carried on trust; the code is
byte-identical to the state rounds 2-3 verified and every round since mutation-probed
(`git diff 77571511d..HEAD -- engines/ tools/ serve/ config/` = 0 bytes - re-run), and this round's own probe
re-confirms the pin's teeth (below).

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-19: the
plan's required deletions are deferred by the coder (rows 1/2/3/4/6 of the table) and item 1's grep
post-condition is unmet (row 7), so the verdict is FIX-FIRST whatever the reason given. The deferral's blocking
reasons are real (each re-verified first-hand below), the round-19 coder pass changed nothing and added nothing
to the coder's plate, and a twentieth coder round cannot resolve a scope decision. The decision - accept the
re-scope (merge the replaced slice as it stands, re-file the remainder onto the successor jobs) or require the
deletions here - is the manager's, not a coder's or a reviewer's. The technical content does NOT block: the diff
is one hunk, correct, pinned, and green (re-run this round, below).

## Plan conformance

Every numbered / required item of PLAN-p3-delete-engine-refusals.md (the manager's original 16-line text; the
plan names no PLAN-UPDATE or RCA as binding - its references are the SPEC/ARCH/migration rows, checked under
"Rules checked"), each marked done (commit) or missing:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (reads generate.cpp base:7847/:17983; "budgets come from the plan, MEM-8") | MISSING - deferred by the coder; both reads re-verified present verbatim this round (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` at generate.cpp:7847/:17983 - the slot table's only sizing); no plan-supplied budget figure exists anywhere in the tree (engines/qfn/src/plan/plan_main.cpp re-scanned this round: 73 lines, 0 budget/SAGUARO_ELASTIC matches) |
| 2 | Delete `give_floor` (def base:17856, uses 18015/18081-18082/18170/18300/18309/18583; "the floor is the staging ring") | MISSING - deferred; def re-verified (`const int64_t give_floor = 128;` generate.cpp:17856, uses re-counted this round: :18015/:18081-18082/:18170/:18300/:18309/:18583-18584/:19047/:19050/:19205-19206/:19415); give_floor sizes the staging ring (evict_experts.hpp:11-13 "MEM-8 removes the fixed 128-slot floor and puts the expert VRAM floor at the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled constant" - re-read; the engine's own comment generate.cpp:18136-18137 "until p3-grow-path's Broker lands it is the routine floor" - re-read); the replacement (grow-path step 2's Broker, 4b736da5f0) is NOT an ancestor of base (re-run) |
| 3 | Delete `give_tail` (def base:19262) | MISSING - deferred; def re-verified (generate.cpp:19262), grep over the file re-run this round: exactly 2 occurrences - the def and its only use at :19408 inside slot_admit_fit's refusal |
| 4 | Delete `slot_admit_fit`'s refusal strings (base:19403-19407: "no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget ... has no room for ...") | MISSING - deferred; strings re-verified verbatim at generate.cpp:19402-19408 this round; they drive the admission classifiers - :22620's BRA `ram`/`solo` rule (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"` - re-read) and :30197-30217's `adm_ram`/`adm_solo` (:30213 matching the budget literal - re-read) - whose pins pass on their own literals (serve/test_batch_admit_fallback.py's fixture errs[] carry the engine's own error shapes); deleting them without step 2's Broker admission wait would leave admission refusing and the classifiers silently dead while their pins keep passing; the replacement (4b736da5f0 + F1/F2/F3) is NOT an ancestor of base (re-run) |
| 5 | Delete `slot_grow_or_end`'s refusal strings + the ram/vram classification (base:19538-19544) | DONE - 1d7ea3545; the range's only code hunk, generate.cpp:19535-19545 (-7/+5, re-counted this round: `grep -c '^@@'` over the diff = 1, numstat 5/7): the two `qsa_*_pin_failed()` bools and the three-string refusal stderr deleted, replaced by the CTX-1 comment + the neutral hold line "saguaro batch: elastic slot %d waits at %lld tokens"; step 1's wait (BWAIT memory line, `return 2`) untouched (diff re-read verbatim this round) |
| 6 | Delete the `ram`/`vram` finish words of a slot | MISSING - deferred; the three sites outside the deleted slice re-verified present this round (generate.cpp:19796 `slot_end(b, "vram", true)` YaRN move, :20471 `slot_end(b, "vram", false)` end_slots_vram, :29474 `finish = vram ? "vram" : "ram"`); grow-path's carried M2 ("the plan title not yet true engine-wide"); inside the deleted slice there are no finish words (the pin checks their absence) |
| 7 | Item 1's post-condition: after, no "no RAM is left" / "no VRAM is left" text in engines/qfn (history comments included) | MISSING - re-counted first-hand this round with the plan's exact strings: 24 hits in 4 files (generate.cpp 21, verify.cpp:892 1, device_error.hpp:7 1, vram_park_pick.hpp:2 1 - scratch/review/grep_exact.txt), every one in the report's disclosed set, every one on a path whose replacement is NOT in base (solo/restore ERRs -> p3-delete-solo-session; expert-cache stderr + verify.cpp -> p3-delete-qe-refusals; slot_admit_fit + classifiers -> grow-path step 2); closure is tied to those jobs, so the post-condition cannot close here |
| 8 | Item 1's clause: update config/env_reads_allow.txt for deleted names' env reads | DONE (N/A) - no env read of a deleted name was removed: the deleted stderr only NAMED the vars inside message text; the reads remain where the budget is sized (generate.cpp:7847/:17983); check_env_ban rc 0, "3116 reads, all in the allowlist (2263 pairs)" - identical to every prior round, allowlist correctly untouched (config/ 0-byte diff in the range - re-run) |
| 9 | Item 2: a pin test (engine-lines host test or source-independent check) that the QFN engine emits no memory refusal on the fake paths, tagged CTX-1 | DONE - tools/test_delete_engine_refusals.py (byte-identical since 77571511d); re-read in full this round: both forms - the source pin (SlotGrowOrEndTest: region between unique anchors, uniqueness asserted in-test, per-site BWAIT counts, tail-specific return-2, five refusal-absence checks, tag uniqueness) and the engine-lines host test (GrowTailFixtureTest: the tail's own statements compiled with the host C++ compiler and RUN against a stubbed protocol_printf) - 12/12 OK rc 0 in both run forms, re-run this round, no skips (the fixture compiled and ran); CTX-1 tagged in the docstring; the teeth re-probed with MY OWN mutation this round (scratch/review/probe.txt, tree untouched, GENERATE_CPP repointed in-process): re-adding a "no RAM is left" refusal line to the tail is CAUGHT by 2 checks (test_no_ram_refusal_word + the fixture's run-absence check) |
| 10 | "Run ONLY: that test + check_env_ban + the stdout lint" | DONE - reproduced one at a time, CPU only, logs scratch/review/: the pin 12/12 rc 0 both forms (standalone + `-m unittest -v`); check_env_ban rc 0 (3116/2263); stdout lint rc 1 with the same 9 failures, ALL pre-existing on base (the 8 sibling *_test.cpp files show zero diff in the range - `git diff --name-only 16db01c3af..HEAD -- '*_test.cpp'` empty, re-run; generate.cpp:4337/4339 byte-identical to base via git show + diff, re-run, and outside the single hunk). No other test module run |
| 11 | REPORT with the deleted list (file:line on base) and "Rules checked" | DONE - 64bc9c1e3 (REPORT-p3-delete-engine-refusals.md, 215 lines: deleted list with base line numbers, the blocked remainder each on its named replacement, item 1's post-condition remainder, env reads, the pin, Rules checked, GPU work owed) |

Rows 1/2/3/4/6/7 missing -> the brief's binding rule makes the verdict FIX-FIRST, whatever the reason given.
The manager's decision (recorded in FIX-REPORT.md rounds 11-19 with the coder's recommendation unchanged):
option 1 accept the re-scope - if accepted, the branch merges as it stands; option 2 require the deletions
here - fails on the verified costs above (the ring unsized, the slots sized by nothing, admission refusing
with the classifier pins passing on their literals); option 3 re-file the plan - outside this branch. This
review endorses the coder's handling of F1 across rounds 6-19 and adds nothing to the coder's plate.

## Findings

### F1 (blocking, plan conformance - the manager's call)

The plan's required deletions are deferred (rows 1/2/3/4/6) and item 1's post-condition is unmet (row 7).
Every blocking reason re-verified first-hand this round:

- Ancestry: `e08d7e9453` (step 1) and `0f8b6d75a0` (its nit N1) ARE ancestors of base 16db01c3af; the Broker
  `4b736da5f0` and tip `f92329d0b3` are NOT (all four exist; `git merge-base --is-ancestor` re-run -
  scratch/review/ancestry.txt).
- `give_floor` (generate.cpp:17856) sizes the staging ring: evict_experts.hpp:11-13 ("the caller sizes and
  passes in (`staging_slots`) - never a compiled constant") and the engine's own comment generate.cpp:18136
  ("until p3-grow-path's Broker lands it is the routine floor") - both re-read. Deleting it now leaves the ring
  unsized.
- No plan-supplied slot-budget figure exists in the tree: the `SAGUARO_ELASTIC_SLOTS_MIB` reads at
  generate.cpp:7847/:17983 are the slot table's only sizing (re-read verbatim); plan_main.cpp re-scanned (73
  lines, 0 matches); deleting the reads sizes the slots by nothing.
- `slot_admit_fit`'s refusal (generate.cpp:19402-19408, with `give_tail`'s only use at :19408 - grep re-run)
  drives the admission classifiers (:22620, :30197-30217 - re-read) whose pins pass on their own literals;
  deleting the strings without the Broker's admission wait would break those pins and leave admission refusing.
- The remaining 24 grep hits are each on a disclosed successor path (p3-delete-solo-session,
  p3-delete-qe-refusals, grow-path step 2), re-counted against the report's set
  (scratch/review/grep_exact.txt).

The coder's governing constraint is the plan's own text ("Delete only what the P3 paths have replaced; nothing
new"), and the coder has re-verified and re-stated it for thirteen consecutive rounds; the round-4 self-taken
re-scope was correctly reverted (8470d670e) and not repeated. The scope decision is the manager's.

### Correctness of what IS here (no finding - verified, not blocking)

- The single hunk generate.cpp:19535-19545 is reachable only on the table-exhausted shortfall path: the happy
  path (return 0), the q == 2 early return, the busy-card return and the foreign-pressure wait all precede it
  unchanged (0-line diffs - the range's only hunk, re-counted); the BWAIT protocol line and `return 2` are
  step 1's, untouched (diff re-read verbatim). Control flow is identical - only the stderr text changed (a
  refusal message for a neutral hold line). The deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls
  are pure atomic loads (src/core/layer.cpp:2501, :3031-3033; declarations include/strata/core/layer.hpp:454/
  :507), so dropping them has no other effect; the function's other `qsa_host_pin_failed()` use (the
  ram_reclaim loop's condition, :19492) is untouched, and the qsa functions keep their other live callers
  (re-counted this round: 8 occurrences in generate.cpp).
- Behaviour with the feature off / unchanged paths: byte-identical - the diff is one hunk; every other line of
  every file is unchanged (name-status over the range: A on FIX-REPORT/PLAN/REPORT/the pin, M on generate.cpp
  and REVIEW-RESULT.md - re-run). The changed line writes stderr, never a protocol line, so the wire behaviour
  is untouched.
- Locks/threads/stdout: no lock change (the deleted calls are `.load()`s), no thread change, no stdout change.
  The server pumps engine stderr without scanning it (qfn_engine.py's copy_lines thread), and the refusal
  vocabulary keys off ERR/BRE protocol-line text, untouched; the deleted line was a stderr log, never an
  ERR/BRE line. No nested lock acquire, no new thread, no stdout write added.
- Generated-file rule: trivially satisfied - `git diff 16db01c3af..HEAD -- serve/ config/ tools/saguaro/` = 0
  bytes (re-run); serve/qfn_engine.py and tools/saguaro/extract_qfn_engine.py untouched.
- Tests: no test changed answered->refused and no assertion weakened - the only test change over the range is
  the ADDED pin, which strengthens CTX-1 (re-verified with my own mutation this round, scratch/review/
  probe.txt, tree untouched: a re-added refusal in the tail is CAUGHT by both the source pin and the fixture's
  run-absence check). The admission classifiers' pins are untouched and remain the record of what admission
  still says until step 2 lands.
- No out-of-tree paths (the pin resolves everything from `__file__`; the fixture's tempdir is under the repo's
  scratch/ via tools/engine_lines.py:53-55 - re-read; my probe's copy is under scratch/review/), no secrets
  (scan over the range's added lines this round: 0 matches beyond a benign "secrets" word-hit in a review
  line), no attribution trailers on any of the 36 commits (`%(trailers:only)` scan re-run: 0 matches).

### Info (no action; carried from earlier rounds, correctly unchanged)

- I1. The stdout lint's 9 failures are all pre-existing on base (8 sibling test files + generate.cpp:4337/4339,
  the base's own --plan-json dump). No allowlist entry added here - correct ("nothing new"); the failures
  belong to their owners' jobs.
- I2. The engine build/link remains unproven: `-fsyntax-only` (verified in earlier rounds on this
  byte-identical code) and this round's fixture compile-and-run (no skips) are the only compile evidence.
  Listed for the manager with the GPU work below.
- I3. `tools/engine_lines.py` hardcodes `-std=c++17` in the shared fixture builder; the new fixture is
  C++17-clean today (it compiled and ran). Changing a shared harness (test_batch_admit_fallback.py also
  consumes it) under a deletion job is "new" - correctly left to the harness owner.
- I4. The report's base line numbers were re-verified (7847/17983, 17856, 19262, 19402-19408, 19796/20471,
  29474, 4337/4339) and the spec citations match (CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3 :290, ARCH
  5.4 ref/ARCH-saguaro.md:582 - all re-read this round; the brief's "plans/arch-next/" paths are carried at
  ref/ in this tree).

## Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582)

## GPU work owed (the manager's - none run here, per the run rule)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending ram/vram, and the new hold line's shape on stderr.
- The engine build/link on a card rig (unproven - see I2).
- The blocked remainder when the manager's scope call and grow-path step 2 (and the re-filed jobs) land:
  give_floor + the staging ring's sizing, the SAGUARO_ELASTIC_SLOTS_MIB reads, give_tail, slot_admit_fit's
  refusal + the classifiers (with test_batch_admit_fallback.py's pins), the engine-wide ram/vram finish words,
  then item 1's grep post-condition closing with p3-delete-solo-session / p3-delete-qe-refusals, with the
  config/env_reads_allow.txt update when the budget reads go.

## Process

Read-only review: no code, plan, config or test edited; REVIEW-RESULT.md the only file written (and committed,
named-path add, never git add -A). No GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries; the
plan's run list reproduced one at a time, CPU only (logs scratch/review/: pin_standalone.txt, pin_module.txt,
env_ban.txt, stdout_lint.txt, grep_exact.txt, engine_diff.txt, ancestry.txt, give_floor.txt, base_4337.txt/
head_4337.txt, probe.txt/mutated_generate.cpp). Relative paths only, worktree-contained; no cd, no cd .., no
git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines.