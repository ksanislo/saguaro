# REVIEW-RESULT.md - p3-delete-engine-refusals (round 18): review of the round-17 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (9cb6089b5; 32 commits, 6 files,
+690/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record - the
manager's original 16-line text, worktree-clean) and REPORT-p3-delete-engine-refusals.md. The round-17 fix pass
(9cb6089b5) landed NO code, plan, config or test change (`git diff f6abc3403..HEAD` is FIX-REPORT.md only) and
answered round-17's findings by re-verifying every blocking reason first-hand and leaving the scope call with
the manager. Every finding and every blocking reason below was re-verified first-hand this round, not carried on
trust; the code is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD -- engines/
tools/ serve/ config/` = 0 bytes - re-run), so the pin file and the engine hunk are exactly what rounds 15/17
mutation-probed.

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-17: the
plan's required deletions are deferred by the coder (rows 1/2/3/4/6) and item 1's grep post-condition is unmet
(row 7), so the verdict is FIX-FIRST whatever the reason given. The deferral's blocking reasons are real (each
re-verified first-hand below), the round-17 coder pass changed nothing and added nothing to the coder's plate,
and an eighteenth coder round cannot resolve a scope decision. The decision - accept the re-scope (merge the
replaced slice as it stands, re-file the remainder onto the successor jobs) or require the deletions here - is
the manager's, not a coder's or a reviewer's. The technical content does NOT block: the diff is one hunk,
correct, pinned, and green.

## Plan conformance

Every numbered / required item of PLAN-p3-delete-engine-refusals.md (the manager's original 16-line text),
each marked done (commit) or missing:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (reads generate.cpp base:7847/:17983; "budgets come from the plan, MEM-8") | MISSING - deferred by the coder; both reads re-verified present verbatim (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` at :7847/:17983 - the slot table's only sizing); no plan-supplied budget figure exists anywhere in the tree (engines/qfn/src/plan/plan_main.cpp re-scanned: 73 lines, 0 budget/SAGUARO_ELASTIC matches; the name's other appearances are the comment :302, the admission refusal :19407, the classifier :30213, docs, test literals) |
| 2 | Delete `give_floor` (def base:17856, uses 18015/18081-18082/18170/18300/18309/18583; "the floor is the staging ring") | MISSING - deferred; def re-verified (`const int64_t give_floor = 128;` :17856) with uses re-counted (:18015, :18081-18082, :18170, :18300, :18309, :18583-18584, :19047/:19050, :19205-19206, :19415); give_floor sizes the staging ring (evict_experts.hpp:11-13 "the caller sizes and passes in (`staging_slots`) - never a compiled constant", :96 "slots [0, staging) are the staging ring (never given)", :138's member comment; the engine's own comment generate.cpp:18136 "until p3-grow-path's Broker lands it is the routine floor"); the replacement (grow-path step 2's Broker, 4b736da5f0) is NOT an ancestor of base |
| 3 | Delete `give_tail` (def base:19262) | MISSING - deferred; def re-verified (:19262), grep over the file: exactly 2 occurrences - the def and its only use at :19408 inside slot_admit_fit's refusal |
| 4 | Delete `slot_admit_fit`'s refusal strings (base:19403-19407: "no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget ... has no room for ...") | MISSING - deferred; strings re-verified verbatim at :19402-19408; they drive the admission classifiers (:22620's BRA ram/solo rule, :30197-30217's adm_ram/adm_solo, :30213 matching the budget literal - all re-read) whose pins pass on their own literals (serve/test_batch_admit_fallback.py:401-417's fixture carries the three strings as literals - re-read); deleting them without step 2's Broker admission wait would leave admission refusing and the classifiers silently dead while their pins keep passing; the replacement (4b736da5f0 + F1/F2/F3) is NOT an ancestor of base |
| 5 | Delete `slot_grow_or_end`'s refusal strings + the ram/vram classification (base:19538-19544) | DONE - 1d7ea3545; the range's only code hunk, generate.cpp:19535-19545 (-7/+5, re-counted): the two `qsa_*_pin_failed()` bools and the three-string refusal stderr deleted, replaced by the CTX-1 comment + the neutral hold line "saguaro batch: elastic slot %d waits at %lld tokens"; step 1's wait (BWAIT memory line :19534-19537, `return 2` :19543) untouched; base line numbers 19538-19544 verified against the hunk |
| 6 | Delete the `ram`/`vram` finish words of a slot | MISSING - deferred; the three sites outside the deleted slice re-verified present (:19796 `slot_end(b, "vram", true)` YaRN move, :20471 `slot_end(b, "vram", false)` end_slots_vram, :29474 `finish = vram ? "vram" : "ram"`); grow-path's carried M2 ("the plan title not yet true engine-wide"); inside the deleted slice there are no finish words (the pin checks their absence) |
| 7 | Item 1's post-condition: after, no "no RAM is left" / "no VRAM is left" text in engines/qfn (history comments included) | MISSING - re-counted first-hand with the plan's exact strings: 24 hits in 4 files (generate.cpp 21, verify.cpp:892 1, device_error.hpp:7 1, vram_park_pick.hpp:2 1 - scratch/rev18/grep_exact.txt), every one in the report's disclosed set, every one on a path whose replacement is NOT in base (solo/restore ERRs -> p3-delete-solo-session; expert-cache stderr + verify.cpp -> p3-delete-qe-refusals; slot_admit_fit + classifiers -> grow-path step 2); closure is tied to those jobs (ref/P3-BREAKDOWN.md:109/:115/:129 re-read), so the post-condition cannot close here |
| 8 | Item 1's clause: update config/env_reads_allow.txt for deleted names' env reads | DONE (N/A) - no env read of a deleted name was removed: the deleted stderr only NAMED the vars inside message text; the reads remain where the budget is sized (:7847/:17983) and where the reclaim modes are configured; check_env_ban rc 0, "3116 reads, all in the allowlist (2263 pairs)" - identical to every prior round, allowlist correctly untouched (config/ 0-line diff in the range) |
| 9 | Item 2: a pin test (engine-lines host test or source-independent check) that the QFN engine emits no memory refusal on the fake paths, tagged CTX-1 | DONE - tools/test_delete_engine_refusals.py (refined by 6d05ac807/3438fb27c/77571511d per earlier reviews; byte-identical since - re-verified); re-read in full this round: both forms - the source pin (SlotGrowOrEndTest: region between unique anchors, per-site BWAIT counts, tail-specific return-2, four refusal-absence checks, tag uniqueness) and the engine-lines host test (GrowTailFixtureTest: the tail's own statements compiled with the host C++ compiler and RUN against a stubbed protocol_printf) - 12/12 OK rc 0 in both run forms, re-run this round, no skips (the fixture compiled and ran); CTX-1 tagged in the docstring; the teeth re-probed with MY OWN mutations this round (scratch/rev18/probe.py, tree untouched, GENERATE_CPP repointed in-process): the base 16db01c3af state is BLOCKED by both classes (2 setUpClass errors - no CTX-1 tag in base, count re-verified 0 vs 1), and re-adding base's refusal stderr to the current source is CAUGHT by 6 of 12 checks (the four source-absence checks + both fixture checks, the latter via the fixture's build error - the I2 mechanism, same as recorded); all extraction anchors' uniqueness re-counted (:1 each for GROW_START/GROW_END, the fp guard, `if (q == 2) {`, `if (q == 1) break;`; `if (!sl.bwait_mem) {` occurs twice and the fixture's rindex-from-tag is the correct disambiguator) |
| 10 | "Run ONLY: that test + check_env_ban + the stdout lint" | DONE - reproduced one at a time, CPU only, logs scratch/rev18/: the pin 12/12 rc 0 both forms; check_env_ban rc 0 (3116/2263); stdout lint rc 1 with the same 9 failures, ALL pre-existing on base (the 8 sibling *_test.cpp files show no diff in the range - `git diff --name-only '*_test.cpp'` = 0; generate.cpp:4335-4341 byte-identical to base via git show + diff and outside the single hunk). No other test module run |
| 11 | REPORT with the deleted list (file:line on base) and "Rules checked" | DONE - 64bc9c1e3 (REPORT-p3-delete-engine-refusals.md, 215 lines: deleted list with base line numbers, the blocked remainder each on its named replacement, item 1's post-condition remainder, env reads, the pin, Rules checked, GPU work owed) |

Rows 1/2/3/4/6/7 missing -> the brief's binding rule makes the verdict FIX-FIRST, whatever the reason given.
The manager's decision (recorded in FIX-REPORT.md rounds 11-17 with the coder's recommendation unchanged):
option 1 accept the re-scope - if accepted, the branch merges as it stands; option 2 require the deletions
here - fails on the verified costs above (the ring unsized, the slots sized by nothing, admission refusing
with the classifier pins passing on their literals); option 3 re-file the plan - outside this branch. This
review endorses the coder's handling of F1 across rounds 6-17 and adds nothing to the coder's plate.

## Findings

### F1 (blocking, plan conformance - the manager's call)

The plan's required deletions are deferred (rows 1/2/3/4/6) and item 1's post-condition is unmet (row 7).
Every blocking reason re-verified first-hand this round:

- Ancestry: `e08d7e9453` (step 1) and `0f8b6d75a0` (its nit N1) ARE ancestors of base 16db01c3af; the Broker
  `4b736da5f0` and tip `f92329d0b3` are NOT (all four exist; `git merge-base --is-ancestor` re-run).
- `give_floor` (generate.cpp:17856) sizes the staging ring: evict_experts.hpp:11-13 ("the caller sizes and
  passes in (`staging_slots`) - never a compiled constant"), :96 ("slots [0, staging) are the staging ring
  (never given)"), and the engine's own comment generate.cpp:18136 ("until p3-grow-path's Broker lands it is
  the routine floor"). Deleting it now leaves the ring unsized.
- No plan-supplied slot-budget figure exists in the tree: the `SAGUARO_ELASTIC_SLOTS_MIB` reads at
  generate.cpp:7847/:17983 are the slot table's only sizing; deleting them sizes the slots by nothing.
- `slot_admit_fit`'s refusal (:19402-19408, with `give_tail`'s only use at :19408) drives the admission
  classifiers (:22620, :30197-30217) whose pins pass on their own literals (serve/test_batch_admit_fallback.py's
  fixture errs[] - re-read at :413-417); deleting the strings without the Broker's admission wait would break
  those pins and leave admission refusing.
- The remaining 24 grep hits are each on a disclosed successor path (p3-delete-solo-session,
  p3-delete-qe-refusals, grow-path step 2), verified hit-by-hit against the report's set (scratch/rev18/
  grep_exact.txt); ref/P3-BREAKDOWN.md:108's own deps row for this job names p3-grow-path first.

The coder's governing constraint is the plan's own text ("Delete only what the P3 paths have replaced; nothing
new"), and the coder has re-verified and re-stated it for eleven consecutive rounds; the round-4 self-taken
re-scope was correctly reverted (8470d670e5) and not repeated. The scope decision is the manager's.

### Correctness of what IS here (no finding - verified, not blocking)

- The single hunk generate.cpp:19535-19545 is reachable only on the table-exhausted shortfall path: the happy
  path (return 0, :19509-19514), the q == 2 early return (:19498-19505), the busy-card return (:19515) and the
  foreign-pressure wait (:19525-19526) all precede it unchanged (0-line diffs - the range's only hunk); the
  BWAIT protocol line and `return 2` are step 1's, untouched. Control flow is identical - only the stderr text
  changed (a refusal message for a neutral hold line). The deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()`
  calls are pure atomic loads (src/core/layer.cpp:2501/:3031-3033, re-read; declarations
  include/strata/core/layer.hpp:454/:507), so dropping them has no other effect; the function's other
  `qsa_host_pin_failed()` use (the ram_reclaim loop's condition, :19492) is untouched, and the qsa functions
  keep their other live callers (:8551, :19340, :19402-19404, :26499, :28012, :29471 - re-counted).
- Behaviour with the feature off / unchanged paths: byte-identical - the diff is one hunk; every other line of
  every file is unchanged (name-status over the range: only M on generate.cpp and REVIEW-RESULT.md, plus the
  new pin and the three report files). The changed line writes stderr, never a protocol line, so the wire
  behaviour is untouched.
- Locks/threads/stdout: no lock change (the deleted calls are `.load()`s), no thread change, no stdout change.
  The server pumps engine stderr without scanning it (qfn_engine.py:1177-1184's copy_lines - re-read), and the
  refusal vocabulary keys off ERR/BRE protocol-line text (qfn_engine.py:351/:357/:367 - re-read); the deleted
  line was a stderr log, never an ERR/BRE line, and nothing in serve/ consumes the old "waits at ...: <refusal>"
  shape (the only "waits at" hit in serve/ is an unrelated docstring, update.py:164).
- Generated-file rule: trivially satisfied - `git diff 16db01c3af..HEAD -- serve/ config/ tools/saguaro/` = 0
  bytes and zero commits touch serve/qfn_engine.py or tools/saguaro/extract_qfn_engine.py (re-run).
- Tests: no test changed answered->refused and no assertion weakened - the only test change over the range is
  the ADDED pin, which strengthens CTX-1 (re-verified with my own mutations this round: base blocked, refusal
  re-add caught by 6 of 12 checks). The admission classifiers' pins are untouched and remain the record of
  what admission still says until step 2 lands.
- No out-of-tree paths (the pin resolves everything from `__file__`; the fixture's tempdir is under the
  repo's scratch/ via engine_lines.py:53; my probe's copies are under scratch/rev18/), no secrets (scan over the
  report files: 0 matches), no attribution trailers on any of the 32 commits (trailer + line-start scans over
  the range: 0 matches).

### Info (no action; carried from earlier rounds, correctly unchanged)

- I1. The stdout lint's 9 failures are all pre-existing on base (8 sibling test files + generate.cpp:4337/4339,
  the base's own --plan-json dump). No allowlist entry added here - correct ("nothing new"); the failures
  belong to their owners' jobs.
- I2. The engine build/link remains unproven: `-fsyntax-only` (verified in earlier rounds on this
  byte-identical code) and this round's fixture compile-and-run (no skips) are the only compile evidence.
  Listed for the manager with the GPU work below.
- I3. `tools/engine_lines.py:58` hardcodes `-std=c++17` in the shared fixture builder (re-read); the new
  fixture is C++17-clean today (it compiled and ran). Changing a shared harness (test_batch_admit_fallback.py
  also consumes it) under a deletion job is "new" - correctly left to the harness owner.
- I4. The report's base line numbers were re-verified (7847/17983, 17856, 19262, 19402-19408, 19796/20471,
  29474, 4337/4339) and the spec citations match (CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56, ERR-8 :179, section
  7 Removed :186-187, VER-3 :290, ARCH 5.4 ref/ARCH-saguaro.md:582, P3-BREAKDOWN :108-109/:115/:129 - the
  brief's "plans/arch-next/" paths are carried at ref/ in this tree).

## Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582)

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
plan's run list reproduced one at a time, CPU only (logs scratch/rev18/: pin standalone + module, env_ban,
stdout_lint, grep_exact.txt, engine_diff.txt, base_4337/head_4337.txt, probe.py/probe_out.txt). Relative paths
only, worktree-contained; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions
asked; no Co-Authored-By / Claude-Session / Assisted-by lines.