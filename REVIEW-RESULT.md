# REVIEW-RESULT.md - p3-delete-engine-refusals (round 15): review of the round-14 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (1eb766579; 28 commits, 6 files,
+802/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record - the
manager's original 16-line text) and REPORT-p3-delete-engine-refusals.md. The round-14 fix pass (1eb766579)
landed NO code, plan, config or test change (git diff 5a933fd36..HEAD is FIX-REPORT.md only) and answered
round-13's findings by re-verifying every blocking reason first-hand and leaving the scope call with the
manager. Every finding and every blocking reason below was re-verified first-hand this round, not carried on
trust; the code is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD -- engines/
tools/ serve/ config/` empty - re-run).

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-14: the
plan's required deletions are deferred by the coder, so the verdict is FIX-FIRST whatever the reason given.
The deferral's blocking reasons are real (each re-verified first-hand below), the round-14 coder pass changed
nothing and added nothing to the coder's plate, and a fifteenth coder round cannot resolve a scope decision.
The decision - accept the re-scope (merge the replaced slice as it stands, re-file the remainder onto the
successor jobs) or require the deletions here - is the manager's, not a coder's or a reviewer's. The technical
content does NOT block: the diff is one hunk, correct, pinned, and green.

## Plan conformance

Every numbered / required item of PLAN-p3-delete-engine-refusals.md (the manager's original 16-line text),
each marked done (commit) or missing:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (reads generate.cpp base:7847/:17983; "budgets come from the plan, MEM-8") | MISSING - deferred by the coder; reads re-verified present at :7847/:17983 (`std::min(env << 20, reserved)` - the slot table's sizing); no plan-supplied budget figure exists anywhere in the tree (plan_main.cpp carries no budget reference; the name's only other appearances are the refusal :19407, the classifier :30213, comments, docs) |
| 2 | Delete `give_floor` (def base:17856, uses 18015/18081-18082/18170/18300/18309/18583; "the floor is the staging ring") | MISSING - deferred; def + 11 live uses re-verified present; give_floor sizes the staging ring (evict_experts.hpp:12-13 "the caller sizes and passes in (`staging_slots`) - never a compiled constant", :96 "slots [0, staging) are the staging ring (never given)"; the engine's own comment generate.cpp:18136 "until p3-grow-path's Broker lands it is the routine floor"); the replacement (grow-path step 2's Broker, 4b736da5f0) is NOT an ancestor of base |
| 3 | Delete `give_tail` (def base:19262) | MISSING - deferred; def re-verified, used only at :19408 inside slot_admit_fit's refusal |
| 4 | Delete `slot_admit_fit`'s refusal strings (base:19403-19407: "no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget ... has no room for ...") | MISSING - deferred; strings re-verified verbatim at :19403-19407; they drive the admission classifiers (:22620's BRA ram/solo rule, :30197-30217's adm_ram/adm_solo, :30213 matching the budget literal) whose pins pass on their own literals (serve/test_batch_admit_fallback.py:401/:414-417, tools/release_gate.py:1116-1117, tools/test_release_gate.py:1291/:1304) - deleting them without step 2's Broker admission wait would leave admission refusing and break the classifier pins; the replacement (4b736da5f0 + F1/F2/F3) is NOT an ancestor of base |
| 5 | Delete `slot_grow_or_end`'s refusal strings + the ram/vram classification (base:19538-19544) | DONE - 1d7ea3545; the single code hunk generate.cpp:19535-19545 (-7/+5): the two `qsa_*_pin_failed()` bools and the three-string refusal stderr deleted, replaced by a CTX-1 comment + the neutral hold line; step 1's wait (BWAIT memory line :19534-19537, `return 2`) untouched |
| 6 | Delete the `ram`/`vram` finish words of a slot | MISSING - deferred; the three sites outside the deleted slice re-verified present (:19796 `slot_end(b, "vram", true)` YaRN move, :20471 `slot_end(b, "vram", false)` end_slots_vram, :29474 `finish = vram ? "vram" : "ram"`); grow-path's carried M2 ("the plan title not yet true engine-wide"); inside the deleted slice there are no finish words (the pin checks their absence) |
| 7 | Item 1's post-condition: after, no "no VRAM is left" / "no RAM is left" text in engines/qfn (history comments included) | MISSING - re-counted first-hand: 24 hits in 4 files (generate.cpp 21, verify.cpp 1, device_error.hpp 1, vram_park_pick.hpp 1), every one in the report's disclosed set, every one on a path whose replacement is NOT in base (solo/restore ERRs -> p3-delete-solo-session; expert-cache stderr + verify.cpp -> p3-delete-qe-refusals; slot_admit_fit + classifiers -> grow-path step 2); closure is tied to those jobs, so the post-condition cannot close here |
| 8 | Item 1's clause: update config/env_reads_allow.txt for deleted names' env reads | DONE (N/A) - no env read of a deleted name was removed: the deleted stderr only NAMED the vars inside message text; the reads remain where the budget is sized (:7847/:17983) and where the reclaim modes are configured; check_env_ban rc 0, "3116 reads, all in the allowlist (2263 pairs)" - identical to int-p3d, allowlist correctly untouched |
| 9 | Item 2: a pin test (engine-lines host test or source-independent check) that the QFN engine emits no memory refusal on the fake paths, tagged CTX-1 | DONE - tools/test_delete_engine_refusals.py (6d05ac807 + 3438fb27c + 77571511d refined it per earlier reviews): both forms - the source pin (SlotGrowOrEndTest, region between unique anchors, per-site BWAIT counts, tail-specific return-2, refusal-absence) and the engine-lines host test (GrowTailFixtureTest: the tail's own statements compiled with the host C++ compiler and RUN) - 12/12 OK rc 0 in both run forms, re-run this round, no skips (the fixture compiled and ran); teeth re-probed with my own mutation probe this round (scratch/rev15/mutation_probe.py, tree untouched): refusal re-added CAUGHT, tail return-2 deleted CAUGHT, tail BWAIT guard deleted CAUGHT, baseline 12/12 PASS; base 16db01c3af's generate.cpp carries 0 CTX-1 tags so both classes block the base state |
| 10 | "Run ONLY: that test + check_env_ban + the stdout lint" | DONE - reproduced one at a time, CPU only, logs scratch/rev15/: the pin 12/12 rc 0 both forms; check_env_ban rc 0 (3116/2263); stdout lint rc 1 with the same 9 failures, ALL pre-existing on base (the 8 sibling *_test.cpp files show no diff in the range; generate.cpp:4337/4339 byte-identical to base via git show and outside the single hunk - re-verified). No other test module run |
| 11 | REPORT with the deleted list (file:line on base) and "Rules checked" | DONE - 64bc9c1e3 (REPORT-p3-delete-engine-refusals.md, 215 lines: deleted list with base line numbers, the blocked remainder each on its named replacement, item 1's post-condition remainder, env reads, the pin, Rules checked, GPU work owed) |

Rows 1/2/3/4/6/7 missing -> the brief's binding rule makes the verdict FIX-FIRST, whatever the reason given.
The manager's decision (recorded in FIX-REPORT.md rounds 11-14 with the coder's recommendation unchanged):
option 1 accept the re-scope - if accepted, the branch merges as it stands; option 2 require the deletions
here - fails on the verified costs above (the ring unsized, admission refusing, pins broken); option 3
re-file the plan - outside this branch. This review endorses the coder's handling of F1 across rounds 6-14
and adds nothing to the coder's plate.

## Findings

### F1 (blocking, plan conformance - the manager's call)

The plan's required deletions are deferred (rows 1/2/3/4/6) and item 1's post-condition is unmet (row 7).
Every blocking reason re-verified first-hand this round:

- Ancestry: `e08d7e9453` (step 1) and `0f8b6d75a0` (its nit N1) ARE ancestors of base 16db01c3af; the Broker
  `4b736da5f0` and tip `f92329d0b3` are NOT (all four commits exist; `git merge-base --is-ancestor` re-run).
- `give_floor` (generate.cpp:17856) sizes the staging ring: evict_experts.hpp:12-13 ("the caller sizes and
  passes in (`staging_slots`) - never a compiled constant"), :96 ("slots [0, staging) are the staging ring
  (never given)"), and the engine's own comment generate.cpp:18136 ("until p3-grow-path's Broker lands it is
  the routine floor"). Deleting it now leaves the ring unsized.
- No plan-supplied slot-budget figure exists in the tree: the `SAGUARO_ELASTIC_SLOTS_MIB` reads at
  generate.cpp:7847/:17983 are the slot table's only sizing; deleting them sizes the slots by nothing.
- `slot_admit_fit`'s refusal (:19403-19407, with `give_tail`'s only use at :19408) drives the admission
  classifiers (:22620, :30197-30217) whose pins pass on their own literals (serve/test_batch_admit_fallback.py:401/:414-417,
  tools/release_gate.py:1116-1117, tools/test_release_gate.py:1291/:1304 - all re-read); deleting the strings
  without the Broker's admission wait would break those pins and leave admission refusing.
- The remaining 24 grep hits are each on a disclosed successor path (p3-delete-solo-session, p3-delete-qe-refusals,
  grow-path step 2), verified hit-by-hit against the report's set.

The coder's governing constraint is the plan's own text ("Delete only what the P3 paths have replaced; nothing
new"), and the coder has re-verified and re-stated it for nine consecutive rounds; the round-4 self-taken
re-scope was correctly reverted (8470d670e5). The scope decision is the manager's.

### Correctness of what IS here (no finding - verified, not blocking)

- The single hunk generate.cpp:19535-19545 is reachable only on the table-exhausted shortfall path: the happy
  path (`r == 0`, :19509-19513), the busy-card return (`r == 2`, :19515) and the foreign-pressure wait
  (:19525-19526) all precede it unchanged; the BWAIT protocol line (:19534-19537) and `return 2` are step 1's,
  untouched. Control flow is identical - only the stderr text changed (a refusal message for a neutral hold
  line). The deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls are pure atomic loads
  (src/core/layer.cpp:2501 `g_dev_failed.load()`, :3031-3033 `g_host_failed.load()`; declarations
  include/strata/core/layer.hpp:454/:507 - re-read), so dropping them has no other effect; the function's other
  `qsa_host_pin_failed()` use (the ram_reclaim loop's condition, :19492) is untouched.
- Behaviour with the feature off / unchanged paths: byte-identical - the diff is one hunk; every other line of
  every file is unchanged (name-status: only M on generate.cpp and REVIEW-RESULT.md over the range, plus the
  new pin and the report files).
- Locks/threads/stdout: no lock change (the deleted calls are loads), no thread change, no stdout change - the
  one changed line writes stderr. The server pumps engine stderr without scanning it (qfn_engine.py:1182
  `copy_lines`), and the refusal vocabulary keys off ERR/BRE protocol-line text (qfn_engine.py:366-374
  `engine_refusal`) - the deleted line was a stderr log, never an ERR/BRE line, so no server-side routing
  depended on it (re-read).
- Generated-file rule: trivially satisfied - `git diff --name-only` over the range shows no serve/, config/ or
  tools/saguaro/ file; serve/qfn_engine.py and tools/saguaro/extract_qfn_engine.py untouched.
- Tests: no test changed answered->refused and no assertion weakened - the only test change over the range is
  the ADDED pin, which strengthens CTX-1 (a re-added refusal fails it - probe-verified this round). The
  admission classifiers' pins (test_batch_admit_fallback.py, release_gate.py, test_release_gate.py) are
  untouched and remain the record of what admission still says until step 2 lands.
- The pin's anchors are unique (each `src.count(...) == 1`, asserted in the test), the CTX-1 tag is pinned
  unique, and the per-site BWAIT counts (early site vs tail site) survive a one-site edit - the round-13/14
  review's N1/N3 concerns are resolved in the code.
- No out-of-tree paths (the pin resolves everything from `__file__`; temp files under scratch/), no secrets,
  no attribution trailers on any of the 28 commits (git trailers parser over the range: 0 matches).

### Info (no action; carried from earlier rounds, correctly unchanged)

- I1. The stdout lint's 9 failures are all pre-existing on base (8 sibling test files + generate.cpp:4337/4339,
  the base's own --plan-json dump). No allowlist entry added here - correct ("nothing new"); the failures
  belong to their owners' jobs.
- I2. The engine build/link remains unproven: `-fsyntax-only` and the fixture's compile-and-run are the only
  compile evidence (no CPU engine build exists). Listed for the manager with the GPU work below.
- I3. `tools/engine_lines.py:59` hardcodes `-std=c++17` in the shared fixture builder; the new fixture is
  C++17-clean today. Changing a shared harness (test_batch_admit_fallback.py also consumes it) under a
  deletion job is "new" - correctly left to the harness owner.
- I4. The report's base line numbers were spot-checked (7847/17983, 17856, 19262, 19403-19408, 19796/20471,
  29474, 4337/4339) and the spec citations match (CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56, ERR-8 :179, section
  7 Removed :186-187, VER-3 :290, ARCH 5.4 ref/ARCH-saguaro.md:582 - the brief's "plans/arch-next/" paths are
  carried at ref/ in this tree).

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
plan's run list reproduced one at a time, CPU only (logs scratch/rev15/: pin standalone + module, env_ban,
stdout_lint; my mutation probe scratch/rev15/mutation_probe.py, tree untouched - GENERATE_CPP repointed
in-process). Relative paths only, worktree-contained; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no
sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.