# FIX-REPORT.md - p3-delete-engine-refusals, round 19: REVIEW-RESULT.md (36bcd9544, round 19) answered finding by finding

No code, plan, config or test change this pass. The round-19 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "The decision - accept the re-scope (merge the replaced slice as it stands, re-file
the remainder onto the successor jobs) or require the deletions here - is the manager's, not a coder's or a
reviewer's", "a nineteenth coder round cannot resolve a scope decision", and "This review endorses the coder's
handling of F1 across rounds 6-18 and adds nothing to the coder's plate". The review records the deferral's
blocking reasons as real (each re-verified first-hand by the reviewer this round) and the technical content as NOT
blocking ("the diff is one hunk, correct, pinned, and green"). The review carries NO nits - its Info items I1-I4
are explicitly "Info (no action; carried from earlier rounds, correctly unchanged)". This pass re-verified every
blocking reason and every correctness claim first-hand (below, not taken on trust), reproduced the plan's run list
one at a time CPU only (logs scratch/fix19/), and changed nothing; the scope call stays the manager's. Round 4's
self-taken re-scope was reverted in round 5 (`8470d670e5`) as not the decision of record and is not repeated; the
plan of record remains the manager's original 16-line text (re-verified this round: `wc -l` 16, `git status` clean,
the plan file's history shows exactly three commits - the round-4 re-scope `0d54e4c7e`, its acceptance
`dd110a103`, and the round-5 revert `8470d670e` restoring the original - scratch/fix19/engine_diff.txt).

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The round-19 review re-verified all blocking reasons; this pass re-verified them again first-hand, one by one, on
the current tree (HEAD 36bcd9544, `git status` clean, worktree == HEAD):

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`, scratch/fix19/ancestry.txt)**: grow-path step 1
   (`e08d7e9453`) and its nit N1 (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of
   base `16db01c3af`; the Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) - step 2's replacements for the
   deferred remainder - are NOT (all four commits exist). The plan's own governing rule ("Delete only what the P3
   paths have replaced; nothing new") therefore forbids landing the deferred deletions here: their replacements are
   not in base, so anything deleted in their place would be "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` -
   scratch/fix19/symbols.txt; the name's other occurrences are the `:302` comment, the `:19407` refusal, the
   `:30213` classifier and the pin/test literals). `engines/qfn/src/plan/plan_main.cpp` carries no budget
   reference (re-scanned this round: 73 lines, 0 matches for `budget|SAGUARO_ELASTIC`), so no plan-supplied budget
   figure exists anywhere in the tree; deleting the reads now sizes the slot table by nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - `evict_experts.hpp:11-13` (re-read this round, scratch/fix19/strings.txt: "MEM-8 removes the
   fixed 128-slot floor and puts the expert VRAM floor at the staging ring ... which the caller sizes and passes in
   (`staging_slots`) - never a compiled constant") and the engine's own comment `generate.cpp:18136` (re-read this
   round: "The staging ring (MEM-8's floor, in place of the fixed give_floor) is the caller's to size: until
   p3-grow-path's Broker lands it is the routine floor"). Live uses re-counted this round (scratch/fix19/symbols.txt:
   `:18015`, `:18081-18082`, `:18170`, `:18300`, `:18309`, `:18583-18584`, `:19047`, `:19050`, `:19205-19206`,
   `:19415`, plus the `:18068`/`:18208`/`:19299`/`:25569` comments). Deleting it now leaves the ring unsized; the
   caller that would size it is the Broker, not an ancestor of base (point 1).
4. **`give_tail`** - def `generate.cpp:19262`; grep re-run this round over the file: exactly 2 occurrences - the
   def and its only use at `:19408` inside `slot_admit_fit`'s refusal (scratch/fix19/symbols.txt). It goes with
   point 5's strings or stays.
5. **`slot_admit_fit`'s refusal strings** - re-read verbatim this round at `generate.cpp:19402-19408` ("no RAM is
   left to pin ...", "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...";
   scratch/fix19/strings.txt). They drive the admission classifiers that key on those exact message prefixes -
   `:22620`'s BRA `ram`/`solo` rule (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`) and `:30197-30217`'s
   `adm_ram`/`adm_solo` (`:30213` matching the budget literal) - both re-read this round
   (scratch/fix19/classifiers.txt), and whose pins pass on their own literals (`serve/test_batch_admit_fallback.py`
   re-read this round: `:401` extracts the classifier's own line, `:415-417` feed the fixture the engine's own
   error shapes as literals). Deleting the strings without the Broker's admission wait would leave admission
   refusing with the classifiers silently dead while their pins keep passing on their literals - worse than the
   refusal. The replacement (Broker `4b736da5f0` + F1/F2/F3; re-file targets p3-delete-solo-session /
   p3-delete-qe-refusals) is not in this branch (point 1).
6. **The `ram`/`vram` finish words outside the deleted slice** - `generate.cpp:19796` (`slot_end(b, "vram", true)`,
   YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram ? "vram" : "ram"`)
   - re-read this round (scratch/fix19/strings.txt); grow-path's carried M2 ("the plan title not yet true
   engine-wide"); deleting them here would be "new", not the plan's "delete only what the P3 paths have replaced".
7. **Item 1's grep post-condition re-counted this round with the plan's exact strings** (scratch/fix19/grep_exact.txt):
   24 hits of "no RAM is left"/"no VRAM is left" in engines/qfn - generate.cpp 21, verify.cpp 1 (`:892`, the
   expert-cache stderr's neighbor), device_error.hpp 1 (`:7`, history comment), vram_park_pick.hpp 1 (`:2`, history
   comment) - every one in the disclosed set, each on a path whose replacement is NOT in base (solo/restore ERRs ->
   p3-delete-solo-session; expert-cache stderr + verify.cpp -> p3-delete-qe-refusals; slot_admit_fit + the
   classifiers -> grow-path step 2). The post-condition cannot close here; closure is tied to those jobs
   (ref/P3-BREAKDOWN.md:108-109/:115/:129, re-read by the reviewer this round).

The tree is byte-identical to the state rounds 2-3 verified: `git diff 77571511df..HEAD -- engines/ tools/ serve/
config/` = 0 bytes (re-run this round). The range's only code hunk is the verified `generate.cpp:19535-19545`
(`@@ -19535,13 +19535,11 @@`, -7/+5, hunk count re-run this round; verbatim in scratch/fix19/engine_diff.txt) - the
two `qsa_*_pin_failed()` bools (pure atomic loads: `layer.cpp:2501` `return g_dev_failed.load();`, `:3031-3033`
`return g_host_failed.load();`, re-read this round, scratch/fix19/qsa.txt) and the three-string refusal stderr
deleted, replaced by the CTX-1 comment and the neutral hold line "saguaro batch: elastic slot %d waits at %lld
tokens"; step 1's BWAIT memory line and `return 2` untouched. The qsa functions keep their other 8 live callers
(`:8551`/`:19340`/`:19402`/`:19404`/`:19492`/`:26499`/`:28012`/`:29471`, re-counted this round), including the
ram_reclaim loop's `:19492` condition. The job's CTX-1 tag (`// p3-delete-engine-refusals (CTX-1)`) is present
exactly once in the current source and ZERO times in base `16db01c3af` (scratch/fix19/diff_tags.txt), so both pin
classes block the base state.

**The manager's three options, with the coder's recommendation unchanged:**

- **Option 1 - accept the re-scope** (merge the replaced slice as it stands, re-file the remainder onto the
  successor jobs). The review's own words: "if accepted, the branch merges as it stands". The coder's
  recommendation. The call is the manager's: round 4's self-taken re-scope was reverted in round 5 (`8470d670e5`)
  as not the decision of record, and this pass does not repeat it.
- **Option 2 - require the deletions here.** Fails on the verified costs above: the staging ring unsized (point
  3), the slot table sized by nothing (point 2), admission refusing with the classifier pins passing on their
  literals and the classifiers silently dead (point 5), and the plan's own "nothing new" rule violated (point 1).
- **Option 3 - re-file the plan.** Outside this branch.

## Nits - the review carries none; the Info items are "no action" per the review

- **I1 (the stdout lint's 9 failures are pre-existing on base)** - honoured: re-verified first-hand this round -
  the 8 sibling `*_test.cpp` files have zero diff in the range (`git diff --name-only '*_test.cpp'` = 0) and
  `generate.cpp:4335-4341` (the `--plan-json` dump's neighbours, the lint's 4337/4339 hits) is byte-identical to
  base via `git show` + diff and outside the single hunk (scratch/fix19/base_4337.txt vs head_4337.txt,
  lint_preexisting.txt). No allowlist entry added - "nothing new"; the failures belong to their owners' jobs.
- **I2 (the engine build/link remains unproven)** - no action possible here: it is GPU/rig work, listed under "GPU
  work owed" below. The only compile evidence on this byte-identical code remains `-fsyntax-only` (earlier rounds)
  and this round's fixture compile-and-run (no skips).
- **I3 (`tools/engine_lines.py:59` hardcodes `-std=c++17`)** - NOT changed, declined a thirteenth time, for the
  review's own verified reasons: it is the shared harness (`serve/test_batch_admit_fallback.py` also consumes it),
  the plan's run clause forbids running the other consumer here so a `-std=c++20` switch is unverifiable, C++20 is
  not a safe superset for arbitrary C++17 fixture code, and changing a shared harness under a deletion job is
  "new"; the new fixture is C++17-clean today (the pin re-ran green under the unchanged flag this round). The
  review: "correctly left to the harness owner". For the harness owner.
- **I4 (the report's base line numbers and spec citations verified)** - no action; every line number cited in this
  report was re-read first-hand this round, and the reviewer re-verified the spec citations this round (CTX-1
  ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3 :290, ERR-8 :179, section 7 Removed :186-187, ARCH 5.4
  ref/ARCH-saguaro.md:582, P3-BREAKDOWN :108-109/:115/:129).

## Verification - the plan's run list, one at a time, CPU only (logs scratch/fix19/)

No code changed this pass, so these confirm the tree; nothing else was run.

1. **The pin** (`tools/test_delete_engine_refusals.py`): 12/12 OK, rc 0, in both forms - standalone
   (scratch/fix19/pin_standalone.txt) and `-m unittest -v` (scratch/fix19/pin_module.txt) - no skips; the
   GrowTailFixtureTest fixture compiled and ran with the host C++ compiler against the stubbed protocol_printf.
2. **check_env_ban** (`tools/check_env_ban.py`): rc 0, "3116 reads, all in the allowlist (2263 pairs)"
   (scratch/fix19/env_ban.txt) - identical to every prior round; the allowlist correctly untouched (no env read of
   a deleted name was removed: the deleted stderr only NAMED the vars inside message text; the reads remain where
   the budget is sized, `:7847`/`:17983`).
3. **The stdout lint** (`tools/lint/stdout_lint.py`): rc 1 with the same 9 failures, ALL pre-existing on base
   (scratch/fix19/stdout_lint.txt; the pre-existence proof under I1 above).

No other test module run. No engine build, no GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries.
`serve/qfn_engine.py` untouched (0-line diff over the range; `serve/ config/ tools/saguaro/` covered by the 0-byte
diff re-run this round); the generated-file rule is trivially satisfied.

## GPU work owed (the manager's - none run here, per the run rule)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at the
  next settle, never ending ram/vram, and the new hold line's shape on stderr.
- **The engine build/link on a card rig** (unproven - I2): `-fsyntax-only` and the fixture compile-and-run are the
  only compile evidence.
- **The blocked remainder** when the manager's scope call and grow-path step 2 (and the re-filed jobs) land:
  give_floor + the staging ring's sizing, the SAGUARO_ELASTIC_SLOTS_MIB reads (with the
  config/env_reads_allow.txt update when the budget reads go), give_tail, slot_admit_fit's refusal + the
  classifiers (with test_batch_admit_fallback.py's pins), the engine-wide ram/vram finish words, then item 1's
  grep post-condition closing with p3-delete-solo-session / p3-delete-qe-refusals.

## Process

Read-only on code: no code, plan, config or test edited; FIX-REPORT.md the only file written this pass. Rules
checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (:179/:186-187),
ARCH 5.4 (ref/ARCH-saguaro.md:582). Relative paths only, worktree-contained; logs under scratch/fix19/; no cd, no
cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; named-path add, never
`git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines. Round 18's FIX-REPORT superseded, in history
at 64001e51a; earlier rounds at 9cb6089b5/d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/1f579c6f4e/17bf59688d/
1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a/1eb766579/94af2432c.