# FIX-REPORT.md - p3-delete-engine-refusals, round 22: REVIEW-RESULT.md (3a7eef2e7, round 21) answered finding by finding

No code, plan, config or test change this pass. The round-21 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "A twenty-first coder round cannot resolve a scope decision; nothing is added to the
coder's plate", the call "is the manager's", and option 1: "If accepted, this branch needs no further work". The
review records every blocking reason as re-verified FIRST-HAND this round and the technical content as clean
("Correctness - clean (no findings)"). The review carries NO nits - its Info items I1-I4 are explicitly "Info (no
action)". This pass re-verified every blocking reason and every correctness claim first-hand again (below, not
taken on trust), reproduced the plan's run list one at a time CPU only (logs scratch/fix22/), and changed nothing;
the scope call stays the manager's. Round 4's self-taken re-scope was reverted in round 5 (`8470d670e`) as not the
decision of record and is not repeated; the plan of record remains the manager's original 16-line text.

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The round-21 review re-verified all blocking reasons first-hand; this pass re-verified them again first-hand, one
by one, on the current tree (HEAD 3a7eef2e7, `git status` clean, worktree == HEAD):

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`, scratch/fix22/ancestry.txt)**: grow-path step 1
   (`e08d7e9453`) and its nit (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of base
   `16db01c3af`; the Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) - step 2's replacements for the deferred
   remainder - are NOT (all four commits exist). The plan's governing rule ("Delete only what the P3 paths have
   replaced; nothing new") therefore forbids landing the deferred deletions here: their replacements are not in
   base, so anything deleted in their place would be "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` -
   scratch/fix22/env_reads.txt; the name's other occurrences are the `:302` comment, the `:19407` refusal, the
   `:30213` classifier and the pin/test literals). `engines/qfn/src/plan/plan_main.cpp` re-scanned this round: 73
   lines, 0 matches for `budget|SAGUARO_ELASTIC` - no plan-supplied budget figure exists anywhere in the tree;
   deleting the reads now sizes the slot table by nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - `evict_experts.hpp:11-13` (re-read this round: "MEM-8 removes the fixed 128-slot floor and puts
   the expert VRAM floor at the staging ring the expert stream needs, which the caller sizes and passes in
   (`staging_slots`) - never a compiled constant"), `:96` ("slots [0, staging) are the staging ring (never
   given)") and `:138` (the `staging_` member), plus the engine's own comment `generate.cpp:18136` (re-read:
   "until p3-grow-path's Broker lands it is the routine floor"). Live uses re-counted this round
   (scratch/fix22/give_floor.txt: `:18015`, `:18081-18082`, `:18170`, `:18300`, `:18309`, `:18583-18584`,
   `:19047`, `:19050`, `:19205-19206`, `:19415`, plus the `:18068`/`:18208`/`:18574`/`:19299`/`:25569` comments).
   Deleting it now leaves the ring unsized; the caller that would size it is the Broker, not an ancestor of base
   (point 1).
4. **`give_tail`** - def `generate.cpp:19262`; grep re-run this round over the file: exactly 2 occurrences - the
   def and its only use at `:19408` inside `slot_admit_fit`'s refusal (scratch/fix22/give_tail.txt). It goes with
   point 5's strings or stays.
5. **`slot_admit_fit`'s refusal strings** - re-read verbatim this round at `generate.cpp:19402-19408` ("no RAM is
   left to pin ...", "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...").
   They drive the admission classifiers that key on those exact message prefixes - `:22620`'s BRA `ram`/`solo` rule
   (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`) and `:30197-30217`'s `adm_ram`/`adm_solo` (`:30213`
   matching the budget literal) - both re-read this round (scratch/fix22/classifiers.txt), and whose pins pass on
   their own literals (`serve/test_batch_admit_fallback.py` re-read this round: `:401` extracts the classifier's
   own lines between `adm_ram = err.rfind("no RAM is left", 0) == 0;` and `std::string::npos;`, and the fixture is
   fed the engine's own error shapes as literals - scratch/fix22/admit_pins.txt). Deleting the strings without the
   Broker's admission wait would leave admission refusing with the classifiers silently dead while their pins keep
   passing on their literals - worse than the refusal. The replacement (Broker `4b736da5f0` + step 2; re-file
   targets p3-delete-solo-session / p3-delete-qe-refusals) is not in this branch (point 1).
6. **The `ram`/`vram` finish words outside the deleted slice** - `generate.cpp:19796` (`slot_end(b, "vram", true)`,
   the YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram ? "vram" :
   "ram"`, the serve loop's finish classification) - all re-read this round and all live (scratch/fix22/
   tree_claims.txt); grow-path's carried M2 ("the plan title not yet true engine-wide"); deleting them here would
   be "new", not the plan's "delete only what the P3 paths have replaced".
7. **Item 1's grep post-condition re-counted this round with the plan's exact strings** (scratch/fix22/
   grep_exact.txt): 24 hits in 4 files - generate.cpp 21, verify.cpp 1 (`:892`), device_error.hpp 1 (`:7`),
   vram_park_pick.hpp 1 (`:2`) - every one in the REPORT's disclosed set
   (REPORT-p3-delete-engine-refusals.md:98-117), each on a path whose replacement is NOT in base: solo/restore/
   parked ERRs -> p3-delete-solo-session (Wave E), expert-cache stderr (`generate.cpp:9693`) + verify.cpp ->
   p3-delete-qe-refusals (Wave F), slot_admit_fit's refusal + the classifiers -> grow-path step 2. The dependency
   chain re-read in ref/P3-BREAKDOWN.md:129-130.
   **The plan's "history comments ... you also drop" clause has no remaining work on this branch**: grepped this
   round for the deleted slice's own old wording ("no RAM is left to pin its context", "no VRAM is left for its
   context", "the slot budget has no room to grow") across engines/, serve/, tools/ and tests/ - no comment
   anywhere records it (scratch/fix22/history_comments.txt); the deleted tail's history lives only in the hunk that
   replaced it. The four comment-shaped hits that DO remain (`generate.cpp:8255`, `:26498`, `device_error.hpp:7`,
   `vram_park_pick.hpp:2`) all document refusals that are still LIVE (`:26500`/`:26504`'s solo ERRs, the expert
   cache, `vram_reclaim`) - dropping them now would strip rationale comments from live code this job has not
   replaced ("nothing new"), which is why the review and the REPORT classify them with the successor jobs. The
   post-condition cannot close here; closure is tied to those jobs.

The tree is byte-identical to the state rounds 2-3 verified: `git diff 77571511df..HEAD -- engines/ tools/ serve/
config/` = 0 bytes (re-run this round, scratch/fix22/tree_claims.txt). The range's only code hunk is the verified
`generate.cpp:19535-19545` (`@@ -19535,13 +19535,11 @@`, -7/+5; hunk count re-run this round = 1, re-read) - the
two `qsa_*_pin_failed()` bools (pure atomic loads) and the three-string refusal stderr deleted, replaced by the
CTX-1 comment and the neutral hold line "saguaro batch: elastic slot %d waits at %lld tokens"; step 1's BWAIT
memory line and `return 2` untouched (scratch/fix22/code_diff.txt). The name-status re-run: 6 files, the only code
file generate.cpp; none of them generated. The job's CTX-1 tag (`// p3-delete-engine-refusals (CTX-1)`) is present
exactly once in the current source and ZERO times in base `16db01c3af` (re-counted this round), so both pin
classes block the base state.

**The manager's three options, with the coder's recommendation unchanged:**

- **Option 1 - accept the re-scope** (merge the replaced slice as it stands, re-file the remainder onto the
  successor jobs). The review's own words: "If accepted, this branch needs no further work". The coder's
  recommendation. The call is the manager's: round 4's self-taken re-scope was reverted in round 5 (`8470d670e`)
  as not the decision of record, and this pass does not repeat it.
- **Option 2 - require the deletions here.** Fails on the verified costs above: the staging ring unsized (point
  3), the slot table sized by nothing (point 2), admission refusing with the classifier pins passing on their
  literals and the classifiers silently dead (point 5), and the plan's own "nothing new" rule violated (points
  1, 6, 7). The review's own words: option 2 "fails on the verified costs above".
- **Option 3 - re-sequence the plan.** Outside this branch (the review's own words).

## Nits - the review carries none; the Info items are "no action" per the review

- **I1 (the stdout lint's 9 failures are pre-existing on base)** - honoured: re-verified first-hand this round -
  the 8 sibling `*_test.cpp` files have zero diff in the range (`git diff --name-only '*_test.cpp'` = 0) and
  `generate.cpp:4335-4341` (the `--plan-json` dump's neighbours, the lint's 4337/4339 hits) is byte-identical to
  base via `git show` + diff and outside the single hunk (scratch/fix22/lint_preexisting.txt). No allowlist entry
  added - "nothing new"; the review: "Owned by their jobs' lint allowlist work, not this branch."
- **I2 (the engine build/link remains unproven on CPU)** - no action possible here: it is GPU/rig work, listed
  under "GPU work owed" below. The only compile evidence on this byte-identical code remains `-fsyntax-only`
  (earlier rounds) and this round's fixture compile-and-run (no skips).
- **I3 (`tools/engine_lines.py`'s `-std=c++17` flag)** - NOT changed, declined a fifteenth time, for the review's
  own verified reasons: it is the shared harness (`serve/test_batch_admit_fallback.py` also consumes it), the
  plan's run clause forbids running the other consumer here so a `-std=c++20` switch is unverifiable, C++20 is not
  a safe superset for arbitrary C++17 fixture code, and changing a shared harness under a deletion job is "new";
  the new fixture is C++17-clean today (the pin re-ran green under the unchanged flag this round, both forms). The
  review: "correctly left unchanged; carried for the harness owner."
- **I4 (every cited line number and spec citation verified)** - no action; every line number cited in this report
  was re-read first-hand this round; the reviewer re-verified the spec citations this round (CTX-1
  ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3 :290, the ERR set section 7 Removed :179/:186-187, ARCH 5.4
  ref/ARCH-saguaro.md:582, P3-BREAKDOWN Waves E/F and the dependency chain).

## Verification - the plan's run list, one at a time, CPU only (logs scratch/fix22/)

No code changed this pass, so these confirm the tree; nothing else was run.

1. **The pin** (`tools/test_delete_engine_refusals.py`): 12/12 OK, rc 0, BOTH forms - standalone
   (scratch/fix22/pin_standalone.txt) and `-m unittest -v` (scratch/fix22/pin_module.txt) - no skips; the
   GrowTailFixtureTest fixture compiled and ran with the host C++ compiler.
2. **check_env_ban** (`tools/check_env_ban.py`): rc 0, "3116 reads, all in the allowlist (2263 pairs)"
   (scratch/fix22/env_ban.txt) - identical to every prior round; the allowlist correctly untouched (no env read of
   a deleted name was removed: the deleted stderr only NAMED the vars inside message text; the reads remain where
   the budget is sized, `:7847`/`:17983`). The plan's "update config/env_reads_allow.txt" clause is conditioned on
   deleted names' reads, of which there are none; when step 2 lands and the budget reads go, the allowlist update
   comes with them.
3. **The stdout lint** (`tools/lint/stdout_lint.py`): rc 1 with the same 9 failures, ALL pre-existing on base
   (scratch/fix22/stdout_lint.txt; the pre-existence proof under I1 above).

No other test module run. No engine build, no GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries.
`serve/qfn_engine.py` untouched (serve/ config/ tools/saguaro/ 0-line diffs in the range - re-run this round); the
generated-file rule is trivially satisfied.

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
- grow-path's own owed list (CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, pin_budget_test) stands
  independent of this job, per the review.

## Process

Read-only on code: no code, plan, config or test edited; FIX-REPORT.md the only file written this pass. Rules
checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (:179/:186-187),
ARCH 5.4 (ref/ARCH-saguaro.md:582). Relative paths only, worktree-contained; logs under scratch/fix22/; no cd, no
cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; named-path add, never
`git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines. Round 21's FIX-REPORT superseded, in history
at 66c72cb96; earlier rounds at 983a72309/64001e51a/9cb6089b5/d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/
1f579c6f4e/17bf59688d/1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a/1eb766579/94af2432c.