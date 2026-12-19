# FIX-REPORT.md - p3-delete-engine-refusals, round 16: REVIEW-RESULT.md (03e50ea37, round 15) answered finding by finding

No code, plan, config or test change this pass. The round-15 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "The decision - accept the re-scope ... or require the deletions here - is the
manager's, not a coder's or a reviewer's", "a fifteenth coder round cannot resolve a scope decision", and "This
review endorses the coder's handling of F1 across rounds 6-14 and adds nothing to the coder's plate". The review
records the deferral's blocking reasons as real (each re-verified first-hand by the reviewer this round) and the
technical content as NOT blocking ("the diff is one hunk, correct, pinned, and green"). This pass re-verified
every blocking reason and every correctness claim first-hand (below, not taken on trust), reproduced the plan's
run list one at a time CPU only (logs scratch/fix16/), and changed nothing; the scope call stays the manager's.
The review carries no nits - its Info items I1-I4 are explicitly "no action" (I3, the shared-harness C++17 flag,
is explicitly "correctly left to the harness owner" - not this job's file, and not cheap: see below).

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The round-15 review re-verified all blocking reasons; this pass re-verified them again first-hand, one by one, on
the current tree (HEAD 03e50ea37, `git status` clean, worktree == HEAD):

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`, scratch/fix16/ancestry.txt)**: grow-path step 1
   (`e08d7e9453`) and its nit (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of base
   `16db01c3af`; the Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) - step 2's replacements for the deferred
   remainder - are NOT (all four commits exist). The replacements the plan's own rule ("Delete only what the P3
   paths have replaced; nothing new") requires are not in base, so the deferred deletions cannot be landed here
   without being "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` -
   scratch/fix16/budget_reads.txt). `engines/qfn/src/plan/plan_main.cpp` carries no budget reference (re-scanned
   this round: 0 matches for `budget|SAGUARO_ELASTIC` in its 73 lines), so no plan-supplied budget figure exists
   anywhere in the tree; deleting the reads now sizes the slot table by nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - `evict_experts.hpp:11-13` ("MEM-8 removes the fixed 128-slot floor and puts the expert VRAM
   floor at the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled
   constant"), `:96` ("slots [0, staging) are the staging ring (never given)"), and the engine's own comment
   `generate.cpp:18136` (re-read this round: "The staging ring (MEM-8's floor, in place of the fixed give_floor)
   is the caller's to size: until p3-grow-path's Broker lands it is the routine floor"). Live uses re-counted this
   round (scratch/fix16/give_floor_uses.txt): `:18015/:18081-18082/:18170/:18300/:18309/:18583-18584/:19047/:19050/
   :19205-19206/:19415`. Deleting it now leaves the ring unsized; the caller that would size it is the Broker, not
   an ancestor of base (point 1).
4. **`give_tail`** - def `generate.cpp:19262` (re-read this round), used only at `:19408` inside
   `slot_admit_fit`'s refusal; it goes with point 5's strings or stays.
5. **`slot_admit_fit`'s refusal strings** - re-read verbatim this round at `generate.cpp:19403/19405-19406/19407`
   ("no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no
   room for ..."). Deleting them silently disables the admission classifiers that key on those exact message
   prefixes - `:22620`'s BRA `ram`/`solo` rule (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`, re-read)
   and `:30197-30217`'s `adm_ram`/`adm_solo` (`:30213` matching the budget literal, re-read) - whose pins keep
   passing on their own literals (`serve/test_batch_admit_fallback.py:401` extracts the engine's classifier
   between those anchors and `:414-417` feeds the fixture the engine's own error shapes; `tools/release_gate.py:1116-1117`
   the regexes; `tools/test_release_gate.py:1291`'s PAUL_LINES and `:1304` the engine's own lines - all re-read
   this round): a silently disabled classifier with green pins is worse than the refusal. The replacement (Broker
   `4b736da5f0` + F1/F2/F3; re-file targets p3-delete-solo-session / p3-delete-qe-refusals) is not in this branch.
6. **The `ram`/`vram` finish words outside the deleted slice** - `generate.cpp:19796` (`slot_end(b, "vram", true)`,
   YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram ? "vram" : "ram"`)
   - re-read this round; grow-path's carried M2 ("the plan title not yet true engine-wide"); deleting them here
   would be "new", not the plan's "delete only what the P3 paths have replaced".
7. **Item 1's grep post-condition re-counted this round**: 24 hits of "no RAM is left"/"no VRAM is left" in
   engines/qfn - generate.cpp 21, verify.cpp 1 (`:892`, the expert-cache stderr's neighbor), device_error.hpp 1
   (`:7`, history comment), vram_park_pick.hpp 1 (`:2`, history comment) - the three non-generate.cpp hits
   re-read this round, every one in the report's disclosed set (REPORT-p3-delete-engine-refusals.md:101-112/:203:
   solo/restore ERRs -> p3-delete-solo-session; expert-cache stderr + verify.cpp -> p3-delete-qe-refusals;
   slot_admit_fit + classifiers -> grow-path step 2), every one on a path whose replacement is not in base.
   Closure is tied to those jobs, so the post-condition cannot close here.
8. **The tree is byte-identical to the state rounds 2-3 verified** - `git diff 77571511df..HEAD -- engines/
   tools/ serve/ config/` is empty (re-run this round); the engine diff over the whole range is the single hunk
   `@@ -19535,13 +19535,11 @@` (-7/+5, re-verified), the step 1 BWAIT protocol line (`:19534-19537`) and
   `return 2` untouched; the deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls are pure atomic loads
   (re-read: `layer.cpp:2501` `return g_dev_failed.load();`, `:3031-3033` `return g_host_failed.load();`,
   declarations `layer.hpp:454/:507`), so dropping them has no other effect; the function's other
   `qsa_host_pin_failed()` use (the ram_reclaim loop's condition, `:19492`) is untouched.
9. **The pin's teeth carry over to this state** - the pin resolves everything from `__file__`; the CTX-1 tag it
   anchors on (`// p3-delete-engine-refusals (CTX-1)`) is carried exactly once by the current generate.cpp
   (`:19538`) and ZERO times by base `16db01c3af` (re-counted this round; the base's 7 other "CTX-1" comment
   mentions belong to other jobs and are not the pin's tag), so both pin classes block the base state; the
   anchors are asserted unique in the test itself. The reviewer's round-15 mutation probe (scratch/rev15/) caught
   refusal-re-added, tail-return-2-deleted and tail-BWAIT-guard-deleted on this byte-identical code.

**The decision, stated plainly**: every one of the review's blocking reasons re-verified above holds, and the
coder-side route (option 2 - delete the remainder here) fails on them: the slot table would be sized by nothing
(point 2), the staging ring unsized (point 3), a pinned classifier silently disabled while its pins keep passing
(point 5), the finish words' deletion "new" (point 6), and the plan's own "nothing new" rule violated (points 1/6).
Option 1 (accept the re-scope) and option 3 (re-sequence behind grow-path step 2) are the manager's calls, not the
coder's; round 4's self-taken re-scope was reverted in round 5 (`8470d670e5`) as not the decision of record and is
not repeated. The plan of record remains the manager's original 16-line text (re-verified: `wc -l` 16, `git status`
clean, zero diff on the plan file). **What the manager owes is the scope call the review frames - (1) accept the
re-scope as the manager's own plan update (the review: "if accepted, the branch merges as it stands"), (2) require
the deletions here despite the verified costs above, or (3) re-file the plan - outside this branch.** The coder's
recommendation is unchanged: option 1.

## Info I1-I4 (no action, per the review)

No action taken: the round-15 review records I1-I4 as "Info (no action; carried from earlier rounds, correctly
unchanged)". I1 (the stdout lint's 9 failures all pre-existing on base; no allowlist entry added here - correct,
"nothing new"; the failures belong to their owners' jobs) - re-verified first-hand this round (below). I2 (the
engine build/link remains unproven; `-fsyntax-only` and the fixture's compile-and-run are the only compile
evidence) - listed for the manager under GPU work owed. I3 (`tools/engine_lines.py:59` hardcodes `-std=c++17`;
"Changing a shared harness (test_batch_admit_fallback.py also consumes it) under a deletion job is 'new' -
correctly left to the harness owner") - not changed, declined a tenth time, for the review's own verified reasons:
the harness is shared, the plan's run clause ("Run ONLY: that test + check_env_ban + the stdout lint") forbids
running the other consumer here so a `-std=c++20` switch is unverifiable in this job, C++20 is not a safe superset
for arbitrary C++17 fixture code, and the new fixture is C++17-clean today (the pin re-ran green under the
unchanged flag this round). Not cheap; for the harness owner. I4 (the report's base line numbers and spec
citations spot-checked by the reviewer) - the citations re-checked this round match (the ref/ paths carry the
brief's plans/arch-next/ paths). This pass honoured the run rule: only this report and `scratch/fix16/` written;
no paths outside the worktree; no attribution trailers.

## Verification - the plan's run list, one at a time, CPU only (logs scratch/fix16/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone `scratch/fix16/pin_standalone.txt`
  and `-m unittest -v` `scratch/fix16/pin_module.txt`), no skips - the fixture compiled and ran with the host C++
  compiler.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`scratch/fix16/env_ban.txt`), identical to every prior round; the allowlist correctly untouched (no
  deleted-name env read was removed - the deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: rc 1, 9 failures (`scratch/fix16/stdout_lint.txt`) - ALL pre-existing on base,
  re-verified first-hand this round: the eight sibling `*_test.cpp` files (load_plan/memory_modes/conv_chunks/
  evict_conversations/evict_ple_cache/overrides/slot_binding/vlen_loan) carry no diff in the range
  (`git diff 16db01c3af..HEAD --name-status` shows only the 6 files: this report, the plan, REPORT,
  REVIEW-RESULT, generate.cpp, the pin), and `generate.cpp:4337/:4339` (the `--plan-json` fputs dump) are outside
  the job's single hunk `19535-19545` and byte-identical to base (re-verified via `git show` + diff,
  scratch/fix16/base_4337.txt vs head_4337.txt). None from this job; no allowlist entry owed here.
- The plan's run clause honoured: nothing else was run. No engine build (cannot link on CPU), no GPU, no engine
  binary, no nvidia-smi, no CUDA/HIP test binaries. The house `-fsyntax-only` check is not re-run: the code is
  byte-identical to the state round 2 verified with zero diagnostics. The classifier-pin files
  (`serve/test_batch_admit_fallback.py`, `tools/release_gate.py`, `tools/test_release_gate.py`) verified by read
  only - not plan-named, not run.

## GPU work owed (the manager's; nothing GPU was run in this pass - listed per the run rule)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link on a card rig: still unproven for this slice on any backend - the CPU tree cannot link
  the engine (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code
  since) and the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call and grow-path step 2 (and the re-filed jobs) land:
  `give_floor` + the staging ring's sizing, the `SAGUARO_ELASTIC_SLOTS_MIB` reads, `give_tail`,
  `slot_admit_fit`'s refusal + the classifiers (with `serve/test_batch_admit_fallback.py`'s pins), the
  engine-wide `ram`/`vram` finish words, then item 1's grep post-condition closing with p3-delete-solo-session /
  p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, `pin_budget_test`)
  stands independent of this job.

## Process

This pass wrote and committed only FIX-REPORT.md (named-path add, never `git add -A`) plus the logs under
`scratch/fix16/`; no code, plan, config or test file edited. No GPU, no engine build, no engine binary, no
nvidia-smi, no CUDA/HIP test binaries; the plan-named tests run one at a time, CPU only; relative paths only,
worktree-contained; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines. Rounds 1-14 FIX-REPORTs superseded, in history at
d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/1f579c6f4e/17bf59688d/1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a/
1eb766579. `serve/qfn_engine.py` untouched.