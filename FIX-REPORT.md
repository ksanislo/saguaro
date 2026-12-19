# FIX-REPORT.md - p3-delete-engine-refusals, round 14: REVIEW-RESULT.md (5a933fd36, round 13) answered finding by finding

No code, plan, config or test change this pass. The round-13 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "nothing further is owed by the coder on F1", "this review endorses that and adds
nothing to the coder's plate on F1, and a thirteenth coder round cannot resolve a scope decision", and "The
technical content is NOT what blocks the merge ... If the manager accepts option 1 the branch merges as it
stands". This pass re-verified every blocking reason first-hand (below, not taken on trust) and changed nothing;
the scope call stays the manager's. The one nit, N4, is declined again for the review's own verified reasons - it
is not this job's file, and changing it is unverifiable under the plan's run clause. The plan's run list was
reproduced one at a time, CPU only (logs scratch/fix13/): the pin 12/12 rc 0 in both forms, check_env_ban rc 0,
stdout lint rc 1 with the same 9 pre-existing failures - none from this job.

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The review re-verified all blocking reasons in round 13; this pass re-verified them again first-hand, one by one,
on the current tree (HEAD 5a933fd36, `git status` clean, worktree == HEAD):

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`)**: grow-path step 1 (`e08d7e9453`) and its nit
   (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of base `16db01c3af`; the Broker
   (`4b736da5f0`) and branch tip (`f92329d0b3`) - step 2's replacements for the deferred remainder - are NOT.
   The replacements the plan's own rule ("delete only what the P3 paths have replaced; nothing new") requires are
   not in base, so the deferred deletions cannot be landed here without being "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`).
   `engines/qfn/src/plan/plan_main.cpp` carries no budget reference (re-scanned this round: 0 matches), so no
   plan-supplied budget figure exists anywhere in the tree; deleting the reads now sizes the slot table by
   nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - `evict_experts.hpp:11-13` ("MEM-8 removes the fixed 128-slot floor and puts the expert VRAM
   floor at the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled
   constant"), `:96`, and the engine's own comment `generate.cpp:18135-18137` (re-read this round: "The staging
   ring (MEM-8's floor, in place of the fixed give_floor) is the caller's to size: until p3-grow-path's Broker
   lands it is the routine floor"). Deleting it now leaves the ring unsized; the caller that would size it is the
   Broker, not an ancestor of base (point 1).
4. **`give_tail`** - def `generate.cpp:19262` (re-read this round), used only at `:19408` inside
   `slot_admit_fit`'s refusal; it goes with point 5's strings or stays.
5. **`slot_admit_fit`'s refusal strings** - re-read verbatim this round at `generate.cpp:19403/19405/19407`
   ("no RAM is left to pin ...", "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no
   room for ..."). Deleting them silently disables the admission classifiers that key on those exact message
   prefixes - `:22620`'s BRA `ram`/`solo` rule (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`) and
   `:30197-30217`'s `adm_ram`/`adm_solo` (`:30213` matching the budget literal) - whose pins keep passing on
   their own literals (`serve/test_batch_admit_fallback.py:401/:414-417`, `tools/release_gate.py:1112-1118`,
   `tools/test_release_gate.py:1304-1318`): a silently disabled classifier with green pins is worse than the
   refusal. The replacement (p3-delete-solo-session / p3-delete-qe-refusals, `ref/P3-BREAKDOWN.md:109/:115`) is
   not in this branch.
6. **The `ram`/`vram` finish words outside the deleted slice** - `generate.cpp:19796` (YaRN move), `:20471`
   (`end_slots_vram`), `:29474` (`finish = vram ? "vram" : "ram"`) - are grow-path's carried M2; deleting them
   here would be "new", not the plan's "delete only what the P3 paths have replaced".
7. **Item 1's grep post-condition re-counted this round**: 24 hits of "no RAM is left"/"no VRAM is left" in
   engines/qfn - generate.cpp 21 (the live paul-kv-180k rule comment `:8255`, the expert-cache stderr `:9693`,
   the admission refusal `:19403/:19405`, the BRA rule `:22620`, the solo/restore/parked ERR paths
   `:26145/:26498/:26500/:26504/:26524/:26592/:27149/:28013-28020/:29650`, the classifiers
   `:30197/:30202/:30211/:30212/:30217`), verify.cpp:892, device_error.hpp:7, vram_park_pick.hpp:2 - every one
   in the report's disclosed set, every one on a path whose replacement is not in base. Closure is tied to
   p3-delete-solo-session / p3-delete-qe-refusals landing.
8. **The tree is byte-identical to the state rounds 2-3 verified** - `git diff 77571511df..HEAD -- engines/
   tools/ serve/ config/` is empty (re-run this round); the round-12 pass and this pass landed no code, and the
   engine's single hunk (`generate.cpp:19535-19545`, -7/+5) is exactly as rounds 2-6 probed.

**The decision, stated plainly**: every one of the review's blocking reasons re-verified above holds, and the
coder-side route (option 2 - delete the remainder here) fails on them: the slot table would be sized by nothing
(point 2), the staging ring unsized (point 3), a pinned classifier silently disabled while its pins keep
passing (point 5), and the plan's own "nothing new" rule violated (points 1/6). Option 1 (accept the re-scope)
and option 3 (re-sequence behind grow-path step 2) are the manager's calls, not the coder's; round 4's
self-taken re-scope was reverted in round 5 (`8470d670e5`) as not the decision of record and is not repeated.
The plan of record remains the manager's original 16-line text (re-verified: `wc -l` 16, `git status` clean, one
committed plan state). **What the manager owes is the scope call the review frames - (1) accept the re-scope as
the manager's own plan update (the review: "if the manager accepts option 1 the branch merges as it stands"),
(2) require the deletions here despite the verified costs above, or (3) re-sequence this job behind grow-path
step 2 - outside this branch.** The coder's recommendation is unchanged: option 1.

## N4 (nit, LOW, carried) - `tools/engine_lines.py:59` `-std=c++17`; NOT changed, declined a ninth time

Not cheap, and the review itself records the decline as correct ("correctly declined again for the verified
reasons ... For the harness owner"). Re-verified this round: the flag is at `tools/engine_lines.py:59` and the
file has a 0-line diff. The reasons: (a) the harness is shared - `serve/test_batch_admit_fallback.py:401` calls
`engine_lines.between` - and the plan's run clause ("Run ONLY: that test + check_env_ban + the stdout lint") and
the brief's run-ONLY rule forbid running the other consumer here, so a `-std=c++20` switch is unverifiable in
this job; (b) C++20 is not a safe superset for arbitrary C++17 fixture code (new keywords such as `concept` /
`requires` can break existing fixtures); (c) changing a shared harness under a deletion job is "new" against the
plan's own rule. Latent only - the extracted tail is C++17-clean today and the pin re-runs green under the
unchanged flag (this round, below). For the harness owner.

## Info I1-I9 (no action, per the review)

No action taken: the review records I1-I9 as informational (the round-12 pass changed records not code; the plan
of record is unambiguous; the engine diff is the single hunk with the deleted calls pure atomic loads; the
generated-file rule trivially satisfied; the pin's teeth re-probed by the reviewer; the run list reproduced; all
citations verified; the server-side vocabulary is p3-delete-qe-refusals' scope; no out-of-tree paths or secrets).
This pass honoured them: only this report and `scratch/fix13/` written; no paths outside the worktree; no
attribution trailers.

## Verification - the plan's run list, one at a time, CPU only (logs scratch/fix13/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone `scratch/fix13/pin_standalone.log`
  and `-m unittest` `scratch/fix13/pin_unittest.log`), no skips - the fixture compiled and ran with the host C++
  compiler.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`scratch/fix13/env_ban.log`), identical to every prior round; the allowlist correctly untouched (no
  deleted-name env read was removed - the deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: rc 1, 9 failures (`scratch/fix13/stdout_lint.log`) - ALL pre-existing on base:
  the eight sibling `*_test.cpp` files (load_plan/memory_modes/conv_chunks/evict_conversations/evict_ple_cache/
  overrides/slot_binding/vlen_loan) plus `generate.cpp:4337/:4339` (the `--plan-json` fputs dump, outside the
  job's single hunk `19535-19545`, byte-identical to base - re-verified by the review in I6 and by this round's
  empty `git diff 77571511df..HEAD` over engines/). None from this job; no allowlist entry owed here.
- The plan's run clause honoured: nothing else was run. No engine build (cannot link on CPU), no GPU, no engine
  binary, no nvidia-smi, no CUDA/HIP test binaries. The house `-fsyntax-only` check is not re-run: the code is
  byte-identical to the state round 2 verified with zero diagnostics under the quoted macro. The
  classifier-pin files (`serve/test_batch_admit_fallback.py`, `tools/release_gate.py`,
  `tools/test_release_gate.py`) verified by read only - not plan-named, not run.

## GPU work owed (the manager's; nothing GPU was run in this pass)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since) and
  the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs) lands
  it: F1's points 2-7 above, then item 1's grep post-condition together with p3-delete-solo-session /
  p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof,
  `pin_budget_test`) stands independent of this job.

## Process

This pass wrote and committed only FIX-REPORT.md (named-path add, never `git add -A`) plus the logs under
`scratch/fix13/`; no code, plan, config or test file edited. No GPU, no engine build, no engine binary, no
nvidia-smi, no CUDA/HIP test binaries; the plan-named tests run one at a time, CPU only; relative paths only,
worktree-contained; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines. Rounds 1-12 FIX-REPORTs superseded, in history at
d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/1f579c6f4e/17bf59688d/1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a.
`serve/qfn_engine.py` untouched.