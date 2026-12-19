# FIX-REPORT.md - p3-delete-engine-refusals (round 26)

Answers REVIEW-RESULT.md (795ef0453, round 26) finding by finding. No code, plan, config or test change this
pass: the review's single blocking finding F1 is a manager scope call by its own terms ("the scope call is the
manager's"; "a twenty-sixth coder round cannot resolve a scope decision"; option 1 - "this branch needs no
further work"), and the review carries no nits ("### Nits - none"; Info I1-I5 are "no action"). Every blocking
reason was re-verified FIRST-HAND this round before that conclusion was carried (below); the tree is unchanged
and byte-identical to the state rounds 2-3 verified.

## F1 (blocking) - the plan's required deletions are deferred; the scope call is the manager's

**Not changed - cannot be changed on this branch; escalated to the manager, options unchanged.** Every blocking
reason re-verified first-hand this round (logs under `scratch/fix26/`):

- **Tree identical**: `git diff 77571511df..HEAD -- engines/ tools/ serve/ config/` = 0 bytes
  (`scratch/fix26/tree_identical.txt`); `git diff d32271293..HEAD --stat` is REVIEW-RESULT.md only - the only
  change since the verified code state is the review itself. The engine diff is still ONE hunk
  `@@ -19535,13 +19535,11 @@` (-7/+5, hunk count re-run = 1, `scratch/fix26/engine_diff.txt`).
- **Ancestry** (`scratch/fix26/ancestry.txt` - re-run): step 1 `e08d7e9453` and its nit `0f8b6d75a0` ARE
  ancestors of base `16db01c3af`; the Broker `4b736da5f0` is neither of base nor HEAD; the grow-path tip
  `f92329d0b3` is NOT an ancestor of HEAD. The plan's governing constraint ("Delete only what the P3 paths have
  replaced; nothing new") therefore forbids landing rows 1/2/3/4/6 here - their replacements are not in this
  branch. The round-4 self-taken re-scope stays reverted (`8470d670e` in HEAD's history) and the plan's diff
  from the revert to HEAD is 0 lines - re-run.
- **Row 1 (`SAGUARO_ELASTIC_SLOTS_MIB`)**: the reads re-read verbatim at `generate.cpp:7847` and `:17983` -
  `std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` - the
  slot table's only sizing (`scratch/fix26/elastic.txt`; the other two occurrences are the refusal string at
  `:19407` and the classifier literal at `:30213`, both row 4's). `engines/qfn/src/plan/plan_main.cpp`
  re-scanned: 73 lines, 0 `budget`/`SAGUARO_ELASTIC`/`mib` matches - no plan-supplied budget figure exists
  anywhere in the tree. Deleting the reads now sizes the slot table by nothing.
- **Row 2 (`give_floor`)**: def re-read at `generate.cpp:17856` (`const int64_t give_floor = 128;`),
  occurrences re-counted - 20 lines - with the live uses re-read (`:18015`, `:18170`, `:19415` among them;
  `scratch/fix26/defs_uses.txt`), sizing the staging ring via the `:18169-18171` call site (`ExpertVramEvictable`'s
  `staging_slots` argument; `evict_experts.hpp` sizes it from the caller, "never a compiled constant"; the
  engine's own comment `:18136` - "until p3-grow-path's Broker lands it is the routine floor"). Deleting it now
  leaves the ring unsized.
- **Row 3 (`give_tail`)**: grep re-run - exactly 2 occurrences, the def `:19262` and its only use `:19408`
  inside `slot_admit_fit`'s refusal. It goes with row 4's strings or stays.
- **Row 4 (`slot_admit_fit`'s refusal strings)**: re-read verbatim at `:19402-19408` ("no RAM is left to pin",
  "no VRAM is left for", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for" -
  `scratch/fix26/refusals.txt`) - they drive the classifiers that key on those exact prefixes (`:22620`'s BRA
  `ram`/`solo` rule, `:30197-30217`'s `adm_ram`/`adm_solo`, `:30213` matching the budget literal - re-read in
  `scratch/fix26/grep_exact.txt`), whose pins pass on their own literals. Deleting the strings without the
  Broker's admission wait would leave admission refusing with the classifiers silently dead while their pins
  keep passing.
- **Row 6 (the `ram`/`vram` finish words outside the deleted slice)**: `:19796` (`slot_end(b, "vram", true)`,
  the YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474`
  (`finish = vram ? "vram" : "ram"`) - all re-read (`scratch/fix26/refusals.txt`), all live; grow-path's
  carried M2.
- **Row 7 (item 1's grep post-condition)**: re-counted with the plan's exact strings - 24 hits in 4 files
  (`scratch/fix26/grep_exact.txt`): generate.cpp 21, verify.cpp:892 1, device_error.hpp:7 1,
  vram_park_pick.hpp:2 1 - identical to the review's count. Every one is in the REPORT's disclosed set on a
  successor path (p3-delete-solo-session, p3-delete-qe-refusals, grow-path step 2; chain
  `ref/P3-BREAKDOWN.md:108`/`:109`/`:115`/`:129`). The three comment-shaped hits were re-read
  (`scratch/fix26/comment_hits.txt`): each documents a refusal still LIVE on this branch (verify.cpp's
  diagnostic names the live expert-cache line; device_error.hpp records the live zombie-engine sticky-error
  behaviour; vram_park_pick.hpp documents the live vram_reclaim refusal) - the plan's "history comments ...
  which you also drop" clause has no remaining work here, and dropping them now would be "new". The
  `config/env_reads_allow.txt` clause stays N/A: the file is byte-identical base vs HEAD (diff = 0 bytes,
  re-run) and no env read of a deleted name was removed (the deleted stderr only named the vars in message
  text) - check_env_ban re-confirms.

The manager's three options, unchanged:

1. **Accept the re-scope** - the branch merges as it stands (this round's verification supports the slice it
   lands); the plan is amended in the manager's name and the remainder re-filed to grow-path step 2 /
   p3-delete-solo-session / p3-delete-qe-refusals. The review: "If accepted, this branch needs no further work."
2. **Require the deletions here** - fails on the verified costs above (the ring unsized, the slots sized by
   nothing, admission refusing with the classifier pins passing on their literals, the plan's own constraint
   violated).
3. **Re-sequence the plan** behind grow-path step 2 - outside this branch.

The coder's recommendation is unchanged (option 1) but the call stays the manager's - round 4's self-taken
re-scope was reverted in round 5 (`8470d670e`) and is not repeated. The review itself endorses the handling
across rounds 6-25: "adds nothing to the coder's plate".

## Nits - none

The review carries no nits ("### Nits - none"); there is nothing cheap to fix.

## Info (no action) - honoured

- **I1** (the stdout lint's 9 failures pre-existing on base): re-verified first-hand - this round's run
  reproduces rc 1 with the same 9 failures (`scratch/fix26/stdout_lint.log`); the 8 sibling `*_test.cpp` files
  have zero diff in the range and `generate.cpp:4335-4341` (the lint's 4337/4339 hits) is byte-identical base
  vs HEAD, outside the single hunk (`scratch/fix26/lint_preexisting.txt`). Owned by their jobs' lint-allowlist
  work, not this branch.
- **I2** (engine build/link unproven on CPU): carried as GPU work owed below.
- **I3** (`tools/engine_lines.py:58` `-std=c++17`): NOT changed - shared harness
  (`serve/test_batch_admit_fallback.py` also consumes it), the plan's run clause forbids running the other
  consumer here, and C++20 is not a safe superset for arbitrary C++17 fixture code. The new fixture is
  C++17-clean (this round's pin re-ran green under the unchanged flag). Left to the harness owner.
- **I4** (cited line numbers/spec citations verified): accepted; re-verified this round where the F1 facts
  touch them (the reads, the def, the refusal strings, the classifiers, the grep count).
- **I5** (REPORT says "10 checks", pin is now 12): no action - the REPORT is the initial-delivery snapshot;
  this round's pin re-runs 12/12 in both forms.

## Verification - the plan's run list, one at a time, CPU only (logs `scratch/fix26/`)

| Check | Result | Log |
|-------|--------|-----|
| `python tools/test_delete_engine_refusals.py` | rc 0, 12/12 OK, no skips (fixture compiled and ran) | `pin_standalone.log` |
| `python -m unittest -v tools.test_delete_engine_refusals` | rc 0, 12/12 OK (module form) | `pin_module.log` |
| `python tools/check_env_ban.py` | rc 0 - "3116 reads, all in the allowlist (2263 pairs)", identical to every prior round | `env_ban.log` |
| `python tools/lint/stdout_lint.py` | rc 1, the same 9 failures, all pre-existing (I1) | `stdout_lint.log` / `stdout_lint_rc.txt` |

No code changed this pass, so these runs confirm the tree. No GPU, no engine binary, no nvidia-smi, no
CUDA/HIP test binaries; everything under the worktree; temp files under `scratch/fix26/`.

## GPU work owed (left to the manager - none run here)

- **CB2** (the plan's line 4: card batch 2 on int-p3d before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending ram/vram, the neutral hold line on stderr.
- The engine build/link on a card rig (I2 - unproven on CPU; `-fsyntax-only` and the pin fixture's
  compile-and-run are the only compile evidence).
- The blocked remainder when the scope call and grow-path step 2 / the re-filed jobs land: `give_floor` (with
  the staging ring's sizing), the `SAGUARO_ELASTIC_SLOTS_MIB` reads (against a plan-supplied figure - none
  exists in the tree yet - with the `config/env_reads_allow.txt` update), `give_tail`, `slot_admit_fit`'s
  refusal and its classifiers, the engine-wide `ram`/`vram` finish words; then row 7's grep closes with
  p3-delete-solo-session and p3-delete-qe-refusals.
- grow-path's own owed list (CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, pin_budget_test) stands
  independent of this job.

Round 25's FIX-REPORT superseded, in history at d32271293; earlier rounds at 7e75d18e6/0d0809464/8c961c3ba/
66c72cb96/983a72309/64001e51a/9cb6089b5/d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/1f579c6f4e/17bf59688d/
1d8d167ffe/525016e9f/1a7a4d5b2/6e68fb79a/1eb766579/94af2432c. `serve/qfn_engine.py` untouched; named-path
add, never `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines.