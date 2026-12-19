# FIX-REPORT.md - p3-delete-engine-refusals, round 12: REVIEW-RESULT.md (c83392bbd, round 11) answered finding by finding

No code, plan, config or test change this pass. The round-11 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "nothing further is owed by the coder on F1", "this review endorses that and adds
nothing to the coder's plate on F1, and a tenth coder round cannot resolve a scope decision", and "The technical
content is NOT what blocks the merge ... If the manager accepts option 1 the branch merges as it stands". This
pass re-verified every blocking reason first-hand (below, not taken on trust) and changed nothing; the scope call
stays the manager's. The one nit, N4, is declined again for the review's own verified reasons - it is not this
job's file, and changing it is unverifiable under the plan's run clause.

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The review re-verified all blocking reasons in round 11; this pass re-verified them again first-hand, one by one,
on the current tree:

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`)**: grow-path step 1 (`e08d7e9453`) and its nit
   (`0f8b6d75a0`) - the replacements for the ONE deleted slice - ARE ancestors of base `16db01c3af` (rc 0 each);
   the Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) - step 2's replacements for the deferred remainder -
   are NOT (rc 1 each); all four commits exist (`git cat-file -t`). The replacements the plan's own rule ("delete
   only what the P3 paths have replaced; nothing new") requires are not in base, so the deferred deletions cannot
   be landed here without being "new".
2. **The `SAGUARO_ELASTIC_SLOTS_MIB` reads remain and size the slot table** - re-read verbatim this round at
   `engines/qfn/src/program/generate.cpp:7847` and `:17983`
   (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`).
   Tree-wide re-scan this round (30 matches): the name appears only at those reads, the refusal `:19407`, the
   classifier `:30213`, the comment `:302`, saguaro.py's card-side mirror `QFN_SLOT_BUDGET_MIB = 1024`
   (`saguaro.py:12249`, with its uses `:12119/:12255/:12278/:12290/:12293/:12305/:12310`), the allowlist
   (`config/env_reads_allow.txt:908`), the tests' literals (`serve/test_batch_admit_fallback.py:417/:442/:466/:473`,
   `serve/test_paul_kv_giveway.py:2/:279`, `tools/test_release_gate.py:1291/:1305`, `tools/release_gate.py:1083/:1117`,
   `tools/test_repeatable_switches.py:65`), the pin's own literals
   (`tools/test_delete_engine_refusals.py:15/:98/:162`), and docs (`docs/SETTINGS.md:2385`, `CHANGELOG.md:549`) -
   and `engines/qfn/src/plan/plan_main.cpp` exists and carries no budget reference (re-scanned this round: 0
   matches). No plan-supplied budget figure exists anywhere in the tree; deleting the reads now sizes the slot
   table by nothing.
3. **`give_floor` (def `generate.cpp:17856`, `const int64_t give_floor = 128;`, re-read this round) sizes the
   staging ring** - live uses re-counted this round: `:18015`, `:18081-18082`, `:18170`, `:18300`, `:18309`,
   `:18583-18584`, `:19047/:19050`, `:19205-19206`, `:19415` (plus the comments at `:18068/:18136/:18208/:18574/:19299/:25569`
   and `evict_experts.hpp:8`). `engines/qfn/src/program/evict_experts.hpp:11-13` (re-read): "MEM-8 removes the
   fixed 128-slot floor and puts the expert VRAM floor at the staging ring the expert stream needs, which the
   caller sizes and passes in (`staging_slots`) - never a compiled constant"; `:96`: "slots [0, staging) are the
   staging ring (never given)"; and the engine's own comment `generate.cpp:18135-18137` (re-read): "The staging
   ring (MEM-8's floor, in place of the fixed give_floor) is the caller's to size: until p3-grow-path's Broker
   lands it is the routine floor, so the give's behaviour and its lines are exactly what they were." Deleting it
   now leaves the ring unsized.
4. **`slot_admit_fit`'s refusal strings (`generate.cpp:19403/:19405/:19407`, re-read verbatim this round) drive
   the admission classifiers** - `:22620`'s BRA rule (`why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`,
   re-read) and `:30197/:30202/:30211`'s `adm_ram`, `:30212-30213`'s `adm_solo` (`:30213` matches the budget
   literal "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room"), `:30217`'s message (all re-read this
   round), and their pins keep passing on their own literals: `serve/test_batch_admit_fallback.py:401`
   (`engine_lines.between`) with the fixture's `errs[]` its own literals at `:414-417`, `tools/release_gate.py:1097/:1116-1117`,
   `tools/test_release_gate.py:1306-1307/:1316-1317` - all re-read this round. Deleting the strings would silently
   disable a pinned classifier while its pins keep passing.
5. **`give_tail` (def `generate.cpp:19262`, `auto give_tail = [&]() -> std::string {`, re-read this round) is used
   only at `:19408`** - the `give_tail()` call inside the budget message of that same refusal - it cannot go while
   the refusal stands, and the refusal cannot go per point 4.
6. **The `ram`/`vram` finish words outside the deleted slice (`:19796` `slot_end(b, "vram", true)` YaRN move,
   `:20471` `slot_end(b, "vram", false)`, `:29474` `finish = vram ? "vram" : "ram"` - all re-read this round) are
   grow-path's carried M2**; the grow-path Broker is their replacement and is not an ancestor of base (point 1).
7. **Item 1's grep post-condition is unmet and is downstream of all of the above** - re-counted this round: 24
   hits in 4 files (generate.cpp 21 - the live paul-kv-180k rule comment `:8255`, the expert-cache stderr `:9693`,
   the admission refusal `:19403/:19405`, the BRA rule `:22620`, the solo/restore/parked ERR paths
   `:26145/:26498/:26500/:26504/:26524/:26592/:27149/:28013-28020/:29650`, the classifiers
   `:30197/:30202/:30211/:30212/:30217`; `verify.cpp:892`; `device_error.hpp:7`; `vram_park_pick.hpp:2`), every
   one in the report's disclosed set, every one on a path whose replacement is not in base; closure is tied to
   p3-delete-solo-session / p3-delete-qe-refusals landing. The allowlist is correctly untouched: no deleted-name
   env read was removed (the deleted stderr only NAMED the vars in message text).
8. **The tree is byte-identical to the state rounds 2-3 verified**: `git diff 77571511df..HEAD` over engines/,
   tools/, serve/, config/ is empty (re-run this round) - so every compile/test result of those rounds carries
   unchanged, and there is no code defect for a fix pass to repair. The range's `--name-status` (re-run):
   A FIX-REPORT.md, A PLAN-p3-delete-engine-refusals.md, A REPORT-p3-delete-engine-refusals.md, M
   REVIEW-RESULT.md, M engines/qfn/src/program/generate.cpp, A tools/test_delete_engine_refusals.py - the only M
   files are this review and generate.cpp; no test changed from "answered" to "refused/fails"; no assertion
   weakened. The engine diff is exactly one hunk (`@@ -19535,13 +19535,11 @@`, -7/+5, re-verified this round) and
   does not touch `generate.cpp:4337/4339`.

What the manager owes is the call round 3 framed, unchanged, with the coder's recommendation still option 1:

- **(1) accept the re-scope as the manager's own plan update** - recommended. The review's own words: "The
  technical content is NOT what blocks the merge", "the code is byte-identical to the state rounds 2-3 verified",
  the pin's teeth re-probed with the review's own mutation probe (I5), the plan's run list reproduces exactly
  (below), and "if the manager accepts option 1 the branch merges as it stands". The re-filed rows close when
  grow-path step 2 / p3-delete-solo-session / p3-delete-qe-refusals land.
- **(2) require the deletions here** - fails on the verified costs above: the staging ring unsized, the slot table
  sized by nothing, a pinned classifier silently disabled while its pins keep passing, and the plan's own "delete
  only what the P3 paths have replaced; nothing new" violated.
- **(3) re-sequence the job behind grow-path step 2** - outside this branch (the Broker is not an ancestor of base
  and the plan does not ask for that merge).

The coder cannot take the option-1 call itself: round 4's self-taken re-scope of the plan of record was reverted
in round 5 (`8470d670e5`) as not the decision of record, and this pass does not repeat it. The plan of record
remains the manager's original 16-line text (re-verified this round: `git status` clean, HEAD == worktree,
`wc -l` 16, no uncommitted plan diff).

## N4 (LOW nit) - `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`: NOT changed, declined an eighth time

Not this job's file, and not verifiable here, for the review's own verified reasons (all re-checked this round):
the flag is at `tools/engine_lines.py:59` (re-read); the harness is shared (`serve/test_batch_admit_fallback.py:401`
calls `engine_lines.between` - re-read); the issue is latent only (the extracted tail is C++17-clean today; the
pin re-ran green this round under the unchanged flag, both forms, below); the plan's run clause ("Run ONLY: that
test + check_env_ban + the stdout lint") and the brief's run-ONLY rule forbid running the other consumer here, so
a `-std=c++20` switch would be unverifiable in this job; C++20 is not a safe superset for arbitrary C++17 fixture
code; and changing a shared harness under a deletion job would be "new" against the plan's rule.
`tools/engine_lines.py` is not touched by this job (0-line diff in the range - re-run). The review's own words:
"correctly declined again for the verified reasons ... For the harness owner."

## Info I1-I9 - no action, per the review

I1 (the round-11 pass changed records, not code): noted, and still true - this pass changes no code either.
I2 (plan of record is the manager's original text, one committed state): re-verified this round (16 lines,
`git status` clean, HEAD == worktree). I3 (the engine diff is the one hunk `generate.cpp:19535-19545`, reachable
only on the table-exhausted shortfall path): re-verified this round via the range's single-hunk diff. I4
(generated-file rule trivially satisfied; no test changed answered->refused; no assertion weakened): honoured
again - this pass writes only this report and `scratch/fix12/`; the range's name-status re-verified (no M on any
test). I5 (the pin's teeth, re-probed by the review with its own mutation probe this round; baseline green): the
code is byte-identical, so those results carry; the pin re-ran green first-hand this round (below). I6 (the plan's
run list reproduces; stdout lint's 9 failures all pre-existing on base): reproduced again this round (below). I7
(every line-number and spec citation verified): every line number cited in this report was re-read this round. I8
(server-side memory-refusal vocabulary at `serve/qfn_engine.py:350-420` is p3-delete-qe-refusals' disclosed
scope, `ref/P3-BREAKDOWN.md:115`): noted. I9 (no out-of-tree paths, no secrets): honoured - relative paths only,
worktree-contained.

## Verification - the plan's run list, one at a time, CPU only (logs `scratch/fix12/`)

- `tools/test_delete_engine_refusals.py`: 12/12 OK, rc 0, BOTH forms (standalone `scratch/fix12/pin_standalone.log`
  and `-m unittest tools.test_delete_engine_refusals` `scratch/fix12/pin_unittest.log`), no skips in either form -
  the fixture compiled and ran under the host C++ compiler.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`scratch/fix12/check_env_ban.log`), identical to every prior round; the allowlist correctly untouched (no
  deleted-name env read was removed).
- `tools/lint/stdout_lint.py`: rc 1 with the same 9 failures (`scratch/fix12/stdout_lint.log`) - ALL pre-existing
  on base: the eight sibling test files (load_plan_test, memory_modes_test, conv_chunks_test,
  evict_conversations_test, evict_ple_cache_test, overrides_test, slot_binding_test, vlen_loan_test) show no diff
  in the range (name-status re-verified), and `generate.cpp:4337/4339` (the `--plan-json` fputs dump) is outside
  the job's single hunk. None from this job; no allowlist entry owed here.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU), no
  GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries. The house `-fsyntax-only` check is not re-run:
  the code is byte-identical to the state round 2 verified with zero diagnostics.
- `serve/test_batch_admit_fallback.py`, `tools/release_gate.py`, `tools/test_release_gate.py` NOT run (not
  plan-named); their refusal literals verified by read only (F1 point 4).

## GPU work owed (the manager's; nothing GPU was run this pass)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at the
  next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since) and
  the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs) lands
  it: rows 1-4/6 (the `SAGUARO_ELASTIC_SLOTS_MIB` reads, `give_floor` + uses, `give_tail`, `slot_admit_fit`'s
  refusal strings, the finish words), then row 7's grep post-condition together with p3-delete-solo-session /
  p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof,
  `pin_budget_test`) stands independent of this job.

## Process

Read-only on code: no code, plan, config, harness or test file edited this pass; FIX-REPORT.md the only file
written and committed (named-path add, never `git add -A`). No GPU, no engine build, no engine binary, no
nvidia-smi, no CUDA/HIP test binaries; the plan-named tests run one at a time, CPU only; relative paths only,
worktree-contained; `scratch/fix12/` for the logs; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no
sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines. Rounds 1-10 FIX-REPORTs
superseded, in history at `d4b4ad5107` / `f626a2d1f6` / `dd110a1030`+`aec0d46662` / `1f579c6f4e` / `17bf59688d` /
`1d8d167ffe` / `525016e9f` / `1a7a4d5b2`.