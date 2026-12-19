# FIX-REPORT.md - p3-delete-engine-refusals, round 9: REVIEW-RESULT.md (66a718df5, round 8) answered finding by finding

No code, plan, config or test change this pass. The round-8 verdict is FIX-FIRST on a single finding, F1, and the
review's own words on F1 are: "nothing further is owed by the coder on this finding" and "An eighth coder round
cannot resolve this finding - it is a scope decision, not a code decision." This round re-verified every blocking
reason first-hand (below, not taken on trust) and changed nothing; the scope call stays the manager's. The one
nit, N4, is declined again for the review's own verified reasons - it is not cheap, it is not this job's file,
and changing it is unverifiable under the plan's run clause.

## F1 (FIX-FIRST) - the required deletions are deferred; not changed, and here is why nothing further is owed

The review re-verified all blocking reasons this round; this pass re-verified them again first-hand, one by one:

1. **Ancestry (re-run this round, `git merge-base --is-ancestor`)**: grow-path step 1 (`e08d7e9453`) and its nit
   (`0f8b6d75a0`) - the replacement for the ONE deleted slice - ARE ancestors of base `16db01c3af`; the Broker
   (`4b736da5f0`) and branch tip (`f92329d0b3`), the replacement for the deferred remainder, are NOT. The
   replacements the plan's own rule ("delete only what the P3 paths have replaced; nothing new") requires are
   not in base, so the deferred deletions cannot be landed here without being "new".
2. **`give_floor` (def `engines/qfn/src/program/generate.cpp:17856`, `const int64_t give_floor = 128;`) sizes the
   staging ring** - re-read this round: `engines/qfn/src/program/evict_experts.hpp:12-13` ("the expert VRAM floor
   at the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled constant"),
   `:96` ("slots [0, staging) are the staging ring (never given)"), and the engine's own comment at
   `generate.cpp:18136-18138` ("until p3-grow-path's Broker lands it is the routine floor"). Deleting it now
   leaves the ring unsized.
3. **No plan-supplied budget figure exists in the tree**: `engines/qfn/src/plan/plan_main.cpp` carries ZERO
   references to `SAGUARO_ELASTIC_SLOTS_MIB` (re-counted this round); the name lives only at the reads
   `generate.cpp:7847/:17983` (which size the slot table), the refusal `:19407`, the classifier `:30213`, the
   comment `:302`, saguaro.py's card-side mirror, the allowlist, test literals and docs. Deleting the reads now
   sizes the slot table by nothing - "new" against the plan's rule.
4. **`slot_admit_fit`'s refusal strings (`generate.cpp:19403-19407`, re-read this round) drive the admission
   classifiers** (`:22620`'s BRA rule, `:30197-30217`'s `adm_ram`/`adm_solo`; `:30213` matches the budget
   literal), and their pins keep passing on their literals - re-verified present this round:
   `serve/test_batch_admit_fallback.py:401/:415-416`, `tools/release_gate.py:1097/:1116`,
   `tools/test_release_gate.py:1306-1307/:1316`. Deleting the strings would silently disable a pinned
   classifier while its pins keep passing.
5. **`give_tail` (def `generate.cpp:19262`) is used only at `:19408` inside that same refusal** (the `give_tail()`
   call inside the budget message, re-read this round) - it cannot go while the refusal stands, and the refusal
   cannot go per point 4.
6. **The `ram`/`vram` finish words outside the deleted slice (`:19796` YaRN move, `:20471` `end_slots_vram`,
   `:29474`)** are grow-path's carried M2 - the grow-path Broker (not an ancestor of base, point 1) is their
   replacement.
7. **Item 1's grep post-condition** is downstream of all of the above plus p3-delete-solo-session /
   p3-delete-qe-refusals (whose server-side vocabulary still lives at `serve/qfn_engine.py:350-420` - that is
   the disclosed scope of `ref/P3-BREAKDOWN.md:115`, not a gap against this plan; the plan's post-condition
   covers engines/qfn only).

What the manager owes is the call round 3 framed, unchanged, with the coder's recommendation still option 1:

- **(1) accept the re-scope as the manager's own plan update** - recommended. The review's own words: "the code
  is byte-identical to the state rounds 2-3 verified", the pin's teeth were re-probed by the review with its own
  mutation probe (I5), the plan's run list reproduces exactly (below), and "if the manager accepts option 1 the
  branch merges as it stands". The re-filed rows close when grow-path step 2 / p3-delete-solo-session /
  p3-delete-qe-refusals land.
- **(2) require the deletions here** - fails on the verified costs above: the staging ring unsized, the slot
  table sized by nothing, a pinned classifier silently disabled while its pins keep passing, and the plan's own
  "delete only what the P3 paths have replaced; nothing new" violated.
- **(3) re-sequence the job behind grow-path step 2** - outside this branch (the Broker is not an ancestor of
  base and the plan does not ask for that merge).

The coder cannot take the option-1 call itself: round 4's self-taken re-scope of the plan of record was reverted
in round 5 (`8470d670e5`) as not the decision of record, and this pass does not repeat it. The plan of record
remains the manager's original 16-line text (re-verified this round: `git status` clean, HEAD == worktree, the
plan in one committed state).

## N4 (LOW nit) - `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`: NOT changed, declined a sixth time

Not cheap, and not this job's file, for the review's own verified reasons: the harness is shared
(`serve/test_batch_admit_fallback.py` uses it - its `:401` `engine_lines.between` call re-verified present this
round), the issue is latent only (the extracted tail is C++17-clean today; the pin re-runs green under the
unchanged flag), the plan's run clause and the brief's run-ONLY rule forbid running the other consumer here so a
`-std=c++20` switch would be unverifiable, C++20 is not a safe superset for arbitrary C++17 fixture code, and
changing a shared harness under a deletion job would be "new" against the plan's rule. For the harness owner.

## Info I1-I9 - no action, per the review

I1 (round-7 pass was records-only; code byte-identical to rounds 2-3's verified state): noted, and still true -
this pass changes no code either. I2 (plan of record is the manager's original text, one committed state):
re-verified this round. I3 (the engine diff is the one hunk `generate.cpp:19535-19545`, -7/+5, reachable only on
the table-exhausted shortfall path; deleted `qsa_*_pin_failed` calls are pure atomic loads with 8 live references
remaining; no lock/thread/stdout/protocol change): noted. I4 (generated-file rule trivially satisfied; no test
changed answered->refused; no assertion weakened): honoured again - this pass writes only this report and
`scratch/fix8/`. I5 (the pin's teeth re-probed by the review with its own mutation probe; baseline 12/12, all
four mutations caught, base blocked): the code is byte-identical, so those results carry. I6 (the plan's run list
reproduces; stdout lint's 9 failures all pre-existing on base): reproduced again this round (below). I7 (every
line-number and spec citation verified; no attribution trailers on any commit): noted. I8 (server-side
memory-refusal vocabulary is p3-delete-qe-refusals' disclosed scope): noted. I9 (no out-of-tree paths, no
secrets): honoured - relative paths only, worktree-contained.

## Verification - the plan's run list, one at a time, CPU only (logs `scratch/fix8/`)

- `tools/test_delete_engine_refusals.py`: 12/12 OK, rc 0, BOTH forms (standalone `scratch/fix8/pin_standalone.log`
  and `-m unittest tools.test_delete_engine_refusals` `scratch/fix8/pin_module.log`), no skips.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`scratch/fix8/env_ban.log`), identical to every prior round; the allowlist correctly untouched (no deleted-name
  env read was removed - the deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: rc 1 with the same 9 failures
  (`scratch/fix8/stdout_lint.log`) - ALL pre-existing on base (I6; the eight sibling files show no diff in the
  range, and `generate.cpp:4337/4339` is outside the job's single hunk). None from this job; no allowlist entry
  owed here.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU), no
  GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries. The house `-fsyntax-only` check is not re-run:
  the code is byte-identical to the state round 2 verified with zero diagnostics.
- `serve/test_batch_admit_fallback.py`, `tools/release_gate.py`, `tools/test_release_gate.py` NOT run (not
  plan-named); their refusal literals verified by read only (F1 point 4).

## GPU work owed (the manager's; nothing GPU was run this pass)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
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
worktree-contained; `scratch/fix8/` for the logs; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no
sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines. Rounds 1-7 FIX-REPORTs
superseded, in history at `d4b4ad5107` / `f626a2d1f6` / `dd110a1030`+`aec0d46662` / `1f579c6f4e` / `17bf59688d`
/ `1d8d167ffe`.