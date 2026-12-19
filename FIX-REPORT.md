# FIX-REPORT.md - p3-delete-engine-refusals round 7: REVIEW-RESULT.md's (fcbb5ea786) findings answered finding by finding

No code, plan or config change this pass - and per the review itself, none is owed: the verdict is FIX-FIRST
on F1, and the review's own words on F1 are "nothing further is owed by the coder on this finding" and "this
review endorses that and adds nothing to the coder's plate on F1". The single coder-side action available -
landing the deferred deletions - fails on blocking reasons the review re-verified first-hand this round and
which this pass re-spot-checked first-hand below. The technical content is not what blocks: the code is
byte-identical to the state rounds 2-3 verified, the pin is green in both forms, and the plan's run list
reproduces exactly (below). The scope call is the manager's; this report records the ask and the coder's
recommendation (option 1) without taking the call - round 4's self-taken re-scope was reverted in round 5
(8470d670e5) as "not the decision of record", and this pass does not repeat it.

## F1 (the verdict's basis): the required deletions are deferred, each on a replacement not in base

NOT changed - why not: the review states the coder owes nothing further on F1 and the finding stands only
because the plan of record still requires deletions this branch has not made; resolving it is the manager's
call among the three options round 3 framed. Both coder-side routes fail, and this pass re-verified the
load-bearing blocking reasons first-hand this round (not taken on trust - every line re-read in the current
tree):

- `SAGUARO_ELASTIC_SLOTS_MIB`'s reads remain at `engines/qfn/src/program/generate.cpp:7847` and `:17983`
  (`std::min<uint64_t>(elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`) - verified at
  both lines this round. They size the slot table, and no plan-supplied budget figure exists anywhere in the
  tree (the review's tree-wide re-scan, round 7): deleting them sizes the table by nothing - "new" against
  the plan's own "delete only what the P3 paths have replaced; nothing new".
- `give_floor` def remains at `generate.cpp:17856` (`const int64_t give_floor = 128;`) - verified this round.
  It sizes the staging ring: `evict_experts.hpp:12-13` ("the expert VRAM floor at the staging ring ... which
  the caller sizes and passes in (`staging_slots`) - never a compiled constant", re-read this round) and the
  engine's own comment `generate.cpp:18136-18138` (re-read this round: "until p3-grow-path's Broker lands it
  is the routine floor"). The Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) are not ancestors of base -
  the review re-ran `git merge-base --is-ancestor` this round. Deleting it now leaves the ring unsized.
- `give_tail` def remains at `generate.cpp:19262` - verified this round - used only inside `slot_admit_fit`'s
  refusal at `:19408`, whose strings (`:19403/:19405/:19407`, re-read this round) drive the admission
  classifiers at `:22620` and `:30197-30217` whose pins pass on their literals
  (`serve/test_batch_admit_fallback.py:401/:413-417`, `tools/release_gate.py:1097/:1116`,
  `tools/test_release_gate.py:1306-1307/:1316-1317` - all verified present by the review this round).
  Deleting the strings silently disables a pinned classifier while its pins keep passing.
- The `ram`/`vram` finish words outside the deleted slice (`:19796`, `:20471`, `:29474`) are grow-path's
  carried M2; item 1's grep post-condition (24 hits in 4 files, the review's re-count) is every hit in the
  disclosed set owned by p3-delete-solo-session / p3-delete-qe-refusals (real `ref/P3-BREAKDOWN.md` rows
  `:108/:109/:115/:129`), so it cannot close early here.

What the manager owes is the call, with the coder's recommendation unchanged (option 1, rounds 5-7):
(1) accept the re-scope as the manager's own plan update - the review's round-5 words stand: the code and
the pin are sound, and if the manager accepts, the branch merges as it stands, the re-filed rows closing when
grow-path step 2 / p3-delete-solo-session / p3-delete-qe-refusals land; (2) require the deletions here -
which fails on the verified costs above (unsized staging ring, slot table sized by nothing, a pinned
classifier silently disabled, the plan's own "nothing new" violated); or (3) re-sequence the job behind
grow-path step 2 - outside this branch (the Broker is not an ancestor of base and the plan does not ask for
that merge). The plan of record stays the manager's original 16-line text (re-verified: `git status` clean,
HEAD == worktree, one committed plan state).

## N4 (carried, LOW, not this job's file): `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`

NOT changed - declined a fifth time, for the same verified reasons the review records and endorses ("correctly
declined a fourth time"): `tools/engine_lines.py:59` is the shared harness (`serve/test_batch_admit_fallback.py`
uses its `engine_lines.between` too), it is latent only (the extracted tail is C++17-clean today and the pin
re-runs green under the unchanged flag - re-confirmed this round), the plan's run clause and the brief's
run-ONLY rule forbid running the other consumer here so a `-std=c++20` switch is unverifiable against it
(C++20 is not a safe superset for arbitrary C++17 fixture code), and changing a shared harness under a
deletion job would be "new" - not cheap. For the harness owner, carried as the review marks it.

## Info I1-I9: no action, per the review

- I1 (the round-6 pass changed records, not code) and I2 (the plan of record is the manager's original
  text, one committed state) - re-verified this pass: `git status` clean, HEAD == worktree, the engine diff
  remains the single hunk `generate.cpp:19535-19545` (-7/+5, re-read via `git diff`).
- I3 (the deleted `qsa_*_pin_failed` calls are pure atomic loads with live callers remaining; no
  lock/thread/stdout/protocol change) - recorded; the review re-read the sites this round; no fresh probe
  run (the code is byte-identical to the state rounds 2-6 probed, and the review carried those results).
- I4 (generated-file rule satisfied; no test changed answered->refused; no assertion weakened) - honoured
  again: this pass changed no file under `serve/`, `config/`, `tools/saguaro/`, `tools/`, `engines/`; the
  only file written is this report (plus `scratch/fix7/` logs).
- I5 (the pin's teeth: baseline 12/12 in both forms, base blocked, mutation results carry) - the baseline
  was re-run first-hand this pass, both forms (below); no fresh mutation probe (the review ran none and
  carried rounds 2-6's; the code is unchanged).
- I6 (the run list, 9 stdout-lint failures all pre-existing) - reproduced this pass; the
  `generate.cpp:4337/4339` `--plan-json` fputs dump re-verified byte-identical to base via `git show` and
  outside the job's single hunk; the eight sibling P3 test files show no diff in the range (the review's
  re-verification stands; this pass touched no file under engines/).
- I7 (every line-number and spec citation verified by the review) - the load-bearing ones re-read first-hand
  this pass (F1's list above); the rest recorded as the review's.
- I8 (the server-side refusal vocabulary at `serve/qfn_engine.py:350-420` is p3-delete-qe-refusals' scope,
  not a gap against this plan) - recorded; no action (and `serve/qfn_engine.py` is never hand-edited in any
  case: `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` are the only edit path).
- I9 (no out-of-tree paths, no secrets) - honoured: this pass wrote only `FIX-REPORT.md` and
  `scratch/fix7/`; relative paths only; the pin test is repo-relative.

## Verification (the plan's run list, one at a time, CPU only, logs under scratch/fix7/)

No code changed this pass, so these confirm the tree; they match the review's round-7 figures exactly:

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone `scratch/fix7/pin_standalone.txt`,
  `-m unittest` `scratch/fix7/pin_module.txt`), no skips.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`scratch/fix7/env_ban.txt`), identical to every prior round; the allowlist correctly untouched (no env
  read of a deleted name was removed - the deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: rc 1 with the same 9 failures, ALL pre-existing on base (`scratch/fix7/stdout_lint.txt`):
  the eight sibling P3 test files (no diff in the range) plus `generate.cpp:4337/4339` (byte-identical to
  base, outside the job's single hunk - re-verified via `git show` this pass). None from this job; no
  allowlist entry owed here.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU),
  no GPU, no engine binary, no nvidia-smi. The house `-fsyntax-only` check is not re-run: the code is
  byte-identical to the state round 2 verified with zero diagnostics under the quoted macro (the review's I1).

## GPU work owed (the manager's; nothing GPU was run in this fix pass)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since)
  and the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs)
  lands it: rows 1-4/6 of the review's conformance table, then row 7's grep post-condition together with
  p3-delete-solo-session / p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the
  budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13
  proof, `pin_budget_test`) stands independent of this job.

## Rules checked

CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (ref/SPEC-saguaro.md:179/:186-187),
ARCH 5.4 (ref/ARCH-saguaro.md:582).

Rounds 1-6 FIX-REPORTs superseded, in history at d4b4ad5107/f626a2d1f6/dd110a1030+aec0d46662/1f579c6f4e/
17bf59688d. No engine code edited; `serve/qfn_engine.py` untouched (hand-edit rule honoured); relative paths
only; worktree-contained; `scratch/fix7/` for the logs; no cd, no cd .., no git stash, no pkill -f/pgrep -f;
no sub-agents; no questions asked; named-path add, never git add -A; no Co-Authored-By / Claude-Session /
Assisted-by lines.