# REVIEW-RESULT.md - p3-delete-engine-refusals (round 7): review of the round-6 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (17bf59688d; 18 commits, 6
files, +746/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record -
the manager's original text), REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md (round 6, 17bf59688d).
This pass reviews the round-6 fix pass to my round-6 REVIEW-RESULT (d55f6ca59e).

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-6, and
the same answer the round-6 review and the round-6 fix pass both converge on: the call is the manager's.

- The plan's required deletions are still deferred by the coder (rows 1/2/3/4/6 of the table below) and item
  1's grep post-condition is unmet (row 7 - 24 hits re-counted this round in 4 files, every one in the
  report's disclosed set). The brief is explicit: "Any required item missing or 'deferred' by the coder is
  FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given."
- The round-6 fix pass (17bf59688d) landed NO code, plan or config change - `git diff d55f6ca59e..HEAD` is
  FIX-REPORT.md only (+132/-135) - and answered F1 by re-verifying every blocking reason first-hand and
  leaving the scope call with the manager. That is consistent with round 6's own words ("a sixth coder round
  cannot resolve this finding"; "Nothing further is owed by the coder on this finding"). This review agrees:
  nothing further is owed by the coder on F1. The finding stands because the plan of record - restored to the
  manager's original text by 8470d670e5 and re-verified this round (16 lines, one committed state, HEAD ==
  worktree, git status clean) - still requires the deletions this branch has not made.
- The technical content is NOT what blocks the merge. The code is byte-identical to the state rounds 2-3
  verified (`git diff 77571511df..HEAD` over engines/, tools/, serve/, config/ is empty - re-verified this
  round), the pin's baseline is green first-hand in both forms with no skips, and the plan's run list
  reproduces exactly (below). If the manager accepts option 1 the branch merges as it stands.

## Findings

### F1 (the verdict's basis, to the manager - unchanged ground): the required deletions are deferred, each on a replacement not in base

Missing on this branch (all re-verified in the current tree this round, first-hand):

- `SAGUARO_ELASTIC_SLOTS_MIB`'s reads remain: `engines/qfn/src/program/generate.cpp:7847`, `:17983`
  (`std::min<uint64_t>(elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`).
- `give_floor` remains: def `generate.cpp:17856` (`const int64_t give_floor = 128;`), uses `:18015`,
  `:18081-18082`, `:18170`, `:18300`, `:18309`, `:18583-18584`, plus `:19047/:19050`, `:19205-19206`,
  `:19415` (the report's list omits these last four - recorded since round 1; they strengthen the blocking
  case).
- `give_tail` remains: def `generate.cpp:19262`, used only at `:19408` inside `slot_admit_fit`'s refusal.
- `slot_admit_fit`'s refusal strings remain: `generate.cpp:19403/19405/19407` ("no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...").
- The `ram`/`vram` finish words outside the deleted slice remain: `generate.cpp:19796` (`slot_end(b, "vram",
  true)`, YaRN move), `:20471` (`slot_end(b, "vram", false)`, `end_slots_vram`), `:29474`
  (`finish = vram ? "vram" : "ram"`) - grow-path's carried M2.
- Item 1's grep post-condition unmet: 24 hits of "no RAM is left"/"no VRAM is left" remain in engines/qfn
  (re-counted this round over all file types: generate.cpp 21 - the live paul-kv-180k rule comment :8255, the
  expert-cache stderr :9693, the admission refusal :19403/:19405, the BRA rule :22620, the solo/restore ERR
  paths :26145-:29650, the classifiers :30197-:30217; verify.cpp:892; device_error.hpp:7;
  vram_park_pick.hpp:2 - every one in the report's disclosed set, every one on a path whose replacement is
  not in base).

The blocking reasons, verified not taken on trust (each re-checked this round):

- Ancestry: `e08d7e9453` and `0f8b6d75a0` (grow-path step 1 + its nit - the replacement for the ONE deleted
  slice) ARE ancestors of base; the Broker `4b736da5f0` and branch tip `f92329d0b3` (step 2's replacement)
  are NOT (`git merge-base --is-ancestor`, re-run this round).
- `give_floor` sizes the staging ring: `evict_experts.hpp:12-13` ("the expert VRAM floor at the staging ring
  ... which the caller sizes and passes in (`staging_slots`) - never a compiled constant"), `:96` ("slots [0,
  staging) are the staging ring (never given)"), `:138`; and the engine's own comment
  `generate.cpp:18136-18138` ("until p3-grow-path's Broker lands it is the routine floor"). Deleting it now
  leaves the ring unsized.
- No plan-supplied budget figure exists anywhere in the tree for the slot table's sizing: the name appears
  only at the reads 7847/17983, the refusal 19407, the classifier 30213, the comments 302, saguaro.py's
  card-side mirror `QFN_SLOT_BUDGET_MIB = 1024` :12249 with its reads :12119/:12278, the allowlist :908, the
  tests' literals and docs (tree-wide re-scan this round) - no planner/plan source has landed.
- Deleting `slot_admit_fit`'s strings would silently disable the admission classifiers (`generate.cpp:22620`'s
  BRA rule, `:30197-30217`'s `adm_ram`/`adm_solo`) whose pins keep passing on their literals:
  `serve/test_batch_admit_fallback.py:401/:413-417`, `tools/release_gate.py:1097/:1116`,
  `tools/test_release_gate.py:1306-1307/:1316-1317` (all verified present this round).
- The re-file targets are real rows: `ref/P3-BREAKDOWN.md:108` (this job, deps p3-grow-path/p3-pause-engine/
  p3-vision-loan-engine/p3-foreign-pressure), `:109` (p3-delete-solo-session), `:115` (p3-delete-qe-refusals
  - its QE line numbers match the server-side vocabulary still present at `serve/qfn_engine.py:350-420`),
  `:129` (the chain p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals).

What the manager owes is the call round 3 framed, which rounds 5-6 record (option 1 recommended by the
coder): (1) accept the re-scope as the manager's own plan update - this review's round-5 words stand: the
code and the pin are sound, and if the manager accepts, the branch merges as it stands, the re-filed rows
closing when grow-path step 2 / p3-delete-solo-session / p3-delete-qe-refusals land; (2) require the
deletions here - which fails on the verified costs above (the staging ring unsized, the slot table sized by
nothing, a pinned classifier silently disabled while its pins keep passing, the plan's own "delete only what
the P3 paths have replaced; nothing new" violated); or (3) re-sequence the job behind grow-path step 2 -
outside this branch (the Broker is not an ancestor of base and the plan does not ask for that merge). Round
6's pass did what a coder round could do and stopped; this review endorses that and adds nothing to the
coder's plate on F1.

### N4 (carried, LOW, not this job's file): `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`

Latent only (the extracted tail is C++17-clean today; the pin re-runs green under the unchanged flag); the
harness is shared (`serve/test_batch_admit_fallback.py` uses it too - its :401 `engine_lines.between` call
verified this round); correctly declined a fourth time, for the verified reasons (the plan's run clause and
the brief's run-ONLY rule forbid running the other consumer here, C++20 is not a safe superset for arbitrary
C++17 fixture code, and changing a shared harness under a deletion job would be "new"). For the harness
owner.

### Info (no action)

- I1 The round-6 pass changed records, not code: `git diff d55f6ca59e..HEAD` is FIX-REPORT.md only. The
  engine code is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD` over
  engines/, tools/, serve/, config/ is empty - re-verified this round).
- I2 The plan of record is unambiguous: the manager's original 16-line text, one committed state (8470d670e5),
  HEAD == worktree, `git status` clean - re-verified this round. The coder's self-taken re-scope of round 4
  stays out of the plan of record and withdrawn; the conformance table grades against the original plan.
- I3 The engine diff is exactly one hunk (`generate.cpp:19535-19545`, -7/+5 - re-read this round). The
  deleted lines were reachable ONLY on the table-exhausted shortfall path - after the successful grow, the
  busy-card `return 2` and the foreign-pressure wait all precede it, unchanged - so every other path is
  byte-identical (the feature-OFF analogue for a deletion job). The deleted `qsa_host_pin_failed`/
  `qsa_dev_pin_failed` calls are pure atomic loads (`engines/qfn/src/core/layer.cpp:2501`,
  `:3031-3033` - `g_dev_failed.load()`, `g_host_failed.load()`; `layer.hpp:454/:507` - re-read this round),
  with live callers remaining (`:8551`, `:19340`, `:19402-19404`, `:19492`, `:26499`, `:28012`, `:29471` -
  re-counted this round). No lock, thread, stdout or protocol change (one stderr fprintf for another;
  `protocol_printf` untouched; the server pumps the engine's stderr to the log without scanning it,
  `serve/qfn_engine.py:1177-1182`, and its refusal vocabulary keys off ERR/RAM/VRAM message text at
  `:371-373`, which the deleted stderr never fed - re-read this round).
- I4 Generated-file rule trivially satisfied: `serve/`, `config/`, `tools/saguaro/` all 0-line diffs (the
  diff touches 6 files: the plan, the two reports, this review, the one engine hunk, and the added pin). No
  existing test changed from "answered" to "refused/fails"; no assertion weakened - the only test change is
  the added pin, which strengthens CTX-1 on the replaced slice. The brief's escalated clause (a test changed
  answered->refused, or a weakened assertion, goes to the manager) is therefore not engaged.
- I5 The pin's teeth: baseline re-run first-hand this round - 12/12 OK rc 0 in BOTH forms (standalone and
  `-m unittest`), no skips (the host fixture compiled and ran; the logs `scratch/rev7/` show no
  "skipped"). The base state is blocked in both forms: `git show 16db01c3af:...generate.cpp` carries 0
  CTX-1 tags, so both classes error in setUpClass (the source pin's tag index; the fixture's explicit
  raise). The code and the pin are byte-identical to the state rounds 2-6 probed with reviewer-run mutation
  probes (refusal re-add, tail return-2 deleted, tail/early BWAIT guard deleted, tag removed - all caught;
  rounds 3/5/6 probes, `scratch/rev3`/`rev5`/`rev6`), so those results carry to this tree unchanged; no
  fresh mutation probe was run here.
- I6 The plan's run list reproduced one at a time, CPU only (logs `scratch/rev7/`): the pin 12/12 rc 0 in
  both forms; check_env_ban rc 0 ("3116 reads, all in the allowlist (2263 pairs)" - identical to every prior
  round; the allowlist correctly untouched, no env read of a deleted name was removed - the deleted stderr
  only NAMED the vars in message text); stdout lint rc 1 with 9 failures - ALL pre-existing on base (the
  eight sibling P3 test files show no diff in the range - re-verified; `generate.cpp:4337/4339` - the
  `--plan-json` fputs dump - is outside the job's single hunk and byte-identical to base - re-verified via
  `git show`). None from this job; no allowlist entry owed here.
- I7 Every line-number and spec citation verified this round (base 19538-19544 via `git show`; 7847/17983,
  17856, 18136-18138, 19262, 19402-19408, 22620/30197-30217, 19796/20471/29474, 9693, 8255, 4337/4339;
  CTX-1 SPEC:35, MEM-8 :56, VER-3 :290, ERR-8 :179, section 7 Removed :186-187, ARCH 5.4 ARCH:582,
  P3-BREAKDOWN :108/:109/:115/:129; the classifier pins' three files; the allowlist :908; saguaro.py's
  mirror :12249). All 18 commits in the range carry no attribution trailers (Co-Authored-By / Claude-Session
  / Assisted-by - re-scanned this round, 0 matches).
- I8 The server-side memory-refusal vocabulary (EngineOutOfVram/EngineOutOfRam/engine_refusal/
  raise_bad_finish/GpuBusy) still exists in `serve/qfn_engine.py:350-420` - that is p3-delete-qe-refusals'
  disclosed scope (`ref/P3-BREAKDOWN.md:115`, whose QE line numbers match the current file), not a gap
  against this plan (item 1's post-condition covers engines/qfn only).
- I9 No paths outside the repo, no secrets (the diff's added lines scanned this round: the only matches are
  the word "secrets" in the reports' own process text). The pin test is repo-relative (`Path(__file__)`);
  all this review's artefacts are under scratch/rev7/.

## Verification (the plan's run list, one at a time, CPU only, logs under scratch/rev7/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone and `-m unittest`), no
  skips - matching the report and FIX-REPORT exactly.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  every prior round.
- `tools/lint/stdout_lint.py`: rc 1, 9 failures - ALL pre-existing on base (I6). None from this job.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU),
  no GPU, no engine binary, no nvidia-smi. The house `-fsyntax-only` check is not re-run here: the code is
  byte-identical to the state round 2 verified with zero diagnostics under the quoted macro (I1).

## Plan conformance

The plan of record is the manager's original text, in exactly one committed state, HEAD == worktree (I2).
The table grades against the original plan's requirements.

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (G:~7259/~17208) | missing - reads remain generate.cpp:7847/:17983 |
| 2 | Delete `give_floor` and its uses (G:~17080 etc.) | missing - def remains generate.cpp:17856 |
| 3 | Delete `give_tail` (G:~18446) | missing - def remains generate.cpp:19262 |
| 4 | Delete `slot_admit_fit`'s refusal strings (G:~18536-18546) | missing - remain generate.cpp:19403-19407 |
| 5 | Delete `slot_grow_or_end`'s refusal strings (G:~18607-18624) | done - 1d7ea3545c (base :19538-19544), pinned |
| 6 | Delete the `ram`/`vram` finish words of a slot | missing outside the slice - remain generate.cpp:19796/:20471/:29474 |
| 7 | Item 1: grep post-condition (no "no RAM/VRAM is left" in engines/qfn; allowlist update) | missing - 24 hits in 4 files; allowlist unchanged (correctly: no deleted-name env read removed) |
| 8 | Item 2: a pin test, CTX-1 tagged | done - tools/test_delete_engine_refusals.py, 12 checks, both forms green, base blocked (I5) |
| 9 | Run ONLY: the pin + check_env_ban + the stdout lint | done - reproduced one at a time, figures exact (above) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - 64bc9c1e3d, complete and accurate |

Rows 1/2/3/4/6/7 missing (deferred by the coder, each blocked on a replacement not in base - all blocking
reasons re-verified above) -> FIX-FIRST per the brief's binding rule, to the manager (F1). Row 7's closure
is tied to p3-delete-solo-session / p3-delete-qe-refusals landing.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed
(ref/SPEC-saguaro.md:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582).

## GPU work owed (the manager's; nothing GPU was run in this review)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since)
  and the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs) lands
  it: rows 1-4/6 above, then row 7's grep post-condition together with p3-delete-solo-session /
  p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13
  proof, `pin_budget_test`) stands independent of this job.

## Process

Read-only review: no code, test, harness, plan or config file edited; REVIEW-RESULT.md the only file written
and committed (named-path add, never git add -A). No GPU, no engine build, no engine binary, no nvidia-smi;
the plan-named tests run one at a time, CPU only; relative paths only, worktree-contained; scratch/rev7/ for
the logs; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines.