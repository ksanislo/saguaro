# REVIEW-RESULT.md - p3-delete-engine-refusals (round 6): review of the round-5 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (1f579c6f4e; 16 commits, 6
files, +721/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record -
the manager's original text), REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md (round 5, 1f579c6f4e).
This pass reviews the round-5 fixes (8470d670e5 + 1f579c6f4e) to my round-5 REVIEW-RESULT (a8d254b2d1).

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-5, now
with the records settled and the remaining gap purely the manager's call:

- Round 5's F1 record component and F2 are FIXED, verified first-hand: the plan of record is back to the
  manager's original text (`8470d670e5` reverts the coder's self-taken re-scope out of the plan - the RE-SCOPE
  paragraph and the re-filed annotations are out, +6/-42 over `0d54e4c7e2`); HEAD and the worktree carry the
  same plan (`diff <(git show HEAD:PLAN...) PLAN...` empty), `git status` is clean, and the plan exists in
  exactly one committed state. The FIX-REPORT records the scope call as owed to the manager with the review's
  three options and the coder's recommendation (option 1), and withdraws round 4's self-taken decision as not
  the decision of record.
- The plan's required deletions are still deferred by the coder (rows 1/2/3/4/6 of the table below) and item
  1's grep post-condition is unmet (row 7 - 24 hits re-counted in 4 files, every one in the report's
  disclosed set). The brief is explicit: "Any required item missing or 'deferred' by the coder is FIX-FIRST,
  never MERGE / MERGE-WITH-NITS, whatever the reason given."
- Every blocking reason is re-verified first-hand this round, not taken on trust (F1 below). The round-5 fix
  pass did what a coder round could do: it reconciled the records and did NOT re-take the manager's call.
  A sixth coder round cannot resolve this finding - the call is owed by the manager, as it has been since
  round 2.
- The technical content is NOT what blocks the merge. The code is byte-identical to the state rounds 2-3
  verified (`git diff 77571511df..HEAD` over engines/, tools/, serve/, config/ is empty), the pin's teeth are
  re-probed with my own mutations this round (I5), and the plan's run list reproduces exactly (below). If the
  manager accepts option 1 the branch merges as it stands.

## Findings

### F1 (the verdict's basis, to the manager - unchanged ground, records now settled): the required deletions are deferred, each on a replacement not in base

Missing on this branch (all re-verified in the current tree this round):

- `SAGUARO_ELASTIC_SLOTS_MIB`'s reads remain: `engines/qfn/src/program/generate.cpp:7847`, `:17983`
  (`std::min<uint64_t>(elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`).
- `give_floor` remains: def `generate.cpp:17856` (`const int64_t give_floor = 128;`), uses `:18015`,
  `:18081-18082`, `:18170`, `:18300`, `:18309`, `:18583-18584`, plus `:19047/:19050`, `:19205-19206`,
  `:19415` (the report's list omits these last four - FIX-REPORT round 1 records them; they strengthen the
  blocking case).
- `give_tail` remains: def `generate.cpp:19262`, used only at `:19408` inside `slot_admit_fit`'s refusal.
- `slot_admit_fit`'s refusal strings remain: `generate.cpp:19403/19405/19407` ("no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...").
- The `ram`/`vram` finish words outside the deleted slice remain: `generate.cpp:19796` (`slot_end(b, "vram",
  true)`, YaRN move), `:20471` (`slot_end(b, "vram", false)`, `end_slots_vram`), `:29474`
  (`finish = vram ? "vram" : "ram"`) - grow-path's carried M2.
- Item 1's grep post-condition unmet: 24 hits of "no RAM is left"/"no VRAM is left" remain in engines/qfn
  (re-counted this round over all file types: generate.cpp 21 - the history comment :8255, the expert-cache
  stderr :9693, the admission refusal :19403/:19405, the BRA rule :22620, the solo/restore ERR paths
  :26145-:29650, the classifiers :30197-:30217; verify.cpp:892; device_error.hpp:7; vram_park_pick.hpp:2 -
  every one in the report's disclosed set, every one on a path whose replacement is not in base).

The blocking reasons, verified not taken on trust (each re-checked this round):

- Ancestry: `e08d7e9453` and `0f8b6d75a0` (grow-path step 1 + its nit - the replacement for the ONE deleted
  slice) ARE ancestors of base; the Broker `4b736da5f0` and branch tip `f92329d0b3` (step 2's replacement)
  are NOT (`git merge-base --is-ancestor`).
- `give_floor` sizes the staging ring: `evict_experts.hpp:11-13` ("MEM-8 removes the fixed 128-slot floor and
  puts the expert VRAM floor at the staging ring ... which the caller sizes and passes in (`staging_slots`) -
  never a compiled constant"), `:96-97` ("slots [0, staging) are the staging ring (never given)"), `:138`;
  and the engine's own comment `generate.cpp:18136-18138` ("The staging ring (MEM-8's floor, in place of the
  fixed give_floor) is the caller's to size: until p3-grow-path's Broker lands it is the routine floor").
  Deleting it now leaves the ring unsized.
- No plan-supplied budget figure exists anywhere in the tree for the slot table's sizing (the name appears
  only at the reads 7847/17983, the refusal 19407, the classifier 30213, the comments 302, saguaro.py's
  card-side mirror `QFN_SLOT_BUDGET_MIB = 1024` :12249 and its reads :12119/:12278, the allowlist :908, the
  tests' literals and docs - no planner/plan source has landed).
- Deleting `slot_admit_fit`'s strings would silently disable the admission classifiers (`generate.cpp:22620`'s
  BRA rule, `:30197-30217`'s `adm_ram`/`adm_solo`) whose pins keep passing on their literals:
  `serve/test_batch_admit_fallback.py:401/:413-417`, `tools/release_gate.py:1097/:1116`,
  `tools/test_release_gate.py:1306-1307/:1316-1317` (all verified present this round).
- The re-file targets are real rows: `ref/P3-BREAKDOWN.md:108` (this job, deps p3-grow-path/p3-pause-engine/
  p3-vision-loan-engine/p3-foreign-pressure), `:109` (p3-delete-solo-session), `:115` (p3-delete-qe-refusals -
  its QE line numbers match the server-side vocabulary still present at `serve/qfn_engine.py:350-420`),
  `:129` (the chain p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals).

What the manager owes is the call round 3 framed, which round 5's FIX-REPORT records (option 1 recommended by
the coder): (1) accept the re-scope as the manager's own plan update - this review's round-5 words stand: the
code and the pin are sound, and if the manager accepts, the branch merges as it stands, the re-filed rows
closing when grow-path step 2 / p3-delete-solo-session / p3-delete-qe-refusals land; (2) require the deletions
here - which fails on the verified costs above (the staging ring unsized, the slot table sized by nothing, a
pinned classifier silently disabled while its pins keep passing, the plan's own "delete only what the P3 paths
have replaced; nothing new" violated); or (3) re-sequence the job behind grow-path step 2 - outside this
branch (the Broker is not an ancestor of base and the plan does not ask for that merge). Rounds 2-5 each
answered the finding with something; round 5's pass is the first that both fixed its records AND left the call
where it belongs. Nothing further is owed by the coder on this finding.

### N4 (carried, LOW, not this job's file): `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`

Latent only (the extracted tail is C++17-clean today; the pin re-runs green under the unchanged flag); the
harness is shared (`serve/test_batch_admit_fallback.py` uses it too); correctly declined a third time, and
round 5's added reason is verified sound: the plan's run clause and the brief's run-ONLY rule forbid running
the other consumer here, so a `-std=c++20` switch could not be verified against it, C++20 is not a safe
superset for arbitrary C++17 fixture code, and changing a shared harness under a deletion job would be "new".
For the harness owner.

### Info (no action)

- I1 The round-5 pass fixed records, not code: `git diff a8d254b2d1..HEAD` is the plan file (`8470d670e5`)
  plus FIX-REPORT.md (`1f579c6f4e`) only - 0 lines under engines/, tools/, serve/, config/. The engine code
  is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD` over those trees is empty).
- I2 F2 verified fixed: `git status` clean; HEAD's plan == the worktree's plan; one committed state, in the
  original direction (the review grades against it, and the coder's self-edit is no longer the plan of record).
- I3 The engine diff is exactly one hunk (`generate.cpp:19535-19545`, -7/+5). The deleted lines were reachable
  ONLY on the table-exhausted shortfall path - after the successful grow (`return 0`, :19509-19513), the
  busy-card `return 2` and the foreign-pressure wait `return 2` all precede it, unchanged - so every other
  path is byte-identical (the feature-OFF analogue for a deletion job). The deleted `qsa_host_pin_failed`/
  `qsa_dev_pin_failed` calls are pure atomic loads (`engines/qfn/src/core/layer.cpp:2501`, `:3031-3033` -
  `g_dev_failed.load()`, `g_host_failed.load()`; `layer.hpp:454/:507`), with live callers remaining
  (:8551, :19340, :19402-19404, :19492, :26499, :28012, :29471). No lock, thread, stdout or protocol change
  (one stderr fprintf for another; `protocol_printf` untouched; the server pumps the engine's stderr to the
  log without scanning it, `serve/qfn_engine.py:1177-1182`, and its refusal vocabulary keys off ERR/BRE text
  at `:371-373`, which the deleted stderr never fed).
- I4 Generated-file rule trivially satisfied: `serve/`, `config/`, `tools/saguaro/`, `tools/engine_lines.py`,
  `tools/check_env_ban.py`, `tools/lint/` and `tests/` all 0-line diffs. No existing test changed from
  "answered" to "refused/fails"; no assertion weakened - the only test change is the added pin, which
  strengthens CTX-1 on the replaced slice.
- I5 The pin's teeth re-probed with my OWN mutations this round (`scratch/rev6/mutation_probe.py`, mutated
  copies under scratch/, the tree never touched, GENERATE_CPP repointed in-process): baseline 12/12 PASS;
  A - the refusal string re-added to the tail: CAUGHT by the source absence pin AND at runtime by the compiled
  fixture (both refusal-absence checks fail); B - the tail's `return 2` deleted, hold line left: CAUGHT by the
  named return-2 check; C - the tail's BWAIT guard deleted: CAUGHT by the named tail-site assertion (and the
  fixture's backwards `rindex` falls back to the early guard, failing the fixture's build - round 3's I2
  mechanism); D - the BASE generate.cpp (`16db01c3af`) itself: BOTH classes error in setUpClass (the source
  pin's tag index; the fixture's explicit raise) - the base state is blocked in both forms. The pin really
  exercises the change.
- I6 The plan's run list reproduced one at a time, CPU only (logs `scratch/rev6/`): the pin 12/12 rc 0 in both
  forms; check_env_ban rc 0 ("3116 reads, all in the allowlist (2263 pairs)" - identical to every prior round;
  the allowlist correctly untouched, no env read of a deleted name was removed - the deleted stderr only NAMED
  the vars in message text); stdout lint rc 1 with 9 failures - ALL pre-existing on base (the eight sibling P3
  test files show no diff in the range; `generate.cpp:4337/4339` - the `--plan-json` fputs dump - is outside
  the job's single hunk and byte-identical to base). None from this job; no allowlist entry owed here.
- I7 Every line-number and spec citation verified (base 19538-19544 via `git show`; 7847/17983, 17856, 19262,
  19402-19408, 22620/30197-30217, 19796/20471/29474, 9693, 8255, 4337/4339; CTX-1 SPEC:35, MEM-8 :56, VER-3
  :290, ERR-8 :179, section 7 Removed :186-187, ARCH 5.4 ARCH:582, P3-BREAKDOWN :108/:109/:115/:129). All 16
  commits in the range carry no attribution trailers (Co-Authored-By / Claude-Session / Assisted-by).
- I8 The server-side memory-refusal vocabulary (EngineOutOfVram/EngineOutOfRam/engine_refusal/
  raise_bad_finish/GpuBusy) still exists in `serve/qfn_engine.py:350-420` - that is p3-delete-qe-refusals'
  disclosed scope (`ref/P3-BREAKDOWN.md:115`, whose QE line numbers match the current file exactly, deps this
  job), not a gap against this plan (item 1's post-condition covers engines/qfn only). The report's "Rules
  checked" note on it is consistent with that.
- I9 No paths outside the repo, no secrets (the diff's added lines scanned). The pin test is repo-relative
  (`Path(__file__)`); all probe artefacts are under scratch/.

## Verification (the plan's run list, one at a time, CPU only, logs under scratch/rev6/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone and `-m unittest`), matching
  the report and FIX-REPORT exactly.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  every prior round.
- `tools/lint/stdout_lint.py`: rc 1, 9 failures - ALL pre-existing on base (I6). None from this job.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU),
  no GPU, no engine binary, no nvidia-smi. The house `-fsyntax-only` check is not re-run here: the code is
  byte-identical to the state round 2 verified with zero diagnostics under the quoted macro (I1).

## Plan conformance

The plan of record is unambiguous this round: PLAN-p3-delete-engine-refusals.md is the manager's original
text in exactly one committed state, HEAD == worktree (I2); the coder's self-taken re-scope is out of the plan
of record and withdrawn. The table grades against the original plan's requirements.

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (G:~7259/~17208) | missing - reads remain generate.cpp:7847/:17983 |
| 2 | Delete `give_floor` and its uses (G:~17080 etc.) | missing - def remains generate.cpp:17856 |
| 3 | Delete `give_tail` (G:~18446) | missing - def remains generate.cpp:19262 |
| 4 | Delete `slot_admit_fit`'s refusal strings (G:~18536-18546) | missing - remain generate.cpp:19403-19407 |
| 5 | Delete `slot_grow_or_end`'s refusal strings (G:~18607-18624) | done - 1d7ea3545c (base :19538-19544), pinned |
| 6 | Delete the `ram`/`vram` finish words of a slot | missing outside the slice - remain generate.cpp:19796/:20471/:29474 |
| 7 | Item 1: grep post-condition (no "no RAM/VRAM is left" in engines/qfn; allowlist update) | missing - 24 hits in 4 files; allowlist unchanged (correctly: no deleted-name env read removed) |
| 8 | Item 2: a pin test, CTX-1 tagged | done - tools/test_delete_engine_refusals.py, 12 checks, both forms, teeth re-probed this round (I5) |
| 9 | Run ONLY: the pin + check_env_ban + the stdout lint | done - reproduced one at a time, figures exact (above) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - 64bc9c1e3d, complete and accurate |

Rows 1/2/3/4/6/7 missing (deferred by the coder, each blocked on a replacement not in base - all blocking
reasons re-verified above) -> FIX-FIRST per the brief's binding rule, to the manager (F1). Row 7's closure is
tied to p3-delete-solo-session / p3-delete-qe-refusals landing.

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
and committed (named-path add, never git add -A); the probe's mutated copies are under scratch/rev6/ and the
repo tree was never touched by them. No GPU, no engine build, no engine binary, no nvidia-smi; the plan-named
tests run one at a time, CPU only; relative paths only, worktree-contained; no cd, no cd .., no git stash, no
pkill -f/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.