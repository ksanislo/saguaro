# REVIEW-RESULT.md - p3-delete-engine-refusals (round 11): review of the round-10 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (1a7a4d5b2; 24 commits, 6 files,
+759/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record - the
manager's original 16-line text), REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md (round 10, 1a7a4d5b2 -
the coder's answer to my round-9 REVIEW-RESULT, 65cf11937). Every finding and every blocking reason below was
re-verified first-hand this round, not carried on trust.

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-10 and the
same convergence: the plan's required deletions are deferred by the coder, the deferral's blocking reasons are
real (all re-verified first-hand this round), and the scope call is the manager's.

- The plan's required deletions are still deferred (rows 1/2/3/4/6 of the table below) and item 1's grep
  post-condition is unmet (row 7 - 24 hits re-counted this round in 4 files, every one in the report's disclosed
  set). The brief is explicit: "Any required item missing or 'deferred' by the coder is FIX-FIRST, never
  MERGE / MERGE-WITH-NITS, whatever the reason given."
- The round-10 fix pass (1a7a4d5b2) landed NO code, plan, config or test change - `git diff 65cf11937..HEAD` is
  FIX-REPORT.md only - and answered F1 by re-verifying every blocking reason first-hand and leaving the scope
  call with the manager, consistent with rounds 6-9's own words ("nothing further is owed by the coder on F1").
  This review agrees: nothing further is owed by the coder on F1, and a tenth coder round cannot resolve a scope
  decision. The finding stands because the plan of record - re-verified this round (16 lines, `git status` clean,
  HEAD == worktree, one committed plan state) - still requires the deletions this branch has not made, and a
  deferral is FIX-FIRST whatever the reason.
- The technical content is NOT what blocks the merge. The code is byte-identical to the state rounds 2-3
  verified (`git diff 77571511df..HEAD` over engines/, tools/, serve/, config/ is empty - re-verified this
  round), the pin's baseline is green first-hand in both forms with no skips, its teeth re-probed with my own
  mutations this round (every mutation caught, base state blocked in both forms), and the plan's run list
  reproduces exactly (below). If the manager accepts option 1 the branch merges as it stands.

## Findings

### F1 (the verdict's basis, to the manager - unchanged ground): the required deletions are deferred, each on a replacement not in base

Missing on this branch (all re-verified in the current tree this round, first-hand):

- `SAGUARO_ELASTIC_SLOTS_MIB`'s reads remain: `engines/qfn/src/program/generate.cpp:7847`, `:17983`
  (`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`). No
  plan-supplied budget figure exists anywhere in the tree to replace them: the name appears only at those reads,
  the refusal `:19407`, the classifier `:30213`, the comment `:302`, saguaro.py's card-side mirror
  `QFN_SLOT_BUDGET_MIB = 1024` (`saguaro.py:12249`), the allowlist (`config/env_reads_allow.txt:908`), the
  tests' literals and docs - and `engines/qfn/src/plan/plan_main.cpp` carries no budget reference (re-scanned
  this round: 0 matches). Deleting the reads now sizes the slot table by nothing.
- `give_floor` remains: def `generate.cpp:17856` (`const int64_t give_floor = 128;`), live uses `:18015`,
  `:18081-18082`, `:18170`, `:18300`, `:18309`, `:18583-18584`, `:19047/:19050`, `:19205-19206`, `:19415` (the
  report's list omits the last four - recorded since round 1). It sizes the staging ring:
  `engines/qfn/src/program/evict_experts.hpp:12-13` ("MEM-8 removes the fixed 128-slot floor and puts the expert
  VRAM floor at the staging ring the expert stream needs, which the caller sizes and passes in (`staging_slots`) -
  never a compiled constant"), `:96` ("slots [0, staging) are the staging ring (never given)"), and the engine's
  own comment `generate.cpp:18136-18138` ("The staging ring (MEM-8's floor, in place of the fixed give_floor) is
  the caller's to size: until p3-grow-path's Broker lands it is the routine floor"). Deleting it now leaves the
  ring unsized.
- `give_tail` remains: def `generate.cpp:19262`, used only at `:19408` inside `slot_admit_fit`'s refusal.
- `slot_admit_fit`'s refusal strings remain: `generate.cpp:19403/19405/19407` ("no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...").
- The `ram`/`vram` finish words outside the deleted slice remain: `generate.cpp:19796` (`slot_end(b, "vram",
  true)`, YaRN move), `:20471` (`slot_end(b, "vram", false)`, `end_slots_vram`), `:29474`
  (`finish = vram ? "vram" : "ram"`) - grow-path's carried M2 ("the plan title not yet true engine-wide").
- Item 1's grep post-condition unmet: 24 hits of "no RAM is left"/"no VRAM is left" remain in engines/qfn
  (re-counted this round over all file types: generate.cpp 21 - the live paul-kv-180k rule comment `:8255`, the
  expert-cache stderr `:9693`, the admission refusal `:19403/:19405`, the BRA rule `:22620`, the solo/restore/
  parked ERR paths `:26145/:26498/:26500/:26504/:26524/:26592/:27149/:28013-28020/:29650`, the classifiers
  `:30197/:30202/:30211/:30212/:30217`; verify.cpp:892; device_error.hpp:7; vram_park_pick.hpp:2 - every one in
  the report's disclosed set, every one on a path whose replacement is not in base).

The blocking reasons, verified not taken on trust (each re-checked this round):

- Ancestry: `e08d7e9453` and `0f8b6d75a0` (grow-path step 1 + its nit - the replacement for the ONE deleted
  slice) ARE ancestors of base; the Broker `4b736da5f0` and branch tip `f92329d0b3` (step 2's replacement) are
  NOT (`git merge-base --is-ancestor`, re-run this round; all four commits exist in the repo).
- Deleting `slot_admit_fit`'s strings would silently disable the admission classifiers
  (`generate.cpp:22620`'s BRA `ram`/`solo` rule - `why.rfind("no RAM is left", 0) == 0 ? "ram" : "solo"`, and
  `:30197-30217`'s `adm_ram`/`adm_solo`, `:30213` matching the budget literal - both keyed on those exact message
  prefixes, re-read this round) whose pins keep passing on their own literals:
  `serve/test_batch_admit_fallback.py:401/:414-417` (the fixture's errs[] are its own literals - verified this
  round), `tools/release_gate.py:1097/:1116-1117`, `tools/test_release_gate.py:1306-1307/:1316-1317`.
- The re-file targets are real rows: `ref/P3-BREAKDOWN.md:108` (this job, deps p3-grow-path/p3-pause-engine/
  p3-vision-loan-engine/p3-foreign-pressure), `:109` (p3-delete-solo-session), `:115` (p3-delete-qe-refusals -
  its QE line numbers QE:350-375 match the server vocabulary still present at `serve/qfn_engine.py:350-420`),
  `:129` (the chain p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals).

What the manager owes is the call round 3 framed, which rounds 5-10 record (option 1 recommended by the coder):
(1) accept the re-scope as the manager's own plan update - the code and the pin are sound, and if the manager
accepts, the branch merges as it stands, the re-filed rows closing when grow-path step 2 /
p3-delete-solo-session / p3-delete-qe-refusals land; (2) require the deletions here - which fails on the
verified costs above (the staging ring unsized, the slot table sized by nothing, a pinned classifier silently
disabled while its pins keep passing, the plan's own "delete only what the P3 paths have replaced; nothing new"
violated); or (3) re-sequence the job behind grow-path step 2 - outside this branch (the Broker is not an
ancestor of base and the plan does not ask for that merge). The round-10 pass did what a coder round could do
and stopped; this review endorses that and adds nothing to the coder's plate on F1. A tenth coder round cannot
resolve this finding - it is a scope decision, not a code decision.

### N4 (carried, LOW, not this job's file): `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`

Latent only (the extracted tail is C++17-clean today; the pin re-runs green under the unchanged flag); the
harness is shared (`serve/test_batch_admit_fallback.py` uses it too - its `:401` `engine_lines.between` call
verified this round); correctly declined again for the verified reasons (the plan's run clause and the brief's
run-ONLY rule forbid running the other consumer here, C++20 is not a safe superset for arbitrary C++17 fixture
code, and changing a shared harness under a deletion job would be "new"). `tools/engine_lines.py` is not touched
by this job (0-line diff - re-verified). For the harness owner.

### Info (no action)

- I1 The round-10 pass changed records, not code: `git diff 65cf11937..HEAD` is FIX-REPORT.md only. The engine
  code is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD` over engines/, tools/,
  serve/, config/ is empty - re-verified this round).
- I2 The plan of record is unambiguous: the manager's original 16-line text, `git status` clean, HEAD ==
  worktree, one committed plan state - re-verified this round. The coder's self-taken re-scope of round 4 stays
  out of the plan of record and withdrawn (round 5, 8470d670e5); the conformance table grades against the
  original plan.
- I3 The engine diff is exactly one hunk (`generate.cpp:19535-19545`, -7/+5 - re-read this round: base
  19538-19544's ram/vram classification bools and refusal stderr replaced by the CTX-1 comment + the neutral
  hold line, `return 2` (`:19543`) and the BWAIT memory guard (`:19534-19537`) untouched). The deleted lines
  were reachable ONLY on the table-exhausted shortfall path - the happy path (`:19509-19513`), the busy-card
  `return 2` (`:19515`) and the foreign-pressure wait (`:19525-19526`) all precede it, unchanged - so every
  other path is byte-identical (the feature-OFF analogue for a deletion job). The deleted
  `qsa_host_pin_failed`/`qsa_dev_pin_failed` calls are pure atomic loads
  (`engines/qfn/src/core/layer.cpp:2501` - `return g_dev_failed.load();`, `:3031-3033` -
  `return g_host_failed.load();`; `layer.hpp:454/:507` - re-read this round), with live callers remaining
  (`generate.cpp:8551/:19340/:19402/:19404/:19492/:26499/:28012/:29471`); dropping them changes no state. No
  lock, thread, stdout or protocol change (one stderr fprintf for another; `protocol_printf` untouched - the sole
  protocol line in the hunk's region is the unchanged BWAIT guard's; the server pumps the engine's stderr to the
  log without scanning it, `serve/qfn_engine.py:1182` - re-read this round - and its refusal vocabulary keys off
  ERR/BRE message text at `:366-374`, which the deleted stderr never fed).
- I4 Generated-file rule trivially satisfied: `serve/`, `config/`, `tools/saguaro/`, `tools/engine_lines.py`,
  `tools/check_env_ban.py`, `tools/lint/` all 0-line diffs (the diff touches 6 files: the plan, the two reports,
  this review, the one engine hunk, and the added pin); `serve/qfn_engine.py` and its generator
  `tools/saguaro/extract_qfn_engine.py` are untouched. No existing test changed from "answered" to
  "refused/fails"; no assertion weakened - the only test change in the range is `A
  tools/test_delete_engine_refusals.py` (re-verified: `git diff --name-status` shows no `M` on any test, and the
  only `M` files are this review and generate.cpp). The pin STRENGTHENS CTX-1 (it pins the refusals' absence; a
  re-added refusal fails it), consistent with VER-3. The brief's escalated clause (a test changed answered->
  refused, or a weakened assertion, goes to the manager) is therefore not engaged.
- I5 The pin's teeth, re-probed with my own mutation probe this round (`scratch/rev11/mutation_probe.py`, tree
  untouched, `GENERATE_CPP` repointed in-process, real path restored): baseline 12/12 PASS; A (refusal re-added
  as a literal) CAUGHT - 6 named checks (the source pin's four absence checks + the fixture's two runtime
  checks); B (the tail's `return 2` deleted, hold line left) CAUGHT - the named return-2 check + the fixture's
  two runtime checks; C (the tail's BWAIT guard deleted) CAUGHT - the tail-site BWAIT assertion + the fixture's
  two runtime checks (the fixture's `rindex` falls back to the early guard and the grown slice's undeclared
  identifiers fail its build - round 3's I2 mechanism); D (the early site's guard deleted) CAUGHT - exactly one
  assertion, naming the early site (N3's per-site decoupling verified); E (base `16db01c3af`'s generate.cpp)
  CAUGHT - both classes error in `setUpClass` (0 CTX-1 tags; the source pin's region extraction fails and the
  fixture raises explicitly). The source pin asserts each refusal word absent from `slot_grow_or_end`'s region
  (unique anchors, `count == 1` each) and the wait present per hold site; the fixture
  (`GrowTailFixtureTest`) extracts the tail's own statements (BWAIT guard through `return 2`), compiles them with
  the host C++ compiler and RUNS them, asserting a wait (BWAIT line, neutral hold line, rc=2 bwait_mem=1) and no
  refusal word - assertions re-read this round. The code and the pin are byte-identical to the state rounds 2-6
  probed, so those results carry unchanged; this round's probe re-confirms them on the current tree.
- I6 The plan's run list reproduced one at a time, CPU only (logs `scratch/rev11/`): the pin 12/12 rc 0 in both
  forms (standalone and `-m unittest`), no skips (the fixture compiled and ran); check_env_ban rc 0 ("3116
  reads, all in the allowlist (2263 pairs)" - identical to every prior round; the allowlist correctly untouched,
  no env read of a deleted name was removed - the deleted stderr only NAMED the vars in message text); stdout
  lint rc 1 with 9 failures - ALL pre-existing on base (the eight sibling P3 test files show no diff in the
  range - re-verified; `generate.cpp:4337/4339` - the `--plan-json` fputs dump - is outside the job's single
  hunk and byte-identical to base - re-verified via `git show` + diff). None from this job; no allowlist entry
  owed here.
- I7 Every line-number and spec citation verified this round (base 19538-19544 via `git show`; 7847/17983,
  17856, 18136-18138, 19262, 19402-19408, 22620/30197-30217, 19796/20471/29474, 9693, 8255, 4337/4339; CTX-1
  ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3 :290, ERR-8 :179, section 7 Removed :186-187, ARCH 5.4
  ref/ARCH-saguaro.md:582, P3-BREAKDOWN :108/:109/:115/:129; the classifier pins' files; the allowlist :908;
  saguaro.py's mirror :12249; engine_lines.py:59). NB the brief names the spec "plans/arch-next/SPEC-saguaro.md"
  but the tree carries it at `ref/SPEC-saguaro.md` (and ARCH at `ref/ARCH-saguaro.md`) - the report cites the
  ref/ paths, which is where the files are; the cited lines match. All 24 commits in the range carry no
  attribution trailers (Co-Authored-By / Claude-Session / Assisted-by, in line-start colon form and anywhere in
  the trailers - re-scanned this round, 0 matches).
- I8 The server-side memory-refusal vocabulary (EngineOutOfVram/EngineOutOfRam/engine_refusal/GpuBusy) still
  exists in `serve/qfn_engine.py:350-420` - that is p3-delete-qe-refusals' disclosed scope
  (`ref/P3-BREAKDOWN.md:115`, whose QE line numbers match the current file), not a gap against this plan (item
  1's post-condition covers engines/qfn only).
- I9 No paths outside the repo, no secrets (the diff's added code+test lines scanned this round: the only
  "token"/"secret"/path-pattern hits are prose in the reports and the hold line's word "tokens" - no absolute
  path, no credential; the pin test is repo-relative via `Path(__file__).resolve().parents[1]`). All this
  review's artefacts are under scratch/rev11/.

## Verification (the plan's run list, one at a time, CPU only, logs under scratch/rev11/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone and `-m unittest`), no skips -
  matching the report and FIX-REPORT exactly.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to every
  prior round.
- `tools/lint/stdout_lint.py`: rc 1, 9 failures - ALL pre-existing on base (I6). None from this job.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU), no
  GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries. The house `-fsyntax-only` check is not re-run
  here: the code is byte-identical to the state round 2 verified with zero diagnostics under the quoted macro
  (I1). `serve/test_batch_admit_fallback.py`, `tools/release_gate.py`, `tools/test_release_gate.py` NOT run (not
  plan-named); their refusal literals verified by read only (F1).

## Plan conformance

The plan of record is the manager's original 16-line text, in exactly one committed state, HEAD == worktree
(I2). The table grades against the original plan's requirements (the deletion-list paragraph's six symbols as
rows 1-6, the plan's numbered items 1-2 as rows 7-8, the run and REPORT clauses as rows 9-10).

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (G:~7259/~17208) | missing - reads remain generate.cpp:7847/:17983; no plan figure in the tree to replace them |
| 2 | Delete `give_floor` and its uses (G:~17080 etc.) | missing - def remains generate.cpp:17856 + 11 live uses; it sizes the staging ring |
| 3 | Delete `give_tail` (G:~18446) | missing - def remains generate.cpp:19262, sole use :19408 |
| 4 | Delete `slot_admit_fit`'s refusal strings (G:~18536-18546) | missing - remain generate.cpp:19403-19407; they drive the pinned classifiers :22620/:30197-30217 |
| 5 | Delete `slot_grow_or_end`'s refusal strings (G:~18607-18624) | done - 1d7ea3545c (base :19538-19544), pinned by tools/test_delete_engine_refusals.py |
| 6 | Delete the `ram`/`vram` finish words of a slot | missing outside the slice - remain generate.cpp:19796/:20471/:29474 (grow-path's carried M2) |
| 7 | Item 1: grep post-condition (no "no RAM/VRAM is left" in engines/qfn; allowlist update) | missing - 24 hits in 4 files, every one in the disclosed set; allowlist unchanged (correctly: no deleted-name env read removed) |
| 8 | Item 2: a pin test, CTX-1 tagged | done - tools/test_delete_engine_refusals.py, 12 checks, both forms green, teeth re-probed this round (I5) |
| 9 | Run ONLY: the pin + check_env_ban + the stdout lint | done - reproduced one at a time this round, figures exact (above) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - 64bc9c1e3d; deleted list at base line numbers, "Rules checked" at REPORT:147, complete and accurate |

Rows 1/2/3/4/6/7 missing (deferred by the coder, each blocked on a replacement not in base - all blocking
reasons re-verified above) -> FIX-FIRST per the brief's binding rule, to the manager (F1). Row 7's closure is
tied to p3-delete-solo-session / p3-delete-qe-refusals landing; rows 1-4/6 to grow-path step 2's Broker.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed
(ref/SPEC-saguaro.md:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582).

## GPU work owed (the manager's; nothing GPU was run in this review)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at
  the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2, byte-identical code since) and
  the fixture's host-compiler build. The manager's toolkit build is the first real check.
- The blocked remainder when the manager's scope call lands and grow-path step 2 (or the re-filed jobs) lands
  it: rows 1-4/6 above, then row 7's grep post-condition together with p3-delete-solo-session /
  p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (its round-4 review: the CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof,
  `pin_budget_test`) stands independent of this job.

## Process

Read-only review: no code, test, harness, plan or config file edited; REVIEW-RESULT.md the only file written
and committed (named-path add, never git add -A). No GPU, no engine build, no engine binary, no nvidia-smi, no
CUDA/HIP test binaries; the plan-named tests run one at a time, CPU only; relative paths only, worktree-
contained; scratch/rev11/ for the logs and the mutation probe; no cd, no cd .., no git stash, no pkill -f/pgrep
-f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.