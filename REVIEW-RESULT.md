# REVIEW-RESULT.md - p3-delete-engine-refusals (round 5): review of the round-4 fix pass

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (aec0d46662; 13 commits, 6
files, +875/-212) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md,
REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md (round 4, aec0d46662). This pass reviewed the round-4
fixes (dd110a1030 + aec0d46662) to my round-3 REVIEW-RESULT (5c85810250).

## The verdict and its basis

The verdict is FIX-FIRST on the brief's binding plan-conformance rule, and the ground is unchanged from
rounds 1-3 with one addition: the plan's required deletions are still deferred by the coder (rows 1/2/3/4/6
of the table below; row 7's grep post-condition unmet - 24 hits re-counted in 4 files), and round 4's
answer to that is a plan re-scope the coder accepted ON THE MANAGER'S BEHALF (dd110a1030: "the round-4 fix
pass ... takes the call here and records it ... ACCEPT the re-scope"). Round 2 (f164bd12f9) reserved the
re-scope to the manager ("a re-scope call, not a code call"); round 3 (5c85810250) held that the coder's
self-edit of the plan's acceptance criteria "is the failure mode the brief's binding rule exists for" -
the round-4 FIX-REPORT quotes that sentence back (FIX-REPORT.md:15-16) and takes the call anyway under the
unattended rule. The brief is explicit: "Any required item missing or 'deferred' by the coder is FIX-FIRST,
never MERGE / MERGE-WITH-NITS, whatever the reason given." An openly-attributed self-decision is still a
coder deferral of a required item, so this goes to the manager, as it has been owed since round 2.

The technical content is NOT what blocks the merge. Everything below was re-verified first-hand this round;
the code and the pin are sound, and if the manager accepts the re-scope (option 1 of round 3's three) the
branch is mergeable as it stands. What is owed is the manager's scope call and a plan record that matches
it - plus, new this round, the record-reconciliation claim that round 4 made and did not deliver (F2).

## Findings

### F1 (the verdict's basis, to the manager): the required deletions are deferred, and the re-scope that would authorise them was self-taken

Missing on this branch (all re-verified in the current tree this round):

- `SAGUARO_ELASTIC_SLOTS_MIB`'s reads remain: `engines/qfn/src/program/generate.cpp:7847`, `:17983`
  (`std::min<uint64_t>(elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`).
- `give_floor` remains: def `generate.cpp:17856` (`const int64_t give_floor = 128;`).
- `give_tail` remains: def `generate.cpp:19262`, used only at `:19408` inside `slot_admit_fit`'s refusal.
- `slot_admit_fit`'s refusal strings remain: `generate.cpp:19403/19405/19407` ("no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...").
- The `ram`/`vram` finish words outside the deleted slice remain: `generate.cpp:19796` (`slot_end(b, "vram",
  true)`, YaRN move), `:20471` (`slot_end(b, "vram", false)`, `end_slots_vram`), `:29474`
  (`finish = vram ? "vram" : "ram"`).
- Item 1's grep post-condition unmet: 24 hits of "no RAM is left"/"no VRAM is left" remain in engines/qfn
  (re-counted: generate.cpp 21, verify.cpp 1, device_error.hpp 1, vram_park_pick.hpp 1 - every one in the
  report's disclosed set, every one on a path whose replacement is not in base).

The blocking reasons are verified, not taken on trust (each re-checked this round):

- Ancestry: `e08d7e9453` and `0f8b6d75a0` (grow-path step 1 + its nit) ARE ancestors of base; the Broker
  `4b736da5f0` and branch tip `f92329d0b3` are NOT (`git merge-base --is-ancestor`).
- `give_floor` sizes the staging ring: the engine's own comment `generate.cpp:18136-18138` ("The staging
  ring (MEM-8's floor, in place of the fixed give_floor) is the caller's to size: until p3-grow-path's
  Broker lands it is the routine floor"). Deleting it now leaves the ring unsized.
- No plan-supplied budget figure exists anywhere in the tree for the slot table's sizing (the name appears
  only at the reads 7847/17983, the refusal 19407, the classifier 30213, the comments 302 and the allowlist).
- Deleting `slot_admit_fit`'s strings would silently disable the admission classifiers
  (`generate.cpp:22620`'s BRA rule, `:30197-30217`'s `adm_ram`/`adm_solo`) whose pins keep passing on their
  literals: `serve/test_batch_admit_fallback.py:401/:413-417`, `tools/release_gate.py:1097/:1116`,
  `tools/test_release_gate.py:1306-1307/:1316-1317` (verified present this round).
- The re-file targets are real rows: `ref/P3-BREAKDOWN.md:108` (this job, deps p3-grow-path/p3-pause-engine),
  `:109` (p3-delete-solo-session), `:115` (p3-delete-qe-refusals), `:129` (the chain).

What the manager owes is the call round 3 framed: (1) accept the re-scope as the manager's own plan update -
the code as it stands then merges, the re-filed rows close when grow-path step 2 / p3-delete-solo-session /
p3-delete-qe-refusals land; (2) require the deletions here - which the verified costs above say would leave
the staging ring unsized, size the slot table by nothing, silently disable a pinned classifier, and violate
the plan's own "delete only what the P3 paths have replaced; nothing new"; or (3) re-sequence the job behind
grow-path step 2. Rounds 2-4 each answered the finding with a decision this reviewer holds was reserved to
the manager; a fifth coder round cannot resolve it.

### F2 (new, records): round 4's reconciliation claim is false - the worktree/HEAD plan divergence is back

`dd110a1030` and `aec0d46662` (FIX-REPORT.md:47-49, :96-103) state the worktree/HEAD divergence is closed:
"`git status` is now clean and the plan exists in exactly one state", the worktree's uncommitted revert
"superseded". At this review `git status` is NOT clean: `PLAN-p3-delete-engine-refusals.md` is
modified-uncommitted, carrying the PRE-re-scope original text (the RE-SCOPE paragraph and the done/re-filed
annotations removed, the original deletion list restored), and its mtime (14:49:39 -0800) is AFTER both
round-4 commits (dd110a1030 14:42:48, aec0d46662 14:48:31). HEAD tells the re-scope story; the worktree
tells the original-plan story - the two-stories state that was round 3's I5 evidence for F1, unresolved or
re-created after the fix pass ended. Whoever reconciles the records must make the worktree and HEAD carry
one plan, and the FIX-REPORT's I5 claim stands corrected until then.

### N4 (carried, LOW, not this job's file): `tools/engine_lines.py:59` builds extracted engine statements as `-std=c++17`

Latent only (the extracted tail is C++17-clean today); the harness is shared (`serve/test_batch_admit_fallback.py`
uses it too); correctly declined twice by the coder and marked by the reviews "for the harness owner".
Carried unchanged.

### Info (no action)

- I1 The round-4 pass changed no code: `git diff 5c85810250..HEAD` is the plan file + FIX-REPORT only
  (0 lines under engines/, tools/, serve/, config/). The engine code is byte-identical to the state rounds
  2-3 verified.
- I2 The deleted `qsa_host_pin_failed`/`qsa_dev_pin_failed` calls are pure atomic loads
  (`engines/qfn/src/core/layer.cpp:2501`, `:3031` - `g_host_failed.load()`, `g_dev_failed.load()`), so
  dropping them has no other effect; the function's other `qsa_host_pin_failed()` use is untouched.
- I3 The engine diff is exactly one hunk (`generate.cpp:19535-19545`, -7/+5): the ram/vram classification
  bools and the three refusal strings out; a CTX-1 comment and the neutral hold line
  `"saguaro batch: elastic slot %d waits at %lld tokens"` in. Step 1's BWAIT guard, the `return 2` hold and
  the caller's retry are untouched; `length` stays for max_context alone (CTX-2). No lock, thread, stdout or
  protocol change (one stderr fprintf for another).
- I4 The generated-file rule is trivially satisfied: `serve/qfn_engine.py`, `serve/`, `tools/saguaro/` and
  `config/` have 0-line diffs (`git diff --stat` over them is empty).
- I5 No test changed from "answered" to "refused/fails"; no assertion weakened. The only test change is the
  added pin, which strengthens CTX-1 on the replaced slice (a re-added refusal fails it).
- I6 No paths outside the repo, no secrets, no attribution trailers in any commit message or file.
- I7 The pin's teeth probed with my OWN mutations this round (`scratch/rev5/mutation_probe.py`, mutated
  copies under scratch/, the tree never touched, GENERATE_CPP repointed in-process): baseline PASS; A refusal
  re-added - CAUGHT (source absence + fixture runtime); B tail's `return 2` deleted, hold line left - CAUGHT;
  C tail's BWAIT guard deleted - CAUGHT (the fixture's backwards `rindex` falls back to the early guard, the
  grown slice fails its build/run, and the named tail-site count fails); D early site's guard deleted - CAUGHT
  by exactly one assertion, naming the early site (N3's decoupling verified); E hold line reworded to
  "refuses" - CAUGHT; F CTX-1 tag removed - CAUGHT (both classes error in setUpClass). The pin really
  exercises the change.
- I8 Every line-number and spec citation in the report and FIX-REPORT verified (base 19538-19544, 7847/17983,
  17856, 19262, 19402-19408, 22620/30197-30217, 19796/20471/29474, 9693, 8255; CTX-1 SPEC:35, MEM-8 :56,
  VER-3 :290, ERR-8 :179, section 7 Removed :186-187, ARCH 5.4 ARCH:582, P3-BREAKDOWN :108-109/:115/:129).

## Verification (the plan's run list, one at a time, CPU only, logs under scratch/rev5/)

- `tools/test_delete_engine_refusals.py`: 12/12 OK rc 0, BOTH forms (standalone and `-m unittest`), matching
  the report and FIX-REPORT exactly.
- `tools/check_env_ban.py`: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  every prior round; the allowlist correctly untouched (no env read of a deleted name was removed - the
  deleted stderr only NAMED the vars in message text).
- `tools/lint/stdout_lint.py`: rc 1, 9 failures - ALL pre-existing on base (the eight sibling P3 test files
  show no diff in the range; `generate.cpp:4337/4339` - the `--plan-json` fputs dump - is outside the job's
  single hunk at 19535-19545 and byte-identical to base). None from this job; no allowlist entry owed here.
- The plan's run clause honoured on both sides: nothing else was run. No engine build (cannot link on CPU),
  no GPU, no engine binary, no nvidia-smi.

## Plan conformance

The plan of record is ambiguous this round (F2): the worktree carries the ORIGINAL plan, HEAD carries the
coder's re-scoped version. The table is against the original plan's requirements - the plan in effect when
the work started and the one the worktree still carries - because the brief grades against the PLAN's
required items and a coder edit of the plan cannot convert a deferred item into a done one (F1).

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (G:~7259/~17208) | missing - reads remain generate.cpp:7847/:17983 |
| 2 | Delete `give_floor` and its uses (G:~17080 etc.) | missing - def remains generate.cpp:17856 |
| 3 | Delete `give_tail` (G:~18446) | missing - def remains generate.cpp:19262 |
| 4 | Delete `slot_admit_fit`'s refusal strings (G:~18536-18546) | missing - remain generate.cpp:19403-19407 |
| 5 | Delete `slot_grow_or_end`'s refusal strings (G:~18607-18624) | done - 1d7ea3545c (base :19538-19544), pinned |
| 6 | Delete the `ram`/`vram` finish words of a slot | missing outside the slice - remain generate.cpp:19796/:20471/:29474 |
| 7 | Item 1: grep post-condition (no "no RAM/VRAM is left" in engines/qfn; allowlist update) | missing - 24 hits in 4 files; allowlist unchanged (correctly: no deleted-name env read removed) |
| 8 | Item 2: a pin test, CTX-1 tagged | done - tools/test_delete_engine_refusals.py, 12 checks, both forms, teeth probed (I7) |
| 9 | Run ONLY: the pin + check_env_ban + the stdout lint | done - reproduced one at a time, figures exact (above) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - 64bc9c1e3d, complete and accurate |

Rows 1/2/3/4/6/7 missing (deferred by the coder, re-filed by the coder's own re-scope) -> FIX-FIRST per the
brief's binding rule, to the manager (F1). Row 7's closure is tied to p3-delete-solo-session /
p3-delete-qe-refusals landing. The HEAD plan's RE-SCOPE paragraph is not accepted by this review as a
conformance authority: it is the coder editing the acceptance criteria of their own work (F1), and its
reconciliation claim is falsified by the worktree state (F2).

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed
(ref/SPEC-saguaro.md:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582).

## GPU work owed (the manager's; nothing GPU was run in this review)

- CB2 (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The engine build/link is still unproven for this slice on any backend: the CPU tree cannot link the engine
  (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` and the fixture's host-compiler build.
- The blocked remainder when grow-path step 2 (or the re-filed jobs) lands: rows 1-4/6 above, then row 7's
  grep with p3-delete-solo-session / p3-delete-qe-refusals, with the `config/env_reads_allow.txt` update when
  the budget reads go.
- grow-path's own owed list (its round-4 review) stands independent of this job.

## Process

Read-only review: no code, test, harness, plan or config file edited; REVIEW-RESULT.md the only file written.
No GPU, no engine build, no engine binary, no nvidia-smi; the plan-named tests run one at a time, CPU only;
relative paths only, worktree-contained; scratch/ for the logs and the mutation probe; no cd, no cd .., no
git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; named-path add, never git add -A; no
Co-Authored-By / Claude-Session / Assisted-by lines.