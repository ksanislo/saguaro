# REVIEW-RESULT-return-save-144

Verdict: MERGE-WITH-NITS

The diff `449b225fcfb27e0b47a0b92a6e28900f0320a5b1..HEAD` (three commits: f352499b99 the QFN change, d51ad9aa23 the
model-host test, 3c06a1c2b8 the REPORT) read against PLAN-return-save-144.md and REPORT-return-save-144.md. Both
plan items are done on commits, the change is sound, every report citation I checked re-verified at its line, and
the two test modules the plan names pass here on CPU. Four non-blocking items: two nits (stale comments; the
no-dedicated-switch tension RULES.md:7 raises, which the coder routed to the manager with the c648f3bfb1 precedent)
and two infos (the REPORT-commit pattern, the step-2 design remainder) - both infos are the manager's standing
calls, already routed by the REPORT.

## What I verified (file:line)

**The change.** generate.cpp:10795 widens the admission that sets `j.src_file`/`j.src_commit` from
`saved.tokens == saved.image->live.ids.size()` (the slot took the whole conversation of the file) to
`!saved.image->file.empty() && saved.image->file_commit != 0` (the conversation was read from a session file with a
commit, whole or partly). It is a strict widening: every case the old condition fired on behaves identically (a
file-less or commit-less image set `src_file = ""`/`src_commit = 0`, which turn_restart's
`j.src_file.empty()` guard at generate.cpp:10409 made a no-op), and the only new case is the partly-taken file -
the plan's ask. `SessionDir::follow`'s one production caller is generate.cpp:10410 (turn_restart), so nothing else
sees the widened semantics.

**Why the partial delta is safe** (the plan's "if safe"): the slot restores only the common length
(slot_restore's `live_state = end == sv.tokens` at generate.cpp:10321-10322, `conversation_snapshot_restore_prefix`
below it), `follow()` takes any token count and only admits a known session-log entry at a non-zero commit
(session_dir.cpp:987-991), and every failure mode falls back to a whole save: a file that moved on since the read
fails the delta's base check ("the file is not at the commit this turn continues", session_log.cpp:583-584) and the
followed track is marked broken (session_dir.cpp:807-817); a capture that does not start on a chunk or whose file
lacks a chunk below it fails the save (session_log.cpp:607, 726) and the next one is written whole. A rewound
conversation simply stops naming the chunks past its divergence (session_log.hpp:6-7) - the step-back path the
change lands on. The SAGUARO_TURN_SAVE_VERIFY claim check across the replaced tail (place()'s `verify_bad`,
session_log.cpp:710-711) is pinned in both directions by the new test (a right claim silent, a stale claim
reported) - it passes.

**Feature OFF unchanged.** The assignment at generate.cpp:10797-10798 writes AdmJob fields consumed only inside
turn_restart, gated by `turn_save_on` (generate.cpp:10409; SAGUARO_TURN_SAVE=0 returns before the track is taken).
With the gate off the path is byte-identical. session_dir.hpp's change is comment-only.

**Step 2's claims re-verified.** The host's return path and the table's costs: find_state host_loop.cpp:646-655,
fetch on the reader thread host_loop.cpp:661-663 + session_io.cpp:491 ("the others go on while its file is read"),
service handover host_loop.cpp:377 + store.cpp:2087, settle/make_resident host_loop.cpp:681-682, the checkpoint
rollback host_loop.cpp:712-720, begin_save host_loop.cpp:2321. The copy is already a delta: `same` carries the
file's commit and tokens through fetch (store.cpp:2379-2382, 2113-2117) and plan_log skips the cells below it
(store.cpp:1219, 1242); the tail-gone return rolls back through match's ckpt_tokens fallback (store.cpp:339) and
restore_checkpoint (store.cpp:1636-1637), so the next save is a delta from the common length - pinned end to end by
the new store_test case (growing_files, append_verify on: 0.9 of 6.5 MB written, "compared, 0 differ", the file
reads back as the 625-token chat), and by the pre-existing case at store_test.cpp:431. The one-owner rule that
bounds "move what can go off the step" is at store.hpp:42-44 (no locks; the step thread owns the device regions and
QuietMemory's host memory).

**Hygiene.** No lock, thread or print added (the new test code reuses the file's existing `said_mu`); no generated
file touched (serve/qfn_engine.py not in the diff); no new SAGUARO_* read (check_env_ban rc 0, 3204 reads / 2350
pairs; gen_env_switch_table.py --check rc 0 - serve.test_legacy_env_warn / tools.test_settings_doc owed only for a
new setting, none added); no secrets; no path outside the repo in the diff; the tests are additive only - no
assertion weakened, none answered-to-refused, the contributor's whole-conversation follow case untouched;
73a17226bb (StrikeDeader) is an ancestor with its authorship intact. D-069 clean: no decision by a card's product
name - the P40 mentions are measurement provenance in comments/report prose, the condition reads no card identity.
Test cleanup per RULES.md 12-28: both modules removed every folder they made (my TMPDIR was empty after the runs;
TMPDIR inside the worktree, scratch/review-144/tmp).

## Findings

### Nits

- **N1 - two comments still say "whole conversation" after the widening.** generate.cpp:2075 ("the place took the
  whole conversation its session file holds: the file stands for the first capture") and generate.cpp:9728 (the
  `src_file` field's comment) describe what TurnHold::follow / the track now admit for partly-taken files too. The
  session_dir.hpp:262-266 doc and the turn_restart comment (generate.cpp:10401-10403) were updated; these two were
  not. Comment-only; a future reader could take the old wording as the rule.
- **N2 - no dedicated switch for step 1 (ref/RULES.md:7).** The change rides the existing SAGUARO_TURN_SAVE gate
  (default ON, generate.cpp:2092) with SAGUARO_TURN_SAVE_VERIFY as the measurement knob, not its own
  OFF-until-measured switch. The plan says "If safe, do it", the coder flagged the tension and offered to add the
  switch, and the identical tension was routed to the manager before (the c648f3bfb1 precedent the REPORT names,
  turn-reuse-families-144's N5). Routed, not fixed here - the manager's call whether the switch is wanted.

### Infos (the manager's, as routed)

- **I1 - the REPORT is committed into the tree** (3c06a1c2b8) while ref/RULES.md 12-28 says REPORT-* files are
  never committed into the branch's tree. This is the branch's standing pattern (the plan names the report a
  deliverable; the shared git-dir exclude carries the sibling PLAN/BRIEF files but not this REPORT), already
  manager-routed in earlier reviews (e.g. 938b6eb214's I1). Stated so it stays in view.
- **I2 - step 2's "move what can go off the step" stops at the one-owner rule.** The restore's device-bound copies
  (fill_views' host->device, settle's parks, the feed's card reads) cannot leave the step thread without an
  async-restore design with ownership rules for QuietMemory and the device regions - a design decision and a card
  measurement the REPORT routes, not work this unit could carry. The proactive `settle()` in `open()` trimming is
  likewise a behaviour change the coder did not make unattended. Both stand as the REPORT's open questions.

### Observation

- **O1 - the widened admission condition itself has no CPU test.** generate.cpp:10795's line is exercised end to
  end only by the manager's card test 1; turn_save_test's new follow-partial case pins the mechanism the condition
  admits (a partly-taken file followed at the common length, the delta landing with the tail replaced, the VERIFY
  claim checked both ways) at the SessionDir level. generate.cpp has no unit harness in this repo, and the
  condition is a one-line widening of a tested mechanism, so this is consistent with the repo's testing style -
  noted so the card test's weight is visible.

## Plan conformance

| PLAN item | State |
|---|---|
| 1. Why a partly taken file is refused in follow(); can the delta start at the common length; if safe, do it for saguaro-qfn with SAGUARO_TURN_SAVE_VERIFY's check in the test | done (f352499b99): the refusal was the admission's guard, not follow() (generate.cpp:10785-10800, session_dir.cpp:987); the delta starts at the common length via the step-back path; the new follow-partial case carries the VERIFY check in both directions and passes |
| 2. The model host: what happens at a return, each part's cost, what runs on the step's thread; make the copy a delta there as well; move what can go off the step | done (d51ad9aa23): the cost/thread table re-verified at its lines (see above); the copy is already a delta (store.cpp:1219/1242, 2379-2382) and the tail-gone return is pinned by the new store_test case; what can leave the step has (reader/writer threads, the budgeted feed), the rest is the one-owner rule's bound - routed to the manager (I2), not left undone |
| Tests: turn_save_test's cases for a partly taken file; the store's for 2 | done (f352499b99, d51ad9aa23); both pass here (below), the contributor's whole-conversation case untouched |
| Keep the contributor's commit and authorship as they are | done: 73a17226bb an ancestor, author StrikeDeader intact, its test case unchanged |
| REPORT-return-save-144.md with the card test to run | done (3c06a1c2b8): the report carries the four ordered card tests (restated below) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - the plans/ tree does not exist in
this worktree); ref/RULES.md 1.4.1 + 12-28 and D-069 checked instead.

## What I ran (CPU only, one at a time; no GPU of any kind - no card test, no engine, no nvidia-smi/rocm-smi)

- **turn_save_test** (built g++ -std=c++20 -O2 -pthread from the CMake target's sources - turn_save_test.cpp,
  session_dir.cpp, session_log.cpp, conversation_file.cpp - and include set; TMPDIR=scratch/review-144/tmp):
  **294 checks, 0 failed**, rc 0 - matching the REPORT; the new follow-partial case among them.
- **store_test** (built g++ -std=c++20 -O2 -pthread from the root CMake target's sources - store_test.cpp, store.cpp,
  session_io.cpp, runtime/conv/src/session_log.cpp - and include set): **ok**, rc 0, two runs (the REPORT ran it
  three; the new tail-gone case among it).
- **HIP**: the branch's one-time configure database (scratch/hip-syntax/configure/compile_commands.json, 757
  entries, rocm-7.1-syntax + llama.cpp-3cf03257 at gfx1201 - configured once, the full sweep left to the
  integration) through tools/hip_syntax_check.py's own entry_command: `-fsyntax-only` on
  **engines/qfn/src/program/generate.cpp: rc 0**. No HIP entry, said: session_dir.hpp (comment-only header, covered
  through generate.cpp which includes it at :86), turn_save_test.cpp and store_test.cpp (CPU-only tests).
- **CUDA**: engines/qfn configured standalone (scratch/build-qfn-cuda: CMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc, arch 75, SAGUARO_ENABLE_CUDA=ON, SAGUARO_GGML_DIR at the pin - the configure the
  REPORT names, reused); I removed and rebuilt the changed target's changed object fresh -
  `CMakeFiles/strata.dir/src/program/generate.cpp.o` via `ninja -j6` with the build's own flags: **rc 0, 0
  warnings**. No .cu includes generate.cpp (the three .cu mentions are comments), so the 96 unchanged kernel objects
  are unaffected by the change; the full strata/saguaro-qfn rebuild is card test 4 below - stated, not a deferral of
  anything owed here.
- **check_env_ban.py**: rc 0 (3204 reads, all allowlisted). **gen_env_switch_table.py --check**: rc 0.
- **tools/review_lint.py**: OK on this file (run before committing).

## Card tests for the manager (ordered; none run here - the REPORT's four, restated)

1. QFN, the plan's case: a ~59K chat returns after a restart with the client leaving the last answer's thinking out
   (the file holds more than the request takes). The first turn save after the return is a delta - the
   `turn save (slot N)` line shows most MiB "already in its file", few "written" - the file reads back as the
   continued chat, and SAGUARO_TURN_SAVE_VERIFY=1 reports no differing chunk. Time the first save against the
   plan's 686/709 ms baseline.
2. QFN, the trade: a truly other conversation sharing only the file's prefix still works (the file is taken over,
   each commit self-consistent) - weigh the trade (REPORT's first open question; N2's switch question with it).
3. Model host, the tail-gone return: a chat returns, rolls back to its reply-start checkpoint and goes on - the
   first save is a delta (`[host] conv: ... saved: X of Y MB` with X small) and, with SAGUARO_TURN_SAVE_VERIFY,
   reports no differing piece.
4. The builds: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch), the integration's one 668/757-file
   HIP sweep, then the 1.4.0 card soak.

## Review process

Read-only on the code: REVIEW-RESULT.md the only file written and committed (named-path add, -f past the git-dir
exclude, the branch's way); no code edited. Worktree-contained: scratch/review-144/ for my driver, logs and TMPDIR
(the branch's own scratch/hip-syntax configure database and scratch/build-qfn-cuda CUDA configure reused as-is);
relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; the plan's test modules run one at
a time; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing pushed (the manager's job).