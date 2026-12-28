# REVIEW-RESULT.md - ik2-draft-144 (unit 2 of docs/design/IK2-ON-HOST.md)

VERDICT: FIX-FIRST

Reviewed `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (2 commits: c00d894616 step 1, 7376ad030a the
report) against PLAN-ik2-draft-144.md and REPORT-ik2-draft-144.md. The merge base with saguaro/q1-int-144 is the
diff's base commit, so the plan's "Base" holds. The report is honest: steps 2 and 3 are stated not done. Per the
brief, a required item the coder left missing or deferred is FIX-FIRST whatever the reason - and here every ground
is one the coder CAN fix inside this worktree, so no BLOCKED.md is written (reason at the end).

## Plan conformance

| # | Plan item (PLAN-ik2-draft-144.md) | Status |
|---|-----------------------------------|--------|
| 1 | Step 1: decode with width > 1; the convolution tails right after a partly accepted window; the records as a state part that follows the chat through park and save (NemoChonk keeps its window so) | done (c00d894616) - verified below; the NemoChonk pattern is followed (models/nemochonk/model/nc_state.hpp:104-117 nc_meta win_base/win_n; models/nemochonk/model/nc_model.cpp:1164-1170 the same in-window test and `j = sv.pos - m.win_base` rollback as src/ik2/ik2_main.cu:18075-18076) |
| 2 | Step 2: prompt lookup (the host's own drafter) on that path | missing - REPORT-ik2-draft-144.md:52-68 "Not implemented"; the ik2 Model has no drafter() override, so the host never asks for drafts and step 1's width > 1 path is inert |
| 3 | Step 3: ik2_draft.cu as spec::ModelDrafter; widths, sampling, acceptance the HOST's; a drafter error never ends an answer | missing - REPORT-ik2-draft-144.md:70-77 "Not implemented" |
| 4 | Must hold: same tokens with drafts on and off (greedy), two chats, a chat parked in mid-answer, experts in RAM | missing - not exercisable: with no drafter() the host loop keeps max_draft 0 (runtime/sched/src/host_loop.cpp:174-176) and never decodes width > 1; no card per the plan. The report lists the requirements (REPORT:89-97) but runs nothing |
| 5 | Tests: the family's fake-card tests plus one that FAILS without the change (prove it: take the change out, show the failure) | done for step 1's state half - re-run here: ik2_host_test "311 checks, 0 failed", ik2_store_test "29 checks, 0 failed", ik2_hosted_call_test "15 checks, 0 failed"; the fail-without-change proof stands (scratch/hosttest_proof.txt: "ik2_host_test: 311 checks, 200 failed" with the rec-extraction removed; restored state re-verified 311/0). The engine's window path itself is compile-only - no CPU test reaches it and the plan allows no card (the report says so, REPORT:101-102) |
| 6 | Commit per step | done for what was done - c00d894616 (step 1), 7376ad030a (report); clean trailers, no Co-Authored-By / Claude-Session / Assisted-by lines |
| 7 | REPORT with: done / not done (honest); new card memory booked in the plan; the exact card test commands (one T4 first); known gaps | done except the card test commands, which are missing (deferred to steps 2/3, REPORT:89-97) - a deferred required item is FIX-FIRST per the brief. The memory booking is real: draft_rec ~14 MiB a chat VRAM + draft_meta 16 B host (REPORT:79-87), declared either way (models/ik2/ik2_spec.hpp:281-296) and counted by the host's fit (app/model_host/host_plan.hpp:149,172 count every part's fixed_bytes * rows) |

Rules checked: D-069 (the review brief's one named rule; plans/arch-next/SPEC-saguaro.md is not in this worktree) -
not touched: no code decides by a card's product name; the REPORT's "one T4 first" is the plan's own card-test
requirement, its sm_75 / gfx1201 mentions are compile targets, and the report states its memory figures are the
plan's, not measured (REPORT:87).

## Findings

### FIX-FIRST grounds (required plan items missing or deferred)

1. Step 2 missing (REPORT:52-68). Nothing in models/ik2 overrides `drafter()`, so it inherits the nullptr default
   (include/saguaro/model/model.hpp:621); the host loop then sets max_draft = 0 (runtime/sched/src/host_loop.cpp:174-176)
   and never decodes width > 1 - the whole of step 1 is inert infrastructure. The report's "open decision" (which
   DraftKind a suffix drafter is, REPORT:67-68,106) is one the plan delegates to the coder ("Nobody reads questions:
   decide, write the reason, finish", PLAN:2) and it is settleable here: include/saguaro/model/model.hpp:56-58's
   contract says lookup/suffix are runtime-provided, never a family's declaration, and the plan puts the shared code
   in scope ("The part moves onto the shared code (runtime/, app/model_host, serve/)", PLAN:3); the in-tree precedent
   for a family wiring a text-copy drafter beside its neural one is models/qfn/qfn_lookup.hpp:17-45. The host's own
   SuffixDrafter exists and is CPU-only (include/saguaro/spec/suffix_drafter.hpp:26) - no missing tool or file.
2. Step 3 missing (REPORT:70-77). src/ik2/ik2_draft.cu and its header exist; the wrapper (DraftKind::dspark,
   max_drafts 7 = kBlock - 1, src/ik2/ik2_draft.hpp:30,54) is writable and compile-checkable here. Its propose() is
   GPU-bound (cublasHandle + cudaStream, src/ik2/ik2_draft.hpp:38) so it cannot run under the plan's "NO card" - but
   the wrapper, the host's refusal path that already keeps a drafter error from ending an answer
   (runtime/sched/src/host_loop.cpp:1906) and the CPU-testable parts are not blocked by anything.
3. The plan's "exact card test commands (one T4 first)" is deferred (REPORT:89-97) - derivative of 1 and 2; once a
   drafter is wired the commands are writable. Per the brief a deferred required item is FIX-FIRST.

Note for the fix, not a separate ground: a wired drafter must cap max_drafts() at 7 - run_window refuses a width past
kWindowMax = 8 (models/ik2/ik2_model.cpp:105-106) while the host takes the width from drafter_->max_drafts()
(runtime/sched/src/host_loop.cpp:175); a suffix drafter's max_match of 32 (include/saguaro/spec/suffix_drafter.hpp:27)
would otherwise drive decode() into a failure mid-answer.

### Step 1's code (what is here) - no correctness bug found

Checked without a card, as far as it can be checked:

- The rollback test mirrors NemoChonk's (src/ik2/ik2_main.cu:18075-18076 vs models/nemochonk/model/nc_model.cpp:1164-1170);
  the record layout (models/ik2/ik2_state.cpp:46-52: rec_old [3][C'] then rec_x [8][C'] per conv, cc {KD, KD, C, C})
  matches the engine's own allocations (src/ik2/ik2_main.cu:13889-13890: 3 rows, ik2::draft::kBlock = 8 rows) and
  draft_rec_bytes (models/ik2/ik2_spec.hpp:132-136). kDraftRecX = 8 = kBlockMax (src/ik2/ik2_main.cu:7738).
- Under tp the engine's c.KV is per-member (src/ik2/ik2_main.cu:12458 `c.KV /= N`), so host_recs' cc
  (src/ik2/ik2_main.cu:18045) agrees with the host's per-member KD; hosted_bind sets every member's visits' records
  (src/ik2/ik2_main.cu:17951-17956) and the block path reads them through bind_visit (src/ik2/ik2_main.cu:413).
- draft_meta starts zeroed (runtime/mem/src/part_memory_host.cpp:12 calloc), so win_n = 0 and no bogus rollback can
  fire before the first window; the first window writes it (models/ik2/ik2_model.cpp:150-154). The records themselves
  are only read by block_rollback after a window ran, so their start content is irrelevant.
- Feature OFF (defaults) is unchanged: width stays 1 (runtime/sched/src/host_loop.cpp:176), decode's width == 1 path
  is the same run() call as before (models/ik2/ik2_model.cpp:96); every ik2_main.cu change is inside
  #ifdef SAGUARO_IK2_HOSTED, so the old program's code is untouched (and it builds - see below). The state layout
  gains two parts for every conversation even when it never drafts - intended by the plan ("the records ... are a
  state part") and booked in the report.
- Locks/threads/stdout: no new locks; hosted_window runs on the engine thread under CallGate's single mutex
  (src/ik2/ik2_hosted_call.hpp), so the g_graph toggle (src/ik2/ik2_main.cu:18063-18089) is engine-thread-only and
  restored on every exit path; nothing new prints.
- The store's identity covers the new parts (runtime/conv/src/store.cpp:189 hashes name/bytes_per_cell/fixed_bytes),
  so a pre-change saved conversation is refused at load, not misread.
- Test changes are not weakenings: the "a part on another card is refused" check moved from the old last part to
  draft_rec (pv[3]) because the layout grew - the assertion still expects refusal and passes; the span count went
  6 -> 14 per visit (the eight record spans added); the store test adds rec-piece and draft_meta park/save checks.

Nits (do not block, fix alongside steps 2/3):

- models/ik2/ik2_model.cpp:145-148 - the stopped path (done < R*W with ok) returns without writing draft_meta for
  the rows that did run, leaving their convs ahead of their window. Unreachable today (hosted_window either completes
  every row or fails with err, src/ik2/ik2_main.cu:18060-18089 - it has no mid-call stop), but if a stop is ever added
  there, the ran rows' meta must be written before returning stopped.
- src/ik2/ik2_host.hpp:83 - window()'s comment says "done: the rows written" but done counts tokens
  (c.done += R.n, src/ik2/ik2_main.cu:18079); forward()'s comment says "the tokens written".
- INFO: SAGUARO_IK2_PFX_WIN=1 (off by default, src/ik2/ik2_main.cu:10298-10301) becomes reachable on the host with
  this change - its guard `M.V[0].rec_old[0] && M.V[0].rec_x[0]` was false there before, records never being
  allocated. Defaults are unchanged and the path runs its windows back to back with no rollback, so there is no
  stale-records hazard; noted only because a dormant path's reachability moved.

## Verification run here (builds and CPU tests only - no GPU used)

- CPU tests, one at a time, from a fresh incremental build at HEAD (scratch/build-cpu):
  ik2_host_test "311 checks, 0 failed"; ik2_store_test "29 checks, 0 failed"; ik2_hosted_call_test "15 checks, 0 failed"
  - all three match the report's numbers.
- Fail-without-change: the coder's proof file (scratch/hosttest_proof.txt) ends "ik2_host_test: 311 checks, 200 failed"
  with the rec-extraction removed from models/ik2/ik2_state.cpp; the restored state re-verified above. The new
  part/record/position checks are not vacuous.
- CUDA build of the changed targets (nvcc /usr/local/cuda-13.1/bin/nvcc, -j6, nice -n 10, scratch/build-cuda):
  ik2_engine (the changed SAGUARO_IK2_HOSTED block of src/ik2/ik2_main.cu), ik2_model (the changed family files,
  IK2_MODEL_ENGINE=1 so run_window's engine branch compiles) and saguaro-ik2 (the old program - confirms it is
  unchanged and still builds): all clean, only pre-existing warnings.
- HIP: -fsyntax-only through compile_commands.json on the one branch-changed GPU file, src/ik2/ik2_main.cu (the
  ik2_engine entry with SAGUARO_IK2_HOSTED), configured once with tools/hip_syntax_check.py for gfx1201
  (scratch/hip-ik2): "compiles clean". The full 668-file sweep was not run (the integration runs it once). The
  other changed files are CPU C++ (models/ik2/*.cpp/.hpp, the two tests) with no HIP part - they need no HIP check.
- GPU tests left to the manager (none run here, per the no-GPU rule): the plan's card runs once steps 2/3 land -
  the T4-first model-host drafting run (drafts on vs off, greedy same tokens, two chats, a chat parked in mid-answer,
  experts in RAM) - and the existing engine-side card harnesses tools/ik2/t4_check.sh and ik2_card_test
  (models/ik2/CMakeLists.txt:35-39, "a card check, run by hand").

## BLOCKED

No BLOCKED.md: every FIX-FIRST ground above is fixable by the coder inside this worktree. Steps 2 and 3 are coding
tasks whose files and tools all exist here (include/saguaro/spec/suffix_drafter.hpp, src/ik2/ik2_draft.cu,
models/qfn/qfn_lookup.hpp as the precedent, runtime/sched/src/host_loop.cpp's refusal path), the DraftKind question
is the plan's own "decide, write the reason, finish" delegation, and the card-test commands follow once a drafter
exists. Nothing here needs a manager action, a missing tool or file, or a scope decision.