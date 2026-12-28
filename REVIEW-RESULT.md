# REVIEW-RESULT-glm-draft-batch-144

Verdict: MERGE-WITH-NITS

Reviewed `git diff 0a55585aef..HEAD` (five commits: f633ff95bb, 2eab54cd42, 3b3fa9b87f, 0bb3d80c7c,
5eeda6082d) against PLAN-glm-draft-batch-144.md and REPORT-glm-draft-batch-144.md. Every plan item
is done and committed; the feature-OFF paths are unchanged; the report is honest. Two nits for the
manager (both switch-ON-only, both degrade gracefully) and one disclosure, below.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 +
the 12-28 rules and D-069 checked instead.

## Plan conformance

| PLAN item | state | where |
|---|---|---|
| 1. one engine call drafts all rows of the step, W launches; a row that cannot draft sits out without holding the others | done | rule: src/core/glm_draft_batch.hpp (plan_draft_batch :85, draft_want :78, group_depth/group_steps/drafts_step :125-141), commit f633ff95bb; engine: host_draft_batch_run src/core/glm_host.cu:1194, dispatched from host_draft_run :1431 after every out.n is zeroed :1428, commit 2eab54cd42. A row whose regions will not open sits out of its group (:1254-1261); the groups are cut over the rows that draft, never over the requests (glm_draft_batch.hpp:114-119) |
| 2. a call that cannot run at all: no drafts that step, never a failed request | done | glm_host.cu:1399-1402 zeroes every out.n and returns false; GlmDrafter::propose turns it into Status::fail (models/glm/glm_model.cpp:141) and the host loop decodes without drafts (runtime/sched/src/host_loop.cpp:1909 "the drafter refused this step ... decoding without drafts") - verified end to end here. Commit 2eab54cd42 |
| 3. the images' rows (glm-pictures-144's known gap 2) | done | mtpw_cache_rows gains no_img (include/saguaro/core/glm_model.hpp:1355-1362, src/core/glm_mtp_rows.cu:859-895); the host's batch fill passes kHostDraftFillSkipsImageRows (glm_draft_batch.hpp:42, glm_host.cu:1310-1312). The old program's call site keeps the default false (glm_mtp_rows.cu:1070) and the serial host path too (glm_host.cu:1489) - both unchanged. Commit 2eab54cd42 |
| 4. a width-1 step after a partly refused window rolls every recurrent state back | done | HostMark::win (glm_host.cu:27-28); host_win_rollback :260-269; the rule win_step (glm_draft_batch.hpp:149-151); host_window writes {magic, r.pos, r.pos} gated (:1049-1063); cleared at host_win_commit :1151, host_unbind :336, host_begin's P.now :482; the three gated undo sites: host_bind_part :288-294, host_begin's synchronous mark read with a poisoned mark on a failed read :484-494, host_win_issue at this very anchor before rec_bak is taken :882-897. The shape is IK2's (docs/design/IK2-ON-HOST.md). Commit 3b3fa9b87f |
| behind its own switch, OFF until measured | done | SAGUARO_GLM_HOST_DRAFT_BATCH read once through maya::platform::env_switch_value(std::getenv(...)) (glm_host.cu:39; env_switch.hpp: unset/empty/0/false/off/no = off, so the default is OFF); config/env_reads_allow.txt:1206 (sorted, real TAB); serve/env_switches.py regenerated; the load line names the switch when on (glm_host.cu:781-791). Not read by serve/ or saguaro.py (verified), so no docs/SETTINGS.md row - correct per RULES 12-28 |
| tests on the CPU, one that fails without the change | done | models/glm/tests/glm_draft_batch_test.cpp (new target, models/glm/CMakeLists.txt:43-50) pins every sit-out rule, the clamps, the grouping (5 rows / 2 slots -> 0,0,1,1,1 in 3 groups), the sit-outs taking no group, the fill rule and win_step. Ran it here: 75 checks, 0 failed. The coder's fail-before (three ways for the rule, one for win_step) is documented in the report with the artifacts in scratch/ (glm_draft_batch.hpp.fb/.orig) |
| commit per step; state in GLM-ON-HOST.md; REPORT honest | done | five commits, one per step plus the HIP-driven fix (0bb3d80c7c) and the state+report (5eeda6082d); docs/design/GLM-ON-HOST.md's State paragraph, the MTP table row, the join's first finding rewritten as done and card test 9; the report's done / not done / known gaps / exact card commands all check out against the tree |
| Ken's binding: a REAL port; the old program's loop never called or wrapped, keeps working unchanged, stays the default | done | mtpw_draft_queue / mtpw_draft_rows (glm_mtp_rows.cu:1005, :962) are not called or wrapped; their only change is the no_img parameter with default false; host_draft_run's serial chain is the default and byte-identical (the diff adds only the dispatch at :1429-1431) |
| the plan's constraint: CPU build and tests, CUDA + HIP compile of the changed files, NO card, no model start | done | held by the coder and re-run by me below; no GPU test binary, engine or nvidia-smi load ran here |

No required item is missing or deferred. No test was changed from answered to refused; the only test
change is the new module.

## What I ran here (no GPU)

- **CUDA**: `cmake --build scratch/cuda --target maya_engine -j6` (nvcc 13.1, sm_75 - the database's own
  command; maya_engine is the target that compiles both changed .cu files): rc 0, and after touching
  glm_host.cu and glm_mtp_rows.cu a rebuild of exactly those two objects: **zero warnings**
  (scratch/review_cuda_build.log). The pre-existing glm_fast_path.cu warnings are in an untouched file.
- **HIP**: tools/hip_syntax_check.py's own configure (ROCm 7.1 syntax toolchain, the pinned ggml,
  gfx1201) then `-fsyntax-only` over **only the two changed files** - never the 668-file sweep (the
  integration runs that once): both **OK** (scratch/hip-syntax). The changed headers
  (glm_draft_batch.hpp, glm_model.hpp) are covered through the two .cu includes. This is the pass that
  caught commit 2's fprintf `%s` UB, fixed in 0bb3d80c7c - verified fixed here (glm_host.cu clean).
- **CPU** (scratch/build rebuilt, rc 0): glm_draft_batch_test 75/0, glm_draft_test 38/0,
  glm_host_pack_test 89/0, glm_kvwindow_test 39/0, glm_spec_test ok, glm_mem_route_test ok - one at a
  time, all matching the report's figures. serve/test_legacy_env_warn 18 OK, tools/test_settings_doc
  5 OK (the venv python - the system python3 has no jinja2). tools/check_env_ban.py: 3205 reads, all
  in the allowlist, rc 0; tools/gen_env_switch_table.py --check rc 0.
- **GPU tests left to the manager** (the report's exact commands, one T4 first then scale): build
  `saguaro-model` with the family (SAGUARO_HOST_GLM=ON, -j6), then the on == off runs (commands 1-5 in
  REPORT-glm-draft-batch-144.md and docs/design/GLM-ON-HOST.md's card test 9): identical output with
  and without SAGUARO_GLM_HOST_DRAFT_BATCH, the load line's groups' note when on, the shorter draft
  phase on several cards with several chats, unit 4's four invariants with the switch on, and the
  pictures' gap-2 shape (an image chat and an interleaved text chat drafting together). The switch
  stays OFF until a card measures it - by design.

## Correctness review

- **Feature OFF byte-identical**: the serial chain in host_draft_run is untouched (only the dispatch
  line added); mtpw_cache_rows' no_img defaults false and both old call sites keep it; host_window
  writes no mark and nothing rolls back when off; host_draft_alloc books the pinned buffers at one row
  when off (glm_host.cu:768) and the load line's second %s is empty when off, so the printed line is
  identical. One disclosure, not a finding: HostMark grew 16 -> 24 bytes, so the switch-OFF mark
  writes (host_win_commit :1148-1152, host_unbind :333-338, host_begin :480-482, host_settle :565)
  write 24 bytes where they wrote 16 - inside the fixed part's existing 64-byte kHostMarkBytes region
  (glm_model.hpp:155), every read and write uses sizeof(HostMark), stands_at reads only magic/pos
  (glm_host.cu:46-51), and the report books the growth. Semantics unchanged.
- **Buffer bounds**: nr <= slots = hd_slots_ <= host_rows_ <= rows_max() <= kMaxMvNt = 16
  (glm_rows.cu:76, glm_mtp_rows.cu:108-113, glm_fast.hpp:50), so idx/rw[kMaxMvNt], F->mtp_tok's 16
  ids (glm_fast_path.cu:1695-1696) and the pinned hd_cemb / hd_demb_h (booked at hd_slots_ rows with
  the switch on, glm_host.cu:765-779) all hold. The plan's slot vs the engine's row index (a sat-out
  row gives its slot away, :1271-1272) is handled: out.tokens is written at who[slot]*stride + j with
  j < want <= stride (:1392).
- **The chain's ordering**: the pinned hd_demb_h row is rewritten only after the step before it was
  waited for (:1334-1338), one wait a step (:1383-1387), the mtpw_cache_rows fills and the hd_dh
  copies ride the same stream in order. rows_dsa takes every row's run as its own because each row
  carries a distinct seq (:1278-1280; glm_rows.cu:585-587 compares seqs, never indexes by them -
  verified; the seq_[]-indexed uses at glm_rows.cu:992-996 are in multi_rows, not on this path).
- **Item 4's rollback**: idempotent (rec_bak is the pre-window states; copying them back twice is a
  no-op the second time), one async D2D a layer, on the conversation's own stream; host_begin's
  synchronous read decides before the step's layers are queued, and a failed read poisons the mark so
  host_settle refuses the step as a garbage async read would. The report's "defence in depth" claim
  (no live path leaves a window uncommitted while the conversation is served) matches what I read.
- **Locks / threads / stdout**: no new locks, nothing nested; host_draft_batch_on()'s static local is
  a C++11 magic static (thread-safe init); the only new output is one stderr note a call (:1255-1259,
  gated by `told`) - no stdout interleaving. The single-thread host-loop contract is unchanged.
- **Generated files**: serve/env_switches.py only via tools/gen_env_switch_table.py (--check rc 0);
  serve/qfn_engine.py untouched (not in the diff).
- **No paths outside the repo, no secrets** in the committed files; the toolchain paths appear only in
  the report's own words (the brief's paths) and untracked scratch/.
- **D-069**: no decision by a card's product name anywhere in the diff - the load line names the
  switch, not a card.

## Findings

### Medium (the manager's decision, not FIX-FIRST - the switch is OFF by default)

1. **host_draft_batch_run never sets the part's device before it creates the event**
   (src/core/glm_host.cu:1232-1233; the serial path sets it at :1432). On a split engine (this != L)
   with the switch on, cudaEventCreateWithFlags makes the event on the caller's current device (the
   head's) and cudaEventRecord on L's stream can fail there - wait_event then fails, the call fails,
   and every request's drafts for the step go to zero (:1399-1402). That degrades gracefully (the
   host loop decodes without drafts, host_loop.cpp:1909 - no request ends), but batching would be
   silently dead on every split layout, and the final cudaSetDevice(dev_) (:1406) restores the head's
   device, matching the serial path. One cudaSetDevice(L->dev_) before the event would close it.
   Known gap 2 already names split-with-drafts as inherited rough ground (the serial body reads the
   draft buffers off `this`, null on a split head), so this is the same territory - but the batch path
   is the first one that would actually run there, and it carries this gap of its own.

### Nits

2. **The group rows' `seq = r` (the row index) leaks into the routes' Turbo lookup**
   (src/core/glm_host.cu:1280 -> glm_rows.cu:739 row_seq_ / :757 route_tag_ -> glm_fast_path.cu:8527
   seq_turbo(route_seq(...))). If the conversation whose sequence index happens to equal r carries a
   live turbo_drop, a draft row of a different conversation runs the NextN layer with that drop. At
   mtp_il_ only t.drop takes effect (the disk and miss weights are forced to 0 there,
   glm_fast_path.cu:8533-8541), so the effect is performance-only - a different draft acceptance
   rate, the window still verifies and the output stays the trunk's greedy - and it needs turbo on
   and the switch on together. The serial path uses cur_seq_ (also not per-conversation) and the old
   program's mtpw_draft_rows uses the real seq (glm_mtp_rows.cu:971-973 via rows_bind). Worth a line
   in the report's known gaps when the switch is measured; the run-break is the rows' only hard
   requirement here (rows_dsa compares seqs), so any per-call-constant distinct-per-row value would
   do - e.g. a base offset the routes ignore - if the manager wants the leak gone.
3. **The report's Known gap 3 (the text[p0 + keep - 1] read at keep == 1)**: I checked the live
   accounting - text holds the tokens at 0 .. anchor - 1 (glm_host.cu:1485) and a valid record's
   anchor is p0 + keep, so at keep == 1 the read is text[p0] with p0 < anchor <= text_len: in range
   under the loop's accounting, as the report says. Latent and inherited (the serial body reads the
   same slot at :1498); the planner and the chain agree. No action beyond the report's note.

The report's other known gaps (1: the serial chain and the old program still read the image rows -
the plan's "unchanged and stays the default"; 2: the serial body's buffers off `this` on a split -
inherited from glm-draft-144; 4: item 4's corners; 5: no card run; 6: the fixed fprintf UB) are all
accurate as written.

## Review process

REVIEW-RESULT.md is the only file written and committed (named-path add, -f past the shared git dir's
exclude entry the way every prior review commits it - ref/RULES.md 12-28's "never committed into the
branch's tree" is why the -f and the single-file exclude entry exist); no code edited, no GPU test
binary run, no engine, no nvidia-smi load; worktree-contained (the brief's own toolchain paths for
the HIP configure excepted), scratch/ for every log; relative paths only; no cd, no git stash, no
pkill -f/pgrep -f; no sub-agents; test modules one at a time; no Co-Authored-By/Claude-Session/
Assisted-by lines; no git add -A; nothing pushed (the manager's job).