# REVIEW-RESULT - ik2-joined-144 (review of git diff 9e92f84f05..HEAD)

MERGE-WITH-NITS

The five plan items are done and committed, each answered with file:line as the plan binds; the two code fixes
(item 1's window gate + token-path fallback, item 4's drafting translation) are correct and tested where CPU tests
can reach them, the extra stale-verify-window bug the reading found is fixed on both halves with fail-before proofs,
the feature OFF is unchanged (every new path gated on a window being open or on `g_fast || g_off_dynamic`;
`HOST_DEFAULT` stays False, serve/families/ik2.py:24; every ik2_main.cu change inside the hosted call path, the old
program untouched), no generated file touched (serve/qfn_engine.py absent from the diff), no locks/threads/stdout
interleaving in the new code (the engine additions run on the engine's call thread, one stream, nothing prints), no
secrets, no paths outside the repo in code (the doc's one absolute path is the harness's own venv python), D-069
clean, no test weakened (the two changed refusals in serve/test_ik2_host.py's `test_what_the_host_does_not_run_is_named`
are the plan's item 4 itself - translated now, covered by the new `test_drafting_goes_as_the_host_asks_it`). I re-ran
everything CPU-only here: the numbers all match the report. Three nits, none FIX-FIRST; two of them are about the
report's/comment's claim to reproduce "the engine's own gate" exactly, which it does not.

## Findings by severity

### Medium (pre-existing, outside the plan's scope - not FIX-FIRST)

M1. `hosted_window`'s new gate omits `g_block`, which the gates it cites also carry. src/ik2/ik2_main.cu:18562
(`const bool block = g_fast || g_off_dynamic;`) vs the engine's own use_block at ik2_main.cu:17837
(`(g_fast || g_off_dynamic) && g_block && !need_logits`) and :10359 (`... && g_block && g_block_exact && ...`).
`g_block` is false for SAGUARO_IK2_BLOCK=0 (ik2_main.cu:12687), when the load finds the window would change the
answers under non-default `SAGUARO_IK2_EXPERT_MMA_SPLIT`/`_DOWN` (ik2_main.cu:12691-12696 - "the verify window would
then change the answers"), and on a sub-sm_70 card without the Pascal block kernels (ik2_main.cu:12734). In those
shapes a hosted verify window still runs `fast_block` (ik2_main.cu:18575) where the engine's own spec path would run
`forward()`. Why this is not FIX-FIRST: pre-existing (before this branch `hosted_window` ran `fast_block` ungated -
the branch strictly narrows it), the plan's item 1 asked about the drive shape (answered and fixed), the reachable
triggers are hidden tuning env vars or a card class the load refuses anyway (Ampere-or-newer, ik2_main.cu's own
header line), and the default shapes are byte-identical. But the comment at ik2_main.cu:18548-18549 and the report's
"the engine's own gate - `g_fast || g_off_dynamic` - (:10359, :17837)" (REPORT:33-34) overstate what the gate
reproduces; a follow-up should either add `g_block` to the gate or correct the claim.

### Nits

N1. docs/design/IK2-ON-HOST.md:253-254 cites "the sm_70-class refusal, ik2_main.cu:12680" - the block-path's
sm-class gating is ik2_main.cu:12734-12746; :12680 is the `--drafting auto` measurement comment. Cosmetic.

N2. REPORT-ik2-joined-144.md is committed with -f against ref/RULES.md's 12-28 line (REPORT-*.md normally not
committed) - disclosed by the report itself (known gap 7), following the mm3-dspark precedent (38f1e8d3d2 N1): a
manager action to `git rm --cached` it at merge, as with REPORT-mm3-dspark-144.md.

### Observations (no action)

- `run()`'s engine-error return (models/ik2/ik2_model.cpp:141) skips the `clear_window_meta` loop (:145), leaving a
  stale `draft_meta` - harmless: a failed hosted call leaves the engine's tables unknown and the process must be
  restarted (src/ik2/ik2_hosted_call.hpp's contract), and the stop path (`done < k*n`) breaks and clears.
- `hosted_rollback` (src/ik2/ik2_main.cu:18417-18431) skips null recs per visit ("a conversation without the
  records: nothing to undo") - right for the older layouts `window_meta` tolerates; `window_open(0, n, 0)` after a
  pos-0 window rolls back through a zero `rec_old`, the same zeros `hosted_clear_convs` wrote - benign.
- The report's citations spot-checked and holding: hosted_drop_all (ik2_main.cu:18104, called at :18210, :18300),
  g_bgraph (:7822, captured at :8674, unreachable under the forced `g_graph = false`), drive's `g_off_want = false`
  (:13001-13002) and `g_off_dynamic` (:13014-13015), `tab_blob` allocations (:14739-14742, :15314-15317), the old
  program's load clearing the draft path (ik2_main.cu:12323-12324), NemoChonk's rollback-and-clear
  (models/nemochonk/model/nc_model.cpp:1164-1170, :1215-1216), the host's drafter ask (runtime/sched/src/host_loop.cpp:174-176),
  the near-end trim (host_loop.cpp:1845-1847), the draft line (host_loop.cpp:2325), `gives_way`
  (app/model_host/host_main.cpp:535), the mtp probe (host_main.cpp:839-843), draft default 0 (host_main.cpp:101, :861),
  the family's drafters and tp2 bind (models/ik2/ik2_model.cpp:23-25, :36-39, :297-303), the `mtp_pack`/`draft`
  config keys (serve/model_host.py:57-58, :76).
- The doc's card-test list matches the programs' real CLIs: `ik2_card_test` takes every flag the list uses
  (--pack/--tokens/--gen/--chats/--slots/--max-context/--give/--ram-grant, models/ik2/tests/ik2_card_test.cpp:41-59)
  and prints the `generated:` / `free now ... first figure ...` lines it expects (ik2_card_test.cpp:186, :212);
  the targets exist (models/ik2/CMakeLists.txt:40, CMakeLists.txt:2270, :2280) and tools/ik2/t4_check.sh is there.
- Fail-before artifacts present (scratch/failbefore, scratch/fb2, scratch/fb3) and the base files carry no
  `window_open` / `window_meta` and do raise "the model host does not draft yet" (verified against 9e92f84f05).

## What I re-ran myself (CPU/compile only - no GPU binary, no engine, no nvidia-smi load)

- CUDA: `cmake --build scratch/build-cuda -j6 --target ik2_engine ik2_model saguaro-ik2` at HEAD (existing cache:
  nvcc /usr/local/cuda-13.1/bin/nvcc, sm_75, MAYA_ENABLE_CUDA=ON, SAGUARO_HOST_IK2=ON) - rc 0, 0 errors, only the
  pre-existing #177-D / #128-D warnings (scratch/review_cuda_build.log). `ik2_engine` carries SAGUARO_IK2_HOSTED=1
  (CMakeLists.txt:2262), so the changed hosted code compiled.
- HIP: `scratch/hip_check.py --reuse` (the one-time configure's 753-entry database: rocm-7.1-syntax +
  llama.cpp-3cf03257, gfx1201 - scratch/hip-syntax/configure.log checked) - `src/ik2/ik2_main.cu` as-is OK and with
  -DSAGUARO_IK2_HOSTED=1 OK on every database entry, `models/ik2/ik2_model.cpp` OK (its entry carries
  -DIK2_MODEL_ENGINE=1, so the changed `run()` is covered); rc 0 (scratch/review_hip_check.log). The tool's 668-file
  sweep was NOT run (the integration runs it once). **No HIP part**: models/ik2/tests/ik2_host_test.cpp,
  models/ik2/tests/ik2_hosted_call_test.cpp (CPU-only tests, no database entries), serve/families/ik2.py,
  serve/test_ik2_host.py, docs/design/IK2-ON-HOST.md.
- CPU tests, one at a time, all matching the report's figures: `ik2_host_test` 352 checks / 0 failed;
  `ik2_hosted_call_test` 18 / 0; `ik2_store_test` 29 / 0; `ik2_lookup_test` 126 / 0; `serve.test_ik2_host` 10 tests
  OK; `tools/check_env_ban.py` clean (3200 reads, all in the allowlist); `serve.test_legacy_env_warn` +
  `tools.test_settings_doc` 23 tests OK. (The four C++ binaries rebuilt first from HEAD, rc 0.)

## Plan conformance

| # | Plan item (PLAN-ik2-joined-144.md) | Status |
|---|---|---|
| 1 | hosted_window + fast_block under SAGUARO_IK2_HOST_DRIVE: answered (neither - a null table; the drive's miss path does not serve it) and fixed (the engine's own gate + the token-path fallback) | done - 61082e65c8 (with M1's note: the gate stops short of `g_block`, pre-existing) |
| 2 | hosted_window after a give/take: answered (nothing to fix - hosted_drop_all, g_bgraph never captured, host_recs, off_tables rebuild) | done - answered in REPORT-ik2-joined-144.md:41-51, citations verified |
| 3 | DSpark drafter's memory and the verify window's buffers; may the give-way take the drafter's experts: answered (booked once either way, DRAFT-3; the give-way cannot) | done - answered in REPORT-ik2-joined-144.md:53-70, ik2_spec.hpp:30-33/:157-171/:275-278/:310-325 verified |
| 4 | serve/families/ik2.py: translate --drafting/--draft/--spec, refuse only what the host does not do; the old program's default stays | done - 6f8b182fbd, serve/families/ik2.py:197-243, tested (serve/test_ik2_host.py's new test, fail-before shown) |
| 5 | docs/design/IK2-ON-HOST.md: every unit's state + ONE ordered card-test list (one T4 first) with commands and expected results | done - 4c3bf201b6; the list's commands/flags/outputs checked against the real programs (above); the never-written REPORT-ik2-server-144.md disclosed and reconstructed from unit 9's commits |
| - | "Commit per step, REPORT-ik2-joined-144.md: answers, done / not done (honest), known gaps" | done - per-step commits 61082e65c8 / 378ce1c36c / 6f8b182fbd / 4c3bf201b6, the report at 4d8b2df43b (-f, its own gap 7 discloses it) |
| - | "CPU build and tests, CUDA + HIP compile of the changed files; NO card, no model start" | done and re-verified here (above); the card list is left to the manager |
| - | "The old program keeps working unchanged and stays the default" + quote how nemochonk does it | done - HOST_DEFAULT False (serve/families/ik2.py:24), every engine change inside the hosted path; the NemoChonk quotes (nc_model.cpp:1164-1170, :1215-1216) verified line for line |
| + | (beyond the plan) the stale-verify-window rollback fix, both halves, each with a test that fails without it | done - 61082e65c8 (window_open, hosted_rollback on every path) + 378ce1c36c (run() reads/clears draft_meta); CPU tests at both halves, fail-before proofs present; the end-to-end interleave needs the card (the report's gap 5, honest) |

No required item missing or deferred; no test changed from "answered" to refused or weakened.

Rules checked: D-069 (no new card-product-name decision - the T4 mentions are the plan's own ordered-list
requirement and a quoted historical figure; no code gates on a product name); SPEC-saguaro.md absent in this
worktree (verified - no plans/ tree), so "none touched" for it; ref/RULES.md 12-28 noted (N2). tools/review_lint.py: OK.

## GPU tests left to the manager (I ran none - no card)

The ONE ordered list, docs/design/IK2-ON-HOST.md "The card tests, in order (one T4 first)" - ten steps with
commands and expected results. The two that are the first exercise of this job's fixes: step 5 (drive ON forces the
cache path, so every verify window runs through the new token-path fallback - M1's shapes should be watched there)
and step 7's two-chats case (a width-1 step between two windows - the rollback and the window clear, end to end).
Then steps 8-10 (DSpark, the pair, the server unit) and `HOST_DEFAULT` flips last, per the doc.

REVIEW-RESULT.md the only file written and committed (named-path add); no code edited, no GPU test binary run, no
engine, no nvidia-smi load; worktree-contained (the brief's own toolchain paths for the HIP database excepted),
scratch/ for every log; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; tests one at
a time, the plan's and the report's own; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing
pushed (the manager's job).