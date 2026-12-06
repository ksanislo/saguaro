# REVIEW-RESULT - bl2: GLM reads beside answers under --kv-streaming ON by default (step 2 of 2)

Verdict: **MERGE-WITH-NITS** - no blocking finding. The diff `22172e69d..HEAD` (the bl1 merge `164ea1241` + the four
bl2 commits + the report commit) audited against PLAN-bl2 and REPORT-bl2 (and REPORT-bl1, in the tree via the
merge). The bl2 code is small and correct: the default flip is a one-line gate change with the default in the
engine (the house rule), the chunk knob parses exactly like its unstreamed twin, the start-line figure is written
and read on one thread, and the step-4 conditional is genuinely false on this tree. Five nits and three
observations below; the GPU bar (the card batch, the selftest, the opt-out A/B, HIP) stands with the manager.

## Findings

### Nits

1. **No test pins the new default.** The plan's "the bl1 unit test updated for the new default" landed as a
   comment-only change: `tests/glm_beside_stream_test.cpp:22-41` checks the parameterised pure rule
   (`include/maya/core/glm_beside_stream.hpp:22-31`), which holds whatever the default, and the gate's default
   itself (`include/maya/core/glm_model.hpp:1302`, `env_flag("SAGUARO_GLM_BESIDE_STREAM", true)`) is asserted
   nowhere in the tree - a future flip back to `false` would pass every test here. The behavioural net is the
   manager's opt-out A/B (REPORT item 3), which does exercise it on a card. Accepted as-is (the plan's own test
   list asks no more); noted so the default's only guard is the card batch.
2. **The start line's `(chunks of C)` is the planned chunk, not the run one.** `pf_beside_chunk_` records Tmax
   after the cap (`src/core/glm_prefill.cu:4529`); the equal-chunk cut (`:4536`) and the layout-fit loop
   (`:4584-4585`) can still shrink what each chunk actually runs at, and the per-chunk stage line
   (`src/core/glm_prefill.cu:4374`) shows the real sizes. Disclosed in the report (open question 6); the plan
   asks for "the chosen chunk" and the cap is what the env sets, so this matches the plan - noted only so the
   card batch's sweep (e) reads the stage line, not just the start line.
3. **Missing trailing newlines** at `include/maya/core/glm_beside_stream.hpp:32` and
   `tests/glm_beside_stream_test.cpp:45` (both from bl1, arrived via the merge).
4. **Stale line citations in an edited cell.** `docs/FEATURES.md:442`'s GLM cell keeps the a4 audit's
   `src/program/generate.cpp:1257-1264`, `:2863+` although bl2 edited that cell; the gate call is now at
   `src/program/generate.cpp:3998` and the Reader block at `:2926+` (the report's open question 5 documents the
   drift). Pre-existing citations, not introduced here - left for a docs pass.
5. **Report wording:** "generate.cpp's missing-field-initializer pair" - the build log carries three instances
   (`scratch/build-step2.log:38-45`, i.e. `src/program/generate.cpp:1607/1683/1740`), all pre-existing and
   untouched by the diff. Trivial.

### Observations

1. **The start-line suffix appears with the feature OFF too.** `src/program/generate.cpp:4016` appends
   `(chunks of %d)` on every beside read, including unstreamed models with `SAGUARO_GLM_BESIDE_STREAM=0` (where
   the cap is the unchanged `SAGUARO_GLM_PREFILL_BESIDE`, `src/core/glm_prefill.cu:4527-4528`). The plan's step 2
   asks for the log unconditionally ("log the chosen chunk once in the read's start line"), so this is per plan -
   but it is the one place the feature-off path is not byte-identical to before (log text only; engine behaviour
   is unchanged, below).
2. **The plan says "never commit REPORT/PLAN" (PLAN-bl2:15); REPORT-bl2 is committed** (`811ed73b2`). This
   follows the demonstrated house way: bl1's report is tracked the same way (`ae050d7c3`, in history via the
   merge) and the dev-side REVIEW-RESULT.md commits force-add past the same shared exclude (`2c6c83b47`,
   `906803304`); PLAN-bl2 stays excluded and uncommitted (shared exclude line 500), and the four step commits
   (`e9a2e32ee`, `12af2b22e`, `407d43640`, plus the merge) carry no REPORT/PLAN files. Left for the manager to
   rule on; not a code issue.
3. **Step 4's conditional is false, verified.** The READY print carries only `stop pause multi=`
   (`src/program/generate.cpp:5122-5123`, wire-contract comment `:5117-5121`); the server's READY parser reads
   those words plus `keepread` (`serve/server.py:1738-1760`); `capabilities()` has no beside key
   (`serve/server.py:4002-4010`, carried at /health `:9294`); the INFO facts line carries no beside figure
   (`src/program/generate.cpp:1170-1180`). Nothing to make true; no wire-contract change needed.

## Checks performed (file:line)

- **Correctness.** The gate reads the switch once via a thread-safe magic static (C++20, `CMakeLists.txt:31`) at
  `include/maya/core/glm_model.hpp:1301-1306`; `beside_part_ok(!streamed, beside)` reduces to the old
  `kv_ != nullptr -> false` for streamed parts and to `true` for unstreamed ones - identical for every case but
  the streamed part with the switch on, which is the feature. The chunk knob parses like its twin
  (`src/core/glm_prefill.cu:4513-4522`: `max(0, atoi/64*64)`, unset = 1024, `0` = the full chunk) and the
  streamed detection (`:4523-4528`, any part's `kv_`) matches the gate's walk (`glm_model.hpp:1303-1305`), so a
  read the gate admits takes the cap the docs describe. `pf_beside_chunk_` is written on the caller's thread in
  `prefill_begin` (`glm_prefill.cu:4529`, before the View fill), `reader_start` calls `prefill_begin` on the
  caller thread (`src/program/generate.cpp:3598`) and spawns the reader after (`:3622`), and the start line
  prints right after a successful `reader_start` (`:4012-4017`) - one thread, no race, no stale value on a
  failed begin (the line prints only on success; a later success rewrites it). The segment re-read
  (`src/program/generate.cpp:3685`) re-derives the same figure and prints no second line, so "said once per
  read" holds. Format specifiers match (`%d` for the int chunk, `%zu` for the sizes).
- **Feature OFF unchanged.** With `SAGUARO_GLM_BESIDE_STREAM=0` the gate refuses a streamed model's background
  read exactly as before bl1/bl2 (`glm_model.hpp:1303-1304`), so streamed models never reach the new cap
  (`glm_prefill.cu:4527` is unreachable for them); unstreamed reads keep `SAGUARO_GLM_PREFILL_BESIDE`
  (`:4527-4528`); foreground reads see `V.kv == kv_` (`glm_prefill.cu:4555`) so every switched prompt-path use
  reads the same stream as before; the load's pricing falls back to `kv_` (`pf_kv`, `glm_prefill.cu:1640-1642`);
  the `seq_release` guard is lock-free and inert once `prefill_finish` clears the View
  (`src/core/glm_multi.cu:1001-1003`, `glm_prefill.cu:1646-1648`). The only visible difference is observation 1.
- **Locks / threads / stdout.** No new locks; `pf_hold_seq` and the `seq_release` guard take none
  (`glm_prefill.cu:1646-1648`, `glm_multi.cu:1001-1003`), so no nested acquire. The View's `kv` is captured on
  the caller's thread before the reader spawns (`glm_prefill.cu:4555`), every failure path resets every part's
  View (`:4544`, `:4566`, `:4572`), and `prefill_finish` clears it after the join - the reader thread only ever
  reads it. One `fprintf(stderr)` per read; the `PP` stdout lines are untouched - no new interleaving surface.
- **Generated files.** `serve/qfn_engine.py` and `serve/server.py` are absent from the diff (empty
  `git diff 22172e69d..HEAD -- serve/`); nothing under `serve/` or `engines/` changed, so no re-extraction was
  due. The new test target is registered in the mm3 pattern under `MAYA_BUILD_TESTS` (`CMakeLists.txt:428-432`).
- **Tests that exercise the change.** Re-run here, one at a time, CPU-only, all green and at the report's exact
  counts: `ctest --test-dir build-bl2 -R glm_beside_stream_test` 1/1 (scratch/review-ctest.log; the target
  rebuilt clean first); `python3 -m pytest serve -k beside` cannot run - pytest is absent from both the system
  python3 and `/opt/llm/saguaro/.venv` (verified) - so the plan's command ran as the CI's unittest equivalents
  (`serve/test_read_rate_per_second.py`'s `DecodeBesideARead`: 1 OK, scratch/review-serve-beside1.log;
  `serve/test_turn_metrics.py`, whole module: 14 OK, scratch/review-serve-beside2.log). The report's own logs
  (`scratch/ctest-step1.log`, `test_serve_beside*.log`, `test_settings_doc-step3.log`, `hip_compat-step*.log`,
  `build-step2.log` ending "Built target maya") agree with every claim checked. Note nit 1: neither test pins
  the default flip itself - the card batch is its guard.
- **The merge is clean.** `164ea1241`'s diff against its dev parent is exactly bl1's nine files (+328/-25), and
  the merge result carries both sides: dx1's SETTINGS.md additions are present (`docs/SETTINGS.md:529`) and so
  are bl1/bl2's (`docs/SETTINGS.md:140-143`, `CMakeLists.txt:430-432`).
- **House rule.** The default lives in the engine (`glm_model.hpp:1302`); a repo-wide grep finds no setup config
  setting `SAGUARO_GLM_BESIDE_STREAM` - the only readers are the gate and the chunk knob, the rest docs/comments.
- **Hygiene.** No out-of-repo paths or secrets in the code diff (scanned); no attribution lines on any of the
  six commits in the range (no Co-Authored-By / Claude-Session / Assisted-by trailers or body lines).

## GPU tests left to the manager (none run here)

1. `glm_model_test --selftest` (`build-bl2/glm_model_test`, from the repo root) - stays green (bl1's bar).
2. The plan's card batch: mangonel 4xT4 clock-locked (GLM-5.3-Flash-Maya-L-IQ3_S stock config, own port, own
   var/sessions-test) and mortar 9070 XT (Maya-S-v2, mortar protocol). One chat decoding a long answer, then a
   64K prompt: (a) the decoding chat's tok/s during the read (today ~0 with the switch off), (b) the read's time
   vs a foreground read, (c) greedy: the read conversation's first 64 tokens identical / within the KL floor vs
   the same read alone, (d) a save + restore of the read conversation afterwards, (e)
   `SAGUARO_GLM_PREFILL_BESIDE_STREAM` 512/1024/2048 - the start line's `(chunks of C)` confirms each, and the
   per-chunk stage line (`glm_prefill.cu:4374`) shows the run size (nit 2). Ship if (a) > 0 with (b) within
   ~15 %.
3. The opt-out A/B: `SAGUARO_GLM_BESIDE_STREAM=0` behaves as before this work (bl1's switch-off bar; also the
   only behavioural guard on the default itself - nit 1).
4. HIP: the real gfx1201 build and `python3 tools/hip_syntax_check.py` on the touched files
   (`src/core/glm_prefill.cu`, `src/core/glm_multi.cu`, `include/maya/core/glm_model.hpp`,
   `src/program/generate.cpp`) - needs ROCm's clang++, not on this host.

REVIEW-RESULT.md force-added past the shared info/exclude, the house way