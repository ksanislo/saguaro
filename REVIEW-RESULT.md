MERGE-WITH-NITS

# REVIEW-RESULT-glm-joined-144

Review of `git diff 3632958984..HEAD` (72 files, 56 commits: the merges `6b081db9cf` (q1-int-144) and
`2cd665db09` (q1-glm-kvwindow-144), plus the branch's own `23304d5412` (item 4), `ead435e2fe` (item 2),
`b017b56b01` (item 6 + the item 1/3/5 readings) and `73c15ffe46` (REPORT)) against PLAN-glm-joined-144.md
and REPORT-glm-joined-144.md, per REVIEW-BRIEF.md. CPU only: no card, no engine, no model start, no GPU
test binary run; every build, test and check below ran here, under scratch/.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Drafts with the K/V window: does the verify window and the draft chain read and roll back the right cells? | done (b017b56b01; REPORT 73c15ffe46) - answered with file:line: the draft chain reads and rolls back its own cells correctly (src/core/glm_host.cu:185-198, :999-1054); the trunk attention's reads across the split are an inherited open gap of unit 5, recorded in docs/design/GLM-ON-HOST.md "What the host lacks" item 2 and card test #6 (expected to fail today). See MEDIUM-1. |
| 2 | The plan: drafter, window staging and tower each booked once, all on and all off | done (ead435e2fe) - card_demand verified (app/model_host/host_plan.hpp:135-188: the drafter's rows + the indexer's windowed part + the tower, each booked once either way) and pinned by 15 checks (models/glm/tests/glm_kvwindow_test.cpp:185-221, all-on and all-off); fail-before re-proven here: with the declaration reverted, 12 of 37 checks FAIL, exit 1 (scratch/fb). |
| 3 | A give-way while a drafted step runs | done (b017b56b01) - answered with file:line: safe under the single-threaded host-loop contract - the drafted step's syncs (src/core/glm_host.cu:947, :1213-1214) and the give-way's memory moves (runtime/conv/src/store.cpp:489, :503, :535, :2512) run only from the loop thread (runtime/sched/src/host_loop.cpp:376, :679); the caveat is recorded in the doc. |
| 4 | serve/families/glm.py: drafting, K/V window and picture settings translated, nothing refused that the host now does | done (23304d5412) - serve/families/glm.py:136-148 translates --kv-resident -> kv_window, --mtp -> mtp_pack, --spec N -> draft N-1; 3 new tests in serve/test_glm_host.py; fail-before verified against 23304d5412^ (the three settings were refused there, the new tests cannot pass). |
| 5 | Drafts per conversation, not batched: batch them as mtpw_draft_queue does, or say with numbers from the code why not | done (b017b56b01) - answered with numbers from the code, the plan's other allowed branch: the host's drafts run serially, one conversation at a time (src/core/glm_host.cu:1113 serial loop, :1183/:1190/:1196/:1206 single-row paths, :1214 per-step sync) versus the batched rows mtpw_draft_queue uses (src/core/glm_mtp_rows.cu:1011 n<=16, :1035 batched by default); the why-not is recorded in the doc and the REPORT. |
| 6 | docs/design/GLM-ON-HOST.md: the state of every unit and ONE ordered card test list with commands and expected results | done (b017b56b01) - "## Card tests (one ordered list; one T4 first, then scale)" at docs/design/GLM-ON-HOST.md:139: one ordered 8-step list, each step with its command and expected result; the joined state of every unit and the serve-side translation are in the same doc. |
| - | Preamble: FIRST merge saguaro/q1-int-144 | done (6b081db9cf). The plan assumed q1-int-144 would carry glm-kvwindow; it did not (5934d1d59b is not an ancestor of 5e96cb3acb), so q1-glm-kvwindow-144 was merged separately (2cd665db09) - the plan's intent, all three units joined before the six items, holds. See NIT-3. |
| - | Preamble: CPU build and tests, CUDA + HIP compile of the changed files; NO card, no model start | done here - see "What I ran"; the review ran no card command, no engine, no model start, no GPU test binary. |
| - | Preamble: commit per step; REPORT-glm-joined-144.md with answers, done / not done (honest), known gaps | done (23304d5412, ead435e2fe, b017b56b01; REPORT 73c15ffe46 - its "Not done" section is explicit). The REPORT is committed with -f against ref/RULES.md 12-28 per the plan naming it a deliverable and the branch precedent; NIT-4 routes that to the manager at merge. |
| - | Ken: a REAL port on the shared parts; the old program's loop is never called or wrapped, it keeps working unchanged and stays the default | done - DEFAULT_HOST = False (serve/families/glm.py:23), the old program serves a GLM config by default and its loop is never called or wrapped; serve/qfn_engine.py untouched in the range. |

## Findings

### MEDIUM-1 (manager decision before the GLM card gate; not FIX-FIRST) - the join activates the host's automatic K/V window for GLM, and with the inherited reads-across-split gap an auto-windowed long chat is served with wrong reads instead of being refused

- The join's kvwindow side declares the placed kv part `Tier::both` (models/glm/glm_pack.hpp:464) and no longer clears `caps.kv_host_tier` (the reset at :439 leaves it; models/glm/tests/glm_host_pack_test.cpp:144 now asserts it true), so the host's own auto-window rule now applies to GLM: `resolve_window` (app/model_host/host_main.cpp:601-640, `kAutoWindow = 32768` at :596, called from `fit_plan_open` at :704) takes a ~32768-cell window for a GLM config with `ctx > kAutoWindow` whose whole-context plan does not fit or fits only by pushing experts off - with no `--kv-window` given.
- Combined with the gap item 1's reading found (no kernel reads `dsa_lat_host_` / `host_split_` - recorded at src/core/glm_host.cu:216-217, declared at include/saguaro/core/glm_model.hpp:544-545, zero readers tree-wide, re-verified here by grep), an auto-windowed GLM chat whose context passes the window is served with wrong attention reads below split - silently wrong continuations. Before the join, GLM's long-context failure mode was the plan's refusal (kv_host_tier false -> "this family has no host tier", host_main.cpp:610-611; and host_main.cpp:966 fatals an explicit `--kv-window` without the tier).
- Why not FIX-FIRST: the gap is inherited, not join-introduced (src/core/glm_host.cu at HEAD is byte-identical to the glm-kvwindow tip a06e4d213f, which scoped the reads as its next step - verified: the diff is empty); fixing it is engine-kernel work that needs a card, which this plan forbids ("NO card, no model start"; "CPU build and tests"); the plan's item 1 is a question, answered with file:line, and the gap is honestly recorded (REPORT known gap 1 + open question 1; docs/design/GLM-ON-HOST.md "What the host lacks" item 2; card test #6 expected to fail today). Precedent: the ik2-joined review (5ccbe78226) passed a comparable inherited medium rather than FIX-FIRST.
- What the manager should decide before the GLM card gate: either prioritise the reads-across-split, or hold GLM's automatic window (keep `caps.kv_host_tier = false` in `describe_placed`, or gate `resolve_window` per family) until the reads are implemented - the same choice REPORT-glm-joined-144.md open question 1 asks. This review adds the one piece the report does not state: the auto rule activates without `--kv-window`, so the failure mode changes from refused-at-plan to silently-wrong without anyone opting in.

### NIT-1 - the report's `dsa_lat_` reader list is not exhaustive, and one citation is off

REPORT-glm-joined-144.md:31-33 lists the readers of `dsa_lat_` as glm_prefill.cu, glm_rows.cu, glm_mtp.cu, glm_model.cu, glm_fast_path.cu, glm_mtp_rows.cu and glm_window.cu; src/core/glm_multi.cu:1173 and src/core/glm_fast_state.hpp:1164 also name it. Neither reads the host tier (`dsa_lat_host_` has zero readers tree-wide), so the claim's substance holds. Separately, the report's "glm_host.cu:144 passes s.cells" is really :143 (the call) / :175 (the offset), a one-line citation drift.

### NIT-2 - the --spec translation: documented semantic drift, and N < 2 dropped without a note

The old program reads `--spec` only in its DFlash path (src/program/generate.cpp:2910, `n_max = spec >= 2 ? spec - 1 : -1`); its MTP path sizes the verify window from `mtp_draft_cap()` and acceptance, ignoring `--spec` (src/core/glm_mtp.cu:546 `decode_mtp`, :556), and `--mtp-max-t` is parsed (src/program/generate.cpp:6132) but never consumed (dead option). The host's width is `1 + a.draft` (app/model_host/host_main.cpp:182, :549), so serve/families/glm.py:143-148's `--spec N -> draft N-1` preserves the window width but maps the old window cap onto the host's fixed draft width - a documented choice (the note at glm.py:147-148 says exactly what happens) and pinned by the tests (`--spec 8 -> draft 7`, `--spec 1 -> no draft`). One gap against the family's own rule ("never dropped in silence", serve/families/glm.py:8-10): `--spec N` with N < 2 is dropped with no note (the `if n >= 2` guard at glm.py:145 has no else). Semantically right (a window below 2 tokens drafts nothing) - only the note is absent.

### NIT-3 - the report's merge description is slightly off

REPORT-glm-joined-144.md:4-6 describes q1-int-144 as "glm-draft + glm-pictures/ports-server" and the plan assumed it would carry glm-kvwindow too. In fact glm-draft was already in the base (merged into 1.4.4 at 92441918bf, an ancestor of base 3632958984; models/glm/tests/glm_draft_test.cpp exists at the base), and q1-int-144 did not carry glm-kvwindow (5934d1d59b is not an ancestor of 5e96cb3acb), so the kvwindow merge was separate (2cd665db09). The plan's intent - all three units joined before the six items - is satisfied; only the prose misleads.

### NIT-4 (process, routed to the manager at merge) - REPORT-glm-joined-144.md is committed into the branch's tree

73c15ffe46 commits REPORT-glm-joined-144.md against ref/RULES.md's 12-28 line ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree"). The plan names the report a deliverable and every prior branch did the same with -f; the mm3-dspark, ik2-joined and ports-server reviews each named the same and routed it to the manager at merge (38f1e8d3d2, 5ccbe78226, 34e0c3dfc8). The manager's integration drops it or `git rm --cached`s it, as with those. This REVIEW-RESULT.md is committed the same way (named-path add, -f past the shared git dir's exclude entry - the established review precedent).

## Verified clean (the brief's checklist, with file:line)

- Merge conflict resolution: `git diff-tree -c` shows only 5 files differ from both parents - models/glm/CMakeLists.txt, models/glm/glm_model.cpp, models/glm/glm_pack.hpp, models/glm/tests/glm_host_pack_test.cpp (merge 2cd665db09) and docs/design/GLM-ON-HOST.md (merge 6b081db9cf) - and each keeps both sides (p1->merge is one side's change only, p2->merge the other's). src/core/glm_host.cu and include/saguaro/core/glm_model.hpp at HEAD are byte-identical to a06e4d213f.
- Feature OFF byte-identity: the `split == 0` row_regions path equals the old check/assignment (models/glm/glm_model.cpp:82-88); the `host_open` -split offset reduces to the old one (src/core/glm_host.cu:169-171); the graph fingerprint widens 3 -> 6 cache slots but partitions identically; `card_demand`'s window flag needs `window > 0` (app/model_host/host_plan.hpp:161-167); glm.py's switch off -> the old program serves (serve/families/glm.py:23).
- Locks/threads/stdout: no new locks; the give-way's safety is the single-threaded host-loop contract (item 3's reading, verified at runtime/conv/src/store.cpp:489/:503/:535/:2512 and runtime/sched/src/host_loop.cpp:376/:679/:1445); the new load-line output is at load (models/glm/glm_model.cpp:311-318).
- Generated files: serve/qfn_engine.py untouched in the range; serve/env_switches.py in sync (`python3 tools/gen_env_switch_table.py --check` rc 0); `python3 tools/check_env_ban.py` rc 0 (3201 reads, all allowlisted) - the merged DS4 give-way switch carries its row.
- Tests exercise the change: item 2's pins re-proven here to fail without the declaration (scratch/fb: reverted glm_pack.hpp copy compiled into scratch/fb/glm_kvwindow_test_fb -> 12 FAIL, exit 1, including the all-on pins at models/glm/tests/glm_kvwindow_test.cpp:203-206 and the unit-5 declaration checks at :133/:136/:145/:159/:174-177); item 4's fail-before verified against 23304d5412^ (the three settings were refused there); models/glm/tests/glm_host_pack_test.cpp:135/:144's assertion updates track the intentional Tier::both declaration - not a weakening (the assertions stay strict and glm_kvwindow_test pins the new state).
- No secrets, no outside paths: the diff's only absolute path is /opt/llm/saguaro/.venv/bin/python (the allowed venv); no keys or tokens anywhere.
- D-069 clean: the T4/gfx1201 mentions in the diff are the card-test ordering (docs/design/GLM-ON-HOST.md:139) and inherited comments about the existing measured 4x-T4 layout (serve/families/hy4.py and the like, from the merged branches); no generation, memory or figure decision by card product name.
- The report's file:line claims spot-checked and hold (src/core/glm_host.cu:152/:172-173/:175/:185-188/:190-194/:197-198/:216-217/:537-542/:613/:634/:863/:938-947/:1054/:1075/:1113/:1151/:1183/:1190/:1196/:1206/:1213-1216; src/core/glm_mtp_rows.cu:1011/:1035/:1041/:1051-1075; runtime/conv/src/store.cpp:489/:503/:535/:2482/:2512; runtime/sched/src/host_loop.cpp:376/:679/:1445/:1883; include/saguaro/core/glm_model.hpp:544-545), with the two exceptions named in NIT-1.

## What I ran (CPU only, one at a time, under scratch/)

- CPU tests, all green at the report's exact figures: glm_spec_test ok; glm_host_pack_test 89/0; glm_draft_test 38/0; glm_mem_route_test ok; glm_pic_tower_test 104/0; glm_pictures_test 21/0; glm_kvwindow_test 39/0; serve.test_glm_host 22 OK, 1 skipped (no MODEL_HOST_TEST_TOY).
- CUDA build: scratch/build-cuda (nvcc 13.1, sm_75, -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_GLM=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75), targets maya_engine glm_model saguaro-model, nice -n 10 -j 6: 221/221, rc 0; the two changed GPU files (src/core/glm_host.cu, models/glm/glm_model.cpp with -DSAGUARO_GLM_ENGINE=1 confirmed in build.ninja) rebuilt clean after touch, no warnings in them.
- HIP: scratch/hip_check_changed.py drives tools/hip_syntax_check.py's own scan + prepare + configure (rocm-7.1-syntax + llama.cpp-3cf03257, gfx1201 - the brief's toolchain paths) into a 754-entry database, then -fsyntax-only per changed file: 12 of 12 changed GPU files clean - src/core/glm_host.cu, models/glm/glm_model.cpp (the merged pair the report left to the manager: done here), src/ik2/ik2_main.cu (2 entries), models/ik2/ik2_model.cpp, src/hy4/hy4_model.cu, models/hy4/hy4_family.cpp, src/ds4/ds4_model.cu, models/ds4/ds4_runtime.cpp, src/mm3/mm3_dspark.cu, src/mm3/mm3_model.cu, src/mm3/mm3_tp.cu, models/mm3/mm3_runtime.cpp. The 668-file sweep was not run (integration runs it once); the .py/.md/CPU-test changes have no HIP part.
- Fail-before re-proof: scratch/fb (a reverted copy of models/glm/glm_pack.hpp compiled into a copy of the kvwindow test; the tree untouched) -> 12 FAIL, exit 1.
- Lints: `python3 tools/gen_env_switch_table.py --check` rc 0; `python3 tools/check_env_ban.py` rc 0; `python3 tools/review_lint.py REVIEW-RESULT.md` -> OK.

## GPU tests left to the manager (none run here - no card)

The one ordered 8-step card test list at docs/design/GLM-ON-HOST.md:139 ("## Card tests", one T4 first, then
scale), with commands and expected results as written. Two gates named for the manager: step 6 (the windowed
chat) is expected to fail today - that is the reads-across-split gap, and its failure is MEDIUM-1's evidence;
and the MEDIUM-1 decision (prioritise the reads, or hold GLM's auto-window) should be made before the gate,
since the auto rule activates without anyone passing --kv-window.

Rules checked: none touched (SPEC-saguaro.md absent under plans/arch-next/, verified); ref/RULES.md 1.4.1
(build discipline - only the touched targets built, <= 6 jobs, nice -n 10, HIP only the changed files, no
sweep, card tests stated in the report) and 12-28 (env bookkeeping green; the REPORT-file line routed in
NIT-4) and D-069 checked instead; review_lint OK.

REVIEW-RESULT.md the only file written and committed (named-path add, -f past the shared git dir's exclude
entry the way every prior review commits it); no code edited, no GPU test binary run, no engine, no
nvidia-smi load; worktree-contained (the brief's own toolchain paths for the HIP configure excepted),
scratch/ for every log and proof; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no
sub-agents; tests one at a time, the report's own; no Co-Authored-By/Claude-Session/Assisted-by lines; no
git add -A; nothing pushed (the manager's job).