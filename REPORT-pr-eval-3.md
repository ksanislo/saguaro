# PR-eval-3: upstream PRs newer than pr-eval-2, plus pr-eval-2's later/1.2.6 set re-checked (read-only pass, 2026-12-01)

Scope (per PLAN-pr-eval-3): every PR ref newer than pr-eval-2's newest (#1406), plus every older PR pr-eval-2 marked
LATER or 1.2.6, skipping content v1.1.86/v1.1.87 already carry. **No code was changed and no GPU was touched; tests
run: none - the plan names no module** (git was the only program beyond the filesystem).

## State since pr-eval-2 (new context for every verdict)

- dev = this worktree @ `ec560a762`, VERSION 1.2.5-dev. **u85 (v1.1.85/86) and u87 (v1.1.87) are merged**; v1.1.87
  and `origin/main` (`840462141`, the v1.1.87 wording commit) are both ancestors of HEAD.
- **pr-take-2 landed** pr-eval-2's whole take-now list: #1241 #1355 #1371(rest) #1382 #1381 #1395 #1386
  (`d3b0d484e`). #1395 additionally arrived upstream's own way inside v1.1.87 (`e2bae9e38`), so it is double-covered.
- **upstream released v1.1.88** (`3ab51d48c`, 21 commits after v1.1.87) after the u87 merge - not yet intaken. Its
  log names the re-lands of the merged-then-reverted set pr-eval-2 asked about: **#1375 #1347 #1238** (plus
  **#1272 #1227 #1366**, **#1403**, and the community PRs #1422 #1423 #1424 #1426). pr-eval-2's open question 1 is
  answered: the re-lands came in v1.1.88, without a stated reason.
- v1.1.87 also carried community fixes that pr-eval-2 could not have seen: **#1407 #1408 #1416** (and #1411, whose
  PR ref no longer exists upstream - content `314f847af`, already in dev via u87).
- Ling/1.2.6 has moved far past u84b: branches `q1-l0-ling-build` -> `q1-l1-ling-elastic` -> `q1-l2-ling-server-parity`
  -> `q1-l3-ling-cpu-pascal-hip` (stacked, u84b-based), and `q1-pr1369-ling` carries **#1369/#1370 landed** (u84c
  review MERGE-WITH-NITS). The L3 report itself records **#1342 and #1346 landed** (opt-in
  `SAGUARO_GLMD_MLA_DEC_RDNA`). None of these branches is merged into dev yet.

## Method (read-only)

- `git fetch origin 'refs/pull/*/head:refs/remotes/origin/pr/*'` - 825 refs, no other network (no GitHub API per the
  plan, so PR bodies were not read; verdicts come from the commits' own messages, the diffs, and apply-checks).
- Step 1 list: 23 new numbers (#1407-#1441; #1409/#1410/#1411 have no PR refs upstream), + 43 older LATER/1.2.6
  heads. `git merge-base --is-ancestor origin/pr/<n> v1.1.87` (and v1.1.88) for all 43 old heads: **none is an
  ancestor of either tag** - none of the LATER content landed as-is; all 43 stay on the list. Every old head is
  byte-identical to pr-eval-2's fetch (`pr-<n>` local branches) - no author pushes since.
- Per new PR: diff vs its fork point (`merge-base 840462141 origin/pr/<n>`; v1.1.88 for #1437/#1438/#1439/#1441,
  which are stacked on it) -> `scratch/prs/pr<n>.diff` + `.msg`; full-file `git apply --check` and per-file
  forward/reverse checks against this dev tree -> numbers below. `docs/SETTINGS.md` / `.github/workflows/tests.yml`
  hunks fail on many PRs (our rename layer + diverged CI file), noted once here instead of per row.
- Old set: apply-check re-run against the u87-era dev -> `scratch/prs/apply87.tsv`.
- Commit steps: steps 1-2 are the fetch and analysis - scratch/ is gitignored and no tracked file changed, so the
  only commit of this pass is this report (force-added past the shared REPORT-*.md exclude, the house way).

## Table A - the 23 new PRs

Verdicts: **take now** / **take as opt-in after KL** / **later** / **no**; "in dev" = already carried.

| PR | Engine | Exact? | Opt-in? | Relevance to our hardware | Verdict | Why |
|---|---|---|---|---|---|---|
| 1407 | serve (GLM) | answers unchanged | automatic | quoted `</think>` stays in reasoning | **no** | already in dev: upstream's `04cb110ca` is inside v1.1.87, merged by u87 (CHANGELOG line "#1407 a quoted </think>") |
| 1408 | docs (ROCm) | - | - | per-service ROCm device allowlisting | **no** | already in dev: `f6512c89f` inside v1.1.87 (u87); the doc file exists in this tree |
| 1411 | update check | - | - | a held release is not re-offered | **no** | no PR ref upstream anymore; content `314f847af` inside v1.1.87, in dev via u87 |
| 1412 | serve | changes only calls that smuggle tool markup in undeclared args | unconditional where schema says `additionalProperties:false` + GLM template + openai/web API | **same exposure in our tree**: our OutputParser parses GLM `<arg_key>` forms (serve/frontend.py:947-950 region); our server already gates the family on `glm_effort` (serve/server.py:6755) | **TAKE NOW** (adapted) | hand port (frontend/server hunks conflict with our diverged copies; `glm_dsa` absent here, keep the `glm_effort` half); ships 66 lines of tests to bring along |
| 1413 | glm (kernels) | bit-identical rows (KL 0, same top token 100% measured by author) | default ON per device, `SAGUARO_GLM_DENSE_MV=0` restores; gate = sm_80/90/100 + 160 KB smem opt-in | decode 39.8->43.9 tok/s on sm_80; **inert on our fleet** (T4 sm_75, P40 sm_61, V100 sm_70, AMD - the gate excludes them, the old mv kernels run) | **TAKE NOW** | code hunks apply CLEAN (new `glm_dense_mv.cuh` + 4 lines in glm_fast.cu); protects future sm_80+ builds at zero risk today; author's sm_75 compile claim to be re-verified by our build + hip check |
| 1414 | mm3 (MiniMax) | same logits (bit claim; per-GPU chunk order and forward numbers preserved) | default ON, `SAGUARO_MM3_PP_PIPE=0` / `SAGUARO_MM3_PRESTAGE=0` restore; AMD keeps one chunk at a time | layer-split prompts: one GPU busy 77/79 s before -> pipelined; our mm3 diverged (g7 elastic defaults) | later | `mm3_model.cu` hunk conflicts (+ our elastic split work); needs our-split-rig A/B; open question 3 (do we run mm3 split at all) |
| 1415 | ik2 + setup | "the split's answers to the bit" | `IK2_SPLIT_TP=auto` (setup default for 2+ GPUs: measures STP vs split, keeps only if >=3% faster); setup writes `IK2_SPLIT_PIN=0` for 2+ GPUs | our live Inkling profile IS the 2x T4 split; STP covers no-peer-access pairs via pinned-host part push (exactly our two-socket case); author's +47% is 3090+5060Ti | later | its Monitor/late-pin commit (`0a96d2ac1`) is already ours via u87 (`daa88be6d`); the STP + split-pin pair needs a manual port over our elastic split start (ik2_main.cu conflicts) + the T4 auto A/B; same ik2-split family as #1399/#1405/#1406 |
| 1416 | build (ds4 lane) | answers unchanged (load-crash fix) | - | - | **no** | already in dev: `70cca1d7b` + follow-up `f3323ec7e` inside v1.1.87 (u87; the u87 card names it) |
| 1417 | ds4 (lane pool) | exact (timing only) | no - unconditional | the idle spin's vDSO clock read was a third of our CPU lane's samples | **TAKE NOW** | CLEAN apply to dev (one hunk, `ds4_pool.hpp:101`); wake path untouched, deadline checked every 256th spin; `tests/ds4_pool_test.cpp` covers it on CPU |
| 1418 | ds4 serve-parallel | not stated (greedy sampler math unchanged; same fences) | default on the parallel path | our served DS4 box: one sampler launch + one read-back per round instead of per conversation; kills a per-layer 1-thread flag launch (41 a step at 8 rows) | later | part of the #1420 train (its two commits are inside #1420); `ds4_kernels.cu` hunks conflict |
| 1419 | ds4 serve-parallel | drafts identical (kept in groups instead of all dropped) | default on the parallel path | 8 concurrent drafting conversations: tok/round 1.01 -> grouped | later | subsumed by #1420 (its `ds4_main.cpp` hunk applies CLEAN standalone, but taking it apart from the train just pre-conflicts it) |
| 1420 | ds4 serve-parallel (train: 1418+1419+group overlap) | draft contents unchanged; verify semantics unchanged - not claimed bit-exact | default on the parallel path | our multi-conversation DS4 serve (9070 XT + CPU lane) | later | `ds4_model.cu`/`ds4_kernels.cu` conflict with our keepread/P124 divergences; reconcile with our PAUSE/keepread chain (as with #1390) and card-test 8-conversation tok/round + answer identity |
| 1422 | kernels (exl3 CPU) | bit-exact K2=8 | AVX-512 VBMI2 path | **not our lane**: our Xeons are AVX1-class (pr-eval-2 #1372 row) | **no** | already upstream in v1.1.88 (`7935fc2ae`) - arrives with the next intake anyway |
| 1423 | exl3 (CUDA) | win_tok opt-in only | opt-in CUDA win_tok 2/4 | sm_120 BlockSmem union - not our cards (T4/P40/V100/RDNA4/Apple) | **no** | already upstream in v1.1.88 (`221bc038f`) - rides the intake |
| 1424 | glm_dflash | exact (staging ring) | opt-in `MAYA_GLM_DFLASH_GPU_STAGE` | GPU-local feature staging for DFlash drafters | **no** | already upstream in v1.1.88 (`2f2d9660b`) - rides the intake; A/B when U88 lands if our GLM runs DFlash |
| 1425 | glm (kernels) | register-resident KDA windows (not claimed bit-exact) | opt-in `MAYA_GLM_WIN_KDA_FUSED` (off) | verify-window decode on our GLM box | later | clean-ish code hunks, but no measurement for our cards; opt-in stays off until a card A/B (and our KDA-graph stance is a different switch) |
| 1426 | glm_window | adaptive threshold "adaptive all-CPU"; CPU-merge changes placement | opt-in | 1-socket CPU merge (our GLM box IS 1-socket? see OQ of pr-eval-2 #1307) | **no** (rides U88) | already upstream in v1.1.88 (`3cea09871` + `d842b3f77` follow-up) - the U88 merge will carry it; the glm_fast_path.cu/glm_window.cu conflicts become U88-merge work, not a separate take |
| 1427 | glm_window (routing/fetch) | PR says "Can change ... floating-point tie-breaks"/"Changes ... answers when enabled" | opt-in family, all off by default (`..._FETCH_BATCH/_SCR_DEDUP/_FETCH_OVERLAP/_ROUTE_FUSED/_ROUTE_GLOBAL`) | `--glm-ram-resident` verify windows - our GLM runs the RAM tier | later | 1.2k lines, biggest GLM change of the batch; take only with a KL/A/B pass on the GLM box; code hunks partly clean, glm_fast.cu/glm_window.cu conflict |
| 1428 | ds4 (exl3 decode kernels) | values identical -> outputs identical (pure load-policy change) | opt-in `DS4_EXL3_NT` (default off; per device) | nontemporal weight-tile reads measured on gfx11 (RX 7900 XTX); our DS4 AMD box is gfx1201 (RX 9070 XT) - same idea, unmeasured; CUDA path untouched for our NVIDIA cards | **TAKE NOW** (as opt-in off) | CLEAN apply to dev (`exl3.cu` + docs); inert until measured; 9070 XT A/B owed before turning on (open question 6) |
| 1432 | hy4 | answers can differ (experts move GPU<->lane, like HY4_HOT) | opt-in `HY4_LEND=1` (off); refuses TP, GPU fetch, DFly2, KV_GROW | prompt arena lent to routed experts between prompts - the same area as #1317 and our G3 elastic arena; **refuses tensor parallel, and our hy4 profile is `--tp 4`** | later | 2k lines incl. host tests; take only inside the hy4 cluster after reconciling G3 + #1317 + this as one family (pr-eval-2 already deferred #1317 for the same reason) |
| 1437 | hy4 + setup + serve | answers differ from the CPU lane's by design (expert kernels round differently) | opt-in `HY4_LINK_EXE`; setup's `mixed_gpus` writes it only where measured faster | experts outside VRAM computed by a second engine on another GPU (HIP helper beside an NVIDIA lead) - squarely our NVIDIA+AMD-first-class rule, but needs a mixed-GPU PC | later | built on v1.1.88 (4.5k lines, most new files apply clean; CMake/maya.py/serve/hy4_model.cu conflict) - port after the U88 intake, then measure; open question 7 (do we have a mixed NVIDIA+AMD box to try it on) |
| 1438 | tests (exl3 VBMI2) | - | - | parity test for #1422 | **no** | rides v1.1.88's neighborhood (#1422 itself is in v1.1.88); AVX-512 test is not our lane's CPU anyway |
| 1439 | kernels (exl3 CPU) | unpack rework + vectorized reduce/combine | AVX-512 path | not our lane (AVX1 Xeons) | **no** | rides upstream's next release; no effect on our machines |
| 1441 | glm (x3 lane) | fused tail combine "same" per gate name; lock-free ring reorders scheduling only | `MAYA_GLM_WIN_FUSE_COMBINE` default ON | our GLM verify windows run the CPU lane's `x3_jobs` - direct exposure | later | default-on + conflicts in glm_fast_path.cu; A/B on the GLM box (answers identity + decode tok/s) before it is worth a hand port |

## Table B - pr-eval-2's LATER / 1.2.6 set, re-checked (all 43 heads unchanged; none is in v1.1.86/87/88)

apply = `git apply --check` against this u87-era dev (docs/SETTINGS/tests.yml renames noted once in Method).

| PR | Verdict | Change since pr-eval-2 |
|---|---|---|
| 1406 | later | stands; still conflicts at `ik2_kernels.cu:9520`; ik2 train + T4 A/B |
| 1405 | later | stands; same train; now also the family of #1415 (split STP) |
| 1402 | later | stands; conflict still at `glm_fast_path.cu:1300`; OQ4 (window >8 tokens?) still open |
| 1400 | later | stands; ds4 vision hunks now at +10889 offset; HIP + card check still owed |
| 1399 | later | stands; take one family with #1405/#1406 (+ watch overlap with #1415's split plan) |
| 1393 | later | stands (docs-only conflict at the hunk level) |
| 1390 | later | stands; reconcile with our PAUSE/keepread - now also before #1420 lands |
| 1387 | **take as opt-in after KL** | stands (vocab: this is exactly the opt-in-after-KL case; host re-quant changes answers) |
| 1380 | later | stands; 1.4k lines onto our diverged slot/keepread block |
| 1373 | later | stands; A/B on the four T4s |
| 1372 | later | stands; AVX1 build watch; also #1417 (taken now) removes lane spin overhead in the same area |
| 1365 | later | U85 passed without it; 3-line INFO in `ds4_kernels.cu` - cheap enough to ride pr-take-3 if the manager wants (open question 8) |
| 1361 | later | stands; ik2 train; still no GSQ-RCO Inkling quant offered |
| 1358 | later | stands |
| 1357 | later | stands; pair with #1349/#1350 |
| 1350 | later | stands; pair with #1349; A/B with G3 |
| 1349 | later | stands |
| 1348 | later | stands; still relevant only if we adopt taskset starts |
| 1344 | later | stands; cheap greedy on/off parity card test still owed before the ik2 fixes port |
| 1330 | later | stands; still needs a DFlash2 drafter file for Inkling to matter |
| 1317 | later | stands; now three arena-lend variants (ours G3, #1317, #1432) - decide the family once |
| 1309 | later | stands |
| 1307 | later | stands; CMake conflict moved to `CMakeLists.txt:1009` |
| 1280 | later | stands; default-on touches our drafter tuning |
| 1279 | later | stands |
| 1267 | later | U85 passed without it; loader-correctness for multi-shard packs - same "ride pr-take-3 or stay" note as #1365 |
| 1266 | later | stands; OQ7 (were any GLM packs made by upstream iq_pack.py?) still open |
| 1258 | later | stands |
| 1246 | later | stands |
| 1226 | later | stands; GLM T4 decode A/B |
| 1310 | later | heads unchanged, and they **apply CLEAN to dev now** - but upstream still has not re-landed them (v1.1.88 re-landed #1375/#1347/#1238, not these); keep waiting for upstream's version rather than shipping reverted work |
| 1312 | later | same as #1310 |
| 1316 | later | same; CLEAN apply too |
| 1334 | later | stands; slot area still unsettled upstream |
| 1290 | later | stands; our frontend conflict at :32; the preload/unload decision (pr-eval-2 OQ5) still open |
| 1243 | **take as opt-in after KL** | stands: pin `SAGUARO_DS4_MXFP4_WMMA_FP8` off in the AMD config after our 9070 XT KL run; docs hunk only conflict |
| 1346 | **landed (1.2.6)** | on `q1-l3-ling-cpu-pascal-hip` as opt-in `SAGUARO_GLMD_MLA_DEC_RDNA` (upstream `2537610b6` byte-for-byte under renames, per the L3 review); RX 7000-series card run still owed by that train |
| 1342 | **landed (1.2.6)** | same branch: the any_device refused-shape fix landed (c0f0d0860, L3 report) |
| 1343 | later (1.2.6) | still not on the L train; its files (`tools/ling_fit.py`, `test_setup_ling.py`) were rewritten by u84b/L - re-take by hand there |
| 1326 | later (1.2.6) | env `..._LING_RAM_HEADROOM_GB` not found on L3; check whether L1's growable reservations + give-way pool already do its job before re-taking the 15-line hunk |
| 1247 | later (1.2.6) | `tools/ling_quant/` absent from the L train; new-dir-only diff, CLEAN on dev - queue it for the Ling branch |
| 1369 | **landed (1.2.6)** | on `saguaro/q1-pr1369-ling` (u84c review MERGE-WITH-NITS); watch the branch-topology question (open question 5) |
| 1370 | **landed (1.2.6)** | same branch, CMake hand-adapted to `saguaro-ling` per its report |

Context on SKIPped older PRs (not listed above): v1.1.88's re-lands (#1375 #1347 #1238, plus #1272 #1227 #1366) mean
those arrive automatically with the next upstream intake - nothing to take now, and #1345's own idea (yield at
chunk) is now upstream twice over (#1390 ours-LATER + #1414's prestage), so our yield-at-chunk branch plan should be
re-thought against them.

## TAKE NOW list, in apply order (for pr-take-3)

1. **#1417** - ds4 lane idle-spin clock throttle. CLEAN `git apply` (single hunk, `src/ds4/ds4_pool.hpp:101`).
   No setting, timing-only. Build ds4, run `tests/ds4_pool_test.cpp` on CPU. Card note for the manager: the lane's
   profile should show the vDSO read gone (perf only, answers untouched).
2. **#1413** - GLM dense Q4_K GEMVs in one persistent launch. Code hunks CLEAN (`src/kernels/cuda/glm_dense_mv.cuh`
   new, `glm_fast.cu` +4); docs row by hand as `SAGUARO_GLM_DENSE_MV`. Gate keeps every current Saguaro card on the
   old kernels (sm_80+/sm_90/sm_100 + 160 KB smem opt-in only). Owed here: the sm_75 glm_fast build + hip check;
   owed on cards: an sm_80+ box A/B if one ever joins (author's bit-identical claim then verified on our side).
3. **#1428** - `DS4_EXL3_NT` nontemporal weight-tile loads. CLEAN apply (`src/kernels/cuda/exl3.cu` + docs row; the
   upstream env name already carries no MAYA_ prefix - keep it, verify the rename gate). Ships default off.
   Owed here: HIP syntax check of the changed TU; owed on the card: 9070 XT (gfx1201) A/B of =1/=2/=3 before any
   config turns it on (the author's figures are gfx11).
4. **#1412** - serve: reject serialized GLM markup smuggled in undeclared tool args. Hand port (our
   `serve/frontend.py`/`serve/server.py` diverged; keep the `glm_effort` half of the gate, `glm_dsa` does not exist
   here) + the PR's test_server additions; run `serve.test_server` + `test_inkling2_frontend` after.

## Tests run in this pass

None - the plan names no module and this is a read-only pass (no builds, no GPU). Programs used: git only.
`git fetch` wrote refs into the shared gitdir (the plan's own fetch command); nothing else touched it.

## GPU / card list left to the manager (nothing owed by this pass itself)

- pr-take-3 follow-ups: ds4_pool test + lane profile line (#1417), glm_fast sm_75 build check (#1413 - a build, can
  run on a CPU-only box), exl3 HIP syntax check (#1428), 9070 XT `DS4_EXL3_NT` A/B, sm_80+ A/B only if such a card
  ever joins.
- Carry-forward card asks unchanged from pr-eval-2 for the LATER set (ik2 split A/B for the #1405/#1406/#1399/#1415
  family on the 2x T4 pair, hy4 `--tp 4` A/Bs, GLM box A/Bs for #1425/#1427/#1441, DS4 concurrency for #1420).

## Open questions

1. **U88 intake**: v1.1.88 is out and re-lands exactly the merged-then-reverted set pr-eval-2 tracked (#1375 #1347
   #1238 + #1272 #1227 #1366). Intake it as the next U-step? It is also the base of #1437 and carries #1422-#1426 -
   the cheapest path to every "rides U88" verdict here.
2. **#1415 auto**: the split-TP `auto` runs the engine twice at setup before serving; on our T4 pair that is two
   extra full loads. Acceptable at setup time? And it overlaps #1399's split family - take one family, not both.
3. **mm3 layer splits**: do we actually run MiniMax M3.1 on a layer-split rig? #1414's default-on is a no-op (or a
   risk) until that is decided.
4. **#1402** (carried): does our live GLM profile verify windows longer than 8 tokens? Still unmeasured; it gates
   whether the 8-slot scratch pool jumps the list.
5. **Ling branch topology**: #1369/#1370 live on `q1-pr1369-ling` (u84c-based) while the L0-L3 train sits on u84b -
   which lineage merges into dev for 1.2.6, and do the #1342/#1346 landings need re-applying on the other one?
6. **#1428 on gfx1201**: `__builtin_nontemporal_load` maps to different cache controls on RDNA4 than the author's
   gfx11 measurements - needs the 9070 XT numbers before any config flips it (our MALL behavior differs).
7. **#1437 needs a mixed box**: HY4_LINK_EXE pays off where an AMD GPU sits beside an NVIDIA card. Do we own such a
   PC (the Ryzen-APU cases upstream cites)? Without one it stays a carry-on-intake feature.
8. **#1365/#1267**: U85 passed without both; are they worth folding into pr-take-3 anyway (both tiny), or stay LATER?
9. **PR bodies unread** (no GitHub API per the plan): #1415/#1437 verdicts rest on commit messages + diffs; if bodies
   carry extra measurements or caveats, the manager may want a look before scheduling those ports.
