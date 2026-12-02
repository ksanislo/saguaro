# REVIEW-RESULT - P3 (saguaro-ds4 on Pascal 6.1), diff 9637c63de..fc131316d

**VERDICT: MERGE-WITH-NITS** - the gate, the checker wiring and the tests do what the plan and report say, every
audit claim checked out file:line, and no shipped behaviour moves for a non-Pascal PC; nothing here blocks the
merge, and every GPU question the CPU cannot answer is already listed for the manager.

Reviewed: the five commits of `git diff 9637c63de552ad06494e9248d01445403a515bdf..HEAD` (step 0 ref-copy, step 1
audit scratch, step 2 CMake comment, step 3 the gate, the report) against PLAN-p3-ds4-pascal.md and
REPORT-p3-ds4-pascal.md. Everything below is within this worktree; the review itself wrote only this file and
scratch/review_p3_peer_ar.py (scratch/, not committed).

## Findings, by severity

**1. (low) check_pre75's WORLD_DS4 misses one macro the real sm_61 build does define - DS4_CUDA_PEER_AR.**
`WORLD_DS4 = {"__CUDA_ARCH__": "610"}` (tools/check_pre75.py:55) and the docstring's "nothing for maya-ds4"
(tools/check_pre75.py:17-18, REPORT:47-48) are right about `target_compile_definitions` - maya-ds4 has none
(CMakeLists.txt:684-716) - but the build carries a directory-global `add_compile_definitions(DS4_CUDA_PEER_AR=1)`
behind an option that is **ON by default** (CMakeLists.txt:77-80), so the real Pascal compile reads the
`defined(DS4_CUDA_PEER_AR)` regions the gate never looks at: src/ds4/ds4_kernels.cu:3621, :5425;
src/ds4/ds4_model.cu:1176, :1220, :3211, :5787, :18912, :19745; src/ds4/ds4_peer_cuda_compat.cuh:3. I re-ran the
checker's own offender scan over the 64-file DS4 closure with that macro defined: **0 offenders**
(scratch/review_p3_peer_ar.py) - so there is no build risk today and nothing shipped is wrong. It is also a
pre-existing class (WORLD_LING/WORLD_IK2 omit the same global define). Suggested with the merge or next touch: add
`"DS4_CUDA_PEER_AR": "1"` to WORLD_DS4, or say the exclusion in the docstring.

**2. (nit) No test pins DS4_GGUF_MIN_CC = 61.** saguaro.py:649 flows only through saguaro.py:1911; the updated
test_setup_ds4.py:142-143 pins `DS4_MIN_CC` through the EXL3 offer only, and the module's only check_pc test
(test_setup_ds4.py:164) is the HIP early-return. The GGUF/ERNIE acceptance at 6.1 - the plan's actual second
model - is pinned by nothing. Same for L5's Ling gate (test_setup_ling.py has no MIN_CC pin either), so the house
precedent accepts it; one `check_pc`/offered case at arch 61 would close it.

**3. (nit) tools/test_setup_mm3.py is edited but unrun - correctly (not plan-named) and it will pass.** The two
rewritten asserts (tools/test_setup_mm3.py:108-109) read `mm3_min_cc()`, which under `MM3_ALL_PLATFORMS` returns
`MM3_MIN_CC` = 70 (saguaro.py:7638-7639), and `maya.MM3_MIN_CC == 70` (saguaro.py:688) - checked by reading, not
by running (the run is the report's own open question 4 / merge task; the file py_compiles).

**4. (nit) Three report anchors drift a few lines, and the report and the step-1 commit disagree with each other.**
REPORT:29-33: `attn_v7t4_now` is src/ds4/ds4_kernels.cu:5029 (report :5030); `attn_mma_now` starts :5075 with its
`major >= 8` at :5085 (report :5077); `pdl_on` starts :3926 with its `major >= 9` at :3944 (report :3929, commit
dae8da75c says :3939). Pattern: the report cites the `#if` guard line and the commit the intrinsic line
(878 vs 879, 447 vs 451, 20-26 vs 21-26) - each internally consistent, mutually inconsistent. Content is right;
only the pointers wobble.

**5. (nit) One comment overstates the traps.** saguaro.py:588 ("the wmma / mma experts' and attention kernels
*trap* there"): the attention kernels do not trap at 610 - they compile a zero-filling fallback
(src/ds4/ds4_kernels.cu:2380-2384, :2403-2407) or no wmma body at all (:4542); only the two experts' WMMA kernels
trap (src/ds4/ds4_iq.cu:1239-1240, src/ds4/ds4_gguf.cu:1011-1012). The new CMake comment (CMakeLists.txt:675-681)
states it correctly; the gate and the runtime gates are unaffected.

**6. (cosmetic) The rewritten dialogue text breaks a line mid-clause and one indent is off-step.**
saguaro.py:6703-6704: the first intro line ends "...Tesla P40 / GTX 10:" and the next starts " second class)" -
the display now splits "(Tesla P40 / GTX 10: second class)" across lines (earlier breaks fell at clause ends).
The choose_family DS4/ERNIE tuple rows (saguaro.py:2333-2338, :2358-2359) carry one space more indent than their
sibling rows. No test pins either string.

**7. (info) Deliberately-left stale V100 prose, for the docs pass the report itself books (REPORT:102-103):**
docs/MODELS.md:41 and docs/ERNIE55.md (named there); plus CMakeLists.txt:141 ("maya-ds4 and maya-mm3 run on
V100s"), the write_config_ds4 parenthetical saguaro.py:7182-7183 ("the same BF16 cuBLAS GEMMs ... V100 included" -
a Pascal card rides the FP16 GEMMs, src/ds4/ds4_vision.cu:454-462), and the test_models_doc.py:47 docstring.

**8. (info) The two open product questions are honestly declared, not papered over.** EXL3 on Pascal: `exl3_ok`
follows `DS4_MIN_CC` (saguaro.py:6655), so a 6.1 PC is now offered the EXL3 rows unmeasured - pinned both ways at
tools/test_setup_ds4.py:142-143, report open-1. Mixed-card native build: CMakeLists.txt:113-127 drops 6.x when any
card is 7.0+, and unlike QFN (saguaro.py:1974-1979) DS4 gets no mixed-list warning - the same tolerated L5 hazard,
report open-2; the manager's mixed smoke is the check.

## What I verified clean (the brief's checklist)

- **Feature OFF, byte-identical**: the diff touches no .cu/.cuh/.cpp/.hpp/.inc - step 2 is 8 comment lines
  (CMakeLists.txt:675-682) and every engine path a non-Pascal PC runs is bit-identical to the base. The engine has
  no cc-based refusal of its own (src/ds4/ds4_main.cpp has no `major` check), so nothing new fires with the gate
  off; with the gate ON the Pascal route is the same per-device machinery L3/L5 shipped.
- **The `choose_gpus` re-key (saguaro.py:1799) is behaviour-preserving**: the old `min_cc >= DS4_MIN_CC` (at 70)
  could only be true for the deepseek / minimax / hy4 pickers - the last two own the first two intro branches
  (:1791-1796), deepseek keeps the same words; glm (60), ling and qfn (61) got the generic intro under both keys
  (and at 61 the old key would have wrongly captured them - the change is a real, correctly-made fix); ik2/qfn
  return before the intro (:1769-1772). Call sites: saguaro.py:1941, :7271 (DS4), :7602 and :11332 (ERNIE rides
  family "deepseek"), :8155 (minimax).
- **Locks / threads / stdout interleaving**: the diff introduces no lock, no thread, no new stdout writer (the
  only "Lock" in it is the FairLock prose inside the historical a2 report copy).
- **Generated file**: serve/qfn_engine.py and engines/qfn/serve/server.py are not in the diff at all (diff stat),
  and neither reads these gates (no MIN_CC reference in serve/).
- **The audit table, checked claim by claim against the sources** (all true): ds4_iq.cu:1239 `#elif ... < 700`
  `__trap()` + `tc_ok()` :1573 (`major >= 7`, per device) + launch :1800; ds4_gguf.cu:1011-1012 trap, `tc_ok` :1383,
  launches :2187/:2252, `__nanosleep` guard :878, `__dp4a` :467+, `fp8_wmma_mode` :1358 gfx1200/gfx1201-only, the
  gfx12 WMMA region under `#if defined(MAYA_USE_HIP)` :1104; ds4_kernels.cu indexer region :1108 (`>= 750` CUDA /
  host), asm :1325 / :1330-1336, gate :4364 (`major >= 8` opt-in / 7.5 opt-in; on 6.x the `capable` bit is never
  set so the CUDA-cores kernel is what a P40 launches); ldmatrix/bf16 mma `>= 800` with zero-fill `#else`
  :2375-2408, launched only under `attn_mma_now` (`major >= 8`); v7/v7t4 wmma regions :4542/:4776 never launched
  (`attn_v7_now`/`attn_v7t4_now`: `p.major == 7`, v7t4 opt-in); `attn_wmma_now` returns false on CUDA outright
  (:5052-5071) and `DS4_ATTN_WMMA` is gfx11/12-only (:2184-2185); every `__nanosleep` behind `>= 700` with the
  plain spin as the else - ds4_kernels.cu:2844/3259/3275/3366, ds4_pcie.cuh:56, exl3.cu:1501, glm_fast.cu:4640/6832;
  `__match_any_sync` shuffle fallback glm_dsa_indexer.cuh:447-451; `griddepcontrol` `>= 900` ds4_pdl.cuh:20/:25 +
  `pdl_on` `major >= 9`; `bf16_rn` is software bit rounding (ds4_numerics.cuh:17); vision takes FP16 GEMMs for
  `pr.major < 8` (ds4_vision.cu:454-462); the two `.inc` files are CPU-lane only (ds4_gguf_cpu.cpp:130+,
  ds4_iq_cpu.cpp:651).
- **Checker coverage**: the DS4 world holds 64 files including ds4_lt.cu and ds4_peer_calibrate.cu (the scanner
  reads target_sources/add_executable across all conditions - over-inclusion, the safe side), and
  ds4_lt.cu/ds4_vision.cu/ds4_model.cu/ds4_peer_calibrate.cu hold zero TC intrinsics at all. The load-bearing
  test's regex still matches the guard it strips (ds4_iq.cu:1239-1240), its `assertNotEqual` catches a moved
  guard, and stripping it really surfaces `wmma` under the 610 pass.
- **Runs** (CPU only, one at a time): `python tools/check_pre75.py` - rc 0, "167 CUDA source(s)" (the report's
  number, reproduced); `python -m unittest tools.test_check_pre75` - 9 OK; `python -m unittest
  tools/test_setup_ds4` - 83 OK; py_compile clean on saguaro.py, tools/check_pre75.py and the three touched test
  modules (test_setup_mm3.py compile-checked only, per finding 3). The plan's "test_setup_* for ds4/ernie": no
  ernie module exists - ERNIE rides the deepseek path (:7602) and has no setup-test module of its own.
- **Hygiene**: ref/REPORT-a2-parity-127.md is byte-identical to `ea56ad97d:REPORT-a2-parity-127.md`; five commits,
  one per plan step plus the report, each scoped to its own files; no Co-Authored-By / Claude-Session /
  Assisted-by trailers; no secrets; no out-of-repo path used as a path (the off-limits dirs appear only as prose
  in commit text and the copied audit); the step-1 harness lives in scratch/ and is worktree-local.

## Left to the manager (GPU - nothing was built or run on a card here)

Everything the report books, confirmed as the complete GPU list: (1) the sm_61 build itself with CUDA 12.x
(`-DCMAKE_CUDA_ARCHITECTURES=61`, target saguaro-ds4) - including the 4 KB kernel-parameter question no source
scan can price; (2) a P40 setup + DS4 GGUF smoke - no tensor-core lines at load, an answer, a picture on the FP16
vision path, the second-class warning exactly once; (3) an ERNIE Maya-XS IQ1_S run on the P40 (the DP4A rows);
(4) the P40-beside-V100 mixed smoke (per-device gates - finding 8's build hazard included); (5) one priced DS4
EXL3 run if a real Pascal PC is ever served one; (6) `tools/test_setup_mm3.py` once at merge (finding 3); docs
after a measured row (finding 7).
