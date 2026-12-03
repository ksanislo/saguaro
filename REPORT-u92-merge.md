# REPORT-u92-merge (1.2.9): upstream Project Maya v1.1.91 + v1.1.92 taken into saguaro/q1-u92-merge (2026-12-02)

Base: dev `saguaro/qfn-first` @ `23ce82cdf` (1.2.8 released, VERSION 1.2.9-dev, the 1.2.9 draft header in place -
step 0 was already on dev). The merge is a real `git merge v1.1.92` (upstream history kept); `merge-base` = v1.1.90
exactly (`aad6b12c5`), so the merge carries precisely the 41 commits of `git log v1.1.90..v1.1.92`. Method and
house rules are `ref/REPORT-u90-merge.md`'s. No GPU was used for anything (this box has no nvcc/hipcc at all):
every command ran `CUDA_VISIBLE_DEVICES=""` except one, see "Tests run".

## The commits (step 1's preview, `git log --oneline v1.1.90..v1.1.92` - one line each, newest first)

| Commit | What / which of our files | Verdict taken |
|---|---|---|
| `63284bc3e` | v1.1.92 meta: VERSION, CHANGELOG, 3 SETTINGS rows (`IK2_SPLIT_EARLY`, `IK2_ARC_TUNE`, `MAYA_SYCL_MAX_ALLOC_MB`) | split: VERSION/CHANGELOG ours (house style, raw upstream blocks stay out); the two ik2 rows describe the held engine - out; the SYCL row joins u90's rule of keeping SYCL dev switches out of SETTINGS.md (the code lands, the row does not) |
| `11f3b7127` | README: 3 Inkling 2 Mini user speed reports (#1430, #1481, #1484) | take with adaptation: `docs/SPEEDS.md` (u90's Arc-B580 precedent; our README has no speed tables) |
| `4805ce865` | Intel A-series: `cuda_runtime.h` +29, `ik2_main.cu` +155 | take with adaptation: the compat layer lands (`MAYA_SYCL_MAX_ALLOC_MB` -> `SAGUARO_SYCL_MAX_ALLOC_MB` by the pattern); the main.cu half held |
| `c19311d54` | Windows pin margin (#1366, #1378): `win_pin_plan.hpp` new, test new, CMake +5, `glm_fast_path.cu` +89, `ik2_main.cu` +37 | take: header + host test + CMake + the Windows-only GLM block (adapted: our tree carries no `hlink` helper link - Linux-only upstream inside a `_WIN32` block, so the ask is `if (win_steps)`); ik2 half held |
| `bcb7e31ca` | ik2 split-before-pin on Windows (main.cu) | hold |
| `a9c98bff6` | ik2 --gpus 2 experts-before-pin (#1381) (main.cu) | hold |
| `4cb70c3c5` | register `glm_verify_commit_test` (`cmake/glm_dsa.d/80-verify-commit.cmake`) | take (the .d registration chain is off here since M1 - the test was run by hand on CPU, like tests.yml runs its c++ lines) |
| `c30fa1da3` | GLM verify-window commits on termination (`glm_dflash.cu`, `glm_mtp.cu`, test new) | take (auto-merged; test passes on CPU) |
| `743a4c09c` | serve memo order fix (`server.py`, `test_prompt_memo.py`) | keep dev: this server carries no prompt memo at all (no `PromptMemo`/`PROMPT_MEMO` anywhere); the test stays deleted |
| `3ae9e09be` | glm reset drops snapshot past the reused prefix (`generate.cpp`) | already ours - landed here as `2e8c27a49` (#1335); only the comment's `engine_put` mention differed, ours kept |
| `1e163b3cb` | hy4 DFly2 key build no longer traps on AMD (#1384) (`hy4_kernels.cu`, GPU test) | take with adaptation (merged clean onto our Pascal-guarded file; the GPU test is the manager's) |
| `2a3e9681d` | ling staged draft experts inside the stage (#1398) (`ling_model.cu/.hpp`) | take with adaptation (resolved onto our TP variants: `stage_for` also at the two `tp_slave` sites upstream does not have) |
| `ecda34a84` | README Inkling 2 Small badge, localized READMEs, `hf_badges.py` | not taken: our README has no HF badge block, the localized READMEs are deleted here, the badge list is ours |
| `338aa9a73` | v1.1.91 meta + `docs/INKLING2.md` AMD-kernels paragraph | VERSION/CHANGELOG ours; the paragraph describes the held RDNA batch - out |
| `376556acc` | Intel build fix: 2 AMD group-kernel calls under `MAYA_USE_HIP` (`ik2_kernels.cu`) | hold (file held; the port takes it with it) |
| `7e553367a` | comment/wording round, SETTINGS lane-tune wording | hold with the files (our LANE_TUNE row keeps describing what our engine runs) |
| `03657457a` | AMD prompt attention, `ik2_rdna_at.inc` new (+kernels.cuh, rdna.inc, CMake, test) | split: the .inc lands dead; kernels.cuh/rdna.inc held; test + CMake block out |
| `4e8ad1025` | `IK2_WIN_PROF`, RDNA_PF_Q measurement (main.cu, rdna_pf.inc, test) | split: .inc change lands dead; main.cu/test held |
| `5b1c3395e` | NVFP4 experts on AMD row kernels (rdna_iq.inc, test) | split: .inc lands dead; test out |
| `f2667d08f` | Inkling 2 thinking-off streams from the first token (`frontend.py` + test) | take (our note-hold block matched upstream's exactly; 19 tests OK) |
| `ba5dfa098` | Windows pin held-to-budget (main.cu +164, SETTINGS row) | hold; SETTINGS row out (held engine) |
| `ccbdcbb73` | learned drafting window takeover (main.cu, SETTINGS row) | hold; SETTINGS row out |
| `fbec109ea` | lane parity: a thread a core but one (main.cu, SETTINGS row) | hold |
| `9a80ef01c` | lane parity: never under the load's size (main.cu, SETTINGS row) | hold |
| `d16c7f7a1` | lane parity: 1.4x stop rule (main.cu) | hold |
| `a9132b27d` | lane parity: trial start / two slow blocks (main.cu) | hold |
| `e3161035d` | lane parity rounds (main.cu +425, `hy4_lane`, `ik2_lane`, SETTINGS) | split: the lane helpers land (dead - callers are the held main.cu); main.cu + SETTINGS wording held |
| `180ebe40c` | lane parity: down pieces' own copy, size kept per PC (same files) | split, same as above |
| `87921685a` | decode mode under a forced `IK2_TIER_ORDER` (main.cu, SETTINGS row) | hold |
| `0062fec17` | drafter probability partials in the argmax array (kernels.cu) | hold |
| `aeda6bf35` | drafting launches in `MAYA_LAUNCH`/`MAYA_SHARED` form (draft.cu, kernels.cu) | hold |
| `8e4b419ed` | short-prompt IQ groups `ik2_rdna_rg.inc` new (+kernels.cu, test) | split: .inc lands dead; kernels.cu held; test out |
| `06b3a0a81` | 16-row tiles, four waves (rdna_pf.inc) | .inc change lands dead |
| `bc4ddbfeb` | rdna_pf_test compile fix (test only) | hold with the test (out) |
| `1f6789d82` | prompt experts in 64-row tiles, `ik2_rdna_pf.inc` new (+kernels.cuh, main.cu, rdna.inc, CMake, test) | split: .inc lands dead; the rest held/out |
| `d5f94bc20` | IQ1_S/IQ2_XXS experts, `ik2_rdna_iq.inc` new (+kernels.cu/.cuh, CMake, test) | split: .inc lands dead; the rest held/out |
| `41eba0443` | `IK2_DRAFT_TRUST`, `IK2_PFX_WIN` opt-ins (main.cu) | hold |
| `a0a5d83f5` | drafter Q8_0 products on AMD's kernel (draft.cu, kernels.cuh, main.cu, rdna.inc) | hold |
| `95a8c39e8` | draft blocks to their end + rests (draft.cu/.hpp, main.cu, SETTINGS row) | hold |
| `4290624a4` | `IK2_DRAFT_REST` by a thirty-step balance (main.cu) | hold |
| `e2981325a` | the probability window, draft vocabulary, per-step log (draft.cu/.hpp, kernels.cu/.cuh, main.cu, SETTINGS rows) | hold - this is why draft.cu/.hpp hold too: its `k::argmax_gemv_i8(conf, ids)` calls need the held kernels' new signature |

## The commits of this branch

| Commit | What |
|---|---|
| `cea918aa3` | the merge itself - every resolution in its message (the held engine, the taken fixes, the not-taken list) |
| `44f2f0d8b` | step 2/3: the rename layer (`SAGUARO_SYCL_MAX_ALLOC_MB` by the pattern; hand-renamed the `SAGUARO_GLM_RAM_GB` log-line mention, `saguaro-ik2` + `SAGUARO_IK2_PIN_ROOM_MB` in the new header/test) + the merge commit's missed working-tree resolution (the hlink ask - staged before the edit was made) |
| `7d27f24b9` | step 4: CHANGELOG 1.2.9 (Based on Project Maya v1.1.92), SPEEDS rows, DIVERGENCE naming the round |
| (this) | the report |

## What landed (the merge)

**Take (auto or resolved):** GLM verify-window commits (`glm_dflash.cu`, `glm_mtp.cu` - our TP/parity shapes held
both hunks cleanly); the Windows pinning plan (`include/maya/core/win_pin_plan.hpp`, `tests/win_pin_plan_test.cpp`,
the CMake registration, the `glm_fast_path.cu` automatic-tier margin + step-down block, adapted as above); ling
#1398 (`stage_for` + `Gpu::stage_bytes`, applied at all four fetch sites incl. our two `tp_slave` ones); hy4 #1384
(AMD full-wave shuffle + the reworked model-sized kernel test); `serve/frontend.py` + `serve/test_inkling2_nothink.py`
(note openings); the lane helpers `hy4_lane::set_active/cpus/cpu_times_own` and `ik2_lane`'s side (dead until the
port - callers live in the held main.cu); `cuda_runtime.h`'s `forced_max_alloc`/`max_alloc`/`pci_device_id` +
cudaMalloc refusal; `cmake/glm_dsa.d/80-verify-commit.cmake` + `tests/glm_dsa/glm_verify_commit_test.cpp`; the four
new `src/ik2/ik2_rdna_{pf,iq,rg,at}.inc` as dead port material (nothing includes them - our `ik2_kernels.cu`
includes only our slim `ik2_rdna.inc`; `check_hip_compat` does not read `*.inc`).

**Held at dev's state (the u90 rule, per PLAN step 2):** `src/ik2/ik2_main.cu` (drafting window by the drafter's
probability + learned takeover, draft blocks/rests, DRAFT_TRUST/PFX_WIN/WIN_PROF, the lane-parity trial, Windows
pinning/early split, Intel A-series tuning, --gpus 2, forced-tier-order decode mode), with `ik2_kernels.cu` /
`ik2_kernels.cuh` (the `argmax_gemv_i8(conf, ids)` signature, RDNA launchers), `ik2_draft.cu` / `.hpp` (their
draft-conf/vocab calls would not link against our kernels) and `ik2_rdna.inc` (ours is the slim interface; upstream's
hunks build on their reworked base). **No v1.1.91/92 engine default or knob reaches the fleet**; it is the u92b
re-port's list.

**Not taken:** `tests/ik2_rdna_{pf,iq,at}_test.cu` + their CMake `if(_ik2_hip)` blocks (they link `ik2_kernels` and
cannot build against the held engine - the rule that held `ik2_kernels_test.cu` in u90); `serve/test_prompt_memo.py`
stays deleted (no prompt memo here, `743a4c09c` fixes nothing); the localized READMEs stay deleted, `ecda34a84` out
(no badge block, our badge list); `docs/SETTINGS.md` and `docs/INKLING2.md` kept ours (the new rows/paragraph
describe the held engine); VERSION, CHANGELOG, README, `hf_badges.py`, `generate.cpp`'s comment ours; the upstream
raw CHANGELOG/README release sections out as always.

## Renames (step 2)

`tools/saguaro/rename_upstream.py` applied; `--check` exits 0 (kept hits aside, applied twice - after the merge and
at the end). One rename landed by itself: `MAYA_SYCL_MAX_ALLOC_MB` -> `SAGUARO_SYCL_MAX_ALLOC_MB` (u90's
`SAGUARO_SYCL_{PROF,GEMM,EVENTS}` family). Hand-renamed beyond the tool's patterns: the three `MAYA_GLM_RAM_GB`
mentions in the merged Windows block (log line + comments -> `SAGUARO_GLM_RAM_GB`, what the engine actually reads),
`saguaro-ik2` and `SAGUARO_IK2_PIN_ROOM_MB` in the new header/test. `MAYA_USE_HIP`, `MAYA_LAUNCH`,
`MAYA_SYCL_DYN_SHARED_BYTES` and the CMake-option family stay upstream's spellings (unchanged u90 rule). The four
dead `*.inc` files keep upstream's bare `IK2_RDNA_*` comment spellings - `*.inc` is outside the tool's and
`check_hip_compat`'s file families and nothing compiles them; DIVERGENCE says the u92b port renames them with their
readers. `tools/test_rename_upstream.py` 37 ok inside the tools run; no rule needed changing.

## Tests run (all CPU-only, one suite / module at a time, `CUDA_VISIBLE_DEVICES=""`)

| What | Result |
|---|---|
| `tests/win_pin_plan_test.cpp` (g++ -std=c++20 -Wall -Wextra -Werror -Iinclude, the tests.yml shape) | passed ("Windows pinning margin and step-down checks passed"), re-run green after the rename/hlink commit |
| `tests/glm_dsa/glm_verify_commit_test.cpp` (g++, same shape) | all 5 cases passed |
| `tools/saguaro/rename_upstream.py --check` | exit 0 (after apply and at the end) |
| `tools/check_hip_compat.py` | exit 0 (its one SyntaxWarning pre-exists) |
| `tools/check_pre75.py` | exit 0 (167 sources) |
| tools suite (`-m unittest discover -s tools -p "test_*.py"`) | 1695 tests: 1694 ok, 1 failed - `test_maya_metal.test_server_environment_for_metal`, which asserts the built Metal env carries no `CUDA_VISIBLE_DEVICES` and fails on exactly this shell exporting `CUDA_VISIBLE_DEVICES=""` into its env copy; the module alone with the var unset: 26 OK, and `serve/server.py` (its subject) is untouched by the merge - environment artifact of the run's no-GPU rule, not a regression |
| serve suite (CI's discover shape, faulthandler) | 1402 tests, OK (16 skipped) |
| `serve.test_inkling2_nothink` / `serve.test_inkling2_frontend` (the touched frontend modules) | 19 OK / 45 OK (1 skipped) |
| `tools/test_settings_doc.py` / `test_models_doc.py` / `test_api_doc.py` | OK / OK / OK |

**Not built here:** no nvcc/hipcc exists on this box - every CUDA/HIP compile is the manager's gate (house F7):
`saguaro-glm` (the new Windows block is `_WIN32`-gated, Linux/AMD sources unchanged by construction),
`saguaro-hy4` (the #1384 line), `saguaro-ling` (#1398), the lane helpers' HIP compile, `saguaro-qfn` (its
ExternalProject wants the `third_party/llama.cpp` checkout CI fetches; the merge touched no `engines/qfn`,
`serve/qfn_engine.py` or `third_party` file - diff empty - so QFN is exactly dev's state and
`extract_qfn_engine.py` was correctly not re-run). The RDNA `.inc` files compile nowhere yet (dead by design).
No GPU test was run and no card was touched: nothing GPU-side was executed at all (the metal env test's failure is
the only moment the string `CUDA_VISIBLE_DEVICES` mattered, and it failed because it was set).

## Card smokes the manager owes (no benchmarks: load + answer)

1. **saguaro-glm (T4 or V100):** load + answer, plus the c30fa1da3 case - a read/answer cut inside a speculative
   verify window (hit `--max-new` / STOP mid-window) and the conversation's NEXT request answering right (the CPU
   test pins the rule; the card check is the act).
2. **saguaro-ling (T4, RX 9070 XT):** Maya-S, `--drafting auto`, experts in RAM - one answer past ~1,600 tokens on
   a card below the weights (that is where #1398 died); plus a trunk regression pass (its layers keep all 16 slots,
   launches unchanged). The HIP build of the same file is a compile item.
3. **saguaro-hy4, AMD (RX 9070 XT):** the first DFly2 draft (#1384) - with drafting on, no HSA 0x1016 trap; on
   CUDA unchanged. `tests/hy4_kernels_test` (GPU) now includes the model-sized dfly case - build and run it.
4. **saguaro-ik2 (T4):** load + answer (the engine is unchanged by the merge - the lane helpers are dead code and
   the rdna .inc files are not compiled; a no-op confirmation like u90's #1), decode-mode lines as in 1.2.8.
5. **Inkling 2, thinking off (T4 + any serve client):** the answer's first text piece streams at once; a note-like
   opening ("The user is asking ...") is still held to its first line.
6. **saguaro-ds4 / saguaro-mm3:** load + answer each (untouched bar shared headers).
7. **saguaro-qfn (T4, CI):** sm_75 configure + build + load + answer (unchanged state; CI's job covers it).
8. **Windows + NVIDIA PC (if one is set up):** GLM automatic RAM tier near the pinning budget (#1366 follow-up) -
   never run on our fleet; ik2's Windows pinning half is NOT in (held).
9. **Intel Arc:** still not yet - `--backend intel` keeps refusing until the SYCL port (u90's Known issue stands).

## Open questions

1. **The u92b re-port** (the one that matters, same shape as u90's open 1): `ik2_main.cu` + `ik2_kernels.cu/.cuh` +
   `ik2_draft.cu/.hpp`, and with them the re-include of the four rdna `.inc` files + their tests + CMake blocks +
   `ik2_rdna.inc`, the renames of their bare `IK2_*` knobs (DIVERGENCE names the rule), the SETTINGS rows
   (`IK2_SPLIT_EARLY`, `IK2_ARC_TUNE`, the DRAFT_CONF/REST/TRUST/PFX_WIN/WIN_PROF rows) and INKLING2's AMD
   paragraph. Does 1.2.9 wait for it or does it ride 1.2.10? Nothing in this merge claims any of it.
2. **The Arc A770 row in SPEEDS.md** - kept as upstream's number with the held-tuning caveat spelled out; confirm
   at review (u90's B580 row set the precedent, but that one measured our shipped state).
3. **`serve/test_prompt_memo.py`**: the memo feature is long gone from our server (its deletion commit is
   history-simplified away); upstream keeps fixing it. Worth a line in DIVERGENCE before the next intake, or a
   re-port decision.
4. **rerere**: this merge ran with rerere off (`-c rerere.enabled=false`) so the rr-cache gained no entries this
   round - resolutions live only in the merge commit; say so if the house setup expects recordings.
5. **The metal env test** fails in any shell exporting `CUDA_VISIBLE_DEVICES` (CI does not). Unrelated to the
   intake; could read "no CUDA_VISIBLE_DEVICES" as "not set OR empty" - left untouched.
6. **`c19311d54`'s ik2 `IK2_PIN_ROOM_MB` wording** was renamed in the new header to `SAGUARO_IK2_PIN_ROOM_MB`
   (the name our main.cu has read since u90b); the port keeps the header as-is.

## File list (this branch's tree vs dev `23ce82cdf`, excluding `ref/` and `scratch/`)

26 files (+2188/-38): `CHANGELOG.md`, `CMakeLists.txt`, `docs/{DIVERGENCE,SPEEDS}.md`,
`cmake/glm_dsa.d/80-verify-commit.cmake` (new), `include/maya/core/win_pin_plan.hpp` (new),
`include/maya/sycl_compat/cuda_runtime.h`, `serve/{frontend,test_inkling2_nothink}.py`,
`src/core/{glm_dflash,glm_fast_path,glm_mtp}.cu`, `src/hy4/{hy4_kernels.cu,hy4_lane.cpp,hy4_lane.hpp}`,
`src/ik2/{ik2_lane.cpp,ik2_lane.hpp,ik2_rdna_at.inc,ik2_rdna_iq.inc,ik2_rdna_pf.inc,ik2_rdna_rg.inc}` (the four
.inc new), `src/ling/{ling_model.cu,ling_model.hpp}`, `tests/{win_pin_plan_test.cpp,
glm_dsa/glm_verify_commit_test.cpp,hy4_kernels_test.cu}`. Held, unchanged: `src/ik2/{ik2_main.cu,ik2_kernels.cu,
ik2_kernels.cuh,ik2_draft.cu,ik2_draft.hpp,ik2_rdna.inc}`; kept ours: `VERSION`, `README*.md`,
`docs/{SETTINGS,INKLING2}.md`, `serve/server.py`, `hf_badges.py`, `generate.cpp`.
