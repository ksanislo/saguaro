# X6 FIX-REPORT - fixing the REVIEW-RESULT findings (branch `saguaro/q1-x6-qfn-gdn-chunk-sm75`)

Findings taken from `REVIEW-RESULT.md` (verdict FIX-FIRST, diff `c13dfb561..737a0ce1f`). One
blocking finding (F1) fixed and committed; all three nits addressed (two by change, one by
handoff wording). No GPU was touched (no CUDA/HIP binary, no engine, no `nvidia-smi`); no path
outside this worktree was read or written; every log and temp file is under `./scratch/fix/`.

## Finding -> action

| # | Finding | Action | Commit |
|---|---|---|---|
| F1 (blocking) | `gdn_rec_parity` cannot resolve the `.cuh:28` include of `strata/prefill/gdn_chunk_sm75.hpp`: the target has no `target_include_directories` and links only `CUDA::cudart`, and it compiles in **every** CUDA build (guard `SAGUARO_ENABLE_CUDA AND NOT SAGUARO_HIP_GFX906`), so `tools/qfn/build.sh` dies at `gdn_rec_parity.cu:594` before any card test | **Fixed.** `engines/qfn/CMakeLists.txt`: `target_include_directories(gdn_rec_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)` added at the `add_executable` (the `dma_batch_parity` house precedent directly above it), with a comment naming why (only the runtime is linked, so `strata_prefill`'s PUBLIC dir never reaches it). HIP and Metal need nothing, as the review found: the target is CUDA-only, `kernels.cu` sits in `strata_prefill` (PUBLIC include dir), no Metal file touches `gdn_chunk_sm75` | `988184689` |
| Nit 1 | REPORT:44 "every byte of the .cuh and its wiring sits in `#if !defined(__HIPCC__)`" over-claimed since step 1 (the host-header include deliberately sits outside the guard) | **Fixed (reword).** The table row now says the CUDA bodies/wiring are guarded and the one thing outside is the include of the host-rules header, which names no CUDA in code | `0f0c75498` |
| Nit 2 | Stale `bench/gdn-turing/gdn_t_bench.cu` citation in `gdn_chunk_sm75.cuh:25-26` ("drop it when the file is next touched" - this round is that touch, and the fix report asks for the cheap nits) | **Fixed (dropped).** The comment keeps the recorded T4 times (prep 1.8 ms + scan 8.5 ms vs 17-18 ms at T = 8192), attributes them to strata's `gdn_t_bench` without claiming an in-repo path, and points at the shipped harness (`gdn_rec_parity --bench`). Report open question 4 marked resolved. Comment/markdown only | `0e5923fdb` |
| Nit 3 | `pool_tasks_test` / `pool_cores_test` accepted as this container's NUMA environment, "but the card-box ctest must still show them green" | **Nothing to fix in code** (they link only `strata_kernels_cpu`; `kernels.cu` is not compiled with CUDA off). The requirement is now explicit in the report's manager list (item 1): the full ctest on the card box is part of the build gate and the two pool tests must show green there | `0ad10df2f` |

## CPU verification of the F1 fix (all under `scratch/fix/`, one at a time)

- `g++ -std=c++17 -fsyntax-only` on `scratch/probe.cpp` (the header alone): rc 1 without `-I`,
  **rc 0 with `-I engines/qfn/include`** - exactly the dir the CMake line adds to the target
  (`probe-noinc.log`, `probe-inc.log`).
- `g++ -std=c++17 -fsyntax-only scratch/probe2.cpp` (the `.cuh` the way `gdn_rec_parity.cu`
  includes it): still dies at exactly `gdn_chunk_sm75.cuh:28` without the dir
  (`probe2-noinc.log`) - the failure mode the fix removes for nvcc builds.
- CPU-only configure `scratch/b-fix` (`cmake -S engines/qfn -B scratch/b-fix
  -DSAGUARO_BUILD_TESTS=ON`): rc 0 (CMake parses the edited file in full even with CUDA off).
- Build of both gate targets: rc 0. `ctest -R gdn_chunk`: **2/2 Passed** (#16
  `gdn_chunk_arch_gate_test`, #17 `gdn_chunk_sm75_gate_test` - the plan's CPU logic tests).
- `tools/check_hip_compat.py`: rc 0 (re-run once more after the nit-2 comment touch: rc 0).
- No `check_pre75.py` re-run owed: F1 touches only CMake wiring, nit 2 only a comment - the
  167-source Pascal-tier scan saw the same CUDA text before and after (`check_hip_compat` also
  re-confirms the HIP view).

## GPU tests left to the manager (none run here, none runnable here - no nvcc/hipcc on this box)

Endorsed list = REPORT section 5 as amended by nit 3, with the F1 caveat now cleared:

1. **Builds** - the F1 blocker is gone: `tools/qfn/build.sh` (sm_75) and `build_hip.sh`, the
   sm_90/PRE75 TU spot-checks of `kernels.cu` + `gdn_rec_parity.cu`, P40/sm_61 under CUDA 12.x;
   **plus the full ctest on the card box, `pool_tasks_test`/`pool_cores_test` green** (nit 3).
2. `gdn_rec_parity` on a T4: bit checks T = 1..4099, sm75 chunked at 2048/8192/32768 within
   1e-4 of `gdn_rec_kh_kernel` (output + state + non-finite poison), `--bench` per-token times.
3. OFF identity: default vs `SAGUARO_GDN_CHUNKED_SM75=0` vs unset - byte-identical logits/tokens.
4. ON card test on the T4: gate "on" line, "GDN sm75 recurrence ran" counters, answer quality vs
   the recorded bar (KL 0.0061, top-1 96.78 %), speed A/B vs the parked 70 W-cap verdict.
5. P40 forced-switch smoke: gate "off" line + one refusal line, tokens identical to default.
6. Optional Volta (sm_70) refusal smoke.

Commits in this fix round: `988184689` (F1), `0f0c75498` (nit 1), `0e5923fdb` (nit 2),
`0ad10df2f` (nit 3), this report. `engines/qfn/serve/server.py` untouched, `serve/qfn_engine.py`
untouched by hand, no re-extraction owed. No Co-Authored-By / Claude-Session / Assisted-by lines.
