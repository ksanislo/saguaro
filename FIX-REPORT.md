# X6 FIX-REPORT - fixing the REVIEW-RESULT findings (round 2, branch `saguaro/q1-x6-qfn-gdn-chunk-sm75`)

Findings taken from `REVIEW-RESULT.md` (round 2, verdict FIX-FIRST, diff `c13dfb561..fc04cbf86`).
The one blocking finding (F1) is fixed and committed; both code/doc nits are fixed; the third
nit is recorded-not-fixed for the reason below. No GPU was touched (no CUDA/HIP binary, no
engine, no `nvidia-smi`); no path outside this worktree was read or written; every log and temp
file is under `./scratch/fix2/`. The round-1 fix report lives in git history (`fc04cbf86`).

## Finding -> action

| # | Finding | Action | Commit |
|---|---|---|---|
| F1 (blocking) | `gdn_chunk_sm75.hpp` has no `#pragma once` / include guard; `kernels.cu` includes it twice in one CUDA TU (directly at `:4`, and through `gdn_chunk_sm75.cuh:28` included at `kernels.cu:1229` inside the `#if !defined(__HIPCC__)` opened at `:709`), so **every CUDA build of `strata_prefill` dies** (`kernels.cu` is a source at `CMakeLists.txt:830`) with three redefinitions before any card test | **Fixed.** `engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp`: `#pragma once` added after the header comment, blank, includes - the placement and rule of all 12 sibling headers (`gdn_chunk.hpp:59`, `kernels.hpp:6`, `share_rules.hpp:7`). Per the review's recommendation the double-include probe is kept as the before/after gate: before the fix `g++ -std=c++17 -fsyntax-only` on the hpp-included-twice TU died rc 1 with exactly the three redefinitions, after it rc 0. HIP needed nothing (the `.cuh` include is compiled out there - single include), and no other consumer includes the header twice | `b9a93bc6e` |
| Nit 1 | REPORT:41 cited `prefill.cpp:1545` for `gdn_recurrence_reserve()`'s env-test return - `:1545` is the *call* site; the env-test return is in `kernels.cu` | **Fixed (reword).** The row now reads "called at `prefill.cpp:1545`" + "returns at the env test (`kernels.cu:2789-2790`) before touching CUDA" - both sites verified at HEAD (getenv `:2789`, `return` `:2790`). Documentation-only | `082afbbab` |
| Nit 2 | `gdn_rec_parity.cu:1040` comment still said "where **kernels.cu's** kGdnChunkedMin comes from" - since X6 step 1 the constant lives in the host-rules header (`hpp:30`) | **Fixed (comment).** Now "where kGdnChunkedMin (strata/prefill/gdn_chunk_sm75.hpp) comes from" - the header the sweep's floor is defined in (`kernels.cu:892` already names the move). Comment-only, no code change | `d1df4d441` |
| Nit 3 | `tools/check_hip_compat.py` prints a `SyntaxWarning` from its internal `exec` (rc 0 regardless) | **Not changed.** The review itself classes it "box noise, not a branch finding": the tool is untouched by this branch, the warning is its own `exec` quirk, and rc is 0. Editing a shared tool outside the plan's scope for a cosmetic warning on this box only would widen the diff for nothing; the review also re-ran it green as-is | - |

## CPU verification (all under `scratch/fix2/`, one at a time, no GPU)

- `g++ -std=c++17 -fsyntax-only -I engines/qfn/include scratch/fix2/double_include.cpp` (the
  hpp included twice, the `kernels.cu` CUDA pattern): **rc 1 before** with exactly the review's
  three errors at `hpp:29/39/45` (`double_include_before.log`), **rc 0 after**
  (`double_include_after.log`). The probe stays at `scratch/fix2/double_include.cpp`.
- `gdn_chunk_sm75_gate_test` rebuilt standalone: `-std=c++17` and `-std=c++20`, both
  `-Wall -Wextra -Werror`, rc 0, prints ok (`gate17.log`, `gate20.log`).
- CPU-only build dir `scratch/b-fix` (round 1's configure, unchanged): both gate targets rebuild
  rc 0 (`build_gates.log`); `ctest -R gdn_chunk` **2/2 Passed** (#16 arch gate, #17 sm75 gate).
- `tools/check_hip_compat.py`: rc 0 (`check_hip_compat.log` - the known internal `SyntaxWarning`
  appears, rc unaffected; the header sits in the HIP build's include set and still names no CUDA).
- `tools/check_pre75.py`: rc 0, 167 Pascal-tier sources (`check_pre75.log`).
- Nothing in this round touches `engines/qfn/serve/server.py` or `serve/qfn_engine.py`, so no
  re-extraction (`tools/saguaro/extract_qfn_engine.py` not run, source untouched).

## GPU tests left to the manager (none run here - no nvcc/hipcc on this box, cards serve other work)

The review's endorsed list, with its "blocked by F1" caveat now cleared:

1. **Builds**: `tools/qfn/build.sh` (sm_75), `build_hip.sh` (HIP - expected fine, single
   include), sm_90/PRE75 TU spot-checks of `kernels.cu` + `gdn_rec_parity.cu`, P40/sm_61 under
   CUDA 12.x, plus the **full card-box ctest with `pool_tasks_test`/`pool_cores_test` green**.
2. `gdn_rec_parity` on a T4: bit checks T = 1..4099, sm75 chunked at 2048/8192/32768 within
   1e-4 of `gdn_rec_kh_kernel` (output + state + non-finite poison), `--bench` times.
3. OFF identity: default vs `SAGUARO_GDN_CHUNKED_SM75=0` vs unset - byte-identical.
4. ON card test on the T4: gate "on" line, "GDN sm75 recurrence ran" counters, answer quality vs
   the recorded bar (KL 0.0061, top-1 96.78 %), speed A/B vs the parked 70 W-cap verdict.
5. P40 forced-switch smoke: gate "off" line + one refusal line, tokens identical to default.
6. Optional Volta (sm_70) refusal smoke.

Commits in this fix round: `b9a93bc6e` (F1), `082afbbab` (nit 1), `d1df4d441` (nit 2), this
report. No Co-Authored-By / Claude-Session / Assisted-by lines.
