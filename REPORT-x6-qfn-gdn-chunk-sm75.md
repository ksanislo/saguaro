# X6 REPORT - QFN: the GDN chunked recurrence on Turing (sm_75)

Branch `saguaro/q1-x6-qfn-gdn-chunk-sm75` off `saguaro/dev` (c13dfb561). No GPU was run
here (this box has no nvcc/hipcc at all); everything below is CPU-only plus the git
archaeology that decided the shape of the work.

## 0. The finding that set the plan for this tree

The plan's premise - "the chunked WY kernel needs sm_80+" and "bring the chunked
recurrence to sm_75" - predates what the tree already holds. **The sm_75 port is
already in the base dev and already card-tested.** The chain, all read out of this
worktree's git history:

- The `pr/gdn-turing` work was merged in strata before the QFN engine drop: the
  development commits ride in the subtree history (e.g. `c758ba4db`, 11-10:
  "gdn sm75: 1.1x -> 1.75-2.0x - T/P tiles staged in shared memory, faster prep,
  no L2 prefetch, scratch at setup", measured on a T4), and the whole engine landed
  in the subtree drop `4f780fe71` (11-18, strata `81cdd6a1db`) with
  `engines/qfn/src/prefill/gdn_chunk_sm75.cuh` complete (537 lines, unchanged since).
- `docs/DIVERGENCE.md` item 11 (added 11-24 by `2da3029c8`) is the measured register:
  "GDN chunked recurrence ported to Turing - correct, parked by the 70 W cap ... the
  kernel 1.74-2.0x and its own phase 13.8 -> 8.3 s per 77K read, the read flat
  (+0.7 %; 2K +0.61 %, 8K +1.2 %) ... Answer-changing (FP16 hi/lo, KL 0.0061,
  top-1 96.78 %)."
- K1 step 2 (`24ee93d3b`) deliberately left `SAGUARO_GDN_CHUNKED_SM75` in the
  numerics-changing, opt-in set (not an arch-default flip).
- The G14 Pascal work the plan cites as prior art is in too (`776675dfd`,
  `8195aa33f`, merged as g14): `SAGUARO_GDN_CHUNK` for the Volta tier, refused on
  a Pascal by its own smem ceiling, with its CPU gate test.

So a re-port would be a duplicate. What the tree actually lacked, against the plan's
own checklist, was the **CPU test for the logic** (the Volta force has
`gdn_chunk_arch_gate_test`; the sm_75 path had only the card-side harness) and a
register line that names where the pieces live. That is what this branch adds. Every
plan requirement, verified against the base tree before writing anything:

| Plan asks | State in base | Where |
|---|---|---|
| chunked WY on sm_75 | present | `engines/qfn/src/prefill/gdn_chunk_sm75.cuh` (prep + scan, mma.m16n8k8 hi/lo) |
| `SAGUARO_*` switch, default OFF | present, off | `kernels.cu` static `chunked75` from `SAGUARO_GDN_CHUNKED_SM75`, unset = false |
| off = byte-identical | holds | env unset: the `else if` falls through to today's `gdn_rec_kh_kernel`/pipe path; `gdn_recurrence_reserve()` (called at `prefill.cpp:1545`) returns at the env test (`kernels.cu:2789-2790`) before touching CUDA |
| INFO counters that prove it ran | present | per-device gate line ("GDN prompt recurrence chunked on tensor cores ... on/off", scan occupancy); "GDN sm75 recurrence ran: N tokens in M calls" at the first call and every token doubling from 64K; one-line refusal when the gate says no |
| fallback exact | holds | `gdn_rec_chunked_sm75` returns `cudaErrorNotSupported` before sm_75 / `cudaErrorMemoryAllocation` without scratch -> the default kernel; `T < kGdnChunkedMin` (128) -> the scan |
| HIP builds (`check_hip_compat`) | holds | the .cuh's CUDA bodies and wiring sit in `#if !defined(__HIPCC__)` - since X6 step 1 the one thing outside the guard is its include of the host-rules header, which names no CUDA in code (comments only); `tools/check_hip_compat.py` rc 0 before and after this branch's edits |
| Metal untouched | holds | no Metal file includes the touched headers (the Metal `kernels.cu` grep hits are comment text) |
| serve layer | no change owed | the config's `env` dict reaches the engine (`engines/qfn/serve/server.py:4453`), the server env is inherited; `serve/qfn_engine.py` and `server.py` are not in this diff, so no re-extraction (`tools/saguaro/extract_qfn_engine.py` not run, source untouched) |
| exact vs the scan / the KL bar | not bitwise, by design | FP16 hi/lo drops the lo.lo term; the engine's own parity bar is (max abs diff) / (max abs value) < 1e-4 vs `gdn_rec_kh_kernel` (`gdn_rec_parity`, T = 1..32768, + FP64 to 8192), and the recorded answer bar is **KL 0.0061, top-1 96.78 %** (DIVERGENCE 11) - stated as the plan asks |
| P40 first class | holds + tested statically | the mma/ldmatrix asm compiles for every arch behind `__CUDA_ARCH__ >= 750` guards (a pre-750 build gets empty bodies - which is exactly why the runtime gate is cc-gated, and why `check_pre75.py` matters); a forced switch on a P40 logs the gate's "off" line plus one refusal line and the scan answers. `tools/check_pre75.py` rc 0 before and after |

`docs/PERF-LEDGER.md`, `logs/strata/FUTURE-IMPROVEMENTS.md` and `ref/PERF-LEDGER.md`
are not in this worktree (same note as the X4 report); the numbers above are quoted
from DIVERGENCE 11, which cites them. `ref/` here holds `glm.py`, `ling.py`,
`load.py` and `upstream-llama.cpp` - nothing GDN-related.

## 1. Step 1 (`81a29d2c6`) - the host rules become one header definition

New `engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp` (header-only, no CUDA,
the G14 `gdn_chunk.hpp` precedent: one definition for kernels, gate and test):

- `kGdnChunkedMin = 128` - moved out of `kernels.cu` unchanged (name, value, the RTX
  5090 short-chunk bench behind it written into the header), still the single floor
  both chunked forces dispatch on;
- `gdn_chunked_sm75_takes_cc(cc)` - the gate's cc half (`cc >= 75`: mma.m16n8k8 and
  ldmatrix are Turing instructions; a failed attribute query gives 0 and refuses;
  the occupancy half stays card-side in `gdn_chunked_sm75_ok`);
- `gdn_chunked_take(on, T)` - switch non-zero AND `T >= kGdnChunkedMin`.

`kernels.cu` dispatch and the `.cuh` gate now call these predicates. Same
short-circuit order, same values: a pure extraction - OFF stays byte-identical and
ON launches the same kernels with the same grids. The GPU-side files cannot be
compiled on this box (no CUDA toolkit), so the sm_75/sm_90 and PRE75 TU compiles of
`kernels.cu` and `gdn_rec_parity.cu` go on the manager's list below.

## 2. Step 2 (`312a0e0db`) - the CPU test

`engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp`, registered in
`engines/qfn/CMakeLists.txt` right after `gdn_chunk_arch_gate_test`, reads the header
(the one definition, no re-declared geometry):

- `kGdnChunkedMin == 128`;
- the cc gate: 75 (the T4 - the plan's card), 80/86/89/90/120/121 pass; 0 (failed
  query), -1, 60/61/62 (the P40 - the refusal is what keeps a forced switch alive
  there), 70/72/74 refuse; several edges pinned `static_assert`-tight;
- the dispatch predicate: OFF never asks, at any length (the byte-identical default);
  ON takes the chunked pair from exactly 128 tokens (127 -> false, 128 -> true) and
  `SAGUARO_GDN_CHUNKED=1` wins where both ask (dispatch order, noted at the rule).

## 3. Step 3 (`e78e9f847`) - the register line and the compliance runs

DIVERGENCE item 11's Where pointed at `gdn_conv()` - the conv stage, not the
recurrence. It now names the dispatch (`gdn_recurrence_variant` /
`gdn_rec_chunked_sm75_logged`), the `.cuh`, the new header + CPU test, the card test,
and the pre-Turing refusal behaviour. The recorded gains and numbers were not
touched.

## 4. Runs (CPU only, one module at a time; logs under `scratch/`)

Before touching anything (baseline):
- `tools/check_hip_compat.py` - OK (rc 0)
- `tools/check_pre75.py` - OK (rc 0, 167 Pascal-tier sources)
- `gdn_chunk_arch_gate_test` via g++ -std=c++20 -Wall -Wextra -Werror -Iengines/qfn/include - ok

After the edits:
- `gdn_chunk_sm75_gate_test` - g++ -std=c++20 and -std=c++17, both -Wall -Wextra
  -Werror clean, prints ok (`scratch/gdn_chunk_sm75_gate_test`, `..._test17`)
- CPU-only configure `scratch/b-x6` (`-DSAGUARO_BUILD_TESTS=ON`; the published tree
  has no `tests/CMakeLists.txt` so the suite default is off) - configure rc 0,
  build rc 0; `ctest -R gdn_chunk` -> 2/2 Passed (#16 the G14 gate test, #17 this one)
- full CPU ctest (78 tests): 76 pass (4 Skipped) + **2 failed: `pool_tasks_test`,
  `pool_cores_test`** - both link only `strata_kernels_cpu` and fail on this box's
  NUMA/affinity topology ("the workers sit on the topology's cores, in its order",
  2 virtual NUMA nodes under 40 container CPUs). Nothing in this diff is in their
  link line and `kernels.cu` is not even compiled with `SAGUARO_ENABLE_CUDA=OFF`:
  box-environment failures, recorded here; the card box's ctest is the gate.
- `tools/check_hip_compat.py` rc 0, `tools/check_pre75.py` rc 0 (`scratch/check_*_x6.log`)
- `engines/qfn/serve/server.py` and `serve/qfn_engine.py` unchanged -> no
  re-extraction owed; the whole diff is 6 files (below) plus this report.
  (The step 3 commit message says "5 files" counting from before its own landing.)

Files changed on this branch: `engines/qfn/include/strata/prefill/gdn_chunk_sm75.hpp`
(new), `engines/qfn/src/prefill/kernels.cu`, `engines/qfn/src/prefill/gdn_chunk_sm75.cuh`,
`engines/qfn/tests/prefill/gdn_chunk_sm75_gate_test.cpp` (new),
`engines/qfn/CMakeLists.txt`, `docs/DIVERGENCE.md`.

## 5. GPU tests left to the manager (none run here)

1. **Builds**: the sm_75 CUDA QFN build (`tools/qfn/build.sh`) and the HIP build
   (`build_hip.sh`) - both changed CUDA TUs (`kernels.cu`, and via it the `.cuh`;
   `gdn_rec_parity.cu` includes the same `.cuh`); a sm_90/sm_75 + PRE75 TU compile
   spot-check covers the extraction (step 1 touched CUDA sources this box cannot
   compile). The P40/sm_61 build needs CUDA 12.x. The **full ctest on the card box**
   belongs to this gate too: `pool_tasks_test` / `pool_cores_test` (the two failures
   of §4, this container's NUMA shape) must show green there (review nit).
2. **Parity**: `gdn_rec_parity` on a T4 - the bit checks (T = 1..4099), the sm75
   chunked checks at 2048/8192/32768 within 1e-4 of `gdn_rec_kh_kernel` (output and
   state, plus the non-finite poison check), and `--bench` for the per-token times.
3. **OFF identity**: greedy logits/tokens of a default run vs `SAGUARO_GDN_CHUNKED_SM75=0`
   vs unset - must be byte-identical (the plan's bit-identical-OFF bar).
4. **ON card test** (the "default OFF until the manager's card test" gate): on a T4
   with `SAGUARO_GDN_CHUNKED_SM75=1` - expect the per-device gate "on" line, the
   "GDN sm75 recurrence ran: N tokens in M calls" counters, and the same answer-quality
   check as the recorded run (KL 0.0061, top-1 96.78 % vs the scan; the ledger's bar
   the DIVERGENCE line quotes). Speed A/B: the kernel is 1.74-2.0x but the recorded
   4x-T4 read stayed flat under the 70 W cap; an uncapped Turing card is where the
   win would live. Per the plan's P40 clause: an exact-on-our-cards-nothing result
   that would win elsewhere belongs in logs/strata/FUTURE-IMPROVEMENTS.md
   "may win on other cards" (that log is not in this worktree).
5. **P40 first class**: forced `SAGUARO_GDN_CHUNKED_SM75=1` smoke on the P40 -
   gate "off" line + one refusal line, tokens identical to the default (the request
   must not die - the G14 lesson).
6. Optional: a Volta (sm_70) refusal smoke (the same one-line shape; 7.0 has mma but
   no ldmatrix, so the cc gate must stay at 75).

## 6. Open questions

1. The plan's PERF-LEDGER row ("the chunked WY kernel needs sm_80+", GDN ~8 % of a
   read) is stale for this tree - it predates the drop. Should the ledger (not in
   this worktree) be updated to point at DIVERGENCE 11 + the X6 gate test, or is the
   ledger closed by the parked verdict already?
2. Park or flip: with the recorded +0.7 % on capped reads and the +2 % bar on
   short/medium means, keeping the switch OFF on 4x-T4 looks right, but the plan's
   "every performance idea gets checked" wants the fresh card A/B (item 4 above)
   before the entry closes for good.
3. sm_80+ cards see both chunked switches, and `SAGUARO_GDN_CHUNKED=1` is tried
   first by the dispatch (and falls through to the sm75 kernel if it cannot launch).
   Intended as the long-term precedence? (The sm80 FP32 kernel is numerically closer;
   the sm75 one is hi/lo.) The header and test state the order; nothing decides it.
4. The `.cuh` header comment cited `bench/gdn-turing/gdn_t_bench.cu`, which never
   landed in this repo (strata-local bench); `gdn_rec_parity --bench` is the shipped
   timing harness. Resolved in the review fix round: the stale path is gone from the
   comment, the recorded times stay, the shipped harness is named instead.
5. `pool_tasks_test` / `pool_cores_test` fail on this container's NUMA shape (pre-
   existing, unrelated). If CI boxes share it, they deserve the same skip rule the
   house uses elsewhere; out of X6's scope, flagged for the record.

No GPU was touched (no CUDA/HIP binary, no engine run, no nvidia-smi). No path
outside the worktree was read or written; all command output and temp files are under
`./scratch/`. `serve/qfn_engine.py` untouched by hand and not re-extracted (its
source is untouched). Commits: `81a29d2c6`, `312a0e0db`, `e78e9f847`, this report.
