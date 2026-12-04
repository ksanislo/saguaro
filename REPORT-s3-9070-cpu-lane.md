# S3 - RX 9070 XT: decode is CPU-lane-bound - fewer experts on the CPU - REPORT

Branch `saguaro/q1-s3-9070-cpu-lane`, base `dev`. Per the plan: estimates from the survey numbers first, then
code behind switches (all default off), INFO counters, CPU tests. QFN first, then GLM - the plan's lever list
addresses those two engines; DS4 and Ling were not touched this round (their lanes are separate code, and the
survey measured no counters there to price a lever on). **No GPU was touched and none exists here** (no
CUDA/HIP headers either, so the engine `.cpp/.cu` files cannot compile locally - see "Not verifiable here").
The card runs are listed for the manager at the end.

## Estimates (docs/S3-9070-CPU-LANE.md, commit e2e967ac2)

Priced on `ref/SURVEY-single-card-20261203.md` (mortar: 16 GB RX 9070 XT, 8-core 9800X3D, AVX-512 in use; QFN
42.5 tok/s, GLM 19.4 with 78 lane experts = 19.5 of 49 ms):

| lever | estimate on mortar | built as |
|---|---|---|
| (a) residency | ~+3.5-5.5 tok/s per GiB freed (QFN 354 UD-Q4 slots/GiB; GLM ~143 experts/GiB at the 7.5 MiB slot) | `SAGUARO_QFN_RESIDENCY=1`, GLM residency line always on an incomplete pool |
| (b) CPU/PCIe split | ~+4-5 tok/s streaming HALF the misses (PCIe 5.0 ~55 vs pool ~40 GB/s; d~0 on a compute-bound 8-core lane) | QFN: `PcieModel` summary line every 128 balanced windows; GLM: `SAGUARO_GLM_LANE_INFO=1` |
| (c) mixed precision | ~+1-1.5 tok/s for the coldest 30% at a smaller quant, KL-bounded | `SAGUARO_QFN_COLD_QUANT` / `SAGUARO_GLM_COLD_QUANT` - plans REPORTED, not applied (no second-quant kernels) |
| (d) multi-token rows | ~-13% lane bytes at 0.4 draft overlap (QFN); ~+1 tok/s GLM at 1.33x/1.74x/3.5x rows | QFN: `multi-token rows:` bench line; GLM: `glm win:` run line + `SAGUARO_GLM_MTP_LANE=1` |

## What changed, step by step

| step | commit | what |
|---|---|---|
| 1 | e2e967ac2 | `docs/S3-9070-CPU-LANE.md`: the four levers priced on the survey's numbers, each with the run that decides it |
| 2 | 7280a8557 | QFN (a): `engines/qfn/include/strata/core/residency_report.hpp` - the VRAM at the cache sizing broken into regions PRICED IN EXPERT SLOTS (reserve, prompt-path buffers, draft head, pipeline windows, context state at --max-context, slot-granularity waste, the freed-GiB slope); `SAGUARO_QFN_RESIDENCY=1` (off) prints it at the load |
| 3 | 2d0086460 | QFN (b): `PcieModel` moved verbatim to `strata/core/pcie_model.hpp` (the `batch_rows.hpp` pattern, so a CPU test pins the plan it makes) and gained `summary()` / `summary_due()`; `verify.cpp` prints `saguaro verify: pcie balance:` every 128th balanced window - the fitted pool/GPU costs and whether the split follows the fits yet (the survey's "check the plan's inputs on this card" from the server log) |
| 4 | 500637fc7 | QFN (c): `strata/core/cold_quant_plan.hpp` - greedy hot->cold, the coldest taken resident downgraded when the next does not fit, KL-bounded (`SAGUARO_QFN_COLD_KL` 0.0007, `_KL_BUDGET` 0.01); `SAGUARO_QFN_COLD_QUANT=<fraction>` (off) prints the plan and says the kernels are not built; the sized-slot side (`open_sized`) already holds mixed sizes |
| 5 | 73ae45a13 | QFN (d): `ExpertDispatch::multi_groups` / `multi_rows`, counted at both run sites of `expert_pool_dispatch_multi` by `count_multi_jobs` (`strata/core/multi_rows.hpp`); the bench stats gain `multi-token rows: N CPU experts served 2+ token rows (M rows, K blob reads saved)` |
| 6 | 3cdab0169 | GLM (a): `maya/core/glm_residency_report.hpp`; `fast_setup` prints `residency: N of M experts resident (P%) - pool X GiB, Y MiB a slot; Z left to the CPU lane and PCIe; each 1 GiB freed buys S slots a layer (E experts)` on any incomplete pool (a complete one already says so) |
| 7 | f98050d2c | GLM (b): `maya/core/glm_lane_report.hpp`; `SAGUARO_GLM_LANE_INFO=1` (off) prints every 2,000 lane experts `lane info: X CPU + Y PCIe RAM experts a token (lane Z ms, R ms a CPU expert against C planned[, the lane runs over: streaming more would help / under: the lane could take more]; PCIe P); of 1..8 the plan sends:<k1..k8>` - the realized split against the plan, past the retime window |
| 8 | 430e00cdc | GLM (c): `maya/core/glm_cold_quant_plan.hpp` (the QFN planner's sibling, kept apart because the builds are apart); `SAGUARO_GLM_COLD_QUANT=<fraction>` (off) ranks by the seeded route counts (profile heat, else index order - the line says which) and prints the plan at the warm-up, reported not applied (uniform-stride pool: a sized-slot side and the kernels are card work) |
| 9 | ebf5dfc71 | GLM (d): `maya/core/glm_win_merge.hpp` counts `win_cpu_merged`'s 2+-token experts, rows and reads saved; `FastStats::win_groups` / `win_rows` / `mtp_lane` carry them to the driver's new `glm win:` line; `SAGUARO_GLM_MTP_LANE=1` (off) lets the draft (NextN) layer take the lane (it was skipped in `fast_cpu_lane_setup`, so its misses always streamed while the lane idled), with a load line and per-token draft-layer entries in the `glm win:` line |
| 10 | 0d9a5eb38 | `docs/SETTINGS.md`: the six new switches (GLM lane-info / cold-quant / MTP-lane; QFN residency / cold-quant), each naming its INFO line and its test; CHANGELOG 1.2.9-draft bullet "The CPU lane's levers, measured before they are moved" |

Default-off honesty: every switch only adds printed lines or counters EXCEPT `SAGUARO_GLM_MTP_LANE`, which
moves work (draft-layer misses the CPU lane may now compute instead of streaming - the same lane kernels the
trunk layers use, the same answer-quality contract as any lane split). `SAGUARO_PCIE_BALANCE` was already on
its own opt-in; the new summary line rides it. Nothing else changes any answer: the cold-quant planners are
REPORTED, not applied - both engines say so in the INFO line.

## What was verified here (CPU only)

- New CPU tests, each `c++ -std=c++20 -O2 -Wall -Wextra -Werror -I <include>` + run:
  qfn `residency_report_test`, `pcie_model_test`, `cold_quant_plan_test`, `multi_rows_test`;
  main `glm_residency_report_test`, `glm_lane_report_test`, `glm_cold_quant_plan_test`, `glm_win_merge_test`.
  All registered in their CMake (qfn's `if(EXISTS ...)` block; the main `foreach(_t ...)` list), so `ctest`
  builds and runs them on any box.
- Wiring blocks that cannot compile here (no CUDA headers) compile-checked against same-typed stubs:
  `scratch/s3/wire_check*.cpp` - the generate.cpp residency/cold-quant blocks, the `lane_drift_check` block,
  the `fast_warm` cold-quant block, the `win_cpu_merged`/`fast_service` counter blocks. The printed lines from
  the stubs read sane against the survey's shape (e.g. `lane info: 70.0 CPU + 31.7 PCIe RAM experts a token`).
- `tools/check_hip_compat.py` and `tools/check_pre75.py` green after every step (HIP builds by construction:
  no CUDA names outside guards, no new device code at all - the changes are host-side counters, INFO lines
  and pure headers).

## Not verifiable here - the manager's card runs (mortar, RX 9070 XT)

1. Build both engines; `ctest` the four new qfn tests and the four new main tests.
2. QFN default-off check: a normal load and `--bench` run show no `residency:`, no `cold quant:` line, and the
   bench line `multi-token rows:` appears ONLY with drafting on (it prints when 2+-token jobs ran at all).
3. QFN (a): `SAGUARO_QFN_RESIDENCY=1` at the load - check the region figures against `nvidia-smi`/the sizing
   line; the freed-GiB line should match 354 UD-Q4 slots/GiB.
4. QFN (b): `SAGUARO_PCIE_BALANCE=1`, server log - the `pcie balance:` line every 128 windows; on mortar
   expect the fit to show the pool's `d` (per-PCIe-expert pool cost) near 0 and the plan streaming most
   misses; then the A/B the survey asked for: `--pcie-frac 1` vs the auto split, tokens matched, tok/s.
5. QFN (c): `SAGUARO_QFN_COLD_QUANT=0.4` and `=0.6` - the `cold quant:` line's counts; answers must not move
   (report-only) - one token-match run proves it.
6. GLM (a): on an incomplete pool the load prints the `residency:` line; check N of M against the pool line's
   slots x layers.
7. GLM (b): `SAGUARO_GLM_LANE_INFO=1` with `generate` (the line rides `lane_drift_check`, the REPL's per-input
   hook - see open question 2): expect ~70-80 CPU experts a token on mortar and the over/under note; then
   `SAGUARO_GLM_PCIE_SHARE=1` A/B at the same load - if the line said "runs over", streaming should win.
8. GLM (c): `SAGUARO_GLM_COLD_QUANT=0.4` at the warm-up - the plan line; with a profile
   (`SAGUARO_GLM_USAGE`/the loaded counts) the ranking note should drop the index-order tail.
9. GLM (d): drafting on, default - the `glm win:` line should fire (rows > groups); then
   `SAGUARO_GLM_MTP_LANE=1` A/B: the draft layer's `/tok` on the line, acceptance unchanged, tokens within
   the lane-vs-device tolerance (run `SAGUARO_GLM_CPU_LANE_CHECK=<mtp il>` once with the switch on - the env
   picks any layer whose lane format is set, and the switch is what sets the draft layer's).
10. KL gate before ANY cold-quant APPLY round: the plans are arithmetic only; a real 0.01-KL budget claim
    needs the quant-pair KL measured per expert (`tools/`' KL harness), on cards, first.

## Open questions

1. The GLM lane INFO line's PCIe count is a proxy: `(misses - disk_reads) - cpu_experts`, clamped at 0 -
   promotions and the skip paths can shave it; the manager should read the first line on mortar against the
   `glm stat:` totals before trusting the split.
2. `SAGUARO_GLM_LANE_INFO` rides `lane_drift_check`, which `generate`'s REPL calls per input line; the serve
   loop does not call it. A server-side line means calling it (or the same count) from the serve cadence -
   deliberately not done here to leave the serve path untouched.
3. `SAGUARO_GLM_MTP_LANE`: the route kernel takes the per-layer plan the same way for the draft layer, but
   the draft layer's lane answers have never been CHECKed on a card (`CPU_LANE_CHECK` defaults to a trunk
   layer). Run it on the draft layer once before trusting a tok/s delta.
4. The cold-quant plans both report, not apply: qfn needs the second-quant GPU kernels (the sized-slot arena
   already exists there), GLM needs a sized-slot side AND kernels. The plan headers are what the apply round
   reuses unchanged.
5. `residency_report` (qfn) prices at the uniform slot; a `--expert-cache-per-layer`/profile run sizes slots
   per layer and the line's slot figures are then the average price, not each layer's.

REPORT-*.md / PLAN-*.md are held by the manager's shared `.git/info/exclude` - committed with `git add -f`,
the house way. No GPU touched; `serve/qfn_engine.py` unchanged.
