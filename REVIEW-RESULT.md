# Review of `git diff 3191ad330fdd62193559aca4c766c8eee7d36b67..HEAD` (S3 9070 CPU-lane, 11 commits)

MERGE-WITH-NITS

Review-only: nothing edited, no code touched. Everything below was checked in this worktree;
the eight CPU test modules the plan names were each compiled with
`c++ -std=c++20 -O2 -Wall -Wextra -Werror` and run (one at a time): qfn `residency_report_test`,
`pcie_model_test`, `cold_quant_plan_test`, `multi_rows_test`; main `glm_residency_report_test`,
`glm_lane_report_test`, `glm_cold_quant_plan_test`, `glm_win_merge_test` - all pass.
`tools/check_hip_compat.py` and `tools/check_pre75.py` green at HEAD. No GPU was touched; no GPU
binary, engine or nvidia-smi was run.

## Findings, by severity

**M-1 (medium) - the `SAGUARO_QFN_RESIDENCY` hoist changes stderr under another opt-in, with
the S3 switches off.** `engines/qfn/src/program/generate.cpp:7057` hoists
`const int64_t prefill_mib = owned_prefill_mib();` out of the auto-sizing branch, but the lambda
prints `saguaro generate: SAGUARO_OWNED_PRICE=exact: ...` when that (older, existing) opt-in is
set (`generate.cpp:7051`), and the nested call in the multi-GPU explicit branch stayed
(`generate.cpp:7276`). With `SAGUARO_OWNED_PRICE=exact` plus an explicit `--expert-cache`:
single GPU, a line now prints that used to be silent; with a layer split, it prints twice; inside
the auto branch the line moved ahead of the branch's other output. Decisions are safe -
`o.prefill_chunk`, `pf_borrow`, `srcp`, `ss` are not mutated between 7057 and the original site
(verified: last `srcp` write is 6931) - so cache sizing is unchanged; only report stderr moves.
`mtp_bind` (7060-7068) is also now evaluated on every load: `MtpDrafter::bind_bytes`
(`engines/qfn/src/core/mtp.cpp:614`) is read-only (`fopen`/`ftell` on the vocab file), so no
behaviour, just work. With default env the path stays byte-identical (the lambda returns
silently), but the plan's "byte-identical with the feature OFF" promise does not hold for that
opt-in combination. Fix: hoist a value and keep the print at the original site (or gate it).

**N-1 (nit) - `PcieModel` was not moved "verbatim".**
`engines/qfn/include/strata/core/pcie_model.hpp:72` has `for (int j = k; j < 4; ++j) std::swap(...)`
where the base (`expert_source.hpp`, commit 2d0086460's parent) has `for (int j = 0; ...)`. The two
are equivalent - after Gauss-Jordan step `k-1` the columns `< k` are exactly zero on rows `>= k`,
so the extra swaps swap zeros - and `pcie_model_test` passes, but commit 2d0086460 and the report
("moved verbatim to strata/core/pcie_model.hpp") misstate an edit a future audit would rely on.

**N-2 (nit) - the GLM residency line counts spare slots as resident experts.**
`include/maya/core/glm_residency_report.hpp:35` `resident()` caps at `n_expert`, but
`src/core/glm_fast_path.cu:2025-2031` feeds it `nsl[il]`, which includes `gf::kSpares`
(`glm_fast_path.cu:1897` subtracts them elsewhere): "N of M experts resident" overstates by the
spares per layer on an incomplete pool. Report-only, and REPORT item 6 asks the manager to check
N of M against the pool line - the overcount should be named there or `kSpares` subtracted.

**N-3 (info) - the S3 (d) counters and their lines are not switch-gated.**
`engines/qfn/src/core/expert_source.cpp:5571-5574` and `:5620-5623`, and the
`win_cpu_merged` block `src/core/glm_fast_path.cu:3398-3406`, always count. Their INFO lines
(`generate.cpp:26778-26781` "multi-token rows:", `src/program/generate.cpp:2674-2682` "glm win:")
fire only when 2+-row lane jobs actually ran - drafting on - so default-off drafting output is
unchanged; the report discloses this (manager items 2 and 9). Consistent with the plan's
"INFO counters", noted for the byte-identical rule.

**N-4 (nit) - the two engines read the same knob shape differently.**
QFN validates the cold-quant fraction and warns (`generate.cpp:7386-7389`); GLM silently ignores
`<= 0` / garbage (`src/core/glm_fast_path.cu:5114`) and silently re-reads `1` as `0.999`
(`glm_fast_path.cu:5115` `std::min(0.999, ...)`), so `SAGUARO_GLM_COLD_QUANT=1` - what SETTINGS
quotes as the example - plans a 0.999-fraction instead of refusing.

**N-5 (nit) - unsynchronized read of `F->tokens`.**
`src/core/glm_fast_path.cu:5342` and `:5350` read plain `uint64_t tokens`
(`src/core/glm_fast_state.hpp:982`, incremented on the decode path at `glm_fast_path.cu:10783`)
from the REPL thread. A formal data race, the same contract as the pre-existing timing read at
`glm_fast_path.cu:5202`; benign on this target for an INFO line, a relaxed atomic would settle it.

**N-6 (nit) - the QFN cold-quant planner sizes at raw blob bytes.**
`generate.cpp:7404-7405` builds `cq_blobf` from `blob_bytes(l)` while the budget it plans against
uses the 256-padded `ExpertCache::slot_stride` (`generate.cpp:7399-7401`): the plan's "fits"
bytes are a shade optimistic per slot on a native pack. Report-only (kernels not built).

**N-7 (nit) - shadowing trap.** `src/core/glm_fast_path.cu:3404` `uint64_t ent` shadows the
window's `int ent[kWinMax][8]` in `win_cpu_merged`; legal (scoped to the `if` block, later uses
see the array) but a landmine.

**N-8 (nit) - doc count mismatch.** REPORT step 10 says "the six new switches", the CHANGELOG
bullet says "all eight"; SETTINGS.md adds 5 rows plus the `_KL`/`_KL_BUDGET` knobs.

## Checked clean (brief's checklist)

- **Generated file:** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` show zero diff -
  no regeneration question arises; nothing under `serve/` changed.
- **Default-OFF paths:** every new block is gated on its env (`generate.cpp:7353/7385`,
  `glm_fast_path.cu:4053/5114/5331`); with `SAGUARO_GLM_MTP_LANE` off,
  `(Ly.mtp && !mtp_lane)` (`glm_fast_path.cu:4058`) is the old `Ly.mtp` skip, and the split
  `lane_drift_check` keeps the old `cal_key.empty()` continue before the drift logic
  (`glm_fast_path.cu:5352`). Cold-quant planners print only; no decision consumes them. The only
  OFF-path delta is M-1 (plus N-3's drafting-gated lines).
- **Locks / threads / stdout:** no new mutexes; `lane_drift_check` runs lock-free from the REPL
  (`src/program/generate.cpp:1341`, its only caller); new counters are relaxed atomics
  (`glm_fast_state.hpp:954`) or per-thread plain counters matching existing ones
  (`multi_misses`/`multi_entries`); every new line is one `fprintf` of a complete line - no
  interleaving. `PcieModel::summary_due` rides `Verifier::pcie_balance_window`, which already
  mutates the model there (same thread).
- **Tests really exercise the change:** each test includes and pins the shipped header
  (`count_multi_jobs`, `count_win_merge`, both `plan_cold_quant`s, the report classes,
  `summary_due`); registrations at `engines/qfn/CMakeLists.txt:769-805` and
  `CMakeLists.txt:840` match the existing pure-test patterns. All eight compile `-Werror` clean.
  The wiring inside `generate.cpp`/`glm_fast_path.cu` cannot compile here (no CUDA headers) - the
  coder's `scratch/s3/wire_check*` stubs cover it as the report says; the builds remain card work.
- **Bounds/indexing:** profile pairs are range-checked at load
  (`engines/qfn/src/core/expert_cache.cpp:131`), so `blob_full[(size_t) pr.first]` is in range;
  GLM ranks only layers it enumerates; `plan_k` matches `lane_plan`'s nibble layout
  (`glm_fast_path.cu:3942-3956` vs `include/maya/core/glm_lane_report.hpp`); `plan_cold_quant`
  terminates (each iteration advances `i` or flips one `is_small`), and `u_n` is zero-initialised.
- **Paths/secrets:** no absolute paths, hosts or credentials anywhere in the added lines; new env
  reads match surrounding style.

## Left to the manager (GPU - not run here)

Per REPORT: both engine builds + `ctest` (incl. the eight modules above on the card); QFN
default-off proof, `SAGUARO_QFN_RESIDENCY=1`, `SAGUARO_PCIE_BALANCE=1` summary + `--pcie-frac`
A/B, `SAGUARO_QFN_COLD_QUANT` 0.4/0.6 with a token-match run; GLM `residency:` line check,
`SAGUARO_GLM_LANE_INFO=1`, `SAGUARO_GLM_COLD_QUANT=0.4`, drafting-on `glm win:`, and the
`SAGUARO_GLM_PCIE_SHARE=1` / `SAGUARO_GLM_MTP_LANE=1` A/Bs with
`SAGUARO_GLM_CPU_LANE_CHECK=<mtp il>` on the draft layer; the KL harness before any cold-quant
apply round. M-1 is best verified on that build: a single-GPU `--expert-cache` load with
`SAGUARO_OWNED_PRICE=exact` shows the extra (and, with a layer split, doubled) line.
