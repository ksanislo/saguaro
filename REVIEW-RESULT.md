# Code review - PR-TAKE-4 (1.2.7 take-now: upstream #1446 #1449 #1461 #1462 #1463)

MERGE-WITH-NITS

Reviewed `git diff 3cc532d4995db8d1c01c0b28329f6ba33e85cb54..HEAD` (8 commits, 13 files, +850/-56) against
PLAN-pr-take-4.md and REPORT-pr-take-4.md. No code edited. Runs (CPU-only, one module at a time, /opt/llm/saguaro
venv): `tools/check_hip_compat.py` rc 0, `tools/check_pre75.py` rc 0, `tools/saguaro/rename_upstream.py --check`
CHECK OK, `python -m unittest discover -s tools -p "test_*.py"` **1587 tests, OK (skipped=84)** - exactly the
report's numbers (logs: scratch/review-hipcompat.log, scratch/review-pre75.log, scratch/review-rename.log,
scratch/review-tools-suite.log). No GPU touched; `command -v` confirms no nvcc/hipcc/rocminfo here, so the report's
"owed, not skipped" claim for the builds holds.

## Findings by severity

### Medium - owed before 1.2.7 ships (not defects in this diff; the plan defers them to the manager)
1. The sm_75 CUDA builds of `saguaro-glm`/`saguaro-ds4`, the `tools/hip_syntax_check.py` passes, and the RX 9070 XT
   A/B of all six DS4 opt-ins plus the two GLM ones have not been run anywhere yet (no compiler, no GPU on this box -
   verified). REPORT section 3's manager list is complete and matches what this diff adds; nothing in it is missing.
   Merge to dev is fine; the CHANGELOG 1.2.7 section should not close until those rows run.

### Low - nits
2. `src/ds4/ds4_kernels.cu:4494` - the `else // (=2, a window's rows)` comment on the rows-kernel branch of
   `gemv_f32_pair_t` is stale after #1462: `DS4_ROUTER_ROWS=2` now takes the `pair_tok` branch above (4490), and the
   else is the default `rows_env == 1` path. Comment only; behaviour correct.
3. `src/ds4/ds4_model.cu:4171` - the `DS4_HC_MSN` guard `(2 + g.hc) * g.hc > 32` admits hc 2/3, but
   `hc_msn_kernel` (src/ds4/ds4_kernels.cu:623) inlines only the hc==4 sinkhorn split (the `mx[8 + lane]` slots).
   Safe in practice: `hc_msn_on` requires `hc_fuse_win` (4166) and the HC_FUSE load guard already refuses
   `g.hc != 4` (4150), and `hc_msn_check` would fail the start anyway - it fails safe, not silently wrong.
   Upstream parity; a one-word `g.hc != 4` in the msn guard would make it explicit.
4. `docs/SETTINGS.md:1308` - the plan's "SETTINGS.md rows for every new switch" holds for all eight new switches
   (210-213 GLM, 1305-1311 DS4); the upstream `DS4_ROUTER_ROWS` row update has no landing site here (the table was
   cut in the rename-era restructure) and its pair-kernel coverage was folded into the `SAGUARO_DS4_ROUTE_FUSE` row.
   That is REPORT open question 5 - a house-style call, not a defect.

### Info
5. REPORT open question 6 is resolved: `src/core/glm_fast_path.cu:39` already has `#include <algorithm>`, so the
   `std::clamp` at 3046-3049 is spelled out; no sm_75 build risk from it.
6. `src/ds4/ds4_model.cu:14923` - `hc_msn_check`'s rnd `(float)(int)(st % 2001u - 1000u) / 250.0f` relies on
   unsigned wrap plus the implementation-defined unsigned->signed conversion; it is the repo's existing pattern
   (five other sites, e.g. 15065) and fine on gcc/clang. Not new.
7. The duplicated `# gfx942 ...` comment in `cmake/hip_backend.cmake:22-23` is pre-existing (context in this diff),
   as the report says.

## What was verified (no findings)

- **OFF paths byte-identical.** Every switch gates before behaviour changes: `x3_jobs` keeps the old floor-division
  split and index decomposition verbatim in the `x3_oversub == 0` else-arms (src/core/glm_fast_path.cu:3046-3053,
  3075-3078, 3088-3091; `cg_den`/`cd_den` equal the old inline `std::max` terms); `SAGUARO_GLM_CPU_PIN_1S` is a
  static-false skip (4157-4187); `msn = fuse && hc_msn_on && ...` falls back to the original `if (ms) ... else ...`
  and `if (fuse) hc_split_pre_norm` (ds4_model.cu:23846-23865, 23958-23980); `xdst == nullptr` gives `bx = 0` and the
  old grids (ds4_kernels.cu:4484-4495); `route_pair` nulls `pub_cnt` when `DS4_PUB_FOLD` is off and still launches
  `publish_kernel` (4253-4265); `kv_one` short-circuits before `kv_rows` and the fallback keeps the three launches in
  the original order (ds4_model.cu:23565-23574); `fin == nullptr` keeps `kFin=false` and `if (!fd) finish(...)`
  (23604-23607); `xc == false` keeps route_pair's x store (ds4_kernels.cu:3429).
- **hc_msn_kernel bit-parity** with `hc_mix_kernel` + `hc_split_pre_norm_kernel`: the mix loop matches
  `hc_mix_value` (ds4_kernels.cu:365 vs 672, kThreads=256 stride), the manual 8-warp reduction matches `block_sum`
  (90-106 vs 680-694), the norm block matches block 0 verbatim (548-577 vs 628-657), the split warp matches block 1
  (580-618 vs 660-691), and the fence/atomicAdd/ld_fresh/cnt-reset pattern matches `hc_mix_split_kernel`
  (478-489 vs 697-709). `hc_msn_check` (ds4_model.cu:14906-15045) compares every output byte at load on 1/3/kWin
  rows, first+last layer per device, NaN-filled outputs - a misordered split reads NaN, not luck.
- **route_pair_arrive** (ds4_kernels.cu:3321-3335) reproduces `publish_kernel`'s writes and order exactly for the
  nullptr-resp case (3494-3503); `route_pair_kernel` has no early return that skips arrive - all three paths end at
  it (3431, 3466, 3491); the all-threads `__threadfence_system` + `__syncthreads` + thread-0 atomic ordering is
  sound; `pub_cnt` is zeroed by `dalloc` (ds4_model.cu:2875-2888, 4889) and freed through `d.allocs` (5930).
  `warp_topk` (3356-3376, 3448-3468) uses the same total order (largest score, lowest index) as the block-wide rule,
  so the same picks.
- **kv_rows_kernel** (ds4_kernels.cu:2800-2822) matches `ring_to_ext_kernel` (2750-2756), `finish_kernel<false>`
  (340-346) and `ext_to_ring_kernel` (2789-2796) line for line. The ring is modular: block r reads slot
  `(p0 + r) % n` and rewrites that same slot, so the two in-block `__syncthreads` are necessary and sufficient;
  cross-block collision needs `r' = r + n`, out of grid. The `q` blocks (r >= n) match `finish_kernel<false>` with
  v = r - n; the host guards refuse packed/int8 finish (5548-5555).
- **sparse_attn kFin** (ds4_kernels.cu:2108-2112): no early return before the fold's `__syncthreads` (checked the
  whole kernel body); the fold only happens on the few-queries plain-kernel path, every other path (BF16/mtp, WMMA,
  V100 T==1, packed rows, `attn_gh_launch`) leaves `*fin_done = false` and the caller runs `finish` - same bits.
- **q_fin deferral** (ds4_model.cu:23905-23911 -> 23563-23569): set only when `wp.nrow == 0 && !l.mtp`, and the
  `attn_core` call follows with nothing in between that can return false (23924-23926), so the flag is always
  consumed by the next launch on the same stream; the fallback re-runs `finish(d.q, ...)` first. No stale-flag path.
- **X_EARLY**: `reqs` is `cudaHostAllocMapped` (ds4_model.cu:5525-5531); the alignment/pitch guards
  (ds4_kernels.cu:4484-4485) fall back to route_pair's store when unmet; the extra-block copy count matches
  `cdiv(k/4, kThreads)`; `*x_copied` is initialised false on every path including the mixed-BF16/F32 fallback
  (4478, 4568).
- **x3_jobs oversubscription** is a bijection: `job = i*(2*GQ*CG) + c*2*GQ + r*GQ + q` over i<n, c<CG, r<2, q<GQ
  covers [0, a) exactly, and `j2 = i*CD*DQ + c*DQ + q` covers [a, b); counters stay within kRuns (CG/CD <= 16).
- **Locks/threads/stdout**: no mutexes added; all env reads are function-local statics (thread-safe init); every new
  log line is a single `fprintf(stderr, ...)` with the house `saguaro ds4:` / `glm fast:` prefixes - no interleaving.
- **Generated file rule**: `serve/qfn_engine.py`, `engines/qfn/` and `serve/server.py` are untouched by the diff, so
  no re-derivation was owed, as the report claims.
- **Names/docs**: no new `MAYA_` in anything added (only report prose and the pre-existing `_maya_hip_wave64` cmake
  var); bare `DS4_ROUTE_WARP`/`DS4_PUB_FOLD`/`DS4_ROUTER_ROWS` match the existing rename-layer exceptions and
  `rename_upstream.py --check` passes; SETTINGS rows exist for all eight new switches; CHANGELOG 1.2.7 has exactly
  the three user-visible lines; VERSION stays 1.2.6-dev.
- **test_hip_archs.py:43-52** really exercises #1449: `probe()` feeds the real `cmake/hip_backend.cmake` parser
  through `cmake -P`, and the new `test_wave64_archs_accepted` pins gfx90a accepted beside gfx908/gfx906. The
  removal of gfx90a from the reject list is the correct fix for upstream's stale test (report open question 3).
- **Hygiene**: no paths outside the repo and no secrets in the diff; authors kept per PR (Lasse, Ivan Rossi, Josef
  Gattermayer x3); one commit per PR plus CHANGELOG/test-follow/REPORT commits; the report's run claims all
  reproduced exactly.

## GPU tests left to the manager (per REPORT section 3, confirmed complete)
sm_75 builds of saguaro-glm and saguaro-ds4; `tools/hip_syntax_check.py --rocm` on the two ds4 files + glm;
9070 XT same-token A/B for `SAGUARO_DS4_HC_MSN` (with HC_FUSE=2, and refusal without), `DS4_ROUTE_WARP`,
`SAGUARO_DS4_X_EARLY` (ROUTER_ROWS 2/0/1), `DS4_PUB_FOLD` (parallel + drafts), `SAGUARO_DS4_KV_ONE`,
`SAGUARO_DS4_FIN_FOLD` (KV_ONE both ways), all together; GLM box `SAGUARO_GLM_CPU_PIN_1S` and
`SAGUARO_GLM_X3_OVERSUB=1..4`; gfx90a parity only if the claim is to be kept.
