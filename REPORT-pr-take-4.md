# PR-TAKE-4 (1.2.7, take-now): upstream #1446 #1449 #1461 #1462 #1463 onto dev (saguaro/qfn-first @ 3cc532d49)

Per ./PLAN-pr-take-4.md and ref/REPORT-u90-preview.md section 4's short list. Five upstream PRs, one commit each with
the upstream author kept (`git commit --author`; the PR refs were already in the shared object store, no fetch needed;
diffs taken as `git diff <fork-base> origin/pr/<n>` into `scratch/prs/pr<n>.diff` and applied with `git apply -3
--exclude='docs/*'`). Saguaro names everywhere they reach the environment, no new `MAYA_` in anything added,
`tools/saguaro/rename_upstream.py --check` passes, the bare `DS4_*` upstream spellings kept where the rename layer
leaves them. SETTINGS.md rows for every new switch, CHANGELOG 1.2.7 draft with only the user-visible lines. **No GPU
was run: this box has no nvcc / no ROCm (only nvidia-smi, which was never run), so the sm_75 builds and the HIP
compiler checks stay with the manager - list in section 4.** Nothing outside the worktree was read or written; all
temp files live under ./scratch/.

Commits (oldest first; authors kept as upstream wrote them):

| Commit | PR | Upstream author | What landed |
|---|---|---|---|
| `78a31e3d1` | #1446 | Lasse | glm CPU lane: `SAGUARO_GLM_CPU_PIN_1S` / `SAGUARO_GLM_X3_OVERSUB`, both off |
| `f01ef2d72` | #1449 | Ivan Rossi | gfx90a wave64 target + non-UTF-8 `product_name` fallback (setup.py, serve/telemetry.py) |
| `c2a323546` | #1461 | Josef Gattermayer | `SAGUARO_DS4_HC_MSN` / `DS4_HC_MSN`, opt-in off |
| `1f7d71f94` | #1462 | Josef Gattermayer | `DS4_ROUTE_WARP`, `SAGUARO_DS4_X_EARLY` / `DS4_X_EARLY`, `DS4_PUB_FOLD`, DS4_ROUTER_ROWS pair, all off |
| `84a4dd7a4` | #1463 | Josef Gattermayer | `SAGUARO_DS4_KV_ONE` / `DS4_KV_ONE`, `SAGUARO_DS4_FIN_FOLD` / `DS4_FIN_FOLD`, both off |
| `c6ac2b2b9` | - | - | CHANGELOG 1.2.7 draft: three lines (gfx90a, installer fix, the opt-ins as one line) |
| `9c5f2eaaa` | - | - | tools/test_hip_archs.py: gfx90a now expected accepted, pinned wave64 beside gfx908/gfx906 |

## 1. Per-PR: what moved and every deviation

**#1446 (glm, `src/core/glm_fast_path.cu`)** - applied clean. `MAYA_GLM_X3_OVERSUB` -> `SAGUARO_GLM_X3_OVERSUB`,
`MAYA_GLM_CPU_PIN_1S` -> `SAGUARO_GLM_CPU_PIN_1S` (our GLM settings are read as bare `getenv("SAGUARO_GLM_...")`, no
ds4_env-style fallback; matches `SAGUARO_GLM_CPU_PIN` beside it). Two SETTINGS.md rows between the
`SAGUARO_GLM_WIN_LANES` and `SAGUARO_GLM_WIN_CPU_MERGE` rows, upstream wording. Both off: the OFF paths keep the old
floor-division split and the old lane placement; the pinned-on note prints `glm fast:` (our existing prefix).

**#1449 (HIP build + installer)** - `cmake/hip_backend.cmake` (gfx90a into `_maya_hip_wave64` + comment),
`include/maya/hip_compat/intrinsics.hpp` (`__gfx90a__` sdot4 branch) applied clean; `serve/telemetry.py` and
`setup.py` (the two `except (..., UnicodeDecodeError)`) clean. The `maya.py` hunk hand-landed in `saguaro.py`'s
`HIP_ARCHS_WAVE64` - dev's WAVE64 comment wording kept (dev dropped upstream's "; experimental" tail; only the arch
tuple and the CDNA 2 clause moved). INFO: v1.1.88 carries a duplicated `# gfx942 ...` comment line in
hip_backend.cmake; upstream's PR inherits it, we kept it (not ours to fix). Upstream's PR ships with its own
`tools/test_hip_archs.py` still expecting gfx90a rejected - fixed in `9c5f2eaaa` (open question 3).

**#1461 (DS4_HC_MSN; `ds4_kernels.cu`/`.cuh` clean, `ds4_model.cu` hand-merged)** - new `hc_msn` kernel (a window's
hc_mix + hc_split_pre_norm in one launch, 1024-thread blocks), the `DS4_HC_MSN` parse (needs `DS4_HC_FUSE=2`, <= 32
mixes), its byte-for-byte load check `hc_msn_check` (1/3/kWin rows, first+last layer per device, NaN-filled outputs)
and the two launch sites. Dev's DS4_HC_FUSE is the older variant **without upstream's `hc_q8`** (our fused split
always rounds x to int8 - the load already refuses a non-GGUF), so: the check's `const bool q8 = hc_q8;` became
`true` (commented), its log names q/qd plainly, and the FFN launch keeps our `hc_fuse_win ? d.xq8 : nullptr` args.
Log lines carry our `saguaro ds4:` prefix, env comment `(SAGUARO_DS4_HC_MSN)`. SETTINGS row `SAGUARO_DS4_HC_MSN`.

**#1462 (router tail; all three source files hand-merged)** - `x_copy_block` + `gemv_f32_pair_tok_kernel` + the
pair-kernel `DS4_ROUTER_ROWS` 2/0 path + `router_rows_env()` refactor + `route_pair_arrive` (PUB_FOLD publish) +
`warp_topk` arms in both `route_pair_kernel` blocks + the `route_pair()` env reads + `gemv_f32_pair` signatures +
`Dev::pub_cnt` (+ its `dalloc`) + the X_EARLY parse. Conflicts resolved by union: our `RouteTurbo tr` / `pf` lines
kept (pub_cnt between `rp.T` and them); dev **carries no MAYA_MIXED_HELPER lead** (no `rh_lead`/`preq` here - that
cluster was never taken), so the x_early gate dropped upstream's `!rh_lead` clause and reads its xdst off
`reqs + slot` directly, which is exactly what `rp.req` is (commented at the site); our dev `DS4_HC_FUSE` log line and
`(SAGUARO_DS4_HC_MIX_SPLIT)` comment kept against theirs' `hc_q8` versions. Names kept as upstream: bare
`std::getenv("DS4_ROUTE_WARP")` / `("DS4_PUB_FOLD")` (as `DS4_ROUTER_ROWS` already is), X_EARLY via `ds4_env` (reads
`SAGUARO_DS4_X_EARLY` first). SETTINGS rows: `DS4_ROUTE_WARP`, `SAGUARO_DS4_X_EARLY`, `DS4_PUB_FOLD`; upstream's
`DS4_ROUTER_ROWS` row update has no landing site (our SETTINGS.md cut the upstream INDEX_TC/ROUTER_ROWS table), its
new pair-kernel coverage was said in the `SAGUARO_DS4_ROUTE_FUSE` row instead (open question 5).

**#1463 (KV_ONE / FIN_FOLD; kernels clean, model hand-merged)** - `kv_rows_kernel` (+ host `kv_rows`, false where it
does not cover the case), the `sparse_attn_kernel` `kFin` template + `sparse_attn`'s `fin`/`fin_done` params, and in
`attn_core`: the `qp` / `kv_one` attempt around the old ring_to_ext+finish+ext_to_ring triple (fallback keeps them,
with the pending q finish first), the `fin_fold ? &fo : nullptr` few-queries pass and the `if (!fd) finish(o_r, ...)`,
and the q-rotation deferral (`fin_fold && kv_one && !l.mtp` -> `d.q_fin*`) in the `wp.nrow == 0` arm. Dev's
attn_core kept its shape throughout; `saguaro ds4:` prefixes, `(SAGUARO_DS4_FIN_FOLD)` / `(SAGUARO_DS4_KV_ONE)`
comments. SETTINGS rows for both (`SAGUARO_` spellings, read via `ds4_env`).

`serve/qfn_engine.py` untouched and no need to re-derive it: nothing in these PRs touches `engines/qfn` or
`serve/server.py`. VERSION stays `1.2.6-dev` (house rule: releases bump it, this is a draft section).

## 2. Runs here (one module at a time, all CPU-only, in the /opt/llm/saguaro venv python)

- `tools/check_hip_compat.py` - **rc 0** (after all five ports; no new unmapped CUDA name, no void* walk).
- `tools/check_pre75.py` - **rc 0** (scans the Pascal-tier engines - saguaro-ik2 / qfn - none of which these PRs touch).
- `tools/saguaro/rename_upstream.py --check` - **CHECK OK** ("2050 files read; nothing to rename"; the listed
  collisions/exceptions are the pre-existing ones).
- `python -m unittest discover -s tools -p "test_*.py"` (the plan's tools suite, tests.yml's step) - first run at the
  five+CHANGELOG commits: **1586 tests, 1 failure** - `test_hip_archs.test_rejects_unsupported_and_prefix_matches`
  still expected gfx90a rejected (#1449 made it a wave64 target; upstream left its own test stale). Fixed (see
  `9c5f2eaaa`), then: `tools.test_hip_archs` alone **6 ok**, and the full tools suite re-run green:
  **1587 tests, OK (skipped=84)**. Logs: `scratch/tools-suite.log`, `scratch/tools-suite2.log`.
- Build attempt: `command -v` finds **no nvcc and no ROCm tooling** on this box (nvidia-smi exists and was never
  run). The sm_75 builds and the ROCm syntax check are therefore owed, not skipped by choice - the pr-take-3
  precedent. `tools/hip_syntax_check.py` needs `SAGUARO_HIP_SYNTAX_ROCM`, unset here.

## 3. What was NOT run and cannot be here (no GPU, no CUDA/HIP compiler - the manager's list)

1. **sm_75 CUDA builds of the touched engines**: `saguaro-glm` (glm_fast_path.cu changed) and `saguaro-ds4`
   (ds4_kernels.cu/.cuh/ds4_model.cu changed). New code to watch: `std::clamp` + the lambda statics in x3_jobs
   (#1446), `hc_msn_kernel`/`kv_rows_kernel`/`route_pair_arrive`/`x_copy_block` and the templated `kFin` sparse
   attention (#1461-63).
2. **`tools/hip_syntax_check.py --rocm <copy>` on the two ds4 files + glm** (host + device passes) - gfx1201 arch;
   the PRs' kernels use only names the hip_compat layer maps (check_hip_compat says so), the compiler confirms.
3. **RX 9070 XT (gfx1201) DS4 rows - every opt-in ON vs OFF with the SAME tokens** (greedy identity + tok/s; all
   six default off, so an untouched start is the baseline itself):
   - `SAGUARO_DS4_HC_MSN=1 SAGUARO_DS4_HC_FUSE=2`: the load prints "CUDA0 HC msn check ... the two launches' bit for
     bit" for 1/3/16 rows and decode answers are identical to `=0`; a start without `HC_FUSE=2` must refuse.
   - `DS4_ROUTE_WARP=1` with `SAGUARO_DS4_ROUTE_FUSE=2`: same picks (verify-window rounds answer-identical).
   - `SAGUARO_DS4_X_EARLY=1` with `SAGUARO_DS4_ROUTE_FUSE=2` and `DS4_ROUTER_ROWS` = 2 and 0 (and with the default
     1, where it must stay inert for multi-row windows): same bytes; include a CPU-lane/helper request so x actually
     travels, and `--parallel` rows (the `wp.nrow == 0` gate means only solo windows take it).
   - `DS4_PUB_FOLD=1` with `SAGUARO_DS4_ROUTE_FUSE=2`: same publish order under the mailbox/CPU-lane path - stress
     `--parallel` and drafts for a missed or double publish (the arrival count must be 0 between launches).
   - `SAGUARO_DS4_KV_ONE=1`: decode answers identical; confirm the DSpark block keeps its ring as it was (draft
     rounds) and `--parallel` / multi-attn rows untouched.
   - `SAGUARO_DS4_FIN_FOLD=1` with `SAGUARO_DS4_KV_ONE` both 1 and 0 (with =0 only the output finish folds):
     identical answers.
   - all of the above ON together (each pair claims independence; the HC/ROUTER folds share nothing but streams).
4. **GLM box (CPU lane, 1-socket if it is one - the old pr-eval-2 open question)**: `SAGUARO_GLM_CPU_PIN_1S=1`
   (the "CPU lane 1-to-1 pinned" line, decode tok/s vs off), `SAGUARO_GLM_X3_OVERSUB=1..4` vs 0 (answers same -
   job-to-run mapping is a regrouping, upstream says order only; a greedy run says it plainly), both together.
5. gfx90a parity (upstream's 16/16 set on an MI210) - not our card; only if the manager wants the claim checked.

## 4. Open questions

1. **Merge order with u90-merge**: these are v1.1.88/89-era hunks hand-landed on dev's diverged ds4 files (dev has
   no `hc_q8`, no `rh_lead`/MAYA_MIXED_HELPER lead, RouteTurbo/prefetch in `RoutePair`). The u90-preview report's
   cheaper order (merge u90 first, re-land pr-takes after) did not happen; a u90-merge now re-conflicts exactly
   these spots - its author must re-check them against these five commits rather than take upstream's side.
2. **`!rh_lead` clause owed back**: if dev ever takes the mixed-helper-lead cluster, the `xe` gate here must regain
   `!rh_lead` and the xdst must follow `preq` again - the site is commented.
3. **Upstream #1449 breaks its own test** (`tools/test_hip_archs.py` expected gfx90a rejected) - ours fixed; worth a
   line back to upstream.
4. **rerere**: the repo has rerere on, so the three ds4 conflict resolutions were recorded into the shared
   rr-cache (preimages + resolutions). Expected to match nothing new (they are keyed to these exact hunks), but a
   later u90-merge may see them auto-applied - flag before that merge if unwanted.
5. **DS4_ROUTER_ROWS docs**: upstream updated its SETTINGS row; our tree's SETTINGS.md has no such row (the table
   was cut in the rename-era restructure). I said its new pair-kernel coverage in the ROUTE_FUSE row instead -
   confirm that's the house wish, or want the row created.
6. `#include <algorithm>` for `std::clamp` is not spelled out in glm_fast_path.cu (neither were the file's other
   `std::find`/`std::min({...})` users): compiles transitively today, the sm_75 build is the arbiter.
