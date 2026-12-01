# Review of pr-take-3 re-check (b48fcafa2..ba7230b82) - CPU-only, no GPU touched

MERGE-WITH-NITS

Re-review after the four fix commits (9a456c7e5, f2b7f59c6, 5df1605ef, 63a8a7ce9) on top of the reviewed take
(1f1c29811). All four earlier findings are genuinely fixed; nothing new blocks the merge. Findings first, then the
verification, then the manager list.

## Findings, by severity (all non-blocking)

1. **LOW (upstream-faithful, record for the u88 merge): the Qwen-form arm of a GLM-gated call still sends an
   undeclared field's key without the hold.** `serve/frontend.py:1702` (`args(prefix)` in the `<parameter=` branch)
   is unconditional, unlike the GLM branch's hold at `:1680-1684`. That arm cannot re-interpret smuggled markup as
   argument structure inside the call (`self.glm` is per-call, `:1666`, and the value's markup can only reach the
   `str`/`raw` arms as data), so nothing breaks the arguments object - which is the exact threat #1412 closes - and
   upstream gates identically (its diff also only holds the GLM branch). Note it if a future template pairs DSML with
   GLM (the case the FIX-REPORT flags alongside the now-fixed `jstr` arm).
2. **LOW (pre-existing, out of this diff's scope): the classes the base left below `serve/test_server.py:4079`'s
   mid-file `if __name__` (the base's own `:3969`) are still skipped by `python serve/test_server.py`.** The ported
   `GlmToolProtocol` itself now sits above it (`:3969`) and is found by a direct run (re-ran: 2 OK); CI's
   `unittest discover` is unaffected. Worth one housekeeping commit some day, not this PR's.
3. **LOW (upstream-faithful pattern): the per-device caches in the new CUDA path are unsynchronized statics** -
   `glm_dense_mv.cuh:332` (`st[64]`), `:384` (`cap[64]`), and `exl3.cu:2743`'s `thread_local known[64]`. Distinct
   int slots per device, plain stores, magic-statics for the `on`/`enabled` flags; the base's own
   `glm_fast.cu:5681` (`static const bool typed`) has the same shape. No fix asked.
4. **NIT: `DS4_EXL3_NT` values beyond the docs' 0..3 wrap silently** (`std::atoi(v) & 3`, `exl3.cu:2748` - `5` acts
   as `1`). Byte-identical to upstream's `exl3.cu` lines; the docs table (`docs/SETTINGS.md:2080-2086`) lists 0..3.

## The earlier findings - all answered

1. **reduce_rows (was FIX-FIRST/critical) - fixed and independently confirmed.** `glm_dense_mv.cuh:114-127` is now
   N separate butterflies (`o = 16,8,4,2,1`, `v[i] += __shfl_xor(v[i], o)`) - exactly `mv`'s `warp_sum_shfl`
   (`glm_fast.cu:68-71`) per row - with row `rr` read back at lane `rr*(32/N)`, matching the unchanged store at
   `:287-292`. My own CPU replay (`scratch/review2/reduce_verify.c`, 500 random warps per shape): for N = 1/2/4 every
   storing lane gets exactly its row's `warp_sum` bits; N=1 is bit-identical old-vs-new (the BF16 rows untouched);
   the shipped form models back to one lane-uniform value for every stored row, reproducing the symptom. The
   FIX-REPORT's reasons for not defaulting off (root cause fixed; the smem gate keeps the fleet off the path) are
   sound - see the manager list for what still guards the feature.
2. **The `jstr` held-prefix leak - fixed and the fix is complete across the arms.** While `sunknown` holds, every
   `jstr` piece is buffered (`serve/frontend.py:1749,1762`), released only through `_jval` -> `_raw_prefix`'s check
   (`:1624-1635`): clean close `:1748-1750`, close-scan `:1797`. Values that arrive whole take the `raw` arm, which
   ran the check all along (`:1782`, `:1800`); an undeclared name can never enter the un-held `str` arm (that needs
   `sdeclared.get(pname) == "string"`, `:1687`, while the hold needs `pname not in self.sdeclared`, `:1680`). The new
   test (`serve/test_server.py`, `test_streaming_quoted_value_of_a_held_field`) pins both directions and passes with
   the suite; and with shipped templates `scheck_unknown` needs a non-empty `props` (`:1608`), which `dsml=True`
   strips (`:1518`) - the doubly-unreachable note in the FIX-REPORT is right.
3. **Test below main - fixed**: class above the block, direct run finds it (2 OK).
4. **Identity claims - reworded**: `docs/SETTINGS.md:104` and the CHANGELOG 1.2.5 #1413 line now say CPU-verified +
   the mixed-width fix + the owed on-card check, not settled fact.

## Checked and clean (brief's list)

- **Feature-OFF byte-identity.** #1413: `SAGUARO_GLM_DENSE_MV=0` returns at `glm_dense_mv.cuh:379-383` and a
  sub-sm_80 card at `:388-396`, before any state; `glm_fast.cu:5693-5695` is inside `#if !defined(MAYA_USE_HIP)`
  (HIP builds compile neither line); a failed launch marks nothing done (`:431-433`), so `mv`'s kernels keep their
  exact job assignment. #1428: unset env -> mask 0 -> every launch site takes the original template (`exl3.cu`
  `if (single) ...`, `:2765-2768`, `:2797-2803`, `:2814-2820`, `:3360-3366`); NT is `if constexpr`-separated in the
  HIP arm of `load_tiles`, the CUDA arm byte-identical. #1412: `reject_tool_protocol=False` -> `scheck_unknown` False
  -> `sunknown`/`sjval` never set -> `_raw_prefix` returns "" and `_close_scan`'s three-arm split partitions exactly
  as the base's two-arm test did - same bytes, same events. #1417 is timing-only.
- **#1417 wake correctness.** `gen_`/`quit_` still checked every spin (`ds4_pool.hpp:102-105`); only the deadline
  read is throttled (`:107-108`), so a batch wakes on the spin that sees it and the sleep transition slips by 256
  pause-spins (microseconds against `spin_us_ = 200`); the `sleeping_`/cv handshake is untouched; `mu_` is taken
  exactly once per path (`:109-111`) - no nested acquire of a non-reentrant lock anywhere in the diff.
- **stdout/threads.** The two new stderr lines are single-`fprintf` one-liners, once per process (`glm_dense_mv.cuh:
  393-394`) or once per (device, width) on cards that would run the feature (`:346-348`) - silent on every current
  Saguaro card; nothing new on the serve side.
- **Generated file.** `serve/qfn_engine.py` is not in the diff; re-running `tools/saguaro/extract_qfn_engine.py` left
  the tree clean (byte-identical); `engines/qfn` untouched.
- **Tests exercise the change.** `GlmToolProtocol` 5 cases x stream/non-stream plus the new jstr test (216 OK); the
  ported end token equals upstream's literal via `IM_END`; `tests/ds4_pool_test.cpp` covers the pool's
  going-to-sleep wake; #1413/#1428 have no CPU coverage by nature - the on-card checks below guard them.
- **Upstream fidelity.** `exl3.cu`'s added lines are upstream #1428's verbatim except the documented `#include
  <string>`; `glm_fast.cu` and `ds4_pool.hpp` match #1413's/#1417's hunks (modulo the `SAGUARO_GLM_DENSE_MV` rename);
  `glm_dense_mv.cuh` differs from #1413's only in `reduce_rows` - the one intended deviation, matching FIX-REPORT.
- **Base/skip claim re-run.** `v1.1.88` and all four `origin/pr/<n>` heads are not ancestors of HEAD - nothing was
  skippable; the plan's "post-u88" premise still doesn't hold, so the merge of `saguaro/q1-u88-merge` must re-check
  the four hunks (FIX-REPORT open question 1 stands).
- **Names/hygiene.** `rename_upstream.py --check` clean over all eight touched paths (`DS4_EXL3_NT` kept as the plan
  asks); `check_hip_compat.py` clean; no secrets and no repo-external paths in any committed content; no
  `Co-Authored-By` / `Claude-Session` / `Assisted-by` trailers in the twelve commits; upstream authors kept on the
  four ports (yezeguang, Kanorin, Josef Gattermayer, J); one commit per PR + CHANGELOG.

## Re-run here (CPU only, one module at a time; no nvcc/hipcc in this fence, nothing GPU executed)

- `tests/ds4_pool_test.cpp` (`g++ -std=c++17 -O2 -pthread -I src/ds4`): all passed.
- `serve.test_server`: **216 OK**; `python serve/test_server.py GlmToolProtocol`: 2 OK; `serve.test_inkling2_frontend`:
  **45 OK** (skipped=1).
- `scratch/review2/reduce_verify.c` (my own replay, gcc): ALL OK - see finding 1 above.
- `tools/check_hip_compat.py`, `tools/saguaro/rename_upstream.py --check`, `tools/saguaro/extract_qfn_engine.py`: all
  clean / byte-identical.
- **tests.yml python job on a clean checkout** (`git archive HEAD` into `scratch/review2/checkout`, the venv Python,
  logs under `scratch/review2/`): check_hip OK; `glm_memory_test` OK; `ds4_cpu_prepare_rows_test` + stub OK;
  `ling_unit_test` ALL PASSED; `hy4_tp_summer_test` PASS; Server discover **Ran 1365, OK (skipped=16)** (the coder's
  1364 + the new jstr test); tools discover **Ran 1542, OK (skipped=84)** (llama.cpp sparse checkout absent here, as
  for the coder).

## Manager list (GPU - unchanged from FIX-REPORT.md, restated)

1. saguaro-ds4 build with #1417 + the lane profile (the vDSO clock read should be gone).
2. sm_75 build of `glm_fast.cu` (which now also compiles the reduce fix on CUDA) and `tools/hip_syntax_check.py` over
   the touched TUs (`glm_fast.cu`, `exl3.cu` - the NT arms are HIP code).
3. 9070 XT (gfx1201) A/B of `DS4_EXL3_NT=1/2/3` (identical outputs, tok/s) before any config turns it on - the
   author's figures are gfx11.
4. sm_80+ A/B + KL/top-token identity check for #1413 - blocking for trusting the feature (no shipped card takes the
   path meanwhile), and it now also re-times the honest N-butterfly reduce.
5. File the upstream #1413 `reduce_rows` bug report (draft in FIX-REPORT.md; the port has intentionally diverged from
   upstream until it lands).
