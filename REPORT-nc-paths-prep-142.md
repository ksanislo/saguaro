# REPORT-nc-paths-prep-142 — NemoChonk speed paths on other cards: ready for a card run

Base `saguaro/q1-int-141l` (`9cb6cab422`). CPU only throughout: no GPU binary was run, no
`nvidia-smi`, no engine start. Commits, one per plan step: `af2f87b18c` (1), `818e55dc22` (2),
`eb4c539c2d` (3), `7652fb1d73` (4), `ffa7786591` (5).

## What changed

**Step 1 — inventory** (`docs/nc-speed-paths-inventory.md`): every `dev::settle` switch
(`models/nemochonk/model/nc_dev.hpp:17-27`, parsed `nc_dev.cpp:447-463`, decided
`nc_dev.cpp:481-495` pre-change), what it needs, and whether sm_61 / HIP gfx1201 have the code.
Headlines: `STEP` and `READ_TC` need CUDA sm_75+ tensor cores (`kernels/attn_tc.cuh:32-60`,
`__CUDA_ARCH__ >= 750`, else `__trap()`; HIP stubs at `kernels/step_tab.cu:9-23` and
`kernels/read_attn.cu:20-27`); `PICKS` and `MOE_READ` need the CUDA-only MMQ library
(`models/nemochonk/CMakeLists.txt:116-128`); `GDP_SCAN` (`kernels/gdp_scan.cu`) and `MMVQ`
(native multi-column kernels on HIP, `nc_ops_gpu.cu:157-169`) run on CUDA and HIP. The
non-`settle` switches (`FUSE_*`, `MMVQ_IL`, `GDP_FUSED`, `GDP_ROLLBACK`, GDP chunk tiers) are
listed with their existing decline/fallback guards; their defaults are untouched.

**Step 2 — impossible paths cannot be switched on**
(`models/nemochonk/model/nc_dev.hpp:35-70`, `nc_dev.cpp:472-538`): a pure `CardCaps`
(backend + arch key: CUDA `major*10+minor`, HIP `gfx1201`→1201; plus whether the MMQ library
is in the build) and `speed_path_runnable()` / `measured_cards()`. `settle()` now applies the
old unset default (`measured` = every named card CUDA sm_75) and then clamps any explicit
request the build/cards cannot run to off, with one stderr line, e.g.
`[nemochonk] NEMOCHONK_READ_TC requested but this build/card cannot run it (CUDA sm_75+ tensor cores) - off`.
One incapable card vetoes a path for the whole set; a card that will not answer gates
everything off; an empty `devs` set (describe before bind) still decides nothing, as before.
`moe::pick_wide()` follows the clamped `picks`.

**Step 3 — card tool** (`tools/card_tests/nc_paths.py`): plain (all eight switches off),
each of the eight alone (`STEP`=1 eager, `PICKS`, `MOE_READ`, `GDP_SCAN`, `READ_TC`, `MMVQ`,
`FUSE_QUANT`, `FUSE_NORM`), and `all` (`STEP`=2 recorded plus the other seven) — one server
load per arm on its own port via `cardrun` (test config, env inherited per load), stopped
after every arm and in a `finally`. Per arm: step time from streamed-token gaps at 1 row and
4 concurrent rows, a 4,000-token read (`park_build.build` over `/tokenize`, timed as a
`max_tokens=1` ask), and KL / top-1 vs the plain arm (`ds4_w4a8_kl`'s `rows`/`compare`, plus a
`top_logprobs[0]` agreement). Prints one table, writes `<out>/results.json`, stops at
`--deadline-minutes` (default 15). `GDP_FUSED`/`GDP_ROLLBACK` are not arms: they shape verify
windows only, which `rc2_window` already measures.

**Step 4 — defaults verified unchanged** (note in `docs/nc-speed-paths-inventory.md`): the
unset arms are the pre-change ones (`nc_dev.cpp:513`, `:525`); the gate only touches explicit
requests on incapable builds; the key is capability, never a product name. No default was
changed, so no unmeasured switch ships on.

**Step 5 — CPU tests**: `models/nemochonk/tests/nc_dev_settle_test.cpp` (registered as
`nemochonk_nc_dev_settle_test` in `models/nemochonk/CMakeLists.txt`, compiling `nc_dev.cpp`
directly, CPU backend) and `tools/card_tests/test_nc_paths.py`.

## Tests run (CPU only, one at a time)

- `g++ -std=c++17 -Wall -Wextra -I models -o scratch/nc_dev_settle_test …` then run:
  **45 checks pass** (runnable table for sm_75/sm_61 ± MMQ library, gfx1201, HIP-unnamed,
  fake, CPU; mixed-set vetoes; `measured_cards`; `settle({})` decides nothing;
  `settle({0})` on CPU clamps all six explicit requests off with log lines; unset-default
  child process: all switches off).
- `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_nc_paths.py -v`: **15 tests, OK**
  (arm env, env restore, step/median/read math, top-1 by key, summarize, table).
- Builds of the changed GPU file only, no execution: `nvcc` (CUDA 13.1) `-c` of
  `models/nemochonk/model/nc_dev.cpp` with and without `NEMOCHONK_MOE_READ=1`: **OK**;
  HIP: `tools/hip_syntax_check.py` configured once (gfx1201, stopped before its 668-file
  sweep), then only `nc_dev.cpp`'s compile-database command with `-fsyntax-only`: **exit 0**
  (warnings only, incl. the pre-existing `nodiscard` ones). The other changed files have no
  HIP part: `docs/*`, `tools/card_tests/*.py`, the CMake test registration and the C++ test
  (CPU backend).
- Not run: the CMake configure/build of the new test target (the direct `g++` compile above
  uses the same sources and include path the registration names); `nc_paths.py` against a
  live server — that is the card run below.

## What still needs a card (manager)

Run, per card (4× T4, 2× T4, 1× P40, 1× RX 9070 XT), with the test build:

```
SAGUARO_TEST_EXE=<build> /opt/llm/saguaro/.venv/bin/python tools/card_tests/nc_paths.py <nc config> --port <own>
```

and read off, from its one table + engine log:
1. Step 1-row and 4-row ms, and 4,000-token read ms/tok/s, plain vs each single vs `all` —
   decide which switches turn on by default on sm_61 and on gfx1201 (defaults must stay off
   until these numbers exist; step 4).
2. Whether any arm's engine log shows a `cannot run it … - off` line — expected for `STEP`,
   `READ_TC` on sm_61/HIP and `PICKS`/`MOE_READ` on HIP; any other line is a bug in the
   capability table.
3. KL (mean/max) and top-1 agreement vs plain for every arm — in particular `GDP_SCAN` and
   `MMVQ` on sm_61/HIP, which the gate now lets through explicitly.
4. The full `hip_syntax_check.py` sweep and the `nemochonk-device` tests the change touches
   (`nemochonk_mm_native_route_device_test`, `nemochonk_moe_read_device_test`,
   `nemochonk_mm_gemv_parity_device_test`) — integration/manager only.

## Open questions

- `MOE_READ` on sm_61/HIP is gated at build level only; `rd::supported()`
  (`moe/moe_read.cu:278-297`) still decides per layer from the MMQ tile config. If the P40's
  config fits, the arm measures it; if not, the arm will look plain — the table alone cannot
  tell the two apart. The engine log / `moe_read_ready` state should be quoted with the result.
- `STEP=2` (recorded) on CUDA ≥ sm_75 still depends on `record()` capturing; a failed capture
  falls back to eager (`nc_step.inc:434-446`), so the `all` arm may not be measuring graphs.
  Confirm from the `[nemochonk] recorded a step …` log line before crediting the recorded form.
- The `MMVQ_IL` sm_61/gfx1201 tables (`mm_il_table.hpp:58-83`) are design defaults, not
  card-measured; `nc_paths.py` does not arm `MMVQ_IL` (it rides inside `MMVQ`/`PICKS` paths).
  A separate IL retune sweep is still owed, as before this plan.
