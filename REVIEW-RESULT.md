# Review — nc-paths-prep-142

MERGE-WITH-NITS

Reviewed `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (6 commits, 8 files) against
PLAN-nc-paths-prep-142.md / REPORT-nc-paths-prep-142.md. No GPU binary was run; builds only.

Rules checked: D-069 (no decision by card product name; generation / capability read from the card only)

## Plan conformance

| Item | Status | Evidence |
|---|---|---|
| 1. Inventory every `dev::settle` switch, file:line, card needs, sm_61 / HIP gfx1201 presence | done (`af2f87b18c`) | docs/nc-speed-paths-inventory.md:11-33; spot-checked `kernels/attn_tc.cuh:15-60`, `kernels/step_tab.cu:9-23`, `kernels/read_attn.cu:20-27`, `models/nemochonk/CMakeLists.txt:116-128`, `models/nemochonk/model/nc_ops_gpu.cu:157-169` |
| 2. Impossible path cannot be switched on, clear log line, not a crash | done (`818e55dc22`) | models/nemochonk/model/nc_dev.hpp:35-70, models/nemochonk/model/nc_dev.cpp:472-533; CPU test clamps all six explicit requests with log lines |
| 3. `tools/card_tests/nc_paths.py`: one load per card, each path alone and all together vs plain, step 1/4 rows, 4,000-token read, KL + top-1, under 15 min, own port, stops server, one table | done (`eb4c539c2d`) | tools/card_tests/nc_paths.py:64-77, 261-330; live card run is manager-only by plan ("CPU only: no card run") and is listed in REPORT-nc-paths-prep-142.md:71-90 |
| 4. No default changed; unmeasured switches off; defaults by capability, never product name | done (`7652fb1d73`) | Unset arms preserved (`nc_dev.cpp:512-513`, `:524-525`); `measured_cards()` = old `generation(d) == 75` test; no T4/P40/9070/RTX string in the gate code (grep clean) |
| 5. CPU tests for 2 and for the script's arithmetic | done (`ffa7786591`) | models/nemochonk/tests/nc_dev_settle_test.cpp, tools/card_tests/test_nc_paths.py |
| Finish with REPORT-nc-paths-prep-142.md | done (`0a1cfc2318`) | What changed, test counts, card run left to the manager |

## Checks run by this review (CPU / build only, one at a time)

- `g++ -std=c++17 -Wall -Wextra -I models` on the settle test + `nc_dev.cpp`, then run: **45 checks pass**.
- `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_nc_paths.py -v`: **15 tests, OK**.
- CUDA 13.1 `nvcc -c` of `models/nemochonk/model/nc_dev.cpp` with `-DNEMOCHONK_MODEL_GPU=1`, with and
  without `-DNEMOCHONK_MOE_READ=1`: **exit 0, no diagnostics**.
- HIP: `tools/hip_syntax_check.py` configured once (`--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, 673-entry compile database), stopped
  before its full sweep as instructed, then only `nc_dev.cpp`'s recorded command with `-fsyntax-only`:
  **exit 0** (warnings only, including one new `nodiscard` at `nc_dev.cpp:476`, same pattern as the
  pre-existing ones at `:291`, `:335`). Other changed files have no HIP part: `docs/*`,
  `tools/card_tests/*.py`, the CMake test registration, and the C++ test (CPU backend).
- Feature-OFF behaviour: explicit `0` untouched; unset arms byte-for-byte the pre-change rules
  (`nc_dev.cpp:512-525` vs old `generation() == 75`); `settle({})` still decides nothing; re-calling
  `settle()` from `describe()` then `bind()` is idempotent for settled values. No locks, threads or
  stdout interleaving touched by the C++ change; `serve/qfn_engine.py` not touched. No paths outside
  the repo, no secrets.

## Findings

### Nits (not blocking)

1. Unset PICKS/MOE_READ on a CUDA sm_75 build *without* the MMQ library still become `1`
   (`nc_dev.cpp:512-513`): the gate clamps only explicit requests, so the load log can say `PICKS 1`
   while `pick_hooks()` is null — the misleading state the inventory calls out for HIP, in a second
   form. Behaviour is unchanged (inert either way) and defaults were to be preserved, so this is a
   nit: clamping an unset-on-incapable arm to `0` with the same log line would change no numbers.
2. `tools/card_tests/nc_paths.py:137-152` — `top1_agreement` compares over the full shorter answer,
   while `KL.compare` (`tools/card_tests/ds4_w4a8_kl.py:121-137`) stops at the first sampled
   divergence; past that point the two arms answer different contexts. The column is labelled
   top-1 % and the KL columns carry the divergence-aware figure, but aligning the two would be
   cleaner.
3. `tools/card_tests/nc_paths.py:297-324` — `apply_env` restores only the eight `SWITCHES`, and
   `main()` does not unset the non-arm switches (`NEMOCHONK_GDP_FUSED`, `GDP_ROLLBACK`, `MMVQ_IL`,
   `COUNT_USE`): an operator's env leaks identically into every arm, so plain-vs-single stays a fair
   comparison, but "plain = all off" then holds only for the eight. Unset them (or name the
   background) for a strictly plain baseline.
4. `tools/card_tests/nc_paths.py:290-330` — an exception inside an arm (e.g. `wait_ready`) skips the
   table / `results.json` entirely; only the deadline path prints partial results. A `try/finally`
   around the loop that still prints what it has would match the docstring's promise.
5. The new `nemochonk_nc_dev_settle_test` CMake target was not configure/built by the coder and was
   not built here either (HIP configure ran with `MAYA_BUILD_TESTS=OFF`); its registration mirrors
   neighbouring targets and the identical sources/includes compile and pass directly, but one
   `cmake --build --target nemochonk_nc_dev_settle_test` at integration would close it.
6. HIP `nodiscard` warning at `models/nemochonk/model/nc_dev.cpp:476` (`cudaGetLastError()`), from
   the new failure branch; pre-existing at several other sites, so consistency rather than a defect.

## Left to the manager (card / GPU only)

The `nc_paths.py` card run on T4 / P40 / RX 9070 XT, the full `hip_syntax_check.py` sweep, and the
GPU device tests named in REPORT-nc-paths-prep-142.md:84-90 — none run here, by instruction.
