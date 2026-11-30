# MP2 - the QFN engine on Metal refuses --batch instead of crash-looping (audit P0 / B8)

Followed PLAN-mp2-metal-batch-refusal.md on branch `saguaro/q1-mp2-metal-batch-refusal`
(base `50582ac95`), against ref/REPORT-mp1-metal-parallel-audit.md B8 (lines 199-207) and P0 (line 218).
Two commits: `3b0df8469` (the gate + the off-GPU test) and `40ba25e5d` (the Mac config-write check).
No Metal build was possible here (no Mac); the Metal arm is a two-line compile-time branch, checked by eye and by
the header rule its CUDA twin runs through the compiler.

## 1. What changed

**Step 1 - the honest refusal in the `--batch` off-gate** (`3b0df8469`):

- `engines/qfn/include/strata/program/batch_gate.hpp` (new, 26 lines, header-only):
  `strata::program::batch_gate::off_reason(metal, serve, batch, split_same)` - the gate's decision as one inspectable
  rule.  `metal` answers first with the plan's words: *"several conversations at once are not in the Mac build yet:
  answering one at a time"*; off Metal the chain is exactly what generate.cpp's ternary said before, in the same
  order with the same words (`it needs --serve` / `it needs 2 or more slots` /
  `it needs each stage of a layer split on its own GPU`).  A rule that needs no GPU to check, the house pattern
  (`split_rules.hpp`, `resident_policy.hpp` ...).
- `engines/qfn/src/program/generate.cpp:104` - the include; `:6000-6022` - the gate at 5999-6005 now computes
  `off` through `batch_gate::off_reason(on_mac, o.serve, o.batch, split_same)` with `on_mac` true only under
  `#if defined(SAGUARO_GPU_METAL)`.  So on a Mac, `--parallel N` / `--batch N` / `--slots N` print one line -
  `saguaro generate: WARNING: --batch N is off: several conversations at once are not in the Mac build yet:
  answering one at a time` - and `o.batch` goes to 0   **before** the slot carve (6058), `init_slots` (10736) and the
  INFO line, all of which key on `o.batch > 0`.  Everything downstream is untouched; with the carve skipped the
  engine says no `batch_slots=` at all (the INFO word is only said `o.batch > 0`-ward, generate.cpp:13404), the
  driver reads 0 (`server.py:1350`) and prints "…the engine runs one at a time (its log says why)"
  (`server.py:1351-1353`), and `--bench` keeps its "(2, 4 not measured: this engine runs 1 answers at once)" row
  (`tools/maya_bench.py:750,780`).  The B8 shape - slots carved through the `metal_compat` shim, a claimed
  `batch_slots=`, the first BGEN, `_Exit(86)` in the first B4 stub, crash-looping under the server - cannot start.
- `--batch-mtp` on Mac was checked, not changed: its own gate (5960-5981) can stay satisfied before this one
  zeroes `o.batch`, but every later use of `batch_mtp` sits in a `for (b < o.batch)` / slot loop (6301, 10705,
  15110…, 16643) or an `o.batch > 0` term (6171, 6201), so with 0 slots it is inert - and the plan asks for one
  warning line, so no second warning was invented for it.
- `engines/qfn/tests/program/batch_gate_test.cpp` (new) + `engines/qfn/CMakeLists.txt:360-362`
  (`add_executable(batch_gate_test …)` + `add_test`, next to `batch_read_test`, under `SAGUARO_BUILD_TESTS`):
  26 checks - Metal refuses at every (serve, batch>=1, split) combination with the one honest reason; no `--batch`
  asks nothing said on either build; off Metal today's reasons and their order stand; `--serve --batch 2/8` stays
  on off Metal.
- **No server change and no re-extract**: `engines/qfn/serve/server.py` untouched, no INFO word changed;
  re-running `tools/saguaro/extract_qfn_engine.py` left `serve/qfn_engine.py` byte-identical (checked with
  `git status` - clean), which is the plan's own confirmation condition.

**Step 2 - "make setup_mac.py / the Mac config never write `--parallel > 1` (check)"** (`40ba25e5d`):

Checked every writer; one could still write, and now cannot:

- `engines/qfn/metal/setup_mac.py`: writes `mac_config()` keys only (`:256-259`), its args come from
  `strata_control/mac_fit.engine_args` (`:170-172`), and the file contains no `parallel` string anywhere -
  never wrote one (note: `mac_fit.py` is not vendored in this tree at all; the vendored Strata installer cannot
  even import here - see open question 2).
- `saguaro.py set_up_qfn_metal` (`:8796-8928`), the Mac path Saguaro actually runs (`set_up_qfn` diverts to it at
  `:8622-8623`): writes the `-metal` config from scratch, keeps only host/api_key/cors_origins/mcp_servers/env -
  no `parallel` key, no `--parallel` arg.  Never wrote one.
- `saguaro.py write_config_qfn` (`:8392`): reached only when `pc["backend"] != "metal"` (diverted at 8622);
  its `"parallel"` write at 8534 cannot run on a Mac.  `write_config` (GLM/maya) already skipped `--parallel` on
  metal at `:4253` ("Metal: one conversation"); `set_up_ds4`/`set_up_mm3` (`:7010`, `:7602`) are not Mac paths.
- `saguaro.py server_command :5208` ("--parallel given at a start: kept in the config") - the one live writer:
  a `./saguaro.sh --parallel 4` on a Mac wrote it into the config and kept writing it every start.  Now that
  write is skipped for `cfg["backend"] == "metal"` and said plainly instead: "not in the Mac build yet: the
  engine answers one at a time (not kept in the config)".

## 2. Files

- new: `engines/qfn/include/strata/program/batch_gate.hpp`, `engines/qfn/tests/program/batch_gate_test.cpp`,
  `REPORT-mp2-metal-batch-refusal.md`
- changed: `engines/qfn/src/program/generate.cpp` (+12/-2), `engines/qfn/CMakeLists.txt` (+4),
  `saguaro.py` (+4/-2)
- build inputs, not committed: `third_party/llama.cpp` (the pinned 3cf03257f checkout, fetched with
  `setup.get_llama_cpp()`, gitignored via `.gitignore:33`) so `tools/qfn/build.sh` could run; all scratch under
  `scratch/` (`b-qfn/`, the standalone test binary, the mutation header copy).

## 3. Tests run and results

Only the modules the plan names; one at a time.

1. **The new unit test, standalone** (the `batch_rows_test` pattern from audit §6, header-only, no GPU):
   `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include -o scratch/batch_gate_test engines/qfn/tests/program/batch_gate_test.cpp`
   → `batch_gate_test: 26 checks OK`.
2. **Mutation check that it binds**: built the same test against a copy of the header with the `if (metal)` line
   removed → `FAIL: Metal: --batch is off, said in the one honest reason`, exit 1.
3. **The plan's compile check - CUDA build of saguaro-qfn**: `tools/qfn/build.sh scratch/b-qfn`
   (nvcc /usr/local/cuda-13.1/bin/nvcc, sm_75, `SAGUARO_BUILD_TESTS=ON`) → **`QFN BUILD OK 40ba25e5d ->
   scratch/b-qfn`**, 180/180, `scratch/b-qfn/saguaro-qfn` linked.  `generate.cpp` compiled with no new
   diagnostics (the one `-Wunused-variable` at `:16542` is pre-existing, an unrelated lambda, and my hunk only
   shifted its line number).
4. **The new test through its CMake target**: `ninja -C scratch/b-qfn batch_gate_test` (built from the build.sh
   configure, proving the `add_test` wiring compiles in the real project) → `batch_gate_test: 26 checks OK`.
5. **`serve/qfn_engine.py` re-extract check**: `/opt/llm/saguaro/.venv/bin/python tools/saguaro/extract_qfn_engine.py`
   → wrote the extract, `git status` shows `serve/qfn_engine.py` unchanged (153 definitions) - nothing to commit,
   as the plan expects when no INFO word changes.
6. **`python3 -m py_compile saguaro.py`** → OK (the step-2 edit parses).

Not run, deliberately: `engines/qfn/serve/test_parallel.py` and friends (audit §6 lists them for the later phases;
the plan names no existing module and the driver is untouched), the Metal build and every `*_parity.cpp` (needs a
Mac, B9 unchanged), and the full ctest (would drag GPU tests and unowned targets).

## 4. Open questions

1. **The dashboard can still write `parallel` into a Mac config**: `serve/models.py apply()` takes "Answers at
   once" for the qfn family at face value (`:675-677` writes `out["parallel"]`) and knows nothing about
   backends; its only refusal is the family-keyed `ONE_AT_A_TIME` (`:533`, hy4 only).  Left alone on purpose -
   it is a shared driver-side surface with no plan-named test module to re-run, and with the engine refusal a
   Mac that has it simply answers one at a time, loudly, instead of crash-looping.  A follow-up could extend
   `ONE_AT_A_TIME`-style refusal to `cfg["backend"] == "metal"` (and probably hide the field, `choices()`).
2. **`engines/qfn/metal/setup_mac.py` is dead weight in this tree**: it imports `strata_control.mac_fit`, which
   is not vendored here (no `mac_fit.py` anywhere in the workspace), so the file cannot run in Saguaro at all -
   Saguaro's Mac install is `saguaro.py set_up_qfn_metal`.  I could not read `mac_fit.engine_args`; no `parallel`
   string exists in setup_mac.py itself.  Worth a housekeeping pass by whoever owns that vendored installer.
3. **A Mac config written before this change** may still carry `"parallel": N` / `--parallel N`; nothing rewrites
   it (the engine warning + "the engine runs one at a time" is now the honest steady state every start).  Should a
   start strip the word from a metal config once, with a line, or keep it as the user's saved intent for the day
   the port lands?
4. **`--batch-mtp` on Metal**: left enabled-but-inert rather than refused with its own second warning (the plan
   asks for one warning line).  If a Mac user passes it by hand, `--batch-mtp` prints nothing today; a one-word
   "on the Mac build --batch is off, so it is too" might land with the P1 work.
5. **B9 is still open**: nothing CI-builds this engine, so `batch_gate_test` (which is the CPU-checkable half of
   the B8 fix and the only gate test anywhere) runs only where someone configures `SAGUARO_BUILD_TESTS` - the
   macos.yml job the audit asks for first would carry it for free.
