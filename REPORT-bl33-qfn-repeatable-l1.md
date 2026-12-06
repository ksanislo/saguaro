# REPORT-bl33-qfn-repeatable-l1 - QFN `--repeatable` (level 1): the switch, its overrides/refusals, the proof line and the CI switch list

Base: `saguaro/q1-bl33-qfn-repeatable-l1`, branched from `saguaro/dev` at `79b80da94` (the plan names `787351163`;
see "Deviations" below - the tree has moved since the plan was written). Plan: `PLAN-bl33-qfn-repeatable-l1.md`
(QEngine survey idea 12: an opt-in TESTING mode that makes a greedy answer repeatable run to run; Ken 12-05 option
(b): production unchanged). Role: coder - no GPU was touched here (the plan's card step is the manager's, §6 below).

Five commits, one per plan step (plus one fixup):

- `0643d4734`  step 1: the engine's mode - `--repeatable` / `SAGUARO_REPEATABLE=1`, the level-1 overrides and
               refusals, the env-lambda gates, the CPU unit test.
- `9f5603a56`  step 2: proof it ran - the load line, the config's `"repeatable": true`, `"parallel"` not passed on,
               `/health`'s `capabilities.repeatable`, the serve-side test.
- `e30ca2d56`  step 3: the CI switch list - `tools/test_repeatable_switches.py` (every `SAGUARO_*` the engine reads
               is reviewed or marked neutral) and the one gate the list shook out: `SAGUARO_ROUTE_RESIDENT_MTP`.
- `b465f1898`  step 4: the docs - the `SAGUARO_REPEATABLE` row in SETTINGS.md's Qwen3.8-Flash-Next table and
               TUNING.md's "Repeatable mode (testing)" section.
- `a47f44873`  fixup: usage()'s `--repeatable` row points at the TUNING section (it named a docs/REPEATABLE.md that
               does not exist).

## 1. What the mode does (the plan's step 1, in the engine)

`--repeatable` (or `SAGUARO_REPEATABLE=1`, or the config's `"repeatable": true`, which the server turns into the
flag) is an opt-in TESTING mode: it pins the knobs a greedy answer would otherwise depend on run to run, so the
same prompt gives the same tokens on every start of the same build on the same machine. Production is unchanged -
off unless asked.

The decision is one pure function, checkable with no GPU:

- `engines/qfn/include/strata/program/repeatable.hpp` - `RepeatableView` mirrors the `Options` fields the decision
  reads and writes; `apply(RepeatableView&)` (repeatable.hpp:56) is the whole level-1 decision: first the refusals,
  then the overrides. `repeatable()` / `set_repeatable(bool)` (repeatable.hpp:99-100) are the mode's flag - a
  process-lifetime bool the engine's `static const` env lambdas read, because those lambdas are out of `Options`'
  reach. `repeatable_env()` (repeatable.hpp:104) is the env switch's rule (set and non-zero), the engine's own.

**Refusals** - an EXPLICIT conflicting setting is refused with an error naming it, exit 2, never silently
overridden (the mode sets these knobs itself, so a run that also asked for one is refused before it loads). In the
fixed order of `apply()`: `--adapt-every` (given at all - the mode pins static residency), `--adapt-async` (the
background adaptive tier "is not bit-exact run to run"), `--expert-profile-save`, `--pcie-frac >= 0`, `--prefill
auto` (the chunk sized from the lendable VRAM varies run to run), `--prefill-pipe auto` (b/a measured on this PC),
`--batch` / `--slots` (batched decode is not bit-identical to solo). A refusal leaves the view untouched - the
unit test checks that field by field.

**Overrides** (when nothing conflicts): `adapt_every = 0`, `adapt_warm_every = 0`, `adapt_warm_rounds = 0`,
`adapt_async = 0`, `expert_profile_save = ""`, `pcie_frac = 0.0` (the CPU computes every missed expert, so nothing
depends on where an expert happened to sit), `pcie_frac_auto = false`, `prefill_auto = false`,
`prefill_pipe_auto = false`, `batch = 0`, `batch_groups = 1`, `batch_groups_auto = false`, `batch_mtp = false`.
The chunk and pipe VALUES stay as the run set them (a fixed `--prefill N` / `--prefill-pipe R` is fine - only the
AUTO forms are refused or pinned off; the defaults 0 / -1 are the token path / off, also fixed).

**Wiring in `engines/qfn/src/program/generate.cpp`:**

- `Options::repeatable` (generate.cpp:873); `--repeatable` parsed at generate.cpp:3358; `SAGUARO_REPEATABLE=1`
  read at generate.cpp:3916 (the same switch as the flag).
- `apply_repeatable(Options&)` (generate.cpp:978) - the plan's ONE function: maps `Options` to the view, sets the
  mode's flag, applies the overrides, returns the refusal message ("" when nothing conflicts). Called at
  generate.cpp:3917-3925, in the checks region BEFORE the `prefill_auto` block (generate.cpp:3927) and the
  dflash2 warm-up block (generate.cpp:3987, gated on `adapt_every > 0` - the mode has already pinned it 0) and
  before the PCIe default/`PcieAuto` block (gated on `pcie_frac < 0` - already 0). A refusal exits 2 naming the
  setting; success prints the proof line.
- The env-lambda gates (`&& !repeatable()`, each said in a comment): `elastic_give_env` (generate.cpp:256,
  `SAGUARO_ELASTIC_SLOTS_GIVE`), `elastic_idle_env` (generate.cpp:271, `SAGUARO_ELASTIC_IDLE` - also inherits
  give's gate), `turbo_repick_on` (generate.cpp:1370, `SAGUARO_ROUTE_PRIOR` / `SAGUARO_ROUTE_RESIDENT`),
  `adapt_lag` (generate.cpp:2131, `SAGUARO_ADAPT_LAG` pinned to 1 - the very next window always waits for the
  copies), `adapt_overlap` (generate.cpp:2146, `SAGUARO_ADAPT_OVERLAP`), the read-beside `br_max`
  (generate.cpp:19008, `SAGUARO_BATCH_READS` - "no read-beside" is that switch: its own log line is "reads beside
  the slots share a prompt chunk").
- The per-request turbo: `turbo_drop_of` (generate.cpp:1380) and `turbo_skip_of` (generate.cpp:1412) route exact
  under the mode, each said once - skip reads the device's usage table, which is run-to-run state.
- `SAGUARO_ROUTE_RESIDENT_MTP`'s MTP draft router bias (generate.cpp:10628) - its own comment says it CHANGES THE
  OUTPUT, and it reads the env directly beside `turbo_repick_on()` instead of through it, so the mode gates it
  too (found while building the step-3 review list; committed with step 3).
- The proof line (generate.cpp:3922), the plan's spelling: `saguaro generate: --repeatable (level 1): chunk C pcie
  0 adapt off elastic-give off batch 0 ...; the same prompt gives the same tokens on every start` (C 0 says "the
  token path"; beside `--serve` it adds "one request at a time").

The families the pins make INERT (nothing to gate, said so in the review list): the adaptive tier and the
warm-up (`SAGUARO_ADAPT_NOWAIT` / `_EVICT_SYNC` / `_OVERLAP_RESIDENT` / `_ASYNC_*`, `SAGUARO_SPEC_ADAPT_EVERY` /
`_WARM` / `_SM86`), the PCIe default (`SAGUARO_PCIE_FRAC_DEFAULT`), the batch slots and everything beside them
(`SAGUARO_ELASTIC_SLOTS*`, `_IDLE*`, `SAGUARO_SLOT_ADMIT_MULTI`, `SAGUARO_BATCH_READS_*`, `SAGUARO_BATCH_MTP*` -
its own gate needs `--batch 2 or more`, pinned 0 - and `SAGUARO_FAST_LANE*`, the read's rows in the groups'
windows).

## 2. Proof it ran (the plan's step 2, on the server)

- `serve/qfn_engine.py` - `repeatable_args` (qfn_engine.py:3831): the config's `"repeatable": true` adds
  `--repeatable` at every start, said once; `engine_args` calls it at qfn_engine.py:3826. `parallel_args`
  (qfn_engine.py:3849): under the mode `"parallel"` is NOT passed on - the mode runs one request at a time, and
  the config asked for more is said and ignored (the plan's "serve forces --parallel 1"). A `--batch` in the
  config's own `"args"` is left for the engine to refuse by name - the mode never silently overrides an explicit
  setting, on either side.
- The engine carries the state: `StrataEngine.repeatable` (qfn_engine.py:887, set at qfn_engine.py:912 from
  `--repeatable` in the args - the same place `--session-save-reclaim` is read).
- `serve/server.py`'s `capabilities()` (server.py:4013) says `"repeatable"` for every engine (False where the
  engine does not carry it), served at `/health` (server.py:9296) - the plan's "/health capabilities.repeatable".

## 3. The CI switch list (the plan's step 3)

- `tools/test_repeatable_switches.py` - greps every `SAGUARO_*` switch `engines/qfn/src` READS (a literal in a
  read position: `getenv("...")` or a helper whose name contains "env" - `elastic_slots_env`, `br_env_ms`,
  `env_on`; a name only in a comment or a printed message does not count) and checks each is in the repeatable
  REVIEW list or the NEUTRAL baseline. Today: 659 read, 40 reviewed (each entry says what the mode forces or why
  the mode's pins make it inert), 619 neutral. The gate works both ways: a switch the tree starts reading that is
  in neither list fails until its author classifies it (verified with a temporary probe switch: the test failed
  naming it, then passed once removed), and neither list may name a switch the tree no longer reads.
  NEUTRAL is the baseline frozen at this commit - not a claim that each of those 619 is neutral for every purpose,
  but that level 1 does not touch it; the docstring says so.
- The unit test of `apply_repeatable`'s overrides and refusals came with step 1 (the plan lists it under step 3):
  `engines/qfn/src/program/repeatable_test.cpp`, registered in `engines/qfn/CMakeLists.txt:1733-1736` beside
  `session_opts_test` - header-only, CPU-only, ctest #55. It drives `apply()` directly (the engine's `Options`
  has CUDA-dependent members the header must not pull in): the default run's pins, a fixed chunk/pipe staying,
  every refusal naming its flag and leaving the view untouched, the fixed refusal order, and the env rule.

## 4. The docs (the plan's step 4)

- `docs/SETTINGS.md`, the Qwen3.8-Flash-Next (saguaro-qfn) table's first row: `SAGUARO_REPEATABLE` - what the
  mode pins, the settings it refuses by name with exit 2, the load line and `/health`'s word, production
  unchanged, a link to the TUNING section.
- `docs/TUNING.md` section 6, "Repeatable mode (testing)" - the short paragraph the plan asks for: opt-in testing
  mode not a production setting, what it pins, the refusals, the proof line, `"parallel"` not passed on, and what
  level 1 is NOT (identical across starts of one build on one machine - not across builds, drivers or machines),
  linking the existing "Repeatable answers" section for what parts answers otherwise.

## 5. Verification (CPU-only, per the owner rule)

- `repeatable_test`: built and run two ways - directly (`g++ -std=c++20 -Wall -Wextra`) and through the real
  CMake path (`cmake -S engines/qfn -B scratch/build-bl33 -G Ninja -DSAGUARO_BUILD_TESTS=ON`, then ctest):
  `1/1 Test #55: repeatable_test ... Passed`.
- `generate.cpp`: `-fsyntax-only` with the CUDA toolkit's headers (`-I /usr/local/cuda/include`,
  `-DSTRATA_VERSION=...`), clean - and the `SAGUARO_ROUTE_RESIDENT_MTP` region is NOT behind any `#if` (checked
  the preprocessor stack at that line), so the gate edit is covered by that check.
- The full CUDA build (the plan's "build only touched targets ... CUDA sm_75"): `nice -n 19 python
  tools/build.py scratch/build-bl33-cuda --arch 75` - built in 16:01 min with `/usr/local/cuda/bin/nvcc` (the
  recipe's getter fetched the llama.cpp pin into `third_party/`): `scratch/build-bl33-cuda/qfn/saguaro-qfn`
  (106 MB) plus `libstrata_kq.so` and `libstrata_kq_tab.so`, stamp `QFN-BUILD.json` at arch 75. The compilers'
  log (`build-engine.log`, gitignored): zero errors; its 275 warnings are the tree's own (unused variables and
  kernels in the `.cu` files), none in a file this brief touched. The binary carries the mode without running
  it (`strings`: the proof line `--repeatable (level 1): chunk ...`, the usage row, `SAGUARO_REPEATABLE`) - no
  CUDA binary was executed here.
- Serve-side: `serve/test_qfn_repeatable.py` (7 tests: the config forms, the args, `"parallel"` not passed on,
  the engine's state) - OK; the neighbours the `engine_args` change touches: `serve/test_qfn_pool_cores` (5) and
  `serve/test_exit_save` (10) - OK.
- Docs: `tools/test_settings_doc` (5) and `tools/test_tuning_doc` (3) - OK.
- The switch list: `tools/test_repeatable_switches` (5) - OK, including the probe-switch check above.
- No GPU was touched: no engine run, no `nvidia-smi`, no CUDA binary executed (the build compiles; nothing it
  produces was run). No file outside the worktree was read, listed or written (the build's own fetches - the
  llama.cpp pin under `third_party/`, the CUDA toolkit at `/usr/local/cuda` - are the recipe's, and land in the
  worktree or the system toolkit the plan names).

## 6. The card step (the manager's, not run here)

The plan's card step, unchanged: two loads of the same greedy prompt in the mode on one T4 + the P40 (rp1's
arms), token ids compared; cost vs normal solo decode, clock-locked. The mode's own proof line and
`/health`'s `capabilities.repeatable` are what the batch should confirm on the card; rp1's
`tools/card_tests/p40_repeatability_report.py` (commit `99cf64358` on the rp1 branch) compares the token streams.

## 7. Deviations from the plan (and what was done instead)

- **DESIGN.md was not readable.** The plan says "READ FIRST, copy in as ./DESIGN.md" from
  `/data/llm/logs/opencode-dev/plans/q1/repeatable-mode/DESIGN.md` - outside the worktree, which the owner rule
  forbids reading - and it is not in the tree or in the git history (searched the working tree, `ref/`, and every
  commit for `DESIGN*`, `*repeatable*`, and the strings `apply_repeatable` / `SAGUARO_REPEATABLE`; the only
  design docs in history are `DESIGN-qwen4-dflash.md` and `docs/qwen4moe/GPU_DESIGN.md`). The work proceeded
  from the plan's own enumeration of DESIGN.md sections 2 and 4.1-4.4 (the overrides, the refusals, the env
  switches with their generate.cpp line hints), which is complete enough to implement level 1; where the plan's
  enumeration and a DESIGN.md section might differ, the plan's words were followed. The header's and the tests'
  comments cite DESIGN.md sections as their source, per the plan.
- **`serve/qfn_engine.py` is not generated.** The plan says it is generated from `engines/qfn/serve/server.py`
  by `tools/saguaro/extract_qfn_engine.py` - "edit the source, re-run the tool". Commit `3b064de7d` ("QFN:
  serve/qfn_engine.py is the source; delete Strata's dead server") - an ancestor of this branch's HEAD but not
  of the plan's base `787351163` - deleted `engines/qfn/serve/` (including that `server.py`) and the extract
  tool, and `serve/qfn_engine.py`'s own docstring says "This file is the source: edit it directly." So the
  step-2 edits went into `serve/qfn_engine.py` directly, and the `/health` capabilities edit into
  `serve/server.py` (which still exists and serves `/health` for every engine).
- **No `--geo qwen4` flag.** The plan's build line says "CUDA sm_75 --geo qwen4"; `tools/build.py` has no `--geo`
  (the one binary covers Qwen3.8-Flash-Next and Qwen4-35B-A3B). Built with `--arch 75`, the plan's sm_75.
- **`docs/DETAILS.md` does not exist** (deleted in `a7095249f`), so the plan's "docs/DETAILS or TUNING (where
  DESIGN.md says)" resolved to TUNING.md - and DESIGN.md, unreadable, could not say otherwise (§7 first bullet).
- **The plan's base moved.** `787351163` is not this branch's merge-base's tip; `3b064de7d` and later commits
  (the server deletion above, the Mac docs) are in between. Line numbers in the plan's hints (e.g. "the checks at
  ~3688-3810") shifted accordingly; every edit was placed against the code as it is at HEAD, and the placement
  constraints the plan cares about hold: `apply_repeatable` runs before the `prefill_auto` block, the dflash2
  warm-up block and the PCIe default block.
- **The unit test shipped with step 1**, not step 3 (the plan lists it under step 3): it tests the header the
  step-1 commit adds, and splitting them would have committed the function before its test.
- **"No read-beside" mapped to `SAGUARO_BATCH_READS`** (the `br_max` lambda, generate.cpp:19008): that is the
  switch whose own log line is "reads beside the slots share a prompt chunk". `SAGUARO_FAST_LANE` ("a read ...
  beside the slots", its group windows) is gated too - inert at batch 0 either way, and in the review list.

## 8. Not in scope (the plan's list, unchanged)

The placement file (DESIGN.md 4.1 - a later brief), level-2 width invariance (4.5), `repeat_check.py` (7.2), and
DESIGN.md section 8's open items N1-N4.