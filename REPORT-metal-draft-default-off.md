# REPORT-metal-draft-default-off - D-056: MTP drafting off by default on Metal for 1.4.0

Plan: PLAN-metal-draft-default-off.md (base saguaro/q1-int-14q, ca9a857fb). Branch:
saguaro/q1-metal-draft-default-off, 5 commits, plain messages, no attribution lines. No GPU
touched: no engine run, no CUDA/HIP test binary, no nvidia-smi; the only toolchain use was the
briefed HIP syntax check (compile-only) and the cmake configure reading the pinned llama.cpp
toolchain's ggml sources.

## What changed and why

The Metal build's / Mac host's DEFAULT for MTP drafting is now off, Apple/Metal only. Survey of
every place a Mac Qwen4/QFN config could get drafting on (the plan's list, checked against this
base):

1. **saguaro.py `set_up_qwen4_mac` + `set_up_qwen4_compiled_metal` - THE one place that turned it
   on.** The Mac writer's rule was `draft = catalog's "drafting" flag and --drafting != "off" and
   every expert on the GPU ...` (resident rule, and the same for the streamed rule), which wrote
   `--mtp <shard 1>` into every fitting Mac Qwen4 config. Now both rules require the explicit
   `--drafting on` (D-056 comment at the rule); the setup's line says
   "drafting: off (the Mac's default until a determinism fix lands; --drafting on drafts with the
   model file's block)"; the `--drafting` help names the Mac's MTP. A quant whose file carries no
   MTP block (its own drafter file, `qwen4_mtp_separate`) stays undrafted even when asked, as
   before. CUDA/HIP are a different writer (`set_up_qwen4_compiled` / `write_config_qfn`) - not
   touched; the catalog's `"drafting": true` (tools/qwen4/models.json) is a model capability, not
   a per-platform default - not touched.
2. **saguaro.py `set_up_qfn_metal` (Qwen3.8-Flash-Next on a Mac) - already off, verified:** it
   never writes `--mtp` ("No pictures and no MTP draft layer on the Mac yet", its docstring). No
   change needed.
3. **The engine's own default - off, verified:** saguaro-qfn drafts only when the config passes
   `--mtp` (engines/qfn/src/program/generate.cpp: `o.mtp` empty -> `mtp_loads` false,
   generate.cpp:4227); no env or per-arch default switches MTP on. serve/qfn_engine.py never adds
   `--mtp` (it only honours `"drafting"` / `"mtp": false`), so a Mac config without `--mtp` stays
   undrafted at every start. serve/qfn_engine.py NOT edited (see "Notes" - the manager's rule for
   it and its extract tool do not exist on this base, and none was needed).
4. **Tuning tables - carry no drafting values, verified:** tuning/qfn.toml and
   runtime/tuning/qfn.toml hold kernel/env tuning rows only (no spec/mtp keys); the compiled arch
   rows (include/saguaro/config/arch_rows_generated.hpp, read by nv_defaults.cpp /
   arch_defaults.cpp) are NVIDIA/AMD speed-switch rows - untouched (git diff proves it).
5. **tools/resolved_settings.py - DOES NOT EXIST on this base** (see "Open questions" 1). The
   plan's before/after proof could not run as written; the equivalent proof is given below.
6. **Web UI:** serve/web/models.js's QFN Drafting row - a config without `--mtp` on
   `backend === "metal"` now gets "MTP drafting is off by default on the Mac until a determinism
   fix lands; the setup's --drafting on turns it back on." instead of the misleading "This setup
   did not download the MTP draft layer". The page's choices needed no server change (a Mac
   config without --mtp already offers only "Off"; `m.backend` is already on the card).
7. **CHANGELOG.md:** under 1.4.0-beta's "Changed since beta.14": "Mac: MTP drafting off by
   default until a determinism fix lands..." with the how and the CUDA/HIP-unchanged note.
8. **Docs kept true:** docs/METAL.md's Qwen4 Drafting paragraph and docs/MODELS.md's DMTP note no
   longer say the Mac setup drafts by default.

Explicit user setting still turns drafting on: `--drafting on` at setup (both the resident and the
streamed rules), and by hand: a config with `--mtp` in its args drafts (the engine reads the args
as written; the Models page offers MTP/Off only where a drafter is loaded, so the page cannot
switch it on where none is - setup or the config file is the way, as before).

## Proof CUDA / HIP / Pascal defaults are unchanged

The plan's means (tools/resolved_settings.py before/after for sm_75, gfx1201, sm_61 and a Metal
arch) is not runnable on this base - the tool is not here (open question 1). The tree's own
mechanisms prove the same thing:

- `git diff ca9a857fb..HEAD --stat`: exactly 6 files - CHANGELOG.md, docs/METAL.md, docs/MODELS.md,
  saguaro.py, serve/web/models.js, tools/test_setup_qwen4.py. No C++, no CMake, no tuning table,
  no generated rows header, no engines/qfn file, no runtime/ file: every per-arch default row and
  every engine default is byte-identical to the base.
- The change is inside the Mac writer only (`set_up_qwen4_mac`, reached only for backend metal);
  the CUDA/HIP Qwen4 writer (`set_up_qwen4_compiled` -> `write_config_qfn`'s kind) and the QFN
  family writers are untouched.
- The tools suite's PC-path tests - untouched by this change and green in the run below - pin the
  CUDA/HIP side: test_write_config_compiled_drafter (--mtp present on one card, the layer split and
  AMD, for sm_75/sm_61/gfx1201-class layouts), test_write_config_dmtp, and the Pascal/split cases.
- gen_tuning_table --check and gen_kernel_registry --check green: the compiled tables (which feed
  the per-arch rows) are value-for-value the base's.

## Files changed

- saguaro.py - the two Mac draft rules (explicit `--drafting on`), the setup's drafting line, the
  `--drafting` help.
- serve/web/models.js - the qfnFields Drafting hint's metal case.
- CHANGELOG.md - the 1.4.0 line.
- tools/test_setup_qwen4.py - the Mac tests follow the default (test_compiled_path_config,
  ..._pictures, ..._pictures_memory, ..._streams now runs with `drafting="on"` where it still tests
  drafting+streaming, ..._drafts_at_1m checks both the explicit-on and the default-off at every
  context/quant); test_compiled_path_drafting_off reworked to the new default (no flag, `off`, and
  a separate-drafter quant even asked); NEW test_compiled_path_drafting_on (resident + streamed).
- docs/METAL.md, docs/MODELS.md - the two stale sentences.

## Tests run and results (CPU only, one module at a time; TMPDIR under scratch/)

- tools/test_setup_qwen4.py (the changed module): Ran 120 tests, OK.
- tools/check_env_ban.py: rc 0 - "3127 reads, all in the allowlist (2276 pairs)".
- gen_env_switch_table / gen_kernel_registry / gen_region_map / gen_settings_doc / gen_tuning_table,
  each `--check`: all rc 0.
- tools/check_non_linux.py (Metal syntax): rc 0 without --ggml-dir, and rc 0 with
  --ggml-dir /data/llm/toolchains/llama.cpp-3cf03257 (the briefed toolchain; the base's own run
  used the same): stub syntax 15 of 17 (stream.cpp's Darwin libc spellings and window.cpp's
  mach-o/dyld.h: the tool's named SKIPs), backend definitions 642 declared / 564 called / all
  defined in every backend (CUDA, HIP, Metal) - the base REPORT-int-14q's numbers.
- HIP syntax check, the briefed command verbatim (`--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): rc 0 - "src/ 101 of 101,
  engines/qfn 82 of 82 HIP compiles clean for gfx1201".
- tools suite (`unittest discover -s tools -p test_*.py`, the venv python): Ran 4032 tests,
  3 failed, 85 skipped - the 3 are the base's own, all pre-existing:
  - test_rename_upstream RealTree x2 (test_check_passes_over_the_worktree,
    test_internal_tool_check_passes_over_the_worktree): the known pair, as briefed in
    REPORT-int-14q.md:108-110 ("53 file(s) would change" - none of them this change's files).
  - test_repo_tidy.test_no_task_files_tracked: flags REPORT-int-14q.md, committed at the base
    (ca9a857fb) - it fails on the base tree too. (This REPORT is committed per the brief with
    `git add -f` - .git/info/exclude already names it - so it joins that list; the tidy rule is
    "drop them at the merge".)
  After the docs commit (which postdates this suite run) the three modules that read the changed
  docs were re-run: tools.test_models_doc 6 OK, tools.test_docs_new_engines 7 OK,
  tools.test_setup_quant_choices 8 OK.
- serve suite: ran as two passes because one module cannot run on this box (below).
  - Pass A (`unittest discover -s serve -p test_*.py -t .`, -v, up to the
    test_read_rate_true module): 1466 tests ok, 0 failures, 0 errors (stopped only at the
    test_read_rate_true hang, killed by PID).
  - Pass B (the 42 remaining modules, test_read_rate_true excluded): Ran 854 tests, OK
    (skipped=5), 0 failures, 0 errors.
  - serve/test_read_rate_true (18 tests) - NOT run, skipped: every test in it that drives
    ReadingEngine.step() hangs deterministically on this box. Root cause (pre-existing, found by
    faulthandler): the test's BeatClock feeds `_admission_wait` a fake monotonic starting at
    1,000,000 s, while `EngineClient.heartbeat_due` (serve/engine_client.py:338) compares against
    the REAL `time.monotonic()`; this box's uptime is ~6.5 h (verified with `uptime`), so
    `heartbeat_due` never fires, the generator never yields and spins in `q.get(timeout=0.5)` ->
    Empty forever. Any box with less than ~11.6 days of uptime hangs; the base's suite ran on a
    longer-uptime host. The test file and every module it imports (serve/server.py,
    serve/qfn_engine.py, serve/frontend.py) are byte-identical to the base in this diff, so this
    is not a merge failure - it is an environment-gated pre-existing hang (a follow-up is worth
    opening: patch engine_client's clock in the test, or base BeatClock lower).
- CPU ctest (the CI cpu-ctest job's shape): cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_BUILD_TESTS=ON -DMAYA_GGML_DIR=<the pinned llama.cpp toolchain> (no CUDA/HIP toolkit
  configured, so no GPU test registers), build 380/380 + the ten named EXCLUDE_FROM_ALL programs +
  glm_live_pf_test (registered but not in CI's ten - built by name, as the block's comment says),
  `ctest -R ^step_overhead$` passed, then `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cpu`:
  - first run 147/153: the 5 "Subprocess aborted" were MY error (a relative TMPDIR=scratch/tmp -
    the C++ tests resolve it against the build dir; std::filesystem::temp_directory_path failed),
    plus glm_live_pf_test Not Run (not yet built by name);
  - second run (absolute TMPDIR via $(pwd), glm_live_pf_test built) 152/153: ik2_convs_test
    aborted on its ZFS-timing assert (tests/ik2_convs_test.cpp:327, "on ZFS the blocks arrive
    late" - its own comment); this box is ZFS at load average ~140; the test alone passed 3/3;
  - third run: **153/153 passed** (168.5 s).

## GPU tests left to the manager (none run here - no card time, no engine)

- A Mac setup + start round on real hardware (the only host that can exercise the changed path):
  `--setup` for Qwen4-35B-A3B on a Mac writes no `--mtp` and says the line above; `--setup
  --drafting on` writes `--mtp <shard 1>`; the engine then loads the drafter and the Models page
  offers MTP/Off. The determinism fix's A/B (drafted vs not, token-identical or not) is the
  manager's card/Mac round when it lands.
- The macOS ctest set (.github/workflows/macos.yml: metal_sampler_test, metal_model_test_cpu, the
  full Metal ctest) and the qfn-metal CI job - no Mac/SDK on this box.
- None owed for CUDA/HIP/Pascal by this diff (no C++/table/engine file changed; the HIP syntax
  check above is the GPU-compile confirmation, rc 0).

## Open questions

1. **tools/resolved_settings.py is not on this base.** It exists only on the p40-beta-divergence
   line (e3ce80f5a and friends), which is not an ancestor of saguaro/q1-int-14q, and this base has
   no renamed equivalent (checked). The plan's "resolved_settings for sm_75, gfx1201, sm_61 and a
   Metal arch before/after - only the Metal rows change" therefore could not run as written; the
   "Proof" section above gives the tree's own equivalent. Also note the recipe would not show a
   Metal row change even with the tool: on this base the Metal drafting default lives only in the
   setup's Python, not in any compiled arch row (the rows are NVIDIA/AMD env speed switches). If
   the manager wants the literal before/after, the tool would have to come over from that line -
   a merge decision, not a coder's.
2. **serve/qfn_engine.py's edit rule.** The brief says never edit it by hand and to use
   engines/qfn/serve/server.py + tools/saguaro/extract_qfn_engine.py; neither exists on this base
   (the file's own header says "This file is the source: edit it directly"). No edit was needed -
   the user-facing line went into serve/web/models.js - so the conflict never arose.
3. **Re-setup of an older Mac config drops its `--mtp`** unless `--drafting on` is passed (a
   pre-1.4 setup wrote `--mtp` by default, so an old config's flag is not an explicit user
   choice). That is the plan's "default off" read literally; the CHANGELOG line, the setup's line
   and the page hint tell the user how to get it back. If the manager would rather keep an old
   config's `--mtp` across a re-setup, that is a one-line change in `set_up_qwen4_mac` (read the
   old args) - a product call.
4. **test_read_rate_true's hang** (above) is a pre-existing environment gate worth its own fix;
   it will hang for anyone re-running the serve suite on a box with < ~11.6 days uptime.
5. **ik2_convs_test's ZFS flake** under a loaded ctest run (passed 3/3 alone; the full suite's
   third run 153/153) - recorded, not fixed (out of scope).
6. test_repo_tidy now lists this REPORT too (committed per the brief, `git add -f`, against
   .git/info/exclude's own naming of it); like the base's REPORT-int-14q.md it is a task file to
   drop at the merge.