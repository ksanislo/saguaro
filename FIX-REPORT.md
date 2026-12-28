# FIX-REPORT - tests-tmp-144 (the review's FIX-FIRST finding and the cheap nits)

REVIEW-RESULT.md's verdict was FIX-FIRST on one item: the branch failed `tools/check_env_ban.py`, the
check the binding `ref/RULES.md` (12-28) env-ban rule names. Every FIX-FIRST finding is fixed and
committed; every nit that is cheap here is fixed and committed. The four findings, then the HIP/CUDA
verification (run here, not deferred), then what is left for the manager. No GPU was used or touched:
the HIP work is `-fsyntax-only` (compile only), no CUDA/HIP test binary, no engine, no `nvidia-smi`
load was run. Nothing was blocked: every required step was doable in this worktree.

Commits, in order (each fix its own commit):

| commit | finding | what it carries |
|--------|---------|-----------------|
| `4ce3b65d07` | 1 (FIX-FIRST) | the env-ban fix: allowlist, the literal read, the settings row |
| `ea89bf29b4` | 2 (nit) | the six duplicate `addCleanup` registrations drop out |
| `d9871f233d` | 3 (nit) | the two unguarded sweeps take the guarded shape |
| `b67b0a34f7` | 4 (nit) | the trailing newline |

## Finding 1 (FIX-FIRST): the branch failed `tools/check_env_ban.py`

**What changed** (`4ce3b65d07` - `saguaro.py`, `config/env_reads_allow.txt`, `docs/SETTINGS.md`):

- The two new reads the check failed on - `tools/test_tests_leave_nothing.py:143-144`'s
  `SAGUARO_TEST_BUILD_TOP` / `SAGUARO_TEST_BUILD_QFN` - went into `config/env_reads_allow.txt` by the
  rule's own mechanism: `python3 tools/check_env_ban.py --write`, whose diff was exactly those two
  pairs (the review had verified the base carried no stale pairs, so the regeneration adds and drops
  nothing else; final file: 2345 pairs, sorted). The env reads were KEPT rather than dropped for the
  review's alternative (`--build-dir` only): the knobs are how an integration run on another box points
  the check at that box's build folders without editing the tool, and the allowlist is exactly what the
  rule provides for a read that stays an env setting.
- The related, check-unenforced item the review named - `saguaro.py`'s `SAGUARO_INSTALL_LOCK_PATH`
  (the 12-28 rule also asks for an allowlist line and a `docs/SETTINGS.md` row when saguaro.py reads a
  new setting) - is fixed the way the tree already solves this exact shape: `tools/card_hold.py:64`
  reads its `SAGUARO_HOLD_DIR` by its literal name with the constant kept beside it as documentation
  (`# (DIR_ENV)`), which is the pattern `saguaro.py:173`'s own comment cites. So `saguaro.py:5685`
  now reads `os.environ.get("SAGUARO_INSTALL_LOCK_PATH")  # (INSTALL_LOCK_PATH_ENV)` (behaviour
  byte-identical - the same name, same constant, now only documentation) and both linters see the read;
  `--write` then added `saguaro.py	SAGUARO_INSTALL_LOCK_PATH` to the allowlist naturally. A hand-added
  pair would have been wrong here: the scan cannot see a variable-mediated read, so the pair would sit
  there reported stale and be dropped by the next `--write` - the literal read is what makes the line
  stick. `docs/SETTINGS.md` gained the setting's row in the installer group (after `SAGUARO_BUILD_OUTPUT`):
  the lock file a second concurrent run takes, the default beside `saguaro.py`, set = that file instead,
  the holder's pid/command/time written in it.
- The rule's other two steps, run: `python3 tools/gen_env_switch_table.py` (the new reads are Python-
  only; the table scans the C++ trees, so `serve/env_switches.py` is unchanged - `git status` clean
  after it), and the three named checks re-run, one at a time, all passing:
  - `python3 tools/check_env_ban.py` -> `env ban: 3202 reads, all in the allowlist (2345 pairs)`, rc=0;
  - `python3 -m unittest serve.test_legacy_env_warn` -> 18 tests OK;
  - `python3 tools/test_settings_doc.py` -> 5 tests OK.
  (The two that import `serve` run under the project venv's Python; `check_env_ban.py` is stdlib-only.)
- `saguaro.py` passes `python3 -m py_compile` after the one-line change.

## Finding 2 (nit): redundant duplicate `addCleanup` registrations

**What changed** (`ea89bf29b4` - `tools/test_setup_matrix144.py`, `tools/test_ds4_drafter.py`):

- The review listed five spots in `test_setup_matrix144.py` (303-304, 320-321, 373-374, 414-415,
  435-436); there is a sixth of the identical shape the review's list missed - the `bindir` pair at
  463-464 (same test class, same pattern) - and it is fixed too. In all six the branch's added
  `self.addCleanup(shutil.rmtree, X, ignore_errors=True)` sat directly on the pre-existing
  `self.addCleanup(shutil.rmtree, X, True)` (same call, `True` == `ignore_errors`); the added line is
  what drops out, the pre-existing registration stays.
- `test_ds4_drafter.py:182-183`'s two identical `d` cleanups: one drops out (the branch added the
  second on top of the pre-existing first).
- Behaviour-neutral: `shutil.rmtree(..., ignore_errors=True)` ran twice and the second run was a no-op;
  now once. Both files pass `python3 -m py_compile`. Neither module is one of the plan's check-tool
  modules, so nothing in the check tool's list moves.

## Finding 3 (nit): Windows-guard inconsistency in two sweeps

**What changed** (`d9871f233d` - `engines/qfn/src/core/conversation_file_test.cpp`,
`engines/qfn/src/core/idle_host_ram_test.cpp`): both now carry the shape `session_dir_test.cpp` (and
the other five guarded files) already use, so the report's "stubbed out on Windows" claim holds for
them too:

- includes: `#if defined(_WIN32)` -> `<process.h>` + `TEST_GETPID()` = `_getpid()` (the CRT's own, for
  the unique temp-folder names); `#else` -> the sweep's `<cctype>`/`<csignal>`/`<unistd.h>` (and
  `<cerrno>` in idle_host_ram_test, whose unconditional copy the branch added) + `TEST_GETPID()` =
  `::getpid()`. In conversation_file_test.cpp the branch's unconditional `<cctype>`/`<csignal>` moved
  into the POSIX branch; the file's pre-existing `#ifndef _WIN32` sys-include block joined it.
- the `kill(pid, 0)` sweep sits under `#ifndef _WIN32` with the same `#else` stub the sibling files
  carry (`inline void sweep_stale_temp_dirs(const std::string&) {}` - no cheap pid answer on Windows,
  a killed run's folder stays, as the sibling's comment says); the call site in `main()` stays
  unguarded, as in session_dir_test.cpp.
- the temp folder names' pid goes through `TEST_GETPID()` instead of a bare `::getpid()`.

**Verified** (CPU only): both targets rebuilt from `scratch/tmp144/build-qfn`
(`SAGUARO_BUILD_CONVERSATION_TESTS=ON`, host compiler, `nice -n 10`, 6 jobs) and each run alone under
its own fresh TMPDIR - both are on the plan's check-tool program list: `conversation_file_test`
293 checks passed, rc=0; `idle_host_ram_test` OK, rc=0; both TMPDIRs ended empty (the branch's point
still holds after the guard change). `pinned_shared_test.cpp` left as the review found it: already a
Linux-only selftest with an unconditional `<unistd.h>`, consistent.

## Finding 4 (nit): `sm61_join_off_test.cpp` without a trailing newline

**What changed** (`b67b0a34f7`): the file ends with a newline; the diff's `\ No newline at end of file`
is gone. Whitespace only - no rebuild needed.

## HIP / CUDA verification (run here, not deferred)

- **HIP** - configured once, per the instruction: `scratch/hip-syntax/configure/` is this worktree's
  existing `tools/hip_syntax_check.py` configure and its `CMakeCache.txt` carries exactly the named
  inputs (`CMAKE_HIP_COMPILER=/data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++`,
  `MAYA_GGML_DIR`/`SAGUARO_QFN_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`,
  `CMAKE_HIP_ARCHITECTURES=gfx1201`), so the configure was not run a second time (the tool wipes and
  re-configures per run, then sweeps - and the full 668-file sweep is NOT run here: integration runs
  it once). Instead, the branch's changed C++ files (the 13 from `git diff --name-only`, which now
  include the nit-3/nit-4 edits) were looked up in that tree's `compile_commands.json` and, where
  present, run through the tool's own `entry_command()` transform (`-o`/`-c` pair drops,
  `-fsyntax-only` appended, nothing added) - script at `scratch/tmp144/hip_check_changed.py`, results:
  - exactly two of the 13 are in the database - `tests/ds4_engram_reader_test.cpp` and
    `engines/qfn/src/core/pinned_shared_test.cpp` - and both pass `-fsyntax-only` (rc=0, no
    diagnostics). Neither file was touched by the fixes; the check was re-run here anyway.
  - the other 11 - `host_loop_test.cpp`, `conversation_file_test.cpp`, `idle_host_ram_test.cpp`,
    `session_dir_test.cpp`, `sm61_join_off_test.cpp`, both `direct_file_async.cpp` copies,
    `ds4_engram_ram.cpp`, `ds4_pool_test.cpp`, both `ik2` tests - are not in the HIP configure's
    database (its test targets are off): they are test-only translation units the HIP build does not
    compile, so they have no HIP part to check - said so, per the instruction. `sm61_join_off_test.cpp`
    does have a `_hip` shape (`SAGUARO_USE_HIP`, `engines/qfn/CMakeLists.txt:850`), but its full binary
    needs a real ROCm build - the branch report disclosed this and it stays with the manager /
    integration, the right home for a full GPU build. The nit-4 newline and the nit-3 guards do not
    change that.
- **CUDA** - the set of CUDA targets this change touches is empty, verified not deferred: the branch
  changes zero `.cu` files (`git diff --name-only 9deab0f800..HEAD` - all 13 are `.cpp`), every changed
  C++ file is a host test translation unit built by `add_executable` over `.cpp` sources (the review
  verified the CMakeLists sites; both scratch build trees are configured
  `MAYA_ENABLE_CUDA=OFF` / `SAGUARO_ENABLE_CUDA=OFF`), and the review's CUDA-adjacent source
  `runtime/mem/src/backend_cuda.cpp` is untouched. There is no nvcc build for this change to run; the
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` line has no target to point at.

## GPU tests left to the manager (none run here; no card needed by the fixed tests)

From the branch report (`REPORT-tests-tmp-144.md`, "Left for the manager") and the review, unchanged
by these fixes:

- `sm61_join_off_test_hip`: the HIP binary needs the real ROCm build (same source as the verified
  `sm61_join_off_test`, its HIP shape is one define).
- The 8 engines/qfn targets that do not link with `SAGUARO_NATIVE_EXPERTS=OFF` (they need the ggml
  configure - CPU tests, but a build this box's scratch trees are not configured for):
  `group_policy_test`, `pool_test`, `pool_cores_test`, `pool_stress`, `pool_affinity_test`,
  `expert_multi_test`, `expert_parity`, `q2_bitplane_parity` - run once on a ggml-configured build.
- The full `tools/test_tests_leave_nothing.py` suite (26 modules/programs) was not re-run here: the
  review judged it time-prohibitive unattended and the fixes touch none of its Python modules (the two
  test files nit 2 edited are not on its lists; the three C++ files it does carry were rebuilt and run
  individually above, plus the two HIP-database files are untouched). The branch's clean run and
  mutation proof stand as the coder's evidence; the integration's full sweep remains the place for the
  complete pass.

## Notes

- `ref/RULES.md` (12-28) says REPORT-/REVIEW-RESULT/FIX-REPORT/PLAN- files are never committed into
  the branch's tree, but this run's instruction is to write and commit `FIX-REPORT.md`, and the
  branch's own `REPORT-tests-tmp-144.md` is already tracked (`aeca2edf39`). The instruction wins;
  `FIX-REPORT.md` is in `.git/info/exclude` like the other report files, so it is committed with
  `git add -f` (the same treatment the instruction gives `BLOCKED.md`).
- The review's step-4 note (`build/MAYA-BUILD.json`: "no writer found" from the required 440-module
  tree pass) is an investigation outcome, not a deferred item, per the review itself - no action here.
- Rules checked: `ref/RULES.md` (12-28) - the env-ban rule (now satisfied: allowlist lines added,
  `gen_env_switch_table.py` run, `docs/SETTINGS.md` row added for the saguaro.py read, all three named
  checks pass), the "/tmp removal" rule (unchanged by these fixes: the guards/sweeps still hold, and
  the two re-run C++ programs left their TMPDIRs empty), and the report-file rule (noted above).
  D-069 (no decision by a card's product name): none of the fixes names a card. No SPEC rule ids -
  `plans/arch-next/SPEC-saguaro.md` is absent from this tree.
- Stayed inside the worktree: every path used is relative except the toolchain paths the instruction
  itself names (the HIP configure's, already baked into `scratch/hip-syntax/`) and the venv Python
  `/opt/llm/saguaro/.venv/bin/python`. No `cd`, no `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents,
  no `git add -A` (named-path adds only), scratch files under `scratch/`, no Co-Authored-By /
  Claude-Session / Assisted-by lines, nothing pushed.