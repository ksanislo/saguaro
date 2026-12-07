# REPORT-win2-crosscheck-all.md

win2-crosscheck-all: generalise `tools/win_syntax_check.py` to the whole top project (any `compile_commands.json`;
Maya's hip_compat flags from `tools/hip_syntax_check.py:73-88` for HIP) and run it over all of `src/`, reporting each
engine's real Windows compile gaps (feeds win2-ling, win2-ik2).  Base saguaro/dev (ec20e9978).  One code commit
(14e31b437, step 1); steps 2-3 changed no repository file - their outputs are scratch/ (gitignored) - so they carry
no commit of their own; this report is the last commit.  No GPU run, no engine run, no nvidia-smi: the QFN engine was
built (compiled and linked), never run.  No data path outside the worktree was read, listed or written - in
particular the plan's `/data/llm/scratch-xwin` was not touched (see below); outside the worktree this run used only
system toolchain probes (which/version/ls of the compiler folders) and the one allowed interpreter,
`/opt/llm/saguaro/.venv/bin/python`, which ran every Python command here.

## What changed (step 1, commit 14e31b437 - two files)

`tools/win_syntax_check.py`:

1. **Default `--targets` is now per-project.**  `TOP_TARGETS = ("maya", "maya-ds4", "maya-mm3", "maya-hy4",
   "saguaro-ling")` (the top project's engine targets; `maya`'s program is named saguaro-glm, the target keeps its
   old one - `ninja -t inputs` takes both a target's name and its output, verified against a scratch CMake project
   that writes `build maya: phony saguaro-glm`).  `default_targets()` picks QFN_TARGETS for a database whose sources
   sit under `/engines/qfn/`, TOP_TARGETS otherwise, and `main()` falls back to the whole database with a note when
   a database has neither project's targets.  `saguaro-ik2` stays out of TOP_TARGETS: the NVIDIA Windows path does
   not build it (CMakeLists.txt's `NOT WIN32`), so there is no Windows side to check - `--targets saguaro-ik2`
   names it anyway (its AMD side is the `--hip` mode's).
2. **A FILE argument that is a directory expands to every database source under it** (`chosen()`), which is how
   "over all of src/" runs: `... src/`.
3. **An unknown ninja target is said, not swallowed.**  `target_sources()` used to ignore `ninja -t inputs`' exit
   code: an unknown target contributed nothing, so a bare run against a database without QFN's targets printed a
   silent `0/0 files compile` and exited 0.  Now each unknown target is noted on stderr; an explicit `--targets`
   matching nothing is an error (exit 2), and a default selection matching nothing falls back to the whole database
   with a note.  The note fired for real on the bare engines/qfn configure below (no `strata_kq_tab` there - the
   setup's T4 MMQ-tab options name it).
4. **The top project's HIP flags gained tools/hip_syntax_check.py's `command()` (lines 83-88) items that were
   missing**: `-DMAYA_NATIVE_EXPERTS=1` (into MAYA_HIP_DEFS) and `-I<repo>/third_party/ggml`.  MAYA_VERSION and the
   generated maya_build_id.h's `-I` are deliberately NOT added: they ride in the database's own flags (verified on
   real entries - `src/ds4/ds4_main.cpp` carries `-DMAYA_VERSION="0.1.27"` and `-I<cfg>/generated`, and
   `ds4_model.cu`'s nvcc entry already carries `-DMAYA_NATIVE_EXPERTS=1` via maya-ds4's PUBLIC link of
   maya_kernels_cpu and `-I.../third_party/ggml`).  A configure-only database has no `generated/maya_build_id.h`
   file, so ik2_main.cu / ds4_main.cpp's `__has_include` skips it - right for a syntax check (a real build generates
   the header before the target compiles).  hip_syntax_check's `-Wpointer-arith -Werror=pointer-arith` was not
   ported (open question 3).
5. Docstring and `--targets` help updated to the any-project behaviour.

`tools/test_win_syntax_check.py`: a `Selection` class (per-project defaults; the directory expansion; the
unknown-target note through a scratch ninja build, skipped without ninja) and the two new HIP flags pinned in
`test_top_project_hip_uses_maya_compat`.

## Checks run (all CPU-only, inside the worktree, one at a time)

1. **The touched suite, from the repo root:**
   `CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python -m unittest tools.test_win_syntax_check -v`
   → Ran 12 tests, **OK (skipped=1)** - the skip is the Live check (`SAGUARO_WIN_SYNTAX` unset here).
2. **The repo's QFN/engine build into a NEW dir, nice -n 19:**
   `CUDA_VISIBLE_DEVICES= nice -n 19 /opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-win2-qfn`
   → rc ok ("the engine: 3 files, 8:10 min"), `scratch/build-win2-qfn/qfn/saguaro-qfn` linked (108,633,752 bytes).
   The compilers' output `build-engine.log` (repo root, gitignored `*.log`) carries only the base's own warnings
   (conversation_file.cpp:1395/1540 `-Wmissing-field-initializers`, qsa_select.cu #550-D) - none can come from this
   diff, which touches `tools/*.py` only.  The build fetched llama.cpp at the pin into `third_party/llama.cpp`.
   Compile and link only; no repo binary was run; CMake's own configure-time compiler checks are part of the
   configure the plan names.  Linux behaviour: every engine source is untouched by the diff, and the tree still
   builds and links.
3. **Configures (no compilation), for the databases:**
   - top project: `cmake -S . -B scratch/build-win2-top -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
     -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
     -DMAYA_GGML_DIR=$PWD/third_party/llama.cpp` → rc 0 (10.3 s), a 253-file database (302 entries; nvcc 13.1 at
     /usr/local/cuda/bin is not on PATH, so CMake needs it named, as compile_engine does).
   - engines/qfn: the same shape into `scratch/build-win2-qfndb` → rc 0 (11.6 s), a 283-file database.
4. **The generalised tool exercised against both real databases** (`scratch/win2_top_dryrun.py` →
   `scratch/win2_top_dryrun.txt`; the qfn pass inline) - everything up to the clang invocation:
   - top db: `default_targets` → the five TOP_TARGETS; `ninja -t inputs` over them → 163 source files (24
     third_party ggml - the tool's own filter drops them, 18 strata-ggml-cuda build-dir copies, 121 under src/);
     default mode checks 42 host C++, `--cu` adds the 97 .cu host sides.  The `src` directory argument → 160 files
     (75 host C++ + 85 .cu).  Command construction for every selected file in all three modes (host C++, `--cu`,
     `--hip`): **0 malformed**.
   - qfn db: `default_targets` → QFN_TARGETS; the bare configure (no T4 MMQ-tab options) has no `strata_kq_tab` →
     the new note fires ("this build has no such target: strata_kq_tab") and the run continues with what exists
     (177 sources, 140 after the third_party filter).  The HIP command for `src/core/layer.cpp` carries the three
     forced shims and `-DSAGUARO_USE_HIP=1` as before.
5. **Static candidate scan** (`scratch/win_gap_scan.py` → `scratch/win_gap_scan.txt`), the compiler-free first pass
   at what the live run will show: 41 files under src/ name a POSIX-only header/call or an MSVC STL trap; 6 of them
   name no `_WIN32` / `_MSC_VER` / `__linux__` / `__unix__` anywhere.  Hand inspection of those 6:
   `src/core/glm_cpu_bench.cpp` is not built on Windows (CMakeLists.txt's `if(NOT WIN32) # pread / unistd.h`), the
   three `src/metal/` files are macOS-only, and `src/ik2/ik2_convs.hpp:305-306` + `src/ling/ling_restore.hpp:305,665`
   use portable C++17 filesystem API (`last_write_time`, `file_time_type::clock` - no `clock_cast`/`to_sys`, the trap
   engines/qfn met) - likely fine, but only the live run is the arbiter.  Spot checks confirm the win-aware files'
   handling is real: `src/ling/ling_main.cu`'s execvp path sits in the `#else` of `#if defined(_WIN32)` with a clean
   Windows refusal (ling_main.cu:97); `src/core/pinned.cu`'s `<linux/mman.h>` is under the `#else` of
   `#ifdef _WIN32` (pinned.cu:23-30); `src/mm3/mm3_model.cu:1943`'s "fork" is a stream method (false positive);
   `src/kernels/cpu/expert_parity.cpp`'s fseeko is under `#if defined(_MSC_VER)` → `_fseeki64`.  Conclusion: the
   static pass finds **no confirmed gap and cannot** - macros windows.h defines and MSVC STL subtleties are
   compiler-visible only, which is what the tool exists for.

## The live run - blocked in this sandbox, commands for the manager

This machine has no clang anywhere reachable (PATH, /usr/bin, /usr/lib/llvm*, the venv's bin) and no ROCm; the plan
names clang + the xwin SDK at `/data/llm/scratch-xwin`, which is outside this run's permitted area (the run rules
forbid reading, listing or writing any path outside the worktree), and "everything you need is in the worktree" held
for everything but the compiler itself.  The house precedent is the same: the qfn-windows tasks left the live check
to the manager's xwin/clang environment.  Everything up to the clang invocation is verified here (item 4 above);
the clang pass is:

```sh
# top project - all of src/, host C++ + .cu host sides (the database is already configured in scratch/):
python tools/win_syntax_check.py --compdb scratch/build-win2-top --xwin <xwin splat dir> \
    --clang <clang 18+> --cuda /usr/local/cuda --cu src/
# ... and the engines' default target set (163 files, incl. the strata-ggml-cuda copies):
python tools/win_syntax_check.py --compdb scratch/build-win2-top --xwin <xwin splat dir> \
    --clang <clang 18+> --cuda /usr/local/cuda --cu
# the AMD build's host side instead of / beside it:  --hip <ROCm tree>
# engines/qfn (configure with the setup's T4 options so strata_kq_tab exists - open question 4 - then):
python tools/win_syntax_check.py --compdb scratch/build-win2-qfndb --xwin <xwin splat dir> \
    --clang <clang 18+> --cuda /usr/local/cuda
# the suite's live check:
SAGUARO_WIN_SYNTAX="<xwin dir>:<clang>" python -m unittest tools.test_win_syntax_check
```

(On the dev machine the xwin splat + clang are at `/data/llm/scratch-xwin` per the plan; SDK 10.0.22621 per the
tool's docstring.)

## Per-engine inventory (the feed for win2-ling / win2-ik2)

Under src/ (database files, host + .cu): core 22, ds4 13, hy4 10, ik2 7, kernels 77, ling 6, mm3 12, platform 3,
prefill 4, program 1, spec 3, strata_fmt 2 - 160 total.  What each engine target compiles directly is in
`scratch/win2_per_target.txt` (the shared libraries - maya_kernels 38, maya_mmq 20, maya_kernels_cpu 14, maya_engine
12, maya_core 6, maya_spec 3, maya_prefill 2 - carry the rest, and `ninja -t inputs` folds them in).  The two feeds:

- **saguaro-ling (16 direct):** src/ling/{ling_main.cu, ling_model.cu, ling_kernels.cu, ling_vision.cu,
  ling_parity.cpp, ling_ds4_compat.cu} + shared src/hy4/{hy4_kernels.cu, hy4_lane.cpp, hy4_tp.cpp},
  src/hy4/ds4/{ds4_iq_cpu.cpp, ds4_gguf_cpu.cpp}, src/ds4/{ds4_iq.cu, ds4_lt.cu, ds4_lane_parity.cpp},
  src/kernels/cuda/{glmd_dec.cu, glmd_batch.cu}.  Static candidates: `src/ling/ling_restore.hpp` (file_time_type -
  portable, see above), `src/ling/ling_main.cu` (execvp - guarded, verified), `src/ling/ling_sys.hpp` (win-aware).
- **saguaro-ik2 (7 direct):** src/ik2/{ik2_main.cu, ik2_draft.cu, ik2_cpu.cpp, ik2_lane.cpp} + shared
  src/hy4/ds4/{ds4_iq_cpu.cpp, ds4_gguf_cpu.cpp}, src/hy4/hy4_lane.cpp.  Not in TOP_TARGETS (open question 2): for
  its AMD side run `--targets saguaro-ik2` with `--hip`.  Static candidate: `src/ik2/ik2_convs.hpp` (file_time_type -
  portable, see above).

## GPU / Windows tests left to the manager

1. The live `win_syntax_check` runs above (top project: `src/` + default targets + `--cu`, and `--hip` against a
   ROCm tree; engines/qfn with the T4-options database) - the real per-engine Windows gap list, which is what
   win2-ling and win2-ik2 consume.
2. `SAGUARO_WIN_SYNTAX="<xwin dir>:<clang>" python -m unittest tools.test_win_syntax_check` (the Live check,
   skipped here).
3. The real-hardware MSVC build+run on a Windows PC for the engines the Windows CI does not cover: windows.yml
   compiles engines/qfn and saguaro-hy4 only; saguaro-glm / -ds4 / -mm3 / -ling have no Windows build anywhere yet -
   the cross-check is their only Windows lens.
4. No GPU test is owed by this task: no GPU code, engine source or serve code changed (`tools/*.py` only).  The
   `scratch/build-win2-qfn/qfn/saguaro-qfn` binary exists if a smoke run is wanted; none was run here.

## Open questions

1. The plan's central deliverable - each engine's **real** Windows compile gaps - needs the clang+xwin environment
   this run could not reach.  Until the manager runs item 1, win2-ling / win2-ik2 have the inventory and the static
   candidate list, not a gap list; the scan's verdicts are hand-checked candidates, explicitly not gaps.
2. saguaro-ik2's Windows story is HIP-only (CMake's `NOT WIN32`); whether win2-ik2 wants the `--hip` cross-check
   over its 7 files + the shared hy4/ds4 files it compiles, or a Windows-NVIDIA target that does not exist yet, is
   the plan author's call.
3. hip_syntax_check.py's `-Wpointer-arith -Werror=pointer-arith` (the void*-arithmetic gate, ROCm clang's hard
   error kept an error) was deliberately not ported into WIN_BASE: MSVC's void* arithmetic semantics differ and a
   blind port would flood the Windows run; flagging that class on Windows is a separate decision.
4. The bare engines/qfn configure lacks `strata_kq_tab` (the setup's T4 options name it: `-DSAGUARO_MMQ_TAB=ON
   -DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q6_k;q8_0`); the manager's qfn database should carry them (or
   reconfigure scratch/build-win2-qfndb with them) so the default target set is whole.  The note makes the gap
   visible either way.
5. MAYA_VERSION="0" (hip_syntax_check.py's stand-in) is not added: the database carries the real version; a
   hand-written database without it would fail on the engines' version strings - the tool's contract is that the
   flags come from a real configure.

## Files (this task)

- `tools/win_syntax_check.py`, `tools/test_win_syntax_check.py` - commit 14e31b437 (named-path add, no attribution
  lines).
- `REPORT-win2-crosscheck-all.md` - this file, force-added past the shared info/exclude that names it (the house
  way).
- scratch/ (gitignored, not committed): `build-win2-qfn/` + `build-win2-qfn.log` (the engine build),
  `build-win2-top/` + `conf-win2-top.log` (the top database), `build-win2-qfndb/` + `conf-win2-qfndb.log` (the qfn
  database), `win_gap_scan.py` / `.txt` (the static scan), `win2_top_dryrun.py` / `.txt` (the dry run),
  `win2_per_target.txt` (the per-target inventory); `build-engine.log` at the repo root (the compilers' output,
  gitignored `*.log`).

The PLAN file (`PLAN-win2-crosscheck-all.md`) is left uncommitted, as the house does.