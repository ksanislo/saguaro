# REPORT-win2-tools.md - items F + G: the tools' Linux-only assumptions (1.3.6)

The plan (PLAN-win2-tools.md, the worktree's two-line copy of PART2-ALL.md's items F + G): audit the drafter
builders and every tool setup/server call - tools/calibrate*.py, make_profile.py, ram_budget.py, maya_bench.py,
gguf_reader.py, iq_pack.py, ds4/*, mm3/*, hy4/pack_gguf.py, mtp_from_gguf.py, mtp_rt.py, qwen4_dayone.py ... -
for Linux-only assumptions (/proc, os.fork, signals, paths, shell calls, fcntl, os.sched_*); fix with portable
code + unit tests that run on Linux with sys.platform patched to win32 where reasonable. Linux behaviour must
stay identical; check with the repo's QFN/engine build into a NEW dir (nice -n 19) and the touched suites from
the repo root; Windows compile check from Linux via tools/win_syntax_check.py; no GPU runs. Base: saguaro/dev
(ec20e9978). Three commits, four files.

## The audit

Read in full or swept line by line for the plan's categories: every named file above, plus the neighbours the
named files reach or the setup imports beside them - qfn_calibrate.py (saguaro.py:111 imports it for the QFN
setup), _paths.py, strata_tokenizer.py, data_folders.py, qwen4_fit.py, qfn_fit.py, hy4_fit.py, mtp_pack.py,
mtp_fetch.py, draft_vocab.py, and the engines/qfn/tools/ copies the QFN setup calls (iq_pack.py,
strata_tokenizer.py, qfn_gguf_reader.py, _paths.py). serve/server.py's only tools/ imports are config_names and
maya_quants (pure, not in the plan's list); saguaro.py's own subprocess calls are all list-form (no shell).

Category by category:

- **/proc** - maya_bench.py is the only named file that reads it, and every read is guarded: the container
  checks (_detect_container, maya_bench.py:351-373), /proc/<pid>/comm (proc_said, :432-435, with the Windows
  caller passing container=False), /proc/stat (cpu_load_now, :533-545, falling back to os.getloadavg under
  (AttributeError, OSError) and then to None). mem_vs_ctx.py and tools/qfn/speed.py read /proc by design and
  say so; they are Linux-only tools outside the plan's list (Observations).
- **os.fork / multiprocessing** - none in the named files. ds4/ref_gguf.py:324 and ds4/ref_ernie55.py:422 run
  their CPU expert pools on ProcessPoolExecutor with an explicit `multiprocessing.get_context("spawn")`
  (Windows-safe, safe after CUDA init - their own comments say so).
- **signals** - none in the named files (setup_bridge.py, setup_tui.py, mem_vs_ctx.py, maya_nightly.py and
  card_tests/ use them; all outside the list).
- **fcntl** - none anywhere in the named files.
- **os.sched_*** - the three sites in the named files (calibrate_ds4_tp.py:93, calibrate_glm.py:130,
  ds4/ref_gguf.py:437) all already carry the `except (AttributeError, OSError)` -> `os.cpu_count()` fallback;
  ds4/ref_gguf.py's comment even says "Windows has no sched_getaffinity". (test_ds4_ref_gguf.py:521's is in a
  test, outside the list.)
- **shell calls** - no `shell=True`, no os.system, no /bin/sh in any named file. Every subprocess call is a
  list: curl / git / cmake / nvidia-smi / rocm-smi / strata_tokenizer.py via sys.executable / the engine's own
  exe - each guarded where the program may be missing (maya_bench._out's (OSError, SubprocessError),
  parallel_test.py:188, qwen4_dayone.llama_head's (OSError, CalledProcessError)). qwen4_dayone's shlex.quote
  is display-only (the run gets the raw list).
- **paths** - the three findings, all fixed below. Everything else is portable: pathlib throughout, expanduser
  for ~, tempfile for scratch, _paths.py's grandparent guard for a shallow install (its comment names G:\Strata),
  iq_pack.py's os.link with a shutil.copyfile fallback (both copies), os.name == "nt" branches where a Windows
  branch is needed (ds4/slot_keep_test.py:62's PeekNamedPipe, maya_bench.on_windows).

Found already portable, verified, not touched: maya_bench.py (the Windows desktop-app list at :329, the
.exe-tolerant ENGINE_NAME at :345, gpus_busy_nvidia/proc_said's windows= parameters, the git/cmake --compare
path); calibrate.py, calibrate_draft.py, calibrate_ds4.py, calibrate_ds4_tp.py, calibrate_glm.py (the /sys
topology reads at :136-184 guarded with (OSError, ValueError) - False/[] on a box without sysfs),
calibrate_mm3_prefill.py (Popen list, p.kill()), make_profile.py, ram_budget.py, gguf_reader.py, iq_pack.py,
mtp_from_gguf.py, mtp_rt.py, qfn_calibrate.py, hy4/pack_gguf.py, ds4/pack_gguf.py, ds4/pack.py,
ds4/pack_ernie55.py, ds4/vision_pack.py, ds4/ref_gguf.py, ds4/ref_ernie55.py, ds4/slot_keep_test.py,
ds4/parallel_test.py, mm3/* (mm3/calibrate.py:40's TP gate already skips on `sys.platform == "win32"` - the
engine refuses TP there), the engines/qfn/tools/ copies.

## What changed

**Step 1 (commit 6548e99cc) - tools/qwen4_dayone.py's two build programs.** Both findings are the plan's
"paths" class: Windows' CMake build appends .exe, and the tool spelled both programs bare.

- `--engine`'s default (was qwen4_dayone.py:218) spelled `build/qfn/saguaro-qfn`: on Windows step 5 could
  never find the engine - it printed "later (no engine built yet)" beside a built saguaro-qfn.exe (the setup
  itself spells the Windows name, saguaro.py:933). Now `engine_default()` (:48) builds it through `exe()` (:42),
  which appends `.exe` on `sys.platform == "win32"` and leaves every other OS the bare name.
- `quantize_bin()` (was :188-193) looked for `llama-quantize` in build-qwen4/bin then build/bin: on Windows it
  never found llama.cpp's quantizer (llama-quantize.exe) and fell to the fallback path, which the run then
  failed on. Now it looks for the OS's name in the same two folders and falls back the same way (:199).
  (fetch_commands' `--target llama-quantize` at :185 is a CMake target name, not a file - untouched.)

Linux identical: `exe()` returns the bare name there, so the default and the found path are the same strings
as before. The platform check is `sys.platform == "win32"` - the plan's test technique patches sys.platform,
and the tools already use that check (mm3/calibrate.py:40); the setup's `WIN` (os.name == "nt", setup.py:28)
is the installer's own switch, which the tools do not import.

**tools/test_qwen4_dayone.py (new)** - 9 tests: exe()/engine_default()/quantize_bin() on both sides, the
Windows side with sys.platform patched to win32 (the plan's technique): the .exe names, the default's path,
the exe found, a bare name NOT taken on Windows, the build-qwen4-before-build order, the fallback per
platform.

**Step 2 (commit 3477c23f7) - tools/ds4/drafter_pack.py's --requant --lib default.** The default (was :176)
spelled `~/llama.cpp/build/bin/libggml-base.so` - a library Windows never produces (llama.cpp's CMake names it
ggml-base.dll there, no lib prefix), so `--requant` without `--lib` could only fail to load on a Windows PC.
`default_lib()` (:169) picks the name by the same `sys.platform == "win32"` check and expands the same
~/llama.cpp/build/bin folder as before; `--lib` keeps its help text and its override (:183). Linux identical:
the name is libggml-base.so there and the path is the same string as before.

**tools/test_ds4_drafter.py's RequantLib** - 3 tests: the two defaults (Windows side patched), and main()
wiring the default into requant() (a patched requant captures the lib argument).

**Step 3 (commit 42a2dba92) - the tests' bare-name side patches sys.platform to linux too.** windows.yml:101
runs `unittest discover -s tools -p "test_*.py"` on a Windows runner, so both new test modules run there; the
bare-name assertions as first written read the host's platform as it stood and would have answered with the
.exe names on a Windows PC and failed. Every platform-dependent assertion now patches both ways (win32 for the
Windows side, linux for the bare-name side), so neither test asserts on the host's own platform and both
suites hold on any host. No tool code changes.

## Tests run and their results (repo root, /opt/llm/saguaro/.venv/bin/python, CUDA_VISIBLE_DEVICES=, one at a time)

- `tools.test_qwen4_dayone`: **9 OK** (after the change; re-run after the step-3 test fix, at the branch HEAD).
- `tools.test_ds4_drafter`: **11 OK** (after the change; re-run after the step-3 test fix, at the branch HEAD -
  the 8 pre-existing plus the 3 new).
- py_compile clean on all four changed files; both tools' `--help` build and print (the argparse wiring intact).
- tools/test_setup_qwen4.py - the one module outside the plan's list that reads qwen4_dayone (its DayOne class
  runs `D.main(... --dry-run)`): **checked by inspection, not run** (not plan-named, per the house rule the
  previous tasks' reports follow). Its assertions touch none of the changed defaults, and on Linux the default
  is byte-identical (engine_default() returns the same str(...) the old inline default did).

## Linux behaviour identical - the plan's engine build

`tools/build.py scratch/build-win2-tools` under `nice -n 19` (a NEW dir; the setup's getter fetched llama.cpp
at the pin; CUDA 13.1's nvcc with the default g++, sm_75): **rc 0, [97/97], saguaro-qfn linked (108 MB)**, the
stamp in scratch/build-win2-tools/QFN-BUILD.json. The compilers' log (build-engine.log at the repo root, as
the build writes it; git-ignored) carries 9 warnings, all pre-existing and none reachable from a Python-only
change: layer.cpp's known five (609, 3255, 3326, 3618, 3768), conversation_file.cpp's two missing initializers
(1395, 1540), verify.cpp's unused f (3778), generate.cpp's unused w (17535). The change is Python-only - no
C++ file, no cmake input - so the build verifies the tree at this HEAD compiles and links as before; nothing
in it reads tools/*.py. The build artefacts (scratch/build-win2-tools, third_party/llama.cpp,
build-engine.log) are all git-ignored; the worktree is clean.

`tools/win_syntax_check.py`: **not applicable** - it syntax-checks C++ sources (an engine's) against the MSVC
headers from Linux; this change touches no C++ file. (Its live check would also need the xwin SDK and clang
outside the worktree, which this run may not read.)

No GPU run, no engine run, no nvidia-smi: the build compiles GPU code (the plan's check, allowed), nothing
here starts it.

## GPU / Windows tests left to the manager (none run here)

1. A real Windows PC: tools/qwen4_dayone.py's steps 4-5 finding llama-quantize.exe and saguaro-qfn.exe (the
   dry run prints the engine's path; a full run converts and quantizes), and tools/ds4/drafter_pack.py
   --requant loading ggml-base.dll from a Windows llama.cpp build.
2. The unit tests above are host-independent (step 3: both platform sides patched), so they hold on a Windows
   PC as they do here - windows.yml's discover run covers them there without a manager action.
3. Nothing in this change implies a GPU test: no engine behaviour, no card use.

## Observations outside the fix (left as they are, with the reason)

- **tools/ds4/slot_api_image_test.py:24** spells `LOG = "/home/mark/LLM/maya/maya-ds4.log"` - a manual
  developer card test ("Meant for the running Saguaro"), whose docstring says "(URL/LOG at the top of this
  file)": the constants are the author's documented edit points, the log reads are already guarded
  (OSError -> no engine lines shown, the checks still run), and it is not a setup/server call. Changing its
  default would alter a documented dev script for no Windows-flow gain.
- **tools/maya_quant/gptq.py:263 and tools/maya_quant/quantize.py:138** default `--ggml` to
  /mnt/nvme/maya/ggml-so/bin/libggml-base.so - the same personal-path class, but maya_quant is no drafter
  builder and no setup/server call reaches it (saguaro.py and serve/server.py never import or run it); outside
  the plan's list. Flagged for the plan's author, not fixed.
- **Text-mode writes in the pack tools** (tensors.txt, ds4.txt, hy4.txt, merges.txt, ... without
  newline="\n") would carry CRLF on Windows - harmless by design: the engines' parsers strip a trailing \r
  explicitly (src/ds4/ds4_packinfo.cpp:82, src/hy4/hy4_pack.hpp:87 and :102, src/mm3/mm3_pack.hpp:45 and :56 -
  the mm3 comment reads "a pack written on Windows in text mode"), and every Python reader of these files
  opens text mode (universal newlines) or splits on splitlines(). Verified, no change. (iq_pack.py and
  calibrate_mm3_prefill.py already write their engine-read files with newline="\n".)
- **mem_vs_ctx.py and tools/qfn/speed.py** read /proc by design and check for it before starting
  (mem_vs_ctx.py:657 says the box needs /proc); Linux-only tools outside the plan's list.

## Open questions

1. drafter_pack.py's Windows default (~/llama.cpp/build/bin/ggml-base.dll) is read from llama.cpp's CMake
   naming convention (no lib prefix on Windows, .dll suffix) and assumes the single-config (Ninja) layout - a
   multi-config generator's build would put it under bin/Release/ (or bin/Debug/). Only a Windows PC can
   confirm the folder; --lib is the override either way (manager test 1).
2. The plan's list ends in "...". The neighbours reached from the named files (qfn_calibrate.py, mtp_pack.py,
   mtp_fetch.py, draft_vocab.py, qwen4_fit.py, qfn_fit.py, hy4_fit.py, data_folders.py, strata_tokenizer.py,
   the engines/qfn/tools/ copies) were audited with them and are clean. The worktree's PLAN-win2-tools.md
   carries only the summary - PART2-ALL.md itself is outside the worktree and unreadable here - so if items
   F + G name further files beyond the summary's list, they are not covered by this run.
3. VERSION stays 1.3.5-dev: the "(1.3.6)" in the plan is the milestone tag, and the precedent of the 1.3.5
   tasks (b7e7fc391 and its review cycle) is that VERSION moves with the release commit, not per task.

No attribution lines; named-path commits (tools/qwen4_dayone.py + tools/test_qwen4_dayone.py, then
tools/ds4/drafter_pack.py + tools/test_ds4_drafter.py, then the two test files' platform patches); the report
is force-added past the shared info/exclude that names REPORT-win2-tools.md - the house way; the PLAN left
uncommitted as before.