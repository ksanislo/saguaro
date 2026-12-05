# i4 - tools/qfn/build.sh on a fresh clone (REPORT)

Plan: PLAN-i4-buildsh-fresh-clone.md (issue #3, with #4's machine as the context). Base: the worktree's checkout
43e74dacf (1.3.0-rc4; saguaro/dev = release/1.3.0). Target 1.3.1. Branch saguaro/q1-i4-buildsh-fresh-clone.
Owner rules kept: no legacy switches added, QFN the reference, a commit per step, the plan's test modules green,
no GPU runs, no attribution lines. serve/qfn_engine.py and engines/ untouched (no re-extraction owed).

Commits (on top of 43e74dacf, after the merged-in u4 tip 4af514ba5):

- 1dde4b2ef  step 1 - the merge of saguaro/q1-u4-one-build-entry (the plan's coordination)
- 0c8c0d862  step 2 - 1.3.0's --geo qwen4 rides the wrapper again
- cebba15d3  the merged test_qfn_cmake counts follow 1.3.0's qwen4 ExternalProjects
- 97d7f71a9  step 3 - issue #3: the fresh-clone fetch and the .venv-first tool finding
- 3d69eef6a  step 3b - the tests for both
- a1442d150  a docstring's grammar
- (this report)

## What the issue asked for

Issue #3's hand-build notes, verbatim: "tools/qfn/build.sh needs QFN_GGML_DIR when the tree has no
third_party/llama.cpp (a fresh clone; the message says so), and ninja/cmake on PATH (I used the setup's
.venv/bin); it refuses to reuse a build folder (good)."  The tester's box (2x Tesla P40, no P2P, Xeon v2 without
AVX2, an unprivileged LXC) built fine by hand once those two were supplied by hand - the ask is that a fresh
clone supply them itself.

## Step 1 - the coordination with u4 (1dde4b2ef)

The plan: "Coordinate with u4-one-build-entry (passed review, not merged): build on its branch if it changes
build.sh."  It does - u4 (tip 4af514ba5, based on the older dev e2ff07527) turns tools/qfn/build.sh into a thin
wrapper over a new tools/build.py (the setup's own configure lines, one recipe for CUDA / HIP / Pascal / Metal;
u4's REPORT-u4-one-build-entry.md has the flag-by-flag side-by-side).  So this branch stacks on u4's tip:
`git merge saguaro/q1-u4-one-build-entry`, computed beforehand with `git merge-tree` (one conflicted path).

The one conflict was tools/qfn/build.sh itself: 1.3.0 had added --geo qwen4 to the old script (882a405a6,
831867aaf) while u4 rewrote the whole file as the wrapper.  Resolved to u4's wrapper (the plan's "build on its
branch"); step 2 then carries 1.3.0's --geo over the wrapper, so no commit in between drops a documented
feature.  Everything else auto-merged and was verified: saguaro.py keeps both u4's cuda_arch_refusal (the
CUDA-13/Pascal refusal for a given --nvcc) and 1.3.0's QFN_QWEN4_TARGET compiled path; CMakeLists.txt keeps the
qfn_qwen4_engine ExternalProjects (CUDA and HIP) and u4's host-compiler forwarding to the sub-build on every
arch list; docs/SETUP.md, docs/DIVERGENCE.md and .github/workflows/windows.yml take u4's sides.  py_compile on
the merged saguaro.py / setup.py / tools/build.py clean.

## Step 2 - --geo qwen4 over the wrapper (0c8c0d862)

docs/SETTINGS.md:2497/2500 names `tools/qfn/build.sh DIR --geo qwen4` (the compiled Qwen4 geometry, path B),
and u4's wrapper predates that option - taking it wholesale would have made those rows false.  Restored:

- tools/qfn/build.sh parses --geo / --geo=* (the old script's syntax, the old `${2:?--geo takes qwen4}`) and
  passes `${GEO:+--geo "$GEO"}` to tools/build.py; the usage line and the header comment name it again.
- tools/build.py gains --geo: qfn_target_of(a) maps it onto SG.QFN_QWEN4_TARGET for compile_engine /
  compile_engine_hip (the top CMake's qfn_qwen4_engine branch already carries Qwen4's sizes, the q6_k downs and
  -DSAGUARO_GEO_QWEN4=ON - nothing is retyped) and onto compile_engine_metal_qfn's qwen4 kwarg - the same target
  the setup's own compiled Qwen4 step builds (saguaro.py's build_step, `target = QFN_QWEN4_TARGET if compiled
  else QFN_TARGET`).  A bad --geo is refused with the old script's words ("--geo: 'x' is not a compiled geometry
  (qwen4)").  The build's exe check now resolves through SG.exe_for_target, so it names the binary the target
  really wrote (<dir>/qfn-qwen4/saguaro-qfn-qwen4 for the geometry).
- cebba15d3 follows from the same merge: u4's test_qfn_cmake pinned `${_qfn_make_arg}` (CUDA) and the HIP
  CMAKE_ARGS prefix at one occurrence each; 1.3.0's two qwen4 ExternalProjects are legitimate second uses - the
  counts move to 2, the test's point (the sub-builds each get a ninja / the make program) unchanged.

## Step 3 - the fresh clone (97d7f71a9)

In tools/build.py (the recipe the wrapper execs; the wrapper itself needs no new logic - it already prefers
<R>/.venv/bin/python, which is what makes the setup's own venv_tool resolution land in .venv/bin):

- **The pinned checkout is fetched itself.**  llama_dir: with no --llama-dir, a missing
  third_party/llama.cpp is fetched through the setup's own getter, setup.get_llama_cpp (the zip at
  LLAMA_CPP_COMMIT 3cf03257f, no git - the same call the setup's step 3 makes, resumable, with the setup's
  damaged-zip and someone's-own-checkout manners), and the fetched folder flows into
  -DSAGUARO_QFN_GGML_DIR like any checkout.  The old build.sh stopped here and named QFN_GGML_DIR (issue #3's
  first half).  --llama-dir's (and the wrapper's QFN_GGML_DIR=) folder is still required to exist - the getter
  only ever fetches the default location.  --print downloads nothing, as before.
- **cmake / ninja, the repo's .venv/bin first.**  New tool(name): <repo>/.venv/bin (Scripts on Windows) first -
  the setup's step 3 pip-installs cmake and ninja there (setup.py's PY_PACKAGES; the tester reached for that
  .venv/bin on PATH by hand) - then the running Python's own environment (saguaro.venv_tool's place, so the
  wrapper's .venv python and an activated venv both land here), then PATH.  New check_tools, run in main before
  the llama.cpp step and before anything configures: a tool in neither place stops the build with "no cmake and
  no ninja in <repo>/.venv/bin or on PATH" and the way to get it (run ./saguaro.sh --setup once - it pip-installs
  both into .venv - or install them).  The guard order stays u4's documented one: build-dir -> toolkit refusal ->
  tools -> llama.cpp.
- docs/SETUP.md's "Building without the setup" section gains --geo qwen4 and the fresh-clone words (the fetch,
  the .venv-first finding, the clear stop).

Step 3b (3d69eef6a) - the tests: tools/test_build_py.py gains FreshCloneAndTools (the fetch fires through a
patched getter - no network - and the fetched folder reaches the configure line; a checkout that is there is not
refetched; a tool in neither place stops with the setup named, before anything is configured; tool() resolves the
repo's .venv/bin before PATH and falls back to it) and the --geo pair (target saguaro-qfn-qwen4 with
-DSAGUARO_QFN=ON; a bad --geo refused); common() patches BD.tool so the line tests stay hermetic off this
machine's PATH.  tools/test_qfn_build_sh.py gains the wrapper's --geo / --geo=* passthrough and the --help
mention.

## Files changed (43e74dacf..HEAD, excluding the merged-in u4 side)

- tools/qfn/build.sh      - the merge took u4's wrapper; --geo / --geo=* parsing, the usage line, the header,
                            and the exec passthrough added over it (step 1 + 2)
- tools/build.py          - --geo (parse, qfn_target_of, the three run_* backends, the exe check), the
                            get_llama_cpp fetch in llama_dir, tool() + check_tools (steps 2 + 3)
- tools/test_build_py.py  - FreshCloneAndTools + the --geo pair + the hermetic BD.tool patch (step 3b)
- tools/test_qfn_build_sh.py - the --geo passthrough tests, the --help assertion (step 3b)
- tools/test_qfn_cmake.py - the two counts follow 1.3.0's qwen4 ExternalProjects (cebba15d3)
- docs/SETUP.md           - --geo qwen4 + the fresh-clone words in "Building without the setup" (step 3)

(From the merge itself, u4's side: tools/build.py's first cut, REPORT-u4-one-build-entry.md, saguaro.py's
cuda_arch_refusal + the host compiler's reach, CMakeLists.txt's forwarding, docs/DIVERGENCE.md,
.github/workflows/windows.yml, test_qfn_build_sh's rewrite, test_qfn_cmake's first cut.)

## Tests run, one at a time, all CPU-only

The environment: this worktree has no .venv and the system python3 (3.13) lacked five of the setup's packages
that some tests import through serve.frontend / tools.qwen4_dayone - jinja2, regex, tqdm, pillow, psutil,
jsonschema.  Installed with `pip install --target scratch/pylibs` (inside the worktree, gitignored) and run
with PYTHONPATH=scratch/pylibs.  Before that, tools/test_setup_hy4 (1 error) and tools/test_setup_ik2 (1 error)
failed on `ModuleNotFoundError: jinja2` and tools/test_setup_qwen4 on `regex` - an environment gap predating
this diff (none of its files is in those import chains); all three are green with the packages present.

The plan's modules - all 16 tools/test_setup_*.py, each alone (PYTHONPATH=scratch/pylibs):

| module | result | | module | result |
|---|---|---|---|---|
| test_setup_amd | OK | | test_setup_mm3 | OK |
| test_setup_buildlog | OK | | test_setup_qfn | OK (skipped=1) |
| test_setup_dash | OK (skipped=45) | | test_setup_qwen4 | OK (97 tests) |
| test_setup_download | OK | | test_setup_server_settings | OK |
| test_setup_ds4 | OK | | test_setup_tui | OK (skipped=14) |
| test_setup_hy4 | OK (35 tests) | | test_setup_vswhere | OK |
| test_setup_ik2 | OK | | test_setup_intel | OK |
| test_setup_ling | OK | | test_setup_memlock | OK |

The modules covering the files this branch changes (the plan's "tests green", and u4's own modules for
build.py / the wrapper):

- tools/test_build_py:      20 OK  (u4's 13 + the 7 new)
- tools/test_qfn_build_sh:  11 OK  (u4's 10 + the --geo passthrough)
- tools/test_qfn_cmake:      2 OK  (after cebba15d3's counts)

Smoke checks (no compiler, no GPU, no network): the wrapper with a fake python3 on PATH passes --geo qwen4 and
--geo=qwen4 through to tools/build.py's argv; `tools/build.py --help` lists --geo; `--geo banana` is refused
with the old script's words; `--print` still shows every backend's configure and build lines and makes no build
folder.  The first 12 lines of tools/qfn/build.sh still carry the three words test_qfn_build_sh pins (the
"USERS build with ./saguaro.sh --setup" note u4's test checks).

No GPU was touched: no nvcc run (this box has /usr/local/cuda-13.1 but nothing was compiled), no engine, no
nvidia-smi, no card test.

## GPU work left to the manager

Nothing in this diff needs a card to verify - the build entry's decisions are all tested above - but the
end-to-end the issue reports is a real machine's, and this box cannot give it (no CUDA 12.x toolkit here, and
compiling the engine is the manager's call):

1. **Issue #3's reproduction, on the tester's P40 box (or any fresh clone):** clone, do NOT run the setup, then
   `tools/qfn/build.sh scratch/build-p40 --cuda /usr/local/cuda-12.8 --arch 61` - expect: llama.cpp fetched at
   3cf03257f by itself (the setup's getter), cmake/ninja found (.venv/bin after one `./saguaro.sh --setup`, or
   PATH), the sm_61 build to completion; and with neither toolkit nor .venv nor PATH tools: the new clear stop.
2. **The refusal still reads:** a CUDA 13 toolkit with --arch 61 (unit-tested here, worth one real run): the
   cuda_arch_refusal reason and where the 12.x toolkit lives, before anything runs.
3. **--geo qwen4 end to end:** `tools/qfn/build.sh scratch/build-qwen4 --geo qwen4` on a box with a toolkit -
   <dir>/qfn-qwen4/saguaro-qfn-qwen4 with its q6_k kq libraries, as the setup's compiled Qwen4 step builds it.
4. **The Windows CI job** (.github/workflows/windows.yml, u4 re-commented): the runner's python suite (this
   branch's test_build_py / test_qfn_build_sh / test_qfn_cmake additions) and its standalone engine compile.
5. The engine's own card tests (ctest under a real build) stay where they were - this diff compiles nothing new.

## Open questions

1. **The base moved under the branch.**  The worktree was cut at 43e74dacf (1.3.0-rc4); saguaro/dev is now
   3d6c97adf (1.3.0-rc5: r130-fixes, the d6 feature matrix, u5b).  Not fast-forwarded here - that is the
   manager's merge call.  rc4..rc5 touched neither tools/qfn/build.sh, tools/build.py, CMakeLists.txt nor
   setup.py; it did touch saguaro.py and docs/SETUP.md (r130-fixes), where this branch's merge with u4 and the
   SETUP.md bullet also live - expect small merge-time contacts there, none in the build tooling.
2. **Merge order with u4.**  u4 is based on the older dev (e2ff07527) and its build.sh rewrite conflicts with
   1.3.0's --geo script the same way this branch's did.  Merging u4 into dev alone will hit that conflict; this
   branch carries the resolution and the --geo restoration, so merging u4 first and then this branch (or this
   branch alone, which contains u4's tip) both compose - worth deciding which the manager takes.
3. **check_tools requires ninja on every backend,** Metal included, where the setup's own metal path treats
   ninja as optional (it falls back to the default generator).  Deliberate: the old build.sh hard-required both
   tools, the plan asks for a clear stop when they are missing, and the setup's .venv always has both - but a
   Mac building by hand with cmake and no ninja anywhere now stops with the message instead of falling back.
   Say the word and it becomes CUDA/HIP-only.
4. **saguaro.venv_tool is sys.executable-based** (compile_engine's own cmake/ninja picking).  Through the
   wrapper (which prefers .venv/bin/python) and under the setup, that is .venv/bin - consistent with tool()'s
   first stop.  Running `python3 tools/build.py` directly with a system python while <repo>/.venv exists, the
   check and tool() still find the .venv's tools, but compile_engine's own pick could still take a PATH cmake
   (>= 3.24) or stop with its own message.  Rewiring saguaro.py's pickers was out of this plan's scope; noted
   here so the manager can decide whether the setup's pickers should learn the repo's .venv too.
5. **The real fetch is not exercised here** (no network download run - the getter is unit-tested patched, and
   the download itself is the setup's own, already proven by every --setup).  Item 1 above proves it end to end.
6. **QFN_TARGETS / nice -n 5 / the existing-build-dir refusal** - the old script's manners u4 deliberately did
   not carry over (its REPORT step 1, "script manners, not tuning").  Not revisited here; issue #3 did not ask
   for them (the refusal of a reused folder the tester called "good" now lives in build.py's build_dir_of guard
   against the setup's folders, and a dev dir reconfigures by design).