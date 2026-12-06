# REPORT - gate-macos-build (catch Mac/Metal build breaks before they reach the Mac)

Plan: ./PLAN-gate-macos-build.md. Base: saguaro/dev (0c4602e87). Branch: saguaro/q1-gate-macos-build.
Commits: 999154688 (step 2), 0c43a813e (step 3). Step 1 needed no change (verified, below), so it has no commit.
No GPU was used: everything here is source compiles and symbol reads on the CPU.

## Step 1 - .github/workflows/macos.yml: verified, no change needed (no commit)

- Triggers: `on: push:` with no branch filter (plus `pull_request:` and `workflow_dispatch:`) - a push to
  saguaro/dev runs it, not only main/tags. The file on this worktree is byte-identical to saguaro/dev's
  (`git diff saguaro/dev HEAD -- .github/workflows/macos.yml` empty), so pushes to saguaro/dev use it.
- It builds the Metal saguaro-qfn: the `qfn-metal` job configures engines/qfn/metal with the real Mac build's
  inputs (metal-cpp_26 by the pinned SHA-256, llama.cpp at setup.py's pinned commit, the CMake options of the
  Mac install's build) and `cmake --build build-qfn-metal` builds every target - the strata engine, whose output
  name is saguaro-qfn - plus the tests CMake glob-builds.
- It runs CPU tests: `./build-qfn-metal/saguaro-qfn --help` (exits in the argument parser, before any device
  init) and `./build-qfn-metal/arena_budget_test` (the engine's no-GPU unit test, exit code is the result). No
  Metal kernel runs in that job. The `metal` job (maya-metal) runs its CPU tests too and its GPU tests only when
  the runner has a usable Apple7 Metal device.
- Conclusion: the workflow already does what the plan asks; the 12-05 numa_bind break (fixed by cc9e5e42b on the
  Mac) would be caught by this job on the push that introduced it. Nothing fixed, nothing committed.

## Step 2 - tools/check_non_linux.py (commit 999154688)

The cheap local check for the 12-05 class of break, usable on mangonel before a merge.

What it does:
- The source set is the Mac build's own: the `${S}/platform/` and `${S}/core/` entries of
  `SAGUARO_METAL_HOST_SOURCES` in engines/qfn/metal/CMakeLists.txt, parsed at run time (comments stripped first -
  the set's own comments carry parentheses), so a source added to the Metal build is checked without touching the
  script. 31 sources on this tree.
- Each is compiled twice with the Metal build's host flags - the metal_compat stub headers first on the include
  path (copied under scratch/check-non-linux/stubs so the check writes nothing into the tree; on x86 the two
  intrinsics stubs are left out of the copy, their arm64 asm does not assemble here and the compiler's real x86
  headers exist), `SAGUARO_NATIVE_EXPERTS=1`, `SAGUARO_GPU_METAL=1` (the Metal build's PUBLIC define - the
  sources branch on it to skip the CUDA-only code the Mac never compiles), the same `STRATA_VERSION` define -
  once as it lands (the Linux world) and once with `-U__linux__` (the non-Linux world a Mac compiles).
- The STRONG external symbols (nm T/D/B/R) of the two objects are compared, filtered to the strata:: namespaces
  (mangled-name prefix `^_Z[A-Za-z]*6strata`, so std's weak template instantiations that mention a strata type as
  a template argument never enter). A signature that differs between the worlds - a Linux definition whose
  non-Linux stub drifted, a stub with no Linux counterpart - is the 12-05 break and a FAIL. Weak symbols are not
  compared on purpose: a header-only function that exists in one world and not the other is a `#if
  defined(__linux__)` inside a header (aux_cpus' detail namespace, the inline `linux_file_defaults` override) -
  legitimate, and the Mac never calls it; the 12-05 break was a strong definition in a .cpp.
- A source that no longer compiles in the non-Linux world is a FAIL (the Mac build breaks at the compile instead
  of the link). One that fails only in the Linux world is named SKIP (the real Linux build takes the real CUDA
  headers, this one the stubs - that world is the control, not the verdict).
- `core/mtp.cpp` includes `ggml.h` and needs a llama.cpp checkout: `--ggml-dir`, `$SAGUARO_GGML_DIR` or
  `third_party/llama.cpp` (where the CI workflows check it out). Without one it is named SKIP, not hidden - the
  qfn-metal CI job compiles it with the real ggml.
- No compiler on the box: SKIP and exit 0 (the gate's pre-check must not refuse a host over a missing
  toolchain). Exit 0 clean, 1 a mismatch or a broken stub. ~1 min on 8 cores, `-O0`, parallel.

## Step 3 - the gate's pre-check and the docs (commit 0c43a813e)

- tools/release_gate.py: on the real-run path only (after the `--dry-run` return, before `run_host`), the gate
  runs `tools/check_non_linux.py` on the checkout it is run from and refuses the deployment (exit 2, nothing ran)
  when it fails - a tree whose non-Linux stubs drifted from its Linux definitions is not deployed to find that
  out on the Mac. `--dry-run` still prints and runs nothing; `--table` / `--release` / `--away` untouched;
  `steps_for` untouched, so the step list the tests pin is unchanged. Module docstring: the pre-check paragraph
  and the exit-code line.
- docs/RELEASE-CHECKS.md: the tool's row in the opening table (next to check_pre75.py's), the pre-check paragraph
  in the deployment-gate section (before "Each host, in order"), and 12-05's numa_bind added to "Which incidents
  it would have caught".

## Tests run and results (all CPU-only; no GPU touched)

1. `tools/check_non_linux.py` on the tree (three runs: after each fix iteration, and once more after restoring
   numa.cpp): `30 of 31 source(s) checked ..., 1 skipped` (mtp.cpp, no llama.cpp checkout), exit 0 - clean.
2. Negative test, end to end: numa.cpp's `#else` stub temporarily reverted to the pre-fix 5-parameter form (the
   exact 12-05 break), check run -> `FAIL engines/qfn/src/platform/numa.cpp` naming both numa_bind signatures
   (the 6-parameter Linux definition the non-Linux world does not define, and the 5-parameter stub the Linux world
   does not define), exit 1. `git checkout` restored the file; re-run -> exit 0.
3. Mechanism check on the same broken file outside the tree (scratch/numa_broken.cpp through the script's own
   `defined_strata_symbols`): mismatch detected. (Superseded by 2, kept as evidence the filter catches it.)
4. `python -m py_compile tools/release_gate.py`: OK. `tools/release_gate.py mangonel v1.3.0-rc8 --dry-run`:
   the steps print exactly as before the change. `tools/release_gate.py --table`: "no gate runs recorded yet".
5. NOT run: `tools/test_release_gate.py` - the plan names no test module and the run instructions allow only
   test modules the plan names. The change does not touch `steps_for` or anything the suite's `run_main` calls
   reach (every one of them uses `--dry-run`, `--away`, `--table`, `--release` or an error path; the pre-check
   sits after the `--dry-run` return, before `run_host`). The gate's real-run path was not exercised end to end
   (it would ssh to the hosts and touch /opt/llm/saguaro-beta, outside this worktree); the pre-check block is
   eight lines delegating to the check verified in 1-2.

## GPU tests left to the manager (none run here)

- The Metal GPU gates, which only a real Mac or GitHub's macOS runner can run: the macos.yml `metal` job's GPU
  tests (`metal_model_test`, `metal_model_test_evict`, `metal_model_window`, `metal_model_big_slice`,
  `metal_serve_test` via ctest) and its virtual-GPU refusal check; the `qfn-metal` job's `runtime_hello` (ctest's
  only entry there - the job itself builds, links and runs arena_budget_test only). This change touches no
  kernel and no engine binary, so none of these are expected to move.
- The CUDA/HIP engine test suites: untouched by this change (no engine source modified; the only tree changes
  are the new tool, the gate's pre-check and two docs).

## Open questions

1. mtp.cpp is skipped locally for want of a llama.cpp checkout (the tree has none; CI checks one out for its
   jobs). If local coverage of it is wanted: a checkout at third_party/llama.cpp, or `--ggml-dir` /
   `SAGUARO_GGML_DIR`. The qfn-metal CI job compiles it on every push meanwhile.
2. The pre-check runs on every real gate host-run (~1 min each). If that becomes annoying on a slow box, a
   `--no-stubs-check` escape could be added; left out until it is wanted (the check is the point of the gate's
   first minute).
3. The check is not in CI's tests.yml - the plan did not ask for it, and macos.yml's qfn-metal job already
   compiles the whole engine (superset of the check's set) on every push. The local check is for mangonel /
   pre-merge use, as the plan words it. CONTRIBUTING.md's pre-merge list was left alone for the same reason.
4. tools/test_release_gate.py should be run by whoever can (it pins the step list this change deliberately did
   not touch); see Tests 4-5 above for what was verified instead.
5. Step 1 produced no commit because the workflow already satisfies the plan (triggers, Metal build, CPU tests).
   If the manager expected a change there (e.g. a branch filter the plan misremembered), this report is the
   evidence it was checked, not skipped.