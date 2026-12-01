# Code review (local agent) - CI1 "make tests.yml green" (REVIEW-RESULT.md)

**Verdict: MERGE-WITH-NITS** - every one of the eight commits does what its message and the report say, each fix was
reproduced here independently, and nothing in the diff changes a default code path. The nits are one user-visible
rename with no alias and no release-note line (M1), a gate that can now go green while silently skipping (M2), a
settings-gate weakening that has no live case today but will bite (M3), and coverage/cosmetic items below.
Nothing here blocks the merge; M1-M3 are each a one-line follow-up.

Reviewed: `git diff 81066f3b466f6df85cf237ab7d6c8a9d1904bd62..HEAD` (8 commits, 11 files, +219/-21) against
`PLAN-ci1-tests-green.md` and `REPORT-ci1-tests-green.md`. Box: CPython 3.13.5 at `/opt/llm/saguaro/.venv/bin/python`,
g++ 14.2, **no** `third_party/llama.cpp`, no `gguf`/`torch`/Textual in the venv - i.e. a clean-checkout shape, which
is exactly the shape that was red.

## What the diff is, and whether it holds

| fix | file | holds? |
|---|---|---|
| GLM step gets `-Iinclude` | `.github/workflows/tests.yml:38` | yes - `include/maya/platform/env_switch.hpp` is the header `src/core/glm_memory.hpp:3` reaches and its only include is `<cstdlib>`; the exact workflow line compiles `-Werror` clean and the binary prints "GLM memory policy checks passed (CPU only)". The header was left alone, as the plan required. |
| `test_iq_pack` skips instead of `sys.exit`-ERROR | `tools/test_iq_pack.py:21-45`, `:61` | yes - here (no gguf-py) `Ran 9 tests OK (skipped=9)`, no ERROR; with `SAGUARO_GGUF_PY` pointed at the pinned `3cf03257` checkout the same 9 tests run and pass, so the skip is a skip and not a stub. `_probe_gguf()` is a faithful copy of `tools/test_ds4_ref_gguf.py:33-57` (installed `gguf`, then `GGUF_PY`/`SAGUARO_GGUF_PY`, then `_paths`, catching `SystemExit`), and `import iq_pack` (`:48`) is safe without gguf-py: its `add_gguf_py()` sits inside `bf16_bytes()` (`tools/iq_pack.py:129`) and `gguf_reader` needs nothing. |
| R9700 dict gains `SAGUARO_GLM_ELASTIC: "0"` | `tools/test_maya_hip.py:310` | yes, and the **code** was the right side: `saguaro.py:4186` writes it for every `backend == "hip"` config (62a8b862b), `src/core/glm_model.cu:1838` says the elastic plan is CUDA-only, and `src/core/glm_multi.cu` exists as cited. It is the only whole-`env`-dict assertion on the HIP path (`tools/test_maya_hip.py:307` is the only `assertEqual(...["env"], {...})` there; the other HIP asserts read single keys). `assertEqual` on dicts ignores order, so the plan's "orders keys differently" worry was never live. |
| tree: `STRATA_SM60_PERF` -> `SAGUARO_SM60_PERF` | `engines/qfn/src/core/nv_defaults.cpp:53,95`, `engines/qfn/include/strata/core/nv_defaults.hpp:10`, `engines/qfn/src/core/nv_defaults_test.cpp:38`, `docs/SETTINGS.md:2215` | yes - all four uses renamed, a repo-wide grep finds no other reference to either spelling, and `nv_defaults_test.cpp` + `nv_defaults.cpp` compile clean here and print `nv_defaults_test: OK` ("sm_60 table unchanged" is one of its checks), so the unset-default path is byte-identical. The rename is the tool's own: replaying `renv.plan()`+`renv.apply()` over the four files' `0946b2593^` texts renames exactly `STRATA_SM60_PERF` and reproduces the committed text byte-for-byte in three of the four (see L2). |
| gate: the settings pass honours `EXC_TEXT` | `tools/saguaro/rename_env.py:291-296,308-310,330-332` | yes - with the mask removed (`exc_spans` stubbed to `[]`) `plan()` asks for 2 renames of `STRATA_EXPERIMENTAL_SM60` in `tools/test_setup_qfn.py` (the docstring and the `assertNotIn`, `tools/test_setup_qfn.py:524,649`); with it, 0 renames and the name prints as kept (`rename_env.py` output: `STRATA_EXPERIMENTAL_SM60 [cmake word, exception list, message of a word]`). The names were right, so the allow-list was the side to fix, as the report says. `occ`'s keys are a subset of `files`', so `exc[rel]` can't `KeyError`, and `rename_upstream.py:146` unmasks each file before `:151-152` hands the texts to `plan()`, so no `\x00EXCi\x00` placeholder reaches the settings pass. |
| gate: the internal family stops at qfn's own `include/strata` | `tools/saguaro/rename_rules.py:56-57` | yes - `engines/qfn/include/` holds only `strata` (no `maya` twin), so the pre-fix `R_INC` really did rewrite `serve/test_read_rate_true.py:666`'s docstring to a path that does not exist; the old rule still rewrites that line here, the new one does not. The lookbehinds are fixed-width (legal), and a grep finds that docstring as the only non-skipped mention (`docs/DIVERGENCE.md`, `docs/triage/`, `CHANGELOG.md`, `tools/saguaro/` and `tools/test_rename_upstream.py` are all skipped paths/names). |
| test: M1's bench line pinned to its intake commit | `tools/test_rename_upstream.py:40-45,322-333` | yes - the needle is unique at `b2e85aa52` (1 hit) and the line there is byte-equal to what the rename layer produces from v1.1.78; `27f3266e0` really did turn "All three sit on" into "The first three" and re-wrap it. The renamed part (`./saguaro.sh --bench`) is identical in both texts, so the pin does not hide a rename regression - only prose. |
| the report | `REPORT-ci1-tests-green.md` | accurate on every claim I re-checked (citations `saguaro.py:4186`, `engines/qfn/CMakeLists.txt:86,87,135,912,1845`, `:859`, the four `nv_defaults` places, the 37/64/9 test counts, the three `--check` exits). Two counts don't reproduce on this box - see I2. |

The job 2 read-check also reproduces: `tools/qfn/build_hip.sh:9-21` takes `$1` as the build dir with the refuse-to-reuse
guard at `:14` (a fresh `RUNNER_TEMP` cannot trip it), `ROCM`/`HIP_ARCHS`/`QFN_GGML_DIR` are the real knobs (`:10-11,16`),
its five `-DSAGUARO_*` options exist (`engines/qfn/CMakeLists.txt:86,87,135,912,1845`), `TESTS=1` builds `all` and the
target `strata` carries `OUTPUT_NAME saguaro-qfn` (`engines/qfn/CMakeLists.txt:858-859`), and job 2's llama.cpp checkout
has no `sparse-checkout` (`.github/workflows/tests.yml:80-84`), so the `ggml/CMakeLists.txt` requirement at
`build_hip.sh:12` is met - and nothing in the SAGUARO_* rename left a stale option in that line.

## Findings

### Medium

- **M1 - a live runtime setting was renamed with no alias and no release-note line.**
  `engines/qfn/src/core/nv_defaults.cpp:53` reads the name once through `off()` (`nv_defaults.cpp:12-15`, a bare
  `getenv`), so a user who had `STRATA_SM60_PERF=0` set now silently gets the sm_60 (P100) speed table back - no
  warning anywhere (`serve/server.py:10211`'s "unknown setting" is the sampler's key list, not env). The rename is
  right in kind (`saguaro.py:2393` states the 1.2.5 policy: renamed "with no aliases"), but that sentence is about
  the CMake *options*; the user-visible record is the 1.2.5 draft, whose rename note (`CHANGELOG.md:114`) covers only
  the build options, and `docs/UPSTREAM.md:41` still lists "a compatibility map so a user's MAYA_* setting still
  works" as "optional later". Fix: one draft line naming the switch (or a second `off()` read of the old name), so
  the change is discoverable.
- **M2 - CI can now be green while gguf-py is silently missing.** `tools/test_iq_pack.py:61` turns a missing gguf-py
  into 9 skips, and `.github/workflows/tests.yml:20-25` is the only thing that puts it back; if that checkout step
  ever breaks (bad pin, sparse-checkout syntax, a fork with no network access to `ggml-org/llama.cpp`) the job goes
  green with 9 fewer real tests. The report flags this itself as an open question. One-line guard: assert the tree in
  the step (e.g. `test -f third_party/llama.cpp/gguf-py/gguf/__init__.py`) next to the checkout. Same shape as the
  pre-existing `tools/test_ds4_ref_gguf.py:57` precedent, so this is a policy decision, not a bug.
- **M3 - the settings gate is now blind to any `STRATA_*` name inside an exempt file.** `rename_env.py:310` drops a
  masked occurrence as *proof* and `:330` drops it as renameable, but three of the four settings-name entries in
  `EXC_TEXT` match the whole prefix (`rename_rules.py:235` `saguaro.py`, `:236` `tools/qfn_fit.py`,
  `:237` `tools/test_setup_qfn.py` - `STRATA_[A-Z0-9_]+`), not only the strings those files quote, while the fourth
  shows the narrow form (`:238`: `docs/SETTINGS.md` is limited to `STRATA_MMQ_TAB`). A genuine new
  `getenv("STRATA_SOMETHING")` in `saguaro.py` would therefore print as kept and `--check` would exit 0 instead of
  renaming it. No live hole today - `saguaro.py:2389` is the only `STRATA_*` text there and it is a regex literal -
  so this is a trap being set, not a defect. Narrowing the three entries to the quoted names (as `docs/SETTINGS.md`
  does), or splitting `EXC_TEXT` per family (internal vs settings), keeps the fix and closes it.

### Low

- **L1 - neither gate change has a focused test; each is covered only by the whole-tree `--check`.**
  `tools/test_rename_upstream.py:409-433` (`RealTree`) is what goes red on a revert - I confirmed both reverts by
  simulation (old `R_INC` rewrites `serve/test_read_rate_true.py:666`; `plan()` without the mask wants 2 renames) -
  but nothing pins *why*: no test in `tools/` calls `renv.plan()` at all (`grep` for `renv.plan(`/`kept_words` in
  `tools/test_*.py`: nothing) and `test_the_qfn_tree_itself_stays` (`:357-372`) only covers files *inside* the
  skipped tree, never an ours-tree file that points into it. Two small fixtures (a file whose `EXC_TEXT` span holds a
  quoted name -> no rename, kept as "exception list"; a `src/` string naming `engines/qfn/include/strata/x.hpp` ->
  unchanged) would hold both rules where the intent lives.
- **L2 - `engines/qfn/include/strata/core/nv_defaults.hpp:10` is not what the rename layer produces.** Replaying
  `plan()`+`apply()` on the pre-rename text gives `//   SAGUARO_SM60_PERF=0   turns ...` (three spaces, the tool
  replaces the name only) where the commit has two - a hand-made column fix. Harmless, and the other three files
  reproduce byte-identically, but it is the one line in the tree the tool cannot re-derive, which is the property
  `M1FromV1178` (`tools/test_rename_upstream.py:303-320`) exists to keep.
- **L3 - the probe prefers an installed `gguf` over the pinned checkout.** `tools/test_iq_pack.py:23-27` tries
  `import gguf` first, so a venv with the PyPI package (or a stray `sys.path` entry) tests against an unpinned
  gguf-py instead of the `3cf03257` checkout the workflow and `setup.py` pin, which `tools/_paths.py:15-24` would
  have found. Inherited verbatim from `tools/test_ds4_ref_gguf.py:33-40`, so it is a pattern question, and
  the workflow's pip line (`.github/workflows/tests.yml:33`) keeps `gguf` out of CI's venv today.
- **L4 - four of M1's five needles now compare against `git show HEAD:`** (`tools/test_rename_upstream.py:327-333`),
  where before they read `(ROOT / rel).read_text()`. Deliberate per the commit message and correct for CI (a clean
  checkout), but an uncommitted reword of `docs/SETUP.md` in a working copy no longer trips the check locally; only
  the committed move does.

### Informational

- **I1 - `.github/workflows/tests.yml:66` still filters `^\[maya\]`,** a prefix the server stopped printing
  (`rename_rules.py:193` `LOGTAG_RULES` makes it `[saguaro]`), so the log-noise filter is a no-op and the serve step
  prints the engine chatter. Pre-existing and noise-only; the report noticed the chatter without tracing it to this
  line.
- **I2 - the report's skip counts don't reproduce on this box**, though every total does: serve `Ran 1330 OK
  (skipped=15)` (report: 17), tools `Ran 1520 OK (skipped=77)` (report: 67). The deltas are environment skips here
  (no `third_party/llama.cpp` -> `test_iq_pack`'s 9 + one more gguf-py-dependent module; no Textual -> the
  `test_setup_dash`/`test_setup_tui` screens), and both runs exit 0. Reading the job's health off the skip number, as
  the report's own open question suggests, will need a per-branch baseline for the same reason.
- **I3 - `docs/DIVERGENCE.md:661` still cites `.github/workflows/tests.yml:53`** for the `qfn-hip-compile` job, which
  is at `:73`; this diff added no lines, so the drift is pre-existing and the report already logged it.
- **I4 - nothing in the repo asserts a workflow compile line,** so the `-Iinclude` fix is verified only by Actions
  running it (plus my local compile). I compiled the other four CPU lines as written (`tests.yml:44,46,50,54`) and
  they pass with no `-I` added, so the fix is complete and no other step is quietly missing an include path.
- **I5 - the two collisions the gate prints and does not fail on** are unchanged and still un-triaged:
  `MAYA_LINK_PICK` (`src/mm3/mm3_link.cuh:248`, `docs/SETTINGS.md`) and `STRATA_LOGPOS` (`tools/qfn/kl.py`). `--check`
  exits 0 with them listed, as designed - nobody has decided their side yet.
- **I6 - job 2 has still never run.** The read-check above is as far as it can go without a ROCm image; `build_hip.sh`
  also needs `nice` (line 20, coreutils) and a `.git` for its `rev-parse` (line 22, present via `actions/checkout`),
  both fine in `rocm/dev-ubuntu-24.04:7.1-complete`, and `if: github.event_name == 'workflow_dispatch'`
  (`tests.yml:74`) means a normal push still proves nothing about the HIP compile.

## The brief's checklist

- **Correctness bugs:** none found in the 219 added lines. The two subtle ones were checked directly: `plan()`'s new
  `exc[rel]` lookups cannot `KeyError` (`occ` is built from the same `files`), and `rename_upstream.py:146` unmasks
  each file before the settings pass (`:151-152`), so the internal family's masking never feeds the settings
  family `\x00EXCi\x00` placeholders or double-masks them. `committed()` mirrors `upstream()` (both `git show`, both
  `text=True`), so the M1 comparison stays apples-to-apples.
- **Feature OFF / byte-identical:** no feature flag in this diff. The only shipped-code change is the env-name
  rename, whose default path (`SAGUARO_SM60_PERF` unset) is unchanged - `nv_defaults_test` asserts "sm_60 table
  unchanged" and passes here - and whose off path behaves the same for the new name. The setup writes neither
  spelling (`grep SM60_PERF saguaro.py tools/*.py configs/`: nothing), so no shipped config changes. Everything else
  is CI, tooling and tests. See M1 for the one old-name case.
- **Locks / threads / stdout interleaving:** nothing in the diff takes a lock, starts a thread or prints on a shared
  stream; the interleaving surface is the serve suite, which is green as one process (`Ran 1330, OK`, exit 0), and
  the tools suite likewise (`Ran 1520, OK`).
- **Generated file:** `serve/qfn_engine.py` is not in the diff and is still exactly what its source plus generator
  produce - re-extracting `engines/qfn/serve/server.py` through `tools/saguaro/extract_qfn_engine.py` into
  `scratch/` gives a byte-identical file (153 definitions, `in sync`), so the C++-only change inside `engines/qfn`
  needed no re-extract and no hand edit happened.
- **Tests that really exercise the change:** yes for the workflow line, both failing tests and the tree rename
  (reproduced red->green here: 9 skipped without gguf-py and 9 run with it; `tools/test_maya_hip` 64 OK;
  `nv_defaults_test` compiles and passes; the three `--check` gates exit 0 where two of them were red on the named
  files). Weakest link is the pair of gate changes (`EXC_TEXT` in the settings pass, the `engines/qfn/include`
  lookbehinds - see L1): real
  coverage, but only via the whole-tree gates, so a future refactor of the rules can re-break them with a confusing
  failure far from the rule.
- **Paths outside the repo / secrets:** none added - the new code uses `git show`, `tempfile.TemporaryDirectory` and
  `Path` relative to `ROOT`; the report's `/opt/rocm` mentions are prose about the container image. (Pre-existing and
  untouched by this diff: `tools/qfn/kl.py:144` reads logs from an absolute `/data/llm/logs/strata/` path, and
  `tests/ling_unit_test.cpp` uses `/tmp` by design.)
- **Per-fix commits / hygiene:** the eight commits are one-fault-each with only the touched files staged
  (`git show --stat` per commit: 1-4 files, no scratch, no `opencode.json`); `REVIEW-RESULT.md` and `REPORT-*.md` are
  in the common repo's `info/exclude`, hence the force-add. No `Co-Authored-By`, `Claude-Session` or `Assisted-by`
  trailer in any of the eight messages.

## Runs here (this worktree, one module/step at a time)

| step | result |
|---|---|
| the fixed line `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude tests/glm_memory_test.cpp` + run (`-o scratch/...` in place of `$RUNNER_TEMP`) | "GLM memory policy checks passed (CPU only)", rc 0 |
| the other four CPU steps as written (`tests.yml:44,46,50,54`) + run | ds4 rows OK, ds4 stub OK, `ALL ling_unit_test PASSED`, `hy4_tp_summer_test: PASS` |
| `tools/check_hip_compat.py` | "every CUDA name ... no void* arithmetic", rc 0 (its own eval's SyntaxWarning is pre-existing) |
| `unittest discover -s serve -p "test_*.py" -t .` | `Ran 1330 ... OK (skipped=15)`, rc 0 |
| `unittest discover -s tools -p "test_*.py"` | `Ran 1520 ... OK (skipped=77)`, rc 0 (no ERROR, no failure) |
| `discover -s tools -p test_iq_pack.py` | `Ran 9 ... OK (skipped=9)`; with `SAGUARO_GGUF_PY=scratch/ci/third_party/llama.cpp/gguf-py` (that checkout is at the pin `3cf03257f`): `Ran 9 ... OK`, no skips |
| `discover -s tools -p test_maya_hip.py` / `-p test_rename_upstream.py` | `Ran 64 ... OK` / `Ran 37 ... OK` |
| `rename_upstream.py --check` / `rename_env.py --check` / `rename_internal_maya.py --check` | rc 0 / 0 / 0 |
| `nv_defaults.cpp` + `nv_defaults_test.cpp` with g++ 14.2 `-Wall -Wextra -Iengines/qfn/include` | `nv_defaults_test: OK` |
| re-extract `serve/qfn_engine.py` into `scratch/` and compare | in sync |

Scratch (throwaway): `scratch/{d1,d2}.txt` (the diff), `scratch/gate_*.txt`,
`scratch/{serve,tools}_discovery.txt`, `scratch/tools_verbose.txt`, `scratch/hpp_pre.txt`,
`scratch/check_gates.py` (the two revert simulations), `scratch/check_qfn_sync.py`, built binaries.
`git status --porcelain` is empty apart from this file; no tracked file was edited during the review.
