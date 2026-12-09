# REVIEW-RESULT - win-check-llvm (START-SAGUARO.bat --check vs LLVM / clang-cl)

**Verdict: MERGE-WITH-NITS**

The change is correct, minimal and does what the plan asks: `--check --model Qwen4` now resolves to the
`qwen4` family and `check_pc`'s Windows clang-cl block fires, listing LLVM/clang-cl (missing -> the `winget`
hint, or the `ok` line when present) the same way it lists CUDA and Build Tools. No correctness bug found.
Two nits, both disclosed in the report: the new tests assert on source text rather than behaviour, and the
LING / MM3 additions reach past the plan's Qwen4 focus (they are defensible and an accuracy improvement).

## Scope of what was reviewed

The brief's range `ec20e9978..HEAD` carries 361 commits of already-merged history from other branches
(the 1.3.4 -> 1.3.5-rc5 development line: bl37b, kv-elastic-vram, win2-tools, win2-update, q5_0-offset,
qfn-prompt-reserve, ... - other authors), 139 files in `git diff --stat`. The work under review is the two
commits on `saguaro/q1-win-check-llvm` above the plan's stated base `d4762a34c` (Saguaro 1.3.5-rc5):

- `93720cef6` the fix - `CHANGELOG.md` (+1), `saguaro.py` (+3/-1), `tools/test_setup_clangcl.py` (+28)
- `6dc6704a2` the report - `REPORT-win-check-llvm.md` (+51)

`git diff d4762a34c..HEAD --stat` is exactly those four files. Reviewed line by line.

## The change, verified

`saguaro.py:14728-14729` - the `--check` flow's family dict gains `QWEN4: "qwen4"`, `LING: "ling"`,
`MM3: "minimax"`. The resolution path is sound end to end:

- `model_option` (saguaro.py:14583, called right after `parse_args`) normalises `a.model` to the canonical
  constants before the `--check` flow reads it: a Qwen4 model sets `a.model = QWEN4` (saguaro.py:14084), Ling
  `a.model = LING` (:14117), MiniMax `a.model = MM3` (:14121). So the dict lookups hit.
- `QWEN4 = "Qwen4"` (tools/maya_quants.py:250, re-exported at saguaro.py:865); `LING` / `MM3` likewise
  (saguaro.py:851, :701). All three constants exist.
- `check_pc`'s clang-cl block (saguaro.py:2518-2527) is gated on `family in ("qfn", "qwen4")` under `WIN`:
  missing clang-cl appends `(…, LLVM_GET)` to `problems`, present calls `ok(…)`. `LLVM_GET` is the `winget
  install -e --id LLVM.LLVM …` hint (saguaro.py:3134-3135) - the same hint the setup prints.
- `problems` is printed at saguaro.py:2590-2596 (`  [X]  <what>` / `<how>`, then `fail(…)`), exactly the
  path CUDA and Build Tools take - so the clang-cl line reaches the user the same way. The fix works.
- The clang-cl block itself is pre-existing (commit `755456021`, win-setup-clangcl step 1 - verified); this
  change only wires Qwen4 into it. `QFN -> "qfn"` already worked, so both engines that need clang-cl now fire.

The plan's ask - "make --check list LLVM/clang-cl (found / missing + the install hint) for any engine that
needs it, the same way it lists the others" - is met for the two engines that need it (`qfn`, `qwen4`).

## Findings by severity

### No correctness bug

None found. The dict expression is a pure lookup; the DS4/ERNIE precedence (`"ernie" if ernie else "deepseek"
if ds4 else …`) is untouched and still short-circuits before the dict; unknown models still fall through to
the `"glm"` default. `saguaro.py` imports and compiles (the test module imports it).

### NIT 1 (low) - the new tests assert on source text, not behaviour

`tools/test_setup_clangcl.py:432-457` (`CheckFlowFamilyResolution`): both tests do `inspect.getsource(maya)`,
`source.index("if a.check:")`, take the next 2000 characters, and assert the substrings `QWEN4: "qwen4"` /
`LING: "ling"` / `MM3: "minimax"` are present. They never run the `--check` flow, never call `check_pc`, and
never assert that the clang-cl line is actually printed for Qwen4. They would still pass if the dict entry
were dead code or if `check_pc`'s gate changed, and they are fragile to reformatting (the exact `QWEN4:
"qwen4"` with a space, and the 2000-char window - the dict does sit ~4 lines after `if a.check:`, and there
is exactly one `if a.check:` in the file at saguaro.py:14724, so the window is correct today). The brief's
"tests that really exercise the change" item is only weakly met. The report discloses this (REPORT line 51:
"verifies the fix by checking the source code"). Not a blocker - the shipped code is independently correct
(verified by reading the resolution and `check_pc` path above) - but a behavioural test would be stronger:
mock `WIN=True` + `find_clang_cl=None` and call `check_pc(family="qwen4")` (or drive the resolution) and
assert the `winget` hint is printed. Note also that no existing test covers `check_pc`'s clang-cl *problem*
block itself (saguaro.py:2518-2527): the module's other classes cover `find_clang_cl`, `compile_engine`'s
configure line and `build.py`'s `check_tools`, but not the `--check` output block this fix relies on.

### NIT 2 (low, observation) - LING / MM3 reach past the plan's scope and change --check for those two models

The plan asks only for the Qwen4 / clang-cl case. `LING` and `MM3` were added "for completeness" (report
line 25) so the dict matches `choose_family`'s (saguaro.py:2907-2908) - a reasonable consistency goal - but
they change `--check` behaviour for those two models, which previously resolved to `"glm"`:

- the GLM fit line (`if fam == "glm"`, saguaro.py:14773-14775) is no longer printed for Ling / MiniMax.
  Printing GLM-5.3-Flash's fit for a Ling/MiniMax check was wrong, so this is an accuracy improvement, but it
  leaves those two models with no model-specific fit line in `--check` (a pre-existing gap - no
  `ling_fit_lines` / `mm3_fit_lines` exist - not introduced here).
- MiniMax on Windows now fails early at saguaro.py:2332-2334 ("maya-mm3 runs on Linux only for now") instead
  of silently checking GLM - correct, and matches what the setup would say.
- MiniMax's no-AVX2 line now uses the `minimax` lane (`cpu_avx1_rows`, saguaro.py:1719: EXL3 has no AVX1 rows)
  rather than GLM's - again more accurate.

All three are improvements and are disclosed; noted so the manager knows the change is not strictly limited
to the plan's Qwen4 ask. `family_unavailable` (saguaro.py:12364) only has a `"metal"` key, so on CUDA/HIP the
new `ling` / `minimax` resolutions behave as before apart from the above; on Metal they now fail correctly
(no Metal engine for Ling / MiniMax, saguaro.py:2353-2359, :2376-2379). No crash path: `check_pc` and
`cpu_avx1_rows` handle every family in `FAMILIES` (saguaro.py:869).

## Checklist

- **Correctness bugs** - none (see above).
- **Behaviour with the feature OFF / byte-identical paths** - there is no feature flag; the change is an
  unconditional dict extension. Models not in the added set (GLM, DS4, ERNIE, HY4, IK2, QFN) resolve exactly
  as before (the `.get(a.model, "glm")` default is unchanged; DS4/ERNIE are still caught by the `ds4` /
  `ernie` flags before the dict). The QWEN4 change is the intended fix; LING/MM3 are the disclosed side
  effect (NIT 2). No unrelated code path is touched.
- **Locks / threads / stdout interleaving** - N/A. A single-line dict expression in `main()`, single-threaded,
  no new lock, no thread, no new stdout; `check_pc`'s printing is sequential.
- **Generated file (serve/qfn_engine.py) via source + generator only** - not engaged. `git diff
  d4762a34c..HEAD -- serve/ engines/` is empty; the fix touches only `saguaro.py`, the test module and the
  CHANGELOG. Nothing owed to `tools/saguaro/extract_qfn_engine.py`.
- **Tests that really exercise the change** - ran `tools.test_setup_clangcl` (the module the report names;
  CPU-only, WIN and all GPU probes mocked, `TMPDIR` redirected into `scratch/win-check-llvm-tmp` so its
  tempfiles stay in the worktree): **29 tests, all OK (0.255s)**, including the two new
  `CheckFlowFamilyResolution` tests - matching the report's "29 tests, all passed". But see NIT 1: they are
  source-text assertions, not a behavioural exercise of `--check` / `check_pc`.
- **No paths outside the repo, no secrets** - clean. No absolute path or secret in the diff. The test module
  uses `tempfile.TemporaryDirectory` (existing house style in this file); I pointed `TMPDIR` at `scratch/`
  when running it so nothing landed in `/tmp`.
- **CHANGELOG one line** - met. `CHANGELOG.md:30`, one line, under the "Saguaro 1.3.5 (rc5)" section among
  the other `Fixed:` entries, and accurate.
- **Commits** - two (`93720cef6` the fix, `6dc6704a2` the report), named paths only, no `Co-Authored-By` /
  `Claude` / `Assisted-by` / session lines (grepped). The fix commit stages exactly `CHANGELOG.md`,
  `saguaro.py`, `tools/test_setup_clangcl.py`; the report is a separate commit.

## GPU / platform tests left to the manager

- **No GPU tests are needed** - the fix is CPU-only (family resolution + `check_pc` output). I ran no GPU
  code, no engine, no `nvidia-smi`, no CUDA/HIP binary. The report's "GPU Tests: None" is correct.
- **Platform note (not a GPU test):** the clang-cl line is `WIN`-gated (saguaro.py:2508, :2518) and this
  review ran on Linux, so the real `--check --model Qwen4` output cannot be observed here. On a Windows PC
  worth confirming: with LLVM absent, `--check --model Qwen4` prints the `[X] … clang-cl … LLVM_GET` line and
  fails; with LLVM present it prints the `ok` clang-cl line and continues; and `--check --model
  Qwen3.8-Flash-Next` (qfn) still prints it (the pre-existing arm). This is the first real evidence the fix
  fires on the platform it targets.

## Bottom line

MERGE-WITH-NITS. The fix is correct and meets the plan; the two nits (source-text tests, and the disclosed
LING/MM3 scope beyond Qwen4) are worth recording but do not block the merge. Nothing edited but this file.