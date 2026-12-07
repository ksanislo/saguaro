# FIX-REPORT.md - qfn-windows-nits: the REVIEW-RESULT.md findings' fixes

The review (REVIEW-RESULT.md, against PLAN-qfn-windows-nits.md and this branch's REPORT-qfn-windows-nits.md)
returned FIX-FIRST: one HIGH (H1) and four nits (N1-N4). H1 and the cheap nits N1, N2 are fixed, one named-path
commit each; N3 and N4 are deferred with the reasons below. Nothing here ran a GPU, the engine or `nvidia-smi` -
the cards serve other work; the GPU / Windows tests are listed for the manager at the end. All work stayed inside
this worktree; the verification artifacts are under `scratch/` (git-ignored) and are left for reference.

## H1 (FIX-FIRST, HIGH) - FIXED: the prefix sites' give-back no longer decommits the conversation's live K/V

**The finding**: step 1's `discard_range(at, bytes)` at the two prefix sites of `host_prefix_reregister_locked`
covered the whole range, but when `p.backed > 0` the head of that range was committed before the call and holds
the conversation's live K/V. A refused registration's discard decommits head and tail alike, so the walk-down
rollback re-registered the old prefix - now zeros - destroying exactly what the rollback exists to preserve, and
the caller's relief retry makes a successful second grow onto zeroed K/V cells likely (silent corruption). A trim's
site-1 range is a subset of the committed head (its discard could only destroy), and site 2 never commits new
charge at all (`pg` is always at or below the call's start size). The pieces site is correct as written.

**What changed** (`engines/qfn/src/core/layer.cpp`, commit `e7a2fb4ff`), following the review's fix direction:

- **Site 1, the prefix grow loop** (layer.cpp:983-994): on a refused registration the discard now covers only the
  attempt's own new tail - `head = kv_host_prefix_bytes(old_backed, p.per[i], 4096)`, then
  `discard_range(at + head, bytes - head)` when `bytes > head`. The head `[at, at + head)` - committed before this
  call, holding the live K/V - is never decommitted, so the walk-down restores the prior state with its data.
  The edges degenerate as the review's policy says: a trim (`pages <= old_backed`, so `bytes <= head`) discards
  nothing - its own give-back beyond the new prefix already happened at layer.cpp:958-960 before the loop - and
  the first pin (`old_backed == 0`, `head == 0`) gives back the whole fresh range. The rounding edge
  (`pages > old_backed` but `bytes == head`: the commit added nothing) also discards nothing.
- **Site 2, the walk-down retry** (layer.cpp:1055-1062): the discard is dropped. `pg` steps down from the call's
  start size, so its `commit_range` adds no new charge - the range is the old prefix's, already committed and
  holding live data; a discard there could only decommit pre-existing charge. A comment records why there is no
  give-back here, so the asymmetry with site 1 does not read as an oversight.
- **The pieces site** (layer.cpp:1252-1254) is unchanged - the review verified it correct: a refused piece was
  never pinned and holds no data, and without its discard the charge would leak forever (the give-back loop at
  layer.cpp:1300-1307 walks `pinned[j] > had[j]` only).
- **Not claimed fixed** (per the review's note for the fixer): the `!whole` rollback (layer.cpp:1023-1028) still
  unregisters arrays whose new tail then stays committed - the pre-existing leak this fix does not solve.
- **Linux identical**: the changed engine lines sit inside `#if defined(_WIN32)` (site 1) or are comments
  (site 2); on Linux `commit_range` is a no-op and the compiled paths are byte-identical to before.

**Verification** (CPU-only, no GPU):

- `layer.cpp.o` recompiled through the qfn build (`nice -n 19 ninja -C scratch/build-qfn-windows-nits/qfn
  CMakeFiles/strata_engine.dir/src/core/layer.cpp.o`): exit 0; the five warnings are the pre-existing set
  (609 / 3255 / 3326 / 3618 / 3768 - the review's 609 / 3248 / 3319 / 3611 / 3761 shifted by the added lines),
  none in the edited ranges.
- Both `#if _WIN32` blocks (site 1's new tail-only discard and step 1's pieces discard) syntax-checked against
  the real headers with the build's own flags, from a scratch copy with those two guards flipped to `#if 1`
  (`scratch/layer_winflip.cpp`, log `scratch/flip-syntax.log`): exit 0, the same five pre-existing warnings,
  none in the blocks. This is a Linux-target syntax check - it catches typos and type errors, but the first
  MSVC-target compile of the Windows code is still the manager's (N3 below).
- The discard-range arithmetic swept through the real `kv_host_prefix_bytes` (`scratch/kv_discard_range_test.cpp`,
  9 `old_backed` x 14 `pages` x 9 `bytes_per_page` = 1134 combinations, 5 properties each): the discarded range
  never touches the live head `[0, head)`; it is exactly the attempt's own new charge `[head, bytes)`; a grow
  that committed new charge gives it all back; a trim or no-growth gives nothing back; the first pin gives the
  whole fresh range; prefix bytes are monotone in pages. All pass.
- The four plan-named modules re-run at the fixed HEAD (Checks below): all match the review's results.

## N1 - FIXED: the stale "being tested" comment (`tools/test_setup_amd.py:122-123`, commit `a175f42f7`)

The two-line comment over the Windows test now reads "(1.3.5: saguaro-hy4 is written for Windows - offered, not
yet built or run on a Windows PC; saguaro-ik2 does not build there yet)" - step 2's wording, with the ik2 half
kept (still true: ik2 does not build on Windows). Comment-only: no assertion or code touched. `py_compile` clean;
the lines run 124 / 136 columns, inside the file's existing 139-column maximum. The module is not plan-named, so
it was not run here (listed for the manager below).

## N2 - FIXED: MODELS.md's stale Qwen3.8-Flash-Next Windows wording (`docs/MODELS.md`, commit `ab887cee3`)

This answers the report's open question 1. Three replacements, all carrying step 2's canonical phrase ("written
for Windows, not yet built or run on a Windows PC"):

- the glance row's Needs cell: "Linux (not Windows)" -> "Linux; Windows since 1.3.5 - written for Windows, not
  yet built or run on a Windows PC";
- the same row's AMD cell: "not built for Windows" -> "written for Windows, not yet built or run on a Windows PC";
- the section's "What it needs" bullet: "Windows is refused: `saguaro-qfn` is not built there yet." -> "Windows:
  offered since 1.3.5 - `saguaro-qfn` is written for Windows, not yet built or run on a Windows PC
  ([WINDOWS.md](WINDOWS.md))." - mirroring HY4-FLASH.md's "offered since 1.3.5" phrasing and linking the
  canonical page.

Scope note: the Qwen4 and Hy4-Flash rows' plain "Linux" mentions were left - the review scoped N2 to the false
Qwen3.8-Flash-Next claims ("Linux (not Windows)", "not built for Windows", "Windows is refused"), and an
omission is not the false statement its neighbours carried.

Checked against the two doc pins that read MODELS.md - `tools/test_models_doc.py` and
`tools/test_docs_new_engines.py`. Neither is plan-named, so neither was run; by inspection: the qfn section still
states its context menu exactly once ("32768 to 1048576" - the pin counts `its context menu: N to M tokens`),
every quant name, setup id and the METAL.md reference the pins assert are untouched, the glance row keeps its 10
table cells, and the new WINDOWS.md link resolves.

## N3 - DEFERRED (why not): no test pin for step 5's cleanup, and no check here compiles the Windows code

- The review itself resolved both halves on inspection ("The code is correct on inspection") and left the compile
  gap to the manager's environment: the live check skips without `SAGUARO_WIN_SYNTAX` (xwin + clang 18+, neither
  present here), and the new `#if _WIN32` code's first real compile is the manager's Windows CI / MSVC build
  (REVIEW-RESULT's manager item 3).
- A permanent test pin for the winsyn cleanup would be new test scaffolding - a fake-clang harness driving
  `W.main` with `--cuda` - beyond the nit's scope. The report's existing smoke check (the stub dir created,
  passed to clang, then removed) already covers the behaviour, and `tools/win_syntax_check.py` is untouched by
  this session's fixes.
- Partial verification done here toward the compile half: the flipped-guard syntax check (under H1 above)
  compiles both `#if _WIN32` blocks - step 1's pieces discard and H1's tail-only site-1 discard - against the
  real headers with the build's own flags. It is not an MSVC-target check; the live `win_syntax_check` run stays
  with the manager (listed below).

## N4 - DEFERRED (why not): the `windows_being_tested` name is kept

Both the report (open question 2: "a rename is cosmetic and would ripple through callers. Left as-is.") and the
review ("The plan asked for the wording and the pins, not a rename. Fine as a follow-up.") positioned the rename
as a deliberate follow-up. Plan step 2 asked for the wording and its test pins - done in `40f98b721` - not a
rename of the function, its three call sites in `saguaro.py`, and the two test modules' references. Renaming a
quasi-public symbol in the main module for zero behaviour change, unattended, is churn with ripple risk beyond
this branch's scope. Left to whoever picks the follow-up up.

## Checks run (all CPU-only; no GPU, no engine, no nvidia-smi)

Repo root, `/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=`, one module at a time - the plan's four
named checks, re-run at the fixed HEAD (the three fix commits on top of `35d475ca4`):

| module | result here | the review's result at 35d475ca4 |
| --- | --- | --- |
| `tools.test_setup_mm3` | **37 OK** | 37 OK |
| `tools.test_win_syntax_check` | **9 OK**, 1 skipped | 9 OK, 1 skipped |
| `tools.test_setup_qfn` | **217 OK**, 1 skipped | 217 OK, 1 skipped |
| `tools.test_setup_qwen4` | **106 OK** | 106 OK |

(`test_setup_qfn`'s printed ResourceWarning is the pre-existing one the review traced to the unclosed
`/proc/cpuinfo` at setup.py:433/470 - untouched here.) Plus, under H1: the `layer.cpp.o` recompile, the
flipped-guard syntax check and the arithmetic sweep; under N1: `py_compile`; under N2: the doc-pin inspection.
Not run: `tools.test_setup_hy4` (step 2 disclosed it unrun), `tools.test_setup_amd`, `tools.test_models_doc`,
`tools.test_docs_new_engines` - none is plan-named; all four are listed for the manager below.

## Commits (named paths, one per fix, no attribution lines)

- `e7a2fb4ff` - H1: layer.cpp's prefix sites give back only the attempt's own new charge (site 1 tail-only
  discard; site 2's discard dropped; the pieces site unchanged)
- `a175f42f7` - N1: test_setup_amd's stale "being tested" comment
- `ab887cee3` - N2: MODELS.md's Qwen3.8-Flash-Next Windows wording
- the commit carrying this report (force-added past the shared info/exclude that names FIX-REPORT.md - the
  house way, as the branch report was)

## GPU / Windows tests left for the manager

Nothing here ran a GPU, the engine or `nvidia-smi` (the layer.cpp recompile is compile-only). For the manager,
building on REPORT-qfn-windows-nits.md's list and REVIEW-RESULT.md's:

1. **The real-hardware build+run the reworded note defers**: MSVC build and Windows GPU run of `saguaro-qfn` /
   `saguaro-hy4` (NVIDIA CUDA sm_75+, and/or the AMD HIP SDK) - they are "written for Windows, not yet built or
   run on a Windows PC". `.github/workflows/windows.yml` is compile-only CI and has never gated a run.
2. **Step 1's Windows give-back under a refused registration - re-run it now that H1 is fixed** (report item 2,
   REVIEW-RESULT item 2): on a Windows PC, run `saguaro-qfn` with the elastic K/V host copy under pressure that
   makes `cudaHostRegister` (or `hipHostRegister` through the shim) fail after a successful commit, and confirm
   BOTH that (a) the refused grow's own commit charge comes back (`VirtualFree MEM_DECOMMIT` of the new tail; the
   pressure reading tracks true use, no leak across repeated refusals) AND (b) the old prefix's data survives the
   walk-down rollback - H1's regression (zeroed live K/V) is exactly what this test should catch. Also exercise
   the trim path: a refused trim must decommit nothing, its range being a subset of the committed head.
3. **A live `tools/win_syntax_check.py` run** (xwin + clang via `SAGUARO_WIN_SYNTAX`) over the new `#if _WIN32`
   code - the first real MSVC-target compile of step 1's and H1's blocks. No check in this Linux environment
   compiles them (N3; the flipped-guard check here is Linux-target syntax only).
4. **No Linux GPU regression is possible from these fixes**: every changed engine line compiles out on Linux
   (`#if defined(_WIN32)`) or is a comment; the existing elastic-K/V card tests are unaffected.
5. **The not-plan-named modules that read what changed** (verified by inspection here, not run):
   `tools.test_setup_amd` (N1's comment), `tools.test_models_doc` and `tools.test_docs_new_engines` (N2's
   MODELS.md pins), and `tools.test_setup_hy4` (step 2's wording pin, disclosed unrun by the report).

## Notes

- The pre-existing `!whole` rollback leak (layer.cpp:1023-1028: arrays whose registration succeeded but whose
  new tail stays committed after the rollback's unregister) is untouched - this fix does not claim to solve it,
  per the review's note for the fixer.
- `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py`: untouched (nothing in these fixes feeds the
  generator).
- Scratch artifacts, all git-ignored, left for the manager: `scratch/layer_winflip.cpp` (the flipped-guard
  copy), `scratch/flip-syntax.log`, `scratch/kv_discard_range_test.cpp` and its binary.