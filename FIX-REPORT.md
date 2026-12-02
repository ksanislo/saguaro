# FIX-REPORT - the H1 `--bench --compare` review findings (branch `saguaro/q1-h1-compare-harness`, 12-01)

Answers `REVIEW-RESULT.md` (the 12-01 16:40 merge check, FIX-FIRST) and the six nits of the MERGE-WITH-NITS review
before it (their text: `git show 640990e6c:REVIEW-RESULT.md`). Five commits, one per finding fixed. No GPU was
touched: no engine, no test binary, no `nvidia-smi` - everything below is CPU Python.

## FIX-FIRST - the rename layer rewrites the old engines/qfn names the harness must spell (`2f438813b`)

**Fixed.** `tools/maya_bench.py:1150` (the S11 note beside the `-D` twin builder) and ten spots in
`tools/test_maya_bench_compare.py` (its cache fixture and its asserts on the flags `cmake_options` emits for a
pre-S11 ref) spelled the
v1.2.4-era engines/qfn option names literally, so `rename_upstream.py --check` / `rename_internal_maya.py --check`
said "2 file(s) would change" and both `test_rename_upstream.RealTree` worktree checks failed - reproduced before
touching anything.

**Which mechanism, and why:** the rename tool's **own exception list** - two `EXC_TEXT` entries
(`tools/saguaro/rename_rules.py`, next to `tools/test_setup_qfn.py`'s, same `UP + r"_[A-Z0-9_]+"` shape). That is
what the mechanism is documented for: "engines/qfn's own names: the -D options of its CMake project (it keeps
STRATA_), **their docs and tests**" - kept, REPORTED by `--check`, and reported keeps do not fail it. The tool
prefers it over rewording: the names are load-bearing (a test that asserts the literal flags is what pins the S11
mapping), and the split-the-prefix alternative cannot cover them - the maya_bench hit is a *comment* (nothing
concatenates there), and the ten names in the test file ARE the tested value (the cache fixture and the asserts on
the flags it produces), so building them from parts would rewrite the test to satisfy the checker rather than to
test the flag. A file-wide `EXC_TEXT` regex also keeps future old-name mentions in these two files from being silently
rewritten - `--check` says them instead ("kept by the exception list (11)"), which is the mechanism's contract.

Verified per the check's own instruction: `rename_upstream.py --check` and `rename_internal_maya.py --check` green
over the worktree, the whole tools suite (`python -m unittest discover -s tools -p "test_*.py"`, 1574 tests - the
manager's 1573 + the new nit-4 test - OK, 84 skipped), and both `--check`s green on a **clean checkout** built
inside the worktree with `git archive HEAD | tar -x` into `scratch/clean-checkout` (no nested worktree folders
there). `tools.test_rename_upstream` alone: 37 OK.

## The six nits

1. **First-occurrence-only `--session-dir` rewrite** (`tools/maya_bench.py`, `throwaway_conversations`) -
   **Fixed** (`28cce5779`): every `SESSION_DIR_FLAG` in `args` / `user_args` gets the throwaway folder (the same
   one-slice write per occurrence, so a trailing flag still gets its value), because the QFN engine re-assigns
   `o.session_dir` per occurrence and keeps the LAST one. `test_qfn_session_dir_replaced` now carries two
   occurrences in `args` plus the `user_args` one and pins every value.
2. **Dead `here` parameter** (`saguaro.py`, `bench_compare`) -    **Fixed** (`9996843df`): the parameter is gone, and
   the pre-built `cmd, env, here` moved into the `if not compare:` branch that alone uses it - the compare path no
   longer builds a start tuple nobody reads (nor runs `bench_start_command` - and QFN's `engine_args` - once for
   nothing). The single-build `--bench` path computes the same values in the same order as before.
3. **Hard-coded "1 %" in the tolerance note** (`tools/maya_bench.py`, `fingerprint_pair`) - **Fixed**
   (`a0fc0b6fa`): the percent now interpolates `EXPERT_SLOT_TOL_PCT` the way the slot half already interpolates
   `EXPERT_SLOT_TOL_SLOTS`; the said text is byte-identical at today's values (`"... the 1 % / 32-slot tolerance -
   the builds size their expert caches slightly differently"`, asserted equal to the old string).
4. **Bare NOTFOUND / ADVANCED cache values** (`tools/maya_bench.py`, `cmake_options`) - **Fixed** (`a8f656b50`): a
   value that is a bare `NOTFOUND`, or starts with an inline `ADVANCED:` marker, is no longer carried into the
   other checkout's `-D` list; new `test_bare_notfound_and_advanced_values_stay_out` pins the three value shapes
   against a carried control entry.
5. **Per-session drafting noise** (`saguaro.py`, `side_start` -> `bench_start_command` -> `engine_args`) - **Not
   changed.** The noise comes from `serve/qfn_engine.py`'s `engine_args` printing its `[saguaro] drafting: ...`
   line and `drafting.remember_note` writing (idempotent, not read back) on every call - fixing it properly means
   either caching the start command per side (fragile: the per-session config differs only in the session-dir
   value *inside* the args `qfn_engine` merges, and a cache-plus-substitute scheme could silently leak the user's
   real folder back in - the exact defect 1 this branch fixes), or swallowing that module's console writes from
   `saguaro.py` (a hand edit of the generated file is forbidden, and redirecting stdout would also hide real
   warnings). The review itself graded it "console noise only"; nit 2's commit at least drops the one redundant
   call on the compare path, so the line now appears once per session that actually starts an engine.
6. **Source-string loop-shape asserts** (`tools/test_maya_bench_compare.py:71-75`, `tools/test_bench.py:828-832`)
   - **Not changed.** They are the only guard that `bench_compare` still wires the per-session throwaway folders
   and this build's one builder without starting an engine; deleting them drops defect 1's regression coverage, and
   replacing them with a behavioural test means making `bench_compare` testable without live sessions (mocking
   `run_session`/`Session`, learned-state, the fingerprints and the writers) - not a cheap nit. The reviewer
   agreed it is "a taste note, not a coverage gap", and the strings they pin survived every change here unchanged.

## Tests run (CPU-only, one module at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest`)

* `tools.test_rename_upstream` - 37 OK (before: the two `RealTree` worktree checks failed as the merge check said).
* `tools.test_maya_bench_compare` - 17 OK (16 + the nit-4 test; run again after the whole batch).
* `tools.test_bench` - 61 OK after each code commit (its `/proc/cpuinfo` ResourceWarning is the pre-existing one).
* whole `tools` suite: `discover -s tools -p "test_*.py"` - **1574 OK, 84 skipped** (exit 0).
* `rename_upstream.py --check` + `rename_internal_maya.py --check` - green over the worktree AND on the clean
  checkout (`git archive HEAD` -> `scratch/clean-checkout`).
* No GPU: no engine, no test binary, no `nvidia-smi`; no file under `serve/` touched, so no `qfn_engine`
  re-extract was needed (`serve/` stays byte-identical to the reviewed diff).

## Left for the manager (GPU / real-box, unchanged from REPORT-h1-compare-harness.md)

1. A real `--bench --compare <ref>` on a kept-conversation family (DS4; GLM with `SAGUARO_GLM_SLOT_KEEP=1`), two
   rounds: round-2 prompt rates back at normal tok/s, the user's `<pack>/slots` / `var/sessions` timestamps
   unchanged.
2. mortar (HIP): the other checkout's configure line carries `CMAKE_PREFIX_PATH` + `MAYA_PREFILL_MMQ`; P40: a
   `--compare` from the standalone build-p40 configures `.bench-builds/<sha>/engines/qfn` (target `strata`) and
   A/Bs; try a pre-S11 ref (both option spellings arrive) and a v1.2.4-era ref.
3. An A/B whose sides differ by a few expert slots: runs with the `engine start:` tolerance line in
   saguaro-bench.txt; a real batch mismatch must still refuse.
4. (unchanged open question, the manager's: the `strata_kq` / `strata_kq_tab` targets of a standalone ref.)
