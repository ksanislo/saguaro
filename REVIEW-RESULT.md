# REVIEW-RESULT - H1 `--bench --compare` harness fixes (branch saguaro/q1-h1-compare-harness, 12-01)

MERGE-WITH-NITS

Reviewed `git diff 63ca2b293cbb4bfbe519641a10067382de098781..HEAD` (commits 38f10fea5, e674a71c4, ff798e10f,
99c53a705) against PLAN-h1-compare-harness.md and REPORT-h1-compare-harness.md. The diff touches exactly
saguaro.py, tools/maya_bench.py, tools/test_bench.py, tools/test_maya_bench_compare.py and the report. No
correctness bug found that a real `--compare` run would hit; nothing here blocks the merge.

## Findings (severity order; none blocking)

Nits

1. `tools/maya_bench.py:1194-1200` - `throwaway_conversations` replaces only the **first** `--session-dir` in
   each of `args` / `user_args` (a single `a.index` + one slice). The QFN engine keeps the **last** occurrence
   while parsing (`engines/qfn/src/program/generate.cpp:3226` re-assigns `o.session_dir` per occurrence), so a
   config with the flag twice would still point at a real folder for the second value. Pathological input, but
   looping over every occurrence is one line: `for i, x in enumerate(a): if x == FLAG: a[i+1] = ...`.
2. `saguaro.py:5956` - `bench_compare` still takes `here` and `saguaro.py:5859-5860` still builds the
   single-use `cmd, env, here` even on the compare path, where nothing reads them any more (every session now
   comes from `side_start`). Harmless; drop the dead argument (and the pre-built start) on a follow-up, or keep
   for the single-run path's symmetry - it is only the parameter that is dead there.
3. `tools/maya_bench.py:259` - the tolerance note hard-codes "1 %" in its text while the value comes from
   `EXPERT_SLOT_TOL_PCT` (`tools/maya_bench.py:242`); the slot half of the sentence interpolates
   `EXPERT_SLOT_TOL_SLOTS`. Change one constant and the console/report line would lie about the other.
4. `tools/maya_bench.py:1144` - `cmake_options` filters empty values and `*-NOTFOUND` suffixes but would carry
   a bare `NOTFOUND` value or an inline `KEY:TYPE=ADVANCED:value` cache line verbatim. Neither appears in the
   CUDA/HIP caches of these boxes (advancedness is recorded as a skipped `<KEY>-ADVANCED:INTERNAL` line), so
   this is only future-proofing of the keep-everything parse.
5. `saguaro.py:5984` - `bench_start_command` now runs per session, so QFN's `engine_args` side effects
   (`serve/qfn_engine.py:3544-3552`: the `[saguaro] drafting: ...` console line, `drafting.remember_note`)
   repeat every session instead of once per side. Console noise only - the note is not read back by the bench
   and the write is idempotent.
6. `tools/test_maya_bench_compare.py:71-75` and `tools/test_bench.py:829-832` pin the compare-loop shape with
   `inspect.getsource` string matches; they will break on unrelated refactors of `bench_compare`. They do
   complement real unit tests of every pure part, so this is a taste note, not a coverage gap.

Open questions in REPORT (kq targets for a standalone ref, changed option defaults carried across) are correctly
flagged as design limits, not defects: the standalone ref builds only `strata` (`tools/maya_bench.py:1090-1091`)
while `tools/qfn/build.sh:18` also builds `strata_kq` / `strata_kq_tab`; the missing MMQ overlay on the other
side surfaces at the INFO start check rather than as a silent number.

## Checklist (the brief's items, with evidence)

- Correctness bugs: none found beyond the nits. `side_start` (`saguaro.py:5977-5985`) is used for the priming
  starts and every round for **both** sides; folders are per session and per side (`conv / f"{tag}-{side}"`);
  `throwaway_conversations` deep-copies (`tools/maya_bench.py:1185`) so the shared `cfg`/`ocfg` never mutate
  (test `test_original_config_untouched`). `folder.mkdir` is fresh per session, so GLM's load-previous-run slots
  path (`src/program/generate.cpp:1523`) reads an empty folder. Redirects reach the engine: `child_env` applies
  `cfg["env"]` (`serve/qfn_engine.py:3941-3942`, `serve/server.py:3289-3290`); `deepseek_slot_env` only
  `setdefault`s its fallback (`serve/qfn_engine.py:3926`), so the redirect wins; QFN's `user_args.merge`
  (`serve/qfn_engine.py:3540-3541`) is why both `args` and `user_args` must carry the flag - they do.
  `KEEP_BY_DEFAULT=("glm","deepseek")` matches the engines: GLM loads a previous run's slots from
  `<pack>/slots` by default (`src/program/generate.cpp:1391,1523`, docs/SETTINGS.md:117) and DeepSeek keeps by
  default (`src/ds4/ds4_main.cpp:865-883`, `serve/qfn_engine.py:3915,3923`); MM3 saves only where its env names
  a folder (`src/mm3/mm3_main.cpp:789`), so leaving MM3/Hy4/IK2 unnamed is right.
- Behaviour with the feature OFF unchanged: every new entry point (`throwaway_conversations`,
  `fingerprint_pair`, `cmake_options`, `cmake_home`, `bench_build_dir`) is reachable only through
  `bench_compare`/`other_root`, i.e. only with `--compare` (grep of all callers: `saguaro.py:5962,5983,6018`,
  `tools/maya_bench.py:1092`); the single-build `--bench` path (`saguaro.py:5869-5897`) is untouched, as are
  `engine_start_fingerprint`/`INFO_START_KEYS` and the `saguaro-bench.txt` bytes of a plain run.
- Locks / threads / stdout: no new locks or threads; none nested (GPU locks stay taken around the whole bench in
  `saguaro.py:5840-5842,5914-5915` and nothing in the diff acquires another). Sessions stay strictly sequential,
  `run_session` closes its engine before returning (`tools/maya_bench.py:684-685`), so the `finally`'s
  `shutil.rmtree(conv)` (`saguaro.py:6012`) can never cut a live writer. The new `cmake`/`cmake --build` calls
  write to `wt/bench-build.log`, not stdout, and `say` lines stay single-threaded.
- Generated file: `serve/qfn_engine.py` and its source `engines/qfn/serve/server.py` are byte-identical across
  the range (diff --stat: not among the five files) - no hand edit, no re-extract needed, as REPORT claims.
- Tests really exercise the change: `tools/test_maya_bench_compare.py` unit-tests the redirect per family, the
  deep copy, the full-cache carry/skip, both rename directions, the standalone `-S/-B/--target` and the
  old-names flag following the checked-out tree (subprocess and git mocked, nothing executed), and the
  tolerance pairs including the exact-1 % boundary and one-sided numbers. I verified the rename logic against
  the real trees: the old-names refusal (`engines/qfn/cmake/saguaro_old_names.cmake`) landed in the very
  rename commit (be8aeed53), so file-exists == post-S11; the top project only *warns* on `STRATA_`
  (`cmake/maya_old_names.cmake`), so the unconditional MAYA_ twin is safe on both sides; `SAGUARO_QFN`/
  `SAGUARO_QFN_*` were never renamed (born in 79e5e6709, before S11; no `STRATA_QFN`/`MAYA_QFN` in history);
  the exclusion `not k.startswith("SAGUARO_QFN")` exactly covers the top's two `SAGUARO_*` names
  (`CMakeLists.txt:1943-1944`); a real-option cross-check produced twins for all 17 `SAGUARO_*` engine options
  with none missing. `bench_build_dir`'s new standalone branch returns the same folder as before whenever the
  top cache sits above the exe (`saguaro.py:5691-5696`).
- Paths / secrets: everything new writes under `ROOT/.bench-builds/conversations` - git-ignored
  (`.gitignore:57`) and `rmtree`d in `finally` (`saguaro.py:6012`); the user's pack `slots`/`var/sessions`
  folders are now neither read nor written by a compare run. `/opt/...` strings in the new tests are inert
  fixture text. No secrets anywhere in the diff.

## Tests run here (CPU only, one module at a time, /opt/llm/saguaro/.venv/bin/python -m unittest)

- `tools.test_maya_bench_compare` - 16 tests, OK.
- `tools.test_bench` - 61 tests, OK (same pre-existing `/proc/cpuinfo` ResourceWarning through `bench_text` as
  REPORT notes; unrelated).
- No GPU touched: no engine, no test binary, no nvidia-smi. serve tests not run - nothing under `serve/`
  changed in the range, consistent with REPORT's "Tests run" section.

## Left for the manager (GPU / real-box, per REPORT)

1. A real `--bench --compare <ref>` on a kept-conversation family (DS4; GLM with `SAGUARO_GLM_SLOT_KEEP=1`),
   two rounds: round-2 prompt rates back at normal tok/s, and the user's `<pack>/slots` / `var/sessions`
   timestamps unchanged by the run.
2. mortar (HIP): the other checkout's configure line in `bench-build.log` carries `CMAKE_PREFIX_PATH` and
   `MAYA_PREFILL_MMQ`; P40: a `--compare` from the standalone build-p40 configures `.bench-builds/<sha>/engines/qfn`
   with target `strata` and A/Bs (watch the open question: the other side starts without the kq MMQ overlay);
   try a pre-S11 ref (both option spellings arrive) and a v1.2.4-era ref (the old tree picks its own names).
3. An A/B whose sides differ by a few expert slots: refused before, now runs with the `engine start: ...`
   tolerance line in saguaro-bench.txt; a real batch mismatch must still refuse.
