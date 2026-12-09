# REVIEW-RESULT update-keep-old-engine

**Verdict: MERGE-WITH-NITS**

Scope: the brief's range `ec20e9978..HEAD` is 363 commits; the first 357 are the fast-forward from `saguaro/dev`
onto the plan's own base v1.3.5-rc3 (c1e1251eb) - already-released, already-reviewed work (the prior
REVIEW-RESULTs record exactly this split). This task's work is the six commits `c1e1251eb..HEAD`
(5e27f3629, d607d29f9, a786bcd02, 00d2a1df2, 909c819ab, d4a30a3ab), four files: `saguaro.py` (+87/-39),
`tools/test_update_cli.py` (+77/-0, additive only), `CHANGELOG.md` (+1), `REPORT-update-keep-old-engine.md`.
Reviewed read-only against PLAN-update-keep-old-engine.md and REPORT-update-keep-old-engine.md.

## The fix, verified

The diagnosis holds, end to end:

- The old code kept the copy BESIDE the engine - inside the folder the build itself can drop: `fresh_qfn_build`'s
  `shutil.rmtree` (saguaro.py:3096) runs on `BUILD/qfn` (saguaro.py:3230, :3518) and on `QFN_VBUILD`, the
  reader's folder (saguaro.py:10353), so the old `.update-prev` went with the folder and the rollback's
  `os.replace` died with `FileNotFoundError [Errno 2]` - the gate's own error.
- The new code stages into `BUILD/update-prev-backup` (saguaro.py:3968, staged at :4118-4124), computed AFTER
  the per-config `select_build_backend` (saguaro.py:4091 -> :1410 reassigns BUILD -> :4118), so each backend's
  folder's own root; no build step removes a build folder's root (the only `rmtree` callers: saguaro.py:3096
  takes a subfolder, :3564/:3568 are throwaway temps). The staging folder is removed on every path (saguaro.py:
  4134 reader refusal, :4202 failed build, :4216 success) and an interrupted run's leftover is cleared first
  (saguaro.py:4119).
- The engine's runtime set goes with it: `ENGINE_RUNTIMES` (saguaro.py:3973-3974) names exactly what the engine
  dlopens from its own folder - `libstrata_kq.so`/`libstrata_kq_tab.so` (Linux), `strata_kq.dll`/
  `strata_kq_tab.dll` (Windows) (mmq_kq_loader.cpp:38-52 `own_folder`, opened at :74; the names at
  mmq_kq_abi.hpp:9-18) - plus the oneMKL shim `libmaya-onemkl.so` (CMakeLists.txt:125-132, the name the engine
  is compiled with at :132). The kq dso is CUDA-only (engines/qfn/CMakeLists.txt:2163-2175), so the comment's
  "Metal and HIP build no kq library" is accurate.
- The restore makes the config's folder back if the build took it with it (saguaro.py:4166 engine, :4199 reader),
  and the "back in place" line is said only when the restore landed (`back`, saguaro.py:4156-4181); a failed
  restore warns honestly and names `--setup --rebuild` instead (saguaro.py:4169-4171) - the plan's "the message
  is true". The stamp still goes back with the engine (saguaro.py:4182-4185, H2 unchanged).
- Linux runs this one path for every user: `aside_if_in_use` returns the file itself there (saguaro.py:3933-3934)
  and `file_in_use` never says in-use on Linux (saguaro.py:3911).

Tests, both directions, run here CPU-only (`CUDA_VISIBLE_DEVICES=` empty, the repo venv, cmake/compile faked -
no GPU of any kind):

- `python -m unittest tools.test_update_cli -v`: **Ran 51 tests ... OK** (the 49 standing + 2 new; log at
  scratch/test_update_cli_run.log). The test diff is additive only, so the standing pins - the failed-build
  restore, the stamp going back (tools/test_update_cli.py:423-437), the reader rollback (:393-421), the Windows
  move-aside rule, the two-installs independence - pass unchanged: the reworked backup/restore keeps every
  existing behaviour.
- Regression check re-run independently (scratch/regress_check.py: the pre-fix saguaro.py from c1e1251eb exec'd
  as the module with `__file__` at the repo's own saguaro.py, so every sibling import resolves; nothing in the
  worktree touched): both new tests ERROR with exactly the gate's
  `FileNotFoundError: [Errno 2] ... build/qfn/saguaro-qfn.update-prev -> .../build/qfn/saguaro-qfn`. The fix is
  what makes them pass - a genuine regression test, as the report claims.
- The tests really exercise the change, traced: the config's exe matches `qfn_exe()` (saguaro.py:930-933, BUILD
  patched to the fake install's build/), the stamp's src ("old") mismatches the fake source hash ("new"), so
  `refresh_engine` reaches the CUDA path's `compile_engine` call (saguaro.py:3765) - patched to rmtree the
  engine's folder, leave a partial output, `SystemExit(1)`; the rollback (saguaro.py:4153-4206) then restores the
  engine AND both kq libraries byte-identical, the second test with the folder gone entirely (the restore's
  mkdir, saguaro.py:4166, is the only thing that can make it back).

## Findings

### LOW

1. tools/test_update_cli.py:503 - the new test's "no copy left beside the engine" assertion uses
   `self.inst.build.glob("*.update-prev")`, top level only: a stray `.update-prev` inside `build/qfn/` - where
   the old code kept it for a QFN engine - would not be caught. (The module's top-level-glob pattern fits the
   glm/ds4 engines, which sit at the build root; the reader tests use `rglob` for the nested case,
   tools/test_update_cli.py:402, :437.) The new code never creates `.update-prev` files at all
   (`stage_update_prev` names copies by their own name inside the staging folder, saguaro.py:3983-3989), so this
   is a weaker pin than the comment claims, not a live bug; `rglob` would close it.

### INFO

2. The honest-failure branches are untested: "could not be put back" (saguaro.py:4169-4171) and the per-library
   failure warning (saguaro.py:4178-4180) have no test. The plan does not ask for one, and testing them
   portably is fiddly (an unwritable destination; the test box runs as root, which ignores permission bits).
3. The restore is `shutil.copy2` (saguaro.py:4167, :4200), not the old atomic `os.replace`: a kill mid-restore
   could leave a partial engine where the old replace was all-or-nothing. Defensible as written - copy2 works
   across filesystems, which a hand-written config pointing `exe` outside the build tree would need - and at
   that moment the exe is already missing or partial (the build just failed). An `os.replace` when same-
   filesystem with a copy2 fallback would keep atomicity in the common case; not owed.
4. `ENGINE_RUNTIMES` carries `maya-onemkl.dll` (saguaro.py:3974) though the CMake shim's own compiled-in name is
   the Linux `libmaya-onemkl.so` (CMakeLists.txt:132); the Windows entry is defensive only - `engine_runtimes`'
   `is_file()` check skips it when absent (saguaro.py:3980). Harmless.
5. The report's open question 1 is right and honestly disclosed: the gate's note (printed "back in place" yet
   the engine gone) is mechanically inconsistent with the old code, which said that line only after a successful
   `os.replace` - the lost-copy case died before the line. The fix covers the root cause either way (the copy is
   where the build cannot reach it, and the line is said only when it is true); the manager's Mac rc4 gate
   re-run would settle the exact sequence.

## The brief's other checks

- **Behaviour with the feature OFF**: there is no switch - the change IS `--update`'s backup/restore - so the
  check is that standing behaviour is unchanged: the 49 standing tests pass unmodified (the test diff adds
  only), the success path leaves no trace (staging removed, saguaro.py:4216), the stamp/reader/aside rules are
  byte-for-byte the old logic where they were right.
- **Locks / threads / stdout**: nothing new - `do_update` stays single-threaded, the diff adds no locks, output
  goes through the existing say/warn/ok, one line per message.
- **Generated files**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched in this range (the
  diff names only saguaro.py, tools/test_update_cli.py, CHANGELOG.md, REPORT-*.md); no generator run needed, the
  source+generator rule is moot here and honoured.
- **Tests that really exercise the change**: yes - verified in both directions above (51 OK at HEAD; both new
  tests error with the gate's own `[Errno 2]` against the pre-fix code).
- **No paths outside the repo, no secrets**: everything in the code under review hangs off ROOT/BUILD; the
  tests' `tempfile.mkdtemp()` is the module's established style. My own runs: the plan-named module plus the
  scratch shim, outputs under scratch/, no GPU of any kind (no CUDA/HIP test binary, no engine, no nvidia-smi).
- **Hygiene**: six commits, single author, zero Co-Authored-By/Claude-Session/Assisted-by trailers, each names
  only its files; PLAN and REVIEW-BRIEF excluded via the shared exclude (house rule), the REPORT force-added
  past the exclude naming it (house way), scratch/ gitignored. The CHANGELOG line sits under
  "### Saguaro 1.3.5 (release candidate rc3, ...)" (CHANGELOG.md:22) at :34, beside the Windows `--update`
  bullet it belongs to, as the plan asked; the report discloses the rc3-header question as the release step's
  call.
- **Plan compliance**: a failed compile leaves the engine AND its libraries at the config's path on every
  platform (verified above, including the folder-taken-with-it case); the message is true; the tools/ unit test
  fakes a failing build that deletes/creates partial outputs then exits 1 and checks byte-identity (two tests);
  the update's existing tests were run; no GPU; one CHANGELOG line under 1.3.5.

## The manager's GPU list

None is needed to cover the fix itself (Python-only, CPU-tested; the test replaces the build). The report's
optional end-to-end confirmations are carried as written: the Mac rc4 gate re-run (`./saguaro.sh --update` with
the qfn build failing: `build-metal/qfn/saguaro-qfn` byte-identical afterwards, the server starts, the true
"back in place" line in the log), and a CUDA and a HIP `--update` with a deliberately failing engine build
(the engine from before AND `build/qfn/libstrata_kq.so` / `libstrata_kq_tab.so` survive byte-identical at the
config's path; non-zero exit). The standing 1.3.5 card batches are untouched by this diff.

REVIEW-RESULT.md is the only write; force-added past the shared exclude that names it (the house way);
named-path commit of this file only, no attribution lines.