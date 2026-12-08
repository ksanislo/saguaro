# REVIEW-RESULT - i4-bench-quiet

VERDICT: **MERGE-WITH-NITS**

Reviewed `git diff ec20e9978..HEAD` (6 files: `tools/maya_bench.py`, `tools/test_bench.py`, `saguaro.py`,
`docs/SETUP.md`, `CHANGELOG.md`, `REPORT-i4-bench-quiet.md`) against `PLAN-i4-bench-quiet.md` and
`REPORT-i4-bench-quiet.md`. The change is correct and the feature-off path is byte-identical; the one item I
would act on is a missing committed regression test for the `bench()` integration (finding 1). No correctness
bug found.

## Findings by severity

### Medium

1. **No committed regression test for the `bench()` integration.** The new user-visible behaviour - the
   `--bench-anyway` quiet gate and the noted-holder / findings lines appended to `saguaro-bench.txt`
   (`saguaro.py:7244-7263`, and the `lines = lines + quiet_report` append at `saguaro.py:7346-7349`) - is
   exercised only by the uncommitted `scratch/check_bench_anyway.py`, which lives under the gitignored
   `scratch/`. The committed suite pins the `maya_bench` helpers well (`small_holder`
   `tools/maya_bench.py:454`, `quiet_notes` `:462`, the `(busy, noted)` split `:469-518`, the `notes` plumbing
   in `machine_quiet`/`wait_quiet` `:594-649`, `anyway_asked` `:587`, and the threshold edges + issue-#4 chain in
   `tools/test_bench.py:344-400`), but nothing in the repo pins `bench()`'s own report/console path. I read the
   scratch check and it is sound (it asserts the finding and the note land in the file, the `not quiet, going on
   anyway` / `noted, not refused` lines land on the console, and that without the flag the same findings still
   `sys.exit`), and the three named CPU modules pass, so this is a coverage gap, not a defect. Recommend
   committing a test for that path (or promoting the scratch check into `tools/`) so the report-writing can't
   regress silently.

### Low / observations

2. **The threshold also reaches `tools/maya_nightly.py`.** `busy_reasons` (`tools/maya_nightly.py:227-230`)
   calls `machine_quiet` with no `notes`, so it inherits the `SMALL_MIB`/`SMALL_UTIL_PCT` tolerance: a nightly on
   a box with a small idle holder no longer reports BUSY for it. The report discloses this ("Side effect worth
   knowing"). It is a natural consequence of putting the threshold in the shared quiet check and is arguably
   desirable, but the plan was scoped to `--bench`, so the manager should confirm it is wanted for nightly too.
   With no small holder present the return value and behaviour are unchanged.

3. **The note is text-report-only.** The noted-holder line goes to the console and `saguaro-bench.txt` only;
   `saguaro-bench.json` (schema 1) and the result line do not carry it (disclosed in the report's open question
   3). Fine for now; a script that needs it would need a small additive change.

## Checked clean (no finding)

- **Correctness.** No bug found. `small_holder` (`tools/maya_bench.py:454-459`) is None-safe - a missing per-app
  memory figure or a missing util reading is no claim of small, so it stays strict - and the edges are strict as
  documented (1024 MiB is not under it, 5% is not under it; `tools/test_bench.py:359-362`). The `(busy, noted)`
  split is per compute-app row and the card-level readings still refuse unchanged (20%+ busy; on Windows more
  than `DESKTOP_MIB` in use). The raw MiB string is still handed to `proc_said` / `vram_matches`
  (`tools/maya_bench.py:499-500`), so the issue #1/#3 container wording is preserved. `util_of` is only filled
  from rows whose index and utilisation are plain digits (`:482-483`), so `[N/A]` stays strict.
- **Feature OFF is byte-identical.** With no small holder and no `--bench-anyway`, `quiet_report == []` and
  `lines = lines + []` (`saguaro.py:7349`), so `saguaro-bench.txt`, its console echo, and the refusal wording are
  unchanged; `machine_quiet`/`wait_quiet` return the same reasons as before (`notes` defaults to `None`). The
  "noted, not refused" line is only printed when the machine is actually quiet on a non-`anyway` run - `fail()`
  (`setup.py:71-79`, `sys.exit(1)`) exits before it otherwise - so it is never shown beside a refusal.
- **Generated file.** `serve/qfn_engine.py` is not in the diff and no engine source changed, so no regeneration
  is needed (as the report states). No other generated file is touched.
- **No paths outside the repo, no secrets in the diff.** The `/opt/image-server/bin/python3` in
  `tools/test_bench.py` (the issue-#4 fixture) is a fake nvidia-smi process-name string that is parsed to
  `python3`; it is never opened. `tokens_file` / `text_ref` in the CLI wiring are pre-existing option names, not
  credentials.
- **Locks / threads / stdout.** No nested acquire: the `anyway` path reads locks through `machine_quiet` ->
  `held_locks` and then takes them once via `take_locks`, exactly as the waiting path did. No new threads; the
  added `say`/`warn` lines are sequential. `--bench-anyway` deliberately does not bypass `take_locks` nor the
  "Saguaro is running (port ...)" refusal ahead of the gate (documented; report open question 5), and commit
  `f119a1e57` passes `lock_ok` through the anyway look so an accepted lock is not re-listed as a finding.
- **Callers.** `maya.bench()`'s new `anyway` parameter defaults to `False` and is only passed from `main()`
  (`saguaro.py:14381-14384`, through the same `more` dict as `--bench-lock-ok`); `tools/maya_nightly.py:271`
  calls its own local `run_bench`, not `maya.bench`, so nothing else is affected.

## Tests run (CPU only, one module at a time, `TMPDIR=scratch` so temp files stay in the worktree)

| module | result |
| --- | --- |
| `tools.test_bench` | 75 OK |
| `tools.test_maya_hip` | 65 OK (the "Compiling" line is the mocked engine, under `scratch/`) |
| `tools.test_nightly` | 18 OK |

All three match the report's numbers. I ran no GPU code: no CUDA/HIP binaries, no engine, no `nvidia-smi` /
`rocm-smi`. I did not run `scratch/check_bench_anyway.py` (it is not one of the plan's named test modules); I
read it instead (finding 1).

## GPU tests left to the manager (none run here)

As listed in the report: the live-`nvidia-smi` parser reality check on the P40 box (a `[Not Found]` row's MiB
spelling), `./saguaro.sh --bench` and `--bench --bench-anyway` on the reporter's shared 2x P40, and
`tools/card_tests/p40_sweep.sh`.