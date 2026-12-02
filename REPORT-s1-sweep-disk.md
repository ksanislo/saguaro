# S1 report - the P40 sweep harness no longer fills the disk or writes inside an install (PLAN-s1-sweep-disk)

Found 12-02: `tools/card_tests/p40_sweep.sh` run from Paul's production install left 189 GB of session folders in
`engines/qfn/p40-sweep` (run1 69 GB, run2 111 GB: ~74 `sessions.<pid>-<time>-<rand>` folders of ~1.5 GB each) and
the box's disk hit 99%. Three causes, three fixes, all in `tools/card_tests/p40_sweep.sh`; one new CPU test
module. No GPU was touched anywhere in this work: no sweep, no server, no nvidia-smi, no engine.

## What changed

**Step 1 - the run folder leaves the tree (2840d7f45).** The default `--out` was `scratch/p40-sweep`, inside the
tree the script runs from (`cd "$ROOT_DIR"` at the top), so a sweep launched from an install wrote into the
install. It is now `${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-sweep/<UTC-time>` (p40_sweep.sh:140). An `--out` whose
path or any parent holds `saguaro.py` next to a `saguaro-*.json` - the plan's definition of an install - is
refused with a message naming that tree (p40_sweep.sh:179-207); `is_install_tree`/`out_in_install` walk the OUT
*name*, so a not-yet-created folder is checked too. `--out-inside` (p40_sweep.sh:166) is the escape hatch. A plain
checkout (saguaro.py, no saguaro-*.json beside it - this worktree, and the `--out scratch/...` that
tools/test_p40_sweep_report.py passes) stays allowed. The header's usage block and "What it touches" say the new
default; `--report-only`/resume now name the run's folder with `--out`, since the default is per-run.

**Step 2 - the session folders go with their arm (3893dceba).** Each arm made a fresh `sessions.*` folder and the
only removal was a `find ... -mmin +10` at the end of `run_one` that skipped the current arm and never ran at the
end - and `warm_run`'s folders (night 2 ran `--warm`: one more folder per measured run) were never removed at all.
Now `run_one` removes its own folder the moment the arm is done (p40_sweep.sh:1129 - the server is stopped by
`cleanup` above it and nothing reads the folder after), `warm_run` the same (p40_sweep.sh:1162), and `finish()` -
the EXIT path - calls `sessions_cleanup_all` (p40_sweep.sh:792) which removes every `sessions.*` folder under
`$DIR`; the trap is wired to EXIT, INT and TERM (p40_sweep.sh:862-864), so Ctrl-C lands there too. `finish` is
idempotent (INT trap + EXIT trap both run it). Only the logs, the test configs and `runs.jsonl` stay.

**Step 3 - the disk gate and the cost line (d16d11803).** Before anything starts (after the plan print, before the
card guard, p40_sweep.sh:734-742): `session_size_estimate` (p40_sweep.sh:646) reads the config's OWN session
folder (its `--session-dir` arg or a `*_SLOT_DIR` env entry, resolved against the config's folder) and takes its
biggest single file as one arm's shape; when the config names none, it cannot be read, or it holds nothing, the
fallback is 20 GB per arm. `space_gate` (p40_sweep.sh:682) then stops with ONE line when `df -B1` says the
filesystem under `--out` holds less than `TOTAL` arms x that figure. At the end the run prints the bytes its
folder holds (`run_folder_bytes`, p40_sweep.sh:695, printed at p40_sweep.sh:1214).

**Step 4 - tests (9f662a599).** New `tools/test_p40_sweep_disk.py`, test_p40_sweep_report.py style: bash -n; the
option parser driven through `--dry-run` (which exits before the card guard, so no nvidia-smi, no llama-swap, no
server, no model); and the shipped functions extracted from the script by name and run in a temp dir under
scratch/. One script fix the test caught: the install-refusal message printed only its last line to stderr - the
whole message goes to stderr now.

## Files

- `tools/card_tests/p40_sweep.sh` - steps 1-3 (default OUT, `--out-inside`, `is_install_tree`/`out_in_install`,
  `sessions_cleanup_all`, per-arm `rm -rf "$sess"`, INT/TERM traps, `session_size_estimate`/`space_gate`/
  `run_folder_bytes`, header docs).
- `tools/test_p40_sweep_disk.py` - new, 13 tests.
- `serve/qfn_engine.py` untouched; no generator run owed (shell + test only).

## Tests run (one at a time, CPU only, no GPU)

- `tools/test_p40_sweep_disk.py` - 13 OK: default out under `$XDG_CACHE_HOME/saguaro-sweep/<time>`; fake-install
  refusal (names the tree, mentions `--out-inside`, writes nothing) and its two allowed cases; `sessions_cleanup_all`
  keeps logs/runs.jsonl/cfg; `kill -INT $$` in the trap harness -> rc 130, both folders gone; traps wired and the
  old `-mmin +10` line gone (and both `rm -rf "$sess"` present); `space_gate` one-line refusal / pass;
  `session_size_estimate` 1234 from a fake config, unknown without one; `run_folder_bytes` counts.
- `tools/test_p40_sweep_report.py` - 5 OK (unchanged; its `--out scratch/...` still passes the install check).
- `tools/test_card_tools.py` - 7 OK (its bash -n gate covers the changed script).

## Interpretations taken (the plan left them open)

- "arms x the session size": **arms = every run** (`TOTAL` = (switches+1) x 2 x PAIRS - the plan's own "Each arm
  makes a new sessions.* folder" counts off/on runs), so the gate covers the worst case the step-2 cleanup is
  meant to never reach: 12-02's 150-run sweep x ~1.5 GB = 225 GB > the box's free space, so that run would have
  stopped at the gate before its first load. With the 20 GB fallback the gate is strict (150 x 20 GB) - it fires
  only when the config's own session folder cannot be read, and the STOP line prints every number.
- "the session size the config can write": the biggest single file in the config's own session folder (one
  conversation's slot file - the shape one arm writes), read-only; 20 GB when unknown.
- The default OUT carries a UTC timestamp, so resume/`--report-only` must pass `--out <the folder the plan
  printed>`; the plan print and the header both say so.

## Left to the manager (GPU / production, not runnable here)

- Delete the 189 GB still sitting in `engines/qfn/p40-sweep` on Paul's install (outside this worktree; the new
  code never removes folders it did not create).
- On the P40 box: `--check-only` against the live llama-swap; a `--dry-run` from the install to see the refusal
  and the cache default for real; one short real sweep (`--only SAGUARO_ATTN_V3=1 --pairs 1`) to confirm the
  `sessions.*` folder is gone while the logs and `runs.jsonl` stay, the end line prints the folder's bytes, and
  Ctrl-C mid-run leaves no folder behind; and the next full night in the new default folder.

## Open questions

- Is `TOTAL x per-session` the gate the manager wants, or the header's older "arms" (= switches, 15 x size)?
  The fail-safe reading (every run) is implemented; one constant to change if not.
- The 20 GB fallback x 150 arms refuses any ordinary disk when the config's session folder is unreadable - loud
  and one line, but if that is too strict the fallback should become a flat 20 GB total instead.
- The sweep's session folders are engine-written slot files; `session_size_estimate` reads the *live* config's
  folder read-only (the header already promises the live sessions are only read) - if a production session folder
  is huge (weeks of kept conversations), the per-arm estimate overstates and the gate is conservative.
