# FIX-REPORT — REVIEW-RESULT.md findings fixed on `saguaro/q1-k4c-glm-hip-card`

Scope: the review's verdict was FIX-FIRST on one MEDIUM (M1) plus three nits (N1-N3). Per the brief,
every FIX-FIRST finding and every cheap nit is fixed and committed here — one commit per fix (the review
suggested folding N1 into M1's commit; the brief says commit each fix, so they are separate). N3 is the
review's own "optional / at the manager's discretion" item and is NOT done — the reasons and a ready spec
are under N3 below. Nothing GPU was run; the card work stays the manager's and is listed at the end.

## M1 (MEDIUM) — FIXED, commit `64db90c15`

**Finding:** `cleanup()`'s port sweep (`tools/card_tests/k4c_glm_start_batch.sh:84`) was the one action not
guarded by `DRY`; the EXIT trap (`:96`) fires on the dry-run's exit (`:247`), so a `--dry-run` pre-check —
sold as touching nothing — killed any listener on `$PORT` (default 8097), including another agent's service
under its own CLAIM line, and with `STOPPED_PROD=0` the trap did not restart `saguaro` afterwards.

**Changed:** one line — the sweep is now `if [ "$DRY" = 0 ]; then for p in $(port_pids); do kill "$p"
2>/dev/null; done; fi`, matching the guard style of the `systemctl start` restart and the claim removal
beside it. The trailing `true` keeps `set -e` content. Real-run behaviour is unchanged: the sweep still runs
when `DRY=0`, as the intended backstop for an engine child outliving its launcher.

**Verified (CPU only, in-worktree):** `bash -n` clean; a dummy TCP listener was bound to an unused port
(49152) and `--dry-run` run with `PORT=49152` — rc 0 and the listener SURVIVED the trap (`kill -0` after
the run; before the fix the sweep killed it, which is why the reviewer had to override the port to
reproduce side-effect-free). The dry-run's config surgery re-asserted in python: `exe`/`port`/`log` moved,
`*_SLOT_DIR` moved under OUT, `SAGUARO_GLM_VMM_DEBUG=1`, `api_key` dropped, `args` kept.

## N1 (NIT) — FIXED, commit `a90f1fc8b`

**Finding:** the evidence file's "refused / sync / hip lines" section (`:204`) could never print `(none)`:
the pipeline's exit status is `tail`'s (always 0), so `|| echo "(none)"` was dead and an empty match
rendered as a blank section — ambiguity for the manager reading evidence of a hung start.

**Changed:** the matches now land in a `local refused` variable (`grep -iE ... | tail -20`, cap unchanged)
and the section prints `(none)` when it is empty, else the lines. The sibling reservation-lines grep
(no pipe) was already correct and is untouched.

**Verified (CPU only):** `bash -n` clean; the fixed snippet re-run verbatim on three fake logs — no match
prints `(none)`; a log with `refused`/`hipDeviceSynchronize` lines prints them; 30 matches still cap at
`tail -20` (20 lines).

## N2 (NIT, report accuracy) — FIXED, commit `4ec4525cd`

**Finding:** `REPORT-k4c-glm-hip-card.md` overstated one case and mis-stated two: a failed
`sudo -n systemctl stop saguaro` (`:258`) exits under `set -e` with systemctl's OWN rc, not 2 (the
fail-closed BEHAVIOUR does hold — the trap removes the claim, production was never touched); and the
section-3 table's "rc 2 / rc 1" for the missing-file cases is wrong — both are rc 2, and a dry-run on a
missing exe only warns and continues (rc 0).

**Changed:** two wording corrections in `REPORT-k4c-glm-hip-card.md` — §2 now says a missing `CFG`/exe
fails closed (rc 2, the named message) before the card is touched, while a failed service stop exits with
systemctl's own rc but still fails closed (trap removes the `CLAIM`, production untouched); the §3 table
row now reads: missing `CFG` / `FIXED_EXE` / `BETA_EXE` (real mode) fail closed, rc 2 each with the named
message, nothing claimed, nothing started — and a dry-run on a missing exe only warns and continues, rc 0.

**Verified (CPU only, reproduced):** missing `CFG` → rc 2 `CFG '...' is not readable`; missing
`FIXED_EXE` → rc 2; missing `BETA_EXE` → rc 2 (each exits before the claim, `OUT` never created, `git
status` clean afterwards); dry-run on missing exes → rc 0 with the warnings.

## N3 (NIT) — NOT DONE, and why

**Finding:** no test module exercises the tool's logic (`write_cfg`'s surgery, the fail-closed paths,
`cleanup`); only the `bash -n` sweep at `tools/test_card_tools.py:88-91` (which globs
`tools/card_tests/*.sh`, so it does cover the new script's syntax) covers it. The review marks N3
**optional** and "at the manager's discretion" — a merge needs M1 only — and notes that today the
`--dry-run` re-run IS the executable check, which with M1 fixed becomes literally true.

**Why not done here:** the brief runs ONLY the test modules the plan names, and `PLAN-k4c-glm-hip-card.md`
names none (the review and the original report both note this, and the original report followed the same
reading: "the plan names no test module, and the brief runs only plan-named modules, so no test was
executed"). A test module committed by this run could therefore never be run or verified here, and an
unrun test on a branch that is "mergeable as-is" is a liability — a module that fails on its first manager
run is worse than no module. The behaviours N3 would cover were each reproduced manually instead (results
under M1/N1/N2 above and the checklist below), so the knowledge is captured even though the module is not.

**Spec left for the manager** (house pattern, e.g. `tools/test_k4c_glm_start_batch.py`, CPU-only,
`unittest`, driven by `subprocess` against the real script from the repo root, temp dirs under `scratch/`
which is gitignored — never `/tmp`):
1. `--dry-run` with a config that HAS a `*_SLOT_DIR` and a `--session-dir` arg: assert the copy's `exe`,
   `port`, `log` moved, the slot dir and the arg's value moved under OUT, `SAGUARO_GLM_VMM_DEBUG=1` added,
   `api_key` dropped, other `args` kept (the review's §3 dry-run assertions).
2. `--dry-run` with a config that has NO slot dir: assert `SAGUARO_GLM_SLOT_DIR` added under OUT.
3. Real mode, missing `CFG` / `FIXED_EXE` / `BETA_EXE`: rc 2 each with the named message, `OUT` not
   created, nothing claimed.
4. `--dry-run` on missing exes: rc 0, warnings only.
5. M1 regression: bind an ephemeral port in the test process, run `--dry-run` with `PORT=` it, assert rc 0
   and that the test process (the port's holder) is still alive — pre-fix, `cleanup`'s sweep killed it.

## Checks run in this fix run (CPU only, all inside the worktree)

| check | result |
|---|---|
| `bash -n` on `k4c_glm_start_batch.sh` (after M1, after N1, and on the final committed state) and on `health.sh` | clean |
| dry-run with a LIVE dummy listener on `PORT=49152` (M1 proof) | rc 0; listener survived the trap; surgery re-asserted |
| dry-run on the final committed state, config WITHOUT a slot dir (`PORT=49154`) | rc 0; `SAGUARO_GLM_SLOT_DIR` added under OUT, `api_key` dropped, `VMM_DEBUG=1` |
| N1 snippet on three fake logs | `(none)` on empty; matches print; 30 matches cap at 20 |
| missing `CFG` / `FIXED_EXE` / `BETA_EXE` (real mode) | rc 2 / rc 2 / rc 2, named messages, `OUT` never created, `git status` clean after |
| dry-run on missing exes | rc 0, warnings only |

No GPU, no engine, no server, no CUDA/HIP binary, nothing outside the worktree read, listed or written;
every temp file and command output is under `scratch/fix-k4c/` (gitignored). No test module was run — the
plan names none (N3). No `serve/qfn_engine.py` change, so nothing is owed to
`tools/saguaro/extract_qfn_engine.py`.

## GPU / card work left to the manager (the plan's steps, unchanged, in order — none run here)

1. Build the k4b tip `efa9adb74` `saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c` (stock cmake
   flags as `/opt/llm/saguaro-beta` uses; `nice`).
2. The CUDA GLM build from the same tip.
3. The batch itself via `tools/card_tests/k4c_glm_start_batch.sh` — **M1's fix has now landed**, so the
   `--dry-run` pre-check is side-effect-free as documented; run `--dry-run` first, then the real batch
   (confirm the `BETA_EXE` path and `PYTHON=` per `REPORT-k4c-glm-hip-card.md` §5 first).
4. `tools/check_hip_compat.py` and `tools/check_pre75.py` on the k4b checkout.
5. Fill `REPORT-k4c-glm-hip-card.md` §6's table from `OUT/summary.txt` and the two dmesg files.
6. (Optional, the review's discretion) N3's test module per the spec above.

## Commits

- `64db90c15` — M1: the dry-run no longer sweeps the port.
- `a90f1fc8b` — N1: the evidence grep's `(none)` works again.
- `4ec4525cd` — N2: the report's two rc corrections.
- this report (force-added past the ambient `FIX-REPORT.md` exclude, the house way).

No Co-Authored-By / Claude-Session / Assisted-by lines on any commit; no `git add -A`; every command used
relative paths inside the worktree.