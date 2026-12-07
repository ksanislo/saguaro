# FIX-REPORT — the re-review's findings fixed on `saguaro/q1-k4c-glm-hip-card`

Scope: the review's verdict was FIX-FIRST on one MEDIUM (M1-new: the EXIT trap's `cleanup` is
`set -e`-fragile) plus three nits/observations (N1-new, N2-new, N3-new). Per the brief, every FIX-FIRST
finding and every cheap nit is fixed and committed here — one commit per fix; N3-new is an observation the
review itself rates "unlikely to matter" and is NOT changed — the reason is under N3-new below. The
previous round's findings (M1/N1/N2) were all verified fixed by the review and are untouched; N3 (no test
module) stays deferred, reasons and spec carried under "Carried". Nothing GPU was run; the card work stays
the manager's and is listed at the end — the review's M1-new caveat on the real run is now REMOVED (the
guards landed). This file supersedes the previous round's FIX-REPORT (kept in git history at `59f087e22`);
the rc-1-for-unset-var fact the review noted at the old FIX-REPORT:55-57 is recorded under N1-new here.

## M1-new (MEDIUM, FIX-FIRST) — FIXED, commit `69e4f5c3e`

**Finding:** `cleanup` ran three commands that can fail, each in a position where `set -e` aborts the rest
of the trap: the `:83` kill of `SRV_PID` (fails "no such process" when the server is already dead — the
batch's most likely failure mode, Ctrl-C: SIGINT reaches the nohup'd server too, so the trap used to abort
there and skip the port sweep, the `sudo -n systemctl start saguaro` restart AND the CLAIM removal,
leaving a stale claim that blocks every other agent indefinitely and production down), the `:84` sweep's
kill (a port holder that dies between the `ss`/`lsof` listing and the kill), and the `:85` sudo
(credential expired over the batch's ~55 min worst case, or a systemctl error — sudo is the last command
of its `&&` chain, so not exempt). The abort was silent, contradicting the tool's own promises (header
:36, REPORT §2, the unattended-safety claim).

**Changed:** `|| true` on each of the three (the idiom's in-repo precedent: `:212-213` and the trailing
`true` at `:89`); `:85` stays before the claim removal, so a failed restart still unclaims, exactly as
the review asked. No other line touched — the real-run intent is unchanged: the sweep, the restart and
the unclaim all still run when they should, they just can no longer be skipped by an earlier failure.

**Verified (CPU only, in-worktree, artifacts under `scratch/fix-k4c-r2/`):** `bash -n` clean; the
`cleanup`+`port_pids` pair extracted VERBATIM from the committed script into a harness and run under
each failure mode, with a guaranteed-dead pid (999999999 — `kill` on it fails rc 1 without any process
being touchable) and `port_pids` overridden so no live port is ever swept:

| harness run | shape | result |
|---|---|---|
| C (control) | the OLD unguarded `:83` line, dead pid | trap ABORTS: rc 1, the sentinel after it never prints — proves the dead pid fails `kill` and the guards are what fix it |
| R1 | fixed `:83`+`:84` with a dead `SRV_PID` and a dead sweep pid | reaches the end, rc 0, the claim removed from a fake STATUS, the other agents' lines kept in order, no temp left |
| R2 | fixed `:85` with a FAILING restart (a fake `sudo` exiting 1 on PATH — no real `sudo`/`systemctl` ever runs) | reaches the end, rc 0, and the claim is STILL removed (the review's "a failed restart still unclaims") |
| R3 | the literal dry-run shape with a dead `SRV_PID` (the check the review requested, N3-spec case 5 style) | rc 0, end reached, STATUS untouched (the `DRY` guards still hold) |

The real script's `--dry-run` re-run: rc 0, the two missing-exe warnings, and the config surgery
re-asserted in python (`exe`/`port`/`log` moved, `SAGUARO_GLM_SLOT_DIR` added under OUT,
`SAGUARO_GLM_VMM_DEBUG=1`, `api_key` dropped). The M1 harness was re-run again after the N2-new edit
(see below) — all modes still pass.

## N1-new (nit, wording) — FIXED, commit `83d11f896`

**Finding:** REPORT §2 said a missing `CFG`/exe fails closed "rc 2" — true only when the variable is set
to an absent file; when the env var is unset entirely, bash's `${CFG:?}`/`${FIXED_EXE:?}` (`:50-51`)
exits rc 1 before those checks. Both fail closed with the named message before the claim and `OUT` —
safety holds; only the rc claim was incomplete.

**Changed:** one clause in `REPORT-k4c-glm-hip-card.md` §2: rc 2 for the set-but-absent file, "or rc 1
with the same named message when the variable is unset entirely, which the `${CFG:?}`/`${FIXED_EXE:?}`
guards catch first; both fail closed before the claim and `OUT`". The same sentence now also notes the
M1-new guards, so the trap promise the report states is the hardened behaviour. The old FIX-REPORT's
rc-2 statement (the review's other citation) is superseded by this file — the fact is recorded here.

**Verified (CPU only):** re-reproduced this round: unset `FIXED_EXE` (real mode) → rc 1 with
`FIXED_EXE: the k4b-branch build of saguaro-glm (full path)`, the default `OUT` never created, nothing
claimed (`scratch/fix-k4c-r2/unset-run.err`).

## N2-new (nit, edge) — FIXED, commit `91f5df465`

**Finding:** the CLAIM-removal `grep -vxF ... && cat ... && rm` chain (trap `:86-88`, main body `:277`)
no-oped when our CLAIM was the ONLY line in `/tmp/gpu-status`: `grep -v` outputs nothing and exits 1, the
`&&` chain skips, the claim stays — and the trap does not retry either, because the main body had already
set `CLAIM_LINE=""`. A stale claim is exactly the failure mode M1-new worried about, at lower
probability.

**Changed:** both sites now capture grep's rc (`|| grc=$?`) and copy the filtered temp back for rc 0
(claim among other lines — unchanged behaviour) AND rc 1 (our claim was the only line → the temp is
empty → the file truncates to empty, which is correct: every line matched our claim under `-xF`); an
rc ≥ 2 (a real grep error) leaves the shared file untouched. The temp is `rm -f`'d unconditionally,
which also fixes the old chain leaving a stale `$STATUS.k4c.$$` behind on a grep error. The
filtered-temp form is KEPT — the review notes the house `claim.sh:9` `;` form would truncate the whole
file in the only-line case, so the tool's form is the safer of the two; this change only adds the rc
tolerance the review suggested.

**Verified (CPU only):** `bash -n` clean; the trap block and the main-body lines each extracted VERBATIM
and run against fake STATUS files (the review's N1-style snippet method): our claim the only line → the
file ends 0 bytes (previously the claim stayed); claim among others → the others survive in order; no
line of ours → the file is unchanged; `CLAIM_LINE` empty → the guard skips, unchanged; no temp left in
any case. The M1-new harness re-run against the edited `cleanup`: R1/R2/R3 still reach the end rc 0 with
the claim removed, the old-shape control still aborts rc 1. The real `--dry-run`: rc 0.

## N3-new (observation) — NOT DONE, and why

**Finding:** two edges, both rated non-blocking by the review: (a) the PASS gate's answer match is the
substring test `*"$ASK_WANT"*` (`:184`), so an answer of "1391"/"3910" would count as OK; (b) the gate
passes vacuously if `N_FIXED=0` (`0 = 0`).

**Why not changed:** (a) tightening the match (word-boundary or stripped-equality) trades the review's
unlikely false-positive for a real false-NEGATIVE risk on the manager's actual run: a thinking model
reaching "391." or "The answer is 391" within `ASK_MAX_TOKENS=64` would be marked BAD and fail a batch
that is actually fine — and this tool has never had a real run to calibrate against, so changing its
gate semantics before the card run is the riskier direction. The review itself says a false positive is
unlikely given the question demands just the number. (b) `N_FIXED=0` is a manager knob mis-set, not a
code path the plan uses (the plan fixes 10 fixed + 2 control); guarding an unused misconfiguration is
scope creep on a tool the manager runs as documented. Both stay as the review left them: observations.
If the manager wants (a) after seeing a real run's answers, a stripped-equality check on the first
whitespace-delimited token is a one-line change.

## Carried (previous N3, no test module) — still deferred, reasons and spec stand

Unchanged from the previous round: the plan names no test module, this brief runs only plan-named
modules, so a module committed here could never be run or verified, and an unrun test on a
mergeable-as-is branch is a liability. The house syntax sweep covers the new script
(`tools/test_card_tools.py:88-91` globs `tools/card_tests/*.sh` with `bash -n`). The manager's spec is
the previous FIX-REPORT's five cases (in git history at `59f087e22`, FIX-REPORT.md:75-86) PLUS this
round's, all of which already exist as runnable harness code under `scratch/fix-k4c-r2/`
(`harness.sh` C/R1/R2/R3 for the trap's failure modes, `n2_harness.sh` N2a-N2d/M2a-M2c for the claim
removal) — a future module can lift them directly.

## Checks run in this fix run (CPU only, all inside the worktree)

| check | result |
|---|---|
| `bash -n` on `k4c_glm_start_batch.sh` (after each edit and on the final committed state) and `health.sh` | clean |
| M1-new harness: `cleanup` extracted verbatim, dead pid 999999999, `port_pids` overridden (no live port swept) | C (old shape) aborts rc 1; R1/R2/R3 (fixed) reach the end rc 0, claim removed, others kept, no temp; R2's failing sudo is a fake on PATH — no real sudo/systemctl runs |
| The review's requested check: dry-run shape with a dead `SRV_PID` | R3: rc 0, end reached, STATUS untouched |
| N2-new: trap block + main-body lines extracted verbatim, 7 fake-STATUS cases | only-line → 0 bytes; claim+others → others kept; no-claim → unchanged; empty `CLAIM_LINE` → guard skips; no temp anywhere |
| unset `FIXED_EXE` (real mode) | rc 1, named message, OUT never created, nothing claimed |
| real `--dry-run` after each script edit | rc 0, warnings only, surgery re-asserted in python |

No GPU, no engine, no server, no CUDA/HIP binary, no test module run (the plan names none); no
`sudo`, `systemctl` or `dmesg` executed (the restart test uses a fake `sudo` on PATH); nothing outside
the worktree read, listed or written; every temp file and command output is under `scratch/fix-k4c-r2/`
(gitignored). No `serve/qfn_engine.py` change, so nothing is owed to `tools/saguaro/extract_qfn_engine.py`.

## The card work left to the manager (the plan's steps, in order — none run here)

1. Build the k4b tip `efa9adb74` `saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c` (stock cmake
   flags as `/opt/llm/saguaro-beta` uses; `nice`). First real gfx1201 pass of the changed block.
2. The CUDA GLM build from the same tip.
3. The batch via `tools/card_tests/k4c_glm_start_batch.sh` — `--dry-run` first, then the real run
   (confirm the `BETA_EXE` path, the config's `gpu` list and `PYTHON=` per `REPORT-k4c-glm-hip-card.md`
   §5 first). **The review's M1-new caveat is removed:** with the `|| true` guards landed, an interrupted
   real run's trap now completes — the CLAIM is removed and `saguaro` is restarted even when a cleanup
   step fails — so there is no longer a known path that leaves a stale claim or production down by
   itself. (The manual fallback, if anything ever looks wrong anyway: remove the claim line from
   `/tmp/gpu-status` and `sudo -n systemctl start saguaro`.)
4. `tools/check_hip_compat.py` and `tools/check_pre75.py` on the k4b checkout.
5. Fill `REPORT-k4c-glm-hip-card.md` §6's table from `OUT/summary.txt` + the two dmesg files; attach the
   evidence files of any non-OK start.
6. (Optional, the manager's discretion) a test module per the carried spec above.

## Commits

- `69e4f5c3e` — M1-new: the EXIT trap's `cleanup` no longer aborts under `set -e` (`|| true` on the three
  fallible commands; `:85` kept before the claim removal).
- `91f5df465` — N2-new: the CLAIM removal tolerates grep's rc 1 (both sites; rc ≥ 2 still leaves the
  shared file untouched; the temp is always cleaned up).
- `83d11f896` — N1-new: the report's fail-closed rc claim completed (rc 1 for an unset var, via
  `${CFG:?}`/`${FIXED_EXE:?}`), plus the M1-new guards noted beside the trap promise.
- this report (force-added past the ambient `FIX-REPORT.md` exclude, the house way).

No Co-Authored-By / Claude-Session / Assisted-by lines on any commit; no `git add -A`; every command used
relative paths inside the worktree.