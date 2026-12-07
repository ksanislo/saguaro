# REVIEW-RESULT — k4c re-review after the second FIX-REPORT: MERGE

Verdict: **MERGE** — no blocking findings. Every finding of the previous two rounds is verified fixed at
HEAD `36eb4c794` with independent reproductions below; the remaining items are the documented
non-blocking observations both prior reviews and the FIX-REPORT already rate as such (accepted, with
reasons on file). The diff `22a0c55..HEAD` is the prepared batch tool + three docs — no runtime code —
so nothing else in the tree is affected. GPU/card work stays the manager's and is listed at the end;
the last round's M1-new caveat on the real run is REMOVED (the guards landed and are verified here).

Reviewed: `git diff 22a0c5500f506d25d4e49df4f2431370334f78e5..HEAD` (HEAD `36eb4c794`) against
`PLAN-k4c-glm-hip-card.md`, `REPORT-k4c-glm-hip-card.md`, `FIX-REPORT.md` (the second). The four files:
the tool (`tools/card_tests/k4c_glm_start_batch.sh`, 305 lines, 100755), the report, this file's
predecessor (replaced here), `FIX-REPORT.md`. Since the last review (`c337f43fd`): `69e4f5c3e` (M1-new),
`91f5df465` (N2-new), `83d11f896` (N1-new), `36eb4c794` (FIX-REPORT) — each commit's diff matches its
description exactly (3 script lines / 8+2 script lines / 6+3 report lines; stats verified).

## The previous round's findings — all verified fixed, independently reproduced

- **M1-new (MEDIUM, the EXIT trap aborts under `set -e`, skipping the CLAIM removal and/or the
  restart): FIXED, `69e4f5c3e`.** `|| true` on all three fallible cleanup commands
  (`k4c_glm_start_batch.sh:83` the `SRV_PID` kill, `:84` the sweep's kills, `:85` the sudo), `:85` kept
  before the claim removal so a failed restart still unclaims, trailing `true` at `:92`. Independently
  reproduced with my own harness (`cleanup` + `port_pids` extracted verbatim from HEAD, lines 82-98;
  artifacts `scratch/review-k4c-r3/`): dead `SRV_PID` (999999999) + dead sweep pid (`port_pids`
  overridden, no live port swept) + a FAILING fake `sudo` on PATH (exit 1 — no real sudo/systemctl
  runs) → the trap reaches the end, rc 0, the CLAIM removed from a fake STATUS with another agent's
  line kept in order, no temp left. Control reproducing the OLD unguarded `:83` shape: rc 1 and the
  sentinel after it never prints — proving the dead pid fails `kill` and the guards are what fix it.
  The dry-run shape with a dead `SRV_PID`: rc 0, STATUS untouched (the `DRY` guards at `:84`/`:85`/`:86`
  hold).
- **N2-new (NIT, the CLAIM-removal no-ops when our claim is the only line): FIXED, `91f5df465`.** Both
  sites (trap `:86-91`, main body `:280-283`) capture grep's rc (`|| grc=$?`), copy the filtered temp
  back for rc ≤ 1 (rc 1 = our claim was the only line → the temp is empty → the file truncates to
  empty, correct under `-xF`), leave the shared file untouched for rc ≥ 2 (a real grep error), and
  `rm -f` the temp unconditionally. Independently reproduced — the two blocks extracted verbatim from
  HEAD, 10 cases, all PASS: only-line → file ends 0 bytes (the stale-claim case the finding was about);
  claim+others → others kept in order; no line of ours → unchanged; empty `CLAIM_LINE` → the trap's
  guard skips and the main body's grep is safe; empty file → empty. Plus the grep-error path (STATUS
  chmod 000, running as uid 1000): grep rc 2 → shared file untouched, temp removed, no abort. The
  house `tools/ik2/claim.sh:11` `;`-form comparison in the FIX-REPORT stands as documented.
- **N1-new (NIT, the report's fail-closed rc claim incomplete): FIXED, `83d11f896`.**
  `REPORT-k4c-glm-hip-card.md:54-59` now states both paths. Reproduced: missing `CFG`/`FIXED_EXE`/
  `BETA_EXE` (var set, file absent) → rc 2 each with the named message (`:69`/`:71`/`:72`); unset
  `FIXED_EXE` → rc 1 via `${FIXED_EXE:?}` (`:51`) with the same named message; in every case `OUT` was
  never created (no out dirs on disk) and `git status` stayed clean — all exits land before the mkdir
  (`:78`) and the claim (`:255-261`).
- **N3-new (substring answer gate `*391*`, `N_FIXED=0` vacuous pass): NOT CHANGED — accepted.** The
  coder's reasons (`FIX-REPORT.md:88-103`) are sound and match the previous review's own rating:
  tightening the gate (`:187`) trades an unlikely false-positive for a false-NEGATIVE on an
  uncalibrated real run, and `N_FIXED=0` is a knob mis-set the plan does not use. Both stay as
  observations; the one-line stripped-equality fix is on record if a real run's answers ever justify it.
- **Carried N3 (no test module): deferred — accepted.** The plan names no test module and this brief
  runs only plan-named ones; the house syntax sweep covers the new script (`tools/test_card_tools.py:88-89`
  globs `tools/card_tests/*.sh` with `bash -n`); the spec plus runnable harness code exist under
  `scratch/fix-k4c-r2/` (`harness.sh` C/R1/R2/R3, `n2_harness.sh` — both present in the worktree) for a
  future module to lift.

## New verifications this round (CPU only, in-worktree, artifacts under `scratch/review-k4c-r3/`)

| check | result |
|---|---|
| `bash -n` on the tool + `health.sh` | clean |
| `--dry-run`, config WITH a slot dir + a `--session-dir` arg + a fake `api_key` | rc 0; surgery asserted in python: `exe`/`port`/`log` moved, the arg's value AND `SAGUARO_GLM_SLOT_DIR` moved under OUT, `OTHER_VAR`/`gpu`/`model_name` kept, `SAGUARO_GLM_VMM_DEBUG=1` added, `api_key` dropped (both arms) |
| `--dry-run`, config WITHOUT a slot dir | rc 0; `SAGUARO_GLM_SLOT_DIR` added under OUT — asserted |
| `--dry-run` with missing exes | rc 0, the two warnings (`:74-75`) |
| missing `CFG` / `FIXED_EXE` / `BETA_EXE` (real mode, vars set to absent paths) | rc 2 / rc 2 / rc 2, named messages, no OUT created, `git status` clean |
| unset `FIXED_EXE` var (real mode) | rc 1, the `${FIXED_EXE:?}` named message at `:51` |
| M1 regression: live TCP listener on `PORT=49173`, then `--dry-run` | rc 0; listener SURVIVED the trap |
| M1-new harness (verbatim `cleanup`, dead pids, fake failing sudo) + old-shape control | fixed: rc 0, claim removed, others kept, no temp; control: rc 1, sentinel never prints |
| N2-new harness (verbatim both sites) + grep-error + exit-status checks | 10/10 PASS; chmod-000 STATUS untouched via the rc-2 path; `exit 1` survives the EXIT trap → the FAIL gate's rc holds for the manager |
| the evidence flow's interface | the engine's stderr — where `glm_multi.cu:219` prints the VMM_DEBUG reservation lines — is redirected to the config's `log` file (`serve/qfn_engine.py:601`, `:943`, `:981`), so the per-start evidence grep (`:205`) and the `nres` count (`:168`) target the file the lines actually land in |

## Checklist coverage (the brief's items)

- **Correctness:** re-verified end to end: the fail-closed order (env `:50-52` → files `:69-76` →
  mkdir/trap `:78-99` → claim `:255-261` → stop `:263`), the ready loop (`health.sh:21-33` —
  `ready`/`loading`/`failed`, the dead-process `kill -0` at `:163`), the port-wait before each start (a
  held port records HUNG-port instead of a false OK, `:145-153`), the per-start kill+wait+sweep
  (`:215-222`), the dmesg `n/a` path (`:133`), the evidence block (`:201-214` — `(none)` prints
  correctly at both `:205` and `:209`), the PASS/FAIL gate (`:297-305`, rc verified above), and the
  dry-run's exit (`:252`) strictly before any wait/claim/stop — so a dry-run touches nothing outside
  the worktree (code path + the listener test; `/tmp/gpu-status` itself is outside my worktree and was
  not read).
- **Feature OFF unchanged:** the diff adds only the tool + three docs; no runtime/source file changes,
  so every existing path is byte-identical by construction. The tool is wired into nothing — the only
  references to it in the repo are its own header comments (grep-verified).
- **Generated file:** `serve/qfn_engine.py` untouched (diff stat: 4 files, none under `serve/` or
  `engines/`); nothing owed to `tools/saguaro/extract_qfn_engine.py`. `serve/server.py` untouched too —
  the tool drives it via its documented CLI (`--config` `serve/server.py:11523`, `--port` `:11534`;
  the config keys the surgery writes are the ones the server reads: `exe` `:35`/`:2890`, `args` `:112`,
  `env` `:3365`, `log` `:11105`/`:11118`, `api_key` `:8330`).
- **Locks/threads/stdout:** single-threaded, no locks, no nested acquire anywhere; the only background
  process is the server under test and its stdout/stderr go to `OUT/serve.log` (`:154`), never the
  script's — no line interleaving; the summary is `tee`'d (`:295`); evidence is single-redirect blocks
  (`:202-212`). The claim file's grep-then-copy has the same inherent window as the house pattern
  (`tools/ik2/claim.sh:11`), and the wait loop (`:255-258`, verbatim `claim.sh:7` modulo the echo)
  keeps other agents out of the claimed window.
- **Tests that exercise the change:** none run — the plan names no test module (the coder's and my
  reading agree); the dry-run IS the executable check and is side-effect-free (verified above); the
  house `bash -n` sweep covers the syntax. N3's module stays optional with its spec carried.
- **Paths outside the repo:** the tool's outside paths are the plan's own design — `/tmp/gpu-status`
  claim (plan line 6; the house `claim.sh` pattern), the beta config/exe under `/opt/llm/saguaro-beta`
  (plan lines 5, 8) read only, the `PYTHON` venv probes (`:59-60`, `[ -x ]` only, bypassed by setting
  `PYTHON=`). The dry-run touches none of them. My own checks stayed inside the worktree (artifacts
  `scratch/review-k4c-r3/`, gitignored per `.gitignore:22`).
- **Secrets:** none in the diff (scanned). The config copy pops `api_key` (`:124`) — asserted dropped in
  both dry-run variants; the only `api_key` mentions are that pop and the docs. My fake config carried
  a fake key that never left `scratch/`.
- **Report/FIX-REPORT citations re-verified from git (all true):** merge-base with k4b `903ab2c9e`; k4b
  tip `efa9adb74`; `kGlmVmmGrantChunkGranules = 32` (`src/core/glm_memory.hpp:433`),
  `glm_vmm_grant_plan` (`:447`), used per grow span (`src/core/glm_multi.cu:283`);
  `SAGUARO_GLM_VMM_DEBUG` getenv (`glm_multi.cu:197`) + the reservation line (`:219`);
  `check_vmm_grant_plan` (`tests/glm_memory_test.cpp:226`, called `:342`); commits `fdd06d940`,
  `39412f6f4`, `c85064220` present; k4b's diff touches no `serve/`/`engines/` file (the serve/exe
  pairing claim holds); the engine's `SAGUARO_GLM_SLOT_DIR` (`src/program/generate.cpp:1558` on k4b);
  no attribution lines on any commit in the range (trailers + message scan); no `git add -A` (each
  commit's stat matches its message). Plan conformance: port 8097 (`:53`), 10 fixed + 2 control
  (`:55-56`), 240 s ready timeout (`:54` → 48×5 s at `:158`), the 17x23 question expecting 391
  (`:63-64`), `VMM_DEBUG=1` (`:122`), claim → stop → starts → dmesg → restart → unclaim in the plan's
  order (`:255-285`).

## Remaining observations (non-blocking, all documented — no action required to merge)

- N3-new's two edges (`FIX-REPORT.md:88-103`): the substring gate and the `N_FIXED=0` vacuous pass —
  accepted as reasoned; the fix is on record for after a calibrated real run.
- The `BETA_EXE` default is a guess the manager confirms before the run (`REPORT:148-150` §7.1) — a
  wrong path fails the batch closed (rc 2), verified above.
- The wait loop (`:255-258`) waits on OTHER agents' stale claim lines indefinitely — inherent to the
  house pattern; this tool no longer creates its own (M1-new + N2-new verified).
- The optional test module (spec + harness code at `scratch/fix-k4c-r2/`).

## The card work left to the manager (the plan's steps, in order — none run here)

1. Build the k4b tip `efa9adb74` `saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c` (stock
   cmake flags as `/opt/llm/saguaro-beta` uses; `nice`). First real gfx1201 pass of the changed block.
2. The CUDA GLM build from the same tip.
3. The batch via `tools/card_tests/k4c_glm_start_batch.sh` — `--dry-run` first, then the real run
   (confirm the `BETA_EXE` path, the config's `gpu` list and `PYTHON=` per `REPORT-k4c-glm-hip-card.md`
   §5 first). **The previous round's M1-new caveat is REMOVED:** with the `|| true` guards landed and
   verified, an interrupted real run's trap completes — the CLAIM is removed and `saguaro` is restarted
   even when a cleanup step fails. (Manual fallback if anything ever looks wrong anyway: remove the
   claim line from `/tmp/gpu-status` and `sudo -n systemctl start saguaro`.)
4. `tools/check_hip_compat.py` and `tools/check_pre75.py` on the k4b checkout.
5. Fill `REPORT-k4c-glm-hip-card.md` §6's table from `OUT/summary.txt` + the two dmesg files; attach
   the evidence files of any non-OK start.
6. (Optional) a test module per the carried spec.

No attribution lines anywhere; `serve/qfn_engine.py` untouched; this review edited nothing but this
file. No GPU, no engine, no server, no CUDA/HIP binary run; no `sudo`, `systemctl` or `dmesg` executed
(the harness's sudo is a fake on PATH); no test module run (the plan names none); nothing outside the
worktree read, listed or written.