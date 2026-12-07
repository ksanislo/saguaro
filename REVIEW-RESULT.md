# REVIEW-RESULT — k4c re-review after the FIX-REPORT: FIX-FIRST on one new MEDIUM

Verdict: **FIX-FIRST** — one MEDIUM (M1-new: the EXIT trap's `cleanup` is `set -e`-fragile; a failed
`kill`/`sudo` aborts the rest of it, silently skipping the CLAIM removal and/or the production restart),
three nits/observations. The previous round's findings are all verified fixed (M1/MEDIUM, N1/NIT, N2/NIT —
with reproductions below) and N3's deferral is documented and accepted. The diff `22a0c55..HEAD` is the
prepared batch tool + docs only — no runtime code — so nothing else in the tree is affected. GPU/card work
stays the manager's and is listed at the end, now with an M1-new caveat on the real run.

Reviewed: `git diff 22a0c5500f506d25d4e49df4f2431370334f78e5..HEAD` (HEAD `59f087e22`) against
`PLAN-k4c-glm-hip-card.md`, `REPORT-k4c-glm-hip-card.md`, `FIX-REPORT.md`. The four files: the tool
(`tools/card_tests/k4c_glm_start_batch.sh`, 299 lines, 100755), the report, this file's predecessor (the
last round's REVIEW-RESULT, replaced here), and `FIX-REPORT.md`. Since the last review (9729f675f):
`64db90c15` (M1), `a90f1fc8b` (N1), `4ec4525cd` (N2), `59f087e22` (FIX-REPORT) — the diff of those three
fix commits matches their descriptions exactly (one line in the script for M1, the evidence block for N1,
two wording corrections for N2).

## The previous round's findings — all verified fixed

- **M1 (MEDIUM, dry-run killed the port's listener): FIXED, `64db90c15`.** `cleanup`'s port sweep is now
  `if [ "$DRY" = 0 ]; then ... fi` (`k4c_glm_start_batch.sh:84`), matching the guard style beside it.
  Reproduced CPU-only: a live dummy TCP listener bound to `PORT=49158`, `--dry-run` → rc 0 and the
  listener survived the trap (`kill -0` after the run). Real-run behaviour unchanged (the sweep still runs
  when `DRY=0`). NOTE: the sweep's `kill` failure mode is the new M1-new below — the guard fixed the
  dry-run side-effect, not the trap's `set -e` fragility.
- **N1 (NIT, the evidence `(none)` was dead behind `tail`): FIXED, `a90f1fc8b`.** The matches land in a
  `local refused` variable and the section prints `(none)` when empty, `tail -20` kept
  (`k4c_glm_start_batch.sh:204-206`). Reproduced: the snippet verbatim on three fake logs — empty log
  prints `(none)`; a `refused:`/`hipDeviceSynchronize` log prints its lines; 30 matches cap at 20.
- **N2 (NIT, report rc accuracy): FIXED, `4ec4525cd`.** `REPORT-k4c-glm-hip-card.md` §2 (:55-57) now says
  a failed service stop exits with systemctl's own rc but still fails closed (trap removes the CLAIM), and
  the §3 table (:77) reads rc 2 for all three missing-file cases + dry-run-on-missing-exe rc 0. All four
  reproduced: missing `CFG`/`FIXED_EXE`/`BETA_EXE` (var set, file absent) → rc 2 each with the named
  message, `OUT` never created, nothing claimed; dry-run on missing exes → rc 0 with the two warnings
  (`k4c_glm_start_batch.sh:69-76`, `:74-75`). See N1-new for the one rc nuance still open (unset var).
- **N3 (NIT, no test module): NOT DONE — deferral accepted.** The plan names no test module and this
  brief runs only plan-named ones, so a module committed here could never be run; the FIX-REPORT documents
  the reasons and leaves a ready 5-case spec (`FIX-REPORT.md:75-86`, incl. an M1 regression case). The
  house syntax sweep covers the new script: `tools/test_card_tools.py:88-91` globs
  `tools/card_tests/*.sh` with `bash -n`. Optional, manager's discretion — unchanged from last round.

## M1-new (MEDIUM) — the EXIT trap aborts under `set -e`, skipping the CLAIM removal and/or the restart

`cleanup` (`k4c_glm_start_batch.sh:82-90`, trap at `:96`) runs three commands that can fail, each in a
position where `set -e` aborts the rest of the trap:

1. `:83` `[ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null` — `kill` fails (rc 1, "no such process") when
   the server is already dead; `kill` is the command following the final `&&`, so it is NOT exempt from
   `set -e`, and the trap aborts: the sweep (`:84`), `sudo -n systemctl start saguaro` (`:85`) and the
   CLAIM removal (`:86-88`) are all skipped.
2. `:84` the sweep's `kill "$p"` — a port holder that dies between the `ss`/`lsof` listing and the kill
   fails the same way, aborting `:85-88`.
3. `:85` `sudo -n systemctl start saguaro` — if `sudo -n` fails (credential expired: the batch's worst
   case is ~12 starts × 240 s ready + settle ≈ 55 min, far past sudo's default timeout; or systemctl
   errors), `sudo` is the last command of its `&&` chain → not exempt → the trap aborts before the CLAIM
   removal at `:86-88`.

**Demonstrated** (synthetic traps reproducing each line's exact shape, CPU-only, under
`scratch/review-k4c/`): T1 = `:83`'s line with a dead pid → the trap's next line never printed, rc 1;
T3 = `:85`'s shape with a failing command → same; T4 = `:84`'s for-loop with a dead pid → same. A control
(T2) confirms the EXIT trap DOES fire on SIGINT, so trap execution is not the issue — the mid-trap abort
is.

**Why it matters — the plausible trigger is the batch's most likely failure mode.** Ctrl-C (or any
group-directed SIGINT) mid-batch: the nohup'd server (`:151`) shares the script's process group (nohup
blocks SIGHUP only, not SIGINT), so it dies with the script; `SRV_PID` is set (cleared only at `:214`);
the trap's `:83` kill then fails → the CLAIM stays in `/tmp/gpu-status` and `saguaro` stays stopped.
The stale CLAIM is the worse half: the wait loop (`:252-255`, the `claim.sh` house pattern) makes every
other agent wait on it indefinitely, and nothing times it out. Same exposure on any mid-`run_start`
failure with the server already dead, and on sudo expiry + any failure (`:85` → no claim removal). This
contradicts the tool's own documented promises: script header `:36` ("An EXIT trap restarts production and
removes the CLAIM even on a failure or an interrupt"), `REPORT-k4c-glm-hip-card.md:54-55` (same), and
`:122-123` ("safe to leave running unattended within the claimed window"). The abort is silent (`kill`'s
stderr is suppressed; no message marks the skipped cleanup).

**Fix (trivial, real-run intent unchanged):** guard every fallible command in `cleanup` — `|| true` on the
`:83` kill, the `:84` sweep kills, and the `:85` sudo (and ideally keep `:85` before `:86-88` so a failed
restart still unclaims), or `set +e` as the first line of `cleanup`. In-repo precedent for the idiom: the
`|| true` on `:212-213` and the trailing `true` at `:89`. Add the FIX-REPORT's N3-spec case 5 style check:
a dry-run whose trap would hit a dead `SRV_PID` still reaches the end (rc as intended, no abort).

## Nits and observations (non-blocking)

- **N1-new (nit, wording):** `REPORT:55-57`/`FIX-REPORT:55-57` say a missing `CFG`/exe fails closed
  "rc 2". True when the var is set to an absent file (`:69-72`); when the env var is unset entirely, bash's
  `${CFG:?...}`/`${FIXED_EXE:?...}` (`:50-52`) exits **rc 1** before those checks (reproduced: unset
  `FIXED_EXE` → rc 1, "FIXED_EXE: the k4b-branch build ..."). Both fail closed with a named message before
  the claim and `OUT` — safety holds; only the rc claim is incomplete. One clause in the report suffices.
- **N2-new (nit, edge):** the CLAIM-removal `grep -vxF ... && cat ... && rm` (`:87` trap, `:277` main
  body): if our CLAIM is the ONLY line in `/tmp/gpu-status`, `grep -v` outputs nothing and exits 1, the
  `&&` chain no-ops, and the claim stays — while `:278` sets `CLAIM_LINE=""`, so the trap won't retry
  either. The house `tools/ik2/claim.sh:9` uses `;` and would truncate the whole shared file in that case,
  so the tool's form is the safer of the two; the shared file realistically carries other lines. Optional
  hardening: tolerate grep's rc 1 explicitly (e.g. `|| [ -s ... ]`-style) or write via a temp + `mv`.
- **N3-new (observation):** the PASS gate's answer match is a substring test `*"$ASK_WANT"*` (`:184`): an
  answer of "1391" or "3910" would count as OK. Given the question demands just the number and
  `ASK_MAX_TOKENS=64`, a false positive is unlikely; a word-boundary or stripped-equality check would be
  marginally stronger. The gate also passes vacuously if `N_FIXED=0` (`:294`, `0 = 0`) — a manager knob
  mis-set, not a code path the plan uses.
- **Carried (optional):** no test module exercises the tool (previous N3) — see above; the deferral and
  the spec stand.

## Checklist coverage (the brief's items)

- **Correctness:** the tool's logic re-verified below; the one MEDIUM is M1-new (trap abort). Everything
  else checked out: the ready loop's states (`health.sh:21-33` — `loading`/`failed`/`ready`, dead-process
  `kill -0` at `:160`), the port-wait before each start (`:142-150`, a held port records HUNG-port rather
  than a false OK), the fail-closed order (env `:50-52` → files `:69-76` → `mkdir`/trap `:78-96` → claim
  `:252-257` → stop `:260`), the dmesg helper's `n/a` path (`:128-133`), the evidence block (`:198-211`),
  the PASS/FAIL gate (`:291-299`), and the dry-run's exit (`:249`) strictly before any wait/claim/start —
  so a dry-run touches nothing outside the worktree (code-verified; `/tmp/gpu-status` itself is outside my
  worktree and was not read).
- **Feature OFF unchanged:** the diff adds only the tool + three docs; no runtime/source file changes, so
  every existing path is byte-identical. The tool is not wired into anything (only the docs reference it).
- **Generated file:** `serve/qfn_engine.py` untouched (diff stat: 4 files, none under `serve/` or
  `engines/`); nothing owed to `tools/saguaro/extract_qfn_engine.py`. `serve/server.py` untouched too —
  the tool drives it via its documented CLI (`--config` `serve/server.py:11523`, `--port` `:11534`).
- **Locks/threads/stdout:** single-threaded script, no locks; the only background process is the server
  under test, and its stdout/stderr go to `OUT/serve.log` (`:151`), never the script's stdout — no line
  interleaving; the summary is `tee`'d (`:289`); evidence files are single-redirect blocks (`:199-209`).
- **Tests that exercise the change:** none run (the plan names no test module — the coder's and my reading
  agree); the dry-run IS the executable check and is now side-effect-free (M1 verified); the syntax sweep
  `tools/test_card_tools.py:88-91` covers the new script's `bash -n`. N3's module stays optional.
- **Paths outside the repo:** the tool's outside paths are the plan's own design — `/tmp/gpu-status` claim
  (plan line 6; house pattern `tools/ik2/claim.sh:4-5`, wait loop verbatim modulo an echo, `:252-255`;
  removal compared at N2-new), the beta config/exe under `/opt/llm/saguaro-beta` (plan lines 5, 8) read
  only, the `PYTHON` venv probes (`:59-60`, `[ -x ]` only, and bypassed by setting `PYTHON=`). The dry-run
  touches none of them (above). My own checks stayed inside the worktree (artifacts `scratch/review-k4c/`,
  gitignored per `.gitignore:22`).
- **Secrets:** none in the diff. The config copy pops `api_key` (`:121`) — asserted dropped in my dry-run
  checks; the only `api_key` mentions are that pop and the docs. My fake configs carried a fake key that
  never left `scratch/`.
- **Report citations re-verified from git (all true):** merge-base with k4b `903ab2c9e`; k4b tip
  `efa9adb74`; `kGlmVmmGrantChunkGranules = 32` (`src/core/glm_memory.hpp:433`), `glm_vmm_grant_plan`
  (`:447`), used per grow span (`src/core/glm_multi.cu:283`); `SAGUARO_GLM_VMM_DEBUG` getenv
  (`glm_multi.cu:197`) + the reservation line (`:219`); `check_vmm_grant_plan`
  (`tests/glm_memory_test.cpp:226`, called `:342`); commits `fdd06d940`, `39412f6f4`, `c85064220` present;
  k4b's diff touches no `serve/`/`engines/` file (the serve/exe pairing claim holds). The surgery matches
  the server's interface (`exe` `serve/server.py:35`, `args` `:112`/`:3294`, `env` `:3365`, `log`
  `:11105`/`:11584`/`:11600`, `api_key` `:3762`/`:8330`) and the engine's `SAGUARO_GLM_SLOT_DIR`
  (`src/program/generate.cpp:1558` on k4b). Plan conformance: port 8097 (`:53`), 10 fixed + 2 control
  (`:55-56`), 240 s ready timeout (`:54`), the 17x23 question expecting 391 (`:63-64`), `VMM_DEBUG=1`
  (`:119`), claim → stop → starts → dmesg → restart → unclaim in the plan's order (`:252-277`).

## Checks run here (CPU only, in-worktree, artifacts under scratch/review-k4c/)

| check | result |
|---|---|
| `bash -n` on the tool + `health.sh` | clean |
| `--dry-run`, config WITH a slot dir + a `--session-dir` arg | rc 0; asserted in python: `exe`/`port`/`log` moved, slot dir AND the arg's value moved under OUT, `OTHER`/`gpu`/`model_name` kept, `SAGUARO_GLM_VMM_DEBUG=1` added, `api_key` dropped |
| `--dry-run`, config WITHOUT a slot dir | rc 0; `SAGUARO_GLM_SLOT_DIR` added under OUT — asserted |
| `--dry-run` with missing exes | rc 0, the two warnings (`:74-75`) |
| missing `CFG` / `FIXED_EXE` / `BETA_EXE` (real mode, vars set to absent files) | rc 2 / rc 2 / rc 2, named messages, `OUT` never created |
| unset `FIXED_EXE` var (real mode) | rc 1 via `${FIXED_EXE:?}` (`:51`) — fails closed before the claim; N1-new |
| M1 regression: live listener on `PORT=49158`, then `--dry-run` | rc 0; listener SURVIVED the trap |
| N1 snippet verbatim on three fake logs | `(none)` on empty; matches print; 30 matches cap at 20 |
| T1/T3/T4: synthetic traps reproducing `:83`/`:85`/`:84`'s shapes with a failing command | the trap's later lines never ran, rc 1 — M1-new proven |
| T2: SIGINT to a script with an EXIT trap | the trap ran (so the abort, not the firing, is M1-new) |

No GPU, no engine, no server, no CUDA/HIP binary; no test module run (the plan names none); nothing
outside the worktree read, listed or written; `git status` clean apart from this file.

## The card work left to the manager (the plan's steps, in order — none run here)

1. Build the k4b tip `efa9adb74` `saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c` (stock cmake
   flags as `/opt/llm/saguaro-beta` uses; `nice`). First real gfx1201 pass of the changed block.
2. The CUDA GLM build from the same tip.
3. The batch via `tools/card_tests/k4c_glm_start_batch.sh` — `--dry-run` first, then the real run
   (`REPORT:111-123`'s confirmations: the `BETA_EXE` path, the config's `gpu` list, `PYTHON=`).
   **M1-new caveat:** until the `|| true` fix lands, an interrupted real run can leave the CLAIM in
   `/tmp/gpu-status` and `saguaro` stopped — if the batch is interrupted, remove the claim line and
   `sudo -n systemctl start saguaro` by hand. Landing M1-new's one-line guards first removes the caveat.
4. `tools/check_hip_compat.py` and `tools/check_pre75.py` on the k4b checkout.
5. Fill `REPORT-k4c-glm-hip-card.md` §6's table from `OUT/summary.txt` + the two dmesg files; attach the
   evidence files of any non-OK start.
6. (Optional) N3's test module per `FIX-REPORT.md:75-86`, plus M1-new's regression case.

No attribution lines anywhere; `serve/qfn_engine.py` untouched; this review edited nothing but this file.