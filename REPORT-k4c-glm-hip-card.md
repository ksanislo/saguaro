# REPORT-k4c-glm-hip-card — the k4b GLM HIP 58-granule fix: the card proof prepared and left to the manager

Branch `saguaro/q1-k4c-glm-hip-card`. Plan: `PLAN-k4c-glm-hip-card.md`. The plan's four steps are all
mortar card work — build on mortar, copy `/opt/llm/saguaro-beta/saguaro-l-hip.json`, a `CLAIM` in
`/tmp/gpu-status`, `sudo -n systemctl` around it, and 12 engine starts on mortar's RX 9070 XT — and this
run's brief forbids every one of those: no GPU, no engine, nothing outside the worktree (no `/tmp`, no
`/opt/llm`), GPU tests listed for the manager instead. So this run did the work that is inside the
brief: it verified the k4b branch state statically, turned the plan's batch into a prepared tool
(`tools/card_tests/k4c_glm_start_batch.sh`, commit `5609fffe7`, one knob follow-up `8be3c2d4a`), checked
that tool CPU-only, and left the card run to the manager with the exact steps at section 5. No source
file changed on this branch: the fix under test lives on `saguaro/q1-k4b-glm-hip-58-granules` and the
batch builds from there, not from this branch.

## 1. The state verified here (git only, no GPU)

- **The fix under test is on the k4b branch, tip `efa9adb74`** (the review, MERGE-WITH-NITS): the grant
  fix `fdd06d940` (each grow grants its own span in ≤32-granule chunks — `glmfast::glm_vmm_grant_plan`,
  `src/core/glm_memory.hpp:447`, the cap `kGlmVmmGrantChunkGranules = 32` at `:433`, used at
  `src/core/glm_multi.cu:283` on that branch) on top of k4's synced-fill guard `39412f6f4` (merged as
  `c85064220`). The review's M1 correction stands: the ~1500-granule single grow of the elastic fixed
  part DOES run at the load, so the evidence fits a wall on **repeated/re-granted** `hipMemSetAccess`
  calls on a reservation rather than a per-call count; the fix is correct under either reading.
- **The diagnostic the plan's config turns on exists on that branch**: `SAGUARO_GLM_VMM_DEBUG`
  (`glm_multi.cu:197` on k4b) prints one line per reservation as it is taken —
  `glm elastic: HIP<dev>: reservation of <N> MiB at <base> (SAGUARO_GLM_VMM_DEBUG)` (`:219`) — so a
  dmesg fault address maps onto its reservation, and the wall's own line (`reservation of 6404 MiB`,
  the 12-05 batch's last word on every hung start) is greppable per start.
- **The planner's CPU test is wired on that branch**: `check_vmm_grant_plan`
  (`tests/glm_memory_test.cpp:226`, called at `:342`); the review rebuilt it with the CI line, rc 0.
- **This branch deliberately does NOT carry the fix**: the merge-base with k4b is `903ab2c9e`, and this
  branch's own history is the ik2/P40-sweep line. The batch's `serve.server` (python, `serve/` —
  identical on both branches; k4b's diff never touches `serve/`) comes from a checkout of THIS branch,
  the engine exe from a k4b-tip build: that pairing is consistent, and the tool takes the exe by path
  so nothing has to be merged to run the batch.

## 2. What changed (files)

- `tools/card_tests/k4c_glm_start_batch.sh` (new, executable; commits `5609fffe7` + `8be3c2d4a`) — the
  plan's ONE short prepared batch as a tool, in the plan's order: wait for other agents' `CLAIM`/`BUSY`/
  `WAIT` lines in `/tmp/gpu-status` (the house rule from `tools/ik2/claim.sh`), append the `CLAIM` line,
  `sudo -n systemctl stop saguaro`, `N_FIXED` (default 10) starts in a row of the FIXED build each waited
  to a `READY_TIMEOUT` (default 240 s) ready timeout and each followed by the short answer (the plan's
  17x23 question, expect 391, `ASK_MAX_TOKENS` default 64 so a thinking model reaches it after its
  reasoning), `N_CONTROL` (default 2) starts of the UNFIXED beta binary as the control, the dmesg
  amdgpu-fault count after, `sudo -n systemctl start saguaro`, the `CLAIM` removed. Port 8097 (the
  plan's). The config surgery is the plan's, done per start by the tool: the beta `saguaro-l-hip.json`
  (only ever read) copied with `exe` at the candidate build, its own sessions folder (the config's own
  `*_SLOT_DIR` / `--session-dir` moved under the out folder, `SAGUARO_GLM_SLOT_DIR` set when it has
  none), its own engine log per start, `api_key` dropped, `SAGUARO_GLM_VMM_DEBUG=1` set. Every non-OK
  start captures its evidence (the reservation lines, the refused/hip lines, the log tail) to
  `evidence_<arm>_<n>.txt`; the summary the plan's report asks for — starts OK / hung per build, the
  reservation lines, the dmesg counts before/after — lands in `summary.txt` (and `summary.tsv`). PASS is
  10/10 fixed starts OK with no `hip 700` in a fixed log; a control that starts clean is flagged loudly
   (it would undermine the wall reading). An EXIT trap restarts production and removes the `CLAIM` on any
   failure or interrupt (every fallible cleanup step is `|| true`-guarded, so one failure cannot skip the
   claim removal or the restart); a missing `CFG`/exe fails closed (rc 2, the named message — or rc 1 with
   the same named message when the variable is unset entirely, which the `${CFG:?}`/`${FIXED_EXE:?}` guards
   catch first; both fail closed before the claim and `OUT`) before the card is touched, and a failed
   service stop exits under `set -e` with systemctl's own rc but still fails closed
   (the trap removes the `CLAIM`, production was never touched). `--dry-run` validates the config surgery
   and prints the plan without claiming, starting or stopping anything.
- `REPORT-k4c-glm-hip-card.md` — this report (force-added past the ambient `REPORT-*.md` exclude, the
  house way).

Nothing else: no source, no config, no `serve/qfn_engine.py` (no `engines/qfn/serve/server.py` change,
so nothing is owed to `tools/saguaro/extract_qfn_engine.py`).

## 3. Checks run here (CPU only, all inside the worktree)

The plan names no test module, and the brief runs only plan-named modules, so no test was executed;
`glm_memory_test`, `check_hip_compat.py` and `check_pre75.py` were green at the k4b review (`efa9adb74`)
and this branch carries none of the changed code, so re-running them here would prove nothing about the
fix — they stay on the manager's list (section 5). What was checked is the prepared tool itself:

| check | result |
|---|---|
| `bash -n tools/card_tests/k4c_glm_start_batch.sh` | clean |
| `--dry-run` with a config that HAS a slot dir (`scratch/k4c-dryrun/cfg.json`, a dummy of the beta config's shape) | the copy: `exe` at the candidate, `port` 8097, per-start log, `SAGUARO_GLM_SLOT_DIR` moved under the out folder, `SAGUARO_GLM_VMM_DEBUG=1` added, `api_key` dropped — asserted in python |
| `--dry-run` with a config that has NO slot dir (`cfg2.json`) | `SAGUARO_GLM_SLOT_DIR` added under the out folder — asserted |
| missing `CFG` / missing `FIXED_EXE` / missing `BETA_EXE` (real mode) | fail closed, rc 2 each with the named message, nothing claimed, nothing started (`git status` clean afterwards); a dry-run on a missing exe only warns and continues, rc 0 |

No GPU, no card, no server, nothing outside the worktree was read or written; the dry-run artifacts are
under `scratch/k4c-dryrun/` (gitignored).

## 4. What a pass would confirm (the review's M1 note, carried into the reading)

10/10 fixed starts past the pool's `reservation of 6404 MiB` line, each answering 391, would confirm
**"grants without re-granting work"**: the per-grow-span grant — every mapping granted exactly once, no
call covering more than 32 granules — clears the wall that the prefix form hit at granule ~57-58 (the
58th overlapping `hipMemSetAccess` on that reservation). Per the k4b review, the per-call-count reading
of the wall is contradicted by the load order (the fixed part's single ~1500-mapping grant already ran
at every 12-05 start), and the evidence fits a wall on repeated/re-granted calls; the fix is correct
under either reading, so a pass confirms the fix, not the count. A fixed start that still hangs names
its granule and call in `evidence_fixed_<n>.txt` (k4's reservation lines + the refusal/sync lines), and
the next readings are k4b report §6: the cap is a one-constant change (`kGlmVmmGrantChunkGranules`, the
planner takes it as a parameter), chunking the ~3 GB fixed-part fill (k4 follow-up 2) if a fault is
attributed to a fill rather than a grant, and a non-GLM-VMM writer (k4 follow-up 4, the P125z class) if
a dmesg fault address maps onto no reservation the debug lines named.

## 5. The card work left to the manager (the plan's steps, in order)

Access per the plan: `SSH_AUTH_SOCK=/home/ken/.ssh/ssh_auth_sock ssh mortar`. Never modify
`/opt/llm/saguaro`. Card time target < 25 min (the build is the long part and is not card work).

1. **Build** the k4b branch's `saguaro-glm` for HIP gfx1201 on mortar in `~/scratch/k4c` (stock cmake
   flags as `/opt/llm/saguaro-beta` uses; `nice`). Branch `saguaro/q1-k4b-glm-hip-58-granules`, tip
   `efa9adb74`. This is the first real gfx1201 pass of the changed block (k4b only syntax-checked it
   against a stub).
2. **The CUDA GLM build** (the k4b review's list): confirm the unchanged CUDA branch still compiles
   clean from the same tip.
3. **The batch** — the tool does the plan's config step, claim, service stop, starts, dmesg counts,
   service start and claim removal itself; from a checkout of THIS branch (the tool + `serve/`):

   ```
   CFG=/opt/llm/saguaro-beta/saguaro-l-hip.json \
   FIXED_EXE=$HOME/scratch/k4c/saguaro-glm \
   BETA_EXE=/opt/llm/saguaro-beta/bin/saguaro-glm \
   ./tools/card_tests/k4c_glm_start_batch.sh --dry-run     # the plan, no card touched
   CFG=... FIXED_EXE=... BETA_EXE=... ./tools/card_tests/k4c_glm_start_batch.sh
   ```

   Confirm before the real run: the beta binary's path (the `BETA_EXE` default is a guess — the plan
   says only "the UNFIXED beta binary"), that the config's `gpu` list names the RX 9070 XT, and
   `PYTHON=` if neither `/opt/llm/saguaro-beta/.venv/bin/python` nor `/opt/llm/saguaro/.venv/bin/python`
   is the venv that runs `serve.server` on mortar. The tool waits for other agents' claim lines, so it
   is safe to leave running unattended within the claimed window.
4. **The two static checkers** on the k4b checkout (the k4b review's list): `tools/check_hip_compat.py`,
   `tools/check_pre75.py`.
5. **Fill the table** (section 6) from `OUT/summary.txt` (default `scratch/k4c-glm-batch/` under the
   checkout) and the two dmesg files, and attach the evidence files of any non-OK start.

## 6. The results table (the plan's report fields — to be filled by the manager)

| build | starts | OK | hung (and where) |
|---|---|---|---|
| FIXED (k4b tip `efa9adb74`) | 10 | /10 | granule + the engine log's last line per hung start |
| UNFIXED beta (control) | 2 | /2 | (12-05 evidence: every start hung after `reservation of 6404 MiB`) |

- VMM debug lines at the old wall (per hung start, from `evidence_*.txt`): the `reservation of ... MiB
  at ...` lines and the log tail — for the fixed build, whether the pool passed granule 57-58 (offsets
  ~`0x7200000`-`0x7400000`) and whether the fixed part's chunked grow completed.
- dmesg amdgpu-fault count: before ____ , after ____ (`dmesg_before.txt` / `dmesg_after.txt`; if the
  counts read `n/a` — no readable `dmesg` — capture `sudo dmesg` manually around the batch).
- Any `hip 700`, any `refused:` line, the 391 answers (or what a non-OK start answered instead).

## 7. Open questions

1. **The beta binary's path on mortar** (`BETA_EXE`): defaulted to
   `/opt/llm/saguaro-beta/bin/saguaro-glm`; the plan names no path. The control arm is evidence, not the
   gate — but a wrong path fails the batch closed (rc 2), so confirm it before the run.
2. **Whether the beta config carries other install paths** beyond the sessions folder: the tool moves
   the session/slot folder (and sets `SAGUARO_GLM_SLOT_DIR` when absent) and the engine log; if
   `saguaro-l-hip.json` points anything else (a `var/` cache, a profile) at the install, point it under
   the out folder too — the plan's "own sessions/var" covers the session folder as implemented.
3. **The answer cap** (`ASK_MAX_TOKENS`, default 64): the plan fixes the question (17x23) and the 240 s
   ready timeout but not the answer's size; 64 leaves a thinking model room to reach 391 after its
   reasoning. If a ready start answers wrong or truncates, raise it and re-run just that arm (`N_FIXED`/
   `N_CONTROL` scope the loops).
4. **dmesg readability on mortar**: the tool tries `sudo -n dmesg` then `dmesg`; if neither answers, the
   counts are `n/a` and the plan's before/after field needs a manual capture.
5. **The wall's exact count and the cap's headroom** (k4b §6.2): if the batch shows a grant refused
   below 32 mappings, the cap is a one-constant change on a k4b follow-up; the planner already takes it
   as a parameter.

No attribution lines on either commit; `serve/qfn_engine.py` untouched; nothing outside the worktree was
read, listed or written; no GPU, no engine, no server was run — the card work above is the manager's.