# REPORT-harness-flock

PLAN-harness-flock.md: the card window scripts take the cards atomically. The 12-06 incident -
two windows started within seconds, both passed the CLAIM check - because the check and the
write of the CLAIM line in /tmp/gpu-status were separate steps. Done, CPU-only, no GPU.

## What changed

**Step 1 (d80033229) - `tools/card_tests/harness/win4.sh`** (new, executable) +
**`tools/card_tests/harness/README.md`** (new): the card window, the copy named win4.sh as the
plan asks (the originals win.sh / win2.sh / win3.sh are never edited).

- **Atomic claim**: the check for other holders' lines and the write of this window's
  `CLAIM win4-NAME: window <date>` line happen under ONE `flock` on `$GPU_STATUS_LOCK`
  (default `/tmp/gpu-status.lock`), and the lock is HELD for the whole window. A second window
  started together therefore either **waits** - printing `waiting for the cards - held by:
  <the holder's line>` - or, with `--refuse`, **exits 9 naming the holder**. A window killed
  outright releases the lock with it (the kernel closes the fd); its stale CLAIM line is no
  worse than the old scripts' (see open questions).
- **Cleanup trap kills only this window's servers**: the test servers on 8091-8099 are recorded
  by pid as they start - `win4_serve PORT -- CMD...` (a port outside 8091-8099 is refused, rc 2)
  or `echo $! >> "$WIN_PIDFILE"` by hand - and the trap TERMs then KILLs exactly those pids. It
  never kills by port, so another window's server on the same port is never touched.
- **Kept behaviour**: the hold (the CLAIM line lives as long as the window; with no CMD the
  window holds until Ctrl-C / SIGTERM), the llama-swap stop (`systemctl is-active` gate, stop
  under `sudo -n`, start again at the window's end only if it was running), and the clock lock
  / restore (`$WIN_CLOCK_CMD`, default `sudo -n llm-gpu-clocks`, the bench/hy4/run.py
  convention - lock after the claim, unlock in the trap).
- **`--dry`**: the whole claim protocol runs, with NO systemctl / clock / sudo call at all.
- Env overrides keep the protocol testable inside the worktree: `GPU_STATUS_FILE`,
  `GPU_STATUS_LOCK`, `WIN_CLOCK_CMD`, `WIN_SWAP_UNIT`, `WIN_WAIT_SECS`, `WIN_PIDFILE`.

**Step 2 (6e7feb339) - `tools/card_tests/test_win4.py`** (new): the plan's test, CPU-only.

## Tests run and their results

`/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_win4.py`, run twice (the race tests
are concurrency tests), one module, one at a time: **7/7 OK both times** (11.2 s, 12.2 s), no
stray processes left afterwards.

- `test_two_windows_together_one_takes_the_other_waits` - the plan's test: two windows gated on
  one file so they start within milliseconds of each other, against a status file and lock file
  under `scratch/`; a monitor thread counts CLAIM lines while they run - **peak 1** (the 12-06
  race cannot repeat), one window takes the cards, the other waits saying who holds them, both
  give the cards back, rc 0 both.
- `test_refuse_names_the_holder` - `--refuse` exits **9** with the holder's name in the message.
- `test_waiter_takes_the_cards_after_the_holder` - the waiter's message names the holder's
  CLAIM line and it runs after the holder releases.
- `test_trap_kills_only_the_recorded_server` - the window's recorded `win4_serve 8091` server
  dies with the window; an **unrecorded** process survives it (kills by recorded pid, never by
  port).
- `test_win4_serve_refuses_a_port_outside_8091_8099` - rc 2, the refusal says 8091-8099.
- `test_dry_window_claims_and_releases_without_system_calls` + the `assert_no_system_calls`
  in every test - a fake `systemctl` / `sudo` / `llm-gpu-clocks` / `nvidia-smi` on PATH logs any
  call and fails; in `--dry` the log stays empty: **no systemctl calls, no GPU**.
- `test_unknown_option_is_a_usage_error` - rc 2.

`bash -n` clean on win4.sh. No GPU binary, no engine, no nvidia-smi, nothing outside the
worktree (the tests' status / lock / pid files and the fake bin all live under `scratch/`).

## GPU / card-box tests left to the manager

None of this needs a GPU to verify, but the real window does run on a card box:

1. Install: copy `tools/card_tests/harness/win4.sh` into the live harness folder
   (`/data/llm/logs/opencode-dev/plans/q1/int-134/card/harness/`, outside this worktree and
   unread from here) and add the README line from `tools/card_tests/harness/README.md` to that
   folder's README - the plan's "add a README line in the harness folder" could not be done in
   place. Before installing, diff win4.sh against win.sh / win2.sh / win3.sh: win4.sh is a
   rebuild from the plan's description of what the windows do plus this repo's claim conventions
   (tools/ik2/claim.sh's wait-and-remove line, bench/hy4/run.py's CLAIM shape and clock command,
   lowmem_minram.sh's 8091-8099 check), because the originals are not in git and their folder is
   outside the worktree. Any behaviour of the originals not described in the plan (extra flags,
   the exact hold prompt, log locations) is NOT in win4.sh and must be carried over by hand.
2. On a card box, one real window: `./win4.sh NAME` holds the cards, `systemctl is-active`
   shows llama-swap stopped, the clocks are locked; ending the window (Ctrl-C) restores clocks,
   restarts llama-swap and removes the CLAIM line.
3. Two real windows started together on the box: the second waits naming the first (or exits 9
   with `--refuse`), and `/tmp/gpu-status` never carries two win4 CLAIM lines at once.

## Open questions

1. **The base scripts were unreachable** (see GPU test 1): win4.sh keeps the behaviours the plan
   names but cannot be byte-compared against win.sh / win2.sh / win3.sh. If the originals carry
   more (they are "not in git" and live outside the worktree), the manager's diff decides what
   else to carry over.
2. **Non-flock claimants**: bench/hy4/run.py and tools/ik2/claim.sh write /tmp/gpu-status
   without taking the lock. win4.sh still checks their lines at claim time (inside the lock), so
   a win4 window never claims over a visible hy4/ik2 claim - but the reverse order is not
   atomic: a hy4 run can claim while a win4 window holds the lock, because hy4 does not look at
   the lock. Making the whole box atomic would mean teaching those writers the same flock; the
   plan asked only for the window scripts' check+write, so they are unchanged.
3. **A `kill -9`'d window** leaves its CLAIM line in /tmp/gpu-status (the lock releases itself,
   the line does not). Same as the old scripts; a stale-line sweep is outside this plan.
4. The plan's harness folder README line is written in
   `tools/card_tests/harness/README.md`; whether the live folder's README wants that wording or
   a shorter one-liner is the manager's call.