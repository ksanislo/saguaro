# REPORT - i5-quiet-check-container (issue #3)

Base: saguaro/dev @ 43e74dacf (release/1.3.0). Branch: saguaro/q1-i5-quiet-check-container.
Commit: 5acc7ed0e "bench: the 'not quiet' check inside a container says the pid is a host pid that may be
Saguaro itself (issue #3)" (+ this report commit).

## What the plan asked (PLAN-i5-quiet-check-container.md, issue #3)

The 'not quiet' check said `GPU 0 is in use (a process outside this container, pid 3785149, 21564 MiB in
use)` when that pid was the tester's own Saguaro server inside the same unprivileged LXC - nvidia-smi
reports HOST pids in a container, so every process looks "outside". The plan: detect a container
(systemd-detect-virt -c, /proc/1/environ container=, /run/.containerenv, cgroup) and say
'pid N (a host pid: inside a container this may be Saguaro itself)'; better, recognize our own running
server (its pid file / port / the VRAM it reports) and say so. Tests. No GPU runs.

## What changed

`tools/maya_bench.py` (the quiet check behind `--bench` / `saguaro.sh --bench` and maya_nightly):

- New `in_container()` (cached, decided once by `_detect_container()`): Podman's `/run/.containerenv`,
  Docker's `/.dockerenv`, systemd's `$container` in pid 1's environment (`/proc/1/environ`), a cgroup path
  naming docker/lxc/kubepods/containerd/libpod (`/proc/self/cgroup`), and `systemd-detect-virt -c` (which
  also catches LXC). Any hit says container; no way to look says not. (The plan named four checks;
  `/.dockerenv` was added as the standard Docker marker.)
- `proc_said()` grew an `ours` flag and a container branch: when the pid is not visible here AND we are
  inside a container, the reason is now
  `pid N (a host pid: inside a container this may be Saguaro itself, M MiB in use)` - and when the process
  is recognized as ours, `pid N (a host pid: our own Saguaro server, M MiB in use)`. Outside a container
  (and on Windows) the words stand exactly as before, so issue #1 item 6's behaviour is untouched.
- New `saguaro_here()`: a psutil scan of the cmdlines for a running Saguaro server (`serve.server`) or one
  of our engine binaries (`saguaro-*`, `maya-metal`; `ENGINE_NAME`). False without psutil or on a failed
  scan. (There is no server pid file to read - the scan stands in for it; the port probe already lives in
  saguaro.py's bench, which fails the run when /health answers, so a port check would add nothing here.)
- New `vram_matches(mib, used)` with `VRAM_MATCH_MIB = 2048`: the compute app's own MiB and the card's
  total in-use MiB (from nvidia-smi's readings, which `machine_quiet` already collects) within 2 GiB of
  each other - the app holds (near) all the card, so it is the candidate for "our own server".
- `gpus_busy_nvidia()` pre-reads the per-GPU in-use MiB from the readings and passes `ours` to `proc_said`
  for the `[Not Found]` rows: `in_container()` AND `saguaro_here()` AND `vram_matches()`. The verdict is
  unchanged - the GPU still counts as in use; only the words improve.

`tools/test_bench.py`: the existing container-wording test now pins `in_container` False (the
outside-a-container words are kept for that case) and Windows stays bare; new tests cover the container
wording and the recognition (recognized / stranger-on-the-card-too / no figures to match), the five
detection checks plus `systemd-detect-virt` absent, the once-only caching, the psutil scan (server,
engine, nothing-of-ours, this-process-never-counts, no psutil) and `vram_matches`.

No change to `serve/qfn_engine.py`, the server, setup or any engine code; no GPU, network or engine
process touched (the tests are the pure-parts ones the module's header promises).

## Files

- tools/maya_bench.py (modified)
- tools/test_bench.py (modified)
- REPORT-i5-quiet-check-container.md (this file)

## Tests run (CPU-only, one module at a time, venv python)

- `tools.test_bench`: 69 tests - OK (includes the 5 new/updated tests above).
- The plan's gate `tools/test_setup_*.py`, each module separately:
  - test_setup_qfn: 169 OK (1 skipped) | test_setup_qwen4: 97 OK | test_setup_hy4: 35 OK
  - test_setup_ik2: 69 OK | test_setup_ling: 37 OK | test_setup_ds4: 83 OK | test_setup_amd: 37 OK
  - test_setup_buildlog: 6 OK | test_setup_download: 2 OK | test_setup_intel: 14 OK
  - test_setup_memlock: 9 OK | test_setup_mm3: 31 OK | test_setup_server_settings: 6 OK
  - test_setup_tui: 25 OK | test_setup_vswhere: 10 OK
  - test_setup_dash: 45 run, 4 FAILED - PRE-EXISTING, not from this change: the same 4 (3 braille-spark
    glyph tests, 1 dashboard-tab text test) fail identically on the base commit 43e74dacf (checked in a
    scratch worktree of the base, removed afterwards). That base run showed 2 extra failures
    (Attach.test_the_dashboard_attaches_and_q_quits,
    Start.test_the_loading_box_until_ready_and_a_failure_on_the_log_page) which pass on rerun - flaky,
    timing. Nothing in test_setup_dash touches tools/maya_bench.py.
- No serve tests were touched, so none were run.

## GPU tests left to the manager (none run here)

- End-to-end on the reporter's box (2x Tesla P40, unprivileged LXC): run `./saguaro.sh --bench` with the
  Saguaro server up (or just after it stopped, VRAM not yet freed) and check the not-quiet reason now
  reads `pid N (a host pid: ...)` - and `our own Saguaro server` when the server runs and the card holds
  (near) only its memory.
- `--bench` on a container WITHOUT a Saguaro process (e.g. ComfyUI beside it): the reason should keep the
  generic `a host pid: inside a container this may be Saguaro itself` wording.
- `--bench` on a bare-metal (non-container) Linux box: wording must be exactly as before
  (`a process outside this container, pid N, M MiB in use` for an unseen pid; `pid N comm` for a visible
  one) - issue #1 item 6's regression check.

## Open questions

1. Recognition is deliberately conservative: with a stranger sharing the card, the VRAM figures do not
   match within 2048 MiB and our own process is NOT named (the generic host-pid wording stands). Naming a
   stranger as "ours" would be worse than not naming; if the manager wants recognition in mixed-card cases,
   the tolerance or a per-GPU split figure would need rethinking.
2. Inside a container a host pid that happens to exist locally still gets named by `/proc/<pid>/comm`
   (pre-existing behaviour, unchanged): a coincidental pid match would name the wrong local process. The
   container branch only helps when the pid is genuinely invisible, which is the reporter's case.
3. `saguaro_here()` accepts any cmdline part matching an engine name or `serve.server` - a launcher script
   that does not exec its engine (the `nsys launch` case nvml_pids mentions) is found only through its
   arguments. Fine for a wording heuristic; not a security control.
4. test_setup_dash's 4 pre-existing failures (braille glyphs, tab text) are environment-related and fail
   on the base too - someone should look at them separately; they are not part of this issue.
5. No CHANGELOG.md entry was added (the plan does not ask for one; target is 1.3.1).