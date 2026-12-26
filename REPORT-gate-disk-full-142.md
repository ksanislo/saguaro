# REPORT-gate-disk-full-142 - the release gate says "disk full" when the disk is full

Base saguaro/q1-merge-142a (cb7477162d). CPU only, no card run - the change is gate tooling (Python), nothing
touches a card. Branch: saguaro/q1-gate-disk-full-142, four commits (one per plan item; item 4's tests landed
with items 1-3, so its step changed no file and has no commit of its own).

What was already in place from earlier jobs (checked, left as they are): the docker data-folder room check for
the ~11.4 GB image (old_compiler_check's docker_data_room, 20 GB, SKIPPED/exit 4), the "disk full at
<path>" wording for a disk-full image build (exit 5), the save-room blocks before anything loads
(release_gate's _save_room_block / save_room_precheck, run BEFORE the card hold, so a full disk never reaches
the "the cards are held" failure), and p3_exit's save_room_precheck on gm / g4-saves / g4-smoke. The gaps
this job filled are the plan's items 1 (the build's own disk), 2 (the container's compile failing with
ENOSPC) and 3 (the image lingering).

## What changed

Step 1 - plan item 1 (room of the disk the step really uses, checked before, with the figures):
- tools/old_compiler_check.py:63 BUILD_MIN_FREE_GB = 20 - the floor for the container's build folders.
- tools/old_compiler_check.py:174 checkout_room() - the checkout's filesystem (the tree is mounted at /src,
  so build/, logs/ and the FetchContent clone are written THERE, not into docker's data folder); an
  undeterminable figure is not ok, as in docker_data_room.
- tools/old_compiler_check.py main() - checked after docker_state and before anything is built or run; short
  -> one SKIPPED line with the path, the free figure and the need, exit 4 (never a PASS).
- tools/release_gate.py:3177 the gate's rc-4 line now names both disks (docker's data folder for the image,
  the checkout's filesystem for the build folders); module docstring and old_compiler_precheck's docstring
  updated (release_gate.py:178, 3153).
- Decision (the plan says "say NOT-RUN", the tool's word for a short disk is SKIPPED): the line is the
  tool's established SKIPPED (exit 4, figures, never a PASS, the gate proceeds) - the same shape the
  pre-existing docker-data-folder check uses and the gate's rc-4 line already prints; NOT-RUN (exit 3) stays
  reserved for "no docker", whose gate line would then be wrong. The plan's intent (do not fill the disk,
  name the figure, do not run) is met in full.
- Decision: 20 GB is a FLOOR, not a measurement - a build that still runs out mid-way is caught by item 2's
  exit 5, so the check can only ever be too small, never wrongly refuse a build that fits.

Step 2 - plan item 2 (a step that fails with ENOSPC says "disk full at <path>"):
- tools/old_compiler_check.py:446 report_failures() returns (count, first no-space log) - an ENGINE /
  CONFIGURE / CPU-TESTS failure whose first error line carries the no-space wording.
- tools/old_compiler_check.py:421-430 (_run_check) - the run's own output checked too (the daemon's wording
  with no verdict marker): either -> one "old-compiler-check: disk full at <scratch/old-compiler-gate> ..."
  line and exit 5, BEFORE any "FAIL - N target(s)" line, so the gate's rc-5 branch prints "disk full ...
  this is not a build failure on an old PC" and never the rc-1 refusal.
- tools/release_gate.py:3182 the rc-5 line now names both disks (the image build OR the container's compile).

Step 3 - plan item 3 (the image this step builds is removed at its end):
- tools/old_compiler_check.py:191 ensure_image() returns (rc, built); built is True only when THIS run built
  the image (it was missing before).
- tools/old_compiler_check.py:231 remove_built_image() - docker rmi at the end; a removal that fails is a
  NOTE with docker's reason and the hand command, never silent.
- tools/old_compiler_check.py:376-389 main() - SIGTERM becomes KeyboardInterrupt (_terminate, :246), so the
  finally removes the image after an error, a Ctrl-C or a service manager's stop; an interrupt exits 130.
  An image that was there before is never removed. _run_check (:392) also terminates the docker client on an
  interrupt (the container ends its compile on its own, --rm takes it).
- Decision: --keep keeps the build folders, NOT the image - the plan's item 3 has no --keep exception (the
  ~11.4 GB on a serving box's disk is what it is about); --keep's help says so.

Step 4 - plan item 4 (tests with a fake docker and a tiny fake file system):
- tools/test_old_compiler_check.py - the fake docker (:30) records every call incl. rmi and gained
  fake-run-disk-full (the run dies with the daemon's no-space wording, no marker), fake-engine-enospc (an
  engine log whose error line is a no-space one) and fake-rmi-fail; run_main's rooms are injected fakes
  (ROOM_OK / CHECKOUT_OK, tiny figures) so no test depends on this box's real free space; _InterruptPopen /
  _TermPopen stand in for docker run's Popen so Ctrl-C and SIGTERM land mid-run. New tests:
  checkout room read + short-room skip (:323, :336), run-level and compile-level ENOSPC are exit 5
  (:366, :379), image removed at the end / never when it was there / also after a failed run / not after a
  failed build / after an interrupt / after a SIGTERM / a failed removal is a NOTE
  (:392, :401, :407, :415, :423, :431, :440).
- tools/test_release_gate.py:2613 the gate's rc-5 line names both disks.

## Tests run (CPU only, one module at a time)

- tools.test_old_compiler_check: 27 tests, OK (18 before this job + 9 new; the fake docker, no image pulled,
  no container really runs, no GPU touched).
- tools.test_release_gate: 236 tests, OK.
- tools.test_p3_exit: 96 tests, OK (p3_exit.py itself unchanged; its "disk full at $GATE_SAVE_DIR" pins and
  the save_room_precheck it composes from release_gate still hold).

No HIP or CUDA part: every changed file is Python (tools/old_compiler_check.py, tools/release_gate.py,
tools/test_old_compiler_check.py, tools/test_release_gate.py) - no HIP syntax check and no CUDA build needed
for this branch. No test module beyond the three above was run.

## What still needs a card

Nothing - the change is the release gate's own pre-checks and docker build, all CPU (the container's docker
run carries no --gpus, as before). Nothing for the manager to run on a card because of this job.

## Open questions / left for the manager

- The gate's host-side update step (release_gate's _step_update: clone + saguaro.sh --update, which rebuilds
  engines on the host's disk) has no room pre-check of its own; the plan's item 1 names "docker image,
  builds, saves" and the follow-up items are the old-compiler step and the misattributed failures, so it was
  left alone - a host build that runs out says so from the build log, and no figure for "a full rebuild"
  exists to check against. If the manager wants one, it needs a measured size first.
- BUILD_MIN_FREE_GB = 20 is a reasoned floor, not a measurement; a real old-compiler run on a docker box
  (the integration's) could replace it with a measured figure.
- The CHANGELOG was not touched: it carries user-facing release notes, and gate tooling changes are not
  listed there (the earlier old-compiler-gate job did not list one either).