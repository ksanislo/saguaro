# L4 (1.2.6) - Ling: a real `pause`, and the fatal-signal stack print - REPORT

Branch saguaro/q1-l4-ling-pause-fatal on dev d3353fec8. Plan: PLAN-l4-ling-pause-fatal.md;
ref/REPORT-a2-parity-refresh.md briefs 2 and 5. No GPU was touched: nothing CUDA/HIP was built or run
here (this box has neither nvcc nor hipcc - see "The build"), no engine, no nvidia-smi.

## What changed - step 1: the pause became real (a2406aead, follow-up 2c7b34c92)

Chose the plan's first option - implement the real pause - not stop announcing it: the engine already
had every mechanism the word promises (the read chunk gate and the decode tick watch the stop flag;
the restore-point snapshots stand at this read's cut marks and full-read ends). What was missing was
the wire: `PAUSE` / `PAUSE keep` fell through to the request queue and answered `ERR unsupported
command` (ling_main.cu:1012 at base) while READY had announced `stop pause` (base :924).

- src/ling/ling_serve_wire.hpp (new): one pure C++20 `classify_control_line` - STOP / `STOP ...` ->
  Stop, `PAUSE` / `PAUSE keep` -> Pause(+keep), WRAP -> Wrap, everything else an ordinary line. The
  stdin reader and the CPU unit test read the same rule (the ling_restore.hpp pattern: host-testable
  with zero CUDA). Ling is solo (no `multi=` in READY), so the server never sends the multi engines'
  `PAUSE <rid>` form; it stays an ordinary (rejected) line here, the way GLM silently drops a rid it
  cannot route (src/program/generate.cpp:1304) - the one visible deviation, open question 3.
- src/ling/ling_main.cu ServeLines: `pause` / `pause_keep` atomics (:611-612); the reader dispatches
  through the header (:627-639) - PAUSE arms the cut through `stop` exactly as GLM's
  generate.cpp:1320-1324 does, `pause` being the word that the state stays. Both reset per GEN
  (:1039-1040).
- The read chunk gate (the prefill stop-flag `&in.stop` and the progress callback already stopped the
  read): a cut read no longer clears the conversation and resets the model. It now stands at the
  deepest restore point that prefix-matches the prompt (:1227-1257) - this read's cut-mark snapshots
  (shared start / last user turn / every 16K) or an earlier turn's - so the same prompt re-reads only
  the rest, which is what the server's `keeps_stopped_read` (serve/server.py:1691) already assumed of
  an engine saying `pause`. The kept point is RESTORED (`restore_kda_snapshot`, which takes back the
  KDA states, the conv windows, the MLA rows and rope_delta - ling_model.cu:4906-4948), so it stands
  on the snapshot's consistency, never on the aborted macro-block's position: safe on any GPU count.
  A read cut before its first restore point goes back clean exactly as before; a restore that throws
  says so and fails only the request (the serve loop stands, like the prefill's own catch).
- The answer side needed no new mechanism: PAUSE lands as a STOP, `emit_token` ends the decode with
  finish `cancel`, `live_tokens` (prompt + every token the decode fed) and the model's state stay as
  they are and push_snap keeps a restore point there - now said on stderr after the DONE flush
  (:1531-1534), as GLM's `glm slots: paused at ...` line says its keep.
- READY (:968): `READY %d stop pause%s` - `keepread` appended only where restore points exist
  (`max_snaps > 0 || !rdir.empty()`), the DS4/hy4 word for "a STOPped read keeps what it read", so no
  word lies. The words are measured before READY now (the snap sizing moved above the print), and the
  stdin reader still starts before the disk load, so a first GEN never waits for it (the LOW the
  unmerged L2 branch's round-2 review caught there). `PAUSE keep`'s set-the-prompt-aside ask is what
  the snapshot at every full read's end already is (:1265 - pushed before the decode starts, always),
  so the flag is kept and documented (ling_serve_wire.hpp) and changes nothing else.
- The serve usage line gained PAUSE (:969).
- src/ling/ling_restore.hpp: `pics_match_prefix` and `deepest_prefix_snap` (:693-718, pure header,
  unit-tested) - the ONE deepest-prefix rule the serve loop's reuse path and the cut-read keep now
  share (the reuse path's inline scan was the other copy). One behavior delta beyond the pause: an
  equal-length tie resolves to the newest entry (the fresher state), where the reuse scan had kept
  the oldest; this matches the unmerged L2 branch's reviewed fix (8fa425b70) to the same finding.

## What changed - step 2: the fatal-signal stack print (8dc04ed26)

`maya::platform::install_fatal_trace()` at main's start (src/ling/ling_main.cu:1559) - the shared
handler every other engine installs (include/maya/platform/fatal_trace.hpp; the pattern at
src/ds4/ds4_main.cpp:4575), the include at :21. SIGSEGV/SIGBUS/SIGABRT/SIGFPE/SIGILL print
`saguaro: FATAL signal N - stack (n frames)` plus the frame list to stderr - the engine log - then
re-take the default action, so the exit code by signal, the server's restart path (#27) and the
watchdog's `kill`ed-by-signal reading stand unchanged. The serve loop's SIGINT/SIGTERM handler and
the stall watchdog are untouched; off Linux the header's install is empty and the engine is byte-for-
byte the old behaviour. Same output format as every sibling by construction - it is one shared header.

## What changed - step 3: the CPU tests (3eb7db70b) and the checks they ran with

- tests/ling_unit_test.cpp (the CI's plain-g++ module, .github/workflows/tests.yml:62):
  `test_serve_wire_control_lines` (the parse table: PAUSE / PAUSE keep arm stop+pause[+keep], STOP /
  `STOP ...` stop, WRAP wrap, and the ordinary lines - `PAUSE 3`, `pause`, `WRAP x`, `GEN ...` - do
  not) and `test_deepest_prefix_snap_rule` (strict prefix, deepest wins, the whole prompt and a
  non-match never win, pictures agree only over the kept part, newest wins the tie).
- serve/test_new_engines_ui.py `LingPauseWords`: a stand-in process prints the INFO / READY lines
  maya-ling prints and the real serve/server.py start loop reads them - `stop pause keepread` ->
  can_stop+can_pause+keeps_stopped_read, solo; `stop` alone -> no pause and no keepread (the plan's
  other choice pinned as a word the driver stops relying on); `stop pause` alone -> can_pause, with
  keeps_stopped_read still True from the server's own solo fallback (:1691), the test comment says
  whose doing that is. The source-contract test pins the exact READY printf and conditional keepread,
  the wire header's PAUSE words and its use in the reader, the two `deepest_prefix_snap` call sites,
  both `ling pause:` log lines, and the fatal-handler wiring (the include, and install_fatal_trace()
  between `int main` and the argument loop).
- scratch/l4-serve-block-check.cpp (not committed, scratch is ignored): the reader's dispatch and the
  cut-read keep copied VERBATIM against host stubs (the G16 round's pattern for a block this box's
  toolchain cannot compile): keep at the deepest point with no reset; clean go-back before the first
  point; a throwing restore fails only the request and skips the wrong-worded log; plain STOP keeps
  too (the keepread contract) with no pause log; the reader flags per word.
- scratch/l4-fatal-smoke.cpp (not committed): the shared header compiled into a host binary;
  `raise(SIGSEGV)` printed the FATAL line and eight frames and the process died by the signal
  (shell code 139), the follow-on line never reached - the ref brief's kill -SIGSEGV proof, on CPU.

## Tests run (CPU only, one module at a time)

- tests/ling_unit_test.cpp on the CI's exact g++ line: build rc=0, 14 PASS / `ALL ling_unit_test
  PASSED` (was 12 PASS before this branch).
- serve/test_new_engines_ui: `Ran 41 tests ... OK` (was 39; the two new cases pass; the module's
  ResourceWarnings about the stand-in engines' pipes are the start loop's existing style, Hy4's case
  shows the same).
- serve/test_priority (the brief's "shape pins" for the driver side of this wire - unchanged code,
  pinned anyway): `Ran 95 tests ... OK`.
- scratch/l4-serve-block-check: `ALL l4-serve-block-check PASSED` (stderr shows exactly the three
  expected pause lines and no others).
- scratch/l4-fatal-smoke: FATAL line + frames, exit 139, `NOT REACHED` absent.
- tools/check_hip_compat.py: rc=0 (the edits add no CUDA name and no void* arithmetic).

## The build - not runnable here, manager owes the sm_75 build

The plan's "build the Ling target (CUDA sm_75)" could not run on this box, for two stacked reasons:

1. There is no CUDA toolkit here: `nvcc` is not on PATH and `cmake -DMAYA_ENABLE_CUDA=ON` answers
   "No CMAKE_CUDA_COMPILER could be found" (scratch probe, removed; no HIP either, so
   tools/hip_syntax_check.py's src/ling arm is not runnable here either).
2. This base has no Ling CMake target at all: `maya-ling` / `saguaro-ling` ships on the UNMERGED
   branch saguaro/q1-l2-ling-server-parity (its L0 step landed the target and the ds4 port items;
   that branch also stacks unmerged L1 work and covers these same briefs 2/5 as its own L2 steps).
   Merging it was outside this plan, so no target exists to build at dev d3353fec8.

Substituted here: the CI's plain-g++ unit module, the verbatim-block stub compile, and the header's
host SIGSEGV binary (all above). The manager should build the engine for sm_75 once a target exists
(this branch's diff or the L0 branch's target) - `src/ling/ling_main.cu` is the only CUDA TU touched,
and it is C++ the host already compiles apart from the CUDA around it.

## Card checks left to the manager (no GPU was run here)

1. The sm_75 build of maya-ling (or saguaro-ling where L0's target exists) at this branch's HEAD.
2. End-to-end pause: a Ling serve run under the server - priority-preempt and fair-slice an answer
   (`PAUSE` / `PAUSE keep`) and cut a long prompt read - check the engine log's `ling pause:` lines,
   that the continuation's first PP reports reuse > 0 (the kept restore point, not 0), and that the
   resumed conversation produces the same tokens as an uncut run to that depth.
3. keepread truth: STOP (not PAUSE) a mid-prompt read - the read must stand at its restore point too;
   and a read cut before its first restore point must go back clean (`the read goes back` line).
4. kill -SIGSEGV (and -SIGABRT) a loaded engine: the FATAL line and frames land in the engine log,
   the exit code is by signal (the server's restart path and the "killed by signal" line stand), the
   watchdog exit-3 path unchanged.
5. Low-RAM corner: with no snapshot slots and no --restore-dir the READY line must say
   `stop pause` without `keepread` (open question 1 covers the mixed corner).
6. The HIP pass for src/ling (hip_syntax_check.py) once a ROCm box runs it: the edits add no CUDA
   names (check_hip_compat rc=0 here), but the TU has never been HIP-compiled in this tree.

## Open questions

1. `keepread` is said when `!rdir.empty()` even if `max_snaps == 0` blocks every in-memory push: a
   cut read can then only stand at disk points a previous run saved (nothing new gets a point). Same
   LOW the L2 branch's round-2 review raised; without L2's default folder it needs an explicit
   --restore-dir plus low free RAM, so it is rare here. Tightening the clause to what a cut can
   actually stand on is a one-liner for the review to call.
2. `pause_keep` is stored and documented but read nowhere: `PAUSE keep`'s prompt-aside is structurally
   what the full-read snapshot already is (L2's round-2 INFO, same conclusion). Left with the comment
   rather than dropped so the wire says everything it receives.
3. `PAUSE <rid>` (the multi engines' form) answers `ERR unsupported command` on Ling where GLM
   swallows it silently. The solo server never sends it; ERR was chosen so a misconfigured multi
   pairing is loud instead of silent. The review may prefer GLM's silence.
4. The reuse path's tie now goes to the newest same-depth snapshot (matched L2's reviewed rule). It
   only differs where two snapshots tie at the same token count with different picture sets, and
   matches what the keep point already does; flagged as a behavior note, not just a refactor.
5. The unmerged L0/L1/L2 stack overlaps this branch by design (its L2 steps 1-2 are these briefs,
   its keep uses the same restore-point rule and the same READY clause). Whichever merges second
   should expect a small conflict in ServeLines / READY / the reuse scan, with this branch's
   `classify_control_line` header and L2's byte-budgeted snapshot cache the two pieces to keep.

## Files

- src/ling/ling_serve_wire.hpp (new)
- src/ling/ling_restore.hpp (helpers + <deque>)
- src/ling/ling_main.cu (ServeLines, serve_loop READY/keep/reset/logs, main's fatal handler)
- tests/ling_unit_test.cpp (two tests + header list)
- serve/test_new_engines_ui.py (LingPauseWords + import os + module docstring)
- scratch/: l4-serve-block-check.cpp, l4-fatal-smoke.cpp (uncommitted, scratch is ignored)

Commits, oldest first: a2406aead (step 1), 8dc04ed26 (step 2), 3eb7db70b (step 3), 2c7b34c92 (step 1
follow-up: the restore beat), this report.
