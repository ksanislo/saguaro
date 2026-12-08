# FIX-REPORT - port-maya-960 (fixes for REVIEW-RESULT.md)

Per-finding disposition: what changed, where it is, and why. The review's verdict was FIX-FIRST on the
card script only (the engine + docs commits c15444bfa / f77231ec7 are merge-ready as they stand); every
finding below is addressed - three changed, two deliberately not. All fixes verified CPU-only; no GPU,
no engine run, no nvidia-smi; everything inside the worktree (relative paths only); named-path commits,
no attribution lines. Commits on saguaro/q1-port-maya-960 over the reviewed head ff0e6c4fa:
674e59d06 the card script (findings 1-2), 457d34254 the report (finding 3), this report (dispositions).

## HIGH

### Finding 1 - the SPEED parser read the DONE lines from the engine log; the DONE lines never get there - FIXED (674e59d06)

The parser (scratch/port-maya-960/run.sh, run_arm) grepped the config's log for `^DONE ...`. The engine
prints its request lines (PP/T/DONE) to stdout (src/program/generate.cpp:2843 single-conversation, :3424
multi) and serve.server runs the engine with `stdout=PIPE` (consumed in-process) and `stderr=log`
(serve/server.py:1771-1772) - the log only ever holds the engine's stderr lines. The review proved this
empirically against the real StrataEngine wiring (scratch/review-port-maya-960/test_done_location.py +
fake_glm_engine.py: after a full request the log holds the two stderr lines and no DONE). On a real card
every arm would have printed `decode tok/s: q1 ?  q2 ?` (run.sh:289, the line the fix leaves in place)
and the verdict's SPEED row - the plan's 12-07 rule's grading input - would have pointed at numbers
never produced.

Changed (scratch/port-maya-960/run.sh, run_arm's parser): it now reads the engine's own per-request
decode lines, already on the log's stderr, one per request in arrival order (warm-up, q1, q2 - the same
`done[1:3]` skip carries over):

- `glm stat: decode X ms/tok (Y tok/s) | ...` (single conversation, the default, generate.cpp:2854)
- `glm multi: request N done (finish): X tokens in Y s (Z tok/s), ... running` (SAGUARO_GLM_SEQS>1,
  generate.cpp:3447)

The tok/s is taken from the line itself (nothing recomputed). The multi regex is anchored on `done (` so
the `glm multi: request N's prompt ... tok/s there` gap line (generate.cpp:4206) and the `glm multi mtp:`
lines cannot match. Also in run_arm: the engine log is truncated before each start (serve.server APPENDS
to it - a re-run with the same OUT would stack the previous run's stat lines on top and the warm-up skip
would grab stale ones); the header's SPEED paragraph, run_arm's comment and the dry description now say
the stat lines (the engine's stderr; DONE goes to its stdout).

Verified (CPU-only): `bash -n` clean; `MODE=dry` prints every command and writes nothing; the parser
(extracted verbatim from the script) run directly over synthetic logs in the exact engine formats -
single-conversation with tier-diag/skip/spec decoys: 133.33 / 138.89 (the warm-up's 125.00 skipped,
every decoy ignored); multi-conversation with the gap-line + mtp decoys: 128.00 / 116.40; a DONE-only log
matches nothing (the old input no longer parses - mode_ab would show `?`). Plus the full off-card ab
re-run described under finding 3. Evidence under scratch/port-maya-960/fixcheck/ (untracked, the house
pattern for scratch evidence).

### Finding 2 - the DONE regex only matched the multi-conversation shape - FIXED (same change, 674e59d06)

`^DONE\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)` is rid-first, and the default
serve is single-conversation (`seq_count()` = 1 unless SAGUARO_GLM_SEQS>1,
include/maya/core/glm_model.hpp:1025), whose DONE (generate.cpp:2843) is rid-less with `%.1f` ms fields -
`(\d+)` cannot match "100.0", so even a DONE line in the log would not have matched. The review's rule
for the finding-1 fix - "must not keep this regex" - is honored: the fix drops DONE parsing entirely. No
`DONE` regex remains anywhere in the card script; the two parsers are the engine's real stderr line
shapes, which exist in the log by construction.

## MEDIUM

### Finding 3 - the report overstated the card-script verification - FIXED (457d34254) + the harness re-wired

REPORT-port-maya-960.md item 6 claimed the ab verdict's branches were "exercised end to end" including
"the per-arm decode tok/s from the DONE parser (125.00 ...)". That held only against
scratch/port-maya-960/test/fake_server.py, which appended the engine's serve DONE lines to the config's
log itself (its old done_line, removed by this fix) - a wire the real engine does not have (finding 1:
the real engine's DONE goes to stdout, never to the log). The fake replaced serve.server AND the engine
in one process, so the real stdout/stderr split was never exercised, and the report did not disclose
this - the root cause of finding 1 shipping: the off-card test could not catch the bug as built.

Changed:

- The report (457d34254): item 6 no longer attributes the number to the DONE parser ("the log lines the
  fake wrote - see the correction below"), and a CORRECTION paragraph under item 6 records the finding,
  the review's empirical proof, the fix and the re-run results. The GPU-list bullet's "the DONE lines'
  tok/s" becomes the engine log's per-request stat lines' tok/s.
- The harness (scratch/port-maya-960/test/fake_server.py - left UNTRACKED per the house pattern the
  review itself verified: "the scratch evidence ... stays untracked under scratch/port-maya-960/ except
  run.sh, committed with -f"): the fake now writes to the log only the lines the real engine's log holds
  - the per-request `glm stat:` stderr line (generate.cpp:2854's format; 8 ms a token -> 125.00 tok/s,
  the same figure the old DONE wire produced) and, under SAGUARO_GLM_TIER_DIAG, the `glm tier diag`
  lines - and no DONE line anywhere. The unused rid counter goes with done_line; the header comment
  states the wire and the history (why the fake writing DONE itself is how the bug shipped unseen).

Re-ran the off-card ab end to end on the fixed script + fixed fake (CPU-only - the "engine" is the fake;
no model, no GPU, no engine binary; nice -n 19, one run at a time; PYTHON pointed at the in-worktree
test/pywrap wrapper, so run.sh's sanctioned /opt/llm/saguaro/.venv/bin/python knob was never evaluated):

- identical arms, REPEATS=2: exit 0; "EXACTNESS: bit-identical"; "decode tok/s: q1 125.00 q2 125.00" on
  every arm/rep (real numbers from the stat lines, not `?`); the arms' differing tier-diag lines, no
  WARN; every engine log holding three stat + three tier-diag lines and no DONE.
- differing arms: exit 0; "DIFFERS - first difference at character 38 of 45" / "37 of 44" + snippets +
  the CPU-lane caveat.

The other verdict branches (an arm's reps disagreeing -> exit 2, TIER_DIAG=0 placeholders, the
not-spilling WARN, warn_inert, ENVS reaching both arms) are untouched by this change and were exercised
on the original run; they do not read the parser's input.

## LOW / NITS

### Finding 4 - `admit_evict` is write-only - NOT changed (deliberate: upstream fidelity, the manager's call)

The review's own disposition: "Upstream ships the same write-only counter (34e45f68b), so the port is
faithful - adding it to the diag line would be a deviation, the manager's call, noted only." Changing it
here would break the port's fidelity proof (check_fidelity.py: every region byte-identical to upstream's
post-change text after the rename) for a display nicety the card script does not need - the TIER EVIDENCE
rows move with the switches either way (`RAM evictions` / `VRAM drops` columns). If the manager wants the
ADMIT eviction count on the diag line, it is a one-line addition to glm_fast_path.cu's tier-diag fprintf
(the counter is already incremented at glm_fast_path.cu:6142, field at src/core/glm_fast_state.hpp:840)
plus a re-run of check_fidelity.py with the new region noted as a disclosed deviation. Not done here,
per the review's framing; recorded so the decision is the manager's, as intended.

## INFO

### Finding 5 - stale device RAM-table window - no action (the review's own finding: inherent to upstream's design)

No change: the review verifies the `pt == 0` gate (glm_fast_path.cu:6128, the disclosed adaptation)
keeps provisional routes out, consistent with the free-slot scan beside it, and the T4 ab (plus a
`--parallel` run) is the evidence. The report's open question 4 already discloses the unproven concurrent
extras (CONV_EXPERTS/UNION/SHADOW, give-back/lend, DFlash2 verify windows, `--parallel`).

## What was NOT touched (and why)

- The engine (src/core/glm_fast_path.cu, src/core/glm_fast_state.hpp) and the docs (docs/SETTINGS.md):
  the review found them merge-ready ("faithful to upstream, default-OFF bit-identical by construction,
  locks/threads clean, gates pass"); no finding asks for a change.
- serve/qfn_engine.py: never edited by hand (the generated-file rule); no fix here touches engines/,
  serve/, saguaro.py, VERSION, CHANGELOG.md.
- PLAN-port-maya-960.md: stays uncommitted (its own rule; the run brief's precedence covers the reports).

## GPU tests left to the manager (none run here - no toolkit on this box, cards untouched)

Per class, after this fix - the SPEED rows now come from the engine log's per-request stat lines:

- **T4 sm_75 (4x) - APPLIES**: `MODE=build BUILD_KIND=cuda BUILD_ARCH=75` (the real sm_75 compile is owed
  - the stub syntax checks are not the compile), then `MODE=ab BIN=<this branch's maya>
  CFG=<a config that actually spills>` - identical tier lines = not spilling (WARN) - with
  `ENVS="SAGUARO_GLM_RAM_EVICT=lru"` to reproduce upstream's measured triple; grade EXACTNESS / SPEED /
  TIER EVIDENCE into plans/q1/PORT-RESULTS.md. The SPEED row is the fixed parser's output: the two
  questions' decode tok/s per arm, from the engine log's `glm stat:` lines (single conversation; the
  `glm multi: request N done` shape if SAGUARO_GLM_SEQS>1). If an arm shows `?`, its engine log holds no
  stat line for that request (the request produced nothing or the fast path was off) - do not grade that
  arm's speed; check the log first.
- **RX 9070 XT gfx1201 - build only**: `MODE=build BUILD_KIND=hip BUILD_ARCH=gfx1201`.
- **P40 sm_61 - build only**: `MODE=build BUILD_KIND=cuda BUILD_ARCH=61` (a CUDA 12.x toolkit; CUDA 13
  refuses sm_61).
- **Mac Metal - not applicable** (the review verified: the Metal build compiles src/metal/glm_metal*
  only; glm_fast_path.cu is not in the Metal library).
- The real nvcc/hipcc build of saguaro-glm on any class with a toolkit.

## Boundary disclosures

Everything ran inside the worktree, relative paths only; no path outside it was read, listed or written
by me (the off-card runs set PYTHON to the in-worktree test/pywrap wrapper, so run.sh's sanctioned
/opt/llm/saguaro/.venv/bin/python knob - the exception the review names - was never evaluated; the fake
server and the parser ran under python3). No GPU run, no engine run, no nvidia-smi; the cards were not
touched. No sub-agents; every step done in this session. The parser-check evidence (the extracted parser
+ the synthetic logs) stays untracked under scratch/port-maya-960/fixcheck/, and the off-card run outputs
under scratch/port-maya-960/out-fix/ and out-fix-differ/ - untracked, like all the scratch evidence
(the house pattern: run.sh alone is committed). Named-path commits (674e59d06 scratch/port-maya-960/run.sh,
457d34254 REPORT-port-maya-960.md, this report added with -f past the shared info/exclude that names it,
the house way), no Co-Authored-By / Claude-Session / Assisted-by lines.