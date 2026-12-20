VERDICT: MERGE

# REVIEW-RESULT - p3-mu1-quiet-point (re-review after the fix pass)

Review of `git diff ac3ceceec1b1dd830fc0394b991b75787db5b81b..HEAD` (10 commits: cf21dc9a5 the sampler, 0862b96cd
the wiring + tests, 66bb699fc the report, 955ab0149 + 35ea9b418 the BLOCKED.md add/drop, 328dec3b0 the FIX-FIRST
fix - the plan's MAC NOTE, 47b70c4be / a760413e5 / 291dd08f0 the three nits, 8b99a30ae the FIX-REPORT) against
PLAN-p3-mu1-quiet-point.md, REPORT-p3-mu1-quiet-point.md and FIX-REPORT.md. Read-only: I edited no code. The
previous round's verdict was FIX-FIRST on one finding (the MAC NOTE) plus three nits; this round verifies the fix
pass and re-runs the checks.

## What I ran (CPU only - no GPU, no engine, no nvidia-smi)

* `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_p3_exit` - **53 OK** (the FIX-REPORT's count: the
  review's 52 plus the new warn-storm test). One module, one run. Output: scratch/review-test.log.
* HIP syntax check (the brief names it runnable here, never deferred): `python3 tools/hip_syntax_check.py
  --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16` (TMPDIR under scratch/) - **97 of 97 HIP compiles clean for gfx1201**, exit 0 (matches both reports;
  the diff is Python-only in tools/ and touches no HIP source). Output: scratch/review-hip-check.log.
* The FIX-REPORT's "verified both ways" claim on the warn storm, independently (scratch/storm_check.py): under
  the NEW MOVE_RE a posted-ask line does not match and the point reaches its quiet moment and passes (waited
  3.0 s); under the OLD regex the same storm never reaches quiet and the point FAILs on the bound. The fix
  changes the behaviour exactly as claimed, in both directions.
* Feature OFF unchanged: `--dry-run` for mangonel / mortar / paul / mac with the HEAD tool and with the base
  commit's tool (scratch/base/, the base p3_exit.py over the unchanged tools/ deps): the three card hosts are
  **byte-identical** to the base; mac's single diff hunk is exactly the mu1-reconcile section (NOT-RUN -> the
  generated scenario, the intended change); arena-regrow keeps its NOT-RUN pointer (no arena-regrow line in the
  mac diff). The generated script carries no leftover @TOKENS@ (0 matches). Diffs: scratch/dry-*.diff.
* Engine-source claims behind the fix, re-verified in this tree: `mem.pressure_mac_give` is logged by the
  monitor when it POSTS the ask (runtime/mem/include/saguaro/mem/pressure.hpp:667, before `post_` at :670);
  a give that RAN logs `mem.unified_give{want=...,freed=N}` only when freed > 0
  (runtime/mem/include/saguaro/mem/unified_drain.hpp:167); the drain's decline gates log nothing MOVE_RE
  matches (gate 1 `mem.unified_skip` logged once per high episode, unified_drain.hpp:151-157; gate 2
  `mem.unified_dry`, :163-165 - neither arm is in the regex). The ran-give vs posted-ask distinction the note
  names is real in the code.
* The point's bars still mirror the engine's own (unchanged by the fix pass): gap sign `footprint_gap =
  footprint - ledger` (runtime/mem/include/saguaro/mem/reconcile.hpp:188, so agree = -gap - diff,
  tools/mu1_quiet.py:140) and the 256 MiB host bound (reconcile.hpp:132-133, kDefaultHostBound).
* Diff scope and hygiene: 5 files (tools/mu1_quiet.py, tools/p3_exit.py, tools/test_p3_exit.py, the two
  reports); **serve/qfn_engine.py untouched**; no Co-Authored-By / Claude-Session / Assisted-by trailers on any
  of the 10 commits (checked the trailers); no secrets in the diff (the api_key is read in-process, sent as
  x-api-key, never printed; the run folder's cfg.json copy carries it at rest under the user's cache, as the
  reference does - now said in the scenario's last-line note).

## The fix pass, item by item

### FIX-FIRST 1 (the plan's MAC NOTE) - FIXED, verified (328dec3b0)

PLAN-p3-mu1-quiet-point.md:12 (binding): "the quiet detector must count only gives that RAN, not asks posted
(macOS can sit in warn for 10 min posting asks every 2 s that the drain declines)."

* tools/mu1_quiet.py:70-71 - MOVE_RE now starts at `mem\.unified_(give|coalesce|clear|regrow|kv_yield)`: the
  `mem\.pressure_mac_give` arm is gone. The module docstring (:7-13) and the regex comment (:63-69) carry the
  note - what the regex counts, why a posted ask is not movement, and that the reference's "no give posted or
  run" (ref/p3-scenarios-mufix.sh:68) is the pre-note method the note corrects.
* tools/test_p3_exit.py:458-479 - the old pin flipped per the review's instruction: `mem.pressure_mac_give{...}`
  (the engine's own line shape, pressure.hpp:667) is now on the must-NOT-match side, and
  `mem.unified_give{want=...,freed=...}` (unified_drain.hpp:167) on the must-match side. This is the change the
  previous review directed, not a weakening: coverage went UP (a new test below).
* tools/test_p3_exit.py:384-400 - the new end-to-end test pinning the note's scenario: asks posted at every
  read (the storm never stops) with the footprint steady - the point still reaches its quiet moment and passes.
  I re-ran both regexes against it myself (above): old FAILs on the bound, new passes.
* The follow-up the previous review left with the manager stands (both reports carry it): on the first live run,
  confirm from the run folder's engine.log that none of the Mac-install-only lines (mem.unified_coalesce,
  mem.unified_kv_yield, mem.unified_regrow_done - no source for them in this worktree) is emitted per POSTED
  ask; the first two are already inside the regex's `mem\.unified_...` arm.

### Nit 1 (the dead `$1==exe` arm) - FIXED, verified (47b70c4be)

tools/p3_exit.py:331 - the engine-pid match is `'$2==exe'` only; the numeric-pid arm is gone. The failure mode
is unchanged (no match -> the named "no engine process" FAIL, never a silent pass). The report's open question on
the match is resolved - nothing left to glance at.

### Nit 2 (the dead `M0=$(mark)`) - FIXED, verified (a760413e5)

The line is gone from the generated scenario. `mark()` is still defined (tools/p3_exit.py:344) and used by
`M1=$(mark)` (:380), which the give-way count reads (:388) - removal changes no behaviour.

### Nit 3 (the run folder's cleanup note) - FIXED, verified (291dd08f0)

tools/p3_exit.py:416-419 - the scenario's last line is now a comment: the run folder is kept for inspection and
never cleaned up, its cfg.json carries the install's api_key at rest under the user's cache (as the reference's
run folders do; the key never leaves the box and is never printed), remove it by hand once the results are read.
A comment only - no behaviour change; `bash -n` still pins the script (test_every_script_is_valid_bash, in the
53 OK).

## Verified clean (carried from the previous round, re-checked where the fix pass touched)

* Correctness: the port is faithful to the manager's ruling (12-20 02:58) and the reference in every bar and
  comparison - 256 MiB point bar, 64 MiB agreement (gap sign confirmed above), 64 MiB / 3 s footprint
  steadiness, 8 s quiet, 240 s bound, 5 s watcher, every-sample-within-bar-and-at-least-one moving verdict;
  quiet_wait is p3lib's quiet in shape; the four points / two ~100K conversations / drop + 90 s / give-way count
  match the reference scenario; the CLI never tracebacks - a failed read is the phase's FAIL
  (tools/mu1_quiet.py:448-453, :490-491).
* Feature OFF unchanged: the three card hosts' dry-runs byte-identical to the base (above); mac's diff is exactly
  the mu1-reconcile section; arena-regrow keeps its NOT-RUN pointer and script path (p3_exit.py:478-490; pinned
  by the tests).
* Generated files: serve/qfn_engine.py untouched (the diff is 5 files, none of them generated).
* Locks / threads / stdout: no locks or threads in the new code; the scenario's watcher writes only its gap
  file, say/point/moving_verdict append to steps.txt through tee, the samples ride after ===P3-MEASURED=== and
  raw_decode tolerates the trailing PASS line (p3_exit.py:596-607, pinned by the RunHost test at
  test_p3_exit.py:629-656).
* Tests exercise the change: the plan's three named cases are all there - quiet point passes, point under
  movement never reaches quiet and FAILs, disagreeing engine gap FAILs (tools/test_p3_exit.py:328+ Mu1Quiet) -
  plus missing gap, past-bar, unreadable footprint, the moving verdict, the bars/timing constants, the regex
  (both directions), the /metrics reads, the generated script's content and `bash -n`, and the samples riding
  into the results file. No assertion was weakened; the one flipped pin is the fix the previous review directed.
* No paths outside the repo at generation time (the scenario writes only under the install's $BETA and the user
  cache - nothing in the tree), no secrets in the diff, no attribution lines on the 10 commits.
* The reports' own claims check out: 53 OK, HIP 97/97, dry-runs intact, the fix commits match the FIX-REPORT's
  list (328dec3b0, 47b70c4be, a760413e5, 291dd08f0).

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | "put that method into tools/p3_exit.py's mu1-reconcile ... replacing the script-side instant comparison" | done - cf21dc9a5 + 0862b96cd: mu1-reconcile is the tool's own generated quiet-point scenario (p3_exit.py:272 template, :423 generator, :481 wiring); the script-side instant comparison is gone (mu1-reconcile is no longer a --mac-scenario check; the ref/ scripts stay outside the tree). The method as ported now carries the MAC NOTE (item 5). |
| 2 | "(and arena-regrow where it shares the sampler)" | done (n/a, correctly judged) - arena-regrow does not share the sampler: its verdict is the arena growing back off the engine log (MU-2; ref/p3-scenarios-mufix.sh:133-171 has no quiet-point or reconcile step). It stays the manager's --mac-scenario script, unchanged and pinned (p3_exit.py:130-135, :482-490; the report documents the ruling). |
| 3 | "tests with a fake metrics/footprint feed (quiet, moving, disagreeing engine gap = FAIL)" | done - 0862b96cd + 328dec3b0: Mu1Quiet (tools/test_p3_exit.py:328+) - quiet passes, moving never reaches quiet and FAILs, disagreeing gap FAILs; plus the absent-engine-gap, past-bar, unreadable-footprint, moving-verdict, bars, regex and reads pins, and the warn-storm test the note names. |
| 4 | "Named paths, plain messages, no attribution lines" | done - the three named tools/ paths; plain-text messages; no Co-Authored-By / Claude-Session / Assisted-by trailers on the 10 commits (checked). |
| 5 | MAC NOTE 12-20 05:11 (binding): "the quiet detector must count only gives that RAN, not asks posted" | done - 328dec3b0: MOVE_RE drops the posted-ask arm (mu1_quiet.py:70-71), the pin flipped and the storm pinned end to end (test_p3_exit.py:384-400, :458-479); I re-ran both regexes against the storm myself - old FAILs on the bound, new passes. The previous round's FIX-FIRST is resolved; the Mac-install-only-lines follow-up stays with the manager (first live run). |
| 6 | "push" | done (per the brief) - the push is the manager's job; satisfied by the commits on the local branch saguaro/q1-p3-mu1-quiet-point (cf21dc9a5..8b99a30ae). The coder's BLOCKED.md on it was added and then dropped (955ab0149, 35ea9b418) - correct. Not a block, not FIX-FIRST. |

Rules checked: MEM-3 (the reconcile gap vs phys_footprint - the 256 MiB host bound the point's bar mirrors,
reconcile.hpp:132,188), MEM-9 (the unified drain: "the pressure thread posts, it never acts" - the ran-give vs
posted-ask line distinction the note names, unified_drain.hpp:1-31,167), MEM-14 (the Mac pressure sampler - the
warn-storm ask posting the note describes, mac_pressure.hpp:1-32, pressure.hpp:630-670), OBS-3 (the /metrics
reconcile gap figure the moving check reads, reconcile.hpp:208-222), VER-6 (this review's conformance pieces).
The diff is tools-only: it changes no SPEC-governed code (spec.lock names no p3_exit/mu1_quiet pin; the three
tool files carry no @rule tags). Note: plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are not in this
worktree - the rule ids above come from spec.lock and the in-tree citations (unified_drain.hpp:3,
mac_pressure.hpp:2-3, reconcile.hpp's MEM-3/OBS-3 references).

## GPU / live work left to the manager (as the reports list it - I ran none)

* The mu1-reconcile scenario's first live run on the Mac (`python tools/p3_exit.py mac`): the scenario's bash
  (server start, engine-pid find, point/moving phases) has only been `bash -n`'d and dry-run here. On that run,
  also confirm the engine-pid match (`$2==exe`) and the Mac-install-only movement lines per finding 1's
  follow-up.
* arena-regrow's live run - unchanged, still the manager's --mac-scenario script.