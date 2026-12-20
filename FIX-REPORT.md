# FIX-REPORT - p3-mu1-quiet-point: the review's findings, fixed

REVIEW-RESULT.md (VERDICT: FIX-FIRST) carried out on `saguaro/q1-p3-mu1-quiet-point`. One FIX-FIRST finding and
all three nits fixed and committed, one commit per fix. Nothing in the review needed a decision only the manager
can make and nothing is blocked here, so no BLOCKED.md: the push stays the manager's job, which the review
itself judged satisfied by the commits on the local branch ("I do not block on it either").

## Finding 1 (FIX-FIRST) - the quiet detector counted asks POSTED, not gives that RAN

The plan's MAC NOTE (PLAN-p3-mu1-quiet-point.md:12): "the quiet detector must count only gives that RAN, not
asks posted (macOS can sit in warn for 10 min posting asks every 2 s that the drain declines)." The port had
copied the reference's pre-note regex verbatim, so a warn storm's posted-ask lines kept `last_move_ts` fresh,
`quiet_wait` burned its 240 s bound and every point FAILed "never reached a quiet moment" - the timing failure
the quiet-point method exists to eliminate.

What changed (commit 328dec3b0):

* tools/mu1_quiet.py - `MOVE_RE` drops the `mem\.pressure_mac_give` arm. That line is what the monitor POSTS
  when it asks (runtime/mem/include/saguaro/mem/pressure.hpp's `beat_mac`, verified in this tree), which the
  drain may decline at either gate (runtime/mem/include/saguaro/mem/unified_drain.hpp:144-157). A give that RAN
  logs `mem.unified_give{want=...,freed=N}` (unified_drain.hpp:167), which the regex's
  `mem\.unified_(give|coalesce|clear|regrow|kv_yield)` arm still matches, as do the arena's gave-back /
  grew-back / refill / give-way / K/V lines and the held-prompt's-buffers line - ran gives stay counted without
  the posted-ask arm. The module docstring and the regex comment now carry the note (what the regex counts and
  why a posted ask is not movement); the reference's "no give posted or run" (ref/p3-scenarios-mufix.sh:68) is
  named there as the pre-note method the note corrects.
* tools/test_p3_exit.py - the pin at the old :448 flipped, per the review: a posted-ask line
  (`mem.pressure_mac_give{level=warn,bytes=...,pool_used=...,given_total=...}` - the engine's own line shape)
  must NOT match, and `mem.unified_give{want=...,freed=...}` must. Plus one new end-to-end test pinning the
  note's scenario itself: asks posted at every read (the storm never stops) with the footprint steady - the
  point still reaches its quiet moment and passes. Verified both ways: under the old regex that storm never
  goes quiet (the point FAILs on the bound); under the new one it passes.

Follow-up left to the manager (from the review, unchanged): on the first live run, confirm from the run folder's
engine.log that none of the Mac-install-only lines (mem.unified_coalesce, mem.unified_kv_yield,
mem.unified_regrow_done - no source for them in this worktree) is emitted per POSTED ask; the first two are
already inside the regex's `mem\.unified_...` arm, and if any is emitted per posted ask it must not be counted.

## Nit 1 - the dead `$1==exe` arm in the engine-pid match

What changed (commit 47b70c4be): tools/p3_exit.py's generated scenario now matches `'$2==exe'` only - `$1` is
ps's numeric pid and can never equal a path, so the arm never matched (`$2==exe`, the command's first token,
does the work - the Mac reference script's own match). The failure mode is unchanged: no match is the named
"no engine process" FAIL, never a silent pass. This also resolves the report's open question on the match
("worth a glance on the first live run" - there is nothing left to glance at; the engine-pid match stays on the
manager's first-live-run list because the scenario's bash has only been `bash -n`'d and dry-run here).

## Nit 2 - the dead `M0=$(mark)`

What changed (commit a760413e5): the line is gone from the generated scenario. It was set after the at-load
point and never read (the reference's M0 feeds its arena-regrow half; the generated scenario has no use for
it). `mark()` is still defined and used by `M1`, which the give-way count reads - removal changes no behaviour.

## Nit 3 - the run folder's cleanup

What changed (commit 291dd08f0): the review's suggested kindness, taken - a cleanup note at the generated
scenario's last line: the run folder (`$GATE_OUT/run-mu1-reconcile-*`) is kept for inspection and never cleaned
up by the scenario; its cfg.json carries the install's api_key at rest under the user's cache, as the reference's
run folders do (the key never leaves the box and is never printed); remove the folder by hand once the results
are read. A comment only - the review judged leaving the folder as the reference does fine, and the fix does
not change that, it only says so in the script.

## What I ran (CPU only - no GPU, no engine, no nvidia-smi)

* `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_p3_exit` - **53 OK** (the module the plan's
  fake-feed tests live in, one module, run one at a time; the review's 52 plus the new warn-storm test). Run
  after each fix: the FIX-FIRST edit, then each nit.
* HIP syntax check (the brief names it runnable here, never defer; CPU-only, compile-only):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - **97 of 97 HIP compiles clean for gfx1201**
  (unchanged from the report and the review; this fix is Python-only in tools/ and touches no HIP source).
* `python tools/p3_exit.py mac --dry-run` - the mu1-reconcile scenario generates with every token substituted
  (no @TOKENS@ left), the cleanup note rides at its last line, `M0` and the dead awk arm are gone, arena-regrow
  is still NOT-RUN with its pointer without --mac-scenario. The generated script's `bash -n` is pinned by the
  test module (test_every_script_is_valid_bash) for every host and knob set. The three card hosts' check tables
  are untouched by these fixes (the diff is the mac-only mu1 scenario template and the sampler the review's
  finding named) and the test module pins their tables unchanged.

Output logs: scratch/fix1-test.log, scratch/nit1-test.log, scratch/nit2-test.log, scratch/nit3-test.log,
scratch/hip-syntax-check.log, scratch/mac-dry-run.log.

## GPU / live work left to the manager (I ran none - the cards serve other work)

* The mu1-reconcile scenario's first live run on the Mac (`python tools/p3_exit.py mac`): the scenario's bash
  (server start, engine-pid find, point/moving phases) has only been `bash -n`'d and dry-run here. On that run,
  also confirm the engine-pid match (`$2==exe`) and the Mac-install-only movement lines per finding 1's
  follow-up above.
* arena-regrow's live run - unchanged, still the manager's --mac-scenario script.

## Commits (this fix pass, on top of 35ea9b418)

* 328dec3b0  the FIX-FIRST: gives that RAN, not asks posted (tools/mu1_quiet.py + tools/test_p3_exit.py)
* 47b70c4be  nit 1: the dead `$1==exe` arm gone (tools/p3_exit.py)
* a760413e5  nit 2: the dead `M0=$(mark)` gone (tools/p3_exit.py)
* 291dd08f0  nit 3: the run folder's cleanup note at the scenario's last line (tools/p3_exit.py)