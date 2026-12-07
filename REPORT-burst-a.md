# REPORT-burst-a

Task: `PLAN-burst-a.md` - burst editing step A (exact, solo path, switch default off): the forward cursor
(re-locks onto unchanged text after an edit, DankAttn's +16 re-lock bonus within 512 tokens) and the streak
trigger (back-to-back full 8-row lookup windows without the MTP draft in between, inside today's
kVerifyMaxT = 8, no kernel changes), built on QFN's own suffix drafter / DraftPolicy behind
`SAGUARO_BURST_EDIT` (default 0), greedy tokens identical on vs off (unit tests off-card); QFN sm_75 build
into a new dir (nice -n 19); the tools + serve suites; no GPU - the manager runs the card A/B.

## What changed

Five commits on top of `saguaro/dev` (ec20e9978, the merge-base; dev is an ancestor of HEAD), named-path,
no attribution lines:

1. **`4d0042960` - the forward cursor (SuffixDrafter, design A's first half).** `SuffixDrafter` gains the
   burst-edit cursor: `kRelockWindow = 512`, `kRelockBonus = 16`, `set_burst_edit()` / `set_burst_active()`
   / `cursor()`. While the switch is on AND the streak gate is up, a `propose()` candidate whose end sits
   past the last locked match and within 512 tokens of it - the unchanged text that resumes after an edit -
   scores +16, so the lookup re-locks onto it instead of a stale match. The bonus lifts only real matches
   (`len >= min_match`, so a hash collision can never win on it), a match 16+ longer still wins, ties keep
   the newer as before, and the cursor follows every locked match while the switch is on (`reset()` and the
   switch off disarm it). **Off or gate-down, `propose()` is byte-identical to before** - the switch only
   reorders candidates; the verify pass is exact, so the greedy output is verification's either way.
2. **`262696226` - the streak trigger (DraftPolicy, design A's second half).** `kBurstStreak = 2`:
   `observe()` counts back-to-back FULL lookup windows (`lookup && t >= max_t_` - the policy's cap, 8 rows /
   kVerifyMaxT in the engine's construction) with no MTP draft in between; an MTP window, a partial lookup
   window or a chained window (`observe_chain()`, its MTP drafts) ends the streak. `burst_active()` (switch
   on + streak >= 2) is what the engine raises the drafter's gate on. The switch changes no pick.
3. **`1cdf7c574` + `3df835f9a` - the engine wiring (generate.cpp, solo paths).** `SAGUARO_BURST_EDIT`
   (=1, default 0; the `SAGUARO_SPEC_COST` idiom beside it) is read at both single-sequence constructions
   (serve :14585, the `--tokens-file` spec loop :27593) and raises both modes. Each propose site raises the
   drafter's gate from `policy.burst_active()` every round: the serial solo loop (:25562), the pipelined
   solo loop's `pick_lookup` (:25091 - the follow-up commit, so a pipelined request cannot inherit a stale
   gate from an earlier serial one) and the standalone spec loop (:27757). The batch/slot path is untouched
   (it never uses SuffixDrafter/DraftPolicy at all). No kernel changes, `--spec` stays capped at 8.
4. **`4d4a0e9b4` - the switch classified.** `tools/test_repeatable_switches.py` failed on the new read (its
   purpose: a new knob's coverage is a decision). `SAGUARO_BURST_EDIT` goes in NEUTRAL, as the other spec
   A/B arms do (SAGUARO_SPEC_COST & co): `--repeatable` does not touch it and it changes no greedy token.

**Design A's source.** `SURVEY-QFN.md` names a path outside the worktree
(`/data/llm/logs/opencode-dev/plans/...`) and the run brief refuses any read outside it, so it was left
unread (as the burst-replay run before it found - the survey is nowhere in the worktree or its history).
The design is implemented from the plan's own description (the +16 bonus, the 512-token window, the
back-to-back-full-8-row-lookup-windows streak with no MTP in between, kVerifyMaxT = 8, no kernel changes),
with the mechanics grounded in `REPORT-burst-replay.md` (read from this branch's git history, where the
DankAttn `BurstEdit` arm's behaviour is documented: cursor re-lock, the 8-draft chain cap, bursts rolling
back at the hunk by design). Where the survey could have said more, the open questions below name it.

**NOTICE.md: no credit added.** The plan credits DankAttn (MIT) *if code is ported*; no DankAttn code is
ported - it is not in the worktree (the burst-replay run vendored it under its own gitignored `scratch/`,
which does not survive here) - and this is the idea implemented from the plan's description, constants and
all. The code comments say so ("no DankAttn code is ported").

**The build.** QFN configured and built for sm_75 into a NEW dir, `scratch/build-burst-a-sm75`, under
`nice -n 19`: `CUDACXX=/usr/local/cuda/bin/nvcc cmake -S engines/qfn -B scratch/build-burst-a-sm75
-DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, then
`cmake --build ... --target strata -j 40` (the engine binary `saguaro-qfn`; the two spec test targets too,
for the house test routes). Configure fetched the pinned llama.cpp (ggml `3cf03257f`, matching
`third_party/ggml/VERSION.txt`) via FetchContent into the build dir (network; inside the worktree) and
turned the trellis MMQ overlay on. The build is clean of new warnings (the 270 in the log are the
pre-existing nvcc #128-D / layer.cpp ones; generate.cpp's single unused-variable warning predates this
branch). No GPU code was RUN: no CUDA/HIP test binary, no engine, no nvidia-smi - build only.

## Files

- `engines/qfn/include/strata/spec/suffix_drafter.hpp`, `engines/qfn/src/spec/suffix_drafter.cpp` - the
  forward cursor + re-lock (step 1).
- `engines/qfn/include/strata/spec/draft_policy.hpp`, `engines/qfn/src/spec/draft_policy.cpp` - the streak
  trigger (step 2).
- `engines/qfn/src/program/generate.cpp` - the switch's engine side: two constructions, three gate sites
  (step 3 + follow-up).
- `engines/qfn/src/spec/suffix_drafter_test.cpp`, `engines/qfn/src/spec/draft_policy_test.cpp` - the
  off-card unit tests (steps 1-2).
- `tools/test_repeatable_switches.py` - the NEUTRAL classification (step 4).
- `scratch/` (gitignored, not committed): the sm_75 build tree, its logs, the standalone test binaries.

## Tests run and their results

Run one at a time, CPU-only, under `nice -n 19`; the plan names the drafter/policy unit tests and the
tools + serve suites, and nothing else was run.

- `suffix_drafter_test` (standalone g++ build AND the cmake target in `scratch/build-burst-a-sm75`):
  **OK** - the new burst-a block: the re-lock takes the unchanged text past the edit; the gate down and the
  switch off are byte-identical to each other; the window's far edge (512 inside, 513 outside); a match 16+
  longer outranks the bonus; `reset()`/switch-off disarm the cursor; randomized gate-down identity plus
  re-lock soundness over edited histories (every proposal a real earlier continuation). Also **OK under
  ASan/UBSan**.
- `draft_policy_test` (standalone AND cmake target): **PASS** - the streak's arming and its three endings
  (MTP window, chained window, partial window), "full" relative to the policy's own cap (a 6-row run
  streaks at 6), no counting without the switch; and the on/off greedy-identity simulation - the engine's
  no-MTP solo loop under the in-tree `simulate()` round semantics over an edit-shaped corpus (a hunk
  between two copied stretches), a verbatim copy and novel text: the committed stream is the target in both
  arms and **identical on vs off**, with the re-lock armed on 13 of the copy corpus's 24 rounds (the
  identity check is not vacuous; the round counts happened to coincide on all three corpora). Also **OK
  under ASan/UBSan**.
- `python -m unittest discover -s serve -p "test_*.py" -t .`: **Ran 1749 tests - OK (skipped=24)**.
- `python -m unittest discover -s tools -p "test_*.py"`: first run **Ran 2371 tests - 1 failure**,
  `test_repeatable_switches.test_every_switch_read_is_classified` (the new `SAGUARO_BURST_EDIT` read
  unclassified - the guard working as designed); fixed by the step-4 commit, the module alone then **OK
  (5 tests)**, and the full suite re-run: **Ran 2371 tests - OK (skipped=33)**.
- `generate.cpp` `-fsyntax-only` (host g++, CUDA headers): **clean**, before each of the two commits
  touching it.
- The cmake-built `suffix_drafter_test` / `draft_policy_test` in the sm_75 build dir were the final-state
  runs (the spec sources did not change after step 2).

## GPU tests left to the manager

None were run (no card was touched). The card A/B the plan leaves to the manager:

1. **Greedy identity on the card** (the switch's contract): the same prompt/model/args twice,
   `SAGUARO_BURST_EDIT=0` vs `=1`, greedy - the `T` lines must match token for token (the unit tests prove
   it off-card; this proves it on a real model).
2. **Speed on edit-heavy work**: the production config's args (residency/kv included - `--spec` needs the
   device residency table) plus `SAGUARO_SPEC_TRACE=<file>` (one `T a sfx ms ...` line per round), the two
   arms back to back, on edit turns (the burst-replay corpus's `.hist.ids`/`.target.ids` shape, or live
   agent sessions): compare tok/s, the rounds and the sfx-window acceptance; `SAGUARO_SPEC_T_CYCLE` is not
   needed here (the switch moves window choice itself, the cycle pins it).
3. House card rules apply (CLAIM, windows, production between); the build to reuse or rebuild:
   `scratch/build-burst-a-sm75/saguaro-qfn` (sm_75, this branch's HEAD + the step-4 commit, which touches
   no C++).

```
SAGUARO_BURST_EDIT=0 SAGUARO_SPEC_TRACE=scratch/burst-a-off.txt nice -n 19 \
  scratch/build-burst-a-sm75/saguaro-qfn <the production config's args> ; done
SAGUARO_BURST_EDIT=1 SAGUARO_SPEC_TRACE=scratch/burst-a-on.txt  nice -n 19 \
  scratch/build-burst-a-sm75/saguaro-qfn <the same args> ; done
```

## Open questions

1. **The survey was not readable** (`SURVEY-QFN.md` outside the worktree, refused by the run brief - the
   same finding as burst-replay's open question 1). Design A is implemented from the plan's description and
   the burst-replay report's documentation of the DankAttn arm; if the survey pinned more (e.g. a different
   candidate set for the bonus, or the streak measured on the engine's window rows rather than the policy's
   `t`), the constants here are the plan's and the semantics are this run's documented reading.
2. **The replay's GO/STOP rule was inconclusive as written** (burst-replay: edit projects 1.09-1.17x,
   under the 1.5x GO bar; mixed +10..21%, over the ~3% STOP bar). That is exactly why the switch ships
   default-off: the card A/B above decides adoption, and the CPU projections say to expect a modest win on
   edit turns, not a leap.
3. **32/64-row burst economics still wait** on the prefill-path port (`--spec` is capped at 8 =
   kVerifyMaxT today; step A is "no kernel changes" by the plan). The streak's "full window" is the
   policy's own cap (8 in the engine's construction), so a future wider cap widens the streak's meaning
   with it.
4. **The batch/slot path is untouched** - it never uses SuffixDrafter/DraftPolicy (the two constructions
   are the serve loop's and the standalone spec loop's), so a batched deployment sees no burst editing
   even with the switch on. Whether batch slots should get their own drafter wiring is a later step's
   question.
5. **Rollback re-feed cost is unmeasured on the cards**: the replay found 73.8% of edit-set bursts roll
   back at the hunk by design (the re-lock's continuation runs into the pre-edit text); the in-engine
   analogue is a lookup window that verifies short - exact, but it spends a wide window's cost. The A/B's
   per-round trace prices it.
6. **Boundary disclosure**: one process-only slip - a single `ls /usr/local/` while looking for the CUDA
   toolkit (nvcc is not on PATH); no file outside the worktree was read, listed or written, and the only
   outside paths touched are the system toolchain the build invokes (`/usr/local/cuda/bin/nvcc`,
   `/usr/local/cuda/include` headers) and the venv python the suites run under
   (`/opt/llm/saguaro/.venv/bin/python`, the brief's own exception). The FetchContent clone landed inside
   `scratch/build-burst-a-sm75/_deps`.