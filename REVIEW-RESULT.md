MERGE-WITH-NITS

# Review - bl41: DeepSeek pipelined decode across a layer split (SAGUARO_DS4_PIPE, opt-in)

Diff reviewed: `0b0b8c4ff0c4fe62b286c0d5ba6a1ba6c5350539..HEAD` (942b1a585), against
PLAN-bl41-ds4-pipe-decode.md and REPORT-bl41-ds4-pipe-decode.md. Four commits: the three
code steps (017e6f843 per-slot host buffers, f00c05935 the two-group round, 6e584e758 the
settings) plus the report (942b1a585). Eight files, +899/-7: CMakeLists.txt,
docs/SETTINGS.md, src/ds4/ds4_main.cpp, src/ds4/ds4_model.cu, src/ds4/ds4_model.hpp,
src/ds4/ds4_pipe_sched.hpp (new), tests/ds4_pipe_sched_test.cpp (new),
REPORT-bl41-ds4-pipe-decode.md. serve/qfn_engine.py and serve/ are untouched (the
generated-file rule is satisfied - nothing to regenerate). No GPU was run for this review;
the CPU-only gates below were re-run here.

The port is faithful and conservative. No HIGH or MEDIUM finding. The feature is off by
default, the off path is behaviourally unchanged, the scheduler and the model-side steps
mirror upstream 1c39385e1 (and, where this tree has diverged - EP, READER, PREFETCH, elastic
- the port refuses or guards rather than guess), the threads and locks are sound, and the
one CPU test passes. The findings below are one LOW and a few nits/notes, none blocking.

## Findings by severity

### LOW

1. `pipe_make` leaks slot 1's buffers if it fails part-way and is retried
   (src/ds4/ds4_model.cu:26440). On an `halloc`/`dalloc` failure it returns false with
   `pipe_made` still false, so the next `pipe_submit` re-enters it and re-runs the
   allocations; the buffers allocated before the failure are overwritten by the
   `b.bounce.assign(devs.size(), nullptr)` / `p->h_ckv.assign(...)` resets and leaked.
   OOM-only path (the acts are cancelled on the failure, so behaviour stays safe), and
   upstream's `pipe_make` is structurally identical - this is upstream's trait ported as-is,
   not a port defect. Worth a free-on-failure or a `pipe_make_failed` latch if the pipe is
   ever enabled under memory pressure.

### Nits

2. Missing trailing newline in the two new files: src/ds4/ds4_pipe_sched.hpp (ends at line
   35) and tests/ds4_pipe_sched_test.cpp (ends at line 125) - both show "\ No newline at end
   of file" in the diff, while their siblings src/ds4/ds4_ep.hpp and tests/ds4_ep_test.cpp
   end with one. Cosmetic, but a deviation from the house style the port otherwise follows.

### Notes (upstream's shape, faithfully ported - no action implied)

3. kSplit's second group is deferred, not cancelled, if the first submit fails
   (src/ds4/ds4_main.cpp:3176): `if (pipe_put(ga) && pipe_put(gb)) pipe_take(); else
   pipe_drain();` - a false `pipe_put(ga)` short-circuits `pipe_put(gb)`, leaving gb's acts
   neither submitted nor cancelled; they are re-collected into `need` next round. It
   converges (an act is eventually submitted, cancelled by a later `pipe_put`, or ended by
   the normal kDrain path when the round drops under the bar), so no leak or starvation -
   but it is asymmetric with the report's "a failed submit or complete cancels the group's
   conversations". Upstream's split branch is byte-for-byte this shape, so the port matches
   it; noted so the manager does not read the deferral as a port bug.

4. `pipe_complete` clears `p.live` before waiting on the step
   (src/ds4/ds4_model.cu:26623-26625): `p.live = false;` precedes
   `cudaEventSynchronize(p.ev_head)`, so on a sync failure the slot is already marked not
   live while its step may still be queued. This is a fatal-CUDA-error path only (the acts
   are cancelled and the error printed, and a failed event sync means the context is
   compromised anyway), and clearing live up front is arguably correct (the step is broken
   either way); recorded for completeness.

5. The GPU-side safety of two groups in flight - the CPU lane answering in order from the
   one GPU that holds the lane layers, and the `2 * lane_n < kRing` mailbox bound - is a
   design property that cannot be exercised on CPU. The gates are conservative (EP, helper,
   `--tp`/threads, dumps, a failed peer all-reduce and ERNIE are all refused in `pipe_ready`,
   src/ds4/ds4_model.cu:26411) and the design matches measured upstream, but the greedy card
   check is the real gate. `DS4_PREFETCH` beside the pipe is allowed (not refused) and never
   run together here - the report's open question 3 names the mailbox ordering under two
   groups as the thing to watch; the card batch runs without it.

## Checks that passed

- Plan compliance: one commit per numbered step (step 2 buffers 017e6f843, step 3 rounds
  f00c05935, step 4 settings 6e584e758; step 1 is the report's section 1). The plan's EP
  question is answered explicitly - the pipe applies on a plain layer split only and is
  refused on top of SAGUARO_DS4_EP (REPORT section 1's table and the "EP question"
  subsection). SAGUARO_* naming: both settings read through `ds4_env`, which checks
  `SAGUARO_<name>` then the bare `<name>` (src/ds4/ds4_main.cpp:468, src/ds4/ds4_model.cu:
  16394), so `SAGUARO_DS4_PIPE` / `SAGUARO_DS4_PIPE_MIN` work with the house bare-name
  fallback; `pipe_setting` accepts only "1" (src/ds4/ds4_model.cu:26404) and `pipe_min`
  parses default 4 / floor 2 (src/ds4/ds4_main.cpp:2860), matching the SETTINGS.md rows
  (docs/SETTINGS.md:982-983). Default OFF.
- The report commit follows the house force-add convention: the shared info/exclude (outside
  the worktree, at the main repo's gitdir) names REPORT-*.md and REVIEW-RESULT.md, and
  bl35/bl36/bl38/bl42/bl45/bl47/bl48/pw1 all committed their reports the same way; the PLAN
  file stays untracked per the plan's rule (confirmed: `git ls-files` shows only the REPORT).
- Port fidelity, model side: `pipe_submit` (src/ds4/ds4_model.cu:26515) mirrors `step_runs`
  (:26677) - the same `seq_pos`/`el_cover` validation before `seq_park`, the same token/
  ctoks push, the same rollback on failure - omitting only the helper/EP windows (refused by
  `pipe_ready`), `prof_collect`, `cache_tick`, `seed_drafter` and the immediate head-stream
  sync (replaced by `ev_head` + the deferred `pipe_complete`), exactly as REPORT section 2
  claims. `pipe_sample` (:26644) mirrors `sample_multi` (:26963): the same SamplerParams
  fields, the same `sample_tokens` kernel, the same `+ row * g.vocab` row arithmetic; the
  only deltas are the pick stream (`pipe_st` vs `d.st`), the slot's own `logits`/`seqs`
  (vs `mrows`), and no `lp_pick` - sound because `lp_pick` is a no-op when logprobs are not
  requested (`if (lp_k < 0) return;`, :20175) and logprobs/logit_bias are vetoed under the
  pipe. `pen_rows`'s new stream argument defaults to null -> the head's own stream
  (:20126 region), so the existing callers are unchanged. The token readback
  (`cudaMemcpyAsync` + `cudaStreamSynchronize`, token or -1) matches `tok_back` (:20163).
- Port fidelity, scheduler: `pipe_action` (src/ds4/ds4_pipe_sched.hpp:27) reproduces
  upstream's order verbatim - the bar (`!ready || need + in_air < pipe_min` -> kDrain), then
  the tick, then the hold (`front_n > 0 && need_n > 0 && need_n + 1 < front_n`), then the
  split at none in flight (`front_n == 0`), then the submit - and the kSplit/kSubmit branches
  in the serve loop match upstream's `pipe_put`/`pipe_take`/`pipe_drain` shape. The held
  branch and the write loop's inflight skip match upstream verbatim; this tree has no
  `reap()` (the report's claim, confirmed by grep), and the write loop's stopped check
  (src/ds4/ds4_main.cpp:3104) plus the held branch's stopped check (:3096) cover what
  upstream's guarded `reap()` did.
- Feature OFF is behaviourally unchanged: `pipe_setting()` false makes `pipe_ready`
  early-return before the layer loop (src/ds4/ds4_model.cu:26411), so `pipe_ok` is false and
  the round takes kDrain -> `pipe_drain()` (pipe_q always empty) -> the normal round. The
  added guards are inert when off: `pipe_q.empty()` is always true (the elastic take /
  give-way at src/ds4/ds4_main.cpp:2993 and :2939 reduce to the old `bg == nullptr`),
  `inflight`/`held` are always false (the write loop at :3093-3102 and the give-way's victim
  scan at :3016 are unchanged in effect), and bind's `if (pipe_drain_fn) pipe_drain_fn()`
  (:2519 region) is a no-op drain. The one added per-round `m.pipe_ready()` call is a cheap
  early return when off. No output or model-call difference on the off path.
- Threads, locks, stdout: `round_turn` (the pipe ops) and `bg_start` both run inside the
  kTurn event under `InGate` (src/ds4/ds4_main.cpp:3582); the reader thread's
  `bind` -> `pipe_drain` runs under `read_enter`; the gate serialises the two, `pipe_ok`
  requires `bg == nullptr` (:3155), and `bg_start` drains first (:3428), so the reader
  thread's `bind` always finds `pipe_q` empty. No nested acquire of the non-reentrant gate
  (the pipe ops are CUDA-only and never re-enter it). The engagement line is printed once to
  stderr (`pipe_make`, src/ds4/ds4_model.cu:26470 region) and every pipe diagnostic is
  stderr-only - the T / DONE / DP / Monitor lines are written by the write loop before the
  pipe switch, and `pipe_take` only stages the next round's tokens, so no stdout line
  interleaving is introduced.
- Buffer bounds and lane scan: the head's logits are `kWin * g.vocab`
  (src/ds4/ds4_model.cu:5151) and `pipe_submit` enforces `n <= kWin`, so `pipe_sample`'s
  `p.logits + row * g.vocab` is in bounds (slot 1's logits are allocated the same size).
  `host_free` means "all experts in VRAM" (:24288), so `pipe_ready`'s `!host_free` lane scan
  (:26424) counts the CPU-lane layers consistently with the rest of the tree, and
  `pipe_complete`'s `lane` test (:26636 region) matches.
- Token flow: each token is written exactly once (the write loop prints `a.tok` when the act
  is neither inflight nor held) and consumed as a step input exactly once (`pipe_put` uses
  `a->tok`); inflight acts are skipped and held acts are re-collected without a rewrite, so
  no token is doubled or dropped across the submit/take/hold/held cycle. A `pipe_sample` of
  -1 (a CUDA error, already printed) cancels the act at the next round's write loop
  (src/ds4/ds4_main.cpp:3110).
- The test really exercises the change: tests/ds4_pipe_sched_test.cpp is pure (includes only
  src/ds4/ds4_pipe_sched.hpp) and covers off / under-minimum, the bar (4 engages, 3 of 4
  does not), the tick's precedence, the hold rule (`need + 1 < front`), the split at none in
  flight, the submit, the not-ready drain with a tick due, and a sweep over every
  (need, in_air, front) shape to 6 with each action's invariant. Re-run here: the CMake
  target was current at HEAD (ninja "no work to do") and printed "ds4_pipe_sched_test: all
  checks passed", rc 0; it also compiles standalone with `g++ -std=c++17 -Wall -Wextra -O2`
  at 0 warnings and passes. Registered in ctest (CMakeLists.txt:409-411) under
  MAYA_BUILD_TESTS, linked only against maya_warnings - no GPU, no CUDA.
- Build at HEAD: an incremental rebuild of the full `saguaro-ds4` target (the prior binary
  was stale only from a build-id regeneration after the report commit) recompiled
  ds4_main.cpp.o and relinked, rc 0 with no warnings; ds4_model.cu.o was already current.
- No secrets and no absolute paths outside the repo in the code diff (grepped the src/tests/
  CMake/docs changes for /data, /tmp, /opt, /home and key-like strings - none).
- The report's own disclosures are accurate and complete: the EP verdict, the DS4_READER /
  DS4_PREFETCH / elastic K/V rows, the logprobs/logit_bias veto (and its consequence for the
  KL arm), the elastic cancel-vs-length edge (an `el_cover` failure at submit ends the group
  "cancel" where a non-pipelined round would end it "length", src/ds4/ds4_model.cu:26552),
  PROF missing pipelined rounds, the tick's 64-window cadence, and the CHANGELOG line owed at
  merge. The seven open questions are reasonable.

## GPU tests left to the manager (NOT run here - no GPU, per the rules)

The plan's card batch (REPORT section 4), on a plain layer split (not `--tp`, not
SAGUARO_DS4_EP, no ERNIE, no helper GPU), mangonel clock-locked:

1. The engagement line at the first pipelined step (stderr): "saguaro ds4: pipelined decode
   (SAGUARO_DS4_PIPE): two steps in flight across the split's <n> GPUs" - absent with
   SAGUARO_DS4_PIPE=1 means a `pipe_ready` gate refused or fewer than SAGUARO_DS4_PIPE_MIN
   were ever ready at once.
2. Throughput + GPU busy: tools/ds4/parallel_test.py measure arms at 4 and 8 chats,
   SAGUARO_DS4_PIPE=1 vs 0 interleaved (at least two passes per arm), 256 tokens.
3. Greedy equivalence: the driver's `together` check (`--check-new 256 --spec 0`) at lanes 4
   and 8 - every conversation token-for-token what it gets alone. This is the real gate for
   the two-groups-in-flight ordering and the CPU-lane safety (notes 3 and 5 above).
4. If the greedy tokens differ: the KL against the live x live floor (REPORT section 4's
   procedure), remembering a pipelined step extracts no log-probabilities, so the
   distributions cannot come from a pipelined run.
5. A from-scratch full CUDA build of saguaro-ds4 (this review only re-ran the incremental
   rebuild), and the card batch's DS4_PREFETCH-beside-the-pipe arm if that combination is
   ever wanted (open question 3).

No code was edited for this review and nothing but REVIEW-RESULT.md is committed; no
attribution lines. REVIEW-RESULT.md is force-added past the shared info/exclude that names
this file, the house way for the task's review.