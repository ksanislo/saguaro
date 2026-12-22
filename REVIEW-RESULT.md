VERDICT: FIX-FIRST

# REVIEW-RESULT - batch-slots-regrow

Review of `git diff 44f97cb49..HEAD` (four code commits f44f02b20, 27baa2df8, f7fb9dae9, ded0a1695 + the report
commit 0b34b302a) against PLAN-batch-slots-regrow.md and REPORT-batch-slots-regrow.md. Every plan item is done
(see the conformance table), the mandatory gates pass here (HIP 101/101 + 82/82; CUDA build 0 errors; the plan's
gpu::fake test 30/30), and the feature-OFF path is byte-unchanged. The verdict is FIX-FIRST on three correctness
bugs in the late-placement path itself - all in code this branch ships, all fixable by the coder, none a manager
action, a missing tool or a scope decision (so no BLOCKED.md).

## Findings

### HIGH - the verifier's captured batch graphs are not invalidated when a late slot re-inits the arena (verify.cpp)

`init_slots` becomes re-callable on this branch, and the re-call re-allocates every buffer the captured batch
graphs bake in, but it never drops the cached graphs:

- the re-call re-maps the commit staging `h_commitb_`/`m_commitb_` (engines/qfn/src/core/verify.cpp:4516) and
  re-allocates the batch arena `arena_b_`/`commitb_`/`tail_snap_b_` (verify.cpp:4521-4527);
- it does NOT clear `exec_bm_`/`commit_bm_` (the whole function, verify.cpp:4455-4533, has no graph drop; the only
  clearer is `drop_host_graphs`, verify.cpp:3564-3628, called solely on a stale host epoch, which a re-init never
  raises), and the graph key `bkey(rows, S, hbase)` (verify.hpp:512-524) does not change across a re-init;
- so a later batch window whose `(rows, S, hbase)` layout matches a pre-regrow one reuses the STALE graphs:
  `capture_batch` returns the cached window exec (verify.cpp:4536-4537), `batch_launch` launches it and the cached
  commit exec (verify.cpp:5289-5291), and `commit_bm_` is reused the same way (verify.cpp:4583-4584, 5600-5608).

The stale graphs point at the OLD (leaked-but-allocated) buffers while the live code has moved to the new ones:

- the old window graph writes the indexer tail snapshot into the OLD `tail_snap_b_` (verify.cpp:2113), but
  `spec_spans` now reads the NEW `tail_snap_b_` (verify.cpp:5420) - the MTP tail is stale/garbage after a grow;
- the host writes each window's commit record into the NEW `h_commitb_` (stage_batch, verify.cpp:4998; the deferred
  path, verify.cpp:5577), but the old commit graph copies from the OLD `m_commitb_` into the OLD `commitb_`
  (verify.cpp:4605, 4631, 4709) and its kernel reads the OLD `commitb_` - it never sees the new record, so the
  commit applies a stale (or zero) kept-count / last-row / positions to the slot's running state.

Net: after an owed slot is placed, any window reusing a pre-regrow layout commits the wrong rows/positions into the
slot's recurrent state - silent session-state corruption (no crash: the old arena is leaked, still mapped). This is
reachable under exactly the incident's load (windows over subsets of the OLD slots recur while the new slot fills
in). The report discloses the arena LEAK (open question 5) but not that the cached graphs keep referencing the old
buffers. Fix: on the re-call, invalidate the batch graphs (drop the `exec_bm_`/`commit_bm_` entries, or call
`drop_host_graphs()`, or re-stamp the epoch) so the next window re-captures against the new buffers - and free the
old staging/arena rather than leaking them.

### MEDIUM - the re-init resets every slot's sampling, wiping an in-flight request's (verify.cpp)

The branch preserves the logit bias the admission set for the slots already there across the re-call
(verify.cpp:4480-4503), but `slot_sp_` - the per-slot SamplerParams - is reset to the verifier default by the
re-call: `slot_sp_.assign(slots.size(), sampling_)` (verify.cpp:4529; the default is greedy, temperature 0,
verify.cpp:905-906). `set_slot_sampling` is called once per request at admission (generate.cpp:22477, 22625,
23319) and read per window by `sample_rows` (verify.cpp:5078, 5148, 5214). So a request mid-decode with
non-greedy sampling (temperature > 0, penalties) flips to greedy on its next window once a late slot joins - its
output changes. Same class as the bias bug the coder fixed; sampling was missed. Fix: preserve `slot_sp_` across the
re-call for the slots already there, exactly as `slot_bias_` is.

### MEDIUM - a late slot's TurnHold is never wired to the session dir, so its write-behind turn save is dropped (generate.cpp)

The serve loop wires every slot's `TurnHold::dir` to the session dir ONCE at setup
(`for (TurnHold& h : turn_slot) h.dir = sdir.get();`, generate.cpp:20443, right after `sdir` is made at 20439).
The place hook grows `turn_slot` by the new slot (generate.cpp:17773) but the new `TurnHold` keeps `dir == nullptr`
(default, generate.cpp:12680). `TurnHold::reset` lands a queued write-behind save only `if (dir && track)`
(generate.cpp:12709-12712); with `dir == nullptr` it calls `forget()` and the queued save is dropped - and the
comment at generate.cpp:12676-12677 says those queued saves "are the conversation's only copy - dropping them lost
every rotated-out conversation (its next turn read from 0)". So on a late slot, a conversation switched out while a
turn save is queued loses that save and reads from 0 next turn. Narrow (needs session-dir on + a late slot + a
switch with a save queued) but real data loss. Fix: set `turn_slot[slot].dir = sdir.get()` where the slot is grown
(`sdir` is in scope at both the place hook, generate.cpp:17613, and `regrow_grown`, generate.cpp:24378).

### NIT - the old commit-staging host mapping is leaked too, and the report's warning claim is slightly off

- `mapped()` (verify.cpp:488-501) never frees a previous mapping; only `~Verifier` frees `h_commitb_`
  (verify.cpp:784). So the re-call leaks the old `h_commitb_`/`m_commitb_` pinned host mapping as well as the old
  arena. Bounded by the owed count, but the report's open question 5 discloses only the arena, not the host mapping.
  (Folding this into the finding-1 fix - free the old staging/arena on the re-call - closes it.)
- REPORT check 3 says the build's warnings are "the pre-existing set ... none is in a file this branch touched".
  When the branch's own translation units are force-recompiled (I did this), verify.cpp emits three unused-variable
  warnings (verify.cpp:1478, 1485, 4229). I confirmed all three lines are byte-identical in base 44f97cb49, so they
  are pre-existing and NOT introduced here - but they are in a file this branch touched, so the claim is imprecise.
  No action needed beyond the wording.

## What is right (checked, not just asserted)

- Feature OFF / everything-fits path is unchanged: `note_load` books nothing unless `placed >= 1 && wanted > placed`
  (slot_regrow.hpp:81-90); `step` returns false immediately when `owed() <= 0` (slot_regrow.hpp:102-103); the book
  is empty when `--batch` is off or the load placed every slot, so the park tick's `slot_regrow.step(park_clock())`
  (generate.cpp:24077) and the pressure clear's `note_freed()` (generate.cpp:17846) are no-ops; the driver grows
  only when `INFO batch_slots=N` outgrows `self.batch` (qfn_engine.py:1502-1504, server.py:12353-12355). Scenario C
  of the test pins this.
- The book never refuses or stops (D-041/D-044): a failed `place` keeps the debt, backs off `retry_s`, warns once per
  episode and returns (slot_regrow.hpp:102-131); requests are never refused for the shortfall.
- The place hook's carve/init/zero/budget/fit/host-fit order matches the load loop's (generate.cpp:6519-6594 vs
  17630-17690), the MTP drafter's load/bind/prepare order matches (6925-6948 + 12101-12119 vs 17716-17762), and a
  failed attempt undoes its partial carves whole (the `undo` lambda, generate.cpp:17622-17637).
- Every persistent per-slot table is grown: phase 4 (bs/slot_used/slot_skip_live/turn_slot/slot_text,
  generate.cpp:17769-17776) + `regrow_grown` (grow_waits/rows_ev/grp_of/adm_*/eidle_seen/kvp_slot,
  generate.cpp:24378-24391) + phase 3's `slot_mtp`/`slot_mtp_rows` push_back; the load-only `slot_buf` and the
  per-call locals (RestSlot/ConvCand/keep/seen/fast_flag/adm_slot_ses) need no grow; `idle_vram` is bounds-checked
  (evict_conversations.hpp:119-125) as the report says. `rows_ev` is created on demand (generate.cpp:19486).
- The gate `regrow_ok` (generate.cpp:24359-24366) is exactly the engine's `slot_waits` predicate negated
  (generate.cpp:20812-20814), and the serve thread launches the reads, so a clean gate means no read can start
  until the grow is done. (Residual: the async `batch_serve` thread - see the manager list.)
- Locks: `note_freed` runs outside `fp_mu` (the drain's lock scope closes at generate.cpp:17827); the driver's
  `_grow_slots` prints outside `slot_cv` (qfn_engine.py:1429-1441) and `slot_cv` is a Condition over an RLock
  (qfn_engine.py:2605), so nesting is safe; no nested acquire of a non-reentrant lock.
- stdout interleaving: the carrier is `protocol_printf` (one whole `write(2)` per line, protocol_out.hpp:7-109);
  the engine's log/warn hooks are one `fprintf`+`fflush` per line; the driver's grow line is a single flushed print.
- Generated-file rule: `serve/qfn_engine.py` IS the driver's source in this tree (its header, line 2: "This file is
  the source: edit it directly"); `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` do not exist, so
  the brief's generator note does not apply - the report's parenthetical (lines 144-146) is accurate. The two edited
  files are the right ones.
- The test really exercises the change: the fake card carries the placement (load and `place` hook both carve with
  `malloc_device`, the foreign grab counts via `live_device_bytes`), the three scenarios are the plan's own shapes,
  and the placed-late line is checked verbatim. I ran it: 30 checks, 0 fails, ctest rc 0.

## Plan conformance

| # | PLAN item (PLAN-batch-slots-regrow.md) | Status |
|---|------------------------------------------|--------|
| 1 | Slots that did not fit at load are owed, not dropped; the engine retries placing them when the memory frees | done (f44f02b20 book + f7fb9dae9 engine wiring) |
| 2 | On the memory runtime's free/give-back events where 1.4 has them; a periodic retry otherwise (every 10 s while short) | done (f44f02b20: `note_freed` on the pressure CLEAR, generate.cpp:17846; `retry_s = 10.0` fallback, slot_regrow.hpp:72) |
| 3 | One slot session per card at a time | done (f44f02b20: `step` places at most one slot per call, slot_regrow.hpp:99-131) |
| 4 | Logs each one placed ("--batch: slot N placed late: 16 of 16") | done (f44f02b20 `log_line` hook verbatim, slot_regrow.hpp:123-127; pinned by the test, slot_regrow_test.cpp:112-113) |
| 5 | Never refuse or stop over it (D-041/D-044: warn and go on) | done (f44f02b20: failure keeps the debt and warns once, never refuses/stops, slot_regrow.hpp:102-131) |
| 6 | Read how 1.4's memory runtime and the QFN slot-session code allocate first; port QFN's own design, say where it has none | done (REPORT lines 25-44 + slot_regrow.hpp:20-44: QFN has no late-placement design to port; reuses the memory runtime's CLEAR event and the park tick's pace) |
| 7 | Tests: gpu::fake card starts short and frees later -> all slots placed, a request served on a late slot; no change when everything fits at load | done (27baa2df8: slot_regrow_test, 3 scenarios; I re-ran it: 30/30, ctest rc 0) |
| 8 | CUDA build + CPU tests, no card | done (CUDA build rc 0, 0 errors, re-run by me; slot_regrow_test CPU-only, re-run by me) |
| 9 | Commits on the local branch | done (f44f02b20, 27baa2df8, f7fb9dae9, ded0a1695 + report 0b34b302a; push is the manager's, per REVIEW-BRIEF) |

All nine plan items are done. The FIX-FIRST verdict is from the three correctness findings above, not from a missing
or deferred plan item.

Rules checked: D-041, D-044 (warn and go on; never refuse or stop over the shortfall - verified the book never
refuses/stops and no request is refused for it), D-008 (K/V first, then experts - the CLEAR the book rides regrows
K/V first, generate.cpp:17845). Note: plans/arch-next/SPEC-saguaro.md is not present in this worktree, so the rule
ids are those the PLAN and REPORT name.

## Checks I ran myself (CPU only, no card touched; cards hidden, TMPDIR under scratch/)

1. HIP syntax check (the mandatory gate): `tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml
   .../llama.cpp-3cf03257 --arch gfx1201 -j 16` -> "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for
   gfx1201", rc 0 (scratch/review/hip-check.log). Matches the report.
2. CUDA build (compile only, never run): the existing scratch/build-cuda configure (CUDA 13.1.115, sm_75, Release,
   MAYA_BUILD_TESTS=ON) rebuilt to rc 0 with 0 errors; `qfn/saguaro-qfn` linked, 117,769,304 bytes (matches the
   report). I then force-recompiled the branch's own translation units (touched generate.cpp, verify.cpp,
   slot_regrow.hpp, slot_regrow_test.cpp): clean, rc 0, the only warnings in a touched file are the three
   pre-existing unused-variable ones (Nit). Logs: scratch/review/cuda-build.log, cuda-build2.log.
3. The plan's named test, `slot_regrow_test`: `ctest -R ^slot_regrow_test$` rc 0; the binary prints
   "slot_regrow_test: 30 checks, 0 fails". CPU only (gpu::fake). Matches the report.
4. `py_compile` clean on both edited driver files (serve/qfn_engine.py, serve/server.py).

I did not run the GPU/engine binaries or any card load, per the brief; the report's full-serve-suite stall is
claimed pre-existing/environmental and I did not re-run it (it is not a plan-named module).

## GPU / card checks left to the manager (no card here)

The report's five (late budget add against an open expert cache; init_slots re-init under a live serve with a biased
request; the gate under continuous load; the MTP drafter's late bind; the driver's room wait end to end) stand. The
three findings above add three that the card run must specifically cover once the coder fixes them:

1. After a late slot joins, a batch window that reuses a PRE-regrow `(rows, S, hbase)` layout must re-capture (not
   reuse a stale graph) - confirm the commit record and the MTP tail come from the new buffers (finding 1).
2. A request mid-decode with non-greedy sampling must keep its sampling across a late placement (finding 2).
3. A late slot whose conversation is switched out with a turn save queued must land that save, not drop it
   (finding 3).