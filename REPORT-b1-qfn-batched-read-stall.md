# B1 — QFN deadlock: a batched prompt read stops beside 7 decoding chats — report

Branch `saguaro/q1-b1-qfn-batched-read-stall`, base dev `c13dfb561`. Nine commits
(`32b1c4006`..`c35bf359f`) plus this report, all CPU-only; no GPU was touched (nothing CUDA/HIP was built or run here — no toolkit in this
worktree, per the rules). `engines/qfn/serve/server.py` untouched, `serve/qfn_engine.py`
re-extracted with `tools/saguaro/extract_qfn_engine.py`: byte-identical (153 definitions).

## The finding (the plan's "find the wait")

The stall line was set by `core::progress_at("reading the prompt (batched): finishing the
chunk from token", p0)` — `engines/qfn/src/prefill/prefill.cpp` in `Prefill::run_impl` —
so the parked thread is inside the span between that line and the run's next progress
write. Full inventory of that span, as now documented at both sites (generate.cpp above
the `between_chunks` hook, prefill.cpp at each wait):

1. the hand-off download on the stage's compute stream — `cudaEventSynchronize(hand_done)`
   with SAGUARO_HANDOFF_PIPE, or the whole-chunk `cudaStreamSynchronize` without it
   (the live config sets neither HANDOFF_PIPE nor DECODE_WINDOWS, so the incident parked in
   the whole-chunk sync form of 1 or in 3);
2. `stage_cb` / `seg_report(false)` — per-stage checkpoint callbacks (no-ops at this chunk);
3. **`next_run_.get()`** — the successor's previous chunk, a `std::future` whose task (or
   `HandWorker` queue slot) parks on its own waits one stage deeper and on GPU syncs; the
   only *unbounded host-side* wait of the span;
4. the successor step's `between_chunks` — the decode-turn gate (`run_impl`'s `step` lambda,
    `next_->between_chunks(...)` in prefill.cpp → generate.cpp's hook, installed only when
    `SAGUARO_BATCH_READS_DECODE_WINDOWS > 0`);
5. ahead of the line: the expert-stream `issuer.join()`; behind it: the last stage's
   finish/end syncs, the queue's `drain_jobs()`, and the admission pump's `setup.join()`.

**The wait that never got its signal is (4).** `SAGUARO_BATCH_READS_DECODE_WINDOWS`'s gate
was the only wait of the span with no wake-up attached: a 500 µs sleep loop around
`br_turn`, and its hold protocol — `br_holds`, meant to show the pumping thread which
stages were parked — had lost both its decrement and its reader (`fetch_add` once, never
read anywhere). A parked stage was invisible, and its release depended entirely on the
pump happening to poll `br_tick` again; every turn change was a store nobody signalled.
Two real defects in the same path rode along: the queue worker's gate-skip checked
`urgent && taken == 0`, so an urgent short read whose first share had already gone into a
long shared chunk — exactly the piece `plan_batch` still fast-lists while `left <= FAST` —
waited a whole decode turn for its rest; and `~GateOff`'s "a drain never waits on a gate"
promise rested on a 500 µs poll noticing the cleared flags.

**Caveat, stated plainly:** the incident card runs `SAGUARO_BATCH_READS_DECODE_WINDOWS=0`
(the fit tool's live env), so the gate was *not installed* at 23:47:11 — the parked wait
that night was one of 1/3/5, and the evidence (427 MiB free when the request began — the
report itself flags that as #2065's paging threshold; every pool `60 of 60 done`, host
idle; the #267 release printing "the GPU finished in 0 ms" at the abort) says the GPU-side
half of the chain stopped being woken, not the CPU-side half. No purely host-side lost
notify can be proven from this one log — which is exactly why the plan's third request
exists, and it is implemented in full: every wait in the span is now named, so the next
occurrence's line says *which* primitive held the thread and for how long, at 30 s while
it is still warning and at 60 s in the stop's report.

## The fix

- `engines/qfn/include/strata/program/br_gate.hpp` (new, header-only, device-free):
  `BrGate` — `live` / `turn` / `holds` with a mutex + condition_variable; `wait_open(cap)`
  parks (bounded, as before — the cap stays the backstop) and every `set_turn` / `set_live`
  stores under the mutex and `notify_all`s, so the release *is* a signal; `holds` counts
  parked stages for real (inc on entry, dec on exit). `br_urgent_queued(urgent, taken,
  tokens, fast)` — the skip rule: never-started, or sliced with at most the FAST share
  left (aligned with `plan_batch`'s fast-list condition); nothing queued left → false.
- generate.cpp: the `between_chunks` hook parks in `br_gate.wait_open` under
  `ProgressWait("the decode-turn gate (SAGUARO_BATCH_READS_DECODE_WINDOWS)")`; the three
  `br_turn.store`s in `br_tick`, both `GateOff` stores and the run's `set_live` go through
  the gate; the old `br_gate_live` / `br_turn` / `br_holds` statics are gone.
- prefill.cpp: the queue worker's urgent scan calls `br_urgent_queued` (with
  `batch_fast().tokens`), and the span's waits are named: the hand-off download (both
  forms), `next_run_.get()` ("the previous chunk on the next card (hand-off chain)", also
  in `drain_pipeline`), the finish sync, the end sync, the issuer join, `drain_jobs`.
- generate.cpp admission pump: `setup.join()` names its wait ("the admission's set-up
  thread (restore / drafter idle)").
- progress.hpp: `Progress` grows `waiting` / `waiting_since_ms` / `waiting_said` with
  `progress_wait` / `progress_wait_end` / RAII `ProgressWait` (relaxed stores only).
- generate.cpp watchdog: `stage_text()` appends `" - waiting on <primitive> for <N> ms"`
  (feeds the stop line, the #31 stall report's first line, and the generate-loop's line),
  and at **half the limit** the watchdog prints the wait's name once as a warning — a
  legitimately slow paging card keeps its full 60 s; a lost wake-up is named before
  anything dies.

Behaviour with the gate off (the live config): the only differences are the two relaxed
stores around the named syncs and the new report text — the urgent scan and the gate code
never execute unless `between_chunks` is installed. No read-path logic changed.

## Files

- `engines/qfn/include/strata/program/br_gate.hpp` (new)
- `engines/qfn/include/strata/core/progress.hpp`
- `engines/qfn/src/prefill/prefill.cpp`
- `engines/qfn/src/program/generate.cpp`
- `engines/qfn/tests/program/br_gate_test.cpp` (new)
- `engines/qfn/CMakeLists.txt` (test registered beside `batch_gate_test`, include-only, no GPU)
- `CHANGELOG.md` (the 1.2.9-draft line)
- `REPORT-b1-qfn-batched-read-stall.md` (this file)

Commits: `32b1c4006` step 1 (finding + header), `e02886aec` step 2 (fix wired),
`70ceedcbb` step 3 (CPU test), `77ccb340f` step 4 (CHANGELOG), `fd12a4e16` + `6829975fc` +
`9042fec36` step 5 (watchdog names the wait at half-limit; ordering + flush fixes),
`357bc0ca6` step 3b (test drives real parks), `c35bf359f` nit (comment direction).

## Tests run here (CPU only, one at a time)

- `br_gate_test` — built `g++ -std=c++20 -O2 -Wall -Wextra -pthread -I engines/qfn/include`
  (zero warnings) and run 5×: `br_gate_test: ok` every time (~1 s per run: the
  signalled-release sleeps plus the 4-stage × 40-crossing pump interleave). Covers: open-rule truth
  table; a parked stage woken by `set_turn(0)` far inside its cap with `holds` 1-while-
  parked and 0-after (the old counter never returned: pinned); `set_live(false)` releasing
  a parker (drain-never-waits-on-a-gate, now provable); the cap as backstop; the urgent
  rule table (sliced-FAST skips, fully-taken and FAST-off do not); the interleave with
  urgent slices at 1-in-5 — nothing parks to its cap, at least one genuine park is
  exercised, holds ends at 0.
- Header syntax TU (`scratch/b1_scan.cpp`: progress.hpp + br_gate.hpp + the urgent-scan
  expression as wired in prefill.cpp): compiles clean, runs.
- `tools/saguaro/extract_qfn_engine.py` re-run: byte-identical; `serve/qfn_engine.py`
  compiles (`py_compile`).
- Not runnable here (need the CUDA toolchain, absent by rule): `batch_reads_test`,
  `prefill_plan_test` (untouched code; `Prefill::plan_batch` semantics unchanged — the
  urgent *scan* fix is outside it), and everything under `SAGUARO_BUILD_TESTS` — CI/manager.

## Left to the manager (GPU — none of it was run here)

1. Build `engines/qfn` (CUDA sm_75; HIP syntax pass — the new headers are pure std C++,
   generate.cpp/prefill.cpp gain no CUDA-API names outside the existing syncs).
2. The 8-conversation replay of 12-02 23:47 with the live config (BATCH_READS=1, MAX=8,
   SLOT_ADMIT_MULTI, FAST_LANE, PIPED_MTP_MAX=4, DECODE_WINDOWS=0, --parallel 8): no
   regression; if it stalls again, the line now ends `waiting on <primitive> for <N> ms`
   and the 30 s warning names it before the kill — record which primitive it says.
3. The same replay with `SAGUARO_BATCH_READS_DECODE_WINDOWS=2` (the gate ON, never
   exercised by this incident): decode turns still start/stop at the documented cadence
   ("decode turn N" lines), a short chat read's first token does not wait a turn
   (FAST_SHRINK + the sliced-urgent skip), and no stage parks past its cap.
4. The named-wait plumbing end to end on a card: `SAGUARO_TEST_VERIFY_STALL=3` (the #267
   hook in verify.cpp) while a batched read runs — confirm the 30 s "waiting on ..."
   warning and the 60 s stop line carry the wait name and sane ages.
5. The standing batch card suites unchanged: the 4x T4 8-agent load and `--bench
   --compare` parity (reads take no extra syncs, so bits and rates should be identical;
   the only new per-chunk cost is two relaxed stores around existing syncs).

## Open questions

- **Which primitive held the thread on the 12-02 night.** Host-side I can only bound the
  span: with DECODE_WINDOWS=0 the remaining unbounded waits are `next_run_.get()` and the
  GPU syncs it transitively waits for — and the report's own 427-MiB line (#2065's paging
  threshold) plus "0 layers served" point at a card-side wait whose event never fired
  (hand-off download / successor chain), not at a CPU-side lost notify. The named waits +
  the 30 s notice are the instrument that settles it on the next occurrence; if it is a
  stream/event that never completes with the GPU otherwise idle, the follow-up belongs to
  #2065/#267's family (a `cudaStreamWaitEvent`-style wait on a record that was never made
  by a *given* thread is not distinguishable from paging delay in software today).
- Should the gate's release also be logged (one line when a stage parks and how long it
  waited)? `wait_open` returns the ms and `holds` is live — the stall path can print them;
  a healthy run would spam at most one line per turn, so I left it silent pending the
  card data.
- `br_holds` has no *reader* yet (the diag pool function is a separate file). Worth a
  term in the stall report's expert-pool block ("N stages parked on the decode-turn gate")?
- The DECODE_WINDOWS=0/1 asymmetry: the live fleet runs the gate off, so the gate and
  urgent-scan changes are hardening + the manager's card test 3 is their first real exercise — if the fleet
  is meant to run turns on, that env decision belongs above this fix.
- `#29`'s IO allowance and the new half-limit warning interact (file tier busy suppresses
  the kill but the warning still prints with the wait's name) — intended: a name is useful
  even when the kill is legitimately withheld.
