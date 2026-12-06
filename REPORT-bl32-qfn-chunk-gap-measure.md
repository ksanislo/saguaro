# REPORT-bl32-qfn-chunk-gap-measure — the QFN prompt read's between-chunk host gap, measured (bl32, k5 survey idea 11)

Branch `saguaro/q1-bl32-qfn-chunk-gap-measure`, base `79b80da94` (saguaro/dev). The plan is the measurement step
only: an env-gated probe for the host wall between prefill chunks, its summary math under a CPU-only test, and
this report (where the gap is in the code, how to run the card measurement, the decision rule for the later
build-ahead brief). No build-ahead code, no GPU run, no engine run.

## What changed

| commit | what |
|---|---|
| `527c30bc7` | step 0: `SURVEY.md` — the k5 QEngine survey read back out of this repository's own history (`68d33f147`, byte for byte; the plan's source path is outside the worktree), as qe1/qe4/qe5/bl30's steps did. Idea 11 is this task's. |
| `a2f885a77` | step 1: the `SAGUARO_READ_GAP_LOG` probe — `engines/qfn/include/strata/prefill/read_gap.hpp` (new, pure math + the locked collector + the line format) and the wiring in `engines/qfn/src/prefill/prefill.cpp`. |
| `504cfccf1` | step 2: `engines/qfn/src/prefill/read_gap_test.cpp` (new) + its ctest registration in `engines/qfn/CMakeLists.txt` beside `pipe_auto_test`. |
| (this commit) | step 3: this report, force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way; the plan says never commit REPORT files, the run's instructions say commit it — the instructions win, precedent `ac94bf584` / `bb2387168`). |

Files: `SURVEY.md`, `engines/qfn/include/strata/prefill/read_gap.hpp`, `engines/qfn/src/prefill/prefill.cpp`,
`engines/qfn/src/prefill/read_gap_test.cpp`, `engines/qfn/CMakeLists.txt`. `serve/qfn_engine.py` and
`serve/server.py` are untouched — the probe is C++-side only and reaches the engine through the child env's
inheritance, so nothing needed re-extraction.

## The probe

`SAGUARO_READ_GAP_LOG=1` (off = the default: one `getenv` at start-up — `prefill.cpp:3144` — and nothing else;
every clock, vector and line is gated on the flag, and the gather lambdas keep their exact old body when the
collector is null). Per chunk boundary of a prompt read, `Prefill::run_impl` times the host wall from chunk k's
last kernel enqueue to chunk k+1's first enqueue and splits the window:

- **window start** — `prefill.cpp:5986`: the mark right after the chunk's layer loop closes, the point where
  every compute kernel of chunk k is on a stream (the expert-stream issuer's copies are DMA on the side stream,
  joined inside the window).
- **window end** — `prefill.cpp:3533`: the chunk top's existing `tsetup` mark, right before chunk k+1's first
  enqueue (the hand-off upload at `:3546` on a layer split, the embedding block's `tok_up.upload` at `:3613`
  otherwise). The boundary's sample goes in there (`:3534-3542`).
- **row** (`b_row`) — the PLE row handling the host thread does inside the window: the chunk tail's `ple_land`
  row part (the rows' upload, the previous upload's `ple_copied` event wait, the next chunk's gather launch),
  `prefill.cpp:3700, 3727`.
- **ple** (`b_ple`) — the host blocked on the PLE gather's future inside the window: the chunk tail's `ple_land`
  wait (`:3687-3696`) and the wait-out of a chunk before a resumed one's ahead-read rows (`:5992-5994`).
- **other** — the rest of the window: the finish / hand-off GPU syncs, the callbacks, the issuer's join, the
  chunk top's bookkeeping (derived: `gap − row − ple`, so the three always sum to the gap).

Two context columns ride beside the split, both off the host thread's window:

- **gather** — the gather thread's own wall per chunk (the n-gram row build + the batched SSD read, `ple_gather`
  on its `std::async` thread: `:3672-3674` for the first chunk, `:3720-3723` for the ones `ple_land` launches).
  This is the plan's "the row BUILD is unmeasured" number.
- **ple@L1** — the layer 1 PLE wait per chunk (`:4033` → `:3687-3696`): the stage that runs layer 1 waits for
  its rows mid-chunk, after the chunk's first enqueue, so it is not in the between-chunk window.

Host clocks only; no `cudaStreamSynchronize` and no `cudaEvent` is added. Where a part ends on a device event
(the `ple_copied` wait at `:3711`, the hand-off's `hand_done` wait at `:6051`) the existing wait is host-clock
timed where it falls inside the window; nothing new is recorded on the device. One line per read, from the head
stage (the one that sees the read as a run of chunks; a later stage is handed one chunk at a time — the print is
gated on `hand_in_ == nullptr`, `prefill.cpp:6287`):

```
saguaro read-gap: stage [0,48), 32768 tokens, 4 chunks, 3 gaps: gap mean X p90 Y ms (Z% of the R ms read);
row mean … p90 … ms; ple mean … p90 … ms; other mean … p90 … ms; gather (thread) mean … p90 … ms;
ple@L1 mean … p90 … ms
```

The summary math (p90 = the reader's nearest-rank rule, `ple_reader.cpp`'s `ReaderStats::percentile` at 0.9;
totals, means, the gap's % of the read's wall; the zero-boundary and zero-wall edges) is pure in `read_gap.hpp`.

## Where the gap is in the code (the survey's question, answered structurally)

The chunk loop is `prefill.cpp:3486` (`for (int64_t c0 = 0; c0 < n; c0 += C)`). What the host thread does
between chunk k's last enqueue and chunk k+1's first enqueue, in order:

1. **The chunk tail's PLE section** (`:5990-5999`) — `ple_land(true)` and the resumed-chunk wait-out. On every
   reachable path this is a no-op: `ple_pending` is spent at layer 1 (`:4033`), and a stage that would reach
   `:5990` with work (one ending before layer 1) needs `ple_on`, which needs `LB <= 1` (`:3384`) — and a stage
   with `LB <= 1` runs layer 1. The probe measures it anyway (it is the only in-window PLE activity there is).
2. **The expert-stream issuer's join** (`:6003-6009`).
3. **On a stage with a next stage (a layer split):** the hand-off's D2H download and its
   `cudaEventSynchronize(hand_done)` / stream sync (`:6029-6069`) — the host parks until the card drains chunk
   k's kernels into the hand-off buffer — then the wait for the next stage's previous chunk (`:6084`,
   `next_run_.get()`, the pipeline's one unbounded host wait), then the launch of the next stage's run for this
   chunk (`:6113` / `:6119`). All of it lands on **other**, and most of it is a GPU wait, not host work.
4. **On the last stage:** the finish sync `cudaStreamSynchronize(m.cs)` (`:6174`, when a callback is set — the
   engine sets `on_chunk` for the draft layer and progress: `generate.cpp:12392, 18538, 19427, 26169`) plus the
   callbacks themselves (the drafter's prefill, the checkpoints). Also **other**; the sync is a GPU wait, the
   callbacks are the drafter's own work.
5. **The chunk top** (`:3486-3533`): stop checks, progress, the multi-help bind, the DFlash2 tap setup. **other**.

The row build is already off the host thread — this is the structural answer to idea 11: `ple_gather` (the
n-gram row hash + the batched SSD gather over `ple_reader`'s io_thread) runs on a `std::async` thread launched
at the previous chunk's `ple_land` (`:3716-3727`; the first chunk's at `:3667-3676`), i.e. QFN already does
what QEngine's `ngram_ahead.h` does. The PLE wait for a chunk's rows happens at layer 1 of that chunk
(`:4033`), mid-chunk, not between chunks — and only the stage whose first layer is 0 or 1 reads PLE at all
(`ple_on`, `:3384`); on a T4 split that is stage 0 alone.

So on the current code the in-window split should come out **nearly all `other`** — dominated by the hand-off /
finish GPU syncs and the callbacks — with `row` and `ple` at ~0 and the real PLE numbers in the `gather` and
`ple@L1` columns. The card run confirms or refutes that with numbers; the decision rule below then reads the
split, not just the total.

## How to run the card measurement (manager batch — no GPU work was done here)

The plan's card step: clock-locked 8K/32K/77K reads on mangonel (4x T4), one load, with the probe on.

1. Build the engine for the cards (the touched targets are built clean here — see Tests; the full binary is the
   manager's): `python tools/build.py scratch/build-t4` (CUDA 13.1, sm_75 — the recipe of `qe5`/`bl15`).
2. On mangonel, start the engine once with the T4 layer split (`--layer-split auto` or the rig's explicit
   bounds) and `SAGUARO_READ_GAP_LOG=1` in the environment. Optionally also `SAGUARO_PREFILL_TIMING=1`: its
   lines (`prefill.cpp:6313-6328`) give the GPU timeline and the host's `chunk setup` / `waiting for each chunk`
   / `after each chunk` / `PLE` shares beside the probe's split — together they say how much of `other` is the
   GPU sync versus the callbacks without any new code.
3. Clock-lock for the run (`sudo -n llm-gpu-clocks lock`, the `bench/hy4/run.py:10` default; `SAGUARO_CLOCK_CMD`
   overrides), unlock after.
4. Run one 8K, one 32K and one 77K read (a single load each; note whether the PLE table is warm or cold — the
   first read after a load is cold, and `gather` includes the row cache's hits). Capture stderr and read the
   `saguaro read-gap:` line for each (the head stage prints one per read). An 8K read that fits one chunk shows
   `0 gaps` — that is the honest "no between-chunk gap at this size".
5. The decision number is the 32K line's `gap … (% of the … ms read)`.

## The decision rule (the plan's)

**Build-ahead (step B, a later brief) only if the gap is >= 2 % of a 32K read on the T4 split.** Reading the
split with it:

- gap < 2 % at 32K: no step B — the survey's premise (row build on the critical path) does not hold on this
  hardware; close idea 11 as measured-negative.
- gap >= 2 % and `row` + `ple` carry it: step B is justified — but note QFN's row build is already async, so a
  large `row`/`ple` would mean the gather thread itself is the bottleneck (look at `gather` and `ple@L1`): the
  lever is then a deeper / earlier prefetch, not moving the build off the host thread.
- gap >= 2 % and `other` carries it: the gap is the hand-off / finish GPU syncs and the callbacks — build-ahead
  cannot reclaim it (the chunk must drain before the hand-off; the callbacks are the drafter's work). Step B as
  scoped would not pay; the follow-up would be against whatever `other`'s split (with `SAGUARO_PREFILL_TIMING`)
  names — e.g. the finish sync's wait or the `on_chunk` drafter prefill.

## Tests run and their results (all CPU-only, one at a time)

- `read_gap_test`, standalone: `g++ -std=c++20 -O2 -Wall -Wextra` — clean, `all checks passed`, rc 0. It pins
  the p90 nearest-rank rule against `ple_reader.cpp`'s `ReaderStats::percentile` (1..10 -> 9, 1..100 -> 90,
  unsorted input, empty, single), the totals / means / p90s / the gap's share of the wall, the no-boundary and
  zero-wall edges, 97 random boundaries where `row + ple + other` always sums to the gap and the summary never
  re-splits, the locked collector, and the one line's shapes (stage range, counts, singular forms).
- `read_gap_test` through CMake: configured `engines/qfn` in `scratch/build-t4` (CUDA 13.1 at
  `/usr/local/cuda-13.1`, `-DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON`, the pinned ggml
  `3cf03257f` shallow-fetched into `scratch/llama.cpp` as `SAGUARO_GGML_DIR`, configure rc 0), built the target,
  `ctest -R "^read_gap_test$"` — **1/1 passed**. `pipe_auto_test` (the neighbour in the same CMake block) still
  builds, so the registration edit broke nothing.
- `prefill.cpp`: `g++ -fsyntax-only -Wall -Wextra` (with the CUDA 13.1 includes) — clean; the only two warnings
  (`tap_t0` / `tap_rows` unused) are pre-existing, byte-identical on the base file (`79b80da94`).
- `strata_prefill` (the target carrying `prefill.cpp`) built at `nice -n 19` in the sm_75 configure — rc 0,
  `libstrata_prefill.a` linked; **zero warnings from `prefill.cpp`** (the four `moe_fused_iq.cu` #177-D warnings
  are in an untouched file, pre-existing); `nm` shows the `read_gap` symbols and the `SAGUARO_READ_GAP_LOG`
  string in `prefill.cpp.o`. `strata_engine` (a dependency) also built rc 0 — 264 warnings, all pre-existing
  (`native_mmvq.cu`, `native_bf16.cu`, `iq_kernels.cu`, `layer.cpp`), none from the changed files.
- No GPU run, no engine run, no `nvidia-smi` load: the cards serve other work.

## GPU work left to the manager

1. The card batch itself: the clock-locked 8K/32K/77K reads on mangonel with `SAGUARO_READ_GAP_LOG=1` (the
   recipe above), one load, warm/cold noted, the 32K line's gap % against the 2 % rule.
2. The full `saguaro-qfn` binary build (this brief built the touched targets only: `strata_prefill`,
   `read_gap_test`).
3. Optional sanity, not required: a greedy-identity A/B with the probe on versus off on one read — the probe
   adds no sync and changes no ordering, so the output must be identical; the off path is one `getenv`.

## Open questions

1. The card numbers themselves — whether the 32K gap is >= 2 % and which part carries it — are the manager's
   batch; this report's structural read (nearly all `other`, GPU syncs and callbacks) is the hypothesis to test.
2. On a layer split only the head stage prints (the `hand_in_ == nullptr` gate, `prefill.cpp:6287`). If a later
   stage's between-chunk gap ever matters (it is one chunk per call there, so there is no within-call gap), the
   gate is the one condition to revisit.
3. The resumed-chunk path (P125j) waits out an ahead-read gather inside the window (`:5992-5994`) and is counted
   as `ple`; no production read hits it today. Left measured, not special-cased.
4. `gather` includes the row cache's hits (`gather_batch` short-circuits cached rows), so a warm-cache read
   shows a small gather by design — the card run should say warm or cold, or the two reads are not comparable.
5. Whether `other` should be split further (GPU sync versus callbacks) in the probe itself — deliberately not:
   `SAGUARO_PREFILL_TIMING`'s existing lines already give that split (`host_sync_ms` / `host_chunk_ms`), and the
   plan's zero-new-syncs rule keeps the probe host-clock-only.