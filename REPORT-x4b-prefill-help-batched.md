# REPORT - X4B: the QFN idle-card prompt help now works on the BATCHED read path the live config uses

Branch `saguaro/q1-x4b-prefill-help-batched`, base `saguaro/q1-x4-qfn-prefill-help` (`9b00f3563`).
The card result that started this (mangonel 4x T4, 12-03): with `SAGUARO_PREFILL_HELP_MULTI=1` the help **never
engaged** and a 16K read stayed 13.0-14.3 s. Two reasons, both true at the time: the gate refused
`queued` reads outright ("a queued / batched read (its chunks do not come from this prompt)"), and the live Q4 config
reads **every** prompt through `SAGUARO_BATCH_READS=1` + `SAGUARO_SLOT_ADMIT_MULTI` (`generate.cpp:18571`,
`sp.enqueue(...)` at 19234/19460/23386), so every read hit that refusal; and the switch also needs the base
`SAGUARO_PREFILL_HELP` on (`multi_help_off`'s second term). The one thing the card test could not see was *why*, so
this round also logs it: one INFO line per read naming whether the help runs and, if not, the first reason.
**No GPU was touched**: this environment has no CUDA/HIP toolchain, so the data path is built for the manager to
compile; only the GPU-free rule, the CPU modules and the static checks ran here.

## Commits (one per step)

1. `ca17286a6` - `prefill_help.hpp`: the gate stops refusing queued / batched reads, and the window becomes its own
   rule (`neighbour_idle_to_lend`, the DS4 `8d73f40`/`f548a05` guard read from the owner's side) + the
   `prefill_help_test` cases for both. Header only: no behaviour moves yet.
2. `b5eb960f1` - the integration in `prefill.cpp` / `prefill.hpp` (+ `generate.cpp`'s evidence line): the per-chunk
   window at the lend site, per-stage monotone chunk counters published on every chunk of every stage, the INFO
   status line, `help_tokens` on the serve line.
3. `80f660cda` - the window's numeric half delegates to `helper_within_one_ahead` (one definition of the DS4 one-ahead
   rule, the one the engine calls).
4. (this commit) the report.

## Where the batched read's chunk loop runs (the finding)

`Prefill::enqueue`'s worker thread (`prefill.cpp:6079`) is the batched path's driver: it takes a batch
(`take_batch`, 6258) or one queued prompt and calls `run_impl(tokens + off, n - off, ..., job, 0, true)` (6110). That
is `run_impl`'s own chunk loop (`for (int64_t c0 = 0; c0 < n; c0 += C)`, 3286) - the same loop a solo `run()` uses,
reached with a `job`. A batch chunk is one iteration (`one = bat` -> `C = n`, 3079) and a long prompt is sliced across
successive worker calls by `j->taken`, so **the chunks of one prompt do still flow stage to stage** (the hand-off at
5825 launches `next_->run_impl(...)` for each). What the prompt-level fill rule could not know is that on this path the
neighbour is normally *mid-chunk of the read before this one* - the queue exists to overlap them - and it is reading in
the very prompt buffers the help peer borrows. So the window is a per-chunk fact, not a property of the prompt.

## What changed

**`engines/qfn/include/strata/prefill/prefill_help.hpp`** (still header-only, arithmetic only, no GPU / env / device):

- `multi_help_off` no longer refuses `queued` reads. `single_chunk` now excuses only the read `run()` does itself
  (`single_chunk && !queued`): a ONE-chunk read through the queue has no other helper either - the shipped one-chunk
  path needs `!job` (`prefill.cpp:3088`) - so this switch is the only thing that can lend it the idle card.
- New `neighbour_idle_to_lend(prev_handoff_done, helper_last_put, k)`: lend only once the owner's **previous hand-off
  returned** and the neighbour's watermark reached `k-1`. The numeric half *is* `helper_within_one_ahead` (one source of
  truth for the DS4 rule; the review's "6 of 8 header fns unwired" nit shrinks by one, and the previously
  self-contradictory `-1`-only watermark is gone).
- `chunk_is_idle_window` / `idle_owner_chunks` / `help_chunks_for_stage` re-labelled as the **static** rule (what the
  prompt alone implies); the live path decides per chunk.

**`engines/qfn/src/prefill/prefill.cpp`** (all still behind `SAGUARO_PREFILL_HELP_MULTI`, default OFF):

- The gate (`3116-3162`) computes the same `MultiHelpSetup` as before, keeps the reason string instead of dropping it,
  and runs when *either* help switch is on.
- **The INFO line** (the plan's ask): on a layer split's head stage, `saguaro prefill: prompt help
  (SAGUARO_PREFILL_HELP_MULTI): ON - <batched|queued|its own> read on N stages, lends the idle neighbour its share of
  every chunk it is done with (the chunk before this one: done, its card idles now | still reading - no lend on this
  chunk)`, or `: off - <first reason>`. Printed **when the answer changes**, so a batched read (one gate per chunk the
  queue cut it into) says it once per transition instead of every 1024 tokens; nothing at all with neither switch set.
- **The lend site** (`3309-3322`): the old `c0 == 0` fill test is replaced by
  `neighbour_idle_to_lend(!next_run_.valid() || next_run_.wait_for(0s) == ready, helper_->chunk_put_, k)` before
  `bind_stage_helper(T, multi_help_frac(T))` - the same share rule and the same peer path, unchanged. The `ChunkHelp`
  RAII and the settle-before-hand-off (5764-5770, the launch at 5825) are as before, so the neighbour is launched for its own chunk only
  after the peer finished writing its buffers.
- **Per-stage chunk counters** (`prefill.hpp:485-499`): `chunk_seq_` (the stage's own thread) numbers every chunk it
  starts, and `chunk_put_` is now published **unconditionally by every stage on every chunk** at the hand-off point
  (5772-5775) instead of only on the lending stage with a per-run index. That fixes the review's nit that a later stage
  never stored `chunk_put_` (so the guard could only ever see `-1`), and gives the window a real neighbour watermark.
  The per-run `chunk_put_.store(-1)` reset is gone: the counts are monotone across runs, so `k-1` means the same chunk
  on both sides of the pair. A later stage that cuts a handed-off chunk into smaller ones counts *faster* than its
  owner, which only ever over-satisfies the one-ahead rule; a chunk a stage bailed out of is counted by neither, so a
  failure can only make the window refuse (conservative), never open wrongly.

**`engines/qfn/src/program/generate.cpp`** - the serve evidence line gained the token count next to the chunk count
(`... a share of N multi-chunk read chunk(s) over its own link, M token(s) (SAGUARO_PREFILL_HELP_MULTI)`), the review's
last nit on it. The one-shot generate line already printed both.

No `serve/` or `qfn_engine.py` change, so `tools/saguaro/extract_qfn_engine.py` is not owed and neither file is in the
diff.

## Why the window is what it is (and what would widen it)

The check is exactly "the neighbour has nothing in flight and can get nothing until we hand off":

- `next_run_` becomes ready only when the successor's `run_impl` **returned**, and every stage returns with its compute
  stream synchronized (an intermediate stage at its hand-off sync, the last one before `on_chunk`), i.e. its card idle
  and its prompt buffers released.
- Nothing else ever queues work on that card: the only launchers of a later stage's work are this stage's hand-off
  (5825) and the decode windows, and `SAGUARO_BATCH_READS_DECODE_WINDOWS` refuses a decode turn while any stage
  reports `reading_job()` (`generate.cpp:18864-18878`) - this chunk holds this stage's flag from the loop's top
  (`prefill.cpp:3287`) until the hand-off clears it (5807), after the settle.
- The numeric half keeps the DS4 invariant so a wider future window cannot lend a chunk the neighbour is past.

Consequences, honestly: on a **drained** queue (a burst's first chunk, a neighbour that fell behind, a read of one's
own) the help now engages where before the gate said "queued read" and did nothing - and on a **saturated** pipeline
the neighbour never idles, so nothing engages and the read costs what it costs today. The remaining win on a saturated
split is DS4's *busy-card* share, which is deliberately **not** taken here: computing a share on a neighbour that is
reading its own chunk needs a scratch of the helper's **own** (its prompt buffers are busy), which is the same follow-on
the base report named; the ordering guard and now a real watermark are wired for it. The INFO line plus
`help_chunks`/`help_tokens` tell the manager which of these the rig is in, per read.

## Off-card numbers (the header's model, NOT card-measured - no GPU here)

`pipeline_cost` / `pipeline_cost_helped` with 1024-token chunks, share 0.40, link 1, free hand-over - the **ceiling**,
as a function of how many of the read's chunks the neighbour was actually idle for:

| read | 1 chunk (the old fill window) | 1/4 of its chunks | 1/2 | all (unreachable: that is no pipeline) |
| :-- | :-- | :-- | :-- | :-- |
| 4K  (4 chunks, 2 / 4 stages) | +8.7 / +6.1 % | +19.0 / +12.9 % | - | +47 / +30 % |
| 16K (16 chunks, 2 / 4 stages) | +2.4 / +2.2 % | +10.4 / +9.2 % | +23 / +20 % | +60 / +51 % |
| 32K (32 chunks, 2 / 4 stages) | +1.2 / +1.2 % | +10.7 / +10.1 % | +24 / +22 % | +63 / +58 % |

The live 16K read is what the manager will read off `help_chunks` / `help_tokens` on the DONE line: 1 of ~16 chunks
helped is the ~+2 % column, a queue that drains between bursts (4-8 of 16) is the +9-20 % band, and the hand-over
(the copies both ways, which the shipped one-chunk help measured growing with T) eats into all of it. `pipeline_speedup`
still reports 1 when the model shows no gain, so the table cannot invent a win.

## Tests run (this environment, CPU only, one module at a time)

Compiled each module standalone with `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -I engines/qfn/include`
(`-I engines/qfn/src` for the `program/` ones), and ran it:

- `prefill_help_test` - **ok**. New cases: a queued/batched read passes the gate; a ONE-chunk read through the queue
  passes it and a one-chunk read of its own still names the shipped feature; `neighbour_idle_to_lend` refuses a pending
  hand-off (any k), allows a stage's first chunk, allows `put == k-1` and a helper that counted past it, refuses
  `put < k-1`. The old gate/share/guard/cost checks still pass unchanged.
- `share_rules_test`, `gdn_chunk_arch_gate_test`, `split_rules_test`, `prefill_plan_test`, `batch_read_test`,
  `batch_gate_test`, `short_reads_test`, `stage_cores_test`, `turbo_skip_map_test`, `resident_policy_test`,
  `vram_policy_test` - **all ok** (no regression; none of them compiles `prefill.cpp`).
- The edited `prefill.cpp` statements (the gate + INFO line, the window, the watermark publish) also run against stubs in
  `scratch/mh_harness.cpp` (not committed): the window opens on a drained hand-off, refuses one that is still running,
  reopens when the neighbour catches up, the counters count the helped chunk, the same INFO answer is not reprinted per
  chunk, and with neither switch asked nothing is printed. This is a syntax-and-logic check of the lines as written, not
  a substitute for the CUDA build.
- Static (no GPU): `tools/check_hip_compat.py` - **OK**; `tools/check_pre75.py` - **OK** (no CUDA API, no device
  intrinsic added; the new code is host-side `std::future` / `std::atomic` / arithmetic).
- Not built here: `prefill.cpp` / `generate.cpp` themselves and any `.cu`/`cuda` test (no `nvcc`/`hipcc` here, and
  `prefill.hpp` needs `cuda_runtime.h`).

## GPU work left to the manager (this run must not and did not run any GPU)

- **Build**: `saguaro-qfn` CUDA + HIP (`gfx1201`, `tools/qfn/build_hip.sh`) and the `sm_61` (P40-first-class) pass.
- **The INFO line**: with `SAGUARO_PREFILL_HELP=1 SAGUARO_PREFILL_HELP_MULTI=1` on the live 4x T4 Q4 config
  (`SAGUARO_BATCH_READS=1 SAGUARO_SLOT_ADMIT_MULTI=1`), the engine must print `prompt help (SAGUARO_PREFILL_HELP_MULTI):
  ON - batched read on 4 stages ...`; with the switch off, `off - not asked (...)`; with `SAGUARO_PREFILL_HELP` off,
  `off - SAGUARO_PREFILL_HELP is off ...`. That line is this round's main diagnostic - please keep a few of them in the
  log capture.
- **Bit-identical OFF**: neither switch set - the logits / DONE line unchanged against the pre-change binary. With only
  `SAGUARO_PREFILL_HELP=1`, unchanged as well (the multi path stays off; the new code only prints).
- **ON correctness on the queue path**: a 16K read (and a 4K one) admitted beside the decoding slots: the DONE-line
  `help_chunks` must rise above its baseline and the serve line must print with both counters; the read's logits track
  the unhelped read within the shipped `SAGUARO_PREFILL_HELP` tolerance (the peer's rows round differently, as the
  existing feature / `SAGUARO_SPLIT_OWN` do).
- **No hang / no corruption**: concurrent traffic (several slots reading at once, decode turns between chunks, a STOP
  mid-read, an admission that fails a chunk) - the peer must always be settled before its stage is launched, and the
  `7,7,13,13`-style uneven split must not deadlock (the wrap helper is never lent: only a *later* stage's card is, and
  only the head stage lends). Watch for any `CUDA_ERROR_INVALID_VALUE`/illegal-memory report from the helper's buffers:
  that would mean the "the successor's run returned" premise was violated somewhere (the decode-window argument above is
  the only part of it not enforced by code).
- **Speed**: compare `help_chunks`-bearing reads with the switch off; the fill-only column is ~+2 % at 16K, the
  drained-burst band +9-20 %. If the real rig never idles its neighbour (help_chunks stays 0 on a saturated queue while
  the INFO line says "still reading"), that is the expected answer and belongs in `docs/PERF-LEDGER.md` next to the
  busy-card follow-on (below).

## Open questions / notes

- `docs/PERF-LEDGER.md`, `logs/strata/FUTURE-IMPROVEMENTS.md` and the DS4 AB log are **not in this worktree** (no
  `logs/` tree), so nothing was filed there; recorded here instead.
- The busy-card share (DS4's full -11.7 %) is still the follow-on that would take the win on a *saturated* split, and it
  needs a scratch of the **helper's own** - the guard and a real watermark are now wired for it.
- The share rule on the card is still the shipped `ps_acc` accumulator, not the header's tested `expert_takes` (the
  review's nit, unchanged here on purpose: switching it changes the helped rows' bits and belongs in its own A/B).
- `PeTimer` still reports nothing on MULTI runs (`m.pp` is only the real peer at that point) - unchanged, a diagnostics
  nit from the review.
- `chunk_seq_` counts chunks, not tokens, and is never reset. After a chunk that a stage bailed out of, the owner can
  run a few ahead of the helper's watermark and the window refuses until it catches up: a missed lend, never a wrong
  one.
- A batch chunk shorter than `stream_all_min()` (the FAST/SHRINK pieces, 128-512 tokens) still declines the bind inside
  `bind_stage_helper`, so the INFO line may say ON while those chunks engage nothing; the chunk sizes that engage are
  the queue's full budget chunks.
- Nothing outside this worktree was read, listed or written; no GPU process was started; `serve/` and `qfn_engine.py`
  untouched (no extract owed).
