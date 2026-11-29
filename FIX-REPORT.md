# P125x fix report (card test batch 3 review, REVIEW-RESULT.md committed as fb3f629f2, FIX-FIRST 1): finding -> what changed or why not

Branch saguaro/q1-p125x-resume-keep. One FIX-FIRST finding, no nit section this round; the finding is
fixed in the engine (3e9d81676). No file was handed to a sub-agent; serve/qfn_engine.py was
only ever produced by tools/saguaro/extract_qfn_engine.py (and was not due for change).

## 1. FIX-FIRST 1 - "the low read ended before position 60000 (cut 3)" - the read ERRORED: it froze inside the second in-chunk resume until the stall watchdog stopped the engine - FIXED (prefill.cpp + layer_pause.hpp + layer_pause_test.cpp)

### The review's first question, answered from the log

ref/card-mortar-c3/engine.log after 00:21:58 - the read neither finished nor passed a cut quietly:

- `:291` 00:21:58.964 `priority: the low prompt read continued: 56,320 of 80,198 tokens reused` - the
  P125x keep held (PROGRESS's 42,240 / 56,320 figures are the engine's own `RESUME`, and both reached
  their pause positions: the reuse bar itself is satisfied).
- `:292-297` the read heartbeat then repeats `reading the prompt: 42,240 of 80,198 tokens` at 40, 50,
  60, 70, 80 and 90 s - the position never moved again.
- `:298` 00:22:49.565 `no progress for 60 s during a request (reading the prompt (batched): layer 13 of
  the prompt chunk from token 42240) - stopping the engine ... (issue #29)`, `:299` `0 layers served
  since the last finished step`.
- `:301-311` the stall report: every expert-pool worker parked/sleeping, `host idle for 64743 ms`
  (since ~00:21:46, i.e. before the resume even ran its first layer), `threads waiting on the disk: 0`.
- `:312-322` the watchdog released the verify window's GPU waits (the GPU had finished - nothing was
  stuck on the card) and the engine exited the stop with FATAL signal 6 - that abort is the stop's own
  exit (#29's restart mechanic), not a second bug.
- `:323` the low request returned `done: 0 tokens in 93 s`.

So: **ended with an error** - the resumed read froze at layer 13 of the chunk from 42,240 and the
60 s stall watchdog killed the engine, which is why no position >= 60000 ever appeared and cut 3
FAILed. The review's alternative branch - "the read is simply faster now and passes 60000 between the
test's polls" - is ruled out by exactly these lines (a faster read would have MOVED the heartbeat and
finished `done: N tokens`, not frozen for 90 s at the pause position). The test's cut-3 position is
therefore NOT made to come from what the read reached: with the engine fixed, the fixed 60,000 cut is
legitimate, and the bar stays strict as written (each `continued: M reused` must reach its `paused at
P` position - already true in this run - and the read must finish - this fix is what makes it).

### The cause - Prefill::run_impl, three sites that knew nothing about l_from

P125j added the in-chunk resume: a restored pause feeds its rows back and the chunk's layer loop starts
at the saved layer (`l_from`, prefill.cpp:3250-3260). But c3 is the FIRST time a resumed read ever ran
that path a second time: before P125x the second resume always fell back to the stale checkpoint (the
11-28 card run's engine lines `42240 reused + 28160 read` / `... + 37953 read`,
ref/lost-read-engine-mortar-20261128.log:231/:285 - every later run re-read from a full chunk boundary,
l_from == LB everywhere). With the keep fixed, resume 2 entered the paused chunk at layer 13 - and:

1. **The stream-ring deadlock (the freeze itself).** The chunk's expert stream is built over EVERY
   layer `[LB, LE)` (`seq`, old prefill.cpp:3493-3531), but the layer loop walks from
   `seq_start[l_from]` (the fused walk :4326 and the streamed walk :5374 both start there). The entries
   of the SKIPPED layers are never consumed, so `give_back` (:3632) never advances `a_consumed` across
   them, while the threaded issuer (:3594-3623) is throttled to `a_consumed + ring` (:3600; the ring is
   96 on this WMMA card, ring_slots() :329). Once `seq_start[l_from]` stands past the ring, the
   consumer spins in `wait_issued(k)` (:3628) for copies the issuer may never issue, and the issuer
   spins waiting for a consumption that never comes. These two spins are the only host-side waits
   before layer 13's first kernel - exactly the report's shape: stage frozen at layer 13, expert pool
   and its host idle, no disk wait, GPU finished. (Resume 1 survived only because that chunk's
   skipped-layer entries fitted under the ring - :243-244 show its layers-13..47 pass completing; the
   second chunk's skipped set, after two park/restore cycles and two RAM-tier give-backs, exceeded it.)
2. **The ordinal corruption behind it.** `qsa_index`/`gdn_index` (the per-layer state indexes feeding
   `qsa_states[qsa_index]`, :3863, and `gdn_state + gdn_index`, :3827) were seeded under `LB` only. A
   chunk resumed at 13 counted passes from zero, so every running layer addressed the session state
   one ordinal short, per skipped QSA/GDN layer, of the layer it actually was: it read the reused
   prefix from, and wrote the chunk's cells into, ANOTHER layer's state. The read would have COMPLETED
   with silently wrong K/V - so fixing only the deadlock would have made the card pass while corrupting
   the conversation.
3. The chunk's first `kv_prefetch_after(LB, qsa_index)` (:3446) scanned for the first streamed-QSA layer
   from the stage's first layer instead of the resumed chunk's.

### What changed (engine only; generate.cpp, serve and the wire untouched)

- `engines/qfn/include/strata/program/layer_pause.hpp:70-74` - new pure
  `ordinals(first_layer, is_qsa, qsa, gdn)`: the QSA/GDN layer counts below the first layer a chunk runs.
- `engines/qfn/src/prefill/prefill.cpp:3397-3407` - the ordinals seed at `l_from` through that helper
  (the layers the resume skipped hold this chunk's cells from the read's FIRST pass, at their own
  ordinals); `:3446` - the first KV prefetch scans from `l_from`; `:3504-3513` - the stream build skips
  `l < l_from`: a resumed chunk queues no ring slots and no stager jobs for layers it does not run
  (their blobs were read in the first pass anyway - the entries were pure SSD/PCIe waste when they did
  not deadlock). `seq_start[l] < l_from` stays a consistent empty range for both walks and the peer ring.
- `engines/qfn/src/program/layer_pause_test.cpp` - 17 new checks for `ordinals`: the card's 48-layer
  every-4th-QSA shape at the exact c3 resume (13 -> qsa 4 / gdn 9), one-past-the-model (12 / 36), a
  layer-split stage `[20,41)` read whole (seed == the old 0..LB loop: 5 / 15) and resumed at 21 / 23,
  all-QSA and no-QSA models, and a negative first layer.

Non-resumed reads are untouched by construction: `l_from == LB` unless a pause was adopted, so the
seed is the identical count, the prefetch argument is the identical value, and the skip condition is
never true - dead-branch-for-dead-branch as every P125 round has required.

Test coverage: no committed test can reach the GPU run (test_priority's fakes never build `seq`; the
ring handshake is prefill-internal threads), so the pure part was detached and checked (the 17 checks pin the
seed rule - the card's resume at 13 needs qsa 4 / gdn 9, exactly what the old seed at `LB` = 0, hence
(0, 0), could never produce; there is no red/green demonstration to show, the function is new). The
card is the observable: after this fix a second resume prints its `continued` figure,
the heartbeat MOVES again (56,320 at the resumed chunk's end, then past 60,000), cut 3 pauses the read
inside the chunk from 70,400 (the shape the 11-28 run reached from full-chunk resumes:
`the read paused at chunk 0 (the chunk from token 70400) ... 382 MiB`), the last resume reuses ~80,193,
and the low request answers - with no `no progress for 60 s` line.

## 2. Nits - none this round

The review is the single FIX-FIRST; it carries no nit section, so nothing else was changed. The round-3
carried items stay as previously reasoned (the belt/cumulative-readout merge reminder is a merge note,
not this diff's debt; LOWs 2 and 4 stand with their stated reasons).

## What ran here

- QFN sm_75 BUILD OK in the NEW `scratch/build-p125x-c3` (`tools/qfn/build.sh`, CUDA 13.1, the pinned
  ggml 3cf03257f; 180 targets, the pre-existing nvcc warnings only; `saguaro-qfn` links).
- `engines/qfn/src/prefill/prefill.cpp`: `g++ -fsyntax-only` with scratch/build-p125x-card's own
  DEFINES/INCLUDES/FLAGS - RC 0, no warnings.
- `engines/qfn/src/program/layer_pause_test.cpp`: compile-checked with g++ -std=c++20 (not run: the
  plan names serve.test_priority alone).
- serve.test_priority (the plan's module, ALONE, once after all code edits): 83 tests OK in 114.1 s.
- The extractor reproduces serve/qfn_engine.py byte-identically (sha256 prefix 7f4587be, tree clean);
  engines/qfn/serve/server.py was not touched this round.
- HIP syntax check: `tools/hip_syntax_check.py` needs a ROCm clang install (`--rocm`), which this box
  lacks (same note as the card-test rounds before). The change adds no `cuda*`/`hip*` name at all
  (pure C++ seeds and loop bounds), so `engines/qfn/include/strata/strata_hip.h` needs no new shim and
  the HIP compile surface is unchanged - the card's own HIP build is the real check.
- No servers, no GPUs, no sub-agents.

Commits: fb3f629f2 (the round's review text), 3e9d81676 (the fix: prefill.cpp, layer_pause.hpp,
layer_pause_test.cpp), this file.
