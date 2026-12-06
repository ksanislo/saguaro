# REPORT - bl41: DeepSeek pipelined decode across a layer split (SAGUARO_DS4_PIPE, opt-in)

Port of upstream #1467 (merge 812c6aef1 = 1c39385e1, `MAYA_DS4_PIPE`) into our layout and
SAGUARO_* names, by hand. Upstream read from this repo's history (`git show 1c39385e1`);
the diff is kept at scratch/upstream-1c39385e1.diff.

## 1. Upstream's state per group vs ours; conflicts with EP / READER / prefetch / elastic K/V

### Upstream's design (1c39385e1)

From `MAYA_DS4_PIPE_MIN` (4) conversations at once, the running requests' plain rounds go as
**two groups in flight**: a round submits the conversations ready for their next token as one
group (`Model::pipe_submit(slot, ...)` queues the step on each GPU's own stream, ordered across
the split by the hand-off events), then waits for the *other* group's step (submitted the round
before, `pipe_complete`) and picks its tokens (`pipe_sample`, on a separate pick stream). One
group's later layers then run on the later GPU while the other's earlier layers run on the
first. What a step stages through the host is a **set a slot** - `PipeSlot`: the embedding rows
(`h_emb`), the Engram rows (`h_eg`), each GPU's split hand-off (`bounce` / `ev_out`), each
source's compressed / index-key rows (`h_ckv` / `h_ik` + their events), the head's logits -
slot 0 the model's own buffers, slot 1 made once at the first pipelined step; the model's
pointers are switched to a slot's while its step is queued (`pipe_point`). Everything in flight
is drained (`pipe_drain`, wired into `bind`) before any other use of the model (a prompt piece,
a new request, a round with drafts). The expert cache's tick (`cache_tick`, which moves experts
the steps in flight may read) is deferred: it runs every 64 pipelined windows with none in
flight (`pipe_tick_due` / `pipe_tick`). A pipelined step seeds no drafter rings. Engaged on a
layer split (`pipe_ready`): >= 2 groups, every trunk layer whole on one GPU (`nm == 1`), the
layers with experts on the CPU lane all on one GPU, `2 * lane_n < kRing` (the mailbox ring holds
both groups' lane layers), no threads mode (`par`), no helper GPU, no `lend_broken`, no dump
files, no failed peer all-reduce. Not used while a request asks for `logprobs` or a `logit_bias`
(their rows go up on the head's own stream).

### Ours vs upstream, per state the pipe reads or replaces

| Upstream state | Ours | Port decision |
| --- | --- | --- |
| `par` (threads mode) refused | same field, same meaning | refused as upstream |
| `groups.size() < 2` refused | same | refused as upstream |
| `l.nm != 1` refused (no TP layers); upstream has no `away()` here - it refused partial-PC layers (`ds4_part_impl.inc`), a feature our tree does not have | no `away()`, no part servers in our tree | the `away()` clause is dropped; `nm != 1` refused as upstream |
| `helper_n > 0` refused | same | refused as upstream |
| `dump_h` / `dump_d` refused | same | refused as upstream |
| `peer_ar_failed` (HIP / peer AR) | same macro guards (`MAYA_USE_HIP`, `DS4_CUDA_PEER_AR`) | refused as upstream |
| `ep_on` (SAGUARO_DS4_EP) - **not in upstream** | our X10 expert parallel: each card computes its partner's CPU-lane experts on the partner's own high-priority stream, with host-mapped spin flags and `xfer_wait1`, designed for one async window at a time | **refused** (`pipe_ready` returns false while EP is on): two groups in flight would interleave both groups' EP jobs on the partner's single stream, and the owner's GPU stream waits on the partner's results - the cross-wait with two windows is untested and could deadlock. So: **the pipe applies on a plain layer split only, not on top of EP** (see the question below) |
| DS4_READER - **not in upstream** | a long prompt is read on its own thread beside the answers (gate + the reader's own `rst` / `x_stage_r` buffers) | the pipe does not pipeline while a background read is active (`pipe_go` requires no read in flight), and the groups in flight are drained before the reader starts (`bg_start`); the reader thread's `bind()` drains find the queue empty. DS4_READER + PIPE together: rounds go unpipelined during the read, as today |
| DS4_PREFETCH - **not in upstream** | CPU-lane experts staged into a VRAM ring on a low-priority stream, beside decode | **allowed** beside the pipe: prefetch reads the routing mailbox (FIFO, both groups' layers publish in order) and never touches the pipe's slot buffers (h_emb / h_eg / bounce / h_ckv / logits); the ring's gen / freed flags are per expert, not per window. Untested - the card batch runs without it |
| elastic K/V - **not in upstream** | `el_cover` backs a conversation's rows at a step's start; `el_take_for` / give-way move VRAM expert slots and reset conversations ("between turns only", quiet cards) | `pipe_submit` runs `el_cover` per row as `step_runs` does (host-pool bookkeeping, safe while a step is in flight). The serve loop's elastic take / give-way block is skipped while a group is in flight (its model use is deferred to a drained round); the give-way victim scan skips conversations in flight. If the pool is then short, `el_cover` fails at submit and that group's requests end ("cancel") instead of ending gracefully ("length") - an edge case (elastic + pipe + empty pool), noted below |
| `cache_tick` every step (`step_runs`) | same; also swaps / heat / lane hits | deferred to `pipe_tick` every 64 pipelined windows with none in flight, as upstream (counts only where a CPU lane exists) |
| drafter rings seeded per row (`step_runs`) | same (`seed_drafter` per row, `g.n_mtp > 0`) | not seeded by a pipelined step, as upstream - a conversation drafting alone later seeds them as it goes |
| `prof_collect` after the step | same (DS4_PROF counters) | a pipelined step does not collect it (upstream's shape); the PROF lines miss pipelined rounds - noted below |
| prompt lookup (`Lookup`, alone only) | same (`acts.size() > 1` -> no lookup) | untouched: pipelined rounds need >= 2 ready, where the lookup is already off |
| `logprobs` / `logit_bias` veto | same fields (`r.logprobs`, `r.bias`) | veto as upstream: a running request with either keeps the rounds unpipelined |
| `mrows` (sample_multi's rows) | same | pipelined picks use the slot's own `seqs`, not `mrows` |
| `wp.async` (multi rows always async unless DS4_SYNC) | same (`plan_window`: `wp.nrow > 0` -> async) | pipelined steps run as async windows; the lane mailbox holds both groups' layers (`2 * lane_n < kRing`) |
| ERNIE-5.5 (`g.ernie`, host-routed MoE, `wp.async` forced false) - **not in upstream** | our tree carries ERNIE-5.5 | **refused** (`g.ernie`): its host-routed path is not the decode path the pipe was designed around; untested |

### The EP question the plan asks

"Check first whether the pipe applies on top of EP or only on a plain layer split": **only on a
plain layer split.** EP (SAGUARO_DS4_EP=1, mangonel's DS4 pairs) moves the CPU-lane experts'
computation to the partner card's own stream with host-mapped spin hand-offs sized for one
window in flight; the pipe's two-groups-in-flight design queues a second group's step behind the
first on every GPU's stream and across the split by events, and assumes the CPU lane answers in
order from the one GPU that holds the lane layers. EP breaks that assumption's safety (cross
streams, two windows) without breaking its ordering, so the port refuses the combination rather
than guess. A setup that wants both must choose: EP's pairs or the pipe's split.

### Drain-before-anything-else rule, ours

Upstream wired `pipe_drain` into `bind()`. Ours keeps that, with two additions because our
`bind()` is also called from the reader thread and our round loop has the elastic block ahead of
it: (1) `bg_start` drains first (a background read never starts beside a group in flight);
(2) the elastic take / give-way block and its debug take are skipped while a group is in flight.
The reader thread's own `bind()` calls then always find the queue empty (the gate serialises the
reader against the loop's events, and nothing is submitted while a read is active).

## 2. What changed (files)

Three commits on `saguaro/q1-bl41-ds4-pipe-decode`, one per plan step (step 1 is this report):

**`017e6f843` - step 2, the per-group host buffers** (`src/ds4/ds4_model.hpp` +16,
`src/ds4/ds4_model.cu` +145 -2):

- `PipeSlot` - what a pipelined step stages through the host, a set per slot: the embedding
  rows (`h_emb`), the Engram rows (`h_eg`), each GPU's split hand-off (`bounce` / `ev_out` +
  their events), each source's compressed / index-key rows (`h_ckv` / `h_ik`), the head's
  logits.  `pslot[2]`: slot 0 the model's own buffers, slot 1 made once at the first pipelined
  step (`pipe_make`); `pipe_point` switches the model's staging pointers to a slot's while its
  step is queued - the pattern DS4_READER's second set already is in this tree (the plan's
  pointer).
- `pipe_setting()` - `SAGUARO_DS4_PIPE` via the model's `ds4_env` (the bare `DS4_PIPE` name too,
  as every DS4_ setting).
- `pipe_ready()` - the gates of section 1: a plain layer split (>= 2 groups, every trunk layer
  whole on one GPU, the CPU-lane layers all on one GPU, `2 * lane_n < kRing`), and none of
  threads mode / `--tp` (`par`), a helper GPU, `lend_broken`, dumps, a failed peer all-reduce,
  `SAGUARO_DS4_EP`, ERNIE.
- `pipe_tick_due()` / `pipe_tick()` - the expert cache's tick (`cache_tick`: swaps, heat, the
  lane's hits) deferred to every 64 pipelined windows (`pipe_win`) with none in flight, as
  upstream.
- State: `pipe_made`, `pipe_win`, `pipe_tok_n`, `pipe_st`, `pipe_tok`, `pipe_tok_h` (the picks'
  tokens, pinned).
- `pen_rows` takes the stream (`s`) the penalty rows go up on - the pick's; null: the head's own
  (the one signature change; the existing callers keep it by the default).
- `Model`'s API declared: `pipe_ready` / `pipe_submit` / `pipe_complete` / `pipe_tick_due` /
  `pipe_tick` / `pipe_sample`.

**`f00c05935` - step 3, the two-group round** (`src/ds4/ds4_model.cu` +170,
`src/ds4/ds4_main.cpp` +130 -5, `src/ds4/ds4_pipe_sched.hpp` new +35,
`tests/ds4_pipe_sched_test.cpp` new +125, `CMakeLists.txt` +6):

- `Model::pipe_submit(slot, seqs, tokens, n, err)` - as `step_runs`: each row's `el_cover` at
  submit (the elastic pool's bookkeeping, host-side, safe while a step is in flight), the
  penalties set on the head's own stream (`pen_rows`'s `s`), the step queued on each GPU's
  stream, ordered across the split by the hand-off events; slot 1's buffers made at the first
  submit.  `pipe_complete(slot, err)` - the slot's step waited for, each row's logits staged for
  the pick.  `pipe_sample(slot, row, temperature, top_p, top_k, min_p, seed, counter)` - the
  pick's stream (`sample_tokens` over the slot's logits), its penalties over the row's
  conversation; the `Model::pipe_*` forwarders beside them.
- `src/ds4/ds4_pipe_sched.hpp` (new, pure, no CUDA) - the round's decision as one function,
  `pipe_action(need_n, in_air, front_n, pipe_min, ready, tick_due)` ->
  `kDrain / kTick / kHold / kSplit / kSubmit`, upstream's order verbatim (the bar, then the
  tick, then the hold's `need + 1 < front`, then the split at none in flight, then the submit);
  `ds4_ep.hpp`'s shape, shared by the serve loop and the test.
- The serve loop (`ds4_main.cpp`): `Act`'s `inflight` / `held`; `PipeGroup`'s queue (`pipe_q`,
  oldest first, two at most) with `pipe_put` / `pipe_take` / `pipe_drain` - a failed submit or
  complete prints and cancels the group's conversations (`finish = "cancel"`, as a failed round
  does); the round's switch over the five actions after the Monitor line, `pipe_drain()` before
  the fall-through when not pipelined (upstream's `// (not pipelined: any group in flight
  first)`); `pipe_drain_fn` wired into `bind()`; `bg_start` drains first (a background read
  never starts beside a group in flight); the elastic take / give-way block and `dbg_take`
  skipped while a group is in flight, the give-way's victim scan skipping in-flight
  conversations (section 1's elastic row); the logprobs / logit_bias veto - upstream's scan
  verbatim (any running request with either keeps the round unpipelined) - plus `bg == nullptr`
  (DS4_READER, section 1); `DS4_PIPE_MIN` via `ds4_env` (default 4, floor 2, as upstream's
  `env_count("MAYA_DS4_PIPE_MIN", 4)`).
- STOP handling: upstream guards its `reap()` against in-flight acts; this tree has no
  `reap()` - the equivalent guards are the write loop's `inflight` skip and the held branch's
  stopped check (a STOP of an in-flight or held conversation ends it at its next round;
  `settle()`'s STOP path touches only `reading` acts, which an in-flight one is not).
- `CMakeLists.txt`: `ds4_pipe_sched_test` registered beside `ds4_ep_test` (no GPU, no CUDA).

**`6e584e758` - step 4, the settings** (`docs/SETTINGS.md` +2): the `SAGUARO_DS4_PIPE` /
`SAGUARO_DS4_PIPE_MIN` rows beside the EP group, default OFF, opt-in until the cards measure
it.

## 3. Tests run and their results

CPU only, no GPU run (the rules); the touched targets only, `nice -n 19`, a new build dir:

- Build: `cmake -S . -B scratch/build-pipe -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75`, then `cmake --build scratch/build-pipe --target maya-ds4
  ds4_pipe_sched_test -j 39` - both built, 0 errors; the only warnings the six pre-existing
  `ds4_kernels.cu` #177-D ones (unused `NW` / `mma_ldsm_x4` / `mma_bf16` / `split_bf16x2`),
  none from the touched files.  The plan names no HIP build for this task; the HIP-relevant
  code in `pipe_ready` is the pre-existing `MAYA_USE_HIP` / `DS4_CUDA_PEER_AR` guards.
- `scratch/build-pipe/ds4_pipe_sched_test` -> `ds4_pipe_sched_test: all checks passed`, exit 0.
  The test (ds4_ep_test's shape, pure): the off / under-minimum drains, the bar itself (4 at
  once engages; 3 of 4 does not), the tick's precedence (a tick due at the bar ticks; under the
  bar it waits), the hold rule (`need + 1 < front`), the split at none in flight (odd halves),
  the submit, the not-ready drain with a tick due, and a sweep over every (need, in_air, front)
  shape to 6 with each one's invariant.
- No engine run, no card: output can change only by batch shape (the pipe changes which rows
  share a window; a reduction order can flip a near-tie) - the greedy check is the card step
  below.

## 4. The manager's card batch (NOT run here - no GPU)

mangonel, clock-locked per AGENTS.md; the DeepSeek GSQ pack on a plain layer split
(`DS4_SPLIT=...` or the engine's own split; **not** `--tp`, **not** `SAGUARO_DS4_EP`, no ERNIE,
no helper GPU - `pipe_ready` refuses those, section 1).  Upstream's own numbers for the shape of
the win (2x RTX PRO 6000 Blackwell 96 GB PCIe 4.0, Maya-S, `DS4_SPLIT=19,21`, 8 clients
streaming, `--max-context 1048576`): `--parallel 6` 226 -> 304 tok/s in all (the GPUs 46% / 53%
-> 78% / 98% busy), `--parallel 7` 227 -> 327 (28 experts on the CPU lane, all on the second
GPU), `--parallel 8 --prefill-chunk 4096` 366 tok/s for 8 at once; greedy answers identical at
6, 7 and 8; 2 at once with `MAYA_DS4_PIPE_MIN=2`: 151 against 170 with the drafter - hence the
minimum 4.

0. Build (mangonel, in the worktree):

```
cmake -S . -B build-pipe -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-pipe --target maya-ds4 -j
```

(the binary: `build-pipe/saguaro-ds4`; the plan's flags, a new build dir)

1. Engagement - one line, at the first pipelined step, on stderr:

```
saguaro ds4: pipelined decode (SAGUARO_DS4_PIPE): two steps in flight across the split's <n> GPUs
```

Absent with `SAGUARO_DS4_PIPE=1`: `pipe_ready` refused (check the gates - EP / ERNIE / `--tp` /
threads / helper / dumps / a failed peer all-reduce; `< 2` groups; the CPU-lane layers on 2
GPUs; `2 * lane_n >= kRing`) or fewer than `SAGUARO_DS4_PIPE_MIN` conversations were ever ready
at once (with `--parallel 4` all 4 must be decoding together; a conversation still reading its
prompt does not count).

2. Throughput + GPU busy, 4 and 8 chats, PIPE=1 vs 0 interleaved - the tree's own driver,
`tools/ds4/parallel_test.py` (the engine's stdin/stdout protocol directly; `--measure` prints
wall, tok/s in all, tok/s a conversation and the GPUs' mean utilisation from nvidia-smi):

```
# per N in 4 8, the arms interleaved (pass p: 0, 1, 0, 1, ... - clock / thermal drift cancels):
SAGUARO_DS4_PIPE=0 /opt/llm/saguaro/.venv/bin/python tools/ds4/parallel_test.py \
  --pack <model>/maya-ds4 --exe build-pipe/saguaro-ds4 --gpus <ids> --lanes <N> \
  --max-new 256 --measure --config <cfg.json> 2>&1 | tee pipe0-N-p<p>.log
SAGUARO_DS4_PIPE=1 /opt/llm/saguaro/.venv/bin/python tools/ds4/parallel_test.py \
  --pack <model>/maya-ds4 --exe build-pipe/saguaro-ds4 --gpus <ids> --lanes <N> \
  --max-new 256 --measure --config <cfg.json> 2>&1 | tee pipe1-N-p<p>.log
```

(the engine inherits the test's environment, so the arm is the shell's `SAGUARO_DS4_PIPE`;
`--config`'s DS4_/SAGUARO_DS4_ settings ride along - keep the two configs identical but for the
pipe; `--gpus` the split's cards in the engine's order; at least 2 passes per arm, interleaved)

3. Greedy equivalence - the same driver's `together` check (every conversation must answer token
for token what it gets alone; greedy, `--spec 0`), at `--lanes 4` and `--lanes 8` with the
batch's 256 tokens:

```
SAGUARO_DS4_PIPE=1 /opt/llm/saguaro/.venv/bin/python tools/ds4/parallel_test.py \
  --pack <model>/maya-ds4 --exe build-pipe/saguaro-ds4 --gpus <ids> --lanes 8 \
  --check-new 256 --spec 0 --config <cfg.json>
```

(exit 0: every answer identical to its alone reference - the `alone` reference runs in the same
process, twice, so the run-to-run determinism is measured, not assumed.)

4. If the greedy tokens differ: the KL against the live x live floor.  Constraint first: a
request with `logprobs` vetoes pipelining (section 1) and a pipelined step extracts no
log-probabilities - the distributions themselves cannot come from a pipelined run, so every KL
arm runs with the pipe off and measures the engine's run-to-run noise.  Procedure:

   a. The floor: two live (`SAGUARO_DS4_PIPE=0`) runs of the same batch with `logprobs=20` (the
      GEN key; each token's `LP` line carries its log-probability and its row's 20 most likely):
      per position, the KL over the top-20 support between the two runs - mean / p99 / max (the
      shape `tools/ik2/kl.py`'s `compare` prints; DS4 has no logits-dump knob, the LP lines are
      the tree's own distributions).
   b. The comparison: the PIPE=1-vs-PIPE=0 greedy mismatches' positions, read against a PIPE=0
      run's `logprobs=20` LP lines: a differing token at a position where the PIPE=0 run is in a
      near-tie (the runner-up within the floor's gap) is the expected batch-shape effect; a
      mismatch where the PIPE=0 run is confident (a gap past the floor) is a real divergence and
      a fail.

5. What to record: the engagement line; per pass, the measure table (tok/s in all, per
conversation, GPU busy) for both arms at 4 and 8; the `together` result; the pass structure.
Against upstream's shape: the GPUs' busy rising toward 78% / 98% at 6-8 chats, tok/s in all
up ~35%.

## 5. Open questions

1. The logprobs / logit_bias veto vs the KL arm (4 above): a pipelined step extracts no
   log-probabilities, so the pipe's own distributions are unmeasurable in this port (upstream's
   veto is the same).  If the KL arms ever must compare pipelined against non-pipelined
   distributions, `pipe_sample` would grow a logprob path - the slot's logits are already staged;
   the extraction is the missing half.
2. Elastic + pipe + an empty pool: `el_cover` fails at submit -> the group's conversations end
   "cancel" (their DONE says cancel), where a non-pipelined round would have ended them "length"
   at the elastic check.  An edge case (elastic on, pipe on, the pool short mid-batch); noted,
   not changed - upstream has no elastic.
3. `DS4_PREFETCH` beside the pipe: allowed (section 1's prefetch row) but never run together
   here; the card batch runs without it.  If prefetch and pipe are ever combined, the mailbox's
   ordering under two groups is the thing to watch.
4. `prof_collect` (DS4_PROF): a pipelined step does not collect it (upstream's shape) - the PROF
   lines miss pipelined rounds.  Timing measurements of a pipelined engine come from the measure
   table, not PROF.
5. The expert cache's cadence: `cache_tick` every 64 pipelined windows (as upstream) instead of
   every step - under a long pipelined run the lane's hits / swaps move on a coarser clock.
   Upstream measured the same tokens; ours is unmeasured (the card batch's greedy check covers
   the tokens).
6. `SAGUARO_DS4_PIPE_MIN=2` at `--parallel 4`: upstream measured 2 at once as slower with the
   drafter (151 vs 170) and kept 4; with DSpark off and 4 chats the bar of 4 engages only when
   all 4 decode together - if the batch shows the bar rarely met at `--parallel 4`,
   `SAGUARO_DS4_PIPE_MIN=2` is the knob (re-measure with the drafter on before believing it).
7. The CHANGELOG line is owed at merge (the house's practice for a user-facing setting) - left
   to the manager; the plan's steps do not name it.