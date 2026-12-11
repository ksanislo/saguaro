# REPORT-port-maya-1211.md — the 12-11 Project Maya wave, ported

Branch `saguaro/q1-port-maya-1211`, base v1.3.6-rc5, per `PLAN-port-maya-1211.md` (the plan itself stays
uncommitted; this report is committed at the operator's order, past the shared `info/exclude`, house style).
Source: the upstream survey `scratch/port-maya/REPORT-up-maya-1211.md` (copied from
`/data/llm/saguaro-q1-up-maya-1211/`) and the diffs in `scratch/port-maya/diffs/` (incl. `1667.diff`, fetched
from `origin pull/1667/head`). MIT sources credited in every commit body and in `NOTICE.md`; nothing from the
Attribution-License (qwen4moe/FITQ) code was copied. No GPU was touched: every check below is a syntax check, a
CPU test, or a CPU equivalence proof; the card tests are §"Card tests to run".

## The commits

| commit | item | source (Project Maya, MIT) |
|---|---|---|
| `d58a0cd829` | 1. DS4 GGUF CPU-lane flow | `69a21668aa` (#1505) |
| `f3f9df6af2` | 1. flow: longest-jobs-first + look-ahead order | `4a7b9d504e`'s LPT half, `f4dfb09448` (#1506) |
| `b438712b2e` | 2. DS4 retiming / watchdog / null guards | `fce044666b` (#1580) |
| `c8bf9d66d0` | 2. DS4 `--ppl` lane poisoning | `3164a6db2b` (#1561) |
| `26a1e66657` | 2. DS4 `where()` diagnostics | `2b59fc5825` + `33f781d4c8` + `6dc7b29d4e` (#1318) |
| `489bd42d1d` | 3. loop-guard memo | `1c6718767f` (#1142) |
| `380c981ade` | 3. memo tests | `1c6718767f`'s test half |
| `a00f27e3e3` | 4. answer-room reserve | `bf6d03395f` |
| `35e3a28ec6` | 5. GLM sleep-backoff event waits | `1f103646ca` (open PR #1667), backoff half |
| `e9ed236d39` | 6. Ling one-pass top-k | `e0f2f25154` (#1521) |
| `8be5e9b202` | docs: CHANGELOG line + NOTICE paragraph | — |

## 1. DS4 GGUF-family CPU-lane flow (`d58a0cd829`, `f3f9df6af2`)

**What changed** (`src/ds4/ds4_model.cu`): `cpu_experts_mx` / `cpu_experts_iq` / `cpu_experts_both` restructured
from two barrier batches (gate/up+quants, then downs) into the EXL3 flow's shape - `step0` (gate/up),
`quant1`/`step1` (h quant), `step2` (down) with one batch, so a down job of an entry waits only for that entry's
own gate/up jobs, not for every entry's tail. The jobs are the phases' own - the same sums, bit for bit - only
their start times move. `SAGUARO_DS4_CPU_FLOW=0` restores the two-batch shape (the same switch the EXL3 flow
reads); `SAGUARO_DS4_CPU_FLOW_CHECK=1` re-runs each iq/both call's steps and `memcmp`s the flow's outputs against
them (twice the time; a line every 256 calls or on any difference:
`saguaro ds4: CPU flow check (iq|both): N calls, M differed`). Plus `f3f9df6af2`: `SAGUARO_DS4_LANE_LPT` (on by
default; `=0` the entry order as it was) orders the flow's tickets by token count, ties in order, in all three
functions after the flow gate; and the look-ahead order passes only for a mixed batch (`n_early` counted,
`po = ord` only when early and late entries mix) - before, an all-RAM-resident host passed the identity order
every call and that held the LPT sort off.

**Differs from the source**: env names are `SAGUARO_*` (the rename layer). `DS4_LANE_PAR_QUANT`/`DS4_LANE_XQ`
(`6171b51371`, `4a7b9d504e`'s opt-in half, `74d8048f5f`'s fix for that pair) are **not ported** - this tree
carries no `DS4_LANE_PAR_QUANT` qa block; the run_steps path keeps our serial quants. The flow-check harness
covers iq and both only - upstream has none on mx either. The mx path's fallback keeps its `!band_q` case
(upstream's too). Upstream measured Maya-XS on V100 up to +5 % (single-request A/B +4.7 %, `--bench` +2.0 %),
bit-identical; LPT's own windows read no gain and no loss (kept for the quiet window, where the shape says it
pays) - both measured by upstream, not here.

## 2. DS4 lane-calibration and watchdog fixes (`b438712b2e`, `c8bf9d66d0`, `26a1e66657`)

**#1580** (`b438712b2e`; `ds4_model.cu`, `ds4_os.hpp`, `ds4_store.hpp`): (1) `serve_lane`'s CPU-lane retiming -
a RAM-store miss landing inside the call's own time skewed the sample (`misses0` counted before/after; either way
`lt.warm = false`), and a verify window's multi-token expert (T > 1 with more picks than entries) is not a
1-tok/expert CPU sample; `lane_take_win`'s blanket "no timing of a window's CPU lane" becomes `lt.warm =
(n_cold == 0)` so a speculative window's CPU-lane retiming runs under the same concurrent load as its
stream-lane's. Calibration inputs only - the outputs are the same either way. (2) `ds4_store.hpp`'s `watch()`
collects the chunks to free under `mu_` and frees them (`anon_free`) after the lock goes, via `shrink(want,
to_free)`. (3) `ds4_os.hpp`: `resident_sampled` treats a null pointer as "not resident" (it could reach
mincore/QueryWorkingSetEx); `prefetch_cold` skips null ranges.

**#1561** (`c8bf9d66d0`; `ds4_main.cpp`, `ds4_model.cu`): `--ppl` and `--profile-run` never decode, yet their
lane verdicts could be written to the shared `<pack>/lane-times.txt` and stick a "lane off" onto every later
decode start. Both now default `SAGUARO_DS4_LANE_CAL=none` (an explicit setting still wins) before the `Model`
is built; the cached verdicts' key gains the run's mode (`lane_scope_key`: the CPU-lane thread count when set,
`| store` with the RAM store on); a device no class was timed on (`dev_timed_ok`) writes no verdict at all.
**Moot here**: no `DS4_PPL_STEP` (our `--ppl` is always prompt-only), no `" | one"` verdict site.

**#1318** (`26a1e66657`; `ds4_model.cu`): `where()` (the stuck-window report) gains the handshake-flag
diagnostics in #1318's *final* shape: `win_seq`, each device's two hand-off flags and its members'
acknowledgements (`[slot][member]`, stride 32), each source's rows flags and its readers' acknowledgements
(`[slot][device]`, 32 apart). No `xcnt` (it is device memory the host does not read - `6dc7b29d4e` took it out
of upstream's first version); a null chunk entry is skipped (ours already did). Our engine side already reads
`hand_ack`/`x_ack` at stride 32 (re-verified: the `wait_flags`/`set_flag` sites); this adds the host's report.
The reads stay inside the hmap'd banks.

## 3. Loop-guard memo (`489bd42d1d`, `380c981ade`)

**What changed** (`serve/loop_guard.py`, `docs/SETTINGS.md`, `serve/test_loop_guard.py`): `SAGUARO_LOOP_GUARD_MEMO`
(off unless set, read once). `tool_blocked`, `echoes`, `tool_repeat`, `collapse` and `said_before` walk every
message of the conversation on every request (34 ms at 1,700 messages upstream); with the switch, the three
things they derive from one string alone - a call's arguments in one form, a tool result in one form, the keys of
the pieces of the model's message - are remembered by that string in size-bounded memos (`_Memo`, ~32 M
characters each, two generations, a result that alone would take an eighth is not kept; `_args_plain`/`_result_plain`/
`_said_plain` keys, `_akey`/`_res`/`_said` memo paths). Everything that looks across messages (counts, runs, the
window since the user's last message) is still worked out every request from those - no conversation state to go
stale on edits, cuts, roll-backs or interleaving; the decisions are the same with it on. The collapse limit is
checked while counting (`_conv_over`), not after counting them all. Upstream measured 34 → 5 ms a request at
1,700 messages, 62 → 8 ms at 2,100.

**Differs from the source**: env name `SAGUARO_LOOP_GUARD_MEMO` (rename layer). Upstream's `_gist` `MAYA_PROMPT_MEMO`
branch does not exist here (our `_gist` is the plain regex - a function of its string alone, nothing to memo), so
that hunk is moot. The memo lands on our **pre-loop-guard-repeats** `collapse` (the `q1-loop-guard-repeats`
branch's asked/q_at + floor changes are not merged in this tree): the memo's only collapse change is the
limit-check line, which both shapes share, so the two merge independently. Tests: `Memo` (6 - plain against memo
over random self-repeating conversations as a client sends them, grown/edited/cut/rolled back/taken up again with
other conversations in between, a turning-over small memo, the collapse limit at both sides, `_conv_over` around
the limit, a non-str key going the plain way, eight handler threads at once).

## 4. Answer-room reserve (`a00f27e3e3`)

**What changed** (`serve/server.py`, `serve/test_server.py`): a Qwen4 client whose `max_tokens` meets the
thinking budget (32768 against the default 32768) got the reasoning and **no answer** - the budget went to the
engine whole and the engine closed the thinking at it. `run()`'s inline budget lowering moves into
`Service.lowered_think_budget(budget, max_new, forced=1, *, reserve_answer=False)`: a tiny limit
(`THINK_TINY_LIMIT` or less) keeps its own reserve as before; above it the budget is left alone unless
`reserve_answer` is set - the call site passes `bool(getattr(self.template, "qwen4", False))` - which keeps a
quarter of `max_new`, clamped 512..8192 tokens, for the answer (32768/32768 → 24575 + 512 grace; 2048/2048 →
1535 + 256). Other models unchanged. Tests: `AnswerRoomReserve` (2) - upstream's exact unit table plus an
end-to-end `run()` with the real Qwen4 template (`tools/qwen4/chat_template.jinja`): `think_budget=1791`,
`think_soft=1535`, content delivered, finish stop.

**Differs from the source**: upstream's `MAYA_GLM_ANSWER_RESERVE` branch is **skipped** (no such setting in this
tree) and its `qwen4moe_chat.engine_closes_thinking` note hunk is **moot** (no such module here). One divergence:
upstream applies the grace *after* the tiny reserve (sequential); this tree's tiny branch **excludes** the grace
(`elif`), pinned by `test_reserve_override_cannot_consume_small_limit` (383) and
`test_small_limits_leave_reasoning_and_answer_room` - so tiny+Qwen4 keeps the tiny reserve without the answer
reserve on top (upstream would floor the budget at 1 there). Upstream's tested cases are all above the tiny
limit and all reproduce exactly. Upstream's end-to-end test lives in `serve/test_qwen4moe_think_budget.py`,
which does not exist here; the unit table and the wiring are tested here instead.

## 5. GLM sleep-backoff event waits (`35e3a28ec6`)

**What changed** (`src/core/glm_fast_state.hpp`, `src/core/glm_window.cu`): `glmfast::wait_event` and
`win_pipe_pick` spun `cudaEventQuery` with a bare `yield()` loop (upstream profiled ~2,880 polls a token; the
pick's loop alone ~700 queries / 4-5 ms of API overhead a token; a core burned per draft round). Both now spin
eight iterations then sleep 50 µs per further poll (the pick gates the next draft's cancel, so ~50-100 µs of
added latency is the cheaper side). Output-neutral: the backoff changes only host waiting. No env knob - it is
unconditional, as upstream's is.

**Deferred and flagged**: the PR's other half, `MAYA_GLM_KDA_BAK_PARALLEL` (the round's recurrent-state backup
- 34 layers' S + conv history, ~150 MB - on a side stream ordered after the compute stream and joined back
before the round's kernels; `spec_kda_copy(restore, parallel)`, `cs_bak`/`ev_bak_go`/`ev_bak_done`, the
`glm_window.cu` call sites, the SETTINGS row) is **not ported**: opt-in off, no measured value (the PR's own rig
ran `dflash=0`), and it takes only with a DFlash2-window config - the survey's own verdict is "flagged, not
papered over". If it is ever wanted, `scratch/port-maya/diffs/1667.diff` has the whole thing.

## 6. Ling one-pass top-k (`e9ed236d39`)

**What changed** (`src/ling/ling_main.cu`): `build_target_dist` listed every logit within `40/T` of the best and
then selected - at T = 1 that is nearly the whole vocabulary, ~3 ms a row on the CPU (upstream: sampled decode
+18 % on RX 7900 XTX, same tokens). With `top_k` set (`0 < top_k < V`, `T > 0`) the k best now stay in a small
heap (its front the worst kept) in one pass, then the same `40/T` cut drops the same ones; greedy, `top_k` off,
`top_k >= V` and `T <= 0` keep the old path verbatim. Same order (value, then id) → same k → same dist → same
tokens.

**Differs from the source**: nothing in the code (the port is upstream's shape verbatim, env names not involved).
Upstream added no test; verified here without a GPU with a scratch equivalence check
(`scratch/synchk/ling_topk_equiv.cpp`, uncommitted): old two-pass against new one-pass over 280,000
(logits, T, top_k) shapes - gaussian, tie-heavy (8 distinct values), spiked, flat; T greedy..5.0 and negative;
top_k 0, 1, 2, 5, 40, 256, V-1, V, V+5, -1: **0 mismatches**, `cands` bit-identical.

## Checks run here (no GPU)

- **nvcc syntax** (`-std=c++20 -arch=sm_75 -w`, the target's own defines/includes, `maya_build_id.h` stub):
  `src/ds4/ds4_model.cu`, `src/ds4/ds4_main.cpp`, `src/core/glm_window.cu`, `src/core/glm_fast_path.cu`,
  `src/ling/ling_main.cu` - all rc=0, re-run against the committed tree. ggml headers from the pinned
  `3cf03257f2` llama.cpp commit, sparse-checked out at `scratch/llamacpp` (1.9 MB, excluded). No build dirs
  created (the plan's "new build dirs only" is untouched).
- **`tools/check_non_linux.py`**: 31/31 (`--ggml-dir scratch/llamacpp`; the default run skips one source for want
  of a ggml checkout - pre-existing, not from this wave). `src/core` is shared, so the Metal-stub check ran for
  the GLM commit too.
- **`tools/check_hip_compat.py`**: rc=0 (every CUDA name the HIP build compiles has a mapping; no inline PTX).
- **`tools/saguaro/rename_upstream.py --check`**: CHECK OK (the rename layer is applied).
- **`tools/hip_syntax_check.py`**: NOT RUNNABLE here - no ROCm on this host (`/opt/rocm` absent). Card side.
- **py_compile**: `serve/server.py`, `serve/test_server.py`, `serve/loop_guard.py`, `serve/test_loop_guard.py`.
- **unittest** (one module at a time): `serve.test_loop_guard` 73 OK, and again with `SAGUARO_LOOP_GUARD_MEMO=1`
  73 OK (upstream's claim that the rest of the file passes with the switch on, held here); `serve.test_server`
  247 OK (includes the pinned tiny-limit tests the item-4 divergence protects).
- **Ling equivalence**: 280,000 cases, 0 mismatches (above).

## Card tests to run (the manager)

All six are output-neutral or bit-identical by construction; the card tests confirm the fleet's behaviour and
collect the measured value. Binaries: `saguaro-ds4`, `saguaro-glm`, `saguaro-ling`; Qwen4 through the server.

1. **DS4 CPU-lane flow** (GGUF pack with RAM experts - IQ2_XS/IQ1_M on the 4x T4 or the 9070 XT split):
   - `SAGUARO_DS4_CPU_FLOW_CHECK=1 saguaro-ds4 <pack> ...` a short decode run: stderr shows
     `saguaro ds4: CPU flow check (iq): N calls, 0 differed` and `(both): N calls, 0 differed` (N every 256
     calls); any nonzero `differed` is a stop-ship bug.
   - Bit-identity A/B: same run with `SAGUARO_DS4_CPU_FLOW=0` and with the flow on - the answers (and the
     `--dump-logits` rows if available) identical.
   - Speed A/B: `--bench` (or a single-request decode) with `SAGUARO_DS4_CPU_FLOW=0` vs default; upstream saw
     up to +5 % on V100 (-class hardware), +2.0 % on `--bench`. Then `SAGUARO_DS4_LANE_LPT=0` vs default (the
     flow's ticket order) - expect no regression; LPT pays in the quiet window.
2. **DS4 calibration** (`#1561`/`#1580`): on a pack with a `lane-times.txt`, run `saguaro-ds4 --ppl` (and
   `--profile-run` if used): the engine log shows lane calibration off for the run (the `none` default) and
   `lane-times.txt` gains no verdicts; then a decode start still gets its lane policy. Watchdog: a store-churn
   run (long session, evictions) without a crash or a hang at the store mutex.
3. **Loop-guard memo**: a long agent session (or the synthetic 1,700-message history) with and without
   `SAGUARO_LOOP_GUARD_MEMO=1`: the guard's per-request time drops (server log / TTFT), and the guard's
   decisions in the log are the same (no early/late closes, no missed loops) across edited, cut and interleaved
   histories.
4. **Answer-room reserve**: a Qwen4 chat request with `max_tokens` equal to the thinking budget (32768/32768):
   the response has non-empty `content` and `finish_reason: stop`; the engine's sampling line reads
   `think_budget=25087` and `think_soft=24575`. The 2048/2048 shape reads `think_budget=1791`,
   `think_soft=1535`. A non-Qwen4 model at the same limits is unchanged (no reserve, budget whole).
5. **GLM sleep-backoff**: a DFlash2-window decode (`saguaro-glm`): the answers identical to the pre-port build
   (A/B same tokens - the backoff changes only host waiting), no hang at the pick, and during draft rounds the
   host no longer shows a core pinned by the pick loop (`top`/`htop`). Below bench noise by design - the win is
   the freed core and co-tenancy.
6. **Ling top-k**: `saguaro-ling` sampled decode (`temperature > 0`, `top_k` set) on the 9070 XT / T4: the
   sampled answers identical to the pre-port build at the same seed (same tokens - the dist is bit-identical,
   proven on CPU), and sampled decode tok/s up (~+18 % on upstream's RX 7900 XTX). Greedy (`temperature <= 0`)
   and `top_k` off are untouched (old path verbatim) - one quick spot check each.

## Deferred / flagged (not ported, on purpose)

- **`MAYA_GLM_KDA_BAK_PARALLEL`** (#1667's second half) - see item 5. Whole diff kept at
  `scratch/port-maya/diffs/1667.diff`.
- **`DS4_LANE_XQ` / `DS4_LANE_PAR_QUANT`** (`6171b51371`, `74d8048f5f`) - no qa block in this tree; rides with
  the flow item only if a future wave brings the block.
- **HIP syntax check** - no ROCm here; run `tools/hip_syntax_check.py` on the card side for
  `glm_window.cu`/`glm_fast_path.cu`/`ling_main.cu`/`ds4_model.cu` if the HIP build is exercised (the edits are
  host-side C++ - `std::make_heap`/`yield`/`sleep_for`/`chrono` - and `check_hip_compat.py` passes, so the risk
  is minimal).

## Source material (uncommitted, under `scratch/`)

`scratch/port-maya/REPORT-up-maya-1211.md` (the survey, §4/§5.5/§5.7-5.9/§6/§9/§10 load-bearing),
`scratch/port-maya/diffs/*.diff` (the 12 named diffs + `1667.diff`), `scratch/llamacpp/` (sparse ggml checkout,
pinned commit), `scratch/synchk/` (the syntax-check objects, the `maya_build_id.h` stub, the Ling equivalence
checker and its binary).