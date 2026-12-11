# REPORT-solo-mode-flag-3 - the last gap: a chat alone in its slot, as fast as rc1's solo loop

Base `2d82460830` (solo-mode-flag-2, the report). v2 closed Ken's bug and everything with 2+ chats; **alone** is
still slower than rc1's solo loop. The 12-10 card A/B (rc1 -> v2, tok/s, same tokens):

- **mortar** (1 GPU, serial windows): left alone after a neighbour 66 -> 97; 2 chats 115 -> 128; **ALONE
  107.4 -> 100.4**; **29K next turn 104 -> 91**.
- **mangonel** (4 x T4, piped): 2/4/6/8 chats equal or better; **ALONE 80.2/83.7/87.7 -> 75.8/78.7/82.8**;
  **111K next turn 66 -> 58**.

Where the time goes (the engine logs the plan quotes):

- mangonel: rc1's solo loop = **22.3-22.9 ms per window ALL IN**. v2's lone slot = 22.4 launch to picks +
  **1.9 gated drafts after** + 0.1 idle. The 1.9 ms is v2's synchronous gated `draft()` running inside the
  verdict and **blocking the pump** - the follow-up v2's open question 1 named ("launch the round, gate each
  step from `pm_collect`").
- mortar: rc1 **17.7 ms** per window all in. v2 **19.6** = run 17.3 + **commit 0.65 + emit 1.5 + adapt 0.1**.
  The draft is inside *run* (17.3 ~ rc1's 17.7); the gap is the slot path's constant per-window overhead.

Three commits, one per part of the plan (P1 = step 1 the gated chain, P2 = step 3 the serial rest, P3 = step 4
the nits and docs; step 2 is the diagnosis below, report-only, no code). The plan's part numbers are kept in the
messages. No GPU runs (the plan's); no serve-side change (the causes are engine and docs).

## Step 1 (P1, `263b414cc0`) - the lone slot's gated chain, non-blocking, on the piped path

**How the solo loop drafts, quoted.** The solo loop is the spec loop's decode thread
(`generate.cpp:29439` `while ((int64_t) produced.size() < max_new)`), single-threaded with nothing else to do.
Its MTP leg is one call (`draft_next`, `generate.cpp:29436`):

```cpp
return mtp.draft(T_, outv.data(), p, a_, drafts.data(), err, dprob.data(), (float) o.spec_min_p);
```

`MtpDrafter::draft` with a threshold (`mtp.cpp`, the `min_p > 0` branch) is NOT launch-everything. It:

1. launches the round ALONE - `host_launch(T, cp, max_steps, [&] { return launch_round_steps(T, cp, 1, err); },
   err)` (`mtp.cpp:2117`);
2. spin-waits the FIRST step's token and probability on pinned host memory - `wait_step(0)` (`mtp.cpp:2135`)
   reads `h_out_[0]` / `h_prob_[0]` as the GPU writes them, no stream sync, no poll granularity;
3. launches each next step ONLY while its predecessor's probability clears the threshold (`mtp.cpp:2141`):

   ```cpp
   for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
   ```

   a draft below `--spec-min-p` costs no GPU work and ends the chain. **The steps are chained on the GPU; the
   host only spin-reads the pinned outputs as they land - no host round trip per step, and the host wait overlaps
   the GPU chain**;
4. one `cudaStreamSynchronize` at the end, for what WAS launched.

The loop then sizes the NEXT window from the same probabilities (`generate.cpp:29447`):

```cpp
T = 1;
while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T;
```

so the window is as narrow as the survivors - that is how the solo loop runs 22.3-22.9 ms ALL IN with 1.44-1.64
drafts. Tokens are emitted after the next window verifies and commits the accepted prefix.

**Why v2's lone slot paid 1.9 ms more.** v2 ran that very `draft()` SYNCHRONOUSLY inside `pm_verdict`. The pump
is multi-tasking - other groups' windows, prompt reads, emits - so the synchronous chain blocked the pump for its
whole 1.9 ms: the window period became window + copy + full chain + poll granularity, the chain an ADD-ON after
the picks rather than overlapped with the pump's own work.

**The port: the same chain, launched here, polled on the pump's ticks.** `MtpDrafter` gains three methods
(`mtp.cpp:1914`, `mtp.hpp`), `draft()`'s gated branch split so a slot's pump never blocks on it:

- `draft_gate_launch(T, tokens, p, a, min_p, err)` (`mtp.cpp:1914`): the branch's staging (`stage_round`, the
  PLE state) and **the round alone** (`host_launch(..., launch_round_steps(Tr, cp, 1, err), ...)`, `:1936`), then
  returns at once. `gate_prefetch_ple(tokens[a])` right after the round (`:1939`) - draft()'s gated branch
  prefetches the accepted row's token there. A launch with no chain (`max_steps <= 0`, or `HostLaunch::kRefused`)
  sets `gate_done_n_ = 0` and reports done with `n_draft 0` (`:1932`, `:1938`) - verification exact, the window is
  served draftless.
- `draft_gate_poll(drafts, n_drafts, err)` (`mtp.cpp:1945`): the wait/gate loop one landing at a time. It reads
  the pinned outputs as they land (`h_out_[gate_n_] < 0` -> in flight, `:1960`), launches each next step only
  while its predecessor clears the gate (`chain_rule_ ? chain_rule_(gate_n_ - 1, pj) : pj >= gate_min_p_`,
  `:1966`) - **the same rule, the same `chain_rule_`** - prefetches `drafts[gate_n_ - 1]` after launching the
  step (`:1978`), and on the in-flight path checks `cudaStreamQuery(cs_)` (`:1981`: `cudaErrorNotReady` is 0, a
  real error is -1; the Success-but-not-landed case is a benign race resolved on the next poll). At the chain's
  end it runs **draft()'s final `cudaStreamSynchronize(cs_)`** (`:1993`) so a window the caller launches after
  the 1 can never meet the chain's K/V writes - the ordering draft()'s return gave, now given by the 1.
- `draft_gate_live()` and the new `gate_live_` / `gate_done_n_` members; both of `draft()`'s in-flight checks
  (`draft_launch`, `draft()`) now also see `gate_live_`.

The two `g_dt` / `g_mp` diagnostics and `progress_at` stay with `draft()` (`mtp.cpp:1907` comment): the gate's
phases differ (no host waits here), and the slot path never enables them. Metal gets stubs that error
(`mtp.cpp:2017`) - the gate's only caller is the pipelined groups, which need a layer split, and a Mac is one
device (`n_pipe == 1`), so the path never runs there.

**The wiring (`generate.cpp`).** In `pm_verdict`'s draft section, the lone slot's branch now launches instead of
drafting (`:18016`):

```cpp
if (solo_in_place && active_total() == 1) {
    if (cudaStreamWaitEvent(d.stream(), pm_rows_ev, 0) != cudaSuccess ||
        !d.draft_gate_launch(L.n[t], outb + L.first[t], L.pos[L.first[t]], keep[b] - 1,
                             (float) o.spec_min_p, err)) { ... }
    G.gate_t = t;
    continue;
}
```

`pm_collect` polls it where the band's `draft_poll` already runs, before the launch loop (`:18045`), so a chain
that ends on this tick is picked up on this tick; on the 1 it sets `draft_ready` / `pm_t2` / the lone draft ms
(`:18051-18056`). The group's next window waits for the chain's end exactly as v2 waited for `draft()`'s return:
the launch loop's in-flight check now counts `gate_t` (`:18388` `pg[gi].gate_t < 0`), `regroup` does too
(`:18106`), and `pipe_inflight` does (`:17693`). The residual copy and the `pm_rows_ev` wait stay (the draft reads
`slot_mtp_rows[b]`). **The same proposals, the same ordering, the same tokens** - verification is exact, the gate
only drops drafts the target would not pick. The band (2..`SAGUARO_PIPED_MTP_MAX`) keeps rc1's
`draft_launch`/`draft_poll`: that path never gated.

**The serial path.** A lone slot on the serial windows (mortar) already runs the same gated `draft()`
synchronously (`generate.cpp:17435`) - which mirrors the solo loop exactly: the solo loop's own chain is
synchronous on its dedicated decode thread, and the serial batch_step's lone slot has no other group's window to
stall. The plan's mortar breakdown puts the draft inside *run* (17.3 ~ rc1's 17.7 all in), so the serial draft is
not an add-on to remove; the serial path's per-window overhead is step 2's subject, and its waste above the band
is step 3. (If the card run shows the serial lone slot's synchronous draft blocking reads or emits, the gate API
wires into the serial loop the same way - a follow-up, not done here because mortar's figures do not call for
it.)

**Target and what the card run reads.** ms per window <= the solo loop's. The lone slot's summary line
(window / draft / idle, `generate.cpp:18583`) now measures the gate: *draft* is the chain polled to its end,
no longer an add-on blocking the pump - the pump's reads, emits and other groups' windows overlap it. If *idle*
dominates after this, the pump's cadence is the next place to look, not the drafter.

## Step 2 (report-only) - what the slot path does per window that grows with context, or only there

The plan's four candidates, traced in the code:

- **Elastic growth - amortized O(1), not per-window context cost.** `slot_grow_or_end`
  (`generate.cpp:16862`) checks whether the slot is already backed for `need` and **returns 0 immediately when it
  is** (`:16872`); `slot_fit` (the grow) fires only when a window crosses a step boundary
  (`SAGUARO_ELASTIC_SLOTS_STEP`, 4096 cells). `need` is `sl.p + win_need` (`:17183`) so it grows with context,
  but the per-window check is O(sessions) and the growth is amortized over the step.
- **Checkpoints - per-turn, not per-window.** The slot grid / prompt-cache checkpoints
  (`generate.cpp:334-371`) are saved and moved at a turn's boundary, not inside a window.
- **Host K/V copies - shared with the solo path, not a difference.** Host-elastic K/V is set for the solo session
  (`generate.cpp:6260` `qsa_set_host_elastic_main`) and for the slots (`:6549`
  `qsa_set_host_elastic_slots`) alike; no per-window host->device K/V copy exists in the slot commit/verify path.
- **K/V streaming (`--kv-resident`, `generate.cpp:704` / `:6328`) - session-level, grows with context, but not
  shown to differ between the paths.** When the context exceeds the VRAM-resident cells, the rest streams from
  pinned RAM. It is a session mechanism both paths use; the code shows no slot-specific per-window streaming
  difference.

**What is slot-only (`runs only there`) is constant, not context-growing:** `commit_slot_prefixes`
(`verify.cpp:4642`) does a per-window `cudaStreamSynchronize(cs_)` (`:4697`) plus an O(window-rows) commit-buffer
build (`:4666` loops `max_t_`, the window width) and an O(keep) PLE update - mortar's *commit 0.65 ms* (the solo
loop commits through `commit()`/`run()`, not this per-slot prefix sync); the plan's breakdown adds token *emit
1.5 ms* and *adapt 0.1 ms* as further slot-path phases. None grows with context.

**Diagnosis, stated even though it is not fixed here.** The constant slot overhead (commit sync + emit + adapt,
mortar's 2.25 ms) explains a FIXED gap, not the -13 % that grows at 111K / 29K. I found **no slot-specific
per-window code that grows with context**: each candidate is either shared with the solo path (host-elastic K/V,
K/V streaming), amortized to O(1) (elastic growth), per-turn (checkpoints), or O(window rows) (commit). The
leading hypothesis for the long-context loss is **elastic-K/V window indirection**: once the context exceeds the
VRAM-resident cells, the slot's host-elastic paged K/V makes each window's gather touch host-pinned pages more -
an indirection cost that grows with the non-resident fraction - but the code does not show a slot-specific
streaming difference, so this needs **per-window card profiling at 29K vs 111K** to confirm and quantify (flagged
for the manager; the fix, if it is the indirection, is a slot K/V-residency policy - a VRAM-budget trade, not a
code change made here).

## Step 3 (P2, `09e9771fb6`) - above the band the drafter rests, and the width's return drafts afresh

Above `SAGUARO_PIPED_MTP_MAX` the width is 0 and the window carries no draft row, but the serial path still ran
every slot's drafter and used none of it (mortar, MAX=1, 2 chats: **0 of 2998 accepted, emit 3.5 ms a window**,
96 vs 115 tok/s). Now it rests. The serial layout lays out no draft rows for a `!draft_ready` slot
(`generate.cpp:17207`):

```cpp
if (solo_in_place && !bs[(size_t) b].draft_ready) {
    // PLAN-solo-mode-flag-3 (step 3): the slot's drafter rested while the width was 0 ... a one-row window;
    // this round's verdict drafts afresh ... Verification is exact either way.
    w = 0;
}
```

and the serial draft block skips the round, the residual-row copy and the re-arm, clearing `draft_ready`
(`generate.cpp:17411`):

```cpp
if (solo_in_place && chain_w == 0) {
    // ... the slot's drafter rests here (no round, no steps, no residual copy) and the width's return drafts
    // afresh ... The drafter's K/V for the cells between is not caught up ...
    sl.draft_ready = false;
}
```

On the piped side, `pm_verdict`'s above-band early return clears `draft_ready` for that group's active slots
(`generate.cpp:17954`), so when the band returns the one-row window the layout gives back is drafted afresh by
this round's verdict rather than reusing a stale one. `draft_first` at admission is kept even above the band
(`generate.cpp:18841`, `:27975`): it is one-shot and keeps the drafter's K/V for cell p-1.

**The minimal catch-up and its known K/V cost (flagged).** The round writes K/V only for its own T cells; while
the width is 0 the gap cells' draft-layer K/V stays zero (a fresh slot) or stale (a reused one). The draft layer
attends to the last `mtp_window` cells (default 32768, `generate.cpp:904`), so a slot that returns to the band
drafts from a degraded window until those gap cells age out. **The tokens are never affected** - verification is
exact, the gap only degrades which drafts are proposed, and a degraded draft is verified and rejected like any
other. This is the same gap the piped path's above-band slots have carried since `SAGUARO_PIPED_MTP_MAX`
defaulted to 2, card-measured equal or better - the precedent for tolerating it. The full catch-up would keep a
bounded ring of the gap's residual rows and prefill the drafter's K/V from it on return; a ring alone only helps
short gaps (mortar's gap is the whole 2-chat period), so it is proposed as a **follow-up pending the card data**,
not built here.

## Step 4 (P3, `fdc257fca9`) - the idle figure is an upper bound; CHANGELOG / SETTINGS

The lone slot's idle ms (v2's summary line) counted every gap between the drafts landing and the next window's
launch. A gap the pump spent holding the window back for something else is not the slot's idle. It is now guarded
(`generate.cpp:18469`):

```cpp
if (G.pm_lone && G.pm_t2_set && may_start && !share_live && !vlen_hold && !ram_short) {
```

- a read owning the pools (`share_live`), a VLEND / VRECLAIM pause (`vlen_hold`), a RAM short (`ram_short`), or
  a window that could not start anyway (`!may_start`) is not counted;
- what remains can still include the commit's landing on stage 0, so the figure is an **upper bound**, said as
  much in the code comment.

`CHANGELOG.md` gains the flag-3 entry above flag-2's (the gated chain launched without blocking the pump, the
serial drafter resting above `SAGUARO_PIPED_MTP_MAX` with its width's return drafting afresh, the idle figure no
longer overstating); `docs/SETTINGS.md`'s `SAGUARO_SOLO_IN_PLACE` row describes the resting serial drafters and
the non-blocking launch. The band and the flag-off shapes are unchanged; the same tokens.

## Files, commits, tests

- **P1 `263b414cc0` (step 1)**: `engines/qfn/include/strata/core/mtp.hpp` (the gate API + the `gate_*`
  members), `engines/qfn/src/core/mtp.cpp` (`draft_gate_launch` / `draft_gate_poll` / `gate_prefetch_ple`, the
  Metal stubs, `gate_live_` in both in-flight checks), `engines/qfn/src/program/generate.cpp` (`PGroup::gate_t`,
  `pipe_inflight`, the `pm_verdict` lone-branch launch, the `pm_collect` poll, the `regroup` / pick / launch-loop
  in-flight checks).
- **P2 `09e9771fb6` (step 3)**: `engines/qfn/src/program/generate.cpp` (the serial layout's width-0 branch, the
  serial draft block's rest, `pm_verdict`'s above-band `draft_ready` clear).
- **P3 `fdc257fca9` (step 4)**: `engines/qfn/src/program/generate.cpp` (the idle guard), `CHANGELOG.md`,
  `docs/SETTINGS.md`.

Step 2 is this report's diagnosis; it changed no code.

Built and tested on this tree (one module at a time). The committed tree is what the builds compiled: the full
sm_75 build ran after the step-1/3/4 `generate.cpp` wiring, and a final incremental build re-ran after the last
`mtp.cpp` edit (the `tokens[a]` prefetch in `draft_gate_launch`), so HEAD is exactly what was compiled.

- CUDA sm_75 engine into the NEW dir: `/opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-sm75-c`
  -> `[ok] engine compiled: scratch/build-sm75-c/qfn/saguaro-qfn`. The one `generate.cpp` warning (unused `w`,
  now `:18568`, was `:18515` at v2's base) is pre-existing and untouched; no warning in `mtp.cpp` / `mtp.hpp`.
- `solo_in_place_test`: 55 checks OK, built and run under c++17 and c++20 (`g++ -std=c++17` / `-std=c++20
  -I engines/qfn/include`; the rule header `solo_in_place.hpp` is unchanged, the checks pin the endpoints and the
  band's value v2 set).
- The 18 CPU modules of the v2 run, all OK (one at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest`):
  `serve.test_slot_solo` (3), `serve.test_conversations` (36), `serve.test_batch_admit_fallback` (10),
  `serve.test_qfn_control_cancel` (2), `serve.test_turn_metrics` (14), `serve.test_park_budget` (18),
  `serve.test_qfn_admit_order` (4), `serve.test_qfn_batch_stats` (9), `serve.test_qfn_slot_alloc` (9),
  `serve.test_qfn_perreq_stats` (8), `serve.test_qfn_read_beats` (2), `serve.test_read_heartbeat` (19),
  `serve.test_qwen4_yield` (2), `serve.test_read_rate_replay` (4), `serve.test_priority` (101),
  `serve.test_read_rate_true` (18), `tools.test_repeatable_switches` (5), `tools.test_settings_doc` (5).
- `tools/check_hip_compat.py`: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, and no void* arithmetic"; the tool's own pre-existing SyntaxWarning aside).

No GPU runs (the plan's). The tokens cannot move: verification is exact, and the gate / rest only drop drafts the
target would not pick or never ran.

## Open questions / for the manager's card run

1. **Does the gate close mangonel's alone gap?** Read the lone slot's summary line (window / draft / idle)
   against rc1's solo loop's 22.3-22.9 ms ALL IN and 1.44-1.64 drafts. The *draft* figure is now the chain polled
   to its end, overlapped with the pump's reads / emits / other groups - not the 1.9 ms add-on v2 measured. If
   *idle* dominates, the pump's cadence is the next place to look, not the drafter.
2. **mortar's two cases**: ALONE (100.4 -> the gate does not change the serial path's draft, which already mirrors
   the solo loop; the gain here is step 3's waste removal) and **2 chats at MAX=1** (the 0-of-2998 / 3.5 ms
   waste - the drafter now rests; confirm the 3.5 ms is gone and no regression). And **left alone after a
   neighbour** (66 -> 97 in v2): a slot that was shared then goes lone again transitions width and gate correctly.
3. **The long-context -13 % (29K mortar, 111K mangonel)** is step 2's open diagnosis: the constant slot overhead
   (commit 0.65 + emit 1.5 + adapt 0.1) is identified, but the context-growing part is not in the code I can see.
   **Per-window profiling at 29K vs 111K** should confirm or refute the elastic-K/V-indirection hypothesis; if it
   is the indirection, the fix is a slot K/V-residency policy (a VRAM-budget trade), flagged not built.
4. **Step 3's minimal catch-up**: is the one-row-window-and-fresh-draft enough, or does the K/V gap degrade
   drafts enough (a slot returning to the band proposes worse drafts until the gap cells age out of `mtp_window`)
   to warrant the bounded-row-ring + prefill follow-up? The card data decides; the tokens are safe either way.
5. **Follow-ups named, not built**: (a) the serial path's `commit_slot_prefixes` stream sync
   (`verify.cpp:4697`) made async would remove mortar's 0.65 ms; (b) the gate API wired into the serial loop if
   the card run shows the serial lone slot's synchronous draft blocking reads / emits; (c) step 3's K/V ring +
   prefill (question 4).
6. **`serve/qfn_engine.py` stays hand-maintained** (the generator was deleted at `3b064de7d9`); no server change
   was needed here, so nothing to regenerate.