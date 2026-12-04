# REPORT - M2: the Monitor's expert-cache facts for Qwen4 (parity gap 5)

Plan: `./PLAN-m2-qwen4-monitor-facts.md`. Role: coder. Base: `saguaro/dev` at `a1f739b83`; branch
`saguaro/q1-m2-qwen4-monitor-facts`. Printing only on the engine side; no GPU run (the run's own constraint -
no GPU - was respected throughout: the build check is a compile, the tests are driver/page logic). Carried out
step by step and committed per step.

## What the gap was

QFN's Monitor shows the expert-cache facts - the routed experts in VRAM vs on the CPU pool, the per-token hit /
fetch / promotion rates, the hybrid share, and the per-card map. The server reads them from the engine's lines:
`serve/qfn_engine.py`'s driver (GENERATED from `engines/qfn/serve/server.py` by `tools/saguaro/extract_qfn_engine.py`)
parses `INFO` lines into `engine.info` and `STAT` lines into `engine.stat` / `stat_history`; `serve/gpu_map.py` draws
the per-card map from the `VRAM dev=` lines; `serve/web/server.js`'s `tierShares` and `serve/web/monitor.js`'s
"Where the experts live" / Tiers card draw the bar and the tiles. The Qwen4 runtime engine
(`engines/qfn/src/qwen35/q36_engine.cu`, saguaro-qfn) printed its placement to **stderr only** ("GPU N: every routed
expert ...", "hybrid experts: X of Y batch entries on the GPU", "split experts: A of B GiB in VRAM") and sent **no**
INFO / VRAM / STAT lines the server reads - so a Qwen4 runtime engine's Experts card and GPU map stayed empty.

## What changed

### Step 2 - the engine prints the same lines (commit `6242cd738`, `engines/qfn/src/qwen35/q36_engine.cu`, +162/-1)

At READY (`Serve::run`), after the existing `INFO context=` block:

- `INFO engine_kind=qfn experts=<N> vram_slots=<N> vram_gb=<F> ram_slots=<N> ram_gb=<F>` - **QFN's exact format**
  (`generate.cpp`; `test_dashboard.py`'s `QfnStatsToMonitor` already pins it), so the page's `tierSet` picks the `qfn`
  tiles and `tierShares` the qfn bar. `experts` = the routed count over the placed layers + the MTP block;
  `vram_slots` / `vram_gb` the expert blobs the cards hold; `ram_slots` / `ram_gb` the **CPU pool's own share** - a
  hybrid layer's experts no slot holds - so the tiers are disjoint and the bar sums to 100%. A dense model (no routed
  experts): zeros (the `engine_kind` line prints unconditionally; the layout line only when `experts > 0`).
- `INFO expert_slots=<N> expert_cache_mib=<N> hybrid=<0|1> split_gpus=<N>[ head_split=1][ pipe_lanes=<N>]` - the
  split's shape and, when on, the head split and the pipelined lanes (what QFN has no need to say). `expert_slots` /
  `expert_cache_mib` feed the Settings page's Experts line.
- one `VRAM dev=<d> pci=<...> total=<...> free=<...> weights=<...> pool=<...> slots=<...> ctx=<...> layers=<a>-<b>`
  per card (`serve/gpu_map.py`): `total` / `free` from the device, `pool` the card's layers' expert-blob bytes,
  `slots` their expert slots, the layers' range. `weights` is the dense weight bytes the load booked there - new
  `Model::wbytes` / `wpack` (load()'s bookkeeping of every weight `cudaMalloc`, by device) **less** the packed Q8_0
  decode copies the placement gave back, so given-back copies are not double-counted.

Per decode window (at most once a second, as QFN allows) and after a solo answer's DONE - `Serve::stat_emit`:

- `STAT vram_hit=<F> ram_fetch=<F> disk=0.000 promo=<F> vram_used=<N> vram_slots=<N> ram_used=<N> ram_gb=<F>
  vram_gb=<F> disk_gb=0.0 active=<N>` - the hybrid entries (`Engine::hy_gpu` / `hy_cpu` / `hy_swaps`) of the stretch
  since the last reading, over its generated tokens: the GPU slots' share, the CPU pool's and the slot swaps' per
  token. The placement figures never move; `disk` / `disk_gb` stay 0 (no SSD tier - the pinned pool holds every expert
  of a hybrid layer). `tok_s` / `ms_tok` / `draft_acc` / `draft_off` are left off (the page reads the token rate from
  the request, not the STAT; `PROM_STAT` exports only the keys present).

Printing only - no behaviour change, `serve/qfn_engine.py` (generated) and `engines/qfn/serve/server.py` untouched,
no web code touched (`tierShares` / `TIER_SETS` / `monitor.js` already handle `engine_kind=qfn`).

### Step 3 - the tests (commit `ba2e3abf6`, `serve/test_qwen4_ui.py`, +104/-1)

Mirroring `test_dashboard.py`'s `QfnStatsToMonitor` and `test_new_engines_ui.py`'s QFN card check:

- `Qwen4MonitorFacts` feeds a sample of q36's lines (the INFO pair, one VRAM line, the STAT) to the real batch
  driver's `_pump` (`object.__new__` of `server._qfn_engine_class()`, a `FakeProc`'s stdout) and asserts what lands:
  `engine.info` (engine_kind, experts, vram_slots, ram_slots, expert_slots, expert_cache_mib, hybrid, split_gpus,
  head_split, pipe_lanes), `engine.vram` (the VRAM line diverted to the card's map: dev, slots, layers),
  `engine.stat` / `stat_history`, and a `Service.metrics()`'s `engine` / `tiers.now` / `tiers.history` / `gpu_map`
  fields - every one the Experts card and GPU map read for a qfn engine.
- `test_the_lines_are_the_formats_q36_engine_prints` holds the fixtures to the `printf` formats in `q36_engine.cu`
  (both halves of the split VRAM and STAT literals), the head split (`" head_split=1"`) and pipelined lanes
  (`" pipe_lanes=%d"`) as the layout line's optional suffixes.
- `Page.test_monitor_qwen4_experts_card` is the **card check** (below).

Fixtures are Qwen4-35B-A3B's shape (40 layers x 256 experts = 10240 routed, hybrid over the 4x T4 box: 2048 in VRAM
slots, the CPU pool the rest - the tiers disjoint, the bar summing to 100%).

## Files

- `engines/qfn/src/qwen35/q36_engine.cu` (step 2, modified, +162/-1 - the printing)
- `serve/test_qwen4_ui.py` (step 3, modified, +104/-1 - the tests)
- `REPORT-m2-qwen4-monitor-facts.md` (this file; force-added past the shared `REPORT-*.md` exclude, the house way)

No `serve/qfn_engine.py` (generated), no `engines/qfn/serve/server.py`, no web code, no engine or GPU binary
touched. `scratch/m2-build2/` holds the build-check artifacts (gitignored).

## Build check

A fresh compile of the unchanged `.cu` in a new build dir (`scratch/m2-build2`), per the plan:

```
/usr/local/cuda-13.1/bin/nvcc -std=c++20 -arch=sm_75 -DSAGUARO_Q36_CPU_POOL=1 \
    -Iengines/qfn/include -c engines/qfn/src/qwen35/q36_engine.cu -o scratch/m2-build2/q36_engine.o
```

nvcc 13.1 V13.1.115. **EXIT=0**, object 7,108,872 bytes. Only the file's five pre-existing warnings (lines 337 /
371 / 2276 - `k_add`, `k_gate_rows`, `HostKv::cells` declared but never referenced; 3402 / 3833 - `v`, `D` set but
never used), **no errors**. `-arch=sm_75` is Turing - the T4 the geometry targets. No GPU was used (compile only).

## Tests run and their results

Only the module the plan's change touches, run one at a time (per the run rules), with
`/opt/llm/saguaro/.venv/bin/python`:

- `serve.test_qwen4_ui` - **9 tests OK**: `Naming` 4 (unchanged), `Page` 2 (`test_levels_and_names` unchanged,
  `test_monitor_qwen4_experts_card` new), `Qwen4MonitorFacts` 3 (all new). The card check ran under node v20.19.2.

No other test module was run (the plan names none; `serve/test_dashboard.py`'s `QfnStatsToMonitor` - the QFN facts
test mirrored here - was read, not modified, and is unaffected).

## The card check

`Page.test_monitor_qwen4_experts_card` runs the page's **real** JS under node against q36's INFO + STAT - the
pure-logic card check the repo uses for QFN / hy4 / ik2 (no browser, no GPU). It feeds `info_of(Q36_KIND)` and the
parsed `Q36_STAT` through `serve/web/monitor.js`'s `tierSet` / `hasExpertTiers` and `serve/web/server.js`'s
`tierShares`, and asserts what the Experts card computes for a Qwen4 runtime engine:

- `tierSet({engine_kind: "qfn"})` -> the **qfn tiles**, filled by the STAT: `Promoted = 0.3`, `From RAM = 2.1`,
  `From SSD = 0.0` (per token) - the tiles a Qwen4 engine's Monitor showed empty before this plan.
- `tierShares` -> the **Experts bar**: `vu = 2048` (in VRAM), `ru = 8192` (on the CPU pool), `total = 10240` (the
  routed experts), `disk = 0` (nothing on the SSD); `vramGb = 1.6`, `ramGb = 6.4`, `diskGb = 0.0`.
- `hasExpertTiers({now: <stat>}, {engine_kind: "qfn"})` -> `true` (the card has tier readings to report, so the
  Banners' `tierAdvice` gate lets it through).

The on-card visual confirmation (the live page against a running engine) is left to the manager - below.

## Commits

- `6242cd738` q36: the Monitor's expert-cache facts - the same INFO / VRAM / STAT lines QFN's engine prints (step 2)
- `ba2e3abf6` q36: tests for the Monitor's expert-cache facts - q36's INFO / VRAM / STAT lines through the driver and the page's Experts card (step 3)
- (this report) q36: REPORT-m2-qwen4-monitor-facts.md

No Co-Authored-By / Claude-Session / Assisted-by trailers; each commit `git add`ed only its own file(s) (the report
`git add -f`'d past the shared `REPORT-*.md` exclude).

## GPU tests left to the manager

This change is printing only; the build check is a compile and the tests are driver/page logic - neither needs a
card. To confirm the facts on the metal (a 4x T4 box, or one T4 with the hybrid CPU pool):

1. Build saguaro-qfn (tokenizer box first, then the engine) and load Qwen4-35B-A3B (`--split-gpus 4`, or one T4 with
   the hybrid placement). At READY, on **stdout**, confirm: `INFO engine_kind=qfn experts=10240 vram_slots=...
   vram_gb=... ram_slots=... ram_gb=...`; `INFO expert_slots=... expert_cache_mib=... hybrid=1 split_gpus=N` (plus
   `head_split=1` / `pipe_lanes=N` when those are on - step 6); and one `VRAM dev=` line per card.
2. Open the Monitor -> the **Experts card**: the bar shows the routed experts split VRAM / CPU pool with their GiB;
   the qfn tiles (Promoted / From RAM / From SSD) are present.
3. Run a conversation: `STAT` lines appear (at most once a second) and the tiles update live (`vram_hit`,
   `ram_fetch`, `promo`); the Tiers sparklines fill.
4. The **GPU map** ("What fills the GPU") shows each card's `weights` / `pool` / `slots` / `layers` from the VRAM
   lines, and `weights` does not double-count the packed Q8_0 copies the placement gave back.
5. Check `vram_slots + ram_slots == experts` (the tiers are disjoint - the bar sums to 100%) for the load's
   placement, and that `ram_gb` / `vram_gb` scale with the slots.
6. With `SAGUARO_Q36_HEAD_SPLIT` on and `--batch` / `SAGUARO_Q36_PIPE` lanes, confirm `head_split=1` and
   `pipe_lanes=N` appear on the layout line.
7. A **dense** Qwen4 (no routed experts): the `engine_kind` line prints `experts=0` and the Experts card handles the
   zero (no tiers, no crash).

## Open questions

1. **`engine_kind=qfn`, not a new kind.** q36 reports `engine_kind=qfn` so the Monitor reuses QFN's expert tiers
   (`TIER_SETS.qfn`), the CPU lane, and `tierAdvice` - the only kind that gives a hybrid MoE engine those tiles - and
   `serve/test_qwen4_ui.py` / `serve/test_qwen4_frontend.py` already assume it. Side effect accepted: `serve/models.py`
   then marks Qwen4's context range with YaRN above 262144 (top 1048576), which is defensible for q36's runtime
   ladder. If a distinct `engine_kind` (e.g. `qwen4`) is wanted instead, that is a page-side change (`TIER_SETS`,
   `tierSet`, `tierShares`, the frontend tests), not just printing.
2. **STAT keys left off.** `tok_s` / `ms_tok` / `draft_acc` / `draft_off` are deliberately not printed: the page reads
   the token rate from the request (not the STAT), and `PROM_STAT` exports only the keys present, so omitting them
   keeps the gauges honest. If the manager wants the per-window rate on the STAT line too, it is a one-line add.
3. **`disk=0.000` / `disk_gb=0.0` are constants.** q36 has no SSD tier (the pinned CPU pool holds every expert of a
   hybrid layer), so the line prints them as literals rather than computing them - unlike QFN's `--resident-budget-gib`
   rig, whose `disk=` / `disk_gb=` are read fields (`test_dashboard.py` pins that difference).
4. **STAT cadence.** Printed at the end of a decode window (rate-limited to at most once a second, as QFN allows) and
   forced after a solo answer's DONE - **not** on every batch DONE / first-token / cancel, which would double-count a
   batch's windows and skew the read routing. A stretch with no generated tokens folds its deltas into the next
   emission rather than printing a zero row.
5. **INFO `vram_gb` / `ram_gb` arrive as strings.** The driver's INFO parser keeps a non-all-digit value as a string
   (`"1.6"`), so `engine.info["vram_gb"]` is `"1.6"`; the Experts bar reads the **GiB from the STAT** (a float), not
   from the INFO, so this is cosmetic. Noted in case a page consumer ever reads `engine.info["vram_gb"]` directly.