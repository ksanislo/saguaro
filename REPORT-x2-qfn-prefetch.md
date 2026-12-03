# X2 - QFN: decode-time expert prefetch over the idle link - REPORT (Saguaro 1.2.9)

Plan: `PLAN-x2-qfn-prefetch.md`. Switch: `SAGUARO_QFN_PREFETCH=1`, **default OFF**; off = not a byte or a line
changes. HIP rides the CUDA path; **Metal untouched** (the switch is not even read there -
`#ifndef SAGUARO_GPU_METAL`). No GPU was touched by this worktree: build and CPU tests only; the card rows are the
manager's (list below). Exactness is by construction, see "Why it is exact".

## The design

**Where.** QFN's decode is a sequence of verify windows; each window walks the layers through
`strata::core::expert_pool_dispatch_multi` (engines/qfn/src/core/expert_source.cpp), which publishes the layer's GPU
plan and then runs the CPU lane. That publish point is the hook. Right after layer L's plan is published - while the
CPU computes L and the PCIe link is otherwise idle - the new `QfnPrefetch` (engines/qfn/src/core/qfn_prefetch.cpp)
lists, for layers **L+1 .. L+ahead**, the experts no cache holds and that the next window is likely to route, and
hands them to `ForesightSwap::predict`, whose per-card non-blocking copy stream (`cudaMemcpyAsync`, a copy engine
beside everything else) moves them host->VRAM. The prompt/prefill path never runs this hook: the guesses only ever
fly while a decode window is being planned, i.e. while the link is idle.

**The ring, and why not the cache's coldest.** The ring is the engine's existing **Foresight swap space**
(`include/strata/core/foresight_swap.hpp`, `SAGUARO_FS_SLOTS`): a few VRAM slots per layer and card, per-layer slot
table, own copy streams, event-checked "copy landed", and the `depth`-finished-windows reuse rule that keeps a slot
from being refilled while a plan in flight can still read it - plus the #2134 `hold`/`unhold` protection against the
adaptive tier moving an expert's RAM bytes mid-copy. `SAGUARO_QFN_PREFETCH=1` with no `SAGUARO_FS_SLOTS` ring
allocates one of its own: `SAGUARO_QFN_PF_RING` slots per layer and card, **default 2** (~2 x 48 blobs, on the live
pack's blob size roughly ~130 MiB per card - the exact figure prints at start: `qfn prefetch: the ring: ... (N
MiB)`), same `SAGUARO_FS_BUDGET` copies per card and window (32), same `SAGUARO_FS_DEPTH` (4).
The expert **cache's coldest** was deliberately not recycled into: the cache's whole safety story is "it never
evicts" (expert_cache.hpp R4.2g), the adaptive tier and its exchanges (#2134) already move bytes around under it, and
the lent buffers are the prompt path's loan tail and the #533 giveback regions whose shrink path must not find a
prefetch slot inside them. The ring instead reuses *its own* coldest slot under the depth rule - the same policy one
level down, without touching either. If VRAM is short the ring's allocation fails with a named error (or move a slot
back with `--vram-reserve-mib`, the swap space's own hint) and the engine runs as if the switch were unset.

**The guess rule** (what the plan calls "the expert profile ranks heat + this conversation's recent picks"):
for each layer M = L+a (a = 1..`SAGUARO_QFN_PF_AHEAD`, default 1, max 4) the candidates are, in order -

1. **recents**: the experts of layer M that this run's verify windows routed within the last
   `SAGUARO_QFN_PF_RECENT` windows (default 8), newest first (each window's router ids are stamped at the dispatch
   of their own layer, so this is exactly "what this conversation picked at M lately"); capped at
   `SAGUARO_QFN_PF_RANK` (default 6);
2. **heat**: the `--expert-profile` ranking (read_expert_profile's hottest-first order, first `rank` pairs of the
   layer), skipping any already listed.

Experts that a cache holds (the plan's residency table) or that the ring already has on its way
(`ForesightSwap::holding`) are not handed at all. At most `SAGUARO_QFN_PF_MAX` (default 2, DS4's `DS4_PREFETCH_MAX`)
candidates are handed per layer step, L+1 before L+2. Without `--expert-profile` there is no heat: the guesses ride
on recents alone (the card test's live config starts with a profile, so heat is there). With an explicit
`SAGUARO_FS_SLOTS` ring the guess rides that ring and behaves like plain Foresight plus the extra source.

**How a hit is used** - unchanged by this feature and exactly what the plan asked for ("a slot table lookup before
the CPU lane takes the expert"): the next window's plan for layer M asks `ForesightSwap::take` first (the
`d.fs->take` branch, ahead of the CPU/PCIe fallthrough); a landed slot becomes a plain GPU group (kind 0) pointing
at the slot bytes, like a cache hit - the grouped kernel reads whatever address the plan carries, no kernel changes.
A copy that has not landed is *not* used: the CPU lane computes the expert exactly as before.

**Hit accounting and the counters** (so the card test can prove it ran):

* start-up: `INFO qfn_prefetch=1 pf_ring=.. pf_ahead=.. pf_max=.. pf_rank=.. pf_recent=..` (stdout, before READY ->
  server.py's `info` dict / Monitor) plus stderr `qfn prefetch: the ring: N slots per layer on C card(s) (M MiB)...`;
* periodic (every `SAGUARO_QFN_PF_LOG`, default 256, windows; 0 off): `saguaro serve: qfn prefetch: window N: G
  guesses handed, C copies queued`;
* end of every solo decode: `saguaro serve: qfn prefetch: G guesses handed, C copies queued, over S layer steps`
  and the ring's own `foresight swap: ... N copies (M from the look-ahead or the guess), X MiB copied (Y MiB of it
  guessed), Z MiB served, H hits on guessed slots, ...` (the swap-space line grew the bytes and the guessed-hit
  counters; its old "router look-ahead" wording became "look-ahead or the guess").

Counters split honestly: *handed* (a guess the ring accepted as new) vs *queued* (a copy actually issued) vs
*served bytes / guess-earned hits* (taken from guessed slots vs. miss-refilled ones).

**Why it is exact.** A guess never chooses who computes an expert: the window's own plan is still built from the
model's router, and `take` turns a *missed* expert into the same kind-0 GPU group a cache hit already is - same
expert bytes, same grouped kernel, the engine's existing exact hit contract (the fp32-scale lesson R4.2h is in the
hit path already). Wrong guess = nothing consumes the slot; late copy = the CPU lane runs; the ring never blocks a
window (a not-landed copy is an `cudaEventQuery` miss, not a wait). With the switch off nothing is allocated, no
env is read beyond a `getenv`, no line is printed, and the dispatch hook is `pf == nullptr`.

**Interactions** (inherited from the swap space, unchanged semantics): off beside
`SAGUARO_VERIFY_DEVICE_PLAN` (named line); `ls.foresight` is true so the lazy short-reads rule and the vision-lend
gate behave as they already do with `SAGUARO_FS_SLOTS`; `SAGUARO_FS_VERIFY=1` reads every landed slot back and
compares it with its source (the deep correctness check, slow); with `SAGUARO_STAGE_SERVE` the stage drives carry no
ring today (nor did Foresight) so the switch is inert there - the single-drive serve path (the T4 live config) is
the covered one. In `--batch` (2 chats) the recent-picks ring is shared by the conversations (the dispatch is one
shared pool): a union heuristic, correctness-neutral; per-slot recents are an open question below.

## Files (commits, oldest first)

| commit | what |
|---|---|
| `d49ccf6bf` | new `engines/qfn/include/strata/core/qfn_prefetch.hpp`, `engines/qfn/src/core/qfn_prefetch.cpp` - the guess (host-only, no CUDA call) and `ring_pick_slot` + `RingSlotView` |
| `cb21adf00` | new `engines/qfn/tests/core/qfn_prefetch_test.cpp`; both registered in `engines/qfn/CMakeLists.txt` (toolkit-free CPU test block; `qfn_prefetch.cpp` joins `strata_engine`); `engines/qfn/metal/CMakeLists.txt` host list grows the same source file (no behavior - the switch stays unwired on Metal) |
| `871cb7573` | `foresight_swap.hpp` + `expert_source.cpp`: `predict` returns whether it queued, new `holding()`, `Slot::by_guess`, byte/guess counters (`copy_bytes`, `predicted_bytes`, `served_bytes`, `guess_hits`), the slot choice now runs `ring_pick_slot`, the report line grew MiB copied/served and guessed-slot hits, `init` caps slots at 64 |
| `a9787d549` | `expert_source.hpp` + `expert_source.cpp`: `ExpertDispatch::pf`, the dispatch hook (record + ask after the plan publish, skip = resident or ring-held) |
| `924039810` | `generate.cpp`: the `SAGUARO_QFN_PREFETCH=1` wiring (auto-ring `foresight_swap_for_prefetch` - new, with `SAGUARO_QFN_PF_RING`, miss-copies closed unless `SAGUARO_FS_ADMIT` is explicit - INFO line, the `pf` env knobs, `set_profile(profile)`, per-request report); the ring line and INFO stay behind `SAGUARO_GPU_METAL`'s exclusion |
| (this commit) | CHANGELOG 1.2.9-draft line + this report |

`engines/qfn/serve/server.py` was **not** touched: the engine child inherits the server environment (and the run
config's `env`), so `SAGUARO_QFN_PREFETCH=1` set in the server environment or the live config reaches the engine,
and the new INFO line rides the existing `INFO ` parser - `serve/qfn_engine.py` needed no re-extract.

## Tests run here (CPU only - one module at a time, no GPU, no engine run)

* `qfn_prefetch_test` (the plan's "CPU tests for the guess rule and the ring"), 24 checks: the ring rule (untouched
  slot wins; coldest reusable wins; a depth-blocked coldest waits behind a reusable warmer one; nothing handable =
  -1; empty = -1) and the guess rule (cold start without a profile guesses nothing; heat order, capped at rank,
  out-of-range and wrong-layer pairs dropped; recents newest-first with the `recent_win` edge inclusive and falling
  out a window later; padding ids and another layer's picks ignored; a hot recent is not handed twice; recents
  capped at rank; a pipelined stamp ahead of the clock is recent; skip frees the hand without counting; ahead=2 asks
  L+1 first and stops at the last layer; a refused copy is a guess, never an issue; record()'s guards).
  - plain `g++ -std=c++20 -Wall -Wextra`: clean; ran: `all checks passed`.
  - CPU-only `cmake` configure (no toolkit): built, ran, and `ctest -R '^qfn_prefetch_test$'`: **1/1 OK**.
* Compile-only checks in a real CUDA configure (`nvcc` 13.1 found, `CMAKE_CUDA_ARCHITECTURES=75`,
  `SAGUARO_BUILD_TESTS=ON`, configure OK): `strata_engine` objects `expert_source.cpp` and `qfn_prefetch.cpp`, and
  `strata` object `generate.cpp` - all compile with the build's own flags; the single warning
  (`generate.cpp` `bt_windows` unused `w`) is pre-existing (same text at the base revision). `qfn_prefetch_test`
  rebuilt and passed in that configure too.
* Not run (no GPU here, and the plan leaves them): anything that opens a device, the engine itself, and every other
  test module (only the plan-named one was run).

## Card test and builds - the manager's list (no GPU here)

1. **CUDA engine build + link** (`strata` -> `saguaro-qfn`) for the T4s (sm_75) and the **P40: sm_61 needs a CUDA 12
   box** - this box's CUDA 13.1 refuses Pascal outright (`nvcc --list-gpu-arch` starts at 75), as the 1.2.8 P40
   commit already noted. Nothing added here touches device code or any `__CUDA_ARCH__` path (all new code is host
   `.cpp`), so the sm_61 risk surface is unchanged. HIP build: the new code uses no API the swap space did not
   already use (`cudaMalloc/cudaMemcpyAsync/cudaEvent*` on the ring's own stream) - expect the hip_compat path as-is.
2. Full `ctest` on a build machine (includes `qfn_prefetch_test`).
3. **Card rows, live config, 4x T4** (+ P40 where the model fits): solo / 2 chats / a long read,
   `SAGUARO_QFN_PREFETCH=1` vs unset. Check: the `INFO qfn_prefetch=1` line; the ring's MiB line fits (else raise
   `--vram-reserve-mib` or lower `SAGUARO_QFN_PF_RING`); the periodic `qfn prefetch:` rows move; the end-of-request
   rows show guesses > 0 and hits > 0 after warm-up; **answers on == off token-for-token** (the exactness gate);
   tok/s delta on/off (the DS4 reference: solo +3.1 %, n2 +1.1 %); also worth one row with
   `SAGUARO_QFN_PF_AHEAD=2` and the slow `SAGUARO_FS_VERIFY=1` deep byte check.
4. Bit-identical default check: any regular run without the switch logs nothing new.

## Open questions

1. **Break-even and the P40.** If the T4 rows show the exact result only breaking even, the plan's rule sends the
   idea (bigger ring / deeper ahead on fat links) to `logs/strata/FUTURE-IMPROVEMENTS.md` "may win on other cards" -
   that file lives under the ignored `logs/` tree, so only the manager can make that row after the card numbers.
2. **Ring size per card.** Default 2 slots/layer is a guess at ~2 usable hits/layer-window; the card test's
   `pf_ring`/hit numbers should pick it (it is one knob, no rebuild).
3. **`--batch` recents are shared** across the batch slots (one shared dispatch). Fine for one busy chat; with 2 hot
   conversations the recent ring is their union. Per-slot recents would mean per-slot dispatch state - parked
   unless the 2-chat row says it matters.
4. **`ahead` default.** The RouterLookahead's own rule is "the next layer only: a deeper guess is too often wrong
   to spend a copy on" (expert_source.cpp:3312); X2 starts at the same 1 and lets the card try 2.
5. `SAGUARO_FS_SLOTS` set **and** `SAGUARO_QFN_PREFETCH=1`: the guess rides the user's ring and its reactive
   miss-copies stay open (that ring's admit default is 1), so that combo's counters mix both sources; the
   prefetch-only ring keeps miss-copies closed so the card comparison measures the guesses.
6. Metal is compiled-in but unwired on purpose (plan: "Metal untouched"); if a Mac ever wants it, someone must
   first check the ring's copy path against the metal_compat shim.
