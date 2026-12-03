# REPORT-x10-ds4-ep - DS4 expert-parallel decode, rebased onto dev and EP-aware (no GPU touched)

Base: worktree at dev 63c8b66cc (saguaro/dev has since moved to c13dfb561 - the normal merge step is owed at
intake).  Switch: `SAGUARO_DS4_EP=1` (`DS4_*` names work too through the engine's `ds4_env`), default OFF; with it
`SAGUARO_DS4_EP_PAIRS` ("0:1,2:3"), `SAGUARO_DS4_EP_SHARE` (0.5), `SAGUARO_DS4_EP_DEBUG` and the rebased
`SAGUARO_DS4_MODULE_WARM` (auto-on with EP: CUDA's lazy-load deadlock - a kernel's first load waits for the card's
running work and EP's spinning takes are that work).  Nothing was run on a GPU: the round built no GPU code (no
nvcc/hipcc in this environment), ran CPU-only checks, and left every card step to the manager (list below).

## What changed, step by step (commits, oldest first)

1. `85b81eedd` cherry-pick of `3cdcb909c` (DS4_EP=1 core) onto dev - two conflicts resolved:
   `route_publish_kernel` (dev's `nf`/turbo lines kept, the EP `v0`/`ep`/`kEpTag` logic added on top) and the decode
   window entry (EP's `ep_window` beside dev's DS4_PROF lines).  The cherry-pick silently dropped the two
   `ep_release` hunks (they were adjacent to dev-drifted lines) - re-applied by hand in the same commit: a failed
   async window releases the takes of the layers it never published.  (They rode the core commit while their
   function definition arrives with the hang-fix two commits on - as in the prototype's own range, the commits
   between are not individually compilable; HEAD is what matters.)
2. `1696ccab4` `9350d68c8` hang fix (`xfer_wait1`, `ep_check_routed`, `ep_release`).
3. `1abef84c0` + `a6fd256a5` `8d80fdb1d`/`c9d8e14ab` `DS4_MODULE_WARM` (kernel-registration interposer, per-device
   warm, `DS4_MODULE_WARM_SKIP/_MB`, forced with EP).
4. `98551e41d` + `5db83f7a3` EP_DEBUG's two follow-ups.  (`a7f5885d5` DS4_NUMA_STAGE was NOT re-picked: dev already
   carries it as `ddbb68449`.)
5. `d390a25e2`, `814588303`, `e54339b06` port fixes: this tree's names (`maya::ds4`, `SAGUARO_DS4_*`, the
   `saguaro ds4: ` log prefix, `MAYA_USE_HIP`), and the pool's room now reads `keep_b(d)` (the measured run reserve
   of #1026) instead of the base's bare `reserve_mib`.
6. `ee27263ea` step 2 - the live features made EP-aware (below) + `src/ds4/ds4_ep.hpp` + `tests/ds4_ep_test.cpp` +
   CMake + INFO counters.
7. `ebc096909` docs: DIVERGENCE.md item 17, CHANGELOG 1.2.9 draft.

## The mechanism (unchanged from the prototype, as parked)

Each paired card keeps `DS4_EP_SHARE` of its expert room (before placement) as a pool of its partner's layers'
most-routed CPU-lane experts (`ep_select`, by the routing profile, greedy fit - now `ep_select_pool`).  To the owner
they stay CPU-lane experts everywhere else (RAM copy, prompt/flow path, host-routed path); only decode's async
routing hands them over: their `vram_tab` entry is `kEpTag`, the route kernels plan 0 for them and publish the
token's x, the partner takes the request on its own high-priority stream (`helper_take` on the `ep_tab`), runs the
EXL3/MXFP4 kernels into a host-mapped partial and flags it, and the owner adds the partial after its own sum
(`ep_add`, fixed order).  Load checks (token path vs window paths T 2..16 per split layer, and the routed check with
the partner's stream parked on a hand-off - the hang of 11-15) run before the service thread.

## EP-awareness of the live features (the round's real work)

`ep_reserve` refuses much less now.  What each feature touches and why it runs beside EP:

| feature | why it is safe / what changed |
|---|---|
| `DS4_READER` (+ its rd_hold "hold by table entries") | the hold loop walks slot-based experts (`slot >= pv_n`); a held expert has no slot, its entry is never zeroed or restored; the hand-off waits are `xfer_wait1`-style (forced with EP, and READ_HELP already forces EAGER loads) |
| `DS4_BORROW` + `DS4_LEND_SHADOW` + `DS4_FAT_LENT` | lend/lend_hold/borrow room all work on the tail's VRAM slots; held experts have none; `lent_v` (FAT_LENT) is slot-based |
| `DS4_ELASTIC_TAKE` | `el_take`/`el_give_back` evict/restore slot-held experts only (`l.slot[x] == sl`), the EP pool is a separate `dalloc` outside the tail, so takes, shadows and give-backs never see held experts |
| `DS4_PREFETCH` | NEW guard: `xp_ask` never stages a held expert and `xp_loop` re-checks before `xp_map` - a ring copy mapped into `vram_tab` would replace `kEpTag` and make owner and partner compute the same expert (double count); serve_lane never reaches the xp accounting for a held pick (its CPU-lane branch is skipped first) |
| `DS4_READ_HELP` | the deadlock that made the base refuse it was lazy module loading on a spinning thread - `DS4_EP` now forces `DS4_MODULE_WARM` (EAGER also does it); its tail carve-out and helper buffers are slot/byte-range based, untouched by EP |
| expert cache (`--expert-cache`, default on) + `DS4_COPY_SWAP` | NEW guard: held experts never reach the VRAM swap-in candidate (`ep_swappable` in `cache_queue` - the settle/settle-feed paths feed `cpu_hits` by heat, which counts held picks too), and a stale queued swap is dropped in `cache_switch`.  serve_lane does not push held picks into `cpu_hits` at all, so the RAM tier and copy swaps never see them either; a RAM copy of a held expert only feeds the prompt path, which treats it as an ordinary CPU-lane expert |
| PCIe stream lane (lane-class cards, zero-copy) | unchanged base guard (`zc_layer_full` refuses EP layers) plus: pulls are taken from `picks`, where held picks are already gone |

Still refused at load (said with a reason): `DS4_HELPER`/`DS4_TP_GGUF_UNEVEN` (their own tables and pools),
`DS4_RECENT` (its fills land in VRAM slots by their own rule - not in the plan's list; the live elastic-take
configs already run with it off), non-GGUF packs, and sync decode / `DS4_ASYNC_T < 16` (EP is an async-window
feature).

Off-path identity: every new branch is `ep_owned(...)`/`l.ep_dev >= 0`/`ep_on`, all false with the switch off
(`ep_at` is empty, no tag is ever written); the two extra table comparisons in the route kernels read `kEpTag`, a
value nothing writes with EP off.  NOTE the other direction: with EP **on** the token stream is NOT bit-identical to
EP off (the partner's partial is added in its own order - the prototype said it too: "Inexact vs off").

## INFO / counters that prove it ran

* load: `saguaro ds4: DS4_EP on: CUDA0 <-> CUDA1 ...; each card's pool ...; decode's routing only - and beside it:
  DS4_PREFETCH DS4_LEND_SHADOW ... expert-cache (held experts take no owner slot, no swap, no prefetch map, no lane
  pull)`; `DS4_EP: CUDA%d holds %d experts of CUDA%d's layers ...`; `DS4_EP check: ... ep_add exact`;
  `DS4_EP routed check: ...`; with MODULE_WARM: `CUDA%d DS4_MODULE_WARM: %d kernels loaded`.
* run: every 16384 requests of the split layers: `DS4_EP: N requests ...: %.1f%% on the partner, %.1f%% on the CPU
  lane, the rest in the owner's VRAM; N partner jobs enqueued, N takes released` (new `ep_jobs`/`ep_rel`).
* `SAGUARO_DS4_EP_DEBUG=1`: the stall watch (oldest unanswered job, every unanswered job's flags).

## Files

`src/ds4/ds4_model.cu` (EP engine + guards, ~+700 over dev), `src/ds4/ds4_kernels.cu`/`.cuh` (kEpTag, ep_add,
xfer_wait1), `src/ds4/ds4_main.cpp`/`src/ds4/ds4_model.hpp` (module warm), `src/ds4/ds4_ep.hpp` (NEW: share, pairs,
pool, swappable rule), `tests/ds4_ep_test.cpp` (NEW) + `CMakeLists.txt`, `docs/DIVERGENCE.md`, `CHANGELOG.md`.

## Tests run here (CPU only, one at a time)

* `tests/ds4_ep_test.cpp` - built by the real CMake (configure `-DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF
  -DMAYA_BUILD_TESTS=ON` in scratch/cmake) and run: 23 checks OK; ctest `-R "ds4_ep_test|ds4_serve_wire_test"`: 2/2
  OK (ds4_serve_wire_test: ALL PASSED - the adjacent pure-logic module).
* `tools/check_hip_compat.py`: OK (every CUDA name the EP/main code adds is mapped or CUDA-guarded; `__nanosleep`
  and the interposer sit in `#if !defined(MAYA_USE_HIP)`/`__CUDA_ARCH__` arms).
* `tools/test_hip_compat.py`: 5 OK.  `tools/test_settings_doc.py`: 5 OK.
  `tools/saguaro/rename_upstream.py --check`: CHECK OK.
* brace-net 0 on every touched C/C++ file.

## Left for the manager (GPU - not run here)

1. `saguaro-ds4` CUDA builds (this box has no nvcc): sm_75 at least, the P40 sm_61 build, and the AMD build (HIP);
   `tools/hip_syntax_check.py` rows.
2. t1-style load + 3 requests with the **live** feature set and `SAGUARO_DS4_EP=1` (reader, borrow + lend-shadow +
   FAT_LENT, elastic take, prefetch, read help, expert cache on; helper/recent off): must load past `ep_check` +
   `ep_check_routed` and answer; then the same with EP off (bit-exactness of the off run against today's dev).
3. Speed: solo and n2 against live, `DS4_EP_DEBUG=1` on the first runs; the -38 %-solo gap is this engine's old
   figure and this round changed no speed path - the EP-aware pass buys the load, not the margin.
4. If exactness matters for the ledger: the on-run is exact within itself (window = token path per the load check)
   but inexact against EP-off, as the prototype.

## Open questions

* `logs/strata/FUTURE-IMPROVEMENTS.md` and `ref/PERF-LEDGER.md` are not in the worktree (logs/ is gitignored, the
  ledger lives untracked in maya), so the "list + lessons" were taken from the EP commits' messages and the code
  itself; if the ledger's EP paragraphs hold more lessons, compare at intake.  `bench/ds4-ep` is likewise not in
  git anywhere - the bench script did not come over.
* `DS4_RECENT` stayed refused (not in the plan's list; its VRAM-slot fills would need the same unbind rule).  Right
  to keep it, or should the swap-side rule extend to it?
* With the partner pools static, hot held experts never migrate back to the owner and the pool never re-selects;
  re-selecting between runs (the profile updates) is an obvious follow-up, not in this round.
* dev moved to c13dfb561 after this base; the merge at intake is a no-expectation-changes merge unless dev's w1
  work touched src/ds4 (it is tooling).
