# REPORT-x5-qfn-work-steal (X5): cards take expert work from busy cards during decode (2026-12-03)

Base: `saguaro/q1-x5-qfn-work-steal` branched at `c13dfb561` (saguaro/dev tip). No GPU was used for anything:
nothing was built with nvcc/hipcc, no engine or `.cu` test binary ran, no nvidia-smi - the one test is a pure-C++
CPU binary. `PLAN-x5-qfn-work-steal.md`'s job: design work stealing for a decode step's routed experts (an idle
card computes some of a busy card's expert rows from its own cache or the RAM copy, results over PCIe), estimate
the gain from the live per-card idle numbers, build it only if the estimate clears 3 %, and say plainly if the
copy cost kills it. **The estimate is 0 on the fleet cards against the 3 % bar; the copy cost does kill it there.
The rules and the cost model landed header-only behind the named switch, default OFF, with nothing wired into the
engine - which is the plan's outcome for an idea that does not clear its bar, and the engine therefore cannot
change, off or on.**

Note on the plan's references: `docs/SURVEY-gpu-utilization-20261109.md`, `docs/PERF-LEDGER.md` and
`logs/strata/FUTURE-IMPROVEMENTS.md` do not exist in this worktree or anywhere in its git history
(`git log --all -- '*SURVEY-gpu-utilization*' '*PERF-LEDGER*' '*FUTURE-IMPROVEMENTS*'` is empty). The estimate
was therefore made from the live numbers the worktree does hold - the monitor capture
`docs/media/monitor-4xT4.svg` (the fleet rig, README 12-03), the measured helper-decode line in
`remote_expert_opt`/`expert_pool_dispatch_multi`, and the model geometry - and the FUTURE-IMPROVEMENTS file was
created (force-added past the shared `logs/` exclude) as the plan's P40 rule requires.

## The commits

| Commit | What |
|---|---|
| `06eeec353` | `engines/qfn/include/strata/core/work_steal.hpp` (the gate, the share, the cost model, the estimator), `engines/qfn/tests/core/work_steal_test.cpp` (ok, CPU only), the `work_steal_test` target in `engines/qfn/CMakeLists.txt` |
| `6d6bc8674` | `logs/strata/FUTURE-IMPROVEMENTS.md` - "may win on other cards": the break-even terms; HIP-rule check of the two new files |
| (this) | this report (force-added past the shared `REPORT-*.md` exclude, the house way) |

## The design (what would run if the estimate had cleared the bar)

The decode window's per-entry plan (`expert_pool_dispatch_multi`, `engines/qfn/src/core/expert_source.cpp`) already
classifies every routed entry: VRAM hit (0), PCIe share (1, copy-engine stream from the pinned RAM copy), another
card (2), CPU row (-1), skipped/dropped (-2, -3). Work stealing adds one more taker for the -1 rows and the
unfetched misses: a **stage card that currently waits** (the layer split has the other 36 layers' owners idle
while one stage computes its experts). The mechanics reuse the shipped cross-card paths end to end:

* **Weights**: from the idle card's own VRAM cache when it holds (layer, expert) - or from the resident RAM expert
  copy, an H2D copy over the idle card's own PCIe link into a slot of its ExpertCache.
* **Activations**: the same q8_1/native activations the busy card publishes (mapped host memory, portable
  allocations, `peer_portable()`), zero-copy on the helper's stream like `RemoteExperts` (z_x_/z_out_).
* **Kernels**: the hit-path kernels (`q8_1` activations + the grouped expert kernel), so a row is **bit-identical**
  on either card (`peer_experts.hpp`'s rule); the (layer, expert) share `expert_steals` fixes which rows move, in
  routing order, so the busy card's weighted row sums keep a stable order run after run.
* **Return**: rows written into the same mapped, pinned host rows the verify graph's `copy_rows_from_mapped`
  already reads - exactly `RemoteExperts::begin`/`finish` and `PeerExperts::launch`/`finish`; the busy card only
  waits on its existing event instead of computing that row.
* **Gate**: `work_steal_off()` names the first reason the switch stays off - not asked
  (`SAGUARO_DECODE_WORK_STEAL`, unset everywhere), not a split of two stage cards or more, a `--peer-device` tier
  or a `--expert-cache-device`/`--remote-expert-opt` spare card already owns the idle time (those shipped
  features ARE the warm-hit case), no resident RAM copy to read blobs from, or the idle card cannot run the
  bit-identical kernels.

## The estimate (off-card numbers, from the worktree)

Fleet rig live capture (`docs/media/monitor-4xT4.svg`, 4x Tesla T4, QFN UD-Q4_K_XL, 1M context, 8 chats decoding,
README 12-03): **GPU load 75 % mean of the 4 cards** (so ~25 % waiting), **PCIe 60/225/48/451 MB/s per card on
Gen3 x16 (~11 GiB/s usable each: under 4 % busy, 784 MB/s all)**, **CPU 82 % of 40 threads**, **VRAM hit 96.0 %**,
**18.98 expert blobs streamed from RAM per token, 0 from SSD**, 7.9 ms per token, 16,692 experts cached in VRAM
over 48.7 GiB (**~3 MiB per UD-Q4_K_XL expert blob**, consistent with geometry.hpp's 3 x 2560 x 640 params at
~5.1 bpw). The shipped-helper evidence (`remote_expert_opt`): on a 2x RX 6900 XT rig, streaming a helper-held
expert over the primary's link instead cost 59 ms against 34 ms per window - ~0.13 ms per 2.2 MiB blob, i.e.
per-blob PCIe cost ≈ bytes / link rate, matching the model.

Priced per steal (`work_steal.hpp`, pinned by the test):

| quantity | value | where it comes from |
|---|---|---|
| copy a cold 3 MiB blob to the idle card (Gen3, 11 GiB/s) | **0.266 ms** | `copy_ms` |
| compute its row on the idle card (180 GiB/s) | 0.016 ms | `compute_ms` |
| return 2 rows of 2560 floats | 0.0017 ms | `return_ms` |
| **cold steal total** | **0.284 ms** | `steal_cold_ms` |
| what the busy card's CPU pool spends on that row today (25 GiB/s effective) | **0.117 ms** | `keep_cpu_ms` |
| **break-even link** | **~29 GiB/s** (Gen4-boundary to Gen5; NVLink clears it) | `break_even_link_gibs` |

Three findings, plainly:

1. **The copy cost kills the RAM-copy variant on our cards.** A cold blob is 2x-5x more expensive to move to an
   idle card than the CPU-pool work it removes, and the busy card's own link is not the wait (under 4 % busy):
   its misses already stream from RAM through the copy engine, off the CPU's cores and overlapped. `steal_gain_pct`
   on the capture's numbers is **0 %** - even priced at its most generous (every miss a CPU row, every removed
   pool-ms shortening the step), because keep < steal clamps the gain to zero. The cards wait on dependencies
   (stage hand-offs, host pacing), not on expert bytes - confirmed by 7.9 ms/token with links idle and 25 % GPU
   idle to spare.
2. **The own-cache variant has no cross-stage hits to steal.** Warm steals pay (no copy: compute + return only,
   and the shipped helper proves the value at 59 -> 34 ms per window) - but a split stage's cache fills from its
   OWN layer range's ranked pairs only ("A STAGE'S FILL DEPENDS ONLY ON ITS OWN RANGE AND ITS OWN FREE VRAM",
   `generate.cpp`), so a waiting stage card holds no blob of its neighbour's layers: the cross-stage warm hit is
   ~0. Where a real idle helper card exists, the feature is already shipped and measured (`--expert-cache-device`
   + `--remote-expert-opt`, and `--peer-device` for one-card primaries) - the gate returns those first.
3. **P40 is the same verdict, not better**: Gen3 link, 24 GB full with its IQ3_S tier, DP4A rows - the copy
   dominates an even cheaper compute. The exact result breaks even-to-loses on our cards; the reopen terms
   (link >= ~29 GiB/s AND the busy stage waiting on its CPU rows AND a warm/shadow tier making the hits real) are
   in `logs/strata/FUTURE-IMPROVEMENTS.md` "may win on other cards".

## What changed and why

- **`engines/qfn/include/strata/core/work_steal.hpp`** (new, header-only, pure arithmetic, no includes beyond
  `<algorithm>`/`<cstdint>`): `work_steal_off` (the gate, reasons named), `expert_steals` (stable monotone
  (layer, expert) share, own salt - a different salt from X4's `prefill_help.hpp` share so a prompt share and a
  decode steal do not chase the same pairs), the cost model (`copy_ms`/`compute_ms`/`return_ms`/`keep_cpu_ms`/
  `steal_cold_ms`/`steal_warm_ms`/`cold_pays`/`break_even_link_gibs`/`warm_rows_within`) and the estimator
  (`DecodeStep`, `steal_gain_pct`, `kGainBarPct` = the plan's 3 %, `worth_building`). **Nothing includes it**: the
  engine compiles the same, so the exact-changes-bit-identical-to-off rule holds by construction and there are no
  INFO counters to show (nothing can run). Metal untouched; no CUDA/HIP source touched, no serve change, so
  `serve/qfn_engine.py` owes no re-extraction (`tools/saguaro/extract_qfn_engine.py` not run - nothing in
  `engines/qfn/serve/server.py` changed).
- **`engines/qfn/tests/core/work_steal_test.cpp`** (new): pins the gate chain, the share (stability, 48x512
  sweep within 3 % of the asked share, monotone nesting), the cost model on the capture's numbers (cold steal
  loses on Gen3 at every plausible pool; break-even ~29 GiB/s between Gen4 and Gen5; warm row pays; returns are
  noise; `warm_rows_within` monotone), and the estimate (fleet rig 0 % -> not worth building; a Gen5 link makes
  the cold steal positive; a fully-warm model exceeds the bar - the estimator is not rigged to say no).
- **`engines/qfn/CMakeLists.txt`**: the `work_steal_test` target beside `share_rules_test` (same header-only,
  no-GPU block as X4's `prefill_help_test`).
- **`logs/strata/FUTURE-IMPROVEMENTS.md`** (new, force-added): the P40-rule entry described above.
- **`CHANGELOG.md` / `docs/`**: untouched - nothing ships and no user-visible knob exists yet (the switch is read
  by nothing); same call as X4, whose landing commit also left CHANGELOG alone.

## Tests (all CPU-only, run one at a time; no CUDA/HIP toolchain invoked)

| Check | Result |
|---|---|
| `g++ -std=c++17 -Wall -Wextra -O1 -Iengines/qfn/include engines/qfn/tests/core/work_steal_test.cpp` + run | `work_steal_test: ok`, rc 0, zero warnings |
| header self-contained (`#include` alone + one call, `-Wpedantic`) | ok |
| HIP rules (`tools/check_hip_compat.py`'s own NAME / hip_lines / HEADER / PTX / VOID_ARITH regexes applied to the two new files, gfx1201+gfx1100 `#if` chains) | clean: no CUDA names, no CUDA headers, no PTX, no void* walks |

Engine builds were not run (CPU-only box, no GPUs to load): the CUDA and HIP builds of `engines/qfn`
(`tools/qfn/build.sh`, `tools/qfn/build_hip.sh`, CI's qfn-hip-compile line) compile the new header only through
the test - which carries no CUDA. No Python test module was named by the plan and none was run; nothing under
`saguaro.py`/serve/ changed.

## GPU tests left to the manager

- `engines/qfn` CUDA + HIP builds with the test registered (plain `ctest work_steal_test` inside them) - expected
  unaffected; the HIP one via `tools/qfn/build_hip.sh` (ROCm compile, no card work).
- The survey's own numbers, if the feature is to be reconsidered: per-stage **SAGUARO_DECODE_TIMING=1
  SAGUARO_VERIFY_PROFILE=1** runs on the 4x T4 with 8 chats (the miss split: streamed vs CPU rows per token - the
  one quantity the capture does not give), plus the monitor's per-card busy/idle trace over a window. If they ever
  show a split stage waiting on its CPU row tier while a neighbour idles mid-window, reprice with
  `steal_gain_pct` / `break_even_link_gibs` before building anything.
- P40: nothing to test this round (no path to run); any future reopen test includes the P40 per the plan's
  first-class rule only if its link terms change (they cannot - Gen3) - so realistically on the Gen5 rigs.

## Open questions

1. The plan's three source docs (the 2026-11-09 survey, `docs/PERF-LEDGER.md`, the existing FUTURE-IMPROVEMENTS)
   are not in this worktree's tree or history - if they live outside git (e.g. the manager's notes), their numbers
   could still move the estimate; the estimator takes them as arguments and the test pins only the arithmetic.
2. The capture gives 18.98 streamed blobs/token but not the CPU-row count per token (`cpu_row_share`); the 0 %
   verdict does not depend on it (keep < steal kills both cases), but a future repricing on a Gen5 rig needs it -
   `SAGUARO_DECODE_TIMING=1` reports it.
3. Whether a shadow tier (an idle stage card pre-warming hot neighbours' experts from RAM during its waits) ever
   pays is left unmodelled beyond `warm_rows_within` - its bytes are the same cold copies moved off the critical
   path, and it spends VRAM each stage's own tier wants; recorded in the FUTURE-IMPROVEMENTS terms instead.
4. X4's `prefill_help.hpp` is not merged into this branch yet; `expert_steals` deliberately does not import it
   (different salt, same rule shape) so the two land independently of merge order.
