# REPORT-glm-mortar-slowload: GLM Maya-L on mortar never came ready in 20 min - the read, the fix, the checks

Task: PLAN-glm-mortar-slowload.md - the rc card driver's 12-09 01:39-01:59 PST start of
`/opt/llm/saguaro/build-hip/saguaro-glm` (a scratch copy of `/opt/llm/saguaro/saguaro-l-hip.json`, port 8091) on
mortar (RX 9070 XT 16 GB, 96 GB RAM, ~140 GB model, root disk 98% full) left its log
(`~/scratch/rc135h-out/glm_mortar-ab-2/dev/engine.log`) stopped after
`glm fast: the expert profile ... ranks 13248 (layer, expert) pairs`, and the server printed only
`[saguaro] still starting (... s) - please wait ...` (serve/server.py:1650's narrate_start heartbeat, reading the
engine's log) for 1200 s. src/glm is identical in v1.3.4 and the 1.3.5 rc; the plan asked for the read first
(what runs after that line on the HIP path, what can take >20 min or block on a 96 GB box, whether it logs
progress), then a fix (progress lines every ~20 s; the cause fixed if it is a plan error - e.g. pinning more than
AMD's host limit), for 1.3.6. No servers were started on mortar; no GPU of any kind was run here.

## The read (what runs after the profile line, and where a start goes silent)

The profile line is `src/core/glm_fast_path.cu:1918`, inside `Glm5Model::fast_setup` (:1164) - one function that
runs to the engine's port. After it, on mortar's shape (one HIP part, elastic state on), in order:

1. **The slot split** (:1925-2018) - pure CPU arithmetic over the profile's 13248 pairs; instant.
2. **Backing the expert pool** (:2039-2096) - the first quiet stretch, and where mortar's log ends. Two shapes,
   both silent on success:
   - the **elastic pool** (:2045-2053 -> `Glm5Model::el_pool_alloc`, src/core/glm_multi.cu:450):
     `SAGUARO_GLM_ELASTIC` is on by default since 1.2.5 (glm_model.cu:3912 `glm_env_default_on`; the HIP build
     defines `SAGUARO_GLM_HIP_VMM` where the ROCm's `hipMemCreate`/`hipMemMap` probe passes, CMakeLists.txt:874-906),
     so `el_` is non-empty and the whole pool's VA is reserved and backed **granule by granule** - one
     `hipMemCreate` + `hipMemMap` + `hipMemSetAccess` + `hipMemset` per granule (2 MB or more; glm_multi.cu's
     `vmm_back`), the first layer's grant re-covering the whole backed prefix each granule (an O(G^2) walk over
     layer 0's granules). For a pool of several GB that is thousands of driver round trips, and the only prints in
     the stretch are the failure's ("could not back the expert pool", "grow refused", "the expert pool is fixed").
   - the plain shape: `cudaMalloc(&one, main_bytes)` (:2056), its split fallback (:2062-2087) and the xpool's
     `cudaMalloc` (:2090) - likewise no print.
3. **The pool line** (:2134, `expert pool %.2f GB, %d-%d slots/layer ...`) - the first line that should have
    followed the profile's. It is not in mortar's log, so the 12-09 run was inside (2) when the log stopped: the
    elastic pool's granule loop or the `cudaMalloc` - the driver-side backing of the pool, which on a slow
    RDNA4/ROCm path can run for a very long time with nothing to show for it.
4. `posix_fadvise(POSIX_FADV_DONTNEED)` over the shards (:2156-2165) - only with 2+ NUMA nodes; mortar (one
    node) skips it.
5. **The RAM tier's plan** (:2166-2340): the budget is `MemAvailable` less the headroom (6 GB on a discrete card,
    :2231) - ~84 GB on mortar's 96 - sized per class against the experts the VRAM pool does not hold (:2296-2307).
    No print on the common path.
6. The small pinned buffers (:2372-2386): the update tables and one staging buffer per routed expert,
    `cudaHostAlloc` - under HIP `hipHostMalloc` (include/maya/hip_compat/cuda_runtime.h:80). Silent, but small
    and fast.
7. **Pinning the RAM tier** (:2455-2575): per class, `numa_pinned` (:2497 - mmap, fault-in, `cudaHostRegister`)
    or `pin_tier` (:2503 -> `pin_alloc` -> `cudaHostAlloc` -> **`hipHostMalloc`** under HIP). The first print
    after the whole stretch is :2596 (`RAM tier %.2f GB pinned`). **This is the plan's AMD-host-limit error, and
    it is real:** on AMD the allocator's pages count against TTM's page limit (half the RAM by default), past
    which the kernel swaps them out - measured on mortar's own box: a 69 GB pool on 91 GB of RAM swapping in and
    out at 100-400 MB/s (src/mm3/mm3_model.cu:442-448; docs/SETTINGS.md:2142 for `SAGUARO_MM3_POOL_REGISTER`,
    which is why mm3 defaults to the registered path on AMD Linux - "registered memory stays out of that
    accounting"). GLM has the same registered path (`numa_pinned`), but it was gated to hosts of **two or more**
    NUMA nodes (the old gate: `nodes.size() < 2 -> nullptr`, for the placement that is its point) - so a
    single-node AMD machine like mortar pinned its whole ~84 GB tier through `hipHostMalloc`: past half the RAM
    (48 GB), on a disk 98% full with no swap room. Even a start that survives (2) meets this next, silently.
8. The CPU lane's setup and timing (`fast_setup_finish` -> `fast_cpu_lane_setup`) - prints of its own
    (:4009, :4572 and friends).
9. `fast_warm` (:2673 -> :5089+): streams the experts from the NVMe into the pool and the tier, sorted by
    physical offset - and it **does** log progress, every 10% (:5298) and at the end (:5309).

So the plan's three questions answer: after the profile line runs the slot split, the pool's backing, the tier's
plan and pin, the CPU lane and the warm-up; the >20-min-or-blocking candidates on a 96 GB box are the pool's
backing (thousands of `hipMemCreate`/`hipMemMap` round trips - where this log stopped) and the tier's pin (one
`hipHostMalloc` of tens of GB, then TTM swapping past half the RAM with nowhere to swap); and the two stretches
printed nothing - the warm-up's every-10% lines were never reached.

## What changed (three named-path commits)

**c11adb414 - the progress lines (the plan's first fix).** `StartHeartbeat`
(src/core/glm_fast_path.cu:606-646, anonymous namespace): while the stretch it guards runs, one line every
`SAGUARO_GLM_START_HEARTBEAT_S` seconds (default 20, 0 = off, clamped to a day) -
`glm fast: CUDA<n> <what> - still running (<s> s)`; silent when the stretch finishes first, so a normal start's
log is unchanged. It guards the three quiet stretches: the pool's backing block (the elastic pool / the
cudaMalloc fallback / the xpool, :2039-2096 - "backing the expert pool (X GB)"), the `pin_tier` lambda (:2423-2427
- "pinning the RAM tier (X GB)") and `numa_pinned`'s fault-in + registration (:673-676, same wording). The pool
block's new scope wraps the same statements re-indented; nothing else moved. The warm-up keeps its every-10%
lines.

**eec44daf5 - the cause, where there is one (the plan's second fix).** The RAM tier on a **single-node AMD Linux**
host now pins through the registered path:
- `glmfast::tier_registers(hip, nodes, numa_off)` (src/core/glm_memory.hpp:288-301, the house's pure-policy
  header, with the reason in its comment): 2+ nodes register as always; one node registers on AMD's Linux and
  stays on the allocator on NVIDIA (its builds byte-identical); `SAGUARO_GLM_NUMA=0` still refuses everywhere;
  an unreadable node count (0) stays on the allocator as before.
- `numa_pinned`'s gate uses it (glm_fast_path.cu:648-660), and its
  `CanUseHostPointerForRegisteredMem` check is skipped in HIP builds (:662-672): ROCm answers the attribute
  unsupported while its flat VA keeps a registered page's device address its host address anyway - P125w's probe
  and QFN's proof on this very card's box (glm_model.cu:916-946, engines/qfn/src/core/layer.cpp:695-712) - so the
  registration itself is the test: refused, `numa_pinned` returns nullptr and the tier pins through the allocator
  exactly as before (the caller's existing fallback).
- `SAGUARO_GLM_ROW_HALVES` on one node says so and interleaves (it reads `nodes[1]`; :681-686).
- The nullptr-conditions comment above `RowLayout` is updated (:511-512).

**89efb0a05 - the CHANGELOG**, two lines under this tree's unreleased section. The plan says 1.3.6: this tree's
unreleased section is "### Saguaro 1.3.5 (unreleased)" and the int-136 convention (b35e87eca on
saguaro/q1-int-136) moves a branch's lines into the 1.3.6 section as the merges land - so the lines sit there and
move with the merge. VERSION is untouched (the manager bumps it at the release).

## Files

- src/core/glm_fast_path.cu (both commits: the heartbeat + its three guards; the gate, the attribute skip, the
  halves note, the comment)
- src/core/glm_memory.hpp (`tier_registers`)
- tests/glm_memory_test.cpp (`check_tier_registers`, called from main)
- CHANGELOG.md (the two lines)
- REPORT-glm-mortar-slowload.md (this file; force-added past the shared info/exclude that names REPORT-*.md -
  queried through `git check-ignore`, never read directly - the house way; the PLAN stays uncommitted)

serve/ and engines/qfn/ are untouched (the serve/qfn_engine.py generator rule is moot: nothing there changed).

## Tests run (CPU-only, one at a time; the plan names no test module)

The plan names no test module, so none beyond the one this task extends was run; the modules covering the touched
ground that were NOT run are listed for the manager below.

- **glm_memory_test** (the module extended here): built from the committed tree with
  `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp` - zero warnings - and run:
  `GLM memory policy checks passed (CPU only)`, exit 0. The new `check_tier_registers` (tests/glm_memory_test.cpp:259-275)
  pins the predicate's shapes: 2/4 nodes register on both vendors; one node registers on AMD's Linux and not on
  NVIDIA's; an unknown node count stays on the allocator; `SAGUARO_GLM_NUMA=0` refuses everywhere. Liveness
  check: a scratch copy with the AMD-one-node assert flipped fails (`Assertion ... failed`, exit 134) - the
  checks are live, not dead code.
- **StartHeartbeat harness** (scratch/hb_harness.cpp, scratch/ only): the class extracted verbatim from the .cu
  into a g++ harness (`-std=c++20 -O2 -Wall -Wextra -pthread`, zero warnings): with a 1 s interval it printed
  `glm fast: CUDA0 test stretch - still running (1 s)` and `(2 s)` while guarded and was silent with the switch
  at 0 - the thread, the pacing and the off switch behave.
- **The .cu files themselves**: this tree has no nvcc/hipcc, so glm_fast_path.cu is verified by review plus what
  can be checked without a GPU toolkit: the file's brace-depth profile matches HEAD's around every edit and ends
  at 0 (scratch check), and the only new syntax (the class) compiles and behaves in the harness above. The real
  HIP/CUDA compile is the manager's, first on the list below.

No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi/rocm-smi; nothing outside the worktree
read, listed or written; scratch/ (gitignored) keeps the harness and the flipped-check evidence.

## GPU tests left to the manager (the plan: a card run on mortar only by the manager)

1. **The HIP build** of saguaro-glm (build-hip, as the 12-09 run) - the .cu changes are compile-unverified here;
   expect a clean compile (the new code is one class, one predicate and guards).
2. **mortar: re-run the 12-09 A/B** (the scratch copy of saguaro-l-hip.json, port 8091). Expected:
   - the log no longer goes silent: if the pool's backing or the tier's pin runs past 20 s, a
     `glm fast: CUDA0 backing the expert pool (X GB) - still running (Ns)` /
     `glm fast: CUDA0 pinning the RAM tier (X GB) - still running (Ns)` line every 20 s says which stretch and
     for how long;
   - the tier pins through the registered path: the `glm fast: CUDA0 arena pin X GB (interleaved): fault-in ...
     cudaHostRegister ...` line (glm_fast_path.cu:809-812) instead of a silent `hipHostMalloc` of tens of GB;
   - the start reaches ready.
3. **If it still does not come ready**: the heartbeat lines now localise the stretch (pool backing vs tier pin vs
   the warm-up's 10% lines) - attach the log; the warm-up already narrates every 10%.
4. **Regression hosts**: a 2+ NUMA node AMD Linux box (the registered path is unchanged there); a single-node
   NVIDIA box (byte-identical: the allocator path, the attribute check still gates it); Windows boxes (the
   Windows paths are untouched - the change is inside `#ifdef __linux__` and the HIP define).
5. **A/B of the new switch** (optional): `SAGUARO_GLM_START_HEARTBEAT_S=0` - the log is exactly as before.
6. The CPU modules covering the touched ground that were not run here (the plan names none): the tests-on tree's
   `ctest` run, `glm_pack_test` / `glm_model_test` (they drive the fast path; need a card), and the serve suite's
   load-progress modules (serve/test_load_progress.py, test_starting.py - they pin the narrate_start lines the
   heartbeats feed into; unaffected by design, but they read engine logs).

## Open questions

1. **The exact stall point of the 12-09 run.** The log ends at the profile line, so the run was in the pool's
   backing (item 2 above) - the elastic pool's granule loop or the `cudaMalloc`. Whether the elastic loop's
   thousands of `hipMemCreate`/`hipMemMap` round trips are slow on this RDNA4/ROCm stack, or something else
   blocked there, the next run's heartbeat lines will say (they localise the stretch and its duration). The tier
   pin fix (item 7) removes the second 20-min-class hazard that start meets right after; it is not proven to be
   what stopped 12-09, and the report does not claim it is.
2. **mortar's config.** saguaro-l-hip.json is not in the worktree; the analysis assumes the defaults (elastic on,
   headroom 6 GB, NUMA auto, no SAGUARO_GLM_RAM_GB). If the config names any of them, the figures above move with
   it - the mechanism does not.
3. **The headroom on AMD.** GLM keeps 6 GB of headroom on a discrete card (:2231) while mm3 keeps 16 GB on HIP
   (mm3_model.cu's `ram_headroom`). With the registered path the tier is no longer TTM-swapped, but an ~84 GB
   tier on a 96 GB box still leaves the OS, the server and the page cache little; the existing WARNING
   (:2589-2594, "RAM free after its RAM tier ...") is the backstop. Whether AMD's headroom should rise to mm3's
   is a decision for a future task - the plan did not ask for it.
4. **The elastic pool's first-layer grant walk** (glm_multi.cu's `vmm_back` from_base: the grant re-covers the
   backed prefix per granule, O(G^2) over layer 0's granules) is bounded and was left alone; if the heartbeat
   lines show the pool's backing is the slow stretch on mortar, that walk and the granule size are the next
   candidates.
5. **The CHANGELOG's section** - the lines sit under this tree's "1.3.5 (unreleased)" and move into the 1.3.6
   section at the int-136 merge (b35e87eca's stated convention); if this branch instead merges somewhere without
   a 1.3.6 section, the lines stay under 1.3.5's until a release names them.

## House state

Three named-path commits (c11adb414, eec44daf5, 89efb0a05), each only the paths above; this report force-added
past the shared info/exclude that names REPORT-*.md (the house way, `git check-ignore` queried through git, the
file never read directly); PLAN-glm-mortar-slowload.md left uncommitted; scratch/ gitignored and holding only the
harness, its binary and the flipped-check evidence; no attribution lines anywhere; no paths outside the worktree
read, listed or written; no GPU, no engine, no nvidia-smi/rocm-smi; no sub-agents; relative paths only.