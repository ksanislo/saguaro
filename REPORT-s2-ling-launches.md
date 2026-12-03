# S2 (ling): cut the decode launch/host gaps — report

Branch `saguaro/q1-s2-ling-launches`, on top of the 1.2.9/1.2.10 dev line. Six steps, six commits, per the plan.
No GPU code was run here (house rule): every check below is a compile, a host-only test, or a paper profile. The
card tests are listed at the end for the P40 box.

## The paper profile (why the graphs, and where)

`ref/SURVEY-single-card-20261203.md` measured Ling-3.2-air solo on the P40 at 51% card busy (27.3 tok/s), and
+24% when a second chat filled the gaps. The engine's own shapes say where the gaps are:

- The 36.9 GB IQ2_XXS file on a 24 GB card means the experts split between the card and RAM — the **CPU lane**
  (`active_offload_` kCpu/kMix). The existing whole-step CUDA graph only runs when every expert sits on the card
  (`graph_ok` requires `active_offload_ == kGpu && !any_host_unpinned_`), so on the P40 class no graph ever runs.
- A lane token is ~42 layers × ~17 device ops ≈ **~700 driver calls**, and each MoE layer ends with a host
  `cudaEventSynchronize(ev_d2h)` (reading the route on the host *is* the lane) — **40 host waits a token**.
- `check_route_and_fault` drained the whole stream **once a token** (`cudaStreamSynchronize`) to read a single
  fault int.
- The route pack was its own launch (`pack_route_cpu_kernel`) after the resolver.

## What changed

1. **`d769f246a` — pack fused into the resolver launch.** `fetch_resolve_fast` takes optional `w_in`/`pack_out`
   and writes the RoutePack (ids/w/who) in its own launch, exactly as `pack_route_cpu_kernel` did. Null params
   (the off path) keep the old call byte-identical.
2. **`fe32189db` — the container.** `src/ling/ling_lane_graphs.hpp`: `ling::fast::LaneKey` {layer, this-layer GPU
   misses `k_gpu`, lane branch, who carries the norm} + `LaneGraphs` (replay-by-key / capture-once / zero-node
   refusal / a failed capture leaves nothing enqueued and sets `capture_failed`). One set per conversation,
   inside `Gpu::GraphSet.lane` — the graphs bake the bound conversation's repointed state pointers and die with
   `graphs_off` / `~Model`. `Gpu.ev_ljoin`, `Gpu.route_err_pending`, TierStats `lane_graph_captures/replays`,
   and the STAT/bench lines print `lane_graphs=…`.
3. **`495d207c0` — the graphed lane decode.** `ffn_moe_decode` split into `ffn_moe_decode_dev` (the layer's
   device side; in graph mode the inline promo-completion moves out — a capture body holds no host branch — and
   the `s_d2h` fork rejoins through `ev_ljoin`, recorded after `run_shared` so the fetch/plan work still overlaps
   the D2H copies) + `ffn_moe_decode_tail` (the `ev_d2h` wait, the host's expert rows, lookahead, promo scoring,
   the residual add). The wrapper runs them back-to-back in today's exact order, so the off path is the same
   calls in the same sequence. `decode_segment_graphed`: the same layer sequence, each layer's device side one
   graph replay from the bound conversation's set; dense and full-resident layers capture whole too; finished
   promotions are completed once at the top (host code, outside every body). A failed capture prints one line and
   the engine decodes direct for its life (GLM's `SAGUARO_GLM_KDA_GRAPH` rule). `step()` takes the path for
   kCpu/kMix (or a kGpu with unpinned layers), never `--tp` / `--repeatable` / seam dumps.
4. **`f86b05e49` — the fault check stops draining the stream.** Under the switch, decode stage, not `--tp`: the
   fault word's D2H is enqueued and left in flight; the next call reads it one step late (the sampler's
   argmax/logits copy, or `transfer_x` on a layer split, drains s in between). A router NaN takes the engine down
   the same way, one token later. Prefill and the window path keep the immediate check.
5. **`97205d3a2` — `tests/ling_lane_graph_test.cpp`** (host only, registered in CMake next to `ling_yarn_test`).
6. **`fa30ecdeb` — docs**: `SAGUARO_LING_DECODE_GRAPH` row in SETTINGS.md, the Decoding-with-graphs bullet in
   LING.md §4, the 1.2.9 changelog entry.

Switch: `SAGUARO_LING_DECODE_GRAPH`, read per call like the GLM graph switch, **default off** — per the plan it
flips on for an arch only once the card test names it (the default in code stays off; flip it in the config or
setup once P40 passes).

## What is *not* claimed

- The lane's `ev_d2h` host wait per MoE layer stays — reading the route on the host is what the CPU lane is.
  What falls out is the ~14 other driver calls a layer around it, plus the per-token stream drain and the pack
  kernel. Expected shape: launch cost per token ~700 → ~460; the queue ahead of the card stays deeper across
  each layer's host wait.
- The drafting **window** path (`step_window`) was left alone — its immediate fault check and its own host waits
  are untouched; graphing it is a separate decision (open question below).

## Checks run (no GPU)

- `nvcc 13.1 -arch=sm_75 -c`: `ling_model.cu`, `ling_kernels.cu`, `ling_main.cu` — all clean (CUDA 13 has no
  sm_61 pass; the P40 build is CUDA 12.x. The graph APIs are sm_61/CUDA-10-era — nothing to guard).
- `tools/check_hip_compat.py` — PASS ("every CUDA name… has a mapping"; the lane-graph header is CUDA-only like
  the existing GraphSet, the HIP engine's graphs path is separate and untouched).
- `tools/check_pre75.py` — PASS (no ungated sm_70+ intrinsics).
- `scratch/s2/ling_lane_graph_test` — OK: LaneKey strict-weak ordering + == consistency over the 81-key product,
  map dedup exact, the 42-layer lane step names 42 shapes, the second step adds none, the no-fusion
  (--repeatable/--lane_parity) variant likewise, a layer's k_gpu change names a different key.

## Card tests for the manager (P40, CUDA 12.x build, `SAGUARO_LING_DECODE_GRAPH=1`)

1. **Parity**: greedy (temp 0) long prompt, switch off vs on — token streams must match byte for byte (drafting
   off, then drafting on: the window path is untouched, so both should match anyway).
2. **Tokens/s**: solo decode ≥ 40 tokens, off vs on; the bench's close line prints `lane_graphs=captures+replays`
   — replays should be ≈ n_layers × tokens after the first token (captures ≈ 42 per conversation).
3. **`--parallel 4`**: conversations rotate — each conversation's graph set must hold its own state (answers
   unchanged when the bound conversation switches mid-stream).
4. **Pool give-way**: grow a long context (`--ctx` with elastic KV on) until the expert pool gives way — expect
   lane_graph_captures to climb again afterwards (graphs destroyed and re-captured), answers unchanged.
5. **Calibration/lane variance**: after `--calibrate`, layers whose `k_gpu` changes between runs re-capture (new
   key), no stale replays — answers identical to the pre-calibration calibration at the same calibration.
6. **Fault path**: a poisoned activation is impractical; instead confirm the deferred check still fires by
   temporarily forcing `*gp.d_route_err` (a one-line test hook or cudaMemset) — the ERR should surface exactly
   one token later than today and the engine stays up.
7. **STAT**: `lane_graphs=` line present and counting; `launches_per_tok` shows ~420 (n_layers×10) on the graphed
   lane.
8. **Duo**: Ling + the 9070 XT chat (the survey's +24% case) — the graphs should shrink, not grow, the gap.
9. **Restore points** across a conversation switch with graphs on: deepest-prefix reuse answers unchanged.
10. **Failure fallback**: run with a CUDA 12.x build where capture is refused (e.g. a profiler attached) — one
    line "ling decode graphs: capture failed … direct launches", then answers as today.

## Open questions

- Graph the drafting window path too? It pays its own host waits per draft round; the accept/commit host logic
  splits it like the lane splits the step, so the same per-layer capture should apply — not done, to keep this
  step's blast radius at the solo path.
- Default on for kMix/kCpu archs generally, or P40-class (PCIe below some measured floor) only? The plan's
  "default on for arch after card test" suggests the manager names the list after test 2.
- The deferred fault check reads one step late only for the decode stage; whether `step_window` should defer too
  was left with the window-graph question.
