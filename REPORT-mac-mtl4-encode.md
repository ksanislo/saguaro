# REPORT-mac-mtl4-encode — the Metal 4 command-encoding task

Task: `PLAN-mac-mtl4-encode.md` — profile first (the host-encode share of a decode step on the M2 Max; skip with a
REPORT under ~3%), then Metal 4 command encoding with baked argument tables (DankAttn survey item 5, their
`engine/core/mtl4.h`), EXACT only (greedy tokens identical on/off), behind a switch default OFF until the Mac's own
on/off check, macOS/SDK version gates stated; commit this report.

## What changed

- **`docs/design/mac-mtl4-encode.md`** (new, committed `09553a6b2`): the per-step host-encode census with file:line
  citations read in this tree, the MTL4 API surface (from the metal-cpp vendored in this repo's history, with the
  provenance caveat), the `SAGUARO_METAL_MTL4` (default OFF) design with its EXACT argument and the
  `kv_resize` invalidation trap, the macOS/SDK gates, the profile-gate recipe on the existing
  `SAGUARO_METAL_PROFILE` hook, and the Mac verification plan.
- **No engine code changed.** No test modules were run — the plan names none, and nothing in the Metal tree builds
  or runs on this Linux host (below).

## Why no code this run

The plan's own gate and verification loop cannot run here, and the run brief forbids GPU work on this host:

- The host is Linux; `engines/qfn/metal` refuses to configure off macOS (`engines/qfn/metal/CMakeLists.txt:18-20`),
  `mtl_rt.mm` is Objective-C++ (`#import <Metal/Metal.h>`, `:4`) and `runtime.cpp` needs metal-cpp + the ObjC
  runtime (`:13-17`) — none of it compiles here, and not even `-fsyntax-only` reaches `window.cpp`/`mtl_rt.mm` (the
  standing note from the MP rounds: `85d991c14` checked the **shared** sources via `generate.cpp -fsyntax-only`
  through `include/metal_compat` with `-DSAGUARO_GPU_METAL=1`, and `window.cpp` was "NOT compiled here … every line
  of this diff"). No code changed this run, so nothing needed building.
- The plan profiles on an M2 Max and verifies with a Mac build + greedy on/off token identity + tok/s A/B; none of
  that is possible here. The plan says "the Metal build + an on/off run on the Mac are fine (it is the Mac's own
  GPU); the manager does no Mac runs" — this run's brief takes precedence (no GPU on this host; GPU tests go to the
  manager), so the Mac runs are listed below for whoever holds an M2 Max.
- The MTL4 wait/timing mechanism is unresolved (the MTL4 headers expose no `GPUStartTime`/`GPUEndTime` — verified;
  design §2/§3): shipping an encode path whose completion semantics are guessed would violate the plan's EXACT-only
  rule.
- The plan's profile-first rule is the deciding one: the gate is unresolvable on this host, and the census's
  extrapolation (≈ 2.5-4%, §1 of the design) **straddles** the ~3% stop threshold — the plan expects 0-5% — so the
  measurement decides, and it can only be made on the Mac. The sibling task under the same constraints
  (mac-spec-syncs → `docs/design/mac-spec-fuse.md`, `8e01b8f06`) delivered census + design + recipe from this
  situation; its review (`0111ae9a9`) endorsed it as matching the plan's profile-first gate.

## What the census found (the substance the plan asked for)

- A T=1 decode step re-encodes **≈ 950-1000 dispatches** on the host (structural count: 30 GDN layers × 23 + 10 QSA
  layers × 26-28 + PLE 8 + head 6; NL = 40, `compiled_geo.hpp:25`/`:55`), through `mtl_rt.mm`'s encode loop —
  **7-22 Metal calls a dispatch** (`setComputePipelineState` + one `setBuffer`/`setBytes` per argument + dispatch,
  `mtl_rt.mm:284-305`; `gemv` 5 args, `gdn_step` 12, `qsa_prep` 20). The dispatch **lists** are already cached per
  window shape (`wcache_`, `window.cpp:389-395`, key `:1411-1412`; a hit patches only the QSA inline args + one grid,
  `:1417-1441`) — the per-step host cost is the call re-encode itself. The draft chain adds a second buffer per
  speculative round (`window.cpp:2616`).
- Cost anchor, the tree's own: ~0.17 µs a dispatch on an M5 Max (`runtime.cpp:11-12`, 3 calls a dispatch) → scaled
  by call count ≈ 0.4-0.6 µs → ≈ 0.4-0.6 ms a window, against the M2 Max's ≈ 16-18 ms a token
  (`docs/METAL.md:70-73`, `docs/SPEEDS.md:14`) → **≈ 2.5-4%**, straddling the plan's ~3% gate. Precedents:
  `1f4b6b361` (+1% for one buffer removed), `026d7cd4a` (+6-8% for the draft chain fused, incl. per-step host work),
  `e03c0fa43` (GPU work dwarfs the overhead).
- **The gate is a no-code measurement**: `SAGUARO_METAL_PROFILE=1` prints per window class
  `run_graph R (GPU G, so encode/submit/wait E)` + commit/draft lines (`window.cpp:1670-1685`);
  `SAGUARO_METAL_TRACE=1` adds per-window wall vs GPU + the dispatch count (`:1713-1715`);
  `SAGUARO_METAL_KPROF=T` attributes the GPU side per kernel class (`:1665-1667`); serve path
  `SAGUARO_DECODE_TIMING=1` (`generate.cpp:24780`). Flag correction (the sibling review's N2, verified here): the
  engine binary errors on unknown flags (`generate.cpp:3562-3568`) — `--bench` is `saguaro.py`'s (`saguaro.py:109`);
  use the engine's `--tokens-file` (`generate.cpp:1043`, `:3182`) or `./saguaro.sh --bench`.
- **Feasibility gate (the plan's "macOS/SDK version gates stated", design §4)**: MTL4 encoding compiles against the
  pinned metal-cpp_26 headers (self-contained, run-time class resolution — any CI SDK) but **runs only on macOS ≥ 26
  with `MTLGPUFamilyMetal4`** (`mtl_rt.mm:69-72`). Whether the M2 Max (Apple9) reports that family is not knowable
  from this tree — the probe prints it (`probe/mtl_probe.cpp:65-68`). **If metal4=0 on the M2 Max, the item is moot
  on the plan's profile machine** — the first Mac check decides.
- The design's one correctness trap: a baked `MTL4::ArgumentTable` freezes `gpuAddress`, while the classic path
  re-resolves the handle per encode — so `kv_resize` (`window.cpp:3226-3252`, which re-creates the K/V buffers
  mid-conversation) must invalidate/rebake the tables (design §3).
- **The plan's reference report is unreachable**: `REPORT-dankattn-metal.md` lives outside this worktree
  (`/data/llm/logs/opencode-dev/plans/later/burst-edit/`; the run brief forbids reading outside it) and is absent
  from this repo's history (verified: `git log --all --diff-filter=A -- '*REPORT-dankattn*' '*dankattn*'` is empty;
  `-S dankattn` matches only the burst-replay/burst-a commits documenting the absence; no DankAttn in the tree or in
  `ref/`). The design is reconstructed from the plan's one-line description plus the metal-cpp API surface read from
  the metal-cpp vendored in this repo's history (`src/qwen-metal/metal-cpp` at `ff0b407f9` — a **partial** copy:
  `MTL4CommitFeedback.hpp` is included but absent, no `MTLFence.hpp` either). No DankAttn code is ported, so
  NOTICE.md carries no credit (the plan: "credit in NOTICE if code is ported").

## Files

- `docs/design/mac-mtl4-encode.md` — committed (`09553a6b2`), named path, nothing else staged.
- `REPORT-mac-mtl4-encode.md` — this file. The plan says "never commit REPORT/PLAN files"; the run brief says commit
  the REPORT. Followed the brief, force-added past the shared `info/exclude` (which names both this report and the
  plan, `:732-733`), the house pattern for task reports. `PLAN-mac-mtl4-encode.md` itself stays uncommitted.
- `scratch/mac-spec-fuse-ref.md`, `scratch/mac-spec-syncs-report-ref.md` — reference copies of the sibling task's
  design + report (read from this repo's git history), gitignored (`.gitignore:22`), not committed.

## Tests run and results

None. The plan names no test modules, and no Metal target builds on this host. What was verified instead:

- Every file:line citation in the design doc was read and re-checked in this tree (branch
  `saguaro/q1-mac-mtl4-encode`, base `ec20e9978`) — including the encode loop (`mtl_rt.mm:284-305`),
  `run_graph` = commit + wait (`:328-345`, `:337-338`), `supports_metal4` (`:69-72`), `run_graph_seg` (`:347-386`),
  `run_icb` (`:411-460`), `rewrap` (`:277-282`), chunked wrap (`:218-248`), `wcache_` + patch + `run_ds`
  (`window.cpp:1411-1462`), the layer/MoE/PLE/head dispatch counts (`:895-1372`), `mtp_encode` (`:2331`) and the
  chain (`:2606-2625`, `run_graph` `:2616`), `kv_resize` (`:3226-3252`), `kv_fit` (`:3268`), the profile hooks
  (`:1665-1685`, `:1691-1697`, `:1713-1715`), the flags (`generate.cpp:1043`, `:3182`, `:3562-3568`, `:24780`,
  `:8692`), the pins (`saguaro.py:3507-3508`, `:3511-3522`; `macos.yml:127-180`, `:141-158`), the baselines
  (`docs/METAL.md:70-73`, `docs/SPEEDS.md:14`), the geometry (`compiled_geo.hpp:25`, `:55`).
- The MTL4 declarations were read from the metal-cpp vendored in this repo's history (`ff0b407f9`:
  `MTL4ArgumentTable.hpp`, `MTL4ComputeCommandEncoder.hpp`, `MTL4CommandEncoder.hpp`, `MTL4CommandBuffer.hpp`,
  `MTL4CommandQueue.hpp`, `MTL4CommandAllocator.hpp`, `MTLDevice.hpp:471-472`, `MTLBuffer.hpp:48`); the
  partial-copy caveat and the re-check-against-the-pin requirement are stated in the design (§2, §7.5).
- The precedent numbers are from this repo's own commit messages (`1f4b6b361`, `026d7cd4a`, `e03c0fa43`,
  `85d991c14`, `994ccdf45`, `39acb889c`).
- The ≈ 950-1000-dispatch count is **structural** (flagged as such in the design); the Mac's hooks print the exact
  one per window.
- No GPU anything: no CUDA/HIP test binary, no engine, no nvidia-smi. No path outside the worktree was read,
  listed or written — the plan's reference report was left unread under the brief, and the shared exclude file's
  line numbers came from `git check-ignore`'s own output.

## GPU/Mac tests left to the manager (in order)

1. **Feasibility**: the family probe on the M2 Max (`probe/mtl_probe.cpp`, or any `supports_metal4` printer) — if
   metal4=0, stop: the item cannot run on the profile machine.
2. **Profile gate** (no code needed): `SAGUARO_METAL_PROFILE=1` greedy run on the `docs/METAL.md:70-73` config
   (Qwen4-35B-A3B UD-IQ3_XXS, experts resident, `--mtp`), engine `--tokens-file` or `./saguaro.sh --bench` (not
   `--bench` on the engine binary); read (E_window + E_draft + E_commit) / round wall per class from
   `window.cpp:1670-1685`'s lines. **Under ~3% → stop** (the plan's rule); at/over → continue.
3. **If the gate passes**: the Mac build (the `CMakeLists.txt:11` recipe; CI mirrors it, `macos.yml:127-180`);
   implement the design behind `SAGUARO_METAL_MTL4` (default OFF), re-checking every MTL4 call against the pinned
   metal-cpp_26 headers, and settling the wait/timing mechanism, the barrier mapping and the allocator lifecycle on
   the Mac (design §7.2-§7.5).
4. **EXACT**: greedy on/off token identity over the same corpus (`SAGUARO_METAL_MTL4` off vs on — the house A/B).
5. **Payoff**: the tok/s A/B on the M2 Max, off vs on; compare against the gate's share.
6. **Fallback**: on a non-Metal4 Mac, or with the switch off, the path is byte-identical to today's.

No CUDA/HIP tests are affected — no code changed, so no Linux-GPU regression is possible.

## Open questions

1. **The M2 Max's `MTLGPUFamilyMetal4` support** (the probe) — whether the item can run on the profile machine at
   all; if not, the design stands only for Metal4-family Macs and the plan's gate question changes shape.
2. **The measured encode/submit/wait share on the M2 Max** — the design's ≈ 2.5-4% is extrapolated (an M5 Max
   anchor, a structural dispatch count, and a slower M2 Max CPU on top); the gate decides. If commit+wait (not
   encode) dominates the column, the tables buy less — the sibling's fuse-round design (one buffer per round) is
   the complementary lever, and the two are independent.
3. **The MTL4 completion + timing mechanism** — no `GPUStartTime`/`GPUEndTime` in the MTL4 headers (verified):
   `writeTimestampIntoHeap` (counter heap) vs `CommitOptions` feedback vs fence vs the queue's event wait; the
   profile hook's GPU column depends on it. `MTL4CommitFeedback.hpp` is absent from the vendored copy, so its shape
   is unknown here.
4. **The barrier mapping** (`memoryBarrierWithScope:MTLBarrierScopeBuffers` ↔ stage barriers +
   `VisibilityOptions`) — verify on the Mac; a wrong choice is a correctness bug, not just speed.
5. **The allocator/buffer lifecycle** — `reset()` while a committed buffer may be in flight; the engine's
   wait-immediately pattern should make it safe; confirm.
6. **The API surface was read from the partial vendored copy in history** — re-verify every call against the pinned
   metal-cpp_26 headers on the Mac before implementing.
7. **`REPORT-dankattn-metal.md` and DankAttn's `engine/core/mtl4.h` are unreachable** (outside the worktree — the
   brief forbids it; absent from this repo's history — verified empty). If the report becomes reachable somewhere
   allowed, its numbers and its `mtl4.h`'s shape may replace the design's §1 extrapolation and §3 mapping.
8. **The `kv_resize` invalidation must land before any on-run** — the design's one correctness trap (a stale baked
   address would read the freed old K/V buffer).
9. **The plan's "the manager does no Mac runs" vs this run's brief** (no GPU on this host; GPU tests to the
   manager) — the Mac runs above are handed to whoever holds an M2 Max; the contradiction is recorded here so the
   hand-off is deliberate.