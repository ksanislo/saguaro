# U84c - Inkling 2 Mini: upstream v1.1.79..84's Inkling changes, reconciled with our Inkling elastic + pause work

Branch `saguaro/q1-u84c-ik2-upstream`. Base: the u84a-merge branch (upstream v1.1.84 merged, `src/ik2`, `tools/ik2`
and the Inkling setup/serve pieces kept at ours). Read `REPORT-u84a-merge.md` first: it lists every upstream Inkling
change set aside for this task. The audit with file:line evidence is `ref/REPORT-a1-engine-parity.md`.

This is a code + docs round. Nothing was run on a GPU and no server was started (the plan forbids it); the engine was
built for CUDA sm_75 and its host unit tests + `serve.test_server` were run. Four of the planned upstream items are
**deferred** with a full spec and a card/CI requirement - see "Deferred, and what a card test must check" - because
they are either GPU-only-verifiable (CUDA kernel paths we cannot execute here) or they edit the same `ExpertCache`
load / serve-loop the elastic give-way and the PAUSE wire rewrote, where "which experts stay resident against a growing
context" can only be settled on a card. That staging matches how the elastic chain itself was built here
(helper + test committed, engine wired and card-verified one step later) and how u84a deferred its entangled hunks.

## Step commits (`git log --first-parent`)

- `f02617f2d` step 1 - merge `saguaro/q1-g9-ik2-pause` (the elastic round-1 chain + the Inkling PAUSE wire).
- `4d7df0e22` step 2 - merge `saguaro/q1-p125u-ik2-elastic-3` (the elastic card-fix rounds 2/3/4).
- `1b905d9d6` step 3 - Inkling 2 "minimal" effort reaches its template as 0.1, not off (#1129).
- `bb53e2829` step 4 - `--parallel` no longer stops when the card has no room for one more CUDA graph (#1196).
- `89a069e93` step 5 - the whole-layer VRAM tier ordering helper + its host unit test (863e9b567, helper only).
- `146e0fac9` step 6 (the manager's merge card, `MERGE-RESULT.md`) - merge `saguaro/qfn-first` (today's dev, which now
  carries p125u + g9); its resolutions are in `FIX-REPORT.md`. Every `file:line` below is the post-merge HEAD.

## The two branch merges (steps 1 - 2)

The plan says to merge `saguaro/q1-p125u-ik2-elastic-3` (our elastic chain) and `saguaro/q1-g9-ik2-pause` if they are
not in base; neither was. They overlap: `g9-ik2-pause` already carries the elastic chain up to the P125u round-1
review commit `6c5f6e691` (plus its dev merge and the G9 PAUSE work), while `q1-p125u-ik2-elastic-3` carries the
later P125u **card-fix rounds 2/3/4** that g9 lacks (38 commits). So:

- **step 1 (g9 first):** g9's `ik2_main.cu` already reconciled dev's P125l stop-keep with its PAUSE keep into one
  mechanism, and g9 is closest to base (base has P125l too), so `ik2_main.cu`, `ik2_plan.hpp`, `ik2_vmm.hpp`,
  `tests/ik2_plan_test.cpp`, `CMakeLists.txt` and `tools/card_tests/ik2_kv_start.sh` auto-merged to the g9 (superset)
  side. `FIX-REPORT.md` / `REVIEW-RESULT.md` are add/add conflicts kept at the base (the reports document the u84a
  intake; g9's own reports ride its branch). `serve/test_priority.py` was the one **behavioural** conflict and was
  hand-merged to keep BOTH the base's G5 hy4-pause wire and g9's G9 ik2-pause wire (see below).
- **step 2 (elastic-3 second):** the base's `merge-base` with elastic-3 is now `6c5f6e691`, so the 38 round-2/3/4
  fix commits applied cleanly on top. `ik2_vmm.hpp` and `tests/ik2_plan_test.cpp` are now byte-identical to
  elastic-3: the ROCm whole-allocation offset-0 map pattern (`d443fd23f`), the CUDA `Range` keeping its unit line
  through commit/shrink (`b64c96b10`), `unit % gran` pinned by lcm (`b918f74b8`), and `kv_take`'s demotion/compaction
  moved onto a GPU `k::copy_span` kernel instead of a runtime copy over a VMM VA (`e9225cc7e`, kernel in
  `ik2_kernels.cu/.cuh`). `ik2_main.cu` auto-merged so the elastic give-way and the PAUSE wire coexist.

After the merges the Inkling serve loop says `READY <ctx> stop pause multi=<n>` (parallel) / `stop pause[ keepread]`
(solo) and takes `PAUSE`, `PAUSE keep`, `PAUSE <rid> [keep]`; the elastic global K/V commits chunks on demand and the
expert tier gives way (`kv_take`) past the start step.

### `serve/test_priority.py` hand-merge (step 1)

The base had G5 (Hy4 `stop pause keepread`, `can_pause` from the word). g9 added G9 (ik2 `stop pause`) but its parent
dev predated G5, so g9's file *reverted* hy4 to no-pause. The merged file keeps both: `test_priority.py` now pins
hy4's G5 assertions (`READY %lld stop pause keepread`, the `PAUSE` wire) **and** ik2's G9 READY lines
(`"READY %d stop pause multi=%d\n"`, `"READY %d stop pause%s\n"` - verified present at `src/ik2/ik2_main.cu:11141` and
`:11142`), and the new `test_the_pause_word_gives_the_cut_and_the_keep` (g9's driver test) is in.

## What came in

- **#1196 - `--parallel` near-full VRAM (step 4, `src/ik2/ik2_main.cu`)**: a CUDA graph's executable holds device
  memory while the K/V fills the card to a small reserve, so `--parallel` (one graph per set of running conversations)
  could fail the instantiate with out-of-memory and every request got a 503. A `graph_exec()` helper
  (`src/ik2/ik2_main.cu:3537`) instantiates a captured graph only while 256 MiB are free and its instantiate succeeds;
  on the memory refusal it drops the graph, sets `g_graph_full`, prints once (`saguaro-ik2:`) and the caller launches
  the same kernels one by one - the same answers. Applied to the `fast_token`, `fast_block` and `par_step` capture
  sites; the batch-member graph is left as upstream left it. *Card test:* a near-full card, `--parallel` with more
  conversation shapes than there is room for graphs: the `saguaro-ik2: no device memory left...` line prints exactly
  once, every request answers (no 503), and the answers are graph-identical - byte for byte what the same requests
  give while the graphs do instantiate (mode A unchanged).
- **#1129 - "minimal" effort = 0.1 thinking (step 3, `serve/frontend.py`, `serve/server.py`)**: Inkling 2's own
  `chat_template.jinja` has a `minimal` level (`effort_map` `0.1`), but `effort_kwargs` read every level without a
  number as thinking off, so `reasoning_effort: "minimal"` rendered as `none` (0.0) and the model answered without
  thinking. `minimal` now reaches its template as its own 0.1; a thinking-off answer prefill is not forced when the
  effort name is `minimal`. **This changes answers** (the CHANGELOG says so): a request set to `minimal` now thinks
  before it answers.
- **Whole-layer VRAM tier ordering helper + test (step 5, `src/ik2/ik2_tier.hpp`, `tests/ik2_tier_test.cpp`)**: the
  order the offload path's VRAM tier fills the experts in - whole layers, the looped core first (the most visits a
  byte), inside a layer by the profile's picks - the same order for KV lending and GPU 1's share, plus the
  lane-parity decode-mode estimate. Pure host C++, unit-tested, no GPU. **The engine wiring is deferred** (below)
  because it edits the elastic-rewritten `ExpertCache` load and silently changes which experts stay resident.

## Already in the base - verified, no change needed

Four planned items were already carried by our dev tree (the u84a intake kept our `src/ik2` and serve pieces, which had
these independently); each was checked against the current tree:

- **`IK2_FLASH_TURING` (upstream `177bf0eb4`, #1233)** - present as the opt-in `SAGUARO_IK2_FLASH_TURING`:
  `src/ik2/ik2_kernels.cu:7581` (`the PR's TU/TV layouts`; "our own sm_75 one-tile form stays the default") and
  `src/ik2/ik2_main.cu:8503`. T4 (sm_75, Turing) is covered; the default stays our one-tile form, `=1` switches to
  PR #1233's layouts.
- **Streamed tool calls (`35265fc6c`, #1134)** - the serve frontend already streams a call while it is written:
  `OutputParser(..., stream_tools=True)` (the call at `serve/server.py:6661`; the keyword's `__init__` parameter is
  `serve/frontend.py:1313`) plus the `InklingRewriter` typed-segment path; the
  Inkling behaviour is covered by `serve/test_inkling2_frontend.py` (`stream_tools=True` feeds, "however the stream is
  cut").
- **`tool_choice: required`** - the generic `_force_tool` path (`serve/server.py:5722`) opens an Inkling required call
  in its own form; `test_required_call_opens_in_its_own_form`.
- **#1263 / #1262 short-prompt fix** - `b7b0675b6` ("skip EC-evicting prompt branch when offload tier is active",
  Fixes #1262) is already an ancestor of base.

## Build and HIP (what the box allowed)

- **sm_75 CUDA build**: `cmake -S . -B scratch/u84c-ik2-sm75 -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_QFN=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_BUILD_TYPE=Release`, then
  `cmake --build . --target saguaro-ik2` (nvcc 13.1). `saguaro-ik2` compiled and linked clean for sm_75 (rc=0) with
  only the two standing `#177-D` warnings (`Shards::num`, `g_apu`); re-run after the #1196 edit, still clean. After
  the dev merge the same configure in the NEW `scratch/u84c-merge-dev-sm75` builds `saguaro-ik2` rc=0 again, with the
  three standing warnings (`Shards::num`, `g_apu`, dev's kernels' `kFaRawQ4`) - none from the merge. No GPU touched,
  no server started.
- **HIP**: no ROCm in this sandbox (`/opt/rocm` absent, no `hipcc`) - the full gfx1201/gfx1100 engine build is a CI
  gate, as every prior Inkling/elastic round reported. HIP-relevant checks here: the new host code (`ik2_tier.hpp`)
  compiles `-std=c++20 -Wall -Wextra` clean (HIP builds with C++20); the only `.cu` edit is `graph_exec`, which uses
  only APIs the file already calls (`cudaMemGetInfo`, `cudaGraphInstantiate/Destroy/Launch`, `cudaGetLastError`,
  `cudaErrorMemoryAllocation` - all already present), so it is HIP-safe by construction wherever the existing graph
  code compiles. `ik2_vmm.hpp` is byte-identical to elastic-3, whose HIP branches were already stub-syntax-checked.
  Re-checked after the dev merge (its ik2 edits are the card's own mortar rows - built and run on the AMD card there -
  and none adds an API the file did not already call): `ik2_tier.hpp` `-std=c++20 -Wall -Wextra -DMAYA_USE_HIP` clean,
  and `ik2_vmm.hpp` `-fsyntax-only` clean through both HIP branches (the `SAGUARO_IK2_HIP_VMM` one and the no-VMM
  fallback) against the hip stub of `scratch/hipstub/` - the members dev's new `SAGUARO_DEBUG_VA` print reads
  (`ptr()` / `cap` / `mapped`) are plain `Range` fields, present in all three branches.

## Tests (run one at a time, exactly as the plan names)

- `serve.test_server`: **197 tests, OK** (after the serve-side minimal-effort edit; 71 s) - re-run after the dev merge:
  **205 tests, OK** (68 s; the +8 are dev's own, e.g. the bounded-shutdown fakes).
- `serve.test_priority`: **94 tests, OK** after the dev merge (the merge card's named module; 86 before it - dev's
  `TheReadKeepDriver` carries both the G5 hy4 and the G9 ik2 pins).
- `serve.test_inkling2_frontend`: **23 tests, OK** after the dev merge - the #1129 gate the round-6 review named, and
  its new `test_minimal_effort_thinks_and_gets_no_answer_prefill` is the server-side case it lacked (22 before it).
- `tests/ik2_tier_test.cpp` (new, g++ `-std=c++17 -Wall -Wextra`, no GPU): **ok** - "waiting visits: whole layers 11,
  picks a byte 48". Registered in CTest (`CMakeLists.txt`, next to `hy4_plan_test`).
- `tests/ik2_plan_test.cpp` (g++, host): **ok** (the elastic a2/a3/a4/b4 arithmetic, incl. the 64 MiB unit figures);
  re-run after the dev merge: **ok** (dev's batch-12 straddle-the-keep-line case rides it).
- `tests/ik2_cpu_test.cpp` + `src/ik2/ik2_cpu.cpp` (g++ `-pthread`, host): **all passed** (NVFP4 rows, the expert pool).
- `py_compile` clean on the three edited serve files (`serve/frontend.py`, `serve/server.py`,
  `serve/test_inkling2_frontend.py`).
- Not run here: the CUDA device tests `ik2_kernels_test.cu` / `ik2_off_test.cu` (and the pascal / p2p bench) need a
  GPU - card tests.

## Deferred, and what a card test must check

Each deferral below keeps the default path byte-for-byte unchanged; the item is gated off (env / a profile that is not
present / a GGUF type not loaded), so shipping it does not change any current answer or speed. A card must turn it on
and verify.

1. **Whole-layer VRAM placement - engine wiring (863e9b567, the "keep BOTH" step).** The helper `ik2::tier` is in
   (`step 5`). Wiring it needs, in `src/ik2/ik2_main.cu`: `order` + `alloc` params on `ExpertCache::init` and the
   `ik2::tier::size_pools` branch before the picks-a-byte branch (init is at :1402, the picks-a-byte tier sizing at
   :1507, the pool alloc loop at :1542 already carries the elastic b4 `Pool::n_load`); reading
   `SAGUARO_IK2_TIER_ORDER` + `SAGUARO_IK2_LANE` at the load and computing `g_tier_rank` (via
   `ik2::tier::layer_order`/`ranks`) before the `EC.init(...)` call at :10026; and the `g_tier_rank` guard in
   `two_setup` (:4270) and `lend_grow` (:4480). **The reconciliation the plan asks for:** whole layers where they fit
   AND the elastic expert tier still yielding to a growing context (`kv_take` on the VMM-backed pools) - i.e. fill in
   whole-layer order but keep allocating (`alloc=false` is only the decode-mode estimate's sizing pass, which our code
   does not use). It cannot be enabled blind: which experts stay resident changes decode speed (upstream's 1.5-1.8x)
   and the interaction with the elastic give-way is a card measurement. *Card test:* on an 8 / 12 / 16 GB card,
   `SAGUARO_IK2_TIER_ORDER=layers` vs `picks` vs unset on the lane-parity offload path: decode tok/s (layers should
   beat picks on the looped-core model), **identical answers** across the three (same decode mode), and with the
   elastic start on (`SAGUARO_IK2_KV_START` + a 256K ceiling) a context that grows past the start step must still get
   the room from the expert tier (`expert tier gave way`, `experts_demoted>0`) with the whole-layer order intact, and
   mode A (lane off) byte-identical to base.
2. **More GGUF block types (#1219: `ebda5e5a2` IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S/IQ4_NL/Q4_K; `f5ced7d03` IQ1_S/IQ1_M + the
   drafter beside a Q6_K/Q5_K head + APU; `62b3f4254` the NVIDIA per-type kernel copies).** ~1.4k lines across
   `ik2_kernels.cu/.cuh` and `ik2_rdna.inc` on top of upstream's kernel files, which diverge from ours; the block-type
   support list in `ik2_main.cu` is checked at load, so a half-ported type would *load garbage*. Its correctness lives
   in `ik2_kernels_test.cu` (a device test). *Card test:* load each new GGUF quant, run the expert block reads
   (`ik2_kernels_test`) and a short KL/answer diff vs a dequantised reference; confirm the same answers as the
   already-supported types decode.
3. **Thinking budget (`7941a8879`).** The engine side (`ThinkCut`, `think_key`, the `think_*` GEN keys, the
   reasoning-segment close in the decode, `INFO ... think=1`) is self-contained but lives in the PAUSE-rewritten
   decode loop, and it only acts when the **server sends the keys** - the ~92-line `serve/server.py` part (the lowering
   + dashboard field) lands in our kept-ours `Service.prepare`. Our `serve/test_think_budget.py` exists but has no
   Inkling case, and adding `think=1` risks a test that pins the Inkling INFO line. *Card test / CI:* an Inkling
   request with a thinking budget closes the reasoning segment at the soft/hard token and continues into the answer
   (or a tool call) with the state intact; `test_inkling2_think_budget.py` green; the INFO line and any pinned
   `INFO engine=ik2 ...` expectation updated together.
4. **Refusal ablation (`--ablate`) and the Inkling 2 Small model entry.** Ablation (`355425da7`...) is the refusal
   direction projected out of every residual stream (engine) plus the setup/Models-page/docs/direction-file wiring;
   Inkling 2 Small (`b3a5ebce4` family - the Maya-L NVFP4 GGUF and the Small model's download.json / Models-page /
   `--model` name) lands against our kept-ours `saguaro.py` / `setup.py` / `serve/model_pull.py`, the same deferral the
   u84a report already made for the Maya-L setup entry (kept as U84b's one decision). *Card test:* an `--ablate` run
   answers the probe set with the direction removed (and the same answers with it off); a fresh setup downloads the new
   quant once and the Models page lists it under the right group.

## Open questions

- Placement: does the lane-parity **decode mode** still get chosen from v1.1.82's picks-a-byte tier share on our tree
  (863e9b567 computes `g_tier_h_picks` via a throwaway `picks_share()` init and `ik2::tier::lane_estimate`)? The engine
  estimate site predates the elastic b4 counters (`Pool::n_load`); reconcile `h` with `n_active`/`n_load` so the mode
  is what v1.1.82 picked (the helper's `lane_estimate` is the bit-for-bit arithmetic; only the inputs change).
- Whether Maya-L / Inkling 2 Small `--tp 2` pairing (#1276, u84a open question) needs the Inkling memory report
  reconciled with the elastic `KVVRAM` tier line before the setup offers it.
- `serve/test_inkling2_frontend.py` was edited (the `minimal` expectation moved 0 -> 0.1) and is now **run**: 23 OK,
  including the new server-side case for the prefill skip (`test_minimal_effort_thinks_and_gets_no_answer_prefill`)
  the round-6 review's MEDIUM asked for - the direct gate for the #1129 change is green here.
