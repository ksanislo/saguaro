# REPORT-ling-plan-figures-144: Ling's plan books what Ling uses

Base: `saguaro/q1-int-144`. Plan: `./PLAN-ling-plan-figures-144.md`. `ref/RULES.md` binds.
CPU + CUDA build only: no card, no model start, no engine run - the card tests below are the manager's.

Seen on the Tesla P40 (Ling-3.2-air-Maya-S IQ2_XXS): the plan said "expert cache 5825 of 20480 slots
(18.00 GiB)" and "RAM store up to 26.51 GiB, 0.49 GiB of RAM stays for the conversations"; the engine took
"12680 of 40960 slots" and a RAM store of 12.65 GiB. The chats were planned with 0.5 GiB of RAM where
14 GiB were free. This job found why, fixed it per the plan's steps, and tabulated the same three
questions over ds4, glm and mm3.

---

## What changed, per step (one commit each)

### Step 1 - the slot price and the expert count (`8bae1648e0`)

Two figures that cannot meet, and why:

- **The count.** The plan's 20480 (cache_fit's `f.all` = the sum of the cards' `cache_slots` = MoE layers
  x n_expert) was right; the engine's 40960 was double. `src/ling/ling_model.cu:1923` initialises
  `total_experts = max(0, n_layers - n_dense_lead) x n_expert`, and the per-layer loop grew it by
  `n_expert` again per GPU pass - twice in the single/layer-split case, ngpu+1 times under `--tp` (every
  GPU covers every layer there, :1335). The start-plan line (`trunk_vram_slots=%zu/%zu`, :2041) printed
  the doubled figure. It is not only a display: `est_vram_frac` (:2367), the CPU-lane init condition
  (:2779) and the offload-auto reading (:2786) read it too - with the double, `total_vram_experts <
  total_experts` held even with every expert on the card, so the CPU lane was always created and the
  kGpu auto mode never chosen. The per-layer `+=` is gone; the count stands at the init, once.
- **The bytes.** The plan priced every cache slot at `f.max_blob` (the largest expert) while the engine
  filled its pool with each layer's own size, and `ling_host.cu` converted the plan's slots to the
  engine's pool budget at `max_blob` too. A slot is now the card's **average** expert - `avg_slot_bytes`
  (`models/ling/ling_spec.hpp:570`: the card's experts' bytes over its slots, rounded up; the average
  `hy4_spec.hpp:505-506` takes and `ik2_spec.hpp`'s `expert_slot` the same over the layers; the engine
  keeps the same share of every layer's experts, so the card's experts are a pool of average slots).
  `placement_of` books the slots at it (`ling_spec.hpp:659-664`; the MTP block's own experts ride the
  same price on the head card), and the engine's pool budget is priced with the one figure
  (`models/ling/ling_host.cu:181`). Plan and engine now book the same count and the same bytes.

### Step 2 - the RAM store's ask is the experts off the card (`19fa8e1f74`)

`models/ling/ling_spec.hpp` set `expert_ram_whole = true`, so `grant_expert_ram`
(`runtime/mem/include/saguaro/mem/planner.hpp:245-260`) asked the room for EVERY expert - on the card
included - and the chats were planned with what that left (the P40: 26.51 GiB asked, 0.49 left, while
the engine's store took 12.65). The flag is gone (the default, false): the ask
(`Placement::expert_ram_bytes`) stands at every expert at its real size - the ceiling - and the grant
becomes the out path: `expert_bytes` past what the cards hold, the real number on the card from the
plan's own cache (`app/model_host/host_main.cpp:599` re-grants with `cards_experts`, cache_fit's
full-context slots). What the grant does not hold is read from the drive - which is what the code's own
comment always said the ask was. The engine's store budget (`ram_cap_gib` from the grant) follows, and
the store ranks the off-card experts first (`src/ling/ling_model.cu:2520-2545`), so the load's
"the experts' copies in RAM take X, the plan booked Y" line meets.

### Step 3 - Ling's chunk and drafter are priced off the measured free room (`de7f649378`, fix `b774280c61`)

`ref/REPORT-ports-hip-paths-144.md`'s MEDIUM finding, fixed per the plan: `topology_of`
(`app/model_host/host_plan.hpp:58-66`) read both free and total from `mem_info` but set
`vram_bytes = tot`, and Ling's `make_shape` had no cushion - on a card that also drives a desktop the
prefill chunk and the drafter's room could be sized past the free room, and the plan then refused the
load by name. The plan's capacity already prices off the measured free (`card_facts`'s `fr`); now the
family does too:

- `runtime/exec/include/saguaro/exec/facts.hpp:34`: `DeviceFact` carries `vram_free_bytes` - the
  measured free room at the probe's instant, 0 = not known. **Last in the struct**: the tree's
  positional aggregate inits (`{id, "", 0, -1, 0, 0}` - `nc_place.hpp:892`, `nc_model.cpp:276`,
  `glm_spec.hpp:393`) keep their meaning, the new figure defaulting to 0. (It first went in after
  `vram_bytes`, which broke those three inits - `-1` landed on the new `uint64_t`, a narrowing error;
  `b774280c61` moves it to the end.)
- `app/model_host/host_plan.hpp:65`: `topology_of` fills it from `mem_info`'s free figure - the one it
  read and dropped.
- `models/ling/ling_spec.hpp:608`: `make_shape` prices `room` / `head_left` off `vram_free_bytes` when
  known - the chunk (`prefill_chunk`) and the drafter (`drafter_on`) follow the free room; 0 falls back
  to the total, so every card the topology does not describe, and every test's fake topology, behaves
  as before.

### Step 4 - the same three questions over ds4, glm, mm3 (`808be45af8`)

The table below; the clear fix was Q3 for ds4 and glm - the same mechanical change as Ling's step 3
(the free figure when the host measured it, the total when not): `models/ds4/ds4_pack.hpp:345-352`
(`vram_of`, which prices `work_of`'s prompt chunk in both the plan and the bind) and
`models/glm/glm_pack.hpp:323` (the auto-bounds cap) and `:417` (pool_bytes' all-experts-fit check).
mm3 changed nothing: its Q2 is already Ling's new shape and its prompt chunk is the config's
(`MM3_CHUNK`, `mm3_spec.hpp:73`), not vram-sized.

---

## Before / after per family

| family | Q1: slot bytes / count vs the engine | Q2: the RAM store's ask | Q3: what prices the buffers |
|---|---|---|---|
| **ling before** | every slot at the largest blob; the engine's start-plan count double (40960 vs the plan's 20480); the engine's pool budget converted at `max_blob` - it took 12680 slots where the plan booked 5825 | every expert (`whole = true`): the P40 asked 26.51 GiB, left the chats 0.49, the store took 12.65 | the card's TOTAL (`topology_of`'s `vram_bytes = tot`): chunk + drafter, no cushion |
| **ling after** | a slot is the card's average expert (`avg_slot_bytes`), the plan and the engine's budget the one figure; the count once (20480) | the ask is every expert at its real size (the ceiling); the grant is the experts OFF the card, the real number on the card from the plan's cache (fixture: 15.90 of 29.00 GiB off the cards granted) | the measured FREE room (`vram_free_bytes`; 0: the total, as before) |
| **ds4** | `expert_max` in spec AND engine (`host_cache_bytes = slots x expert_max`, `ds4_runtime.cpp:193`; `planned = min(cache_slots, experts) x expert_max`, :225) - consistent by construction; no Ling-style mismatch | off the card + the documented overhead (2 spare slots a layer + 1 GiB, `ds4_pack.hpp:404-406`; `copy_experts` copies all of them or none); `whole = false` | was the TOTAL (`vram_of` -> `work_of`'s chunk) - **fixed**: the free room when known |
| **glm** | max stride in spec AND engine (`pool_bytes = slots x slot`, `glm_pack.hpp:407-426`) - consistent | off the card's share: `share_ram_tier` scales by `(n - slots)/n`, `ram_tier = min(all, free - headroom - chat)` (`glm_pack.hpp:370-399`); pinned | auto-bounds and pool_bytes' fit check read the TOTAL - **fixed**: the free room when known |
| **mm3** | max blob; EXL3's experts uniform, so max == the average; the engine takes the slot COUNT and the grant (`host_slots`, `host_pool_gb`, `mm3_runtime.cpp:166-172`) - consistent | every expert asked, `whole = false` -> the grant is the off-card part; pinned (`mm3_spec.hpp:346-348`) - already Ling's shape | n/a: the prompt chunk T is the config's (`MM3_CHUNK`, default 1024), not vram-sized |

Q1 for ds4/glm/mm3: their engines consume the spec's own slot price, so plan and engine book the same
bytes - there is no count/bytes mismatch to fix. Whether an average slot would serve their engines
better is a card measurement of their fill (listed below), not a clear fix. Q2: all three already ask
the off-card part - the shape Ling's step 2 now follows.

---

## Tests run (all CPU, one at a time; the CUDA build's binaries after)

| check | result |
|---|---|
| `ling_spec_test` (the family's declaration over a made-up GGUF) | 200 checks, 0 failed (the base's 191 + 9 new: `avg_slot_bytes` pinned - the average, the drafter's experts riding, the rounding, the dense lead priced as none; the chunk off the free room - 24 GiB card with 5 free books 256, 12 free 1024, 0 known the total's 2048; the drafter's room off it too) |
| `expert_ram_test` (the experts' RAM through the host's one booking, the real models' figures) | 187 checks, 0 failed - the ling row (20480 slots, the ask 29.00 GiB) follows the family: "15.90 of 29.00 GiB off the cards: 15.90 granted"; the cap section's expectations hold (the cap is a ceiling on the ask either way) |
| `ds4_pack_test` | 3195 checks, 0 failed (+ `vram_of`'s free price pinned) |
| `glm_host_pack_test` | 90 checks, 0 failed (+ `pool_bytes` off the free room pinned: the 8 GiB card with 1 free books the floor's pool, not all of it) |
| `ling_draft_test` | 46 checks, 0 failed |
| `ling_expert_tier_test` | 342 checks, 0 failed |
| `host_place_test` (via ctest, with its nemochonk/glimmer fixtures) | Passed (7.5 s) |
| `serve.test_ling_host` (the venv's python) | 41 tests, OK (1 skip) |
| `expert_ram_test` from the CUDA build | 187 checks, 0 failed |

Every fake topology in every test leaves `vram_free_bytes` 0 - the total stands, as before; the
fallback is pinned by the checks above.

## HIP and CUDA

**HIP** - the one-time configure's database, the sweep stopped after it (the integration runs the
668-file sweep once): `tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml
.../llama.cpp-3cf03257 --arch gfx1201 --build-dir scratch/hip-syntax` configured, its sweep stopped
when the database was written, and `-fsyntax-only` run over exactly the branch's two changed HIP TUs
with their recorded commands: `src/ling/ling_model.cu` and `models/ling/ling_host.cu` - both rc 0,
clean at gfx1201. **No HIP part, stated**: `ling_spec.hpp` is included by `ling_host.cu` (the HIP TU
above, covered) and by C++-only files (`register.cpp`, the tests); `exec/facts.hpp` and
`host_plan.hpp` are included by no `.cu` (grep-verified: `model.hpp` reaches no `.cu`, `host_plan.hpp`
only `.cpp` - the ports-hip report's own verification stands); `saguaro_host` is STATIC and builds
with the C++ compiler in every configuration; the Python files have no HIP part.

**CUDA** - never deferred: `saguaro-model` + `expert_ram_test` built
(`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`,
`-DSAGUARO_HOST_LING=ON`, `-j 6`, `nice -n 10`), rc 0. The change's three compiled TUs all rebuilt
under it: `src/ling/ling_model.cu` (ling_engine, CUDA), `models/ling/ling_host.cu` (ling_model,
CUDA), `app/model_host/host_main.cpp` (saguaro_host, C++); `--expert-ram-gib` in the fresh
`--help`. No warning in any changed file (the build's 49 warnings are all pre-existing elsewhere -
`weights.cpp`, `exl3.cu`, `glm_fast.cu`, `hy4_kernels.cu`, `moe_cpu_lane.cpp`, `glm_ffn.cu`).

---

## The card tests for the manager (ordered; none run here)

1. **Ling's load, the count and the price (the P40 or the 9070 XT).** Load Ling and read three lines:
   the engine's `ling start-plan: ... trunk_vram_slots=X/Y` - **Y must be 20480** (the MoE layers x
   n_expert), not 40960; the host's `expert cache N of 20480 slots (G GiB)` - N x the slot price must
   be the card's room at the AVERAGE expert (the P40's 5825 @ 3.25 MB becomes ~13500 @ ~1.37 MB on the
   same card); and `[ling] card 0: the engine allocated X, the plan booked Y` - X and Y must now meet
   (the engine's pool budget is the plan's slots x the same price). **A card run must show:** Y =
   20480, the plan's and the engine's slot counts close, and the plan's GiB figure the card's room.
2. **Ling's RAM store (the P40).** The same load: `experts not on a card: RAM store up to X of Y asked
   for, ... Z of RAM stays for the conversations` - X (the grant) must be the experts OFF the card,
   not every expert, and Z must be the room the chats actually get (~14 GiB on the P40, not 0.49);
   `[ling] the experts' copies in RAM take X, the plan booked Y` - X and Y must meet. **A card run
   must show:** the grant = the off-card experts at the real sizes and the real number on the card.
3. **Ling's chunk off the free room (the 9070 XT with a desktop).** `saguaro-model --pack <ling.gguf>
   --family ling --devices 0 --plan`, then the serve path, with the desktop running. **A card run must
   show:** `note: ling: prompt chunks of N` priced off the card's MEASURED free (hipMemGetInfo), the
   drafter on or off by the same room, and the load starting where the total-priced chunk was refused.
4. **ds4's chunk off the free room.** Load DS4 on a card with free < total. **A card run must show:**
   the `[ds4] planned / loaded` line and the prompt-chunk figure sized off the free room (the buffers
   the load takes not past it).
5. **glm's bounds off the free room (two cards, auto layout).** **A card run must show:** the layer
   bounds and the pool figures from the free room (a card short on free does not take a split its free
   room cannot hold).

## Open questions

- **The P40 pack's per-layer spread.** The plan's old price was 3.25 MB a slot (the largest expert),
  the ask averages ~1.37 MB - a wide spread means some layers' experts are far larger than others
  (a mixed quant?). The average price is exact only when the layers are equal; the engine's fill is
  per-layer, so the plan's count and the engine's differ by the spread's rounding (ik2's and hy4's
  average prices carry the same property). `--describe` of the real pack would say which layers are
  large - no pack in this tree.
- **Give-way without the on-card copy.** With `whole = false` the store holds the off-card experts; an
  expert the pool gives way is read from the drive until the refill brings it back (QFN keeps every
  expert's copy - `always + whole + pinned` - by design, `qfn_spec.hpp:483-484`). Whether Ling's
  give-way refill wants the on-card copies back is a card measurement.
- **`expert_ssd` under a short grant.** The grant is `min(want, the room)`: when RAM cannot hold the
  off-card experts, `expert_ssd` shows `want - granted` while the engine reads the rest from the drive
  - the same display edge `cap_expert_ram` documents (`host_plan.hpp:204-206`); whether the planner
  should recompute it is a follow-up, not needed for the grant to work.
- **`topology_of`'s free fill needs a device seat.** The host seat's `mem_info` says 0 for every card
  (`host_plan.hpp:296-297`), so the fill is verifiable only on a card host - card test 3 shows it.
- **ds4/glm/mm3's Q1 at the average.** Their engines consume the spec's max price consistently; whether
  the average would book their pools better is a card measurement of their fill, not answerable here.

## Constraints honoured

No GPU ran: no card test, no engine start, no nvidia-smi/rocm-smi load; the HIP configure's compiles
and the CUDA build are compiles only. Worktree-contained: the brief's own toolchain paths for the HIP
configure and the venv's python for the serve test excepted; every log and both builds under
scratch/; relative paths only; no cd, no git stash, no pkill -f/pgrep -f (the stopped sweep's
processes were killed by PID); no sub-agents; the test modules run one at a time; no
Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A` (named-path adds only); nothing
pushed (the manager's job). This report is committed with `-f` per the branch's precedent: REPORT-*.md
matches the repo's local exclude (ref/RULES.md 12-28) and the plan names this one as the deliverable.