# REPORT-qfn-kv-145 — Qwen on the host: the K/V that grows and the K/V streamed from RAM, through runtime/conv

Base `int-145-prep` (`1f371ce1a4`), branch `saguaro/q1-qfn-kv-145`. Plan: `PLAN-qfn-kv-145.md`.
Map: `ref/MAP-qfn.md` section 3 step S2 (and D3 in section 2). No GPU of any kind was used.

Commits (one per step, named `git add`, no trailers):

- `d9fe341ee3` — step 2 (the part that deletes code here): the engine's elastic K/V driver, KvRoom, leaves the model host's build.
- `26b81034d6` — step 4: the window's behaviour pinned where the host's K/V now lives (three cases in `qfn_store_test.cpp`).

Step 1 (the map) and step 5 (the gates) produce no code of their own; their results are below. Step 3 is a scope note (the kernels stay; `platform/numa_placement.cpp` is not part of this), honoured throughout.

---

## Step 1 — what the host still reaches, with file:line on both sides

The plan asks, for each of the engine's own K/V growth (`vmm.cpp`), `park_numa`, `numa_place` and the K/V streaming window: the `runtime/conv` or `runtime/mem` call that does the same, with file:line on both sides.

### 1a. `vmm.cpp` — the engine's VMM ranges (`strata::core::vmm_*`, `VmmRange`)

Engine side (what `saguaro-model` still compiles and calls):

- `models/qfn/qfn_engine.cpp:84` — `#include "saguaro_qfn/core/vmm.hpp"`.
- `models/qfn/qfn_engine.cpp:3980, 3993, 4010, 4027-4028, 4110, 4334-4335, 4370, 4423, 6114` — `vmm_available` / `vmm_reason` / `vmm_granularity` reads at load.
- `models/qfn/qfn_engine.cpp:4001, 4507, 6110` — `ExpertCache::set_vmm(...)`, handing the cache the engine's VMM arena.
- `engines/qfn/src/core/expert_cache.cpp:544, 547, 591-604, 692-693` — `g_cache_vmm`, `set_vmm`, and the live **VMM give-way arena**: a `VmmRange` (from `vmm.cpp`) is built when `g_cache_vmm && vmm_available()` and torn down in `vmm_.reset()`.
- Other callers of the same seats: `engines/qfn/src/core/layer.cpp` (ElasticPool), `session.cpp:289`, `models/qfn/qfn_host_engine.cpp:464`, `models/qfn/qfn_prompt.cpp:1004`, `src/program/evict_experts.cpp`.

Shared side (the call that does the same):

- `runtime/mem/include/saguaro/mem/backend.hpp:46-82` — the Backend VMM family: `vmm_supported` / `granularity` / `reserve` / `addr_free` / `create` / `map` / `unmap` (`backend.hpp:46` names it "THE VMM family (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4: 'mem/ owns VMM')").
- `runtime/mem/src/backend_cuda.cpp:491-505` — the CUDA implementation of that family.
- **Where it differs from the map:** `runtime/mem` carries the Backend VMM *family* but **not** the range layer. The shared range type `saguaro::mem::VmmRange` that would replace `vmm.cpp`'s `VmmRange` is **not on this base** — it lives on the unmerged sibling branch `saguaro/q1-ik2-vmm-145` (commits `8a2df092fc`, `c1046c210c`, `74b215c008`, `b248f46b38`; review `a29dc7b074`), which is not an ancestor of HEAD. So the shared seat for the *ranges* does not exist here yet.

### 1b. `park_numa.cpp` — parked segments on the parking thread's node (`strata::core::park_numa_enable`)

Engine side:

- Reached by the host only through `engines/qfn/src/platform/numa_placement.cpp:108` (`park_numa_enable`), which `models/qfn/qfn_engine.cpp:3926` calls (`numa_placement(...)` at load).
- The direct include in `qfn_engine.cpp` (`saguaro_qfn/core/park_numa.hpp`, the X3 `SAGUARO_PARK_NUMA` block) was **dead** and is removed in step 2 (see below); the X3 block it named moved verbatim to `numa_placement.cpp`.

Shared side: **none.** There is no shared NUMA *park* seat in `runtime/conv` or `runtime/mem`. The closest NUMA seat is `runtime/mem/src/part_memory_device.cpp:231` (`PartMemory::numa_node`), but that places **card** memory on the card's socket; it does not park host segments on a node.

### 1c. `numa_place.cpp` — the card's NUMA node and host alloc (`strata::core::numa_place_configure` / `numa_place_node` / `device_numa_node` / `numa_host_alloc`)

Engine side:

- Reached by the host only through `engines/qfn/src/platform/numa_placement.cpp:39` (`numa_place_configure`), `:41` (`numa_place_node`), `:66` (`device_numa_node`), called from `qfn_engine.cpp:3926`.
- The direct include in `qfn_engine.cpp` (`saguaro_qfn/core/numa_place.hpp`, the p3-plan-at-load `device_numa_node` block) was **dead** and is removed in step 2; that block moved verbatim to `numa_placement.cpp`.
- Other callers: `src/program/load_helpers.cpp:169`, `models/qfn/qfn_expert_host.cpp`, `qfn_prompt.cpp:181/198`, `qfn_split.cpp:219`, `src/program/prefill.cpp:1310/1719`, `pin_budget.hpp:83/89/217`.

Shared side:

- `runtime/mem/src/part_memory_device.cpp:231` — `PartMemory::numa_node`, the shared seat that lands **card** memory on the card's own socket (the "memory lands on the card's own socket as now" behaviour, plan step 4).
- **None** for a shared NUMA *host-alloc* seat; `numa_host_alloc` has no `runtime/conv` / `runtime/mem` equivalent on this base.

### 1d. The K/V streaming window — KvRoom (`models/qfn/qfn_kv_room.cpp`)

Engine side (before step 2):

- `models/qfn/qfn_kv_room.cpp` was listed in `SAGUARO_QFN_SRC_PROGRAM` (`engines/qfn/cmake/qfn_host_sources.cmake`), which is the source set `saguaro_qfn_host` compiles (`engines/qfn/CMakeLists.txt:1660-1663`), and `saguaro_qfn_host` is what `saguaro-model` links. So the engine's K/V driver was in `saguaro-model`'s inputs.
- Its **only caller** is `engines/qfn/src/program/generate.cpp:997` (`saguaro::model::qfn::KvRoom kv_room(st)`, used at `:998-1003`), with the include at `generate.cpp:276`. `generate.cpp` is `strata`'s `main()` and is **removed from the host's sources** (`engines/qfn/CMakeLists.txt:1661`, `list(REMOVE_ITEM _qfn_host_sources src/program/generate.cpp)`). No host TU names KvRoom.

Shared side (the call that does the same):

- `runtime/conv/include/saguaro/conv/store.hpp:35-38` (the window rule), `:97` (`window_cells`), `:98` (`host_step_cells`).
- `runtime/conv/src/store.cpp` — `cells_for:616`, `windowed_at:628`, `host_reserve:648`, `slide:671`, `move_record_window:833`, `resize_window:898`, `ensure_cells:990`, `unslide:1754`. This is the seat that grows the parts (`ensure_cells`), slides a long chat's older cells to the host tier (`slide` / `move_record_window` / `resize_window`), and parks an idle chat (`unslide` / `cells_for`).

### Where the map is stale (plan line 2)

- `ref/MAP-qfn.md:68` (D3 table) and `:88` (D3 detail) frame `vmm.cpp` as "the K/V VMM ranges" / "the engine's VMM-range growth." The code shows `vmm.cpp` is **also** the expert cache's live VMM give-way arena (`expert_cache.cpp:591-604`). So "vmm.cpp leaves `saguaro-model`" is not purely a K/V move — it is blocked by the expert cache's VMM arena, which is S3/D1 territory. The report names this so the next step does not assume `vmm.cpp` is K/V-only.
- `ref/MAP-qfn.md:112` (S2) confirms `platform/numa_placement.cpp` (113) "is not one of these - it leaves once, at S5's platform group," which matches plan line 5 (`platform/numa_placement.cpp` is not part of this). This is why `park_numa` / `numa_place` cannot leave `saguaro-model`'s inputs in this step: their only host path is through `numa_placement.cpp`, which stays.

---

## Step 2 — the cut (commit `d9fe341ee3`): the largest part that deletes code here

Plan step 2 says "cut those wires and take `vmm.cpp`, `park_numa` and `numa_place` out of `saguaro-model`'s inputs." On this base that full removal is **not reachable in one piece** (plan line 9). The largest part that deletes code is the engine's own K/V growth **driver** — KvRoom, `models/qfn`'s one file that is the engine's K/V growth (`--kv-grow`: the K/V pools hold physical memory only for the cells the requests reach, the expert cache's slots giving the room) — leaving the model host's build, plus the two dead NUMA includes in `qfn_engine.cpp`.

### Old lines before / after

`engines/qfn/cmake/qfn_host_sources.cmake` — `qfn_kv_room.cpp` leaves the host's program source list and rides a new strata-only seat:

```
 set(SAGUARO_QFN_SRC_PROGRAM
   ...
   ../../models/qfn/qfn_resident.cpp
-  ../../models/qfn/qfn_kv_room.cpp
   ../../models/qfn/qfn_split.cpp
   ...
+set(SAGUARO_QFN_SRC_KVROOM
+  ../../models/qfn/qfn_kv_room.cpp)
```

`engines/qfn/CMakeLists.txt:1627` — the CUDA/HIP `strata` target takes the new seat:

```
-  add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM} ${SAGUARO_QFN_SRC_SESSION})
+  add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM} ${SAGUARO_QFN_SRC_SESSION} ${SAGUARO_QFN_SRC_KVROOM})
```

`engines/qfn/cmake/backend_metal.cmake:238` — the Metal `strata` target takes it the same way:

```
-add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM} ${SAGUARO_QFN_SRC_SESSION} ${SAGUARO_QFN_SRC_PROGRAM_METAL})
+add_executable(strata ${SAGUARO_QFN_SRC_PROGRAM} ${SAGUARO_QFN_SRC_SESSION} ${SAGUARO_QFN_SRC_KVROOM} ${SAGUARO_QFN_SRC_PROGRAM_METAL})
```

`models/qfn/qfn_engine.cpp` — the two dead includes go (the blocks they named moved verbatim to `platform/numa_placement.cpp`, which stays):

```
-#include "saguaro_qfn/core/park_numa.hpp"   // X3: SAGUARO_PARK_NUMA ...
-#include "saguaro_qfn/core/numa_place.hpp"  // p3-plan-at-load (CTX-3a): device_numa_node ...
```

### Why this is a real removal, not a file that only moves

`saguaro_qfn_host`'s sources are `SAGUARO_QFN_SRC_PROGRAM` **minus** `generate.cpp` (`engines/qfn/CMakeLists.txt:1660-1661`). KvRoom's only caller is `generate.cpp` (`strata`'s `main()`), which the host does not compile. So `qfn_kv_room.cpp` was compiled into the host but **never called** — dead weight in `saguaro-model`. Moving it to `SAGUARO_QFN_SRC_KVROOM` (which only `strata` takes, the `SAGUARO_QFN_SRC_SESSION` seat's shape) removes that TU from `saguaro-model`'s inputs. This is not "a file that only moves" (plan line 8): the file stays in place for `strata` (which the plan explicitly allows — "The strata program keeps them in ITS sources only until step S10"), but it is genuinely gone from `saguaro-model`'s build.

**Proof it is safe:** the CUDA build of `saguaro-model` (which links `saguaro_qfn_host`) linked cleanly after the change. If any host TU named KvRoom, the link would have failed with undefined `KvRoom` symbols. It did not — see step 5b below (`nm`: `KvRoom::trim` / `KvRoom::start` present in `qfn/saguaro-qfn`, absent from `saguaro-model`).

### The exact dependency for the rest of S2 (plan line 9)

The remaining part of step 2 — taking `vmm.cpp`, `park_numa` and `numa_place` out of `saguaro-model`'s inputs — is blocked on this base:

1. **`vmm.o`** is pulled into `saguaro-model` by the expert cache's **live VMM give-way arena** (`expert_cache.cpp:591-604`, a `VmmRange` from `vmm.cpp`, enabled by `qfn_engine.cpp:4001/4507/6110` `ExpertCache::set_vmm`), plus `qfn_engine.cpp`'s own `vmm` reads (`:3980-4507`, `:6110-6114`) and the other callers (`layer.cpp` ElasticPool, `session.cpp:289`, `qfn_host_engine.cpp:464`, `qfn_prompt.cpp:1004`, `evict_experts.cpp`). The shared range layer that would replace `vmm.cpp`'s `VmmRange` — `saguaro::mem::VmmRange` — is **not on this base**; it is on the unmerged branch `saguaro/q1-ik2-vmm-145` (`8a2df092fc`, `c1046c210c`, `74b215c008`, `b248f46b38`; review `a29dc7b074`), not an ancestor of HEAD. `runtime/mem` carries the Backend VMM *family* (`backend.hpp:46-82`) but no range layer.
2. **`park_numa.o` and `numa_place.o`** are pulled in by `engines/qfn/src/platform/numa_placement.cpp` (`:108` `park_numa_enable`, `:39/41/66` `numa_place_*`), which `qfn_engine.cpp:3926` calls — and plan line 5 says `platform/numa_placement.cpp` **is not part of this** (it leaves once, at S5's platform group / S10). So those two cannot leave `saguaro-model`'s inputs in this step without touching `numa_placement.cpp`.

The largest part that deletes code here is therefore KvRoom out of the host's build, done above. The rest is named, not forced.

---

## Step 4 — the window's behaviour pinned (commit `26b81034d6`)

Plan step 4: "Same behaviour: a context not in use costs nothing, a chat grows to 1M, a chat that does not fit on the card streams from RAM, int8 K/V stays int8, and the memory lands on the card's own socket as now. A test per wire cut in `models/qfn/tests`, plus growth across a segment border and a window that moves."

Three cases added to `models/qfn/tests/qfn_store_test.cpp`, each flipping the K/V parts (`kv_q8`, `kv_scale`) to `Tier::both` through a new `Rig` spec-flip hook so the other cases' spec is untouched:

- **Growth across a segment border:** `window_cells=64`, `host_step_cells=32`, a record grown cell by cell through `{20,40,100,200,500,1000}` with `ensure_cells`, only the new cells written at each step and every position re-read after — the slides' copies and the growth's reallocations (the host seat moves regions when they grow, `part_memory.hpp`'s range rule) keep every cell whole, the VRAM region stays at the window, the older cells stream to the host tier.
- **A window that moves:** `resize_window` up to 256 (the quiet point, `SAGUARO_HOST_WINDOW_GROWS`) then down to 32 then `unslide` to a rewind at 300 — the split and the VRAM region follow each move and the held positions are conserved.
- **A context not in use costs nothing:** `resident=1`, two chats, touch + settle, the least recently used leaves the card (`Tier::host`, `device_bytes` 0) and comes back whole with `make_resident`.

Per-position pattern helpers (`cell_byte` / `region_of` / `write_positions` / `positions_match`) write and compare every run's cell at its position under the region's own stride, so a case checks every position after a slide, a window move or a reallocation; the bounds are the region-local offset, not the absolute position, so a VRAM cell past the split is checked where the layout rule puts it.

These pin the behaviour the shared Store window must keep when the engine's K/V growth is folded away: the parts grow (`ensure_cells`), the window slides a long chat's older cells to the host tier (`slide` / `move_record_window` / `resize_window`), an idle chat parks (`unslide` / `cells_for`). The int8 K/V stays int8 (`qfn_spec_test.cpp:152` pins "int8 K/V stays int8"; `qfn_spec.hpp:106-111` declares `kv_q8` as `Tier::both`, QFN's KV streaming via the Store's window). The memory lands on the card's own socket as now (`PartMemory::numa_node`, `part_memory_device.cpp:231`).

---

## Step 5 — the gates (no GPU use of any kind)

- **CPU build + ctest** (plan step 5): clean, 868/868 (`scratch/cpu_build.log`). `ctest --test-dir scratch/build-cpu -j 6`: 299 tests, **286 passed**. The 12 "Not Run" are pre-existing GPU-gated tests whose binaries are absent (no GPU of any kind): `ds4_engram_reader_test`, `ds4_multi_attn_plan_test`, `ds4_prompt_mem_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `hipblaslt_table_list_test`, `env_report_test`, `env_switch_test`, `idle_gate_test`, `glm_live_pf_test`, `granule_arena_test`, `granule_arena_lock_test`. `qfn_store_test` passed (48.43 s).
  - `host_loop_test` failed **once** under heavy concurrent load (ctest `-j6` running alongside the CUDA build and the HIP check) at `app/model_host/tests/host_loop_test.cpp:4479` (`CHECK(r->ev.s[1].finish.empty())`, the "device seat" join/refuse fault). Proven unrelated: it links `saguaro_host` / `saguaro_toy_family` / `maya_gpu_fake` / `maya_warnings` (`CMakeLists.txt:4062-4067`), has zero references to `qfn_engine` / `kv_room` / `KvRoom`, and the CPU build does not compile the QFN engine. Re-run in isolation (`ctest -R "^host_loop_test$"`): **passed, 112.48 s, 0 failures** (`scratch/host_loop_rerun.log`). Load-induced flake, not a regression.
- **CUDA build of `saguaro-model` and the old program (arch 75)** (plan step 5): nvcc 13.1.115, `-DCMAKE_CUDA_ARCHITECTURES=75`, ggml pin `3cf03257`. Both `saguaro-model` and `strata` (`saguaro-qfn`) built and linked, rc 0 (`scratch/cuda_build.log`, 439/440, no `error:` / `FAILED:`). Decisive check: `nm` shows `KvRoom::trim` / `KvRoom::start` **present** in `qfn/saguaro-qfn` and **absent** from `saguaro-model`; `[434/440]` compiled `qfn_kv_room.cpp` into `strata`.
- **HIP syntax of the changed files** (plan step 5): rocm-7.1-syntax, gfx1201, one configure, sweep stopped by PID, `compile_commands.json` 759 entries (`scratch/hip-syntax/configure/compile_commands.json`). The changed files' entries — `qfn_engine.cpp` (2 entries), `qfn_kv_room.cpp` (1 entry) — all rc 0 (`scratch/hip_changed.log`). The CMake files (`qfn_host_sources.cmake`, `CMakeLists.txt`, `backend_metal.cmake`) and `qfn_store_test.cpp` have **0** HIP entries — no HIP part.
- **`tools/check_env_ban.py`**: rc 0 — "env ban: 3163 reads, all in the allowlist (2322 pairs)" (`scratch/check_env_ban.log`).
- **`tools/names_check.py --check`**: rc 0 — "2453 names / 4015 sites … no unclassified occurrence, no stale row, no stale ledger" (`scratch/names_check.log`).

---

## No speed may be lost (plan line 8)

On the host, **nothing changed about the K/V path**: the host's K/V was already `runtime/conv`'s Store's (the parts grow by `ensure_cells`, the window slides a long chat's older cells to the host tier, an idle chat parks). KvRoom was the engine's (`strata`'s) driver and was **dead in the host** — its only caller, `generate.cpp`, is not compiled by the host. Removing it from the host therefore costs nothing per token; it deletes a TU that was never called. For `strata`, KvRoom is kept (it moves to `SAGUARO_QFN_SRC_KVROOM`, still compiled into `strata`). The shared Store window does the same work the engine's K/V growth did (newest cells on the card, older in the host tier, an idle chat parks), and step 4's tests pin that behaviour. Nothing the shared part does costs a step more per token than the old one on this base; the card runs below are what would confirm greedy-identical behaviour on real cards.

---

## Card runs owed (plan line 10)

Never run here — no GPU of any kind. Owed on the cards, per the map's S2 row ("yes (120K/262K/1M greedy-identical, unit 6)"):

- **120K / 262K / 1M reads**, greedy-identical, unit 6.
- **Two chats**, streaming.
- On **1 and 4 T4**, the **P40**, the **9070 XT**.

These confirm the shared Store window is greedy-identical to the engine's K/V growth and that a chat that does not fit on the card streams from RAM, on every card the family ships to.

---

## Open questions

1. When `saguaro/q1-ik2-vmm-145` merges (the shared `saguaro::mem::VmmRange` layer), the S2 remainder — `vmm.cpp` out of `saguaro-model`'s inputs — becomes reachable: the expert cache's give-way (`expert_cache.cpp:591-604`) and `qfn_engine.cpp`'s `vmm` reads would move to `runtime/mem`'s VMM family + `VmmRange`.
2. `park_numa` / `numa_place` leaving `saguaro-model`'s inputs is tied to `platform/numa_placement.cpp` (S5's platform group / S10), which this step explicitly does not touch. A shared NUMA host-alloc / park seat does not exist on this base; one would have to be added before those two can leave.
3. The map's D3/S2 framing of `vmm.cpp` as purely "the K/V VMM ranges" understates its current role (the expert cache's live VMM give-way). The next step should not assume `vmm.cpp` is K/V-only.
4. The card runs (120K / 262K / 1M greedy-identical) are owed and would confirm the shared Store window matches the engine's K/V growth on real cards; they cannot be run here.