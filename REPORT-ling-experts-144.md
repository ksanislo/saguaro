# REPORT-ling-experts-144 — Ling's experts on the shared expert tiers (unit 3)

Base saguaro/q1-int-144. No card was run here (CPU build + tests, CUDA + HIP compile of the changed files);
the card commands are below for the manager. The old program (saguaro-ling, `Options::host_state` off) is
untouched and stays the default: same `host_blobs`, same per-shard readers, same bytes.

## Done, per step

**Step 1 — `6029f55289`.** `expert_layout()` reads the loader's own tensor numbers (file offsets, per-expert
strides, align 256 — `Layer::tr`'s rule) into `experts::ExpertLayout`; `HostExpertTier`
(`src/ling/ling_expert_tier.hpp`) opens the RAM store and the drive's read cache behind one `TieredSource`;
the engine's drive reads (`read_expert_blob`'s host branch) go through it instead of the per-shard
`DirectGgufReader`. The cache is a fixed 16 whole slots of the largest expert — the one figure the family
books and the engine opens with.
One token, an expert outside VRAM: **did** → `DirectGgufReader::read_span` x3 with the engine's own
O_DIRECT/chunk handling. **Now** → `HostExpertTier::read` → the file tier's cache slot and its readers.

**Step 2 — `0b1ede09f0` (+ follow-up `74838a41bb`).** The per-layer `host_blobs` copies give way to the
shared `RamStore`: every expert outside VRAM is ranked (the saved profile's counts, or one of every block in
turn), the store takes the hottest within the host's grant (`ModelConfig::expert_ram_bytes` →
`Options::ram_cap_gib` → `ram_budget`, clamped by the book's `expert_room()` and its free RAM), every byte
noted in the host's ledger (`Options::host_book` ← `BindInput::ram`). The lane reads through one
`experts::Batch` per call (`run_cpu_entries`' host branch): the store's copies in place, the drive's through
the cache. The give-way table's rank 5 (`host_give_ram` → `RamStore::give_way`, coldest first) and the quiet
point's refill (`host_quiet` → `RamRefill`, its own thread) join the pool's give-way and take-back. A layer
whose gate and up experts are of different types is refused by name on the host path (the CPU lane takes one
type). The follow-up: with no host book bound, the store's free-RAM reading falls back to the machine's own
(`hy4::ram_available`), never to none.
One token: **did** → memcpy from the layer's `host_blobs` (RAM-tier layers) or the reader (SSD-tier layers);
a layer was all-RAM or all-drive; RAM came back only under the opt-in `SAGUARO_LING_GIVE_BACK` thread, a
layer at a time. **Now** → the lane holds one Batch (the source's reader hold: one atomic counter per call;
a give-way waits for it) — a RAM hit reads the store's copy in place, a miss the cache/drive; the host may
take the RAM back at any time and it is read in again at a quiet point.

**Step 3 — `72e2090b3d`.** `pool_give_gpu`/`pool_take_gpu`'s decisions move to `experts::Residency` with the
pool as its `Mover` (`PoolMover`, `src/ling/ling_model.cu`). The load builds the policy's facts from itself
(the geometry, each card's pool slots, the layer split, the saved profile's counts) and seeds its table with
`place_at_load` through a mover that only looks — the engine filled the slots itself, so the policy starts at
what really stands. `host_give_way` asks `give_up` for the card's coldest experts (heat = saved + live; the
live counts ride `note_routing` at the two decode routing sites); `host_take_back` at a quiet point asks
`take_back`: the pairs given go back in, hottest first, never beyond the size at the load, at most 1 GiB of
drive reads a call — the old take-back's rule. The bytes still move the engine's way, behind two helpers
(`pool_drop_slot` / `pool_take_slot`, `src/ling/ling_expert_tier.hpp`): the floor (never below a route's
experts + 2 spares), the contiguous table (the top slot's expert moves into a freed one), the elastic
region's granules, the slot tables to the device, the graphs off, the promotion under way landing first —
`pool_give_gpu`'s rules, per expert instead of per layer.
A token: **did** (give-way aside) → the same; give-way **did** → the layer with the most giveable slots lost
its top slots, no heat order. **Now** → the coldest experts by count give their slots first; a token's only
addition is the `note_routing` count (one double add, no lock, no copy).

**Step 4 — `121cf314f8`.** The drive's read cache is booked as the other families have it:
`placement_of` books `Placement::expert_file_bytes = ::ling::expert_file_bytes(f.max_blob)` — 16 whole slots
of the largest expert, the one figure the engine opens with (nemochonk's pattern, `nc_spec.hpp:208`);
`expert_cache_held()` reports the cache's bytes for the RAM ledger's line. What the cache replaces on the
host path — the per-shard `DirectGgufReader` block and the per-layer `host_blobs` copies — gave way in steps
1-2 (both now the old program's alone). The kernels are untouched.
A token: unchanged by this step; the plan and the ledger now see the cache's RAM, where before it was booked
as none.

## Not done / known gaps

1. **No upload ring.** The tier's `OsHostMem` has no backend on the host path (nothing is pinned), so the
   store's copies are not card-readable: `kAuto` resolves to `kCpu` and every expert outside VRAM computes
   on the CPU lane (as NemoChonk's lane does). The GPU PCIe-fetch path (`host_pinned`) is not wired to the
   tiers. Follow-up: `runtime/experts`' `upload_ring.hpp` (H2D the store's copies into the pool's slots).
2. **`Residency::serve()` is not used** — the engine routes by its own `h_slot` table (VRAM hit) and the CPU
   lane for misses; the policy decides the give-way and the take-back only (serve() would double the hit
   logic the engine already has).
3. **`pin_step` is not wired** — a give-way's safety is the stream sync in `PoolMover::prepare` (the old
   `pool_give_gpu`'s), not per-step pinning.
4. **The store's fill is static after the load** (profile-ranked); the live counts feed the residency
   policy, not a store re-rank. A give-way's bytes come back at a quiet point, hottest first, to the full.
5. **`mixed_gu` layers with experts outside VRAM are refused by name at load** on the host path — the old
   host path served them through pinned GPU fetch, which gap 1 leaves unwired.
6. **TP + `host_state` is untested** (the family never sets `o.tp`; the host branch keeps the old TP skip).
7. **`note_routing` rides the decode routing sites** (where `profile_counts` counts too); prefill routes are
   not counted, as the profile itself does not count them.

## The switch, and the load line

`ref/RULES.md` binds every change behind its own switch, OFF until measured. This port sits behind
`Options::host_state`, which only the model host sets: saguaro-ling — the default program — never sets it,
so for the default program every line of this unit is off until measured, and no new env switch was added
(the family's own `bind()` is the switch's only caller). One log line at load says it is on:
`ling experts: the shared tiers - the RAM store N experts (...)` and
`ling experts: the shared residency - the pool's M slots on K cards ranked by ...`.

## New memory booked in the plan

- **Card (VRAM): none new.** The expert pool's slots are the pool that was always there (booked as before:
  `DevicePlace::cache_slots` / `cache_slot_bytes`, the granule margin in `slack_bytes`).
- **Host RAM:** the store's arena — booked (`Placement::expert_ram_bytes`, whole layers; the store takes
  within the plan's grant, clamped by the book's `expert_room()`); the drive's read cache — booked in step
  4: `Placement::expert_file_bytes` = 16 x align(max_blob, 4 KiB), the one figure.
- `Residency` / `PoolMover` / `RamRefill`: no memory of their own (the refill's steps read through the
  store's budget).

## Tests run here (CPU, no card)

`ling_expert_tier_test` 342 checks, `ling_spec_test` 93 checks, `experts_source_test`,
`experts_residency_test` — all passing:

    cmake -S . -B scratch/build-cpu -DMAYA_BUILD_TESTS=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF
    cmake --build scratch/build-cpu -j6 --target ling_spec_test ling_expert_tier_test experts_source_test experts_residency_test
    ctest --test-dir scratch/build-cpu -R "ling_spec_test|ling_expert_tier_test|experts_source_test|experts_residency_test"

The one that fails without the change, per step (each proven by removing the change):

- step 2: the ledger note and the room clamp — with the wiring removed, 5 checks fail (`ling_expert_tier_test`).
- step 3: the give-way/take-back over the pool's tables — with `pool_drop_slot`/`pool_take_slot` removed the
  test does not build; its checks say the coldest resident goes first (not the top slot's), the floor
  refuses, the take-back restores the pair.
- step 4: the booking — with `placement_of`'s line removed, `ling_spec_test`'s check fails.
- step 1: its test drives only the new code (it does not build without the step).

## Card test commands (one T4 first)

    # T4 (sm_75) first:
    cmake -S . -B scratch/build-t4 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON
    cmake --build scratch/build-t4 -j6 --target saguaro-model
    ./scratch/build-t4/saguaro-model --family ling --pack <ling pack> --devices 0

What a card run must show:

1. At load: `ling experts: the shared tiers - the RAM store N experts (X GiB of the Y GiB asked) ...` and
   `ling experts: the shared residency - the pool's M slots on 1 cards ranked by the profile's counts ...`.
2. One chat decodes; no `could not be read` line.
3. When the host takes VRAM back (a chat grows): `ling elastic: CUDA0 layer L gives expert E's slot back
   (...)`; at a quiet point: `ling elastic: CUDA0 layer L takes expert E back (...)`. A RAM give-way shows
   in the host's own give-way log (rank 5, `expert_ram_tier`), the store's count dropping; the refill that
   reads it back in has no line of its own (it rides the source's stats).
4. The old program unchanged: `saguaro-ling` with the same pack logs the old lines (`ling ssd: ...`) and no
   `shared tiers` line.
5. Output: the same pack and seed as a pre-port host build should give bit-identical generations (the same
   lane kernels read the same bytes); if not, the KL check between the two builds names the divergence.

## HIP

The two changed sources (`src/ling/ling_model.cu`, `models/ling/ling_host.cu` — the headers ride in their
TUs) pass `-fsyntax-only` under the tool's own configure (ROCm 7.1 syntax toolchain, gfx1201;
`scratch/hip-syntax`, driven by `scratch/hip_check_changed.py`, which configures once and checks only these
files — the full sweep is the integration's, per `ref/RULES.md`). The tests and the CMake files have no HIP
part.

## References (how a family does it)

- `models/nemochonk/model/nc_experts.cpp:415` (`open_tier` — the store and the file tier behind one
  source), `:585` (`give_vram`), `:870` (`give_ram` — the give-way table's rank 5), `:528` (`refill` at a
  quiet point); `nc_spec.hpp:208` (the `expert_file_bytes` booking); `nc_place.hpp:1122`
  (`expert_file_slots` — their slot count follows the lane's threads; ling's is the fixed 16, the one
  figure).
- `models/qfn/qfn_model.cpp:223-230` (`give_ram` / `expert_cache_held` / `quiet` — the overrides
  `models/ling/ling_host.cu` now follows); `qfn_shared_experts.hpp:6` (`TieredSource`),
  `qfn_expert_host.hpp:10` (`RamRefill`).
- `models/glimmer/glm_model.cpp:627` (`give_way`).
- `include/saguaro/config/tuning_table_generated.hpp:96` (`kGiveWayOrder`: rank 5 `expert_ram_tier`,
  rank 7 `expert_vram_cache`).
- `runtime/experts`: `residency.hpp` (the policy), `ram_store.hpp` (the store), `file_tier.hpp` (the
  cache), `ram_refill.hpp` (the quiet point's way back), `ram_budget.hpp` (the clamp rule).