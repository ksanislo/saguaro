# REPORT-k4-glm-hip-start — GLM Maya-L's HIP expert-pool start: the zeroing fill is waited out and its refusal attributed at the granule

Branch `saguaro/q1-k4-glm-hip-start`. Plan: `PLAN-k4-glm-hip-start.md`. One commit: the fix
(`39412f6f4`). No GPU and no servers were used; every check run is on this host (mangonel, no CUDA/HIP
device, no ROCm) and is listed at the bottom. The mortar repro and the 10-clean-starts proof are the
manager's — the steps are in section 5.

## 1. The failure the plan records

`./saguaro.sh` with the stock beta config `saguaro-l-hip.json` on mortar's RX 9070 XT (gfx1201) dies
~2 of 3 times: the engine log ends with `hipMemMap refused: hip 700 (illegal memory access)` while
setting up the elastic **expert pool**, and `dmesg` carries amdgpu page faults. Seen 12-05 and before
(12-03, 12-04 22:32 — "old bug"). The WIP branch `saguaro/glm-hip-start` carries one commit
(`68e076fc6`, an Opus agent stopped mid-repro) whose only content is two `// DEBUG-TEMP` probes in
`src/core/glm_multi.cu`; that commit is **not** on this branch (merge-base `710164259`), so nothing here
conflicts with it. Its build/config live at `~/scratch/glmhip` on mortar.

`hip 700` is `hipErrorIllegalAddress` — the **sticky** code a ROCm context carries after a GPU-side
illegal access. `hipMemMap` is a host-side driver call; it cannot fault on its own. So the 700 at
`hipMemMap` is the context already poisoned by an earlier GPU access, and the first VMM call that checks
reports it — **away from the access that faulted**. That is why the plan's repro asks for `dmesg`
addresses: the fault and the 700 are two ends of one event, and only the dmesg address names the caller.

## 2. What the code reading found

The GLM HIP VMM path (`src/core/glm_multi.cu`, the `MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM` block) was read
against every card-proven sibling, and the whole load order was traced for GPU activity:

- **Every VMM shape GLM uses already has a card-proven precedent on this card family.** One
  `hipMemCreate`/`hipMemMap` per granule at its own offset with the handle **kept** until give-back is
  QFN's `VmmRange` shape (`engines/qfn/src/core/vmm.cpp:385-415`, `commit_run`'s run grant); the
  prefix-first grant from the reservation's base where a grow extends the backed prefix is hy4's G16
  (`src/hy4/hy4_model.cu:4525-4609`); the reservation at alignment 0 and the per-granule unmap are
  ik2's card-batch-6 shape (`src/ik2/ik2_vmm.hpp`). No shape-level defect was found: the grants name
  only mapped VA, the memsets name only granted VA, and layer 0 of the pool (`from_base`) grows the
  prefix grant one granule at a time exactly as hy4's layer-0 rows do.

- **The only device-side memory activity during expert-pool setup is the per-granule zeroing fill.**
  `el_pool_alloc` → `ElPool::grow` (`glm_multi.cu:436-457`) → `vmm_back` (`glm_multi.cu:225`) maps each
  granule, grants it, then `hipMemset`s it (`glm_multi.cu:322`). Everything else in the load before the
  pool is host-side dequant plus `cudaMemcpy` (SDMA, which cannot raise the UTCL2/TCP shader fault the
  plan's dmesg rows carry) or `memset`/`reset_kernel` over plain `cudaMalloc`/`cudaHostAlloc` memory
  (`F->arena`, the KV `map_arena`, the routing ring) — none of it names VMM VA. The elastic state's own
  fixed part is zeroed the same way inside `vmm_back`, and `kv_stream_make`'s `cudaDeviceSynchronize`
  (`glm_model.cu:1053`) already waits out the el_create fills when `--kv-streaming` is on.

- **The zeroing is the HIP-only addition, and it is the unproven part.** The CUDA branch of `vmm_back`
  (`glm_multi.cu:118-141`) does **no** memset at all — create/map/access and return — and the CUDA
  elastic runs (the 4x T4 box, Maya-L since 1.2.5) are clean. hy4's per-grow memset is card-proven at
  grow scale (MBs); GLM's is the first run of *bulk* zeroing on this card: `el_create` backs the whole
  fixed part (~2.5-3 GB for Maya-L's indexer rings at a 32K context) in one `vmm_back` call, and the
  pool backs thousands of 2 MiB granules, each with its own fill. The CHANGELOG is explicit that GLM's
  HIP elastic has never been card-run ("the card runs are owed", G20/G21 entries), so this is the first
  time this card has exercised GLM's fills at all.

- **The fault signature fits a fill whose ordering the driver does not guarantee.** The intermittency
  (~1 start in 3 clean), the sticky 700 surfacing at a later `hipMemMap`, and the dmesg page fault are
  all consistent with: a zeroing fill runs, the driver processes its page fault late (or the fill is
  still in flight when the next granule's create/map/grant re-walks the page tables — for pool layer 0
  each grant re-grants the whole backed prefix, mappings the previous fill just wrote), the context is
  poisoned, and the next VMM call that checks reports 700. The WIP agent's second probe — a
  `hipDeviceSynchronize` after the memset, printing on failure — was aimed at exactly this
  fill/sync interaction; the agent stopped before recording its result.

This host has no ROCm and no card, so the fault could not be reproduced here; the diagnosis above is
from the code and the plan's recorded evidence, and the fix below is built to be correct under either
reading (a late-processed fill fault, or a fill racing the next call) and to **name the caller** under
both, so the manager's mortar repro is decisive either way.

## 3. The fix (`39412f6f4`, `src/core/glm_multi.cu`)

Two changes, both inside the HIP-only VMM block; the CUDA branch is byte-for-byte unchanged.

**a. The zeroing fill is waited out and its refusal attributed at the granule** (`vmm_back`,
`glm_multi.cu:329-343`). After the `hipMemset` that zeroes a granule's span, `vmm_back` now calls
`hipDeviceSynchronize()`; if that fails, the failure is this granule's own — `hip_why` names the call
(`hipDeviceSynchronize after the zeroing fill`), the hip code, the byte count and the offset, the
granule is rolled back (its mapping unmapped, its handle released, `hs` left honest) and the grow stops.
So a fill that faults ends the grow **where the fault is**, with the offset that maps to a dmesg
address, instead of poisoning the context and surfacing as a 700 at some later, unrelated `hipMemMap`.
Where `hipMemset` already blocks (the house rule, hy4's proven behaviour) the sync is a no-op wait on an
idle device — one per granule, in the same order as the grant and the memset around it. This is the WIP
`68e076fc6` probe's sync, shipped as the guard rather than a print.

**b. `SAGUARO_GLM_VMM_DEBUG` says every reservation's base and size as it is taken** (`vmm_reserve`,
`glm_multi.cu:196-199`, `217-219`). One stderr line per `hipMemAddressReserve`:
`glm elastic: HIP<dev>: reservation of <N> MiB at <base> (SAGUARO_GLM_VMM_DEBUG)`. A dmesg amdgpu fault
names the address it faulted on; with these lines the address maps onto the reservation that owns it
(the elastic state's, the expert pool's) and onto the granule the engine log's refusal lines name by
offset. This is the WIP probe's first line, shipped as the permanent diagnostic. The env name is the WIP
probe's, so the manager's existing muscle memory carries over.

**What the fix does and does not claim.** Under the race/late-fault reading (section 2, last bullet) the
sync closes the ordering gap: no fill is still in flight when the next granule's create/map/grant runs,
and a fill that faults is caught at its own granule. Under any other reading (a driver fault in the fill
itself, a grant the driver accepts but does not apply) the fix does not pretend to cure it — but it
converts the silent, misattributed 700 into a refusal that names the faulting call, code and offset,
with the reservation lines to map the address. Either way the next mortar repro is decisive.

**Left alone, deliberately.** The redundant second zero of the fixed part (`el_create`'s
`cudaMemset((void*) e->base, 0, fixed)`, `glm_multi.cu:803`, after `vmm_back` already zeroed and now
synced the same range) is a load-time nit, not the bug; it re-zeros a provably clean range and cannot
fault. Removing it is a follow-up, not part of this fix.

## 4. Checks run on this host (no GPU)

| check | result |
|---|---|
| CUDA GLM build — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, target `maya` (→ `saguaro-glm`), `nice -n 19` | **built**, `scratch/build-k4-cuda/saguaro-glm` (97 MB), 0 errors; the 3 warnings are `src/program/generate.cpp`'s, pre-existing, none in `glm_multi.cu` |
| `glm_multi.cu` (the changed file) in that build | compiles + links clean, no warnings (`[11/22]`, `libmaya_engine.a`) |
| HIP block vs a stub `hip/hip_runtime.h` (the G16/G20 precedent — no ROCm here) | `g++ -std=c++20 -fsyntax-only -Wall -Wextra` **rc=0**, no warnings; the block extracted verbatim (`scratch/k4-hipstub/`), changes confirmed present in it |
| `tools/check_hip_compat.py` | **pass** ("every CUDA name and header the HIP build compiles has a mapping, no inline PTX, and no void\* arithmetic"); its one `SyntaxWarning` pre-exists at HEAD |
| `tools/check_pre75.py` | **pass** (165 Pascal-tier sources, rc=0) |
| `tests/glm_memory_test.cpp` (the GLM memory policy / `glm_hip_alloc_step` arithmetic — the granule rule `vmm_granule` uses) | **passed** ("GLM memory policy checks passed (CPU only)"), compiled standalone against `include/` |

The gfx1201 HIP compile and every device run stay the manager's — this host has no ROCm and no card.

## 5. The mortar repro and the 10-clean-starts proof (the manager's)

Mortar rules from the plan: stop production (`sudo -n systemctl stop saguaro`) before GPU use and
`start` after; a `CLAIM` line in `/tmp/gpu-status`; port 8096; never modify `/opt/llm/saguaro`; task k3
may hold the GPU — take turns.

1. **Build** `saguaro-glm` for HIP on mortar from this branch (`39412f6f4`) into the existing
   `~/scratch/glmhip` build (the WIP build dir), keeping `~/scratch/glmhip/glm.json` (or the stock
   `saguaro-l-hip.json`). The HIP compile is the first real gfx1201 pass of the changed block.
2. **Repro / attribute.** Start with `SAGUARO_GLM_VMM_DEBUG=1` and `AMD_LOG_LEVEL=info` (the plan's
   repro knobs), capture the engine log and `dmesg`. On a clean start the reservation lines name the
   elastic state's and the pool's bases. On a failure: the dmesg fault address maps onto one of those
   reservations, and the engine log now carries either `hipDeviceSynchronize after the zeroing fill
   refused: hip N (...) , <KiB> at <off>` — the faulting granule, named — or the refusal moved to the
   fill that actually faulted. That pair (reservation base + faulting offset) is what the 12-05 log
   lacked.
3. **Prove.** 10 consecutive clean starts, each followed by a short answer (the plan's bar), on the
   stock config. Record each start's reservation lines and the answer. If any start fails, capture its
   log + dmesg per step 2 before restarting.
4. **Pass criterion:** 10/10 clean starts with a short answer each, no `hip 700`, no new dmesg fault.

## 6. Open questions and follow-ups (if the 10 starts do not all pass)

Ranked, with the concrete next step each:

1. **The prefix grant's scale.** `el_create` backs the whole fixed part in one `vmm_back` call and
   grants `[base, fixed)` in a single `hipMemSetAccess` — up to ~1500 mappings in one grant, larger than
   any grant this card has proven (hy4's G16 grants covered 1-4 mappings; QFN's `commit_run` covers a
   run). If the repro's faulting offset lands inside the fixed part and the refusal is the *grant* or
   the *fill of a high granule*, the follow-up is to back the fixed part in chunks (each chunk's grant
   covering a hy4-scale prefix) rather than one giant grant.
2. **The bulk fills themselves.** The fixed part's ~3 GB `hipMemset` is the largest single fill any
   engine does on this card (hy4's are MB-scale). If the faulting offset is in the fixed part and the
   sync guard catches it there, the fill size is implicated; the follow-up is to zero the fixed part in
   bounded spans (the same chunking as 1) so no single fill kernel walks gigabytes.
3. **A grant the driver accepts but does not apply.** If the sync guard attributes a fault to a fill
   whose granule was just granted (the grant returned `hipSuccess`, the fill still faulted), the grant
   is not taking effect on this driver for that range; the follow-up is to re-verify the grant form
   against ik2's per-unit `hipMemSetAccess` (grant the granule's own span, not a prefix) for the pool,
   the shape ik2's card rows proved.
4. **Not GLM's VMM at all.** If the dmesg fault address maps onto *no* reservation (the
   `SAGUARO_GLM_VMM_DEBUG` lines cover every reservation the engine takes), the faulting access is
   outside the elastic path — most likely a host-mapped buffer writer, the P125z class
   (`REPORT-p125z-qfn-hip-fault.md`'s ranked candidates); that report's writer list and the
   `SAGUARO_DEBUG_VA` pin/unpin lines are the next instrument, not this one.

## 7. Files touched

- `src/core/glm_multi.cu` — the fix (commit `39412f6f4`): `vmm_debug` + the reservation line in
  `vmm_reserve`; the post-zeroing `hipDeviceSynchronize` guard in `vmm_back`. HIP-only block; the CUDA
  branch is unchanged.
- `REPORT-k4-glm-hip-start.md` — this report (force-added past the ambient `REPORT-*.md` exclude, the
  house way).

No file outside the worktree was read or written; `serve/qfn_engine.py` is untouched; no attribution
trailers on either commit.