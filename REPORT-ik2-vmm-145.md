# REPORT-ik2-vmm-145 - src/ik2/ik2_vmm.hpp deleted, the elastic ranges ride runtime/mem

Base 7ea5d1f9e4 (saguaro/q1-ik2-policy-145 merged). One commit per step; no push. No card run, no model
start, no nvidia-smi / rocm-smi load: every gate here is CPU-only, and the card runs are listed for the
manager at the end.

## Step 1 - the table: each function of ik2_vmm.hpp, its callers, the runtime/mem part that does it, what that part lacks

ik2_vmm.hpp is 545 lines in three build branches: the CUDA driver-entry branch (:40-316), the HIP
hipMem* branch behind SAGUARO_IK2_HIP_VMM (:318-517), and the refusing stub for a HIP build whose ROCm
ships no hipMem* (:519-543). Its only includer is src/ik2/ik2_main.cu:40; every use is in that one file.

### The callers, in one place first

| Use | ik2_main.cu | what it drives |
|---|---|---|
| the K/V ranges of the full visits | :694-697 (KvVma, g_kvvma) | one Range per K and per V of every full visit, the ceiling's address range, chunks behind the committed positions |
| the load's sizing + open | :13076 granule(), :13097 api_name(), :13675 granule_rounding(), :13679-13696 open / commit / close / ptr() | g_kv_vmm's yes/no, the chunk's rows (g_kv_rpc / g_kv_chunk_b), the per-visit open + the start step's commit, the fallback line's name |
| kv_grow | :872-878 commit / shrink (the retry's rollback), :947-948 ptr() | commit the chunks the request reaches; on refusal roll back to `old`; zero the fresh span (the engine's memset, not the range's) |
| kv_give_back | :2384-2394 shrink / commit (the repair), :2387 / :2400 mapped | the give-back's whole-unit unmaps and the refusal repair (the ranges that lost the race commit back up) |
| the expert pools | :1515-1522 pool_vmm_open, :1648-1659 / :1810-1827 (init / init_packed), kv_take :2450 / :2474 / :2484 / :2500 / :2577-2591, the give-way fallback :14772-14786, hosted_give :18331-18388, hosted_take :18413-18467 | one Range per pool (64 MiB units, the whole cap committed at the load), the tail's give-back when a conversation grows (kv_take), the host's give / take, the re-init's close |
| the stats line | :16141-16150 (KVVRAM) | k.dev, units_returned() |

### The table

"Runtime/mem part" is the part that does the job today (the plan's references: conv_arena.hpp,
device_arena.hpp, vmm_step.hpp, backend_cuda.cpp, and the ds4-elastic-arena-145 merge 853c20868b);
"what it lacks" is what step 2 puts into runtime/mem once.

| ik2_vmm.hpp function (lines) | what it does | its callers | the runtime/mem part that does it | what that part lacks |
|---|---|---|---|---|
| `units_returned()` (:35-38) | the process-global count of whole units given back (the KVVRAM line's proof in numbers) | :16149 | nothing - no counter exists in runtime/mem | a process-global unit-return count beside the range that gives units back (step 2: vmm_range's) |
| CUDA `Api` / `entry()` / `api()` (:42-84) | the driver's VMM entry points resolved by name (cuMemAddressReserve & co., no libcuda link) | every CUDA Range method | Backend's VMM family - CudaBackend's CUDA branch (backend_cuda.cpp:41-163): the same entry-point query, the same list, plus vmm_supported / vmm_granularity | nothing - this is the family's job (MANAGER RULING 12-21 Q3: mem/ owns VMM, one source) |
| CUDA `prop_of` (:88-94) | the pinned device allocation prop | granule / open / commit | backend_cuda.cpp's vmm_prop (:79-85) | nothing |
| CUDA `granule(dev)` (:97-108) | the device's MINIMUM granularity; 0 when the card or the API is absent | :13076 (g_kv_vmm's yes/no) | Backend::vmm_supported + vmm_granularity (CUDA: the driver's MINIMUM - backend_cuda.cpp:92-115) | nothing (the family answers the same question; 0 = no VMM either way) |
| CUDA `access_list(dev)` (:111-129) | this GPU and every GPU that can reach it, RW (as cudaMalloc's memory with peer access on) | Range::open (:206), used by commit's one grant call | backend_cuda.cpp's vmm_set_access (:156-163) - but it names ONE device per call | the peer list: no family call enumerates peers. Step 2: the range keeps the access devices (open asks cudaDeviceCanAccessPeer on CUDA; HIP's grant stays this device's alone, as ik2's HIP branch ran) and commit grants once per device - the mm3 rewiring's shape (692a2632f0: "one family call per GPU ... the same access state at the end") |
| CUDA `granule_rounding(dev)` (:136-147) | the RECOMMENDED granularity where usable (>= the minimum, a power of two), else the minimum - the reservation's alignment and the chunk's rounding | :13675 (the chunk's rows), Range::open (:175-183) | Backend::vmm_granularity answers the MINIMUM only (CUDA branch :103-115); the HIP branch's hip_granule (:184-206) folds the recommended in but is not queryable as "the recommended" | the recommended figure is not a family call. Step 2: one additive virtual (vmm_granularity_recommended, the default refusing like the rest of the family) + the sizing helper that applies the rec-if-usable-else-minimum rule once |
| CUDA `Range` (:149-316): ptr / round_unit / open / commit / shrink / close | the range itself: the ceiling's VA reserved once, ONE allocation per unit mapped whole behind the committed prefix, whole-unit give-backs, the base never moving | every row of the callers table | nothing - this layer does not exist. ConvArena (conv_arena.hpp) is a different shape (a shared granule pool, per-conversation Buf geometry, zeroing on grow, Ledger tagging); DeviceArena (device_arena.hpp) is a per-claim arena (see the verdict below) | the whole layer: open (reserve + the unit/align rounding + the access list), commit (create -> map whole -> release the handle at the map, one grant over the fresh span, the failure's rollback to the unit line, `mapped` honest on it), shrink (whole-unit unmaps top-down, a refusal stopping the walk with `mapped` honest), close, round_unit, ptr. Step 2 adds it over the family (VmmRange) |
| HIP `api_name` / `prop_of` / `granule` / `granule_rounding` / `err_str` (:320-356) | the HIP branch's counterparts (granule = the raw MINIMUM here; err_str = hipGetErrorString) | :13097, the HIP Range | the family's HIP branch (backend_cuda.cpp:165-367): hip_granule already carries hy4's G15 floor over the minimum and the recommended-when-usable rule (vmm_step.hpp's hip_alloc_step :27-31); the refusals already print in the driver's own words (hip_why :174-180) | api_name (a build-macro string); err_str dies with the family (the backend's refusal lines carry the code - batch 6's A/B stays true through the backend) |
| HIP `Range` (:365-517): open / commit / shrink / close / reserve_span / map_units | the same range on hipMem*: unit = the caller's figure rounded to the recommended (lcm-pinned to the minimum), the reservation at that alignment, one allocation per unit at its own offset, one SetAccess per commit run, the fresh-range SetAccess retry re-reserving at alignment 0, whole-unit give-backs | the same callers (the AMD half) | the family's HIP branch: vmm_reserve always reserves at alignment 0 (backend_cuda.cpp:321-334 - "the proven shape, whatever the granule"), hip_create / hip_map / hip_unmap one allocation per granule at its own offset (:255-305, "on ROCm one mapping IS one allocation - ik2's batch 6 rule"), hip_grant carries G16 prefix-first with the run's span as the retry and the form a driver takes remembered per process (:210-254) | the range layer (as CUDA). The re-reserve retry is subsumed: the family's reservations are always at alignment 0, the shape ik2's retry ends at. HIP's "takes no physical memory back while the engine runs" stays true: one allocation per unit, unmapped whole, the mapping holding the memory - the backend's shape is exactly the one the 11-29 card batch proved, and give-backs return physical VRAM in whole allocations as before |
| the stub `Range` (:519-543) | a HIP build without hipMem*: open/commit refuse with a message, shrink is a no-op, ptr is null, granule 0 | the same callers (the AMD fallback) | the family's refusing stub branch (backend_cuda.cpp:368-412): every call refuses, vmm_granularity answers 0 | nothing - the engine's fallback (plain allocation, the one line at the load) rides the refusal exactly as today |

### The verdict the plan asks for: is DeviceArena the right one here?

No - and the check is what decides it (device_arena.hpp:1-83, device_arena.cpp:37-95):

1. Its vmm shape forces the granule to the driver's granularity outright (device_arena.cpp:78-81:
   "The driver's granularity is the chunk's size"). ik2's proven card shape is ONE 64 MiB allocation per
   unit - the card review 11-28's fee note (ik2_vmm.hpp:212-213: "one allocation a UNIT, not the
   per-granule hundreds that row cost"). Backing ik2's ranges with 2 MiB chunks would undo that fix:
   a 1 GiB commit would be 512 create+map pairs instead of 16.
2. It is a per-claim arena with sub-allocation, a Broker give-way ask, a Ledger and the step's fence
   (release-waiting-for-step-end). ik2's ranges are prefix-commit address ranges: commit(bytes) /
   shrink(bytes) between requests, a base pointer the graphs hold, no sub-allocation, no Broker, no
   Ledger, no fence. Wiring ik2 onto DeviceArena would make its first user carry machinery it never
   touches, and ik2's arithmetic (KvFreeChunks, the unit lines the give/take print) is built on the
   unit-commit shape, not on granule indices.
3. Its ops (DeviceArenaOps, device_arena_backend.cpp) are a second raw-call path for the driver's VMM
   (its own cuMem*/hipMem* code) beside the Backend family that MANAGER RULING 12-21 Q3 names as the
   one source - the same duplication ds4-elastic-arena-145 step 2 removed from ds4's side.

ConvArena is checked the same way and is also not the shape: its granules come from a shared per-device
idle list (a conversation's grow takes handles, not fresh ones), its Buf geometry is rows-per-ratio with
zeroing on grow and Ledger tagging (ik2's engine memsets at the commit itself and keeps no Ledger), and
its release returns granules to the pool rather than giving VRAM back to the driver.

What lacks is therefore the range layer itself, and step 2 puts it in runtime/mem once:
`saguaro/mem/vmm_range.hpp` + `runtime/mem/src/vmm_range.cpp` - VmmRange over the Backend's VMM family
(the ds4-elastic-arena-145 seat shape: the engine seats make_cuda_backend() once, as src/ds4's engine
seats it at el_open, ds4_model.cu:1282), the sizing helper (gran / rounding), the units-return count,
and the one additive family virtual the rounding needs (vmm_granularity_recommended, the default
refusing like the rest of the family). Its tests run over gpu::fake the conv_arena_test way (CudaBackend
over the fake's compat shim, a FlakyBackend for the refusal paths).

(Sketch of the steps that follow; the results land in the final sections below.)