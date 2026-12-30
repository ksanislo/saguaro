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

## Step 2 - what lacks goes into runtime/mem once (commit c1046c210c)

`saguaro::mem::VmmRange` (runtime/mem/include/saguaro/mem/vmm_range.hpp, 192 lines, + runtime/mem/src/vmm_range.cpp,
210 lines): the prefix-commit address range over the Backend's VMM family - the layer ik2_vmm.hpp's Range was,
over the family MANAGER RULING 12-21 Q3 names as the one source. The shape the card rows proved is kept as is:

- ONE physical allocation per unit (the caller's figure - the K / V chunk, 64 MiB for the pools - rounded to the
  sizing's rounding, lcm-pinned to the granule), mapped whole at its own offset; the handle KEPT until the
  give-back (the ConvArena's shape, the one the runtime's cards proved - ik2 released it at the map, and the fake's
  resolve and every engine read beside a commit need the chunk standing); unmapped and released whole, so the
  driver's memory returns with the allocation (HIP's "takes no physical memory back while the engine runs" stays
  true: on ROCm one mapping IS one allocation, the batch 6's C).
- commit: create -> map whole, the handle kept, one grant over the fresh span - one family call per device that
  may reach the range (CUDA: this GPU and every GPU that can reach it via cudaDeviceCanAccessPeer, as cudaMalloc's
  memory with peer access on; HIP: this device's alone, ik2's HIP branch's shape; the mm3 rewiring's shape
  692a2632f0, the same access state at the end). Failure unmaps this call's units and says why, and `mapped` stays
  honest at a unit line even when a rollback's unmap is refused (ik2's HIP branch's honesty - the CUDA branch's
  `mapped = from` lost the stuck units from the books and could hand a mapped chunk out as free).
- shrink: whole-unit give-backs top-down, a refusal stopping the walk with the stuck unit mapped and counted;
  `vmm_units_returned()` counts the whole units given back (the KVVRAM line's proof in numbers).
- open refuses with the family's word; `round_unit` is the sizing's rounding; `ptr` is the base, the graphs hold it.

The sizing helper `vmm_sizing` (gran = the family's granule, the CUDA minimum / the HIP G15 floor - the safe
figure where the drivers differ; rounding = the recommended where usable, else the minimum - the rec-if-usable
rule the merge review 11-29's NIT put on both branches) needs one additive family virtual:
`Backend::vmm_granularity_recommended` (backend.hpp, the default refusing like the rest of the family;
CudaBackend's CUDA branch the CU_MEM_ALLOC_GRANULARITY_RECOMMENDED query, its HIP branch
hipMemAllocationGranularityRecommended, the stub refusing). This is the engine's granule_rounding figure, one
home. `vmm_api_name()` is the build's name for the family (the engine's fallback line).

The test (runtime/mem/tests/vmm_range_test.cpp, 452 lines, ctest `vmm_range_test`): 99 checks over gpu::fake the
conv_arena_test way (CudaBackend over the fake's compat shim + a FlakyBackend for the refusal paths): the sizing's
rec-if-usable rule (a SizingBackend where the figures are the test's), open's refusals and unit/cap lines and
grant list, commit's unit lines / idempotence / clamp / the bytes standing behind the prefix, the rollback against
a refused create / map / grant (the earlier commit stands), the full card (the fake refusing a create past its
VRAM, the refusal leaving the books whole), shrink's whole-unit give-back and the units-return count, shrink's
refusal honesty and its retry, the engine's K / V lockstep (commit_all, the give-back's refusal repaired by the
commit-back-to-still, the count floored at what every range fully maps), and the expert pool's whole-cap open with
its tail's give / take-back, the move leaving the source at nothing. 99 checks OK; conv_arena_test 228 OK and
device_arena_test 212865 OK beside it (the family's addition touches their backend).

## Step 3 - the engine uses it; src/ik2/ik2_vmm.hpp deleted in the same commit (commit 74b215c008)

src/ik2/ik2_main.cu's rewiring (47 insertions, 30 deletions):

- the engine seats `saguaro::mem::make_cuda_backend()` once (`vmm_backend()`, the ds4 el_open seat's shape -
  ds4_model.cu:1282's mem_real_backend; leaked, never destroyed, the ranges' windows can outlive their callers'
  scope);
- `KvVma`'s k/v and `ExpertCache::Pool`'s resv are `saguaro::mem::VmmRange` now; `pool_vmm_open` and the load's
  per-visit open pass the seated backend;
- the `g_kv_vmm` yes/no reads `vmm_sizing`'s gran, the chunk's rows read its rounding (the engine's
  granule_rounding figure, one home in the runtime), the fallback line reads `vmm_api_name()`, the KVVRAM line
  reads `vmm_units_returned()`;
- the three shrink call sites take the range's err string instead of the driver's int code - the `(code %d)`
  prints (kv_give_back's refusal count, kv_take's pool refusal, hosted_give's pool refusal) carry the word; on
  HIP the driver's own code rides the backend's refusal line (hip_why), batch 6's A/B stays true;
- `kv_grow`'s roll_back, `kv_give_back`'s repair and the pools' give/take are unchanged in shape: commit is
  idempotent from its own mapped, the repair commits back to still, the count floors at least.

HIP's "takes no physical memory back while the engine runs" stays true: the ranges ride the backend's HIP branch -
one allocation per unit mapped whole at its own offset, unmapped and released whole - and the re-reserve-at-
alignment-0 retry ik2's HIP branch ran is subsumed: the backend's HIP reservations are always at alignment 0, the
shape QFN has always asked and the retry ended at.

CMake: saguaro-ik2 compiles runtime/mem/src/backend_cuda.cpp + runtime/mem/src/vmm_range.cpp beside its own
sources (maya-ds4's shape; ik2_engine copies the sources below), its include carries runtime/mem/include and the
GPU includes; its HIP probe's verdict (IK2_HIP_HAS_VMM, unchanged) now defines SAGUARO_MEM_HIP_VMM - the one
guard of backend_cuda.cpp's hipMem* branch - in place of the engine's own SAGUARO_IK2_HIP_VMM, and saguaro-model
carries the same verdict from maya-ds4's probe (_ds4_hip_vmm) so the model host's own backend_cuda.cpp object -
the one that answers the link first - carries the family too: ds4's ConvArena and ik2's VmmRange alike, the stub
refusing where this ROCm ships no hipMem* and the engines keeping their plain allocations as before.

The comments citing ik2_vmm.hpp as precedent (ik2_kernels.cuh, ik2_plan.hpp, hy4_model.cu's G12/G15 rows,
glm_memory.hpp's grant split, vmm_remap_bench.cu) point at the runtime's home now.

## Step 4 - the gates (all CPU-only: no card run, no model start, no nvidia-smi / rocm-smi)

- Full ctest, scratch/build-cpu (Release, CUDA_VISIBLE_DEVICES=): 297/297, 100% (scratch/vmm145/ctest2.log).
  The first pass's 12 Not Run are the EXCLUDE_FROM_ALL targets the standing pattern builds by name
  (ds4_engram_reader_test ... granule_arena_lock_test); built by name and re-run, all pass. This branch's:
  vmm_range_test #118 Passed, conv_arena_test #117, device_arena_test #127.
- serve.test_ik2_host (`/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ik2_host`): 13 tests, OK
  (scratch/vmm145/serve-test-ik2-host.log).
- CUDA build, scratch/build-cuda (nvcc 13.1, arch 75, SAGUARO_HOST_IK2=ON, -j6 nice): saguaro-ik2 rc 0 and
  ik2_engine rc 0 (step 3), saguaro-model rc 0 (step 4). Every warning pre-existing: saguaro-ik2's are the
  policy report's seven #177-D in ik2_main.cu (line-shifted by the include) plus ik2_kernels.cu's four;
  ik2_engine's and saguaro-model's ik2_main.cu warnings are those seven plus the hosted #128-D unreachable loop
  (:14388); saguaro-model's exl3.cu / glm_fast.cu / glm_ffn.cu / weights.cpp warnings are the ds4-elastic-arena
  build's own, in files this branch does not touch. Link checked by symbol: saguaro-model carries exactly one
  `T saguaro::mem::make_cuda_backend()` (its own object answers the link first, the archive's
  backend_cuda.cpp.o not pulled), 10 VmmRange symbols and 61 ik2::host symbols; saguaro-ik2 standalone: 12
  VmmRange symbols, one make_cuda_backend; libik2_engine.a carries ik2_main.cu.o + backend_cuda.cpp.o +
  vmm_range.cpp.o.
- HIP syntax: one fresh configure of tools/hip_syntax_check.py (--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201; the 759-entry database at
  scratch/hip-syntax/configure/compile_commands.json), its sweep stopped after the configure - the integration
  runs that once. The branch's changed sources run through the database's own entries with the tool's
  -fsyntax-only conversion (scratch/hip_changed.py, the sweep's own entry_command shape): 10/10 rc 0
  (scratch/vmm145/hip-changed.log) - ik2_main.cu x2 (saguaro-ik2, ik2_engine), backend_cuda.cpp x5 (maya-ds4,
  saguaro-ik2, ik2_engine, saguaro-model, hy4_host_check), vmm_range.cpp x2 (saguaro-ik2, ik2_engine),
  hy4_model.cu x1 (maya-hy4). Six of the ten entries carry SAGUARO_MEM_HIP_VMM, so the hipMem* branch is actually
  compiled under clang++ gfx1201; the seventh (hy4_host_check) never defined the probe - pre-existing - and
  compiles clean on the non-HIP path.
  - No HIP part, no database entry, say so: runtime/mem/tests/vmm_range_test.cpp (CPU-only, gpu::fake),
    tools/bench/vmm_remap_bench.cu (bench tool, not in the HIP build), CMakeLists.txt (host-side). Headers have
    no entry of their own and are read through the entries above: runtime/mem/include/saguaro/mem/vmm_range.hpp,
    backend.hpp, src/ik2/ik2_kernels.cuh, src/ik2/ik2_plan.hpp, src/core/glm_memory.hpp (the last four
    comment-only on this branch; vmm_range.hpp and backend.hpp compile through the entries that include them).
- tools/check_env_ban.py: rc 0 (3173 reads, all in the allowlist, 2330 pairs).
- tools/names_check.py --check: rc 0 (2471 names / 4035 sites, all classified; no unclassified occurrence, no
  stale row, no stale ledger).

## Lines DELETED / Lines MOVED

- DELETED: src/ik2/ik2_vmm.hpp, 545 lines (the CUDA driver-entry branch :40-316, the HIP hipMem* branch
  :318-517, the refusing stub :519-543), in the same commit the engine takes the runtime's range. Step 3's
  diffstat: 8 files, 96 insertions, 596 deletions.
- MOVED: the driver calls were never ik2_vmm.hpp's own - they were the family's (backend_cuda.cpp) all along;
  what moves is the range layer's mechanics, which now live in runtime/mem once: vmm_range.hpp 192 +
  vmm_range.cpp 210 = 402 lines, plus the 54 the family needed to serve them (backend.hpp +15 net,
  backend_cuda.cpp +39) and the 452-line test. The engine's own file trades 30 lines of range mechanics for 47
  lines of calls; CMake +26/-6; the comment rewirings (glm_memory.hpp, hy4_model.cu, ik2_kernels.cuh,
  ik2_plan.hpp, vmm_remap_bench.cu) +23/-15.
- Branch total: step 1 +75 (the table), step 2 +929/-4, step 3 +96/-596.

## Card runs owed (the manager's; none here - no GPU, no model start)

1. T4 sm_75 (CUDA): the ik2 engine with elastic K/V - the KVVRAM stats line's units_returned() rises across a
   give-back and free VRAM actually returns (whole-unit unmaps release the allocations); the refusal path prints
   the word, not a bare code (shrink a range a live conversation holds: the refusal's text, `mapped` honest at
   the unit line); the give/take cycle with DEPTH zeroing intact (the engine's memset zeroes the fresh span
   after commit); kv_grow's roll_back on a refused commit leaves the earlier commit standing.
2. RX 9070 XT gfx1201 (HIP): the engine rides the backend's HIP branch - one allocation per unit mapped whole;
   "takes no physical memory back while the engine runs" still true and the KVVRAM line still prints; the
   refusal's driver code rides hip_why (batch 6's A/B); the re-reserve retry is gone - confirm the fresh-range
   SetAccess never needs it (the family reserves at alignment 0); a build whose ROCm ships no hipMem* - the stub
   refuses and the engine keeps plain allocations, the one fallback line at the load.
3. Model-host path (either card): saguaro-model with SAGUARO_HOST_IK2=ON loads the ik2 family (61 ik2::host
   symbols, one make_cuda_backend - no duplicate symbol at runtime); ds4's ConvArena and ik2's VmmRange coexist
   in one binary.
4. The 759-entry HIP sweep: the integration runs it once; the changed files are clean through their own entries
   (above), the sweep is the whole tree's verdict.

## Open questions

- On CUDA the engine's three refusal prints used to carry the CUresult int; they carry the family's word now,
  and the family's CUDA refusals map every CUresult to the BackendError enum (backend_cuda.cpp's from_cu) - the
  raw int rides only the HIP branch (hip_why). The word is what the refusal's honesty needs and what the card
  rows proved, but if the manager wants the int back on CUDA the fix is one place in the family (a from_cu that
  carries the code, mirroring hip_why), not the engine. Not done here: the plan's steps are done and the change
  belongs to the family's owner's review.
- vmm_granularity_recommended's default refuses: a future backend wanting the rec-if-usable rule overrides it
  (CudaBackend's two branches do). The engine never asks the family for the recommended directly - only
  vmm_sizing does - so a backend that forgets the override degrades to the minimum, the safe figure.
- Nothing else: no BLOCKED.md, no deferred step.