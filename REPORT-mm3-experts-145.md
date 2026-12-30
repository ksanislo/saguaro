# REPORT-mm3-experts-145 - MiniMax's experts, CPU lane and card-to-card copies onto the shared parts

Three commits on `saguaro/q1-mm3-experts-145` (base `aaf2475337`, ds4-tiers-145), then the gates and this report.
No GPU of any kind was used: no engine was run, no card binary was run, no `nvidia-smi` was read - every build,
compile and test below ran on the host. The map's projection for its step 2 was -1,229 lines (22,446 -> 17,431 in
the host's inputs); this session moved the machinery into the shared parts and deleted what could be deleted safely,
and states the exact dependency of what could not (the plan's escape hatch).

## The commits

| commit | what moved | src/mm3 lines |
|---|---|---|
| `1ec3d591fa` step 1 | the family links saguaro_experts_residency / saguaro_experts_tier; the engine's Mover over the nine-piece blobs (Mm3Mover) rides experts::Residency - ctx_take is the policy's coldest-first give_up measured against the regions' actual mapped bytes, ctx_give's take-backs re-seed it; pick_cold is gone (src/mm3/mm3_take.hpp deleted, its host_kv_fault check moved to mm3_model.hpp); the slot tables are a new pure header src/mm3/mm3_pool.hpp; the table is seeded at the load's end (place_at_load) and fed at the three sites prof is counted (note_routing); ctx_give's inner copy and the Mover's upload share one copy (Impl::region_append); mm3_spec_test's give-way/take-back test re-pointed to give_up / take_back | 26,337 -> 26,474 (wiring; the deletions land in the steps after) |
| `692a2632f0` step 2 | the elastic ranges' (Layer::resv, Context::icv, Dev::kgr) virtual memory rides the runtime's Backend: mm3_vmm.hpp's driver-entry block (Api / entry / prop_of / granule / access_list and the HIP stub branch) is gone - the Range holds a saguaro::mem::Backend* and calls the family (open / grow / shrink / close / round / ptr unchanged), the engine seats make_cuda_backend() once at the load; runtime/mem/src/backend_cuda.cpp compiles with mm3_engine, so every program linking it resolves the factory from that archive as needed (saguaro-model's own object answers first there, maya-ds4's copy is filtered out of the model host's objects, no --whole-archive anywhere); under HIP the engine's copy follows maya-ds4's configure-time probe's verdict (DS4_HIP_HAS_VMM) | 26,474 -> 26,390 (mm3_vmm.hpp 206 -> 106) |
| `808a48522a` step 3 (NUMA part) | the pinned pool's host memory rides saguaro_experts_tier's OsHostMem (host_mem.hpp): anonymous, bound to the card's NUMA node through strata::platform::numa_map when SAGUARO_MM3_NUMA_POOL names one, pinned whole through the seated Backend; the NUMA gate and the card's node read the shared platform (numa_node_count / numa_node_of_pci), the only mm3-side piece left is the four-line CUDA bus-id glue (dev_node); numa_nodes_online / numa_map / numa_unmap / pool_register / reg_map and the SAGUARO_MM3_POOL_REGISTER switch are gone - every pool is mapped and pinned whole now; placement, budget (os::ram_avail() beside ram_headroom()), the quarter-shrink retry and the teardown are unchanged (hmem->unmap per block) | 26,390 -> 26,310 |
| this commit | the gates below, the removed SAGUARO_MM3_POOL_REGISTER row in docs/SETTINGS.md, and this report | - |

## Old lines before / after

Measured here, no GPU: `ninja -t inputs saguaro-model` (scratch/build-m145, CUDA 13.1 nvcc, arch 75,
-DSAGUARO_HOST_MM3=ON) for the TUs, a re-made include trace for the transitive src/mm3 headers, `wc -l` for the tree.

| count | base (the map) | after the three commits |
|---|---|---|
| src/mm3 tree (wc -l) | 26,337 | **26,310** |
| mm3_engine's TUs (the map's 11) | 19,009 | **19,102** (mm3_model.cu carries the step-1 wiring) |
| transitive src/mm3 headers | 28 files, 3,437 | **28 files, 3,319** (mm3_take.hpp gone -70, mm3_vmm.hpp 206 -> 107, mm3_pool.hpp new +38, mm3_model.hpp +13) |
| the host's inputs (the map's number) | 22,446 | **22,421** |

The map's step-2 deletion list and where each piece stands: dm:417-479 (the NUMA pool) **deleted** (step 3);
:766-823 (the give-way's expert half) **rewritten onto Residency::give_up** - ctx_take stays the Model API, as the
map itself says (give_way / take_back stay, mm3_runtime.cpp:445-460 calls them); :1606-1992 (the file tier and the
lane timing) **not deleted** - dependencies below; :3702-3731 + :3795-3820 (the promotions) **not deleted** -
dependency below; mm3_take.hpp **deleted** (step 1); mm3_vmm.hpp **its driver block deleted** (step 2 - the 107-line
Range stays as the engine's structure over the shared family, the shape src/ds4/ds4_elastic.hpp's pool rides; the map
listed the file for deletion and runtime/mem carries no shared Range abstraction, so the thin structure remains and
the driver code with it is gone); mm3_link.cuh **not deleted** - the Comm dependency below.

## Each trick and where it went

The plan's step 3: "A trick the shared part lacks goes into it once, off for the other families until measured."
The tricks this session needed, and their state:

| trick (the map's 2.x) | where it went | state |
|---|---|---|
| the pool pinned per NUMA node (2.2) | the shared platform (strata::platform::numa_map / numa_node_of_pci / numa_node_count) + OsHostMem::map/pin - already the shared part's, QFN's shape | **in, mm3 rides it** (step 3) |
| coldest-first give-way under the ask, hottest-first take-back (2.2) | Residency::give_up / take_back - already the shared part's | **in, mm3 rides it** (step 1) |
| the VMM ranges (2.2) | runtime/mem's Backend vmm family + backend_cuda.cpp - already the shared part's | **in, mm3 rides it** (step 2) |
| the tested-peer + pick_by_time copy (2.3) | into comm.hpp's PeerComm / HostBounceComm choice - the shared part lacks it | **owed** - dependency below |
| the O_DIRECT file tier (2.2) | into runtime/experts' file_tier / direct_read - the shared part has the reads (read_ranges, FileTier) but its ExpertLayout's ExpertPart fixes each part's bytes and stride | **owed** - dependency below |
| the measured lane split (2.2) | into pcie_model (the measured-times model LaneShare already carries) + ram_budget's reading for ram_headroom() | **owed** - dependency below |
| the promotion policy's missing halves (2.2) | into residency: the per-forward decayed heat (Usage::decay is there, Residency exposes no mutation; usage() is const) and the promote-lag (a slot its own N forwards after its copy began, Options::promote_lag) - once, off for the other families until measured | **owed** - dependency below |
| the granule pin (2.4) | already the Store's rule (model.hpp:124-134) | nothing to do |

No shared part gained code in this session: every move rode what the shared parts already carry. The four owed tricks
are additive shared-part changes, each off for the other families until measured, each named with its exact dependency
in the commits and below.

## The deferred pieces and their exact dependencies

Stated in the commits; gathered here for the manager:

1. **The card-to-card copies (mm3_link.cuh -> runtime/exec's Comm, ik2 re-points with it).** hop() and copy_peer need
   the copy of the explicit (src device, src buffer, dst device, dst buffer, src stream, dst stream) shape, gated on
   the tested peers and the IOMMU's answer, choosing by arrival time and pipelining two pinned streams; runtime/exec's
   Comm verbs are mirrored (the same offset on both cards) and single-stream, its HostBounceComm is one stream in
   chunks, and its DeviceApi carries no events, no IOMMU probe, no peer enable and no timing. Porting that shape into
   the shared runtime/exec and re-pointing mm3, ik2 (which rides the same Links), tests/mm3_link_test and
   tests/ik2_p2p_stream cannot be verified without a GPU and cannot be half-done without breaking ik2 or leaving a
   second copy.
2. **The O_DIRECT file tier (dm:1606-1809 -> file_tier.hpp / direct_read.hpp).** The shared ExpertLayout's ExpertPart
   fixes each part's bytes and stride ("expert e's bytes are [offset + e * stride, +bytes) of file"), while mm3's nine
   piece sizes come from the pack's per-expert metadata (a GGUF's tensor bytes at the load): whether a pack's strides
   are uniform is a property of the pack, not of the layout. Adopting FileTier needs either that proof or an
   ExpertLayout carrying per-expert part sizes - a shared-part change the other families ride - and its fallback's
   eviction (file_evict / willneed_src / evict_src over the mapping) and the EXL3 / GGUF format gates matched byte for
   byte, which the card run measures.
3. **The lane timing (dm:1810-1992 -> cpu_lane.hpp / pcie_model.hpp / ram_budget.hpp).** calibrate_lane's per-PC
   measurements must feed the shared measured split rule (the trick above, into pcie_model), and ram_headroom() -
   which the pinned pool's budget eats, the code step 3 moves - must be replaced by ram_budget.hpp's reading. The two
   land together with the split's decision sites.
4. **The promotions (dm:3702-3731, :3795-3820 -> residency).** The Residency exposes no per-forward decay and no
   promote-lag policy; that API goes into the shared part once, off for the other families until measured, and mm3's
   use_score / use_last / kDecay / kPromote / kMaxPending are deleted when it lands.

## Behaviour changes and the card runs owed

No card ran any of this; the runs below are what stands between these commits and the switch-over (the plan's
card list, MM3-ON-HOST.md:198-274, plus each step's run - the answers against the old engine over the same pack,
the measured table at MM3-ON-HOST.md:276-285 as the baseline, then RULES.md:3's three measures (one chat, two chats,
prompt reads), on mangonel's 4 x T4 and the 9070):

1. **The pool's registration (step 3).** Every pool is now mapped anonymous and pinned through the backend's
   register_host (cudaHostRegister, cudaHostRegisterDefault); NVIDIA's and Windows HIP's pools were
   cudaHostAllocPortable's and the SAGUARO_MM3_POOL_REGISTER switch is gone - the AMD reasoning the old switch
   carried (hipHostMalloc's pages count against TTM's page limit, half the RAM by default, past which the kernel
   swaps them out; a 69 GB pool on a 91 GB PC swapping at 100-400 MB/s and reading a 1K prompt at 3.5 tok/s) now
   holds on every card, the GLM engine's RAM tier the same way. On the UVA systems every target card is, the
   registration is the same pinned host memory - but the multi-card DMA visibility (the old Portable flag) and the
   pool's read speed are owed the 4 x T4 run, and the TTM accounting owed the 9070 run. The NUMA binding's failure
   NOTE was mm3's own line; the shared platform's non-strict bind falls back the same way, its words may differ.
2. **The HIP elastic ranges (step 2).** Where this ROCm ships the hipMem* family (the configure-time probe's
   verdict, as maya-ds4's), the ranges now grow on virtual memory - AMD's stub refused every range until now, so
   the expert give-way's elastic region and the index keys were dead on HIP. The HIP half is syntax-checked only
   (below); the 9070 run owes the ranges growing, giving way and taking back there.
3. **The give-way and take-back (step 1).** The policy's decisions are the shared part's now; the bytes are the
   same (the map's rule 3 - the same input gives the same placement), but the answers over a pack are owed the card
   runs above, and mm3_spec_test's re-pointed test is the CPU-side proof (437 checks, 0 failed).

## The gates (step 4), all CPU-only

- **CPU build + the plan's test modules, one at a time**: mm3_spec_test 437 checks, 0 failed (and the same in a CUDA
  build with tests - its link is the proof the engine's archive resolves make_cuda_backend for every consumer);
  mm3_stages_test, mm3_state_gate_test, mm3_serve_wire_test, experts_residency_test, experts_residency_sim_test -
  all pass; nothing else in the CPU tree rebuilds (the changes are CUDA-guarded).
- **CUDA build (arch 75, nvcc 13.1)**: saguaro-model links (146/146 - and `nm` shows exactly one defined
  make_cuda_backend and no undefined one: the no-duplicate-copy analysis holds), and the old program saguaro-mm3
  links (19/19, the one warning the pre-existing mm3_os.hpp volatile).
- **HIP syntax (gfx1201, /data/llm/toolchains/rocm-7.1-syntax, the tool's own configure)**: every mm3-subtree
  compile of the HIP build's database - all 16 entries of src/mm3 and models/mm3, the changed files and every TU
  that includes a changed header - passes -fsyntax-only (scratch/hip_changed.py, the full 668-file sweep not run,
  per the plan's gate on the changed files). Files with no HIP part: models/mm3/tests/mm3_spec_test.cpp (a CPU
  test, not in the HIP build's database) and the deleted src/mm3/mm3_take.hpp.
- **tools/check_env_ban.py**: no new read from these commits (the removed SAGUARO_MM3_POOL_REGISTER was never in
  config/env_reads_allow.txt - the allowlist pairs are per (file, name) and mm3's env reads are not listed there
  beyond one entry). The tool fails on a pre-existing read this session did not touch: tools/gate/small_ram.py:677's
  SAGUARO_IK2_SLOT_DIR - a new location for a name the allowlist pairs with another file; `git diff` over
  tools/gate/, config/ and src/ik2/ across the three commits is empty. ik2 / gate territory, noted not fixed.
- **The settings docs**: tools/gen_settings_doc.py re-run (the user-settings table, 110 keys, written from
  config/settings.toml - no drift beyond the removal), the SAGUARO_MM3_POOL_REGISTER row dropped from the
  setup-and-debugging table (the switch is gone; the row's ship rides with this commit), tools/gen_env_switch_table.py
  --check passes (serve/env_switches.py current).

## Noted, not fixed

- engines/qfn/src/core/ple_auto_test.cpp:403's comment cites docs/SETTINGS.md's removed row and mm3_model.cu's
  removed note as the sources of the TTM-accounting fact it re-states; the fact survives in the comment and in
  docs/DIVERGENCE.md:364 (a historical measurement record, left as it is). A QFN file is another family's: out of
  this plan's scope, the citation is stale, the reasoning intact.
- The map's own step 1 (the EXL3 merge, 2.1) is not this plan's: its open question ("who carries WM70 and
  swigluoai into the shared exl3.cu, and which parity test proves the merge, is coordination, not duplication")
  stands for the manager.