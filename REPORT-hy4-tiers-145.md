# REPORT-hy4-tiers-145: Hy4's learned placement rides the shared residency, the dead GPU fetch and HY4_PSTREAM are gone, and its Lane stays engine-local with the reason said

The plan (PLAN-hy4-tiers-145.md, base ds4-tiers-145 at aaf2475337, map ref/MAP-hy4.md section 3 step 2 and 2.2, 2.4, 2.9)
is done in three step commits, a gates commit and this report: step 1 (28d6663c5b) put HY4_HOT's learned placement on
runtime/experts' residency - the same choices on a recorded visit list, pinned by a test with the numbers of both;
step 2 (fbfad7399d) deleted the dead GPU fetch and HY4_PSTREAM (hy4_model.cu 15,275 -> 14,241 in that step alone) and
stated the exact dependency for the q4x/RAM-tier part; step 3 (1e27fc79c2) left hy4_lane.hpp's Lane engine-local and
said why; step 4 (bef42152b1) ran every gate CPU-only on the final tree and corrected the settings docs. ds4-tiers-145
was the reference throughout - the same shared tier (runtime/experts), the same report shape, the same gate order.

## Old lines before/after

| | lines |
|---|---|
| src/hy4 at the base (aaf2475337) | 33,696 |
| src/hy4 at HEAD (bef42152b1) | 32,649 |
| net | **-1,047** (branch-wide over 19 files: +557 / -1,411) |
| hy4_model.cu | 15,239 -> 14,241 (-998: step 1's residency call sites +121/-85, step 2's deletions +51/-1,085) |
| the two deleted files | -137 (src/hy4/hy4_pstream.hpp 42, tests/hy4_pstream_test.cpp 95, with their CMake target and test) |
| the shared tier's one addition | residency.hpp +9/-2, residency.cpp +3/-2 - swap_margin, additive beside the multiplicative guard, 0 by default: qfn/ling/nemochonk/ds4 leave it 0, so no other engine's decision moves (ref/RULES.md 7) |
| the new test | tests/hy4_hot_residency_test.cpp +334 (217 checks) |
| the seat and serve | models/hy4 -10 (hy4_family.cpp -1, hy4_spec.hpp -5, hy4_host_check.cpp -1, hy4_spec_test.cpp -3), serve/env_switches.py -9 (regenerated), serve/families/hy4.py +1/-1, config/env_reads_allow.txt -9, CMakeLists.txt +10/-5 |

The map's step-2 line estimated -1,186 on "src/hy4 in the host's inputs" (the map's start 31,089 = src/hy4's total
minus hy4_main.cpp's 2,607, which go at the map's last step; the inputs are 30,049 at HEAD, hy4_main.cpp now 2,600).
That estimate's chain assumed the map's step 1 - the quant-kernel merge, quant-kernels-one-145's job - had gone first;
this branch did not do that merge, so the numbers are not directly comparable. What is comparable: this plan's three
steps deleted 1,047 net lines from src/hy4 and moved the placement decision into the shared tier, and the two parts of
the map's step 2 that are not in this branch are each stated below with their exact dependency.

## Each trick and where it went

The map's 2.2, 2.4 and 2.9 list, each row the old mechanism and where it is now.

| the trick (old home, the map's list) | where it is now |
|---|---|
| HY4_HOT's learned placement - the engine's hot_rebalance decision body: per layer, which of the CPU-lane experts come into VRAM for which residents, by folded scores (the horizon's decay over the kept picks) (2.2) | runtime/experts' experts::Residency (saguaro_experts_residency, which maya-hy4 now links as ling's engine does) decides, with HY4_HOT's own numbers: the folded scores are the usage's live counts - "its scores become the heat source" - swap_gain and the new swap_margin carry the engine's ratio (1.25) and margin (2.0), the table is re-seeded from what stands every round (the engine's slot_of is the truth after a give-way, a take-back or a lent record), and HY4_LEND's experts are pinned (a lent expert neither leaves nor takes a slot of the layer's own). A fill - the policy's free-slot bring-in a hole offers - is refused, so the choices stay the old rule's even where a hole stands (the policy falls through to the swap). Pinned by tests/hy4_hot_residency_test.cpp: on a fixed-seed synthetic visit list with the numbers of both, the engine's rule transcribed as the reference and the shared policy with the engine's settings make the same choices - the load's placement stands the same experts, every replay round swaps the same experts in and out and stands the same set after it, one list with a lent expert pinned through it (217 checks ok; experts_residency_test 120 ok and experts_residency_sim_test 5 ok re-run with the guard change) |
| the bytes' movement - the old execution's gather into the staging blob, the copy into the slot the drop just freed, the slot tables on the layer GPU's stream | HotMover: experts::Mover over the layer's blobs - the gather is the old code's single-expert path, the copy takes the swap's freed slot (as the old code gave the leaving expert's slot to the one coming in) |
| the GPU fetch (2.9, dm:8347-9044) - fetch_layer/fetch_ahead, the fxs FetchScratch and fx_* device buffers, the per-token eptr/who, the fetch's measure lambda, fx.prof/wprof, Hot::want, route_key's fetch clause | Deleted from hy4_model.cu (-1,034 in step 2 with the PSTREAM pieces) with its five env reads (SAGUARO_HY4_FETCH/_FETCH_FILE/_FETCH_GB/_FETCH_MEASURE/_FETCH_PROF) out of config/env_reads_allow.txt and serve/env_switches.py regenerated. The shared fetch kernels and CpuExperts' pinned-blob fields stay: they are not hy4's private - ling is built on them (src/ling/ling_kernels.cuh:9 and ling_model.cu:22 include hy4_kernels.cuh; ling's fetch_resolve_fast is a drop-in for hy4::k::fetch_resolve taking hy4::k::FetchLayer/FetchScratch, ling_kernels.cuh:117, called at ling_model.cu:4283/4320/6750/6781; ling_model.hpp:438/579 hold a FetchLayer and a FetchScratch; ling sets CpuExperts.step/blobp/off_* at ling_model.cu:2606, 3443, 3839-3842, 3901), and ref/MAP-hy4.md moves hy4's kernels to models/hy4/kernels only after ling-remove-old-145 re-points ling. hy4_model.cu's two routed_token calls pass nullptr, nullptr for eptr/who - the kernels' plain path |
| HY4_PSTREAM (2.9) - the pinned-RAM copies (ps_mem/ps_m), the ps_ex/ps_of slot tables, the gather into a pinned blob, ps.on/ps_want/ps_route/kPs/stage_slots, the HY4_PSTREAM_VERIFY recheck and its INFO line | Deleted with src/hy4/hy4_pstream.hpp (42) and its test (95) and CMake target, and its four env reads (SAGUARO_HY4_PSTREAM/_PSTREAM_HEAD_GB/_PSTREAM_MIN_T/_PSTREAM_VERIFY). The spec's env_fits no longer refuses SAGUARO_HY4_PSTREAM - its message ("keeps pinned copies ... the host's plan does not count") went false with the copies - and that refusal's test case is out (hy4_spec_test 263 checks 0 failed) |
| Options::gpu_fetch and --gpu-fetch (hy4_model.hpp, hy4_main.cpp's usage/comment/parse), the family's o.gpu_fetch (hy4_family.cpp, hy4_host_check.cpp), LendGate::gpu_fetch with its lend_off_reason reason, lend_carve_stage's PSTREAM clause | Gone; that predicate is three-arg now (T >= chunk || T > nostage), tests/hy4_lend_test.cpp rewritten for it (4,106,615 records over 8,000 seeded rooms ok); serve/families/hy4.py still refuses --gpu-fetch by name, the reason now "the engine's GPU fetch is gone: the CPU lane runs the experts VRAM does not hold" |
| the Lane (step 3's question: move it once to the shared place and re-point Ling, or leave it and say why) | Left engine-local, said why: the shared lane tier is decisions only by its own statement (runtime's cpu_lane.hpp:1-2, "the kernels and the threads are the engine's"), and Lane is exactly the engine's threads - the NUMA-pinned worker pool with hy4's own knobs (HY4_LANE_WAITS, HY4_LANE_SPIN_US, HY4_EV_POLL_US, HY4_LANE_PIN_CALLER, HY4_LANE_RESERVE and its _CORES/_LOG, SAGUARO_HY4_LANE_NT, hy4_lane.cpp:261-295, 572-574) and maya-ds4's CPU-row arithmetic (ds4_gguf_cpu.hpp, hy4_lane.hpp:4). Moving it would put threads in a decisions-only tier, against that boundary. The cross-engine use is real and deferred: ik2 and ling already run their own CPU lanes on this Lane (ik2_lane.cpp:5, ik2_lane.hpp:96, ik2_lane.cpp:749/767/781; ling_model.hpp:23, :677, :78, ling_model.cu:2876, :2393, ling_parity.hpp:5), and ref/MAP-hy4.md:74/:161 defer the re-pointing to ling-remove-old-145 - moving Lane now would redo work the map puts off. Comment-only change |

## The step 2 dependency, stated exactly

The plan's step 2 also named "the q4x copies and the lane's RAM story through the RAM tier and cpu_lane.hpp" (2.4).
That part does not fit one piece with the deletions, and the exact dependency (step 2's commit, carried here):

- the shared tier's Mover and placement carry no NUMA placement over hy4's per-layer blobs (ref/MAP-hy4.md 2.4);
- the engine's q4x budget - avail - lane_b - head, capped by SAGUARO_HY4_Q4X_GB, 0.25*tot and the host plan's
  o.copies_ram_bytes (hy4_model.cu:7756-7761) - differs from ram_budget.hpp's clamp_resident_budget, which leaves
  256 MiB more when it clamps (ram_budget.hpp:24,37);
- so putting hy4's q4x on the shared tier would move the resident bytes and with them the answers' last bits, which
  ref/RULES.md requires a switch and a measure of its own.

Step 2 therefore delivered the part that deletes code and stated this. The map's step 2 also named deleting the
experts_streamed/stream_pipe branches; those are the live prompt route that runs experts VRAM does not hold on the
CPU lane, and the plan's own rule keeps the old program running until its switch-over - they are untouched, and
route_start with them.

One caveat step 1 stated and this report repeats: the residency cap's subset may differ from the old gain-sorted
top-N when SAGUARO_HY4_HOT_SWAPS bites (default 1<<30: never) - a measure is owed if that switch is ever set.

## Card runs owed

The plan's constraint: mortar or one T4; never mangonel's four cards (ref/PORTS.md:18's Hy4 row: "card tests
(mortar, never mangonel's four cards)"). The map's step-2 run shape: the answers against the old engine's over the
same pack, then decode, then prompt reads. None run here - no GPU of any kind in this worktree, and no GPU test
binary was built or run:

- the byte-check: the answers against the old engine's over the same pack (the give-way's byte-check shape,
  HY4-ON-HOST.md:154-155), now carrying step 1's placement - an expert moving between the VRAM and the CPU lane
  changes the answers' last bits (docs/SETTINGS.md says so for HY4_HOT and HY4_LEND), the CPU-side parity is pinned
  by hy4_hot_residency_test's 217 checks, and the card-side byte-check is owed;
- decode of one chat and two, then prompt reads (RULES.md:3);
- the GPU test binaries of src/hy4 (CMakeLists.txt:2011-2032): hy4_experts_test, hy4_kernels_test, hy4_vision_test;
- the two attention checks with no CMake target (tests/hy4_attn_flash_check.cu, tests/hy4_attn_tc_check.cu - built
  by hand);
- hy4_host_check (models/hy4/CMakeLists.txt:26-37, EXCLUDE_FROM_ALL, never run): today's engine against the host
  path over a packed model;
- the full HIP sweep: this job ran the one-time hip_syntax_check.py configure's 758-entry database for the changed
  files (all rc 0 below); the sweep stopped after the configure per the brief and is left to the manager;
- the SAGUARO_HY4_HOT_SWAPS measure above, if that switch is ever set.

## The gates, all CPU-only with no GPU of any kind

Every gate ran on the final tree (step 4's commit bef42152b1); the logs are in scratch/.

- CPU build + ctest: the build 100% (scratch/build-step1), ctest 290/290 100% on the re-run
  (scratch/build-step1/ctest-step4-final.log). The first run's two Not Run were the EXCLUDE_FROM_ALL targets the
  default build skips - #96 hipblaslt_table_list_test ("Host code only: no GPU, no hipBLASLt",
  CMakeLists.txt:1206-1210) and #101 glm_live_pf_test ("CPU only, no model, no CUDA", CMakeLists.txt:1253+) -
  built by name as the ds4 report did and both Passed
  (scratch/build-step1/notrun-by-name-final.log).
- CUDA build of saguaro-model and the old program (nvcc 13.1, arch 75, MAYA_GGML_DIR the toolchain's ggml,
  SAGUARO_HOST_HY4=ON, tests off): both link. saguaro-model's build (scratch/build-cuda-model.log) carries 0 errors
  and its only warnings are the pre-existing exl3/glm_fast/glm_ffn/nemochonk kernel sources' (24 with a file
  attribution, none from hy4), hy4_family.cpp compiled fresh, the executable 230 MB; maya-hy4's hy4_model.cu.o,
  hy4_lane.cpp.o and hy4_main.cpp.o are all compiled after step 3's commit with saguaro-hy4 (91 MB) linked; the
  re-run of both targets on the final tree is rc 0 with nothing to do (scratch/build-cuda-final.log).
- HIP syntax of every changed file (scratch/hip-final.log, through the 758-entry database): hy4_model.cu - the
  branch's one changed .cu - rc 0, and with it hy4_main.cpp, hy4_family.cpp, hy4_host_check.cpp and residency.cpp
  rc 0; the changed headers are reached through those units (hy4_lane.hpp at hy4_model.cu:18 and hy4_main.cpp,
  hy4_lend.hpp and hy4_model.hpp at hy4_model.cu, hy4_spec.hpp at hy4_family.cpp, residency.hpp at residency.cpp);
  the three changed test targets (hy4_spec_test.cpp, hy4_hot_residency_test.cpp, hy4_lend_test.cpp) carry no entry
  in that database - pure-CPU targets the HIP configure does not take - and are covered by the CPU build and ctest
  instead, where their checks pass (263 / 217 / 4,106,615 records).
- tools/check_env_ban.py: rc 1 on the one site that is the base's (tools/gate/small_ram.py:677
  SAGUARO_IK2_SLOT_DIR, untouched here, documented with the evidence in REPORT-int-145-prep)
  (scratch/check_env_ban_final.log).
- gen_env_switch_table --check and gen_settings_doc --check: both rc 0; docs/SETTINGS.md's two corrected rows name
  none of the nine removed envs, and docs/ names none of them outside the one design-doc line below.
- The old program builds and runs: HY4_HOT and HY4_LEND keep their meaning (HY4_HOT on by default at tp<=1), the
  load's lines and the idle log line unchanged, and experts_streamed/stream_pipe/route_start untouched.

## Loose ends for the manager

- docs/design/HY4-ON-HOST.md:151 still names SAGUARO_HY4_PSTREAM and the GPU fetch copy-in among the host path's
  refusals that "stay off on this path (they are)" - the design intent (the host path never uses them) survives
  step 2's deletion, the mechanisms do not, and the design doc's refresh belongs to the map's next job (outside
  this plan's settings-docs scope).
- The q4x/RAM-tier routing (above) and the Lane re-pointing (ling-remove-old-145, ref/MAP-hy4.md:74/:161) - both
  stated, both owned by later jobs.

The report file is named in the shared git-dir's exclude (the standing pattern for this task's PLAN/REPORT pair) and
is committed here by named path -f past it, as the ds4 report's commit disclosed. No paths outside the worktree but
the brief's three (the tools' python3, nvcc 13.1 with the toolchain's ggml, the HIP toolchain's args); scratch/ for
every log and driver; no sub-agents; no git add -A; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing
pushed.