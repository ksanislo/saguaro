# REPORT-host-options-audit-144: the old programs' main() settings vs the model host

Plan: PLAN-host-options-audit-144.md (base saguaro/q1-int-144; ref/RULES.md binds; CPU only).
The mm3 case that started it: `::mm3::Options::cpu_threads` starts at -2 and only src/mm3/mm3_main.cpp:2839 turned
-2 into a number, so the host's MiniMax ran no CPU lane (fixed in models/mm3/mm3_runtime.cpp, 2a063bf346).
This audit: every other engine - ds4, glm, hy4, ik2, ling - field by field.

## The method

For each engine: every Options field (and global / environment value) the old program's main() / serve loop
sets, computes or clamps before or right after load(), against what models/<fam>/ does with it, plus the calls
made after the load (warm-ups, calibrations, thread pinning, NUMA, profile load/save, quiet-time work).
The mm3 failure mode is a sentinel the ENGINE does not resolve itself ("unset" left for main to convert);
each engine's own auto/sentinel handling was checked in the engine code, not assumed.

## DS4 (old src/ds4/ds4_main.cpp; host models/ds4/ds4_runtime.cpp bind())

| field | old main() | host | verdict |
|---|---|---|---|
| pack / max_context / gpus / seqs | CLI (ds4_main.cpp:5396-5475) | set (ds4_runtime.cpp:164-167) | same |
| startup_env (NUMA MPOL_LOCAL, CUBLAS_WORKSPACE_CONFIG, Windows timer) | ds4_main.cpp:5359 | ds4_runtime.cpp:162 | same |
| startup_profile (pack's profile + shipped seed) | ds4_main.cpp:5531 | ds4_runtime.cpp:172 | same |
| startup_arch_defaults / startup_reserve | 5590 / 5594 | 174 / 175 | same |
| cpu_threads | 0 default; engine resolves (ds4_model.cu:11300 auto cores, tune_lane 11343) | not set -> 0 | same - NO mm3-style bug |
| reserve_mib / reserve_given | CLI; startup_reserve adds the module-warm room | startup_reserve; reserve_given false both | same |
| vram_experts 1.0, expert_cache true, mmap_experts -1, ssd_cache_gb 0, experts 0, threads false, prefill_chunk -1, tp 2, dspark_conf 0.5 | struct defaults, engine handles every auto | not set -> same defaults | same |
| profile_readonly | false (--profile-readonly only) | true (ds4_runtime.cpp:173) | host's own way: the learned profile is never written back (documented: serve/families/ds4.py:81) |
| profile_out | --profile-out | not set | documented (ds4.py:81) |
| dspark | default true; --dspark | pack's blocks under SAGUARO_DS4_HOST_DRAFT (ds4_runtime.cpp:171), one load line (236-244) | host's own way, says so at the load |
| lookup | false default; --suffix-draft | false (171) | same |
| vision | true default | false (171), the load line says "no pictures yet" (245-248) | host's own way, says so |
| ablate / ablate_layer / ablate_scale | CLI only | not set | same (unset both) |
| host_state / host_state_bytes / host_chunk / host_cache_bytes / host_ram_bytes / host_take_bytes | never (legacy program) | set (186-198) | host's own |
| after load: set_yield, tune_lane (inside load), Lookup / DraftCost | 5599-5615 | set_yield (212); the host's own drafter with width_by_cost (93-142) | covered |

NOT SET with a loss: none found. The one gap step 4 names: the engine's CPU-lane line (describe(),
ds4_model.cu:11152-11164) was never printed on the host, and with every routed expert on the card the lane
has no work and nothing said so.

**Fix (committed a1fdee7f42):** models/ds4/ds4_runtime.cpp - one plain line at the load from the engine's
public `tiers()` (ds4_model.hpp:578-585): "[ds4] the CPU lane has no work: every routed expert is on the card"
when `tiers().cpu == 0`, else the count and size of the experts off the card. Log only; no behaviour change.

## GLM (old src/program/generate.cpp glm_pack_generate; host models/glm/glm_model.cpp bind())

| field / value | old main() | host | verdict |
|---|---|---|---|
| CPU lane threads | not set: the engine computes and calibrates (glm_fast_path.cu:4361 fast_cpu_lane_setup) and prints the lane or the off reason (4526 "the RAM tier holds no expert", 4957 "an expert ... on the CPU vs ... over PCIe", 4980) | not set -> the same; the engine's lines go to the shared stderr | same - NO mm3-style bug; the lane-off is said at the load |
| expert profile | --expert-profile (saguaro.py:8243-8244 passes data/expert-profile-glm.bin; generate.cpp:1146 set_expert_profile) -> ranks the VRAM expert slots (glm_fast_path.cu:2131-2160) | NOT SET (models/glm never calls set_expert_profile) -> the pack's expert_counts.txt prior, else uniform (glm_fast_path.cu:2162) | GAP - see open question 1 |
| CUDA_MODULE_LOADING=EAGER | set at the top of main, before any CUDA (generate.cpp:5942-5951): with lazy loading a kernel first used mid-prompt finds no VRAM for its code and the engine ends ("out of memory: cudaFuncSetAttribute") | NOT SET, and too late to set in bind(): the host's CUDA start is before it (the note at ds4_runtime.cpp:160-161) | GAP - see open question 2 |
| SAGUARO_GLM_PREFILL (--prefill) | env from CLI; default auto | not set -> auto; the load line prints prefill_chunk() (glm_model.cpp:353) | same |
| SAGUARO_GLM_DFLASH (--dflash) | env -> dflash_path_ (glm_model.cu:2251) | refused by name (serve/families/glm.py:61); the host has NextN via host_drafts (glm_model.cpp:323) | documented |
| SAGUARO_GLM_SPEC_FOLLOW / _SAVE | env from CLI | not set; the host's own drafter | documented (drafter is the host's) |
| SAGUARO_GLM_RAM_RESIDENT / _RAM_SLACK | env from CLI | the RAM tier from cfg.expert_ram_bytes (glm_model.cpp:315-318) | host's own way |
| SAGUARO_GLM_SEQS (--parallel) | env from CLI | cfg.parallel into host_mode (glm_model.cpp:322) | host's own way |
| set_host_logits(false) | generate.cpp:1158 | the host pulls host_logits per call (glm_model.cpp:184) | host's own way |
| per-request set_cpu_lane_threads | generate.cpp:5773 | not done (the host's steps size their own work) | note: quiet-time sizing the host does not do |
| after load: INFO lines, VRAM report | generate.cpp:1185-1200 | the host's own load line (glm_model.cpp:353) + the engine's lines | covered |

## HY4 (old src/hy4/hy4_main.cpp; host models/hy4/hy4_family.cpp bind())

| field | old main() | host | verdict |
|---|---|---|---|
| cpu_threads | -1 default; the engine resolves it (hy4_lane.cpp:383-402: < 0 -> one a physical core but the caller's) | not set -> -1 -> the same (documented serve/families/hy4.py:62) | same - NO mm3-style bug |
| tp / main_gpu | -1 auto, measured (hy4_model.hpp:41-43) | tp 0 (external_state's rule, hy4_model.hpp:99); one card | host's own way |
| max_ctx / ring_slack / prefill_chunk / reserve_gb+given / copies_ram_bytes / vram_experts | CLI / auto | set (hy4_family.cpp:76-122) | host's own way, planned |
| kv / kv_streaming / kv_resident / kv_spill | auto (-1) default | 0 (external_state's rule, hy4_model.hpp:101-103) | host's own way, refuses by name |
| vision | true default | false (refusal, hy4_model.hpp:104) | documented |
| gpu_fetch | empty -> HY4_FETCH -> off | "off" (hy4_family.cpp:88) | same |
| mtp / dfly2 | false default; --drafting trial measures (hy4_main.cpp:2444) | drafter refused until unit 6 (hy4_family.cpp:68) | documented |
| snap_every | 0 default | 0 (the host keeps its own restore points) | same |
| profile / profile_out | empty default; saguaro.py passes none | not set | same (neither has one) |
| after load | info_lines (hy4_main.cpp:2453) | info_lines printed (hy4_family.cpp:147); the engine's "INFO CPU lane: %d of %d routed experts in VRAM ... the rest on %d CPU ..." (hy4_model.cu:6492) rides with them; with every expert on the card the host's own line shows 100% (hy4_family.cpp:139-141) | covered |
| warm-up | the engine's (skipped with external_state, hy4_model.hpp:88) | same | same |

NOT SET with a loss: none found.

## IK2 (old src/ik2/ik2_main.cu engine_main; host re-enters engine_main)

The host's load IS engine_main with arguments (ik2_main.cu:18945-18993: model, --max-context, --chunk, --tp,
--kv-streaming off, --kv-window, --draft/--drafting, --cache-gb); every other option takes the CLI default on
both paths - there is no second parsing site to diverge:

| field | old main() | host | verdict |
|---|---|---|---|
| threads (--threads, default 8, ik2_main.cu:12464) | expert-load readers (14185, 15198) and the SAGUARO_IK2_CPU pool (12872) | same default; SAGUARO_IK2_CPU / _LANE* refused by name on the host path (serve/families/ik2.py REFUSED_ENV; ik2.py:38: "the host's path has no CPU lane yet") | same |
| CPU lane | lane_init when wanted (15371-15373), its threads auto-measured (7747) | the host runs the offload dynamic cache (g_off_dynamic, 13232) and skips lane_init; the engine prints the placement (13309-13310 "every expert stays in VRAM" / "the experts in host memory, a tier of them in VRAM, the rest fetched by the GPU") and the cache line (15350) at the load | documented; the load says what runs |
| SAGUARO_IK2_WARM (the shipped profile) | env read by the engine (12349, 12754, 14923) | the host inherits the config's env (saguaro.py:17202-17203 sets it) | same |
| kv-streaming ring | --kv-streaming | "off" always (18969); the host's own K/V window through the staging pair (ik2_host.hpp's kv_window) | host's own way, documented |
| lane calibration / keep estimate files | engine-internal | same (engine-internal) | same |
| after load: quiet-time work | serve loop | the host's quiet refill of the drive store (models/ik2/ik2_model.cpp:119-123) | covered |

NOT SET with a loss: none found.

## LING (old src/ling/ling_main.cu; host models/ling/ling_host.cu bind())

| field | old main() | host | verdict |
|---|---|---|---|
| cpu_threads | -1 default; the engine resolves it (ling_model.cu:1174 sys::default_cpu_threads) | not set -> -1 -> the same (documented serve/families/ling.py:72) | same - NO mm3-style bug |
| profile (--profile, saguaro.py:17796-17797) | opt.profile_path | not set, but the engine falls back to LING_PROFILE (ling_model.cu:2188) which the family wrapper sets from --profile (ling.py:329-335), else data/expert-profile-ling32.bin beside the run (2190) | covered (the engine's own env fallback) |
| cal_file (--cal-file) | opt.cal_file | same pattern: LING_CAL_FILE (ling.py:330-332; ling_model.cu:2706) | covered |
| offload kAuto / lookahead -1 / use_graph true / cache_warm true / direct_io false / ep_prefill false / repeatable / lane_parity | struct defaults, engine autos | not set -> same defaults | same |
| expert_vram_gib / pin_ram_gib / ram_cap_gib | CLI / auto | host_pool_bytes per card from the plan's slots; ram_cap_gib from cfg.expert_ram_bytes (ling_host.cu:170-177) | host's own way, planned |
| restore_dir | serve default beside the model (ling_main.cu:2977) | the host keeps its own conversations (ling.py:341-345, documented) | host's own way |
| parallel | --parallel | host_rows / host_step_rows (ling_host.cu:160-165) | host's own way |
| tp / layer_split / gpus | CLI | the plan's split, auto_sort off (ling_host.cu:172-174) | host's own way |
| after load | start_warmup_async inside the engine ctor (both get it); the old main prints cpu_threads separately (ling_main.cu:1103-1108) | the host prints the engine's info() (ling_host.cu:209: offload mode, VRAM/RAM/SSD tier counts, ling_model.cu:2825-2833) | note: the lane's thread count is not in info(); the lane cannot silently be off (the auto resolves), so nothing is lost - only the figure differs from the old program's print |

NOT SET with a loss: none found.

## The fixes

- a1fdee7f42 (ds4): the host's load line now says what the CPU lane runs, and when it has no work says so and
  why (models/ds4/ds4_runtime.cpp). One log line; no output, memory or speed change.
- glm, hy4, ik2, ling: no change inside models/<fam>/ - the audit found no field the old program sets and the
  host leaves at a sentinel the engine does not resolve, and the remaining differences are the documented
  host's-own-way rows above. Per the plan's rule ("where the right value is unclear: do not guess"), the two
  real GLM gaps below are written here instead of fixed on a guess.

## Open questions (for the manager)

1. **GLM's expert profile on the host.** The old server starts from data/expert-profile-glm.bin
   (saguaro.py:8243-8244) and the VRAM slots fill in the profile's order (glm_fast_path.cu:2131-2160); the
   host has no profile path at all and falls back to the pack's expert_counts.txt prior, else uniform slots -
   a placement (speed) loss where the pack carries no prior, same answers either way. serve/families/glm.py:54
   already calls it "a later unit". What is unclear: which source the host should read (the shipped repo
   data/expert-profile-glm.bin, the pack's own learned expert-profile.bin, or a config key as mm3's "profile"
   is - mm3_spec.hpp:77), and per ref/RULES.md the change wants its own switch, OFF until measured. Not
   guessed here.
2. **GLM's CUDA_MODULE_LOADING=EAGER.** generate.cpp:5942-5951 sets it before any CUDA exists, because with
   lazy loading a kernel first used mid-prompt can find no VRAM for its code once the expert pool has taken
   the free VRAM ("out of memory: cudaFuncSetAttribute" - the engine ends). The model host never sets it, and
   cannot set it in bind(): the host's CUDA start is before the bind (the note at ds4_runtime.cpp:160-161).
   The fix belongs in the host's start (app/model_host), before the first CUDA call, and it touches every
   family (ds4's DS4_MODULE_WARM wants LAZY, off by default; ~30 MB+ of VRAM per card the EAGER load costs).
   Needs a measurement on a card and a decision on the switch; not guessed here.
3. **DS4's learned profile is never written back** (profile_readonly, ds4_runtime.cpp:173; documented at
   serve/families/ds4.py:81). Within a run the placement still learns; across restarts the counts are lost.
   mm3's host has the mechanism (profile_out, saved at quiet points, mm3_runtime.cpp:161-164, 471-477) if
   parity is wanted - a decision, not a value.
4. **HY4 has no expert profile on either side** (hy4_model.hpp:44-45; saguaro.py passes none; hy4.py:48).
   Only worth a unit if the manager wants one.
5. **IK2's host path runs no CPU lane** by design (ik2.py:38; SAGUARO_IK2_CPU / _LANE* refused by name); the
   engine's load lines say what runs (placement, dynamic cache). If a host-side plain line is wanted anyway,
   it is one fprintf in models/ik2/ik2_model.cpp's bind() - say the word.

## Tests run and results

- Build (the target the change touches, CUDA): `cmake -S . -B scratch/build-ds4 -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=OFF`, then `nice -n 10 cmake --build scratch/build-ds4
  --target maya-ds4 -j 6` - **succeeded** (103/103, saguaro-ds4 linked; models/ds4/ds4_runtime.cpp compiled
  clean; the only warnings are ds4_kernels.cu's pre-existing ones). No GPU touched.
- CPU tests: the plan names none, and the change is a log line inside bind(), which needs a card to reach -
  no CPU test covers it (the ds4 family's CPU tests - ds4_spec_test, ds4_pack_test - do not compile
  ds4_runtime.cpp; they were not run).
- HIP: models/ds4/ds4_runtime.cpp has no HIP part (plain host C++, no device code, no MAYA_USE_HIP branch;
  the change is an fprintf over the engine's public tiers()), so no HIP check was run for it - said here per
  the rule. No .cu/.cuh file changed, so no CUDA target beyond maya-ds4 was touched.
- No new SAGUARO_* setting is read by the code (config/env_reads_allow.txt untouched; nothing to regenerate).

## What a card run must show (left to the manager)

- saguaro-model with a DS4 config: at the bind, one new line - "[ds4] the CPU lane: N routed experts off the
  card (X GB) ..." with N the experts the plan left off the card, or "[ds4] the CPU lane has no work: every
  routed expert is on the card" where the plan's cache_slots hold them all. Then the 1.4.0 soak (ref/RULES.md).
- If open question 1 or 2 is taken up: GLM decode of one chat, then two, then prompt reads, with and without
  the profile / EAGER modules, on the 4xT4, 2xT4, P40 and RX 9070 XT targets - none may lose.