# MU-5 samplers: one macOS memory sampler per fact (1.4.0, metal-unify MU-5's last piece)

Branch saguaro/q1-mac-mu5-samplers (off saguaro/q1-mac-mu-fixes e4653bd96), worktree /Users/ken/llm/saguaro-mac-mu345.
Code commit: f03a4f934.

## 1. What was duplicated
The same macOS facts were read by hand in several places:

| fact | readers before |
|---|---|
| kern.memorystatus_vm_pressure_level | engine mac_memory.hpp (mac_pressure_state), mac_pressure.cpp |
| kern.memorystatus_level (% available) | mac_memory.hpp twice (mac_host_memory as uint32, mac_pressure_state as int), mac_pressure.cpp |
| hw.memsize | mac_memory.hpp (mac_host_memory), mac_pressure.cpp, window.cpp x4 (stream_arena, the prompt chunk, kv_mem, resident check), stream.cpp x2 |
| TASK_VM_INFO (phys_footprint, resident, compressed) | mac_memory.hpp (mac_process_memory), mac_pressure.cpp, platform_use.cpp (read_host_use) |
| vm.swapusage | mac_memory.hpp, mac_pressure.cpp |
| iogpu.wired_limit_mb | mac_pressure.cpp, lock.cpp (read_pin_figures), generate.cpp (probe_metal_facts, via the string parser parse_wired_limit_mib) |
| vm.vm_page_filecache_min | window.cpp x2 (stream_arena, kv_mem), generate.cpp (probe_metal_facts; sysconf page size) |
| host_statistics64 HOST_VM_INFO64 | mac_memory.hpp twice (mac_host_memory, mac_vm_pages), expert_source.cpp (host_available_memory) |

## 2. Where each fact lives now
runtime/mem/platform/mac/mac_memory.hpp (namespace saguaro::mem, header-only, beside mac_pressure.cpp in runtime/mem's
Mac platform layer). The engine's engines/qfn/include/strata/platform/mac_memory.hpp is gone (git mv, so its history
follows); nothing forwards to it.

| sampler | fact | unknown |
|---|---|---|
| mac_phys_bytes() | hw.memsize, read once (a constant: the window's give-way rules ask for it on the serve thread) | 0 |
| mac_wired_limit_bytes() | iogpu.wired_limit_mb -> bytes, read fresh | 0 (not raised, unreadable, or > 1 PiB) |
| mac_filecache_min_bytes() | vm.vm_page_filecache_min x vm_page_size | 0 |
| mac_available_pct() | kern.memorystatus_level | -1 |
| mac_vm_pages() | HOST_VM_INFO64 page counts + page size | false |
| mac_host_memory() | total / free / available (through mac_phys_bytes, mac_vm_pages, mac_available_pct) | false |
| mac_swap_used() | vm.swapusage | false |
| mac_pressure_state() / mac_memory_pressure() | pressure level + pct (pct through mac_available_pct) | level 0, pct -1 |
| mac_task_memory() | TASK_VM_INFO: resident, phys_footprint, compressed (the one task_info read) | false |
| mac_process_memory() | mac_task_memory + getrusage (major faults, block reads) | false |
| mac_region_footprint_mode(), mac_gpu_tag(), mac_host_footprint(), mac_untagged_regions() | moved unchanged (7f5382634's footprint mode and region walks) | false |

Off macOS every function answers false / 0 / -1 (checked by compiling the header with __APPLE__ undefined).

## 3. Call sites
- PressureMonitor's adapter, runtime/mem/platform/mac/mac_pressure.cpp: mac_sample_pressure now only maps
  mac_pressure_state (level -> 0/1/2, pct), mac_phys_bytes, mac_task_memory (footprint), mac_wired_limit_bytes and
  mac_swap_used into MacUseFigures. Its six hand-written reads are deleted.
- runtime/mem/src/platform_use.cpp read_host_use (Apple arm): mac_task_memory. (read_host_use still has no caller
  in the tree; it is the MEM-3 API for every platform, so it stays.)
- runtime/platform/src/lock.cpp read_pin_figures (Apple arm): mac_wired_limit_bytes.
- engines/qfn/metal/src/engine/window.cpp: proc_mem, the reporter thread's reconcile footprint and region self-check
  -> mac_task_memory; stream_arena / the prompt chunk / kv_mem / the resident check -> mac_phys_bytes; stream_arena
  and kv_mem -> mac_filecache_min_bytes; mac_avail_now / stream_arena's avail_now -> mac_vm_pages; mem_pressure ->
  mac_pressure_state; the region walks -> mac_host_footprint / mac_untagged_regions. <sys/sysctl.h> is gone from it.
- engines/qfn/metal/src/engine/stream.cpp: 2 hw.memsize reads -> mac_phys_bytes (<sys/sysctl.h> gone).
- engines/qfn/metal/src/mtl_ledger.hpp mincore_charged: mac_region_footprint_mode (still switched on before every
  mincore; the region walks switch it on themselves, as before).
- engines/qfn/src/program/generate.cpp: probe_metal_facts -> mac_host_memory, mac_filecache_min_bytes,
  mac_wired_limit_bytes; the unified drain's give measure -> mac_task_memory; the pressure dop -> mac_pressure_state;
  Samplers::mac -> mac_sample_pressure (unchanged).
- engines/qfn/src/core/expert_source.cpp: host_available_memory's Apple arm -> mac_vm_pages (free + inactive +
  purgeable, as before); free_memory_bytes / the available figure -> mac_host_memory.
- engines/qfn/src/core/conversation_memory.cpp (mac_swap_used, mac_memory_pressure, mac_host_memory) and
  engines/qfn/src/platform/host_telemetry.cpp (mac_process_memory, mac_host_memory): namespace only.
- Removed as dead: strata::core::parse_wired_limit_mib (its only caller was generate.cpp's sysctl string round
  trip) and its 3 load_plan_test checks.
- Include paths: runtime/mem added where "platform/mac/mac_memory.hpp" is now included - engines/qfn/CMakeLists.txt
  (directory scope, so the CUDA/HIP/CPU engine sources and their tests see it), the Metal tree's mtl_rt and
  strata_gpu_metal (PUBLIC), src/ik2/metal's ik2_mtl_rt, and the top tree's saguaro_mem_mac_pressure,
  saguaro_platform_lock (PRIVATE), mem_reconcile_test and mtl_ledger_test.

## 4. Behaviour (no change intended) and the decisions
- Units and unknowns are the old ones (table above). An on-Mac parity probe linked the old header (from HEAD~) and
  the new samplers in one process. Equal: host total/available/free, pressure level/pct, footprint/resident/faults/reads,
  swap, filecache_min, the wired limit, host_footprint heap/other. mac_sample_pressure gave valid=1 with the same
  figures.
- mac_sample_pressure's "valid" is now "the level read was not 0" (the sampler's unknown). Before, it was "the sysctl
  succeeded". The kernel only reports 1/2/4, so the two agree. One more sysctl (the pct) is read when the level read
  fails; the sample is invalid then anyway.
- The wired limit takes generate.cpp's "> 1 PiB is not a limit" guard for every reader. lock.cpp had no such guard;
  int MiB values over 2^30 are not a real machine.
- The file-cache floor uses vm_page_size for every reader. generate.cpp used sysconf(_SC_PAGE_SIZE); both are 16384 on
  Apple silicon (the probe read equal bytes).
- hw.memsize is read once per process (function-local static): fewer syscalls on the serve thread (kv_mem and the
  resident check run there), the same value.
- The footprint-only callers (window proc_mem, the reporter's reconcile and region self-check, the drain's give
  measure) take mac_task_memory instead of mac_process_memory: one getrusage fewer, the same footprint/resident.
  No new syscall anywhere on the serve thread.
- Footprint mode is unchanged: the same once-only vm.self_region_footprint switch, called first by mincore_charged,
  mac_host_footprint and mac_untagged_regions. The reporter thread (02c47b34f) and its 2 s cadence are untouched
  (only the namespaces of its calls changed).
- Not touched, by scope: src/metal/glm_metal.cpp and glm_metal_load.cpp (the GLM Metal engine, another tree) still
  read kern.memorystatus_vm_pressure_level / sysctls themselves. Moving them onto this header is a follow-up for that
  engine's build.

## 5. Tests
- **CPU** (a build-cpu tree configured with MAYA_BUILD_TESTS=ON; test targets built by name, since a full build stops in
  the Linux-only pool.cpp): 17/17 ctests pass. broker 55, giveway_order 69, host_arena 82, host_signals 17,
  kv_grow 21, mac_facts all passed, mac_pressure 57, mem_binding 79, mem_ledger 150, mem_overheads 83,
  mem_planner 268, mem_reconcile 81, mem_worker 88, mtl_ledger 62, pressure 109, unified_drain 120, granule_arena 50.
  saguaro_mem_mac_pressure and saguaro_platform_lock (the libraries) build.
  - Two ctests fail on this Mac at base and here alike, by environment: lock_test ("read_pin_figures: the fake status
    is known" - the Apple arm reads the wired limit, not the fake /proc file, and iogpu.wired_limit_mb is 0 on this
    Mac; the same logic before and after) and gpu_fake_binding_selftest_test (it expects a cuda/linux fake build).
    Neither was in the mu-fixes list.
  - load_plan_test (engines/qfn; not in the top build on a Mac) compiled by hand: 31 checks OK (3 fewer: the removed
    parse_wired_limit_mib).
  - The header off macOS: a TU with __APPLE__ undefined compiles under -Wall -Wextra -Werror, and every sampler answers
    its unknown.
  - The on-Mac parity probe (section 4): old and new samplers equal.
- **Metal:** build-metal/qfn configures and builds against saguaro-beta's third_party (rc 0, saguaro-qfn links; no new
  warnings in the touched files). host_sampler_test and slot_logit_bias_test pass (2/2).

## 6. Live (M2 Max 32 GB, :8091, UD-Q4_K_XL, Option B config pointing exe/cwd at this worktree)
Holds (mac-gpu.sh acquire mu5-samplers / release; :8080 back with 401 after each):
05:37:15-05:55:28 (18 min, mu1-reconcile #1), 05:55:57-05:57:20 (1.5 min, speed #1), 05:57:36-05:59:01 (1.5 min,
speed #2), 05:59:11-06:10:33 (11 min, mu1-reconcile #2). Total 32 min, none over 20. cfg-mufix.json and the two run
scripts (a BETA=this-worktree copy of p3-scenarios-mufix.sh, and a speed script) were deleted afterwards. Run folders
are in /Users/ken/llm/gate-p3exit.

### mu1-reconcile (quiet-point method), run-mu1-reconcile-1220-055915: PASS

| point | ledger MiB | phys_footprint MiB | diff | engine gap | agree |
|---|---|---|---|---|---|
| at-load | 21032 | 21052 | -20 | +19.9 | 0 |
| after-100K | 23882 | 23904 | -22 | +21.8 | 0 |
| after-give-way | 25261 | 25284 | -22 | +22.5 | 0 |
| after-drop | 23991 | 24013 | -22 | +21.9 | 0 |

During movement: read A, 35 engine-gap samples, worst 51.8 MiB; read B, 36 samples, worst 53.6 MiB. grow stalls 0.
(e4653bd96's run: -20 / -22 / -22 / -22, worst 67.7 / 53.4.)

The first run (run-mu1-reconcile-1220-053722) had the same figures: -20 / -21 / -22 / -22, engine gap agreeing within 0
MiB, movement worst 52.9 / 53.3. But its last two points timed out waiting for a quiet moment (240 s), so the script
said FAIL. The cause was not the engine. After the arena's regrow at 05:45:37, macOS went back to warn at 37 %
available and stayed there for 10 minutes. The monitor posted a 1.5 GB ask every 2 s (pressure_mac_give, as designed),
and the drain declined each one (mem.unified_skip available_pct=37 bar=30; the arena held at 14.40 GB). The quiet
detector counts a posted ask as movement, so no quiet moment came. The rerun got macOS's clear and passed. A possible
method change for the scenario: count only the asks that were run (unified_give / coalesce), not the posts. That change
was not made here.

### Speed: 4 fresh greedy 400-token stories (the steady figures are runs 3-4)
- run-speed-mu5-1220-055740: 33.5 / 44.2 / **46.5 / 47.4** tok/s - within the 46.6-47.9 band (46.5 is 0.2 % under its
  low end). Only the load-time warn (pct 35, every build has it) showed up; the arena was back to 14.40 GB before run 2.
- The first try, run-speed-mu5-1220-055601: 38.5 / 44.6 / 43.2 / 43.2. During run 3, macOS raised a real warn at
  pct=10. The arena gave 1.5 GB, ran at 12.90 GB through runs 3-4, and regrew at 05:57:00. This is REPORT-mac-mu-fixes
  section 5's "arena short -> 42-43 tok/s" class, caused by the machine's memory that minute, not the change (the
  decode path is untouched, and the samplers read identically).

### /metrics (engine section)
saguaro_grow_stall_total 0; saguaro_step_host_seconds_decode 0.000207 s and _prefill 0 after the speed runs (0.000160 /
0.213 after the 100K reads); saguaro_reconcile_footprint_gap_bytes about 19.8 MiB.

Free disk: 71 GB after (78 before). The build-cpu test tree was removed; build-metal/qfn stays.
