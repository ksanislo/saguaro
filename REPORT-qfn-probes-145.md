# REPORT-qfn-probes-145 - Qwen on the host: S5's probes, config, turbo, obs and identity from the shared parts

Base: int-145-prep (a13b49abf2), the map's own base (ref/MAP-qfn.md). One branch; the map's S5 carried out as its
largest delete-able part (the plan's rule 9) plus the step's audit, the side-by-side figures and the CPU/CUDA/HIP
gates. No GPU of any kind was used: no card test binary, no engine start, no nvidia-smi/rocm-smi load. The card
runs are the manager's (section 6). Two commits: the step (87e0f4d40e) and this report.

## What changed

The host's load path (QfnEngine::load, models/qfn/qfn_engine.cpp) and the engine-internal host files still call
the engine's probe/config/turbo/obs/identity units directly, and the shared parts have no seat for the
family-specific halves of five of them (the stall-report phases and the adapt_* gates, the turbo refusals under
--repeatable / SAGUARO_ROUTE_PRIOR, the engine's read-once env knobs, the session park preflight, the Options
struct the family's load fills). This step moves the five units the host needs but the shared parts do not yet
seat into the family seat (models/qfn - the S8 accounting: what lands there is no longer old), deletes the one TU
that compiled nothing, and takes the five archives with them. What stayed and why, with the exact dependency, is
section 3.

Six TUs / 716 lines (the map's line convention - a file whose last line carries no trailing newline counts one
more; 713 by plain newline count) left engines/qfn's compile set, in the step's commit:

| File (engines/qfn, base lines) | Now | Where it went |
|---|---|---|
| src/config/options.cpp (87) | models/qfn/qfn_options.cpp | the family seat; rides SAGUARO_QFN_SRC_PROGRAM (both backends compile it); strata_config gone |
| src/config/env.cpp (172) | models/qfn/qfn_env.cpp | same; the 13 allowlisted reads moved with it (config/env_reads_allow.txt re-paired, same names) |
| src/turbo/registry.cpp (90) | models/qfn/qfn_turbo_registry.cpp | same; strata_turbo gone; registry_test compiles it directly |
| src/obs/batch_stall.cpp (132) | models/qfn/qfn_batch_stall.cpp | same; strata_obs gone |
| src/conv/session_identity.cpp (226) | models/qfn/qfn_session_identity.cpp | same; strata_conv gone (it was GPU-gated; the program list's targets are) |
| src/exec/stage_serve.cpp (9) | deleted | the 9-line include-only seat of the header-only StageServe / StagePools templates - generate.cpp instantiates them itself, the host uses the header's inline spin_pause; strata_exec gone with it |

The five headers stay engines/qfn's (include/saguaro_qfn/{config,turbo,obs,conv}/): generate.cpp and the engine's
own headers include them (admission_parse.hpp, batch_stats.hpp, read_beat.hpp, yarn.hpp, numa_placement.hpp reach
registry.hpp / batch_stall.hpp / options.hpp), so the unit's interface stays put until the folder deletion (S10)
while its implementation leaves the engine. One copy each, both backends: the TUs ride
SAGUARO_QFN_SRC_PROGRAM (cmake/qfn_host_sources.cmake), the list the strata target and the model host's
saguaro_qfn_host already share - the binding_selftest.cpp precedent. No wrapper, no second copy: the engine's
copies are gone; the strata target's link line lost the five archives (engines/qfn/CMakeLists.txt), the five
add_library blocks are deleted, and backend_metal.cmake's strata_metal_host lost the five variables - the files
ride the program list there under metal_compat like the rest.

The old program (saguaro-qfn, the strata target) still builds: generate.cpp's calls are unchanged - the same
symbols, one TU away - and the CUDA build's strata binary is its proof (the moved objects sit in both
qfn/CMakeFiles/strata.dir and CMakeFiles/saguaro_qfn_host.dir). It still runs until its switch-over (a run needs
a card - the manager's, section 6).

Config ledger, same commit: config/env_reads_allow.txt re-paired by the tool's own --write (the 19 moved
(file, name) pairs; the one out-of-scope line --write would have added - the pre-existing
tools/gate/small_ram.py SAGUARO_IK2_SLOT_DIR - reverted, the base's red stays the base's, section 4);
config/names.csv's 20 rows for the moved reads re-pointed to the new paths with the reads' current lines (the
full names_scan.py --csv regeneration was NOT taken: it would have dragged in ~4,000 lines of pre-existing line
drift across the tree - the committed CSV is stale against the base everywhere, e.g. generate.cpp and saguaro.py
line numbers - outside this step; names_check.py's own result is unchanged by the move: the same 63 pre-existing
problems, none of them a moved read).

## 1. The audit - who uses each file S5 names (plan step 1)

Marks: HOST = compiled into saguaro-model (the host's load path or the libraries it links); STRATA = the old
program only (generate.cpp's main/serve loop); TEST = a test target; the driver (serve/qfn_engine.py) spawns the
binary and names no C++ file - its Turbo is serve/turbo_live.py's, the wire's; platform columns: the build the
file compiles in.

### The six this step moved or deleted

| File | HOST users | STRATA users | TEST | CUDA | HIP | Metal | Windows |
|---|---|---|---|---|---|---|---|
| config/options.cpp (apply_repeatable, parse_i64_list) | qfn_engine.cpp (the load's Options), load_helpers.hpp; the header also rides platform/numa_placement.hpp + obs/batch_stats.hpp (types) | generate.cpp (main()'s parse, the --repeatable mapping) | repeatable_test drives the header's apply() directly | strata + host (was strata_config) | same | strata_metal_host + strata | CUDA/HIP branch |
| config/env.cpp (the 13 read-once knobs) | qfn_engine.cpp (~20 reads: elastic slots/idle, ckpt pool/threads, slot grid/ckpt-move/copy-batchsync, KV-VRAM-elastic, MTP reserve, pipe byield) | generate.cpp (the same knobs + more) | none dedicated (the knobs gate engine behaviour) | strata + host | same | same | same |
| turbo/registry.cpp (Turbo, turbo_key, the drop/skip refusals, g_turbo_*) | qfn_turbo.cpp (the host's TurboState), qfn_host_engine.cpp (the wire's per-request Turbo -> drop/skip), qfn_engine.cpp; the header also rides serve/admission_parse.hpp + obs/batch_stats.hpp | generate.cpp (the request line's turbo_drop=/turbo_skip= parse, the refusals) | registry_test (CPU) | strata + host | same | same | same |
| obs/batch_stall.cpp (stall_report, adapt_nowait/lag/overlap/evict_sync, g_req_vram_free_mib) | qfn_tier.cpp (the adapt gates), qfn_host_engine.cpp (stalled() -> stall_report), qfn_engine.cpp; the header also rides serve/read_beat.hpp + conv/session_identity.hpp + conv/yarn.hpp | generate.cpp (BatchStallWatch/Phase x20+, stall_report, the adapt gates, the #2065 line) | watchdog_test (the header's types) | strata + host | same | same | same (stall_report's MiniDump arm) |
| conv/session_identity.cpp (session_identity, ckpt_use, park_ss, park_draft, disk_checks_of) | qfn_engine.cpp (the load's park/spill preflight) | generate.cpp (the same, the park tick) | park_stage0_device_test (a generate.cpp source scan) | strata + host (was strata_conv, GPU-gated) | same | same | same |
| exec/stage_serve.cpp (the StageServe/StagePools compilation seat) | none - the host uses the header's inline spin_pause (qfn_read/step/host_engine/split) | generate.cpp instantiates the templates itself | none | was strata_exec | same | was a metal_host entry | - |

### The eight this step leaves (section 3's dependencies)

| File (base lines) | HOST users | STRATA users | TEST | The shared part that would take it |
|---|---|---|---|---|
| platform/memory.cpp (344) | pinned.cu (lock_resident_ranges, gpu_shared_memory_budget, prefault_writable, total_physical_memory), expert_source.cpp (lock/unlock, advise_willneed, read_ahead_enabled, total_physical_memory), ngram.cpp (lock/unlock), load_helpers.cpp + qfn_engine.cpp (total_physical_memory) | generate.cpp (proc_io_sample, memlock_limit_text, gib_text, ...) | memory_test, platform_memory_test | maya::platform::memory.hpp covers lock_resident/unlock_resident only |
| platform/numa.cpp (218) | pinned.cu, layer.cpp, expert_source.cpp (numa_spans, numa_resident_by_node, numa_node_cpus), qfn_engine.cpp, load_helpers.cpp; park_numa.cpp + numa_place.cpp leave at S2 | generate.cpp | numa_test, platform_numa_test | runtime/mem's planner + host_plan.hpp book the node facts; no shared bind/map seat |
| platform/numa_cpus.cpp (112) | pool.cpp (strata_kernels_cpu), expert_source.cpp, numa_placement.cpp, qfn_engine.cpp | generate.cpp | numa_cpus_test | none |
| platform/pcie_probe.cpp (288) | qfn_prompt.cpp, qfn_tier.hpp (PcieAuto), qfn_engine.cpp | generate.cpp | pcie_fast_link_test | host_plan.hpp probes the card facts, not the H2D GB/s probe or the pool affinity |
| platform/numa_placement.cpp (113) | qfn_engine.cpp (the load's placement call) | generate.cpp | - | host_plan.hpp books the placement; the engine's load still places itself |
| platform/host_telemetry.cpp (239) | qfn_prompt.cpp (mem_sample, drive_read_gbps), qfn_engine.cpp (launch_blocking, mem_sample, on_rotational_disk), qfn_batch_stall.cpp (stall_report's stage_text/disk_wait_threads/mem_sample) | generate.cpp | - | runtime/serve's metrics do not cover the disk/IO probes |
| platform/direct_file.cpp (373) | ngram.cpp, ple_reader.cpp (strata_kernels) | generate.cpp (the PLE reader) | ple_reader_test, ple_reader_stress_test, direct_file_async_test (the shared twin's) | maya::platform::DirectFile exists but lacks the IO-thread pinning (strata::aux_cpus) and the macOS F_NOCACHE arm |
| exec/split_search.cpp (688) | qfn_engine.cpp (run_split_search, stage_of, carve_bytes, gdn_snapshot_bytes, stage_room), qfn_tier.cpp (stage_of x2) | generate.cpp | - | runtime/exec's choose.hpp - the map's D8: "the engine's split search stays the engine's until then" (the family's layouts are not wired into exec::choose, M1/S7) |

## 2. Same numbers (plan step 3)

The plan's figures are the mem::Planner's table verdicts - the work / offload / pinned bytes, the slots and the
context - over the test configs (tests/mem_planner_test.cpp's fixtures: mangonel 4xT4 16x1M, mortar 9070 XT 2x1M,
Paul P40 2x512K, the Mac 2x512K, and the two small-PC cases fb32929e75 added - Qwen4 and Qwen3.8-Flash-Next on an
8 GB card + 16 GB RAM). The step touches none of the planner's inputs (runtime/mem, app/model_host and the
fixtures are untouched), so the figures cannot move; they are pinned in the test, and the test was run before and
after the change - byte-identical results:

| Run | mem_planner_test |
|---|---|
| before (base build) | 294 checks OK |
| after (changed build) | 294 checks OK |

The pinned figures both runs verify (tests/mem_planner_test.cpp:470-602 and :150-183 - the test's own constants,
unchanged by this step): mangonel valid, 16 x 1M, 17 slots x 1,048,576 cells, pinned K/V 207,064,399,872 B
(192.84 GiB), window 6,470,762,496 B, weights 1,407,835,755 B, experts 23,311,270,389 B all in VRAM, host
242,558,278,042 B; mortar valid, 2 x 1M, 3 slots, pinned 36,540,776,448 B, TTM-bound pinned capacity
49,000,000,000 B, experts VRAM 12,590,024,699 + RAM 10,721,245,690; Paul valid, 2 x 512K, 3 slots, pinned
18,270,388,224 B (17.02 GiB), experts VRAM 20,982,827,003 + RAM 2,328,443,386; the Mac over-allocated (flagged,
not refused): 3 slots x 524,416 cells = 24,599,305,728 B against the 26,843,545,600 B cap, short 2,384,821,355 B,
every expert from SSD; the small PC valid for Qwen4 (experts VRAM 3,802,957,819 + RAM 10,601,103,360 + SSD
8,907,209,210, pinned need 2,283,798,528 B) and refused for Qwen3.8-Flash-Next (short 1,972,660,637 B,
"device 0"). The engine's own load-time figures are unchanged by construction: the five moved TUs are
byte-identical apart from their header comments, and no call site changed.

## 3. What stayed and why - the exact dependency (plan rule 9)

S5's full -3,091 needs platform/* (1,687) and split_search (688) to leave too. They cannot leave yet, for one
reason each, both reading the same fact - the host's load path and the engine-internal host files still call them,
and the shared parts have no seat for what they do:

1. platform/memory.cpp, numa.cpp, numa_cpus.cpp, pcie_probe.cpp, numa_placement.cpp, host_telemetry.cpp,
   direct_file.cpp (1,687): the host build's own files call them - pinned.cu (the lock/range/prefault trio, the
   VRAM budget), expert_source.cpp (the NUMA spans, the residency counts, the willneed advice - S3's file),
   layer.cpp (numa_bind/numa_map), weights.cpp + native_dense/head.cpp + mtp.cpp (advise_willneed), pool.cpp (the
   CPU pool's pinning), ngram.cpp + ple_reader.cpp (DirectFile, lock/unlock), qfn_prompt.cpp + qfn_tier.hpp (the
   PCIe probe, PcieAuto, mem_sample, drive_read_gbps), qfn_engine.cpp (the load's probes and its NUMA placement).
   The shared maya::platform::memory.hpp seats only lock_resident/unlock_resident; the shared DirectFile lacks the
   IO-thread pinning and the macOS arm (merging it is M2's - the PLE reader's seat - and the pinning is a
   behaviour the Mac reads depend on); host_plan.hpp books the card facts but is not a seat for the engine's
   load-time probes. park_numa.cpp + numa_place.cpp (numa.cpp's riders S2 removes) and expert_source.cpp (S3's)
   leave with their steps; until S2/S3/S8 rewire those callers, the probes stay compiled.
2. exec/split_search.cpp (688): the map's D8 says it itself - "the engine's split search stays the engine's until
   then": the family's layouts are not wired into runtime/exec's choose.hpp (M1, S7's step), and QfnEngine::load +
   qfn_tier.cpp call run_split_search/stage_of for the layer split the host serves. Removing it now would leave
   the host's multi-card load without its split search.

So this step is S5's largest delete-able part: the five units the shared parts do not seat yet move to the family
seat (the S8 accounting - no longer old), the dead TU goes, and the probes + the split search stay with their
exact dependencies named. The remaining S5 work rides S2's (park_numa/numa_place/vmm), S3's (expert_source), S7's
(the split search, with M1's layouts) and S8/S9's (the kernel/pool riders) - it is not a step of its own.

## 4. Tests run and their results (no GPU)

CPU, one module at a time, before and after (the engines/qfn standalone configure - scratch/build-qfn-cpu - and
the top configure - scratch/build-cpu - both Ninja Release, MAYA_BUILD_TESTS=ON):

| Module | Before | After |
|---|---|---|
| registry_test (engines/qfn) | OK | OK (now compiles models/qfn/qfn_turbo_registry.cpp) |
| watchdog_test | ok | ok |
| park_stage0_device_test | 45 checks OK | 45 checks OK |
| qfn_lookup_test | OK | OK |
| qfn_faults_test | OK | OK |
| mem_planner_test (top) | 294 checks OK | 294 checks OK |
| qfn_spec_test | OK | OK |
| qfn_engine_test | OK | OK |
| qfn_store_test | OK | OK |
| qfn_host_slot_test | 110 parks, 120 points put back, 19 growths, 1002 windows cut: OK | same |
| qfn_open_windows_test | 3047 windows put aside in 2 areas, 205 chats gone, 729 verdicts twice: OK | same |
| qfn_arena_host_test | OK | OK |

The top CPU build after the change is byte-identical to the base's ("ninja: no work to do" - engines/qfn joins the
top build only under a GPU backend, and the moved files are not in the qfn_model library), so the full 291-test
ctest - which the int-145-prep review ran green at this base - re-tests binaries this branch does not touch; the
plan's named modules above are the change's proof, run one at a time. The five removed archives are gone from the
engines/qfn build graph (ninja -t targets: 0 strata_turbo/obs/config/conv/exec; the strata_* set left:
kernels_cpu, model, platform, sched, spec).

Serve suite (the map names it; one module per process, venv python): **177/177 passed, 0 failed**
(scratch/serve-suite-results.txt).

Env-read gates (RULES 12-28's chain for the moved reads):
- tools/check_env_ban.py: rc 1 on exactly one site - tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR - the
  pre-existing base red (the int-145-prep review disclosed the same; the pair is absent from the base allowlist
  and the file is untouched here). The 19 moved pairs are re-paired, none new, none stale.
- tools/test_check_env_ban (venv python): 12/13 - the one failure is that same small_ram site
  (test_the_tree_passes_today), pre-existing at base, not this branch's.
- serve/test_legacy_env_warn (venv python): 18/18 OK. tools/test_settings_doc: OK.
- tools/gen_env_switch_table.py --check: rc 0 (the scan is by name over src/ engines/ models/qfn runtime/mem -
  the move changes no name; serve/env_switches.py unchanged). tools/gen_settings_doc.py --check: rc 0
  (docs/SETTINGS.md unchanged).
- tools/names_check.py --check: the same 63 pre-existing problems as at base (glm/serve/tools names the committed
  CSV never carried); none of the 19 moved reads is flagged.

CUDA build (scratch/build-cuda: nvcc 13.1, -DCMAKE_CUDA_ARCHITECTURES=75, MAYA_GGML_DIR + SAGUARO_QFN_GGML_DIR
the pinned toolchain /data/llm/toolchains/llama.cpp-3cf03257 - third_party/llama.cpp is a stub in this
distribution - SAGUARO_QFN=ON, SAGUARO_QFN_HOST=ON, tests off, nice -n 10 -j 6): **rc 0, 444/444 edges**, both
targets linked - saguaro-model (205 MB, the host with the engine) and qfn/saguaro-qfn (118 MB, the old program);
re-run says "no work to do". **Zero warnings in any changed file** (the 332 warning lines are all in unchanged
files). The build was interrupted once mid-flight by something outside this session and resumed incrementally to
completion.

HIP syntax (tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml the pin --arch gfx1201 -
the one-time configure's database, scratch/hip-syntax/configure/compile_commands.json, 762 entries; the tool's
static scan - the beta.11 strata_exec class - runs clean on the changed CMake before the configure; the full
668-file sweep was stopped after the configure per the brief and is the integration's): the five moved files each
carry two database entries (the strata target's and the model host's - distinct commands), all ten run
-fsyntax-only with the entry's own flags: **10/10 rc 0 for gfx1201**. registry_test.cpp and stage_serve.cpp have
no database entry (the configure runs the tests off; the file is deleted) - no HIP part. The CMake files are not
C-family. The headers did not move, so no exposure-TU trace is owed.

The Metal backend's CMake change (the five variables off strata_metal_host; the files ride the program list under
metal_compat) is not build-verified here - no Apple toolchain on this box - the Mac CI job is the referee; the
change is the same shape the CUDA/HIP side made, and the program list's targets carry metal_compat exactly as
strata_metal_host's did.

## 5. Old lines before/after (the report's metric)

`ninja -t inputs saguaro-model` (scratch/build-cuda, the SAGUARO_QFN_HOST=ON configure - the plan's named
referee), engines/qfn sources only:

| | files | lines (newline count) |
|---|---|---|
| before (the same list with this step's six files back at their old paths) | 169 | 114,569 |
| after (measured) | 163 | 113,856 |
| delta | -6 | -713 (-716 in the map's convention) |

The five moved TUs remain build inputs under models/qfn (the family seat - counted after the move, not before);
stage_serve.cpp is gone outright. Cross-reference: ref/MAP-qfn.md:10's derived count at this base is 167 TUs /
114,436 lines - the map's closure script traced the qfn_host path (strata's sources minus generate.cpp over the
strata_* libraries plus sampler.cu), while `ninja -t inputs` lists the whole saguaro-model closure (it also
carries the nemochonk family's borrow of the qfn CPU kernels, and counts differently on files whose last line
carries no trailing newline); the map itself names `ninja -t inputs` at integration the referee (its open
question 1), and the drift it warned about (~2 files / ~200 lines of base movement) is the same order as the
difference here.

## 6. Card runs owed (the manager's - none run here)

- The old program (saguaro-qfn) still runs until its switch-over: G1 greedy-identical (short, then 32K/120K) and
  the engine's parity gates on the RULES targets (1x/2x/4x T4 - P2P only inside 0-1 / 2-3, 1x P40 sm_61, 1x RX
  9070 XT gfx1201). The moved TUs are byte-identical, so the run is a formality - but the strata target's link
  changed (five archives gone), so a card run vouches for it.
- The host (saguaro-model, SAGUARO_QFN_HOST=1): G1/G4/G3 per QFN-ON-HOST's list - the host library's source list
  changed (the five TUs ride it now), so the host's card gates vouch for the move on the served path.
- The 668-file HIP syntax sweep at integration (the configure's database is here; the sweep was stopped per the
  brief). The Mac build (the Metal CMake change above) rides the Mac CI job.

## 7. Open questions

1. The five moved units' headers stay engines/qfn's (generate.cpp and the engine's own headers include them);
   they move with the folder deletion at S10, or earlier if a step severs the engine's last includer. The
   implementation is already the family's - the split is interface/implementation, not a second copy.
2. The shared seats the plan names for these units (runtime/serve's metrics for the stall report, the host config
   for the env knobs, runtime/conv for the park preflight) do not exist for the family-specific halves; creating
   them is invention the map's D8 does not yet scope ("what the part lacks today" names only the split search's
   layouts). When they land, the family seat's copies move again - the accounting stays the same (what lands in
   runtime/ is shared, what lands in models/qfn is the family's).
3. names.csv is stale against the base everywhere (~4,000 lines of drift the full regeneration would carry);
   this step re-pointed only the moved reads' 20 rows. The full re-generation is a reviewed diff of its own (the
   scanner's rule), not part of this step.
4. check_env_ban's small_ram.py site stays red at base (the int-145-prep review's evidence stands); --write would
   allowlist it, which is the IK2 migration's work, not this step's.
5. The map's S5 expected -3,091; this step delivers -716 (the five units + the dead TU). The remaining -2,375
   (platform 1,687 + split_search 688) is blocked on S2/S3's caller rewires and M1/S7's layouts - section 3 names
   each caller. If the manager wants the probes gone sooner, the direct_file merge (the shared twin gaining the
   pinning + the macOS arm, then ngram.cpp/ple_reader.cpp switching to maya::platform::DirectFile, -373) is the
   one piece that needs no other step - but it changes the IO threads' affinity on the Mac, so it wants a card
   run of its own.

Rules checked: ref/RULES.md - 5 (QFN is the reference: the moved units are QFN's own, verbatim; the shared parts'
seats are quoted where they exist - runtime/sched's stalled() hook, runtime/conv's Store, maya::platform), 7 (no
new switch: the move is behaviour-identical by construction, the outputs cannot change), 8 (no new buffer),
12-28 (the env-read chain run in full; the report-file rule met by the manager's own instruction to commit this
report - the standing named-path -f pattern the int-145-prep and glm-dead reports used; repo_tidy's regex will
count this tracked report like the ones before it). No card used, no path outside the repo, no secrets, no
`git add -A`, nothing pushed (the manager's job). Scratch under scratch/ only (the build dirs, the logs, the
inputs list, the serve-suite results); relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no
sub-agents; the test modules run one at a time; no Co-Authored-By/Claude-Session/Assisted-by lines.