# qfn_host_sources.cmake - engines/qfn's ONE source list (MU-8, PLAN-migration P4 item 5).
#
# Every host source the GPU builds (CUDA / HIP) and the Metal backend compile, listed once here with the
# per-backend seats named apart: the CUDA / HIP targets (strata_core ... strata below) and the Metal backend
# (cmake/backend_metal.cmake) both assemble their targets from these variables, so a source moves once and both
# builds see it - metal/'s old hand-kept SAGUARO_METAL_HOST_SOURCES list (deleted with metal/CMakeLists.txt) is
# gone.  The variables are plain lists of paths relative to engines/qfn; the Metal backend's additions that have
# no CUDA / HIP seat (the Mac-only sources) live in SAGUARO_QFN_SRC_METAL_EXTRA.
#
# A backend's set is the shared list plus its own seat:
#   CUDA / HIP: SAGUARO_QFN_SRC_ENGINE_CUDA  (the .cu seats, the CUDA step, the CUDA-only units)
#   Metal:      SAGUARO_QFN_SRC_ENGINE_METAL (step_metal.cpp) + SAGUARO_QFN_SRC_METAL_EXTRA

# strata_core (GPU runtime): the device, the pinned memory, the NUMA placement and the graph / weights / layout
# hosts.  The Metal backend compiles the same seats (device.cu / pinned.cu as CXX under metal_compat, set with
# set_source_files_properties in backend_metal.cmake).  P4 split's M2 (PLAN-p4-qfn-host-api step 2; the merge with
# qfn-mu8-one-cmake) seats pcie_probe.cpp + numa_placement.cpp here - not CPU-only (the probe times real
# host->device copies, the placement asks the card's NUMA node), so they ride strata_core's PUBLIC GPU runtime
# link exactly like graph.cpp's host translation unit does, and the Metal backend compiles them under metal_compat
# like the rest of this list.
set(SAGUARO_QFN_SRC_CORE
  src/core/device.cu
  src/core/pinned.cu
  src/platform/memory.cpp
  src/platform/numa.cpp
  src/platform/numa_cpus.cpp
  src/platform/pcie_probe.cpp
  src/platform/numa_placement.cpp
  src/core/numa_place.cpp
  src/core/park_numa.cpp
  src/core/graph.cpp
  src/core/weights.cpp
  src/core/layout.cpp)

# qfn-probes-145 (S5): the config/ leaf (P4 split's M1; the map's R85/R09/R13/R05) left engines/qfn's strata_config
# archive for the family seat - the two TUs are now models/qfn/qfn_options.cpp + qfn_env.cpp and ride
# SAGUARO_QFN_SRC_PROGRAM below (both backends compile them); the headers stay engines/qfn's (generate.cpp and the
# engine include them too).  SAGUARO_QFN_SRC_CONFIG is gone with the archive.

# The engine's composed host sources - the seat both backends share.  (The comments of the old lists ride the
# files' history; the units' PLAN tags stay in engines/qfn/CMakeLists.txt at the targets that link them.)
#   X2: qfn_prefetch.cpp is the decode-side guess's host bookkeeping, no device calls.
#   MU-6a: step.cpp is the Step interface's one model step (model_step); each backend seats its own step file
#   (step_cuda.cpp / step_metal.cpp) in its own set below.
#   p3-binding-probe: binding_selftest.cpp is the one TU that defines saguaro::mem::binding_probe, which
#   generate.cpp calls unconditionally - it joins each backend's host archive beside vmm.cpp, whose no-VMM
#   stubs it calls.
set(SAGUARO_QFN_SRC_ENGINE
  src/core/layer.cpp
  src/core/session.cpp
  src/core/expert_source.cpp
  src/core/remote_experts.cpp
  src/core/qfn_prefetch.cpp
  src/core/expert_cache.cpp
  src/core/native_head.cpp
  src/core/native_dense.cpp
  src/core/verify.cpp
  src/core/mtp.cpp
  src/core/mtp_pass.cpp
  src/core/peer_experts.cpp
  src/core/arch_defaults.cpp
  src/core/vmm.cpp
  src/core/devnotes.cpp
  src/core/step.cpp
  src/program/overrides.cpp      # PLAN-p3-conv-owned-kv item 2: SAGUARO_OVERRIDE's gates (CFG-2/CFG-3), CUDA-free
  src/program/slot_binding.cpp   # PLAN-p3-conv-owned-kv item 2: the K/V binding's verdict (PERF-7) + the override
  ../../runtime/mem/src/binding_selftest.cpp)

# qfn-saves-145 step 2: the engine's session-persistence files - the map's six less conversation_memory (header-only
# since step 1, its .cpp gone from every build's inputs).  They leave the host's build here: saguaro-model reaches its
# saves, checkpoints, park and shared openings through runtime/conv's Store (the map's D2, proven by qfn_store_test),
# and step 1 cut the last wires that reached these (qfn_engine.cpp's seven session includes, step_cuda's window
# checkpoint); step 2 cut the last one - read_run.cpp's checkpoint path, by moving the region's five read-beat
# accessors to src/sched/read_beats.cpp, so the host's one call into the region (qfn_read.cpp's br_dec_windows)
# pulls that object out of strata_sched and not read_run.o, whose inline checkpoint wrappers reach
# conversation_state.cpp (the wire was link-time only: the checkpoint path's only live caller is generate.cpp,
# which the host does not compile).  So the five compile into the engine only - strata on every backend, and the
# engine's three conversation tests - and NOT into saguaro_qfn_host: that archive assembles
# SAGUARO_QFN_SRC_PROGRAM minus generate.cpp and links strata's LINK_LIBRARIES (its _qfn_program_libs), and this
# list rides strata's SOURCES, which the host does not take.  The host TUs call none of these five (step 1
# verified; control_vectors.cpp's session digest is SessionIdentityBuilder, header-only since step 1, whose inline
# bodies reach rotl/round1/load64 and SessionHasher - no function defined here), so the host links without them.
# The only callers left are generate.cpp and session_identity.cpp (strata_conv), both engine-side - strata
# resolves them from this list, and the host never pulls session_identity.o in (only generate.cpp references it,
# and generate.cpp is not compiled into the host).  The engine's other session tests (conversation_file_test,
# session_dir_test, session_log_test, session_log_hash_test, turn_save_test, idle_host_ram_test, write_pacer_test,
# stop_save_backlog_test, loop_adapter_test) compile the files they exercise directly as their own sources and
# never linked strata_engine, so this list's change does not reach them.  strata keeps the five until S10 folds
# the engine's session away entirely.
set(SAGUARO_QFN_SRC_SESSION
  src/core/conversation_snapshot.cpp
  src/core/conversation_state.cpp
  src/core/conversation_file.cpp
  src/core/session_dir.cpp
  src/core/session_log.cpp)

# qfn-kv-145 step 2 (the map's S2, D3): the engine's elastic K/V driver - KvRoom, models/qfn's one file that is
# the engine's K/V growth (--kv-grow: the K/V pools hold physical memory only for the cells the requests reach,
# the expert cache's slots giving the room, qfn_kv_room.cpp's ensure/trim) - leaves the model host's build here.
# The host's K/V is runtime/conv's Store's: the parts grow (Store::ensure_cells), the window slides a long chat's
# older cells to the host tier and an idle chat parks (store.hpp:35's window rule; the family's side of it is
# models/qfn/tests/qfn_store_test.cpp) - and KvRoom's only caller is generate.cpp's main()
# (src/program/generate.cpp:997, its include at :276), which the host does not compile; no host TU names KvRoom.
# So it rides the strata program's SOURCES - both backends' strata target, the SAGUARO_QFN_SRC_SESSION seat's
# shape - and NOT saguaro_qfn_host's.  strata keeps it until S10 folds the engine's K/V growth away with
# generate.cpp.  (The host's other wires to the engine's memory files - the expert cache's VMM arena, the load's
# vmm reads, numa_placement's NUMA calls - stay: they need the shared VMM range layer and the NUMA seats
# runtime/mem does not carry on this base yet; the report names them.)
set(SAGUARO_QFN_SRC_KVROOM
  ../../models/qfn/qfn_kv_room.cpp)

# The CUDA / HIP seat of the engine: the .cu companions and the CUDA-only units.  (remote_expert_opt.cu,
# mtp_gguf.cpp, dflash2.cpp, dmtp.cpp and nv_defaults.cpp are the CUDA / HIP tree's; conv_chunks.cpp is
# PLAN-p3-conv-owned-kv's conversation-owned K/V chunks - the Metal build's step owns its K/V and does not
# compile it; step_cuda.cpp is MU-6a's CUDA/HIP step.)
set(SAGUARO_QFN_SRC_ENGINE_CUDA
  src/core/remote_expert_opt.cu
  src/core/mtp_gguf.cpp
  src/core/dflash2.cpp
  src/core/dmtp.cpp
  src/core/nv_defaults.cpp
  src/core/step_cuda.cpp
  src/program/conv_chunks.cpp)

# The Metal seat of the engine: MU-6a's MetalStep, which wires strata::metal_engine (window.cpp,
# strata_metal_kernels) behind the Step interface.  model_step() is MetalStep here; step_cuda.cpp is not.
set(SAGUARO_QFN_SRC_ENGINE_METAL src/core/step_metal.cpp)

# The prompt path's host seat: prefill.cpp compiles in every backend (strata_prefill on CUDA / HIP beside
# gemm.cu / kernels.cu; the Metal host archive on its own - the .cu kernels are the CUDA / HIP tree's).
set(SAGUARO_QFN_SRC_PREFILL_HOST src/prefill/prefill.cpp)

# The direct-file host: on CUDA / HIP it lives in strata_kernels beside the .cu kernels; the Metal host archive
# compiles it too.  qfn-drafts-145 (S6): ngram.cpp and ple_reader.cpp left this list for the family seat
# (models/qfn/qfn_ngram.cpp + models/qfn/qfn_ple_reader.cpp, SAGUARO_QFN_SRC_PROGRAM below - the host's PLE layer
# and its reader are the family's; ple.cu still shares the geometry constants through the header, and the reader
# keeps strata::platform::DirectFile - the engine's twin of the top tree's, with the worker pinning and the macOS
# branch, arch14-platform-dup.md's one-copy job is a later platform pass, not this one).
set(SAGUARO_QFN_SRC_NGRAM
  src/platform/direct_file.cpp)

# P4 item 1's units, one variable each - the strata_spec / _sched / _platform / _model / _mem / _serve libraries on
# CUDA / HIP, the Metal host archive's entries on Metal.  qfn-probes-145 (S5): _turbo / _obs / _conv / _exec left with
# their archives - registry.cpp, batch_stall.cpp and session_identity.cpp are now models/qfn TUs riding
# SAGUARO_QFN_SRC_PROGRAM below, and stage_serve.cpp (the 9-line include-only seat of the header-only StageServe /
# StagePools templates) is gone: generate.cpp instantiates those templates itself, so no TU needed them.
# qfn-drafts-145 (S6): df2_vram_note's implementation left draft_glue.cpp for the family seat
# (models/qfn/qfn_draft_glue.cpp - the host's only strata::spec call, qfn_engine.cpp's --draft dflash2 failure
# path; it rides SAGUARO_QFN_SRC_PROGRAM below).  What stays here is the old program's: the host's copied-text
# drafter is the runtime's shared SuffixDrafter / DraftPolicy now (models/qfn/qfn_lookup.hpp), so strata_spec is
# linked by the strata target only until S10 - no spec TU is in saguaro-model's inputs after this step.
set(SAGUARO_QFN_SRC_SPEC
  src/spec/suffix_drafter.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp
  src/spec/draft_source.cpp
  src/spec/draft_glue.cpp)      # P4 item 1: the drafting glue moved out of generate.cpp (df2_vram_note's body: models/qfn)
set(SAGUARO_QFN_SRC_SCHED src/sched/group_policy.cpp)
# P4 item 1's nineteenth unit: the ReadPipeline's read/run - not CPU-only (it compiles under the GPU gate on
# CUDA / HIP and under metal_compat on Metal); both backends compile it.  qfn-saves-145 step 2: read_beats.cpp
# (the region's five read-beat accessors, moved out of read_run.cpp so the host's br_dec_windows call does not
# pull read_run.o - and with it the checkpoint wire to conversation_state.cpp - into the host's link).
set(SAGUARO_QFN_SRC_SCHED_GPU
  src/sched/read_run.cpp
  src/sched/read_beats.cpp)
set(SAGUARO_QFN_SRC_PLATFORM src/platform/host_telemetry.cpp)
set(SAGUARO_QFN_SRC_MODEL src/model/control_vectors.cpp)
set(SAGUARO_QFN_SRC_MEM src/mem/chunk_plan.cpp)
set(SAGUARO_QFN_SRC_SERVE
  src/serve/admission_parse.cpp
  src/serve/read_beat.cpp)

# The strata program (OUTPUT_NAME saguaro-qfn on every backend): generate.cpp and the evictables' glue, the
# layer split's search and the platform lock library's one source.
# qfn-host-u1a-143 (unit 1a): the load entry - main()'s argv/settings/env resolution moved verbatim into
# QfnEngine::load() (models/qfn/qfn_engine.hpp); generate.cpp keeps the seat (the load() call + the
# LoadState rebinds).  Both backends compile it: generate.cpp's main() calls load() on every backend.
set(SAGUARO_QFN_SRC_PROGRAM
  src/program/generate.cpp
  ../../models/qfn/qfn_engine.cpp
  ../../models/qfn/qfn_prompt.cpp
  ../../models/qfn/qfn_state.cpp
  ../../models/qfn/qfn_read.cpp
  ../../models/qfn/qfn_step.cpp     # the host's decode step over the stages
  ../../models/qfn/qfn_turbo.cpp
  ../../models/qfn/qfn_tier.cpp      # the adaptive expert tier, the resident RAM copy, the elastic K/V
  ../../models/qfn/qfn_resident.cpp
  ../../models/qfn/qfn_split.cpp    # the layer split's windows, shared with the model host
  src/program/load_helpers.cpp      # the helpers generate.cpp and the load share
  src/program/evict_experts.cpp
  src/program/evict_conversations.cpp
  src/program/evict_ple_cache.cpp   # p3-grow-path: the glue's Broker walks evict_registry()'s two evictables
  src/exec/split_search.cpp         # P4 item 1's thirteenth unit
  ../../models/qfn/qfn_options.cpp        # qfn-probes-145 (S5): the config/ leaf's two TUs, from strata_config
  ../../models/qfn/qfn_env.cpp            #   (the host's load reads the Options the family's own load fills)
  ../../models/qfn/qfn_turbo_registry.cpp # qfn-probes-145 (S5): the turbo registry, from strata_turbo (the wire's
  ../../models/qfn/qfn_batch_stall.cpp    #   per-request Turbo; runtime/sched's host loop owns the read order)
  ../../models/qfn/qfn_session_identity.cpp # qfn-probes-145 (S5): the session identity + park preflight, from
                                             #   strata_conv (runtime/conv's Store owns the conversations, S1)
  ../../models/qfn/qfn_ngram.cpp            # qfn-drafts-145 (S6): the PLE n-gram hash + table read, from
  ../../models/qfn/qfn_ple_reader.cpp       #   strata_kernels (the reader is the table's other half);
  ../../models/qfn/qfn_draft_glue.cpp       #   strata_spec: the host's PLE layer, its reader and its one
                                            #   strata::spec call are the family's; the headers stay engines/qfn's
  ../../runtime/platform/src/lock.cpp)   # p3-memory-modes (MEM-11): the platform lock library's one source

# The Metal backend's own sources - no CUDA / HIP seat:
#   loop_adapter_stub.cpp: the Metal tree's loop-adapter stub;
#   the CPU expert kernels the Metal engine links (the x86 AVX-512 seats - expert.cpp / q2_avx2.cpp - are not
#   among them; strata_kernels_cpu keeps its own list on CUDA / HIP).
set(SAGUARO_QFN_SRC_METAL_EXTRA
  src/kernels/loop_adapter_stub.cpp
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/native_expert.cpp
  src/kernels/cpu/hadamard.cpp
  src/kernels/cpu/tq_cpu.cpp)

# The Metal strata program's own source: MU-2's Mac pressure sampler (the thin adapter - the Apple API calls
# live only there), compiled into the engine the way the top tree seats it as saguaro_mem_mac_pressure;
# __APPLE__-gated inside.
set(SAGUARO_QFN_SRC_PROGRAM_METAL ../../runtime/mem/platform/mac/mac_pressure.cpp)