# REPORT-mu-6a-step-seam - MU-6 first half (Linux side): the QFN model step behind one Step interface

Branch `saguaro/q1-mu-6a-step-seam`, base `saguaro/q1-int-14o` (44f97cb49). Seven commits, one per the plan's
seam-function groups plus the interface foundation. 15 files, +773/-42. CPU-only throughout: no GPU test binary
run, the engine binary built and never executed, no `nvidia-smi`/NVML load as a command (the serve suite ran
against a 0-symbol NVML stub with the cards hidden). The worktree only, plus the two plan-named toolchain paths
passed as arguments to the plan-named tools; `scratch/` for every log and temp file (the build tree is the
gitignored `build-mu6a/`); named-path commits, no attribution lines.

## What the plan asked for, and what was done

The plan (PLAN-mu-6a-step-seam.md): define the Step interface QFN's model step sits behind (the 28 functions as
the design names them), move today's CUDA/HIP path behind CudaStep with NO behaviour change, and replace the
`#if` sites on the shared path with calls through the interface. Declare MetalStep and wire the existing Metal
functions behind it without being able to build it here. Declare the state parts per the design's section 2 rule 2.

- **The Step interface** (ref/DESIGN-metal-unify.md MU-6 row, section 2 rule 1; ref/DECISIONS-ken-metal-unify.md
  Q1 "two step implementations"): `engines/qfn/include/strata/core/step.hpp` declares `strata::core::Step` - the
  design's 28 seam functions grouped as the design's shared-call-site table groups them (the decode window's
  lifecycle, the prompt read, the MTP drafter, the conversation checkpoints, the K/V pools, the session reset, the
  host facts the driver reads) plus the eight memory hooks the design's `vram_parts`/`arena_keep` evolved into
  (`window_kv_short/holds/give/take`, `window_arena_give/grow`, `window_unified_used/free`) - 36 seam methods and
  `kind()`. The signatures are the seam's (the `strata::metal_engine` functions'), so a call site reads the same
  whether it goes through the interface or to the window. `model_step()` returns the process's one step;
  `make_step(StepKind)` is the factory.
- **The state parts** (section 2 rule 2): `step.hpp` declares `enum class StatePart` (the eight parts the design
  names) with `state_part_bytes_per_cell()` (the window's own figures - `window.cpp` `kv_cell_bytes`: int8 K/V
  512+512 per cell per QSA layer, scales 16+16, pooled index rows 128 per four cells) and `state_parts()` in the
  design's order. A part is DECLARED, not owned by the window: the store saves and restores the parts through mem
  copies (ARCH 3 "the model never writes sessions"), and a saved conversation stays backend-specific (D-013).
- **CudaStep** (`step_cuda.hpp`/`step_cuda.cpp`): the CUDA/HIP step - a SEAT, see below.
- **MetalStep** (`step_metal.hpp`/`step_metal.cpp`): the Metal decode window wired to the existing
  `strata::metal_engine` functions. Declared and wired here; NOT built on Linux (the Metal build is macOS-only) -
  the Mac agent builds and tests it as mu-6b. Every unbuilt Metal edit is listed below.
- **The rewiring**: the `#if defined(SAGUARO_GPU_METAL)` seam call sites in the seven shared files now call
  `strata::core::model_step().<method>` instead of `strata::metal_engine::<function>` directly. 42 call sites across
  seven files, committed one group per commit (below).

## The commits (one per seam-function group, per the plan)

1. `45ab6e84e` - the foundation: `step.hpp` (the interface + the state parts), `step_cuda.hpp`/`step_cuda.cpp`
   (CudaStep), `step_metal.hpp`/`step_metal.cpp` (MetalStep), `step.cpp` (`model_step()`/`make_step()`), wired into
   the CUDA/HIP build (`engines/qfn/CMakeLists.txt`, `strata_engine`) and the Metal build
   (`engines/qfn/metal/CMakeLists.txt`, `SAGUARO_METAL_HOST_SOURCES`).
2. `85613c840` - group 1, the session reset and the K/V pools: `session.cpp` (`window_reset`),
   `conversation_snapshot.cpp` (`window_kv_pools` x2, `window_kv_reserve`) - 4 sites.
3. `2eb5ba169` - group 2, the conversation checkpoints: `conversation_state.cpp`
   (`window_checkpoint_check/save/restore/sizes`) - 4 sites.
4. `04add52d7` - group 3, the MTP drafter: `mtp.cpp` (`mtp_kv_register`, `mtp_load`, `mtp_prefill`, `mtp_draft`) -
   4 sites.
5. `3e3490351` - group 4, the decode window's lifecycle: `verify.cpp` (`window_create/destroy/init/init_slots/run/
   run_rows/commit/commit_rows` x2/`copy_logits` x2/`logits_row` x2) - 13 sites.
6. `0f8eab533` - group 5, the prompt read: `prefill.cpp` (`window_ensure`, `prompt_chunk_planned`, `prompt_run`) -
   3 sites.
7. `de0f646b2` - group 6, the host facts and the memory hooks: `generate.cpp` (`set_model_shard`,
   `ple_auto_window_bytes`, `stream_exit`, `window_arena_give/grow`, `window_unified_used` x2,
   `window_unified_free`, `window_kv_take/short` x2/`holds/give/room`) - 14 sites.

Each rewired file includes `strata/core/step.hpp` under `#if defined(SAGUARO_GPU_METAL)`. The
`strata::metal_engine` declaration blocks each file carried are left in place (harmless: `step_metal.cpp` declares
the same functions independently, and on CUDA/HIP the blocks are compiled out).

## CudaStep is a seat - and why that is the whole of MU-6's Linux half

CudaStep's methods are documented SEATS: each returns a safe value (`false`/`0`/`nullptr`/no-op) and the ones that
can report a failure set `err` to a naming message (`kSeat`) rather than fake a success. It delegates to no CUDA
host code. This is deliberate, and it is the honest scope of "move today's CUDA/HIP path behind CudaStep with NO
behaviour change":

- The seam's signatures do not match the CUDA host entry points. `window_init` takes `(void* w, const
  ModelGeometry&, SessionState&, int, int64_t, int64_t*, string&)`, but the host's `Verifier::init` needs a
  `WeightTable`, `VerifyHits` and a `NativeHead`; `window_run` takes `(void* w, int, const int32_t*, int64_t, bool,
  int32_t*, string&)`, but `Verifier::run` takes a `PoolMultiFn pool` and a `void* user`; the checkpoint free
  functions need a `const ModelGeometry&` and a non-const `SessionState&`; `session_zero` needs `R_init` and a
  `stream`; and `generate.cpp` holds several `Verifier` instances. Binding all of that behind one `Step` is a
  behaviour-affecting change of its own.
- On a CUDA/HIP build the seam's `#if defined(SAGUARO_GPU_METAL)` arms are compiled out, so no seam call site
  reaches CudaStep today. CudaStep is the seat `model_step()` returns on a CUDA/HIP build - safe to call, never
  reached by the shared path - until MU-6's remaining work routes the host code through the interface (binding a
  `Verifier` and a `ModelGeometry` to CudaStep and forwarding each method). That routing is the next unit and must
  carry its own checks; it is NOT this branch.

So "NO behaviour change" holds exactly: the CUDA/HIP binary's compiled code is unchanged (below), and the new
`CudaStep` is dead code on those builds.

## The rewiring changes no CUDA/HIP behaviour - the structural argument

Every edited line sits inside an `#if defined(SAGUARO_GPU_METAL)` arm, which is undefined (compiled out) on CUDA
and HIP. The only new code compiled into a CUDA/HIP build is `step.cpp` and `step_cuda.cpp` (`model_step()`,
`make_step()`, `CudaStep`), and no CUDA/HIP code path calls them - the sole callers are the rewired `#if METAL`
arms. The CUDA/HIP diff is therefore provably dead code: the compiled layer graphs, kernels and host path are
byte-for-byte the same programs they were. The CUDA sm_75 build below re-proves it (the rewired files compile, the
seam arms excluded, `saguaro-qfn` links).

**Greedy output must not change - which existing tests prove it.** Structurally, as above (the CUDA/HIP compiled
path is unchanged). On the compiled paths the CPU suite covers the greedy sampler behaviour directly, and all pass
here: `sampler_greedy_temp_test` (the T=0 / NaN / subnormal greedy normalization), `host_sampler_test` (the host
sampler's greedy rows, penalties, logit_bias), `slot_logit_bias_test` (the batch slot's greedy redraw). The
GPU-linked greedy/parity families and the design's G1 gate (greedy-identical on the Mac's fixed set - short, 32K,
120K, picture) are card work and are left to the manager (below).

## The checks the plan names, and their results

All CPU-only; no GPU test binary run, no engine run, no `nvidia-smi` as a command, no NVML load (the serve suite's
stub; the cards hidden via `CUDA_VISIBLE_DEVICES=` in the ctest and serve runs).

1. **CUDA sm_75 ninja - rc 0.** Configured with the setup's own line (`tools/build.py --print`: `-G Ninja`,
   `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (13.1.115), `-DCMAKE_CUDA_ARCHITECTURES=75`,
   `-DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON`, ggml at the pin via
   `/data/llm/toolchains/llama.cpp-3cf03257` as `MAYA_GGML_DIR`/`SAGUARO_QFN_GGML_DIR` - the plan-named toolchain,
   the tree's `third_party/llama.cpp` being absent), plus `-DMAYA_BUILD_TESTS=ON` so the CPU ctest had the
   top-level suite. `nice -n 10 -j 16`: the all-targets build (727 edges) then `--target saguaro-qfn` (225 edges)
   then the 276 test binaries the default target set omitted (601 edges), all rc 0. `qfn/saguaro-qfn` linked
   (117,741,008 bytes), 0 errors. `step.cpp` and `step_cuda.cpp` compiled clean; the seven rewired files compiled
   clean (the seam arms excluded). No new warnings: the build's `warning #128-D: loop is not reachable` (213) and
   the rest are all pre-existing code in `native_mmvq.cu`/`native_bf16.cu`/`iq_kernels.cu`/etc. - files this branch
   does not touch, present in the base build too. The binary was built and never run (no GPU work here).
2. **CPU ctest - 370 of 372 passed (99%), serial, the cards hidden, TMPDIR under scratch/.** 521 entries
   registered in the tree; classified by an ldd pass into 372 CPU (binaries + script tests) and 149 GPU-linked left
   to the manager (`scratch/gpu-tests.txt`), 0 missing (the 276 test binaries the default target set omitted were
   built first). The two failures are both environmental and neither is this branch's - the same two every recent
   record names:
   - `mm3_lane_test` (ILLEGAL): SIGILL in 0.04 s - the test is compiled `-mavx2 -mfma -mf16c` unconditionally and
     this E5-2660 v2 has no AVX2. Pre-existing (int-14o, the port review); the diff touches no mm3 source.
   - `ggml_tq_overlay` (Failed): the known CMake 3.31.6 script-mode error - "CONFIGURE_DEPENDS is invalid for
     script and find package modes" at `engines/qfn/cmake/strata_ggml_tq_overlay.cmake:73`. The same failure every
     recent record names.
3. **HIP syntax check - clean.** `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
   /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`: `src/ 101 of 101, engines/qfn 82 of 82 HIP compiles
   clean for gfx1201` - the int-14o counts exactly.
4. **check_non_linux - clean, and it covers the new Metal-side sources.** `tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257`: 35 of 35 sources checked (the base's 33 plus `src/core/step.cpp` and
   `src/core/step_metal.cpp`, which the Metal CMakeLists edit added to `SAGUARO_METAL_HOST_SOURCES`) - each compiled
   in the Linux and the non-Linux (`-U__linux__`) worlds with `SAGUARO_GPU_METAL=1`, defining the same `strata::`
   symbols. The two documented SKIPs are the base's two (`kernels/cpu/pool.cpp`, `program/generate.cpp` - the latter
   for a header only the Mac's SDK provides). Phase 2 (the backend definitions): 642 entry points declared in
   `strata/kernels/*.hpp`, 564 called by the sources the builds compile, all defined in every backend (CUDA, HIP,
   Metal). This is the Linux-side proxy for the Metal step's compilation; the real Metal build is the Mac's (mu-6b).
5. **check_env_ban - clean.** `tools/check_env_ban.py`: 3126 reads, all in the allowlist (2275 pairs) - the
   int-14o shape exactly (this branch adds no env read).
6. **The five `gen_* --check` - all rc 0:** `gen_env_switch_table`, `gen_kernel_registry`, `gen_region_map`,
   `gen_settings_doc`, `gen_tuning_table`.
7. **serve suite - Ran 2527, skipped=24, one load-flake that passes alone.** Run as the house pattern
   (`unittest discover -s serve -p "test_*.py" -t .` on the venv python) against the 0-symbol NVML stub
   (`scratch/nvml-stub` - verified ELF, every nvml API symbol missing), the cards hidden
   (`CUDA_VISIBLE_DEVICES=`), TMPDIR under scratch/. The one failure is `test_dashboard.Dashboard.
   test_peak_decode_speed` (`serve/test_dashboard.py:378`, `assertGreaterEqual(peak["tokens"], 20)` - got 18): a
   wall-clock throughput assertion on the stub engine that fell below its floor while three parallel builds saturated
   the box. Re-run alone on the now-idle machine it passes (`Ran 1 test ... OK`). It is the house-recorded
   load-flake class (int-14o's `test_setup_tui`/`test_p40_sweep_disk` ctrl-c pair, "re-run one at a time they
   pass"), not a regression: the serve suite is Python and this branch touches no serve code. The `ResourceWarning:
   unclosed file` lines are pre-existing (`serve/telemetry.py` opens `/proc/*` without closing).

## Every unbuilt Metal edit, for the Mac to build and test as mu-6b

The Metal build is macOS-only; none of the following was compiled or run on Linux. `check_non_linux` compiled
`step.cpp`/`step_metal.cpp` in the non-Linux world against stub headers (item 4) - a Linux-side proxy that says the
symbols line up, not the real Metal build. The Mac agent owns:

- `engines/qfn/include/strata/core/step_metal.hpp` - the `MetalStep` declaration (whole file under
  `#if defined(SAGUARO_GPU_METAL)`).
- `engines/qfn/src/core/step_metal.cpp` - the `MetalStep` method bodies, each forwarding to the matching
  `strata::metal_engine` function (whole file under `#if defined(SAGUARO_GPU_METAL)`).
- `engines/qfn/metal/CMakeLists.txt` - the one added line: `${S}/core/step.cpp ${S}/core/step_metal.cpp` in
  `SAGUARO_METAL_HOST_SOURCES` (so the Metal host library compiles the step and its factory).
- The 42 rewired `#if defined(SAGUARO_GPU_METAL)` arms across the seven shared files (`session.cpp`,
  `conversation_snapshot.cpp`, `conversation_state.cpp`, `mtp.cpp`, `verify.cpp`, `prefill.cpp`, `generate.cpp`),
  now calling `strata::core::model_step().<method>` - these compile only on the Metal build.
- `engines/qfn/src/core/step.cpp`'s `model_step()`/`make_step()` return `MetalStep` on the Metal build (the
  `#if defined(SAGUARO_GPU_METAL)` arms); `CudaStep` is not linked into the Metal build (DECISIONS Q8, one Metal
  runtime).

## The seam hooks deliberately left as direct `strata::metal_engine` calls

Three load-time context-check hooks are NOT in the Step interface and stay direct calls in `generate.cpp`, because
they speak Metal-only types the interface does not carry (`engines/qfn/metal/src/engine/ctx_check.h`):
`window_ctx_figures(CtxFigures&)`, `metal_ctx_check(CtxFigures&) -> CtxCheckVerdict`, and `ctx_room(CtxFigures&)`
(`generate.cpp:12180-12183`, `:16729-16744`). They are the load-time context check's pure arithmetic, not model
steps. Putting `CtxFigures`/`CtxCheckVerdict` behind the interface would drag a Metal header into the shared
contract for no gain; they are listed here so the Mac does not mistake them for an oversight.

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries (`scratch/gpu-tests.txt`) from this tree's build - the ldd pass left the
  sampler/parity families, the qsa/gemm/gdn/iq parity tests and `p40_gdn_step_test` GPU-linked, and the engine
  binary itself (`saguaro-qfn` linked, never run) is the first thing a card box owes.
- The design's G1 gate (greedy-identical on the Mac's fixed set - short, 32K, 120K, picture) and G3, on a card.
- The Metal build and the MetalStep test (mu-6b) on the Mac.

## Open questions

- None blocking. MU-6's remaining work - routing the CUDA/HIP host code through CudaStep (binding a `Verifier` and
  a `ModelGeometry`, forwarding each method, with its own behaviour-change checks) - is the next unit and is
  deliberately not started here, so this branch's CUDA/HIP behaviour is provably unchanged.