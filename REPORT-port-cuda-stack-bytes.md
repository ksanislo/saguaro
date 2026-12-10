# REPORT-port-cuda-stack-bytes

The task: port Strata PR 9092 + #8973's opt-in CUDA device stack limit into this tree - find the engines'
`cudaDeviceSetLimit(cudaLimitStackSize)` (or its absence), measure the kernels' real stack needs (`ptxas -v`:
the max stack frame), add `SAGUARO_CUDA_STACK_BYTES` (default unset = the driver's default), and say what
value is safe per engine for sm_75/sm_61. Credit the source in NOTICE.md + the commit bodies (MIT/Apache
only); one CHANGELOG line under 1.3.6; CPU tests + compile checks only (sm_75, sm_61 with CUDA 12.0-safe
APIs, HIP syntax); no GPU runs - the manager's cards do those.

Branch `saguaro/q1-port-cuda-stack-bytes`, base `39e2655b4f` (dev: 1.3.6-dev). Five commits, one per step:

| step | commit | what |
| --- | --- | --- |
| 1 | `d278c1ab29` | the switch in engines/qfn (saguaro-qfn) |
| 2 | `2da1fde31b` | the switch in the root tree (saguaro-glm et al.) + the qfn `RemoteExperts::open` gap |
| 3 | `963711e07f` | the `ptxas -v` stack-frame survey + the docs/SETTINGS.md row |
| 4 | `f1522b4f02` | the CHANGELOG line + the NOTICE.md credit |
| 5 | (this report) | the report, force-added past the shared exclude that names it |

## What the switch does

`SAGUARO_CUDA_STACK_BYTES=<positive bytes>`, read once per process. Unset (the default): **no CUDA call at
all** - the driver's stack limit stands and every engine behaves exactly as before, bit for bit. Set:
`cudaDeviceSetLimit(cudaLimitStackSize, N)` on each device the engine binds, once per device (the file's
atomic one-shot idiom - `said[64]` + `exchange`, the shape qsa_select.cu uses), before anything launches
there. A malformed value, an unbindable ordinal or a refused limit says so in one stderr line and leaves the
driver's limit standing (the engine runs on). HIP / gfx906 / SYCL / Metal builds have nothing to set (the
wave's scratch size is fixed at compile time; `hipDeviceSetLimit` has no stack option) and say so once if the
variable is set.

**Exactness: the output bits do not change.** The stack limit decides only whether a kernel whose compiled
stack frame is larger than the limit launches at all (its launches fail with an out-of-resources error); no
kernel's arithmetic reads it. With the switch off (the default) there is no call; with it on, the same kernels
run with the same inputs - 0-ULP by construction. A value BELOW an engine's largest frame is the one way to
break something: those kernels' launches fail. That is why the survey below names the frames and the docs name
the safe values.

Default OFF until the manager's card A/B, per the plan - and this is not shipped as a "pure crash fix": the
survey found no engine kernel above 1024 bytes (the commonly quoted driver default), so nothing in this tree
is known to fail today; the switch is for a card whose driver default is lower, for a launch that fails out of
resources, or for Strata's configuration.

## Files changed

- `engines/qfn/include/strata/core/device.hpp` - `apply_stack_limit(int ordinal)` declared (saguaro-qfn).
- `engines/qfn/src/core/device.cu` - the helper (CUDA branch + the say-once no-effect branch) and its call in
  `device_info()` (strata-device's diagnostics).
- `engines/qfn/src/program/generate.cpp` - the call after the SAGUARO_PRIMARY_DEVICE block (the primary card,
  before any context work below).
- `engines/qfn/src/core/remote_experts.cpp` - the call in `preflight()` and in `open()` (the helper cards;
  `open()` landed in the step-2 commit - a step-1 gap: preflight is not always called before open under
  `SAGUARO_EARLY_REMOTE_CONTEXTS=0`).
- `engines/qfn/src/core/peer_experts.cpp` - the call in `open()` (the peer card).
- `include/maya/core/device.hpp`, `src/core/device.cu` - the same helper for the root tree (`maya::core`,
  guarded `!MAYA_USE_HIP && !MAYA_USE_SYCL`) and its call in `device_info()` (strata-device).
- `src/core/glm_model.cu` - the call in `Glm5Model::load_pack` (saguaro-glm's every part, the split's parallel
  load included).
- `src/core/remote_experts.cpp` - the call in `RemoteExperts::preflight()`, `RemoteExperts::open()` and
  `GlmExpertHelper::open()` (the expert-helper cards).
- `tools/test_repeatable_switches.py` - `SAGUARO_CUDA_STACK_BYTES` classified NEUTRAL (the stack limit moves
  no numerics; `--repeatable` does not touch it).
- `docs/SETTINGS.md` - the setting's row: what it does, the measured frames and the safe values, the 0-ULP
  exactness, the VRAM-cost caveat, the HIP/SYCL/Metal no-effect, which engines read it, and the
  `SAGUARO_SM75_STACK` disambiguation (that one is a per-arch table of tuning defaults, unrelated).
- `tools/test_settings_doc.py` - `SAGUARO_CUDA_STACK_BYTES` added to ENGINE_CHECKED so the row is pinned.
- `CHANGELOG.md` - the one line under 1.3.6 (first unreleased section).
- `NOTICE.md` - the Strata PR 9092 + #8973 credit (MIT, Copyright (c) 2026 Strata contributors), marked an
  idea port: no Strata code was read or copied.

`serve/qfn_engine.py` untouched (the generated-file rule not engaged): the server's `child_env` passes
`os.environ` plus the config's `"env"` to the engine, so the switch reaches every engine with no server
change. The PLAN file is left uncommitted per the plan's rule.

## The survey (step 3): the kernels' real stack needs

Every engine TU compiled for sm_75 with the machine's nvcc (CUDA 13.1) `-Xptxas -v`, the largest stack frame
read off ptxas's own "N bytes stack frame" / "N bytes cumulative stack size" lines; 171 .cu TUs under `src/`
and `engines/qfn/src/` (the find's filters drop test/bench/metal paths; the qfn parity-check binaries under
`src/prefill/` are in the 171 and flagged as tests in the table), plus the 19 llama.cpp ggml-cuda TUs the
engines' MMQ libraries compile (the 16 root `mmq-instance-*.cu` types, the kq library's `q5_1`,
`quantize.cu`, `convert.cu` - from a sparse clone of the pin `3cf03257`), plus the 5 trellis-overlay instances
generated here with the tree's own `cmake/strata_ggml_tq_overlay.cmake` (tq2_t/tqk6/tqk7/iq1_m/iq1_s). Scripts
and logs under `scratch/stackbytes/` (gitignored); the merge is what follows.

Largest compiled frames, per engine (sm_75):

| engine | max frame | the kernel |
| --- | --- | --- |
| saguaro-glm / -ds4 / -ling (link maya_kernels) | **1024** | `sampler_kernel<2>`, src/kernels/cuda/sampler.cu |
| saguaro-mm3 | 512 | `markov_sample_kernel`, src/mm3/mm3_kernels.cu |
| saguaro-ik2 | 288 | `off_lane_plan_kernel<false>`, src/ik2/ik2_off.cu |
| saguaro-hy4 | 64 | hy4_kernels.cu |
| saguaro-qfn | **432** | `native_gu_swiglu_kernel<29, false>`, engines/qfn/src/kernels/cuda/iq_kernels_qwen4.cu (runner-up `attn_chunk_slots_kernel<1, true>` 400, qsa_decode_attn.cu) |
| the MMQ instances (root maya_mmq + qfn strata_mmq + strata_kq) | 160 | `mmq-instance-iq3_xxs` (q4_k 48, q5_k 56, q5_1 80, q6_k 64, q8_0 80, iq2_xxs 136, ...) |
| the trellis overlay instances | 112 | `mmq-instance-iq1_m` (tq2_t/tqk6/tqk7 72, iq1_s 104) |
| (test binary, not an engine) gdn_rec_parity | 1104 | `gdn_rec_f64_kernel` |

So: **1024 bytes covers every engine measured here; 512 covers saguaro-qfn.** A value below an engine's row
breaks that engine's launches - the docs say so.

sm_61 (Pascal): not compiled here - CUDA 13.1 dropped `compute_61` (Pascal needs CUDA 12.x; the house
precedent is the source scan, and `tools/check_pre75.py` passes: 181 sources, every sm_70+ intrinsic in a
guard the sm_61 pass does not compile). The APIs the change uses (`cudaDeviceSetLimit`, `cudaLimitStackSize`,
`cudaGetDevice`, `cudaSetDevice`, `cudaGetErrorString`) are host runtime calls decades old - CUDA 12.0-safe.
The frames above are sm_75's; the docs tell a Pascal build to re-measure with `ptxas -v` before going below a
stated largest.

Disclosed survey gaps: `moe_f16_kq.cu` / `moe_f16_kq_qwen4.cu` / `wmma_gemm.cu` (qfn) and
`moe_fused_rdna4.cu` (root) are HIP-only sources (the builds mark them `LANGUAGE HIP` / "AMD builds only" -
no CUDA compile to survey); `src/ds4/ds4_iq.cu` was surveyed in its full form, not the
`MAYA_DS4_IQ_ONLY` / `DS4_IQ_MIN_FORMS` forms saguaro-ik2 / -hy4 / -mm3 compile (their maxima are dominated
by their own kernels anyway); the overlay's patched `quantize.cu` was surveyed as the pinned one (same
template family). `ds4_peer_calibrate.cu` needed the build's own `DS4_CUDA_PEER_AR=1` define and then
compiled (0-byte frame). One count correction: the step-3 commit body says "the 17 root types" - the root `maya_mmq` foreach list
(CMakeLists.txt:2396) is 16 types, `q5_1` belonging to the kq library and surveyed beside them; this report
and the docs carry 16.

## Tests run and their results (all CPU-only, on the final tree)

- `python3 -m unittest tools.test_repeatable_switches` - **5/5 OK** (the new switch is read by engines/qfn and
  classified NEUTRAL; no stale, no overlap).
- `python3 tools/test_settings_doc.py` - **5/5 OK** (the SETTINGS.md row exists; ENGINE_CHECKED has no
  duplicate).
- `python3 tools/check_hip_compat.py` - **rc 0** (every CUDA name the root HIP build compiles has a mapping;
  the new code's CUDA names sit in the `!MAYA_USE_HIP` guard the scanner reads as CUDA-only).
- `python3 tools/check_pre75.py` - **rc 0**, 181 sources (the Pascal/sm_61 source gate, engines/qfn included).
- Compile checks, nvcc CUDA 13.1 `-arch=sm_75`: `engines/qfn/src/core/device.cu` rc 0 (c++17 and c++20);
  `src/core/device.cu` rc 0 (c++17 and c++20); `src/core/glm_model.cu` rc 0 (c++17, ggml headers from the
  sparse clone of the pin).
- Host syntax, `g++ -fsyntax-only` rc 0: `engines/qfn/src/core/remote_experts.cpp`,
  `engines/qfn/src/core/peer_experts.cpp` (c++17), `engines/qfn/src/program/generate.cpp` (c++20,
  `STRATA_VERSION` defined), `src/core/remote_experts.cpp` (c++17).
- HIP / SYCL syntax, by the preprocessor views (no ROCm or clang here - the real HIP compile is the
  manager's): `device.cu` preprocessed as each build sees it - HIP view (qfn: `-DSAGUARO_USE_HIP=1`; root:
  `-DMAYA_USE_HIP=1`) and root SYCL view (`-DMAYA_USE_SYCL=1`): **zero** `cudaDeviceSetLimit` /
  `cudaLimitStackSize` names survive, the say-once no-effect branch is there; CUDA views: the call and its
  message are there.
- No GPU was run, no engine started, no `nvidia-smi`; nothing outside the worktree read, listed or written
  except the compilers' own toolchain paths (`/usr/local/cuda`, `/usr/bin/g++`) as they compile, and the
  llama.cpp sparse clone under `scratch/stackbytes/` (network; the house precedent; the exact pin
  `3cf03257`, not HEAD - disclosed).

## The manager's card batch (GPU tests this branch owes)

1. **The real builds**: saguaro-qfn (CUDA, the build's own arch list) and saguaro-glm; the HIP builds
   (`tools/qfn/build_hip.sh` / qfn-hip-compile, the root HIP targets) - the new code's guard branches compile
   there for real (no ROCm on this machine).
2. **Switch-OFF regression**: an engine start with the variable unset prints no new line and behaves as
   today (the default path makes no CUDA call); the greedy output is unchanged.
3. **Switch-ON, the A/B**: `SAGUARO_CUDA_STACK_BYTES=1024` (root engines) / `512` (saguaro-qfn) - the
   "stack limit set to N bytes a thread" line once per device; the greedy output **bit-identical** to the
   OFF arm (the 0-ULP gate); the VRAM figures against Strata's +190..222 MiB (their cards, not ours - measure
   on the T4 box / P40 / 3070 / the RX cards).
4. **Multi-GPU**: a helper card (`SAGUARO_GLM_EXPERT_HELPER`, `--expert-cache-deviceN`) and a peer card
   (`SAGUARO_PEER_*`) each print the line - the limit lands on every context, not just the primary.
5. **Malformed values**: `abc`, `0`, `-5` - one warning line each, the engine runs on the driver's default.
6. **strata-device**: `--list-devices` with the switch on (the `device_info` path).
7. **Pascal (P40, sm_61, CUDA 12.x)**: the rebuild, a `ptxas -v` re-survey of the frames above for sm_61
   (unknown here), and the launches at the stated values.
8. **Observation, not owed**: the qfn test binary `gdn_rec_parity` compiles a 1104-byte-frame entry kernel
   (`gdn_rec_f64_kernel`) and does not read the switch - if any card's driver default is below 1104, that
   test's launches fail there regardless of this branch (it has presumably never failed, so the fleet's
   defaults are likely above it; noted so the figure is not a surprise).

## Open questions

1. **The unwired root engines**: saguaro-ds4 / -hy4 / -ik2 / -ling / -mm3 bind their devices in many places
   with no single startup point, so they do not read the switch yet (with it unset nothing changes for them).
   The helper (`apply_stack_limit`) is in their tree, ready for a follow-up if the A/B earns it - the plan's
   "per engine" is answered in the docs row (which engines read it) rather than by wiring all six.
2. **The driver's default stack size on the fleet's cards** (`cudaDeviceGetLimit(cudaLimitStackSize)`) is not
   queryable without a GPU; the docs say "commonly quoted as 1024 bytes a thread" and leave it to the A/B.
3. **Whether Strata's +190..222 MiB VRAM cost reproduces here** - their figures, their cards; the A/B measures.
4. **The sm_61 frames** (question 7 above) - until a Pascal build re-measures, a value below the stated
   largest is unverified for sm_61.
5. **CHANGELOG.md carries a pre-existing duplicate empty `### Saguaro 1.3.6 (unreleased)` header** below the
   first section (from `39e2655b4f`); left as it is - not this task's to reshape. The new line went under the
   first (populated) section.
6. **The root engine's `main()` is not wired** (the device is only known at model load); saguaro-glm is
   covered through `load_pack`, strata-device through `device_info` - a root engine started with a device the
   load path never binds (none known) would keep the driver's limit.

## House rules

Force-added past the shared info/exclude that names REPORT-*.md, the house way for the task's review;
named-path commit of this file only; the PLAN left uncommitted per the plan's rule. No GPU, no engine, no
`nvidia-smi`; nothing outside the worktree read, listed or written (the compilers' toolchain paths and the
scratch/ clone excepted, disclosed above); no attribution lines (no Co-Authored-By / Claude-Session /
Assisted-by); no sub-agents; one request at a time; `serve/qfn_engine.py` untouched by hand.
