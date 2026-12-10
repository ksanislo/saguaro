# REPORT-ik2-wgmma-90a - fa_wgmma() can no longer mistake an sm_90 image for sm_90a

Branch `saguaro/q1-ik2-wgmma-90a`, off `39e2655b4f` (dev: 1.3.6-dev, on `release/1.3.5`). Plan: `PLAN-ik2-wgmma-90a.md`
(sm80-paths-audit REPORT §3.4's WG row and §7 item 4; branch `saguaro/q1-sm80-paths-audit`). Compile-only: nvcc 13.1
(`/usr/local/cuda-13.1/bin/nvcc`, the plan-sanctioned toolchain), CPU unit test, no GPU of any kind - no CUDA/HIP test
binary built or run, no engine, no nvidia-smi. Five code/doc commits plus this report; every one a named-path commit,
no trailers.

## 0. What changed, in one paragraph

`fa_wgmma()` (src/ik2/ik2_kernels.cu, was :7918) picked the Hopper wgmma prefill-attention path from the card's
compute capability alone (`major == 9`). The wgmma bodies are the sm_90a feature (`__CUDA_ARCH_FEAT_SM90_ALL`,
ik2_kernels.cu:1275-1330's guards); an image without the feature carries `__trap()` there, and no host API tells an
sm_90 image from sm_90a - their `ptxVersion`/`binaryVersion` read the same number (the audit: "B, not fixable by a
version check"). So an sm_90-only ik2 build on an H100 launched the trap. The path now runs only where the build's
own code reports the feature: a one-launch probe kernel (the `w4a4_probe_kernel` pattern of engines/qfn's
mmq_nvfp4_w4a4.cu:25-44, gated on the same macro as the wgmma bodies, so it reports what the loaded image really
holds - JIT included), composed with the card and the switch by a pure rule header (`src/ik2/ik2_wgmma.hpp`) with a
CPU test (`tests/ik2_wgmma_test.cpp`, ctest-registered); a Hopper card whose image lacks the feature keeps the
mma.sync kernel - the same attention without the warpgroup - with one stderr line saying why (the cited guard's own
shape). CHANGELOG: one line in the 1.3.6 unreleased section.

## 1. The bug (as the audit left it)

- src/ik2/ik2_kernels.cu:7918-7927 (base): `fa_wgmma()` returned `major == 9` - the DEVICE's compute capability,
  cached once. The wgmma kernel (`attn_flash_f16_kernel<NW, true, ...>`, launched at the old :7989) compiles its
  `wgmma.mma_async` / `wgmma.fence` / `wgmma.commit` / `wgmma.wait` / `fence.proxy.async` only under
  `__CUDA_ARCH_FEAT_SM90_ALL`, `__trap()` otherwise (:1275-1330).
- The audit's §3.4 row: "host API cannot distinguish sm_90 from sm_90a; a Hopper build without 90a run on Hopper
  traps. Needs a probe kernel (pattern: `w4a4_probe_kernel`)", and §7 item 4's two options: the probe kernel, or a
  90a-only arch list "so the image itself proves the feature".
- Exposure on this tree: the ik2 CMake filter maps a `90` in the arch list to `90a` (CMakeLists.txt:1455-1456,
  "A 90 in the list builds 90a"), so the stock flow is safe; the exposure is any build whose ik2 image is plain
  sm_90 - the filter-OFF path passes `CMAKE_CUDA_ARCHITECTURES` through as CMake gives it (a non-numeric entry,
  `native` detection on an H100 box, a hand-set list), which is the audit's "sm_90-only build on an H100".

## 2. The fix - and the one deviation from the plan's letter, disclosed

The plan said: "Guard it like qsa-tc-sm86's image_arch.hpp (the loaded image's arch, cudaFuncGetAttributes), fall
back to the non-wgmma path with one line." The mechanism named could not fix the plan's own stated bug, and the
plan's cited source says so:

- An `fa.ptxVersion >= 90 && fa.binaryVersion >= 90` gate on the wgmma kernel passes on a plain-sm_90 image (it
  reads 90, exactly like sm_90a - the audit's finding), so the trap would remain.
- The encoding of those fields has never been observed on real hardware (audit §9 open question 3: "worth one print
  on real hardware"; the qsa-tc-sm86 review: "benign either way" for the sm_80 gate because a wrong encoding there
  is an inert guard). For a `>= 90` gate on wgmma a wrong encoding is NOT inert: it would disable the wgmma path on
  correct 90a builds - a performance regression on the very cards the path exists for.

So the fix takes the audit's own option 1 - the probe kernel - and keeps the image_arch.hpp FORM the plan asked
for: a pure rule header unit-tested on the CPU (`src/ik2/ik2_wgmma.hpp`, `ik2wgmma::selected(env_off, cc_major,
probe_ran, probe_value)`), the host composes the probe's answer with the card's and the switch's, the fallback is
the existing mma.sync branch (attn_flash_f16's `else if (fa_wgmma())` at :8023 and its `else`, :8026-8028), and the fallback says why in one line
(the cited qsa guard's "keeping the warp kernel" shape, said once - step 1b).

What the probe is (src/ik2/ik2_kernels.cu:7924-7932, `fa_wgmma_probe_kernel`): a 1-thread kernel writing 1 when
`__CUDA_ARCH_FEAT_SM90_ALL` is defined on the device pass that compiled it, 0 otherwise - the SAME macro the wgmma
bodies gate on, in the same translation unit, so the probe reports exactly what the image holds: real wgmma code on
a 90a pass, the trap's 0 on every other pass (sm_90, sm_75, a JIT from older PTX, a HIP pass - where the rdna
branch ignores the WG template argument anyway). `fa_wgmma()` (:7933-7961) probes once per process (the existing
static-lambda cache; thread-safe by construction), only where the path could run (switch on, card Hopper), and is
fail-safe: a cudaMalloc / launch / copy failure answers 0 - the mma.sync kernel - with the one line naming the
image. The probe's cost is one 4-byte allocation, one 1-thread launch, one copy and the free, once per process, on
Hopper only.

## 3. Files and commits (each named-path, on top of 39e2655b4f)

| Commit | What |
|---|---|
| `69c45bbe13` step 1 | src/ik2/ik2_wgmma.hpp (new, 21 lines: the rule), src/ik2/ik2_kernels.cu (the include, `fa_wgmma_probe_kernel`, the `fa_wgmma()` rewrite) |
| `871cff97d5` step 2 | tests/ik2_wgmma_test.cpp (new, 47 lines), CMakeLists.txt:1564-1567 (the target + `add_test`, beside the engine's other pure decisions) |
| `1f241030a5` step 3 | CHANGELOG.md: the 1.3.6 unreleased line |
| `36bb2d9e48` step 1b | src/ik2/ik2_kernels.cu: the one-line stderr note when a Hopper card's image refuses the path |
| `8a3d9b8e04` step 3b | CHANGELOG.md: the fallback clause made exact ("the same attention without the warpgroup's MMA", not a bit-identity claim; the note named) |

Diff over the base: 5 files, +110/-3. serve/qfn_engine.py untouched (the generated-file rule not engaged - no
engine source changed). No locks, no threads, no stdout writes (the one new line is stderr, once per process).

## 4. Compile verification (nvcc 13.1, compile-only; logs under scratch/, gitignored)

Flags as CMake emits them (the audit §6's form): `-O3 -DNDEBUG -std=c++20 -DSAGUARO_IK2_PASCAL=1
-Iinclude -Isrc/ik2 -Isrc/strata_fmt -Ithird_party/ggml --generate-code=arch=compute_XX,code=[compute_XX,sm_XX]`.

| Arch | rc | Errors | Warnings | vs the pre-change baseline (scratch/base_ik2_sm*.log) |
|---|---|---|---|---|
| sm_90  | 0 | 0 | 4 (#177-D: kFaRawQ4, float_to_bits, q2_dot4, fp4_dot4) | identical set (line numbers +1: the added include) |
| sm_90a | 0 | 0 | 4 (same) | identical set |
| sm_75  | 0 | 0 | 3 (no float_to_bits - the arch-dependent one, audit §6.1) | identical set |

The change adds no warning and no error on any of the three (final-tree logs scratch/s1b_ik2_sm*.log; the step-1
state's scratch/s1_ik2_sm*.log match).

The discrimination the fix rests on, verified at compile level (scratch/feat_check.cu, scratch/mac_probe.cu,
scratch/s1_ik2_sm90a.ptx / s1_ik2_sm90.ptx):

- A TU that `#error`s unless `__CUDA_ARCH_FEAT_SM90_ALL` is defined on the device pass: sm_90a (the
  generate-code form CMake emits) compiles; sm_90 and sm_75 fail - the macro is the sm_90a discriminator.
- The final file's PTX: the sm_90a pass carries 12 `wgmma.mma_async` instructions and the probe kernel stores 1;
  the sm_90 pass carries 0 wgmma instructions and the probe stores 0. The probe and the kernel agree by
  construction (same macro, same TU).
- Toolchain quirk found on the way (pre-existing, not introduced here): the SHORT `-arch=sm_90a` form does NOT
  define the macro on nvcc 13.1 - only the `--generate-code`/`-gencode arch=compute_90a` form does (CMake always
  emits the latter, and the ik2 filter maps 90 -> 90a, so shipped builds are unaffected). A hand build with
  `-arch=sm_90a` compiles the wgmma bodies to traps - and the probe correctly reports 0 there, so the fix falls
  back on that build too rather than trapping. The wgmma helpers gate on the same macro, so this was always the
  short form's behaviour; the guard simply makes it visible and safe.

## 5. Tests run (the plan names the CPU unit test; run alone, nothing else)

- `ik2_wgmma_test` (tests/ik2_wgmma_test.cpp): `g++ -std=c++20 -Wall -Wextra -Werror` -> `ik2_wgmma_test: ok`,
  rc 0; re-run green on the final tree after step 1b. 10 checks: the keep (Hopper + probe 1), the switch off, the
  not-Hopper cards (7/8/10/12 - Blackwell keeps the mma.sync kernel as before, the wgmma kernel is Hopper's), and
  the three falls the fix is about - an sm_90 image on Hopper (probe 0 where the version fields cannot tell), the
  probe unable to run, nothing probed.
- Mutant check (scratch/mut/, copies only): the rule with the probe's terms dropped fails exactly the three
  probe checks (rc 1) - the test discriminates, it is not vacuous.
- Not run, and why: no GPU binary of any kind (the plan and the run's rules); no CMake configure (a full configure
  can probe GPUs - forbidden; the 4-line CMake edit mirrors the neighbouring ik2_block_test / ik2_attn_rows_test
  form and was checked against it by eye); the HIP and SYCL compiles (no ROCm / no Intel compiler on this machine
  - the manager's list below carries them, the house precedent of qsa-tc-sm86's H-1).

## 6. GPU tests left to the manager (none run here)

1. H100, the stock build (the filter's 90 -> 90a): Inkling 2 prompts and decodes run, the wgmma path selected,
   answers as before; the A/B against `SAGUARO_IK2_WGMMA=0` (the mma.sync kernel) if the warpgroup's speed is to be
   re-confirmed.
2. H100, a plain-sm_90 ik2 image - the trap case (a CMAKE_CUDA_ARCHITECTURES the ik2 filter passes through as is,
   e.g. a non-numeric entry or native detection): before this branch the run trapped; now it runs on the mma.sync
   kernel with the one line "ik2::k::fa_wgmma: keeping the mma.sync kernel - the loaded image was built without
   sm_90a (an sm_90 image on this Hopper card)", answers correct.
3. H100, a hand build with the short `-arch=sm_90a` (open question 2's quirk): the probe answers 0, the fallback
   and the line follow - consistent, not a regression.
4. The non-Hopper cards unchanged: T4 (sm_75) / P40 (sm_61) / the RX 9070 XT - `fa_wgmma()` returns 0 without
   probing (the probe runs on Hopper only); the ik2 card checks as usual (tools/ik2/t4_check.sh's ik2_kernels_test,
   ik2_attn_rows_test, the P40 sweeps).
5. `SAGUARO_IK2_WGMMA=0` on H100: unchanged - off, no probe, silent (the switch's line is the first to return).
6. The HIP compile and the AMD smoke of saguaro-ik2 (no ROCm here): the probe's whole API surface is in the
   hip_compat shim (cudaMalloc / cudaMemcpy / cudaMemcpyDeviceToHost / cudaFree / cudaGetLastError -
   include/maya/hip_compat/cuda_runtime.h:63-114) and `<<<...>>>` is the file's existing launch idiom under HIP;
   `__CUDA_ARCH_FEAT_SM90_ALL` is undefined on an AMD pass, so the probe answers 0 and the rdna branch ignores the
   WG template argument either way - no behaviour change expected, the compile is the check.
7. The SYCL compile of ik2_kernels.cu (no Intel compiler here): the sycl_compat shim declares the same APIs
   (include/maya/sycl_compat/cuda_runtime.h:289-321) and the probe follows the file's existing launch form.
8. `ctest -R ik2_wgmma_test` on any machine where the ik2 block builds (the target is CUDA/HIP-conditional, as the
   engine's other pure-decision tests are).

## 7. Open questions

1. The plan's letter named `cudaFuncGetAttributes`; this branch ships the audit's probe instead (§2's reasons: the
   version gate cannot tell sm_90 from sm_90a - the audit's own finding - and the fields' encoding is unobserved,
   so a `>= 90` belt risks disabling wgmma on correct builds). If the manager wants the version check alongside
   anyway (belt before braces), it is one line in `fa_wgmma()` - but it is redundant with the probe and carries
   that risk; the audit's open question 3 (print the raw version pair on real hardware) would settle the encoding
   first.
2. The `-arch=sm_90a` short form not defining `__CUDA_ARCH_FEAT_SM90_ALL` on nvcc 13.1 (§4): pre-existing, and the
   fix is consistent with it (the probe answers 0 on such an image, whose wgmma bodies are traps regardless). A
   docs/toolchain note ("build Hopper with the generate-code form / CMake, as the setup does") could ride a later
   docs pass; not done here.
3. CHANGELOG.md carries two "### Saguaro 1.3.6 (unreleased)" headings (pre-existing since 39e2655b4f); the new
   line went under the first - the one with content. The empty duplicate was left as found.
4. The neighbouring pure-decision tests (ik2_plan_test, ik2_block_test, ik2_conf_window_test, CMakeLists.txt:1558-
   1563) have `add_executable` but no `add_test`; ik2_wgmma_test is registered (the majority house idiom -
   ik2_convs_test, ik2_tier_test, ik2_attn_rows_test, qfn's image_arch_test all register). If strict adjacency is
   wanted, the `add_test` line is the one to drop.
5. The probe's one-shot cost (one 4-byte alloc, one 1-thread launch, one copy, one free, once per process, Hopper
   only) is unmeasured here - no GPU. It is off every other card and off with the switch; expect nothing to see.

## 8. Hygiene

Worked inside the worktree only; the sole outside path is the plan-sanctioned toolchain binary
(`/usr/local/cuda-13.1/bin/nvcc`, run, not read-listed). Temp files and logs under scratch/ (gitignored): the
baseline and final compile logs, the PTX pairs, the feature-probe TUs, the mutant. No GPU of any kind: compile-only
plus the CPU test. No secrets. PLAN-ik2-wgmma-90a.md and this report are named by the shared info/exclude; this
file is force-added past it, the house way, as a named-path commit of this file only.