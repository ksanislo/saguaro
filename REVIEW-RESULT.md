# REVIEW-RESULT-ik2-wgmma-90a

VERDICT: MERGE-WITH-NITS

Scope: `git diff 39e2655b4f..HEAD` - 6 files, +284/-3 (5 code/doc files +110/-3; REPORT-ik2-wgmma-90a.md +174),
6 commits (`69c45bbe13`, `871cff97d5`, `1f241030a5`, `36bb2d9e48`, `8a3d9b8e04`, `b0917fe06b`), each a named-path
commit, no trailers (checked). Reviewed against PLAN-ik2-wgmma-90a.md and REPORT-ik2-wgmma-90a.md. No correctness
bug found; every finding below is wording or report-accuracy, no behaviour impact. The fix is sound to the extent
verifiable without a GPU, and the report's compile-level claims re-verify independently (below).

## Findings by severity

HIGH: none.

MEDIUM: none.

LOW (nits):

1. src/ik2/ik2_kernels.cu:7943-7950 - the probe omits the trailing `(void) cudaGetLastError();` after the copy that
   the cited w4a4 pattern carries (engines/qfn/src/prefill/mmq_nvfp4_w4a4.cu:44); it clears only on the
   cudaMalloc-failure branch (:7949). Harmless - the copy's status is checked directly (:7945-7946) - but worst case
   a stale last-error from a failed probe copy could be reported by a later `check()`. One line to match the cited
   pattern exactly.
2. src/ik2/ik2_kernels.cu:7957 - the fallback line's "(no memory, or a failed launch)" names two of the three ways
   `ran` goes false; a cudaMemcpy failure (:7945-7946) is neither "no memory" nor "a failed launch". Wording only.
3. REPORT §4's parenthetical "(line numbers +1: the added include)" holds for the three pre-change-region warnings
   only (base 79/2936/2941 -> 80/2937/2942); kFaRawQ4 moves 10136 -> 10170 (+34: the include plus the ~33 new lines
   before it). "Identical set" stands; the parenthetical is incomplete.
4. REPORT §6 item 5's "the switch's line is the first to return" - the switch does not return first in the new code:
   env_off is computed at :7935, the probe is skipped at :7940, but cudaGetDevice/cudaDeviceGetAttribute still run
   (:7937-7938, which the base skipped when the switch was off). Behaviour unchanged (no probe, silent, returns 0);
   the description is slightly off.
5. Evidence tidying: scratch/feat_check_sm_90a.log records the #error firing - that is the short `-arch=sm_90a`
   quirk run (REPORT §4 bullet 3, which I re-verified: the short form fails, the generate-code form passes); the
   passing generate-code-form run has no log file beside it.

## What the change does (verified at the line)

- src/ik2/ik2_kernels.cu:7924-7931 - `fa_wgmma_probe_kernel`: a 1-thread kernel storing 1 when
  `__CUDA_ARCH_FEAT_SM90_ALL` is defined on the device pass, 0 otherwise - the SAME macro the wgmma bodies gate on
  (:1276, :1293, :1307, :1312, :1317, :1328), in the same translation unit, so the probe reports what the loaded
  image really holds. The preprocessor resolves the constant at compile time (PTX: the sm_90a pass stores
  `mov.u32 %r1, 1` and carries 12 `wgmma.mma_async`; the sm_90 pass stores 0 and carries none -
  scratch/s1_ik2_sm90a.ptx, scratch/s1_ik2_sm90.ptx), so a JIT from the image's own PTX keeps the answer.
- src/ik2/ik2_kernels.cu:7933-7961 - `fa_wgmma()` probes once per process (the pre-existing static-lambda cache;
  C++11 magic-static init - thread-safe, no lock added), only where the path could run (switch on AND major 9,
  :7940). Fail-safe: cudaMalloc failure (:7943, :7948-7950) or launch/copy failure (:7945-7946) -> `ran` false ->
  the mma.sync fallback. The launch and the D2H copy are both on the default stream, so the copy is ordered after
  the kernel without an extra synchronize.
- src/ik2/ik2_wgmma.hpp:17-19 - the pure rule `selected(env_off, cc_major, probe_ran, probe_value)`, the
  image_arch.hpp form (pure header + CPU test) the plan asked for.
- The fallback is the existing mma.sync branch (attn_flash_f16's `else if (fa_wgmma())` at :8023, its `else` at
  :8026-8028); the one-line stderr note (:7954-7957) follows the cited qsa guard's own shape
  (engines/qfn/src/kernels/cuda/qsa_select.cu:2244, verified present).
- CMakeLists.txt:1564-1567 - the target + `add_test`, inside the ik2 CUDA/HIP-conditional block (:1473), mirroring
  the mm3_* add_executable+add_test idiom; CMAKE_CXX_STANDARD 20 is global (CMakeLists.txt:31). The three immediate
  neighbours (ik2_plan/block/conf_window_test) carry no `add_test` - the registration is the majority house idiom,
  disclosed in REPORT §7 item 4.

## Feature OFF / unchanged paths

- SAGUARO_IK2_WGMMA=0: the env expression is byte-identical to the base (:7935 = base :7920's); no probe (:7940),
  no stderr line (:7954's `!env_off` gate), returns 0 - the mma.sync kernel, same output. The only delta vs base:
  the two read-only attribute queries (:7937-7938) now also run with the switch off (the base returned before
  them); no observable effect.
- Not-Hopper cards: no probe (the major==9 gate), no line, returns 0 - identical to base.
- Hopper with a proper sm_90a image: the once-per-process probe (one 4-byte alloc, one 1-thread launch, one copy,
  one free) then keep -> the wgmma kernel, same output bits as base.
- The only behaviour change is the fix's target: a Hopper card whose image lacks the feature (a plain-sm_90 build,
  or a hand build with the short `-arch=sm_90a`) goes from a trap to the mma.sync kernel plus the one line.

## Locks, threads, stdout

No locks introduced; the probe runs once under the magic-static guard, concurrent callers block on the init, no
nested acquire of a non-reentrant lock. No stdout writes; the one new line is a single stderr fprintf, once per
process, fallback case only - no interleaving beyond the usual.

## Generated file

serve/qfn_engine.py untouched (absent from the diff) - the generated-file rule not engaged.

## Tests (re-run by me, CPU-only)

- `g++ -std=c++20 -Wall -Wextra -Werror tests/ik2_wgmma_test.cpp` -> `ik2_wgmma_test: ok`, rc 0. The 10 checks
  (tests/ik2_wgmma_test.cpp:26, :29, :32-36, :41-43) cover the keep, the switch off, the four not-Hopper cards, and
  the three falls the fix is about (sm_90 image, probe unable to run, nothing probed).
- Mutant re-run (scratch/mut, the rule with the probe's terms dropped): exactly the three probe checks FAIL, rc 1 -
  the test discriminates, it is not vacuous.
- Coverage note: the test exercises the pure rule, not the host composition inside `fa_wgmma()` (env parse order,
  probe gating, the stderr line) - unavoidable without a GPU, disclosed in the report; the manager's GPU list
  covers it.

## Compile-level claims (independently re-verified)

- Macro discrimination, nvcc 13.1 (the plan-sanctioned toolchain, run only): scratch/feat_check.cu compiles with
  `--generate-code=arch=compute_90a,code=[compute_90a,sm_90a]` (rc 0) and #error-fails on compute_90, compute_75,
  and the short `-arch=sm_90a` - the report's §4 claims and the §4 bullet-3 toolchain quirk (pre-existing) all
  reproduce.
- scratch/s1b_ik2_sm{90,90a,75}.log: 0 errors; warning sets identical to the base logs (4x #177-D kFaRawQ4 /
  float_to_bits / q2_dot4 / fp4_dot4 on sm_90 and sm_90a, 3x without float_to_bits on sm_75).
- The audit citations verify in-repo: branch saguaro/q1-sm80-paths-audit, REPORT-sm80-paths-audit.md:129 (the WG
  row: "B, not fixable by a version check - host API cannot distinguish sm_90 from sm_90a ... needs a probe
  kernel") and :339-341 (§7 item 4's two options).

## Plan deviation (accepted)

The plan named image_arch.hpp's cudaFuncGetAttributes mechanism; the plan's own cited audit says the version fields
cannot tell sm_90 from sm_90a (both read 90), so a `>= 90` gate would neither fix the trap nor stay inert on correct
90a builds. The branch keeps the image_arch.hpp FORM (pure header + CPU test) and takes the audit's own option 1
(the probe kernel). The deviation is disclosed with reasons in REPORT §2 and is justified. The plan's other clauses
(compile sm_90 / sm_90a / sm_75 nvcc-only, the CPU unit test, the CHANGELOG line) are all met.

## Paths, secrets, hygiene

No paths outside the repo in the diff; the report's only outside cite is the plan-sanctioned toolchain binary
(/usr/local/cuda-13.1/bin/nvcc, run, not read-listed). No secrets. The worktree is clean; scratch/ is gitignored.
The duplicate empty "### Saguaro 1.3.6 (unreleased)" heading is pre-existing since the base (base CHANGELOG :22/:26);
the new line went under the first (CHANGELOG.md:25), as disclosed in REPORT §7 item 3.

## GPU tests left to the manager (none run here - carried from REPORT §6)

1. H100, the stock build (the ik2 filter's 90 -> 90a, CMakeLists.txt:1455-1456): Inkling 2 prompts and decodes run,
   the wgmma path selected, answers as before; the A/B against SAGUARO_IK2_WGMMA=0 if the warpgroup's speed is to be
   re-confirmed.
2. H100, a plain-sm_90 ik2 image - the trap case (a CMAKE_CUDA_ARCHITECTURES the filter passes through as is):
   before this branch the run trapped; now the mma.sync kernel runs with the one line, answers correct.
3. H100, a hand build with the short `-arch=sm_90a` (the §4 quirk): the probe answers 0, the fallback and the line
   follow - consistent, not a regression.
4. The non-Hopper cards unchanged - T4 (sm_75) / P40 (sm_61) / the RX 9070 XT: fa_wgmma() returns 0 without probing;
   the ik2 card checks as usual (tools/ik2/t4_check.sh's tests, the P40 sweeps).
5. SAGUARO_IK2_WGMMA=0 on H100: unchanged - off, no probe, silent.
6. The HIP compile and the AMD smoke of saguaro-ik2 (no ROCm here): the probe's whole API surface is in the
   hip_compat shim (include/maya/hip_compat/cuda_runtime.h's cudaMalloc / cudaMemcpy / cudaMemcpyDeviceToHost /
   cudaFree / cudaGetLastError defines - verified), `<<<...>>>` is the file's existing launch idiom under HIP, and
   `__CUDA_ARCH_FEAT_SM90_ALL` is undefined on an AMD pass, so the probe answers 0 and the rdna branch ignores the
   WG template argument either way - the compile is the check.
7. The SYCL compile of ik2_kernels.cu (no Intel compiler here): the sycl_compat shim declares the same APIs
   (include/maya/sycl_compat/cuda_runtime.h:146-149, :289-339 - verified).
8. `ctest -R ik2_wgmma_test` on any machine where the ik2 block builds (the target is CUDA/HIP-conditional, as the
   engine's other pure-decision tests are).