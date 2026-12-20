# REPORT nc-n0-8 - NemoChonk N0.8: the CPU lane (the RAM experts' rows on the x86 tiers), N0

Commit 538c4dce5 (the lane + its test), on step 0's merge of saguaro/q1-nc-n0-7 (N0.7's MoE library -
the dep column's dependency: the latent expert shapes, the wblock32 exact-int policy, the act_quant
activation rules, the moe_types table), base int-p3d. Sources: our own DS4 CPU-lane code
(ds4_gguf_cpu.cpp's tier structure + detect(), ds4_mx_kern.inc's one-body-per-tier pattern), the
family's own CPU core (models/nemochonk/moe/moe.hpp - the numbers the lane reproduces), llama.cpp MIT
as the tree carries it (third_party/ggml's kvalues_fp4 grid; the core's qrow_dot is ggml-cpu's generic
rows, pinned bit-exact by nemochonk_moe_ggml_test). D-043: no Maya nemochonk / qwen4moe path read or
copied. No GPU, no nvidia-smi, no engine, no card time; everything run CPU-only with
CUDA_VISIBLE_DEVICES=, logs under scratch/n0-8/. The two sanctioned toolchain arms (the HIP syntax
check's --rocm/--ggml trees, the nvcc 13.1 at /usr/local/cuda-13.1) are the run brief's, build-only.

## Built

One CMake target (nemochonk_moe gains moe/moe_cpu_lane.cpp) + one test executable, all under
models/nemochonk:

- moe/moe_cpu_lane.hpp - the API: up_tier / down_tier (and up / down on the default tier) over
  1..8 activations (kMaxN, DS4's rows_n cap) and a row window [r0, r1), for the three published
  expert types (MXFP4, Q2_K, IQ3_S); the activations are the core's act_quant's codes and scales -
  the lane quantises nothing itself, so the golden's q8_0_act / quantize_row_q8_K rules stay the
  single source; the core's own types (F32 / F16 / BF16 / Q8_0) are refused, as the device refuses
  F32 / BF16 experts. The tier enum (scalar / avx1 / avx2 / avx512), tier_ok / tier_name / tier().
- moe/moe_cpu_lane.cpp - the tier detection (DS4's detect() minus the VNNI / measurement parts: the
  lane's tiers are integer-only and the pick is a deterministic priority, avx512 > avx2 > avx1, no
  measurement, no SAGUARO_* knob - CFG-2), the scalar reference's MXFP4 row dots (the core's wcode32
  decode + an exact int dot), the shared finish, the IQ path and the dispatch (a tier the CPU does
  not run falls back to the scalar one, as mx_rows_tier does; the geometry guards throw: the type,
  the contraction % 32 / % 256 as moe_forward guards, nt, the row range).
- moe/moe_lane_kern.inc - the MXFP4 int dots, one body for the x86 tiers (DS4's ds4_mx_kern.inc
  pattern: included once a tier, inside the unnamed namespace, after <immintrin.h>, with NL_NS /
  NL_ATTR / NL_128 / NL_256 / NL_512; decode32 - the block's 16 code bytes to the 32 kvalues_fp4
  codes through a pshufb LUT; dot32 - the codes sign-extended to int16 and madd'd against the int8
  activation codes at the tier's width; row<N> - the row's blocks decode once, however many
  activations ride the call).
- The bit-identity design (DS4's rule, the plan's): the tier-specific part is ONLY the exact int32
  32-block dots - exact integers (|D| <= 48768, no overflow at any width), so every width gives the
  same integer whatever order it sums in. The f32 epilogue and the block-order accumulation are one
  shared baseline noinline function (finish_mx: moe.hpp's wblock32 + qrow_dot op for op -
  (float)D * (ad * ws) in f32, summed in f32 in block order, relu2_one for the up), outside any
  tier, so no tier's FMA-enabled body re-contracts it: the tier never changes an answer. Q2_K /
  IQ3_S take the core's qrow_dot on every tier (the lane's IQ path IS the core's arithmetic -
  vector IQ rows are a follow-up; DS4's ds4_iq512_kern.inc / iq_avx1_kern.inc the idea source).
  A baseline build (this project's x86 baseline: no FMA target, so no contraction anywhere) gives
  the core's bits exactly; an FMA-compiled consumer of moe.hpp may contract its accumulate one ulp
  a block - the bars absorb that, and the test compares in a baseline build where they are equal.
- tests/moe_cpu_lane_test.cpp - below. CMake: nemochonk_moe_cpu_lane_test, FIXTURES_REQUIRED
  nemochonk_fixtures, LABELS nemochonk.

The lane is the kernel seat for N1.2/N1.3 (the placement's CPU-lane plan and the Experts::Residency
hook-up call up_tier / down_tier for the RAM tier; the shortcut-MoE overlap - the lane's experts
first, the GDP/attention mixer on the card meanwhile - is the caller's, per section 4/5).

## Tests run, with results (CPU only, CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp)

This host is an AVX1-only Xeon E5-2660 v2 (mangonel's class - the plan's "the AVX1 tier mangonel
needs"): scalar + avx1 run; avx2 / avx512 compile (target-attributed, as DS4's tiers do) and are
NOT executed here - their bit-identity is owed to a host that runs them (below).

- nemochonk_moe_cpu_lane_test: 1055 checks, 0 failed. Every tier the CPU runs vs the scalar tier
  and vs the core's expert rows bit for bit (memcmp) - MXFP4 / Q2_K / IQ3_S, 1..8 activations,
  three row windows (full, [2, out-2), the last row), clamp 16 and 4, small (1e-3) activations, a
  zeroed activation block (amax 0 -> d 0, codes 0) and a Q8_K negative first max; the down over the
  up's own outputs (the chain's real input); a known-answer MXFP4 row (the decode's orientation -
  lo nibble = values 0..15, hi = 16..31; the E8M0 scale; the f32 step exact: -384 * (2.0 * 0.5);
  the relu of a negative; the clamp saturation at tanh(384/16)^2); the default tier's bits; the
  guards' throws (the core's own types, the contraction guards, nt, the row range, a bad tier); and
  the tiny-mx fixture's blk.2 experts through moe_forward's own picks - acc bit-exact against the
  lane's up -> down over the picks in moe_forward's (t, j) order, and expert 0's rows core vs lane
  direct. The test caught two real defects before commit: decode32 loaded the block's code bytes
  from blk instead of blk + 1 (the E8M0 byte's place), and the first draft's known-answer byte
  decoded to -1/+12 rather than -12/+12.
- The family's other modules, one at a time, unchanged from the merged tree: nemochonk_fixtures rc
  0; nemochonk_ref_test 122/0; nemochonk_moe_parity_test 11514/0; nemochonk_moe_fake_test 73/0;
  nemochonk_moe_ggml_test 325/0 - the last three at the N0.7 branch's exact figures (review9's
  record), so the merge + the lane leave the core's pinned numbers untouched.
- Full build: rc 0, 270 steps, 0 warnings under maya_warnings (scratch/n0-8/build-full.log).
- tools/check_env_ban.py: OK - 3116 reads, all in the allowlist (2263 pairs); this job adds no
  SAGUARO_* read (CFG-2).
- HIP: tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16: 91 of 91 HIP compiles clean
  for gfx1201 (scratch/n0-8/hip-syntax.log) - the merged tree's family sources included (the lane
  itself adds no HIP source; it is plain C++).
- CUDA: nvcc 13.1.115 (V13.1.115) -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra
  -I models -I third_party/ggml -I include -c models/nemochonk/moe/moe_gpu.cu: 0 warnings, 0
  errors (scratch/n0-8/nvcc-sm75.log; the 939,456 B object - build only, no GPU run).
- The full ctest was NOT re-run (the run brief: only the plan-named modules, one at a time); the
  diff is additive under models/nemochonk - 0-line diffs on serve/ include/ src/ engines/ from the
  base (git diff verified), nothing outside the family links nemochonk_moe, and the five family
  modules above cover the target's whole surface.

## What the card checks later must prove

1. The avx2 / avx512 tiers' bit-identity on a host that runs them (mortar: the 9800X3D's AVX-512 +
   VNNI): re-run nemochonk_moe_cpu_lane_test there - the tier_identity checks extend to every tier
   tier_ok admits, with no code change. Their reductions are hand-verified (the integer sums are
   exact, so any pairing order gives the same int) and the avx1 tier ran bit-exact here, but only
   execution on the wider ISAs closes it.
2. Real-weight parity at the NC BAR: the lane == the core bit for bit in a baseline build, and the
   core is pinned to llama.cpp 3ea58b12's seams by nemochonk_moe_parity_test - so the lane inherits
   that pinning; the card run proves it on the published files (the ggml-org MXFP4 + Q8_0 dense
   primary path, the Q2_K expert file per the manager amendment, unsloth UD-Q8_K_XL's BF16 dense
   around them): rel <= ~1.5e-2 per seam vs the nano goldens, picks under the near-tie rule
   (unexplained flips 0), activations per gguf.q8_0_act (id = 127/amax, ties to even). The goldens
   are outside this worktree (/opt/llm/models/...) - the manager's fetch, as N0.7's report records.
3. No requantizing anywhere (Ken 12-18): the lane consumes the published GGUF bytes as they are -
   the E8M0 / f16 scales decoded, never re-rounded; verify on the card run that a real file's expert
   tensors flow through up_tier / down_tier unmodified.
4. Speed is NOT claimed: the lane is correctness-first (the sequential block-order accumulation is
   the core's; the decode amortises over the activations, not over rows). The PolyStrata #872
   two-row AVX-512 target and any measured tier pick (DS4's measure_tier pattern) are N0.11 /
   N1.2's, on card.
5. The aarch64 build (Grace / DGX Spark): the lane is scalar-only there by construction (the NL_X86
   guard); a build of models/nemochonk on aarch64 confirms it (not done here - this box is x86).

## Reproduce (CPU, <= 16 threads)

    cmake -S . -B scratch/build-n0-8 -G Ninja -DMAYA_BUILD_TESTS=ON
    cmake --build scratch/build-n0-8 -j 16
    CUDA_VISIBLE_DEVICES= TMPDIR=$PWD/scratch/tmp ctest --test-dir scratch/build-n0-8 -R nemochonk_moe_cpu_lane_test
    /usr/local/cuda-13.1/bin/nvcc -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra \
        -I models -I third_party/ggml -I include -c models/nemochonk/moe/moe_gpu.cu -o scratch/n0-8/moe_gpu.o
    python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax \
        --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16
    python3 tools/check_env_ban.py

Logs: scratch/n0-8/{configure,build-full,build-lane,ctest-nemochonk_*,lane-run,hip-syntax,nvcc-sm75,env-ban}.*

## Open / follow-ups (not this job's)

- The avx2 / avx512 execution proof (1 above) - the manager's, on a host with those ISAs.
- Vector IQ rows (Q2_K / IQ3_S dots at the tier widths): the lane serves them through the core's
  qrow_dot today; DS4's ds4_iq512_kern.inc (AVX-512) and iq_avx1_kern.inc (AVX1) are the idea
  source, N0.11's tuning pass the seat.
- A measured tier pick (DS4's measure_tier) if the priority order ever mispredicts on a real host;
  today's pick is deterministic and the bits are tier-invariant either way.
- Row prefetch (DS4's pf parameter) and the D-buffer hoist out of the call: N1.2's overlap work.
- The residency wiring (VRAM cache / RAM tier / file tier, the give-way order): N1.3, per the plan's
  dep column - the lane is the kernel seat it calls.
- The step-0 merge brought saguaro/q1-nc-n0-7's tree in whole (39 commits: N0.1's fixtures + ref
  tools, N0.7's MoE library, its reports / reviews / FIX-REPORT per the house pattern); that tree's
  own open items (the community GGUF header read before N0.2, the Q2_K file's real-weight parity)
  stand as N0.7's report records them.