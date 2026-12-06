# REPORT-bl34-q6k-cpu-rows - QFN CPU lane: multi-token Q6_K expert rows, AVX1 + AVX2, bit-exact against ggml

Plan: PLAN-bl34-q6k-cpu-rows.md (P100-kernels survey idea 5). Base: saguaro/dev (52eb99cf4).
Run: unattended, CPU-only on mangonel (E5-2660 v2, 40 cores, AVX/SSE4.2/F16C - no AVX2, no FMA), no GPU touched.

## What changed

Q6_K (ggml type 14) expert rows join the CPU lane's multi-token kernels - the Q4_K/Q5_1/Q8_0 scheme from
003ec6214/5ba609af1 extended to Q6_K: the weight side of each 256-value block (the 6-bit quants ql + qh's two
bits per group, the 16 8-bit scales and their shuffles, the fp16 d) is decoded once per block, then every token
in the window runs ggml's own integer chain and ggml's own float order, so each token's row is ggml's per-token
vec_dot to the bit whatever the group size (no #152 rule; a token's rows do not depend on how many tokens share
the call). Re-implemented from the vendored ggml's (MIT, third_party/ggml; the build's ggml is the pinned
llama.cpp 3cf03257f) ggml_vec_dot_q6_K_q8_K - its __AVX2__ branch for kq_avx2.cpp, its __AVX__ branch for
kq_avx1.cpp. Nothing from the survey's source repo (unlicensed, and its path is outside this worktree - see
Open questions) was read or copied.

Because both kernels are bit-exact against ggml's dot, model output does not move on or off these paths - the
change is speed only, where a gate takes the kernel.

### Step 1 - AVX2 (commit 2a71d3d6d)

- engines/qfn/src/kernels/cpu/kq_avx2.cpp: q6k_dot - ggml's __AVX2__ branch with the token loop inside the block
  loop (the file's q4k_dot shape: acc[MAXT], runtime nt). Per block once: the eight 32-value groups' 6-bit quants
  (q4bits1/2 + q4bitsH's four 2-bit masks), the 16 scales widened (scales_16) and shuffled per group (new
  k_shuffle_q6k/get_scale_shuffle_q6k - ggml's get_scale_shuffle table, each scale x8). Per token per block:
  d = y->d * xd, the bsums-x-scales <<5 -32 correction (q8sclsub), four maddubs + four scale madds, ggml's
  sumi accumulation order, sub, one fmadd of d * cvt(sumi); hsum_float_8 at the end. dot_rows gains case 14, so
  kq256_gu_rows / kq256_rows take Q6_K.
- engines/qfn/src/kernels/cpu/native_expert.cpp: kq256_supported gains 14; the gate/up gate takes
  (gu_type == 12 || gu_type == 14) and the down gate (d_type == 7 || 8 || 14), both still behind the
  SAGUARO_KQ256=1 opt-in and nt >= 2, same as Q4_K today (one token keeps ggml's dot: the same bits, less
  overhead).
- engines/qfn/include/strata/kernels/cpu/kq_avx2.hpp: comments name Q6_K (14).

### Step 2 - AVX1 twin (commit 7eba68b63)

- engines/qfn/src/kernels/cpu/kq_avx1.cpp: q6k_dot<NT> - ggml's __AVX__ branch (128-bit integer lanes:
  q8sums/scales split into two 8-byte halves, eight 16-value groups per 128 values, sumi_0/sumi_1 lane
  structure as ggml builds them) in the file's rows_pass scheme (kNT = 4, accumulators in registers). No fast
  form (Q6_K's lane structure is the answer; `fast` leaves it untouched, as for Q8_0). mul + add, never FMA
  (the file is -mno-fma), hsum_float_8 at the end. The rows_pass dispatch gains case 14.
- engines/qfn/src/kernels/cpu/native_expert.cpp: kq128_supported takes (type == 12 || type == 14) ? n % 256 == 0
  (Q6_K blocks are 256 values, like Q4_K). On an AVX-only host this path is on by default (kq128_mode: 1 exact,
  SAGUARO_CPU_KERNELS=old keeps ggml's dot, =fast has no Q6_K form) - the tier's existing behaviour for
  Q4_K/Q5_1/Q8_0, and bit-exact, so no output change.
- engines/qfn/include/strata/kernels/cpu/kq_avx1.hpp, native_expert.hpp: comments name Q6_K.

### Step 3 - parity (commit de0df278e)

- engines/qfn/src/kernels/cpu/kq_avx1_parity.cpp: the default pairs gain q6_K/q8_0; scramble_scales learns that
  Q6_K's one fp16 field (d) is the block's LAST two bytes (ql/qh/scales come first), not the front's - the
  random-byte experts' scales still cover subnormal, zero, negative and any finite class. The existing checks
  then cover Q6_K: nt 1..9/16/64 (odd group sizes included), quantized and random-byte experts, 3 row ranges,
  direct kernel and native_*_rows dispatch, memcmp-equal to ggml's vec_dot per token, plus the fast-form
  group-size invariance (Q6_K fast = exact = ggml's bits, so it contributes 0 to fast_rel).
- engines/qfn/src/kernels/native_expert_parity.cpp: the AVX2 kq256 check (bitwise vs ggml's vec_dot for
  nt 1..8, then 4-token timing) now takes the gate role for type 14 as well as 12 - the down role already
  follows kq256_supported. This is the GPU binary's CPU half; see the manager list below.
- kq_cpu_bench needed no change: q6_K/q8_0 is already one of its pairs and it runs the engine's own entry
  points (native_gu_rows + native_down_rows), so on an AVX1 host it measures the kq128 path, and with
  SAGUARO_CPU_KERNELS=old the ggml one.

## Files

- engines/qfn/src/kernels/cpu/kq_avx2.cpp (q6k_dot, case 14, k_shuffle_q6k, header comment)
- engines/qfn/src/kernels/cpu/kq_avx1.cpp (q6k_dot<NT>, case 14, k_shuffle_q6k, section comment)
- engines/qfn/src/kernels/cpu/native_expert.cpp (kq256_supported, kq128_supported, gu/down gates, comments)
- engines/qfn/include/strata/kernels/cpu/kq_avx2.hpp, kq_avx1.hpp, native_expert.hpp (comments)
- engines/qfn/src/kernels/cpu/kq_avx1_parity.cpp (q6_K/q8_0 pair, scramble_scales Q6_K, header comment)
- engines/qfn/src/kernels/native_expert_parity.cpp (kq256 check: gate role type 14)

Commits (per step, nothing else): 2a71d3d6d, 7eba68b63, de0df278e. This report is committed with git add -f
(the manager's shared .git/info/exclude holds REPORT-*.md, as in 62728f893/bb324e992); the PLAN file stays
untracked, per the plan's own rule.

## Build (CPU only)

engines/qfn configured standalone, CPU-only (SAGUARO_ENABLE_CUDA=OFF default, SAGUARO_NATIVE_EXPERTS=ON
default), ggml from the repo's own history: the vendored subset at 316d55f5f (third_party/ggml, the pinned
llama.cpp 3cf03257f per third_party/ggml/VERSION.txt) extracted to scratch/ggml-vendor and passed as
-DSAGUARO_GGML_DIR - no download, nothing outside the worktree read. ggml-cpu built -march=native, which on
mangonel is AVX/SSE4.2/F16C without AVX2 - so ggml's Q6_K/Q4_K dots are the __AVX__ branch, exactly the
reference kq_avx1.cpp reproduces (and why kq_avx1_parity's parity mode runs here instead of skipping).
nice -n 19, -j 8, build dir scratch/build-bl34. Targets built (the plan's list, minus the one that needs CUDA):
libstrata_kernels_cpu.a (the engine lib: kq_avx2.cpp, kq_avx1.cpp, native_expert.cpp and the rest),
kq_avx1_parity, kq_cpu_bench - 48/48 build steps clean, no warnings of note. The plan's "AVX2 parity"
(native_expert_parity) is not buildable on mangonel (no CUDA toolkit, no nvcc, its includes need the GPU
headers) - it goes to the manager below; its one-line edit is a gate condition.

## Tests run (one at a time, CPU only) and results

1. kq_avx1_parity (parity mode; scratch/kq_avx1_parity-out.txt):
   "kq_avx1_parity: all 616 checks passed (exact rows bit-exact)" - pairs q4_K/q5_1, q8_0/q8_0, q4_K/q8_0 and
   the new q6_K/q8_0: quantized + random-byte experts, nt 1..9/16/64 (odd group sizes included), 3 row ranges,
   direct kq128 kernel and native_gu_rows/native_down_rows dispatch, each token memcmp-equal to ggml-cpu's
   __AVX__ vec_dot; fast-form group-size invariance held; fast vs ggml max |diff| / max |value| = 1.18e-06
   (limit 1e-5; that is Q4_K/Q5_1 fast - Q6_K has no fast form). Q6_K's row: "q6_K/q8_0: checked (quantized +
   random-byte experts, nt 1..9/16/64, 3 row ranges, kernel + dispatch)".
2. kq_avx1_parity --bench --pairs q6_K/q8_0 --threads 1,8 --nt 1,2,4 (arms interleaved and rotated per rep,
   242 experts of 4.429 MB; scratch/kq_avx1_parity-bench-q6k.txt) - the fairer set on this loaded host:

   | nt | threads | old (ggml) | new (kq128) | new/old |
   |----|---------|-----------|-------------|---------|
   | 1  | 1       | 1437 us   | 1564 us     | 0.92x   |
   | 1  | 8       | 2926 us   | 3606 us     | 0.81x   |
   | 2  | 1       | 2338 us   | 2071 us     | 1.13x   |
   | 2  | 8       | 4307 us   | 4617 us     | 0.93x   |
   | 4  | 1       | 2886 us   | 2088 us     | 1.38x   |
   | 4  | 8       | 5728 us   | 4335 us     | 1.32x   |

   The "fast" arm is the same code as "new" for Q6_K and differs from it by up to 0.18x between arms in the
   same process - that is the noise floor here: at nt 1 new is within noise of old (the plan's decode case is
   ~1.4 tokens/group, i.e. mostly nt 1-2), at nt 2-4 new is generally faster (1.13-1.38x at one thread).
3. kq_cpu_bench --pairs q6_K/q8_0 --threads 1,8 --nt 1,2,4 (4096 MB, 969 experts of 4.429 MB; two separate
   processes per arm, run twice each because the host's loadavg fell 125 -> 70 mid-measurement;
   scratch/kq_cpu_bench-{kq128,old}{,-r2}.txt). GB/s of weights:

   | nt | threads | kq128 r1 | old r1 | kq128 r2 | old r2 |
   |----|---------|----------|--------|----------|--------|
   | 1  | 1       | 2.1      | 1.7    | 1.6      | 2.9    |
   | 1  | 8       | 8.5      | 7.8    | 10.4     | 11.1   |
   | 2  | 1       | 1.8      | 1.4    | 2.0      | 1.6    |
   | 2  | 8       | 8.6      | 5.2    | 10.3     | 8.8    |
   | 4  | 1       | 1.1      | 0.8    | 1.0      | 0.9    |
   | 4  | 8       | 4.5      | 7.1    | 5.2      | 4.6    |

   Run-to-run spread exceeds the arm difference on this shared, loaded box (the nt 4 / 8-thread arm even flips
   sign between runs) - treat these as context, not a measurement; the interleaved set above is the one to
   read. Both agree with the plan's honest estimate: 0-3% decode on configs that spill experts to the CPU,
   likely noise at ~1.4 tokens/group; it stays opt-in on the AVX2 lane (SAGUARO_KQ256) unless a card A/B says
   otherwise.

Not run here (rules): no GPU binary, no engine, nothing that touches a card. native_expert_parity is not
built or run on mangonel (no CUDA); the AVX2 q6k_dot is compile-checked only (it is compiled into
libstrata_kernels_cpu.a; mangonel's CPU has no AVX2 to run it).

## GPU / card-machine tests for the manager (deliberately not run here)

1. native_expert_parity --synthetic q6_K/q8_0 (ctest native_expert_parity_q6_K/q8_0) on a CUDA machine with an
   AVX2 CPU: the AVX2 kq256 check now covers Q6_K in both roles - kq256_rows for the Q6_K gate and down rows
   bitwise vs ggml's vec_dot for nt 1..8 (odd group sizes included), plus the 4-token timing; the whole-blob
   checks (float reference, CPU path, GPU path, width invariance 1 vs 3 tokens) run as before. This is the
   first run that exercises the AVX2 q6k_dot at all.
2. native_expert_parity_refuses_q6_K (WILL_FAIL) must stay failing-as-expected: this work is the CPU lane
   only - native_expert_supported (the GPU expert kernels) is untouched, so a build without SAGUARO_Q6K_EXPERTS
   still refuses the pair, and one with it (the default) still runs q6_K/q8_0 through the GPU kernels.
3. The plan's card step, unchanged: Qwen4 UD-Q4_K_XL with experts spilled (mortar 9070 XT), SAGUARO_KQ256=0/1,
   one load each - the engine-level A/B. (On that box the AVX2 gate is what moves; the AVX1 twin is for the
   Xeon-only tier.)

## Open questions

1. SURVEY.md is not in the tree. The plan's source path
   (/data/llm/logs/opencode-dev/plans/q1/p100k-survey/REPORT-p100k.md) is outside this worktree and the run
   rules refuse it, and the survey is not in this repository's git history (searched: no REPORT-p100k, no
   p100k commit - unlike the k5 survey, which earlier steps read back out of 68d33f147). The plan's own text
   carries idea 5 completely (files, lines, the ggml reference, the opt-in policy), and the work followed it;
   if the manager wants SURVEY.md copied in byte-for-byte, someone who may read the logs path has to do it.
2. The AVX2 q6k_dot has no run yet anywhere (mangonel is AVX1-only; native_expert_parity needs a GPU
   machine). Its bit-exactness rests on the transcription of ggml's __AVX2__ branch plus the AVX1 twin's
   passing parity (same scheme, same ggml source, different lane width) - manager item 1 above closes it.
3. Q6_K on an AVX-only host now runs the kq128 kernel from nt 1 (the kq128 gate has no nt condition, as for
   Q4_K/Q5_1/Q8_0 today), while the bench shows nt 1 within noise of ggml's dot (0.81-0.92x, inside the
   +-0.18x arm noise). If the manager would rather Q6_K waited for nt >= 2 on that tier too - or be opt-in -
   it is a small follow-up in native_expert.cpp's kq128 gate; nothing in the plan asks for it, and the
   bit-exactness makes either choice output-neutral.
4. native_expert_parity.cpp is not compile-checked here (no CUDA headers on mangonel); the edit is the one-line
   gate condition `(role == 0 && type != 12 && type != 14)`. The manager's build confirms.
5. The bench numbers want a quiet host (or the card A/B) before anyone reads a gain into them; on this box
   the measurement noise exceeds the effect the plan itself predicts.