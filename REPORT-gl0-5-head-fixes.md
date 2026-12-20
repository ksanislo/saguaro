# REPORT-gl0-5-head-fixes.md — job GL0.5-head-fixes (the mac review's fixes)

Base: saguaro/q1-gl0-5-head 5705a5edb (the branch the mac review read; REVIEW-RESULT's MERGE-WITH-NITS).
Fixes the review in ref/mac-review-gl0-5-head.md per PLAN-gl0-5-head-fixes.md — all six plan items done,
one commit each: 95ad2bc90 (step 1, the `<string>` blocker), b0b99a5cb (step 2, GL_ACC), fa11dca71
(step 3, the claims), b008ce2a5 (step 4, the two test cases), f46193d25 (step 5, throw not exit),
a750baae6 (step 6, the wave32 assert), this REPORT. CPU only for every numeric result: no GPU runs, no
card time, no engine runs, no CUDA/HIP test binary executed — the two toolchain checks the plan binds
(the CUDA sm_75 build, the HIP syntax check) are compile-only, and the on-card parity stays the
manager's (gl0-5-head's REPORT list, unchanged). Commits are on the local branch; nothing pushed (the
plan: "the manager pushes").

## What changed

**Step 1 — the BLOCKER: `#include <string>`** (`head_cpu.cpp`, `head.cu`). Both files build their guard
messages with `std::to_string`, and libc++ (macOS) has no transitive `<string>` — they built only on
libstdc++'s. The include is added to both; the review asked to check the two tests too — `head_test.cpp`
and `head_fixture_test.cpp` already carried it (lines 22 and 20), confirmed, no change. (`linear_cpu.cpp`
and `linear.cu` have the same `std::to_string`-without-`<string>` shape; `linear_cpu.cpp` compiles on
libc++ through `<vector>` — the mac review's own run proves it — and `linear.cu` only compiles under
CUDA/HIP; `linear.cu` gains the include in step 5, where the throw messages force it. Left otherwise,
out of the plan's named files.)

**Step 2 — fp64 is a typedef, not hard-wired** (`linear_body.inc`, `head.cu`, `head_cpu.cpp`,
`head.hpp`, `head_fixture_test.cpp`). The review's Metal showstopper: the head chain accumulated in
`double` and ran `tanh((double))`, and MSL has no double. `linear_body.inc` now carries:

- `GL_ACC` — the head chain's accumulator typedef (`GLIMMER_ACC`'s, `double` unless the build defines
  it), with the file note saying what a build without a usable double does: define `GLIMMER_ACC`
  (float today, Kahan later) before the include.
- the epilogue's hooks — `gl_tanh`'s double/float pair (`std::tanh` / `std::tanhf`), the seam a Kahan
  build replaces with its own compensation.
- `dot_f32_act` / `dot_q81_act` / `head_epilogue` parameterised `template <class Acc = GL_ACC>` — the
  call sites are unchanged (the default instantiation resolves as before), and `head.cu`'s two kernels
  and `head_cpu.cpp`'s rows declare the accumulator as `detail::GL_ACC`, so nothing in the head chain
  hard-codes `double`.

`double` stays the default on CPU/CUDA/HIP and the default instantiation is today's arithmetic bit for
bit — every figure below is unchanged from gl0-5-head's (the fixture test's 1.51e-07, the linear
figures, the synthetic bitwise checks). The new test the plan names: `glimmer_head_fixture_test` runs
the golden's `result_norm` through the body's dot and epilogue instantiated at **float** — `logits_head`
(the float dot alone, scale 1 cap off) and `logits` (the float dot and the float tanh, the model's own
scale + cap) — at the goldens' 1e-5 bar: **worst rel 3.77e-07**, the Metal contract grounded before a
Metal build exists. The case skips with a note on a non-F32 head (a quantised head's goldens do not
exist yet — GL0.1's F1), so the manager's future slice run is unaffected. 105 checks now, 0 failed.
The `std::tanhf` in the float hook is compiled for the device passes under nvcc/hipcc like every other
`GL_DEVICE` function — both compile checks below cover it; no current build instantiates the float
accumulator (the default is double), so it is compile-only coverage today.

**Step 3 — the claims say what is guaranteed** (`head.cu` header, `head.hpp`; comment-only). The review's
item 4: "same bits on every backend" is stronger than guaranteed — nvcc/hipcc FMA-contract the Q4_K/Q6_K
dequant float math and the host vs device tanh can differ in the last bit. `head.cu`'s header and
`head.hpp`'s BACKENDS note now say the backends run one body and the agreement is held to the goldens'
1e-5 bar, not to the bit, and **the on-card parity check against the goldens is what decides**. The
review's nit 7: `head.hpp`'s chain comment said `tanh(scaled / softcap)`; the code multiplies by
`inv_cap` — the comment now says `tanh(scaled * inv_cap) * softcap` with `inv_cap` named as
`head_inv_cap`'s f32 reciprocal (code was right, comment fixed). Observation for the manager: the same
"same on every backend" wording sits in `linear_body.inc`'s file header (gl0-4's file); the plan named
the two head files, so it is left — the softening applies there verbatim when wanted.

**Step 4 — the two test cases** (`head_test.cpp`, 535 → 542 checks, 0 failed):

- **The cap saturates through the library's own entry.** The review's item 5: the tiny model never
  reaches softcap 20, so saturation was only at the synthetic `ref_epilogue` edges. Now `head()` runs on
  a weight row (a vocab entry) with one huge element against an activation row with a huge element at
  the same position: the output lands at **exactly ±cap** (the dot 1e19 * 1e19 = 1e38 stays finite in
  f32), a moderate output stays strictly inside, and nothing the head writes passes the cap. (The first
  draft of this case conflated the dimensions — weight rows are vocab entries, so one huge activation
  element saturates every output of its row; the caught failure and the scratch repro pinned it, and
  the shipped case aligns the huge weight and activation positions.)
- **The padded vocab, rows past the vocab.** A window whose vocab span is padded past the logits the
  head writes (stride 8, 5 logits per row) and a rows dimension past the vocab (10 rows over 5 entries):
  the addressing writes `rows * vocab_len` values at `(r * width) * vocab + vocab_off + o`, the padding
  stays untouched, the values agree with the tight (unpadded) run bitwise, and a shard of the padded
  vocab (weights' rows [2, 5) into the span's [2, 5)) addresses the same way with the shard's outside
  untouched.

**Step 5 — the library throws instead of `std::exit(1)`** (`head.cu`, `linear.cu`). The review's nit 8:
`check()` / `sync()` exited the process from library code. Both now throw `std::runtime_error` naming
the entry and carrying the CUDA error string — reporting a failed launch is the caller's call.
`linear.cu` gains `#include <string>` for the message construction (it already built messages with
`std::to_string` without it — step 1's latent gap, forced here), and `<cstdio>` / `<cstdlib>` leave both
files with the last `fprintf` / `exit` gone. Compile-only verification (the CPU backends carry no
`check()` / `sync()`): both sources compile clean under nvcc 13.1 `-arch=sm_75`, and the full CUDA build
below links with them.

**Step 6 — the wave32 assumption is asserted** (`linear.cu`). The review's item 10 (gl0-4 base, in this
plan's scope): the three `__shfl_down_sync` trees (`rms_norm_kernel`'s sum, `sandwich_kernel`'s two)
start at offset 16 under a full mask and the launches are 32-thread blocks — wave32 only; on a wave64
target (gfx9/CDNA) the tree would sum lanes outside the block. Of the plan's two options the
`static_assert` is the correct one: a `warpSize`-driven tree (`off = warpSize/2`) with a 32-thread
launch reads inactive lanes on wave64, so it would not fix the reduction either — the reduction and the
launch would both have to follow the wavefront size. `linear.cu` now static_asserts wave32 on the HIP
device pass, naming the gfx9 targets (the tree's own hip_compat keys off those `__gfxN__` macros) and
exempting engines/qfn's gfx906 path, whose shim remaps the shuffles to logical 32-lane warps — exactly
what the tree wants — with the message saying a wave64 build needs a wavefront-sized reduction and
launch. A probe of the toolchain first confirmed no generic wavefront-size macro exists (nothing the
assert could key off besides the target macros). Verified three ways: nvcc sm_75 clean; the gfx1201 HIP
syntax check passes 2 of 2 with `linear.cu` + `head.cu` named (no false fire — `head.cu` has no warp
intrinsics, the review verified); and `--arch gfx906` fails 0 of 1 **with the assert's message**, the
fire the assert exists for.

## Tests run (CPU-only; one module at a time)

- `glimmer_head_test`: **542 checks, 0 failed** (was 535 — the two step-4 cases add 7).
- `glimmer_head_fixture_test`: **105 checks, 0 failed** (was 102 — the float case adds 3). Trunk and
  slice worst rel **1.51e-07** at the 1e-5 bar (unchanged), **float accumulator 3.77e-07** at the 1e-5
  bar (new), q8_1 **5.4e-03** at the 0.1 bar (unchanged). `glimmer_fixtures` (its setup) passed.
- Regression for the shared body (`linear_body.inc` is the linear kernels' too):
  `glimmer_linear_test`: **1247 checks, 0 failed**; `glimmer_linear_fixture_test`: **94 checks, 0
  failed** (worst rel 4.55e-07 trunk / 3.29e-07 slice, q8_1 2.96e-02 at the 0.1 bar) — all unchanged.

Toolchain checks the plan binds (compile-only, no GPU run):

- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON` compiles `head.cu` and `linear.cu` and links
  `glimmer_head`, `glimmer_linear` and all four tests clean — **0 warnings, 0 errors**. The CUDA-built
  test binaries were built and **not run** (no card time).
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` passes **91 of 91** as the plan
  names it, and **2 of 2** with `models/glimmer/kernels/head.cu` + `models/glimmer/kernels/linear.cu`
  named. Plus the step-6 fire check: `--arch gfx906` fails with the wave32 assert's message, as it must.
- `tools/review_lint.py` rc 0; `tools/test_attribution.py` rc 0 (8 tests OK; the warn-only violation
  counts are the pre-existing ones in saguaro.py / docs, none of them this job's).

## Owed — not this job

- **Review item 3 (warp-per-row head perf) is a GL1 perf job**, per the plan: the head kernel's launch
  shape (one thread per (row, shard output), the whole 6656-wide dot in that thread's order, adjacent
  threads 3744 B apart) is the correctness-first shape, gl0-4's precedent. Warp-per-row dot + reduction
  before calling decode is the perf rewrite; when it lands, the bitwise claim is already softened (step
  3) to within-the-bar, and the `GL_ACC` seam (step 2) is what lets a backend drop fp64 — at 1/32-1/64
  rate on consumer cards that is part of the same perf story.
- **The on-card parity checks** (gl0-5-head's REPORT list) all stand unchanged: GPU parity against the
  goldens at 1e-5 (the fixture test takes `[model.gguf] [golden.gld]` and runs unchanged), q8_1
  bit-exactness on the card, the real 6656 x 202,048 shape and the real slice once its goldens exist
  (GL0.1's F1 — then the head's Q4_K golden the review's item 5 asks for; note the float-accumulator
  case skips on a non-F32 head by design, so it stays skipped on the Q4_K slice), the TP split across
  cards with the family's Comm (GL0.6), **gl0-4's C1 before the linear kernels' first card check**
  (the sandwich_kernel null deref — still gl0-4's, untouched here), and the read path + the eventual
  MMQ.
- The review's nits 6 (final norm + tied head are the caller's — matters if Qwen3.8-27B ties) and 11
  (the paper tip commits) are not in this plan's scope; nit 9 (the HIP shim's cuda_runtime.h) the
  review itself calls fine.

## Open questions

- The Metal contract's final form — float vs Kahan — is deferred to the Metal build by the plan ("a
  Metal build can choose float/Kahan later"). The seam is in place (`GL_ACC` + `gl_tanh` + the
  templates) and the float path is proven at 3.77e-07 on the tiny goldens; the decision waits for the
  Metal job, with the on-card parity check as the arbiter either way.
- Whether `linear_body.inc`'s file header gets the same claim softening as step 3 gave the head files
  (gl0-4's file; out of this plan's named scope — see step 3's observation).