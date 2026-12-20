# REPORT-gl0-10-act-int8.md — job GL0.10 (Muse Glimmer 1.5 30B, trained per-token INT8 activations)

Base `aceb442c4` (saguaro/q1-gl0-10-act-int8, after the gl0-4 merge). Commits: `fa6af1d82` (CPU backend),
`0226f8157` (CUDA / HIP backend), `55a127a77` (registry op), `cbe9189f1` (golden-parity test),
`331260e93` (slice KL), `0d958c255` (numpy float model), this REPORT — 11 files, +1615 lines. CPU only for
every numeric result: no GPU runs, no card time, no engine runs. The two toolchain checks the plan binds
(the CUDA sm_75 build, the HIP syntax check) are compile-only, and the on-card parity is listed below as the
manager's. I am not blocked. The inherited gl0-4 review papers (`BLOCKED.md` / `REVIEW-RESULT.md`; items
F1 / F2 / C1) were ruled by the manager on 12-20 and removed (commit `4b10dba9c`; the plan's MANAGER NOTE);
the references to them below are historical.

## What was built

The per-token INT8 activation path ("Q4 step 2"), one API over the two backends gl0-4 established, plus the
registry selection table and an independent numpy model of the recipe.

**models/glimmer/kernels/** —

- `linear.hpp` — the act_i8 format and the six entries. A row is the `n_in` int8 codes then one f32 scale at
  the tail (`act_i8_row_bytes = n_in + 4`, `act_i8_bytes(n_in, rows)`); `act_int8_types(t)` returns the four
  types whose weights take the exact integer dot (Q8_0, Q4_K, Q5_K, Q6_K — the ids the registry kernel also
  takes, no ggml runtime dependency), every other supported type runs the dequant half. The six entries:
  `quantize_act_i8`, `gemv_q_i8`, `mmq_i8`, `qkv_gate_i8`, `swiglu_i8`, `sandwich_i8`. The ActPath setting
  (`kActPathQ8_1` default, `kActPathInt8Classes` empty until G2, `act_path_for_class` never aborts on an
  unknown class). The act_i8 helpers are marked host+device under a guarded `GLIMMER_HD` macro so the device
  code calls them (a plain host build sees an empty macro); `__host__`/`__device__` are available before
  `cuda_runtime.h`, so no include reorder was needed.
- `linear_body.inc` — the one body both backends run. The quantise reproduces `engines/qfn`'s `quantize_act`
  rule per token: amax = max fabsf in index order (f32, exact and order-free), `d32 = amax/127.0f`, codes =
  `clamp(rint_even((double)x/(double)d32))`, the all-zero row's scale 0 and codes 0. The integer dot walks
  the weight blocks with exact int32 code products and `dp4a_mmq.hpp`'s `fmaf` combine per sub-block (the
  per-token scale in place of the q8_1 block's fp16 `d`; Q6_K folds its −32 bias as
  `fmaf(scale, (float)(i16 − 32*sa), acc)`); `dot4` is `__dp4a` on device, byte-wise on host; the dequant
  half expands `code*scale` into a 256-element scratch and accumulates in double ascending. Every type
  accumulates in ascending k so the two backends agree bit for bit.
- `linear_cpu.cpp` — the host backend, the one every test in this job runs. `mmq_i8` is `gemv_q_i8` bit for
  bit on the CPU (the integer walk is one thread per (row, output), so the MMQ and the GEMV are the same
  loop).
- `linear.cu` — the CUDA / HIP single source (nvcc sm_61+, hipcc wave32). `dot_act_i8` runs the CPU's two
  paths per (row, output) thread; `quantize_act_i8_kernel` is one warp per row (the amax by a shuffle tree —
  max is exact and order-free, so the warp's amax is the CPU serial loop's bits — then every lane quantises
  its strided values, lane 0 writes the scale); `mmv_q_i8_kernel` is the bit-exact MMV the plan's GEMV / MMQ
  variants rest on, which `gemv_q_i8` and `mmq_i8` both run. The three fused entries are the compositions
  gl0-4's `qkv_gate` / `swiglu` / `sandwich` are, over those two, so a fused result is bit for bit the
  composition's; `sandwich_i8` delegates to gl0-4's `sandwich` for the norms and residual then quantises
  `pre` per token. `maya/kernels/dp4a.hpp` is included after `cuda_runtime.h` as `glm_fast.cu` has it.

**models/glimmer/tests/** — two test modules, both registered in ctest:

- `act_int8_test.cpp` (no fixtures) — the synthetic checks, 123 of them.
- `act_int8_fixture_test.cpp` — the golden parity + the float model + the KL, 148 checks. Takes optional
  `[model.gguf] [golden.gld]` arguments, so it runs unchanged on a quantised slice once its goldens exist.

**models/glimmer/CMakeLists.txt** — `glimmer_act_int8_test` and `glimmer_act_int8_fixture_test` registered
in ctest, the latter behind `glimmer_fixtures` and needing `glimmer_ref`, both `LABELS glimmer`.

**tools/gen_kernel_registry.py + include/saguaro/config/kernel_registry_generated.hpp** — the op
`act_mmq_i8`, the selection table the GL0.10 plan names (the 27B, the second family, uses it): a cuda
variant needing `dp4a` (the int8 path, `mmv_q_i8_kernel`, `__dp4a` on sm_61+) and the one portable variant
every op carries (the q8_1 activation path, gl0-4's kernels — the fallback a class declaring no int8 dot
gets: sm_60, Metal, and the HIP classes until the iu8 WMMA / dot4 variants land, per the plan's "sm_60 and
Metal keep q8_1"). Regenerated header; `--check` passes; the cmake fat-binary target list is unchanged (it
comes from the class tree).

**tools/glimmer/act_int8.py + test_act_int8.py** — the numpy float model of the recipe (`quantize_act_i8`,
`dequant_act_i8`, `per_token_mm`), run as `python3 -m unittest tools.glimmer.test_act_int8`. The recipe is
now pinned independently in three places — the C++ per-value transcription, the C++ float model, and this
one — and all three agree bit for bit, including the ties-to-even edges.

## Tests run, with results

All on the CPU backend (the numeric ground truth), CPU-only:

- `glimmer_act_int8_test` — **123 checks, 0 failed**. What it holds: the act_i8 format against an
  independent re-quantisation (amax / 127, the codes dividing it in double rounded half to even and clamped,
  the all-zero row's scale 0 and codes 0) including the ties-to-even edges the plan separates from q8_1's
  rounding (2.5→2, 3.5→4, 0.5→0, 1.5→2, 126.5→126); the integer gemv over Q8_0 / Q4_K / Q5_K / Q6_K
  **bit for bit** against a per-value transcription of the pinned block walks, and against a float model
  (maya's decodes × code*scale in double) at **6.12e-06 worst rel** (Q8_0), 2.27e-06 (Q4_K), 4.84e-06
  (Q5_K), 4.57e-07 (Q6_K) — three orders under the 1e-3 bar; the dequant half **bit for bit** against the
  float model; the fused entries **bitwise** (memcmp) against the compositions they fuse; the error paths.
- `glimmer_act_int8_fixture_test` — **148 checks, 0 failed**. On the tiny trunk (4 layers) and the committed
  2-block slice, every projection held two ways: against the golden at the format's own error bar — the
  per-token path quantises the activation, so like gl0-4's q8_1 pass it sits above 1e-5; measured **worst
  rel 0.044 on the trunk and 0.0278 on the slice** at the 0.1 bar, against q8_1's 2.96e-02 — and against an
  independent float model of the per-token quantise at a tight bar (**worst rel 0, bit for bit**, on every
  projection of both fixtures), which checks the library's quantise on the real post-norm activations.
  `mmq_i8` held to `gemv_q_i8` bit for bit on every projection. The output head (final `l_out` through
  `output_norm` + the vocab projection + ref.py's `logit_scale` and softcap) runs the same activation path
  for both, so the two paths' logits differ only by the format; the recorded **slice KL(per-token ‖ q8_1) is
  6.98e-06 nats over the 40 tokens with a worst |logit diff| of 0.017** — the two ~7-bit activation formats
  are near-identical on this small F32-weight slice, a lower bound on the real Q4_K divergence the manager's
  G2 bar judges on the real slice (recorded, not judged here). The attention core is fed the golden's own
  `attn_gated` as `linear_fixture_test` is.
- `glimmer_linear_test`, `glimmer_linear_fixture_test`, `glimmer_fixtures`, `glimmer_ref_test` — all green;
  the family's existing tests are unaffected. `ctest --test-dir scratch/build-cpu -L glimmer` — **6/6**.
- `tools/test_kernel_registry` — **24/24**; `gen_kernel_registry.py --check` passes (the variant table
  well-formed, every op carries its portable, the pick table and the fat-binary lists unchanged). The
  engine's `kernel_registry_test` is unaffected by reading it (its own hardcoded five-op `kOps`, no op or
  variant count assertion, the `ncuda==15` / `nhip==8` fat-binary counts from the class tree); rebuilding it
  here is blocked by an unrelated pre-existing `engines/qfn` CMake error (`strata_mmq_w4a4_w4a4_quantize`
  has no SOURCES), out of this job's scope and not a plan-named check.
- `tools/glimmer/test_act_int8` — **7/7 OK**. Pins the numpy model against an independent per-element
  re-derivation of the recipe (bit for bit), the ties-to-even edges (the same expected codes
  `act_int8_test.cpp` pins, so the Python and C++ models are held to one rounding), the all-zero row, the
  round trip within half a scale, the codes' range, and `per_token_mm` against a naive double dot that reads
  the quantised activation (63.5 → code 64 → 95.5, not 95.25).
- `tools/glimmer/test_fixtures` — **12/12** (2 skipped), regression green.

Toolchain checks the plan binds (compile-only, no GPU run):

- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` compiles `linear.cu` fresh and links `glimmer_linear` + both tests clean.
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` passes **91 of 91** as the plan names
  it, and **1 of 1** with `models/glimmer/kernels/linear.cu` named.

## Deviations

- **Recipe provenance (D-043).** Meta's QAT spec files — `qat_quantization_spec.json` and
  `packed_quant_config.json` (meta-models/Muse-Glimmer-1.5-30B-INT4) and the muse-inference README — are
  **not in the worktree or in git history**, so the recipe is quoted as the tree records it: PLAN-glimmer Q4's
  "dynamic per-token symmetric INT8" plus `engines/qfn`'s `quantize_act` as `dp4a_mmq.hpp` pins it (f32 scale
  amax/127, codes divide in double, rint half-even, clamp [−128,127], all-zero row scale 0 codes 0). The
  recipe is pinned independently in three places (the C++ per-value transcription, the C++ float model, the
  numpy model) and all three agree. If Meta's actual spec differs — PLAN-glimmer Q4 notes q8_1's rounding
  (rtne) is not the per-token path's — the three models need re-pinning; that is a card / manager check
  item, flagged here, not guessed.
- **The tensor-core forms the plan names are not shipped.** The plan lists "sm_75 IMMA, HIP dot4 / iu8
  WMMA" as the MMQ mechanisms. This job ships the bit-exact dp4a / dot4 MMQ (`mmv_q_i8_kernel`: `__dp4a` on
  sm_61+, `v_dot4` / dp4a on HIP; byte-wise `dot4` on the CPU) — complete, correct on every architecture,
  and the plan's tests are CPU-only, which it satisfies. The IMMA and iu8 WMMA forms are compile-only here
  (no card; the fragment layouts cannot be validated blind), and shipping unverifiable layouts as selectable
  paths is riskier than a complete bit-exact path, so the registry declares only what is implemented (cuda
  dp4a + the portable q8_1). The IMMA / WMMA variants land with their kernels after a card check, where they
  must agree with `mmv_q_i8_kernel` bit for bit (or within float rounding) before the engine selects them.
  This is **not** a deferral of MMQ — `mmq_i8` is a real MMQ, bit for bit `gemv_q_i8` (gl0-4's F1 was a
  deferral of MMQ itself).
- **Registry placement (gl0-4 review's F2).** The act_i8 kernel is family-only under `models/glimmer`
  (following gl0-4), but DESIGN-glimmer-shared.md says family-only kernels are not registered until a second
  family needs them. The registry op (`act_mmq_i8`) is added because the plan names it and the 27B (the
  second family) is what triggers promotion; the op is the placement-independent selection table, and the
  tension is flagged in its note and here. The manager ruled on the placement (F2) on 12-20 and removed the
  review papers; the kernel stays family-only as built.
- **Per-architecture-class default.** `tuning/*.toml` is pinned to seven files by
  `tools/test_tuning_tomls.py`, and the glimmer rows belong to GL0.9; I did not create `glimmer.toml` or
  edit `tuning/`. The per-class default is the library's compiled ActPath table (`linear.hpp`'s
  `kActPathInt8Classes`, empty until G2) plus the registry's quant mechanism; `act_path_for_class` never
  aborts on an unknown class (it falls back to q8_1). GL0.9's tuning rows carry the per-class values.
- **gl0-4's C1 (device null deref in `sandwich_kernel`'s unconditional `post_w[i]` / `pre_w[i]` reads) is
  not fixed here** — it is gl0-4's kernel, outside GL0.10's scope. The manager ruled on the inherited review
  items on 12-20 (papers removed, commit `4b10dba9c`) without changing the kernel, so C1 stands. This job's
  `sandwich_i8` delegates to gl0-4's `sandwich` and so inherits C1's behaviour, but its contract requires
  non-null `post_w` / `pre_w` (documented at the entry), so GL0.10's path does not pass null and GL0.10's
  card check would not trip C1; gl0-4's own `linear_fixture_test` (which passes `pre_w = nullptr`) would.
  Noted, not fixed.
- **gl0-4's F1 (MMQ for reads of the q8_1 / f32 path)** is a separate concern from this job's `mmq_i8`
  (the per-token INT8 MMQ); F1 is gl0-4's, settled at the manager's level on 12-20 (papers removed). Noted.

## What the card checks must prove later

The manager's, per the plan ("card checks are the manager's"). None of these ran in this job:

1. **GPU kernel parity against the goldens.** Run `linear.cu`'s per-token backend on the card against the
   committed goldens (tiny + slice): `quantize_act_i8`'s blocks are the same bits as the CPU's (the
   shuffle-tree amax is exact and order-free, so it equals the CPU serial loop's amax by construction — but
   real warp behaviour is what proves it), and `gemv_q_i8` / `mmq_i8`'s integer and dequant paths are bit
   for bit the CPU's (the per-thread kernel reproduces the CPU's element order).
2. **The integer weight walk on the real Q4_K slice.** `act_int8_fixture_test` takes `[model.gguf]
   [golden.gld]` and runs unchanged on a quantised slice; the integer path (Q4_K / Q5_K / Q6_K / Q8_0) is
   pinned on synthetic blocks here, and the real slice's Q4_K weights are the manager's (GL0.1's F1: the
   real-weight slice fetch under `/opt/llm`, and the Q4_K dequantizer in `gguf.py` the numpy float model
   needs). Once they exist, run the fixture test and the numpy model against them.
3. **The tensor-core variants, when they land.** The sm_75 IMMA and HIP iu8 WMMA fragment layouts are
   unvalidated (compile-only here); a card check must prove parity against `mmv_q_i8_kernel` bit for bit (or
   within float rounding) before the engine selects them, and the registry must then declare the `mma_i8` /
   `wmma_gfx11` / `wmma_gfx12` variants.
4. **The recipe against Meta's actual spec.** Validate the per-token INT8 recipe (amax / 127, rint half-even,
   clamp, zero row) against `qat_quantization_spec.json` / `packed_quant_config.json` once fetched; it is
   quoted from the tree's record here. If Meta's spec uses a different rounding, the three pinned models
   (C++ transcription, C++ float model, numpy model) need re-pinning together.
5. **The G2 KL criterion.** The slice KL (6.98e-06 nats, worst |logit diff| 0.017) is a small-slice /
   F32-weight lower bound; the manager's G2 bar judges per-token vs q8_1 on the real Q4_K slice (real
   weights, real activations). The compiled default (`kActPathInt8Classes`) stays empty until G2 decides
   per class.
6. **The read path at the 30B's real row counts.** Benchmark `gemv_q_i8` / `mmq_i8` and the fused
   `qkv_gate_i8` at the real projection row counts (4096 + 4096 + 256 + 256), and the fused entries'
   composition at those counts.