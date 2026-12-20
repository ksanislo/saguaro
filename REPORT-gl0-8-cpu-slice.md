# REPORT-gl0-8-cpu-slice.md — job GL0.8: the dense CPU slice (Muse Glimmer 1.5 30B on 16 GB cards)

Branch `saguaro/q1-gl0-8-cpu-slice`, base `saguaro/q1-gl0-4-linear` merged first (`e2db3911d`), one code
commit `00cc24025`. CPU-only as the plan binds: no GPU run, no card time, no engine run; the two toolchain
checks are compile-only. The on-card items are listed at the end as the manager's.

## What was built

**models/glimmer/kernels/cpu_slice.hpp** — the API. The share is `[j0, j1)` of the n_ff dimension: the
gate/up projections' rows j0..j1 and the down projection's matching n_ff slice, so every act value a down
row reads is produced by exactly one member and the join at the down's reduction is exact.

- `ffn_share(type, gate_w, up_w, down_w, x, act, down_partial, n_embd, n_ff, j0, j1, rows, threads, stats, tier)`
  — the share's FFN in f32: `act = silu(gate) * up` over the share's columns, `down_partial` the share's
  partial down projection over n_embd. `act` may be null (skip); the weights reach the slice unchanged, as
  they reach the card, in the stable ggml type ids linear.hpp takes (Q4_K and the element types included).
- `ffn_share_q(...)` — the same share through q8_1 activations, the form the real run carries: xq in, actq
  (optional) out — the q8_1 form the card's down would read of the CPU's act — and down_partial computed
  from that quantised act, so the share carries the q8_1 error the real run does.
- `CpuSliceStats { ms, macs }` — the overlap timing the planner (GL1.2) reads: the wall time of the CPU's
  compute, which is what the card's share has to overlap, and the multiply-accumulates done. The share is
  a parameter (`rows`, `j0`, `j1`), as the plan binds.
- `ffn_share_best_tier()` / `ffn_share_tier_ok(tier)` — the CPUID pick and the forced-tier guard: a forced
  tier the CPU cannot run is refused, not silently downgraded, so the parity test cannot compare a tier it
  did not run.

**models/glimmer/kernels/cpu_slice_body.inc** — the dot in ONE body, compiled once an x86 tier (scalar /
AVX1 / AVX2 / AVX-512) via `CSK_NS` / `CSK_ATTR` / one `CSK_*` width macro, DS4's include-once-per-tier
pattern (ds4_mx_kern.inc). The order is fixed and shared by every tier: a strided eight-accumulator double
dot — a group of 8 elements adds `w[m+j] * x[m+j]` into accumulator j, groups in turn; the row is
acc0 + acc1 + ... + acc7 in order; the `n % 8` tail is added after, in order. The vector tiers keep that
lane assignment (AVX-512's one `__m512d` is the eight accumulators; AVX2's two `__m256d` are 0..3 and 4..7;
AVX1's four `__m128d` are 0..1, 2..3, 4..5, 6..7, the high f32 pair reached with `_mm_shuffle_ps(..., 0xE)`
before `_mm_cvtps_pd`); the final eight-way add and the tail are scalar on every tier, over the same values.
So the tier a CPU runs never changes an answer (DS4's rule), and the thread count never changes one either
(each output is one thread's, `parallel_for` cutting the share's independent outputs into disjoint ranges).

**models/glimmer/kernels/cpu_slice.cpp** — the implementation. The tier bodies are target-attributed
(`__attribute__((target("avx"/"avx2,fma"/"avx512f,avx512bw")))`) over the baseline x86-64 build, picked by
a CPUID detect (leaf 1 + leaf 7, xgetbv for the OS-saved state) narrowed to the slice's four tiers. The
weight dequant, the q8_1 block form and silu are linear_body.inc's — the CPU reference's — shared by every
tier, so a block's decode is the same bits here as in glimmer_linear; the q8_1 row walk and expansion are
the same `detail::quantize_q81_block` / `detail::q81_expand` linear_cpu.cpp's gemv_q uses. The
orchestration is one `template <auto Dot>` instantiation a tier: gate/up columns dequantise their rows once
and read them against every conversation row, the SwiGLU writes act column by column (each thread owns its
columns), then the down's slice dequantises each output row's own `[j0, j1)` slice once — a share that does
not land on a block boundary still reads the right values — and reads it against every row's act.

**models/glimmer/CMakeLists.txt** — `glimmer_cpu_slice` (PUBLIC `maya_artifact`, PRIVATE `maya_warnings` +
`Threads::Threads`, `-ffp-contract=off` on non-MSVC so no tier contracts a multiply-add and the scalar
tier's `acc += w * x` stays the two roundings the vectors' mul-then-add makes); `glimmer_cpu_slice_test` in
ctest with the `glimmer_fixtures` fixture (the golden half) and the synthetic half running regardless, plus
a `glimmer_cpu_slice_synth_test` (with `GLIMMER_CPU_SLICE_NO_FIXTURES=1`) for a build without python3.

**models/glimmer/tests/cpu_slice_test.cpp** — the plan's three tests, CPU-only:

1. tier parity — bitwise memcmp of act and down across every tier this CPU runs, on f32 / Q4_0 / Q8_0 /
   Q4_K synthetic weights (the generators build valid in-range scales/mins, Q4_K's eight 6-bit scales and
   eight 6-bit mins packed the way scale_min_k4 unpacks them), on a share `[64, 264)` that is deliberately
   not block-aligned on the down's slice;
2. card share + CPU share = the unsplit FFN — the same kernel over the whole n_ff vs two shares at 5 / 10 /
   25 / 30 %, on f32 and Q4_K, down compared in double against the 1e-4 bar and the act halves checked to
   tile the unsplit's intermediate at 1e-5;
3. the tiny and slice goldens — the FFN share against the committed llama.cpp seams: the golden's own
   `llama.ffn_norm-{il}` (the FFN's pre-norm output) in, the share's full-width down partial out, compared
   to `llama.ffn_out-{il}` at the 1e-5 bar, on the tiny trunk (4 layers) and the 2-block slice; skipped
   cleanly when the fixtures are not there.

## Tests run, with results

- `ctest -R "glimmer_fixtures|glimmer_cpu_slice_test"` (scratch/build-cpu, Release, CUDA/HIP off):
  **glimmer_fixtures passed; glimmer_cpu_slice_test passed — 31 checks, 0 failed.**
  - tier parity over **2 tiers x 4 types** — this host has AVX but no FMA/AVX2/AVX-512 (checked in
    /proc/cpuinfo), so scalar and AVX1 ran and are bitwise equal on all four types; AVX2 and AVX-512 are
    compiled, registered and CPUID-gated but need a host with those ISAs to exercise (below).
  - split vs unsplit: **worst rel 7.23e-08** (bar 1e-4), act tiling within 1e-5 at every percent.
  - tiny goldens: **worst rel 2.99e-07** (bar 1e-5); 2-block slice goldens: **worst rel 2.47e-07**.
- Standalone compile: `g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -c cpu_slice.cpp` — clean, no
  warnings (the `template <auto Dot>` with target-attributed functions and all four tiers' intrinsics
  compile as one TU).
- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` (the plan's check, GL0.4's recipe): `linear.cu` compiled by nvcc 13.1
  (`.nv_fatbin` embedded), `glimmer_linear`, `glimmer_cpu_slice`, `glimmer_linear_test`,
  `glimmer_linear_fixture_test` and `glimmer_cpu_slice_test` all build and link clean, rc 0, no warnings.
  Compile-only; nothing was run on a device.
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`: **91 of 91 clean** as the plan names it,
  and **1 of 1** with `models/glimmer/kernels/linear.cu` named (the tool globs src/ only; GL0.4's
  follow-up pattern). The slice adds no HIP source — it is CPU-only by design.

## Deviations and decisions

- **No VNNI tier.** The plan names "AVX-512 (VNNI where present)", but VNNI's int8 dp4a cannot be
  bit-identical to the double-accumulated f32 dot every tier shares, and the plan's binding clause is "one
  body, bit-identical across tiers (DS4's rule)". The AVX-512 tier therefore runs f64 mul/add. (DS4's own
  VNNI is the expert int8 path with its own parity rule, not a general f32 dot.)
- **NUMA-aware threads: placement left to GL1.2, as the code comments say.** Threads are `std::thread`,
  unpinned, over the share's independent outputs; "host RAM not pinned" is satisfied (weights are read from
  ordinary host RAM). The tree's CPU pool (maya/kernels/cpu/pool.hpp) is the expert pool — built for ten
  MoE experts against one shared activation, not a general FFN worker pool — and the slice keeps GL0's
  no-runtime-dependency rule, so it does not link it. The thread count never changes a bit either way;
  `CpuSliceStats.ms` is what the planner reads to place the share.
- **E1's numeric value is not in the tree** (searched models/glimmer/, tools/glimmer/, the docs), so the
  split test uses an explicit 1e-4 bar; the measured 7.23e-08 is four orders below it, and the join's only
  difference is the one extra rounding.
- **The q8_1 quantise is a local row walk** over linear_body.inc's `detail::quantize_q81_block` rather than
  a link on linear_cpu.cpp's public `quantize_q8_1`: in a CUDA/HIP build glimmer_linear is linear.cu, and
  the slice must stay linkable (and link-free of any GPU runtime) on every build. The per-block arithmetic
  is the same shared body, so the bits are the CPU reference's.
- One test bug fixed during development: the act-tiling call passed `down_partial = nullptr` while
  `run_ffn_share` always writes the down partial — a null deref, found by the first run (gdb backtrace),
  fixed by passing a dummy buffer.
- **Weight layout**: gate/up read as `(n_ff, n_embd)` row-major and down as `(n_embd, n_ff)` row-major via
  `m.raw(...)` — the layout gl0-4's gemv and ref.py's mm() both use; the golden test proves it end to end
  against llama.cpp's seams.

## Inherited from the base (resolved by the manager's 12-20 ruling)

The merge of `saguaro/q1-gl0-4-linear` brought its FIX-FIRST state with it — `BLOCKED.md` (F1 "MMQ for
reads" deferred, F2 the shared-kernel placement question) and `REVIEW-RESULT.md` (incl. C1, the GPU
sandwich_kernel's null post_w/pre_w deref at linear.cu:185,195). The manager ruled on those papers on
12-20 and dropped them from the tree (`6fe0f010e`), so nothing of them is pending here; the card checks
below mention C1 only as a caution whose disposition is the manager's ruling. GL0.8's placement follows
the plan's own "code under models/glimmer/" and the family-local precedent; it creates no new placement
question.

## What the card checks must prove later

1. **On-card parity**: the card's share (the card's own kernels) + the CPU's share's partial = the unsplit
   FFN on the real model — which needs the real Q4_K slice's goldens (GL0.1's F1; the committed goldens are
   the F32 tiny trunk and its 2-block slice, held at 1e-5 here). The real-slice bar is the manager's 12-20
   ruling (gl0-1b-bar implements it as 4.5e-2 per seam against ref.py's measured floor), not the tiny
   fixture's 1e-5. Confirm the disposition of inherited C1 (the GPU sandwich_kernel's null deref) before
   the run, per the manager's ruling.
2. **q8_1 on the card**: bit-exactness of the card's quantise against the slice's `actq`, and the card's
   down reading the CPU's q8_1 act — the form `ffn_share_q` produces.
3. **AVX2 / AVX-512 tier parity on a host with those ISAs**: this host has AVX only, so the runtime parity
   ran over scalar + AVX1; the other two tiers are bit-identical by construction (the same eight-accumulator
   order, lane-mapped) but were not exercised here.
4. **Overlap and the share size**: `CpuSliceStats.ms` against the card's share time, and the planner's pick
   — Q8's mortar default ~10 % of the FFN rows, ~25 % with DFlash-2 measured (PLAN-gl0-8-cpu-slice.md:7)
   — with NUMA placement (GL1.2).
5. **Runtime integration**: the CPU as the TP group's `exec` member kind "cpu" — the runtime calls this
   library and sums the partials; the library itself carries no runtime dependency (GL0's rule).