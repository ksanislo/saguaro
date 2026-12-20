# FIX-REPORT.md — gl0-8-cpu-slice: the review's FIX-FIRST findings and nits

REVIEW-RESULT.md (987f4b4a5) ruled FIX-FIRST on two coder-fixable correctness grounds in the q8_1 half of
the API (F1, F2) plus nits. Both FIX-FIRST findings are fixed and committed (9f911b4ab, 2f48d2bcb), the
extendable nit is fixed (c00011dd3), and the rest are dispositioned below. Every check the plan names was
re-run after the fixes and is green (below). No GPU was run: the CUDA build and the HIP check are
compile-only; the on-card items stay the manager's. Nothing was blocked, so no BLOCKED.md is owed.

## F1 (blocker) — `ffn_share_q` silently corrupted `down_partial` when `actq` was asked for and the share was not a multiple of 32

**Fixed — 9f911b4ab.** `quantize_q81_rows` returns silently when `n % 32 != 0` (the base
`quantize_q8_1`'s convention, linear_cpu.cpp:42-44), leaving `actq` exactly as the caller left it and
`q81_expand_row` reading the untouched blocks with `nb = n / 32` truncated — `down_partial` from
uninitialized memory, the `share % 32` tail dropped, no error. The review's probe demonstrated it against
the built library (share=200: actq sentinel untouched, |down_partial| sum 1.16e6 of garbage vs 2.5e3 for
the aligned control), and it is the main intended path: the share is the planner's runtime parameter
(PLAN:13) and Q8's ~10 % of n_ff 19968 is ~1997, not a multiple of 32.

What changed, per the review's fix guidance ("reject `share % 32 != 0` on the `actq` path ... the same
enforcement belongs at the slice's own boundary"):

- `models/glimmer/kernels/cpu_slice.cpp` — `ffn_share_q` now throws
  `std::runtime_error` when `actq != nullptr && (j1 - j0) % 32 != 0`, before any compute, alongside the
  existing `require_slice` checks. The slice already throws on every other invalid input, and the share is
  a runtime-set parameter, so refusal (not a silent skip, not tail-handling) is the slice's own
  enforcement; handling the remainder would need q8_1 semantics for a partial block that the card's down
  could not read either, which the planner avoids by picking shares in rows.
- `models/glimmer/kernels/cpu_slice.hpp` — `ffn_share_q`'s doc now states the contract: with `actq`, the
  share must be a multiple of 32 (a q8_1 block is 32 values) or the call throws; the planner picks
  multiples of 32. Without `actq` the down reads the f32 act and any share works, as in `ffn_share`.

The f32 path is untouched: its dequant clamps block bounds (cpu_slice.cpp:111-128) and the split test
already exercises non-aligned cuts (7.23e-08). Verified first-hand with a probe (scratch/fix-f1-probe):
share=200 with actq throws; share=192 with actq and share=200 without actq do not.

## F2 (blocker) — `ffn_share_q` had zero test coverage

**Fixed — 2f48d2bcb.** `test_ffn_share_q` added to `models/glimmer/tests/cpu_slice_test.cpp`, over Q4_K
(the real model's type) and Q8_0, covering exactly the four grounds the review names:

- **actq tiling against the unsplit's quantised act**: at a 32-aligned cut (256 of 512), the two shares'
  actq tile the unsplit run's actq byte for byte (a q8_1 block never spans the cut), and the two partial
  downs sum to the unsplit's down to within the join's rounding (worst rel 6.21e-08 at the 1e-5 bar).
- **the down against an independent quantise-then-expand reference**: the down is held against maya's
  decode of each down row (the reference gl0-4's linear_test holds the library's decode against,
  maya/artifact/dequant.hpp) dotted in double over the slice against the actq's own expansion (code *
  scale) — not the slice's arithmetic. Worst rel 5.76e-08 at the 1e-5 bar.
- **tier bit-identity on the `_q` path**: actq and down memcmp'd across every tier the CPU runs, as in
  the f32 parity test.
- **the share-%32 contract once F1's fix lands**: share 200 with actq is refused (throws); without actq
  any share works and the down is bitwise the f32 path's own (memcmp).

The test's input x is built with an exact q8_1 form (`fill_exact_xq`: per-block fp16-exact power-of-two
scale, one ±127 element pinning the block's amax at 127 * d, every element an integer multiple of it), so
the quantise→expand round trip is the identity and the `_q` path's gate/up reads the very same bits the
f32 path's does. That is what lets actq be held **bit for bit** against a quantise of the f32 path's own
act: the scale is min(amax / 127, 65504) in fp16 and the codes are round(x / scale) clamped to ±127
against the pre-fp16 scale — llama.cpp's `quantize_q8_1` (the stored butterfly sum, which the CPU's down
never reads, is not re-derived). Result: the binary runs 1883 checks, 0 failed; the previously covered
halves are unchanged (split 7.23e-08, goldens 2.99e-07 / 2.47e-07).

## N1 (nit) — tier parity covered 4 of the 11 supported types where PLAN:20 says "every type"

**Fixed — c00011dd3** (the review's "extend the generators" branch; the row no longer sits silently at
4/11). `fill_f16` (F16: `f16_from_f32` of a random float, as gl0-4's linear_test does) and
`fill_generic` (Q5_0, Q3_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, Q2_0: random payload with each block's fp16 scale
pinned to 1.0 and Q4_K / Q5_K's dmin zeroed — the trick gl0-4's `ref_weights` uses, with each type's own
d offset, Q3_K's at 108 and Q6_K's at 208, so every decoded block is finite and non-degenerate) added;
the parity test's type list is now all 12 supported ids. The dequant itself is linear_body.inc's, which
gl0-4's linear_test already holds against maya's on random blocks of every type; the generators only have
to make the tier comparison non-vacuous, and a sanity probe (scratch/fix-n1-sanity) confirms all eight
new generators decode to finite nonzero values at the parity dims. Result: tier parity now runs 2 tiers x
12 types bitwise on this host (the host has AVX but no FMA/AVX2/AVX-512, so 2 of the 4 tiers run here —
the environmental limit the review's I4 records, unchanged).

## N2 (nit, manager ratification) — the two documented deviations

**Not changed — they are decision items, not code fixes, and the review marks them "for the manager's
ratification, not a FIX-FIRST ground".**

- (a) **No VNNI tier** (REPORT:93-96): VNNI's int8 dp4a cannot be bit-identical to the shared f32 double
  dot the plan's binding DS4 clause requires, and this host has no AVX-512 at all, so "VNNI where present"
  (PLAN:11) is moot on the check host; the AVX-512 tier runs f64. Adding a VNNI tier would trade the
  plan's bit-identity clause for a deviation the manager has not ruled on.
- (b) **NUMA placement left to GL1.2** (REPORT:97-102): unpinned `std::thread`s, which matches the plan's
  own GL1.2 row ("Placement: ... the CPU-slice share from the planner", ref/PLAN-glimmer.md:386); "host
  RAM not pinned" is satisfied (hpp:32-33) and the thread count never changes a bit. The tree's CPU pool
  is the expert pool and GL0's no-runtime-dependency rule keeps the slice unlinked from it.

## N3 (info) — `require_slice` checks `n_embd % 32` but not `n_embd % block_elems` for the K formats

**Not changed.** The review itself files this as info with "same posture as the base" (gl0-4's
`min_n_in` convention, linear.hpp:68-77, is the same) and notes it for the loader integration (GL0.2);
the real 6656 = 26 x 256 satisfies it. Tightening the slice's check would change a contract gl0-4
established for the family on its own review ground, which is a scope decision, not a cheap nit.

## N4 (info) — heavy header comments

**Not changed.** House style; the review notes the plan's "minimal comments" is met in spirit (the
comments carry the numeric contracts), and the prior jobs' reviews noted the same.

## Info I1–I4

No action owed: I1 (E1 is a criterion name; the explicit 1e-4 bar stands), I2 (q8_1 bit-exactness vs
llama.cpp is card check 2), I3 (the test's Q4_K packing and the local q8_1 walk checked consistent),
I4 (the two-tier runtime result is an environment limit; AVX2/AVX-512 parity is card check 3) — all as
the review records them.

## Checks re-run after the fixes (CPU-only + compile-only; no GPU run, no engine, no nvidia-smi)

- `ctest glimmer_fixtures` (scratch/build-cpu): **Passed** (0.48 s).
- `ctest glimmer_cpu_slice_test` (scratch/build-cpu, fixture setup pulled in): **Passed**, 2/2 tests.
  The binary direct: **1883 checks, 0 failed** — tier parity bitwise over **2 tiers x 12 types** (this
  host has AVX but no FMA/AVX2/AVX-512); split vs unsplit worst rel **7.23e-08** (bar 1e-4) with the act
  halves tiling at 1e-5; **ffn_share_q** down vs the independent reference worst rel **5.76e-08** and the
  q8_1 split worst rel **6.21e-08** (bar 1e-5), actq held bit for bit against the quantise of the f32
  path's act, tier-identical on the `_q` path, the share-%32 contract pinned both ways; tiny goldens
  **2.99e-07**, 2-block slice goldens **2.47e-07** (bar 1e-5). Every pre-fix figure reproduces.
- **CUDA sm_75 build** — fresh configure `scratch/fix-build-cuda` (-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75, Release; ggml pinned
  3cf03257 reused from the tree's own fetched checkout under scratch/ via -DMAYA_GGML_DIR, no network):
  `glimmer_linear`, `glimmer_cpu_slice`, `glimmer_linear_test`, `glimmer_linear_fixture_test`,
  `glimmer_cpu_slice_test` all build and link, **rc 0, zero warnings**; `linear.cu.o` compiled by nvcc
  13.1 with `-arch sm_75`, `.nv_fatbin` embedded (readelf section [14]). Compile-only; nothing was run on
  a device.
- **HIP syntax check** — the plan's exact command with -j 16: **91 of 91 clean** for gfx1201, rc 0; and
  **1 of 1** with `models/glimmer/kernels/linear.cu` named (the tool globs src/ only — the gl0-4
  follow-up pattern). GL0.8 and these fixes add no HIP source: the slice is CPU-only by design.
- Static: the fixes touch only models/glimmer (cpu_slice.{hpp,cpp}, cpu_slice_test.cpp); no `getenv` /
  `SAGUARO_*` / out-of-repo path / secret introduced; no test changed answered→refused; no assertion
  weakened (the new test only adds checks); feature OFF remains byte-identical (nothing outside
  models/glimmer references glimmer_cpu_slice).

## Card checks owed to the manager (listed, not run here)

The report's list (REPORT:127-144) stands unchanged: (1) on-card parity — card share + CPU share's
partial = the unsplit FFN on the real model, at the ruled real-slice bar (gl0-1b-bar's 4.5e-2 per seam
against ref.py's measured floor), with inherited C1's disposition per the manager's ruling; (2) q8_1 on
the card — the card's quantise bit-exact against the slice's `actq`, and the card's down reading the
CPU's q8_1 act; (3) AVX2/AVX-512 tier parity on a host with those ISAs; (4) overlap timing and the share
pick (~10 % default, ~25 % DFlash-2) with NUMA placement (GL1.2); (5) runtime integration — the CPU as
the TP group's `exec` member kind "cpu". Plus, from this review and these fixes: re-run
`glimmer_cpu_slice_test` — now including `test_ffn_share_q` — on the AVX2/AVX-512 card host, so the
tier-parity and `_q`-parity rows run over all four tiers; the card's own share kernels remain out of this
job's scope by design.

## Process

Three fix commits (9f911b4ab, 2f48d2bcb, c00011dd3) each named-path, plain messages, no attribution
trailers, no push (the manager's, per the 12-20 rule); this report committed named-path. Tests run one at
a time as the plan names them; scratch files and logs under scratch/ (gitignored); relative paths only;
no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked (unattended); no
`git add -A`; no GPU/engine/nvidia-smi run — the CUDA build and the HIP check were run as the plan names
them, compile-only; the two /data/llm/toolchains paths were used only inside those two named commands.