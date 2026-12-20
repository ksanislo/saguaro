VERDICT: MERGE-WITH-NITS

REVIEW-RESULT.md - gl0-8-cpu-slice re-review (post-fix): MERGE-WITH-NITS. Read-only re-review of
`git diff ba4dc3f9..HEAD` with the fix delta `987f4b4a5..HEAD` (FIX-REPORT.md + models/glimmer's
cpu_slice.{hpp,cpp} + cpu_slice_test.cpp, +432/-6) as the ground; the pre-fix review (987f4b4a5) ruled FIX-FIRST
on F1/F2 and nits, the coder answered with three fix commits and FIX-REPORT.md (fcd086c6e). Every plan-named
check was re-run first-hand after the fixes and is green, and every figure in REPORT/FIX-REPORT reproduces to
the digit. The two FIX-FIRST grounds are fixed and verified; what remains are the manager's ratification items
(N2a/N2b below) and the card checks owed to the manager. No BLOCKED.md is owed: nothing is blocked, and no
FIX-FIRST ground remains.

## The fixes, verified first-hand

**F1 (blocker, fixed 9f911b4ab) - `ffn_share_q` silently corrupted `down_partial` when `actq` was asked for
and the share was not a multiple of 32.** Fixed as the review's fix guidance named: `ffn_share_q` now throws
`std::runtime_error` when `actq != nullptr && (j1 - j0) % 32 != 0`, after `require_slice` and before any
compute (cpu_slice.cpp:386-389); `require_slice` already guarantees `0 <= j0 < j1 <= n_ff` (cpu_slice.cpp:177),
so the checked quantity is positive. The contract is documented at the declaration (cpu_slice.hpp:81-83). The
f32 path is untouched (its dequant clamps block bounds). Verified first-hand by running the coder's probe
(scratch/fix-f1-probe): share=200 with actq throws with the documented message; share=192 with actq and
share=200 without actq do not. The new test pins both directions (cpu_slice_test.cpp:490-517).

**F2 (blocker, fixed 2f48d2bcb) - `ffn_share_q` had zero test coverage.** Fixed: `test_ffn_share_q`
(cpu_slice_test.cpp:364-521) over Q4_K and Q8_0 covers all four grounds the review named: (a) actq tiling -
at the 32-aligned cut 256 the two shares' actq tile the unsplit's byte for byte and the partial downs sum to
the unsplit's within the join's rounding (worst rel 6.21e-08 at the 1e-5 bar); (b) the down against an
independent reference - maya's decode of each down row (maya/artifact/dequant.hpp) dotted in double over the
slice against the actq's own expansion (code * scale), not the slice's arithmetic (worst rel 5.76e-08);
(c) tier bit-identity on the `_q` path - actq and down memcmp'd across every tier the CPU runs; (d) the
share-%32 contract both ways (F1). The test's input is built in an exact q8_1 form (`fill_exact_xq`,
cpu_slice_test.cpp:310-333: per-block fp16-exact power-of-two scale, one +-127 element pinning amax at 127*d,
every element an integer multiple), which is what lets actq be held bit for bit against a quantise of the f32
path's own act (scale = min(amax/127, 65504) in fp16, codes round(x/scale) clamped to +-127 against the
pre-fp16 scale - llama.cpp's quantize_q8_1; the stored butterfly sum, which the CPU's down never reads, is not
re-derived - checked consistent with the slice's own quantise). The without-actq half also proves the
q8_1 round trip of x is exact: the share-200 down of `ffn_share_q` is bitwise `ffn_share`'s.

**N1 (nit, fixed c00011dd3) - tier parity covered 4 of the supported types where PLAN:20 says "every type".**
Fixed: the generators are extended to all 12 supported ids - `fill_f16` (cpu_slice_test.cpp:129-132) and
`fill_generic` (cpu_slice_test.cpp:139-166) for Q5_0/Q3_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/Q2_0 (random payload, each
block's fp16 scale pinned to 1.0, Q4_K/Q5_K-style dmin zeroed, each type's own d offset). I checked the two
non-obvious offsets against the pinned llama.cpp 3cf03257 source: block_q3_K is hmask[32]+qs[64]+scales[12]+d
so d sits at 108, and block_q6_K is ql[128]+qh[64]+scales[16]+d so d sits at 208 (ggml-common.h:315-321,
:362-368) - the test's 108/208 are right. The coder's sanity probe (scratch/fix-n1-sanity, run here) confirms
all eight new generators decode to finite nonzero values at the parity dims (nonzero 2682-3584 of 3584 per
type, nonfinite 0), so the 12-type comparison is non-vacuous. The dequant itself is linear_body.inc's, which
gl0-4's linear_test already holds against maya's on random blocks of every type.

**N2/N3/N4 - dispositioned in FIX-REPORT.md, no code change; I concur with the disposition** (details under
"Findings"): N2a/N2b are decision items for the manager's ratification, not coder-fixable grounds; N3 is the
base's own convention (gl0-4's min_n_in) and tightening it unilaterally would change a family contract on a
review's authority; N4 is house style.

## Checks re-run first-hand after the fixes (all green; no GPU run, no engine, no nvidia-smi)

- `ctest -R "glimmer_fixtures|glimmer_cpu_slice_test"` (scratch/build-cpu, rebuilt here first): **2/2 Passed**.
- The binary direct (scratch/rv2-slice-binary.log): **1883 checks, 0 failed** - tier parity bitwise over
  **2 tiers x 12 types** (this host has AVX but no FMA/AVX2/AVX-512 - re-checked /proc/cpuinfo: 40 cores,
  `avx` only); split vs unsplit worst rel **7.23e-08** (bar 1e-4) with the act halves tiling at 1e-5;
  ffn_share_q down vs the independent reference worst rel **5.76e-08** and q8_1 split worst rel **6.21e-08**
  (bar 1e-5); tiny goldens **2.99e-07**, 2-block slice goldens **2.47e-07** (bar 1e-5). Every pre-fix figure
  reproduces exactly.
- **CUDA sm_75 build** - fresh configure scratch/rv2-build-cuda (-DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON, ggml pinned 3cf03257f reused from the tree's own fetched checkout under scratch/ via
  -DMAYA_GGML_DIR, no network): `glimmer_linear`, `glimmer_cpu_slice`, `glimmer_linear_test`,
  `glimmer_linear_fixture_test`, `glimmer_cpu_slice_test` all build and link, **rc 0, zero warnings**;
  linear.cu.o carries `.nv_fatbin` (readelf section [14]) from nvcc 13.1 at arch 75 (configure log: "Saguaro:
  CUDA enabled, arch 75"). Compile-only; nothing was run on a device.
- **HIP syntax check** - the plan's exact command with -j 16: **91 of 91 clean** for gfx1201, rc 0; and
  **1 of 1** with models/glimmer/kernels/linear.cu named (the tool globs src/ only - the gl0-4 follow-up
  pattern). GL0.8 and these fixes add no HIP source.

## Findings

No blockers. No correctness bug found on any path; no test changed answered->refused and no assertion
weakened (the test diff only adds: new test, new generators, more types); the fixes touch only
models/glimmer + FIX-REPORT.md, so feature OFF remains byte-identical (nothing outside models/glimmer
references glimmer_cpu_slice - grep clean); no locks introduced (parallel_for over disjoint outputs joins
before return, cpu_slice.cpp:162-168); no stdout from the library; serve/qfn_engine.py and
engines/qfn/serve/server.py empty diffs (generator not owed); no SAGUARO_* env knobs (grep clean); no
out-of-repo path or secret in any code hunk (the two /data/llm/toolchains paths appear only inside the plan's
own named check commands); D-043 clean (no new third-party code; linear_body.inc's ggml MIT notice untouched;
no Maya); commits named-path, plain messages, no attribution trailers (verified per commit), branch
local-only - pushing is the manager's job (12-20), not a blocker.

**N2a (ratification item for the manager) - no VNNI tier** (REPORT:93-96, FIX-REPORT:76-84). The plan names
"AVX-512 (VNNI where present)" (PLAN:11) but also binds "one body, bit-identical across tiers (DS4's rule)"
(PLAN:11) - VNNI's int8 dp4a cannot be bit-identical to the shared f64-accumulated f32 dot, so the plan's two
clauses contradict and only the manager can rule which wins. The coder chose the bit-identity clause and
disclosed it; note also that "VNNI where present" is moot on the check host (no AVX-512 at all, re-verified).
I concur this is a decision item, not a coder-fixable ground; the same posture the pre-fix review and the
manager's own handling of it set.

**N2b (ratification item for the manager) - NUMA placement left to GL1.2** (REPORT:97-102,
FIX-REPORT:85-88). The plan's own GL1.2 row assigns placement ("the CPU-slice share from the planner",
ref/PLAN-glimmer.md:386); the slice delivers unpinned `std::thread`s over disjoint outputs, host RAM
unpinned, thread-count-invariant bits, and `CpuSliceStats.ms` for the planner to place the share with. The
tree's CPU pool is the expert pool and GL0's no-runtime-dependency rule keeps the slice unlinked from it.
Disclosure and reasoning sound; ratification is the manager's.

**N3 (info, unchanged by agreement) - `require_slice` checks `n_embd % 32` but not `n_embd % block_elems`
for the K formats** (cpu_slice.cpp:174-176). The real 6656 = 26 x 256 satisfies it, and gl0-4's `min_n_in`
convention (linear.hpp:68-77) is the same - the pre-fix review filed it as info for the loader integration
(GL0.2) with the base's posture; tightening the slice's check would change a family contract on a review's
authority. Stands.

**N4 (info) - heavy header comments** - house style, as in the prior jobs; the plan's "minimal comments" is
met in spirit (the comments carry the numeric contracts). Stands.

**Info carried from the pre-fix review, unchanged:** E1 is a criterion name with no number in the tree (the
coder's explicit 1e-4 bar + disclosure sound, REPORT:103-105); q8_1 bit-exactness vs llama.cpp is card check 2
(the goldens pin the F32 path); the two-tier runtime result is an environment limit (I4) - AVX2/AVX-512 tier
parity, now including `test_ffn_share_q`, is a card check on a host with those ISAs.

## Plan conformance

| # | Plan item (PLAN-gl0-8-cpu-slice.md) | Status |
|---|---|---|
| 1 | Base: merge saguaro/q1-gl0-4-linear first (:3, :17) | done (e2db3911d) |
| 2 | Planner-set share of each layer's FFN (gate/up columns + matching down rows) on the CPU beside the card's, joined at the down's reduction; CPU a TP member (`exec` kind "cpu") (:8-10) | done within the job's binding scope: `ffn_share`/`ffn_share_q` take the share as [j0, j1) of n_ff and return the partial down for the runtime's join (cpu_slice.hpp:74-95, cpu_slice.cpp:343-425); the plan binds "no engine runs" (:27), so the TP-group runtime wiring is out of this job's scope and is card check 5 (REPORT:143-144) |
| 3 | AVX1/AVX2/AVX-512 tiers, one body, bit-identical across tiers - DS4's rule (:11) | done: one body x 4 tier instantiations (cpu_slice_body.inc; cpu_slice.cpp:43-59), CPUID detect + forced-tier refusal (cpu_slice.cpp:184-198); bit-identity by construction + runtime bitwise on the 2 tiers this host has; AVX2/AVX-512 runtime parity is the environment's limit, card check 3 |
| 4 | "VNNI where present" (:11) | deviation, flagged for the manager's ratification (N2a): int8 dp4a cannot meet the plan's binding bit-identity clause; no AVX-512 on this host, so "where present" is moot here |
| 5 | Q4_K and the UD types (:12) | done: Q4_K in parity + split + the shared dequant; parity now covers all 12 supported ids including IQ4_NL/IQ4_XS (c00011dd3); which ids the loader presents is GL0.2's |
| 6 | NUMA-aware threads, host RAM not pinned (:12) | partial, flagged for the manager's ratification (N2b): RAM unpinned done, thread count bit-invariant; placement is the plan's own GL1.2 row's (ref/PLAN-glimmer.md:386) |
| 7 | Share a parameter (rows), overlap timing exposed for the planner (:13) | done: j0/j1/rows parameters + `CpuSliceStats{ms, macs}` (cpu_slice.hpp:53-76) |
| 8 | Test: the three tiers bitwise equal on every type (:20) | done (c00011dd3): all 12 types x the tiers this host has (2 of 4, environmental); the non-vacuity of the new generators verified by probe |
| 9 | Test: card share + CPU share = the unsplit FFN within E1 on the CPU reference, at 5/10/25/30 % (:20-21) | done: test_split, re-run here, worst 7.23e-08 vs the explicit 1e-4 bar (E1 has no number in the tree), act tiling 1e-5 |
| 10 | Test: tiny and slice goldens (:21) | done: test_golden, re-run here: tiny 2.99e-07, slice 2.47e-07 at the 1e-5 bar |
| 11 | LICENCE D-043: llama.cpp MIT only + own tree; no Maya; lifted kernels keep notice (:24-26) | done: no new third-party code; linear_body.inc's ggml MIT notice untouched; Basalt idea-only |
| 12 | No GPU runs, no card time, no engine runs (:27) | done: CPU-only + compile-only toolchain checks; this review too |
| 13 | CUDA sm_75 build (nvcc 13.1) + HIP syntax check gfx1201 must pass (:28-30) | done, re-run here first-hand: 5 targets rc 0 zero warnings, .nv_fatbin embedded; HIP 91/91 + 1/1 named, rc 0 |
| 14 | One CMake target per library, tests in ctest (:31) | done: `glimmer_cpu_slice` + `glimmer_cpu_slice_test` in ctest with the fixture, plus the no-python3 synth variant (models/glimmer/CMakeLists.txt:32-99) |
| 15 | No SAGUARO_* env knobs (CFG-2) (:31) | done: grep clean; the two compile definitions are not env knobs |
| 16 | Minimal comments (:31) | done in spirit (N4: house style) |
| 17 | Commits named paths, plain message, no attribution, no push (:32) | done: verified per commit incl. the three fix commits; branch local-only - push is the manager's (12-20) |
| 18 | REPORT: what was built, tests run with results, what the card checks must prove (:34) | done: all three present (REPORT + FIX-REPORT); every figure reproduces here |
| 19 | Manager note: the inherited BLOCKED.md removed, carry on (:35) | done: the manager's own 6fe0f010e dropped the inherited papers; the report records the resolution |

The pre-fix review's two FIX-FIRST grounds (F1, F2) are fixed and verified above; every plan row is done or a
flagged ratification item (N2a/N2b). No required item was parked by the coder on manager/box/scope grounds, so
no BLOCKED.md is owed.

## GPU / card work owed to the manager (listed, not run here)

The report's five-check batch stands (REPORT:127-144): (1) on-card parity - card share + CPU share's partial =
the unsplit FFN on the real model at the ruled real-slice bar (gl0-1b-bar's 4.5e-2 per seam), with inherited
C1's disposition per the manager's ruling; (2) q8_1 on the card - the card's quantise bit-exact against the
slice's actq and the card's down reading the CPU's q8_1 act; (3) AVX2/AVX-512 tier parity on a host with those
ISAs; (4) overlap timing and the ~10 %/~25 % share pick with NUMA placement (GL1.2); (5) the TP-group runtime
integration. Plus, from these fixes: re-run `glimmer_cpu_slice_test` - now including `test_ffn_share_q` - on
the AVX2/AVX-512 card host so the tier-parity and `_q`-parity rows run over all four tiers.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent - no plans/ dir;
the job is an additive family CPU library + ctest + CMake with no runtime/engine/spec surface; the plan's own
D-043/CFG-2/no-GPU/CUDA-HIP/named-path rules verified directly).

Process: read-only review - REVIEW-RESULT.md the only file written and committed (named-path `git add -f`
past the shared exclude, the house pattern); no code/plan/config/test/fixture edited; scratch files and logs
only under the gitignored scratch/ (rv2-build-cuda, rv2-*.log); relative paths only; no cd, no git stash, no
pkill -f/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines;
no git add -A; no GPU/engine/nvidia-smi run - the CUDA build and the HIP check compile-only as the plan names
them; the two /data/llm/toolchains paths used only inside those two named commands; tools/review_lint.py OK.