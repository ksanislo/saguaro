VERDICT: FIX-FIRST

REVIEW-RESULT.md - gl0-8-cpu-slice review: FIX-FIRST. Read-only review of `git diff ba4dc3f9..HEAD` (30 files,
+5123/-0) against PLAN-gl0-8-cpu-slice.md, REPORT-gl0-8-cpu-slice.md and the binding inputs (ref/PLAN-glimmer.md
§4 CPU-slice row :233, §7 GL0.8 row :375 + GL1.2 row :386, §3 :354's E1, :44-45/:219's UD types;
DESIGN-glimmer-shared.md:40; ref/DECISIONS-ken-glimmer.md Q15). The range's gl0-1/gl0-4 portion was reviewed twice
before and accepted by the manager's 12-20 ruling - the inherited BLOCKED.md/REVIEW-RESULT.md were dropped by the
manager's own commit 6fe0f010e (author Ken, verified) and are not re-litigated here; this review's ground is the
gl0-8 delta: the gl0-4-linear merge e2db3911d (the plan's Inputs), the code 00cc24025 (5 files, +1010/-2:
kernels/cpu_slice.{hpp,cpp} + cpu_slice_body.inc, tests/cpu_slice_test.cpp, models/glimmer/CMakeLists.txt), and
the report 5781b55c6 + e6d639ac6.

The delivered CPU slice is well built on its f32 path: one dot body (cpu_slice_body.inc) compiled once an x86 tier
with a fixed strided eight-accumulator double order and a scalar final tree on every tier (bit-identical by
construction, lane mapping checked per tier at :29-106), -ffp-contract=off on the target (CMakeLists.txt:39-41) so
the scalar `acc += w * x` stays two roundings, CPUID detect narrowed to the four tiers with a forced tier the CPU
cannot run refused rather than downgraded (cpu_slice.cpp:67-106, :184-198; hpp:88-90), threads over disjoint
outputs with per-thread scratch and join-before-return so the thread count never changes a bit (cpu_slice.cpp:152-169),
the dequant / q8_1 / silu shared from linear_body.inc (the CPU reference's, D-043 notice at :10-13) and the
non-block-aligned down slice walked block-by-block with clamped bounds (cpu_slice.cpp:111-128, exercised by the
split test's cut 26/51/154). Every plan-named check re-run first-hand and green, the report's figures to the digit
(below). FIX-FIRST on two coder-fixable correctness grounds in the q8_1 half of the API - F1 a silent
uninitialized-memory corruption on the path the report itself calls "the form the real run carries" (REPORT:17-19),
demonstrated below, and F2 that half has zero test coverage. Both are in-worktree code fixes; no manager action,
missing tool or scope decision is owed, so no BLOCKED.md is written.

## Re-run first-hand (CPU-only + compile-only; no GPU run, no engine, no nvidia-smi, no CUDA-built test binary run)

- `ctest glimmer_fixtures`: Passed (0.52 s). `ctest glimmer_cpu_slice_test`: Passed (ctest pulled the fixture
  setup in); the binary direct: **31 checks, 0 failed** - tier parity over **2 tiers x 4 types** (this host has AVX
  but no FMA/AVX2/AVX-512 - /proc/cpuinfo checked here, so scalar + AVX1 ran and are bitwise equal on f32/Q4_0/
  Q8_0/Q4_K), split vs unsplit **worst rel 7.23e-08** (bar 1e-4) with the act halves tiling at 1e-5 at
  5/10/25/30 %, tiny goldens **2.99e-07**, 2-block slice goldens **2.47e-07** (bar 1e-5). Every figure reproduces
  REPORT:71-77 exactly.
- **CUDA sm_75 build** - fresh configure `scratch/review-build-cuda` (-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75, Release; ggml pinned 3cf03257
  reused from the tree's own fetched checkout under scratch/ via -DMAYA_GGML_DIR, no network): `glimmer_linear`,
  `glimmer_cpu_slice`, `glimmer_linear_test`, `glimmer_linear_fixture_test`, `glimmer_cpu_slice_test` all build and
  link, **rc 0**; `linear.cu.o` then force-recompiled by nvcc 13.1: no warnings, `.nv_fatbin` embedded,
  `-arch sm_75`. Compile-only; nothing was run on a device.
- **HIP syntax check** - the plan's exact command with -j 16: **91 of 91 clean** for gfx1201, rc 0; and **1 of 1**
  with `models/glimmer/kernels/linear.cu` named (the tool globs src/ only - the gl0-4 follow-up pattern). GL0.8
  adds no HIP source: the slice is CPU-only by design and the only .cu under models/glimmer is gl0-4's linear.cu.
- F1 demonstration: `scratch/review-q81-probe.cpp` (below), linked against the built libraries.
- Static checks: no `getenv`/`SAGUARO_*`/absolute out-of-repo path/secret in any new file (grep clean; the
  /data/llm/toolchains paths appear only in the plan/report as the two named check commands); nothing outside
  models/glimmer references `glimmer_cpu_slice` (grep clean) - feature OFF is byte-identical by construction, the
  only pre-existing file touched is models/glimmer/CMakeLists.txt and that delta is additive; serve/qfn_engine.py
  and the generated files are not in the diff (no generator owed); no test file was changed (all five test/kernel
  files are new; nothing answered -> refused, no assertion weakened); commits 00cc24025/5781b55c6/e6d639ac6/
  6fe0f010e named-path, plain messages, no attribution trailers (verified per commit), branch local-only - pushing
  is the manager's job (12-20), not a blocker.

## Findings by severity

### F1 - blocker, coder-fixable: `ffn_share_q` silently corrupts `down_partial` when `actq` is asked for and the share is not a multiple of 32

`ffn_share_q` is the API's q8_1 half - "the form the real run carries" (REPORT:17-19), the path the runtime will
call with a planner-picked share. When the caller passes `actq`, `run_ffn_share_q` quantises the act into it
(cpu_slice.cpp:288) and then expands it back for the down (cpu_slice.cpp:290-292). But `quantize_q81_rows`
**returns silently** when `n % 32 != 0` (cpu_slice.cpp:134), leaving `actq` exactly as the caller left it
(uninitialized heap in practice), and `q81_expand_row` then reads those untouched blocks with `nb = n / 32`
truncated (cpu_slice.cpp:147) - so `down_partial` is computed from uninitialized memory, the `share % 32` tail
elements are dropped, and no error is raised. `require_slice` checks `n_embd % 32` (cpu_slice.cpp:174-176) but not
the share, and the API documents the share with no 32 constraint (hpp:69: "0 <= j0 < j1 <= n_ff").

Demonstrated against the built library (scratch/review-q81-probe.cpp; actq pre-filled with 0xCD):

    share=200 (%32=8): actq sentinel-untouched=1     <- quantise never ran
    share=200: |down_partial| sum = 1.16329e+06      <- garbage from uninitialized memory
    share=192 (%32=0): actq sentinel-untouched=0     <- control: works
    share=192: |down_partial| sum = 2520.31

This is the main intended path, not an edge: the plan makes the share a planner parameter in rows (PLAN:13), and
Q8's ~10 % of n_ff 19968 is ~1997 - not a multiple of 32 - with ~25 % (DFlash-2) the same. The f32 path is not
affected (its dequant clamps block bounds, cpu_slice.cpp:111-128, and the split test exercises non-aligned cuts at
7.23e-08). The family's silent-skip convention exists in the base `quantize_q8_1` (linear_cpu.cpp:42-44, with the
caller contract at linear.hpp:106-107), but there `n_in` is a model dimension the caller controls; here the slice
already throws on every other invalid input (`require_slice`) and the share is a runtime-set parameter - the same
enforcement (throw, or handle the tail) belongs at the slice's own boundary. Fix: reject `share % 32 != 0` on the
`actq` path in `require_slice`/`ffn_share_q` (or handle the remainder), and pin it with a test (F2).

### F2 - blocker, coder-fixable: `ffn_share_q` has zero test coverage

`ffn_share_q` is referenced only inside the kernel itself (grep: no test, no tool, no runtime caller). All three
tests call `ffn_share` only (cpu_slice_test.cpp:172,177,208,216,218,235,296,318). The plan's test list does not
name the q8_1 share path explicitly, so this is not a plan-conformance row - but the brief's "tests that really
exercise the change" applies to a delivered API half, and F1 lives exactly in the untested half. A `ffn_share_q`
test (actq tiling against the unsplit's quantised act; the down against an independent quantise-then-expand
reference; tier bit-identity on the `_q` path; the share-%32 contract once F1's fix lands) closes both grounds.

### Nits

- N1: tier parity covers 4 of the 11 supported types (cpu_slice_test.cpp:159: f32/Q4_0/Q8_0/Q4_K) where PLAN:20
  says "every type". The remaining types share `dequant_block`/the dot (gl0-4's linear_test checked every
  quantised decode against maya's), so the risk is low - but either extend the generators or get the manager's
  ratification; do not leave the row silently at 4/11.
- N2 (for the manager's ratification, not a FIX-FIRST ground): two documented deviations, both consistent with the
  plan's own structure. (a) **No VNNI tier** (REPORT:93-96): VNNI's int8 dp4a cannot be bit-identical to the
  shared f32 double dot the plan's binding DS4 clause requires, and this host has no AVX-512 at all, so "VNNI
  where present" (PLAN:11) is moot on the check host; the AVX-512 tier runs f64. (b) **NUMA placement left to
  GL1.2** (REPORT:97-102): unpinned `std::thread`s, which matches the plan's own GL1.2 row ("Placement: ... the
  CPU-slice share from the planner", ref/PLAN-glimmer.md:386); "host RAM not pinned" is satisfied (hpp:32-33) and
  the thread count never changes a bit. The tree's CPU pool (include/maya/kernels/cpu/pool.hpp) is the expert pool
  and GL0's no-runtime-dependency rule keeps the slice unlinked from it - sound.
- N3 (info): `require_slice` checks `n_embd % 32` but not `n_embd % block_elems` for the K formats (Q4_K needs
  % 256; the real 6656 = 26 x 256 satisfies it, and gl0-4's `min_n_in` convention - linear.hpp:68-77 - is the
  same). Same posture as the base; noted for the loader integration (GL0.2).
- N4: heavy header comments - house style (the gl0-1/gl0-4 reviews noted the same); the plan's "minimal comments"
  is met in spirit (the comments carry the numeric contracts).

### Info

- I1: E1's numeric value is not in the tree - ref/PLAN-glimmer.md:354 defines E1 as the model's `det` criterion
  ("MMQ rounding order; the G2 bar, not greedy identity"), not a number. The coder's explicit 1e-4 bar with the
  disclosure (REPORT:103-105) is the right call; the measured 7.23e-08 sits 3+ orders below it and the join's only
  difference is the one extra rounding.
- I2: q8_1 bit-exactness vs llama.cpp on the share path is unverifiable in this worktree (the committed goldens
  pin the F32 path); the report lists it as card check 2 (REPORT:135-136) - correct routing.
- I3: the test's Q4_K scale/min packing (cpu_slice_test.cpp:96-103) was checked against `scale_min_k4`'s unpack
  (linear_body.inc:161-169) - consistent, the generator builds valid in-range blocks. The local q8_1 row walk
  (cpu_slice.cpp:133-142) mirrors linear_cpu.cpp:42-50's over the same `detail::quantize_q81_block`, so the bits
  are the CPU reference's; the report's link-free rationale (CUDA/HIP builds swap linear_cpu.cpp out) is sound.
- I4: the tier-parity design is sound - a forced tier the CPU cannot run is refused, not downgraded
  (hpp:88-90, cpu_slice.cpp:184-190), so the parity test can never compare a tier it did not run; the two-tier
  runtime result here is an environment limit (no FMA/AVX2/AVX-512 on this host), not a coder deferral, and the
  AVX2/AVX-512 parity is already listed as card check 3 (REPORT:137-139).

## Plan conformance

| # | Plan item (PLAN-gl0-8-cpu-slice.md) | Status |
|---|---|---|
| 1 | Planner-set FFN share (gate/up rows + matching down rows) on the CPU beside the card's, joined at the down's reduction (:8-10) | done (00cc24025): `ffn_share`/`ffn_share_q` (hpp:74-83), partial downs (cpu_slice.cpp:236-244), join contract (hpp:14-18) |
| 2 | CPU a member of the TP group, `exec` kind "cpu" (:9-10) | done within the job's binding scope: the library is the CPU member's compute with no runtime dependency (the plan's own :27 "no engine runs"; GL0's rule); runtime wiring + placement are GL1.2's (ref/PLAN-glimmer.md:386) and listed as card check 5 (REPORT:143-144) |
| 3 | AVX1/AVX2/AVX-512 tiers, one body, bit-identical (DS4) (:11) | done: one body x 4 instantiations (cpu_slice_body.inc; cpu_slice.cpp:43-59), CPUID detect + forced-tier refusal; bit-identity by construction (fixed lane mapping, scalar final tree) + runtime bitwise on the 2 tiers this host has; AVX2/AVX-512 runtime parity is the environment's limit, card check 3 |
| 4 | "VNNI where present" (:11) | deviation, flagged (N2a): no VNNI tier - int8 dp4a cannot meet the plan's binding bit-identity clause, and no AVX-512 exists on this host; manager to ratify |
| 5 | Q4_K and the UD types (:12) | done: Q4_K in tier parity + split + the shared dequant (linear_body.inc:171-189, D-043 notice :10-13); UD types are standard-ggml mixes the loader presents (ref/PLAN-glimmer.md:44-45,:219; DESIGN-glimmer-shared.md:19) - the slice takes all 11 shared-table ids through the same path (linear.hpp:58-66); which ids appear is GL0.2's (separate branch; the gl0-4 review's "undefined until GL0.2" info stands) |
| 6 | NUMA-aware threads, host RAM not pinned (:12) | partial, flagged (N2b): RAM unpinned done; threads unpinned `std::thread`s with placement left to GL1.2 per the plan's own GL1.2 row; manager to ratify |
| 7 | Share a parameter (rows), overlap timing exposed for the planner (:13) | done: j0/j1/rows + `CpuSliceStats{ms, macs}` (hpp:53-76; cpu_slice.cpp:246,372-375) |
| 8 | Test: tiers bitwise equal on every type (:20) | partial (N1): the tiers the host has (2 of 4, environmental) x 4 of 11 types + golden F32; extend the generators or the manager ratifies |
| 9 | Test: card share + CPU share = unsplit within E1 on the CPU reference, 5/10/25/30 % (:20-21) | done: test_split (cpu_slice_test.cpp:192-257), re-run here, worst 7.23e-08 vs the 1e-4 bar, act tiling 1e-5; E1 is a criterion name, no number in the tree (I1) |
| 10 | Test: tiny and slice goldens (:21) | done: test_golden (cpu_slice_test.cpp:267-328), re-run here: tiny 2.99e-07, slice 2.47e-07 at the 1e-5 bar |
| 11 | LICENCE D-043: llama.cpp MIT only + own tree; no Maya; lifted kernels keep notice + LICENSES.md line (:24-26) | done: no new third-party code (dequant/q8_1/silu reused from linear_body.inc with its ggml MIT notice); nothing lifted in this job, so no new LICENSES.md line is owed (LICENSES.md absent from the tree - the gl0-1/gl0-4 precedent); Basalt read as idea only |
| 12 | No GPU runs, no card time, no engine runs (:27) | done: the report is CPU-only; this review too (compile-only for the toolchain checks, nothing run on a device) |
| 13 | CUDA sm_75 build (nvcc 13.1) + HIP syntax check gfx1201 must pass (:28-30) | done, re-run here: fresh configure + 5 targets rc 0, linear.cu under nvcc 13.1 sm_75 with .nv_fatbin, no warnings; HIP 91/91 + 1/1 named, rc 0 |
| 14 | One CMake target per library, tests in ctest (:31) | done: `glimmer_cpu_slice` (CMakeLists.txt:32-41); `glimmer_cpu_slice_test` in ctest with the fixture, plus the no-python3 synth variant (:77-99) |
| 15 | No SAGUARO_* env knobs (CFG-2) (:31) | done: grep clean; GLIMMER_FIXTURE_DIR (compile def, gl0-1 precedent) and GLIMMER_CPU_SLICE_NO_FIXTURES (compile def) are not env knobs |
| 16 | Minimal comments (:31) | done in spirit (N4: house-style header comments, as in the prior jobs) |
| 17 | Commits named paths, plain message, no attribution, no push (:32) | done: verified per commit; branch local-only, push is the manager's (12-20 rule) |
| 18 | REPORT: what was built, tests run with results, what the card checks must prove (:34) | done: all three present; every figure reproduces here |
| 19 | Manager note: the inherited BLOCKED.md removed, carry on (:35) | done: by the manager's own commit 6fe0f010e (author Ken, verified); the report's inherited section records the resolution |

The two FIX-FIRST grounds (F1, F2) are correctness findings in delivered code, not plan rows above - every plan
row is done or a flagged deviation awaiting ratification (N1/N2). No required item was parked by the coder on
manager/box/scope grounds, so no BLOCKED.md is owed.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent - no plans/ dir; the
job is an additive family CPU library + ctest + CMake with no runtime/engine/spec surface; the plan's own
D-043/CFG-2/no-GPU/CUDA-HIP/named-path rules verified directly).

## Card checks owed to the manager (listed, not run here)

The report's list (REPORT:127-144) stands: (1) on-card parity - card share + CPU share's partial = the unsplit
FFN on the real model, at the ruled real-slice bar (gl0-1b-bar's 4.5e-2 per seam against ref.py's measured floor),
with inherited C1's disposition per the manager's ruling; (2) q8_1 on the card - the card's quantise bit-exact
against the slice's `actq`, and the card's down reading the CPU's q8_1 act; (3) AVX2/AVX-512 tier parity on a host
with those ISAs; (4) overlap timing and the share pick (~10 % default, ~25 % DFlash-2) with NUMA placement (GL1.2);
(5) runtime integration - the CPU as the TP group's `exec` member kind "cpu". Plus, from this review: re-run
`glimmer_cpu_slice_test` (and the new `ffn_share_q` test once F1/F2 land) on the AVX2/AVX-512 card host, and the
card's own share kernels remain out of this job's scope by design.

## Process

REVIEW-RESULT.md the only file written (committed named-path `add -f` past the shared exclude at
/data/llm/maya/.git/info/exclude:1841 that names it, the house pattern every prior review in this family
followed); no code/plan/config/test/fixture edited, nothing else committed; the tree was clean before and after
(the F1 probe lives under the gitignored scratch/, with its build outputs and logs); relative paths only, no
`cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked (unattended); no
Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; no GPU/engine/nvidia-smi run - the CUDA build
and the HIP check were run as the plan names them, compile-only; the two /data/llm/toolchains paths were used only
inside those two named commands; tools/review_lint.py on this file: OK.