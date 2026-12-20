VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-11 (NemoChonk N0.11: the gfx1201 tuning pass, OFF-CARD part), at 81fd0b71f

Read-only review of `git diff 81f7ea668943cf0f7fa78b3b7671ca99bcdb163f..HEAD` (69 commits; the seven the
job owns are the two dependency merges 60b930c90 / 1b3d7cbeb, the three per-kernel steps 264d4eca8 /
b2f2bd6db / cec3e4aef, the HIP compile fix 19787e4c4 and the report 81fd0b71f - the rest is the n0-3..n0-6
history the merges carry, its content reviewed to MERGE / MERGE-WITH-NITS on those branches and not
re-litigated here) against PLAN-nc-n0-11.md (incl. its MANAGER NOTE and NC BAR), REPORT-nc-n0-11.md and
the refs they name. All by Ken Sanislo, no attribution trailers on the seven, no upstream, clean tree.
Both compile checks the plan names were re-run by this review first-hand (never a manager action), and the
plan's CPU parity suite re-run one module at a time; nothing that touches a GPU was run.

## The three shape mechanisms, checked line by line

The job's deliverable is three per-kernel candidate tables behind one load-time choice each. I read every
changed kernel and launch site, not the report's account of them:

- **GDP chunk** (`models/nemochonk/kernels/gdp_chunk.hpp:196-222`, `gdp_chunk.cu:1414,1426-1430,1444-1453`):
  the Fma kkt kernel stages a row per thread under `tid < kGdpChunkM` (48) and `tid < kGdpChunkCH` (16) and
  copies out through a `blockDim.x`-strided loop (`gdp_chunk.cu:121-144`), so `kkt_block >= 48` is the only
  constraint - the table's 128/128/64 holds it and the gate test pins it. The scan kernel is thread-
  independent by construction (one thread a v column, `col[128]` in registers, no barrier, the
  `j >= v` early return is barrier-safe, `gdp_chunk.cu:150-188`), so `scan_block` 32/64 with the grid's
  `ceil(v/scan_block)` cover is the same arithmetic. `seg` drives the loop stride and the workspace
  (`gdp_chunk.cu:1426-1430`); `Ws::ensure` keeps the larger allocation (`slots <= cap` short-circuit), so
  walking shapes in one process load never under-sizes. Default shape 0 = {64, 128, 32} = N0.4's own
  launches (kGdpChunkSEG 32, 128-thread kkt, 64-thread scan) - feature OFF is byte-identical.
- **MQA-256** (`models/nemochonk/kernels/mqa.hpp:35-64`, `mqa.cu`, `mqa_launch.cu:12-34`): the attn
  kernel's `__shared__ double red[kMqaBlock]` (mqa.cu:48) is sized by the 256 constant, every loop strides
  `blockDim.x` (mqa.cu:67,76,88,92,104,123), the thread-0 combines run `t < blockDim.x` in fixed order
  (mqa.cu:81,96) - deterministic per block size, and the one-thread device run (tests/device) is the limit
  case. The empty-split early return (mqa.cu:55-60) is block-uniform and barrier-free. `kMqaBlock` moved to
  the shared header (mqa.hpp:37); the include chain (mqa_device.hpp -> mqa.hpp, mqa_launch.cu ->
  mqa_device.hpp) resolves it for the launchers and the test. Default 256 = kMqaBlock - identical.
- **Grouped MoE** (`models/nemochonk/moe/moe_tune.hpp`, `moe_gpu.cu`): every kernel now strides
  `blockDim.x` (dense :238, router :284-295, expert :423,433, acc_norm :456,470, act_quant_d's warp stride
  :209-213); `group_kernel` was already blockDim.x-strided at the base (verified against 81f7ea668), so
  its variable-thread launch is safe. The expert item split (:415-417) is contiguous, disjoint, and covers
  the list exactly (`blockIdx.y * cnt / isplit`); items are unique (t, j) pairs (the router marks `taken`,
  :322), so the slot / a.a writes are disjoint across the split blocks; `lo`/`hi` are block-uniform, so the
  per-item `__syncthreads()` (:421,429,431,437) cannot deadlock, and gridDim.y 1 reproduces N0.7's
  whole-list block bit the same. The router's final reduction now reads `nw = blockDim.x >> 5` entries
  (:291,317) - the latent wedge a 128-thread launch would have hit (red_v[4..7] unwritten, scanned before)
  is closed, and at 256 nw == kWarps so the default is unchanged. acc_norm's f64 sequential sum (:464-468)
  is block-size independent by order. Default {256, 1} = N0.7's launches - identical.

The latent-wedge fix is real and the report's account of it is accurate; the striding conversions leave the
arithmetic untouched (same per-element / per-stride work, the two block sums still f64 in fixed order).

## What I re-ran (CPU only, CUDA_VISIBLE_DEVICES= , TMPDIR under scratch/, logs in scratch/)

- **CUDA sm_75, fresh configure** (`-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`,
  scratch/review-cuda-configure.log): rc 0. Libraries + all thirteen test executables (scratch/review-cuda-
  build-libs.log, scratch/review-cuda-build-tests.log): **rc 0, 0 warnings, 0 errors**, all seven family
  .cu through nvcc 13.1 (the log's "Building CUDA object" lines: gdp, gdp_chunk, dsa, dsa_launch, mqa,
  mqa_launch, moe_gpu). One note for the record: a relative `TMPDIR=scratch/tmp` breaks nvcc's compiler-id
  step when cmake runs it from the build dir ("Could not open output file") - the configure needs an
  absolute in-worktree TMPDIR; the report's own configure used one (its log is clean).
- **HIP -fsyntax-only gfx1201, the manager's exact command** (scratch/review-hip-syntax.log):
  **98 of 98 clean, rc 0**. The default sweep covers src/ + models/ (94 .cu on disk, 93 after the
  tool's CUDA_ONLY set, 98 variants - the report's count reconciles); models/ holds only nemochonk, so
  the merge's new `NEMOCHONK_BACKEND_HIP=1` arm touches nothing else. The seven family files also re-run
  individually through the tool's two arms: 7/7 clean.
- **The plan's CPU parity suite, one module at a time**: all fourteen nemochonk ctest tests pass
  (gdp, gdp_chunk, gdp_chunk_gate, fixtures, ref, gdp_fixture, gdp_chunk_fixture, dsa, mqa, moe_parity,
  moe_fake, moe_ggml, dsa_device, mqa_device). The binaries re-run direct reproduce the report's figures
  to the digit: gdp_chunk_test 21/0 worst 9.48e-07, gdp_chunk_fixture_test 74/0 worst 7.58e-07,
  mqa_test 913/0, moe_parity_test 11524/0, moe_fake_test 73/0, gate ok. The table pins reconcile by hand
  (gate +9, mqa +8, moe_parity +10 CHECKs in the added blocks).

## Merge integrity and the standing checks

- Nothing dropped by either merge: `git ls-tree` containment vs both dependency tips (956d218b7,
  18a797392) is complete; dsa.hpp/cu/launch/cpp and gdp.cu are byte-identical to the branch tips, and the
  only other deltas in the family files are the N0.11 shape work plus launcher rewraps (mqa_launch.cu's
  continuation lines). The CMakeLists unification (one nemochonk_kernels target, one LANGUAGE HIP block
  over all six .cu, backend macros PUBLIC, `_maya_gpu_runtime_target`, the eight-test WARNING,
  tests/device after the python3 block) and the hip_syntax_check.py two-arm split are sound - the fresh
  builds, the 14/14 and the 98/98 above are the proof.
- Feature OFF unchanged: 0-line diffs over serve/ engines/ include/ src/; generated serve/qfn_engine.py
  untouched (no generator run owed); default shapes reproduce the prior launches exactly.
- No locks/threads/async introduced (the three slots are the only shared state - see I1); no stdout
  interleaving surface.
- CFG-2: grep clean - the three choices are library functions (set_shape/getter), no SAGUARO_* env knob.
- D-043: no forbidden Maya path (src/nemochonk, tests/nemochonk, tools/nemochonk, src/qwen4moe) in the
  diff or in the branch's seven commits; provenance is the family's own code + llama.cpp MIT tables it
  already carries (the DS4/QFN citations in the comments are our own precedent).
- No absolute paths or secrets in the added code; the two toolchain paths and nvcc are the brief's own.
- Tests not weakened: the three test-file changes are pure additions (+22 / +20 / +21, 0 deletions); the
  new shape_table blocks pin the table, the defaults, the usable bounds and the setter clamps both ways.
- Commit hygiene: seven commits, named paths only, plain messages, no attribution trailers, no upstream.

## Findings by severity

**N1 (nit, one character).** `models/nemochonk/moe/moe_tune.hpp` does not end with a newline (the file's
last line, :31) - the same class N0.6's review raised and N0.6 fixed (ad38790e1, "the seven new MQA files
end with a newline - the same nit N0.4's review raised"); this job's one new file reintroduces it. No
behaviour effect.

**I1 (info).** The three shape slots are unsynchronized function-local `static int`s
(gdp_chunk.hpp:213-216, mqa.hpp:54-57, moe_tune.hpp:20-23). The contract is "one choice per process,
resolved at load" and the card recipe (REPORT §4) walks the table sequentially, so the intended use has no
concurrent access; but a harness that called a setter while a run was in flight on another thread would
race the int (benign in practice, formally UB). House precedent exists (N0.4's review N2 put a mutex on
gdp_chunk_path()'s per-device cache, 7a05f1c42) - those guard state read during dispatch; these are
write-once tuning knobs. Not a blocker; if the batch ever re-toggles mid-flight, make the slots
`std::atomic<int>` or guard them.

**I2 (info, comment precision).** gdp_chunk.hpp:196-201 calls the shape "the Fma tier's three launch
knobs", but `seg` is applied to the loop and workspace for every tier (gdp_chunk.cu:1426-1430) - the WMMA
tiers keep their block/tile yet take the shape's segmentation. Semantically safe (verified above; the
kernel reads ap slots ch < nch <= seg_chunks <= cap) and arguably what the recipe wants (it times
tier x shape), so this is comment wording, not code.

**I3 (info, commit message).** 19787e4c4's message describes "tools/hip_syntax_check.py's models arm
splits as the two family targets do" as part of step 4, but that change landed in the merge 1b3d7cbeb
(step 4's diff touches only gdp_chunk.cu). Both messages describe the split; only the merge's is accurate
as to where it landed. No code effect.

**I4 (info, plan typo).** PLAN-nc-n0-11.md:24 names "REPORT-nc-n0-10.md"; :12 names REPORT-nc-n0-11.md,
which is what the coder wrote, and it carries :24's three content asks (what was built §1, tests run with
results §3, what the card checks later must prove §5). Read as the n0-11 report.

**I5 (info, the manager's call - flagged so it is seen at a glance).** The plan's job sentence lists
"WMMA where the DS4 HIP path uses it" among the tuning dimensions (:7-8). The coder considered it and
recorded why no WMMA MoE candidate ships (REPORT §2): DS4's HIP WMMA tiles 64 rows of one expert's tokens
(ds4_gguf.cu:1105-1131), while NemoChonk Nano routes top-10 of 512 - about ten items an expert at T=512 -
so a 16-row fragment rarely fills and the expert kernel is GEMV-bound at decode; shipping an unverifiable
new kernel as a "tuning candidate" would burn card time. The GDP chunk keeps its HipWmma tier (N0.4), and
the exact-int argument (E2M1x2 / Q8_0 / Q8_K exact in f16, 11x11-bit products exact in f32) is recorded as
a possible follow-up (REPORT §6 Q4). The plan's Output deliverable - the per-kernel candidate table, 2-4
shapes each, behind one load-time choice - is fully delivered for all three kernels, so this is a
documented judgment on one dimension routed to the manager, not a conformance failure. The manager should
confirm the reading (ship no WMMA MoE candidate here) or schedule the follow-up.

## Plan conformance

| # | PLAN-nc-n0-11.md requirement | status |
|---|---|---|
| 1 | Merge saguaro/q1-nc-n0-4 and saguaro/q1-nc-n0-6 first, git merge, resolve, commit (:3-4) | done - 60b930c90 + 1b3d7cbeb; containment vs both tips complete, dsa.*/gdp.cu byte-identical to the tips, builds + 14/14 + 98/98 green at HEAD |
| 2 | Read ref/PLAN-nemochonk.md §7 row N0.11, §3-6, ref/DECISIONS-ken-nemochonk.md (:5) | done - both files present; the report cites ref/PLAN-nemochonk.md:266 (the PolyStrata #872 mortar row, verified) and :278 (~45-55 plain) |
| 3 | gfx1201 HIP variants of the three kernels - tile shapes, wave32, LDS sizes, WMMA where the DS4 HIP path uses it - picked off-card from the kernels' resource counts and PolyStrata #872's rows (:7-8) | done - REPORT §2's tables with the nvcc 13.1 sm_75 -Xptxas -v counts (scratch/n0-11-ptxas/) and the LDS math; wave32 in the MQA/GDP rationale; the WMMA dimension answered (I5, the manager's call) |
| 4 | Per-kernel candidate table (2-4 shapes each) behind one load-time choice per kernel, the card batch picks the winners in one load (:9-10) | done - three shapes each; gdp_chunk_set_shape / mqa_set_shape / moe_set_shape + getters, default 0, clamped both ways |
| 5 | CPU parity tests keep passing (:10) | done - all fourteen nemochonk modules re-run one at a time, CPU only: 14/14; the report's figures reproduce to the digit |
| 6 | HIP -fsyntax-only for gfx1201 passes, the manager's exact command (:10-11) | done - re-run by this review: 98/98 clean rc 0; the seven family files 7/7 individually through both arms |
| 7 | The CUDA sm_75 build still compiles (:11) | done - re-run fresh: configure rc 0, libraries + 13 test executables rc 0, 0 warnings, all seven .cu through nvcc 13.1 |
| 8 | REPORT-nc-n0-11.md: the candidates, why each, the exact card-batch recipe (what to time, the toggle, the bar) (:12-13) | done - §2 (candidates + why), §4 (what to time per kernel at the family geometry, the three toggles in one load, the NC BAR + in-library anchors as the bar, winner >= candidate 0 beyond noise) |
| 9 | LICENCE D-043: MIT sources only; never read, clone, copy or port the forbidden Maya paths (:15-17) | done - no forbidden path in the diff or the branch's seven commits; provenance the family's own + llama.cpp MIT |
| 10 | No Saguaro-made quants; the published GGUFs as offered; no requantizing (:18-19) | n/a - the job carries no quantization code |
| 11 | N0 = libraries with CPU parity tests and the fake backend; no runtime dependency, no GPU, no card time (:20) | done - no GPU program run; the two compile checks are build / -fsyntax-only only |
| 12 | CUDA/HIP sources must compile (nvcc sm_75; HIP -fsyntax-only gfx1201) (:21) | done - rows 6 and 7, both re-run by this review first-hand |
| 13 | Code under the family's library location (models/nemochonk or its kernels dir); one CMake target; tests in ctest (:22-23) | done - kernels/ + moe/moe_tune.hpp; nemochonk_kernels / nemochonk_moe; fourteen ctest tests under the nemochonk label |
| 14 | No SAGUARO_* env knobs (CFG-2) (:23) | done - grep clean; the three choices are library functions |
| 15 | Minimal comments (:23) | done - the family's comment style, consistent with the seat |
| 16 | The report names what was built, tests run with results, what the card checks later must prove (:24; the line's "REPORT-nc-n0-10.md" is the plan's typo - :12 names REPORT-nc-n0-11.md) | done - REPORT-nc-n0-11.md §1 / §3 / §5 (see I4) |
| 17 | Commit named paths only, plain message, no attribution lines, no push (:25) | done - seven commits, named paths, Ken Sanislo, no trailers, no upstream configured |
| 18 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth UD-Q8_K_XL (:26-29) | n/a to the tuning pass - no weight-path code in this job; the note stands for the real-weight seams |
| 19 | NC BAR: rel <= ~1.5e-2 per seam vs llama.cpp 3ea58b12, near-tie pick rule, Q8_0 act rounding; goldens outside git (:31-35) | done - REPORT §4 applies it to the card batch with the in-library anchors (MQA device vs mqa_decode, MoE device vs the CPU core); the goldens are outside git per :35, so the real-weight seams are the manager's |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the job adds no
runtime/engine/spec surface - libraries, kernels, tests and one tool; the plan's own CFG-2 and D-043 rules
were verified directly by grep and by the diff).

## GPU work owed to the manager (left to the card batch, per the brief)

Nothing in this review touched a GPU (no CUDA/HIP test binary, no engine, no nvidia-smi; the nvcc and
ROCm-clang work above is build and -fsyntax-only). REPORT §4-§5's card obligations stand, re-read and
confirmed correct against the code at this HEAD:

1. The real HIP build links and the three kernels run on gfx1201 (this box: -fsyntax-only, no codegen, no
   run) - the shape table's alternate entries (GDP scan 32 / kkt 64, MQA block 128 / 64, MoE threads 128 /
   isplit 4) have never executed anywhere; the one-thread device runs pin the strided arithmetic's limit
   case only.
2. Per-candidate VGPR / LDS counts + occupancy on gfx1201 (the sm_75 -Xptxas table is the proxy; the
   HipWmma tile's 49280 B = 1 block per 64 KB LDS CU and the expert's 21856 B = 2 are the LDS-side
   predictions to confirm).
3. The candidate timing sweep (REPORT §4): per kernel, walk the table in one process load via the three
   set_shape toggles, time each, the winner >= candidate 0 beyond noise on every timed shape; decode and
   prefill timed separately (MoE candidate 2 is a decode no-op - expect parity with 0 at T=1).
4. The NC BAR's real-weight seams for the three kernels (goldens outside git, PLAN:35).
5. #35129's ubatch > 64 sweep on HIP for the MQA kernels (the row-independence the CPU test pins must hold
   on the card too).
6. gdp_chunk's tail-chunk parity case (T % 16 != 0): N0.4's F1 fix is device-only shared memory,
   compile-verified here, never run anywhere.
7. The MoE device-vs-CPU bit parity on the card (FMA contraction + tanhf / exp last-bit deltas expected,
   everything else bitwise) - and with it the expert item split's disjointness on real work lists.
8. The inherited N0.5 / N0.6 / N0.7 card obligations (REPORT-nc-n0-5 / -6 / -7): device execution past
   blockDim 1, the DSA real-weight BAR, the MQA real-weight kqv seams, the MoE's Q2_K / IQ3_S
   activation-rule parity from regenerated goldens.

## Process declaration

Read-only review: REVIEW-RESULT.md is the only file written (it replaces the n0-7 review's copy, the house
pattern), committed by named path; no code edited, nothing else committed. Both compile checks the plan
names were run by this review first-hand - the CUDA sm_75 configure + build (fresh, scratch/build-review-
cuda) and the manager's exact HIP -fsyntax-only command - plus the fourteen nemochonk CPU test modules one
at a time (CUDA_VISIBLE_DEVICES= , TMPDIR under scratch/, logs scratch/review-*.log); the two toolchain
paths (/data/llm/toolchains/rocm-7.1-syntax, /data/llm/toolchains/llama.cpp-3cf03257) and nvcc
(/usr/local/cuda-13.1/bin/nvcc) are the brief's own and were the only paths outside the worktree touched,
all reads inside it. No GPU program run; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no
questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no push. tools/review_lint.py: OK
(verified on this file before committing).