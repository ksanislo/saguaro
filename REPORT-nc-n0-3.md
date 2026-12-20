# REPORT-nc-n0-3 - NemoChonk (Mistral 5 Nano) N0.3: the GDP kernel library

Job: PLAN-nc-n0-3.md (N0.3 of ref/PLAN-nemochonk.md section 7: "GDP: conv4 + 3-update step + gated norm,
rows dimension, FP32 state in QFN's (S, H_v, S) layout; MTP rollback by update count; CUDA/HIP one source";
Build from: QFN gdn.hpp / gdn.cu; llama.cpp 3ea58b12 + #35025; depends on N0.1; unit L).
Base: int-p3d 16db01c3af. Branch saguaro/q1-nc-n0-3. Commits: the N0.1 dependency merge 1052a7ea0
(saguaro/q1-nc-n0-1, reviewed MERGE-WITH-NITS - N0.3's parity tests read its fixtures, ref tools and
models/nemochonk seat, and the worktree was cut from int-p3d without them), the library cd37c298e, the nit
d106cdf95 (gdp_decay_prep's `floor` parameter renamed `lo`; no behaviour change). No push.

CPU-only throughout: no GPU, no engine, no nvidia-smi; every test run under CUDA_VISIBLE_DEVICES= and
TMPDIR=$PWD/scratch; logs under scratch/. No Maya path read, copied or ported (D-043): the math is the
repo's own ref.py transcription of llama.cpp 3ea58b12 (MIT) plus our QFN/DS4 design precedent. No
SAGUARO_* env knobs (CFG-2, grep clean). No requantizing (N/A: no quantization code in this job).

## What was built

The GDP mixer's non-projection parts as one library, `models/nemochonk/kernels/` (the family's library
location the plan names), one CMake target `nemochonk_kernels`:

- `gdp.hpp` - the API: `GdpShapes {d, h, v, r, conv}` (Nano 128/24/64/3/4), `gdp_channels`,
  `gdp_state_elems`, and `gdp_conv_step`, `gdp_silu_inplace`, `gdp_l2_norm`, `gdp_beta_gate`,
  `gdp_decay_prep`, `gdp_step`, `gdp_ckpt_save`, `gdp_ckpt_restore`, `gdp_rollback`, `gdp_out_norm`.
  The projections (q/k/v/beta/alpha/gate/wo GEMVs) stay with the caller's kernels (N0.9), as in QFN.
- `gdp_body.inc` - ONE computation body for every backend (the NC_DEVICE macro: `__device__
  __forceinline__` under nvcc/hipcc, `static inline` under g++): the per-column recurrence
  (`gdp_step_col`), the conv element, the silu/sigmoid/softplus/decay scalars, the gated-norm elements.
  A column's op order is therefore the same source on CPU, CUDA and HIP.
- `gdp_cpu.cpp` - the CPU backend (host loops over the same body): what the N0 parity tests run and what
  a build without CUDA/HIP gets.
- `gdp.cu` - the CUDA/HIP single source: plain FP32, wave32-safe (32-thread blocks,
  `__shfl_down_sync` through include/maya/hip_compat - every cuda name it uses is covered there,
  grep-verified), no WMMA, no arch-specific feature. Step kernel: one thread per (row, head, j) column,
  grid (rows*h, ceil(v/32)), no barrier anywhere in the recurrence (QFN's gdn.hpp property); k/q/beta/
  decay read straight from global (warp-uniform broadcasts), state column and v coalesced along j.
  Correctness-first launch shapes; shared staging and tile shapes are N0.11's gfx1201 pass.
- `models/nemochonk/CMakeLists.txt` - the `nemochonk_kernels` target (CPU backend by default; `gdp.cu`
  instead under MAYA_ENABLE_CUDA, and under MAYA_ENABLE_HIP with `LANGUAGE HIP` set by hand - the root's
  HIP GLOB covers src/ bench/ tests/ only - plus maya_hip_runtime) and the two ctest seats.

Contracts (all documented in gdp.hpp, all pinned by tests):

- State layout QFN's (S, H_v, S) = (d, h, v), v fastest: `state[(i * h + hh) * v + j]`, per-row stride
  d*h*v; K = 128, V = 64 (non-square, as the plan's row says).
- qkv channel order as ref.py/llama.cpp: [q (h, d) | k (r, h, d) | v (r, h, v)], C = h*d + r*h*(d+v)
  (Nano 16,896; tiny 1,408).
- `gdp_step`: decay ONCE per token (exp formed in the kernel, fused into update 0's contract pass - the
  decay-before-update order ref.py PROPERTY 5 pins), then r = 3 sequential rank-1 delta updates
  (beta a FRACTION per step: the caller's projection goes through `gdp_beta_gate` first - QFN's gdn.hpp
  contract and its C1 bug), then the readout `o = S q / sqrt(d)` (the 1/sqrt(d) scale is applied in the
  kernel; q and k arrive L2-normalised via `gdp_l2_norm`, eps 1e-6 on the squared norm, double sum).
- `gdp_decay_prep`: gg = clip(softplus(raw + dt_bias) * a_log, lo, 0); no clip when has_floor is false
  (tiny and Nano ship no `nemochonk.ssm.decay_min`; ref.py clips only when the bound is present and
  negative).
- `gdp_out_norm`: y = rms_norm(core * gate) * norm_w, one RMS per (row, head) over its v = 64 values
  (the plan's group size 64), double sum of f32 squares then f32 mean/scale in ref.py's rms_norm order.
- MTP rollback by update count (#35025's bug class): `gdp_step` optionally writes the state after EACH
  of the r updates into checkpoint slots slot0+1 .. slot0+r (the caller saves the base at slot0 with
  `gdp_ckpt_save` before the token); `gdp_rollback(state, ckpts, updates)` restores exactly `updates`
  rank-1 updates past the base - mid-token included. A draft token's updates land in slots base+1..base+r,
  so a verify that accepts a tokens restores slot base + a*r. The conv state is NOT in the checkpoint
  (its slide is per token, not per update); its MTP rebuild (Basalt #3084's conv-row rebuild) or a
  separate snapshot is N0.10/N1's business - flagged below.

## Tests run and their results (all CPU, one module at a time, logs under scratch/)

- `nemochonk_gdp_test` (models/nemochonk/tests/gdp_test.cpp, no fixtures needed): **28 checks, 0
  failed**, worst f32-vs-f64 rel **6.27e-07**.
  - conv: 6 tokens x 2 rows vs an f64 transcription of ref.py's conv - worst rel 8.15e-08, and the state
    slide bitwise exact against the reference.
  - element ops: silu/sigmoid 1.22e-07, l2 5.7e-08, decay prep (floored and unclipped) 1.21e-07;
    `gdp_out_norm` BITWISE against the f64-sum reference (the CPU backend's double sum is sequential like
    the reference's).
  - step parity: T = 40 tokens at the tiny geometry (d=128, h=2, v=64, r=3) vs the f64 recurrence -
    per-token core worst rel 6.27e-07, final state 1.1e-07.
  - rows: 3 rows grouped == per-row calls, BITWISE (state and o) over 5 tokens.
  - NR2 (the plan's risk guard): a draft/verify simulation over a 12-token truth stream at depths 1-3
    (cycling 1/2/3) with forced-wrong drafts and partial accepts (0, 1, 2, 3 of the drafted tokens):
    the draft run's final state and EVERY token's output are bitwise identical to the no-draft run;
    a checkpointed run == the plain run bitwise; and for every slot u in 0..18, `gdp_rollback` to slot u
    equals the state after exactly u rank-1 updates from the base (f64 reference, worst rel 1.23e-07) -
    an off-by-one update, or tokens counted where updates belong, lands far past the bar.
  - edges: rows=0 / updates<0 / rows=0 saves are no-ops, not crashes.
- `nemochonk_gdp_fixture_test` (models/nemochonk/tests/gdp_fixture_test.cpp, FIXTURES_REQUIRED
  nemochonk_fixtures): **212 checks, 0 failed**, worst rel **6.63e-07**. Both tiny layouts, all five GDP
  blocks (0, 1, 3, 4, 6), through the library's own kernels:
  - conv front end: the golden's ref.gdp_qkv columns through conv_step + silu - vs ref.gdp_mixed worst
    1.6e-07 (f32) / 1.8e-07 (mx); the final conv state bitwise equal to the last 3 qkv rows.
  - q/k/v: the mixed columns reshaped and L2-normalised - vs ref.gdp_q / gdp_k / gdp_v worst 1.8e-07 /
    1.7e-07.
  - beta and decay: the ssm_beta / ssm_alpha projections from the golden attn_norm (the test's own f64
    mm with the layout's activation rounding) through beta_gate / decay_prep - vs ref.gdp_beta / gdp_g
    within the same worst.
  - the step: T = 40 tokens on the golden's own q/k/v/beta/g - per-token core vs ref.gdp_core worst
    3.7e-07 (f32) / 6.1e-07 (mx); final state vs ref.gdp_state 1.2e-07; and vs llama.cpp 3ea58b12's own
    new_state (bar = the layouts' BARS, 1e-5 / 1e-2) **6.6e-07 (f32) / 2.2e-07 (mx)** - the kernel's
    parity against llama.cpp at the tiny level, through N0.1's goldens.
  - gated norm + wo: the golden's core/gate through out_norm, then the attn_output projection - vs
    ref.mixer_out 8.3e-08 (f32) / bitwise (mx).
- Full-tree verification at the implementation commit: cmake configure rc 0 (the int-p3a/b/c flags:
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF); full ninja build
  rc 0 (210/210, zero warnings) + the 11 EXCLUDE_FROM_ALL targets by name (23/23, house way);
  **ctest 103/103, 100%** (99 int-p3d base + 2 from the N0.1 merge + the 2 new), 20.7 s, under
  CUDA_VISIBLE_DEVICES= and TMPDIR=$PWD/scratch (scratch/ctest-full2.log). The nemochonk label: 4 tests
  (fixtures, ref_test, gdp_test, gdp_fixture_test) all green; the two gdp binaries re-run direct after
  the nit commit with identical counts (28 / 212, 0 failed).
- Not run (not plan-named, disclosed): tools/nemochonk/test_fixtures.py (ctest's nemochonk_fixtures
  exercises goldens.py check, which the fixture test requires), the full tools suite, check_env_ban.

The f64 references in gdp_test.cpp are transcriptions of ref.py's gdp() written column by column for
this test - they caught a real bug during development (the CPU backend's step read v without the column's
j offset; the .cu source had it right - fixed before the first commit, the failure mode was a 1.96 rel
error that no bitwise test could have localised).

## What the card checks later must prove (owed to the manager - no GPU on this box)

Correction (re-review F1): this section originally claimed "this box has no nvcc, no hipcc, no clang++
(verified: `which` finds only g++/gcc/cmake/ninja/python3)" and that gdp.cu "has never been through a
toolkit". Both are false as to nvcc: nvcc 13.1 (V13.1.115) is installed at /usr/local/cuda/bin/nvcc -
off PATH, which is why `which` (the only probe ever run) missed it - and CMake's own finder locates it (a
probe of `find_package(CUDAToolkit REQUIRED)`, the call root CMakeLists.txt:139 makes under
-DMAYA_ENABLE_CUDA=ON, reports 13.1.115). gdp.cu has now been through it:
`nvcc -std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra` rc 0, zero warnings
(scratch/fix-nvcc-sm75.log). The first run caught a real bug - gdp_step_kernel declared the value buffer
`const float* v` (gdp.cu:85) and the head dimension `int64_t v` (gdp.cu:87), a duplicate parameter name,
11 errors all downstream of it - fixed by renaming the buffer parameter `vbuf` (commit 5e0a1bfc5, the
review's verified two-token shape). Name coverage was never the adjudicator: every cuda name gdp.cu uses
is #defined by include/maya/hip_compat/cuda_runtime.h (grep-verified) and dim3/the shuffle pattern are
QFN gdn.cu's proven ones, but no grep catches a duplicate parameter - only the toolkit does, which is why
the nvcc compile now runs here. hipcc and clang++ are genuinely absent (PATH; no /opt/rocm), so the
rule's HIP half ("where you can") stays with the manager's box; the portable body remains g++-compiled
and run (gdp_cpu.cpp includes it; -Wall -Wextra, zero warnings). The manager's card/toolkit checks:

1. **Compile, HIP half**: the nvcc sm_75 half is DONE in-repo (the corrected paragraph above; commit
   5e0a1bfc5) - it was runnable on this box all along, off PATH. What is owed here: hipcc
   -fsyntax-only at gfx1201 (mortar) and a real HIP build of the models/nemochonk target (the CMake
   sets LANGUAGE HIP and links maya_hip_runtime by hand; the root's GLOB does not cover models/).
   Toolkits only - no card time. The F1 duplicate-parameter fix (5e0a1bfc5) had to land first: it fails
   hipcc identically.
 2. **GPU-vs-CPU parity**: run both test suites against a GPU build of nemochonk_kernels (the CMake seats
    already link the GPU runtime target under MAYA_ENABLE_CUDA/HIP). Prerequisite (the card job must write
    it first - new code, not a flag): both test binaries allocate host `std::vector<float>` buffers and pass
    `.data()` straight into the API, which on the gdp.cu backend needs device pointers (the header now
    states the convention); the card job needs a device-memory harness (device allocations + H2D/D2H
    copies, or managed memory) around the buffers. Then: the launch mappings (grid
    (rows*h, ceil(v/32)), the conv's flat indexing), the l2 / out_norm warp-tree double sums (ulp-level
    vs the CPU's sequential sums - tolerance, not bitwise), and the checkpoint copies through
    cudaMemcpyAsync. Expect the fixture test's bars to hold; the bitwise checks (rows, NR2, out_norm) are
    CPU-backend checks and may become tolerance checks on card.
3. **NR2 on device memory**: the draft/no-draft bitwise identity and the slot-u update-count semantics
   with the GPU backend (the rollback is a memcpy there; the step is the kernel).
4. **Rows on card**: grouped decode (N conversations) vs per-row on device.
5. **Real-weight seam** (with N0.2's slice goldens, which live outside git per the NC BAR): the GDP state
   and core against llama.cpp 3ea58b12's new_state on the nano-b0-6 slices - the FP32-exact part should
   land near the tiny level's ~1e-6, not the 1.5e-2 quantised-seam bar; the near-tie/pick rules do not
   apply to GDP (no picks).
6. N0.11 (gfx1201 tuning: shared staging of k/q, tile shapes, LDS) is separate work, not a check of this
   job; the launch shapes here are deliberately the simple ones.

## Open questions

1. `nemochonk.ssm.decay_min` is absent from the tiny GGUF and from NANO_PARAMS (geometry.py ships
   lower_bound None); the kernel takes floor + has_floor and Flash's -20 (plan section 9) would flow
   through unchanged. N0.2 (which reads params.json / the real GGUF) should confirm whether the real
   Nano file carries the key.
2. r = 3 is hardcoded in the fixture test (the plan pins num_householder = 3 and geometry.from_params
   rejects any other value) - same class as the n0-1 review's N2: N0.2 should read it from params.json.
3. MTP's conv-state rollback is not in this library (checkpoint slots count the recurrent state's
   updates; the conv slide is per token). N0.10/N1 must pick Basalt #3084's conv-row rebuild or a
   separate conv snapshot; flagged so it is not lost between jobs.
4. The conv state is tap-major (rows, d_conv-1, C), matching the golden's record and ref.py; QFN's own
   conv kernel is actually channel-major despite its doc comment. The family layout is the tap-major
   one - N1.1's runtime must slide it through gdp_conv_step (which does, in place) and not assume QFN's.
5. Informational: the mx layout's norm+wo seam came out bitwise (the test's sequential-f64 mm agrees
   with numpy's matmul on 128-wide dots); no action.

## Rules checked

- D-043: no Maya src/nemochonk, tests/nemochonk, tools/nemochonk (theirs), src/qwen4moe path read,
  cloned, copied or ported - the only nemochonk code in the diff is this job's and the merged N0.1's
  (llama.cpp MIT math transcribed in ref.py + our own gguf_reader).
- CFG-2: no SAGUARO_* env knobs (grep clean over the new files).
- No Saguaro-made quants, no requantizing: N/A (no quantization code; the library is FP32 state math).
- One CMake target for the family's kernels; tests in ctest; minimal comments (the contracts the repo's
  style demands - layouts, the beta fraction, the checkpoint slot semantics - are documented where they
  are used); no runtime dependency, no GPU, no card time in this job.
- Commit hygiene: named-path adds only (never git add -A), plain messages, no Co-Authored-By /
  Claude-Session / Assisted-by lines, no push. Relative paths only; scratch/ for every log and binary;
  no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; nothing outside the worktree read, listed
  or written (the goldens at /opt/llm/models/... were NOT read - the tests use the committed tiny
  fixtures only).