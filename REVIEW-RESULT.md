VERDICT: MERGE

# REVIEW-RESULT.md — gl0-4-shared (the five shared rows into the shared registry + the MMQ read assessment)

Read-only review of `git diff 0e4b8092ace402f93efcc174db82974c9e1d8f36..HEAD` in this worktree (7 commits:
e84575e69 the shared files + CMake wiring, 382d211e6 the bitwise parity test, b5e2138a6 the family links the
shared library and the local copies leave, cf9c84714 the C1 GPU null-weight guard, 469060ff5 the registry
entries, 0460696d9 the REPORT, 9c2780230 the ruled review papers dropped) against PLAN-gl0-4-shared.md and
REPORT-gl0-4-shared.md, and the binding inputs the plan names (DESIGN-glimmer-shared.md :27-28,34-36's five
shared rows and its registry mechanics; Q15; D-043). I re-ran every plan-named check first-hand - the CUDA
sm_75 build, the HIP syntax check and all six CPU test modules - and they are green with the report's figures
exactly. The move is pinned bitwise against a frozen family-local reference whose fidelity to the pre-move
sources I verified line by line; the C1 blocker from the gl0-4-linear review is fixed and verified; the
registry change is additive and generator-faithful. No correctness bug found, no plan item unmet, no weakened
test, no out-of-repo path or secret, nothing GPU run. Verdict MERGE; the card checks are listed for the
manager (none ran here, per the plan's no-card-time rule).

## What I re-ran (CPU-only tests; the two toolchain checks are compile-only; logs and builds under scratch/)

- **CUDA sm_75 build** (plan-required, ran it myself): fresh configure `-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (13.1.115, host GNU 14.2.0)
  `-DCMAKE_CUDA_ARCHITECTURES=75`; `maya_kernels`, `glimmer_linear`, `glimmer_linear_test`,
  `glimmer_linear_fixture_test` and `glimmer_linear_parity` compile and link clean (exit 0).
  flags.make carries `--generate-code=arch=compute_75,code=[compute_75,sm_75]` + the PTX form, and the moved
  glimmer_linear.cu.o carries the sm_75 fatbinary markers. Zero warnings from any file this job touched (the
  log's 36 warnings: the report's 23 pre-existing nvcc ones - exl3.cu 14, glm_fast.cu 8, glm_ffn.cu 1 - plus
  9 pre-existing weights.cpp host warnings; I1). Compile-only: the GPU-linked test binaries were built, not run.
- **HIP syntax check** (the plan's literal command, ran it myself): `python3 tools/hip_syntax_check.py
  --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16` -> **92 of 92 clean for gfx1201** - the gl0-4-linear run's 91 plus the moved
  src/kernels/cuda/glimmer_linear.cu, which the tool's src/ rglob covers (tools/hip_syntax_check.py:66-70), so
  the gl0-4 review's I2 is resolved for this file by the move. The report's figure matches exactly.
- CPU build (MAYA_ENABLE_CUDA=OFF, Release) + the test modules, one at a time, CUDA_VISIBLE_DEVICES="" set:
  - `glimmer_linear_parity` - **151 checks, 0 failed** (the move's pin; memcmp, every entry x 12 types).
  - `glimmer_linear_test` - **1247 checks, 0 failed**.
  - `glimmer_linear_fixture_test` - **94 checks, 0 failed**: worst rel **4.55e-07** (tiny trunk) and
    **3.29e-07** (2-block slice) at the 1e-5 bar, q8_1 **2.96e-02** at its 0.1 bar - identical to GL0.4 as
    delivered and to the report, which is the move's proof on the goldens' ground.
  - `glimmer_ref_test` - **246 checks, 0 failed** (68 seams); `glimmer_fixtures` - green (ctest setup).
  - `tools/gen_kernel_registry.py --check` - exit 0 (the committed header is what the generator gives);
    `tools/test_kernel_registry.py` - **24/24 OK**.
- The frozen reference's fidelity (the parity test's other pin, verified here): I diffed the code lines of
  src/kernels/glimmer_linear_local_ref.hpp against `git show 0e4b8092a:models/glimmer/kernels/{linear.hpp,
  linear_body.inc, linear_cpu.cpp}` (scratch/verify_frozen_ref.py): the body section (274 code lines), the
  enum + inline helpers (51) and the entries + require/norm_row (125) are all identical - the snapshot is the
  family-local version as GL0.4 delivered it, not a retelling.
- The move itself: the git rename diff shows the four moved files identical to the family-local originals
  modulo exactly the claimed renames - namespace (glimmer::kernels -> maya::kernels), body macro (GL_DEVICE ->
  GLM_LINEAR_DEVICE, kept apart so the two bodies cannot collide in one TU), include paths, throw/check message
  strings, comments - plus the C1 guard (below). No other code change.
- No GPU, engine or nvidia-smi anywhere; no CUDA/HIP binary run; the two toolchain paths are the plan's own
  (named for these checks); everything else relative; builds/logs under the gitignored scratch/.

## Findings by severity

### FIX-FIRST grounds

None. Every numbered plan item is done (the table below); the C1 blocker the gl0-4-linear review left is
fixed; no test was weakened or turned from answered to refused (the two family test modules' diffs are
comment/include/using lines only - every check and assertion untouched, and their figures are identical to
GL0.4's, re-ran green); no required item was pushed to a later job without a ruling (the MMQ interpretation
is documented in the report, not silent, and the plan's own deliverable - the per-shape assessment - is there).

### Correctness bugs

None found. The one correctness bug on the record - C1, the GPU sandwich's null-weight deref - is fixed and
verified: sandwich_kernel now guards `post_w ? post_w[i] : 1.0f` / `pre_w ? pre_w[i] : 1.0f`
(src/kernels/cuda/glimmer_linear.cu:195,206), the same pattern as rms_norm_kernel's
(`w ? w[i] : 1.0f`, src/kernels/cuda/glimmer_linear.cu:168) and the CPU backend's norm_row, and the case it
protects is real - the family's golden-parity test passes `pre_w = nullptr` at l_out
(models/glimmer/tests/linear_fixture_test.cpp:141-142). The CPU backends are untouched (the frozen-reference
diff above), and the parity test's null-weight sandwich cases (post_w null, pre_w null, both null -
src/kernels/glimmer_linear_parity.cpp:227-233's cases) were green on re-run. The move's math is pinned
bitwise: the shared CPU backend against the verified-faithful frozen version, memcmp on every output
(src/kernels/glimmer_linear_parity.cpp:38-46), 151/0.

### Nits

None requiring action.

### Info (for the record; nothing to fix)

**I1 - the CUDA build's warning count.** The log carries 36 warnings: the report's 23 nvcc ones (all
pre-existing files - exl3.cu 14, glm_fast.cu 8, glm_ffn.cu 1) plus 9 from weights.cpp, a host file this job
does not touch (also pre-existing). The report's claim - zero warnings from the new files - holds: no warning
names glimmer_linear or any file in the diff. Noted so the manager is not surprised by the total.

**I2 - the report's "BLOCKED.md is untouched" line vs the final tree.** The report (0460696d9) says the
gl0-4-linear BLOCKED.md is the manager's file and was left; the next commit (9c2780230) removes it, per the
PLAN's MANAGER NOTE ("It is removed from the branch; carry on with this job"). Verified consistent: the
removal is an archival move - the deleted root BLOCKED.md and REVIEW-RESULT.md are byte-identical to their
archives at ref/gl0-4-BLOCKED.md and ref/gl0-4-REVIEW-RESULT.md (diffed both). The manager ruled both; nothing
was lost.

**I3 - cosmetic rename artifacts** in include/maya/kernels/glimmer_linear.hpp: a continuation-line space in
the gemv_q declaration (:126-127) and the sandwich doc's formula lines switched from `///` to `//`
(:149-151). No code change; noted only because the rename diff shows them.

**I4 - the GPU backend has no numeric test in this worktree, by the plan's own rule** ("no card time"). The
parity test pins the CPU backend only; the GPU's bitwise parity against the same frozen version is card check
#2 in the report, and the on-card golden parity (with C1 fixed) is card check #1 - correctly delegated, and
the C1 fix must be on the card before the manager's first run (it is, cf9c84714). The q8_1 bit-exactness
question (the report's open question 4 / the gl0-4 review's N1) stays unverifiable off-card, as it was.

## Checks the brief asks for, with file:line

- **Correctness bugs:** none (above). The decodes, the q8_1 butterfly's add order and the norm op order are
  byte-identical to GL0.4's on both the shared and the frozen side (the rename diff + the frozen-reference
  diff), the ggml MIT notice rides verbatim (include/maya/kernels/glimmer_linear_body.inc:18, D-043), and the
  fused entries remain compositions of the entries they fuse (qkv_gate = one quantise + four gemv_q,
  src/kernels/cpu/glimmer_linear.cpp's qkv_gate; the family's bitwise fused-vs-composition checks ran green
  on the shared API).
- **Feature OFF unchanged:** there is no feature flag in this job; the byte-identity ground is the move
  itself, and it holds three ways: (1) the bitwise parity test against the verified-faithful frozen
  family-local version (151/0, re-ran); (2) the golden-parity figures identical to GL0.4 as delivered
  (4.55e-07 / 3.29e-07 / 2.96e-02, re-ran - the goldens are llama.cpp's own output, not this library's);
  (3) the registry change is append-only - the five entries append to kKernelVariants
  (include/saguaro/config/kernel_registry_generated.hpp:376-385), OPS is derived from the table
  (tools/gen_kernel_registry.py:186), the fat-binary target lists are untouched (the diff shows only the
  five variants), and tools/test_kernel_registry.py pins the existing ops' picks unchanged (re-ran 24/24).
  Nothing outside models/glimmer links glimmer_linear (grep: the target appears only in the root CMakeLists -
  the parity test's registration - and models/glimmer/CMakeLists.txt:14-22); serve/, engines/, runtime/ and
  the rest of src/ have empty diffs against it.
- **Locks / threads / stdout interleaving:** nothing added. No locks, no threads anywhere in the diff (the
  kernels and the library are single-threaded; the `stream` parameter is passed through uninterpreted); the
  parity test is single-threaded, prints one summary line on stdout and failures on stderr
  (src/kernels/glimmer_linear_parity.cpp:290-291) - no interleaving surface. No nested acquire of anything.
- **Generated file:** serve/qfn_engine.py untouched (not in the diff - no generator run owed). The one
  generated file the diff does touch, include/saguaro/config/kernel_registry_generated.hpp, changed only via
  its source tools/gen_kernel_registry.py: verified both ways - `gen_kernel_registry.py --check` exits 0 (the
  committed header is what the generator gives) and the test's own "committed header == generator output"
  pin passed (24/24).
- **Tests really exercise the change:** yes on every side the plan covers. The parity test holds the shared
  CPU backend against the frozen version entry for entry - all nine entries, all twelve accepted types, the
  rows dimension 1/2/3/16/17 (17 crossing the GPU's <=16-row launch boundary), the fused entries' shared
  buffers, the scale-clamp and butterfly edges (all-zero blocks, 1e30, 1e-30), and the null-weight sandwich
  cases - with memcmp on every output (the house pattern, src/kernels/glimmer_linear_parity.cpp:38-46). The
  family's two modules now run the shared library with every check untouched (diffs are include/using lines
  only) and answer the same figures as GL0.4. The registry edit is pinned by tools/test_kernel_registry.py
  (24/24) and the generated header by the generator check. The GPU backend has no numeric test here (GPU runs
  forbidden by the plan) - the card checks are the manager's and are listed below; C1 is fixed before any of
  them. No test changed from answered to refused; no assertion weakened anywhere.
- **No paths outside the repo, no secrets:** no code hunk contains /opt, /data, /usr/local, /tmp or /home
  (grep over the diff: the only hits are REPORT prose describing the plan-named toolchain commands - the
  accepted pattern - and the deleted old review's text). No credential, token or key. The only absolute paths
  I touched myself are the plan's own toolchain paths for the two compile-only checks.
- **CFG-2 (no SAGUARO_* env knobs):** none added (grep over the diff: zero new getenv / SAGUARO_ in code; the
  report's mentions are the engine's existing dp4a gate, described, not wired).
- **D-043:** the three QFN kernels the plan names exist in this tree and are the engine's as-is
  (engines/qfn/src/prefill/mmq_kq_lib.cu, engines/qfn/src/kernels/cuda/dp4a_mmq.cu,
  engines/qfn/src/kernels/cuda/q8_sm60.cuh); the report read only engines/qfn and the ggml notices - no
  Project Maya / peasantsmith code appears in the diff, and the lifted decodes keep their MIT notice
  (glimmer_linear_body.inc:18). The report's characterizations I spot-checked against the tree: the dp4a
  gate is opt-in and KL-bounded, "it never joins an exact arch-default table", every visible card must be
  sm_6x (engines/qfn/src/kernels/cuda/dp4a_mmq.cu:255-257); the registry already carries the dp4a tile as
  prompt_mma_i8's portable variant with the quoted note (tools/gen_kernel_registry.py:147-148); q8_sm60 is
  native_mmvq's sm_60 Q8_0 decode path, on by default on Pascal (engines/qfn/src/kernels/cuda/native_mmvq.cu:1994,
  2032); the K-quant MMQ runs through the engine's prompt path via the dlopen loader
  (engines/qfn/src/prefill/moe_mmq.cu:371-372,687; mmq_kq_loader.cpp).
- **The plan's item-2 interpretation** ("take QFN's registry kernels as they are where the shape fits"):
  landed as unchanged kernels + registry pointers + the engine's existing as-is use, with no new MMQ code and
  no engine dependency in the GL0 lane - the report documents this reading with its reasons (GL0 is
  "no runtime dependency"; the engine links the shared kernel, not the reverse; the dp4a tile's gate is an
  opt-in knob the family path must not wire). The plan's own deliverable - the per-shape fit assessment in
  the REPORT - is delivered in full (REPORT-gl0-4-shared.md's "MMQ for prompt reads" section: mmq_kq_lib,
  dp4a_mmq, q8_sm60, and the remaining shapes - decode/verify, UD reads, the 27B on T4/gfx1201, where the
  shapes fit today). I record the interpretation here so the manager can ratify or overrule it; it is not a
  silent skip, and the shapes' arithmetic checks out (every Glimmer 30B and 27B dim a multiple of 256; the
  QK_K=256 tiling step and dp4a's shape_ok constraint agree).
- **Commit hygiene:** seven commits, each naming only its own paths (verified per commit with --name-only:
  kernels + CMakeLists, the parity pair, the family switch, C1, the registry pair, the REPORT, the archival
  drop - no strays, no scratch, no __pycache__), plain one-paragraph messages, no Co-Authored-By /
  Claude-Session / Assisted-by trailers (grep: 0). Pushed: HEAD 9c2780230 == origin/saguaro/q1-gl0-4-shared
  == saguaro/saguaro/q1-gl0-4-shared.
- **One CMake target per library, tests in ctest:** the CUDA/HIP source joins maya_kernels
  (CMakeLists.txt:1091), the CPU source maya_kernels_cpu (CMakeLists.txt:2859), the parity test is one target
  in ctest (CMakeLists.txt:3316-3318, links maya_kernels_cpu + maya_warnings, no GPU); the family's
  glimmer_linear is now the INTERFACE target DESIGN-glimmer-shared's mechanics name ("models/glimmer links it
  through its own target, never the reverse" - models/glimmer/CMakeLists.txt:14-22), the family's tests keep
  their ctest registration and their fixture gating.

## Plan conformance

| # | PLAN-gl0-4-shared.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | Move the five rows DESIGN-glimmer-shared.md marks shared - embedding + weightless norm (:27), fused [q, gate, k, v] GEMV/GEMM (:28), fused norm + residual + quantise (:34), SwiGLU (:35), activation quantise (:36) - from models/glimmer/kernels/ into src/kernels/{cpu,cuda}/ | done | e84575e69, b5e2138a6 | include/maya/kernels/glimmer_linear.hpp + glimmer_linear_body.inc + src/kernels/{cpu,cuda}/glimmer_linear.{cpp,cu}; code identical to GL0.4's modulo the namespace / macro / includes / messages / comments (verified by the rename diff); the family links the shared library through its own INTERFACE target and the local copies left; the family's two test modules kept every check and assertion and answer the identical figures (re-ran: 1247/0, 94/0 at 4.55e-07 / 3.29e-07 / 2.96e-02) |
| 1a | ... with registry entries (tools/gen_kernel_registry.py) | done | 469060ff5 | one portable variant per row (embd_norm, qkv_gate, sandwich, swiglu, quantize_q8_1; 16 variants over 10 ops), each naming the kernel and the row's story; committed header is what the generator gives (--check exit 0, test 24/24 re-ran); entries append, the existing ops' picks untouched, fat-binary lists unchanged |
| 1b | ... and parity tests against the current family-local versions (bitwise where the math is the same) | done | 382d211e6 | src/kernels/glimmer_linear_local_ref.hpp verified a faithful freeze of the pre-move sources (274 + 51 + 125 code lines identical, scratch/verify_frozen_ref.py); src/kernels/glimmer_linear_parity.cpp holds the shared CPU backend to it memcmp-style, every entry x 12 types - 151/0 re-ran; registered in ctest (CMakeLists.txt:3316-3318) |
| 2 | MMQ for prompt reads: take QFN's registry kernels (mmq_kq_lib.cu / dp4a_mmq.cu / q8_sm60.cuh - our own code) as they are where the shape fits; say in the REPORT, per shape, where it fits and where it does not; never read or port Project Maya / peasantsmith (D-043) | done | 0460696d9 | the per-shape assessment is in the REPORT (mmq_kq_lib fits the K-quant reads but not Q8_0 / UD IQ4 and is a dlopen runtime library - its as-is use is the engine's prompt path; dp4a_mmq fits every 30B read shape on Pascal, opt-in-gated, already registered as prompt_mma_i8's portable variant; q8_sm60 does not fit the reads - a decode GEMV on packed planes - its as-is use is QFN's sm_60 decode path; the remaining shapes each get their row); the three files exist in-tree and are the engine's as-is (spot-checked above); "as they are" landed as unchanged kernels + registry pointers, no new MMQ code, no engine dependency in the GL0 lane - the reading is documented in the report with its reasons, flagged in my Info for the manager to ratify; D-043 clean (no Maya code read or ported) |
| 3 | Build sm_75 + the HIP syntax check; CPU tests; no card time; named paths, plain messages, no attribution lines; push | done | all | re-ran first-hand: CUDA sm_75 build clean (nvcc 13.1.115, sm_75 SASS + PTX, zero new-file warnings); HIP syntax check 92/92 for gfx1201 (the moved file under the tool's src/ glob); all six CPU modules green with the report's figures; nothing GPU run (CUDA_VISIBLE_DEVICES=""; GPU binaries built not run; no nvidia-smi); seven commits named-path, plain, 0 attribution trailers; pushed (HEAD == both remote refs) |
| note | MANAGER NOTE (12-20): the inherited BLOCKED.md is removed from the branch; carry on | done | 9c2780230 | removed; archived byte-identical at ref/gl0-4-BLOCKED.md, and the old REVIEW-RESULT.md likewise at ref/gl0-4-REVIEW-RESULT.md (both diff-verified) - the manager's ruling on both is on record (the PLAN's note + the commit's subject) |

Every numbered item is done (committed); none is absent or pushed to a later job without a ruling. The two
carried-over questions (the D-043 LICENSES line, the gl0-4 review's N1 q8_1 bit-exactness) stay the manager's
by their own terms, and the report lists them as open questions, not as work skipped here.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this worktree - there is no plans/ directory; the job is a relocation of library code into the shared lane, registry table entries and tests - no runtime/engine/spec surface, no numerics shipped to production, no spec.lock change; the plan's own binding rules - D-043, no GPU / card time, the CUDA sm_75 + gfx1201 toolchain checks, CFG-2, named-path commits with no attribution - were verified directly and are listed above).

## GPU / card work owed to the manager (none run here)

1. **GPU kernel parity on the card**: the shared CUDA / HIP backend (with C1 fixed) against the committed
   goldens (tiny + slice) at the 1e-5 bar - glimmer_linear_fixture_test runs unchanged on the GPU build; the
   l_out seam's pre_w = nullptr no longer derefs null (C1, fixed at cf9c84714, verified above).
2. **The GPU's bitwise parity against the frozen family-local version** - the card-side counterpart of
   glimmer_linear_parity (the same frozen reference the CPU test holds; the GPU backend's blocks and dots).
3. **q8_1 bit-exactness on the card** (the butterfly's real warp behaviour; the gl0-4 review's N1).
4. **The real Q4_K slice's run** - the fixture test takes [model.gguf] [golden.gld] unchanged; the slice
   exists (MANAGER-NOTE.md) but its goldens do not yet (GL0.1's F1: the llama.cpp CPU reference logits + the
   Q4_K dequantizer in gguf.py - the manager's).
5. **The read benchmark** (rows > 16): the portable chunked launches vs QFN's MMQ where the shape fits (the
   dp4a tile on the P40 under its opt-in gate; the engine's mma / WMMA paths on T4 / gfx1201), and qkv_gate
   at the 30B's real row counts (4096 + 4096 + 256 + 256) - the report's per-shape assessment is its input.
6. **embd_norm's host path on the card build** - the gather + weightless RMS-norm and the Q4_K host row
   dequant's cost/benefit at the 30B's vocab.
7. The engine's `kernel_registry_test` in the engine's own build (the coder ran it standalone - green; the
   plan does not name it) and the five new ops' picks on the card classes (all fall to the portable variant
   with one log line, never an abort).

## Process note

REVIEW-RESULT.md is the only file written and committed (named-path `add -f` past the shared gitdir exclude
entry, the house pattern); no code, plan, config, test, fixture or generated file was edited; my builds,
logs and the frozen-reference verification script live under the gitignored scratch/ (scratch/build-review,
scratch/build-cuda-review, scratch/verify_frozen_ref.py, the run logs). No GPU, engine or nvidia-smi run; no
CUDA/HIP binary run (the CUDA build is compile-only; the HIP check is a syntax tool); the only absolute paths
touched are the two toolchain paths the plan names for these checks. Relative paths only; no cd .., no git
stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines; no git add -A. tools/review_lint.py run on this file before committing.