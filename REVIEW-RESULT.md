VERDICT: FIX-FIRST

Merged branch saguaro/q1-gl0-6-tp: this file accumulates the two job reviews the merge brings in - gl0-3a-attn-decode (this branch's own) first, then gl0-4-linear (from saguaro/q1-gl0-4-linear). Each review stands complete below.

# REVIEW-RESULT.md — gl0-3a-attn-decode (job GL0.3a, Muse Glimmer 1.5 30B attention decode)

Read-only review of `git diff ba4dc3f9bb7b83bda264738a753e92c64870262a..HEAD` against PLAN-gl0-3a-attn-decode.md,
REPORT-gl0-3a-attn-decode.md and the binding inputs the plan names (ref/PLAN-glimmer.md §3/§4/§7,
ref/DECISIONS-ken-glimmer.md, DESIGN-glimmer-shared.md). The range carries the previously-reviewed gl0-1 fixtures
(via the merge 687dbb86b, reviewed at ea836c118) plus the four gl0-3a commits (d73208946 shared kernels, 702fc3478
family kernels + the five tests, f5837633b device-build fixes, 0c7225601 REPORT); my conformance analysis is against
the gl0-3a plan. 41 files, +6173/-2.

The delivered code is correct and complete for its scope, with two exceptions. I re-ran the plan's two required build
checks and every plan-named CPU test first-hand and they are all green: the CUDA sm_75 build (maya_kernels +
glimmer_kernels) compiles clean for compute_75, the gfx1201 HIP syntax check is clean over the default src glob and
the family kernel, and the six CPU tests pass (19716 / 7717 / 1049114 / 2137 / 226 / 23 checks, 0 failed). The
verdict is FIX-FIRST on the brief's binding plan-conformance rule: the plan's slice-parity test is a required item
the coder deferred, and — because it needs a Q4_K dequantizer that has not landed, the slice's goldens that do not
exist yet, and a real slice that lives outside this worktree — it is not a defect the coder can fix here; it is
recorded in ./BLOCKED.md so the manager is told at once. Separately, one correctness finding (F2, coder-fixable):
the INT4/INT8 quantise scale floor is 2.72x Meta's spec value and the tests mirror it instead of catching it. No
test changed answered->refused, no assertion weakened, no out-of-repo path or secret in any code hunk, no CFG-2
knob, no Project Maya.

## What I re-ran (CPU-only; no GPU / engine / nvidia-smi; logs + builds under scratch/)

- CUDA sm_75 build (the plan's rule, PLAN:31-33): a fresh build dir configured with
  `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON` (the pinned llama.cpp 3cf03257 reused via MAYA_GGML_DIR, no re-clone): **95/95, no errors**
  — maya_kernels (src/kernels/cuda/glimmer_attn.cu) and glimmer_kernels
  (models/glimmer/kernels/glm_attn.cu) both compile clean for compute_75; the only warnings are pre-existing
  (exl3.cu's kUnion), none name these two kernels.
- HIP syntax check (the plan's rule): `python3 tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml
  .../llama.cpp-3cf03257 --arch gfx1201` — **92 of 92 clean** over the default src glob (which carries the shared
  glimmer_attn.cu); the family glm_attn.cu passed explicitly — **1 of 1 clean**. The tool's additive `-I models`
  (f5837633b) is what lets a models/ kernel resolve its includes; the default glob and nemochonk are untouched.
- The six CPU tests, one at a time, all green (the report's figures exactly): glimmer_attn_parity **19716/0**,
  glm_kv_fmt_test **7717/0**, glm_ring_test **1049114/0**, glm_rows_test **2137/0**, glm_fake_host_test **226/0**,
  glm_attn_ref_test **23/0** (worst rel 4.41e-07 vs the 1e-5 bar). The fixtures for glm_attn_ref_test were
  regenerated with the sanctioned venv python (goldens.py check).
- Generated registry: `python3 tools/gen_kernel_registry.py --check` — **EXIT 0**; the committed
  kernel_registry_generated.hpp + kernel_targets_generated.cmake are exactly what the generator gives (the check
  left both files unmodified).
- No GPU, engine or nvidia-smi: the tests TU-compile the CPU twin and link maya_kernels_cpu; glm_fake_host_test uses
  maya_gpu_fake (the gpu_fake_expert_cache pattern), not a card. Nothing CUDA/HIP was executed.

## Findings by severity

### FIX-FIRST (manager action — see ./BLOCKED.md; not coder-fixable in this worktree)

**F1 — the plan's slice-parity test is deferred (PLAN-gl0-3a-attn-decode.md:22; REPORT deviation 1, REPORT:76-78).**
The plan's Tests require "CPU reference vs gl0-1's goldens on the tiny model and the slice (layers 0-4: 3 local +
the first global)". The tiny-model half is delivered and green (glm_attn_ref_test holds the fused step to gl0-1's
goldens over the tiny trunk's 3 local + 1 global layer). The slice half is deferred. It is blocked three ways, all
outside this worktree: the real 5-layer Q4_K slice (slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf, created by
the manager per MANAGER-NOTE.md:6-7) lives under /opt/llm/models, which a job here may not read; reading a Q4_K
slice needs a Q4_K dequantizer in gguf.py that has not landed (MANAGER-NOTE.md:12-13: "G2 needs a Q4_K dequantizer
in gguf.py first"); and the slice's goldens do not exist yet (they need the llama.cpp CPU reference logits on the
real slice, which MANAGER-NOTE.md:12-13 records as "still owed (the manager's)"). Per the brief's binding rule a
deferred required item is FIX-FIRST whatever the reason. This is the gl0-1 F1 ground continued — gl0-1 fetched the
slice, but the Q4_K dequantizer and the slice goldens that the gl0-3a parity needs are still open. Manager action;
recorded in ./BLOCKED.md.

### Correctness finding (coder-fixable; not a merge blocker on its own, not a BLOCKED item)

**F2 — the INT4/INT8 quantise scale floor is 1.6219910336711967e-07, not Meta's 2^-24 (glm_kv_fmt.hpp:64,
glm_kv_fmt.hpp:105, glimmer_attn.hpp:97).** Meta's QAT spec — the job's listed input — fixes the floor at 2^-24 in
all three formulas (qat_quantization_spec.json:87 weights, :104 activations, :120 kv_cache:
`scale = fp16(max(span / 15.0, 2^-24))` and `... amax / 127.0 ...`), and 2^-24 = 5.9604644775390625e-08. The code's
constant is 2.72x that, and each site's own comment says `// 2^-24`, so the constant contradicts both the spec and
its comment. The format test's "independent transcription" of the formula uses the same constant
(glm_kv_fmt_test.cpp:56,104) and the shared parity reference too (glimmer_attn_parity.cpp:50), so the tests mirror
the bug instead of catching it: the test's dedicated "the scale floor" case (glm_kv_fmt_test.cpp:176, an all-1e-7
group) passes only because both sides clamp to the same wrong value — fp16(1.62e-7) is subnormal mantissa 3
(0x0003, 1.79e-7), not fp16(2^-24) = mantissa 1 (0x0001, 5.96e-8). Runtime impact is negligible: the floor only
engages for span < 2.43e-6 (INT4) / amax < 2.06e-5 (INT8), while the trained model's post-QK-norm K and post-v_proj
V are O(0.01-10) and the tiny fixture is F32, so it never fires in practice. But the quantise formula is this job's
contract ("INT4 and INT8 quantise round-trip vs Meta's formula", PLAN:23), the deviation is undocumented, and the
one test that exists to hold the formula to the spec does not hold the floor. Fix: use 5.9604644775390625e-08 at the
three code sites and correct the test's transcription to the true 2^-24 so the floor is actually verified.

### Info (for the record; nothing to fix)

**I1 — the device RoPE's cosf/sinf vs the CPU twin's f64 cos/sin (REPORT deviation 2).** The CPU twin keeps ref.py's
f64 order and the goldens hold it (glm_attn_ref_test's rope seam, rel 2.01e-07); the device walks the same f32
sequential theta (ts computed once host-side and passed in) but uses cosf/sinf. The per-backend reduction is the
house rule and the 1e-5 bar absorbs it; the report lists the on-card cosf/sinf-vs-f64 check at large theta as a card
obligation. Sound.

**I2 — the TC paths are compile-only here (REPORT deviation 6).** The sm_75 FP16-wmma and gfx11/12 wmma paths compile
(the CUDA + HIP checks) but are not exercised on a CPU-only host; the FP32 warp-shuffle path is the CPU-verified
fallback and what the goldens pin. On-card TC parity is the manager's (listed below). Consistent with the plan's
no-GPU rule.

**I3 — "maya" in the code is Saguaro's own namespace, not the third-party Project Maya D-043 forbids.** The
maya::kernels / maya_kernels / maya_artifact symbols are this tree's own (the gl0-1 review's I3 established this);
grep over the gl0-3a code finds no Project Maya reference. The only third-party input is Meta's QAT spec formula
(Apache-2.0, quoted, not copied) and llama.cpp's published approach (read for design, not lifted). D-043 clean; no
lifted llama.cpp kernel in this job's additive code, so no notice/LICENSES.md line is owed here.

## Checks the brief asks for, with file:line

- **Correctness bugs:** one found (F2, the quantise floor). The rest of the numerics check out: the split-K policy
  (glimmer_splitk.hpp:37-74 — the tiling tiles [0,len) exactly and in order with the tail taking the remainder, the
  partials layout, the sequential in-order merge, the empty-split m=-inf/l=0 inertness) is correct; the ring /
  two-tier view resolution (glm_store.hpp:78-146) is correct (the 1049114-check ring test + the fake-host test
  exercise the 2064 wrap and the one-/two-span equivalence); the RoPE (glm_rope.hpp:31-55) mirrors ref.py's
  f32-sequential theta + f64 cos/sin (golden-verified); the QK-norm and the gate are golden-verified (norm 2.01e-07,
  sig 6.19e-08). The INT4 record layout (80 B at head 128, the plan's 4,160 B/token) and the INT8 layout (130 B,
  the plan's 6,760 B/token) match the plan's byte figures (glm_kv_fmt_test.cpp:133-141).
- **Feature OFF unchanged:** the job is additive. New files (the kernels, the tests) + additive edits to existing
  files: CMakeLists.txt adds glimmer_attn.cu to maya_kernels and glimmer_attn.cpp to maya_kernels_cpu and the
  glimmer subdirectory + test targets (no existing target's source list changes behaviour); the registry variant
  table is purely additive (3 new ops; every existing entry untouched — the kernel_registry_generated.hpp diff);
  hip_syntax_check.py gains `-I models` after include/ (additive, the default glob untouched). The device-fix
  commit's MAYA_HD change is empty in host builds (f16_bits.hpp:28-32: `__host__ __device__` only under
  `__CUDACC__`/`__HIPCC__`), so the CPU side is byte-identical. serve/qfn_engine.py, engines/qfn/serve/ and serve/
  have empty diffs. No existing code path is modified.
- **Locks / threads / stdout interleaving:** none added. The kernels are pure compute called synchronously (no
  locks, no threads); the tests are single-threaded and print one summary line at the end (stdout), CHECK to stderr
  only on failure. No nested acquire, no thread, no interleaving surface.
- **Generated file:** kernel_registry_generated.hpp + kernel_targets_generated.cmake are regenerated via
  tools/gen_kernel_registry.py (`--check` EXIT 0 — the committed files are what the generator gives). serve/qfn_engine.py
  untouched (empty diff) — no generator run owed.
- **Tests really exercise the change:** yes for the delivered scope — the goldens are llama.cpp output (ground
  truth), the CPU twin is held to them (glm_attn_ref_test), the shared decode against a naive reference
  (glimmer_attn_parity), the format against a transcription of Meta's formula (glm_kv_fmt_test — with the F2 caveat
  that its floor transcription mirrors the code's bug, so the floor is not independently verified), and the ring /
  rows / fake-host over the store logic. No test changed from answered to refused; no assertion weakened (all test
  files are pure additions).
- **No paths outside the repo, no secrets:** grep over the changed code hunks (*.cu/*.cuh/*.cpp/*.hpp/*.py/CMake):
  no /data, /opt, /usr/local, /tmp or /home path; no credential/token/key. The toolchain + venv paths appear only in
  the REPORT prose and the build commands, not in committed code.
- **CFG-2 (no SAGUARO_* env knobs):** grep for getenv / SAGUARO_* over the new kernels + tests: none.
- **One CMake target per library, tests in ctest:** glimmer_kernels is one library (models/glimmer/CMakeLists.txt:17,
  the device source under a GPU build, the CPU twin otherwise); the five family tests + glimmer_attn_parity are ctest
  tests (CMakeLists.txt:3321-3328, models/glimmer/CMakeLists.txt:39-87).
- **Commit hygiene:** the four gl0-3a commits (d73208946, 702fc3478, f5837633b, 0c7225601) carry named paths per
  commit, no Co-Authored-By / Claude-Session / Assisted-by trailers, plain (house-style, detailed) messages, not
  pushed.

## Plan conformance

| # | PLAN-gl0-3a-attn-decode.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | QK RMS-norm (head 128) shared kernel (:8) | done | d73208946 | golden-verified (norm 2.01e-07) |
| 2 | RoPE on local layers, NoPE on globals, per-layer flag (:8) | done | 702fc3478 | glm_rope.hpp + the is_local route; golden-verified (rope 2.01e-07) |
| 3 | sigmoid output gate shared kernel (:8) | done | d73208946 | golden-verified (sig 6.19e-08) |
| 4 | Local FP16 ring K/V store, 2048+16, wraps, no growth (:9) | done | 702fc3478 | glm_store.hpp; ring test 1049114/0 |
| 5 | Decode split over 2 K/V heads x 16 Q rows (rows dimension) (:9) | done | 702fc3478 | glm_rows_test 2137/0 |
| 6 | Global INT4 g32 default + INT8 setting, Meta's formula (:10-12) | done | 702fc3478 | glm_kv_fmt.hpp; kv_fmt test 7717/0 — see F2 (floor constant) |
| 7 | Global split-K decode over a VRAM window + host-tier view (:12) | done | 702fc3478 | glm_store.hpp two-tier view; fake-host test 226/0 |
| 8 | Arch paths sm_75/70/61/60 + HIP gfx11/12; shared to src/kernels + registry, family to models/glimmer (:13-14) | done | d73208946, 702fc3478 | TC paths compile-only (I2), FP32 warp CPU-verified |
| 9 | Test: CPU reference vs goldens on the tiny model (:22) | done | 702fc3478 | glm_attn_ref_test 23/0, worst rel 4.41e-07 |
| 10 | Test: CPU reference vs goldens on the slice, layers 0-4 (:22) | missing (deferred to manager) | - | F1 / BLOCKED: needs the Q4_K dequantizer + the slice goldens + slice access, all outside the worktree |
| 11 | Test: fake-backend runs of the CUDA path's host logic (:23) | done | 702fc3478 | glm_fake_host_test 226/0 |
| 12 | Test: ring wrap at 2,064 (:23) | done | 702fc3478 | glm_ring_test 1049114/0 |
| 13 | Test: INT4 + INT8 quantise round-trip vs Meta's formula (:23) | done | 702fc3478 | glm_kv_fmt_test 7717/0 — see F2 (its floor transcription mirrors the code's bug) |
| 14 | Test: rows 1/4/16 per-row K/V views same per-row results (:24) | done | 702fc3478 | glm_rows_test 2137/0 |
| 15 | REPORT: what was built, tests + results, card checks for later (:37) | done | 0c7225601 | present, deviations disclosed |

Binding rules (not numbered items): LICENCE D-043 — compliant (I3; Meta's spec formula quoted, Apache-2.0; no
Project Maya; no lifted llama.cpp kernel in this job's additive code); no GPU runs — compliant (CPU tests + the fake
only; I ran everything CPU-only); CUDA sm_75 build + HIP syntax check "must pass" (:31-33) — **done, verified
first-hand** (95/95 + 92/92 + 1/1; this resolves the gl0-1 F2 ground, which the manager noted binds GL0.3+); one
CMake target per library + tests in ctest — compliant; CFG-2 no SAGUARO_* knobs — compliant; minimal comments — the
comments document the numerics/contracts (house style); commit named paths / no attribution / no push — compliant.

One required item is missing or deferred (row 10, the slice parity), so per the brief the verdict is FIX-FIRST, never
a merge verdict. It is a manager action, recorded in ./BLOCKED.md; it is not a defect in the delivered code. F2 is a
coder-fixable correctness finding (the quantise floor), reported above; it does not change the verdict.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this worktree —
there is no plans/ directory; the job is additive attention-decode kernels, CPU tests and a regenerated registry and
touches no runtime/engine/spec surface; the plan's own binding rules — D-043 LICENCE, CFG-2 no SAGUARO_* knobs,
no-GPU, the CUDA/HIP build, named-path commits — were verified directly and are listed above).

## GPU / out-of-worktree work owed to the manager (none run here)

- The real 5-layer Q4_K slice parity (F1; needs the Q4_K dequantizer in gguf.py, the slice's goldens — the llama.cpp
  CPU reference logits on the real slice — and the slice readable from the worktree).
- The on-card kernel parity against these goldens and the real slice, and the TC paths (sm_75 FP16-wmma, gfx11/12
  wmma) selected by the runtime routing and their bits against the CPU twin (REPORT:96-100) — compile-only here.
- The real geometry's decode (2 K/V heads x 16 Q rows, head 128) and both K/V formats on the card (REPORT:100).
- The long-position RoPE: the on-card cosf/sinf against the f64 reference at large theta (REPORT:102-104).
- The real slice's G2 KL check against the CPU reference, which needs the Q4_K dequantizer (REPORT:101).

## Process note

REVIEW-RESULT.md and BLOCKED.md are the only files written by this review (REVIEW-RESULT.md is named-path `add -f`
past the shared gitdir exclude entry, the house pattern; BLOCKED.md is not excluded). No code, plan, config, test or
fixture was edited. The tree carried the manager's uncommitted BLOCKED.md -> BLOCKED-answered-1219.md rename (their
answer to the gl0-1 review) before and after; I left it untouched and wrote the new gl0-3a BLOCKED.md alongside it.
My build/test runs wrote only under the gitignored scratch/. No GPU, engine or nvidia-smi; no CUDA/HIP binary run;
the only out-of-worktree paths are the two sanctioned toolchains the plan names for the build checks and the
sanctioned venv interpreter. Relative paths only; one stray `cd` into a subshell that failed harmlessly (every
command ran from the worktree root), no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A. tools/review_lint.py run on this file before
committing.
---

# REVIEW-RESULT.md — gl0-4-linear (job GL0.4, Muse Glimmer 1.5 30B, dense linear layers and norms)

Read-only review of the GL0.4 job: `git diff 232accb06..HEAD` (six commits: 77e01528d API + CPU backend,
1f535d154 synthetic test, 9d3b242e8 golden-parity test, 3d0f0316d CUDA / HIP single source + CMake wiring,
b9a062f7c the ggml MIT notice, 7da4acc17 REPORT; 8 files, +1836/-1) against PLAN-gl0-4-linear.md,
REPORT-gl0-4-linear.md, and the binding inputs the plan names (ref/PLAN-glimmer.md §3/§4/§5/§6/§7 - the GL0.4
row and §4's rows 220/221/226/227/228; ref/DECISIONS-ken-glimmer.md, Q4(c)/Q15 binding; DESIGN-glimmer-shared.md).
The brief's range ba4dc3f9b..HEAD also contains GL0.1's four commits; those were reviewed first-hand
(ea836c118's REVIEW-RESULT) and dispositioned by the manager (MANAGER-NOTE.md, 232accb06: the slice made and
verified, N2 checked, CUDA/HIP confirmed N/A for GL0.1) - this review's scope is the GL0.4 job proper.

The delivered code is correct on the CPU backend and complete for the ground it covers: I re-ran every
plan-named test and both toolchain checks first-hand and they are green - ctest glimmer (4/4: glimmer_linear_test
1247 checks 0 failed; glimmer_fixtures; glimmer_ref_test 246 checks 0 failed; glimmer_linear_fixture_test 94
checks 0 failed, worst rel 4.55e-07 on the tiny trunk and 3.29e-07 on the 2-block slice at the 1e-5 bar, the
q8_1 path 2.96e-02 against its 0.1 format bar - the report's figures exactly), the CUDA sm_75 build (fresh
recompile of linear.cu with nvcc 13.1, sm_75 SASS + PTX embedded, library and both tests link clean) and the
HIP syntax check (91 of 91 as the plan names it, 1 of 1 with linear.cu named). No correctness bug on any path
the CPU tests exercise, no weakened test, no out-of-repo path in any code hunk, no secret. The verdict is
FIX-FIRST on the brief's binding plan-conformance rule: two plan-required items are missing or deferred -
"MMQ for reads" (PLAN:9) is deferred by the coder to "a later job" (REPORT:104-110), and the plan's
"shared vs Glimmer-only per DESIGN-glimmer-shared.md" / "shared entries per the note" (PLAN:12,
ref/PLAN-glimmer.md:371) is not followed: the note marks five GL0.4 kernel rows **shared** and its registry
mechanics place shared kernels in src/kernels/ + the variant table, but all five landed family-local under
models/glimmer/kernels/ and the placement is not flagged. Both grounds are scope decisions only the manager
can make - recorded in ./BLOCKED.md so the manager is told at once. Plus one correctness bug the coder CAN
fix (C1: the GPU sandwich kernel dereferences a null weight pointer the CPU backend tolerates and the plan's
own golden-parity test passes), which would crash the manager's first card check.

## What I re-ran (CPU-only tests; the two toolchain checks are compile-only; logs and builds under scratch/)

- `ctest -R glimmer` in scratch/build (CPU build, MAYA_ENABLE_CUDA=OFF, run with CUDA_VISIBLE_DEVICES=""):
  **4/4 passed** - glimmer_linear_test, glimmer_fixtures, glimmer_ref_test, glimmer_linear_fixture_test.
- The three binaries directly: glimmer_linear_test **1247 checks, 0 failed**; glimmer_linear_fixture_test
  **94 checks, 0 failed** (worst rel 4.55e-07 trunk / 3.29e-07 slice at the 1e-5 bar; q8_1 activations
  2.96e-02 at the 0.1 bar); glimmer_ref_test **246 checks, 0 failed, 68 seams** - every figure in
  REPORT-gl0-4-linear.md confirmed exactly.
- **CUDA sm_75 build** (plan-required, ran it myself): deleted scratch/build-cuda's linear.cu.o and rebuilt
  from scratch - `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (13.1.115), `CMAKE_CUDA_ARCHITECTURES=75`,
  flags.make carries `--generate-code=arch=compute_75,code=[compute_75,sm_75]` + PTX; `glimmer_linear`,
  `glimmer_linear_test` and `glimmer_linear_fixture_test` compile and link clean. Compile-only, no GPU run.
- **HIP syntax check** (plan-required, ran it myself): `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  -> **91 of 91 clean for gfx1201**; with `models/glimmer/kernels/linear.cu` named -> **1 of 1 clean**.
  (The tool's default set globs src/ only - tools/hip_syntax_check.py:69 - so the plan's literal command does
  not cover the family source; the coder ran it named too, and I re-ran both. I2.)
- Clean CPU rebuild of linear_cpu.cpp under maya_warnings: no warnings (the commit's "-Wall -Wextra clean"
  claim confirmed).
- No GPU, engine or nvidia-smi anywhere; no CUDA/HIP binary run; the CUDA/HIP work is compile-only per the
  plan's own rule ("No GPU runs... Card checks are the manager's", PLAN:26).

## Findings by severity

### FIX-FIRST grounds (scope decisions - see ./BLOCKED.md; not for the coder to settle alone)

**F1 - "MMQ for reads" (PLAN-gl0-4-linear.md:9) is deferred by the coder (REPORT:104-110).** The plan's job
bullet names it beside the fused qkv GEMV, SwiGLU, o_proj/down and the multi-row verify GEMV - every one of
which was delivered - and the plan's inputs (PLAN:15-16) name QFN's mmq_kq_lib.cu, dp4a_mmq.cu and
q8_sm60.cuh, with PLAN:12 saying "Take QFN's registry kernels as they are where the shape fits" and
ref/PLAN-glimmer.md:221 listing exactly those files as GL0.4's closest code. The coder instead delivered the
API's documented read shape - reads chunk into <=8-row launches with a per-thread dequant
(models/glimmer/kernels/linear.cu:211-213, 227-260) - and deferred MMQ to "a later job", citing
DESIGN-glimmer-shared's shared/registry lane. But the note does not defer it: its registry mechanics bind
this job range ("GL0.3-GL0.10 follow it", DESIGN-glimmer-shared.md:5), and its GL0.4 GEMV/GEMM row
(DESIGN-glimmer-shared.md:28) marks MMQ **shared** - i.e. in scope here, in src/kernels/ per the mechanics.
Nor was the "where the shape fits" question answered either way: no shape-fit assessment of QFN's MMQ tiles
against Glimmer's read shapes (6656/19968 dims, rows up to the context) appears in the report or the code.
The delivered chunked read path is correct and exercised (the fixture test runs it; the card benchmark is
listed, REPORT:132-134) - the gap is the plan's named item plus the undocumented shape-fit call. Manager:
decide whether GL0.4 owes MMQ now (family-local, in src/kernels/ per the note, or ported from QFN under
D-043) or ratify the deferral; the coder cannot make that scope call alone.

**F2 - the note's five shared GL0.4 entries landed family-local (PLAN:12; ref/PLAN-glimmer.md:371 "shared
entries per the note"; DESIGN-glimmer-shared.md:27-28, 34-36; Q15 binding: "what both need goes in the shared
registry, not the family").** DESIGN-glimmer-shared.md marks **shared**: the embedding rows + weightless
RMS-norm (:27), the fused [q, gate, k, v] GEMV/GEMM (:28), the fused norm + residual + quantise (:34),
SwiGLU (:35) and the activation quantise (:36) - each with the parameters its shared entry must take. Its
registry mechanics place a shared kernel "in src/kernels/{cpu,cuda}/ with its parity test beside it (the
glm_*_parity.cpp pattern)" plus a variant-table entry in tools/gen_kernel_registry.py. GL0.4 delivered all
five family-local under models/glimmer/kernels/ (linear.hpp, linear_body.inc, linear_cpu.cpp, linear.cu);
nothing landed in src/kernels/, no registry variant entry, no glm_*-pattern parity test (verified: the GL0.4
diff touches 8 files, all under models/glimmer/ + the REPORT; grep for the five ops in
tools/gen_kernel_registry.py: none), and the report flags only MMQ (F1), not the placement of the five
implemented kernels. Why this is a scope decision and not a clear error: the plan's own job text says "Code
under models/glimmer/" (PLAN:7); the plan names N0's shape as the model, and nemochonk's kernel library is
family-local with the identical structure (models/nemochonk/kernels/gdp.hpp/gdp_body.inc/gdp_cpu.cpp/gdp.cu);
GL0 is "kernels + model math as tested libraries... no runtime dependency" (ref/PLAN-glimmer.md:362) while
the registry mechanics serve the engine's per-card pick; and the note's promotion rule keeps family-local
kernels unregistered "until a second family needs it". Manager: ratify family-local for GL0 with promotion
when the 27B / dense family lands, or require the shared entries in src/kernels/ + registry now. Either way
the coder should not be the one deciding it, and the report should have named it.

### Correctness bug (coder-fixable; rides along with F1/F2)

**C1 - the GPU sandwich kernel dereferences null weights the CPU backend tolerates and the plan's own test
passes (models/glimmer/kernels/linear.cu:185,195 vs linear_cpu.cpp:36; used at
models/glimmer/tests/linear_fixture_test.cpp:138).** The CPU backend's norm_row treats a null weight as
1.0 (`w ? w[i] : 1.0f`, linear_cpu.cpp:36) and the GPU's rms_norm_kernel does the same (linear.cu:162), but
sandwich_kernel reads `post_w[i]` (linear.cu:185) and `pre_w[i]` (linear.cu:195) unconditionally. The
golden-parity test itself calls sandwich with `pre_w = nullptr` for the l_out seam
(linear_fixture_test.cpp:138) - well-defined on CPU (a weightless pre-norm into a discard buffer), a device
null-pointer dereference on CUDA/HIP. Consequence: the manager's card check #1 (REPORT:117-123, "Run
linear.cu's backend on the card against the committed goldens") - however it drives the fixture test - hits
this at layer 0's l_out before proving anything. Not observable in any CPU test (all green here; the CPU
backend is what every test in this job runs, per the plan's CPU-only rule); GPU runs are the manager's.
Fix: guard post_w/pre_w in sandwich_kernel as rms_norm_kernel guards w (or pass a ones vector in the test);
either way the two backends must agree on the null-weight semantics the CPU backend documents by behaviour.

### Nits (no action required to merge once F1/F2 are dispositioned and C1 is fixed)

**N1 - the q8_1 "bit for bit" claim against llama.cpp's quantize_q8_1 is unverifiable in this worktree
(linear.hpp:106-110, linear_body.inc:63-79).** The pinned llama.cpp 3cf03257 lives outside the worktree, and
the committed goldens pin the F32 path only (the tiny GGUFs are F32 - linear_fixture_test.cpp:4-5 says so);
the q8_1 pass is checked at the format's own 0.1 bar (worst 2.96e-02, re-ran green), which proves the
quantised path lands near the golden, not bit-exactness. The report lists card-side bit-exactness as a
manager check (REPORT:125-128) - fine as listed; noted so the claim is not read as verified here. The
butterfly's add order (16, 8, 4, 2, 1 over the ORIGINAL floats, linear_body.inc:50-61) is at least the
documented llama.cpp warp pattern and is reproduced identically on both backends.

**N2 - the plan's D-043 line wants "a lifted llama.cpp kernel keeps its notice + a LICENSES.md line"
(PLAN:24-25).** The notice is carried outright (linear_body.inc:10-13: ggml-quants.c at 3cf03257, "MIT
License, Copyright (c) 2023-2026 The ggml authors", in dequant_bf16.cu:1-3's form - verified). There is no
LICENSES.md in the tree and LICENSES/THIRD-PARTY carries no ggml/llama.cpp entry for ANY existing
transcription (verified: its only entries are Strata and Project Maya - Ken's own repo, not D-043's
mw00/project-maya), so the in-file notice is the tree's actual convention; the coder followed it and flagged
the question for the reviewer (REPORT:96-103). Manager: ratify the convention or want a THIRD-PARTY line
(a root-file edit outside this job's paths either way).

**N3 - "minimal comments" (PLAN:30):** the delivered files carry long header comments - matching the house
convention (every nemochonk/qfn kernel file reads the same way). Noted, not an action.

### Info (for the record; nothing to fix)

**I1 - the brief's range vs the job's base.** ba4dc3f9b..HEAD contains GL0.1's four commits (reviewed at
ea836c118, dispositioned at 232accb06 + MANAGER-NOTE.md); the GL0.4 job's own diff is 232accb06..HEAD. The
GL0.1 files in the range (tools/glimmer/*, models/glimmer/ref/fixture.hpp, ref_fixture_test.cpp, the
fixtures) are untouched by GL0.4 (verified in the diff).

**I2 - the HIP syntax check tool globs src/ only (tools/hip_syntax_check.py:69), so the plan's literal
command never compiles models/glimmer/kernels/linear.cu.** The coder ran it named as well (1 of 1; I re-ran
both). A follow-up should have the tool (or the plan's command) cover models/ once families ship GPU sources;
not this job's.

**I3 - "the UD types the loader accepts" (PLAN:9) is undefined until GL0.2's loader exists.** The library
accepts a 12-type superset (linear.hpp:41-54: F32, F16, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL,
IQ4_XS, Q2_0 - the K-quant family plus the IQ4 UD types plus Q2_0), every one exercised (linear_test.cpp:39,
278-302, 405-431). Fine for bring-up; GL0.2 should pin the accepted set against what the loader actually
emits.

**I4 - qkv_gate's fusion is API-level + one quantise, not one fused GEMV kernel** (linear_cpu.cpp:97-106,
linear.cu:265-274: quantize once into xq, then four gemv_q launches over that one buffer). The plan's "fused
[q, gate, k, v] GEMV a layer" is delivered at the API level with the note's entry shape -
(in, rows_q, rows_gate, rows_k, rows_v), weight type, rows (linear.hpp:127-130 matches
DESIGN-glimmer-shared.md:28's parameters) - and the fused-vs-composition bitwise check holds
(linear_test.cpp:354-365, memcmp on all four outputs plus xq). A single-kernel fusion over all four weight
sets is an optimisation; the card benchmark (REPORT:132-134) should measure whether it pays.

## Checks the brief asks for, with file:line

- **Correctness bugs:** one - C1 (GPU sandwich null-weight deref). Everything the CPU tests exercise is
  correct: the decodes in linear_body.inc are held block-for-block against include/maya/artifact/dequant.hpp
  on random bytes for all ten quantised types, NaN scales included (linear_test.cpp:139-158 - the check that
  makes the transcription trustworthy); the q8_1 scale/codes/sum against an independent recomputation plus
  the round trip (linear_test.cpp:162-204); every type through synthetic tensors in both activation forms
  against maya's decode dotted in double (linear_test.cpp:278-302); the GPU backend runs the same per-element
  body (linear_body.inc's GL_DEVICE, linear.cu:64-110) with the same element-order double accumulation, so a
  GEMV is bit-identical across backends by construction (the norms' reduction add order differs, documented
  at linear.hpp:28-31 and measured on the card per REPORT:117-123). The golden seams (embd_norm, per-layer
  attn_norm/gate/o/post/ffn chain, l_out) are held to llama.cpp's own committed output at 1e-5 on the tiny
  model AND the 2-block slice (linear_fixture_test.cpp:88-141) - the ground truth is GL0.1's llama.cpp 3cf03257
  goldens, not this library's own arithmetic.
- **Feature OFF unchanged:** purely additive. The only pre-existing file touched is models/glimmer/CMakeLists.txt
  (a GL0.1 file): the diff adds the glimmer_linear target + two tests and rewords one "not registered" warning
  (models/glimmer/CMakeLists.txt:7-59); no existing target's sources, flags or links change. Nothing outside
  models/glimmer links glimmer_linear (grep: the target name appears only in its own CMakeLists). serve/,
  engines/, src/, tools/ have empty diffs. The CPU build's non-glimmer targets are untouched.
- **Locks / threads / stdout interleaving:** none added. The library is single-threaded, no locks (the
  `stream` parameter is passed through uninterpreted, linear_cpu.cpp:43, linear.cu:224); the tests are
  single-threaded and print one summary line at the end (linear_test.cpp:441, linear_fixture_test.cpp:185);
  failures go to stderr. No nested acquire, no thread, no interleaving surface.
- **Generated file:** serve/qfn_engine.py untouched (empty diff in both ranges) - no generator run owed.
- **Tests really exercise the change:** yes on the CPU backend - the decodes are checked against an
  independent decoder (maya's, itself the tree's ggml transcription), the fused entries bitwise against their
  compositions, the rows dimension 1-vs-16 row by row on both activation forms, and the whole layer chain
  against llama.cpp's committed goldens on two models. The GPU backend has NO numeric test anywhere (no GPU
  allowed here) - the card checks are the manager's (REPORT:115-137) and would crash at C1 if run as-is;
  fix C1 first. No test changed from answered to refused; no assertion weakened (both test files are pure
  additions).
- **No paths outside the repo, no secrets:** no code hunk contains /opt, /data, /usr/local, /tmp or /home
  (grep over the diff: the only hits are REPORT prose describing the toolchain commands and the manager's
  slice path - the GL0.1 review's accepted pattern). No credential, token or key anywhere in the diff.
- **CFG-2 (no SAGUARO_* env knobs):** grep for SAGUARO_/getenv/environ over models/glimmer: zero hits.
- **One CMake target per library, tests in ctest:** glimmer_linear is one target picking linear_cpu.cpp or
  linear.cu per build (models/glimmer/CMakeLists.txt:14-18); glimmer_linear_test always, glimmer_linear_fixture_test
  behind glimmer_fixtures, both in ctest (models/glimmer/CMakeLists.txt:30-59). The HIP branch names its own
  language + maya_hip_runtime (nemochonk's pattern, models/nemochonk/CMakeLists.txt:20-24).
- **Commit hygiene:** six commits, named paths only (verified per commit with --name-only: kernels, tests,
  CMakeLists, REPORT - no strays, no __pycache__, no scratch), plain one-paragraph messages, no
  Co-Authored-By / Claude-Session / Assisted-by trailers (grep: 0), no push (branch saguaro/q1-gl0-4-linear,
  no upstream tracking shown).

## Plan conformance

| # | PLAN-gl0-4-linear.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | Fused [q, gate, k, v] GEMV a layer (4096 + 4096 + 256 + 256 rows) (:8-9) | done | 77e01528d | qkv_gate (linear.hpp:127-130): one quantise, four projections; bitwise vs composition (linear_test.cpp:354-365); API-level fusion, I4 |
| 2 | SwiGLU 6656 -> 19,968 (:9) | done | 77e01528d | swiglu (linear.hpp:134-135); run per layer against the goldens (linear_fixture_test.cpp:124-129) |
| 3 | o_proj, down (:9) | done | 77e01528d | gemv/gemv_q; attn_output + ffn_down seams green at 1e-5 on tiny + slice |
| 4 | Multi-row GEMV for verify (1-16 rows) (:9) | done | 77e01528d | rows 1..16; GPU one launch <=16 rows, reads chunk <=8 (linear.cu:211-213); 1-vs-16 row by row, both paths (linear_test.cpp:305-337) |
| 5 | MMQ for reads (:9) | missing (deferred) | - | F1 / BLOCKED: deferred to "a later job" (REPORT:104-110); no shape-fit assessment of QFN's mmq_kq_lib.cu / dp4a_mmq.cu / q8_sm60.cuh (PLAN:12,15-16; ref/PLAN-glimmer.md:221) |
| 6 | Q4_K, Q6_K, Q8_0 and the UD types the loader accepts (:9) | done | 77e01528d | 12 types (linear.hpp:41-54), all exercised; "the loader accepts" undefined until GL0.2 (I3) |
| 7 | Embedding: Q4_K row dequant on the host + weightless RMS-norm fused into layer 0's input (:10-11) | done | 77e01528d | embd_norm on both backends, host dequant by design (linear_cpu.cpp:143-155, linear.cu:311-327); embd_norm seam green |
| 8 | Sandwich norms (post eps 1e-8) + residual + next pre-norm + q8_1 quantise fused (:10-11) | done | 77e01528d | sandwich (linear.hpp:149-151); post_eps 1e-8 used (linear_fixture_test.cpp:85); C1 is the GPU-side bug in it |
| 9 | Take QFN's registry kernels as they are where the shape fits (:12) | missing | - | F1/F2 / BLOCKED: decodes transcribed from ggml-quants.c instead (justified for the CPU backend, but no shape-fit assessment documented for the QFN MMQ/mmvq kernels) |
| 10 | Shared vs Glimmer-only per DESIGN-glimmer-shared.md (:12) | missing | - | F2 / BLOCKED: the note's five shared GL0.4 rows (DESIGN-glimmer-shared.md:27-28,34-36) landed family-local; no src/kernels/ entries, no registry variant entries, placement not flagged |
| 11 | Inputs (licences): our QFN natives + llama.cpp (MIT) ggml-quants/muse-glimmer + goldens from gl0-1 (:14-16) | done | 77e01528d, b9a062f7c | MIT notice in linear_body.inc:10-13 (dequant_bf16.cu's form); gl0-1's goldens are the fixture test's ground truth; LICENSES-line question -> N2 |
| 12 | CPU reference vs goldens per layer (tiny + slice) (:19) | done | 9d3b242e8 | 94 checks, worst 4.55e-07 / 3.29e-07 at 1e-5; re-ran green first-hand |
| 13 | Fused vs unfused bitwise on the CPU reference (:19) | done | 1f535d154 | memcmp: qkv_gate vs quantise-once + 4 gemv_q, swiglu vs silu_mul + quantise, sandwich vs the norm/residual/norm/quantise composition (linear_test.cpp:354-401) |
| 14 | rows 1 / 2 / 16 equal row by row (:20) | done | 1f535d154 | 16-row call vs one-row-at-a-time for all 16 rows, both activation forms, plus the q8_1 block-never-spans-rows memcmp (linear_test.cpp:305-337) |
| 15 | Every accepted quant type through a synthetic tensor (:20) | done | 1f535d154 | all 12 types, gemv and gemv_q, against maya's decode dotted in double (linear_test.cpp:278-302) |

Binding rules (not numbered items): D-043 LICENCE - done, notice carried, the LICENSES-line question flagged
(N2); no GPU runs / card time / engine runs - done (verified: everything I ran is CPU or compile-only);
CUDA sm_75 build + gfx1201 HIP syntax check "must pass" (:27-29) - **done, re-run first-hand by me** (both
green; the coder did not defer them this time); one CMake target per library + tests in ctest (:30) - done;
CFG-2 no SAGUARO_* knobs (:30) - done (zero hits); minimal comments (:30) - done per house style (N3);
named-path commits, no attribution, no push (:31) - done (verified per commit).

Two required items are missing (rows 5, and 9-10 as one ground), so per the brief the verdict is FIX-FIRST,
never a merge verdict. Both grounds are scope decisions recorded in ./BLOCKED.md; neither is a defect in the
delivered CPU code, and C1 (the GPU null-weight deref) is coder-fixable and must go in before any card run.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this
worktree - there is no plans/ directory; the job is additive family library code under models/glimmer/, a CPU
reference backend, two ctest modules and CMake wiring - no runtime/engine/spec surface, no numerics shipped to
production, no spec.lock change; the plan's own binding rules - D-043 LICENCE, CFG-2, no-GPU, the CUDA/HIP
toolchain checks, named-path commits - were verified directly and are listed above).

## GPU / card work owed to the manager (none run here)

1. **Fix C1 first**, then the card runs: glimmer_linear_test + glimmer_linear_fixture_test on the CUDA sm_75
   / gfx1201 builds; GPU kernel parity against the committed goldens (tiny + slice) at the 1e-5 bar
   (REPORT:117-123).
2. **q8_1 bit-exactness on the card** - the quantise blocks' bits vs the CPU backend's (REPORT:125-128; N1:
   unverifiable off-card, the goldens pin the F32 path only).
3. **The real Q4_K slice's run** - glimmer_linear_fixture_test takes [model.gguf] [golden.gld] and runs
   unchanged (linear_fixture_test.cpp:145-153); the slice exists (MANAGER-NOTE.md: slices/...-5layers.gguf,
   73 tensors sha256-verified) but its goldens do not yet - the llama.cpp CPU reference logits on the slice
   and the Q4_K dequantizer in gguf.py are still owed (MANAGER-NOTE.md; GL0.1's REPORT).
4. **The read path and the eventual MMQ** - benchmark rows > 16 (the <=8-row chunked launches, and MMQ if
   F1's decision lands it here or in the shared lane), and qkv_gate at the 30B's real row counts
   (4096 + 4096 + 256 + 256).
5. **embd_norm's host path on the card build** - the gather + weightless RMS-norm and the Q4_K host row
   dequant's cost/benefit at the 30B's vocab (REPORT:135-137).

## Process note

REVIEW-RESULT.md and BLOCKED.md are the only files written by this review (REVIEW-RESULT.md named-path
`add -f` past the shared gitdir exclude entry, the house pattern; BLOCKED.md likewise). No code, plan, config,
test or fixture was edited; the tree was clean before and after apart from the manager's own pending BLOCKED.md
deletion + BLOCKED-answered-1219.md (left untouched); my builds and test output live under the gitignored
scratch/ (scratch/build, scratch/build-cuda, scratch/review-gl04/). No GPU, engine or nvidia-smi; no CUDA/HIP
binary run (the CUDA build is compile-only; the HIP check is a syntax tool); no path outside the worktree read,
listed or written except the two toolchain paths the plan itself names for the CUDA/HIP checks and the
sanctioned venv interpreter (which I did not need); relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no
git add -A. tools/review_lint.py run on this file before committing.