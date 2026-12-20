VERDICT: FIX-FIRST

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