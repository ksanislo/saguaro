VERDICT: FIX-FIRST

# REVIEW-RESULT.md — gl0-1-fixtures (job GL0.1, Muse Glimmer 1.5 30B reference + fixtures)

Read-only review of `git diff ba4dc3f9bb7b83bda264738a753e92c64870262a..HEAD` (four commits: 3bcad4756 tools +
fixtures, 637fb7113 models/glimmer + ctest, f51dc266c DESIGN-glimmer-shared.md, f4656fae8 REPORT) against
PLAN-gl0-1-fixtures.md, REPORT-gl0-1-fixtures.md, and the binding inputs the plan names (ref/PLAN-glimmer.md §3/§4/§7,
ref/DECISIONS-ken-glimmer.md). 17 files, +2123/-0, all additive.

The delivered code is correct and complete for the ground it covers: I re-ran every plan-named test first-hand,
CPU-only, and they pass (12/12 unittest; ctest glimmer_fixtures + glimmer_ref_test, 246 checks 0 failed, 68 seams).
The goldens run in the right direction - llama.cpp 3cf03257 on the CPU is the ground truth and tools/glimmer/ref.py
(the numpy transcription the GL0 kernels will be checked against) is held to it at all 68 seams (worst rel 9.26e-07,
bar 1e-5), and the C++ test independently recomputes the head, the embedding norm and block 0's Q path straight from
the GGUF weights. The verdict is FIX-FIRST on the brief's binding plan-conformance rule alone: two items the PLAN
requires are deferred by the coder to the manager, and - because both live outside this worktree - neither is a defect
the coder can fix here. Both are recorded in ./BLOCKED.md so the manager is told at once. No correctness bug, no
weakened test, no out-of-repo path in any code hunk, no secret.

## What I re-ran (CPU-only, one at a time, logs under scratch/review-gl01/)

- `tools/glimmer/test_fixtures.py` (the plan's "pytest tools/glimmer"; unittest, the venv has no pytest): **12/12 OK,
  0 skips** - the two llama.cpp tests ran (the CPU build is present), so the round-trip-through-the-loader and
  bit-equal-reproducibility checks really exercised. Ran with `CUDA_VISIBLE_DEVICES=""` and `TMPDIR` under scratch/.
- `ctest -R glimmer_fixtures` (goldens.py check): **Passed** - regenerates both tiny GGUFs, verifies the manifest
  sha256s, writes the 2-block slice, and holds ref.py to the committed llama.cpp seams at every seam.
- `ctest -R glimmer_ref_test` + the binary directly: **Passed, 246 checks 0 failed, 68 seams** (head rel 1.18e-07,
  embd rel 7.05e-08, block-0 attn_q + QK-norm rel 1.34e-07 - the report's figures exactly). `ninja glimmer_ref_test`
  reported "no work to do", so the binary reflects HEAD.
- No GPU, engine or nvidia-smi: the llama.cpp build is CPU-only (scratch/llama-build/CMakeCache.txt `GGML_CUDA:BOOL=OFF`),
  the llama_ref binary links no CUDA/HIP library (ldd), and it sets `n_gpu_layers = 0` (tools/glimmer/llama_ref.cpp:141).

## Findings by severity

### FIX-FIRST (manager action - see ./BLOCKED.md; not coder-fixable in this worktree)

**F1 - the real-weight slice is not fetched; the plan's slice item is deferred (REPORT:70-75).** PLAN-gl0-1-fixtures.md:12-15
requires fetching only the needed tensors' byte ranges (HTTP Range) of Meta's Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf and
the drafter, writing a truncated 5-layer GGUF, and placing it under `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/`
(NVMe), goldens beside them. The coder delivered the slice tool (tools/glimmer/goldens.py:212-237 `slice_model`, bytes
copied untouched, per-layer arrays subsetted, block_count rewritten) and exercised it on the tiny model (sha256-per-tensor
in test_fixtures.py:142-144, memcmp in ref_fixture_test.cpp:136-143), but did not fetch the real slice: the destination
is outside this worktree and the fetch needs HTTP-Range access to Meta's repo. The coder cannot write there under this
job's constraints. Manager: either sanction the out-of-worktree fetch or run it. (The tool is ready; see N2 for one
latent risk in it before the real run.)

**F2 - the CUDA sm_75 build and the gfx1201 HIP syntax check are deferred (REPORT:76-78).** PLAN-gl0-1-fixtures.md:38-40
lists both under "Rules that bind this job" ("must pass"). The coder ran neither: the toolchain paths
(`/usr/local/cuda-13.1/bin/nvcc`, `/data/llm/toolchains/...`) are outside this worktree, and - as the coder correctly
notes - GL0.1 ships no GPU sources, so there is nothing for either check to compile in this job; they bind the GL0.3+
kernel jobs. Per the brief's binding rule a deferred required item is FIX-FIRST whatever the reason, and the p4-unit-13
precedent reached the same verdict on the same ground. This is a manager call: confirm both are N/A for GL0.1 (no GPU
source in the diff - verified: the 17 files are Python/C++ host code, CMake, fixtures and two markdown notes) or run
them for a baseline. Manager action.

### Nits (no action required to merge once F1/F2 are dispositioned)

**N1 - unittest, not pytest (REPORT:69).** The plan names "pytest tools/glimmer"; the sanctioned venv
(`/opt/llm/saguaro/.venv/bin/python`) has no pytest (verified: ImportError) but does have numpy 2.5.3. The 12 checks
are the plan's (loader round-trip, bit-equal reproducibility, slice bytes, golden bars) and all pass. A runner-name
deviation forced by the environment, not a weakened test.

**N2 - `slice_model`'s per-layer-array subsetting is a length heuristic (tools/glimmer/goldens.py:225-226).** It subsets
any metadata array whose length equals the source `block_count`. For the tiny model the only such array is
`attention.sliding_window_pattern`, so it is correct there (and tested). Before the manager runs it on the real 30B
(52 layers), confirm no non-per-layer metadata array in the real header happens to have length 52 - the header is
outside this worktree so I could not check it. Low risk; flagged so the real-slice run does not trip on it silently.

### Info (for the record; nothing to fix)

**I1 - the plan's two writer statements are in tension; the coder's resolution is sound.** PLAN:8 says tools/glimmer is
"modelled on tools/nemochonk: tiny.py, gguf.py, ..." while PLAN:9-10 says the tiny GGUFs are "written with
tools/gguf_writer.py". `tools/gguf_writer.py`'s `add_f32` (tools/gguf_writer.py:107-109) writes the numpy shape as-is
(`list(a.shape)`) and offers no explicit-shape F32 path, whereas llama.cpp's loaders want dim 0 to vary fastest (the
reversal); the nemochonk-pattern `gguf.Writer.add_tensor` takes an explicit shape (used at tools/glimmer/tiny.py:126,
`list(reversed(shape))`). So gguf_writer.py cannot produce a loader-acceptable F32 tensor as-is. The coder used the
nemochonk gguf.py the plan itself names as the model, and proved it end-to-end (llama.cpp loads both tiny files; 68
seams agree at <= 9.3e-07). Justified deviation, not a conformance miss.

**I2 - the plan's "LICENSES.md line" rule is vacuous for GL0.1.** There is no LICENSES.md in this tree (nemochonk set
no line either), and GL0.1 lifts no kernel - only a CPU reference driver. tools/glimmer/llama_ref.cpp:1 carries the
MIT/llama.cpp notice in its header, matching tools/nemochonk/llama_ref.cpp:1-3. The rule ("a lifted llama.cpp kernel
keeps its notice + a LICENSES.md line") bites at GL0.3+, not here.

**I3 - `maya_artifact` is this project's own library, not the third-party "Project Maya" D-043 forbids.**
models/glimmer/ref/fixture.hpp:9 includes `maya/artifact/gguf_reader.hpp`, which exists at the base commit
(include/maya/artifact/gguf_reader.hpp) and is the INTERFACE target `maya_artifact` defined at CMakeLists.txt:334
("no CUDA dependency"). It is "our tree" under D-043. The coder neither read nor copied Project Maya (Meta's
muse-inference); the only third-party math is the llama.cpp (MIT) graph transcribed into ref.py / llama_ref.cpp.

**I4 - the 27B shape came from the recorded header read, not the file (REPORT:80-81, DESIGN-glimmer-shared.md:6-8).**
The Qwen3.8-27B GGUF is under /opt/llm/models (outside this worktree), so DESIGN-glimmer-shared.md uses the header read
r2 recorded in ref/PLAN-glimmer.md §7 plus src/models/qwen35.cpp. The shape data the Q15 note needs is therefore
present and cited; the deviation is forced by the worktree boundary and disclosed.

## Checks the brief asks for, with file:line

- **Correctness bugs:** none found. ref.py's RoPE (tools/glimmer/ref.py:69-86), GQA causal + SWA mask
  (tools/glimmer/ref.py:110-121), sandwich post-norms and softcap head (tools/glimmer/ref.py:144-171) are validated
  against llama.cpp at 68 seams; the rel metric matches between Python (goldens.py:107-114, called as rel(ref, llama)
  at :132) and C++ (fixture.hpp:161-174, diff(got=ref, want=llama) at ref_fixture_test.cpp:29). The head-chain capture
  workaround (llama_ref.cpp:64-98) is confirmed by the self-consistency test (test_fixtures.py:193-205) and the C++
  seams.
- **Feature OFF unchanged:** the job is purely additive. The only pre-existing file touched is CMakeLists.txt (+2 lines,
  CMakeLists.txt:3354-3355, `add_subdirectory(models/glimmer)` after nemochonk, additive, no existing target changed);
  the glimmer tests are gated behind MAYA_BUILD_TESTS (models/glimmer/CMakeLists.txt:7). serve/qfn_engine.py,
  engines/qfn/serve/ and serve/ have empty diffs. No existing code path is modified.
- **Locks / threads / stdout interleaving:** none added. llama_ref.cpp is single-threaded (threads=1 default, one
  decode), no locks; goldens.py drives it via sequential subprocess; the C++ test prints once at the end (stdout) and
  CHECK prints to stderr only on failure. No nested acquire, no thread, no interleaving surface.
- **Generated file:** serve/qfn_engine.py untouched (empty diff) - no generator run owed.
- **Tests really exercise the change:** yes - the goldens are llama.cpp output (ground truth), ref.py is checked to it,
  and the C++ test recomputes head/embd/Q from the GGUF independently (ref_fixture_test.cpp:102-123). No test changed
  from answered to refused; no assertion weakened (all test files are pure additions).
- **No paths outside the repo, no secrets:** the added code lines contain no `/opt`, `/data`, `/usr/local`, `/tmp` or
  `/home` path (grep over the diff: zero hits); the /opt/llm references appear only in REPORT/DESIGN prose describing
  the manager's task. No credential, token or key in the diff or the fixtures (the GGUFs are tiny synthetic weights).
- **CFG-2 (no SAGUARO_* env knobs):** the only environment touch in the new code is
  `os.environ.setdefault("OMP_NUM_THREADS", ...)` (tools/glimmer/goldens.py:286) - a determinism setting, not a
  SAGUARO_* knob. grep for SAGUARO_/getenv/environ over tools/glimmer + models/glimmer: only that line.
- **One CMake target per library, tests in ctest:** glimmer_ref is an INTERFACE target (models/glimmer/CMakeLists.txt:2),
  the two checks are ctest tests with a fixtures setup/required pair (models/glimmer/CMakeLists.txt:12-19).
- **Commit hygiene:** four commits, named paths only (verified per commit: 3bcad4756 tools+fixtures, 637fb7113
  CMakeLists+models/glimmer, f51dc266c DESIGN, f4656fae8 REPORT), no `git add -A` strays (no __pycache__, no scratch),
  no Co-Authored-By / Claude-Session / Assisted-by trailers, no upstream configured (not pushed).

## Plan conformance

| # | PLAN-gl0-1-fixtures.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | tools/glimmer/: tiny muse-glimmer GGUF (4 layers = 3 local + 1 global, real hparam keys) + tiny dflash GGUF + goldens (logits + per-layer intermediates: QK-norm, attention, gate, post-norms, FFN, head before/after softcap) from llama.cpp's CPU backend (:8-11) | done | 3bcad4756 | 68 seams, worst rel 9.26e-07 vs the 1e-5 bar; writer deviation disclosed + justified (I1) |
| 2 | Real-weight slices: HTTP-Range fetch of Meta's Q4_K GGUF + drafter, truncated 5-layer GGUF, placed under /opt/llm/models/... (NVMe), goldens beside them not in git (:12-15) | missing (deferred to manager) | - | F1 / BLOCKED: destination + fetch are outside the worktree; the slice tool is delivered and exercised on the tiny model |
| 3 | models/glimmer/ CMake skeleton + ref/fixture.hpp (C++ golden reader) + a ctest (:16) | done | 637fb7113 | glimmer_fixtures + glimmer_ref_test, 246 checks 0 failed, re-run green |
| 4 | DESIGN-glimmer-shared.md (Q15, <= 2 pages): per GL0 kernel shared (src/kernels + registry) vs models/glimmer-only, against Qwen3.8-27B's shape, with the shared entry's parameters (:17-21) | done | f51dc266c | 65 lines; 27B shape via the recorded header read r2 + qwen35.cpp (I4) |
| 5 | pytest tools/glimmer: tiny GGUF round-trips through llama.cpp's loader; goldens reproducible twice, bit-equal (:29) | done (unittest) | 3bcad4756 | 12/12 OK; unittest not pytest - the venv has no pytest (N1) |
| 6 | ctest: the fixture reader loads every golden; the slice GGUF's tensor table matches the original's bytes (sha256 per tensor) (:30-31) | done | 637fb7113 | glimmer_ref_test loads all 68 seams + slice memcmp; sha256-per-tensor in test_fixtures.py:142-144 |

Binding rules (not numbered items): D-043 LICENCE - compliant (I3, I2); no GPU runs - compliant (CPU-only build,
verified, and I ran everything CPU-only); CUDA sm_75 build + HIP syntax check "must pass" (:38-40) - **F2 / BLOCKED**
(deferred to manager; toolchain outside the worktree, no GPU source in GL0.1); CFG-2 no SAGUARO_* knobs + one CMake
target per library + minimal comments - compliant; commit named paths only / no attribution / no push - compliant.

Two required items are missing or deferred (rows 2, and the CUDA/HIP rule), so per the brief the verdict is FIX-FIRST,
never a merge verdict. Both are manager actions, recorded in ./BLOCKED.md; neither is a defect in the delivered code.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this worktree -
there is no plans/ directory; the job is additive fixtures, a CPU reference and a design note and touches no
runtime/engine/spec surface, no numerics shipped to production, no kernel, no spec.lock; the plan's own binding rules
- D-043 LICENCE, CFG-2 no SAGUARO_* knobs, no-GPU, named-path commits - were verified directly and are listed above).

## GPU / out-of-worktree work owed to the manager (none run here)

- The real-weight slice fetch + the G2 KL check against the CPU reference (F1; needs the Q4_K dequantizer in gguf.py
  before `goldens.py run --ref`, which the report flags - a real Q4_K slice is llama-only until then).
- The CUDA sm_75 build (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) and the gfx1201 HIP syntax check
  (tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201), once the
  family's GPU sources exist (GL0.3+), or confirmed N/A for GL0.1 (F2).
- The GL0 kernel parity on the card against these goldens, and the llama.cpp reference logits on mangonel's CPU for the
  real slice (REPORT:83-94) - card checks, the manager's per the plan's own rule.

## Process note

REVIEW-RESULT.md and BLOCKED.md are the only files written by this review (REVIEW-RESULT.md is named-path `add -f`
past the shared gitdir exclude entry, the house pattern; BLOCKED.md is not excluded). No code, plan, config, test or
fixture was edited; the tree was clean before and after (my test runs wrote only under the gitignored scratch/). No
GPU, engine or nvidia-smi; no CUDA/HIP binary run; no path outside the worktree read, listed or written (the one
out-of-worktree path is the sanctioned venv interpreter); relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A.
tools/review_lint.py run on this file before committing.