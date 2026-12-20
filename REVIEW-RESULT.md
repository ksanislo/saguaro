VERDICT: FIX-FIRST

# REVIEW-RESULT - gl0-7-dflash2 (Muse Glimmer 1.5 30B, the DFlash-2 drafter)

Reviewed `git diff 362b6fe543d4f2b07461ceed817f1c3b35e62dae..HEAD` (7 commits, 1ee90deae..b80b3aea2,
17 files, +3689/-334: the GL0.7 API in dflash2.hpp, the one body both backends run in
dflash2_body.inc, the CPU reference backend, the CUDA / HIP single source, the two ctest modules, the
CMake wiring, the parity harness (llama_ref --dflash-golden, ref.py's DFlashModel, goldens.py), the
committed tiny-dflash golden + the manifest's dflash entries, DRAFT-1) against
PLAN-gl0-7-dflash2.md, REPORT-gl0-7-dflash2.md and the binding inputs (ref/PLAN-glimmer.md §3/4/5/6/7
GL0.7 row + §7's gate rows, ref/DECISIONS-ken-glimmer.md, DESIGN-glimmer-shared.md's GL0.7 row).
Read-only review: no code / plan / config / test / fixture edited; REVIEW-RESULT.md + BLOCKED.md the
only files written (the house pattern, named-path `git add -f` past the shared exclude); all test
output under the gitignored scratch/; every check below re-run first-hand, one at a time, CPU only -
no GPU test binary, no engine, no nvidia-smi was run (the cards serve other work).

## Findings by severity

### FIX-FIRST

**F1 - correctness bug, coder-fixable: the GPU backend's top-k selects the wrong candidate set and
order - dflash2.cu:341 (the shift condition), with the admission test at dflash2.cu:339.**
`topk_kernel` keeps its insertion list in the thread's local arrays, but the while-loop at
dflash2.cu:341 shifts on `topk_better(lval[p-1], lidx[p-1], v, i)` - "the element at p-1 is better
than v" - so the list ends up ASCENDING (best at `lval[cnt-1]`), while the admission test at
dflash2.cu:339 compares the incoming element against `lval[cnt-1]` as if the list were DESCENDING
(worst at the end, the documented invariant behind "value-descending, ties to the lower index",
dflash2.hpp:176-177, and behind the CPU backend's iterative selection, dflash2_cpu.cpp:241-257,
which is correct and pinned by dflash2_test.cpp:410-429). Consequences on a CUDA / HIP build, where
`df2_topk` is this kernel: (a) the SET is wrong - once the list is full only an element strictly
better than the running max enters, so elements that belong in the top-k are dropped and ones that
do not are kept: on the synthetic test's own row {5,5,3,9,5,-1,9,0.5} at top_k 3 the kernel returns
{3@2, 5@1, 9@3} where the contract (and the CPU backend, and dflash2_test.cpp:419) requires
{9@3, 9@6, 5@0} - it drops the second 9 entirely and keeps the 6th-largest value; (b) the ORDER is
ascending, violating the documented contract; (c) a row of -inf logits yields its columns in
REVERSE-index order (2,1,0), contradicting both the CPU backend's pinned edge (dflash2_cpu.cpp:246-248,
"d2t scatter's padding ... in index order", held at dflash2_test.cpp:414/419/421) and the claim in
commit e51234504 / REPORT ("the kernel keeps the insertion list ... so a row of -inf logits still
yields its columns in index order"). Evidence: I transcribed both loops verbatim (the CPU backend's
iterative selection and the kernel's insertion list) into one program and swept them - 212 of 255
cases mismatch (the test's three rows plus n 4..300 x top_k 1..17 with heavy ties and -inf rows);
swapping the two arguments of the while condition - `topk_better(v, i, lval[p-1], lidx[p-1])`, the
one-line fix that makes the shift "v is better than the element at p-1", i.e. the descending-list
invariant the admission test already assumes - gives 0 of 255 mismatches, bitwise, on every case
including the -inf rows and the ties. The bug is latent in this job by construction: every test here
runs the CPU backend (the plan's "CPU tests and the fake backend only"; the GPU build is
compile-only), so no test in the tree exercises it - the manager's first on-card parity check WOULD
catch it (the lattice's packed candidates and the proposals would differ from the golden's), but it
is provable on paper now and must be fixed before any card check, as gl0-4's C1 was. The selector's
walk (df2_select) and everything else in dflash2.cu consume val / tok in order, and the lattice packs
the candidates in that order (dflash2_body.inc / the fixture test's walk at
dflash2_fixture_test.cpp:207-227), so a wrong top-k propagates straight into the proposals. Fix: the
one-line swap above; re-run `glimmer_dflash2_test` (the CPU path is unchanged and stays green) and
add the GPU-side equivalence to the card-check list (on-card df2_topk == the CPU backend's on the
golden's logits, the picks and the order exact - the existing item 1 in the REPORT's card list
covers it once the fix lands). Note the same swap does NOT belong in the CPU backend - its loop is a
different (correct) algorithm; only the kernel's shift condition is inverted.

**F2 - plan-required test missing, NOT coder-fixable (manager action / missing file): the parity
"on ... real drafter slice (proposed block equal)" - PLAN-gl0-7-dflash2.md Tests bullet 1.** The
coder delivered the tiny drafter's parity end to end (row 6 below) and deferred the real slice as
"harness ready for it" (REPORT:139-147: "the plan's 'parity ... + real drafter slice (proposed block
equal)' is delivered here as: the tiny drafter's parity held end to end ..., and the same harness ...
producing a slice's goldens and holding ref.py to them the moment they exist"). The brief's binding
plan-conformance rule makes any required item missing or deferred FIX-FIRST whatever the reason, and
this reason is one the coder cannot fix, so ./BLOCKED.md names it for the manager at once: the real
drafter slice does not exist in this worktree and cannot be fetched here - REPORT-gl0-1-fixtures.md:70-75
(GL0.1, the base's binding fixture report) puts the real-weight slice fetch the manager's task ("Meta's
GGUF and the destination /opt/llm/models/… are outside this worktree, which the job may not touch"),
and "until then a real slice is llama-only" (`goldens.py run --ref` on a real Q4_K slice needs a Q4_K
dequantizer in tools/glimmer/gguf.py that GL0.1 did not implement and this job did not add - though
that dequantizer is only needed for the `run --ref` path, not for the llama.cpp-golden path the
harness already has). What the coder delivered is real and verified (the harness: llama_ref
--dflash-golden + ref.py's DFlashModel + goldens.py make/check + the C++ fixture test, all green
here against the tiny golden), and the fixture test's golden names are the harness tweak that points
it at a slice's goldens (head_fixture_test's argv is the precedent) - but the plan's item is a CPU
test the job owes, and it is missing. The manager's options: fetch the slice per GL0.1's recipe
(REPORT-gl0-1-fixtures.md:90-95: HTTP-Range fetch of the drafter into
/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/, goldens beside on NVMe never in git), have
the coder (or itself) run the harness on it and discharge the item; or formally move the item (it is
listed under the REPORT's card-check list as item 2, which mis-files a CPU test as a card check).
Not a push question: the branch is local, pushing is the manager's job (REVIEW-BRIEF 12-20).

### Nits (non-blocking; the verdict is FIX-FIRST on F1 / F2 regardless)

**N1 - REPORT:180 + commit 7b9c58f70's message claim "the dflash sha256 changes" for the conv-base
layout fix - it does not.** The tiny geometry's conv_kernel is 2 (tools/glimmer/geometry.py:27), so
tiny.py's old (kernel, 2, E) and new (2, kernel, E) conv-base specs are the SAME numpy shape; the
values come from the same seeded rng over the same shape, so the file's bytes are identical - the
manifest's gguf_sha256 line for tiny-dflash.gguf is unchanged between base and HEAD
(d127b8f1...), and I verified the file the current tiny.py writes hashes to exactly that (and
test_deterministic_bytes, which pins both GGUFs against the manifest, passes). The fix itself is real
and good - the canonical [side][tap][channel] interpretation is now what the docstring, the loader's
view and the test assertion (tools/glimmer/test_fixtures.py:128-129, now unambiguous at [E, kernel,
2]) all say - but the report's claim about the sha is wrong; correct it when F1 / F2 are addressed
(the REPORT is the coder's file; I do not edit it).

**N2 - the gate is duplicated verbatim: dflash2_cpu.cpp:30-105 and dflash2.cu:113-188** (I diffed
the two copies - byte-identical today). The body's host-side section (dflash2_body.inc:156-210)
exists precisely so the two backends "cannot price the class's state differently" / "cannot drift"
(ScratchPlan, scratch_floats, block_tokens live there); the gate could live there too, or be
static_assert-checked equal by a test. Drift risk only.

**N3 - the GPU attention kernel stages (window + block) doubles of dynamic shared memory
(dflash2.cu:450-452) with no gate ceiling on `window`.** The plan's geometry (2048 + 16 -> 16.5 KB)
and the tiny fixture fit with room, and the CPU backend is unaffected (a heap vector), but a
geometry with a window above the device's shared-memory limit fails at launch (check() -> exit(1),
dflash2.cu:52-58) with no message naming the cause. Worth a gate note or a launch-time check before
the card checks - info, not a defect at any geometry the plan or the fixtures run.

**N4 - dflash2.hpp:131-133's `dyn` contract wording is misleading**: "dyn points at this
convolution's side's [kernel][groups] slice of row 0" - the entry strides per row (row r's side-s
slice is at dyn + r * dyn_stride + s * kernel * groups; dflash2_body.inc:45-48 states it correctly,
and the call sites at dflash2_cpu.cpp:446/456 and dflash2.cu:660/670 pass the buffer head and rely
on the stride). Doc-only; the code is right.

**N5 - the LICENSES / THIRD-PARTY convention question is inherited unchanged**: this job adds no new
verbatim lift (dflash2_body.inc transcribes the graph's op order and cites llama.cpp 3cf03257 MIT +
QFN's rules as our tree at dflash2_body.inc:20-23; the GGUF decodes and the fp16 conversions stay in
linear_body.inc / f16_bits.hpp under their existing forms), so the tree's in-file-notice convention
vs a LICENSES.md line is the same open question gl0-4's and gl0-5's reports flagged - the manager's
to ratify, not this job's to decide. Project Maya: not referenced, not read (D-043) - I grepped the
whole diff for any Maya dflash surface; the only "maya" tokens are the tree's own namespace and
build-flag names.

### Info

**I1 - tools/review_lint.py was rc 1 before this review** ("REVIEW-RESULT.md not found") - the
coder recorded it (REPORT:196-199) as the direct consequence of the manager's e85a12520 dropping the
ruled review papers; pre-existing for this job, and resolved by this review writing this file (the
lint passes on it - checked after writing).

**I2 - the placement question is settled, not a finding**: family-local under models/glimmer/,
parameterised, per DESIGN-glimmer-shared.md:39 ("models/glimmer now ... written with its parameters
anyway ... so promotion is a move, not a rewrite") and the manager's 12-20 ruling on gl0-4's F2
(e85a12520 dropped the review papers; the plan's MANAGER NOTE says "carry on"). This job's shape
follows the base's delivered one, as the report says.

## Checks I ran (first-hand, this review; all CPU-only, one at a time)

- Fresh CPU configure + build (scratch/review-build-cpu, Release, tests on, CUDA / HIP off): clean,
  no warnings.
- `ctest -L glimmer`: 8 of 8 passed (glimmer_dflash2_test, glimmer_fixtures, glimmer_ref_test,
  glimmer_linear_test, glimmer_linear_fixture_test, glimmer_head_test, glimmer_head_fixture_test,
  glimmer_dflash2_fixture_test) - the gl0-4 / gl0-5 tests unchanged and green; glimmer_fixtures runs
  goldens.py check, which re-verifies ref.py's DFlashModel against the committed golden's seams and
  proposals.
- glimmer_dflash2_test: 267 checks, 0 failed (the report's figure, confirmed).
- glimmer_dflash2_fixture_test: 65 checks, 0 failed, worst rel 8.96e-07 at the 1e-5 bar (the
  report's figure, confirmed): the golden round's result_norm + the head's window, the proposed block
  equal token for token, the probabilities against the lattice's walk, the TP2 / TP4 splits' picks
  and probabilities exactly equal.
- tools/glimmer/test_fixtures.py (venv python): 13 tests OK, including DRAFT-1
  (DflashGreedy.test_draft_on_equals_draft_off - the speculative loop commits exactly plain greedy's
  tokens over the tiny model) and test_deterministic_bytes (both tiny GGUFs hash to the manifest's
  shas - the N1 evidence).
- CUDA sm_75 build, the plan's binding: fresh configure with
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc (nvcc 13.1.115) -DCMAKE_CUDA_ARCHITECTURES=75,
  CUDA_VISIBLE_DEVICES empty: dflash2.cu compiles with zero warnings, the fatbin carries one embedded
  ELF (machine 190, e_flags byte 0x4b = sm_75 - SASS, no PTX entry), glimmer_dflash2 + glimmer_linear
  + glimmer_head + both dflash2 tests link clean. No GPU binary was run.
- HIP syntax check, the plan's literal command
  (`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): 91 of 91 clean; and with the
  family's three .cu files named (models/glimmer/kernels/{dflash2,linear,head}.cu): 3 of 3 clean -
  both figures the report claims, confirmed (the tool globs src/ only, so the plan's literal command
  never sees the family's kernels - gl0-4's and gl0-5's reports noted the same; the named run is the
  one that covers this job's file).
- Commit hygiene: the 7 commits add named paths only (no `git add -A`), plain messages, no
  Co-Authored-By / Claude-Session / Assisted-by trailers (grepped); nothing pushed (the manager's
  job). e85a12520's BLOCKED.md + REVIEW-RESULT.md deletion matches the plan's MANAGER NOTE 12-20
  ("inherited from gl0-4-linear (already ruled); removed - carry on").
- Brief's other checks: serve/qfn_engine.py untouched (not in the diff; no generated file changed
  outside its source + generator); no locks, threads or atomics anywhere in the new code (grepped -
  the library is single-threaded, so no nested-acquire or interleaving surface); no SAGUARO_* env
  knobs (CFG-2 - the only env read is the tool's own GLIMMER_FIXTURE_DIR compile definition, the
  family's existing pattern); no paths outside the repo in any code hunk (the diff's only absolute
  paths are the REPORT's documentation of the plan-named toolchain command); no secrets; the tests
  really exercise the change (the fixture test holds the library against the committed llama.cpp
  golden end to end - seams, proposals, splits - and DRAFT-1 holds the greedy identity; the one path
  no test reaches is the GPU top-k, which is F1's whole point).
- Behaviour with the feature OFF: the job is an additive family library - no runtime / engine / spec
  surface changes; the existing family's tests pass unchanged; the tiny GGUFs' bytes are unchanged
  (N1's sha evidence), so every existing golden and slice check is byte-identical.

## Plan conformance

The PLAN (PLAN-gl0-7-dflash2.md) names no numbered items; its job / test / rule / report requirements,
with the binding inputs it names (ref/PLAN-glimmer.md §7's GL0.7 row - "DFlash-2 generalised to this
geometry; parity + draft-on = draft-off" - and §7's gate row "parity against the llama.cpp CPU
fixtures at the tiny and slice level"; ref/DECISIONS-ken-glimmer.md; DESIGN-glimmer-shared.md's GL0.7
row; no PLAN-UPDATE / RCA named):

| # | Requirement (PLAN-gl0-7-dflash2.md unless noted) | Status |
|---|---|---|
| 1 | Generalise QFN's dflash2 to this geometry: hidden 6656, FFN 19,968, 5 layers, 32 Q / 8 K/V heads of 128, block 16, non-causal, SWA 2048, taps [2, 14, 26, 38, 50] (fc 33,280 -> 6656), rank 256 / top-k 16, conv kernel 2 / group 16 | done (1ee90deae) - the geometry is parameters + the gate (dflash2.hpp:83-113, dflash2_cpu.cpp:30-105, dflash2.cu:113-188); the 30B's numbers in the file note (dflash2.hpp:14-19); the tiny fixture runs the same code (geometry.py's DFLASH_PARAMS) |
| 2 | Q4_K matrices read from the GGUF (not DF2P) | done (1ee90deae) - matrix_type parameter, GL0.4's gemv reads the GGUF blocks unmodified (dflash2.hpp:21-24, 222; dflash2_cpu.cpp:448-466) |
| 3 | BF16 conv / selector widened to FP16 at load (clamp out of range) or FP32 on sm_60/61 | done (1ee90deae) - df2_widen_bf16 (F32 exact) + df2_widen_bf16_fp16 (clamped, dflash2_cpu.cpp:110-117, dflash2.cu:194-201); both forms pinned against a hand-decoded reference (dflash2_test.cpp:131-164) |
| 4 | The target's embedding and head are shared, including under TP (the vocab split of gl0-5) | done (1ee90deae, 20a2d1683) - df2_embed gathers the target's rows raw on the host (dflash2_cpu.cpp:287-300); select() runs GL0.5's head (dflash2_cpu.cpp:488-489); the TP2 / TP4 split gives the same proposals + probabilities exactly (dflash2_fixture_test.cpp:238-256, re-run green) |
| 5 | State parts: drafter K/V ring (42 MB) + taps (5 x 6656 FP16 a pending position), DRAFT-3 | done (1ee90deae) - the class owns the ring, head-major [layer][K/V][head][slot][dim] (dflash2.hpp:259-267, 300; dflash2_cpu.cpp:307-311); ring_bytes() prices the f32 compute form (84.6 MB at 30B = 2x the plan's 42 MB FP16, dflash2.hpp:260-265); the taps staging is the runtime's (the entries take f32 rows - documented, dflash2.hpp:60-64); the block's keys stay out of the ring (a rejection rolls nothing back) |
| 6 | Parity vs llama.cpp's dflash graph on gl0-1's tiny drafter (proposed block equal) | done (7b9c58f70, 20a2d1683) - the harness (llama_ref --dflash-golden, ref.py's DFlashModel, goldens.py make/check) + the committed tiny-dflash.llama.gld + the 65-check C++ fixture test, worst rel 8.96e-07, proposals equal token for token; re-run here green (ctest 8/8, test_fixtures 13 OK) |
| 7 | Parity vs llama.cpp's dflash graph on the real drafter slice (proposed block equal) | MISSING - deferred by the coder (REPORT:139-147) as harness-ready; the slice is not in the worktree, the fetch is the manager's task (REPORT-gl0-1-fixtures.md:70-75) and the Q4_K dequantizer for `run --ref` is unimplemented (GL0.1) - not coder-fixable, so ./BLOCKED.md names it for the manager |
| 8 | Greedy draft-on = draft-off on the CPU reference over the tiny model (DRAFT-1) | done (70c2ac6ec) - DflashGreedy.test_draft_on_equals_draft_off (tools/glimmer/test_fixtures.py:211-270): the speculative loop commits exactly plain greedy's tokens, the drafter consulted repeatedly (rounds >= 2 asserted); re-run here OK |
| 9 | The TP2 / TP4 split of the shared head gives the same proposals | done (20a2d1683) - dflash2_fixture_test.cpp:238-256: each member's rows through GL0.5's head() into the one window, then df2_topk + df2_select over the merged rows; the picks AND the probabilities equal the unsplit's exactly; re-run green |
| 10 | LICENCE (D-043): llama.cpp (MIT) + the model's own files (Apache-2.0) + our tree only; a lifted kernel keeps its notice + a LICENSES.md line; NEVER read / clone / copy / port Project Maya | done - no new verbatim lift (the body transcribes the graph's op order; dflash2_body.inc:20-23 cites llama.cpp 3cf03257 MIT and QFN's rules as our tree; the decodes / fp16 bits stay in linear_body.inc / f16_bits.hpp under their existing forms); no Maya surface referenced or read anywhere in the diff (grepped); the LICENSES convention question is inherited unchanged (N5) |
| 11 | No GPU runs, no card time, no engine runs: CPU tests and the fake backend only; card checks are the manager's | done - every numeric result here is the CPU backend; the two toolchain checks are compile-only; I ran no GPU binary, no engine, no nvidia-smi in this review either |
| 12 | CUDA sm_75 build with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc must pass | done (e51234504) - re-run here first-hand: fresh configure + build clean, zero warnings, sm_75 SASS embedded, the library + both tests link (no GPU run) |
| 13 | The HIP syntax check (the plan's literal command) must pass | done (e51234504) - re-run here first-hand: 91 of 91 as the plan names it, and 3 of 3 with the family's three .cu files named (the tool globs src/ only, so the named run is what covers dflash2.cu - the same gap gl0-4 / gl0-5 recorded) |
| 14 | One CMake target per library, tests in ctest; no SAGUARO_* env knobs (CFG-2); minimal comments | done - glimmer_dflash2 is one target picking dflash2.cu / dflash2_cpu.cpp per build the way glimmer_linear / glimmer_head do (models/glimmer/CMakeLists.txt:46-63); both tests registered in ctest under the glimmer label (:86-96, :128-141); no SAGUARO_* knob (grepped); comments are heavy - the house style, flagged as info in gl0-4's review too |
| 15 | Commit named paths only (git add -f <paths>), plain message, no attribution lines, no push | done - the 7 commits verified: named paths, no trailers, nothing pushed (pushing is the manager's job) |
| 16 | REPORT-gl0-7-dflash2.md: what was built, tests run with results, what the card checks must prove later | done (b80b3aea2) - all three sections present and detailed; one factual slip (N1: the "dflash sha256 changes" claim) and the GPU top-k claim in it is false (F1's evidence (c)) |

Binding-input rows: ref/PLAN-glimmer.md §7's GL0.7 row ("DFlash-2 generalised to this geometry;
parity + draft-on = draft-off") - generalised done (rows 1-5), parity: tiny done (row 6) / real slice
missing (row 7), draft-on = draft-off done (row 8); §7's gate row "parity against the llama.cpp CPU
fixtures at the tiny and slice level" - the tiny level is held (row 6), the slice level is row 7's
missing item; GR6 ("our TP owns both sides; GL0.7 tests drafts under TP2 / TP4") - the library-level
split is tested (rows 4 / 9), the multi-card TP is GL0.6's Comm (listed below). No PLAN-UPDATE / RCA
named by the plan.

Verdict FIX-FIRST: row 7 is a required item missing / deferred (the brief's binding rule: never
MERGE / MERGE-WITH-NITS whatever the reason), and F1 is a correctness bug in the delivered GPU
backend the coder can fix now. F2's ground is not coder-fixable, so ./BLOCKED.md names it (the real
drafter slice + its goldens do not exist in the worktree; the fetch is the manager's task per
GL0.1) so the manager is told at once.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent - no
plans/ dir in this worktree; the job is an additive family library + CPU backend + ctest + CMake +
test tooling with no runtime / engine / spec surface; the plan's own D-043 / CFG-2 / no-GPU /
CUDA-HIP / named-path rules were verified directly against the diff and the runs above).

## GPU / card work owed to the manager (listed, not run here - the plan: "card checks are the
manager's"; fix F1 first, it is a prerequisite for any of them)

1. F1's fix, then on-card df2_topk == the CPU backend's on the golden's logits (the picks, the order
   and the -inf edge exact) - folded into item 2 below.
2. GPU kernel parity against the committed goldens (tiny) at the 1e-5 bar, with the device staging
   the harness owes (the weights / ring / window staged on the device first, as gl0-4 / gl0-5's card
   checks do) - the REPORT's item 1; the CPU backend is the numerical reference and the GPU runs the
   same body, but the shared-memory score staging, the local-array top-k and the host-side embedding
   gather are measured, not assumed.
3. The real 30B shape + the real file: the geometry (hidden 6656, block 16, window 2048, rank 256 /
   top-k 16, taps [2, 14, 26, 38, 50], Q4_K from the GGUF, BF16 conv / selector widened - F32 exact
   on the CPU and sm_60/61, FP16 clamped on sm_70+), the ring's 42 MB FP16 form, the taps staging
   (DRAFT-3 prices the parts, GL1.1 declares them), the Q4_K decode's parity - the REPORT's item 2;
   blocked on the real slice (F2 / BLOCKED.md) for the goldens, and on GL0.1's F1 fetch.
4. The TP split across cards: 2-way / 4-way vocab shards on 2 / 4 cards with the family's Comm
   (GL0.6) - the CPU tests prove the math and the window addressing, the card proves the multi-device
   path; GR6 (llama.cpp's DFlash-2 under TP breaks as #28777; our TP owns both sides).
5. The acceptance rate + the draft loop's speed on the real model: DRAFT-1 proves the greedy identity,
   not the yield; the card (and the runtime, GL1.3) measures what the drafter proposes that verify
   accepts at temperature 1.0 / top_p 0.95 / top_k 64 (GR12 - rejection sampling per D-010; the
   controller turns drafting off where it loses), and benchmarks the launch shape (the
   correctness-first one here - the attention's per-(row, head) blocks, the walk's single thread and
   the top-k's one-thread-per-row are the first things a perf pass rewrites).
6. The ring's FP16 form end to end: the library computes in f32, the runtime stores the ring in FP16
   (the plan's 42 MB) - confirm the FP16 ring's rounding against the f32 reference at the model's own
   tolerance, and that a rejection's writes-ahead never corrupts a committed slot (the block's keys
   staying out of the ring is the library's half, proven here).

## Process notes

Read-only review: no code / plan / config / test / fixture edited, nothing committed but
REVIEW-RESULT.md + BLOCKED.md (named-path `git add -f`, plain message, no attribution lines); all
build / test output under the gitignored scratch/ (scratch/review-build-cpu, scratch/review-build-cuda,
scratch/topk_equiv*.cpp - the F1 evidence); relative paths only, no cd, no git stash, no pkill /
pgrep -f; no sub-agents; no questions asked (unattended); the test modules run are exactly the ones
the plan names (the family's ctest suite, test_fixtures.py incl. DRAFT-1) plus the two toolchain
checks the plan binds, one at a time; nothing that uses a GPU was run (no CUDA / HIP test binary, no
engine, no nvidia-smi - CUDA_VISIBLE_DEVICES empty for the CUDA build; the HIP check is
-fsyntax-only); the manager's pending rulings (the LICENSES convention, N5) left untouched.