VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-1 third review (NemoChonk N0.1: reference + fixtures; after the real-weight goldens)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (9 commits, 21 files,
+3203/-199) against PLAN-nc-n0-1.md, REPORT-nc-n0-1.md, FIX-REPORT.md and the refs the plan names
(ref/PLAN-nemochonk.md, ref/DECISIONS-ken-nemochonk.md, ref/DECISIONS.md D-043). Chain: base
`16db01c3af` (int-p3d) -> work `396c16040b` -> report `2a3216bac1` -> manager-side gguf.py reader fix
`cd37ab45c0` -> review 1 `401b112c10` -> N1 CMake fix `bec076246d` -> FIX-REPORT `21f659fdae` ->
review 2 `d3d4be4542` (FIX-FIRST on F1) -> real-weight parity work `4e1a8078cb` -> report update
`321ac9aacb` (HEAD). Author Ken Sanislo on all nine; no attribution trailers over the range (git
trailers empty); no upstream (no push); working tree clean at review time. This review re-verified
the load-bearing claims first-hand at this HEAD; the parts unchanged since review 2 were spot-checked
rather than re-audited line by line, and that is disclosed below.

## Verdict

MERGE-WITH-NITS. The one FIX-FIRST driver of review 2 - F1, the real-weight slice goldens - is
resolved: the goldens were built and the results are documented (REPORT-nc-n0-1.md:39-117: the
ggml-org MXFP4 file with Q8_0 dense, blocks 0-6, 512 and 3072 tokens, every seam within the plan's
NC BAR of rel <= ~1.5e-2, unexplained pick flips 0 everywhere), and the plan's own binding NC BAR
(PLAN-nc-n0-1.md:24-27, 12-18, "from nc-n0-1's real-weight goldens") now places those goldens
explicitly OUT of git ("Goldens (not in git): /opt/llm/models/.../nano-b0-6-t{512,3072}-v2*.ncg")
and defines the pass bar the report meets - so the "commit the goldens" demand of review 2 is
superseded by the plan itself. The harness code in `4e1a8078cb` is exactly what the F1 narrative
describes (the Q8_0 activation SIMD rounding, the ggml-cpu op order, the forced picks, the router
check), the tiny fixtures regenerated with it reproduce byte-identically here, and every named test
module passes at this HEAD, CPU-only. Two nits remain, both documentation-level: a code comment
overstates what the NEON quantizer does (N1), and a stale report paragraph keeps the superseded
publication label and the "Not run" status (N2). No correctness bug found; feature OFF unchanged by
construction; no test weakened; D-043 and CFG-2 clean.

## Findings by severity

**N1 (nit, code comments + report prose): the Q8_0 activation comments claim x86 AND NEON both use
`id = 127/amax`; only x86 does.** Verified against the pinned llama.cpp 3ea58b12 checkout in
scratch/ (clean, at 3ea58b123): x86 computes `d = maxScalar/127`, `id = 127/maxScalar`, rounds with
`_MM_ROUND_NEAREST` (ties to even) - ggml/src/ggml-cpu/arch/x86/quants.c:331-343, exactly what
tools/nemochonk/gguf.py:224-234 (`q8_0_act`, `np.rint` = ties-to-even, `dh == 0` zeroes the block)
and models/nemochonk/ref/fixture.hpp:89-96 (`std::nearbyint`, default FE_TONEAREST) implement. But
the NEON path computes `d = amax/127` then `id = 1.0f/d` - the reciprocal of the fp32-rounded scale
(ggml/src/ggml-cpu/arch/arm/quants.c:65-66) - which can differ from `127/amax` by 1 ulp; the
rounding mode does match (`vcvtnq_s32_f32`, :72). Affected prose: gguf.py:225, fixture.hpp:88,
REPORT-nc-n0-1.md:47 ("the NEON one too"). No effect on the goldens - this box and mangonel are
x86 (the report's runs are AVX+F16C x86) and the NC BAR's own wording (PLAN-nc-n0-1.md:27) pins the
x86 rule - but on an ARM host the ref could disagree with llama.cpp by a 1-ulp id and flip q8_0
ties (~1e-3 downstream, still inside the mx bar). Comment-only fix; worth doing before any N0 job
runs on ARM.

**N2 (nit, report): REPORT-nc-n0-1.md:32-37 is stale and contradicts the F1 section below it.**
It still opens "Not run: real-weight slice goldens - no NemoChonk GGUF on the box" and instructs
"put the ggml-org MXFP4+BF16 GGUF (59.90 GB) on NVMe; goldens.py slice --blocks 7 --mtp" - while
REPORT:39-117 records that the run happened, on the ggml-org file whose dense is Q8_0 (REPORT:41,
matching the plan's MANAGER NOTE, PLAN-nc-n0-1.md:19-22), and the slice actually committed is the
7-block no-MTP one (REPORT:42, :107), so the `--mtp` flag in the old command line was not used
either. The "MXFP4+BF16 (59.90 GB)" label is the very one review 2 flagged as load-bearing; the F1
section resolves it de facto, but a reader going top-down - or a future job reusing the disclosed
command line - gets the wrong file shape, the wrong size and the wrong status. Report-only: mark
the paragraph superseded or drop it.

**INFO:**

- **I1. The golden files themselves sit outside the worktree and could not be re-hashed here.** The
  plan's NC BAR places them at /opt/llm/models/... ("not in git", PLAN-nc-n0-1.md:27) and this
  review is barred from any path outside the worktree, so the eight files and their sha256s
  (REPORT:105-117) are accepted on three legs: the plan's own binding citation of the exact file
  names; the report's sha256 list + re-make commands; and the fact that the code in `4e1a8078cb`
  (forced picks goldens.py:198-221, pick_flips :129-141, router_check :181-195, q8_0_act, the
  ffn_moe_probs records) is precisely what the F1 narrative says produced the numbers - none of it
  is reachable without those runs. A manager with box access can verify with one sha256sum.
- **I2. Not re-run (not plan-named):** the full tools suite (REPORT:29-30, "3204: 4F + 2E, within
  the base's known set") and check_env_ban. The two plan-named modules were re-run (below), plus
  the byte-identical fixture regeneration, which is the check that subsumes the fixture risk.
- **I3. tools/qwen4 exists in the base tree** (D-043's forbidden list names it): pre-existing on
  int-p3d, zero commits touch it in this range, and the new code references nothing under it
  (grep clean over tools/nemochonk + models/nemochonk). Provenance of everything new: llama.cpp
  3ea58b12 (MIT; the scratch/ checkout is clean at the pinned commit) + this repo's own
  maya/artifact/gguf_reader.hpp (pre-existing, 0-line diff) + our own numpy/C++ - D-043 compliant.

**Fixed / resolved since review 2:**

- **F1 (the FIX-FIRST driver) - RESOLVED.** The real-weight slice goldens exist per REPORT:39-117
  and the plan's NC BAR; the numbers meet the NC BAR (512: worst logits 0.012, every MoE/DSA pick
  seam 0 with near-tie flips 31/27/41 all explained, router 0; 3072: worst logits 0.012,
  ffn_moe_probs-5 0.011, indexer_top_k-3 0 with 942 explained flips, unexplained 0 everywhere),
  and the pass rule review 2 demanded ("compare on llama.cpp's picks, near-tie rule, never exact
  set equality") is the rule the code now implements and the plan now mandates
  (PLAN-nc-n0-1.md:24-27). See I1 for the one unverifiable leg.
- **N1 of review 2 (CMake WARNING) - stands fixed**, models/nemochonk/CMakeLists.txt:19-20, the
  else+WARNING mirroring the expert-parity pattern; both family tests registered and passing here.
- **N2 of review 2 (params.json constants) - unchanged**, still out of N0.1's scope as accepted:
  no params.json in the worktree, the plan's model facts pin 16/3 (ref/PLAN-nemochonk.md:194/:314),
  and from_params rejects any other value (tools/nemochonk/geometry.py:77-78, re-read here).

## What was verified first-hand at this HEAD

**Tests (CPU only, CUDA_VISIBLE_DEVICES=, one at a time, TMPDIR=scratch/tmp, logs under scratch/):**

- tools/nemochonk/test_fixtures.py: 17/17 OK on system python3 and again on
  /opt/llm/saguaro/.venv/bin/python - includes the new test_q8_0_activation_rounding_is_ggml_cpu
  (ties-to-even 14.5/15.5, tiny-amax block zeroed) and test_slice_run_end_to_end (the real-slice
  harness end-to-end on the tiny model, llama.cpp leg included).
- ctest --test-dir scratch/build: 101/101 (99 base + nemochonk_fixtures + nemochonk_ref_test),
  log scratch/ctest-review3.log; the nemochonk pair also run standalone (2/2); nemochonk_ref_test
  forced to rebuild by touching its TU + header: clean, 0 warnings.
- goldens.py make --out scratch/nc-make-review3 against the pinned scratch checkout: reproduced
  tests/fixtures/nemochonk/manifest.json, tiny-f32.llama.ncg and tiny-mx.llama.ncg BYTE-IDENTICAL
  (sha256), log scratch/make-review3.log; worst rel f32 6.63e-07, mx 4.14e-03 (logits_ub1, the
  batch-shape floor), mx logits 1.93e-03, l_out-6 1.20e-03 - the report's synthetic-fixtures
  figures (REPORT:87-89) to the digit.

**Source-level checks against the pinned llama.cpp 3ea58b12 (scratch/llama.cpp-3ea58b12, clean):**

- x86 quantize_row_q8_0 = id 127/maxScalar + ties-to-even (arch/x86/quants.c:331-343) == q8_0_act
  / round_q8_0 in both languages, including the fp16-scale-0 block zeroing; the C++ ties-to-even
  CHECK values (14.5 -> 14, 15.5 -> 16, ref_fixture_test.cpp:164-166) are right.
- F16 activations stay f32 on ggml-cpu's matmul path (ggml-cpu.cpp:471-474, :502) - consistent
  with ref.py's round_act F16 -> identity (ref.py:62-63).
- The report's "everything else byte-identical" fixture claim reconciles arithmetically: tiny MoE
  has 16 experts (geometry.py TINY_PARAMS), so the four new ffn_moe_probs records are
  4 x (40x16 f32 + header) = 10376 bytes = exactly the .ncg growth 1296776 -> 1307152.
- nano() recount: 41 blocks (40 trunk + MTP), 32 GDP / 8+1 DSA / 28+1 MoE / 4 dense - the report's
  figures (REPORT:16-17).

**Diff hygiene:** feature OFF unchanged by construction - serve/ include/ src/ engines/ are 0-line
diffs, the generated serve/qfn_engine.py untouched (no generator run owed); the only shared files
are .gitignore (+1) and root CMakeLists.txt (+5: add_subdirectory + the MAYA_BUILD_TESTS gating,
CMakeLists.txt:2906-2912); the 99 base ctest tests pass. New code has no locks, no threads, no
async - subprocesses are sequential with capture_output (goldens.py:50-74), so no stdout
interleaving surface. No SAGUARO_* env knobs (CFG-2 grep clean). No absolute paths outside the repo
in code (the golden paths in the report are documentation); no secrets. Tests were not weakened:
the two test files are pure additions over the range (0 deleted lines), and the pick-seam comparison
change (exact set equality -> near-tie rule with a .flips count) is what the plan's NC BAR itself
mandates (PLAN-nc-n0-1.md:25-26 names goldens.pick_flips); the tiny fixtures still show flips = 0,
i.e. exact sets, in the manifest.

## Plan conformance

| # | Item (source) | Status |
|---|---|---|
| 1 | Tiny-GGUF writer for both name maps (ref/PLAN-nemochonk.md:312 via PLAN-nc-n0-1.md:3) | done - tools/nemochonk/tiny.py + names.py, tests test_name_maps_hold_the_same_bytes / test_deterministic_bytes / test_check_passes green (396c16040b) |
| 2 | Golden logits/intermediates from llama.cpp 3ea58b12 on the tiny model (same row) | done - tests/fixtures/nemochonk committed; fresh make reproduces byte-identically at this HEAD (396c16040b, regenerated 4e1a8078cb) |
| 3 | Goldens on real-weight slices, layers 0-6 (GDP, dense, first DSA + MoE) (same row) | done - built and documented, REPORT:39-117; per the plan's NC BAR (PLAN-nc-n0-1.md:27) they live on the box, not in git; numbers meet the NC BAR (rel <= ~1.5e-2, unexplained flips 0); file legs per I1 |
| 4 | Model facts equal plan sections 3-6 (PLAN-nc-n0-1.md:4) | done - test_nano_geometry_is_the_plans green; nano() recount 40+MTP / 32 GDP / 8 DSA / 28 MoE / 4 dense and 95.19/90.19/3.30 B reproduce (REPORT:16-17) |
| 5 | Code under the family's library location, one CMake target (PLAN-nc-n0-1.md:14) | done - models/nemochonk/ + target nemochonk_ref (models/nemochonk/CMakeLists.txt:2) |
| 6 | Tests in ctest (PLAN-nc-n0-1.md:14) | done - nemochonk_fixtures + nemochonk_ref_test, 101/101 here; the python3-absent WARNING else-branch stands (models/nemochonk/CMakeLists.txt:19-20) |
| 7 | No SAGUARO_* env knobs (CFG-2, PLAN-nc-n0-1.md:15) | done - grep clean over the new code |
| 8 | Minimal comments (PLAN-nc-n0-1.md:15) | done - comments are short and load-bearing (the one prose inaccuracy is N1) |
| 9 | LICENCE D-043: MIT sources only, never read the Maya paths (PLAN-nc-n0-1.md:7-9, ref/DECISIONS.md:57) | done - provenance llama.cpp 3ea58b12 (MIT) + the repo's own gguf_reader (0-line diff); forbidden paths absent from the tree and this branch's history (I3) |
| 10 | No Saguaro-made quants; published GGUFs as offered, no requantizing (PLAN-nc-n0-1.md:10-11) | done - slice copies tensor bytes as-is (goldens.py:333-361); ref decodes F32/F16/BF16/MXFP4/Q8_0; IQ2_M/IQ3_S decode is an N0.2/N0.7-line concern, disclosed (REPORT:36) |
| 11 | N0 = CPU only, no GPU/card time; CUDA/HIP sources compile where added (PLAN-nc-n0-1.md:12-13) | done - this job adds no CUDA/HIP sources (nothing to compile); every test here ran CPU-only with CUDA_VISIBLE_DEVICES= |
| 12 | REPORT: what was built, tests run with results, what the card checks later must prove (PLAN-nc-n0-1.md:16) | done - REPORT covers all three; the job has no card surface (N0), so the "card checks later" leg is the parity bars the report states (REPORT:26-27, :100-103) and the plan's NC BAR |
| 13 | Commit named paths only, plain message, no attribution, no push (PLAN-nc-n0-1.md:17) | done - 9 commits, all named-path, trailers empty, no upstream |
| 14 | MANAGER NOTE: Q8_0 dense is the primary real-weight path (PLAN-nc-n0-1.md:19-22) | done - the real-weight run used the ggml-org file with Q8_0 dense (REPORT:41); the harness decodes Q8_0 and BF16 dense alike |
| 15 | NC BAR: seams on llama.cpp's picks via forward(force=...), rel <= ~1.5e-2, near-tie pick rule, q8_0_act SIMD rounding (PLAN-nc-n0-1.md:24-27) | done - force plumbing ref.py:328-333/:362/:369 + goldens.py:198-221, pick_flips :129-141, q8_0_act gguf.py:224-234 == the x86 SIMD rule verified against the pinned source; the report's numbers meet the bar |

No item is open; nothing was passed over by the coder.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the job
adds no runtime/engine/spec surface; the plan's own CFG-2 rule was verified directly by grep).

## GPU work owed to the manager

None from this job: it is CPU-only by design (N0), no GPU tests exist to hand over, and nothing in
this review ran a GPU binary, the engine, or nvidia-smi. The report's own box/CPU follow-ups stand
(the community release-named GGUF header read before N0.2 relies on the orig map; N2's params.json
reads in N0.2), plus the two nits above for the coder's next touch (N1's comment fix, N2's report
cleanup). If the manager wants the golden files re-hashed, that is a one-command box action (I1).

## Process

REVIEW-RESULT.md is the only file written and committed (named-path add, replacing review 2's copy
per the house pattern); no code edited; relative paths only (the one /opt/llm path is the documented
venv python); no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines. tools/review_lint.py: OK.