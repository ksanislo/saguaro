VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n1-6-vision (NemoChonk N1.6 Pixtral vision tower), at 05878ef1f

Read-only review of `git diff c6823bbd2..HEAD` (13 commits: the tower 50168650c, the CUDA stream-cast fix
7ab892218, the report 0c0618735, the previous review's FIX-FIRST result 27ab5bd5d, the eight fix commits
c23ebbbde / 2c78f18b5 / c2704faaa / c513f10be / 1fe7d412b / 9ba082045 / f277f35d7 / f8a8079ae, and FIX-REPORT
05878ef1f) against PLAN-nc-n1-6-vision.md, REPORT-nc-n1-6-vision.md and FIX-REPORT.md. 12 files: nine under
models/nemochonk/{vision,tests}/**, a +29 additive diff to models/nemochonk/CMakeLists.txt, and the three job
papers. Purely additive: nothing under src/, serve/, engines/ or include/ moves (verified by diff --name-only),
nothing links libnemochonk_vision yet (verified by grep - the only references are its own CMake block), so the
feature-OFF path is byte-identical; serve/qfn_engine.py (generated) untouched. All 13 commits authored by Ken
Sanislo, no Co-Authored-By / Claude-Session / Assisted-by trailers (verified), no absolute paths or secrets in the
committed code (grep clean), scratch/ gitignored, clean tree, no push.

Why MERGE-WITH-NITS: every item the plan requires is done; all nine findings of the previous review
(27ab5bd5d) are fixed and each fix verified first-hand below; every check the plan names passes re-run here on
CPU-only (the plan's test 181/0, the CUDA build rc 0, the HIP check 102+82 clean). What remains is GPU work the
plan itself scopes out ("No card") and owed to the manager, plus four nits on paths the shipped flow cannot reach
and one record-keeping staleness - none blocking.

## The previous review's nine findings - all fixed, each verified

- **C1 (critical, the attention scores staging) - fixed, c23ebbbde.** `attn_kernel` (pixtral.cu:161-188) now
  stages nothing: the score row's dots are recomputed per pass (max, the double denominator, the f32 weighted sum)
  through one `attn_dot` helper (:149-153) - the same f32 dots in the same ascending order, the same `* scale`
  product, the same `expf` argument, so every value the staged version produced is reproduced bit for bit
  (deterministic f32 + expf; the store/load round-trip is bypassed, if anything more robust). The `scores`
  parameter, `room_for`'s scores reservation and `encode_device`'s scores bump are gone (:347-348, :424-426 area);
  the kernel indexes no score buffer. The comment states what the kernel does (:155-160). The fix's cost (three
  dot passes instead of one) is the file's own correctness-first rule's price, named in FIX-REPORT with the
  rejected alternatives' arithmetic - sound.
- **I1 (mmproj.hpp compiled by nothing, tested by nothing) - fixed, f8a8079ae.** mmproj.hpp is now included by
  vision_test.cpp:23 and exercised against a synthetic CLIP GGUF the test writes (MmWriter, vision_test.cpp:790-865,
  in the shape maya's reader parses - magic 0x46554747 matches gguf_reader.hpp:435, the KV type ids match): the
  geometry against what went in (:1004-1014), the BF16 patch convolution against the high-16-bits definition on
  the in-memory originals (:1018-1026), exact F32 reads (:1027-1038), shapes and counts (:1030-1043), the whole
  graph over the file's weights against the independent f64 transcription (:1046-1064), and six refusals by name
  (:1084-1103: wrong architecture, a missing key, a 4-D patch_conv, a Q8_0 tensor, a flagged adapter bias absent,
  a short w_in.bias - the N2 refusal). The dead `err` parameter of `mmproj_weights` is dropped and its one caller
  updated (mmproj.hpp:199, :324; grep confirms no other caller).
- **I2 (the header's false tests/device claim) - fixed by correction, 2c78f18b5.** pixtral.cu:3-8 and :46-49 now
  state the truth: the blockDim-1 degeneracy is the design, the file has no tests/device arm and does not claim
  one, and the arithmetic's check is the manager's owed device-parity test. Verified: tests/device/CMakeLists.txt
  wires only dsa.cu and mqa.cu, and the reasons FIX-REPORT gives for not wiring an arm (anonymous-namespace
  kernels, in-line launches, the stub carries no memory API) match the tree. The review offered "wire the arm or
  correct the comment"; the comment is corrected and the arm is the manager's call to schedule with the parity
  test - an accepted out, not a deferral of a runnable step.
- **N1 (room_for's rotary constant) - fixed, c2704faaa.** room_for now sizes the tables with `hd = geo.d_head`
  (pixtral.cu:331, :347): `fl(n * (hd / 2) * 2)` = the two bumps at :425-426 byte for byte.
- **N2 (the adapter biases' element count) - fixed, 1fe7d412b.** Both biases are checked against `geo.n_out` at
  read, throwing by name (mmproj.hpp:288-292, :296-300); the test's short-bias refusal (:1100-1103) covers it.
- **N3 (encode_device's guards) - fixed, c513f10be.** encode_device refuses a geometry that is not `valid()`
  (pixtral.cu:366-369, before `factor()` and the side checks) and a weights view with fewer layers than the
  geometry indexes (:380-384, before the block loop) - the way Tower::load does.
- **N4 (target_size above an inexact cap) - fixed, 9ba082045.** The ceiled sides now land on the largest multiple
  the cap admits: `cap_mult = (max_side / factor) * factor`, `min` applied (vit_shared.hpp:250-252). Sound: the
  guard at :239 already requires `max_side >= factor`, so `cap_mult >= factor` and the answers are never above the
  cap nor below one block; for `max_side < factor` the function returns {0, 0}, which is the only correct answer
  (no readable side exists) and `Geo::valid()` refuses such a geometry anyway (pixtral.hpp:77). Two new test
  checks pin an over-cap and an under-cap picture under an inexact cap (vision_test.cpp:394-399; both figures
  hand-verified).
- **N5 (the WHAT-IS-NOT-HERE bullet) - fixed, f277f35d7.** The bullet (vit_shared.hpp:19-24) now says the area
  resize IS here (section 5, Mistral's) and what is not here is any other filter. No contradiction left.

## New findings this pass - nits only, none blocking

- **N6 - room_for divides by the geometry's own fields with no valid() guard.** pixtral.cu:324-325: a
  hand-built degenerate `Geo` (patch == 0 or merge == 0) makes `width % factor` and `height / ps` divisions by
  zero - UB where a refusal was the point. Only reachable by a direct room_for caller (encode_device now guards
  itself, N3; dev_upload-from-Tower is safe); the header documents no valid-geometry requirement. Same class as
  the N3 just fixed - a one-line `!geo.valid() return 0` (or a documented requirement) would close it.
- **N7 - encode_device runs merge > 1 silently merger-less.** With a hand-built `DevWeights` whose `merger` is
  nil and a merge > 2 geometry, pixtral.cu:490 skips the merger and the adapter gemv (:496) reads the first Nm
  rows of x - a silent wrong answer, where Tower::load refuses the combination (pixtral.cpp:107-111). Unreachable
  from the shipped flow (mmproj_weights requires the merger tensor when merge > 1, mmproj.hpp:275-279; Tower::load
  refuses), but the entry point guards layer count and patch_conv and not this.
- **N8 - the "one per-backend difference" claim is one short.** pixtral.cu:20-22 says the rms norm's sum of
  squares is the one per-backend difference; the softmax reciprocal is also computed differently - device
  `1.0f / (float) sum` (pixtral.cu:179) vs CPU `(float)(1.0 / sum)` (pixtral.cpp:277) - up to 1 ulp between
  backends. Pre-existing (the fix left the line untouched), far inside the family's bars, and the parity test is
  the gate; the comment should say "the two" or fold it in.
- **N9 - REPORT's summary is stale against HEAD, by design of the two-paper record.** REPORT-nc-n1-6-vision.md
  says "9 files, +2883 lines; two commits" and "159 checks" - true at 0c0618735, superseded by the eight fix
  commits and FIX-REPORT.md, which names every one and updates the figures (159 -> 181). The combined record is
  complete and accurate; a reader taking REPORT alone would undercount. No action beyond the manager reading the
  two together.

## Verified correct (spot-checked, no action)

- The C1 fix's bit-identity claim holds line by line: `attn_dot` is the staged kernel's inner loop verbatim;
  pass 2's `expf(dot * scale - mx)` argument equals the staged `sc[ki] - mx`; pass 3's `p` equals the staged
  `sc[ki] * inv`; `inv`'s formula is unchanged context.
- room_for and encode_device's bumps now agree byte for byte on every region (patches, x, h, q, k, v, attn,
  proj, gate, up, the two rope tables at hd/2 a side, merged, feat, mid) - walked region by region.
- The CPU reference is unchanged and correct: the dangling-`feat` fix's comment (pixtral.cpp:316-318) names the
  cause; the attention's op order matches the device kernel's (f32 dots ascending, two-pass softmax, double
  denominator, f32 weighted sum); `std::sqrt(float)` / `sqrtf` agree on the attention scale (pixtral.cpp:239 vs
  pixtral.cu:462).
- The vit_shared rms norm's op-order identity with moe.hpp / mtp.hpp holds (f64 sum of squares, one f32
  reciprocal, vit_shared.hpp:94-105), and its NEMOCHONK_HD guard matches kernels/dsa.hpp:29-34's macro.
- The test's independent transcription (vision_test.cpp ref::encode) is a genuine re-derivation - its own patch
  pack, its own rope split, its own softmax - not a call into the library; the 2e-5 relative bar and the four
  merge 2/1 x F32/BF16 runs are as claimed. The mmproj section's GGUF writer matches maya's reader's own
  conventions (magic, KV ids, 32-byte alignment).
- IMG1's constants match serve/img1.py exactly (magic 0x31474d49, MAX_COUNT 4096, MAX_SIDE 8192, MAX_PIXELS
  4194304, RECORD 16, HEADER 8, `<qii`; the C++ reader is stricter - it rejects trailing bytes).
- The CMake block follows the family's nemochonk_mtp pattern exactly (host lib always, .cu with a backend, HIP
  naming its own language, maya_hip_runtime); the vision test is registered with the `nemochonk` label.
- Commit hygiene: Ken Sanislo only on all 13, no trailers, no secrets; the fix commits are one finding each with
  the finding named in the subject; FIX-REPORT.md force-added past the shared exclude, the house pattern the
  previous review's commit followed.
- The diff touches no lock, no thread and no stdout in the library (single-threaded by design, disclosed); the
  device code is one stream, launches checked (pixtral.cu:50-57), scratch freed on every path including the
  rope-copy failure (:455) and after the launches (:503).

## Checks re-run first-hand (CPU-only; nothing that touches a GPU)

- Fresh CPU configure + build: `cmake -S . -B scratch/review2-build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=ON -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`
  (the venv's cmake / ninja), rc 0; the plan's test plus the family's compile surface (nemochonk_vision,
  nemochonk_vision_test, nemochonk_kernels, nemochonk_moe, nemochonk_mtp, nemochonk_describe,
  nemochonk_dsa_device_test, nemochonk_mqa_device_test) all rc 0, **0 warnings** - the FIX-REPORT's
  warning-free claim holds.
- The plan's named test: `nemochonk_vision_test` run from under scratch/ (the test's synthetic GGUFs written to
  the working directory and removed by the test; none left behind) -> **`ok (181 checks)`, rc 0** - matches
  FIX-REPORT's figure to the digit.
- CUDA build (sm_75, compile-only - no binary run): fresh configure
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`
  (nvcc 13.1.115 identified), nemochonk_vision + nemochonk_vision_test rc 0, **0 warnings**; pixtral.cu.o built
  through nvcc with `--generate-code=arch=compute_75,code=[compute_75,sm_75]` (verified in build.ninja).
- HIP: the brief's exact command - `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  -> rc 0, **"src/ 102 of 102, engines/qfn 82 of 82 HIP compiles clean for gfx1201"**, 0 FAIL (102 = the base
  101 + pixtral.cu) - matching REPORT and FIX-REPORT, so the C1/N1/N3/I2 edits are clean for gfx1201.
- Not run, per the brief's "run ONLY the test modules the plan names": the full `ctest -L nemochonk` suite (the
  plan names the synthetic-tower test; the family-wide compile above covers the rest, and the diff moves no
  existing test code) and every GPU test binary (owed below). The previous review's 22/22 suite record stands at
  the pre-fix tip; the fixes touch no other module's code.

## GPU work owed to the manager (no card here; the plan scopes the job CPU-only)

1. **The device-parity test** - `encode_device` (pixtral.cu) against `Tower::encode_chw` (pixtral.cpp) on the
   same synthetic tower and picture at the family's bars. **C1 is fixed, so this is unblocked and is the device
   backend's gate** - it should specifically cover a picture with more than one patch (where the old kernel wrote
   OOB) and the new encode_device guards (N3), and it is where N8's 1-ulp-class differences get absorbed. The
   device source compiles under both backends; it has never run.
2. **A real-mmproj encode** - open the published mmproj with `mmproj_open`, load a Tower, encode a real picture,
   check the rows against the reference (llama.cpp tools/mtmd or a Pixtral forward). This settles REPORT's open
   questions 1 and 2 (the `patch_conv` shape, the two non-standard clip keys) against real bytes - the I1 test
   proves the reader's logic on a synthetic file, not the file's keys.
3. **The external vision process's half** (D-012): splicing the rows into the prompt at each picture's IMG1
   `start`, or answering an SVE1 embeddings file plus the token count, is N1.1's / N1.5's work - the tower
   answers rows; it does not place them.
4. If the manager wants the tree-side tests/device arm I2 discusses, it is a restructuring of pixtral.cu
   (launches split out as dsa_launch.cu does, kernels exposed by a device header, the stub's memory API
   extended) - the manager's call to schedule with the parity test; the file no longer claims the arm.

## Plan conformance

Every numbered item the PLAN requires (PLAN-nc-n1-6-vision.md, and ref/PLAN-nemochonk.md row N1.6 it names; no
PLAN-UPDATE / RCA exists for this job), each done with its commit:

| Item | Where | Status |
|---|---|---|
| Base saguaro/q1-int-nc0 (c6823bbd2), additive diff | git log / diff --stat | done (50168650c's parent is c6823bbd2) |
| The Pixtral tower: 30 layers, patch 14, merge 2 (row N1.6's geometry) | pixtral.hpp Geo + mmproj.hpp read; test's check_geometry | done (50168650c) |
| Its preprocessing in our external vision process, from llama.cpp tools/mtmd (MIT) | vit_shared.hpp sec.5, pixtral.cpp encode; provenance pixtral.hpp:11-13 | done (50168650c) |
| Reads the published mmproj GGUF (as published: F32 / BF16, refusals by name) | mmproj.hpp; exercised by the synthetic-CLIP-GGUF test | done (50168650c; tested f8a8079ae) |
| IMG1 | img1.hpp (constants match serve/img1.py); tested | done (50168650c) |
| Shared file with gl1-5-vision, said so in the report for the integration | vit_shared.hpp + REPORT's "The shared file" section | done (50168650c; N5 wording fixed f277f35d7) |
| Hand-off to the Model as a stub interface | model_handoff.hpp; check_handoff | done (50168650c) |
| CPU tests on a synthetic tower | tests/vision_test.cpp, nemochonk_vision_test | done (50168650c; re-run 181/0; mmproj half f8a8079ae) |
| CUDA build | CMakeLists.txt + pixtral.cu | done (50168650c; stream fix 7ab892218; re-run compile-only rc 0, 0 warnings, sm_75) |
| HIP check (the brief's command) | pixtral.cu under the family's HIP naming | done (re-run: 102+82 clean for gfx1201) |
| No card / no GPU runs | - | honored (all checks CPU-only, builds compile-only) |
| Commits on the local branch (the manager pushes) | 13 commits on saguaro/q1-nc-n1-6-vision | done (no push by coder or reviewer) |
| The previous review's FIX-FIRST findings (C1, I1, I2, N1-N5 - binding under the 12-15 rule) | the eight fix commits + FIX-REPORT.md | done (each verified above; C1 unblocks the parity test) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff touches
models/nemochonk/** and the job's papers only - no runtime, engine or spec surface).

---
Read-only review: REVIEW-RESULT.md is the only file written; no code edited; no GPU, engine or nvidia-smi (the
CUDA build was compile-only, the HIP check -fsyntax-only); relative paths only for the tree (the build inputs -
the nvcc, the two toolchain paths, the venv's cmake / ninja - are the brief's own sanctioned commands); scratch
under ./scratch/ (review2-* dirs and logs, TMPDIR under scratch/); no cd, no git stash, no pkill -f / pgrep -f;
no sub-agents; no questions asked; git add by name, never -A; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push.