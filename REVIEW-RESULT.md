VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n1-6-vision (NemoChonk N1.6 Pixtral vision tower), at 0c0618735

Read-only review of `git diff c6823bbd2..HEAD` (three commits: the tower 50168650c - 9 files, +2857 - the
stream-cast fix 7ab892218 (+26/-23 in pixtral.cu), the report 0c0618735) against PLAN-nc-n1-6-vision.md and
REPORT-nc-n1-6-vision.md. 10 files, +3042: nine new files under models/nemochonk/{vision,tests}/**, a +29
diff to models/nemochonk/CMakeLists.txt, and the report. Purely additive: nothing under src/, serve/,
engines/ or include/ moves, nothing links libnemochonk_vision yet (verified by grep), so the feature-OFF
path is byte-identical and serve/qfn_engine.py (generated) is untouched. All three commits authored by Ken
Sanislo, no attribution trailers, clean tree, no push.

Why FIX-FIRST and not a merge verdict: one critical correctness bug in the shipped device backend (C1) -
the attention kernel writes H*N*N floats into a staging region reserved for H*N, an out-of-bounds write by
a factor of N for any image with more than one patch, ~9.4 GB against a 0.77 MB allocation at the public
geometry's cap. It is statically verifiable, no check in the plan can catch it, and the file's own header
claims a test harness that does not exist (I2) - which is precisely why a bug of this class shipped.
Everything else is sound: the CPU reference is correct and well tested (an independent f64 transcription,
159 checks re-run here), every runnable plan check passes first-hand, and the REPORT is honest about what
has not been run.

## C1 (critical) - the attention `scores` staging is under-allocated by a factor of N

- models/nemochonk/vision/pixtral.cu:152 - `attn_kernel` runs one thread per (head, query)
  (`gid < heads * n`, guard at :148) and gives job `gid` a private slot `float* sc = scores + gid * n;`,
  writing `sc[0..n-1]` (:159). The highest index written is `heads*n*n - 1`: the kernel needs **H*N*N**
  floats.
- models/nemochonk/vision/pixtral.cu:335 - `room_for` reserves `fl(geo.n_head * n)` floats for scores:
  **H*N**.
- models/nemochonk/vision/pixtral.cu:402 - `encode_device` bumps `H * N * sizeof(float)`: **H*N**. The two
  agree with each other, so the bump allocator does not overflow the block - the kernel's writes do. The
  comment at pixtral.cu:142-144 states the wrong size ("heads * n floats"); the arithmetic error is in the
  design note and both allocations follow it.
- Consequence: any image with N > 1 patches writes past the staging region. Public geometry (16 heads,
  1540x1540, patch 14 -> N = 12100): needs 16*12100*12100 = 2.34e9 floats (~9.4 GB); allocated 193,600
  floats (0.77 MB). The regions after scores (merged/feat/mid, ~161 MB total at merge=2) absorb none of a
  9.4 GB overflow - the kernel writes ~9.2 GB past the end of the `cudaMalloc` block (pixtral.cu:366). At
  merge=1 only `mid` follows scores. Even the test's synthetic geometry (H=4, N=16) writes 1024 floats into
  a 64-float (256 B) region - past the block for either merge value. Undefined behavior on the first device
  encode of any real image.
- The CPU backend is unaffected and correct: pixtral.cpp reuses one `std::vector<float> scores(N)`
  sequentially per (head, query) - which is exactly why the 159-check CPU test passes with the device path
  broken.
- No check in the plan can catch this: the CPU test never runs device code, compile checks cannot see
  buffer sizes, and the header's claimed guard does not exist (I2).
- Fix note for the coder (the design is theirs): resizing the two allocations to H*N*N is the literal fix
  but demands ~9.4 GB of scratch at the cap; per-head staging (n floats, heads serialized inside the kernel
  or one launch per head) is the obvious alternative. Whichever way, the pixtral.cu:142-144 comment must
  state the size the kernel actually indexes, and the manager's owed device-parity test must run before the
  device backend is trusted.

## I1 - mmproj.hpp is compiled by nothing and tested by nothing

The plan's core deliverable - "reads the published mmproj GGUF" - is
models/nemochonk/vision/mmproj.hpp (315 lines), and no translation unit includes it: verified by grep (only
self-references); libnemochonk_vision.a compiles pixtral.cpp only; the CUDA test binary compiles
pixtral.cpp + pixtral.cu; vision_test.cpp includes img1/model_handoff/pixtral/vit_shared but not mmproj;
tools/hip_syntax_check.py compiles .cu files only. A typo in the reader would fail no check in this plan.
This review verified it at least compiles (scratch TU, `g++ -std=c++20 -I include -I models -fsyntax-only`,
rc 0), and its GGUF API usage matches include/maya/artifact/gguf_reader.hpp (get/find/tensor_data,
MetaValue::{s,u,num,items}, TensorInfo::{shape,elements,type_name}) - but it should be included by a TU (the
vision test, or a small reader TU in the library) so builds guard it, and exercised against a synthetic GGUF
or the real file on the card.

## I2 - the header claims a test harness that does not exist

models/nemochonk/vision/pixtral.cu:3-4: "tests/device compiles this file as C++ one thread at a time and
gets pixtral.cpp's arithmetic bit for bit". models/nemochonk/tests/device/CMakeLists.txt wires only dsa.cu
and mqa.cu - there is no pixtral arm. The claim is false today, and it is precisely the missing harness that
would have caught C1-class bugs before any card. Either wire the arm (the family pattern exists) or correct
the comment; as it stands the file advertises coverage it does not have.

## Nits

- N1 - pixtral.cu:318 + :334: `room_for` sizes the rotary table with `d = geo.n_embd` (2048) where the
  tables need `hd/2` (64) per side: `fl(n * (d / 2) * 2)` reserves n*2048 floats against the n*128 actually
  bumped (pixtral.cu:400-401). Safe (over-allocation, ~99 MB vs ~6 MB at the cap) but the wrong constant;
  room_for and the bumps disagree by a factor of n_head.
- N2 - mmproj.hpp:283-291: the two adapter biases are widened with no element-count check, while every norm
  gets one (ln_pre :224, attn_norm :235, ffn_norm :241, pre_proj :262-265) and every matrix gets a shape
  check (as_mat, :66-69). A short `w_in.bias`/`w_out.bias` is an OOB read in matmul (pixtral.cpp:68 reads
  `bias[o]` for o < n_out; the device adapter gemv likewise). The :290 check covers the flag, not the
  length.
- N3 - pixtral.cu:356: `encode_device` guards `w.layers.empty() || w.patch_conv.nil()` but not
  `w.layers.size() >= geo.n_layer` nor `geo.valid()` - a hand-built DevWeights with fewer layers than the
  geometry indexes `w.layers[il]` out of bounds, and a zero factor divides by zero in rows(). Tower::load
  enforces the counts, so dev_upload-from-Tower is safe; the new public entry point should guard itself the
  way the CPU path does.
- N4 - vit_shared.hpp:243-246: `target_size` ceils to a multiple of factor after capping at max_side, so a
  geometry with `max_side % factor != 0` can return a side above max_side (e.g. 1550, factor 28 -> 1568)
  and encode_chw then refuses an image that fits the cap. The public geometry is exact (1540 = 55*28), so
  this bites nobody today; clamp, or document that max_side must be a multiple of factor.
- N5 - vit_shared.hpp:19-22: the "WHAT IS *NOT* HERE" bullet lists "the resize policy" while the same
  file's section 5 carries the whole area-resize machinery (round_half_even, target_size, build_area_axis,
  resize_area_f32). The bullet's own "the area resize below" wording resolves the intent, but listing it
  under NOT HERE reads as a contradiction; the REPORT's disclosure (the shared file carries the policy) is
  the accurate one.

## Verified correct (spot-checked, no action)

- 7ab892218's per-launch `(cudaStream_t) stream` casts follow the family pattern (mtp.cu:78,87;
  kernels/gdp.cu:140-156).
- The op-order-identity claim is true: vit_shared's rms norm matches moe.hpp:202-208 and mtp.hpp:167-170
  (f64 sum of squares, f32 mean, one f32 reciprocal); NEMOCHONK_HD is kernels/dsa.hpp:29-34 as claimed.
- IMG1 constants match serve/img1.py exactly (magic 0x31474d49, MAX_COUNT 4096, MAX_SIDE 8192,
  MAX_PIXELS 4194304, RECORD 16, HEADER 8, `<qii` records); the C++ reader additionally rejects trailing
  bytes - stricter than the writer, not weaker.
- The CPU matmul/attention op order matches the device kernels step for step (f32 dots in ascending k,
  two-pass softmax with a double denominator, f32 weighted sums); the device rms norm's tree reduction
  differs from the CPU's sequential order as disclosed, absorbed by the test's tolerance.
- cudaFree handling matches the family (gdp_chunk.cu:1279-1283); every launch-failure path frees the
  scratch (pixtral.cu:431,479).
- Commit hygiene: author Ken Sanislo only on all three, no Co-Authored-By / Claude-Session / Assisted-by,
  no absolute paths or secrets in committed code (grep clean), scratch/ ignored, no tracked task papers at
  the root. The REPORT's "+2883 lines; two commits" is the exact sum of the two code commits' insertions
  (2857 + 26).

## Checks re-run first-hand (CPU-only, nothing that touches a GPU)

- Fresh CPU configure + build: `cmake -S . -B scratch/review-build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=ON
  -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, rc 0.
- The plan's named test: `scratch/review-build-cpu/models/nemochonk/tests/nemochonk_vision_test` ->
  `ok (159 checks)`, rc 0 - matches the REPORT's figure to the digit.
- All 25 `nemochonk_*` targets built rc 0 (the diff is additive and no existing test code moved, so the
  rest of the family's compile surface is regression-free by construction).
- CUDA: fresh configure with `-DCMAKE_CUDA_ARCHITECTURES=75` (nvcc 13.1.115), `nemochonk_vision` +
  `nemochonk_vision_test` rc 0, 0 warnings; pixtral.cu.o built.
- HIP: the brief's exact command - `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  -> rc 0, `src/ 102 of 102, engines/qfn 82 of 82` clean for gfx1201 (102 = the base 101 + pixtral.cu),
  matching the REPORT.
- mmproj.hpp compile: scratch TU, `g++ -std=c++20 -I include -I models -fsyntax-only`, rc 0 (see I1 - no
  build target does this).
- Not re-run, per the brief's "run ONLY the test modules the plan names": the full `ctest -L nemochonk`
  suite (the REPORT's 22/22 stands as the coder's record). The family-wide build above covers the compile
  side; the diff touches no existing code.

## GPU work owed to the manager (the REPORT's list stands, with one condition)

- Device-parity test (synthetic tower, device vs CPU within tolerance) - **must run only after C1 is
  fixed**, and ideally through the tests/device arm I2 asks for.
- Real-mmproj encode check against the published file (also the first exercise of mmproj.hpp, I1).
- The external vision-process half, as the REPORT states.

## Plan conformance

| Item | Where | Status |
|---|---|---|
| Base c6823bbd2, additive diff, nothing under src/serve/engines/include | git diff --stat | done |
| Tower geometry + weights (30 layers, patch 14, merge 2, both key schemes) | pixtral.hpp, mmproj.hpp | done (reader carries I1/N2) |
| Preprocessing: Mistral area resize, cap, ceil to patch*merge, CHW normalize | vit_shared.hpp sec.5, pixtral.cpp | done (N4/N5 notes) |
| mtmd/MIT provenance cited, written from scratch | pixtral.hpp:11-13 | done |
| mmproj GGUF reader | mmproj.hpp | done (I1: compiled by nothing, untested) |
| IMG1 reader matching serve/img1.py | img1.hpp | done |
| Shared file with the other tower + report note | vit_shared.hpp, REPORT | done |
| Model stub seam | model_handoff.hpp | done |
| CPU synthetic-tower test | tests/vision_test.cpp | done (re-run: 159/0) |
| CUDA build | CMakeLists.txt, pixtral.cu | done (re-run rc 0) |
| No card / no GPU runs | - | honored |
| Local commits, manager pushes | 3 commits on saguaro/q1-nc-n1-6-vision | done (no push) |
| Device kernels single-source CUDA/HIP, correctness first | pixtral.cu | delivered; C1 + I2 block the merge |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff touches
models/nemochonk/** only - no runtime, engine or spec surface).

---
Read-only review: REVIEW-RESULT.md is the only file written; no code edited; no GPU, engine or nvidia-smi;
relative paths only; build trees and the scratch TU under scratch/; no cd, no git stash, no pkill/pgrep -f;
no sub-agents; no questions asked; git add by name, never -A; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push.