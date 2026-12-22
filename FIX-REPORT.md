# FIX-REPORT - nc-n1-6-vision review fixes (REVIEW-RESULT.md, at 27ab5bd5d)

Job: fix every FIX-FIRST finding and the cheap nits from REVIEW-RESULT.md, one commit per fix, then this report.
Branch: `saguaro/q1-nc-n1-6-vision`, local (the manager pushes). Base of the review: `0c0618735` (the job's own
tip). No GPU work: nothing with a card was run or built-to-run (the CUDA build below is compile-only), no engine,
no nvidia-smi. The eight fix commits, in order:

| commit | finding |
| --- | --- |
| `c23ebbbde` | C1 (critical) - the attention `scores` staging |
| `2c78f18b5` | I2 - the header's false tests/device claim |
| `c2704faaa` | N1 - room_for's rotary constant |
| `c513f10be` | N3 - encode_device's missing guards |
| `1fe7d412b` | N2 - the adapter biases' element-count check |
| `9ba082045` | N4 - target_size's cap clamp |
| `f277f35d7` | N5 - the WHAT-IS-NOT-HERE bullet |
| `f8a8079ae` | I1 - mmproj.hpp compiled by nothing, tested by nothing |

## C1 (critical) - fixed (`c23ebbbde`, models/nemochonk/vision/pixtral.cu)

The bug, as the review states it: `attn_kernel` gave job `gid` a private n-float slot at `scores + gid * n`, so
the kernel wrote `heads * n * n` floats into a region both `room_for` and `encode_device` reserved at
`heads * n` - an OOB write by a factor of N for any picture with more than one patch (~9.4 GB against a 0.77 MB
allocation at the public geometry's cap). The comment at the kernel stated the wrong size and both allocations
followed it.

The fix: the job's score row is now **recomputed per pass and never staged**. `attn_kernel` runs the CPU's
three-phase softmax with the dots recomputed in each phase (max, the double denominator, the f32 weighted sum)
via one `attn_dot` helper - the same f32 dots in the same ascending order, the same `dot * scale` product, the
same `expf` argument, so every value the staged version produced, the kernel produces bit for bit; `expf` and
the dots are deterministic, so recomputation cannot drift. The `scores` parameter, `room_for`'s scores
reservation and `encode_device`'s scores bump are gone with it; the kernel indexes no score buffer at all, which
is what the comment (rewritten, per the review's condition) now states.

Why not the review's other candidates, with the arithmetic:

- **The literal fix, H*N*N staging**: ~9.4 GB of scratch at the cap (16 heads, N = 12100). The review itself
  rejects it; agreed.
- **Per-head launches with the staging kept per launch**: one launch per head still runs all N queries of that
  head concurrently, so each launch needs N rows of n floats - N*N floats, ~585 MB at the cap. Still O(N^2);
  rejected.
- **True n-float staging ("serialize heads")**: only one job in flight can use n floats, i.e. one thread per
  head doing all N queries - at the cap that is 12100 x 12100 x 128 MACs on a single thread per picture; hours,
  not microseconds. Rejected.
- **Chunked staging (a budget on concurrent jobs)**: bounded and one dot pass, but it introduces a budget
  constant and a chunk loop - tiling, which the file's own rule ("no tiling, no shared staging ... tuning is
  N0.11's gfx1201 pass and the N1.8 card rows, not this job's") puts out of this job's scope.

The chosen fix keeps full parallelism (H*N threads, one launch per layer as before), bounded memory at any
geometry (zero extra), and per-job bit-identity with both the old device kernel and the CPU's op order. Its
cost: the attention's dot passes go from one to three (attention is roughly half the layer's FLOPs at the cap,
so the encode is up to ~1.5x slower there). That is the correctness-first price the file's own rule assigns to
tuning (N0.11 / N1.8), not to this job - and the device path has never run on a card anyway; the manager's
parity test below is its gate.

## I1 - fixed (`f8a8079ae`, models/nemochonk/tests/vision_test.cpp + mmproj.hpp)

`mmproj.hpp` - the plan's core deliverable - is now included by a TU (the vision test) and exercised against a
**synthetic CLIP GGUF the test writes**: a minimal GGUF v3 (metadata KV - strings, u32, f32, bool, f32 arrays -
plus the tensor directory, 32-byte aligned, in the shape `maya/artifact/gguf_reader.hpp` parses; the MoE parity
test's writer pattern extended with metadata). What is checked:

- the geometry against what went in (counts, d_head, patch, merge, cap, projection, theta, eps, the three flags,
  the mean/std arrays read exactly);
- the weights against what went in: the patch convolution as the file's **BF16** (the published type) widened
  by the high-16-bits definition, checked against the in-memory originals (the check is the reader's
  addressing, not the formula twice); `ln_pre` and the F32 projections read exactly; every shape and count
  (layers, merger, adapter, pre-projector norm);
- the **whole graph** run over the file's weights (`Tower::load` accepts them; `encode_chw` on an 8 x 8 picture)
  against the test's independent f64 transcription - the same bar as the synthetic-tower runs;
- six refusals, each by name: a wrong architecture, a missing required key, a 4-D `patch_conv`, a Q8_0 tensor,
  a flagged adapter bias that is absent, and - new since N2 - a **short** `w_in.bias` (3 values where 8 are
  owed).

With it, `mmproj_weights`' dead `err` parameter is dropped (the read throws rather than answering false + err;
the `-Wunused-parameter` warning surfaced the moment the header joined a TU - the CPU and CUDA builds are now
warning-free). The test writes its GGUFs to the working directory and removes them; the test is run from under
`scratch/` so the files never leave it. The real published file's check (the `patch_conv` shape, the two
non-standard keys - REPORT's open questions 1 and 2) stays with the card job; the synthetic file proves the
reader's logic, the real file will prove its keys against real bytes. 159 -> 181 checks.

## I2 - fixed by correcting the comment (`2c78f18b5`, models/nemochonk/vision/pixtral.cu)

The header claimed "tests/device compiles this file as C++ one thread at a time and gets pixtral.cpp's
arithmetic bit for bit" - false today, and the review offered exactly two outs: wire the arm or correct the
comment. The comment is corrected (and `check()`'s "checked against pixtral.cpp by the tests" likewise): the
blockDim-1 degeneracy is stated as the design, the absence of the arm is stated, and the arithmetic's check is
named for what it is - the manager's owed device-parity test on a card.

Why the arm was not wired (the manager's call to schedule, not a deferral of a runnable step): the family's
as-C++ pattern does not reach this file as it stands - `pixtral.cu`'s kernels sit in an anonymous namespace (the
dsa/mqa arms' kernels are exposed by `kernels/dsa_device.hpp` / `mqa_device.hpp`), its launches are in line in
`encode_device` (the family splits them into `dsa_launch.cu` / `mqa_launch.cu` precisely so the kernel file
compiles as C++), and the `tests/device/cuda_runtime.h` stub carries no memory API (`cudaMalloc` / `cudaMemcpy`
/ `cudaFree` / `cudaGetLastError`), which `dev_upload` / `encode_device` call. Wiring the arm would mean
restructuring the shipped device source (a `pixtral_launch.cu`, a device header, a stub extension) - a change
the manager should schedule together with the parity test that is the device backend's real gate, since a
tree-side arm proves C++ logic, not launches or a card. The file no longer advertises coverage it does not
have, which is what I2 asked for.

## N1 - fixed (`c2704faaa`)

`room_for` sized the rotary table with `d = geo.n_embd` (2048) where the tables carry `hd / 2` (64) per side:
~99 MB reserved against the ~6 MB bumped at the cap - safe, but the wrong constant, and room_for and the bumps
disagreed by a factor of n_head. The reservation now reads `geo.d_head` and agrees with the bumps byte for
byte.

## N2 - fixed (`1fe7d412b`)

The adapter's two biases were widened with no element-count check while every norm gets one and every matrix a
shape check; a short `w_in.bias` / `w_out.bias` is an OOB read in `matmul` (pixtral.cpp:68 reads `bias[o]` for
o < n_out) and in the device adapter's gemv likewise. Both are now checked against `geo.n_out` at read,
refusing by name like every other length check in the file. (The I1 test covers the short-bias refusal.)

## N3 - fixed (`c513f10be`)

`encode_device` - a public entry point - guarded `w.layers.empty() || w.patch_conv.nil()` but not the layer
count or the geometry: a hand-built `DevWeights` with fewer layers than `geo.n_layer` indexed `w.layers[il]`
out of bounds, and a degenerate geometry divided by zero in `factor()` (via `rows()` / the side checks). It now
refuses a geometry that is not `valid()` and a weights view with fewer layers than the geometry indexes, the
way `Tower::load` does. `dev_upload`-from-`Tower` was already safe; this is the entry point's own guard.

## N4 - fixed (`9ba082045`, with test coverage)

`target_size` ceiled to a multiple of factor after capping at max_side, so a geometry with `max_side % factor
!= 0` could answer a side above the cap (1550, factor 28 -> 1568) and `encode_chw` then refused an image that
fit the cap. The ceiled sides now land on the largest multiple the cap admits (`(max_side / factor) * factor`,
never above it); the doc comment says so. The published geometry is exact (1540 = 55 * 28) and its answers are
unchanged - the test's existing figures all still hold, and two new checks pin an over-cap and an under-cap
picture under an inexact cap.

## N5 - fixed (`f277f35d7`)

The "WHAT IS *NOT* HERE" bullet listed "the resize policy" while the same file's section 5 carries the whole
area-resize machinery - reading as a contradiction (the REPORT's disclosure, that the shared file carries the
policy, is the accurate one). The bullet now says what it means: the area resize **is** here (section 5) and is
Mistral's; what is not here is any *other* filter (Lanczos, bilinear), which stays with the tower that owns it
until a second family asks for this one.

## Checks re-run here (CPU-only; nothing that touches a GPU)

- **The plan's named test** - fresh CPU configure (`scratch/fixwork/build-cpu`, Ninja, `-DMAYA_BUILD_TESTS=ON`,
  rc 0) + `nemochonk_vision_test` build (rc 0, 0 warnings) + run: **`ok (181 checks)`, rc 0** (was 159; +2 from
  N4, +20 from the mmproj section). Run from `scratch/fixwork` so the test's synthetic GGUFs (written to the
  working directory, removed by the test) stay inside `scratch/`; none left behind.
- **CUDA build (compile-only, the plan's "CUDA build" row)** - fresh configure
  (`scratch/fixwork/build-cuda`, `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, rc 0) + `nemochonk_vision` and `nemochonk_vision_test`
  targets: **rc 0, 0 warnings**, `pixtral.cu.o` built through nvcc 13.1.115. No CUDA binary run.
- **HIP syntax check** - the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  **rc 0, "src/ 102 of 102, engines/qfn 82 of 82 HIP compiles clean for gfx1201", 0 FAIL** - the same counts
  the review re-ran (102 = the base 101 + pixtral.cu), so the C1/N1/N3/I2 edits to pixtral.cu are clean for
  gfx1201.
- `tools/review_lint.py`: OK.
- Not run, per the brief's "run ONLY the test modules the plan names": the full `ctest -L nemochonk` suite (the
  diff stays inside `models/nemochonk/vision/**` and its test; the review re-ran all 25 `nemochonk_*` targets
  at the pre-fix tip and the fixes touch no other module's code), and every GPU test binary (owed below).

## GPU work owed to the manager (no card here; the REPORT's list, updated)

1. **The device-parity test** - run `encode_device` (pixtral.cu) against `Tower::encode_chw` (pixtral.cpp) on
   the same synthetic tower and the same picture, at the family's bars. **C1 is fixed, so this test can now run
   and is the device backend's gate** - it should specifically cover the recompute attention (a picture with
   more than one patch, where the old kernel wrote OOB) and the new `encode_device` guards (N3). The matmuls
   are bit-identical by construction; the rms norm's shared-tree reduction matches the CPU's sequential order
   at blockDim 1, and the family's bars (1e-5 f32, the NC BAR's 1.5e-2) absorb the rest, as they do for gdp.cu's
   and mtp.cu's norms. If the manager wants the tree-side arm I2 discusses, it is a restructuring of pixtral.cu
   (launches split out, kernels exposed, stub extended) - the manager's call; the comment no longer claims it.
2. **A real-mmproj encode** - open the published mmproj with `mmproj_open`, load a `Tower`, encode a real
   picture, and check the rows against the reference (llama.cpp tools/mtmd or a Pixtral forward). The I1 fix
   proves the reader's logic against a synthetic file; the real file settles REPORT's open questions 1 and 2
   (the `patch_conv` shape, the two non-standard keys) against real bytes.
3. **The external vision-process half** (D-012): the tower answers rows; splicing them into the prompt at each
   picture's IMG1 `start`, or answering an SVE1 embeddings file plus the token count, is the server's / the
   Model's (N1.1 / N1.5), not this job's.

## Rules compliance

No GPU work (no CUDA / HIP test binary run, no engine built or run, no nvidia-smi; the CUDA build was
compile-only). Relative paths only for the tree; the build inputs are the brief's own sanctioned commands (the
nvcc path, the HIP check's exact command with its two toolchain paths). Scratch under `./scratch/fixwork/`
only (configure / build logs, the two build trees). One disclosure: a stray `(cd scratch/fixwork; true)`
subshell fragment ran once as part of a build command - a no-op inside the worktree that touched nothing; every
other directory change was the tool's `workdir` parameter, never `cd`. No `git stash`, no `pkill -f` /
`pgrep -f`; no sub-agents; no questions asked; `git add` named files (never `-A`); one commit per fix, then
this report; no Co-Authored-By / Claude-Session / Assisted-by lines; commits on the local branch, not pushed.
`serve/qfn_engine.py` untouched; nothing under `src/`, `serve/`, `engines/` or `include/` moves in any of the
eight commits.