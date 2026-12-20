# REPORT-gl0-4-shared.md — job gl0-4-shared (GL0.4's five shared rows into the shared registry + the MMQ read assessment)

Base 0e4b8092a (saguaro/q1-gl0-4-shared, after the gl0-4-linear review). Commits: e84575e69 (the shared
files + CMake wiring), 382d211e6 (the bitwise parity test), b5e2138a6 (models/glimmer links the shared
library; the family-local copies leave), cf9c84714 (C1, the GPU sandwich's null-weight guard), 469060ff5
(the registry entries), this REPORT. CPU only for every numeric result and compile-only for the two
toolchain checks: no GPU runs, no card time, no engine runs — the on-card parity is listed below as the
manager's. The manager's ruling this job carries out (PLAN-gl0-4-shared.md, answering ref/gl0-4-BLOCKED.md
F1/F2): GL0.4 stands as delivered for GL0 (correctness); this job moves the five rows DESIGN-glimmer-shared.md
marks shared into src/kernels/ + the registry with a bitwise parity test, and assesses QFN's MMQ kernels for
the prompt reads per shape.

## What changed

**The move (F2's five rows).** The five rows DESIGN-glimmer-shared.md marks shared — the embedding read with
its weightless RMS-norm (:27), the fused [q, gate, k, v] GEMV/GEMM (:28), the fused norm + residual +
quantise (:34), SwiGLU (:35) and the q8_1 activation quantise (:36) — moved from models/glimmer/kernels/
into the shared lane, with the gemv / gemv_q / rms_norm / silu_mul entries they are built on (the fused
entries are compositions of them; qkv_gate is one quantise + four gemv_q, swiglu is silu_mul + the
quantise, sandwich is two norms + the residual + the quantise):

- `include/maya/kernels/glimmer_linear.hpp` — the API (from linear.hpp): the stable ggml type ids, the
  q8_1 format helpers, quantize_q8_1 / gemv / gemv_q / qkv_gate / swiglu / silu_mul / sandwich /
  rms_norm / embd_norm. Namespace maya::kernels (the shared convention); the sandwich doc now names the
  null-weight semantics (C1).
- `include/maya/kernels/glimmer_linear_body.inc` — the one body both backends run (from linear_body.inc):
  the GGUF block decodes transcribed from ggml-quants.c at 3cf03257 with the MIT notice verbatim (D-043),
  the q8_1 butterfly's add order, ref.py's norm op order. The body macro is GLM_LINEAR_DEVICE, named apart
  from the frozen family-local copy's GL_DEVICE so the two bodies can never collide in one translation
  unit.
- `src/kernels/cpu/glimmer_linear.cpp` — the CPU backend (from linear_cpu.cpp), in maya_kernels_cpu.
- `src/kernels/cuda/glimmer_linear.cu` — the CUDA / HIP single source (from linear.cu), in maya_kernels
  (the HIP GLOB picks up its language; no per-file fp-contract flags, as linear.cu had none). It now
  carries the C1 fix (below).
- The code is identical to models/glimmer/kernels/ as GL0.4 delivered it, modulo the namespace and the
  macro rename — verified by diffing the code lines of each moved file against its original (the only
  differences: the namespace, the macro name, the include paths, the throw/check message strings, and
  comments). models/glimmer/kernels/ is deleted; models/glimmer links the shared library through its own
  target (DESIGN-glimmer-shared's mechanics: "models/glimmer links it through its own target, never the
  reverse") — glimmer_linear is now an INTERFACE target: maya_kernels on the CUDA / HIP build,
  maya_kernels_cpu on the CPU one. The family's two test modules moved to the shared API (maya::kernels)
  with every check and assertion untouched.

**The bitwise parity test (the move's pin).** `src/kernels/glimmer_linear_local_ref.hpp` freezes
models/glimmer/kernels/ as GL0.4 delivered it (linear.hpp's enum + inline helpers, linear_body.inc
verbatim under its own GL_DEVICE, linear_cpu.cpp's entries inlined; the three files' contents under one
#pragma once, glimmer::kernels kept) — stitched from the pre-move sources by exact line ranges, so it is
the family-local version, not a retelling. `src/kernels/glimmer_linear_parity.cpp` holds the shared CPU
backend against that frozen version entry for entry on identical inputs, memcmp on every output — the
house pattern (quantize_act_parity.cpp: "THE CHECK IS ON THE BYTES"; a value comparison would pass a
reordered sum the goldens' 1e-5 bar would never see). Registered in ctest as glimmer_linear_parity.
The reference is a reference, not code the build runs: if the shared side's bits must ever change, this
snapshot is what the change is measured against, and the test's failure is the conversation.

**C1 (the review's one correctness bug, fixed before any card run).** The GPU sandwich_kernel dereferenced
a null post_w/pre_w (linear.cu:185,195) while the CPU backend tolerates a null weight as 1.0 and the
family's golden-parity test passes pre_w = nullptr at l_out — a device null deref at layer 0's l_out on
the first card check. The guard now matches rms_norm_kernel's (post_w ? post_w[i] : 1.0f,
pre_w ? pre_w[i] : 1.0f), and glimmer_linear.hpp's sandwich doc names the semantics. Compile-only checks
here: the HIP syntax check passes 1 of 1 with the file named, and nvcc 13.1 -arch=sm_75 compiles it
clean; the CPU backends are untouched (the parity test's null-weight sandwich cases were already green).

**The registry entries (F1's registry side).** tools/gen_kernel_registry.py's variant table gains one
portable variant per shared row — embd_norm, qkv_gate, sandwich, swiglu, quantize_q8_1 (16 variants over
10 ops now) — each naming the kernel it is and the row's story. Portable-only is the honest table: every
one of the five runs on every backend as delivered, and no capability-specific variant of these five
exists to register — the reads' MMQ is QFN's kernels as they are, registered once under prompt_mma_i8
(see the assessment below), not re-registered here. The cards' picks for the five fall to the portable
variant with one log line, never an abort (D-005 / PLAN item 3). Regenerated
include/saguaro/config/kernel_registry_generated.hpp (the fat-binary target lists are unchanged); the
existing five ops' picks are untouched (the entries append; registration order is the tie-break).

## MMQ for prompt reads — the per-shape assessment (the plan's item 2)

The plan: "take QFN's registry kernels (mmq_kq_lib.cu / dp4a_mmq.cu / q8_sm60.cuh - our own code) as they
are where the shape fits; say in the REPORT, per shape, where it fits and where it does not."

What "as they are" landed as: the three QFN kernels are the engine's, and they are used as they are by
the engine's prompt path and carried by the registry's existing variants — this job adds no new MMQ code
(the plan says take them as they are, not write them) and the GL0 shared library takes no engine
dependency (GL0 is "no runtime dependency"; the engine links the shared kernel, not the reverse; and
dp4a's own gate is an opt-in env knob this job must not wire into a family path). The registry's new
qkv_gate entry names them as the reads' MMQ, with the shared portable path as the fallback that covers
every shape on every card. Only engines/qfn (this tree's QFN engine — the plan's "our own code") and the
existing ggml notices were read; no Project Maya / peasantsmith code was read or ported (D-043).

The read shapes (rows = tokens; prefill reads run to the context length and batch conversations, decode
/ verify are rows 1..16):

- Glimmer 30B (PLAN-glimmer §4:221's fused row 4096 + 4096 + 256 + 256; hidden 6656, FFN 19968): qkv_gate
  6656 → 4096 q + 4096 gate + 256 k + 256 v; o_proj 4096 → 6656; ffn up/gate 6656 → 19968; down 19968 →
  6656. Every k is a multiple of 256 (6656 = 26×256, 19968 = 78×256, 4096 = 16×256, 256 = 1×256).
  Weights: Q4_K published default, Q8_0 option, UD IQ4_NL / IQ4_XS.
- Qwen3.8-27B (DESIGN-glimmer-shared :13-19; hidden 5120, FFN 17408, 24 Q : 4 KV of head_dim 256, gate
  fused into the Q projection): q 6144 = 24×256, k/v 1024 = 4×256, k 5120 = 20×256, FFN 17408 = 68×256 —
  every dimension a multiple of 256. Weights: Q8_0.

### mmq_kq_lib.cu — llama.cpp's MMQ for the K-quants (Q4_K / Q5_K / Q5_1 / Q6_K), the engine's saguaro_kq_run

- FITS, shape-wise, for the K-quant reads: Q4_K (Glimmer's default) and Q6_K; every k above is a multiple
  of QK_K = 256, the K-quant MMQ tiling's step (the same constraint dp4a's shape_ok states); rows are
  arbitrary — MMQ tiles the tokens, which is its ground.
- DOES NOT FIT: Q8_0 reads (the library is the four K-quant instances only — Q8_0 is not among them, so
  the 27B's Q8_0 reads are out for it); UD IQ4_NL / IQ4_XS reads (same); and it does not fit as a
  dependency of the GL0 shared library at all — it is a dlopen runtime library carrying the engine's CUDA
  context (ggml_backend_cuda_context; MODEL-UPDATE Phase 1's on-demand load, ~3.8 MB of sm_60 code kept
  out of the engine's startup), and GL0 is "no runtime dependency". Its as-is use is the engine's prompt
  path (moe_mmq.cu's Context::run opens it for models with these experts — the registry's prompt lane),
  unchanged.

### dp4a_mmq.cu — the Pascal int8 dp4a tiles (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0; q8_1 padded to pad512; 64 weight rows × 32 token columns; weights read once per 32 tokens)

- FITS, shape-wise, for every Glimmer 30B read shape on Pascal: Q4_K / Q6_K / Q8_0 reads with k a
  multiple of 256 (Q5_1 / Q8_0 need only % 32); rows arbitrary (the token tiling). This is the P40's
  (sm_61) path, and the registry already carries it as prompt_mma_i8's portable variant ("the dp4a MMQ
  tiles (dp4a_mmq.cu - the sm_61 path today)") — taken as they are, unchanged.
- DOES NOT FIT: every non-Pascal card — active() requires every visible CUDA card to be compute
  capability 6.x and the HIP build compiles stubs, so T4 (sm_75) and gfx1201 take the mma / WMMA prompt
  paths (prompt_mma_i8's sm_75+ variant, prompt_wmma's gfx12 variant), not this; UD IQ4_NL / IQ4_XS
  reads (not among the tiled kinds); and it is opt-in / KL-bounded by its own rule (SAGUARO_MMQ_DP4A=1;
  "it never joins an exact arch-default table") — so the automatic read path stays the shared portable
  GEMV, and the tile is what the engine's prompt path takes under that gate. Its q8_1 is also the padded
  layout (dp4a::quantize, pad512), not the shared kernel's unpadded q8_1: a read path taking the tile
  takes the tile's quantiser with it, as they are — the two block formats are not interchangeable.

### q8_sm60.cuh — the Q8_0 decode GEMV for GP100 (sm_60), on the SAGUARO_Q8_PACKED planes

- DOES NOT FIT the prompt reads, on both counts: it is a decode GEMV (rows own weight rows, one
  activation window staged in shared — the rows dimension is weight rows, not tokens), and it reads QFN's
  conversion-time packed planes (int8 row-major + one fp16 scale per 32), not the GGUF Q8_0 blocks
  (34 B / 32) the shared library takes as-is. Taking it for a read would mean packing the weights at
  load (a conversion, not "as they are") and inverting the op's shape.
- Its as-is use is QFN's sm_60 Q8_0 decode path (native_mmvq.cu includes it; on by default on the sm_6x
  cards since PA9) — unchanged; GL0.4's decode / verify (rows 1..16) is the shared gemv / gemv_q portable
  path on every card, and the registry's five entries answer every class with it.

### The remaining shapes

- Decode / verify (rows 1..16): MMQ does not apply (its ground is the reads); the shared portable path
  runs on every card; Q8_0 decode on sm_60 is QFN's q8_sm60 through native_mmvq, as they are.
- UD IQ4_NL / IQ4_XS reads (Glimmer's UD files): neither MMQ tiles them; the shared portable gemv_q
  covers them (the library accepts both types — GL0.4's type table), and the engine's IQ lane
  (iq_kernels.cu) is a separate registered family.
- The 27B's reads on T4 / gfx1201: the engine's registered prompt paths (prompt_mma_i8's mma_i8 variant;
  prompt_wmma's gfx12 variant) carry them, with the shared portable path as the fallback; the shared
  qkv_gate entry's per-output weight pointers already cover the 27B's fused-Q packing (DESIGN :28's "one
  entry with per-output weight pointers covers both packings").
- Where the shape fits as they are today: on the P40 (sm_61), every K-quant + Q8_0 read shape fits the
  dp4a tile — registered, engine-used, opt-in-gated; everywhere else, and for the types the tiles do not
  cover, the shared portable path is the read path. The read benchmark (rows > 16, portable vs MMQ) is
  the manager's card check below.

## Tests run, with results

All CPU-only; the two toolchain checks compile-only; no GPU, no engine, no nvidia-smi (CUDA_VISIBLE_DEVICES
untouched, no GPU binary run):

- `glimmer_linear_parity` (new) — **151 checks, 0 failed**: quantize_q8_1 over sizes 32/256/512 × rows
  1/2/3/16/17 plus the scale-clamp and butterfly edges (all-zero blocks, 1e30, 1e-30) and the
  row-never-spans-rows slice; gemv / gemv_q over all twelve types × rows 1/2/16/17 (17 crosses the GPU's
  ≤16-row launch boundary); qkv_gate's xq + all four projections; swiglu / silu_mul with and without
  actq; sandwich weighted, post_w-null, pre_w-null (the l_out case), both-null, no-quantise; rms_norm
  weighted and weightless; embd_norm over all twelve types. Bitwise (memcmp) shared vs the frozen
  family-local version.
- `glimmer_linear_test` — **1247 checks, 0 failed** (the family's synthetic module, now on the shared
  API): the type table; the body's decodes against maya/artifact/dequant.hpp block for block on random
  bytes for all ten quantised types; the q8_1 format against an independent recomputation + round trip;
  every type through synthetic tensors in both activation forms against maya's decode dotted in double;
  rows 1 vs 16 row for row on both paths; the fused entries bitwise against the compositions they fuse;
  embd_norm over every type.
- `glimmer_linear_fixture_test` — **94 checks, 0 failed** (the golden parity, now on the shared API):
  worst rel **4.55e-07** on the tiny trunk and **3.29e-07** on the 2-block slice at the 1e-5 bar; the
  q8_1 path **2.96e-02** at its 0.1 format bar — the figures identical to GL0.4 as delivered, which is
  the move's proof on the goldens' ground.
- `glimmer_ref_test` — **246 checks, 0 failed** (68 seams; GL0.1's, unaffected). `glimmer_fixtures` —
  green.
- `tools/test_kernel_registry.py` — **24/24 OK**: the committed header is what the generator gives, the
  class table equals the tree, every op (now ten) carries exactly one portable variant, the needs draw
  from CFG-5's twelve, the pick table for the plan's five cards answers unchanged, the fat-binary lists
  unchanged, the fallback one line never an abort.
- The engine's `kernel_registry_test` (the compiled-side pin of the registry this job changed; CPU-only,
  not named by the plan — run as the consumer check of the registry edit): compiled standalone (g++,
  three TUs, no engine build) — **OK**: the plan's cards' picks, the class tree, the build-target lists
  (15 CUDA / 8 HIP, unchanged) and the fallback all answer as before; the new entries are additive.
- **CUDA sm_75 build** (compile-only): `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/
  bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` compiles the moved glimmer_linear.cu into maya_kernels (flags
  carry `--generate-code=arch=compute_75,code=[compute_75,sm_75]` + PTX; the object carries the fatbinary
  and the sm_75 markers) and links glimmer_linear, glimmer_linear_test, glimmer_linear_fixture_test and
  glimmer_linear_parity clean — zero warnings from the new files (the log's 23 nvcc warnings are all
  pre-existing: exl3.cu 14, glm_fast.cu 8, glm_ffn.cu 1).
- **HIP syntax check** (the plan's literal command): **92 of 92 clean for gfx1201** — the 91 of the
  gl0-4-linear run plus the moved src/kernels/cuda/glimmer_linear.cu, which the tool's src/ glob now
  covers (the review's I2 — "the plan's literal command misses the family source" — is resolved for this
  file by the move: it lives under src/ now). With the file named after the C1 edit: 1 of 1 clean; and
  nvcc 13.1 -arch=sm_75 compiles the C1-edited source clean standalone.

## Deviations and decisions

- **The move is a relocation, not a rewrite.** The code is identical to GL0.4 as delivered modulo the
  namespace (glimmer::kernels → maya::kernels), the body macro (GL_DEVICE → GLM_LINEAR_DEVICE), the
  include paths, the message strings and comments — verified by diffing code lines per file. The family's
  two test modules kept every check and assertion (only the include + using-line moved); the figures
  above are identical to GL0.4's.
- **"Take QFN's registry kernels as they are" landed as registry pointers + the engine's existing use**,
  not as calls from the shared library: engines/qfn is the engine (the engine links the shared kernel, not
  the reverse), GL0 is "no runtime dependency" (mmq_kq_lib is a dlopen runtime library), and the dp4a tile
  is opt-in / KL-bounded by its own rule (its gate is an env knob this job must not wire into a family
  path). The per-shape assessment above is the plan's deliverable; no MMQ code was written or ported.
- **The frozen family-local reference is the move's pin, by design.** glimmer_linear_parity compares
  against a snapshot, so any future bit change in the shared kernel fails it until the snapshot is
  consciously updated — that is the test's purpose (the plan: "bitwise where the math is the same").
- **The engine's kernel_registry_test was run outside the engine build** (standalone g++, three TUs): the
  plan does not name it, and building engines/qfn needs the SAGUARO_QFN sub-build; the test is CPU-only
  and header-driven, so the standalone compile is a faithful run of the same pin. It is green.
- **BLOCKED.md (the gl0-4-linear one) is untouched** — the manager's file (the review's process note
  reserves its deletion for the manager); F1/F2 are ruled on by PLAN-gl0-4-shared.md and carried out here.
- **N2 (the D-043 LICENSES line) carries over**: the in-file MIT notice is the tree's convention (every
  ggml transcription relies on it; LICENSES/THIRD-PARTY carries no ggml entry for any of them); this job
  followed it and did not make the root-file edit. The question stays the manager's.

## Open questions

1. N2 above — a LICENSES/THIRD-PARTY line for lifted kernels, or the in-file notice stays the convention.
2. GL0.3a's QK-norm row (DESIGN :29) is also marked shared: rms_norm now lives in the shared lane (it
   moved with the library); GL0.3a should link the shared entry rather than write a family-local copy —
   noted for the next job, not this one.
3. The GL1 runtime's read dispatch (when the family ships on the runtime): the registry's qkv_gate op is
   the pick point; whether the family's reads dispatch to the engine's MMQ paths per card (the P40's dp4a
   tile under its gate, the mma / WMMA paths on T4 / gfx1201) or stay on the portable path is GL1's card
   work, with the benchmark below as its input.
4. q8_1 bit-exactness against llama.cpp's quantize_q8_1 remains unverifiable in this worktree (the review's
   N1: the committed goldens pin the F32 path; the pinned llama.cpp sits outside the worktree) — the card
   check below.

## What the card checks must prove later (the manager's — none ran here)

1. **GPU kernel parity on the card**: the shared CUDA / HIP backend (src/kernels/cuda/glimmer_linear.cu,
   now with the C1 fix) against the committed goldens (tiny + slice) at the 1e-5 bar on the f32 path —
   glimmer_linear_fixture_test runs unchanged on the GPU build; the l_out seam's pre_w = nullptr no longer
   derefs null.
2. **The GPU's bitwise parity against the frozen family-local version** — the GPU-side counterpart of
   glimmer_linear_parity (the plan's "bitwise where the math is the same" on the card): the GPU backend's
   blocks and dots against the same frozen reference the CPU test holds.
3. **q8_1 bit-exactness on the card** (the butterfly's real warp behaviour; the review's N1).
4. **The real Q4_K slice's run** — glimmer_linear_fixture_test takes [model.gguf] [golden.gld] and runs
   unchanged; the slice exists (MANAGER-NOTE.md) but its goldens do not yet (GL0.1's F1: the llama.cpp CPU
   reference logits on the slice + the Q4_K dequantizer in gguf.py — the manager's).
5. **The read benchmark**: rows > 16 — the portable ≤8-row chunked launches vs QFN's MMQ where the shape
   fits (the dp4a tile on the P40 under its opt-in gate; the engine's mma / WMMA paths on T4 / gfx1201),
   and qkv_gate at the 30B's real row counts (4096 + 4096 + 256 + 256).
6. **embd_norm's host path on the card build** — the gather + weightless RMS-norm and the Q4_K host row
   dequant's cost/benefit at the 30B's vocab.
7. The engine's `kernel_registry_test` in the engine's own build (registered there; this job ran it
   standalone — green) and the five new ops' picks on the card classes (all fall to the portable variant
   with one log line, never an abort).