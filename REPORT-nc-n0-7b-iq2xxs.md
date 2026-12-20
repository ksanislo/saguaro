# REPORT-nc-n0-7b-iq2xxs - unsloth's UD-IQ2_XXS / UD-IQ3_XXS expert types in the NemoChonk MoE library

Job: PLAN-nc-n0-7b-iq2xxs.md (base nc-n0-7 at the ninth review 81f7ea668). Run: coder, unattended, 12-19.
Three code commits + this report; no GPU touched (no CUDA/HIP binary run, no engine, no nvidia-smi); CPU-only
tests; relative paths only inside the worktree, the sanctioned toolchains
(/data/llm/toolchains/{rocm-7.1-syntax,llama.cpp-3cf03257}, /usr/local/cuda-13.1 - the manager's 12-19 note)
read only for the compile checks; no sub-agents; no questions asked; no attribution lines.

## What was built

The five expert weight formats unsloth's UD-IQ2_XXS (26.76 GB) carries in its expert tensors - IQ2_XXS, IQ2_XS,
IQ2_S, IQ1_S (ref/ud-iq2xxs-header.txt's exps row: 25 / 9 / 9 / 13 tensors) - plus IQ3_XXS, in scope per the
plan's manager note (UD-IQ3_XXS, 41.4 GB). All five take ggml's Q8_K activations (verified first-hand against
the pinned 3cf03257's dispatch table, ggml/src/ggml-cpu/ggml-cpu.c:215's type_traits_cpu: IQ2_XXS ->
ggml_vec_dot_iq2_xxs_q8_K / Q8_K, and the same for IQ2_XS / IQ3_XXS / IQ2_S / IQ1_S), so they join Q2_K /
IQ3_S on the library's exact-int Q8_K path.

- **moe_types.hpp** - kTypeIQ2_XXS = 16, kTypeIQ2_XS = 17, kTypeIQ3_XXS = 18, kTypeIQ1_S = 19, kTypeIQ2_S = 22
  (the pinned ggml/include/ggml.h:406-412's ids); 256-value blocks of 66 / 74 / 98 / 50 / 82 bytes (the pinned
  ggml-common.h's block_iq2_xxs / _iq2_xs / _iq3_xxs / _iq1_s / _iq2_s static_asserts; cross-checked against
  ggml_row_size by the ggml test and against sizeof by the parity test); type_supported / row_bytes take them.
- **moe.hpp (CPU core)** - quantized() and act_q8_K() take the five; decode_row gains the five cases, ggml's
  dequantize_row_iq2_xxs / _iq2_xs / _iq2_s / _iq3_xxs / _iq1_s op for op (ggml-quants.c:2488-2673: the
  32-value group's grid bytes under ksigns_iq2xs / kmask_iq2xs, the group scales from the top bits (IQ2_XXS,
  IQ3_XXS) or the scale bytes (IQ2_XS, IQ2_S), IQ2_S's qs[64] = 32 grid + 32 sign bytes and qh's two grid bits
  a lookup, IQ1_S's dl*(grid + delta) with the qh bit 15's delta sign and IQ1S_DELTA = 0.125f); wblock256
  gains the five block dots, ggml-cpu's generic rows step for step (quants.c:906-1200: exact int32 group sums
  - grid bytes 8/25/43 for the iq2 formats, 4..62 for IQ3_XXS, +-1 for IQ1_S, against codes of +-127 and the
  group scales' ints, far inside int32 - IQ1_S's delta term reads the Q8_K activation codes' 16-value sums,
  quantize_row_q8_K_ref's bsums, derived from the codes in-block, the all-zero block's stale bsums harmless
  under d = 0 as in ggml); qrow_dot applies the generic rows' own final step once a row (qrow_tail: 0.125f the
  iq2 formats, 0.25f IQ3_XXS, 1.0f the rest - x * 1.0f is the identity, the existing types' bits do not move,
  and the 11514 golden-seam checks pass bit-identically). moe_forward's 256-contraction guard names the Q8_K
  set (act_q8_K's extension admits the five automatically).
- **moe_gpu.cu (device)** - act_q8_K_d / row_bytes_d take the five; wblock256_d mirrors the CPU's five block
  dots op for op (the f16 loads and the little-endian aux32 / scale loads as byte loads, the same int32 group
  sums, IQ1_S's bsums derived in-block); qrow_dot_d applies qrow_tail_d; the experts' dispatch grows to the
  9x9 launch (launch_expert_down's five new TD branches, moe_gpu_run's five new TU branches); up_ok / down_ok
  and the 256-contraction guard take the Q8_K set. The dense path is unchanged (F32 / F16 / BF16 / Q8_0; the
  device's dense refusal of the quantised types stays as scoped in nc-n0-7's I5). The expert_kernel's shared
  memory needed no change: the (lat/32, fexp/32) float scale sizing is the Q8_0 worst case and the Q8_K types
  need less; IQ1_S's bsums are block-local.
- **moe_iq1s_grid_d.h + tools/nemochonk/gen_iq1s_grid.py** - IQ1_S's grid for the device: ggml-common.h
  compiles iq1s_grid for the C / C++ impls only (the CUDA / HIP impls take the packed iq1s_grid_gpu the dp4a
  kernels use - QFN's IQ1_S path is Q8_1/dp4a, a different activation rule and packing, so there was nothing
  to reuse from QFN either; the format facts came from the pinned MIT sources), and the device mirror of
  ggml-cpu's generic row reads the same 8 int8 values per index as the CPU core, so the device gets a verbatim
  generated copy: 2048 uint64 entries, match-checked entry-for-entry against the source (the generator
  re-runnable, prints the count and range-checks).
- **nemochonk/ref/fixture.hpp** - row_bytes takes the five types' block sizes (the reader's byte-size view the
  parity test's GGUF round trip reads; its decode still refuses them - the test reads raw bytes and the library
  decodes). Needs git add -f (the shared clone's exclude ref/ rule, the ninth review's N4, confirmed again).
- **Tests** - see below.

Format provenance (D-043): every layout, grid and row is the pinned llama.cpp's MIT source - third_party/ggml/
ggml-common.h (byte-identical to the pin's copy, diff -q re-run) for the block structs and tables, the pinned
toolchain checkout for the dequantize_row_* / generic vec_dot rows and the dispatch table, quoted in comments
with line numbers. No requantizing anywhere (the library reads the published formats as offered). No SAGUARO_*
knobs (CFG-2). serve/ include/ src/ engines/ untouched (0-line diffs); serve/qfn_engine.py untouched, no
generator run owed.

## Tests run and their results (CPU-only: CUDA_VISIBLE_DEVICES= + TMPDIR=scratch/tmp, logs scratch/n0-7b/)

Built with -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257 (the sanctioned pin; FetchContent would
need the network): configure rc 0; the four test targets build 0 warnings 0 errors (build.log, build3.log;
build3 re-built at the committed HEAD - no-op).

Run one at a time, the plan-named modules only (the full ctest not re-run per that rule; the diff is additive
under models/nemochonk + the two test files + fixture.hpp's switch cases, so the base tests' inputs are
untouched):

- **nemochonk_fixtures**: rc 0 (ctest-fixtures.log).
- **nemochonk_ref_test**: 2/2 (ctest-ref.log; includes the fixtures setup).
- **nemochonk_moe_parity_test**: **11591 checks, 0 failed** (parity.log; was 11514 - the +77 are the new
  iqxxs() checks; every golden seam of both layouts - blocks 2/3/5 and the MTP block 7, router / latent /
  experts / shared / ffn_out - passes bit-identically to before, and the Q2_K file's mixed-layer round trip
  still passes). iqxxs(): the five types' block sizes vs the block structs; known-answer blocks (d = 0.25
  exact in f16, one grid byte set, every checked value reading the grids' entry 0 / 1 - whose bytes are
  ggml-common.h's first two entries, verified in Python first, scratch/tmp/table_check.py - checked
  bit-exactly in both blocks of the row: IQ2_XXS / IQ2_XS / IQ2_S's [0] = 1.34375 and the rest 0.25, IQ3_XXS's
  [0] = 1.25, IQ1_S's [0] = 0.28125 / [1..] = -0.21875, IQ1_S's all-zero block -0.21875 everywhere); random
  rows' dense_mm / expert_up against a naive f64 view of the decoded weights and the Q8_K-rounded activations
  (rel <= 1e-5 per type) with expert_down == dense_mm; the 256-contraction guards' throws per type (up at lat
  64, down at ffn 32); a whole synthetic layer with IQ2_XXS up / IQ1_S down (contractions 256) finite with
  picks in range; and the mixed-layers GGUF round trip (blk.0 IQ2_XXS up / IQ1_S down, blk.1 the reverse) with
  the per-tensor types read from the file, the tensor bytes checked, and acc == the picks' up -> down composed
  on the file's types.
- **nemochonk_moe_ggml_test** (linked with the pinned ggml-base / ggml-cpu): **697 checks, 0 failed**
  (ggml.log; was 325). Per new type - IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS, rows quantised by ggml
  itself (the IQ2_XXS / IQ2_XS / IQ1_S quantizers require an imatrix, ggml_quantize_requires_imatrix; a
  uniform 1.0f one, which leaves their searches as they are): decode vs ggml's to_float **bit-exact**,
  activation codes vs quantize_row_q8_K_ref **bit-exact**, **64/64 rows bit-exact vs ggml-cpu's generic
  vec_dot_iqX_q8_K rows** (x86), runtime vec_dot rel 7.9e-9 .. 1.5e-8 (<= 1e-5 bar). Plus the Q8_K dispatch
  check (the five's vec_dot_type == Q8_K, read from the pinned table at runtime), the ggml_row_size checks,
  and three mixed expert pairs through up -> relu^2 clamp -> down against the generic rows composed
  (IQ2_XXS/IQ2_XXS, IQ1_S/IQ3_XXS, IQ2_S/IQ2_XS - the last two crossing the delta-term and the two-scale-group
  formats). The pre-existing Q2_K / IQ3_S / MXFP4 / Q8_0 rows and pairs pass unchanged.
- **nemochonk_moe_fake_test**: **73 checks, 0 failed** (fake.log - unchanged; its plan and copies are
  type-generic).

Compile checks (build only; nothing ran on a card):

- **nvcc 13.1.115** `-arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml -I include`
  on moe_gpu.cu: **0 warnings, 0 errors** (nvcc-sm75.log; the 3,818,768 B object - the 9x9 dispatch's
  instantiations, up from the 939,992 B 4x4 object; the object size is the one thing to watch if the manager's
  CUDA build times grow).
- **CMake CUDA build** scratch/build-n0-7b-cuda (-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75, the prior run's shape):
  nemochonk_moe (moe_gpu.cu + moe_buffers.cpp with the GPU half on) and the three nemochonk test binaries -
  **rc 0, 0 warnings** (configure-cuda.log, build-cuda.log). This is the CMake path nc-n0-7's D2 fixed; it
  still compiles through.
- **HIP syntax check, gfx1201**: the plan's command
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  - **91 of 91 clean** (hip-syntax.log; the tool's default set is src/'s HIP sources). The tool's default glob
  does not reach models/, so the family's files were checked explicitly as the prior runs did:
  `... models/nemochonk/moe/moe_gpu.cu models/nemochonk/moe/moe_buffers.cpp` - **2 of 2 clean**
  (hip-syntax-family.log). The new device code adds no arch-gated instruction (byte loads, shfl-free scalar
  int dots, the generated grid as a __device__ constant).

## Scope decisions and open questions

1. **Expert types only - the dense K-quants are not in this job.** The header's attn/mixer row (F32 328,
   Q4_K 32, Q5_K 81, Q6_K 71, Q8_0 88) and other row (F32 270, IQ4_XS 2, Q4_K 7, Q5_K 57, Q8_0 56) carry
   dense (non-expert) tensor types. The plan names "the expert-weight formats" and the manager's note scopes
   the files' expert types (IQ3_XXS / IQ2_XXS, "both Q8_K activations"); the routed experts are the header's
   exps row (IQ1_S / IQ2_S / IQ2_XS / IQ2_XXS), which is what this job implements. The library's type set does
   not include Q4_K / Q5_K / Q6_K / IQ4_XS, and moe_forward's type_supported check **refuses them loudly**
   (no silent misread - wval()'s BF16 fall-through is unreachable for them). If the real UD-IQ2_XXS file's
   gate / latent / shared-expert tensors turn out to be K-quants - the header's "other Q5_K 57" is suggestive
   (28 layers x 2 shared-expert tensors + MTP is 57-58, but the aggregate header maps no names to tensors) -
   running a whole file would need dense K-quant variants as a follow-up; that is a manager scope call, the
   same shape as UD-Q2_K_XL's. A name-level header read of the published file would settle it.
2. **No goldens exist for the five new types** (the tiny fixtures stay MXFP4 / Q8_0; the Q2_K file's goldens
   do not cover them) - same standing as nc-n0-7's IQ3_S: the bit parity here is against llama.cpp's own rows
   (the ggml test), and the real-weight / NC BAR obligations stand for the manager's card checks.
3. **IQ1_S's delta term** reads the activation codes' 16-value sums (ggml's bsums). The library derives them
   from the codes instead of carrying a bsums array (the values are identical - quantize_row_q8_K_ref's
   bsums are exactly the codes' 16-sums - and the all-zero block's skipped bsum fill is harmless under d = 0,
   as in ggml). The ggml test's IQ1_S rows are bit-exact against the generic row, which reads ggml's bsums,
   so the derivation is proven on the CPU; the device's mirror of it is card-owed below.
4. **The 9x9 expert dispatch** (81 expert_kernel instantiations) is the mechanical extension of the 4x4 the
   ninth review verified; the object grew 939,992 -> 3,818,768 B. If that hurts the manager's CUDA build
   times, the Q8_K types could later share one kernel with a runtime decode switch (the CPU core's shape) at
   the cost of the per-type template structure - a call for the manager, not made here.

## GPU work owed to the manager (card checks - none run here)

1. **Real-weight parity** of the five types against the published UD-IQ2_XXS / UD-IQ3_XXS files: regenerate
   the goldens from llama.cpp's seams on the real files and run the NC BAR (rel <= ~1.5e-2 per seam, the
   near-tie pick rule), per ref/PLAN-nc-n0-7.md's NC BAR note.
2. **Device-vs-CPU bit parity on sm_75** for the 9x9 dispatch - in particular the five new block dots and
   IQ1_S's in-block bsums derivation + the generated iq1s_grid_d (the device path is the CPU path's bits up
   to FMA contraction, as nc-n0-7's device checks established for Q2_K / IQ3_S).
3. **gfx1201 hardware run** (the syntax check passes here; the run needs the card).
4. **The dense K-quant scope call** (open question 1) - a name-level header read of whichever published file
   the manager runs, then a scope decision / follow-up job.
5. **The toolchain-locations confirmation** carries from nc-n0-7 (the manager's 12-19 note sanctioned them;
   this run used exactly those paths, read-only, for the compile checks and the pinned-source reads).

## Files changed (commits)

- 88610a57e - models/nemochonk/moe/moe_types.hpp, models/nemochonk/moe/moe.hpp (the CPU core).
- bca66b0d3 - models/nemochonk/moe/moe_gpu.cu, moe_gpu.cuh, moe_iq1s_grid_d.h (generated),
  tools/nemochonk/gen_iq1s_grid.py (the device path + the generator).
- 84d5e7cc9 - models/nemochonk/tests/moe_ggml_test.cpp, moe_parity_test.cpp,
  models/nemochonk/ref/fixture.hpp (git add -f; the tests + the reader's byte sizes).
- this report - REPORT-nc-n0-7b-iq2xxs.md (git add -f).

Logs: scratch/n0-7b/{configure,configure-cuda,build,build2,build3,build-cuda,ctest-fixtures,ctest-ref,
parity,ggml,fake,nvcc-sm75,hip-syntax,hip-syntax-family}.log; scratch/tmp/{table_check,ka_check,moe_syn}
(the Python table / known-answer verifications and the CPU smoke build).