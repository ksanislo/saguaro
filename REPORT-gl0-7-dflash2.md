# REPORT-gl0-7-dflash2.md — job GL0.7 (Muse Glimmer 1.5 30B, the DFlash-2 drafter)

Base: saguaro/q1-gl0-5-head (which carries gl0-4 and gl0-5; the plan's input, merged first — this branch
builds directly on it at 362b6fe54). Commits: 1ee90deae (API + CPU backend + the synthetic test),
7b9c58f70 (the parity harness + the two graph facts it found), 20a2d1683 (the C++ golden-parity test),
70c2ac6ec (DRAFT-1), e85a12520 (the manager's: drop the ruled review papers), e51234504 (the CUDA / HIP
single source + CMake wiring + the toolchain checks), this REPORT. CPU only for every numeric result: no
GPU runs, no card time, no engine runs — the two toolchain checks the plan binds (the CUDA sm_75 build,
the HIP syntax check) are compile-only, and the on-card parity is listed below as the manager's.

## What was built

**models/glimmer/kernels/** — the DFlash-2 drafter, one API over two backends:

- `dflash2.hpp` — the GL0.7 API. The drafter is llama.cpp 3cf03257's `src/models/dflash.cpp`
  (VARIANT_DFLASH2 — the selector_meta path: the grouped dynamic convolutions and the candidate
  selector) generalised from QFN's Dflash2Drafter to this geometry, and **the geometry is parameters**
  (DESIGN-glimmer-shared.md's GL0.7 row — family-local now, written parameterised so promotion is a
  move): hidden 6656, FFN 19,968, 5 layers, 32 Q / 8 K/V heads of 128, block 16 (the anchor + 15
  masks), non-causal block attention, SWA 2048, taps at the target layers [2, 14, 26, 38, 50] (fc
  33,280 → 6656), selector rank 256 / top-k 16, conv kernel 2 / group 16 — read from the `dflash`
  GGUF's DFlash2 keys (`DFlash2Geometry`, `dflash2_gate_ok`). The drafter has **no embedding or head of
  its own** — the plan's "the target's embedding and head are shared, including under TP": `df2_embed`
  gathers the target's embedding rows raw (no norm — the trunk's weightless embd norm is not the
  drafter's), and the head is GL0.5's entry (the logit scale + softcap epilogue and the vocab TP shard
  included); `Dflash2::select` runs it over the block's mask rows, and the TP split runs GL0.5's
  `head()` per member into the one window and merges (the tests hold the merged picks equal to the
  unsplit's, exactly).
  - **Weights**: the matrices (fc, the per-layer q/k/v/o/gate/up/down) are Q4_K as published — GGUF
    blocks in the caller's buffer, unmodified, read by GL0.4's `gemv` exactly as the trunk's are (the
    plan's "Q4_K matrices read from the GGUF (not DF2P)"). The conv projections, the conv bases, the
    norms and the selector are BF16 in the published file and are **widened at load** (the plan's
    rule): `df2_widen_bf16` to F32 — exact, the CPU backend's and the sm_60/61 card's form — or
    `df2_widen_bf16_fp16` to FP16 with out-of-range values clamped (the sm_70+ card's form; QFN's
    gemm.cu precedent). Which form sits in VRAM is the runtime's (GL1) pick from these two.
  - **State (DRAFT-3's parts)**: the drafter's K/V ring — per layer, K and V, head-major
    `[kv_head][slot][head_dim]`, window + block slots (2048 + 16 at 30B) — and the position it has
    committed to. The block's own keys stay **out** of the ring, so a rejected draft leaves nothing to
    roll back (QFN's rule). `ring_bytes()` prices the ring in the library's f32 compute form; the
    runtime's FP16 ring is half of it (the plan's 42 MB at 30B). The taps staging (5 x 6656 FP16 a
    pending position) is the runtime's: the entries take the rows as f32.
  - The graph's contracts, each pinned first-hand against the pinned llama.cpp (see "The graph facts
    below"): the context update (taps → fc → enc norm → per-layer K (norm + rope) / V → the ring slot
    `pos % (window + block)`), the noise block (the anchor's and the masks' embeddings raw, through
    the layers: rms → dynamic conv (prepare) → q/k/v → q/k norm + rope → attention over the ring +
    the block's own keys, non-causal per the GGUF → o → conv (finish) + residual → rms → conv
    (prepare) → gate/up → silu*up → down → conv (finish) + residual), the head over the final norm's
    rows 1..block-1 with the **drafter's own** logit_scale / softcap keys (llama.cpp applies the
    target's output transforms to these logits because the selector reads them), and the selector's
    walk (the gate is `selector_hidden . row`; a candidate's score is its logit plus the codebook dot
    `succ[candidate] . (pred[prev] * gate)`; the pick is the argmax, ties to the lower candidate;
    prev = the pick; the first position's predecessor is the block's anchor; the probability is the
    pick's softmax over the row's k scores — QFN's df2_select's addition, the codebooks in f32).
  - **Numerics** follow the family's rule (linear.hpp's note): the CPU backend is the reference — a
    GEMV row accumulates f32 products in double and rounds once (GL0.4's gemv, the very entries the
    trunk runs), a norm is ggml-cpu's order, the attention and the walk's dots accumulate in double
    and round once (ref.py's convention — the one the goldens are held to).
- `dflash2_body.inc` — the drafter's computation in ONE body, shared by both backends: every element
  function GL_DEVICE (`conv_elem`, `rope_table_row`, `rope_elem`, `norm_rope_head`, `attn_score`,
  `attn_softmax`, `topk_better`, `cb_dot`, `select_score`, `select_prob`, `bf16_to_f32`), so a row's
  bits and an element's op order are the same on every backend. Its last section is the **host-side
  halves both backends share** — the scratch plan (`ScratchPlan` / `scratch_plan` / `scratch_floats`)
  and the block's tokens (`block_tokens`) — plain host C++ kept in the body so `state_bytes()` prices
  one layout and the two backends cannot drift (gl0-5's body note is the precedent; this section is
  new in this job).
- `dflash2_cpu.cpp` — the host backend, the one every test in this job runs and the one a build
  without CUDA / HIP gets.
- `dflash2.cu` — the CUDA / HIP single source (nvcc sm_75+, hipcc wave32), running the same body. The
  launch shape is correctness-first (linear.cu's precedent; the MMQ / registry pass and any
  shared-memory weight staging are a later job, as there): one thread per output element for the
  convolution, one per (row, head) for the norms and the ring write, one per row for the rope table,
  one block per (row, query head) for the attention — its scores staged in the block's dynamic shared
  memory (window + block rows doubles), then **the body's `attn_softmax` itself** run over them and
  one thread per output dim accumulating the weighted sum in the CPU's key order, masked keys
  contributing their 0.0 probability term as the CPU's loop does — so the bits are the CPU's by
  construction; one thread per row for the top-k (the CPU's iterative selection is the order
  statistic of its total key — value descending, ties to the lower index — and the kernel keeps the
  insertion list in local arrays, so a row of -inf logits still yields its columns in index order);
  one thread for the selector's walk (its rows chain through the predecessor, so it is serial by
  nature). Pointer space: device pointers throughout, **except** the target's embedding — `df2_embed`
  dequantises its rows on the HOST on every backend (linear.hpp's embd_norm precedent, the plan's
  "Q4_K row dequant on the host"; the plan keeps the embedding in host RAM) and copies the gathered
  block to the device. The class's ring and scratch are cudaMalloc'd; `draft()`'s internal
  final-norm buffer is device memory staged per round (a malloc per round — correctness-first). The
  entries that size stack or local scratch by the gate's ceilings (head_dim 256, rank / top_k 256)
  throw above them — the gate rejects those geometries before a class exists.

**models/glimmer/tests/** — two test modules, both registered in ctest:

- `dflash2_test.cpp` (no fixtures) — the synthetic checks, 267 of them: the gate (the tiny geometry
  passes; seventeen broken variants are rejected with reasons; the constructor throws), the
  load-time widening (BF16 → F32 exact, BF16 → FP16 clamped, against a hand-decoded reference), every
  entry against a reference written straight from dflash2.hpp's contract (the conv's shift and sides,
  the rope table's theta chain and the NEOX pairs, the norm + rope per head, the ring's slot
  arithmetic and wrap, the attention's window mask / non-causal mask / GQA, the top-k's order and its
  -inf edge, the walk's predecessor chaining and its probability), and one full draft round over
  small random F32 weights — determinism, the ring's wrap and reset, the draft() / block() + select()
  composition.
- `dflash2_fixture_test.cpp` — the golden parity, 65 checks. The golden round over the committed
  `tiny-dflash.llama.gld`: the taps are the **trunk golden's own** `l_out` records at the drafter's
  target layers (muse-glimmer.cpp registers `t_layer_inp[il] = inpL`, so the taps of [1, 2] are the
  trunk's `l_out-0` / `l_out-1`), packed `[row][tap][channel]` as `context()` reads them; `context()`
  + `block()` at the golden's pos0 with the golden's anchor and mask; then the block's final norm
  against `dflash.result_norm` at the 1e-5 bar, the head's window against `dflash.result_output` over
  the mask rows, the proposed block **equal to the golden's token for token**, and the probabilities
  against a walk of `dflash.lattice` (the library's scores accumulate in double against the graph's
  f32, so the bar is 1e-4 while the picks stay exact). And the shared head's TP2 / TP4 split: each
  member's rows through GL0.5's `head()` into the one window, then `df2_topk` + `df2_select` over the
  merged rows — the picks **and** the probabilities equal the unsplit's exactly (the epilogue is
  element-wise, so a shard's logits are the unsplit head's on those rows; gl0-5's fixture test holds
  the bitwise concatenation). The geometry is read from the dflash GGUF's metadata with the round's
  parameters cross-checked against the golden's records; the mask token comes from the golden (the
  tiny vocab has no `<mask>`, so the driver took it as an argument and recorded what it used).

**tools/glimmer/** — the parity harness (this job's Python side):

- `llama_ref.cpp` — the `--dflash-golden` mode: the trunk prefills with its target layers' input
  embeddings extracted (`llama_set/get_embeddings_layer_inp`, the staging header `src/llama-ext.h`),
  the drafter's context injects them at the committed positions, then decodes the noise block
  `[anchor, mask * (block - 1)]` at positions T .. T + block - 1 with the nextn output unmasked
  (`llama_set_embeddings_nextn(dc, true, false)` — DFlash2 reads its selector lattice from h_nextn
  and never consumes raw logits) and `llama_set_causal_attn` from `dflash.attention.causal`; the
  walk over the lattice is speculative.cpp's dflash2 path transcribed. The drafter's cb-named seams
  are captured under a `dflash.` prefix — the whole graph surface (the injection's
  `inp_g_embeddings` / `Kcur_injected` / `Vcur_injected` and the block's `noise_norm` / `conv` /
  `Qcur` / `Kcur` / `Vcur` / `attn_conv_out` / `ffn_inp` / `ffn_norm` / `ffn_conv_in` / `ffn_out` /
  `ffn_conv_out` / `l_out` / `result_norm` / `result_output` / `dflash2_lattice`) — so a mismatch
  localizes seam by seam.
- `ref.py` — `DFlashModel`, the drafter's forward in numpy: our transcription of dflash.cpp's
  embd-injection and noise-block paths, `build_dflash2_conv`, `build_dflash2_selector` and the walk,
  kept to `Model`'s numerics (f64 accumulation rounded once to f32, ggml-cpu's rms order, the
  incremental f32 rope theta). It reproduces the committed golden's seams and its proposed block
  exactly (`goldens.py make` / `check` hold it at the 1e-5 bar; `check` re-verifies it in ctest from
  the trunk's own seams).
- `goldens.py` — `make` builds the drafter's golden (llama.cpp twice, bit-reproducible; the f32
  seams against ref.py; the proposed block exactly) and commits `tiny-dflash.llama.gld` (the seams,
  the proposals, the round's parameters) + the manifest's `dflash` entries; `check` re-verifies
  ref.py's drafter against the committed records and copies the golden into the fixture dir (the C++
  tests read every fixture through `GLIMMER_FIXTURE_DIR`).
- `tiny.py` — the conv bases' layout fixed (see the graph facts below).
- `test_fixtures.py` — **DRAFT-1**: `DflashGreedy.test_draft_on_equals_draft_off` — the speculative
  loop over ref.py's trunk + drafter (the drafter proposes a block from the committed prefix's taps;
  the trunk verifies it at every block position — its argmax over the verifying forward's logits;
  the accepted prefix is the drafter's proposals the target agrees with, the first mismatch commits
  the target's own token) commits **exactly the tokens plain greedy decoding commits**, whatever the
  drafter proposes. This is PLAN-glimmer's GR4 mitigation at the library level: verify takes the
  target's argmax at every position, so no drafter — however wrong its proposals — changes the
  greedy output; the loop's wiring (the verifying forward's positions, the tap alignment across
  rounds, the correction token) is what the identity holds.

**tests/fixtures/glimmer/** — `tiny-dflash.llama.gld` (the committed drafter golden: `dflash.tokens`
(40,), `dflash.result_norm` (16,128), `dflash.result_output` (16,256), `dflash.lattice` (16,128),
`dflash.proposals` (15,), the round's `anchor` / `mask` / `pos0` / `block_size` / `top_k` / `causal`
/ `target_layers`) + the manifest's `dflash` entries (the seams' rel errors, the worst, the golden's
name, the mask token).

**models/glimmer/CMakeLists.txt** — the `glimmer_dflash2` target picks `dflash2_cpu.cpp` or
`dflash2.cu` per build (the family's pattern: `LANGUAGE HIP` + `maya_hip_runtime` for the AMD build);
`glimmer_dflash2_test` and `glimmer_dflash2_fixture_test` are registered in ctest, the latter behind
`glimmer_fixtures`.

## The graph facts below (found first-hand against the pinned llama.cpp, each pinned by a test)

1. **The drafter's rope is NOT the trunk's.** `llama_model_rope_type` lists LLM_ARCH_MUSE_GLIMMER
   under the consecutive-pair NORM type and LLM_ARCH_DFLASH under **NEOX** (the legacy backbones; the
   M-RoPE-sections and DSV4-DSpark branches do not apply to Glimmer's drafter): pair d < rope_dim/2
   rotates the elements d and d + rope_dim/2 (ggml-cpu's `rotate_pairs` with n_offset = n_dims/2),
   the theta chain as before. The injection dump's per-pair phase measurement (|ratio| 1.0, phase
   1.0 then 0.6636 = the theta chain at half-split pairs) is what pinned it; `rope_elem`, the header
   contract, the test's references and ref.py's `DFlashModel.rope` all follow.
2. **ggml's CPU top_k swaps its first two candidates** (ops.cpp: "emphasize that the order is not
   important"). The walk's pick is invariant under a consistent permutation of the candidate set (the
   proposals matched exactly throughout), but the lattice's columns are not — ref.py reproduces the
   swap where it builds the lattice; the library's `df2_topk` keeps its documented QFN order (the
   picks and probabilities are permutation-invariant).
3. **The conv bases are `[side][tap][channel]`** (channel fastest; side stride H*kernel) — llama.cpp's
   `create_tensor` declares `{n_embd, kernel, 2}`. The tiny fixture wrote them `[tap][side][channel]`;
   at kernel 2 the two shapes are identical (the side is also 2), so the loader never complained, but
   the weights were transposed against the canonical layout. `tiny.py` writes `(2, kernel, E)` now
   (the dflash sha256 changes; the trunk's does not), and the fixture test's shape assertion is
   canonical (`[E, kernel, 2]`).
4. **The taps are the residual stream entering the layer**: muse-glimmer.cpp registers
   `t_layer_inp[il] = inpL` (muse-glimmer.cpp:80), so the taps of target layers [1, 2] are the
   trunk's `l_out-0` / `l_out-1` — the fixture test takes them from the committed trunk golden's own
   records, and `check()` cross-verifies them through ref.py.
5. **The codebooks are `[vocab][rank]`** row-major (llama.cpp's `create_tensor {rank, n_vocab}` +
   `ggml_get_rows` indexing dim 1).
6. **The draft's logit scale / softcap come from the DRAFT's own metadata** (dflash.cpp: `f_logit_scale`
   default 0.0f = off — applied only when nonzero; `f_final_logit_softcapping` forced to 0 then read
   from `dflash.final_logit_softcapping`). The tiny file carries neither → raw logits. GL0.5's head
   entry multiplies by the scale unconditionally, so an absent scale is the neutral 1.0 (the fixture
   test maps it; a real file with the keys passes them through).
7. **The lattice packs** `[cand_ids (top_k), score matrix flattened candidate-fastest (index =
   pred * top_k + cand), zero pad to n_embd]`, row 0 the zero column the walk skips — ref.py and the
   fixture test's walk agree with it at 7.6e-09.
8. **The block's own keys stay out of the ring** (QFN's rule — a rejection rolls nothing back), and
   the ring is `window + block` slots (the slack a rejection's writes-ahead needs).

## Tests run, with results

All on the CPU backend (the numeric ground truth), CPU-only:

- `glimmer_dflash2_test` — **267 checks, 0 failed** (the synthetic module above).
- `glimmer_dflash2_fixture_test` — **65 checks, 0 failed**, **worst rel 8.96e-07** against the 1e-5
  bar: the golden round's `result_norm` and the head's window, the proposed block equal token for
  token, the probabilities against the lattice's walk, and the TP2 / TP4 splits' picks and
  probabilities exactly equal to the unsplit's.
- `goldens.py make` / `check` — the drafter's seams against llama.cpp: **lattice 7.57e-09,
  result_norm 1.09e-06, result_output 9.52e-07** (worst 1.09e-06), the proposed block **equal**; the
  trunk's seams unchanged by the conv-base fix (worst 9.26e-07). `check` runs in ctest
  (`glimmer_fixtures`) and re-verifies ref.py's drafter from the trunk's own seams.
- **DRAFT-1** — `test_fixtures.py DflashGreedy`: the speculative loop's committed sequence equals
  plain greedy's token for token over the tiny model (8-token prompt to 40; the drafter consulted
  repeatedly; its proposals in range). `tools/glimmer/test_fixtures.py`: **13 tests OK**.
- The family's tests re-run green after this job's changes: `glimmer_ref_test`, `glimmer_linear_test`,
  `glimmer_linear_fixture_test`, `glimmer_head_test`, `glimmer_head_fixture_test` — `ctest -L glimmer`:
  **8/8**.
- `tools/test_attribution.py` rc 0 (8 tests OK; attr-lint 74 violations in 32 tracked files — the
  pre-existing warn-only count gl0-5 recorded, none of them this job's). `tools/review_lint.py` rc 1,
  "REVIEW-RESULT.md not found" — the direct consequence of the manager's e85a12520 dropping the ruled
  review papers; pre-existing for this job, whose diff adds no review surface (the tool lints the
  migration-review document, not the code).

Toolchain checks the plan binds (compile-only, no GPU run):

- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` compiles `dflash2.cu` (sm_75 SASS embedded, no warnings) and links
  `glimmer_dflash2`, `glimmer_linear`, `glimmer_head` and both dflash2 tests clean.
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` passes **91 of 91** as the plan
  names it (the tool globs src/ only, so the plan's literal command never sees the family's kernels —
  gl0-4's and gl0-5's REPORTs noted the same), and **3 of 3** with
  `models/glimmer/kernels/{dflash2,linear,head}.cu` named (dflash2.cu includes its family headers
  same-dir, the way linear.cu / head.cu do, which the check's include path carries).

## Deviations and decisions

- **Placement: family-local, following gl0-4's and gl0-5's precedent.** DESIGN-glimmer-shared.md
  notes the 27B also carries a DFlash2 pack, so the generalised drafter *may* be shared; this job
  follows the plan's own "code under models/glimmer/" and writes the entry **parameterised** the way
  the note's row specifies (the geometry read from the GGUF, no Glimmer constant inside), so promotion
  to src/kernels/ + the registry is a move, not a rewrite. gl0-4's review raised the shared-row
  placement question (F2); the manager ruled on 12-20 and dropped the review papers (e85a12520) —
  this job's shape follows the base's delivered one either way.
- **gl0-4's C1 (the GPU sandwich_kernel's null post_w/pre_w deref) has no counterpart here**: every
  pointer dflash2.cu's kernels and class dereference is required or null-checked (the conv's residual
  is guarded, `select` rejects a null window / weight / drafts / probs, the gate rejects a bad
  geometry before a class exists) — as in gl0-5's head. The manager's first card check of the linear
  kernels still carries C1 as its prerequisite (ruled or not — not this job's surface).
- **Licence (D-043).** No new third-party code is lifted verbatim: `dflash2_body.inc` transcribes the
  graph's op order from llama.cpp 3cf03257's dflash.cpp (MIT — the file's header cites it the way
  linear_body.inc cites ggml-quants.c) and from this tree's tools/glimmer/ref.py; the conv / ring /
  walk rules are QFN's (our tree — the plan lists them as inputs); the GGUF block decodes and the fp16
  conversions stay in linear_body.inc / f16_bits.hpp under their existing forms. No
  LICENSES/THIRD-PARTY line added — the same convention question gl0-4's and gl0-5's REPORTs flagged
  (the tree's ggml transcriptions rely on in-file notices), left for the reviewer as there. Project
  Maya was not read (D-043): `src/core/glm_dflash.cu` / `include/maya/core/glm_dflash.hpp` were not
  touched, and the plan's Maya-derived pieces were not ported.
- **The real drafter slice is not in the tree.** GL0.1's REPORT puts the real-weight fetch the
  manager's task, and "a real slice is llama-only until a Q4_K dequantizer lands" — so the plan's
  "parity ... + real drafter slice (proposed block equal)" is delivered here as: the tiny drafter's
  parity held end to end (ref.py + the C++ test against the committed golden), and the same harness
  (`llama_ref --dflash-golden`, `goldens.py make/check`) producing a slice's goldens and holding
  ref.py to them the moment they exist. The C++ fixture test reads its goldens by name from the
  fixture dir; pointing it at a slice's goldens is a harness tweak (head_fixture_test's argv is the
  precedent). Listed below.
- **DRAFT-1 is read as the plan reads it**: "greedy draft-on = draft-off on the CPU reference over
  the tiny model" — the identity of the speculative loop's output with plain greedy's, on ref.py's
  models (the loop is test code; the library has no sampler). The engine-level form (verify uses the
  same kernels as decode, GR4's wording) is the runtime's (GL1.3), built on this identity.
- **`bind_weights` checks the per-layer counts and the non-null weights, not the shapes** — a raw
  pointer carries no shape; the tensor shapes are the loader's contract (the header's contract
  comment said otherwise and is corrected in this job).
- The plan's "CPU tests and the fake backend only" is read as gl0-4 / gl0-5 read it: every numeric
  result here is the CPU backend, the two toolchain checks are compile-only, no GPU was run, no card
  time used, no engine started.

## What the card checks must prove later

The manager's, per the plan ("card checks are the manager's"). None of these ran in this job:

1. **GPU kernel parity against the goldens.** Run `dflash2.cu`'s backend on the card against the
   committed goldens (tiny) at the 1e-5 bar. The CPU backend is the numerical reference and the GPU
   runs the same body (the very dots, the very `attn_softmax`), but the GPU's shared-memory score
   staging, the local-array top-k and the host-side embedding gather are measured, not assumed, to
   land within an ulp or two. (The committed tests stage host buffers — the CPU backend's pointer
   space; the on-card harness stages the weights, the ring and the window on the device first, as
   gl0-4's and gl0-5's card checks do.)
2. **The real shape and the real file.** The 30B geometry (hidden 6656, block 16, window 2048, rank
   256 / top-k 16, taps [2, 14, 26, 38, 50], Q4_K matrices from the GGUF, BF16 conv / selector
   widened at load — F32 exact on the CPU and sm_60/61, FP16 clamped on sm_70+) on the card: the
   ring's 42 MB FP16 form (the plan's figure; `ring_bytes()` prices the f32 compute form), the taps
    staging (DRAFT-3 prices the parts, GL1.1 declares them), and the Q4_K decode's parity. The real
    Q4_K slice's goldens do not exist yet (GL0.1's F1 — the manager's); once they do,
    `--dflash-golden` and `goldens.py` produce them and hold ref.py to them, and the fixture test's
    checks apply to them the same way (its golden names are the harness tweak above), discharging the
    plan's "real drafter slice (proposed block equal)" there.
3. **The TP split across cards.** 2-way / 4-way vocab shards on 2 / 4 cards with the family's Comm
   (GL0.6): the CPU tests prove the math and the window addressing (the merged picks and
   probabilities exactly equal), the card proves the multi-device path — GR6 (llama.cpp's DFlash-2
   under TP breaks as #28777; our TP owns both sides).
4. **The acceptance rate and the draft loop's speed on the real model.** DRAFT-1 proves the greedy
   identity, not the yield: the card (and the runtime, GL1.3) measures what the drafter actually
   proposes that verify accepts, at temperature 1.0 / top_p 0.95 / top_k 64 (GR12 — rejection
   sampling per D-010; the controller turns drafting off where it loses), and benchmarks the launch
   shape (the correctness-first one here — the attention's per-(row, head) blocks and the walk's
   single thread are the first things a perf pass rewrites).
5. **The ring's FP16 form end to end.** The library computes in f32; the runtime stores the ring in
   FP16 (the plan's 42 MB) — the card check confirms the FP16 ring's rounding against the f32
   reference at the model's own tolerance, and that a rejection's writes-ahead never corrupts a
   committed slot (the block's keys staying out of the ring is the library's half, proven here).

## Open questions

- The LICENSES/THIRD-PARTY convention for lifted-or-transcribed kernels (gl0-4's and gl0-5's REPORTs
  flagged it; this job adds no new verbatim lift, so the question is unchanged).
- The taps staging's FP16 form (the plan's DRAFT-3) is the runtime's pick (GL1): the entries take
  f32 rows; the card check above confirms the FP16 ring beside them.