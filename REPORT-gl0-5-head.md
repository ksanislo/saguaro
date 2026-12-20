# REPORT-gl0-5-head.md — job GL0.5 (Muse Glimmer 1.5 30B, the head)

Base: saguaro/q1-gl0-4-linear merged first (the plan's input; a fast-forward to 0e4b8092a, so no merge
commit — this branch builds directly on gl0-4's head). Commits: c1f55da49 (API + CPU backend + the
shared body), 4b071ffa4 (synthetic test), a14792c61 (golden-parity test), a9a226fe6 (CUDA / HIP single
source + CMake wiring), this REPORT. CPU only for every numeric result: no GPU runs, no card time, no
engine runs — the two toolchain checks the plan binds (the CUDA sm_75 build, the HIP syntax check) are
compile-only, and the on-card parity is listed below as the manager's.

## What was built

**models/glimmer/kernels/** — the output head, one API over two backends:

- `head.hpp` — the GL0.5 API. The head is ref.py's (tools/glimmer) last steps, transcribed from
  llama.cpp 3cf03257's muse-glimmer.cpp: the final hidden state (rows, n_embd) against the untied head
  `output.weight` (vocab, n_embd) — 6656 x 202,048 at 30B, Q4_K as published — with ref.py's head chain
  fused into the GEMV's epilogue: `scaled = raw * logit_scale` (f32), then
  `capped = tanh(scaled / softcap) * softcap` with the tanh in double rounded once to f32 (llama.cpp's
  gemma3-style softcap: scale(logit_scale) -> scale(1/cap) -> tanh -> scale(cap)).
  - **The epilogue is parameters, not constants** — the plan's "a shared entry, not Glimmer-only"
    (DESIGN-glimmer-shared.md's head row): `logit_scale` and `softcap` are arguments, `softcap <= 0`
    is off (Qwen3.8-27B's head runs its own scale with the cap off; the entry takes no Glimmer
    constant). `head_inv_cap` is the f32 reciprocal the epilogue runs with, so host and device agree
    on the bits.
  - **Into the runtime's LogitsWindow (ARCH 3.1)**: `win` is the window's `rows` pointer and a call
    writes cell 0 of each row — row r's shard lands at `win + (r * width) * vocab + vocab_off`
    (`LogitsWindow::cell_at(r, 0) + vocab_off`), `vocab_len` floats. The library takes **no runtime
    dependency** (GL0's rule, ref/PLAN-glimmer.md §0): the layout is the window's, and the tests build
    a real `saguaro::sample::LogitsWindow` + `Sampler` over what the head wrote.
  - **Vocab TP split**: `(vocab_off, vocab_len)` with `w` the member's own rows (the full
    `output.weight` when the call covers the whole vocab, otherwise the shard whose first row is
    global row `vocab_off`). The epilogue is element-wise, so a shard's logits are the unsplit head's
    logits on those rows and the members' shards concatenate to the unsplit result **bitwise** — the
    plan's "softcap applied per shard", held by test on synthetic and golden logits, 2-way, 4-way and
    uneven splits, all twelve weight types.
  - `head` (f32 activations) and `head_q` (q8_1 activations — the engine quantises `result_norm`
    before the head, as QFN's native head does; not in the plan's test list, delivered for parity
    with gl0-4 and covered by the fixture test at the format's own error). The rows dimension (1
    decode, 1..16 verify, more are the reads) and the weight types are the linear layers'.
- `linear_body.inc` — the family's one body gained two things: **the head's epilogue**
  (`head_epilogue`, ref.py's op order) and **the two GEMV dots** (`dot_f32_act` / `dot_q81_act`,
  moved here from linear.cu verbatim) so the head's kernel runs the very same dot the linear layers'
  gemv runs — a pure move (gl0-4's tests re-run green, figures unchanged), and linear.cu now calls
  them as `detail::`.
- `head_cpu.cpp` — the host backend, the one every test in this job runs and the one a build without
  CUDA / HIP gets. A head row accumulates f32 products in double and rounds once to f32 (ref.py's
  `mm`), then the epilogue — what the goldens' `logits_head` / `logits_scaled` / `result_output`
  seams are held to at 1e-5.
- `head.cu` — the CUDA / HIP single source (nvcc sm_75+, hipcc wave32), running the same body. One
  thread per (row, shard output) with the whole weight row's dot in that thread's order (the
  correctness-first shape, linear.cu's precedent; the MMQ / registry pass for the reads is gl0-4's
  F1, still the manager's), rows 1..16 launch at once and the reads chunk into ≤8-row launches, as
  gemv's do. Device pointers throughout — the window included. **The API has no optional pointer**,
  so gl0-4's review C1 class (a device null deref where the CPU tolerates null) has no counterpart
  here.
- Include-path note: the HIP syntax check resolves same-dir and tree includes only, so head.cu /
  head_cpu.cpp include `head.hpp` the way linear.cu includes `linear.hpp`, and `head.hpp` includes
  `linear.hpp` same-dir (the CMake build is unaffected — both forms resolve there).

**models/glimmer/tests/** — two test modules, both registered in ctest:

- `head_test.cpp` (no fixtures) — the synthetic checks, 535 of them.
- `head_fixture_test.cpp` — the golden parity, 102 checks. Takes optional `[model.gguf] [golden.gld]`
  arguments, so it runs unchanged on a quantised slice once its goldens exist.

**models/glimmer/CMakeLists.txt** — the `glimmer_head` target picks `head_cpu.cpp` or `head.cu` per
build (nemochonk's pattern: `LANGUAGE HIP` + `maya_hip_runtime` for the AMD build);
`glimmer_head_test` and `glimmer_head_fixture_test` are registered in ctest, the latter behind
`glimmer_fixtures`. Both link `maya_sample` — the runtime's sampler, which the tests sample with.

## Tests run, with results

All on the CPU backend (the numeric ground truth), CPU-only:

- `glimmer_head_test` — **535 checks, 0 failed**. What it holds: the guards (unsupported type, n_in
  below the type's minimum or not a multiple of 32, a shard outside the vocab, a window width below 1
  all throw; rows ≤ 0 is a no-op that writes nothing); every accepted type through a synthetic head in
  both activation forms against an independent reference — maya's decode of the weight row dotted in
  double against the activation (rebuilt from its q8_1 blocks for the quantised path), then ref.py's
  epilogue transcribed in the test; the epilogue fused against its composition **bitwise** (the raw
  dot scaled, then the cap applied element by element — at caps 20, 1 and 30) and its edges (a huge
  logit saturates to ± cap, zero stays zero); the vocab TP split — 2-way, 4-way and one uneven split,
  each member's shard written into the one window, concatenating to the unsplit head **bitwise**
  (memcmp) for all twelve types, with a width-3 window's cells 1..2 untouched (the head writes cell 0
  only); the rows dimension — a 16-row call against one row at a time, row for row on both paths, and
  a q8_1 block never spanning rows; `head_q` **bitwise** against the composition it composes with
  (`gemv_q` over the same quantised activation, then the epilogue) and near the f32 path at the
  format's own error (the goldens' seam rule — the per-element metric would be the wrong one on
  softcap-saturated logits); and the runtime's own sampler (`saguaro::sample`) over a real
  `LogitsWindow`: greedy and sampled (top_k 64, temperature 1.0, seeded) picks identical between the
  unsplit and the split-concatenated window, and the greedy pick is the row's argmax.
- `glimmer_head_fixture_test` — **102 checks, 0 failed**. The golden's own `result_norm` through the
  head at every seam of ref.py's head chain, on the tiny model (4 layers) and the committed 2-block
  slice, at the goldens' 1e-5 bar: `logits_head` (scale 1, cap off — the raw head output),
  `logits_scaled` (the model's own logit_scale, cap still off), `logits` and `result_output` (the
  full head; the scale + cap read from the GGUF, never hardcoded). **Worst rel 1.51e-07 on the trunk
  and on the slice** — two orders under the bar. The vocab split on the golden logits: 2-way and
  4-way concatenate bitwise. The sampler over a real LogitsWindow: the 40-row window's greedy picks
  and the same logits re-run one row at a time (the decode shape) agree row for row, and the sampled
  picks are identical between the unsplit and the 2-way-split window. The q8_1 activation path runs
  the full head at the format's own error and lands at **5.4e-03** against the 0.1 bar — the format's
  error, not a correctness bar.
- gl0-4's tests re-run after the dot move, figures unchanged: `glimmer_linear_test` **1247 checks, 0
  failed**; `glimmer_linear_fixture_test` **94 checks, 0 failed** (worst rel 4.55e-07 trunk / 3.29e-07
  slice, q8_1 2.96e-02 at the 0.1 bar); `glimmer_ref_test` **246 checks, 0 failed**; `glimmer_fixtures`
  passed. `ctest -L glimmer`: **6/6**.
- **Real-shape smoke** (scratch/head_smoke.cpp, not a ctest — the plan's 6656 x 202,048 geometry has
  no committed golden): Q4_K head at the 30B's real dims, 3744 B/row, **0.756 GB** (PLAN-glimmer §3's
  figure), the model's scale + cap 20, decode shape: no non-finite output, nothing past the cap, range
  exactly [-20, 20], and the 2-way split bitwise to the unsplit — 10.9 s wall for the unsplit + two
  shard passes on one core.
- `tools/review_lint.py` rc 0; `tools/test_attribution.py` rc 0 (8 tests OK; the warn-only violation
  count is the pre-existing 74 in 32 tracked files, none of them this job's).

Toolchain checks the plan binds (compile-only, no GPU run):

- **CUDA sm_75 build** — `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75` compiles `head.cu` and `linear.cu` and links `glimmer_head`,
  `glimmer_linear` and both tests clean (no warnings from the new files).
- **HIP syntax check** — `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` passes **91 of 91** as the plan
  names it (the tool globs src/ only, so the plan's literal command never sees the family's kernels —
  gl0-4's reviewer noted the same), and **2 of 2** with `models/glimmer/kernels/head.cu` +
  `models/glimmer/kernels/linear.cu` named.

## Deviations and decisions

- **Placement: family-local, following gl0-4's precedent.** DESIGN-glimmer-shared.md marks the head +
  softcap epilogue **shared** (src/kernels/ + a registry variant entry), but gl0-4 landed its five
  shared rows family-local and the review's F2 (placement) is a scope decision still pending in the
  gl0-4 BLOCKED.md the merge brought in — no ruling yet. This job follows the plan's own "code under
  models/glimmer/" and gl0-4's delivered shape, and writes the entry **parameterised** the way the
  note's shared row specifies (vocab rows / TP split, scale, softcap on/off + value — no Glimmer
  constant inside), so promotion to src/kernels/ + the registry is a move, not a rewrite. Flagged for
  the manager with F2, not decided here.
- **Licence (D-043).** No new third-party code is lifted: the epilogue's op order is ref.py's (this
  tree's transcription, which pins llama.cpp 3cf03257's gemma3-style softcap — head.hpp cites the
  source the way linear_body.inc cites ggml-quants.c), the dots moved within this tree, and the GGUF
  block decodes the head reuses stay in linear_body.inc under their existing MIT notice. No
  LICENSES/THIRD-PARTY line added — the same convention question gl0-4's REPORT flagged (the tree's
  ggml transcriptions rely on in-file notices; LICENSES/THIRD-PARTY carries no ggml entry), left for
  the reviewer as there. Project Maya was not read (D-043).
- **head_q is beyond the plan's test list** — the plan names the f32 head; the q8_1 form is delivered
  because the engine's head reads quantised activations (QFN's native head quantises then mmvq's), and
  it is covered by the fixture test at the format's error rather than left untested.
- **C1 (gl0-4's review) is not touched here.** The null post_w/pre_w deref in linear.cu's
  sandwich_kernel is a gl0-4 deliverable under the manager's FIX-FIRST review; fixing it in this job
  would muddy the gl0-5 diff and could collide with the F1/F2 ruling that may move those files. The
  head kernel has no such path (no optional pointers). It remains a prerequisite for the manager's
  first card check of the family's LINEAR kernels — listed below.
- The plan's "CPU tests and the fake backend only" is read as gl0-4 read it: every numeric result here
  is the CPU backend, the two toolchain checks are compile-only, no GPU was run, no card time used, no
  engine started.

## What the card checks must prove later

The manager's, per the plan ("card checks are the manager's"). None of these ran in this job:

1. **GPU kernel parity against the goldens.** Run `head.cu`'s backend on the card against the
   committed goldens (tiny + slice) at the 1e-5 bar on the f32 path — `glimmer_head_fixture_test`
   takes `[model.gguf] [golden.gld]` and runs unchanged. The CPU backend is the numerical reference
   and the GPU runs the same body (the very dots and the same epilogue), but the GPU's per-thread dot
   is measured, not assumed, to land within an ulp or two.
2. **q8_1 bit-exactness on the card.** `head_q`'s dot is the body's `dot_q81_act` (the q8_1 blocks
   come from gl0-4's `quantize_q8_1`, whose butterfly the card check #2 of gl0-4's REPORT already
   covers); confirm on the card.
3. **The real shape and the real file.** The 6656 x 202,048 Q4_K head on the card — the CPU smoke
   (above) proves the API at that geometry, the card proves the launch shape's speed and the Q4_K
   decode's parity. The real Q4_K slice's goldens do not exist yet (GL0.1's F1 — the manager's);
   once they do, the fixture test runs against them unchanged.
4. **The TP split across cards.** 2-way / 4-way vocab shards on 2 / 4 cards with the family's Comm
   (GL0.6), the softcap applied per shard, the shards concatenating bitwise — the CPU tests prove the
   math and the window addressing; the card proves the multi-device path.
5. **gl0-4's C1 first, for the linear kernels.** The sandwich_kernel null deref (linear.cu) must be
   fixed before the manager's first card check runs gl0-4's golden-parity test on the card (it passes
   `pre_w=nullptr`); the head's own card checks above do not depend on it.
6. **The read path and the eventual MMQ.** Benchmark rows > 16 (the ≤8-row chunked launches here, as
   in gl0-4) and the MMQ / registry read pass when it lands (gl0-4's F1, the manager's).

## Open questions

- The F1/F2 ruling (gl0-4's BLOCKED.md, brought in by the merge and still pending): this job's head
  is family-local and parameterised per above; if the ruling sends shared entries to src/kernels/ +
  the registry, `head.hpp` / `head_cpu.cpp` / `head.cu` move with their tests and the registry variant
  entry takes the note's parameters (vocab rows, scale, softcap on/off + value).
- The LICENSES/THIRD-PARTY convention for lifted-or-transcribed kernels (gl0-4's REPORT flagged it;
  this job adds no new lift, so the question is unchanged).
