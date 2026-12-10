# REPORT-port-glm-pascal-prefill — GLM prompt reads on Pascal: tiled FP32 attention + MMQ dense

Port of Maya PRs #1653 + #1650 (the GLM Pascal prefill pair, up-maya-1209 §4 rank 3: prompt 2K 125→151 / 8K 187→262
tok/s combined on 2x P40) into our tree, per PLAN-port-glm-pascal-prefill.md. Base 39e2655b4f (dev: 1.3.6-dev, on
v1.3.5); branch saguaro/q1-port-glm-pascal-prefill; three commits:

| Step | Commit | What |
|---|---|---|
| 1 | ce8776ff4a | `src/kernels/cuda/glm_batch.cu` + its `docs/SETTINGS.md` row: PR #1653's register-tiled FP32 prompt attention, `SAGUARO_GLM_PREFILL_ATTN_TILED` |
| 2 | 981da82fd7 | `src/core/glm_prefill.cu` + its `docs/SETTINGS.md` row: PR #1650's dense projections through MMQ, `SAGUARO_GLM_PASCAL_MMQ` |
| 3 | f1573ff9e6 | the CHANGELOG line under 1.3.6 + the NOTICE.md credit |

No GPU of any kind was touched: no engine, no CUDA/HIP test binary, no nvidia-smi. Compiles only, output under
scratch/ (nvcc's own temp files too: TMPDIR=scratch/tmp). No sub-agents. PLAN stays uncommitted (the shared exclude
names it); this report is force-added past the shared exclude that names REPORT-*.md, the house way; named-path
commits, no attribution lines.

## 1. Where the two paths run on Pascal today (the plan's find)

Both live in the maya engine (GLM-5.3-Flash, the src/ tree), which the setup builds for the card's own archs (so
sm_61 on a P40):

- **Prompt attention:** `mla_attn` (src/kernels/cuda/glm_batch.cu:2965) picks the kernel per device. On Pascal
  (major 6) no tensor-core kernel qualifies (`tc_ok` stays -1: the mma/tc/tc-reg arms all need major >= 7), so every
  prompt's sparse attention falls through to `mla_attn_kernel` — the 16-head F32 kernel (glm_batch.cu:707), 32-cell
  chunks, latent rows staged as FP16 in 34 KB of shared memory, warp-reduction sums. With `SAGUARO_GLM_KV_INT8=1`
  the latents are INT8 records decoded per read through `lat8_h4`/`lat8_h8`'s FP16 multiplies — 1/64 of the F32 rate
  on Pascal, which upstream measured as the 16-head kernel taking 1.8x as long with INT8 latents.
- **Dense projections:** `hgemm_q` (src/core/glm_prefill.cu:2291) dequantizes each quantized dense weight to FP16
  into the w16 scratch (`maya::kernels::dequant_f16`) and multiplies with `cublasGemmEx` FP16/FP32. On Pascal — no
  tensor cores — cuBLAS multiplies those FP16 weights in FP32; the quantized weight is read once per chunk to write
  the FP16 copy it then reads back. BF16 weights take the widen-to-F32 + `cublasSgemm` arm (`sgemm_bf16`), EXL3 the
  reconstruct arm; neither is touched here.

The routed experts already multiply through MMQ (`mmq::Context`, the llama.cpp MMQ kernels over q8_1 activations,
glm_prefill.cu:3595ff pre-port) — PR #1650 extends that same machinery to the dense projections.

## 2. What changed

### Step 1 — PR #1653, the tiled FP32 attention (src/kernels/cuda/glm_batch.cu, +353/-27)

Ported from mw00/project-maya PR #1653 (autemetry-james, commit 4097238729, MIT main tree; PR base 07d488cd75,
fetched as refs/pr/1653 — a network read, the house's intake precedent):

- `mla_attn_f32t_kernel<Q8>` (glm_batch.cu:867): the same attention in F32 with register tiles — block = (token, all
  64 heads), 8 warps, one block an SM. A token's latent rows are read once for its 64 heads instead of once per 16;
  QK and PV are tiled as small GEMMs (cells in chunks of 128, k in slices of 32, PV cells in slices of 4) with the
  next slice's global loads issued before the current slice's FMAs; the online softmax per head stays the 16-head
  kernel's arithmetic in F32. The QK staging and the S/PV buffers share one union: 43.5 KB, under the 48 KB Pascal
  gives a block (the kernel's own `static_assert`).
- `lat8_f8` (glm_batch.cu:842): the INT8 latent record decoded in F32 and integer instructions (`__byte_perm` +
  one F32 multiply + round-to-nearest-even at FP16's mantissa) — the same floats `lat8_h8` then `lat_f` produce,
  bit for bit (upstream checked every finite scale and code), without their FP16 multiplies; a subnormal-scale or
  overflow-scale record takes the conversion through FP16 instead.
- The register budget: `__maxnreg__(255)` where nvcc is 12.4+ (`SAGUARO_FA_BOUNDS`), `__launch_bounds__(256, 1)`
  before — an older nvcc builds the kernel but capped at 128 registers it spills ~1 KB and is slower than the 16-head
  kernel, so such a build leaves it off (`=1` still takes it).
- `attn_check_f32` (glm_batch.cu:2934): the `SAGUARO_GLM_PREFILL_ATTN_CHECK=1` debug comparison (the chosen kernel's
  ctx against the 16-head F32 kernel's, rel L2 + worst head, one line a call) — the tc branch's inline block
  refactored into it, now also serving the tiled path.
- The dispatch (glm_batch.cu:3060-3084): after the tensor-core branch, `SAGUARO_GLM_PREFILL_ATTN_TILED` unset/0 =
  the 16-head kernel (today's read), `1` = the tiled one in any build, when `n_head == 64` (GLM-5.3-Flash's head
  count; any other n_head falls through to the 16-head kernel). One line per device when it takes ("... the tiled F32
  kernel, 64 heads a block").

Deviations from the PR, per the plan: the switch is `SAGUARO_GLM_PREFILL_ATTN_TILED` (the settings are SAGUARO_*,
one name, no aliases) and **defaults OFF** — upstream defaults it on where the FP32 kernel runs in an nvcc 12.4+
build (its `kFaDefault`); here unset/0 = the 16-head kernel until the manager's P40 A/B grades it, so `kFaDefault`
is gone and the nvcc-version guard carries the register budget only. `MAYA_GLM_KV_INT8` in the ported comments is
`SAGUARO_GLM_KV_INT8`; the PR's `MAYA_FA_BOUNDS` macro is `SAGUARO_FA_BOUNDS` (new code gets our prefix; the file's
legacy MAYA_* macros stay). The kernel body, the fa:: geometry, lat8_f8 and the dispatch logic are otherwise the PR's
verbatim.

### Step 2 — PR #1650, the dense projections through MMQ (src/core/glm_prefill.cu, +80)

Ported from mw00/project-maya PR #1650 (autemetry-james, commit 874f454365, MIT main tree; same base, refs/pr/1650):

- `pmmq_f16_to_f32` / `pmmq_bounds` (glm_prefill.cu:73, :79) + `pascal_mmq_on()` (glm_prefill.cu:86): the X16 rows
  widened back to FP32 for the quantizer, the one "expert"'s bounds pair [0, n), and the switch read.
- The block in `hgemm_q` (glm_prefill.cu:2308-2359): when `SAGUARO_GLM_PASCAL_MMQ` is on, the weight is a type MMQ
  covers (not BF16, not EXL3), `Kd % 256 == 0`, `beta == 0` and the scratch allows it, the quantized weight goes
  through the experts' MMQ kernels (dp4a) as the one "expert" every token's rows go to: X16 → FP32 → q8_1
  (`mmq::quantize`), `mmq::Product` with the identity ids table (`S->iota`), `S->mq->run` — no FP16 dequant, no
  cuBLAS. The tile halves from Tn until the w16 scratch (bounds + FP32 rows + q8 sized 128 rows past the tile, MMQ
  reads whole row tiles) fits, floor 64 rows; below that, or on BF16/EXL3/`beta != 0`/an unsupported type, cuBLAS
  reads it as before. One line when the path first takes ("... quantized dense projections through MMQ"). The scratch
  is the FP16 weight slices' buffer — free on this path, no VRAM more.

Deviations from the PR, per the plan: the switch is `SAGUARO_GLM_PASCAL_MMQ` and **defaults OFF** — upstream defaults
it on below compute capability 7.0; here unset/0 = cuBLAS (today's read), 1 = on for any GPU (A/B), until the P40 A/B
grades it. `pascal_mmq_on()` therefore drops the PR's `dev` parameter (the capability query was the default-on arm
only). The PR's two glm-dsa calls are dropped with the tree that has no glm-dsa prompt path: `glmpf::mmq_clamp` (a
no-op for the non-DSA arch upstream, and this tree's prompt expert path clamps nothing either — `q8_mmq_clamp` has no
caller here) and `glmd::f16_guard_after` (the `GlmDsa` arch check has no counterpart: no `GlmArch` in this tree).
The PR's `w16_buf`/`w16_cap` are this tree's `S->w16`/`S->w16_elems` — the PR's `hgemm_q_buf` split (a second caller
with a seam scratch) does not exist here; the block sits in `hgemm_q` itself, where every dense projection of the
chunk passes. Everything else is the PR's verbatim.

### Step 3 — CHANGELOG + NOTICE

- CHANGELOG.md: the one line under the first "Saguaro 1.3.6 (unreleased)" header — the two switches, upstream's 2x
  P40 numbers, the answer caveats, off = today's bit for bit, the CUDA 12.x / nvcc 12.4+ note, the manager's owed
  builds and runs. The duplicate 1.3.6 header two lines below is pre-existing at the base (recorded by the nits-136-b
  review) and left as it is, per the ik2-wgmma precedent (that line went under the first too).
- NOTICE.md: the credit the plan asks for — the two kernels port mw00/project-maya PRs #1653 and #1650
  (autemetry-james; MIT main tree, covered by the existing Project Maya credit), with the port's deviations named.
  MIT only, per the plan: both PRs touch the main tree (`src/kernels/cuda/`, `src/core/`), never qwen4moe.

### Files (whole branch)

```
 CHANGELOG.md                  |   1 +
 NOTICE.md                     |   6 +
 docs/SETTINGS.md              |   2 +   (the two rows, after PREFILL_ATTN and after MMQ_GLU)
 src/core/glm_prefill.cu       |  80 +
 src/kernels/cuda/glm_batch.cu | 380 ++++++---
```

serve/ and engines/qfn/ untouched (`git diff 39e2655b4f..HEAD -- serve/ engines/qfn/` empty) — the generated-file
rule is not engaged; no re-extract owed.

## 3. Exactness — do output bits change?

- **Switch off (the default, both):** no. The new code is behind `getenv` reads and branch conditions the old paths
  never take; the 16-head kernel and the cuBLAS dense path read the prompt exactly as before, bit for bit. The only
  code moved outside a branch is `attn_check_f32`, which runs only under `SAGUARO_GLM_PREFILL_ATTN_CHECK=1` (debug)
  and is byte-equivalent to the block it replaces (same launches, same prints).
- **`SAGUARO_GLM_PREFILL_ATTN_TILED=1`:** the answers can change. The same F32 arithmetic summed in another order
  (64-head tiles instead of per-(head, cell) warp reductions): upstream measured rel L2 against the 16-head kernel
  7e-7 median, 1.3e-6 at most over a `--bench`, 7 of 10 greedy requests identical. Not bit-exact by construction.
- **`SAGUARO_GLM_PASCAL_MMQ=1`:** the answers can change. The activations are rounded to Q8_1 as the experts' are
  (the cuBLAS path multiplies FP16 activations): upstream 8 of 10 greedy requests identical, "answers differ in the
  last bits".
- Both switches are off by default until the manager's P40 A/B — the plan's gate — so what ships is exactness-
  unchanged unless a config turns them on. The two rows in docs/SETTINGS.md say so per switch.

## 4. Tests run and their results (CPU-only, one at a time)

The plan names no test module ("CPU tests + compile checks only"); the two modules run are the docs-consistency
checkers that govern the docs files this task edits — disclosed as the plan's silence:

- `python3 tools/test_settings_doc.py` — 5 tests OK (run after each docs edit and once more on the final tree).
- `python3 tools/test_docs_new_engines.py` — 7 tests OK (final tree; it pins the NOTICE/README/CHANGELOG page
  content the CI docs-gap lane checks).

Compile checks (no GPU; nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc — the host's only toolkit; mangonel has no
CUDA 12.x: the `nvidia-cuda-toolkit` 12.4 package here is the empty meta-package, /etc/nvcc.profile only):

- Baseline (pre-port, both TUs): `nvcc -std=c++20 -arch=sm_75 -c` clean, zero warnings — glm_batch.cu and
  glm_prefill.cu (the ggml header for the latter extracted from git history, the tree's own vendored copy at
  316d55f5f6 — pinned llama.cpp 3cf03257f2, the commit third_party/ggml/VERSION.txt names — into scratch/ggml/; no
  network, no path outside the worktree but the compiler itself).
- Post-port, final tree: both TUs `nvcc -std=c++20 -arch=sm_75 -c` clean, rc 0, zero warnings.
- `--ptxas-options=-v` on the ported TU: `mla_attn_f32t_kernel<false>` 239 registers, `<true>` 240, both 0 bytes
  stack / 0 spills under `__maxnreg__(255)` — the budget the PR's comment claims (~230-235), confirmed on sm_75.
- HIP exclusion: `nvcc -E -std=c++20 -DMAYA_USE_HIP=1` on both TUs — rc 0, and zero occurrences of every name the
  ports add (mla_attn_f32t_kernel, SAGUARO_FA_BOUNDS, lat8_f8, attn_check_f32, the SAGUARO_GLM_PREFILL_ATTN_TILED
  and SAGUARO_GLM_PASCAL_MMQ reads, pmmq_f16_to_f32, pmmq_bounds, pascal_mmq_on): both ports sit entirely inside
  `#if !defined(MAYA_USE_HIP)`, the HIP build never sees them (the house shape the qsa-tc-sm86 H-1 check established;
  a preprocessing-level check — no ROCm on this host, the real HIP compile is the manager's). The CUDA-shape
  preprocessing keeps the names (glm_batch 5, glm_prefill 4 occurrences).
- sm_61: `nvcc -arch=sm_61` on this host fails "Unsupported gpu architecture" — CUDA 13 dropped Pascal, as
  saguaro.py's own `cuda_arch_refusal` says. The sm_61 compile needs the CUDA 12.x toolkit on Paul (the plan's
  assignment); it is the manager's first item below.

Not run: no engine, no model, no card, no ctest (the tree's GPU tests need cards), no full CMake build (the ggml
fetch + every engine target is the manager's build gate; the two touched TUs are compile-checked standalone, the
house port precedent).

## 5. GPU / build tests left to the manager (nothing was run here)

On Paul's P40 (sm_61, GPU 1 only, no GPU runs beyond the card window):

1. The sm_61 builds with a CUDA 12.x toolkit (the plan: build in your own scratch dir, never /opt/llm/saguaro):
   the maya engine for 61 — prefer nvcc 12.4+ so `mla_attn_f32t_kernel` gets its `__maxnreg__(255)` budget (an older
   12.x builds it but slow; the switch then stays off there unless the A/B says otherwise). The full build gate per
   docs/UPSTREAM.md §6 (all engines, the tools + serve pass set) at merge time.
2. The HIP syntax/compile check for the maya engine (no ROCm on mangonel): the ports are HIP-excluded at the
   preprocessor level (verified above), so a green HIP build before the port is green after — but run it (the
   wave32 build is the one that caught H-1 there).
3. The P40 A/B, per switch and combined, GLM-5.3-Flash (the pack the PRs measured: Maya-S24 or our hosted one),
   `--bench` or the house's p40_sweep discipline:
   - `SAGUARO_GLM_PREFILL_ATTN_TILED` 0 vs 1: prompt tok/s at 2K and 8K (upstream: 124→138, 188→232), the bind line
     ("the tiled F32 kernel, 64 heads a block") on the on-arm, and `SAGUARO_GLM_PREFILL_ATTN_CHECK=1`'s rel L2 line
     (upstream: 7e-7 median, 1.3e-6 at most); greedy-answer identity over the house's fixed prompts, KL if they flip.
   - `SAGUARO_GLM_KV_INT8=1` on both arms: the tiled kernel's integer decode path (lat8_f8) is a separate code
     path — upstream's bigger win (186→55 ms a launch) is the INT8 arm; check it separately and for answer identity.
   - `SAGUARO_GLM_PASCAL_MMQ` 0 vs 1: prompt tok/s at 2K and 8K (upstream: 125→136, 187→207), the bind line
     ("quantized dense projections through MMQ") on the on-arm, answer identity/KL (Q8_1 rounding, upstream 8/10).
   - Both on vs both off (the PRs' combined claim: 2K 125→151, 8K 187→262), decode unchanged on every arm
     (neither switch touches decode).
   - The off-arms bit-identical to a pre-port build's answers (the exactness claim of §3, on the card).
4. A T4 (sm_75) no-regression smoke: switch off everywhere = today's prompts bit for bit; optionally the on-arms
   (both kernels compile and the dispatch takes them on sm_75 too — the speed claims are Pascal's, so grade only
   "does not break", not tok/s).
5. ctest's GLM modules that exist for the prompt path (glm_layer_graph_test, glm_prefill_probe and friends) in the
   tests-on tree, per the standing merge gate.

## 6. Open questions

1. **The default flip.** Both ports ship off-by-default per the plan; upstream ships #1653 on-by-default (nvcc
   12.4+ builds) and #1650 on-below-cc-7.0. After the P40 A/B grades them, the manager decides whether the defaults
   flip (and then the CHANGELOG/SETTINGS rows' "off (opt-in)" wording and the `kFaDefault`-shaped dispatch come back
   in a follow-up).
2. **GLM-on-P40 is assumed, not verified here.** up-maya-1209 §9 Q2 asked whether we actually run GLM-5.3-Flash on
   a P40 (docs/MODELS.md:36 says supported, measured with two P40s; docs/SPEEDS.md has no P40 GLM row). This plan's premise
   ("The manager card-tests on Paul's P40") says yes; if the A/B never runs, the port stays inert debt.
3. **The sm_61 compile and the HIP compile are unverified on this host** (no CUDA 12.x, no ROCm — §4). The sm_75
   compile plus the HIP preprocessing exclusion are the most this box can say; a CUDA 12.4+ sm_61 compile could
   still differ in warnings (the tree's CUDA-13-vs-12 surface is wider than these two TUs).
4. **The `said[16]` one-shot in the tiled dispatch is a plain static bool array**, the PR's shape and the file's own
   `tc_ok[dev]` idiom — not the atomic exchange the qsa-tc-sm86 L-1 review standardized on in engines/qfn. Under
   concurrency the worst case is the one log line printing twice or not at all (the file's existing prints share the
   property); left as the PR's, noted for the next pass through this file.
5. **The CHANGELOG's duplicate "### Saguaro 1.3.6 (unreleased)" header** (pre-existing at the base, CHANGELOG.md:22
   and :27 after this task's line went under the first) is left for the next 1.3.6 line's fold, per the nits-136-b
   note and the ik2-wgmma precedent.
6. **Upstream's numbers are the PR author's** (2x P40 250 W, PCIe 3.0 x8, Maya-S24, `--bench` medians of 3
   alternated runs) — quoted as evidence, none re-measured here; our P40 shape (clock state, pack, chunking) may
   move them, which is what the A/B is for.
