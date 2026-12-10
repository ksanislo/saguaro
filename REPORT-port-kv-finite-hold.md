# REPORT-port-kv-finite-hold

Every int8/fp16 K/V writer in our engines now holds its value and its int8 group's stored scale inside fp16's finite
range, and caps the code so `code * scale` cannot round back to inf; every reader of an int8 KV scale reads a scale
already stored as inf or NaN as 0. The idea is Basalt PR 1999 (OnMoGa / Amelia Hamilton, https://github.com/jesdga95/basalt,
MIT License, Copyright (c) 2026 Jesús Gulfo, an open PR at head f305d2492e), re-implemented here - no Basalt code is
copied. The defect it fixes: one K or V value large enough made an INT8 group's stored scale (`amax / 127` as FP16)
overflow to inf past ~8.3M, or - past fp16's range but below that - keep a finite scale yet dequantize to inf in the
fp16 gather; either way every read of the group formed `0 * inf = NaN`, the NaN reached attention, the residual stream
and the head, and the poisoned block is saved with the conversation, so every later turn restored it and failed the
same way. The PR body's own design (the scale/cap arithmetic in one `q8_group_quant` in `q8_1_finite.hpp`) is what this
port re-implements. CPU tests and compile checks only - no GPU touched; the card runs are the manager's.

Base: 39e2655b4f (dev, 1.3.6-dev) on saguaro/q1-port-kv-finite-hold. Five commits:

| commit | step |
|---|---|
| 0c7de342b5 | 1 - engines/qfn: every int8/fp16 K/V writer + reader, and kv_q8_parity's overflowing-row section 4 |
| 48bf9e3135 | 2 - maya tree: the GLM latent records + the src/ int8/fp16 KV twins, and glm_lat8_test's poison records |
| 470bf6a479 | 3 - hy4 + ling: their own int8/fp16 KV caches, and ling's elastic YaRN re-rotation |
| 754032b4ea | 4 - the NOTICE.md credit + the CHANGELOG line under 1.3.6 |
| (this) | 5 - the REPORT |

## The audit (the plan's list)

The plan: "find every K/V writer in our engines (engines/qfn int8 K/V + scales, src/* engines) that can produce
inf/NaN from a large activation (scale overflow, half conversion), clamp/hold as upstream does where it applies."
Every engine's K/V writer was surveyed; the ones in the half-scale class are fixed, the rest are disclosed below.

- **engines/qfn - in class, fixed (step 1).** The int8 KV append (decode + prompt), the fp16 decode pool, and the
  YaRN re-rotation's re-quantization.
- **the maya tree - in class, fixed (step 2).** The GLM DSA latent records (int8 + fp16), and the src/ tree's own
  int8 KV (kv_q8.cu) and prompt append (prefill/kernels.cu).
- **hy4 - in class, fixed (step 3).** kv_store_kernel (fp16) and kv_store_q8_kernel (int8 latent + fp16 rotated part).
- **ling - in class, fixed (step 3).** kv_store_split_kernel (int8 latent, fp16 latent, k_pe) and
  kv_rerotate_yarn_kernel (the elastic YaRN re-rotation, which can push a stored k_pe row past fp16's max).
- **mm3 - NOT in class.** `put_row`'s kKvI8 stores its scale as F32, not FP16 (src/mm3/mm3_kernels.cu:301,
  `const float s = am / 127.0f;`; the format comment at :289 says "an F32 scale"). An F32 scale does not overflow to
  fp16's inf. kKvFp8 / kKvFp4 use E4M3 / E2M1 with their own exponents. Untouched.
- **ds4 - NOT in class.** `mla_kv_store_kernel` (src/ds4/ds4_kernels.cu:5940) stores the whole row as BF16
  (`f2bf16`, :5951/:5956-5957); BF16's exponent is fp32's, so a realistic activation cannot overflow it, and there is
  no int8 scale to overflow. (The `f.dst_f16 ? __float2half_rn : f2bf16` at :319 is the decode/dequant output path -
  `r[j] = q * s` over already-quantized data - not a KV writer from activations.) Untouched.
- **ik2 - no own KV writer.** It reuses ds4's MLA cache (BF16). Untouched.

## What changed

### Step 1 - engines/qfn (0c7de342b5)

`engines/qfn/include/strata/kernels/q8_1_finite.hpp` - #606's activation-finite header, extended with the shared KV
arithmetic: `q8_group { sbits, sf, qcap }` and `q8_group_quant(amax)` (the scale held to the finite half range, the
code cap keeping every dequantized value inside it, `__fdiv_rn` pinning the two divisions). Writers: `kv_q8.cu`'s
`kv_append_q8_kernel` (the decode append), `prefill/kernels.cu`'s `kv_append_kernel` (the prompt append, int8 branch
and fp16-pool branch), `qsa.cu`'s `kv_append_kernel` (the fp16 decode pool), `yarn_step.cu`'s `q8_kernel` (the
re-rotation's re-quantization, whose stored-scale read is guarded too) and `f16_kernel` (the fp16 re-rotation).
Readers (a non-finite stored scale read as 0): `kv_q8.cu`'s 4-wide and pre-75 8-wide gathers, `qsa_decode_attn.cu`'s
`load8_q8` and the three KV_MODE 1 V-scale sites, `qsa_prompt_attn.cu`'s every k/v scale read, `qsa_pattn.cu`'s
`stage_rows` and `ps_value_d4`'s value load. Test: `kv_q8_parity.cpp` section 4.

### Step 2 - the maya tree (48bf9e3135)

`include/maya/kernels/q8_1_finite.hpp` - the new maya twin of step 1's header (`kHalfMax`, `q8_1_finite`,
`q8_group_quant`). Writers: `glm_fast.cu`'s `lat8_store_warp` and `lat_put`'s FP16-row branch, `glm_batch.cu`'s
`lat_put` (both branches), `glmd_batch.cu`'s `lat8_store_warp`, its FP16-row branch and its `k_pe` writes,
`src/kernels/cuda/kv_q8.cu`'s `kv_append_q8_kernel`, and `src/prefill/kernels.cu`'s `kv_append_kernel` (int8 branch
and fp16-pool branch). Readers: `glm_fast.cu`'s `lat8_f` and its MLA staging read, `glm_lat8.cuh`'s `lat8_h4` /
`lat8_h8` via a new `lat8_scale` bit-check guard (covering all of `glm_batch.cu`'s lat8 reads), and `glmd_batch.cu`'s
`lat8_f`, `lat_h8` and `pre_store`. Test: `glm_lat8_test.cu`'s poison records.

### Step 3 - hy4 + ling (470bf6a479)

Both engines include `include/maya/kernels/q8_1_finite.hpp` (ling qualifies it `maya::kernels::`, as `ling_model.cu`
already includes the maya kernel headers). Writers: hy4's `kv_store_kernel` (the fp16 latent and k_pe) and
`kv_store_q8_kernel` (the int8 latent via `q8_group_quant` and the fp16 rotated part); ling's `kv_store_split_kernel`
(the fp16 latent, the int8 latent via `q8_group_quant` and k_pe) and `kv_rerotate_yarn_kernel` (the re-rotated value).
Readers (a non-finite stored scale read as 0): hy4's `attn_kernel`, `attn2_kernel`'s `sc[]` staging,
`attn_wmma_kernel`, `attn_tc_kernel`, `attn_flash_kernel` and `kv_deq_kernel`; ling's `lat_q8_to_f16_kernel` and the
two MLA decode attention readers (`mla_dec_wmma_kernel`, `mla_dec_wmma_hg_kernel`). The fp16-pool reads (attn2's
rotated part, the wmma `kb` tiles, the indexer's `pooled8`) are read as-is, as upstream leaves them - the writers now
keep those pools finite.

### Step 4 - the credit (754032b4ea)

NOTICE.md: the Basalt PR 1999 attribution - no Basalt code is copied; the arithmetic is re-implemented as this tree's
own. CHANGELOG: the one line under 1.3.6.

## Exactness (the plan's "exact results first")

A change that moves output bits says so and why. It moves bits in exactly one class, and that class is the fix.

- **`q8_1_finite` and the scale clamp are no-ops for `|v| <= 65504`** (`fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v`),
  and a NaN stays NaN (the comparison is false for it). Every fp16-pool value inside the range is stored bit for bit as
  before; only a value past fp16's max (which used to store inf) is now held to +-65504.
- **The code cap is exactly 127 whenever the stored scale is at most 515.8** (65504/127). The held amax is `<= 65504`,
  so the scale is `<= 516.0`; the cap is 127 for every amax below 65500.25 and 126 only in the band
  amax in [65500.25, 65504], where the scale rounds to 516.0. In that band the old code allowed a 127 code, and
  `127 * 516 = 65532` rounds to fp16 **inf** - the one class that used to poison. The new cap gives `126 * 516 = 65016`,
  finite. So only the groups that used to dequantize to inf/NaN differ; every finite group stores and reads the same bits.
- **The divisions are pinned.** `q8_group_quant` uses `__fdiv_rn`, IEEE round-to-nearest regardless of flags; the old
  writers used plain `am / 127.0f`. None of the KV files this port touches is compiled with `--use_fast_math` - in both
  the top-level and the engines/qfn builds that flag is confined to the `native_*` GEMM/attention adapters and the
  `mmq`/`kq` quantized-GEMM targets (CMakeLists.txt:814-819 and :2401; engines/qfn/CMakeLists.txt:776-790 and
  :2201-2314), none of which is a KV writer - so in exactly these files the old plain `/` was already IEEE
  round-to-nearest: the new `__fdiv_rn` produces the bits the old division did, and pins them even if a future build
  adds fast-math here. (The writers' code-quantization division `y / scale` stayed plain `/`, as the old code had it -
  IEEE in these non-fast-math files, so bit-identical.)
- **A CPU-only mirror of the shared arithmetic** (`scratch/band_check.cpp`, g++, mirroring `q8_group_quant` with the
  host-callable `f16_bits.hpp` converters) confirms it across the range: the stored scale bits equal the old
  `__float2half(am/127)` for every reachable amax (1 .. 65504 all `scale_bits_match=yes`); `qcap` is 127 below the band
  and 126 within it; the old `127 * sf` rounds to fp16 inf only inside the band; `q8_1_finite(1e8) = 65504`,
  `q8_1_finite(65505) = 65504`, `q8_1_finite(NaN) = NaN`; an all-NaN group's amax is NaN, which takes
  `q8_group_quant`'s `amax > 0.0f` false branch - scale 0, codes 0 (a lost group that reads back as 0, not a NaN).

The unit tests' overflowing rows are the GPU tests below (kv_q8_parity section 4, glm_lat8_test's poison records); the
CPU mirror above verifies the arithmetic they exercise without a card.

## Tests run (CPU only, one at a time)

- `scratch/band_check.cpp` (g++, `-I include`): the exactness mirror above - **ran, all as predicted** (scale bits match
  for every reachable amax, the cap is 127/126 at the band, all-NaN gives scale 0 / codes 0, the hold clamps +-1e8 to
  +-65504 and passes NaN through).
- Compile checks (nvcc 13.1, `/usr/local/cuda/bin/nvcc`, not on PATH): step 3's `src/hy4/hy4_kernels.cu` and
  `src/ling/ling_kernels.cu` compiled clean at `-arch=sm_80` (hy4's few warnings - `sh`, `kWR/kWDS`, `kIxTile/kIxPB/kIxLD`
  - are pre-existing dead code, unrelated to the edits; ling compiled with no warnings). Steps 1-2's touched TUs
  (the qfn and GLM/src `.cu` files) were compile-checked clean in those commits; `engines/qfn/.../native_mmvq.cu`
  exceeds a 120 s shell timeout and was not recompiled here (the header change is additive and already exercised via
  kv_q8.cu).
- `engines/qfn`'s `kv_q8_parity` and `tests/glm_lat8_test` are GPU tests - compile-checked, **not run** (no GPU); the
  manager card-runs them (below).

## GPU list for the manager

- **Builds:** the engines whose `.cu` edits are compiled here but not fully built/linked - `maya-qfn` / engines/qfn
  (step 1), `maya_engine` + `maya-hy4` + `saguaro-ling` (steps 2-3; the GLM/src, hy4 and ling kernels).
- **Card runs (the plan's overflowing-row unit tests):**
  - `kv_q8_parity` (engines/qfn, CMake target) - section 4: a group with amax 1e8, a page with stored inf scales and
    zero codes, a single NaN and an all-NaN group must gather only finite values, and the fp16 pool's append must store
    the clamped value; section 1's host reference mirrors the shared quantization.
  - `glm_lat8_test` (CMake target) - the poison records: a record whose scales are all Inf (codes alternating 0 and
    -128, so an unguarded read forms both `0 * Inf = NaN` and `-128 * Inf = Inf`) must read as finite zeros.
  - hy4 / ling have no new kernel-level unit test (they reuse the helpers the two tests above exercise); a card run of
    hy4 and ling with a deliberately huge latent - confirming attention stays finite where it used to NaN - is the
    optional live confirmation.

## Out of scope (disclosed)

- **`kv_q4.cu` (src/kernels/cuda/ and engines/qfn/src/kernels/cuda/) - the same class, upstream left it, no change.**
  It is ggml's q4_0 asymmetric format: `d = mval / -8` stored as fp16 (`f16_from_f32(d)`, src/kernels/cuda/kv_q4.cu:83/90),
  so its scale overflows to inf past `|mval| > 524,032` - a *lower* threshold than q8's ~8.3M, so q4 is the more
  overflow-prone of the two. Basalt PR 1999 scopes itself to the q8_1 / int8 KV and the fp16 pools and does not touch
  q4, so this port matches that scope and changes nothing; the KV is RMS-normalized (a huge activation is largely
  cancelled before it reaches the writer), which is why the threshold has not been hit. A follow-up candidate if the
  manager wants q4 held too.
- **engines/qfn's activation quantizers** that divide by 127 (dflash2.cu:346, dmtp.cu:39, fused_gr.cu:254,
  quantize_act.cu:101, s2_expert_grouped.cu:201) are F32-scale or already finite (#606's `q8_1_finite` / `q8_1_ds`) -
  not K/V writers. Untouched.
- **ling's `emb_rows_q8_0_kernel`** (src/ling/ling_kernels.cu:609) dequantizes the *embedding weights* (static model
  data, a q8_0 block's own scale), not the KV cache - not a writer that a large activation can poison. Untouched.
- **`engines/qfn/src/kernels/kv_hybrid_parity.cpp:105`'s host reference** uses the plain `f16_from_f32(amax/127)` +
  +-127 clamp; its test data is in range, so it still matches the new kernel bit for bit. Left unchanged deliberately
  (it is the reference, not a writer).

## Open questions

- **Whether `kv_q4.cu` (q4_0) should get the same finite hold.** It is the one remaining int8 KV format in the tree
  whose fp16 scale can overflow (past |mval| > 524,032), and upstream PR 1999 did not address it. Disclosed above; no
  change made, to match the port's "as upstream does" scope.
- **The two `q8_1_finite.hpp` twins.** engines/qfn's `strata::kernels` header (#606's, extended in step 1) and
  `include/maya/kernels` (step 2's new twin) carry the same `q8_1_finite` / `q8_group_quant`. They are separate trees
  (qfn vs the src/ engines) and were kept separate, as #606 and the maya headers already are; unifying them is a
  larger refactor outside this port.
- **The NOTICE credit's copyright spelling.** basalt's LICENSE reads "Jesús Gulfo" (accented); the PR 1670 credit on
  the sibling `port-cgroup-free-mem` branch wrote "Jesus Gulfo". This REPORT's branch uses the LICENSE-accurate
  "Jesús Gulfo" - to reconcile if both branches merge. The PR's own author (OnMoGa / Amelia Hamilton) is credited in
  the step 1 commit body; NOTICE credits the repo's LICENSE holder, as the precedent does.
- **CHANGELOG carries two "### Saguaro 1.3.6 (unreleased)" headings** (a pre-existing artifact); the new line went
  under the first, the empty duplicate is untouched - as the PR 1670 precedent did.

Boundary: everything under this worktree; scratch/ (gitignored) holds `band_check.cpp`, the commit-message drafts and
the `prs/1999.*` captures; `gh pr view 1999 -R jesdga95/basalt` (the plan's named source) for the PR's author, state
and commits; no GPU, no engine run; the PLAN file is gitignored and stays uncommitted; named-path commits, no
attribution lines, no sub-agents.