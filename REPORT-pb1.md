# REPORT-pb1: Qwen4-35B-A3B on QFN's compiled engine ("path B"), aimed at 1.3.0

This was a read-only audit of base `saguaro/dev` 6d3fd77e5 and llama.cpp-qwen4 59b716523. No code changed, nothing built, nothing run on a GPU.

Paths are relative to `engines/qfn/` unless they start with `tools/`, `src/metal/`, `saguaro.py` and so on (repo root). Q = `src/qwen35/q36_engine.cu`, G = `src/program/generate.cpp`.

## 0. Headline

**Qwen4-35B-A3B is the same graph as Qwen3.8-Flash-Next at smaller widths.** llama.cpp runs both through one `qwen4exp` graph (`src/models/qwen4exp.cpp`: `case 40: LLM_TYPE_35B_A3B; case 48: LLM_TYPE_A3B`) with no per-model branch. Both have hyper-connections, the QSA indexer, PLE, interleaved M-RoPE and an MTP block. The only structural differences are in how tensors are packaged: merged tensors, and an MTP (NextN) block inside the file.

So generalising QFN's engine is a sizes job, not an architecture job:
- Host code (verify, layer, mtp, session, most of generate) already reads `core::ModelGeometry`.
- The compiled-in shape lives in about 30 `constexpr` blocks in the CUDA/HIP kernels and `prefill.cpp`, plus the router and MoE paths fixed to top-10 of 512 experts.
- Six of Qwen4's dims are identical to QFN's: head_dim 256, rope 64, GDN state 128 with 16 K heads, conv 4, hc 4, and the indexer (4×128, block 4, budget 2048). So the QSA selection, indexer and GDN-state kernels need **no change**.

What changes (Flash-Next → Qwen4-35B-A3B, as read from the shipped GGUF):

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| hidden | 2560 | 2048 |
| layers | 48 | 40, plus in-file MTP blk.40 |
| query heads (G = per KV head) | 24 (G = 12) | 16 (G = 8) |
| GDN V heads / value dim / conv channels | 48 / 6144 / 10240 | 32 / 4096 / 8192 |
| hc_lr / hc_dim | 320 / 10240 | 256 / 8192 |
| experts | 512, top-10 | 256, top-8 |
| expert and shared FF | 640 | 512 |
| PLE row | 160 | 128 |
| tokenizer pre | qwen35 | qwen4 |

Estimate: **about 75 h to a 1.3.0 that serves both models from one engine on CUDA, HIP and Pascal**, and about 45 h after that (Metal, dense Qwen4, speed fast paths, retiring q36).

**Bug: `core::qwen4_35b_a3b()` in `include/strata/core/geometry_table.hpp:31-47` does not match the real file.**
- The row says indexer 16-or-4 × **256**, **no PLE**, and hc_lr **320** (left at the default).
- The shipped unsloth GGUF has indexer **4×128**, **PLE on layer 1 with row 128**, and hc_lr **256**.
- So `geometry_row()` never matches it, and the log says "a shape not in the table".
- It is harmless today, but must be fixed before this row becomes the second compiled shape.

## 1. QFN's compiled path: every place fixed to Flash-Next's shape

**What generalising takes (the action codes used below):**
- **T** = add a template instantiation for Qwen4's size. QFN keeps its exact instantiation, so it stays bit-identical.
- **R** = read the value at run time from `ModelGeometry`, which `core::geometry_from_gguf` fills from the GGUF. Use this only where the order of arithmetic does not depend on the value.
- **G** = gate the fast path to QFN's shape and fall back to the generic kernel. No numeric change for QFN; slower for Qwen4 until Phase 4.
- **0** = nothing to do: the value already matches, or it is tuning.
- **X** = not needed for Qwen4 (the S2/Q2_0 artifact pack, the DFlash2 drafter). Keep refusing other shapes.

### 1.1 Compiled-geometry contract (host)

**`include/strata/core/geometry.hpp:22-71`**
- Fixed: `ModelGeometry`'s defaults are Flash-Next's, and `kCompiledGeometry` (`:84`) is the only compiled shape.
- Takes (R): a list of compiled shapes, `kCompiledGeometries[] = {flash_next, qwen4_35b}`; kernels static_assert against the list.

**`geometry.hpp:88-90`**
- Fixed: `compiled_indexer_ok` accepts 128 or 256 wide × 4, 8 or 16 heads.
- Takes: 0 (Qwen4 is 128×4).

**`include/strata/core/family_layout.hpp:229-310`**
- Fixed: `compiled_geometry_mismatch` refuses top-k other than 10, more than 512 experts, and every non-Flash-Next field.
- Takes (R): compare against the shape list; allow top-8 with 256 experts.

**`family_layout.hpp:349-352`**
- Fixed: the layout check already knows the merged tensor names. The loaders do not (see 1.6).
- Takes: 0.

**`include/strata/core/geometry_table.hpp:31-47`**
- Fixed: the `qwen4_35b_a3b()` row is wrong (see section 0).
- Takes: fix it to indexer 4×128, hc_lr 256, PLE 1 with row 128, 1 MTP layer.

**`geometry_table.hpp:79-84` and `:166-192`**
- Fixed: `kGeometryRows` and `choose_geometry`, where "Compiled" means Flash-Next only.
- Takes (R): mark the Qwen4-35B row Compiled.

**`include/strata/artifact/gguf_reader.hpp:659, 793-800`**
- Fixed: `read_geometry` and `geometry_unsupported` (the older guard) are pinned to `kCompiledGeometry`.
- Takes (R): use the shape list.

**`G:3016-3041`**
- Fixed: the family switch. A qwen4exp file that isn't Compiled is handed to `qwen35::run` (q36).
- Takes: 0 (it follows `choose_geometry`).

**`G:1401` and `G:1425`**
- Fixed: `layer_idx >= 48` (route-trace bounds).
- Takes (R): `g.n_layers`.

**`G:2728`**
- Fixed: `out(kTok * 2560)` in the PLE probe.
- Takes (R): `g.n_embd`. The PLE gather is 16 heads × row = n_embd in both models.

**`G:843` and `G:14028`**
- Fixed: eos {248044, 248046} and `kImagePad` 248056.
- Takes: 0, since Qwen4's GGUF has the same ids. Better to read `tokenizer.ggml.eos_token_id` and `ple.image_token_id`.

**`include/strata/plan/plan.hpp:24-63`**
- Fixed: the planner's defaults (48 layers, 12 QSA layers, 48 V heads, 10240 channels, blob 1382400).
- Takes (R): fill from `ModelGeometry`; it only sizes memory.

**`include/strata/core/session.hpp:35,40`**
- Comments only.
- Takes: 0.

### 1.2 Decode kernels (`src/kernels/cuda`)

**`fused_gr.cu:29-32`: `N=2560, HC=4, D=N*HC, LR=320`, used in about 60 places in the file.**
- The derived literals:
  - `:533`: Q32 blocks = N/32
  - `:807`: `H_TILE=1280`
  - `:1066-1139` and `:1263-1316`: tile 2560/1280 and the `gr_down_multi_kernel<1280|2560>` instantiations
  - `:1389`: NQ
  - `:1528`: slice 2048
  - `:1609`: `Q8_KC=640`
  - `:2811`: `uh*160`
- `fused_gr_supported` (`:2373`) requires an exact match. `verify.cpp:814` calls it, so today the whole decode window refuses any other shape.
- Takes (T): `template<int N, int LR>` (HC stays 4), instantiated for <2560,320> and <2048,256>, with tiles N and N/2. Re-derive `:807`, `:1609` and `:2811` as N/2, D/16 and N/16. **About 6 h.**

**`qsa_decode_attn.cu:23-24`**
- Fixed: `HD=256, G=12`. `:671-684` hand-unrolls 12 accumulators as 3 float4.
- Takes (T): `template<int G>`; G=8 folds 2 float4.

**`qsa_prompt_attn.cu:27-29`**
- Fixed: `HD=256, G=12`, with mma tiles per G.
- Takes (T): a G=8 instantiation; check the sm_70/75 mma tile mapping at `:1483`.

**`qsa_pattn.cu:56-62`**
- Fixed: `HD=256, G=12`.
- Takes (T): G=8.

**`native_flash_attn.cu:55` and `:196-203`**
- Fixed: `kv = head/12`, and refuses anything but 24/2/256.
- Takes (R): `G = n_head / n_head_kv`. Used by `layer.cpp:117` (short attention).

**`native_qsa_score.cu:32`, `native_qsa_indexer.cu:37`, `qsa_select.cu:25`**
- Fixed: `D=128, HEADS=4, R=4, ROT=64`.
- Takes: **0** (Qwen4 matches).

**`native_gdn.cu:38`, `fused_gdn.cu:13`, `native_gdn_preprocess.cu:35`, `verify_kernels.cu:27`**
- Fixed: `S=128`.
- Takes: **0**. The V-head count is already a run-time argument.

**`yarn_step.cu:16`**
- Fixed: `ROT=64`.
- Takes: 0.

**`native_router.cu:73-209, 280-292, 375-411`**
- Fixed: the pinned 512-expert, top-10 kernels.
- Takes: 0. `:340-342` already has a (256, 8) path, which q36 uses.

**`router_top10.cu:65, 411, 433`**
- Fixed: 64 to 512 experts, k up to 32.
- Takes: 0.

**`route_prior.cu:32-68`**
- Fixed: 512 experts, top-10 (opt-in).
- Takes (G): already gated to 512/10 at `verify.cpp:2083-2085`.

**`native_moe.cu:72-201`**
- Fixed: the combine step, unrolled for k == 10.
- Takes (T): `template<int K>` for 10 and 8.

**`native_ple_postops.cu:36-48` and `:250-284`**
- Fixed: `N=2560, H=4, D=N*H, HISTORY=9`; 512 threads.
- Takes (T): instantiate for 2560 and 2048.

**`ple.cu:238` and `include/strata/kernels/ngram.hpp:31-53`**
- Fixed: `NG_N_EMBD=2560`, `PLE_HEAD_DIM=160`, `NG_HC_DIM`, `PLE_ROW_BYTES` and its `_MAX`.
- Users: `ngram.cpp` (18 uses), `verify.cpp` (12), `prefill.cpp` (5), `layer.cpp` (3), G (4), and the Metal files.
- Takes (R): row and width at run time; keep the `*_MAX` values as buffer bounds.

**`s2_expert_grouped.cu:40-42`**
- Fixed: `H=2560, FF=640`.
- Takes: X for the trunk. The MTP drafter uses it (see 1.5).

**`iq_kernels.cu:3498, 3600, 4300-4318, 4352, 4404, 4720, 5665-5878`**
- Fixed: the fast expert paths are gated to 2560/640. `:5738` already has a `q36geo` path for 2048/512/Q5_K.
- Takes (G). The generic path (`:4906`) already takes the shape at run time. Qwen4 fast paths come in Phase 4.

**`native_mmvq`, `dequant_bf16`, `quantize_act`, `gr`, `gdn`, `native_qsa`, `native_rope`, `elementwise`, `sampler`, `bf16_gemv`, `native_gr_*`**
- Only block formats and tuning tables (for example `native_mmvq.cu:3315-3362` and `:2473`).
- Takes: **0**.

**`verify_kernels.cu:719-783`**
- Fixed: a `48*8` grid. This is an SM-count heuristic, not the layer count.
- Takes: 0.

**`verify_kernels.cu:1295`**
- Fixed: `kVerifyMaxT * 10` as a bound.
- Takes: 0 (top-8 fits inside it).

**`dflash2.cu:19,100`, `include/strata/core/dflash2.hpp:98`, `core/dflash2.cpp:168`**
- Fixed: the DFlash2 drafter at 2560.
- Takes: X (it is a Flash-Next-only drafter).

### 1.3 Prompt-read (prefill)

**`src/prefill/prefill.cpp:140-141`: `N=2560, HC=4, D, LR=320, K=10, NE=512, C=10240, ZV=6144, HV=48`.**
- Takes (R): this is host code; make them members filled from the geometry. **About 5 h.**
- Literals tied to them:
  - `:1262`, `:1772`, `:3882`: `T*512` and `T*12288`
  - `:1356-1448`, `:1786-1802`, `:2412-2440`, `:2689`, `:4751-5503`: the 1280/640 MoE buffers and mmq calls (about 50 lines)
  - `:1553-1555`: refuses anything but 2560/640 (the artifact path)
  - `:4031`: `rope(q, T, 24, 256, 6144, ...)`

**`prefill.cpp:155, 238, 293, 2740, 5740`**
- Fixed: policy values, and the S2 blob size 1382400.
- Takes: 0 or X.

**`src/prefill/kernels.cu:25-26`: `N=2560, HC=4, D, LR=320, S=128, HK=16, HV=48, C=10240`.**
- Used by the hc mix/combine, GDN prep and conv kernels. `:2393` uses LR.
- Takes (T): `template<int N, int LR, int HV>`. **About 6 h.**

**`kernels.cu:2033-2076` and `:2815-2833`**
- Fixed: the S2 blob dequant and swiglu literals.
- Takes: X for the dequant; the swiglu's 640 becomes R (n_ff).

**`src/prefill/gdn_chunk.cu:31` and `gdn_chunk_sm75.cuh`**
- Fixed: `HK=16, HV=48, C=10240`.
- Takes (T): instantiate for HV 32 and C 8192.

**`moe_fused_iq.cu:77, 486, 718, 822, 1038-1042, 1466-1529`**
- Fixed: 2560/640 throughout.
- Takes (G) for 1.3.0: Qwen4 uses the kq mmq path instead. T in Phase 4.

**`moe_fused.cu:49-50, 233, 375, 420-421, 580, 737-738`**
- Fixed: the S2 artifact path.
- Takes: X.

**`moe_f16_common.cuh:50-51, 244` and `moe_f16_kq.cu:44`**
- Fixed: 640/2560.
- Takes (G), then T in Phase 4.

**`moe_mmq.cu:110-124`**
- Fixed: S2 offsets.
- Takes: X. The kq path (`mmq_kq_lib`, `moe_mmq_tab.cuh`) already takes the shape at run time. The `24`/`48` cases at `moe_mmq_tab.cuh:636-646` are tile widths: 0.

**`wmma_gemm.cu:584`**
- Fixed: the special GEMM for the hc down projection at 320/10240.
- Takes (G), or T for 256/8192.

**`gemm.cu:888-890` and `:904-915`**
- Tuning tables keyed on (K, N), plus `SAGUARO_HCD_EXACT` at 320/10240.
- Takes: 0. Add Qwen4's shapes when tuning.

### 1.4 CPU and expert-source paths

**`include/strata/kernels/cpu/expert.hpp:36-44`**
- Fixed: `H=2560, FF=640, NE=512`, plus derived values.
- Takes (R): split into `*_MAX` bounds and run-time dims. The Q2_0 row constants are X.

**`include/strata/kernels/cpu/pool.hpp:369,378`**
- Fixed: workspaces sized `ff[FF]`.
- Takes: 0 (they work as upper bounds).

**`src/kernels/cpu/expert.cpp:303-620` and `pool.cpp:1226-1230`**
- Fixed: loops over H and FF.
- Takes (R).

**`src/core/expert_source.cpp:5058-5060`**
- Fixed: refuses `n_embd != 2560`.
- Takes (R).

**`expert_source.cpp:5175, 5730` and `include/strata/core/expert_source.hpp:506`**
- Takes: 0 or R.

**`src/core/remote_experts.cpp:19-21, 271`, `peer_experts.cpp:29-30, 169`, `remote_expert_opt.cu:13-14`**
- Fixed: H, FF, CAP = MAXT×10, and k must be 10.
- Takes (R/T): allow k ≤ 10, with dims from the geometry.

**`include/strata/core/pin_budget.hpp:96-98`**
- A MiB budget, not geometry.
- Takes: 0.

**`layer.cpp:436, 468`, `verify.cpp:2043, 2083-2085`, `mtp.cpp:1190-1200`**
- Fixed: native-router fast paths gated to 512 experts with top-10.
- Takes (G): gate on `native_router_topk_supported` instead.

**`verify.cpp:814-817`**
- Fixed: requires `fused_gr_supported`, `ss.k == 10`, S 128 and conv 4.
- Takes (R): `ss.k <= 10`.

**`src/core/native_dense.cpp:159`**
- Takes (R): `g.n_layers`.

**`layer.cpp:2211`**
- Policy only.
- Takes: 0.

### 1.5 MTP drafter

**`include/strata/core/mtp.hpp:1-20` and `src/core/mtp.cpp:366-368, 964-1031`**
- The drafter reads a folder: dense.bin and experts.bin, with HF tensor names.
- Its experts are Q2_0 blobs run through `s2_expert_grouped`, which is fixed to 2560/640.
- Its other dims are already read at run time.
- To generalise:
  - (R) Make `tools/mtp_from_gguf.py` independent of the sizes. Today it assumes 512 Q2_0 experts; its eh_proj split into fc_embedding|fc_hidden is already there.
  - Run the drafter's experts through the shape-agnostic `native_expert_grouped`.

### 1.6 Loaders: merged tensors

**Loaders:** `native_dense.cpp:89,164`, `layout.cpp:53-70`, `layer.cpp:270-378`, `verify.cpp:1499-1505`, `prefill.cpp:3830-3837`.

**What breaks:** they require the separate tensors `attn_qkv` + `attn_gate`, `ssm_alpha` + `ssm_beta`, and `hc_*_down` + `_inject`. Qwen4's GGUF merges them:

| merged tensor | shape | separate tensors |
|---|---|---|
| `attn_qkv_gate` | [2048, 12288] | `attn_qkv` + `attn_gate` |
| `ssm_beta_alpha` | [2048, 64] | `ssm_beta` then `ssm_alpha` (**beta first**) |
| `hc_*_down_inject` | [8192, 260] | `hc_*_down` + `_inject` |

q36 already handles these (`Q:1946-1966`).

**Takes (R):** create `WeightRef` row views at byte offsets. **About 3 h.**

### 1.7 Pack and tools

- **`tools/iq_pack.py:202`:** `N_EXPERT = 512` is unused. Expert count and layers are read from the file, and NextN is subtracted at `:618-622`. Takes: 0.
- **`iq_pack.py` and the Qwen4 PLE tensors:** verify `blk.1.ple_key` ([2048, 8192] BF16) and the PLE table `per_layer_token_embd.weight` ([128, 160003584] IQ4_NL, in shard 2).
- **`tools/strata_tokenizer.py`:** comment only. Takes: 0.
- **`metal/tools/stream_experts.py:26`:** `NL, NE = 48, 512`. Takes (R).
- **`metal/tools/check_ref.py:18`:** a test. Takes: 0.

### 1.8 Metal build of QFN

It shares the host sources (`metal/CMakeLists.txt:95-127`) but has its own kernels and window driver, all fixed to Flash-Next's shape:

**`metal/src/engine/window.cpp:55`**
- Fixed: `N=2560, HC=4, LR=320, NFF=640, TOPK=10, NEXP=512, NVOCAB_MAX=248320`.
- Takes (R): a Geo struct.

**`window.cpp:523-577, 810-836, 1175, 1507-1587, 1706, 1851-1892, 2231-2448`**
- About 60 literals: 10240, 6144, 12288, 512, 48, 36, `GdnArgs{16,48,10240}`, the PLE history `4*9*10240`, and gemv tile picks keyed on `n_in`.
- Takes (R).

**`metal/src/engine/prompt_chain.inc:71-352`**
- About 20 literals of the same kind.
- Takes (R).

**`metal/kernels/qsa.metal:22-29`**
- Fixed: `QH 24, QKV 2, QD 256, QROT 64, IH 4, ID 128, QBUDGET 2051`.
- Takes (T): a function constant for QH; the rest match.

**`metal/kernels/gr2.metal:55, 139, 219`**
- Fixed: `xs_tg[TT][2560]` and `lo_tg[8][320]`.
- Takes (T): function constants or max bounds.

On the Mac, Qwen4 runs today on a **third** engine, `src/metal/qwen4/q4_metal.cpp` (`saguaro-qwen4-metal`, libllama plus Saguaro's protocol). Moving it onto QFN's Metal engine is the Mac half of path B (Phase 3).

### 1.9 Counts

| Kind | Count |
|---|---|
| Compile-time size blocks | about 30 (about 12 need T; 6 already right; the rest X or G) |
| Derived inline literals | about 190 (about 110 in `prefill.cpp`, `kernels.cu`, `fused_gr.cu`, `moe_fused*`) |
| Top-10 / 512-expert sites | 22 |
| Host guards and tables | 12 |
| Merged-tensor gaps | 4 tensors × 5 loaders |
| Metal | about 90 |
| Pack tools | 3 |

**Already right, no work:**
- QSA indexer, score and select kernels.
- GDN state kernels.
- M-RoPE: same sections [11,11,10,0] and freq_base 1e7.
- `native_mmvq`.
- `router_top10` and the (256, 8) router path.
- Generic native expert kernels.
- Vocab and special token ids.
- The conversation file's geometry guard (`conversation_file.cpp:820-823`): QFN and Qwen4 saves cannot be mixed up.

## 2. Qwen4-35B-A3B vs QFN: the differences

Sources: llama `qwen4exp.cpp` (`:26-171` hparams, `:173-338` tensors, `:458-588` graph, `:590-725` MTP graph), the shipped GGUF headers, and `Q:1780-1966`.

### 2.1 Dims

As in section 0's table. Where QFN's engine needs a branch:
- **8 query heads per KV head:** the qsa_* kernels (T) and `native_flash_attn` (R).
- **GDN V heads and conv width:** `kernels.cu` and `gdn_chunk` (T).
- **hc_lr:** `fused_gr`, `kernels.cu`, the hc GEMM in `wmma_gemm` and `native_ple_postops`.
- **Experts:** the router fast paths, `native_moe` K, the prefill K and remote/peer CAP.
- **n_ff:** the prefill MoE buffers and the fused-IQ fast paths.
- **Context:** the file says 1048576. QFN's K/V streaming handles that, but check the rope table: `layer.cpp:2326` has `kRopeBase 262144`.

### 2.2 Layer types

The same pattern of three GDN layers then one QSA layer (interval 4), so Qwen4 has 10 QSA layers.
- `attention.recurrent_layers` has 41 entries; the last one is the MTP block.
- `compress_ratios[40]` is ignored because only the trunk is checked.
- **No branch needed.**

### 2.3 QSA indexer

Identical (4×128, pool 4, budget 2048). **No branch.**

### 2.4 PLE

**Same as Flash-Next:** layer 1, ngram 3 × 8 heads = 16 heads, conv 4, the same eos and image ids, the same `layer_multipliers`.

**Different:**
- Row 128 instead of 160.
- `ple_key` is [2048, 8192].
- The table has 160,003,584 rows × 128 at IQ4_NL, in shard 2, about 11.5 GB.

**Branch:** the PLE kernels move to run time or T (1.2).

**Layer split:** QFN's split must keep layer 1 on stage 0, as q36 does (`Q:1496-1512`). Check `G:5451-5541`.

### 2.5 Hyper-connections

The same math, including the `output_hc_*` names.
- **Differences:** hc_lr is 256, and `hc_*_down_inject` is merged: [8192, 260] = 256 down rows plus 4 inject rows, both halves scaled by 1/hc (llama `:384-397`).
- **Branch:** loader views (1.6) and fused_gr T.

### 2.6 Interleaved M-RoPE

Identical (`include/strata/kernels/mrope.hpp:3,87`). **No branch.**

### 2.7 MTP block

**Where it lives:**
- QFN: a separate folder (`Qwen3.8-Flash-Next-MTP-Lamina`).
- Qwen4: inside the file as blk.40 (`nextn.eh_proj` [4096→2048], `enorm`, per-stream `hnorm`, `nextn.hc_head_*`), and also as its own `mtp-Qwen4-35B-A3B-Q8_0.gguf`.

**Math:** the same as QFN's drafter (`mtp.hpp:9-12`).

**Branch:** loader only (1.5). `geometry_from_gguf` already subtracts the NextN layer (`family_layout.hpp:75-80`).

### 2.8 Vision tower

Both use the external vision-qfn encoder and the GENI protocol (`G:3271, 14024, 17418`), with the same token ids. Neither engine loads mmproj itself.
- **Branch:** none in the engine.
- **Check:** vision-qfn emits 2048-wide rows for Qwen4.

### 2.9 Tokenizer and chat template

- **Same:** vocab 248320, eos and pad.
- **Different:** `pre` is `qwen4`, and there is no bos key. The GGUF's chat template is marked "compatibility only"; saguaro.py substitutes `QWEN4_TEMPLATE` (`:9864, 9886`).
- **Branch:** front end only. The compiled-path config writer (`saguaro.py:9968-10045`) must carry Qwen4's template, tool-call form and sampling from `tools/qwen4/models.json`.

### 2.10 Quant types

Qwen4 UD-Q4_K_XL uses:
- Q4_K, Q5_K and Q6_K experts (the Q6_K ones need `SAGUARO_Q6K_EXPERTS`, which is ON by default)
- Q8_0 dense tensors
- BF16 indexer and `ple_key`
- IQ4_NL embeddings and PLE table
- Q6_K output

The Mac's IQ3_XXS file is covered by `is_iq`.

### 2.11 GDN output gate

q36's `SAGUARO_QWEN4_GDN_GATE` defaults to sigmoid, which is QFN's behaviour. Only add a geometry flag if a SiLU config ever ships.

### 2.12 Dense Qwen4

Dense Qwen4 (27B; `models.json` "27b", unreleased) is refused by QFN's engine (`family_layout.hpp:237`). Supporting it is Phase 5.

## 3. What q36 has that QFN's engine lacks

### 3.1 Split and pipelined reads across GPUs: QFN has its own
- q36: `--split-gpus` / `--split-layers` (`Q:1495-1721, 5147-5156`).
- QFN: `--layer-split` / `--split-device` (planner at `G:5451-5541`), `batch_read_piece` (`G:22999`), `SAGUARO_PF_PEER_*` (`prefill.cpp:2351-2452`), and `--pipeline-windows`.
- To do: validate with Qwen4; the target is q36's 34.2 s for a 64K-token read on 4× T4.

### 3.2 Decode twins beside a read: QFN has its own
- q36 (`Q:2418, 2752-2759, 3076, 9206-9270`) calls them "QFN's read-beside" (`Q:9203`).
- QFN: `SAGUARO_PIPED_CONCURRENT` (`G:22660-22712`), `BATCH_READS_DECODE_WINDOWS` (`G:18709`), and the fast lane.
- To do: measure on Qwen4 and tune. Nothing to port.

### 3.3 int8 K/V spill to host: QFN has it
- QFN: `--kv-resident` (`G:3848`), host copies (`layer.cpp:758-774`), `SAGUARO_KV_HOST_ELASTIC` (`G:9601`), int8/k8v4 (`G:4399`).
- It is built around QSA layers, which Qwen4 has.

### 3.4 RAM cache sized from free RAM: QFN has it
- QFN: `G:864-882`, `conversation_memory.cpp:255,334`.
- q36 copied it.

### 3.5 Async restores: q36 only, port it
- q36: `fetch_beside` (`Q:8105-8145`, `session_cache.hpp:126`). CHANGELOG 1.2.14 reports 110K tokens restored in 8 s while 4 conversations kept writing.
- QFN: only a background preload (`session_dir.cpp:130-132, 531`); the request fetch at `G:21496` is synchronous.
- Port: put the fetch on a SessionDir worker and have the slot wait on it. **About 5 h.**

### 3.6 Live read rate: QFN has it
- QFN: `G:8848, 11964-11990`.
- q36 copied its format.

### 3.7 BYIELD: QFN has it
- QFN: `G:14202, 17374-17391`. q36's version is QFN's give-way (`Q:8404`).
- Gap: QFN's pipelined read never yields (`G:279`), and the read-time admit drops BYIELD (`G:17570-17577`).
- Optional fix: **about 3 h**.

### 3.8 Smaller q36-only items
- **LM-head split across GPUs** (`Q:2078`): check QFN's head memory on 4× T4.
- **`--mtp-gguf`:** covered in 2.7.
- **The q36 wire tests and checks** (`serve/test_qwen4_*`, `tools/qwen4/*`): re-point them at the compiled path. The protocol is the same.

### 3.9 What Qwen4 gains on the move to QFN
- NVMe file tier.
- Adaptive expert placement.
- Peer experts / P2P.
- CPU expert pool by default.
- Lookahead and suffix drafting.
- Snapshot/file format with Q11 logging.
- Turbo.
- The identity and KL tooling.

## 4. q36 after path B (Ken, 12-04)

Rule: no new Qwen4 work in q36. Qwen4 replaces Qwen3.6, so q36 survives only if a Qwen3.6 size such as 0.8B never gets a Qwen4.

### 4a. What q36 keeps vs what goes

**Kept for Qwen3.6 (`qwen35moe`):**
- GGUF loader and expert repack.
- Pre-norm residual driver.
- GDN via `fused_gdn`.
- Dense attention with no indexer (16/2 × 256, split-K).
- MoE: native router 256/8, grouped experts, shared expert, combine.
- Chunked prompt read and graph decode.
- The serve protocol and sessions (`qwen35/session_{log,folder,cache}.hpp`), plus sampling.
- In-file MTP.
- `--vision`.
- The conversation cache.
- Async restore (it is generic, and it is the reference for the QFN port).
- `strata-q36ref`.

**Goes (Qwen4-only, behind `m.q4`, 107 references):**
- `q4_kernels.cuh` (855 lines: `k_hc_*`, `k_idx_*`, `k_attn_*_sel`, `k_ple_*`, `k_mtp_cat`).
- `qwen35/q4_ref.hpp` (223 lines).
- The merged-tensor loads (`Q:1946-1966`) and the Qwen4 load branch (`Q:1780-1800`).
- The int8 K/V with indexer key, `HostKv`, and `--kv-resident` (`Q:382-413, 2235-2303, 3096-3342, 9024`).
- `--split-gpus` and the split read (`Q:1495-1721, 1925-1930, 5147-5156, 9161-9178`); Qwen4 only per `Q:1926`.
- The twins (`Q:2418, 2752-2759, 3065-3076, 9206-9270`).
- The Qwen4 MTP batch path.
- The dense-Qwen4 branches.

That is roughly 3.5k of the 9.5k lines in `q36_engine.cu`, plus all of `q4_kernels.cuh`.

**Hold point:** dense Qwen4 27B runs only on q36. Its code can be deleted only after Phase 5, or once 27B is dropped from the catalog. Until then, freeze it as legacy.

### 4b. Setup and catalog per option

Today Qwen3.6 has no entry in the README table (`README.md:40-49`), `data/api-prices.json`, `configs/`, or the saguaro.py/setup.py catalogs. It exists only in the engine (`G:3016-3041`), the build, `docs/SETTINGS.md:2395`, and `tests/core/model_family_test.cpp`.

| Item | Keep as legacy (Qwen3.6 only) | Drop q36 |
|---|---|---|
| Build: `engines/qfn/CMakeLists.txt:896-918`, top-level `CMakeLists.txt:2361-2465` | Keep the targets; strip q4; add `SAGUARO_QWEN36_LEGACY` (ON for CUDA/HIP, OFF for gfx906) | Remove the targets and `SAGUARO_HAVE_QWEN35` |
| Family switch `G:3016-3041` | qwen35moe goes to q36; qwen4exp goes to Compiled or is refused; remove `SAGUARO_QWEN4_PATH=runtime` | Delete it; qwen35moe is refused with "Qwen3.6 is not supported; use Qwen4" |
| `geometry_table.hpp` / `--print-path` | Runtime rows for Qwen3.6 only | Compiled rows only; answers compiled or refused |
| saguaro.py Qwen4 setup (`:9905-10360`; runtime branches at `:9948, 9980, 10020, 10159-10172, 10359`) | Remove the Qwen4 runtime branches; no Qwen3.6 entry (none exists) | Same, and remove the runtime path entirely |
| `tools/qwen4/models.json` | 35b-a3b moves to compiled; 27b stays runtime until Phase 5, or is dropped | 35b-a3b compiled; 27b dropped or deferred |
| `tools/qwen4_fit.py`, `tools/test_setup_qwen4.py` | Move to `tools/qfn_fit.py` | Same |
| `serve/qfn_engine.py`, `saguaro.py:5912-5913` (`saguaro q36:` log matching) | Keep for Qwen3.6 | Remove |
| README table | Qwen3.6 not listed; recheck the Qwen4 row's four columns | Same |
| `data/api-prices.json` | No change | No change |
| `configs/` | Nothing points at Qwen3.6; regenerate the Qwen4 configs | Same |
| Tests (`serve/test_q36_read_beats.py`, `q36_serve_wire_test.cpp`, `q36_session_test.cpp`, `tools/qwen4/q36_serve.py`, `tools/qwen4/*_check.py`) | Keep the q36 unit tests; re-point the qwen4 checks | Delete the q36 tests; re-point the qwen4 checks |
| Docs (`SETTINGS`, `TUNING`, `TROUBLESHOOTING`, `NEW-MODEL-CHECKLIST`) | Mark `SAGUARO_Q36_*` as Qwen3.6 legacy; the checklist's reference becomes QFN | Remove `SAGUARO_Q36_*` |
| Metal `saguaro-qwen4-metal` | Unaffected until Phase 3, then retired | Same |

**Recommendation:** drop q36 at 1.3.1. 1.3.0 keeps the `SAGUARO_QWEN4_PATH=runtime` hatch for one release. If a size exists that Qwen3.6 has and Qwen4 never will, keep the stripped legacy version instead.

**Cost:**
- Strip: about 6 h.
- Drop: about 3 h for code plus 2 h for tests and docs.
- Setup/catalog: about 3 h in both cases.

## 5. Phased plan to 1.3.0 (one engine for Qwen4 and Qwen3.8-Flash-Next)

### Keeping QFN exact at every phase

- **How kernels change:**
  - T keeps QFN's exact instantiation, so its machine code is unchanged.
  - R is used only for host-side sizes and offsets, never where it would change a reduction's order.
- **Merge gate for every phase:**
  - QFN identity gate: greedy tokens plus a logits hash, bitwise against the Phase 0 baselines on sm_75 T4, gfx12 9070 XT, sm_61 P40 and Metal M2 (the M2 covers the shared host code).
  - `tools/qfn/kl.py` over `kl-set.json` unchanged.
  - `tools/qfn/speed.py` within noise.
- **Qwen4 behaviour** goes behind `g != flash_next` only, never as a changed default.

### P0: baselines and the shape list (3 h)
- Fix the table row.
- `kCompiledGeometries[2]` behind `SAGUARO_QWEN4_PATH=compiled`.
- Capture the QFN identity, KL and speed baselines on the four backends (about 2 h of card time).
- Capture the Qwen4 llama.cpp reference with `tools/qwen4/crosscheck.py`.

### P1: smallest end-to-end step (1.3.0, about 30 h)

Qwen4 through saguaro-qfn's compiled path on one card (P40 24 GB, or any 24-32 GB card), with experts on the GPU or the PCIe tier: prompt read plus decode, one slot, no MTP, KLD-checked.

| Step | Work | Hours |
|---|---|---|
| 1a | Merged-tensor loader views; bounds at `native_dense.cpp:159`, `G:1401/1425/2728` | 4 |
| 1b | Decode: `fused_gr` T<N,LR>; `qsa_decode_attn` G=8; `native_flash_attn` R; `native_moe` K=8; the `verify.cpp:814` gate; router gates | 11 |
| 1c | PLE: `ngram.hpp/.cpp` at run time; `native_ple_postops` T<2048> | 4 |
| 1d | Prompt read: `prefill.cpp` sizes from the geometry (about 70 sites); `kernels.cu` T<N,LR,HV>; `gdn_chunk` (+sm75) T; `qsa_prompt_attn`/`qsa_pattn` G=8; gate `moe_fused_iq`, `moe_f16` and the `wmma_gemm` hc GEMM | 9 |
| 1e | KLD vs llama.cpp (no worse than q36), plus the QFN gate | 2 + card time |

### P2: serving parity, then flip the default (1.3.0, about 30 h)

| Step | Work | Hours |
|---|---|---|
| 2a | CPU pool and remote/peer experts independent of the sizes | 5 |
| 2b | Multi-GPU: PLE layer on stage 0; 4× T4 and 2-card HIP; pipelined read, concurrent decode, `--kv-resident` int8 at 1M context; the rope table | 5 + card time |
| 2c | MTP: `mtp_from_gguf.py` for blk.40 and the MTP GGUF; drafter experts on native blobs; mtp.cpp gates | 7 |
| 2d | Async restore port | 5 |
| 2e | Setup: saguaro.py compiled-path config for Qwen4; `models.json` to compiled; `iq_pack` checks; re-point `tools/qwen4/*` | 5 |
| 2f | Builds: HIP (gfx12, gfx1100; gfx906 compile-only); sm_61 `check_pre75` and `build.sh --cuda 12.8`; KLD and speed vs q36 on T4, 9070 and P40; the QFN gate | 3 + card time |

At the end of P2, `choose_geometry` defaults to Compiled for Qwen4-35B, with the runtime hatch kept for one release.

**1.3.0 = P0 to P2: about 63 h of engineering plus about 12 h of card time and fixes, about 75 h in total.**

### After 1.3.0

| Phase | Work | Hours |
|---|---|---|
| P3 (1.3.x) | Metal: Geo struct in `window.cpp`/`prompt_chain.inc`; function constants in `qsa.metal`/`gr2.metal`; `stream_experts.py`; retire `saguaro-qwen4-metal` | 18 |
| P4 (1.3.x) | Qwen4 fast paths: `iq_kernels` kql/sub16/tq_sub8, `moe_fused_iq` T, `moe_f16` T, `wmma_gemm` hc GEMM T, gemm tables, tuning | 10 |
| P5 (1.4) | Dense Qwen4 27B: dense FFN path in layer/verify/prefill/mtp; then delete q36's q4 code | 15 |
| P6 | q36 strip or drop, plus the setup/catalog changes in 4b | 6-8 |
| P7 (optional) | BYIELD from pipelined reads | 3 |

## 6. Risks

### 1. Exactness vs llama.cpp (KLD)
- Some tile splits change the order of sums: `fused_gr`'s N/2 tile, `kernels.cu`'s chunking, and the `qsa_decode_attn` fold. Expect small drift vs llama.cpp; the bar is "no worse than q36".
- The top-8 router has to match ggml's tie order. The (256, 8) path is already validated by q36.
- Two loader details are easy to get wrong: `ssm_beta_alpha` is beta first, and both halves of `hc_*_down_inject` are scaled by 1/hc.

### 2. QFN regression
- It can only come through the R edits: `prefill.cpp`'s offsets and the PLE row at run time.
- Mitigated by doing T first and gating on the bitwise baselines.

### 3. Pack size and build time
- **Pack:** no trunk repack, since `--native` reads the GGUF. Qwen4's PLE table (about 11.5 GB) stays a memory-mapped file tier. The MTP folder is about 1 GB.
- **Build time:** T doubles the instantiations in `fused_gr` (3k lines), the qsa attention kernels (4.5k), `kernels.cu` (3k) and `gdn_chunk`. Expect +15-25% compile time per arch; dropping q36's 9.5k lines wins that back.

### 4. HIP, Pascal and Metal builds of the generalised kernels
- **HIP:** check G=8 on wave64 (gfx906) in `qsa_select` and `fused_gr`.
- **Pascal sm_61:** the mma paths are sm_70+, so 8-head attention needs scalar fallbacks. Watch the 48 KB static shared-memory limit (`q8_sm60.cuh:24`). `check_pre75` must cover the new instantiations.
- **Metal:** function constants add pipeline compile time, and the arena budget needs checking at hidden 2048. This is no risk to 1.3.0: the Mac stays on libllama for Qwen4 until P3.

### 5. Memory and fit
- 1M context for 10 QSA layers plus the 11.5 GB table on 4× T4: move from `qwen4_fit.py` to `qfn_fit.py`.
- q36's measured fits (CHANGELOG 1.2.14, 1.2.16) are the bar.

### 6. Scope creep from q36's own designs
- The rule is "QFN's way first". Port only async restore; treat twins and q36's split planner as tuning targets, not code to copy.
