# A2 - QFN on the Tesla P40 (sm_61): what runs, what falls back, what to tune (read-only audit)

Saguaro 1.2.5, branch `saguaro/q1-a2-p40-qfn-audit`. Read-only: no code changed, nothing built, no GPU touched.
Target: Paul's Tesla P40 (sm_61, GP102, 24 GB, 31 GB host RAM, PCIe 3.0; native `__dp4a`, no tensor cores, FP16
math at 1/64 rate so FP16 *storage* is fine and FP16 *arithmetic* is not; CUDA 12.x only - CUDA 13 dropped
sm_60/sm_70). The QFN engine runs there only through `engines/qfn`'s experimental pre-Turing build
(`-DSTRATA_EXPERIMENTAL_SM60=ON`, `engines/qfn/CMakeLists.txt:245-284`; the top-level build picks it whenever
every arch is < 75, `CMakeLists.txt:1816-1843`). Measured baseline: GSQ-RCO IQ3_S, 256K, MTP: 17.8 tok/s decode,
228/411 tok/s reads (`docs/BENCHMARKS.md:188`).

## 1. The table: hot kernel, the path sm_61 takes, math type, file:line, cost

Cost = rough share of a decode token / prompt chunk on the P40 IQ3_S box (S small, M noticeable, L dominant).
"compiled out" = the instruction's body is a `__trap()` or the kernel is not built for that arch and the host
refuses it at run time.

### Decode token

| kernel | sm_61 path | math | file:line | cost |
|---|---|---|---|---|
| QSA decode attention (chunk + merge) | `attn_chunk_kernel_pre75<KV_MODE=1,NC=2>` + `attn_merge_v2_kernel`; picked automatically for cc < 75 | FP32 SIMT (int8 K/V dequantized to float, FMAs; no dp4a, no TC) | `qsa_decode_attn.cu:545`, gate `:866-876` | M |
| QSA block scorer (indexer select) | `block_scores_multi_kernel` (warp SIMT); TF32-MMA scorer traps < sm_80, FP16-MMA scorer < sm_75 | FP32 SIMT | `qsa_select.cu:1210`, gates `:177-198`, `:324-345`, `:1864-1882` | M |
| QSA pooled score (`native_qsa_score`) | FP32 FMA fallback (warp 0 only, one row per thread); tf32 `mma.sync` sm_80+ | FP32 SIMT | `native_qsa_score.cu:39-58` (TC), `:67-80` (fallback) | S-M |
| expert mat-vec, i-quants (IQ3_S, IQ2_S, IQ4_XS, IQ1_M, ...) | `iq_mmvq` decode-once kernels, expert **mode 8** (grid + group activations in shared, fused SwiGLU + q8_1) - on by default for 6.1, measured on a P40 | **native `__dp4a`** + FP32 scale math | `iq_kernels.cu:82` (dp4a macro), `:5557-5561` (p40 mode 8), `include/strata/kernels/dp4a.hpp` | L |
| expert mat-vec, K-quants (Q4_K/Q5_K/Q5_1/Q6_K) + Q3_K | `native_mmvq` interleaved kernels with the **measured sm_61 tables** `kIlRows_61` / `kIl1Rows_61` (on unless `SAGUARO_SM61_TABLE=0`) | native `__dp4a` | `native_mmvq.cu:3319`, `:3380`, `:3399`, gate `:3511-3521` | L |
| dense Q8_0 GEMVs (projections, head) | exact GGUF-layout kernels by default; packed-plane Pascal kernel `q8sm60::kernel` opt-in - **the setup writes `SAGUARO_Q8_SM60=1` for all-sm_6x PCs** | native `__dp4a`, activations staged in shared | `native_mmvq.cu:1937-1951`, `q8_sm60.cuh` | M-L |
| BF16 GEMVs (router logits, gr/hc weights) | `bf16_gemv` warp-per-row | FP32 (bf16 widened by an exact shift) | `bf16_gemv.cu:17-40`, `router_top10.cu` | S |
| GDN decode recurrence (linear attention) | `fused_gdn` / `gdn` column-thread recurrence | FP32 | `fused_gdn.cu`, `gdn.cu` | M |
| norms / grouped-residual (gr_read/gr_write, fused_gr) | default kernels; `cp.async` staging compiled out (< sm_80) to plain float4 loads; `SAGUARO_GR_UP75` variant off (default gate is sm_75/sm_120 only) | FP32 | `fused_gr.cu:912-918`, `:1192-1207` | S-M |
| RoPE / YaRN | `native_rope` fused norm+rope, `mov.f32` asm barriers for bit-exactness | FP32 | `native_rope.cu:108-127`, `yarn_step.cu` | S |
| sampling (penalties, top-k, top-p, min_p, temp, pick) | split top-k chain; greedy cluster argmax sm_90+ only (trap elsewhere, host checks); one-block argmax rows default sm_80-89, opt-in sm_7x, **sm_6x excluded** | FP32 | `sampler.cu:205`, `verify_kernels.cu:985-995` | S |
| MTP drafter (Lamina/dflash2 Q8 GEMVs) | dp4a GEMVs; `SAGUARO_MTP_Q8_SM60=1` written by the setup for all-sm_6x | native `__dp4a` | `mtp.cpp:85-90`, `:370-386`, `dflash2.cu` | M |
| KV write / quant / streaming window | plain kernels, no arch gate | FP32 / int8 | `kv_q8.cu`, `kv_q4.cu`, `kv_stream.cu` | S |

### Prompt chunk

| kernel | sm_61 path | math | file:line | cost |
|---|---|---|---|---|
| prompt QSA attention | `qsa_prompt_attn_batch` **refuses cc < 70** (its `mma.sync` bodies trap below sm_75); the prompt reads attention through the *decode* kernels, one CTA per (chunk, KV head, query), or the batched sm_6x replacement `qsa_pattn_batch` - **off unless `SAGUARO_PATTN_SM60=1`** | FP32 SIMT | `qsa_prompt_attn.cu:53-55`, `:2367`; `prefill.cpp:4144-4152`; `qsa_pattn.hpp:19` | L |
| expert prompt GEMMs (Q4_K/Q5_K/Q6_K/Q5_1, IQ*, Q8_0) | llama.cpp's own MMQ (dp4a tile kernels, upstream's per-cc tile config), loaded from `strata_kq` / `strata_kq_tab`; fused int8 `mma.sync` experts unavailable < sm_75 | native `__dp4a` | `moe_mmq.cu:434-452`, `mmq_kq_lib.cu`, `moe_mmq_tab.hpp`; `moe_fused.cu:652`, `:675` | L |
| dense projections (qkv/o/up/down GEMMs) | cuBLAS. BF16 operands: cc < 70 widens to FP32 and runs `cublasSgemm` (cuBLAS has no BF16 GEMM for Pascal). FP16 operands: cuBLAS picks slow maxwell kernels on the P40 (4.3-7.6 TFLOPS); `SAGUARO_DENSE_F32=1` (opt-in, Pascal-only, experimental build) runs `cublasSgemm` on exact FP32 copies instead - 8.4-9.8 TFLOPS, bitwise equal per `gemm_f32_parity`; **the setup writes it only for gsq-iq3_s** | FP32 (Sgemm) | `gemm.cu:824-835`, `:847-874`, `:1186` | L |
| GDN prompt recurrence | `gdn_rec_cols_pipe_kernel` (per-token chain); the chunked (WY-form) recurrence defaults to cc == 7.0 only, and its wmma fwd kernel is compiled out < sm_70 - but the FP32 FMA scan is selectable with `SAGUARO_GDN_CHUNK=1/2` on any arch in the experimental build | FP32 | `prefill/kernels.cu:2700-2734`, `gdn_chunk.cu:531-579` (`wmma_ok` cc==70 `:553`) | M-L |
| activation quantize (q8_1 / int8 for MMQ) | plain kernels | FP32 -> int8 | `quantize_act.cu`, `iq_kernels.cu` (q8_1 quantizer) | S |

### Comparison with llama.cpp (third_party/ggml pin `3cf03257f`, `VERSION.txt`)

- The i-quant / K-quant decode dots are a transcription of `ggml-cuda/vecdotq.cuh` at the pin; `STRATA_DP4A`
  matches upstream's Pascal handling exactly: native `__dp4a` from sm_61, a bit-exact four-`vmad` emulation only
  below 610 (`dp4a.hpp`). So decode dots already take the same DP4A path upstream takes on a P40.
- The prompt expert GEMMs *are* upstream's `mmq.cuh` instances (plus the pointer-table copy), with upstream's
  `ggml_cuda_mmq_get_config(type, J, fallback, cc)` tile choice - no sm_75 tile sizes leak onto sm_61.
- Where the engine goes beyond upstream on sm_61: the measured interleaved MMVQ tables (`kIlRows_61`) and the
  expert mode-8 layout, both P40-measured and bitwise equal to the plain kernels.
- Where upstream has something sm_61 lacks here: upstream's flash-attention Pascal path quantizes q to q8_1 and
  scores with dp4a; the engine's QSA attention scores FP32 q against dequantized int8 K (`attn_chunk_kernel_pre75`),
  and `native_flash_attn.cu` (the fattn transcription) is only the short-context adapter (`layer.cpp:3231-3239`).

## 2. Where sm_61 takes a slow path a Pascal-friendly one would fix (ranked tuning tasks)

Each task is sized (S/M/L = work, not kernel cost) with its files and what to measure on the P40 in Paul's
23:00-07:00 window. All exact (bitwise) tasks can be gated with the identity check; the two marked (KL) change
summation order and need `tools/qfn/kl.py`.

1. **(S) No sm_61 defaults table.** `nv_default_env` keys the measured Pascal stack on `mj == 6 && mn == 0`
   (`nv_defaults.cpp:52-63`): the P100's +17.8 % exact stack (`SAGUARO_ADAPT_NOWAIT`, `ADAPT_LAG`, `SIDE_MIXER`,
   `FUSE_WAIT`, `B6_MMVQ_ROWS`, `FUSE_DECODE`, `GR_UP75`) never fires on a P40, and there is no sm_75-style
   opt-in stack for 6.1 either. *Files:* `engines/qfn/src/core/nv_defaults.cpp`, `include/strata/core/nv_defaults.hpp`,
   `src/core/nv_defaults_test.cpp`. *Measure:* the stack and drop-one on the P40 (5+ interleaved pairs, noise arm)
   + the identity gate, then add an `mj == 6 && mn == 1` entry with its own off switch.
2. **(M) Prompt attention runs the decode kernels per query.** `qsa_prompt_attn_batch` refuses cc < 70
   (`qsa_prompt_attn.cu:2367`) and the bit-identical batched sm_6x path `qsa_pattn_batch` is **off by default**
   (`qsa_pattn.hpp:19`, wired at `prefill.cpp:4152`). *Files:* `qsa_pattn.cu/.hpp`, `prefill.cpp`. *Measure:*
   8K/32K read tok/s with `SAGUARO_PATTN_SM60=0/1` + `qsa_pattn_parity`; if it wins, default it on for cc 6.x
   (a `pattn_mode()` arch default like `sm61_table_on`'s).
3. **(M) GDN prompt recurrence is the serial per-token chain.** The chunked recurrence defaults to Volta only
   (`prefill/kernels.cu:2700-2718`); on sm_61 the wmma fwd is compiled out but the FP32 FMA scan runs with
   `SAGUARO_GDN_CHUNK=1/2` (`gdn_chunk.cu:553`). The chain is the V100's bottleneck and the P40 has the same
   class of problem. *Files:* `prefill/kernels.cu`, `prefill/gdn_chunk.cu`. *Measure:* first-token time at
   8K/32K with `SAGUARO_GDN_CHUNK=0/1/2` + `gdn_chunk_parity` (the chunked path is FP32-level, not bit-exact:
   KL-check with `tools/qfn/kl.py`).
4. **(S) `SAGUARO_ATTN_V3` has no sm_61 twin.** `attn_chunk_q8_v3_kernel` is pure SIMT FP32 (no mma) but its
   default gate is `sm75_default` (Turing + `SAGUARO_SM75_PERF`) only (`qsa_decode_attn.cu:438-452`).
   *Files:* `qsa_decode_attn.cu`. *Measure:* decode tok/s at 0/8K/30K with `SAGUARO_ATTN_V3=1` on the P40;
   bitwise, so the identity gate decides.
5. **(S) `SAGUARO_QSA_ROWS` / `SAGUARO_B6_MMVQ_ROWS` untested on 6.1.** Both are in the sm_86 table (QSA_ROWS
   also in the sm_75 stack) but not the sm_60 table (`nv_defaults.cpp:33-34,47`; `qsa_select.cu:1896`,
   `native_mmvq.cu:1162`); both are bitwise. *Measure:* drop-one A/B on the P40, fold winners into task 1's table.
6. **(S) Sampling argmax rows exclude sm_6x.** `verify_kernels.cu:985-995`: one-block argmax rows default on
   sm_80-89, opt-in `SAGUARO_ARGMAX_ROWS_SM70` only for `major == 7`. *Files:* `verify_kernels.cu`.
   *Measure:* decode tok/s with the switch honored for `major == 6` (bitwise).
7. **(M) `SAGUARO_SM75_Q8ROWS1` (dense Q8_0 GEMV, one row per block at n_out >= 2048) has no sm_61 twin**
   (`native_mmvq.cu:1276-1278`); it is SIMT row-mapping, not tensor cores. *Measure:* `q8_gemv_bench` on the
   P40 (and against the already-on `q8_sm60` packed kernel - the two overlap, so bench them together).
8. **(M) `SAGUARO_DENSE_F32` only for gsq-iq3_s.** The setup writes it only for that quant
   (`tools/qfn_fit.py:106`) because bit-equality belongs to the cuBLAS build. *Files:* `gemm.cu`,
   `tools/qfn_fit.py`. *Measure:* run `gemm_f32_parity` (CMake target, `engines/qfn/CMakeLists.txt:1249`) on
   Paul's cuBLAS 12.x, then extend `PASCAL_ENV_QUANT` to the other quants it passes.
9. **(M, KL) FP32 attention scoring could go DP4A.** `attn_chunk_kernel_pre75` dequantizes int8 K to float and
   FMAs against FP32 q (`qsa_decode_attn.cu:604-646`); llama.cpp's Pascal flash-attention instead quantizes q to
   q8_1 and scores with `__dp4a`. A q8_1-q variant of the pre75/pattn score loop is the biggest *compute* win
   available on the decode+prompt attention path, but it changes bits. *Files:* `qsa_decode_attn.cu`,
   `qsa_pattn.cu`. *Measure:* decode/prompt tok/s + `kl.py` against the current kernels.
10. **(M, KL) `SAGUARO_SELECT_SIMT` (FP32 tiled block scorer) untested on sm_61** (`sm75_series.hpp:14` lists it
    as a numerics-changing Turing option). *Files:* `qsa_select.cu`. *Measure:* decode tok/s + `kl.py`.
11. **(S) Queue note, not QFN:** upstream PR #952 (Pascal sm_60 decode+prefill kernels, +5-9 % decode,
    -20-39 % first token, exact) is triaged TAKE/H for the **GLM** engine (`docs/triage/TRIAGE-upstream-prs-20261124.md:24,177`);
    worth scheduling in the same P40 window since the box is up.

## 3. Build / config for a P40

- **Arch flag:** `-DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61` is the supported combination
  (`engines/qfn/CMakeLists.txt:245-284`: archs 60..74 need the flag, < 60 always refused). The top-level build
  does this automatically when every arch is < 75 and also builds `strata_kq` + `strata_kq_tab`
  (`CMakeLists.txt:1816-1843`); a mixed arch list (e.g. 61 + 75) warns instead (`DIVERGENCE.md` item 4).
  CUDA 12.x is required (CUDA 13 dropped sm_60/70; `README.md:114`).
- **What the setup writes for an all-sm_6x PC** (`tools/qfn_fit.py`): `MIN_CC = 61` (`:36`);
  `PASCAL_ENV = {SAGUARO_Q8_SM60: 1, SAGUARO_MTP_Q8_SM60: 1}` (`:105`, gate `pascal_only()` `:255`);
  `PASCAL_ENV_QUANT = {gsq-iq3_s: {SAGUARO_DENSE_F32: 1}}` (`:106`). No `--chunk` is written: the engine
  auto-sizes `prefill_chunk` from VRAM (`generate.cpp:3120-3131`).
- **Context / RAM on Paul's 31 GB box:** the resident budget is RAM - 20 GiB (`RAM_SPARE_GB = 20`, `:29`) =
  ~11 GiB, and a scaled-down layout gets `SCALED_CONTEXT = 32768` with `--kv-resident` trimmed (`:57`, `plan()`);
  drafting stays on (the P40 IQ3_S + MTP ~20 tok/s note at `:104`). CPU lane: Strata has AVX1 rows, so a
  non-AVX2 host still runs it (`saguaro.py:1406-1411`); `--pool-workers` is only written on multi-socket CPUs
  (`qfn_fit.py:431-436`).
- **Switch inventory:** sm_61 already has `SAGUARO_SM61_TABLE` (MMVQ il tables + expert mode 8) and inherits the
  un-gated `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60` / `SAGUARO_DENSE_F32` / `SAGUARO_PATTN_SM60` /
  `SAGUARO_GDN_CHUNK` experimental-build switches. The `SAGUARO_SM75_*` family (`sm75_series.hpp`) splits into
  tensor-core-dependent (`SM75_IL`, `SM75_EXP`, `PA_V2T`, `PF_FUSED_SM75`, `GDN_CHUNKED_SM75` - correctly N/A on
  sm_61) and SIMT ones that deserve sm_61 twins (`SM75_Q8ROWS1`, `ATTN_V3`; `SM75_Q8G` already has its Pascal
  twin in `q8_sm60.cuh`).

## 4. Tests run

None: the plan is read-only ("no code changes, no builds, no servers, no GPUs") and names no test modules, so
nothing was executed beyond source inspection (`grep`/`read`) and `git` bookkeeping. The bench/parity harnesses
listed in section 2 (`mmvq_il_parity --bench --emit-table`, `q8_gemv_bench`, `gemm_f32_parity`,
`qsa_pattn_parity`, `gdn_chunk_parity`, `native_expert_bench`, `qsa_rows_bench`, `b6_mmvq_bench`,
`tools/qfn/speed.py`, `tools/qfn/kl.py`) are what the manager should run on the P40 for each task.

## 5. Open questions

1. **paulish's CPU is not documented** anywhere in `docs/` (grep for paulish/Paul finds nothing): the plan asks
   to check it. AVX2 presence and socket/core counts matter for the CPU expert lane and `--pool-workers`; the
   setup should read them at fit time (`saguaro.py`'s `qfn_cpu_info`), but the P40 box's actual CPU is unknown here.
2. Is the sm_60 stack (task 1) expected to transfer to GP102 unchanged? The P100 is 16 GB HBM2 vs the P40's
   24 GB GDDR5 - the scheduling switches (`ADAPT_*`, `FUSE_*`, `SIDE_MIXER`) should, the kernel-shape ones
   (`B6_MMVQ_ROWS`, `GR_UP75`) need the drop-one run.
3. Should `qsa_pattn_batch` (task 2) default on for all of sm_6x or only 6.1? It was written for "sm_6x" but
   only ever announced as a tester switch; a P100 A/B would settle it.
4. `SAGUARO_GDN_CHUNK=2` (FP32 scan) is documented as the parity test's oracle; nobody has recorded a P40 speed
   number for it - task 3 produces the first.
5. The P40's ECC state and power cap are not recorded in `docs/BENCHMARKS.md:188` (the IK2 P40 notes say ECC on);
   measurements should pin both, since the DIVERGENCE notes show T4 reads power-capped at 70 W/card.
