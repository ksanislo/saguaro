# K1 - arch-specific kernels on by default on their arch, every engine (Saguaro 1.2.7)

Branch `saguaro/q1-k1-arch-defaults`, 2026-12-02. Plan: `PLAN-k1-arch-defaults.md`.
CPU-only work: no GPU was touched (no engine, no CUDA/HIP binaries, no nvidia-smi). Everything below was read in
this worktree; file:line pairs are from the current tree.

**What changed, in one paragraph.** engines/qfn now turns every bitwise arch-specific kernel ON by default on its
own arch instead of waiting for the setup's env: the sm_75 series (`SAGUARO_SM75_PERF` unset = on on cc 7.5, `=0`
off, `=1` still forces), the sm_75 exact speed table (`SAGUARO_SM75_STACK=0` off), `SAGUARO_SM75_Q8G`, `SAGUARO_KQL`
(unset = 3 on a series Turing card), `SAGUARO_GDN_KEYHEAD` on sm_75, `SAGUARO_ARGMAX_ROWS_SM70` on sm_7x and
`SAGUARO_SM70_TABLE` on Volta. The AMD/RDNA tables, ik2/ds4/hy4/mm3/glm HIP paths, the whole sm_86/sm_60/sm_120
sets and the gfx1151/gfx12/iGPU defaults were already arch-on (inventoried below, untouched). Every
numerics-changing switch stays opt-in with its named check (step 3), and so does every bitwise one that the code
itself puts pending on a card measurement (the P40 sweep set). Docs, comments, the `nv_defaults_test` table, and a
new CPU `sm75_series_test` follow; `test_setup_qfn` pins the setup-written T4 keys so qfn_fit still writes them.

## Step 1 - the inventory

Every env switch in `engines/qfn`, `src/` (GLM kernels), `src/ds4`, `src/mm3`, `src/hy4`, `src/ik2`, `src/ling`,
`src/kernels` that turns on a kernel for one card-arch family, with where it is read, its default today, the arch
test it uses, and its bitwise status (with the comment that says so). "flip" = becomes default-ON on its arch in
step 2 (own switch keeps working: `=0` off, `=1` still forces for tests).

### engines/qfn (Strata) - NVIDIA

| Switch | Read at | Today's default | Arch test | Bitwise? | Action |
|---|---|---|---|---|---|
| `SAGUARO_SM75_PERF` | `engines/qfn/include/strata/core/sm75_series.hpp:26-33` (the only reader of the key) | off unless `=1` | `is_sm75()`: cc 7.5 incl. `SAGUARO_EMULATE_CC=75` (`:36`, `emulate.hpp:15-21`) | Yes - header: "measured on one RTX 2080 Ti (and a CMP 50HX) and are bitwise equal to the kernels they replace. We have no sm_75 card to confirm them" (stale: the live 4x T4 box runs the series, `tools/qfn_fit.py:85` `T4_ENV`, `docs/DIVERGENCE.md:469-480`: "Gain: Q4 ~4x / Q8 ~3.7x ... Exact") | **flip**: unset = on on cc 7.5; `=0` off; `=1` keeps forcing for emulated cards |
| series members read per device via `sm75_default()` / `sm75_series()`: `SAGUARO_GR_UP75` + `GR_DOWN_TG` (`fused_gr.cu:1197-1239`), expert mode 4 (`iq_kernels.cu:5577-5579`, "bitwise equal to mode 0 on an RTX 2080 Ti") + `sm75_down_em` (`:5592-5601`), `SAGUARO_Q2_WARP` (`native_mmvq.cu:2638-2652`), the IL table `SAGUARO_SM75_IL` (`native_mmvq.cu:3535-3536`, "bitwise equal to native_mmvq's, mmvq_il_parity"), the sparse-select kernels (`qsa_select.cu:1867,1882,2496,2729`), `SAGUARO_PA_V1_PREFETCH` (`qsa_prompt_attn.cu:2414-2418`, "the same bits"), `SAGUARO_ATTN_V3` (`qsa_decode_attn.cu:440-461`, "pure SIMT FP32 with the same operands in the same order"), `SAGUARO_FUSE_WAIT`-on-Turing + `SAGUARO_QIL` (`verify.cpp:324-366,1468-1478`, "same reads, same values" / "the same bytes"), the vectorised dequant store `SAGUARO_TC_SM75` (`tc_sm75.hpp:21-23` -> `dequant_bf16.cu:378-385`, same values, wider stores) | off unless the series is asked for | cc 7.5 per device | Yes (citations left) | flip with the master switch; each keeps its own `=0`/`=1` |
| `SAGUARO_SM75_STACK` | `engines/qfn/src/core/nv_defaults.cpp:36-54` (off-check at `:42`), applied by `apply_nv_defaults()` from `generate.cpp:3408-3425` when all cards share one cc | opt-in `=1` ("no table measured yet, so opt-in ... for an A/B") | cc 7.5 (all cards equal) | Members "exact switches" (`docs/SETTINGS.md:2283`); the live T4 configs run it (`qfn_fit.py:85` T4_ENV, `test_setup_qfn.py:1181`) | **flip**: unset = on for all-7.5 boxes; `=0` turns the table off; `=1` no-op |
| `SAGUARO_SM75_Q8ROWS1` | `native_mmvq.cu:1282` + `dev_class():1292-1313` | off unless `=1` ("opt-in until q8_gemv_bench / an A/B on a T4 says so") | cc 7.5 (per device) | Yes - "the same per-row sums and reduction ... so every output is the same bits" (`:1269-1275`) | **flip via the STACK** (a STACK member, `nv_defaults.cpp:50`) - no direct default change; `=0` still declines it |
| `SAGUARO_SM75_Q8G` | `native_mmvq.cu:2894-2943` (`q8g_on()`, env at `:2915`) | off (`q8g_env_int(..., 0)`) | cc 7.5 per device (`:2924-2941`) | Yes - "lane l's chunk is pass m/4 of the exact kernel: bitwise" (`:2896-2897`); live T4 box runs it (`qfn_fit.py:85`) | **flip**: unset = on on cc 7.5; `=0` off |
| `SAGUARO_KQL` (0..3) | `iq_kernels.cu:4088-4120` (`kql_bits()`) | 0 off on every card; `T4_ENV` writes 3 | none in the engine | Yes - "every output is the row_dot bits" (`:4091-4092`) | **flip**: unset = 3 on cc 7.5 (with the series), 0 elsewhere; `=0`/values keep winning |
| `SAGUARO_GDN_KEYHEAD` | `prefill/kernels.cu:843-878` | sm_80+ on; sm_75 only with `=1`; live T4 configs write 1 (`T4_ONLY_ENV`, `qfn_fit.py:105`) | major >= 7 with `=1`, >= 8 default (SM-count rule kept) | Yes - "plain copies instead of cp.async; same bits" (`:849`) | **flip**: unset = on for cc 7.5 too (cc 7.0 stays off); `=0` off, `=1` still sm_70 |
| `SAGUARO_ARGMAX_ROWS_SM70` | `verify_kernels.cu:981-1012` | off on all sm_7x; on for sm_80-89 | `major == 7` | Yes - "the multi-block row argmax is plain FP32 SIMT, bitwise the one-block pick" (`:995-997`); "measured on sm_70" (`:991`); live T4 box runs it (`T4_ONLY_ENV`, `qfn_fit.py:105`) | **flip**: unset = on for major 7 (7.0 measured + 7.5 live); `=0` off, `=1` unchanged |
| `SAGUARO_SM70_TABLE` | 3 sites: expert mode 8 `iq_kernels.cu:5567/5582`; interleaved GEMV `native_mmvq.cu:3528-3554` (`sm70_opt_in()` at `:3532`); GR fast path `fused_gr.cu:2188-2195` | off unless `=1` ("PR 1401: Volta's mode 8 is opt-in until confirmed on a V100") | cc 7.0 (`major==7 && minor==0` / `cur_dev_volta()`) | Yes - "V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise" (`fused_gr.cu:2194`); "227 -> 159 us" for mode 8 (`iq_kernels.cu:5556-5557`; mode 8 itself is the shared-memory layout that is "bitwise equal" on sm_60/61, `:5567-5575`); IL "bitwise equal to native_mmvq's, mmvq_il_parity" (`native_mmvq.cu:3533`) | **flip**: unset = on on cc 7.0; `=0` keeps the CUDA layout; V100 confirmation goes to the manager list |
| `SAGUARO_SM60_TABLE` | `iq_kernels.cu:5555`, `native_mmvq.cu:3522` | ON already (off with `=0`) | cc 6.0 | Yes - "bitwise equal on the model's layers" (`:5553`) | none - compliant |
| `SAGUARO_SM61_TABLE` | `iq_kernels.cu:5560`, `native_mmvq.cu:3525` | ON already (off with `=0`) | cc 6.1 | Yes - "bitwise equal" (`:5557-5559`) | none - compliant |
| `SAGUARO_SM86_PERF` / `SAGUARO_SM60_PERF` / `SAGUARO_SM61_DEFAULTS` | `nv_defaults.cpp:22/53/72` | tables ON (off with `=0`; sm_61's table empty on purpose) | cc 8.6 / 6.0 / 6.1 | Yes - "identity gate IDENTICAL" (`nv_defaults.hpp:4-8`) | none - compliant (the model the sm_75 table now follows) |
| `SAGUARO_SPEC_ADAPT_SM86` | `nv_defaults.cpp:104-123` | off (`=1` opt-in; owner round 9 did not reproduce the gain) | cc 8.6 | No - "the residency it changes decides which experts the GPU rounds" (`nv_defaults.hpp`) | keep opt-in; owner A/B decides |
| `SAGUARO_SM120_PERF` | `sm120_series.hpp:29-35` | ON on cc 12.0 (`=0` off) | cc 12.0 | Yes - header: each switch "bitwise equal to the kernels it replaces"; the pattern this task mirrors | none - compliant |
| `SAGUARO_SM61_Q8ROWS1` | `native_mmvq.cu:1283-1291` + `dev_class():1305-1306` | off | any sm_6x (env required) | Yes - "every output is the same bits" (`:1276-1278`) | **not flipped**: no P40 measurement yet; overlaps the packed kernel ("the two must be benched together", `:1278-1281`); the 1.2.7 changelog holds Pascal exact-twins at off until `p40_sweep.sh` measures. Flip after that sweep |
| `SAGUARO_ARGMAX_ROWS_SM61` | `verify_kernels.cu:995-1004` | off | major 6 | Yes - "bitwise the one-block pick" | **not flipped**: "there is no default, the P40 sweep decides" (`:996-997`) |
| `SAGUARO_PATTN_SM60` | `qsa_pattn.cu:34-49` | off (tester switch, `SAGUARO_PRE75_BUILD` only) | sm_6x kernels compiled in | Yes - "bit for bit qsa_decode_attn_batch" (`:40-41`); `docs/SETTINGS.md:2310` | not flipped: needs the pre-75 build + the P40 sweep (`nv_defaults.cpp:66-74`) |
| `SAGUARO_Q8_SM60` (+ `SAGUARO_Q8_SM60_BPS`, `SAGUARO_MTP_Q8_SM60`) | `native_mmvq.cu:1951-1963`, `q8_sm60.cuh:89`, `mtp.cpp:85-90` | off in the engine; the setup writes 1 on all-sm_6x PCs (`qfn_fit.py:108-109`) | none in the engine (setup gates cc 6.x) | NO - "outputs are not bitwise theirs (float rounding only)" (`q8_sm60.cuh:17-18`) | keep; engine-side arch test + KL/greedy check by the manager before any default |
| `SAGUARO_SELECT_SM75` / `_TPC` | `qsa_select.cu:2003-2031` | off | cc >= 7.5 | No - "not the warp kernel's bits: the blocks it keeps can differ, so it changes the answers" (`:2003-2004`, `docs/SETTINGS.md:2294`) | keep opt-in; KL check |
| `SAGUARO_PF_FUSED_SM75` | `moe_fused.cu:650-652`, `moe_fused_iq.cu:1298-1300` | off | cc 7.5 | No - listed among the numerics-changing Turing options (`sm75_series.hpp:13-15`) | keep opt-in; KL check |
| `SAGUARO_PA_V2T` | `qsa_prompt_attn.cu:2411-2413` | off | Turing | No (`sm75_series.hpp:13-15`) | keep opt-in |
| `SAGUARO_BF16_TC` (+ `_SKIP`, `_SKIP_INDEXER`) | `gemm.cu:823-835`, `prefill.cpp:360-375` | Volta FP16-TC on; sm_75+ cuBLAS FP32-sums; FP32 below sm_70 | cc bands (`:831-834`) | No - "the tensor-core sums round differently ... changes the answers" (`docs/SETTINGS.md:2288`); T4 box runs `=1` (T4_ENV) | keep; the T4 box stays opt-in via the config until the manager KLs it |
| `SAGUARO_SELECT_SIMT` / `SAGUARO_SELECT_WMMA` / `SAGUARO_PA_FAST` etc. | `qsa_select.cu:2066-2077` | off | gfx12 / any HIP | No - "another summation order than the warp kernel" / "selects slightly differently (254/256 queries the same)" | keep opt-in (gfx1151 table deliberately excludes them: `arch_defaults.hpp:7-9`) |
| `SAGUARO_GDN_CHUNKED_SM75` (+ `SAGUARO_GDN_CHUNKED`) | `prefill/kernels.cu:2761-2782` | off | sm_75+ | No - "other bits" (`:2762-2764`); needs `tools/qfn/kl.py` (`nv_defaults.cpp:70-71`) | keep opt-in |
| `SAGUARO_PROMPT_ATTN_Q4_TC` / `_IMMA` | `qsa_prompt_attn.cu:2391-2396,2421-2424` | off | Turing / sm_80+ | No - "another summation order than the FP32 kernel it replaces" (`:2390-2391`) | keep opt-in |
| `SAGUARO_PF_WMMA` / `PF_WMMA2` | `prefill.cpp:1296-1315`, `iq_kernels.cu:6257-6260` | off | all cards >= Volta | No - "the answers differ from the default" (`:1296-1297`) | keep opt-in |
| `SAGUARO_WMMA_GEMM` / `WMMA_BF16` (#313) | `gemm.cu:1036-1043` | off | RDNA3/3.5 WMMA | rounding-level WMMA GEMM | keep opt-in |
| `SAGUARO_HIP_WMMA` (+ `_MIN_Q/_MIN_CAP`) | `qsa_prompt_attn.cu:2180-2239` | gfx12 on (Linux; Windows opt-in), gfx11 only `=1` | gcnArch gfx11/gfx12 | No - "output differs from the old kernel's in its last bits ... KL 0.0003 / 0.0014 on an R9700" (`:2182-2184`) | keep (already the house KL-gated default on gfx12); gfx11/gfx12-Windows flip after KL |
| `SAGUARO_GFX906_ATTN_QUERY_SWIZZLE` / `_ATTN_REDUCE12` (+TRACE) | `qsa_decode_attn.cu:974-1024,1102-1106` | off | gfx906-only builds, wave64 check | not stated at the read site | keep opt-in: gfx906 (Vega/RDNA1) is outside the plan's families and the switches are batched-INT8 variants |
| `SAGUARO_RDNA2_SGEMM` | `gemm.cu:958-979` | off (`=1` gfx103x, `=all`) | gfx103x | FP32 SGEMM vs the WMMA/hipBLASLt path | keep: RDNA2 outside the plan's families |
| `SAGUARO_GFX12_DEFAULTS` / `SAGUARO_GFX1151_DEFAULTS` / `SAGUARO_IGPU_*` | `arch_defaults.cpp:19-44` + `arch_defaults.hpp`, applied `generate.cpp:3366-3406` | ON (off with `=0`); the tables exclude every bit-changing switch (tested: `arch_defaults_test.cpp:37-58`) | gfx1200/01, gfx1151 (+ iGPU set) | gfx1151 table: "BYTE-IDENTICAL output ... bitwise harness per kernel" (`arch_defaults.hpp:3-6`); the iGPU prompt-set is bit-changing but owner-approved as the 780M default (`arch_defaults.hpp:28-32`) | none - compliant |
| `SAGUARO_GFX1151_EXP8` | `iq_kernels.cu:5515-5533` | ON on gfx1151 (off with `=0`) | gfx1151 | part of the exact table family | none - compliant |
| `SAGUARO_GFX12_CHUNK` / `SAGUARO_GFX1151_CHUNK` | `generate.cpp:3394-3404,3426-3443` | on (arch defaults; `=0` keeps 8192/6144) | gfx12 / gfx1151 | chunk-size tuning (residuals identical per `:3428`) | none - compliant |
| `SAGUARO_EMULATE_CC` | `emulate.hpp:15-21` | off | test harness | n/a | untouched |
| `SAGUARO_EXL3_NO_VBMI2` | `src/kernels/cpu/exl3_cpu.cpp:1123-1130` | CPUID-driven, `=1` forces off | x86 CPU, not a card | out of scope (CPU family) | none |

### src/kernels (GLM) and src/ling (shares glmd_dec/glmd_batch)

| Switch | Read at | Today's default | Arch test | Bitwise? | Action |
|---|---|---|---|---|---|
| `SAGUARO_GLMD_MLA_DEC_RDNA` | `src/kernels/cuda/glmd_dec.cu:568-602` (`:584`); the same code is what `src/ling/ling_kernels.cu:1990` points at (ling links `glmd_dec.cu`, `CMakeLists.txt:1267`) | OFF unless `=1` | gfx1100/1101/1102/1150/1151 | **No** - "The logits differ from the portable kernel's by rounding, so a long greedy answer can part from it after a while" (`docs/SETTINGS.md:2148-2160`; measured there: RX 7900 XTX x3, decode 16.08 -> 12.88 ms) | **not flipped** - numerics-changing: manager's KL / card check decides the flip |
| `SAGUARO_GLMD_MLA_DEC` | `glmd_dec.cu:504-560` | auto-ON where the WMMA kernel fits: CUDA everywhere, HIP on gfx1151; `=1` forces other gfx11 | per-device smem/occupancy + gfx1151 | house default already | none |
| `SAGUARO_GLMD_PF_RDNA` | `glmd_batch.cu:1904-1911` | ON on gfx1100/1101/1102/1150/1151/1200/1201 (`=0` off) | gfx list match | the house shipped it default-on (WMMA last-bit class, like HIP_WMMA) | none - compliant |
| `SAGUARO_GLM_MV_RDNA` | `glm_fast.cu:5495-5534` | ON on gfx115x + gfx120x; `=1` extends to any gfx11 ("not measured yet") | gcnArchName | not stated; RDNA3 GEMV rewrite | none - compliant; gfx11-dGPU extension stays unmeasured opt-in |
| `SAGUARO_GLM_MV_MMA` | `glm_fast.cu:1951,5760` | off (`=1` on sm_80+) | major >= 8 | No - "it is not bit for bit the single column's" (`:5760`) | keep opt-in; KL |
| `SAGUARO_GLM_MLA_MMA` | `glm_fast.cu:6521-6535` | ON on sm_80+ (`=0` A/B) | major >= 8 | house default | none - compliant |
| `SAGUARO_GLM_EXL3_MMA_ROWS` (+SHORT) | `docs/SETTINGS.md:194` | ON on NVIDIA sm_7x (V100/T4/RTX 20) | sm_7x | prompt path on wmma FP16 products, "KL against BF16 unchanged" (`SETTINGS.md:194`) | none - compliant (arch-default already) |
| `EXL3_WMMA` / `SAGUARO_EXL3_WMMA` / `EXL3_WMMA_GFX12` / `EXL3_WMMA_GFX950` | `src/kernels/cuda/exl3.cu:3439-3477` (also `src/mm3/mm3_exl3.cu:2450`) | CUDA sm_7x ON (`=0` off); gfx11 ON; gfx12 only `=1`; gfx950 only `=1`; `EXL3_WMMA=0` kills all | gcnArchName / major==7 | gfx12/gfx950 opt-ins "changes the sums' grouping, so the answers" (`:3440-3441`) | keep the two opt-ins: RDNA4 measured on ours, CDNA4 (gfx950) KL/greedy check first |
| `SAGUARO_GLM_ROWS_SMALL` | `src/core/glm_rows.cu:59-61` | off | not arch | "value for value (glm_rows_attn_test)" - batch launch variant | out of scope (no arch test) |

### src/ds4 (DeepSeek-V4.1)

| Switch | Read at | Today's default | Arch test | Bitwise? | Action |
|---|---|---|---|---|---|
| `DS4_INDEX_TC_SM75` | `ds4_kernels.cu:4335-4389` (`:4352`) | off; 1 = prompt slabs, 2 = + decode windows | cc 7.5 (m8n8k16 x4) | No - the TC scorer itself: "its sums differ from the CUDA cores' in the last bits ... a long greedy run's tokens part after a while" (`:4333-4334`); "the sm_80 kernel's bits" only refers to the sm_80 TC kernel | **not flipped**: KL check; manager decides |
| `DS4_INDEX_TC` (CUDA `=1`; HIP default-on gfx11) | `ds4_kernels.cu:4339-4403` | CUDA off unless `=1`; RDNA3 on; gfx12 only `DS4_INDEX_TC_GFX12=1` | major>=8 / gfx11 / gfx12 | No (same sums note) | keep; the CUDA default mirrors HIP's only after KL |
| `DS4_ATTN_V7_T4` | `ds4_kernels.cu:5028-5050` | off | cc 7.x + 93KB-smem variant | FP16 TC prompt attention replaces the FP32 path - grouping changes | keep opt-in; KL |
| `sparse_attn_v7` on Volta | `ds4_kernels.cu:5005-5022` | auto-ON on cc 7.x | major==7 | house default | none |
| `DS4_ATTN_WMMA` / `DS4_ATTN_MMA` / `SAGUARO_DS4_NO_TC` | `ds4_kernels.cu:5052-5077`, `ds4_gguf.cu:1383`, `src/hy4/ds4/ds4_iq.cu:1719` | ON (TC/mma by default, kill switches `=0`) | gfx11/gfx12 / NVIDIA | house defaults already | none - compliant |
| `DS4_CHUNK_GFX11` | `ds4_model.cu:6016-6033` | the 4096 chunk cap IS the gfx11 default | gfx11 | scheduling/tuning, measured faster | none - compliant |
| `SAGUARO_DS4_MXFP4_WMMA_FP8` | `ds4_gguf.cu:1360` | off (upstream #1243 defaults 2 on RDNA4; ours stays off) | gfx1200/01 | No - "moved 2.81% ... that moves answers" (`docs/SETTINGS.md:2101`) | keep; `tools/card_tests/ds4_w4a8_kl.sh` is the named check |
| `SAGUARO_DS4_PREFILL_FUSED` | `docs/SETTINGS.md:2100` | on for gfx1151; `=1` for gfx1100/RDNA4 | gfx1151 | "changes answers slightly (the int8 activations)" - owner-approved gfx1151 default | none |
| `DS4_IQ_TC_RM` | `src/hy4/ds4/ds4_iq.cu:1951-1982` | 4 on gfx11, 1 elsewhere | gfx11 | knob of the already-default TC kernel | none |

### src/hy4, src/mm3, src/ik2

| Switch | Read at | Today's default | Arch test | Bitwise? | Action |
|---|---|---|---|---|---|
| `HY4_ATTN_WMMA` (+_G) | `src/hy4/hy4_kernels.cu:3369-3396` | gfx11 ON by default; gfx12 only `=1` ("not measured there"); `=0` off everywhere | gcnArchName gfx11/gfx12 | WMMA last-bit class (like HIP_WMMA) | keep: gfx12 joins after a card check |
| `HY4_IX_WMMA` | `hy4_kernels.cu:3671-3683` | ON (off `=0`), follows attn_wmma's device | same | same class | none - compliant |
| `HY4_ATTN_TC` | `hy4_kernels.cu:3268-3305` | OFF unless `=1` (kernel covers "NVIDIA from Volta on") | major >= 7 | tensor-core token-window attention (FP16 products) | keep opt-in; KL + card check |
| `HY4_ATTN_FLASH` | `hy4_kernels.cu:3341-3365` | OFF unless `=1` | major >= 7 | flash variant over the same KV | keep opt-in |
| `HY4_PF_SMALL` | `src/hy4/hy4_model.cu:3744` | on | not arch | prefetch policy | out of scope |
| `SAGUARO_MM3_ATTN_TC` / `_CHECK` / `_WIDE` | `src/mm3/mm3_kernels.cu:2770-2795` | ON on CUDA (`=0` off), off on HIP (kernel is NVIDIA mma.sync); CHECK is a debug diff tool | NVIDIA | house default already | none - compliant |
| `SAGUARO_IK2_RDNA_FLASH` / `SAGUARO_IK2_RDNA_MOE` | `src/ik2/ik2_kernels.cu:7830-7836`, `src/ik2/ik2_rdna.inc:429-436` | ON on RDNA3/3.5/4 (`=0` off) | `rdna_wmma_gpu()` | house defaults already | none - compliant |
| `SAGUARO_IK2_FLASH_TURING` (+ `_TV`) | `ik2_kernels.cu:7883-7890` | off - the engine's own sm_75 one-tile kernel is the Turing default (comment `:7883`, `ik2_main.cu:10995`) | `arch_class() < 80` | upstream PR #1233 layouts, no bitwise claim | keep: it is an alternative, not the generic path |
| `SAGUARO_IK2_PA70_TURING` | `src/ik2/ik2_main.cu:10991-11000` | off on Turing (Volta gets `g_pa70` automatically) | cls == 75 | cuBLAS prompt attention vs the one-tile fused kernel - different kernels, no bitwise claim | keep opt-in; A/B on a T4 before any default |
| `SAGUARO_IK2_GRP` | `ik2_main.cu:10996` | off below sm_80 ("read prompts 2.8x slower on a T4", CHANGELOG:906) | arch_class >= 80 | correct direction (off where slower) | none |
| `SAGUARO_IK2_ATTN_MMA` / `EXPERT_MMA*` / `WGMMA` | `ik2_kernels.cu:7660-7671` (`arch_class()`), `SAGUARO_IK2_ARCH` test override | picked per arch class automatically | 80/75/70/60 classes | per-class kernels "checked to the bit" for the draft window (`ik2_main.cu:10988-10990`) | none - compliant |
| `SAGUARO_IK2_ARCH` | `ik2_kernels.cu:7664-7667` | unset | test harness | n/a | untouched |

### src/ling

No arch-kernel env keys of its own (`grep getenv` over `src/ling/` shows only LING_*/HY4_CREW_SPIN_MS); its AMD
decode attention is the shared `SAGUARO_GLMD_MLA_DEC_RDNA` above (`src/ling/ling_kernels.cu:7,1990`,
`CMakeLists.txt:1208,1267`). Nothing to flip; the DEC_RDNA KL decision covers ling too.

### Setup keys (tools/qfn_fit.py) - kept

`T4_ENV` (`:85-86`: `SAGUARO_SM75_PERF/STACK/Q8G`, `KQL=3`, `BF16_TC=1`, `MMQ_*`), `T4_ONLY_ENV`
(`:105`: `ARGMAX_ROWS_SM70`, `GDN_KEYHEAD`), `T4_BF16_TC_SKIP` / `T4_SELECT_SM75` (`:87-88`), `PASCAL_ENV`
(`:108-109`). None of the now-default keys is removed: `tools/test_setup_qfn.py:1134,1181-1182,1244,1374` and
`tools/test_qfn_fit.py:106,115,293,317,331-332,457-458` pin the generated config (the plan drops keys only where
no test pins them - these are pinned). After the flip the same configs also work without the keys: the engine now
defaults the bitwise members itself; `BF16_TC` / `SELECT_SM75` / `MMQ_SWIGLU_Q8` stay meaningful (they change bits).

## Step 2 - flipped to arch-default-ON (implemented)

All flips keep the switch: `=0` turns the kernel off on its arch, `=1` still forces it (tests / emulated cards);
non-member arches run exactly the code they ran before.

| What | How | Files |
|---|---|---|
| sm_75 series umbrella | `sm75_series()`: unset = on (mirrors `sm120_series()`), `=0` off, `=1` forces; every `sm75_default`/`sm75_switch`/`sm75_series` consumer follows per device (GR up75/down_tg, expert mode 4 `SM75_EXP`, `Q2_WARP`, IL `SM75_IL`, the qsa-select kernels + `SCORES_THREAD`/`SCORES_HALVE`, `PA_V1_PREFETCH`, `ATTN_V3`, `FUSE_WAIT`-on-Turing + `QIL`, `TC_SM75` vectorised dequant stores) | `engines/qfn/include/strata/core/sm75_series.hpp` (+ comments in `tc_sm75.hpp`, `fused_gr.cu`, `iq_kernels.cu`, `native_mmvq.cu`, `qsa_select.cu`, `qsa_prompt_attn.cu`, `qsa_decode_attn.cu`, `verify.cpp`, `qsa_select_bench.cpp`) |
| sm_75 STACK table | `nv_default_env(7,5)` on unless `SAGUARO_SM75_STACK=0` (so `SM75_Q8ROWS1`, `KQ_SPLIT`, `EXPERT_V2K` and the 3060/A4000 members land on all-equal-7.5 boxes even without the setup's env); start-up line names them as sm_86's/sm_60's do | `engines/qfn/src/core/nv_defaults.cpp`, `include/strata/core/nv_defaults.hpp` |
| `SAGUARO_SM75_Q8G` | unset = on on a 7.5 card (per-device check kept), `=0` off, `=1` named for tests; log line for the default | `engines/qfn/src/kernels/cuda/native_mmvq.cu:2894-2943` |
| `SAGUARO_KQL` | unset = 3 on a series Turing card, 0 elsewhere; any set value still wins | `engines/qfn/src/kernels/cuda/iq_kernels.cu` (`kql_bits()`) |
| `SAGUARO_GDN_KEYHEAD` | unset = sm_75 too (sm_70 still needs `=1`); `=0` off; SM-count rule kept | `engines/qfn/src/prefill/kernels.cu:843-878` |
| `SAGUARO_ARGMAX_ROWS_SM70` | unset = on for `major == 7` (7.0 measured bitwise, 7.5 live), `=0` off | `engines/qfn/src/kernels/cuda/verify_kernels.cu:985-996` |
| `SAGUARO_SM70_TABLE` (Volta, PR 1401) | unset = on on cc 7.0 at all three readers (expert mode 8, the interleaved GEMVs, the GR fast path); `=0` keeps the CUDA layout | `iq_kernels.cu:5552/5567`, `native_mmvq.cu:3515-3521`, `fused_gr.cu:2194` |
| docs | SETTINGS.md Turing table + new Volta table + `ATTN_V3` row carry the new defaults; DIVERGENCE.md item 1 says ON by default; `qfn_fit.py`'s T4_ENV comment records that the exact members are now engine defaults too | `docs/SETTINGS.md`, `docs/DIVERGENCE.md`, `tools/qfn_fit.py` |
| setup keys | NOT removed (test_setup_qfn pins the generated config; the values-changing ones are not defaults): `T4_ENV`/`T4_ONLY_ENV` keep writing `SM75_PERF/STACK/Q8G/KQL/GDN_KEYHEAD/ARGMAX_ROWS_SM70` as belt-and-braces | `tools/qfn_fit.py:77-106` |

Not flipped, per the inventory: everything numerics-changing (step 3), and the bitwise-but-unmeasured P40 set
(`ARGMAX_ROWS_SM61`, `SM61_Q8ROWS1`, `PATTN_SM60` - "the P40 sweep decides", CHANGELOG 1.2.7: "A Pascal card runs
exactly the code it ran before until a measurement says otherwise"), and `SM75_Q8G`-style switches whose only
missing piece was a named bench are covered above only where the live box or the PR comment carries the
measurement (Q8ROWS1 rides the STACK member, exactly as the live box runs it).

## Tests

CPU only; no GPU, no engine, no server. One module at a time, `/opt/llm/saguaro/.venv/bin/python`, with
`CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` emptied. Full log: `scratch/toolsuite.log`;
test binaries built by g++ into `scratch/` (no CUDA/HIP compiler on this box - the CMake registration below is what
CI builds).

| Test | Result |
|---|---|
| `scratch/sm75_series_test` (NEW: `engines/qfn/src/core/sm75_series_test.cpp`, the plan's env + cc -> on/off table, 7 exec'd scenarios incl. `SAGUARO_EMULATE_CC=75/86`) | OK (`-Wall -Wextra` clean) |
| `scratch/nv_defaults_test` (`engines/qfn/src/core/nv_defaults_test.cpp`, flipped to the sm_75-on-by-default table; `=0` empties it, `=1` is a no-op, sm_70/86/61 untouched) | OK |
| `scratch/arch_defaults_test` (the gfx tables' "no bit-changing switch" guard) | OK |
| C++ tests registered for CI: `sm75_series_test` added to `engines/qfn/CMakeLists.txt` beside `nv_defaults_test` / `arch_defaults_test` (`SAGUARO_BUILD_TESTS`) | registered (no nvcc here to build the engine itself) |
| tools suite: all 93 `tools/test_*.py` | green except: `test_calibrate_ds4_cpu_threads` / `test_calibrate_ds4_effective_tp` need `PYTHONPATH=.` (run that way: OK - pre-existing invocation artifact); `test_metal_serve` is a script needing `MAYA_METAL GGUF` args, darwin-skipped by design (not a failure); `test_maya_metal` failed once inside the loop then 3/3 OK on re-run (transient setup-check flake, unrelated to this diff - it does not read any touched file) |
| plan-named modules: `test_qfn_fit` 47 OK, `test_setup_qfn` OK (pins T4_ENV keys - kept), `test_settings_doc` OK (new SETTINGS rows verified), `test_rename_upstream` OK, `test_check_pre75` / `test_hip_compat` OK | OK |
| `tools/check_hip_compat.py` | rc=0 |
| `tools/check_pre75.py` | rc=0 (152 CUDA sources, sm_61 pass still clean) |
| rename check | `tools/test_rename_upstream.py` OK |

GPU code built: none (this box has no nvcc/hipcc; engines/qfn's edited `.cu` files were reviewed line by line and
the host-only parts compile via the CPU tests above). GPU builds of the edited targets fall to CI/the manager.

## Step 3 - numerics-changing: NOT flipped, named check listed (manager runs KL / card checks)

Already inventoried above: `SAGUARO_GLMD_MLA_DEC_RDNA` (KL vs the portable kernel on gfx11; the 2148-2160 section
notes already carry RX 7900 XTX speed + answer checks), `DS4_INDEX_TC(_SM75)` (perplexity same, greedy parts -
needs a KL run), `DS4_ATTN_V7_T4`, `SAGUARO_SELECT_SM75(+TPC)`, `SAGUARO_PF_FUSED_SM75`, `SAGUARO_PA_V2T`,
`SAGUARO_BF16_TC`, `SAGUARO_SELECT_SIMT/WMMA`, `SAGUARO_GDN_CHUNKED(_SM75)`, `SAGUARO_PROMPT_ATTN_Q4_TC/_IMMA`,
`SAGUARO_PF_WMMA/_WMMA2`, `SAGUARO_WMMA_GEMM/WMMA_BF16`, `SAGUARO_HIP_WMMA` gfx11/gfx12-Windows legs,
`EXL3_WMMA_GFX12/GFX950`, `HY4_ATTN_TC/FLASH/WMMA-gfx12 leg`, `SAGUARO_GLM_MV_MMA`, `SAGUARO_SPEC_ADAPT_SM86`
(owner A/B), `SAGUARO_Q8_SM60` family (engine-side arch test + greedy check - not bitwise by its own header).
Plus the bitwise-but-unmeasured list (flip after the named measurement): `ARGMAX_ROWS_SM61` / `SM61_Q8ROWS1` /
`PATTN_SM60` (P40 sweep), `SAGUARO_GLM_MV_RDNA`'s gfx11-dGPU leg (`=1`, unmeasured on GDDR6 cards).

## GPU checks for the manager (no GPU was run here)

1. 4x T4 (live box, the decisive one): run an engine with NO config env (or `env: {}`): the start-up must print the
   sm_75 table line ("saguaro: sm_75 (Turing): 8 exact speed switches on by default (SAGUARO_SM75_STACK=0 turns them
   off; a switch you set is kept): ..."), the `sm_75 Q8G on by default`, `GDN ... sm_75 default`, and the
   `QIL`/`FUSE_WAIT`/`ATTN_V3`/`KQL=3`/`argmax-rows` effects; the identity gate (10 prompts + exact_pp 4K/20K, same
   as notes-148-nv) must be IDENTICAL against today's config-written run - that is the whole claim ("exact
   switches"). Then re-run the setup once: same numbers with T4_ENV still written (it is kept).
2. Same gate on one T4 with `SAGUARO_SM75_PERF=0` (the series off) and `=1` (forced): off must equal the 1.2.6
   tokens, on must equal the new default; also drop one STACK member with e.g. `SAGUARO_QSA_ROWS=0` and re-run
   `q8_gemv_bench` / the T4 A/B for `SM75_Q8ROWS1` / `GR_UP75` (the "no table measured yet" note is now a default:
   if a member loses on the T4 it drops from the table or gets `NAME=0`, same as the sm_86 table's rules).
3. V100 (or a Volta card): `SAGUARO_SM70_TABLE` unset vs `=0`: greedy tokens identical (the "bitwise" claim) and
   faster with it - this closes PR 1401's "until confirmed on a V100"; expert mode 8 + the IL GEMVs + GR fast path
   all follow the one switch.
4. RTX 2080 Ti / any other cc-7.5: a smoke of the same identity gate (the series was PR-measured there, the stack
   never; a `SAGUARO_SM75_Q8G_CHECK=1` run is the fast parity audit for Q8G if wanted).
5. gfx11 (RX 7900 XTX): nothing changed there; the manager keeps the `SAGUARO_GLMD_MLA_DEC_RDNA` KL decision on
   its list (docs 2148-2160) - it was NOT flipped. Same for the step-3 table's KL runs.
6. `SAGUARO_EMULATE_CC=75` on an sm_86 card: the series now runs by default there (was: only with `=1`); CI/A-B
   runs that compare a 75-virtual build against the native default must set `SAGUARO_SM75_PERF=0` explicitly
   (the new `sm75_series_test` scenario documents this).
7. P40: `tools/card_tests/p40_sweep.sh` unchanged (its switches stayed opt-in).
8. CI engine builds: `engines/qfn` ctest now also runs `sm75_series_test` (host-only); the edited `.cu` files
   (`fused_gr`, `iq_kernels`, `native_mmvq`, `qsa_*`, `verify_kernels`, `prefill/kernels`) need the normal CUDA +
   HIP builds - no compiler existed on this box.

## Open questions

1. `SAGUARO_SPEC_ADAPT_SM86` stayed off (owner round 9); the plan's rule says "bitwise ones flip" - it is not
   bitwise (residency changes expert rounding), so it stayed; the changelog says an owner A/B is pending.
2. `SAGUARO_SM75_Q8G_ROWS/_MIN_OUT` keep their static defaults (2 / 2048); they were measured on the live box via
   T4_ENV, no change asked.
3. gfx906 switches (`QUERY_SWIZZLE`/`REDUCE12`): kept opt-in - outside the plan's arch families and no bitwise
   claim at the read site; say the word if gfx906 (MI60/Vega) should get the same treatment.
4. The `sm75_series.hpp` header's own switch table (`sm75_switch()`) is what `SAGUARO_TC_SM75`/`SM75_EXP`/`SM75_IL`
   use; it already honoured `=0`/`=1` per author switch - no API change needed for the "keep the switch" rule.
5. The 1.2.7 CHANGELOG entry for this flip was left to the merge (the plan named SETTINGS.md + header comments; the
   house adds changelog lines at merge time).
6. `test_maya_metal` flaked once (1/26) in the suite loop and passed 3/3 after; it reads none of the touched files
   - worth a look if it repeats, not related to K1.
7. `SAGUARO_KQL`: unset now means 3 on a series Turing card. A box that sets `SAGUARO_KQL=0` (or any value) keeps
   it; the K-quant staging is bitwise everywhere, but it stays 0 off-arch until measured there.
