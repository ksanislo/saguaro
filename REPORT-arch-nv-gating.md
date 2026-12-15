# REPORT - arch-nv-gating

Branch `saguaro/q1-arch-nv-gating` (base `482bf006e0`), per PLAN-arch-nv-gating.md.  Off-card only: this box has no
GPU and no nvcc, so nothing here was compiled with CUDA or run on a card; every claim is either a source audit with
file:line, a CPU test built and run with g++, or `tools/check_pre75.py`'s static pass.  The GPU work this branch owes
is listed under "The card list" below.

Commits, one per plan step:

| commit | step | what |
|---|---|---|
| `66ad7d3673` | 1 (sm_60) | docs/ARCH-NV-GATING.md sections 1-2: the dp4a inventory and the Pascal sections |
| `00091f8ac7` | 2 (sm_70) | section 3: the INT8/FP16 mma inventories, the sm_70 table confirmation |
| `8ec00404e6` | 3 (sm_75 baseline, sm_80+) | sections 4-6: the BF16 audit, the per-card inventory |
| `5ab5b15b76` | 4 | the arch kernel map test: mmvq_il_table.hpp (extracted), arch_kernel_map_test.cpp, CMakeLists, docs/MMVQ_IL_TABLE.md |

The audit itself is docs/ARCH-NV-GATING.md (written per step, committed per step).  One caveat up front: the plan's
first line says "per DESIGN-per-arch-kernels.md (copy it in; read it first)" - no copy was provided, and the file is
not in the tree, in ref/, or in the history of any local or remote branch (1264 local, 1107 remote refs).  Items 1-4 of the plan
were therefore the working spec; where an item's wording conflicts with what the code actually is (item 1), the
conflict is recorded below rather than resolved by inventing a design.

## Gates changed, with file:line

**None.**  The audit found no wrong gate in either engine: every `__CUDA_ARCH__` guard and every host-side
compute-capability check already routes each kernel to the architectures its instructions and measurements allow.
The inventories with every gate's file:line are docs/ARCH-NV-GATING.md sections 1-3 (sm_60/61/70) and 4-5 (sm_75,
sm_80+); section 6 is the one-line-per-card result.  Highlights:

- Item 1 (sm_60): every dp4a reachable at cc 6.0 runs `STRATA_DP4A`'s bit-exact four-vmad `strata_dp4a`
  (dp4a.hpp:28-40) - 105 `ggml_cuda_dp4a` vec_dot chains in iq_kernels.cu, 39 sites in native_mmvq.cu, q8_sm60.cuh's
  own dot (:68-71), s2_expert_grouped.cu, dflash2.cu, dp4a_mmq.  `check_pre75.py`'s sm_60 pass over engines/qfn is
  clean (184 sources, rc 0).  src/ds4 refuses cc 6.0 outright (saguaro.py:613 `DS4_MIN_CC=61`), so its raw `__dp4a`
  sites are unreachable there.
- Item 2 (sm_70): every INT8 mma path is gated >= 7.5 where the instruction requires it (m16n8k32 s8/u8 needs 8.0:
  moe_fused.cu:181/:198/:230, moe_fused_iq.cu:186/:217, qsa_prompt_attn.cu:53-59/:1340/:1351, ds4_kernels.cu:1338)
  or 7.5 (m8n8k16: the same files' 75-79 arms).  Every FP16 mma path the plan names is on at 7.0:
  `prompt_attn_v70_kernel` (m8n8k4, compiled 700-749 at qsa_prompt_attn.cu:1740, launched for cc 70-74 at
  :2671-2769), iq_kernels.cu's wmma grouped experts (>= 700 at :6278/:6493, host major >= 7 at :6613-6617), ds4's
  set_tc/mx_set_tc (trap < 700; tc_ok major >= 7 at ds4_iq.cu:1684, ds4_gguf.cu:1384) and sparse_attn_v7/v7t4.
  gdn_chunk.cu's wmma kernel is cc == 70-only by its measured tier (gdn_chunk.hpp:98-103) - deliberate, not a wrong
  gate.  The sm_70 table the plan asks for **exists and is wired**: `kIlRows_70` (now
  mmvq_il_table.hpp:49-55, measured on a V100-SXM2-32GB, PR 1401), registered in `kIlArch`, `sm70_opt_in` default
  on.  "If none exists" does not fire.
- Item 3 (sm_80+): there is no BF16-weight hi/lo FP16 split on 80+ to replace.  `bf16_path()`'s cc >= 80 check
  (gemm.cu:1040) comes **before** the forced-switch check, so even `SAGUARO_BF16_TC=1` cannot move an 80+ card onto
  the FP16 route; path 0 is `cublasGemmEx` CUDA_R_16BF/COMPUTE_32F (gemm.cu:1509-1513) - cuBLAS's native BF16
  tensor cores.  The BF16 -> FP16 conversion route (gemm.cu:983-1002, one exact value per weight, not a split) caps
  itself at 70-74.  The two native-BF16-mma kernels are 80+ exact (`gr_upmix_cuda_kernel`, kernels.cu:2364, mma
  m16n8k16 bf16 at :2357-2363; ds4 `sparse_attn_mma_kernel`, ds4_kernels.cu:2654, mma_bf16 at :2635-2648).  The
  decode BF16 GEMVs are FP32 on every card (native_bf16.cu:48-238, bf16_gemv.cu:19-40, ds4_gguf.cu:182/:645).
  sm_75 is untouched, exactly as it was (section 4).

The one code change on the branch is step 4's mechanical move, behavior-neutral by construction (same tables, same
switches, same conditions, same read-once statics - now in a header):

- `engines/qfn/include/strata/kernels/mmvq_il_table.hpp` (new): the IL tables, `rows_for` (the lookup,
  :239), the four per-card switches (:281-289), and `arch_allowed` (:294) carrying il_arch_ok's old condition
  verbatim.
- `engines/qfn/src/kernels/cuda/native_mmvq.cu`: `native_mmvq_il_rows_for` is now a delegate (:3418-3420),
  `il_arch_ok` asks `il_table::arch_allowed` (:3455), `native_mmvq_sm61_q8il_enabled` asks
  `il_table::sm61_q8il_on()` (:3542).  265 lines out, 8 in.

## The test's table

`engines/qfn/src/kernels/arch_kernel_map_test.cpp` (registered in CMakeLists as `arch_kernel_map_test`), built and
run off-card: prints the kernel chosen per (architecture, quant type, path) for 6.0, 6.1, 7.0, 7.5, 8.6, 8.9, 12.0
(and 1201, il_cc's refinement of a 12.0 card with 80+ SMs), and pins the invariants.  Four scenarios, each re-exec'd
with its own environment (the switches are read-once statics, sm75_series_test's pattern): `default`, `q8il`
(SAGUARO_SM61_Q8IL=1), `off` (SAGUARO_SM60_TABLE=0 SAGUARO_SM61_TABLE=0 SAGUARO_SM70_TABLE=0), `envrow`
(SAGUARO_MMVQ_IL_ROWS override).  All four pass; the default scenario's map, verbatim:

```
arch_kernel_map[default]: the interleaved decode kernels' map, default environment
  rows a warp per (quant type, columns, n_out class); 0 = native_mmvq's kernels
  n_out class reps: 512 / 2560 / 6144 / 10240 / 12288+;  n1 = one column, n5 = 5 columns

cc 60   Tesla P100 (Pascal GP100) - IL path on
  nv-defaults (8): SAGUARO_ADAPT_NOWAIT=1 SAGUARO_ADAPT_LAG=2 SAGUARO_SIDE_MIXER=2 SAGUARO_FUSE_WAIT=2 SAGUARO_B6_MMVQ_ROWS=1 SAGUARO_FUSE_DECODE=1 SAGUARO_GR_UP75=1 SAGUARO_PATTN_SM60=1
  IQ4_XS (23):  n2: 0 4 4 4 4  n3: 2 4 2 4 4  n4: 1 1 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 0 4 4 4 4  n3: 0 2 2 2 2  n4: 0 0 0 4 4  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 0 2 2 2 2  n3: 0 4 2 2 4  n4: 0 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 2 2 2 4  n3: 0 0 0 4 4  n4: 0 0 0 4 4  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 61   Tesla P40 (Pascal GP102, native dp4a) - IL path on
  nv-defaults (2): SAGUARO_PATTN_SM60=1 SAGUARO_DENSE_F32=1
  IQ4_XS (23):  n2: 2 4 4 4 4  n3: 4 4 4 4 4  n4: 2 2 2 2 2  n1: 2 2 4 4 4  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 2 0 4 4 4  n3: 2 2 2 2 2  n4: 2 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 2 0 4 4 4  n3: 2 2 2 2 2  n4: 2 2 2 2 2  n1: 0 0 0 2 2  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 0 2 2 2  n3: 0 4 4 4 4  n4: 2 4 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 2 2 2 2 2  n3: 2 2 2 2 2  n4: 1 1 1 1 1  n1: 0 0 2 2 2  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 70   V100-SXM2 (Volta) - IL path on
  nv-defaults (0):
  IQ4_XS (23):  n2: 0 2 2 2 2  n3: 0 2 2 2 2  n4: 0 4 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 0 2 2 4 4  n3: 0 2 2 2 2  n4: 0 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 0 2 2 2 2  n3: 0 2 2 2 2  n4: 0 1 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 1 1 1 1  n3: 0 2 2 2 2  n4: 0 2 2 4 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 75   RTX 2080 Ti / T4 (Turing) - IL path on
  nv-defaults (9): SAGUARO_ADAPT_NOWAIT=1 SAGUARO_ADAPT_LAG=2 SAGUARO_SIDE_MIXER=2 SAGUARO_ATTN_DAILY=1 SAGUARO_QSA_ROWS=1 SAGUARO_KQ_SPLIT=1 SAGUARO_EXPERT_V2K=1 SAGUARO_SM75_Q8ROWS1=1 SAGUARO_MMQ_DIRECT=1
  IQ4_XS (23):  n2: 2 2 2 2 2  n3: 2 2 4 2 4  n4: 2 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 0 4 2 4 4  n3: 1 2 2 2 2  n4: 1 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 0 4 2 2 4  n3: 1 4 2 2 2  n4: 1 1 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 0 1 2 1  n3: 0 2 2 4 4  n4: 0 4 4 4 4  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 1 2 4 4 4  n3: 1 2 4 4 4  n4: 1 2 2 2 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 86   RTX A4000 / 3060 (Ampere) - IL path on
  nv-defaults (9): SAGUARO_ADAPT_NOWAIT=1 SAGUARO_ADAPT_LAG=2 SAGUARO_CPU_IQ_ALL_EXACT1=1 SAGUARO_SIDE_MIXER=2 SAGUARO_ATTN_DAILY=1 SAGUARO_GR_UP75=1 SAGUARO_GU_SWIGLU=1 SAGUARO_QSA_ROWS=1 SAGUARO_B6_MMVQ_ROWS=1
  IQ4_XS (23):  n2: 0 0 0 0 0  n3: 0 0 2 4 4  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 0 0 1 1 1  n3: 0 1 1 1 1  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 0 0 1 1 1  n3: 0 4 1 1 1  n4: 0 1 1 1 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 0 1 1 0  n3: 0 0 1 1 2  n4: 0 0 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 1 2 2 2 2  n3: 1 1 1 2 2  n4: 1 1 1 1 1  n1: 0 1 1 1 1  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 89   Ada (no card measured: the shared table) - IL path on
  nv-defaults (0):
  IQ4_XS (23):  n2: 0 0 0 0 0  n3: 0 0 2 4 4  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q4_K  (12):  n2: 0 0 1 1 1  n3: 0 1 1 1 1  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q5_K  (13):  n2: 0 0 1 1 1  n3: 0 4 1 1 1  n4: 0 1 1 1 2  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q6_K  (14):  n2: 0 0 1 1 0  n3: 0 0 1 1 2  n4: 0 0 1 1 1  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q3_K  (11):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 120  RTX 5070 (Blackwell, 48 SMs) - IL path on
  nv-defaults (0):
  IQ4_XS (23):  n2: 0 0 0 0 0  n3: 0 0 2 4 4  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 4 4 4 4
  Q4_K  (12):  n2: 0 0 1 1 1  n3: 0 1 1 1 1  n4: 0 1 1 1 1  n1: 0 0 0 0 0  n5: 0 2 4 4 4
  Q5_K  (13):  n2: 0 0 1 1 1  n3: 0 4 1 1 1  n4: 0 1 1 1 2  n1: 0 0 0 0 0  n5: 0 2 2 2 4
  Q6_K  (14):  n2: 0 0 1 1 0  n3: 0 0 1 1 2  n4: 0 0 1 1 1  n1: 0 0 0 0 0  n5: 0 2 4 4 4
  Q3_K  (11):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 2 4 2 4
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0

cc 1201 RTX PRO 5000 (Blackwell, 80+ SMs - il_cc's refinement) - IL path on
  nv-defaults (0):
  IQ4_XS (23):  n2: 0 1 2 2 2  n3: 0 4 4 4 4  n4: 0 2 2 4 2  n1: 0 0 0 0 0  n5: 0 4 4 4 4
  Q4_K  (12):  n2: 0 0 2 1 1  n3: 0 2 4 2 2  n4: 0 2 2 2 2  n1: 0 0 0 0 0  n5: 0 2 4 4 4
  Q5_K  (13):  n2: 0 1 2 1 1  n3: 0 1 4 2 4  n4: 0 1 2 1 2  n1: 0 0 0 0 0  n5: 0 2 2 2 4
  Q6_K  (14):  n2: 0 0 2 1 1  n3: 0 0 4 2 4  n4: 0 2 2 2 2  n1: 0 0 0 0 0  n5: 0 2 4 4 4
  Q3_K  (11):  n2: 0 1 2 2 2  n3: 0 2 4 2 2  n4: 0 2 2 2 2  n1: 0 0 0 0 0  n5: 0 2 4 2 4
  Q8_0  ( 8):  n2: 0 0 0 0 0  n3: 0 0 0 0 0  n4: 0 0 0 0 0  n1: 0 0 0 0 0  n5: 0 0 0 0 0
arch_kernel_map[default]: OK
```

The other scenarios pin what the map must not do: `q8il` - Q8_0's sm_61 rows appear (2 rows a warp from n_out 2048
up, 5-8 columns too) and no other card has one; `off` - `arch_allowed` goes false for 6.0/6.1/7.0 while the tables
still answer (the launch gate is the other layer); `envrow` - `SAGUARO_MMVQ_IL_ROWS` overrides every card.  The test
also pins the Qwen4 flip (Turing's head class: the plain table's 1 row vs the Qwen4 table's 2, and the one-column
head row 4 under kQwen4) and the nv-defaults table sizes (8/2/0/9/9/0/0 for 6.0/6.1/7.0/7.5/8.6/8.9/12.0).

## Tests run, and results

Off-card, this box (g++ -std=c++17; the CUDA sources cannot be compiled here - no nvcc):

| test | result |
|---|---|
| `arch_kernel_map_test` (new; scratch/build/, -Wall -Wextra clean) | OK - all four scenarios |
| `nv_defaults_test` (plan-named; re-run after the branch's changes) | OK |
| `sm75_series_test` (plan-named; re-run) | OK |
| `tools/check_pre75.py` (the static Pascal gate over 184 sources) | rc 0 - every sm_70+ intrinsics sits in a guard the sm_61 pass does not compile; the sm_60 pass calls no raw `__dp4a` |

## The card list (for the manager)

This branch changes no kernel's behavior - steps 1-3 are an audit, step 4 moves table code without touching a value
or a condition - so **T4 must not change**, bitwise, and the load below is the confirmation:

1. **Build on mangonel (4x Tesla T4, CUDA 13)** - the one unverified edit is native_mmvq.cu's move (the new header
   + the delegate + il_arch_ok's one-line condition).  `./saguaro.sh --update --ref saguaro/q1-arch-nv-gating` (or
   the engine build alone); build-engine.log must carry no stop or error line.
2. **ctest on the host** - the CPU tests above plus the kernel-order pins: `mmvq_il_parity` (the bitwise gate for
   every table cell, T 1-8 - on a T4 it exercises kIlRows_75 / kIlRows_75_qwen4), `q8il_rows_test`,
   `q8sm60_order_test`, `dp4a_tab_test`, `q8il_one_copy_select_test`, `arch_defaults_test`,
   `gdn_chunk_arch_gate_test`, `gdn_chunk_sm75_gate_test`, `tuning_header_arch_family_test`, `image_arch_test`.
3. **The mangonel T4 regression load** - `python tools/release_gate.py mangonel <ver>` (docs/RELEASE-CHECKS.md):
   the build log clean, `./saguaro.sh --report`, `served_smoke`, and `tools/maya_golden.py`'s greedy answers against
   the release's saved ones.  T4 must not change: any divergence is this branch's, and there is none expected -
   the IL tables, the switches and the launch conditions are byte-identical in behavior.
4. **P100 / V100 (the manager's card list)** - the sm_60 and sm_70 IL paths still launch (arch_allowed unchanged);
   `mmvq_il_parity --bench --emit-table` on either card re-measures its table (kIlRows_60 was three identical runs
   on a P100-PCIE-16GB; kIlRows_70 is PR 1401's V100-SXM2-32GB measurement, whose card confirmation rides this
   list).  Paul's P40 (sm_61): the SAGUARO_SM61_Q8IL investigation (p40-nonfinite-136) is untouched by this
   branch - Q8_0 IL still ships default OFF there.

## Open questions

1. **DESIGN-per-arch-kernels.md is missing.**  The plan says to copy it in and read it first; no copy arrived, and
   it is in no branch's history.  Items 1-4 were executed as the spec.  If the design doc lands and contradicts an
   audit conclusion (most likely item 1's, below), the audit doc's sections say exactly which file:line each
   conclusion rests on.
2. **Item 1's "FP16 half2 dot (q8_sm60.cuh), never emulated dp4a" is a numerics change, not a gate fix.**
   q8_sm60.cuh itself dots through `STRATA_DP4A` (:68-71) - the bit-exact four-vmad form (dp4a.hpp:28-40) - and so
   does every other dp4a site reachable at cc 6.0.  Rewriting them to FP16 half2 dots would change the arithmetic
   of every Q8_0/K-quant decode on a P100 (and the IL family's dots): different last bits, a greedy argmax can flip
   on a near-tie, and neither the change nor its identity could be checked on this cardless, nvcc-less box.  The
   plan's own gate for such a change is the missing design doc.  Not implemented; recorded in
   docs/ARCH-NV-GATING.md section 1.4 for the manager's decision.  Precedent: 245682318e (port-sm61-expert-grp)
   recorded a design decision in its REPORT instead of shipping unverifiable CUDA.
3. **"Add the sm_60 table rows" / "add an sm_70 table" need cards.**  Table rows are card-measured facts
   (`mmvq_il_parity --bench --emit-table`; docs/MMVQ_IL_TABLE.md).  Both tables already exist and are wired
   (kIlRows_60: three identical runs on a P100; kIlRows_70: PR 1401's V100 measurement) - what is missing is
   re-measurement or new cells (sm_89 has no card at all and takes the shared table; Q8_0's sm_61 row is a design
   default awaiting the P40 retune).  No rows were added off-card, because an unmeasured row is a wrong gate with
   a speed claim on it.
4. **The sm_60 dp4a routing question is settled, the sm_60 perf question is not.**  Every cc-6.0 dp4a is the exact
   emulation (item 1's "never emulated dp4a" is satisfied in the sense the codebase means - nothing raw reaches the
   card); whether P100 should run FP16 half2 dots *instead* for speed is question 2, and whether its 8-switch
   nv-defaults stack still measures (148-nv's +17.8%) is a card run.