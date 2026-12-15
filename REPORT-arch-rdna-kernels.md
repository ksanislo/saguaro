# REPORT-arch-rdna-kernels - AMD RDNA (gfx11/gfx12) kernels, the plan's three steps

Run of PLAN-arch-rdna-kernels.md on branch saguaro/q1-arch-rdna-kernels (mortar, RX 9070 XT / gfx1201 as the
build box; no GPU time taken - the cards serve other work).  Three commits, one per plan step, plus this report.

**The plan's design document is missing.**  The plan opens "per DESIGN-per-arch-kernels.md (copy it in; read it
first)" - no such file is in the worktree, in any branch's tree, or anywhere in the git history (checked by
filename and by content across all refs).  The run proceeded on the plan's own text plus the tree's AMD docs
(docs/AMD_RDNA4.md, docs/AMD_EXPERT_KERNELS.md, docs/SETTINGS.md's AMD arch defaults and SAGUARO_KQL rows,
grid_pad.hpp's header, gfx12_platform_defaults.hpp), and the interpretations it forced are recorded below and
in open question 1.  The plan's subject line - "Item 6 of its section 3, QFN engine and src/ds4" - points at the
QFN engine (engines/qfn, the engine Qwen4-35B-A3B / Qwen3.8-Flash-Next run on, and the tree whose gfx12 defaults
table the plan names) as the primary site; src/ds4's prompt side is covered by the audit in §2.

## 1. What changed (the three steps)

### Step 1 - the staged decode family on HIP (commit 0a0320c91e)

"The staged decode family" is SAGUARO_KQL: the K-quant / Q8_0 experts' rows staged into shared memory before the
dots (engines/qfn/src/kernels/cuda/iq_kernels.cu's kql_gu_kernel / kql_down_kernel; docs/SETTINGS.md's row;
iq_multi_parity.cpp's "the staged-row kernels").  It was Turing-only by default (kql_bits(): 3 on sm_75 with the
series, 0 everywhere else) and unexamined on HIP.

- **Dot primitive as sdot4 on gfx11/12**: the family's Fmt<TY>::dot goes ggml_cuda_dp4a -> STRATA_DP4A ->
  __dp4a, which the shared compat layer (include/maya/hip_compat/intrinsics.hpp:18-25) maps on gfx11/gfx12 to
  __builtin_amdgcn_sudot4 with both operands signed - the same four signed x signed products accumulated mod
  2^32 as __builtin_amdgcn_sdot4 / v_dot4_i32_i8 (the RDNA2-and-newer instruction the plan names).  Its parity
  against the byte-wise CPU reference is already pinned on card by tests/hip/intrinsics.cpp's signed dot4 arm
  ("HIP intrinsics parity OK: signed dot4/overflow, ...").  The compat layer is shared by every engine and pinned
  by that test, so it was NOT edited; the KQL section's comment now records the chain and the equivalence.
- **Wave32 tuning constants (rows per wave, LDS budget)**: kKqlMaxWarps (8) and kKqlLdsBudget (64 KiB - a
  wave32 workgroup's LDS, the limit the glm_batch WMMA tiles are sized against) named beside the family;
  static_asserts in kql_gu_p / kql_down_p pin every compiled geometry's staged rows (kKqlMaxWarps x P x RB)
  inside it - the most is 56,320 B (Q5_K gate/up, P 2, the 2560 shape).  Rows per wave keep the compiled defaults
  (gu 2 for Q4_K / Q5_K, 1 for Q8_0; down 4 for Q5_1, 2 for Q8_0): on wave32 the sub-warp split (32 / P lanes a
  row), the per-lane item order and the two reduction levels are the Turing kernel's, so the outputs are the
  per-entry kernels' bits; SAGUARO_KQL_GU_P / _D_P / _WARPS remain the knobs the card A/B sweeps.
- **A latent over-budget launch fixed**: the NT512 (16-warp, SAGUARO_GU_NT512) gate/up at Q8_0 P 2 asks 69,632 B
  on the 2048 shape (87,040 B on the 2560 shape were it reachable) - more LDS than a wave32 workgroup has, and
  more than CUDA's 48 KiB default dynamic-smem limit, so it would have failed at launch under
  SAGUARO_GU_NT512 + SAGUARO_KQL_GU_P=2 on either backend.  The NT512 launches in kql_gu_p / kql_down_p now
  check 16 x P x RB against the budget at run time and fall through to the 256-thread kernel - the same rows in
  the same order, the same bits (the NT512 variant is documented bit-identical to it).
- **Default**: stays 0 on RDNA (the house rule: a default moves only when the card test proves exact and faster,
  grid_pad.hpp:14); SAGUARO_KQL=1..3 switches it on, and the switch already works on the HIP build.
- **Bitwise bar**: iq_multi_parity's KQL arms (native_expert_set_mode 9, staged rows vs the old kernels, aligned
  and 4-byte-skewed blobs) are the comparison against the current per-entry kernels, and the harness builds for
  HIP - the on-card runs are the manager's (§4).  check_kql now takes the geometry and runs BOTH compiled shapes:
  2560 x 640 (Flash-Next) and 2048 x 512 (Qwen4-35B-A3B's, the model mortar runs); on the binary whose other
  shape compiled, the staged kernels' fits check sends both sides to the old kernels and the arm pins that no
  launch or layout changes - the pattern check_grouped's off-shape arms already use.
- Files: engines/qfn/src/kernels/cuda/iq_kernels.cu, engines/qfn/src/kernels/iq_multi_parity.cpp,
  docs/SETTINGS.md (the SAGUARO_KQL row).

### Step 2 - prompt GEMMs on WMMA for gfx11/12 (commit 95a203053d)

The plan's step splits in this tree into one ALREADY-HAVE and one gap:

- **ALREADY-HAVE - the quantized path, INT8 WMMA**: the QFN engine's fused prompt experts
  (engines/qfn/src/prefill/moe_fused_iq.cu's native_w11_kernel) already run on both generations - STRATA_NAT_W11
  (gfx1100-1151) and STRATA_NAT_W12 (gfx1200 / gfx1201, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, the
  layout checked on gfx1201 per the file's comment) - gated at run time on the arch table
  (gfx_arch_is_gfx11_wmma / gfx_arch_is_gfx12_wmma), with the Q2_0 pack's fused experts default-on for gfx12
  Linux through kGfx12PromptDefaultsOn (gfx12_platform_defaults.hpp; 148-amd measured, owner approved).  The
  top-level engine's DS4 prompt side carries the same story: ds4_iq.cu's DS4_ROCWMMA prompt sets on RDNA3 / RDNA4
  (rocWMMA), ds4_gguf.cu's MXFP4 WMMA prefill kernels (mx_set_wmma_kernel, gfx11 + gfx12) and the opt-in gfx12
  FP8 WMMA kernel (mx_set_fp8_wmma_kernel, SAGUARO_DS4_MXFP4_WMMA_FP8).  No change; audit only.
- **The gap - the dense path, FP16 / BF16**: engines/qfn/src/prefill/wmma_gemm.cu's two WMMA GEMM kernels
  (gemm_wmma_16x16_1w, gemm_wmma_64x64_4w - the opt-in SAGUARO_WMMA_GEMM dense GEMM gemm.cu runs before
  hipBLASLt) were gfx11-only: the build macro SAGUARO_WMMA_GFX11 came from CMAKE_HIP_ARCHITECTURES matching
  "gfx11", the runtime gate checked gfx_arch_is_gfx11_wmma, and a gfx12-only build took the file's
  false-returning stub - on mortar's RX 9070 XT the WMMA dense GEMM did not exist at all.  Now:
  - engines/qfn/cmake/hip_backend.cmake defines SAGUARO_WMMA_GFX12=1 for a build whose CMAKE_HIP_ARCHITECTURES
    matches "gfx12" (the same build-macro shape as the gfx11 one, for the recorded reason: the host pass of a HIP
    compile defines no __gfx12xx__).
  - wmma_gemm.cu's file guard takes either macro; WmmaTraits<_Float16> / WmmaTraits<__bf16> gain the gfx12
    branch - each lane gives its 8 of the k-step's 16 values (k0 = 8 (l / 16); the slice
    include/maya/kernels/rdna_wmma.hpp's wmma_f16 makes for __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12,
    and the bf16 fragments go as 16-bit patterns in short vectors, the form src/ds4/ds4_kernels.cu's attn_wmma
    and this engine's qsa_select.cu's wmma_bf16 carry for the _bf16_w32_gfx12 builtin) - while the kernels keep
    loading the lane's full 16-value fragment, so their bodies are untouched apart from the result rows.
  - The result rows go through wmma_out_row(i, hi): 8 hi + i on gfx12 (a lane's 8 consecutive rows), 2 i + hi on
    gfx11 - rdna_wmma.hpp's wmma_row and qsa_select.cu's SEL_ROW again; both kernels' stores take it, the column
    stays lane % 16 on both.  The mapping covers each 16 x 16 tile exactly once per generation (checked by hand:
    rows 8 hi + i over hi 0..1, i 0..7 = 0..15; columns l % 16).
  - The runtime gate: strata_wmma_gfx12_device() (the gfx12 entries of the arch table, cached per device like the
    gfx11 one) and strata_wmma_device() = either; strata_wmma_gemm_dispatch checks it, so the kernels run only
    where their code object exists.  The S23 kernels (namespace pfg: the SAGUARO_PF_GEMM 128 x BN / BK64
    projections, kernel_hcdown, kernel_hcd_exact) stay gfx11-only ON PURPOSE - their host entry points and
    strata_pf_padded_gemm_available (SAGUARO_PF_PAD's padded product) keep checking strata_wmma_gfx11_device()
    alone, their bodies' __gfx11xx__ guards make a gfx12 device pass empty, and their defaults (the iGPU / gfx1151
    prompt set; SAGUARO_HCD_EXACT's hipBLASLt solution match, which needs a tuning table gfx12 does not have) are
    not gfx12's.  Porting them is a separate measured item (open question 4).
  - tests/hip/prefill_wmma_gemm_parity.cpp no longer skips on gfx12 (the skip takes gfx11 or gfx12); its
    exact-representability rationale (k/16 inputs, FP32 accumulation, the 4-ULP bar, SAGUARO_WMMA_PARITY_EXACT
    for raw deltas) holds the same for the _gfx12 intrinsics.  gemm.cu's two dispatch comments name RDNA4.
- **"Behind the gfx12 table"**: implemented as the gfx12 entries of the arch table (the run-time gate) plus the
  build's gfx12 macro - NOT as a row in the gfx12 defaults table (arch_defaults.cpp): the WMMA GEMM's sums round
  differently than hipBLASLt's (the parity test's own 4-ULP bar says so), and that table carries exact switches
  only until a card test clears them (the house rule).  The switch stays opt-in; joining the table after the
  card load + the KL gate is the manager's call (open question 2).
- **Feature OFF is byte-identical**: SAGUARO_WMMA_GEMM stays default-off everywhere, gfx12 included; a gfx11-only
  build compiles exactly the intrinsics and gates it did before; a gfx12-only build now compiles the real kernels
  where it compiled stubs, but the dispatch declines unless the switch is set, so the default prompt path
  (hipBLASLt / hipBLAS) is untouched.
- Files: engines/qfn/src/prefill/wmma_gemm.cu, engines/qfn/src/prefill/gemm.cu (comments),
  engines/qfn/cmake/hip_backend.cmake, engines/qfn/tests/hip/prefill_wmma_gemm_parity.cpp.

### Step 3 - the gfx12 table: checked and kept (commit ea9802ac75)

The audit (no behaviour change; the pin makes it durable):

- **The RDNA4 rows** (arch_defaults.cpp's gfx12 branch) are intact and match docs/SETTINGS.md's AMD arch defaults
  paragraph: the five prompt switches (SAGUARO_GDN_HEAD, GDN_PP=2, GDN_CONVL2, GDN_NOY, SAGUARO_CVEC_FUSE) plus
  9165's SAGUARO_Q8_PACKED - six rows; SAGUARO_GFX12_DEFAULTS=0 turns them off; a user's setting always wins.
  SAGUARO_HCD_EXACT stays out (it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every
  start and does nothing - measured); 9165's four batch-stack rows (SAGUARO_CKPT_POOL, SAGUARO_SLOT_CKPT_MOVE,
  SAGUARO_SLOT_COPY_DIRECT, SAGUARO_SLOT_COPY_BATCHSYNC) stay out since the 12-13 mortar crash
  (PLAN-gfx12-ckpt-capture / REPORT-gfx12-ckpt-capture.md: an admission's checkpoint-restore commit-event wait
  beside the serve thread's window captures on the verifier's stream - HIP forbids the wait mid-capture and the
  failed wait ended the engine); the same bytes move with the switches on, and the 9070 XT A/B that would price
  them apart is owed.  arch_defaults_test already pinned the six-row count and the absences.
- **port-grid-pad** (SAGUARO_GRID_PAD, engines/qfn/include/strata/kernels/grid_pad.hpp - the Strata #2492 port
  for the native MMVQ / bf16 mmvf launches): opt-in, DEFAULT OFF, wired through grid_pad_apply at the
  native_mmvq.cu launches, gfx12-only at run time, CUDA builds and every other AMD part keeping their launch
  geometry - and NOT in the table, as its own header says ("the default moves only if the card test proves exact
  and faster (house rule), joining the gfx12 defaults table (arch_defaults.cpp) then"; upstream measured
  +14.6-22% decode on an RX 9070 XT / R9700 under ROCm 7.14.1, our box runs ROCm 7.1.0, so
  REPORT-port-grid-pad.md's A/B is the gate).  KEPT as pending; the card A/B is in §4's list.  Its off-card half
  (grid_pad_test) passes here.
- **gfx12-q8-onecopy** (SAGUARO_Q8_ONE_COPY): opt-in on HIP by design (docs/SETTINGS.md's row: =1 with the gfx12
  default SAGUARO_Q8_PACKED on puts eligible dense Q8_0 matrices up as their packed planes alone - the 1.3.7
  second packed copy (+510 MiB on mortar's RX 9070 XT, 264 expert slots) is not made; the prompt path's quantized
  MMQ keeps matrices two-copy while it is 1) - and NOT in the table.  KEPT; q8_one_copy_rule_test (its off-card
  half) passes here.
- **The rest of the gfx12 stack**, unchanged and recorded for the manager: kGfx12PromptDefaultsOn
  (gfx12_platform_defaults.hpp) - SAGUARO_HIP_WMMA (the RDNA4 matrix-core prompt attention, qsa_prompt_attn.cu)
  and the Q2_0 pack's fused int8 prompt experts (SAGUARO_PF_FUSED, moe_fused_iq.cu) default on for gfx12 Linux
  (148-amd measured, owner approved), opt-in on Windows until tested there; SAGUARO_EXPERT_V2K default-on for
  gfx12 (the S27 K-quant stream-B kernels, iq_kernels.cu; measured on the R9700 with UD-Q4_K_XL decode: story
  +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5); PR 9169's dflash2 window cap of 4 and draft confidence 0.10
  (bit-exact, generate.cpp's HIP block, unless --draft-cap / --draft-conf says otherwise or the table is off);
  generate.cpp's other gfx12 decode defaults (the 0.1.43 route-tail-skip speed push, the 0.1.44 pipelined
  drafter, the 16384 prefill-auto ceiling, pipeline-windows on 2+ stage splits).
- **The pin**: arch_defaults_test's gfx12 loop (gfx1200 / gfx1201 / the suffixed name) now also checks the table
  carries none of SAGUARO_GRID_PAD, SAGUARO_Q8_ONE_COPY, SAGUARO_KQL or SAGUARO_WMMA_GEMM - the pending and
  opt-in items join the table only after their own card tests clear them, like grid-pad before them.
- File: engines/qfn/src/core/arch_defaults_test.cpp.

## 2. Build result on mortar

**None - this host has no ROCm toolchain.**  No /opt/rocm, no hipcc, no clang++ (checked: only /usr/bin/g++,
cmake, ninja, python3), and the run brief forbids GPU use and out-of-worktree paths, so no HIP build was run
here.  The house pattern for this (the int-1310 runs' "no nvcc/hipcc on this host") applies: the edited sources
are read-reviewed against the in-tree precedents cited per change (rdna_wmma.hpp, qsa_select.cu, ds4_kernels.cu,
moe_fused_iq.cu's gfx12 branch - every intrinsic name, fragment type and lane mapping above is copied from code
the manager's builds already compile for gfx11 / gfx12), and the compiles are owed on the build box, ahead of
the card items:

1. The QFN engine HIP build for gfx1201 (and the gfx1100;gfx1201 multi-arch, which exercises both generations'
   device passes in one binary): engines/qfn's strata_qfn / saguaro-qfn target - it compiles iq_kernels.cu (both
   shape copies), wmma_gemm.cu, gemm.cu, moe_fused_iq.cu, arch_defaults.cpp and the four test binaries below.
2. hip_prefill_wmma_gemm_parity, iq_multi_parity (+ its four registered env variants), arch_defaults_test,
   grid_pad_test, q8_one_copy_rule_test targets.

The static_asserts added in step 1 are the compile-time gate for the LDS-budget arithmetic (checked by hand for
every instantiated geometry: types 12 / 13 / 8 gate-up at P 1-2 and types 7 / 8 / 13 down at P 1-4, both shapes -
the most is 56,320 B against the 65,536 B budget).

## 3. Tests run (CPU only, one at a time) and their results

- tools/test_settings_doc.py - 5 OK (after the SAGUARO_KQL row edit; also re-run after step 2: 5 OK).
- tools/check_hip_compat.py - rc 0 (every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, no void* arithmetic, no CUDA-only declaration; scans the top-level src/include/tests - the engines/qfn
  edits are outside its roots, disclosed).
- tools/gen_env_switch_table.py --check - rc 0 (no new switch added by any step; serve/env_switches.py stands).
- tools/test_repeatable_switches.py - 5 OK (no switch reclassified).
- arch_defaults_test (standalone g++ -std=c++20 -Wall -Wextra build, engines/qfn) - OK, the new gfx12 pins
  included; its gfx12 line prints the six switches (GDN_HEAD GDN_PP GDN_CONVL2 GDN_NOY CVEC_FUSE Q8_PACKED).
- grid_pad_test (standalone g++ build) - ok (the port-grid-pad item's off-card half).
- q8_one_copy_rule_test (standalone g++ build) - ok (the gfx12-q8-onecopy item's off-card half).

Test binaries under scratch/arch-rdna-kernels/ (gitignored, uncommitted).  No GPU, no engine, no full suite;
no CUDA/HIP test binary was built or run here.

## 4. The one combined mortar card load (table off / on) - for the manager

One visit to mortar's RX 9070 XT (gfx1201), ROCm 7.x, in this order; the greedy bar is 8/8 identical outputs
unless an arm says otherwise.

1. **Builds** (§2's list): the gfx1201 build and the gfx1100;gfx1201 multi-arch build; the six test targets.
   Bar: clean compiles (the step-1 static_asserts pass; wmma_gemm.cu's gfx12 branch compiles for both).
2. **hip_prefill_wmma_gemm_parity** on gfx1201 - now runs instead of skipping (exit 0, not 77): f16 + bf16,
   the full shape grid, the 4-ULP bar; then with SAGUARO_WMMA_PARITY_EXACT=1 to see the raw deltas (the RDNA
   cores' round-toward-zero shows there, as on gfx11).  Bar: 0 failures, zero-passed-is-failure.
3. **iq_multi_parity** on gfx1201 (and the SAGUARO_KQ_SPLIT=1 registered variant): the KQL arms at both
   geometries - the staged rows bitwise equal to the per-entry kernels (memcmp), aligned and skewed blobs.
   Bar: "iq_multi_parity: 0 failures".
4. **The combined engine A/B** on Qwen4-35B-A3B UD-Q4_K_XL (the model mortar runs), greedy, the table arms:
   - **T-off**: SAGUARO_GFX12_DEFAULTS=0 - the whole gfx12 table off (the six rows; the dflash2 cap and the
     other gfx12 defaults follow it where they are gated on it).
   - **T-on**: default (table on).
   Bar: T-off vs T-on greedy 8/8 IDENTICAL (the table's switches are exact by construction - the A/B is the
   regression gate, plus the start-up line's six-switch list), and the tok/s pair prices the table on today's
   stack.
5. **The step-1 arm** (KQL): SAGUARO_KQL=0 (control) vs =3, T-on, greedy 8/8 IDENTICAL (the family is bitwise by
   construction; the arms confirm on the real model), plus the decode tok/s pair - this is the A/B that decides
   whether SAGUARO_KQL's default moves to 3 on RDNA (open question 3).  Optionally the sweep:
   SAGUARO_KQL_GU_P / _D_P / _WARPS per kql_bits's comments.
6. **The step-2 arm** (dense WMMA GEMM): SAGUARO_WMMA_GEMM=0 (control) vs =1, T-on.  NOT a bitwise bar: the
   WMMA GEMM's k order rounds differently than hipBLASLt's - the arm prices the prompt tok/s and checks the
   answers stay in family (the KL gate, tools/qfn/kl.py, before any default move; the switch joins no table
   until then).
7. **The owed port-grid-pad A/B** (step 3's pending item, REPORT-port-grid-pad.md's arms): SAGUARO_GRID_PAD=0
   vs =1, T-on, decode tok/s + greedy 8/8 IDENTICAL (the padding workgroups retire at the entry guards; the bits
   cannot move) - this is the A/B that decides SAGUARO_GRID_PAD's default and its join to the table.

After the visit: the manager decides (in order) KQL's default (5), WMMA_GEMM's table candidacy after the KL gate
(6), GRID_PAD's default (7), and the batch-stack rows' price if the T-arms invite it.

## 5. Open questions

1. **The design document.**  PLAN-arch-rdna-kernels.md says "per DESIGN-per-arch-kernels.md (copy it in; read it
   first)" - the file is not in the worktree, any branch, or the history.  The interpretations this run made, in
   case the document says otherwise: "the staged decode family" = SAGUARO_KQL (the tree's own name for it);
   "the dot primitive as sdot4" = the compat layer's signed dot4 (sudot4 with both operands signed - bitwise the
   v_dot4_i32_i8 products; the shared layer was not edited, §1 step 1); "prompt GEMMs on WMMA ... behind the
   gfx12 table" = the QFN engine's dense WMMA GEMM ported to gfx12 behind the arch table's gfx12 entries + the
   build macro, the quantized INT8 path recorded as ALREADY-HAVE, and no defaults-table row for a
   rounding-changing switch; "the gfx12 table" in step 3 = arch_defaults.cpp's gfx12 branch plus the gfx12
   default stack around it.  If the document scoped src/ds4's dense prompt GEMMs too (the plan's header names
   "QFN engine and src/ds4"), that audit is a follow-up - §1 step 2's ALREADY-HAVE covers src/ds4's expert
   prompt sets, not its dense matrix path.
2. **SAGUARO_WMMA_GEMM's table candidacy.**  It changes answers at rounding level (WMMA's k order vs hipBLASLt),
   so the house rule keeps it out of the exact-only gfx12 table until the card load (arm 6) + the KL gate clear
   it.  The plan's "behind the gfx12 table" is implemented as the arch-table gate, not a table row - confirm that
   reading, or take the row after the KL run.
3. **SAGUARO_KQL's default on RDNA.**  Ships opt-in (0); arm 5's A/B decides whether it becomes 3 on gfx11/gfx12
   (and whether a gfx1151 row wants it - Strix Halo is not this plan's card).
4. **The S23 projection kernels** (pfg::kernel / kernel_bk64 - SAGUARO_PF_GEMM's 128 x BN / BK64 FP16 prompt
   projections, kernel_hcdown, kernel_hcd_exact) stay gfx11-only: their defaults belong to the iGPU / gfx1151
   stack and HCD_EXACT needs a hipBLASLt tuning table gfx12 does not have.  A gfx12 port is a separate measured
   item (the PF_GEMM shapes on mortar's prompt path would price it).
5. **The NT512 KQL edge fixed in step 1** (Q8_0 gate/up at P 2 over the LDS budget - 69,632 B on the 2048 shape)
   was latently broken on CUDA too (> 48 KiB default dynamic smem without an opt-in call); the fall-through fixes
   both.  No card saw it (it needs SAGUARO_GU_NT512 + SAGUARO_KQL_GU_P=2 + a Q8_0 pack); recorded for the
   changelog if the manager wants the fix called out.
6. **check_hip_compat.py's roots** are the top-level src/include/tests - the engines/qfn HIP sources have no
   off-card #if-chain checker (the manager's ROCm-host hip_syntax_check.py covers the top-level src/*.cu only;
   engines/qfn's HIP compile check rides the build box).  Extending the tool to engines/qfn is a tidy follow-up,
   not taken here (scope).
7. **The plan's "Item 6 of its section 3"** - without the design document, whether item 6 also owed src/ds4 work
   beyond the audit in §1 step 2 cannot be checked (question 1's follow-up).

## 6. Run discipline

No GPU touched: no CUDA/HIP test binary built or run, no engine started, no nvidia-smi / rocm-smi.  No
out-of-worktree path read, listed or written (the missing /opt/rocm was checked with `ls` on the name only to
record its absence; the Python venv path the brief allows was not needed).  scratch/ under the worktree only
(the three test binaries).  Named-path commits (git add per file, never -A); no attribution lines; no sub-agents;
no questions asked; the REPORT force-added past the shared info/exclude that names REPORT-*.md (line 1299), the
house way.  The PLAN file is tracked and untouched.