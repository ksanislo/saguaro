# REPORT-rdna-followup - prove the RDNA kernels run, then the WMMA prompt GEMM: fix or delete

Run of PLAN-rdna-followup.md on branch saguaro/q1-rdna-followup (base int-1310d, aaf9e5805a an ancestor).
Two code commits, one per code step (131c18ae76 step 1, ce3704ed54 step 2), plus this report, which carries
step 3's deliverable - the mortar card arms for the manager (§4) - and the run's record.

**No ROCm toolchain on this host.**  No /opt/rocm, no hipcc, no nvcc (only /usr/bin/g++, cmake, ninja,
python3), and the run brief forbids GPU use and out-of-worktree paths.  So no HIP build and no card run was
done here; the house pattern for this (the arch-rdna-kernels report's §2, the int-1310 runs' "no hipcc on this
host") applies: the edited sources are read-reviewed against the in-tree precedents cited per change, the
compiles and the card items are owed on the build box (mortar has hipcc), and §4 is the manager's.

The plan's three steps: (1) a startup/first-use line for each RDNA path that says it is ACTIVE (and per quant
type which kernel decode picks), or "on but not taken" with the reason - the SAGUARO_ROUTE_WIN pattern;
(2) read the WMMA GEMM against hipBLASLt for Qwen4's prompt shapes on gfx1201, estimate what the right tiling
would reach, verdict fixable (say how, implement if under ~300 lines) or delete; (3) the card arms for the
manager on mortar - table on + KQL off/on, table on + GRID_PAD off/on, WMMA off/on if kept, each showing its
ACTIVE line, the HIP build check with hipcc if on the box, no GPU use.

## 1. What changed (the three steps)

### Step 1 - the RDNA paths' startup lines (commit 131c18ae76)

The three paths the arch-rdna-kernels card load measures now say, at start, whether they ran - the
SAGUARO_ROUTE_WIN pattern (generate.cpp:5142+), whose line does the same for the window router.  A switch left
off stays silent; an ON switch prints ACTIVE (what it takes) or on-but-not-taken (the reason) - "a run that
never proved a path ran cannot pass for one that did."  The lines sit after the window router's block, under
!SAGUARO_GPU_METAL like it (the WMMA line under SAGUARO_USE_HIP - the switch is read there only), sharing one
device query (dev0 / rp0 / have_dev0 / card0) across all three.

- **SAGUARO_KQL** (the staged decode family, iq_kernels.cu): `saguaro generate: staged decode: ACTIVE -
  SAGUARO_KQL=%d, <card> (..., gate/up <types> on kql_gu_kernel, down <types> on kql_down_kernel ...; the rest
  on the per-entry kernels - <reasons>)`, or `SAGUARO_KQL=%d is on but not taken - <reason>`.  A new entry
  point pair - native_expert_kql_bits() and native_expert_kql_pick() (iq_kernels.hpp; iq_kernels.cu's
  SAGUARO_KGEO_ENTRY_POINTS list, so both compiled shape copies answer through core/kernel_geo.hpp's dispatch)
  - reports, per the pack's layer formats, what decode picks.  kql_gu_type / kql_down_type are factored out of
  kql_gu_fits / kql_down_fits so the line's reasons and the kernels' gates never drift.  For the UD-Q4_K_XL
  pack the line names gate/up Q4_K, Q5_K on kql_gu_kernel and down Q5_1, Q8_0 on kql_down_kernel; for the
  halves the family does not take it names the first gate that refused in the fits' own order (why code 1
  SAGUARO_OLD_IQ_MMVQ, 2 the layer's shape vs the compiled geometry, 3 the NVFP4 tail, 4 the Hadamard fold,
  5 the type not one of the family's).  The canonical Q2_0 pack (no native expert layers) gets its own reason.
- **SAGUARO_GRID_PAD** (the gfx12 launch padding, grid_pad.hpp): `saguaro generate: grid padding: ACTIVE -
  SAGUARO_GRID_PAD, <card> (gfx1201): the native MMVQ / bf16 mmvf launches pad their grids past wave-slot
  multiples (grid_pad_apply; N wave slots); the padded workgroups retire at the entry guards - the bits cannot
  move`, or on-but-not-taken with the arch (the padding is gfx12 / RDNA4 only) or the CUDA-build note (grid_pad_apply
  is the identity there).  grid_pad.hpp's grid_pad_on / grid_pad_slots, both host-usable.
- **SAGUARO_WMMA_GEMM** (the dense WMMA GEMM before hipBLASLt, wmma_gemm.cu): `saguaro generate: dense WMMA
  GEMM: ACTIVE - SAGUARO_WMMA_GEMM, <card> (gfx1201): the prompt path's FP16 / BF16 dense GEMMs take wmma_gemm's
  kernels before hipBLASLt for T >= 16, K a multiple of 16, beta 0 or 1 (the sums round differently than
  hipBLASLt's - the KL gate, tools/qfn/kl.py, before any default move)`, or on-but-not-taken per the status.
  A new strata_wmma_gemm_status() (wmma_gemm.h, the real section's answer is wmma_gemm.cu's device gate; the
  stub section's is 0): 0 the build carries no WMMA kernels (CMAKE_HIP_ARCHITECTURES has no gfx11 / gfx12
  target), 1 the device runs them (the same arch-table gate the dispatch checks), 2 the build has them and the
  device is another arch.  gemm.cu's own switch reading (set, non-empty, not '0') is mirrored.  The line's gate
  text is the dispatch's entry gate; step 2's large-tile kernel runs within it for the dense path's large shapes.
- Files: engines/qfn/src/program/generate.cpp, engines/qfn/include/strata/kernels/iq_kernels.hpp,
  engines/qfn/src/kernels/cuda/iq_kernels.cu, engines/qfn/src/prefill/wmma_gemm.h,
  engines/qfn/src/prefill/wmma_gemm.cu.
- Verified off-card (§3): the three edited headers pass g++ -std=c++20 -fsyntax-only; the two new KGX lines
  through core/kernel_geo.hpp's macros resolve and run (scratch/macro_check.cpp); the pick body's logic on the
  file's ACTUAL extracted text (sed 4616-4625 + 6365-6384) answers each case's own why code
  (scratch/kql_pick_check.cpp); tools/gen_env_switch_table.py --check rc 0 and tools/test_repeatable_switches.py
  5 OK (no new switch names - the lines read existing switches; the WMMA read site is the switch's existing
  classification).

### Step 2 - the WMMA prompt GEMM: verdict fixable, implemented (commit ce3704ed54)

The plan's step: read the WMMA GEMM against hipBLASLt for Qwen4's prompt shapes on gfx1201 - tile sizes, LDS
use, bytes a block reads, occupancy, whether it uses the gfx12 WMMA layout (wave32, 16x16x16) correctly;
estimate what the right tiling would reach; verdict fixable to beat hipBLASLt (say how, implement if under
~300 lines) or delete the path.  The reading the mortar card load measured (the plan's preamble:
SAGUARO_WMMA_GEMM=1 read -53 % vs hipBLASLt):

- **The deficit is the tiling, not the matrix cores.**  The dense path's large-shape kernel, gemm_wmma_64x64_4w
  (wmma_gemm.cu:232), is a 64 x 64 block, 4 waves: a block reads 64 rows of X and 64 of W per 16 k and computes
  64 x 64 x 16 - 32 FLOP a byte - one barrier per 16 k, the next W tile only double-buffered in LDS (4 KiB),
  the A fragment read straight from global, no grouped block order.  At 32 FLOP a byte the kernel is memory-
  bound long before the matrix cores saturate, which is the -53 %.
- **The gfx12 WMMA layout IS used correctly.**  The _gfx12 intrinsics go through WmmaTraits (each lane gives 8
  of the k-step's 16 values, 8 * (l / 16) .. + 7 - the slice include/maya/kernels/rdna_wmma.hpp's wmma_f16
  makes for the same builtin), and the result rows through wmma_out_row (a lane's 8 consecutive rows,
  8 * hi + i - the mapping rdna_wmma.hpp's wmma_row and qsa_select.cu's SEL_ROW carry for the same intrinsics).
  The parity test's 4-ULP bar holds on gfx1201, so the layout is not the deficit.
- **The model is in the same file.**  pfg::kernel_bk64 (wmma_gemm.cu:595) - SAGUARO_PF_GEMM's 128 x 256 / BK64
  FP16 prompt-projection kernel - is the S23-class tiling, and its own committed comment carries the figures
  (wmma_gemm.cu:507-508, 597-598, from s23/gemm_probe4.hip and gemm_probe11.hip): on gfx1151, M 16384, the
  BK64 tiling measured 38.0 -> 41.3 TFLOPS (N 2560 K 6144) against tuned hipBLASLt's 25-27.  That is the
  estimate the plan asks for: the right tiling reaches hipBLASLt's level and past it - 128 x 256 blocks are 85
  FLOP a byte (2.7x the small tile's arithmetic intensity), one LDS tile per BK64 slab with the next slab in 12
  named staging registers (2 barriers a slab, the loads in flight under the sums), 8 waves of 64 x 64, and a
  GM8 grouped tile order (8 row tiles sweep all column tiles, so the weights stream from DRAM once per group).
- **Verdict: fixable, under ~300 lines -> implemented.**  gemm_wmma_gfx12_128x256 (wmma_gemm.cu:359, ~135
  lines) is kernel_bk64's design with the gfx12 pieces: the _gfx12 intrinsics through WmmaTraits, the result
  rows through wmma_out_row, and the X / W strides the dense dispatch guarantees (K, contiguous).  BK64 in one
  LDS tile - 55,296 B = (128 + 256) * 72 * 2, of the 64 KiB a wave32 workgroup may claim (the tree's own
  kKqlLdsBudget, iq_kernels.cu:4438; LDK64 = 72 gives 144 B rows = 9 x 16B, so the 16-byte alignment the
  uint4 loads need holds).  A new frag() helper on both WmmaTraits (two 16-byte loads bit-cast to the vector -
  pfg::frag's pattern; the LDS rows are 16-byte aligned, so no 32-byte load).  FP32 accumulation in another k
  order than hipBLASLt's: rounding-level, the KL gate (tools/qfn/kl.py) before any default move.
- **Gated** at build (SAGUARO_WMMA_GFX12 - a gfx11-only build's pass compiles the body empty, via the
  __gfx1200__ / __gfx1201__ guard inside it) and at run time (strata_wmma_gfx12_device(), the dispatch's
  existing arch check's sibling) plus shape (T >= 64, N >= 1024, K a multiple of 64 - kernel_bk64's own regime
  on gfx1151).  Every other shape keeps the two kernels below.  The launch's error goes back through
  hipGetLastError (the PF dispatch's own convention, wmma_gemm.cu:873 / 886 / 920) so a failed launch falls to
  hipBLASLt instead of returning garbage.
- **The parity test carries the kernel's shapes** (engines/qfn/tests/hip/prefill_wmma_gemm_parity.cpp):
  k_big_shapes - 64 / 65 / 127 / 129 / 256 token rows (partial and whole BM 128 tiles) x N 1024 / 2048 x K
  64 / 128 / 256 (one to four BK64 slabs) - through the same runner, the same 4-ULP bar, both dtypes, both
  betas, both ldy forms; the device buffers grow to the new maxima (256 x 256 X, 2048 x 256 W, 256 x (2048 +
  16) + 64 Y).  On a gfx11 card the dispatch falls through to the 64x64_4w kernel and the shapes check that one
  instead - both routes held to the same bar.  The inputs stay exact binary fractions (multiples of 2^-4,
  products 2^-8, sums to 2^6 - 14 bits, exact in fp32 in any order), so the bar holds for the new kernel's k
  order too.
- Files: engines/qfn/src/prefill/wmma_gemm.cu, engines/qfn/tests/hip/prefill_wmma_gemm_parity.cpp.
- Verified off-card (§3): the kernel's index arithmetic in scratch/gfx12_tile_check.cpp - the grouped block
  order's bijection (whole and partial tiles, incl. 16384 x 2048 and 384 x 1024), the LDS load / store coverage
  (rows 0..127 / 0..255 x cols 0..63, once), the compute reads (4 waves per A row region, 2 per B - the
  design's), the result store (each of the 128 x 256 outputs exactly once, gfx12 rows 8 * hi + e), the slab /
  barrier counts (K 64..8192) - all OK; the kernel is a line-for-line port of kernel_bk64 (same file) with the
  gfx12 lane layout, the ternary row clamps (int64 T / N) and the traits' frag / mma;
  tools/gen_env_switch_table.py --check rc 0 and tools/test_repeatable_switches.py 5 OK (no new switch names).

### Step 3 - the mortar card arms for the manager (this report, §4)

The arms are the deliverable; no code on this box.  The plan's "HIP build check with hipcc if on the box
(mortar has it)" - hipcc is not here, so the build check is arm 1 of §4; "no GPU use" - the arms are the
manager's.  The arms are prose in this report, the arch-rdna-kernels report's §4 pattern (the same card, the
same switches), and they cross-reference bench/card-1310 (the 1.3.10 card batch runner) where it overlaps.

## 2. Build result on this host

**None - this host has no ROCm toolchain.**  No /opt/rocm, no hipcc (checked: only /usr/bin/g++, cmake, ninja,
python3), and the run brief forbids GPU use and out-of-worktree paths, so no HIP build was run here.  The
edited sources are read-reviewed against the in-tree precedents cited per change (kernel_bk64 in the same file
for the new kernel; rdna_wmma.hpp and qsa_select.cu for the gfx12 lane layout; the PF dispatch's
hipGetLastError convention; grid_pad.hpp's host-usable queries), and the compiles are owed on the build box
(mortar has hipcc), ahead of the card items:

1. The QFN engine HIP build for gfx1201 (and the gfx1100;gfx1201 multi-arch, which exercises both generations'
   device passes in one binary): engines/qfn's saguaro-qfn target - it compiles generate.cpp (the three startup
   lines), iq_kernels.cu (both shape copies), wmma_gemm.cu (the new kernel and the frag helpers), gemm.cu,
   arch_defaults.cpp, and the test binaries below.
2. The test targets: hip_prefill_wmma_gemm_parity (the new kernel's first execution anywhere), iq_multi_parity
   (+ its registered env variants), arch_defaults_test, grid_pad_test.

The new kernel's compile-time gates: the SAGUARO_WMMA_GFX12 macro (a gfx11-only build compiles the body empty)
and the __gfx1200__ / __gfx1201__ guard inside it; the static LDS (55,296 B) is within the wave32 budget the
tree's own static_asserts pin (kKqlLdsBudget 64 KiB, the most instantiated geometry 56,320 B -
iq_kernels.cu:4632 / 4655).  The build's warning policy is -Wall -Wextra (-Werror only with SAGUARO_WERROR);
the bar is no new warnings in the touched files.

## 3. Tests run (off-card, one at a time) and their results

No CUDA/HIP test binary was built or run, no engine started, no nvidia-smi / rocm-smi load (this host has
neither).  scratch/ under the worktree only (the five check harnesses).  The checks, by step:

- **Step 1**: g++ -std=c++20 -fsyntax-only on the three edited headers - iq_kernels.hpp and grid_pad.hpp
  (scratch/hdr_check.cpp, rc 0) and wmma_gemm.h (scratch/hdr_check2.cpp, rc 0).  scratch/macro_check.cpp - the
  two new KGX entry-point lines through core/kernel_geo.hpp's macros resolve and run.  scratch/kql_pick_check.cpp
  - the KQL pick body's logic on the file's ACTUAL extracted text (sed 4616-4625 + 6365-6384): the UD-Q4_K_XL /
  Qwen4 case stages both halves; the out-of-family types, the 2560 x 640 shape, the old kernels, the Hadamard
  fold and the NVFP4 tail each answer their own why code; bits 1 / 2 / 3 / 0 cover what they say.
- **Step 2**: scratch/gfx12_tile_check.cpp - the new kernel's index arithmetic (the grouped block order's
  bijection, the LDS load / store coverage, the compute reads, the result store on gfx12's 8 * hi + e rows, the
  slab / barrier counts) - all OK.
- **Both steps**: tools/gen_env_switch_table.py --check rc 0 (no new switch names; the startup lines read
  existing switches), tools/test_repeatable_switches.py 5 tests OK.

The plan names no test module to run; the named-path test modules the card arms need (hip_prefill_wmma_gemm_parity,
iq_multi_parity) are HIP targets this host cannot build, so they are owed on the build box (§2) and run on card
(§4).  The engine's own compile and the three lines on the card are the manager's (no nvcc / hipcc on this box;
the arch-rdna-kernels report's §2 pattern).

## 4. The mortar card load - for the manager

One visit to mortar's RX 9070 XT (gfx1201), ROCm 7.x, in this order.  The gfx12 defaults table is ON in every
load - SAGUARO_GFX12_DEFAULTS left UNSET (the runner's bug 2 wrote =0 into every load, fixed in
card-runner-fixes2; bench/card-1310/ports.py:64-66) - so the six table rows (SAGUARO_GDN_HEAD / _GDN_PP /
_GDN_CONVL2 / _GDN_NOY, SAGUARO_CVEC_FUSE, SAGUARO_Q8_PACKED; arch_defaults.cpp:24-46) are on the stack.  The
model is Qwen4-35B-A3B UD-Q4_K_XL (the model mortar runs), greedy.  SAGUARO_KQL, SAGUARO_GRID_PAD and
SAGUARO_WMMA_GEMM are pinned out of the table (the arch-rdna-kernels branch kept them opt-in), so each arm sets
its switch explicitly and the table state is the same across arms.

**Each ON arm's engine log must show its path's startup line** (step 1's lines, generate.cpp:5268 / 5288 /
5310) - an ON arm whose log lacks the line, or shows "on but not taken", fails the arm: the path did not run,
and the measurement would be of the wrong thing.  The OFF (control) arms stay silent by design (a switch off
prints nothing).  The exact line texts are in §1 step 1.

Builds and gates first:

1. **The builds** (§2's list): the gfx1201 build, the gfx1100;gfx1201 multi-arch build, the test targets.
   Bar: clean compiles - the new kernel's gfx12 pass compiles, -Wall -Wextra clean per the build's warning
   policy, no new warnings in generate.cpp / wmma_gemm.cu / iq_kernels.cu.  This is the plan's "HIP build check
   with hipcc" (mortar has hipcc; this host does not).
2. **hip_prefill_wmma_gemm_parity** on gfx1201 - the new kernel's (gemm_wmma_gfx12_128x256) first execution
   anywhere.  Bar: exit 0 (not 77), f16 + bf16, the full shape grid AND the six k_big_shapes through the new
   128 x 256 kernel, the 4-ULP bar; 0 failures, zero-passed-is-failure.  Then SAGUARO_WMMA_PARITY_EXACT=1 to
   see the raw deltas (the RDNA cores' round-toward-zero shows there, as on gfx11).  If it fails, the failure
   names the first mismatch (row / col / got / ref) - the new kernel's ar / br / store indices are the suspect
   (the lane layout is rdna_wmma.hpp's / qsa_select.cu's, already card-proven, but the 128 x 256 mapping is new).
3. **iq_multi_parity** on gfx1201 (+ the SAGUARO_KQ_SPLIT=1 registered variant): the KQL arms at both compiled
   geometries - the staged rows bitwise equal to the per-entry kernels (memcmp), aligned and skewed blobs.
   Bar: "iq_multi_parity: 0 failures".

The engine arms (table on; each a fresh engine start - the switches are read at start, so one load carries one
environment):

4. **The KQL arm**: SAGUARO_KQL=0 (control) vs SAGUARO_KQL=3.  The =3 arm's log shows `saguaro generate: staged
   decode: ACTIVE - SAGUARO_KQL=3, <card> (gfx1201), gate/up Q4_K, Q5_K on kql_gu_kernel, down Q5_1, Q8_0 on
   kql_down_kernel ...` (the UD-Q4_K_XL pack's types; any half the family does not take is named with its
   gate).  The control shows no "staged decode" line.  Bar: greedy 8/8 IDENTICAL (the family is bitwise by
   construction - iq_multi_parity's KQL arms; the engine arm confirms on the real model), plus the decode tok/s
   pair.  This is the A/B that decides whether SAGUARO_KQL's default moves to 3 on RDNA (the arch-rdna-kernels
   report's open question 3, still open).  Optionally the sweep: SAGUARO_KQL_GU_P / _D_P / _WARPS per
   kql_bits's comments.
5. **The GRID_PAD arm**: SAGUARO_GRID_PAD=0 (control) vs =1.  The =1 arm's log on mortar (gfx1201) shows
   `saguaro generate: grid padding: ACTIVE - SAGUARO_GRID_PAD, <card> (gfx1201): ... (grid_pad_apply; N wave
   slots) ...`.  The control shows no "grid padding" line.  Bar: greedy 8/8 IDENTICAL (the padding workgroups
   retire at the entry guards; the bits cannot move), plus the decode tok/s pair.  This decides SAGUARO_GRID_PAD's
   default and its join to the table.  NOTE: bench/card-1310 already carries a grid-pad row (SAGUARO_GRID_PAD
   0/1 crossed with SAGUARO_MTP_DRAFT_PASSES, mortar, the four-arm byte-equal bar, "default moves on only if
   exact AND faster"; ports.py:204-217) - the manager can run that batch row instead of (or beside) this arm;
   this arm adds the ACTIVE-line check and the table-on framing the batch's bug-2 fix already gives.
6. **The WMMA arm** (kept - step 2's verdict was fixable, the fix is ~135 lines, under the ~300 bar):
   SAGUARO_WMMA_GEMM=0 (control) vs =1.  The =1 arm's log shows `saguaro generate: dense WMMA GEMM: ACTIVE -
   SAGUARO_WMMA_GEMM, <card> (gfx1201): the prompt path's FP16 / BF16 dense GEMMs take wmma_gemm's kernels
   before hipBLASLt ...`.  The control shows no "dense WMMA GEMM" line.  NOT a bitwise bar: the WMMA GEMM's k
   order rounds differently than hipBLASLt's - the arm prices the prompt tok/s (the new 128 x 256 kernel on the
   large shapes vs hipBLASLt, on the table-on stack) and checks the answers stay in family (the KL gate,
   tools/qfn/kl.py, before any default move; the switch joins no table until then).  Bar: the prompt tok/s pair
   plus the KL gate pass.

After the visit, the manager decides (in order): KQL's default (arm 4), GRID_PAD's default and table join
(arm 5), WMMA_GEMM's table candidacy after the KL gate (arm 6).

## 5. Open questions

1. **The new kernel's first card execution.**  hip_prefill_wmma_gemm_parity on gfx1201 (arm 2) is
   gemm_wmma_gfx12_128x256's first run anywhere - off-card only the index arithmetic was checked
   (scratch/gfx12_tile_check.cpp).  If it fails on card, the failure's first-mismatch row / col / got / ref
   points at the mapping (the 128 x 256 ar / br / store indices are new; the lane layout itself is
   rdna_wmma.hpp's / qsa_select.cu's, already card-proven).
2. **SAGUARO_KQL's default on RDNA.**  Ships opt-in (0); arm 4's A/B decides whether it becomes 3 on
   gfx11 / gfx12 (the arch-rdna-kernels report's open question 3, still open).
3. **SAGUARO_GRID_PAD's default and table join.**  Arm 5 (or the batch's grid-pad row) decides; the batch's bar
   is "exact AND faster on our stack".
4. **WMMA_GEMM's table candidacy.**  Arm 6's KL gate decides; the switch joins no table until the KL gate clears
   it (the k order rounds differently than hipBLASLt's - the house rule keeps a rounding-changing switch out of
   the exact-only table until the card load and the KL gate clear it).
5. **The dense path on gfx11.**  The new large-tile kernel is gfx12-only; kernel_bk64 (the gfx11 large tile)
   serves the PF path (SAGUARO_PF_GEMM), not the dense path - the dense path on gfx11 still uses the 64 x 64 /
   16 x 16 tiles.  A gfx11 dense large-tile is a follow-up, not this plan (mortar is gfx1201).
6. **The plan's "WMMA off/on if kept"** - kept: step 2's verdict was fixable, the fix is ~135 lines (under the
   ~300 bar), implemented; arm 6 prices it.  The plan's alternative (delete the path) is not taken.

## 6. Run discipline

No GPU touched: no CUDA/HIP test binary built or run, no engine started, no nvidia-smi / rocm-smi (this host
has neither - no /opt/rocm).  No out-of-worktree path read, listed or written.  scratch/ under the worktree
only (the five check harnesses: hdr_check, hdr_check2, macro_check, kql_pick_check, gfx12_tile_check).
Named-path commits (git add per file, never -A); no attribution lines; no sub-agents; no questions asked.
Relative paths only, no cd, no git stash, no pkill -f / pgrep -f.  The branch's REPORT is force-added past the
shared info/exclude that names it (the house way); the PLAN file and ref/ stay untracked.