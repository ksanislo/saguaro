# FIX-REPORT — nc-speed2-review-142 (fixing REVIEW-RESULT.md)

Fixes to `docs/research/NC-SPEED2-REVIEW-142.md` (and two lines of
`REPORT-nc-speed2-review-142.md`); one commit per fix, `git log` order below.
The review doc is 100 lines (the plan's cap), the report 10. Verdict unchanged:
**fix first** on F1 / F2 / F4.

## Findings

- **M1 (FIX-FIRST) — F3 was a false positive.** Fixed: F3 is withdrawn and
  restated as a one-paragraph "not a fault" note — the block kernel
  (`moe_gpu.cu:1267-1268`) has no tail guard, but `launch_stage`'s
  `a.w_row % 4 == 0` check (`:1318-1320`) excludes every `nb % 4 != 0` shape
  (`w_row = 17*nb`, `moe_types.hpp:92`, so the check is `nb % 4 == 0`); `in=800`
  is declined before the kernel is reached. "The tail guard or shape decline
  (F3)" removed from the default-on preconditions; `REPORT-...-142.md` line 4 and
  open question 3 corrected to match. Not done: the suggested comment at
  `moe_gpu.cu:1267` — the plan is read-only (no code change), and a code edit
  would put GPU code in this branch; the fragility note is recorded in the
  review instead.
- **M2 (FIX-FIRST) — citations that did not resolve.** Fixed: both
  `kernels/mm_il_table.hpp` citations now read
  `models/nemochonk/kernels/mm_il_table.hpp` (lines 19-20; the lines 152-160,
  59, 67, 73 were right), and `moe_read_device_test.cpp:18` became
  `models/nemochonk/tests/moe_read_device_test.cpp:21` (lat=768, ffn=4096).
- **M3 (FIX-FIRST) — F2 was incomplete.** Fixed: F2 now covers the second
  silent bypass of `NEMOCHONK_GV_STAGE=2` — the `:1321` arm also declines when
  `a.fuse` is set (fused decode path `:1776,1784,1808`, `fuse_quant_on()` in
  `nc_fuse.hpp:15-18,24`, `kFuseShmMax` at `:28`), so `NEMOCHONK_FUSE_QUANT=1`
  also runs the rows kernel silently. The fix (pin both switches off, or log
  the path taken) is stated to cover both; card-run item 1 and
  `REPORT-...-142.md` line 8 now pin `NEMOCHONK_FUSE_QUANT` off as well.
- **M4 (FIX-FIRST) — loosened assertion not flagged.** Fixed: the
  "Would each test fail without the change" section now records that the
  hopeless/tool-call block went from two per-run hard caps (`<= 8`, `<= 2` on
  base) to nine-run means (`draft_width_test.cpp:244-256`, `late <= 8 &&
  later <= 1.5` over `n = 300..308`), so a single bad run can pass (eight at 0,
  one at 13 satisfies `later`), and that the loosening is justified only if
  the gate's tool-call phase genuinely varies with `n`.
- **N1 (nit) — uncited 7% bound.** Fixed: Glimmer now cites
  `draft_width_test.cpp:226-233` (`CHECK(rate(0) > 0.93 * best)`, four texts,
  three machines) and notes the gate's bare steps and re-measure also land on
  the `gain > t.least` bound at `:300-301,315` (1.0 / 0.995).
- **N2 (nit) — overflow bound was the block kernel's only.** Fixed: the
  "Checked sound" math now gives both — block kernel 32 products of ≤ 127×12 →
  ≤ 48,768 (`d` reset per block, `:1271-1275`); rows kernel accumulates across
  blocks (`:1202,1222`), up to 128 products for `in=4096` → ≤ 195,072. No int32
  overflow either way.
- **N3 — F5 correct as described.** No action, as the review said.

## Builds, tests, GPU work

- No build and no test run by me. My commits touch only two `.md` files — no
  HIP part and no CUDA target — so no HIP syntax check and no CUDA build is
  required for these fixes. The plan names no test module, so none was run.
  The branch's GPU file `models/nemochonk/moe/moe_gpu.cu` was not changed by
  these fixes (it belongs to the branch's original five commits, re-checked
  sound in REVIEW-RESULT).
- Left to the manager (carried from REVIEW-RESULT, M3 pin added): CUDA build of
  `moe_gpu.cu` with `/usr/local/cuda-13.1/bin/nvcc` (≤ 6 jobs); HIP
  `-fsyntax-only` of `moe_gpu.cu` only at gfx1201 via
  `tools/hip_syntax_check.py` (not the 668-file sweep); an sm_61 compile;
  `moe_read_device_test` on T4 / P40 / RX 9070 XT with `NEMOCHONK_MMVQ_IL` and
  `NEMOCHONK_FUSE_QUANT` pinned off, stages 1 and 2; `speed_ab --stage` A/B on
  4×T4, 2×T4, P40 and RX 9070 XT with both pinned off (or the path taken
  logged); `draft_width_test` (CPU); the 1.4.0 soak with `NEMOCHONK_GV_STAGE=2`
  (logits/KL vs stage 1, one-chat decode ≥ 43-46 tok/s, Glimmer machines
  within the 7% bound at `draft_width_test.cpp:233`).
