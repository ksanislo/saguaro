# S4 report — P40 (sm_61): QFN's prompt read (plan `PLAN-s4-p40-read-path.md`, role coder)

Branch `saguaro/q1-s4-p40-read-path`. Commits: `1d4a655c7` (step 1), `9944a8562` (step 2), `6363acd4f` (step 2
docs), this report. Everything below ran CPU-only; no GPU was touched and no path outside the worktree.

## Step 1 — the sm_61 audit (done, `1d4a655c7`)

`tools/audit_sm61_half.py` (the harness: `check_pre75.py`'s machinery over the QFN targets' CMake closure read as
`__CUDA_ARCH__=610` with `SAGUARO_PRE75_BUILD`, plus the half-arithmetic classes its table does not hold). Result:
ZERO half/half2 arithmetic runs on a P40 — the 5 compiled sites (iq_kernels.cu `w2_dq_iq4_nl`'s `__hmul2`,
qsa_prompt_attn.cu `i8x2_to_h2`'s `__hsub2`) are all in bodies the sm_61 pass compiles empty or host-gates off; no
cublasHgemm / `CUBLAS_COMPUTE_16F` anywhere (the dense F16 GEMMs are FP32 compute with halves as storage). So step
1b (per-kernel FP32 fixes) is a no-op: the P40's prompt read is compute-bound on the FP16-dequant + FP32-GEMM
EXPERT path, which is what step 2 replaces.

## Step 2 — the int8 dp4a tile path (done, `9944a8562` + docs `6363acd4f`)

* `engines/qfn/include/strata/kernels/dp4a_mmq.hpp` — the arithmetic the kernel and the CPU test share (host and
  device): the q8_1 activation block (the engine's rule — amax/127 in FP32, codes by dividing in double with
  round-half-to-even, fp16 `d`, `s` the dequantized sum) and the block walks for Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0.
  The value-to-byte orders are transcribed from `include/strata/artifact/dequant.hpp` (the dequantizer that loads
  the model), NOT the naive nibble interleave: the K-quants pack two 32-value groups into 32 bytes one-nibble-per-
  byte, Q5_K's 5th bit lives at bit g of byte v%32, Q6_K strides its halves with `d` LAST, Q5_1's bit plane is not
  interleaved. The combine: `acc = fmaf(da*(d*sc), i32, acc); acc = fmaf(-(da*(dmin*m)), sa, acc)` — the activation
  block's fp16 d folded into the group scales, explicit fmaf everywhere.
* `engines/qfn/src/kernels/cuda/dp4a_mmq.cu` — quantize/scatter to 36-byte q8_1 rows (same scatter contract as
  upstream's `quantize_scatter_mmq_q8_1_cuda`) and the tile GEMM: 64 weight rows × 32 tokens a block, the token's
  q8_1 blocks for the iteration staged in shared once for all rows (32-bit word copies — a 36-byte block is not
  16-byte aligned once row-blocked), one lane per token, 8 rows a warp, `__dp4a` int32 chains. `active()` =
  `SAGUARO_MMQ_DP4A=1` AND every visible CUDA card is cc 6.x, logged once when taken. Wired into
  `moe_mmq.cu`'s `supported` / `fits` / `quantize` / `quantize_scatter` / `Context::run` behind `active()`; the HIP
  build compiles stubs (`active()` false) so the same source links there. `dp4a.hpp`: `strata_spin_pause` guarded
  behind the CUDA/HIP compilers so the header is includable from a plain-C++ test.
* Exactness: NOT bit-identical to the FP16 path it replaces, nor to llama.cpp's MMQ — KL-bounded, opt-in, judged
  with `tools/qfn/kl.py`, never enters an exact arch-default table (plan step 3). Docs: `docs/SETTINGS.md` row,
  `docs/DIVERGENCE.md` entry-14 tail, CHANGELOG 1.2.9 draft bullet.
* What the CPU test caught, worth remembering: (a) the first header draft assumed Q4_K/Q5_K interleave nibbles per
  byte and Q6_K packs per-pair — both wrong against the GGUF; the fix was to transcribe `dequant.hpp`; (b) a
  "spread 4 bits into 4 bytes" written as `(q & 0xF) * 0x01010101 & 0x01010101` broadcasts only bit 0 — llama.cpp's
  own form is the explicit shift terms, now what `qh_word4` is.

## Step 3 within this scope (done) — switches, CPU tests, CPU-shape bench

* Switch: `SAGUARO_MMQ_DP4A=1` (env, off by default). Bench tool for CPU-side shapes:
  `engines/qfn/src/kernels/dp4a_tile_bench.cpp` (EXCLUDE_FROM_ALL; reports the block-walk structure cost — the
  host `dot4` byte-wise reference, a floor not the device rate). CPU test: `dp4a_tile_parity` registered in the
  engine's CTest with `-ffp-contract=off`.
* NOT done (and cannot be here, "No GPUs"): the sm_61 defaults-table entry — the plan gates it "once
  card-tested", and `tools/card_tests/p40_sweep.sh` is the sweep the plan says is filling `nv_defaults.cpp`.

## Ran here, one at a time

* `dp4a_tile_parity` (g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off): OK — 20,000 q8_1 rows + the three
  adversarial cases (zero block, exact `.5`-boundary ties at d32 = 1.0, an fp16-SUBNORMAL amax/127), 4,000 random
  blocks × 5 kinds × (structure against `dequant.hpp` floats, contract against the scalar walk), 100,000
  scale/min bit-layout round trips.
* `dp4a_tile_bench` compiles warning-clean; 1536×2048×8 reports ~115–204 M MAC/s per type (scalar floor, as said).
* nvcc 13.1: `dp4a_mmq.cu` and the `moe_mmq.cu` wiring `-c` clean at sm_75 (this box's CUDA dropped sm_61 targets;
  the shared/device code is arch-agnostic and the sm_61 build belongs to the card box's older toolkit).
* `tools/check_pre75.py` clean — 168 sources (+1: the new .cu, no sm_70+ intrinsic);
  `tools/audit_sm61_half.py` clean — 77 sources (+1), the 5 half sites unchanged;
  `tools/test_settings_doc.py` 5 OK after the docs rows.
* NOT run here: a full engine configure/build (the pinned llama.cpp fetch + CUDA toolkit here cannot target
  sm_61), the ctest suite, and anything needing a card.

## Left for the manager / card box (builds first, on CUDA ≤ 12.x)

1. The sm_61 build; `dp4a_tile_parity` under ctest; engine run on the P40 with `SAGUARO_MMQ_DP4A=1` on a K-quant
   pack: the INFO line, solo/parallel prompt reads, and a speed A/B against the FP16 path (the survey's 631 tok/s
   is the number to beat, ref/SURVEY-single-card-20261203.md).
2. The `tools/qfn/kl.py` verdict for the switch (it changes the answers by construction).
3. If it passes: `p40_sweep.sh` / `nv_defaults.cpp` — and only then the SETTINGS/DIVERGENCE rows flip from
   "opt-in" to live.  4. The HIP branch: the stub TU must link (the qfn-hip-compile job covers the compile).

## Open questions (card/policy, deliberately unanswered here)

* `supported()` currently takes ALL five types when active, including the drafter's Q8_0 dense matrices — keeping
  those on the dp4a path changes the draft's bits too; one-line trim in `kind_of`/`supported` if the KL harness
  wants the switch scoped to routed experts only.
* The first-cut tile is 64×32 with two shared buffers; occupancy/latency tuning for 30×2048-thread Pascal (32-row
  tiles, deeper staging) needs card profiles, not guesses.
* `active()` is cc 6.x only; V100 (7.0, dp4a, no int8 MMA) is the same story class but out of this plan's scope.
