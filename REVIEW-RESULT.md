# REVIEW-RESULT — S4/P40 read path (`3191ad33..f0fd862b`) vs PLAN-s4-p40-read-path.md / REPORT-s4-p40-read-path.md

**FIX-FIRST.** Two wrong-results bugs sit in the opt-in device path (Q5_K stride, Q8_0 dispatch), both invisible
to the CPU test as written, and the whole point of merging is to run this path on a card. Everything else is
sound: the OFF path is byte-identical, the header math (Q4_K/Q5_K/Q6_K/Q5_1 byte orders, the q8_1 rule, the fmaf
combine) verifies against `dequant.hpp` and `ggml-common.h`, the generator contract is untouched, and all five
plan-named CPU checks reproduce the report's results.

## High — fix before the card run

1. **Q5_K block size is 208; `block_q5_K` is 176 bytes.** `dp4a_mmq.cu:43` (`blk_bytes` Q5_K → 208) and
   `dp4a_mmq.cu:120-121` (`KB` Q5_K → 208) drive both the per-row weight stride (`:171`) and the per-iteration
   block step (`:168`). ggml-common.h:344-356 (static_assert 2·half + 12 + 32 + 128 = **176**),
   `dequant.hpp:207-217` ("176-byte super-block") and the engine's own `dequant_bf16.cu:333`
   (`case 13: block_bytes = 176`) all agree on 176. With the switch on, every Q5_K expert product reads blocks at
   a 1.18× stride (garbage values) and over-reads ~18% past the end of the weight tensor (possible IMA on the last
   rows). The comment `dp4a_mmq.hpp:219` repeats the wrong figure ("Q5_K {...,qh[32],qs} 208 B" — its own field
   list sums to 176).
2. **Q8_0 is dispatched to `block_qk`, which has no Q8_0 branch.** The tile kernel calls `block_qk` for every kind
   (`dp4a_mmq.cu:172`); `block_qk` (`dp4a_mmq.hpp:221-249`) branches on Q5_1 and Q6_K only, so Q8_0 falls into the
   Q4_K walk: `dmin` from the int8 codes (`:239`), scales from the `qs` bytes, and a "qs" region read up to
   `blk+143` of a 34-byte block (`:240`, `sub_qk45` `:159-161`) — past the block, past the row, past the tensor on
   the last block. The activation side is worse: with NB=1 a staged row is 36 B, but the Q4_K path reads
   `aqs + 7*36 + 31` (`:247`) — up to 247 B past the end of the `stage` array (`dp4a_mmq.cu:122,125`) when
   buf=1. `block_q8` (`dp4a_mmq.hpp:252-254`) is never called from the kernel. Reachable: upstream `supported()`
   already takes Q8_0 (`moe_mmq.cu:416`, "the draft layer's dense matrices (E-9)"), the new short-circuit
   (`moe_mmq.cu:406-407,435-437`) and `Context::run` (`moe_mmq.cu:571`) route it straight in — the report's own
   open question says the drafter's Q8_0 matrices go through this path.

## Medium — why the CPU test missed both, and the exactness-contract drift

3. **`dp4a_tile_parity` cannot see either bug.** It exercises the header's block walks only: `walk_block` routes
   Q8_0 to `block_q8` (`dp4a_tile_parity.cpp:201-204`) while the kernel routes it to `block_qk`; and the test's
   own `kBlkBytes` carries the same wrong Q5_K size (`dp4a_tile_parity.cpp:43` — 208), with random bytes past
   176 that nothing reads. Fixing the kernel to 176 still passes the test unchanged. Suggested hardening: put the
   per-kind block bytes/size in `dp4a_mmq.hpp` (the header the test includes), derive the test's and the kernel's
   constants from it, and assert them against `ggml_type_size`/`sizeof(block_q*_K)`; a `static_assert` on the
   ggml structs in the `.cu` would have caught #1 at compile time.
4. **`q81_block` divides by a double `amax/127.0` while its own contract line says FP32 `d32`.** Header comment
   `dp4a_mmq.hpp:17-19` ("d32 = amax / 127 in FP32 … codes by DIVIDING in double", citing quantize_act.cu rule 2)
   and the rule it models (`quantize_act_dev.cuh:47-54`: FP32 `d32 = amax/127.0f`, divide in double by that FP32
   value, clamp to ±127/-128) vs the code (`dp4a_mmq.hpp:93-94`: `d32 = (double)amax / 127.0`, no clamp).
   Quotients differ by ≤2^-24, so codes can differ exactly at .5 ties; the parity reference
   (`dp4a_tile_parity.cpp:226`) copies the implementation, so the test pins the deviation instead of the stated
   rule. Self-consistent and KL-judged either way — pick one and make comment, code and reference agree.

## Nits

5. Bench feeds K-quant walks the wrong activation stride: `dp4a_tile_bench.cpp:92` advances `ax` by one 36-byte
   block per 256-value weight block (should be 8), and uses the 208 B Q5_K size (`:48`) for its GB/s line. It
   stays inside its buffer and its purpose is a structural floor, so cosmetic — but its per-type locality/GB/s
   numbers don't mirror the kernel.
6. `dp4a_mmq.hpp:108-113` "ONE nibble per byte": each byte of a Q4_K/Q5_K chunk holds two nibbles (one per
   group); the walk itself is right, the sentence is easy to misread.
7. The `s` half of the q8_1 block is written (`dp4a_mmq.hpp:101-103`) and never read by any walk — fine for
   block-format fidelity, just dead weight.

## Checked clean (each point of the brief)

- **Feature OFF ⇒ unchanged**: every insertion in `moe_mmq.cu` (`:406-407,435-437,536-539,548-551,571-594`) is
  gated on `dp4a::active()`; with the env unset `active()` only reads `getenv` and never touches the CUDA runtime
  (`dp4a_mmq.cu:248-264`); `dp4a.hpp:48-55` only hides a `__device__` helper from plain host compilers;
  CMake adds one never-launched TU to `strata_mmq` (CUDA list and HIP stub list, `CMakeLists.txt:2080,2322-2323`).
- **Locks / threads / stdout**: no new locks (so no nested acquire); `active()` is a magic-static initializer —
  thread-safe, evaluates once; its single log line goes to stderr once, the `pf_wmma` house pattern; no stdout
  writes anywhere in the diff.
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched by the diff — no
  regeneration owed, no hand edit.
- **Audit (step 1)**: `tools/audit_sm61_half.py` reuses `check_pre75.py`'s world correctly
  (`check_pre75.py:52,184,247,250,280` all exist), exits 1 on unknown/stale sites, and both KNOWN arguments
  check out by hand (`iq_kernels.cu:6278-6284` major<7 gate; `qsa_prompt_attn.cu:2367` cc<70 → false).
- **Kernel mechanics**: double-buffered staging is race-free (`__syncthreads` at loop top, uniform early returns
  before it, `dp4a_mmq.cu:163-174`); 32-bit word staging keeps 4-byte alignment (`pad512` ⇒ 576 B row stride);
  token-tile clamp `r = min(tok0+tok, col_high-1)` never reads out of the expert range; grid/tile cover and the
  `live` guard match upstream's bounds/ids contract; per-lane `acc` needs no reduction.
- **Q6_K mapping** (the fiddliest walk) verified group-by-group against `dequant.hpp:149-172` — scale index
  `sc[g]`, nibble class `(g%8)/2`, `ql` base `32*(c&1)+16*(g&1)` per half, `qh` base `16*(g&1)`, `d` at 208 — and
  independently confirmed by the parity test's structure check against `dequant.hpp`.
- **Paths / secrets**: no absolute paths outside the repo, no secrets; the diff's only new env read is
  `SAGUARO_MMQ_DP4A`.

## Ran here (CPU-only, one at a time, all reproducible from the report)

- `dp4a_tile_parity` (g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off): OK.
- `dp4a_tile_bench`: compiles warning-clean; 115-230 M MAC/s (scalar floor).
- `tools/check_pre75.py`: clean, 168 sources. — `tools/audit_sm61_half.py`: clean, 77 sources, 5 recorded sites.
- `tools/test_settings_doc.py`: 5 OK.
- NOT run here: the `.cu` `-c` compiles (no CUDA toolkit on this box; the coder's sm_75 check stands) and anything
  needing a card.

## Left for the manager (GPU — deliberately not run here)

1. The sm_61 build (CUDA ≤ 12.x) and `dp4a_tile_parity` under ctest — **after** fixing High-1/High-2 (Q5_K
   garbage and Q8_0 garbage/IMA would otherwise burn the card session).
2. Engine run on the P40 with `SAGUARO_MMQ_DP4A=1`: the once-INFO line, solo/parallel prompt reads, speed A/B
   vs the FP16 path (beat 631 tok/s, ref/SURVEY-single-card-20261203.md) — on a Q4_K **and a Q5_K** pack, and
   with a Q8_0 drafter present once High-2 is fixed.
3. The `tools/qfn/kl.py` verdict for the switch; only then `p40_sweep.sh` / `nv_defaults.cpp` and the
   SETTINGS/DIVERGENCE flip from opt-in to live.
4. The HIP branch: the stub TU must link (qfn-hip-compile job).
