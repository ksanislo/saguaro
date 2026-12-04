# FIX-REPORT — S4/P40 read path: REVIEW-RESULT.md findings -> fixes (`38c747951..3f9c87463`)

Every FIX-FIRST finding fixed; the two cheap nits fixed; nit 7 left standing on purpose (below). Four commits,
each with its own re-run of the CPU test; the fifth (this file) adds it past the shared `FIX-REPORT.md` exclude
with `-f`, the house way as with the S4 report. Nothing GPU was touched: no CUDA toolkit on this box, so the
`.cu` compiles stay the manager's — the card list is at the bottom, expanded for what changed.

## High-1 — Q5_K block size 208 -> 176. FIXED (commit 513dc21b0)

`block_q5_K` is 4+12+32+128 = 176 (ggml-common.h's own static_assert, dequant.hpp, dequant_bf16.cu's
`case 13: 176`); the kernel's row stride (`blk_bytes`) and per-iteration step (`KB`) said 208. Now:

- `dp4a_mmq.hpp`: the per-kind block bytes live ONCE as `constexpr int block_bytes(int kind)` with its field-sum
  comment; the `block_qk` doc's "Q5_K {...,qh[32],qs} 208 B" now reads 176 B and points at the table.
- `dp4a_mmq.cu`: the local 208-switch is gone — `row_bytes` and the kernel's `KB` call `block_bytes(KIND)`; and
  the CUDA branch gained `#define GGML_COMMON_DECL/IMPL_CUDA` + `#include "ggml-common.h"` (iq_kernels.cu's
  pattern) with five `static_assert(sizeof(block_q*_K) == block_bytes(KIND_*))` — the compile-time catch the
  review asked for. The HIP stub branch is untouched.
- `dp4a_tile_parity.cpp`: `kBlkBytes` derives from `dk::block_bytes` (it carried the same 208 and masked the
  bug); `random_block` now fills exactly the block's own bytes, so no random region past 176 exists to hide in.

Verifying without a CUDA toolkit: a host twin of the five asserts (`scratch/dp4a_sizes_check.cpp`, the CPP
decl/impl path against `engines/qfn/third_party/ggml/ggml-common.h`) compiles and holds — Q5_K 176. The manager
confirms the same asserts fire (or not) inside the real nvcc compile.

## High-2 — Q8_0 dispatches to `block_q8`. FIXED (commit b6d0a9c7e)

The kernel sent every kind to `block_qk`, which has no Q8_0 branch: a Q8_0 block took the Q4_K walk (blk+143 of a
34-byte block; with NB=1, activation reads to `aqs + 7*36 + 31` — up to 247 B past the staged row), and
`block_q8` was dead code. The dispatch now lives ONCE in the header as `block_walk(kind, ...)` — Q8_0 to
`block_q8`, the rest to `block_qk` — the tile kernel calls it, and the parity test's `walk_block` calls THAT
instead of keeping its own correct copy. A kernel and the test can no longer disagree about which walk a kind
takes, which is exactly how the review's test stayed green over the broken kernel.

## Medium-3 — why the test missed both, and the hardening. FIXED (inside the two commits above)

Sized in one place (`dp4a_mmq.hpp`, the header the test includes); the kernel's `KB`/`row_bytes`, the test's
`kBlkBytes` and the bench's size line all derive from it; the kernel's dispatch and the test's walk share
`block_walk`; the `.cu` asserts the sizes against the ggml structs. Stated honestly about the residual: the CPU
test pins the header's arithmetic and the dispatch, and the compile-time assert pins the sizes — the kernel's
own pointer walks are only truly watched by the card run, which stays on the manager's list (item 2).

## Medium-4 — `q81_block` divided by a double `amax/127` against its own FP32-`d32` contract. FIXED (commit fc81ea18a)

Picked the stated rule — it is the engine's own (quantize_act.cu rules 1-2, quantize_act_dev.cuh's `q8_0` block):
the codes divide **the FP32 `d32 = amax/127.0f`** in double, round half to even, clamped to [-128, 127] (the
clamp is the rule's own; amax bounds it unreachable against FP32 rounding of d32, but the engine wears it and so
does this). Comment, code and the parity reference (`ref_q81`) now state and implement the same rule — the test
still transcribes it independently (its own amax scan, floor/frac `rne`, no `nearbyint`). Note for the card
verdict: codes quantizing within 2^-24-relative of a .5 tie can differ from the pre-fix path, so run `kl.py`
against this build.

## Nits

5. **Bench strides. FIXED** (commit 3f9c87463). A K-quant weight block advances the activation by
   `blk_values/QK_G1 = 8` q8_1 blocks, not 1; the 208 in its size line is gone (`block_bytes`); the walk goes
   through `block_walk`, so the bench mirrors the kernel's dispatch too. Rebuilt and run: warning-clean,
   Q4_K 126.2 / Q5_K 122.9 / Q6_K 129.4 / Q5_1 115.4 / Q8_0 220.2 M int8-MAC/s at 1536x2048x8 (still the scalar
   host floor; the GB/s lines now count 176 for Q5_K).
6. **"ONE nibble per byte". FIXED** (same commit). The sentence now says each byte carries one nibble from EACH
   of the two 32-value groups (low nibble the even group, high the odd), which is what the walk does.
7. **The q8_1 `s` half is written, never read. NOT CHANGED, deliberately.** The review itself grades it "fine":
   the 36-byte row IS a ggml `block_q8_1`, and byte-fidelity to the format is the point of storing it (the stage
   copies whole blocks word-wise; llama.cpp's q8_1 readers take `s`). Dropping `s` would buy 2 bytes a block and
   make the rows non-ggml for no arithmetic gain.

## Ran here (CPU-only, one at a time; scratch binaries under ./scratch/)

- static-assert twin of the new `.cu` asserts (g++ -std=c++17): compiles, holds (Q5_K 176 = `sizeof(block_q5_K)`).
- `dp4a_tile_parity` (g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off): OK after each of the four fix commits.
- `dp4a_tile_bench`: warning-clean; numbers above.
- `tools/check_pre75.py`: clean, 168 sources. — `tools/audit_sm61_half.py`: clean, 77 sources, 5 recorded sites.
- `tools/test_settings_doc.py`: 5 OK.
- NOT run: the `.cu` `-c` compiles (no CUDA toolkit on this box) and anything needing a card.
- `serve/qfn_engine.py` / `engines/qfn/serve/server.py`: untouched by all four commits — no re-extraction owed.

## Left for the manager (GPU — unchanged list, sharpened)

1. The sm_61 build (CUDA ≤ 12.x): the new `ggml-common.h` include and the five `static_assert`s must now pass
   the real nvcc compile (they hold on the host twin); `dp4a_tile_parity` under ctest.
2. Engine run on the P40 with `SAGUARO_MMQ_DP4A=1`: once-INFO line, solo/parallel prompt reads, speed A/B vs the
   FP16 path (beat 631 tok/s, ref/SURVEY-single-card-20261203.md) — on a Q4_K **and a Q5_K** pack (High-1's path)
   and with a Q8_0 drafter present (High-2's path), plus a watch for IMA in compute-sanitizer on the last rows.
3. `tools/qfn/kl.py` verdict **against this build** (Medium-4 can flip codes at near-tie values); only then
   `p40_sweep.sh` / `nv_defaults.cpp` and the SETTINGS/DIVERGENCE flip from opt-in to live.
4. The HIP branch: the stub TU must link (qfn-hip-compile job).
