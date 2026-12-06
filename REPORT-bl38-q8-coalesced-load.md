# bl38 - SAGUARO_HC_Q8 kernels: coalesced u32 loads of Q8_0 blocks

Role: coder. Base `1bf3eb873`, branch `saguaro/q1-bl38-q8-coalesced-load`. Plan: `./PLAN-bl38-q8-coalesced-load.md`
(untracked). Survey idea 7 (P100-kernels survey), re-implemented from scratch (their repo has no license).

**Outcome: built, not measured.** The loader and its engine integration are committed and build green on sm_75. No GPU
was run (mangonel has no card); the timing and the bitwise parity are the manager's on a P40 / T4. The switch
`SAGUARO_HC_Q8_COALESCED` defaults to **0** and stays that way until a card says otherwise.

## Step 1 - the gate: where is SAGUARO_HC_Q8 on?

The single decision point is `hc_q8_env()` in `engines/qfn/src/core/native_dense.cpp:49-89`:

- **Qwen4: always on, every card, no switch** (`native_dense.cpp:56`, `if (::strata::geo::kQwen4) return true;`). The
  GGUF's Q8_0 hyper-connection projections (`hc_*_up`, `hc_*_down_inject`, `output_hc_*`) and the GDN gates
  (`ssm_beta_alpha`) ARE the model's weights - the pack's BF16 copy rounds them (max |err| 0.0078 on UD-Q4_K_XL), so
  decode reads the Q8_0 rows. This is the path bl38 speeds up, and it is live on P40 / T4.
- **Flash-Next: opt-in / arch-auto.** `SAGUARO_HC_Q8=1` on anywhere; `0` (or any non-`auto` value) off; unset = on for
  HIP gfx12 (RDNA4, unless `SAGUARO_GFX12_DEFAULTS=0`) and gfx1151 (Strix Halo), **off on every CUDA card**
  (`native_dense.cpp:57-87`).

`SAGUARO_HC_Q8` is not set by `tools/qfn_fit.py`, `configs/`, or the nv defaults - it is a runtime env var plus the
arch auto above. `SAGUARO_HC_Q8_COALESCED` (the new switch) appears nowhere else yet.

**Gate passes:** the Q8 read runs on Qwen4 on every card (including the P40 / T4 targets) and on Flash-Next on HIP
gfx12 / gfx1151, so the coalesced loader is worth building. Not a "not worth it" stop.

## What changed (committed per step)

| step | commit | files |
|------|--------|-------|
| 2 | `3602875b1` | `engines/qfn/src/kernels/cuda/hc_q8_load_bench.cu` (new), `engines/qfn/CMakeLists.txt` (bench target) |
| 3 | `145f84d73` | `engines/qfn/src/kernels/cuda/q8_warp_load.cuh` (new), `engines/qfn/src/kernels/cuda/fused_gr.cu`, `engines/qfn/src/kernels/cuda/hc_q8_load_bench.cu` |
| 4 | `581e488ea` | `engines/qfn/src/kernels/cuda/hc_q8_load_bench.cu` (`--check` ssg fix) |

## The loader (`q8_warp_load.cuh`)

A Q8_0 block is 34 bytes (fp16 scale + 32 int8), so a block is never 4-byte aligned and the read's per-lane 2-byte
loads (`q8_ld16`) are misaligned by construction. The loader instead has a warp read **four consecutive blocks -
136 bytes = 34 aligned u32 words - from a 4-byte-aligned base**, and the lanes take their 4 codes and their block's
scale out of those words with `__shfl_sync`: every global read 4 bytes wide and aligned.

- `q8_warp_load4(base, lane, q, dbits)` - the full window. Lane `8*bl + sub` owns block `bl`'s values `4*sub..4*sub+3`.
  Lanes 0 and 1 also hold words 32 and 33 (the window's last 8 bytes); the scale word and the two code words are
  gathered by absolute-lane shuffle (`(34*bl)>>2`, `(34*bl+2+4*sub)>>2`, `+1`), with the odd/even-block half-swap.
- `q8_warp_load2(...)` - the 2-block tail window (68 bytes = 17 words) for the up kernel's last step when
  `LR / 32 % 4 == 2` (Flash-Next). Lanes 0..16 hold the words, 17..31 hold word 0 and discard.

**All 32 lanes must call both** - the shuffles are full-mask (`0xffffffff`) and a divergent branch around them is UB.
The outputs are byte for byte what `q8_ld16` reads (the words are the block's bytes; the shuffles only move them), and
the kernels' dot and sum order is untouched, so the read stays **bitwise**.

The bit work was checked on the CPU before any GPU run: `scratch/q8_loader_sim.cpp` (untracked) replicates both
loaders over 200000 random windows - **0 mismatches** for `q8_warp_load4` and `q8_warp_load2`.

## Engine integration (`fused_gr.cu`)

`gr_down_q8_kernel` and `gr_up_q8_kernel` (the UT = 8 Q8 read) grow a runtime-uniform `coal` branch in the weight-load
loop. The kernels cannot `getenv`, so `launch_q8_t` pushes `SAGUARO_HC_Q8_COALESCED` into the device symbol
`g_q8_coal` once (`q8_coal_init()`, `cudaMemcpyToSymbol` - the `s2_gemv_fast.cu` pattern; a namespaced `__device__`
symbol like `gemm.cu`'s `g_f16_nonfinite` and `ds4_kernels.cu`'s `g_widen_bad`, both of which ship on HIP). Each
kernel reads it as `const bool coal = q8_coalesced() && (warpSize == 32)`.

- **Down:** the window of four blocks at `4*s` (`Q8_KC % 128 == 0`, so the down read has no tail).
- **Up:** the window at `4*s`, or its two-block tail via `q8_warp_load2` when `4*s < LR/32` but `4*s+3 >= LR/32`
  (Flash-Next's last step); every lane loads and shuffles, the lanes past `LR` discard. `LR/32` blocks a row is even,
  so a tail window holds exactly two.
- **wave64 guard:** `warpSize == 32` keeps gfx906 (wave64) on the 2-byte path - the absolute-lane shuffles assume a
  32-lane warp. wave32 (gfx1100 / gfx1201) and CUDA take the coalesced path.
- **Alignment:** `static_assert(D % 64 == 0 && LR % 64 == 0)` - every 4-block window's base is then 4-byte aligned
  (the allocation is, and the row / chunk strides `(D/32)*34`, `(Q8_KC/32)*34`, `(LR/32)*34` and `136*s` are each a
  multiple of 4 exactly when D, Q8_KC, LR are multiples of 64; `Q8_KC % 128 == 0` comes from the existing assert).
  Holds at both shapes: Qwen4 N 2048 / LR 256 / D 8192 / Q8_KC 512; Flash-Next N 2560 / LR 320 / D 10240 / Q8_KC 640.

The bench (`hc_q8_load_bench.cu`) carries the same two kernels as copies (the engine's live in an anonymous namespace,
not linkable) with the loader as a `template <bool COAL>` parameter so each variant times on its own; it includes the
shared `q8_warp_load.cuh`, so the bit work is one source.

## Build results

- **sm_75 (T4): green.** `strata_kernels` + `hc_q8_load_bench` build clean on CUDA 13.1 (mangonel, `nice -n 19`,
  `-DCMAKE_CUDA_ARCHITECTURES=75`). The only warnings in the touched TU are pre-existing (`Q32_BLOCKS`, `TQ3`,
  `dot8v`, `qfuse_hc_local` - HIP-only symbols unused in the CUDA TU); none from bl38.
- **sm_61 (P40): does not build here.** CUDA 13.1's oldest architecture is sm_75 - `nvcc --list-gpu-arch` starts at
  `compute_75`, and a one-shot probe gives `nvcc fatal : Unsupported gpu architecture 'sm_61'`. `CMakeLists.txt:256-260`
  already says Pascal / Volta need a CUDA 12.x toolkit. **The P40 number must come from a CUDA 12.x host** (the manager
  builds `hc_q8_load_bench` there); mangonel cannot produce it.

## GPU tests for the manager (none run here)

1. **Bitwise parity - `hc_q8_load_bench --check`** (the plan's step 4). Compares `part`, `ssg` and `lo / rs / inject /
   mixed / R` bitwise between the old (`q8_ld16`) and new (`q8_warp_load4` / `q8_warp_load2`) loaders, at `apply` 0 and
   1, on random Q8_0 code bytes + finite fp16 scales and random R / bo / inj / w_norm, at both shapes and every T
   (1-8). Prints `bitwise equal` or `DIFFERS` per T and exits 1 on any mismatch. (Step 4 fixed a bug where `ssg` was
   compared against itself, so it had never been verified.)
2. **Timing - `hc_q8_load_bench`** (no `--check`). Prints, per shape and T: down old / new us (%), up old / new us (%),
   read old / new us (%). Best of 3 rounds, 20 warmup + `iters`. This is the P40 / T4 decision input.
3. **Engine-level parity - `fused_gr_bench`.** Runs the real `gr_down_q8_kernel` / `gr_up_q8_kernel` (through the
   `g_q8_coal` device symbol, not the bench copies) and prints an FNV-1a `hash` of the Q8 read's outputs
   (`fused_gr_bench.cpp:190,210`). Run it with `SAGUARO_HC_Q8_COALESCED=0` and `=1` on the same model: the Q8 hashes
   must be identical. This exercises the engine path the bench's copies stand in for.

Build on the card host: `cmake -S engines/qfn -B <dir> -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61;75 ...`
(on CUDA 12.x for the P40) then `cmake --build <dir> --target hc_q8_load_bench fused_gr_bench`.

## Scope

In scope: `gr_down_q8_kernel` / `gr_up_q8_kernel` at UT = 8 (the Q8 read the gate above runs). **Out of scope, left on
the 2-byte path:** the S26 fast kernels (`gr_down_q8_fast_kernel`, `gr_up_q8_fast_kernel`, `SAGUARO_TSUM`), the HIP
gfx12 `gr_up_q8_q32_kernel` (`SAGUARO_QFUSE_HC`), the K-quant up rows (UT 12 / 14), and the S26 q8_1 tail
(`gr_q8_tail`). The loader reads Q8_0 blocks; those paths read q8_1 / K-quant.

## Notes / open questions

- **Default stays 0.** Per the plan's card step: switch the default on only on the arch where it wins *and* the HC
  kernels are > 5 % of a decode token. The bench timings (tests 1-2 above) are the input to that call.
- **`docs/SETTINGS.md` deferred.** `SAGUARO_HC_Q8` is documented at `docs/SETTINGS.md:2529`; the new
  `SAGUARO_HC_Q8_COALESCED` is not added there yet - it is experimental (default 0, until measured). Add the row when
  the default is decided.
- **HIP not built here.** No HIP toolchain / card on mangonel. The code is guarded for it (`warpSize == 32`; both HIP
  compat layers provide `cudaMemcpyToSymbol` - `strata_hip.h:169`, maya `cuda_runtime.h:176` - and the namespaced
  `__device__` symbol follows shipping precedent). The HIP build / wave32 run is unverified on this host.
- **Bench vs engine switch.** The bench picks the loader with a compile-time `template <bool COAL>` (each variant times
  on its own); the engine uses one runtime-uniform branch (`g_q8_coal`) on its single launch path. Same loader source.