# REVIEW-RESULT — S4/P40 read path (`3191ad33..8dd7fee5`) vs PLAN-s4-p40-read-path.md / REPORT-s4-p40-read-path.md

**MERGE-WITH-NITS.** Re-review after the fix round (`38c747951..8dd7fee5`): both FIX-FIRST wrong-results bugs are
fixed as prescribed and independently re-verified here (host twin of the new compile-time asserts holds:
q4_K 144 / q5_K 176 / q6_K 210 / q5_1 24 / q8_0 34); the exactness contract now agrees comment/code/reference on
the engine's own rule; the test's two blind spots are closed by construction. Nothing left blocks merging — the
switch is OFF by default, the OFF path is byte-identical, and every remaining item is either a card-box job on the
manager's list or an accepted nit. All CPU checks re-run here, one at a time; the `.cu`'s nvcc compile stays the
manager's (this box has no CUDA toolkit; the host twin of its asserts holds).

## Previous findings — status at HEAD (each re-checked file:line)

1. **High-1, Q5_K 208→176. FIXED (`513dc21b0`), verified.** The table lives once: `block_bytes`
   (`dp4a_mmq.hpp:64-67`); the kernel's `row_bytes`/`KB` derive from it (`dp4a_mmq.cu:58,129`); the CUDA branch
   pins all five entries against ggml's structs (`dp4a_mmq.cu:36-49`, the `GGML_COMMON_DECL/IMPL_CUDA` pattern of
   `iq_kernels.cu:19-20`); the test derives its sizes from the same table (`dp4a_tile_parity.cpp:44-48`) and
   `random_block` fills exactly the block's bytes (`:251-265`), so no padding region hides in. I reproduced the
   assert independently: host twin through `ggml-common.h`'s CPP decl/impl path (`GGML_COMMON_DECL_CUDA` needs
   `cuda_fp16.h`; same struct sizes — `ggml_half` uint16 vs half) compiles and holds; the walks' field offsets
   (`block_qk` `dp4a_mmq.hpp:256-265`: Q5_K qh 16, qs 48 — all reads inside 176; Q6_K `d` at 208/210; Q5_1 h 4,
   qs 8/24) sit inside the asserted sizes.
2. **High-2, Q8_0 dispatch. FIXED (`b6d0a9c7e`), verified.** One dispatch, in the header the kernel compiles:
   `block_walk` (`dp4a_mmq.hpp:277-280`) — Q8_0 to `block_q8` (`:269-271`, reads blk[2..33] of 34, aqs[0..35] of
   the staged 36 — no overrun at NB=1), rest to `block_qk`; the tile kernel calls it (`dp4a_mmq.cu:180`) and the
   test's `walk_block` calls THAT (`dp4a_tile_parity.cpp:206-208`) — kernel and test cannot disagree about the
   dispatch again, which was the blind spot.
3. **Medium-3, test blind spots. FIXED (inside the two commits), verified.** Shared size table + `.cu`
   static_asserts + shared `block_walk`, exactly the hardening asked for. Residual, stated honestly in
   FIX-REPORT: the CPU test pins the header's arithmetic and dispatch, the asserts pin the sizes — the kernel's
   own device pointer walks (staging rows, row strides on real tensors) are watched only by the card run; the
   manager list below names the pack types and compute-sanitizer for that.
4. **Medium-4, q81 contract drift. FIXED (`fc81ea18a`), verified.** Comment (`dp4a_mmq.hpp:17-20`), code
   (`:100-112`: divide the FP32 `d32f = amax/127.0f` in double, round-half-even, clamp [-128,127] —
   quantize_act_dev.cuh's rule) and the independent reference (`ref_q81` `dp4a_tile_parity.cpp:220-249`, own amax
   scan and floor/frac `rne`) now state one rule; the clamps are unreachable against FP32 rounding of d32 (|x| ≤
   amax bounds the quotient at 127·(1+2^-24)) but the engine's rule carries them. The `.5`-tie and subnormal-scale
   adversarial cases (`:294-309`) pin the tie-breaking. Card consequence noted correctly: run `kl.py` against
   THIS build (near-tie codes can differ from the pre-fix switch build — irrelevant for merge, the switch never
   shipped on).
5. **Nit, bench activation stride + sizes. FIXED (`3f9c87463`), verified.** `nab_w = blk_values/QK_G1`
   (`dp4a_tile_bench.cpp:82-83`): 8 q8_1 blocks per K-quant weight block, 1 for Q5_1/Q8_0; sizes from
   `block_bytes` (`:48`); dispatch through `block_walk` (`:91-93`). Re-ran: warning-clean; also clean under
   ASan+UBSan at the default shape.
6. **Nit, "ONE nibble per byte" wording. FIXED (same commit), verified** (`dp4a_mmq.hpp:124-126`: one nibble
   from EACH of the two groups per byte — matches `decode` in the test and the walk).
7. **Nit, q8_1 `s` written never read. NOT CHANGED, ACCEPTED.** The coder's argument stands (FIX-REPORT §Nit 7):
   the 36-byte row is ggml's `block_q8_1` and the stage copies whole blocks word-wise; 2 bytes bought by dropping
   `s` would break that fidelity for no arithmetic gain. Recorded, closed.

## Remaining nits (new in this round — none blocking)

8. `block_bytes` (`dp4a_mmq.hpp:64-67`) ends in a catch-all `: 34` — today `kind_of` admits only the five kinds
   and the `.cu` asserts all five, so an unmapped kind cannot reach it; but a sixth `Kind` added later would
   silently inherit Q8_0's 34 at the test/bench. A `kind == KIND_Q8_0 ? 34 : 0` (0 fails the asserts/builds
   loudly) would self-guard. Cosmetic.
9. The parity test's stack block (`dp4a_tile_parity.cpp:315`) is `blk[210]` with bytes past `kBlkBytes[kind]`
   uninitialized — verified no walk reads past the true block size (ASan run clean over 4,000×5 blocks), so this
   is hygiene only; zeroing or sizing per kind would make that self-evident. Cosmetic.

## Checked clean (brief's points, re-verified at HEAD)

- **Feature OFF ⇒ unchanged**: `moe_mmq.cu` byte-identical since `f0fd862b5` (fix round touched it not at all);
  every insertion still gated on `dp4a::active()`; with the env unset `active()` reads `getenv` and never touches
  the CUDA runtime (`dp4a_mmq.cu:256-272`); CMake unchanged since the first review (`dp4a_mmq.cu` in the CUDA
  and HIP-stub lists, `CMakeLists.txt:2081,2324`; parity under ctest `:1157-1160`, bench `EXCLUDE_FROM_ALL`
  `:1161`).
- **Locks / threads / stdout**: the fix round adds no lock, no thread, no stdout write (a header constexpr, a
  dispatch function, compile-time asserts, test/bench code); `active()`'s magic-static stderr line unchanged.
- **Generated file**: `serve/` and `engines/qfn/serve/` untouched across the whole `3191ad33..HEAD` diff (0
  files) — no re-extraction owed, no hand edit.
- **Paths / secrets**: no `/opt`, `/tmp`, `/data` or credential-shaped strings added anywhere in the diff (the
  only new env read is `SAGUARO_MMQ_DP4A`).
- **Docs**: `SAGUARO_MMQ_DP4A` row in `docs/SETTINGS.md`, DIVERGENCE entry-14 tail, CHANGELOG bullet — unchanged
  since `6363acd4f`, and `tools/test_settings_doc.py` green.

## Ran here (CPU-only, one at a time)

- Host twin of the five `.cu` asserts (g++, CPP decl/impl path): compiles, holds — 144/176/210/24/34.
- `dp4a_tile_parity` (g++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off): OK — again under
  `-fsanitize=address,undefined`: OK, no findings.
- `dp4a_tile_bench`: warning-clean, 67-194 M MAC/s at 1536×2048 (scalar floor, machine jitter vs the report's
  115-220); also OK under ASan+UBSan. Args are `--rows/--cols/--toks` (positional args are ignored — fine).
- `tools/check_pre75.py`: clean, 168 sources. — `tools/audit_sm61_half.py`: clean, 77 sources, 5 sites.
- `tools/test_settings_doc.py`: 5 OK.
- NOT run here: the nvcc `-c` compiles (no CUDA toolkit on this box) and anything needing a card.

## Left for the manager (GPU — deliberately not run here)

1. sm_61 build (CUDA ≤ 12.x): the new `ggml-common.h` include and five static_asserts must pass the real nvcc
   compile (host twin says they hold); `dp4a_tile_parity` under ctest.
2. P40 engine run with `SAGUARO_MMQ_DP4A=1`: once-INFO line, solo/parallel prompt reads, speed A/B vs the FP16
   path (beat 631 tok/s, ref/SURVEY-single-card-20261203.md) — on a Q4_K **and a Q5_K** pack (High-1's class)
   with a Q8_0 drafter present (High-2's class), plus compute-sanitizer over the last rows (residual of Medium-3).
3. `tools/qfn/kl.py` verdict against this build (Medium-4 changed near-tie codes); only then `p40_sweep.sh` /
   `nv_defaults.cpp` and the SETTINGS/DIVERGENCE flip from opt-in to live.
4. HIP branch: the stub TU must link (qfn-hip-compile job).
