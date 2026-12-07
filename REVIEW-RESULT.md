# REVIEW-RESULT-bl37b-ik2-attn-window-on-bl23 - FIX-FIRST

**FIX-FIRST** - the switch's ON path reads q / r out of bounds for every window row past the first, so `SAGUARO_IK2_ATTN_ROWS=1` is unusable as committed and the parity test fails 5 of its 6 window cases on a P40. The bug is inherited byte-for-byte from bl37 (the port is faithful - I re-verified the byte-identity claims), but it is real, it is in this diff, and the card batch cannot run until it is fixed. Default-OFF behaviour is unchanged (verified below), so nothing else about the merge is blocked; the two-line addressing fix (plus one missing guard) is all that stands between this branch and the card A/B.

## Scope

The brief names `git diff 0c4602e87..HEAD`; that range carries the branch's fast-forward onto `saguaro/int-134b` (139 files of already-merged history - bl23's window kernels, bl33/bl52's serve changes and their `serve/qfn_engine.py` edits are other authors' work on `int-134b`, not this coder's). REPORT-bl37b documents the base move and the ff; the work under review is the three commits on `int-134b` (`33e11cb66..HEAD`: `56b90b12f` kernel, `e5cf44b4f` wiring, `16a6b3e8d` test + CMake, plus the report commit `5f36acee7`), 7 files +418/-3 and the REPORT itself. That is what I reviewed, line by line. `serve/qfn_engine.py` and `engines/` are untouched by the three commits (`git diff 33e11cb66..HEAD -- serve/ engines/` is empty), so the generated-file rule is not engaged.

## Findings

### 1. CRITICAL - the rows kernel addresses q / r's rows 128x (q) and d_rel x (r) too far for every row t >= 1

`src/ik2/ik2_pascal.cu:783-784` (in `attn_gqa_rows_kernel`):

```cpp
q4[t][h] = __ldg((const float4*) (q + ((size_t) t * q_ld + hh) * 128 + o));
rl[t][h] = lane < d_rel ? __ldg(r + ((size_t) t * r_ld + hh) * d_rel + lane) : 0.0f;
```

These read row t's head hh at float offset `(t*q_ld + hh)*128 = t*q_ld*128 + hh*128` (q) and `(t*r_ld + hh)*d_rel = t*r_ld*d_rel + hh*d_rel` (r). The convention every other party uses is the float stride - row t's head hh at `t*q_ld + hh*128` and `t*r_ld + hh*d_rel`:

- the block kernel at the same call site: `qp = q + (size_t) t * q_ld` then `qp + hh * 128` / `rp + hh * d_rel` - `src/ik2/ik2_pascal.cu:684,691-692`;
- the rows entry's own per-row fallback, in the same function that launches the rows kernel: `attn_decode_f16_at(q + (size_t) t * q_ld, r + (size_t) t * r_ld, ...)` - `src/ik2/ik2_kernels.cu:9351`;
- the declarations' docs: "q / r's rows at q_ld / r_ld floats' stride" - `src/ik2/ik2_kernels.cuh:512`, `src/ik2/ik2_pascal.cuh:71`;
- the engine wiring, which passes the fused row's float stride `q_ld = r_ld = gate_ld = N` to both kernels - `src/ik2/ik2_main.cu:7802,7907-7909`;
- the test's own layout and reference side: `q[(size_t) t * q_ld + i]`, `attn_decode_f16_at(dq + (size_t) t * q_ld, ...)` - `tests/ik2_attn_rows_test.cu:116,124-127,135-138`.

For R = 1 (t = 0 only) the two expressions coincide, so case 1 of the test would pass; for R >= 2 the reads land far outside the buffers - at the test's sizes (q_ld = 3200, r_ld = 400) row 1 is read at float 409600 / 6400 instead of 3200 / 400, against allocations of R*q_ld / R*r_ld floats - i.e. garbage values or an illegal-address abort (`check()` aborts on a launch error, `src/ik2/ik2_kernels.cu:55-61`). In the engine, a window of T >= 2 with the switch on reads q/r ~4 MB past `W.qkv` (q_ld = 8576: t=1 at float 1097728 against a T*N <= 68608-float buffer) - the verify window's attention is garbage, the drafted tokens' acceptance decisions are computed from it, and `ik2_attn_rows_test` fails its R >= 2 cases on the P40.

Inheritance, verified: the two lines are byte-identical to bl37's `0ff7e1c88` (`scratch/bl37_full.diff`'s kernel hunk; I regenerated step 1's added lines from `56b90b12f` and diffed them against `scratch/bl37_step1_added.txt` - identical). So this is not a port regression - it is bl37's own bug, faithfully carried, latent because neither bl37's nor this port's test ever ran on a card (bl37's REVIEW-RESULT does not exist in this repo's history, as the report says). The port's fidelity check ("bl37's arithmetic still matches on the new base") verified byte-identity, not the arithmetic's correctness - the bug is why that distinction matters.

Fix (two lines, then rebuild + the card batch): read `q + (size_t) t * q_ld + (size_t) hh * 128 + o` and `r + (size_t) t * r_ld + (size_t) hh * d_rel + lane`. Do not run the P40 A/B or `ik2_attn_rows_test` before the fix - the ON arm would measure garbage.

### 2. MINOR - `attn_split_rows_f16` lacks the `(q_ld & 3)` guard the block kernel carries

`src/ik2/ik2_pascal.cu:1040-1042` checks `Hkv <= 0 || H != 3 * Hkv || d_rel > 32 || R < 1 || R > 4 || P < 1 || ((q|kc|vc) & 15)`; `attn_split_f16_block` additionally checks `(q_ld & 3)` - `src/ik2/ik2_pascal.cu:1026`. The rows kernel's q load is a float4 at `t*q_ld + hh*128 + o` (after fix 1), so `q_ld % 4 == 0` is required for 16-byte alignment; the fused stride `N = 2*HD + 2*KD + HR` has `HR = H*d_rel`, which is not guaranteed a multiple of 4 for every model shape (e.g. H = 3, d_rel = 17). Today the guard is moot only because the buggy expression is always 128-float aligned - add `(q_ld & 3)` to the refusal with fix 1, so a refusal falls through to the block kernel as the design intends.

### 3. NIT - the report overstates where bl23's kernel "runs as ever"

REPORT-bl37b ("What the switch does", and the step-2 commit message) lists "H != 3 x Hkv, d_rel above 32, the alignments, the scratch too small" among the cases where `attn_split_f16_block` runs. Two corrections, both wording: `attn_split_f16_block` checks the same `H != 3 * Hkv` / `d_rel > 32` / alignment refusals (`src/ik2/ik2_pascal.cu:1025-1026`), so in those cases it is *called* as ever but then declines and the per-token loop runs (unchanged behaviour either way); and a too-small scratch (`T * c.H * P * 130 <= W.lg_cap`, `src/ik2/ik2_main.cu:7895`) skips the whole Pascal gate - both kernels - before either is reached. The essential claim holds: bl23's kernel is never replaced, and with the switch off or declining it is the path taken exactly as before.

### 4. INFO - switch-reading convention

`attn_rows_on()` (`src/ik2/ik2_pascal.cu:891-895`) reads its own switch with `getenv(...) && atoi(...) != 0` rather than the sibling `env_on()` helper. That is the right choice here - `env_on` defaults ON when unset (`src/ik2/ik2_pascal.cu:29`), and the plan wants `SAGUARO_IK2_ATTN_ROWS` default OFF - and the AND with `env_on("SAGUARO_IK2_PASCAL_ATTN")` plus `pascal_gpu()` mirrors `attn_on()`. Noting only that the two conventions now sit side by side; the test's `setenv` before the first pascal call (`tests/ik2_attn_rows_test.cu:154,161`) is compatible with the read-once static. The switch is in no doc or list (`docs/SETTINGS.md` carries only `_PASCAL_BLOCK`; `tools/test_repeatable_switches.py` scans `engines/qfn/src` only, so no CI check covers it) - consistent with the report's open question 4 and the plan, which does not ask for docs.

### 5. INFO - the test's non-Pascal arm is plumbing only (disclosed)

On a T4 (or any non-cc-6.x device) `attn_rows_on()` is false and both sides of the comparison are the per-row path, so the test passes trivially there - the test's header (`tests/ik2_attn_rows_test.cu:8-9`) and the report both say so, and the report positions the T4 run as the wiring's no-regression check. The three refusal checks (`tests/ik2_attn_rows_test.cu:174-194`) return before any launch and are safe on any GPU, as claimed. The test does really exercise the change where it matters (a Pascal card, the switch on) - which is precisely why finding 1 matters: it would have caught the bug on the P40, 5 cases of 6.

## What I checked and ran (CPU-only, no GPU touched)

- **The diff, line by line** (`33e11cb66..HEAD`): the kernel, its launcher and guards, the entry and its fallback, the wiring in `fast_block_launches`' ex path, the test, the CMake target. Arithmetic compared against `attn_gqa_kernel` (`src/ik2/ik2_pascal.cu:593-665`), `attn_gqa_block_kernel` (:671-746) and `attn_combine_kernel` (`src/ik2/ik2_kernels.cu:4973-4988`): the per-(row, head) online softmax, the `__shfl_xor_sync` butterfly, the `-INFINITY` guard, the cross-warp merge and the `[R][H][P][130]` partials / combine indexing (`(qi*H + h)*P*130`, `sink[qi*H + h]`, grid `(H, R)`) all match the per-row and block paths; the union-range split with the per-row `see[t]` filter honours each row's causal end and window, skips keys no row sees, and moves only the keys' order within a row's sums - the disclosed near-exactness. Shared memory fits the 48 KB static limit at every instantiation (R 4 never takes 8 warps: 8x12x128 floats plus the maxima would be over, and `<3, 4, 8>` is never instantiated - `src/ik2/ik2_pascal.cu:1046-1068`). The `T <= 4` gate, the shared prep, the `took` fall-through to `attn_split_f16_block` and the gate loop keep bl23's kernel as default and fallback, and the scratch gate covers the rows' partials (R = T).
- **Feature OFF unchanged**: the wiring's restructure (`bool took`, `src/ik2/ik2_main.cu:7906-7923`) runs the identical calls in the identical order with the switch off (`attn_rows_on()` false short-circuits before any new launch); `ik2_pascal.cu/.cuh`, `ik2_kernels.cu/.cuh` are additive (one new `#include <climits>`); `ik2_attn_rows_test` is a new target. Behaviour with the feature off is byte-identical in effect; only the source text of the one `if` changed.
- **Locks / threads / stdout**: no new locks, no nested acquires, no threads, no printf in library code (the test prints, single-threaded). `attn_rows_on()`'s read-once static is a C++11 magic static; `pascal_gpu()`'s per-device cache is the pre-existing pattern.
- **Fidelity claims re-verified, not taken**: step 1's added lines regenerated from `56b90b12f` and diffed against `scratch/bl37_step1_added.txt` - identical; the test's added lines against `scratch/bl37_test_hunk.diff` - identical save the trailing newline (as the report says); the CMake hunk against `scratch/bl37_cmake_hunk.diff` - identical; `attn_gqa_kernel`'s extracts `scratch/gqa_74.txt` vs `gqa_int.txt` - identical. Commits clean of Co-Authored-By / Claude-Session / Assisted-by lines; tree clean; no absolute paths, no secrets in the added lines (grep over the regenerated `+` lines: no match).
- **`tools/check_hip_compat.py`: rc 0** (re-run; logs `scratch/review_hip_compat.log`; its `<string>:1 SyntaxWarning` is the tool's own pre-existing `#if`-eval, rc unaffected). **`tools/check_pre75.py`: rc 0** (re-run, 181 Pascal-tier sources; `scratch/review_pre75.log`).
- **Builds current and clean**: `nice -n 19 ninja -C scratch/build-bl37b saguaro-ik2 ik2_kernels ik2_attn_rows_test` - rc 0, no warnings or errors in the rebuild log (`scratch/review_rebuild.log`); `nm` on the test binary confirms the rows path linked (`attn_rows_on`, `attn_split_rows_f16`, `attn_decode_rows_f16` defined; 35 `attn_gqa_rows_kernel` symbols - the R 1..4 instantiations). The binary was NOT run (a GPU's test).
- **The report's tolerance claim**: the per-row Pascal parity's bar is 1e-4 / 1e-5 (`tests/ik2_kernels_test.cu:3332`'s shape, and the f16 attention case at :3679's `expect(..., 1e-4, 1e-5)`), as REPORT-bl37b says.

## GPU tests left to the manager (after finding 1's fix - do not run the A/B before it)

1. **sm_61 compile** of `saguaro-ik2`, `ik2_kernels_test`, `ik2_attn_rows_test` with CUDA 12.x, `-DCMAKE_CUDA_ARCHITECTURES=61;75` (CUDA 13.1 refuses sm_61, as the report says; `check_pre75.py` rc 0 is the CPU-only stand-in).
2. **`ik2_attn_rows_test` on the P40** (`ctest -R ik2_attn_rows_test`; the test sets the switch itself): after the fix all six window cases should pass at 1e-4 / 1e-5 plus the three refusals; before the fix cases 2-6 fail (finding 1). On the T4 it is the plumbing / no-regression check (finding 5).
3. **`ik2_kernels_test` on the P40**: the library's suite against the changed `ik2_kernels` (additive here, but the run is the card's).
4. **The card A/B** (P40 + T4, Inkling-2-Mini with drafting on, `SAGUARO_IK2_ATTN_ROWS` off vs on): read + decode tok/s, exact tokens on a fixed prompt / seed, the 512-token KL (`tools/ik2/kl.py`) - as REPORT-bl37b specifies, with the T4 arm the identical-tokens safety check. The P40's decode tok/s is the number the rows kernel rests on; the exact tokens / KL decide whether the near-exactness is acceptable.

## Verdict

FIX-FIRST on finding 1 (two addressing lines at `src/ik2/ik2_pascal.cu:783-784`, plus finding 2's guard), rebuild, re-run the two checkers; then the card batch above. Everything else in the diff - the switch's shape, the fall-through, the OFF path, the test's design, the CMake target, the report's fidelity claims as far as they go - checks out. The report is honest about what it ran and what it owes the card; what it did not run (the parity test) is exactly what would have caught finding 1, which is the strongest reason to fix before the batch, not after.