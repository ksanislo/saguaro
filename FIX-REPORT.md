# FIX-REPORT-bl37b-ik2-attn-window-on-bl23 - REVIEW-RESULT (FIX-FIRST) addressed

Review: `REVIEW-RESULT.md` over `33e11cb66..HEAD` (`56b90b12f` kernel, `e5cf44b4f` wiring, `16a6b3e8d` test + CMake,
`5f36acee7` report). Three fixes committed, one per finding; then rebuild and the two checkers re-run (CPU-only, no GPU
touched). The card batch below is unchanged from the review's list and stays with the manager - the A/B is now unblocked
(finding 1 was the blocker).

## Finding 1 - CRITICAL: rows kernel addressed q / r out of bounds for every row t >= 1 - FIXED

**Changed** (`src/ik2/ik2_pascal.cu`, `attn_gqa_rows_kernel`, the two load lines; commit `c884933b5`):

```cpp
- q4[t][h] = __ldg((const float4*) (q + ((size_t) t * q_ld + hh) * 128 + o));
- rl[t][h] = lane < d_rel ? __ldg(r + ((size_t) t * r_ld + hh) * d_rel + lane) : 0.0f;
+ q4[t][h] = __ldg((const float4*) (q + (size_t) t * q_ld + (size_t) hh * 128 + o));
+ rl[t][h] = lane < d_rel ? __ldg(r + (size_t) t * r_ld + (size_t) hh * d_rel + lane) : 0.0f;
```

Exactly the review's prescribed fix: row t's head hh now at `t*q_ld + hh*128` (q) and `t*r_ld + hh*d_rel` (r) floats -
the float-stride convention the block kernel at the same call site (`src/ik2/ik2_pascal.cu:684,691-692`), the rows
entry's own per-row fallback (`src/ik2/ik2_kernels.cu:9351`), the declarations' docs (`src/ik2/ik2_kernels.cuh:512`,
`src/ik2/ik2_pascal.cuh:71`), the engine wiring's `q_ld = r_ld = gate_ld = N` (`src/ik2/ik2_main.cu:7802,7907-7909`)
and the test's layout and reference side (`tests/ik2_attn_rows_test.cu:116,124-127,135-138`) all use. The old
expressions multiplied the whole row stride by 128 (q) / d_rel (r) - right only for R = 1 (t = 0, where they coincide),
for R >= 2 reading far outside the buffers.

No other occurrence of the pattern exists in the tree (grep over `src/` for the buggy shape: no match). The bug was
inherited byte-for-byte from bl37's `0ff7e1c88`; the fix deliberately breaks the byte-identity with bl37's diff - the
fidelity claim in REPORT-bl37b ("step 1's added lines are byte-identical to bl37's") now holds only for the pre-fix
state, and the review itself establishes byte-identity was the wrong bar (it verified the port, not the arithmetic).

**Default-OFF behaviour unchanged**: `attn_rows_on()` false short-circuits before any launch, so the OFF path never
reaches these lines; the ON path is what the card A/B measures.

## Finding 2 - MINOR: `attn_split_rows_f16` lacked the `(q_ld & 3)` guard - FIXED

**Changed** (`src/ik2/ik2_pascal.cu`, `attn_split_rows_f16`'s refusal; commit `51509251d`): added `|| (q_ld & 3)` to
the refusal, matching `attn_split_f16_block`'s guard (`src/ik2/ik2_pascal.cu:1026`). Required now that the q load is a
float4 at `t*q_ld + hh*128 + o` (16-byte alignment needs `q_ld % 4 == 0`; the fused stride `N = 2*HD + 2*KD + HR` has
`HR = H*d_rel`, not guaranteed a multiple of 4 for every shape, e.g. H = 3, d_rel = 17). On refusal the caller falls
through to `attn_split_f16_block`, as the design intends. No case changes today: the engine's `q_ld = N = 8576` and the
test's `q_ld = 3200` are both multiples of 4, and the test's three refusal checks (H != 3 x Hkv, R 5, d_rel 33) return
before any launch and are unaffected.

## Finding 3 - NIT: the report overstated where bl23's kernel "runs as ever" - FIXED (report); commit message left as history

**Changed** (`REPORT-bl37b-ik2-attn-window-on-bl23.md`, "What the switch does"; commit `99eeb734d`): the sentence no
longer lists `H != 3 x Hkv` / `d_rel` above 32 / the alignments / the scratch among the cases `attn_split_f16_block`
"runs unchanged". It now carries the review's two precisions: (1) the block kernel checks the same `H != 3 * Hkv` /
`d_rel > 32` / alignment refusals (`src/ik2/ik2_pascal.cu:1025-1026`), so in those cases it is *called* as ever but
then declines and the per-token loop runs (unchanged behaviour either way); (2) a too-small scratch
(`T * c.H * P * 130 <= W.lg_cap`, `src/ik2/ik2_main.cu:7895`) skips the whole Pascal gate - both kernels - before
either is reached. The essential claim is kept: bl23's kernel is never replaced, and with the switch off or declining it
is the path taken exactly as before.

**Not changed**: the same list in the step-2 commit message (`e5cf44b4f`). Rewording it would mean rewriting
already-reviewed history (the review cites those commit hashes, and the fix commits sit on top), so the correction lives
in the report and here instead. The review itself graded both "wording" only.

## Findings 4 and 5 - INFO: no change (nothing to fix)

- **4 (switch-reading convention)**: the review affirms `attn_rows_on()`'s own `getenv(...) && atoi(...) != 0` read is
  the right choice (`env_on` defaults ON when unset; the plan wants default OFF) and notes only that the two conventions
  now sit side by side. No change; the test's `setenv` before the first pascal call stays compatible with the
  read-once static. Docs: the review notes the switch is in no doc or list, consistent with the plan (which does not
  ask) and the report's open question 4 - left as is.
- **5 (the test's non-Pascal arm is plumbing only)**: disclosed in the test's header and the report; the review confirms
  the three refusal checks are safe on any GPU and the test exercises the change where it matters (a Pascal card, the
  switch on). No change.

## Verification run here (CPU-only; no GPU touched - no CUDA/HIP test binary, no engine, nothing that loads a card)

- **Rebuild**: `nice -n 19 ninja -C scratch/build-bl37b saguaro-ik2 ik2_kernels ik2_attn_rows_test` - rc 0,
  `scratch/fix_rebuild.log`. Only the changed file recompiled (`ik2_pascal.cu.o`) plus its dependents
  (`libik2_kernels.a`, `ik2_attn_rows_test`, `ik2_main.cu.o`, `saguaro-ik2`); no warnings from `ik2_pascal.cu` - the
  six `#177-D` unused-symbol warnings in `ik2_main.cu` (lines 229-7097: `g_apu`, `Shards::num`, `split_lane_asked/ok/
  order_lane`, `K`) are the pre-existing set REPORT-bl37b documents.
- **`tools/check_hip_compat.py`**: rc 0 (`scratch/fix_hip_compat.log`; the tool's own `<string>:1 SyntaxWarning` is its
  pre-existing `#if`-eval, rc unaffected).
- **`tools/check_pre75.py`**: rc 0, 181 Pascal-tier sources (`scratch/fix_pre75.log`).
- **Link sanity**: `nm` on the rebuilt `ik2_attn_rows_test` - `attn_rows_on`, `attn_split_rows_f16`,
  `attn_decode_rows_f16` defined and 35 `attn_gqa_rows_kernel` symbols (the R 1..4 instantiations), as in the review's
  rebuild. The binary was NOT run (a GPU's test).
- **Test modules**: none run - the only tests the change touches (`ik2_attn_rows_test`, `ik2_kernels_test`) are GPU
  tests; per the run rule they are left to the manager below.

## GPU tests left to the manager (the card batch - unchanged from the review, now unblocked)

1. **sm_61 compile** of `saguaro-ik2`, `ik2_kernels_test`, `ik2_attn_rows_test` with CUDA 12.x,
   `-DCMAKE_CUDA_ARCHITECTURES=61;75` (CUDA 13.1 refuses sm_61; `check_pre75.py` rc 0 is the CPU-only stand-in).
2. **`ik2_attn_rows_test` on the P40** (`ctest -R ik2_attn_rows_test`; the test sets the switch itself): after this
   fix all six window cases should pass at 1e-4 / 1e-5 plus the three refusals (before the fix cases 2-6 failed). On a
   T4 it is the plumbing / no-regression check.
3. **`ik2_kernels_test` on the P40**: the library's suite against the changed `ik2_kernels`.
4. **The card A/B** (P40 + T4, Inkling-2-Mini with drafting on, `SAGUARO_IK2_ATTN_ROWS` off vs on): read + decode
   tok/s, exact tokens on a fixed prompt / seed, the 512-token KL (`tools/ik2/kl.py`) - as REPORT-bl37b specifies, with
   the T4 arm the identical-tokens safety check. The P40's decode tok/s is the number the rows kernel rests on; the
   exact tokens / KL decide whether the near-exactness is acceptable.

## Commits

- `c884933b5` - finding 1: the rows kernel's q / r addressing (the two lines above).
- `51509251d` - finding 2: the `(q_ld & 3)` guard in `attn_split_rows_f16`.
- `99eeb734d` - finding 3: the report's wording on where bl23's kernel runs.
- (this report's commit follows.)

`serve/qfn_engine.py` and `engines/` untouched (the generated-file rule not engaged). No GPU run; all scratch output
under `scratch/`.