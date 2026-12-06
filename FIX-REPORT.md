# FIX-REPORT — bl46 ik2 AMD decode rows (review fixes)

Fixes for the **FIX-FIRST** verdict in `REVIEW-RESULT.md`, against `PLAN-bl46-ik2-amd-decode-rows.md`.
Reviewed range `52b91c6c8..11415ea67`; the fixes are three commits on top of `11415ea67`:

| commit | finding | files |
|---|---|---|
| `1bf1963de` | **C1** (critical) | `src/ik2/ik2_kernels.cu` |
| `b8f5a70d4` | **M1** (major, test quality) | `tests/ik2_rdna_iq_test.cu` |
| `d244821ac` | **M2 + N4** (major / nit) | `CMakeLists.txt`, `tests/ik2_rdna_iq_test.cu` |

The findings that need code — **C1**, **M1**, **M2** — are fixed. **M3** (also in the review's FIX-FIRST batch)
needs no code: the review calls it acceptable iff the manager runs card-batch arm C (listed below). **N1 / N2 /
N3** are nits with no cheap, correct, in-scope code change; each is dispositioned below. **N4** was the one nit
that was an actual defect and is fixed with M2.

No GPU was used: everything below was built or run host-only. The GPU tests are left to the manager and listed
at the end.

---

## C1 — `block_values` / `block_bytes` return 0 for the IQ types → `mv_row_bytes` divides by zero → SIGFPE

**FIXED — `1bf1963de`, `src/ik2/ik2_kernels.cu`.**

Restored the six IQ entries the table lost in merge `fa4a8ba20`, exactly as at `1b0946ef4` (the review's
recommended fix):

- `block_values`: `kIQ2_XXS, kIQ2_XS, kIQ3_S, kIQ2_S, kIQ1_S, kIQ1_M` → **256** (joined the existing 256 group).
- `block_bytes`: `kIQ2_XXS 66, kIQ2_XS 74, kIQ3_S 110, kIQ2_S 82, kIQ1_S 50, kIQ1_M 56`.

The values are ggml's block sizes for `QK_K = 256` (checked against `third_party/ggml/ggml-common.h`'s
`static_assert`s: `iq2_xxs` 66, `iq2_xs` 74, `iq3_s` 110, `iq2_s` 82, `iq1_s` 50, `iq1_m` 56) and they match the
port's own row assumption `Rq<kIQ1_S>::B = 50`, `Rq<kIQ2_XXS>::B = 66` (`src/ik2/ik2_rdna_iq.inc:59-60`) and
`ik2::x::row_bytes` (`src/ik2/ik2_exact.h:294-301`).

Why this is the right fix and safe:

- It is a **host-side table** compiled into both backends, so it needs no kernel change (the review: "a strict
  improvement for CUDA too — it un-breaks the `IqFast` and generic IQ paths"). With it, `mv_row_bytes`'s
  `K / block_values(type)` no longer divides by zero on any IQ launch: the new RDNA `rq_gu` / `rq_down`
  (`ik2_rdna_iq.inc:548,566,612`), the generic launchers (`ik2_kernels.cu:8680,8822,9803,9818`), the CUDA
  `IqFast` launches (`:8635,8656`), and the test's pool sizing.
- It only **adds** entries for types that previously returned 0. Every other type is untouched, so no previously
  working path changes. The same table feeds `ik2_main.cu`'s weight sizing and load guards (`tensor_bytes`,
  `load_mat`, the expert load — `ik2_main.cu:240,882,12421`); with the entries restored the IQ types are sized and
  accepted as at `1b0946ef4` instead of falling through to 0 and being refused ("not read here" / "not decoded
  here"). The SIGFPE itself was in `mv_row_bytes`'s division at the kernel launches above.

Verification (host-only): rebuilt `ik2_kernels` (CUDA sm_75) clean; `scratch/rq_bv_fixed.cpp` links the rebuilt
`libik2_kernels.a` and prints `block_values` / `block_bytes` / the `mv_row_bytes` expression for all six restored
types plus the ones that already had entries — all correct (e.g. `IQ1_S` `mv_row_bytes(4608) = 900 = 18*50`,
`IQ2_XXS` `= 1188 = 18*66`), exit 0. The full CUDA engine `saguaro-ik2` (whose `ik2_main.cu` carries the
`block_values` load guards) also rebuilt and linked clean.

---

## M1 — the only correctness check on the IQ path is nearly vacuous

**FIXED — `b8f5a70d4`, `tests/ik2_rdna_iq_test.cu` (the `else` smoke-check branch).**

The check filled `h[1]` with `0xEE` (each `uint16` becomes `0xEEEE`) and then counted `h_new[i] != 0` — so every
**unwritten** byte counted as "written non-zero", and the test passed even if the AMD kernels wrote nothing (the
printed count read 100% from the sentinel alone; only an all-zeros write failed).

Fix: compare against the sentinel instead. `0xEEEE` is unreachable as an `h` value — SwiGLU bounds
`|h| < gcap * ucap = 400`, while `0xEEEE` as FP16 is about `-7095` — so an entry still `0xEEEE` is one the kernels
did **not** write. `nw` now counts the entries actually written, the print says "wrote *nw* of *N* h (the rest
still the 0xEE fill)", and `bad += nw == 0` makes "wrote nothing" fail. (Partial coverage is now visible in the
honest count; a hard fail on it is not possible without a reference, which IQ lacks by design — same limit the
review's suggested fix has.)

Verification: the test compiles clean under the nvcc HIP frontend (`nvcc -DMAYA_USE_HIP -c`, exit 0), standard and
probe configs.

---

## M2 — the IQ dot probe is dead in every in-tree build, and broken when built

**FIXED — `d244821ac`, `CMakeLists.txt` + `tests/ik2_rdna_iq_test.cu`.**

Two parts, as the review recommended:

1. **Reachable build.** Added CMake option `IK2_RDNA_IQ_PROBE` (**OFF** by default). When ON (and HIP), it adds
   `RQ_PROBE=1` to `ik2_kernels` (which compiles `experts_rdna_iq_probe` from `ik2_rdna_iq.inc`) and to
   `ik2_rdna_iq_test` (which compiles the test's probe block). The standard build and the ctest-registered test are
   byte-for-byte unchanged (option OFF; the probe only runs under `IK2_RQ_PROBE=1`). The test header now names the
   option. So a `-DRQ_PROBE=1` build is producible in-tree: `cmake -DIK2_RDNA_IQ_PROBE=ON`, then run with
   `IK2_RQ_PROBE=1`.

2. **Not broken for IQ.** `probe_rows` now treats "the generic reference is zero for these types" as expected: for a
   type with no generic case (`generic_rows(ty)` false — IQ1_S / IQ2_XXS on this tree) it returns `0` (no failure)
   and says so in the print, while still printing the new kernels' dots; NVFP4 / Q8_0 keep the exact bit-compare
   (`return gen ? d : 0`). This is the review's "skip the dot count for IQ" option. (C1 is what stops
   `experts_rdna_iq_probe`'s own `mv_row_bytes` from trapping first.)

Why not the stronger "compare against an `Rq`-based reference": there is no in-tree generic/host decode for IQ1_S /
IQ2_XXS on this tree (`decode_value` has no case; the generic rows are zeros by the port's own premise), and
re-deriving one (e.g. an `ik2::x`-based host reference with a tolerance) is a new, unverifiable-here check well
outside a review-fix. The review offers "skip the dot count" as an acceptable alternative, and that is what is
implemented. Noted as a possible future enhancement, not done.

Verification: CMake reconfigures clean and registers `IK2_RDNA_IQ_PROBE:BOOL=OFF`; the test compiles clean with
`-DRQ_PROBE=1` (exit 0). The **library** side of a probe build (`ik2_kernels.cu` with `MAYA_USE_HIP -DRQ_PROBE=1`)
cannot be compiled on this host — it has no ROCm/hipcc, and the pre-existing HIP-emulation code
(`ik2_kernels.cu:209/212` `__builtin_bit_cast` on `std::float16_t`, `ik2_rdna.inc:356` `gcnArchName`) needs the real
HIP toolchain. Those errors are pre-existing, unrelated to the probe or to any change here; the probe function
itself (`ik2_rdna_iq.inc:574-620`) is untouched by this fix. The manager's HIP build is the place a probe build is
compiled and run (listed below).

---

## M3 — step 3 (`q8_f16_cols`, drafter Q8_0) has no test coverage in the tree

**NO CODE CHANGE.** The review is explicit this is "acceptable **iff** the manager runs arm C" and only asks that
it "is not assumed covered by `ik2_rdna_iq_test`" (it is not — that test never calls the drafter gemm). The only
verification is the engine-level card-batch arm C (`SAGUARO_IK2_DRAFT_Q8COLS=1` vs `0`), which is a GPU run left to
the manager (listed below). Adding a new drafter-gemm test would be new test surface, not a review fix.

---

## N1 — the Mini set exercises the new kernels only for all-NVFP4 combos

**NO CODE CHANGE — coverage observation, no recommended fix.** `rq_type(kQ8_0)` is false, so any Mini combo with
Q8_0 in gate/up (or down) falls back to the generic kernels on **both** sides and is trivially bit-identical — a
valid no-regression check, not a wrong one. Only the all-NVFP4 combo exercises `rq_gu` / `rq_down` on the Mini set;
the IQ set exercises them via the M1 smoke check. The test's behaviour is correct; the "every pairing" printout
lists the type combos run, which is accurate about what is *run*. Making the printout distinguish "exercised the RDNA
kernel" from "fell back to generic" would mean inferring internal kernel dispatch from the test — new logic, not a
review fix, and not requested. Dispositioned here so the coverage limit is on the record.

---

## N2 — IQ1_S deviates from the CUDA `IqFast` reference in the last ulp

**NO CODE CHANGE — documented, acceptable deviation.** The port's `rq_d4f` rounds `w[1]*x.y` first where `IqFast`'s
`iqf_dot4_1` rounds `w[0]*x.x` first; the docs state the AMD kernels are "not CUDA's bits", and IQ2_XXS is
bit-identical to `IqFast` (review VERIFIED CLEAN #7). Changing `rq_d4f` to match `IqFast`'s order would alter
arithmetic the port verified and re-open its bit-compare story — out of scope for a review fix and risky without a
card. (With M2's probe now reachable, an exact IQ dot comparison is available to the manager on a card if it is ever
wanted; see the probe build below.) Noted, not changed.

---

## N3 — `rq_on()` lazy init uses a plain global rather than the function-local-static idiom

**NO CODE CHANGE — the review says "No action required."** `int g_rq_on = -1` (`ik2_rdna_iq.inc:515`) is mutated by
`experts_rdna_iq_set` (`:535`), which the requirement (the test toggles RDNA on/off; the engine sets it once at
startup) justifies deviating from the nearby `static const` idiom. The potential data race is benign and does not
occur: the test is single-threaded and the engine initialises once. The `MAYA_HIP_WAVE64` guard (`:517-518`)
correctly excludes wave64. Noted for completeness; no change.

---

## N4 — the probe's h-diagnostic counts generic zeros as differences

**FIXED — `d244821ac`, with M2.** Same root cause as M2: for IQ the probe's generic reference is zero, so the
"dots 2F of 2F differ" read as a failure when it is the known-missing generic case. `probe_rows` now prints
"(this type has no generic case - its reference is zero)" for those types and does not fail on them. (The `dho`
h-diagnostic is 0 for IQ anyway — both the probe's generic h and the real generic h are the SwiGLU of zero dots —
so it never read as a failure there.)

---

## Verification performed (CPU-only — no GPU, no CUDA/HIP test binary run)

- **C1**: rebuilt `ik2_kernels` (CUDA sm_75, `scratch/build-cuda75`) — clean (only the pre-existing `#177-D`
  unused warnings). Host-only proof `scratch/rq_bv_fixed` (links the rebuilt `libik2_kernels.a`, pure arithmetic):
  all six restored IQ types + NVFP4 / Q8_0 / IQ3_XXS / IQ4_XS correct, exit 0.
- **CUDA engine**: `saguaro-ik2` (full target; `ik2_main.cu` carries the `block_values` load guards) rebuilt and
  linked clean — 0 errors, only the 6 pre-existing `#177-D` warnings. Confirms the shared-table change does not
  break the CUDA sm_75 build.
- **M1 / M2**: `tests/ik2_rdna_iq_test.cu` compiles clean under the nvcc HIP frontend
  (`nvcc -DMAYA_USE_HIP -c`), both standard and `-DRQ_PROBE=1` — exit 0.
- **CMake**: `cmake scratch/build-cuda75` reconfigures clean (exit 0) and registers `IK2_RDNA_IQ_PROBE:BOOL=OFF`;
  the default build is unaffected.
- The full-library `MAYA_USE_HIP -DRQ_PROBE=1` compile is **not** possible on this host (no ROCm/hipcc; the
  pre-existing HIP-emulation code needs the real toolchain) — left to the manager's HIP build.

`scratch/` artefacts (`rq_bv_fixed.cpp` / `rq_bv_fixed`, `rq_test_final_std.o`, `rq_test_final_probe.o`,
`build_saguaro_ik2.log`, `rq_lib_probe_synchk.err`) are untracked (scratch is gitignored); none are committed.

---

## GPU tests left to the manager (none runnable here — no ROCm on this host)

All of these were blocked by C1/M1/M2 and are now unblocked by the fixes above.

1. **`ctest -R '^ik2_rdna_iq_test$'`** (HIP build) — was a SIGFPE crash on its first set (C1). Now: the Mini-set
   combos bit-compare against the generic kernels — the all-NVFP4 combo is the real check of the new kernels, the
   Q8_0 combos fall back to generic and are trivially identical (N1); the Small set is the M1 coverage smoke check
   (now meaningful). Expect pass.
2. **`ik2_kernels_test`** — carries the same `block_values` division at `tests/ik2_kernels_test.cu:2851`
   (pool sizing over `{... IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M}`); its IQ coverage crashed until C1. Now unblocked.
3. **Probe build** (M2): configure the HIP build with `-DIK2_RDNA_IQ_PROBE=ON`, build `ik2_rdna_iq_test`, run with
   `IK2_RQ_PROBE=1`. For NVFP4 / Q8_0 it is the exact dot bit-compare; for IQ1_S / IQ2_XXS it prints the new
   kernels' dots and does not fail (no generic reference). This is also the tool that would surface any IQ1_S
   last-ulp deviation (N2) on a card.
4. **Card-batch arms** (REPORT-bl46-ik2-amd-decode-rows.md:153): arms A and B on Inkling 2 Small were unrunnable
   until C1 (both trapped in `mv_row_bytes` regardless of `SAGUARO_IK2_RDNA_IQ`); now runnable. **Arm C**
   (`SAGUARO_IK2_DRAFT_Q8COLS=1` vs `0`) is the only verification of step 3 / M3.