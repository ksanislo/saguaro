# REPORT-port-hip-q4k-down — AMD: Q4_K down-projection in the fused MoE + gfx12 fused int8 down

Plan: PLAN-port-hip-q4k-down.md (up-strata-1209 top 10 #4; Strata PRs #8795 + #8791). Base saguaro/release/1.3.5
(v1.3.5), branch `saguaro/q1-port-hip-q4k-down`. REPORT ONLY beyond the port itself — no GPU run, no engine, no
nvidia-smi; the cards serve other work. The HIP build + the gfx1201 device compile and the on-card A/B are the
manager's (this host has no ROCm — see §5). MIT idea port from Strata, credited in NOTICE.md and the code commit body.

## 0. Scope, inputs, method

- **The ask** (plan): our RX 9070 XT (gfx1201) runs Qwen4 UD-Q4_K_XL — *find which down-projections fall back off the
  fused path today, port the Q4_K down + the gfx12 int8 fused down behind a switch (default off until the card A/B)*.
  Say whether output bits change. HIP build + syntax check on mortar for gfx1201 in a scratch build dir. CHANGELOG one
  line under 1.3.6.
- **Source of the idea**: `gh pr diff 8795/8791 -R Niko1221/Strata` (captured to `scratch/strata/pr8795.diff`,
  `pr8791.diff`; the plan's local clone at /data/llm/ref/strata-upstream was **not** read — outside the worktree) and
  `git show saguaro/q1-up-strata-1209:REPORT-up-strata-1209.md` (top 10 #4). No path outside the worktree was read.
- **Strata's two PRs** (both touch Strata's `engine/src/prefill/moe_fused_iq.cu`):
  - **#8795** "enable Q4_K down-projection in moe_fused_iq": adds `T_Q4_K` to the down coverage (`d_covered`,
    `h11p_takes_pair`) and the `experts_native` down dispatch, under the existing K-quant gate (`kq_on`) and
    `D_ROWS_K % 256 == 0`; adds a "Q4_K + Q4_K" test pair ("HIP q4_lite only; named with '+' so --only skips it on
    geometries where D_ROWS_K % 256 != 0").
  - **#8791** "HIP gfx12: opt-in fused int8 down for i-quant / IQ4_XS / Q4_K, `STRATA_PF_FUSED_IQD`": a new default-off
    gfx12-only switch; extends the kernel's `KQD256` (the down's 256-value-super-block walk) to the signed i-quants and
    IQ4_XS; covers those downs in `d_covered_on` (`… && d.w12 && D_ROWS_K % 256 == 0 && iqd_hip_requested()`); adds the
    `experts_native` down dispatch and extends `occ_d`.
- **Why a re-implementation, not a patch**: Strata's Qwen4 engine (`engine/src/q4lite/`) and the `moe_fused_iq.cu` its
  PRs patch have diverged from ours. Our `engines/qfn/src/prefill/moe_fused_iq.cu` ran 1559 lines before this port
  (Strata's ~4700) and had **no** `h11p_takes_pair`, **no** `iq_down_format`, **no** `KQD256`, and no Q5_K/Q6_K down in
  `d_covered` at all. So the port re-implements the idea in our file, adapted to our shape (the Q4_K down and the gfx12
  int8 fused down both land behind the one new switch, as #8791 does for gfx12).
- **Our tree's state** (what the report's #4 called the gap): the fused native MoE prompt path is
  `engines/qfn/src/prefill/moe_fused_iq.cu` (`native_supported` / `experts_native`); the gfx12 (RDNA4) WMMA kernel is
  `native_w11_kernel` (`STRATA_NAT_W12`, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`); the gfx12 prompt defaults
  are `strata/core/gfx12_platform_defaults.hpp`. Qwen4's geometry is `Shape<true>`: n_embd 2048, **n_ff 512**
  (`kernel_geo.hpp:17,24`), so the down's K (`D_ROWS_K = KG::kFF`) is 512 and `D_ROWS_K % 256 == 0`; Flash-Next's is
  `Shape<false>`, n_ff 640 (640 % 256 = 128 ≠ 0).

## 1. Analysis — which down-projections fall off the fused path on gfx12 today

A layer's experts use the fused path when `native_supported(gu_type, d_type)` is true; otherwise the expert falls back
to MMQ (gather + dequantize + the MMQ products / hipBLASLt). The **down** side is gated by `d_covered` /
`d_covered_on` (`moe_fused_iq.cu:1378,1388`). On gfx12 today:

| down type | covered on gfx12 today? | gate |
|---|---|---|
| Q2_0, IQ4_NL | **yes** (always) | base `d_covered` |
| Q5_1, Q8_0 | only with `SAGUARO_PF_FUSED_KQ=1` | `kq_on` — the "Aurora … **HIP gfx11 only**" K-quant opt-in (`:91`, `:1378`) |
| Q8_0 (also) | `SAGUARO_PF_F16=1` | gfx11-only (`d_covered_on`) |
| **Q4_K, Q5_K, Q6_K** | **no** | not in `d_covered` at all |
| **IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS** | **no** | not in `d_covered` at all |

So on gfx12 the down-projections that fall off the fused path are **every one except Q2_0 and IQ4_NL**: the K-quant
downs (Q4_K / Q5_K / Q6_K), the signed i-quant / IQ4_XS downs (IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS), and — unless
`SAGUARO_PF_FUSED_KQ` is set — the Q5_1 / Q8_0 downs too.

**For Qwen4 UD-Q4_K_XL specifically** (gate/up Q4_K, one layer Q5_K; down Q5_1, five layers Q8_0 — the file's own note
at `:91`): its Q5_1/Q8_0 down needs `kq_on`, the gfx11 "Aurora" path, so on gfx12 with the defaults the whole expert
leaves the fused path for MMQ. (Whether the Aurora Q4_K/Q5_K gate/up + Q5_1/Q8_0 down path is meant to engage on gfx12
— the predicates are HIP-wide but the comments call it "gfx11 only" — is for the manager's on-card A/B; §7 open
question 1.)

**The root cause for the new types** (why coverage alone was not enough): `native_w11_kernel` decoded Q4_K / Q5_K / the
i-quants for **gate/up** — their 256-value super-block walk (`GU256`: `unit = wrow + (s>>2)*BS`, `sub = 2*(s&3)+uj`) —
but its **down** instance had no 256-value-super-block addressing, only the 64-value (Q2_0) and 32-value
(IQ4_NL / Q5_1 / Q8_0) walks. A Q4_K / i-quant down therefore had no correct block addressing to walk with. That is
exactly the gap Strata's `KQD256` fills, and what this port adds.

## 2. What changed

**One code file: `engines/qfn/src/prefill/moe_fused_iq.cu`** (+44 −3). Plus `CHANGELOG.md` (one line under 1.3.6),
`NOTICE.md` (the Strata credit) and `tools/test_repeatable_switches.py` (the new switch's CI classification, below).
`serve/qfn_engine.py` untouched; no generated file; no CMake change (the file is already built for both shapes and for
HIP).

1. **`iq_down_format(int t)`** (`:119`) — the five signed i-quant formats (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S);
   IQ4_XS is the sixth down, named beside it at each use (as in #8791). `__host__ __device__ constexpr`, guarded
   `#if defined(__HIPCC__)` — every use is HIP-only, so the CUDA build never sees it (no unused function), matching the
   `sign_entries` / `signed8t` guards beside it.
2. **`KQD256`** (`:847`) in `native_w11_kernel` — `!GU && (WT == T_Q4_K || WT == T_IQ4_XS || iq_down_format(WT)) &&
   D_ROWS_K % 256 == 0`. Wired into the `unit` / `sub` addressing lambdas (`:884,:887`): a KQD256 **down** walks
   `unit = wrow + (s>>2)*BS`, `sub = 2*(s&3)+uj` — the same 256-value-super-block walk the gate/up instances already
   use (the down side of the CUDA kernel's `GU256`). The existing downs (Q2_0, Q5_1, Q8_0, IQ4_NL) keep `KQD256=false`
   and their old addressing, byte for byte; the gate/up walk is unchanged (`KQD256` requires `!GU`).
3. **`iqd_on()`** (`:1355`) — `SAGUARO_PF_FUSED_IQD=1`, opt-in, mirroring `kq_on()` (a one-shot `getenv`).
4. **`d_covered_on`** (`:1393`) — with `iqd_on()`, `d.w12` (gfx12 only) and `D_ROWS_K % 256 == 0`, a signed i-quant
   down, an IQ4_XS down and a Q4_K down are covered. (`d_covered`'s Q5_1 / Q8_0 stay behind `SAGUARO_PF_FUSED_KQ`;
   `gu_covered` is untouched — only the down side changes.)
5. **`experts_native`** — the down dispatch gains branches for those types (`:1556-1565`: IQ3_S, IQ3_XXS, IQ2_S,
   IQ2_XS, IQ2_XXS, IQ4_XS, Q4_K, before the IQ4_NL fallback), and `occ_d` (`:1499`) is extended for the i-quant /
   IQ4_XS downs. A Q4_K down is **not** added to `occ_d`: the file's measured note (`:1490`) has Q4_K / Q5_K spilling
   100+ VGPRs under the cap, so it keeps the plain launch (as #8791 leaves it).

**Switch classification (CI):** the port reads a new env switch, `SAGUARO_PF_FUSED_IQD` (`iqd_on()`, item 3), so
`tools/test_repeatable_switches.py` — which fails `test_every_switch_read_is_classified` on any `SAGUARO_*` switch
`engines/qfn/src` reads via getenv that is in neither its `REVIEW` nor its `NEUTRAL` list — requires it be classified.
It joins `NEUTRAL` (commit `9661cbe872`): a prompt-path kernel choice `--repeatable` (level 1, whose pins and forces are
all decode-side) does not touch, the same family as its siblings `SAGUARO_PF_FUSED` / `_KQ` / `_NATIVE` already in the
baseline. `NEUTRAL` there is `--repeatable`'s non-coverage, not an exactness claim — the switch's own exactness is §3.

**Geometry gate**: the KQD256 walk needs `D_ROWS_K % 256 == 0` — the expert n_ff a multiple of 256. Qwen4's n_ff is 512
(so it takes the path); Flash-Next's is 640 (so it does not, and `d_covered_on` refuses it there). This matches Strata's
test note (the Q4_K+Q4_K pair is skipped "on geometries where D_ROWS_K % 256 != 0").

**Gate/up pairing**: only the down side changes, so a layer still needs its gate/up covered as today. An int8 gate/up
(IQ3_S / IQ3_XXS are on by default on gfx12; the other int8 / IQ4_XS gate/up under `SAGUARO_PF_FUSED=1`) pairs with the
new downs under `SAGUARO_PF_FUSED_IQD=1` alone; a Q4_K / Q5_K gate/up needs `SAGUARO_PF_FUSED_KQ` as well (§7 question
2). `native_supported` is unchanged — it already ANDs `gu_covered` with `d_covered_on`.

## 3. Exactness — do the output bits change?

- **Switch unset or 0 (the default): no.** The new types are not covered (`d_covered_on` returns false), so
  `experts_native` is never called with them and the fused path is byte-identical to today; the existing downs keep
  `KQD256=false` and their old addressing. **No output bit changes** with the switch off — every shape, rule and
  statistic is today's.
- **Switch 1 (opt-in, gfx12, n_ff % 256 == 0): yes, at rounding level — not bitwise-exact.** Those downs take the fused
  int8 path (`native_w11_kernel`: int8 codes, int8 WMMA dots with float scales, int8 activations / H) instead of gather
  + FP16-dequantize + hipBLASLt (MMQ). The result differs from the FP16 / MMQ expert path the way every fused-int8 path
  here does — the same class as `SAGUARO_PF_FUSED` / `SAGUARO_PF_FUSED_KQ`, which are **KL-gated and not bitwise-exact**
  (`:1340`, `aurora_s23.md`). So: numerics-changing, opt-in, KL-gated. The golden / KL gate
  (`tools/qfn/kl.py`, the release manager's harness) is the template for accepting it; it never joins an exact
  arch-default table.

## 4. Tests run and their results

- **CPU-only logic check** — `scratch/iqd_logic_check.cpp` (g++ -std=c++20 -Wall -Wextra, exit 0, **all checks
  passed**). It replicates the edited branches verbatim (the runtime values of the template params; the branch logic is
  identical) and verifies: (a) `iq_down_format` is the five signed i-quants and nothing else (IQ4_XS / Q4_K / Q2_0 /
  IQ4_NL / Q5_1 / Q8_0 / Q5_K all false); (b) `KQD256` is true exactly for a 256-value-super-block DOWN on a
  `D_ROWS_K % 256 == 0` build (false for a gate/up, for the existing downs, for Q5_K, and for Flash-Next's 640);
  (c) for each new down type the `(unit, sub)` walk covers **every super-block × sub-block exactly once** over the
  `NS = D_ROWS_K/64` stages (Qwen4 512: 2 super-blocks × 8 sub-blocks = 512 values, each sub-block hit once);
  (d) the gate/up 256-value walk is unchanged (Q4_K gate/up still 8 super-blocks × 8 once); (e) the existing downs keep
  `KQD256=false` and their old addressing (Q5_1 / Q8_0 / IQ4_NL `block=2s+uj, sub=uj`; Q2_0 `block=s, sub=uj`).
  `scratch/` is gitignored, so this is a verification artifact, not a committed test.
- **Preprocessor structure** — the file's `#if/#ifdef/#ifndef` vs `#endif` balance is 39/39 (HEAD was 38/38; the +1 pair
  is the `#if defined(__HIPCC__)` guard around `iq_down_format`). Every `iq_down_format` use is inside a HIP guard
  (`KQD256` under `#if STRATA_NAT_WMMA`; `d_covered_on` / `occ_d` under `#if defined(__HIPCC__)`), so the CUDA build
  neither sees the helper nor references it.
- **Switch-classification scan** — `scratch/classify_check.py` reproduces `tools/test_repeatable_switches`' own scan
  (SRC/EXTS/READ/REVIEW/NEUTRAL and `switch_reads()` imported from the module; no test method runs), confirming the new
  `SAGUARO_PF_FUSED_IQD` is read and now `NEUTRAL`: 691 switches read, unclassified empty, neither list stale, no
  overlap, `ALL OK`. The unittest itself is **not** run (the plan names no test modules) — left for the manager / the
  full tools suite.
- **Repo test modules: none run.** The plan names none, and the fused-path tests
  (`engines/qfn/tests/cuda/prefill_fused_iq_test.cpp`) are GPU parity/timing tests that need a device (they exit 77
  without one) — left to the manager (§5). No GPU, no engine, no nvidia-smi, no build of any test binary.

## 5. HIP build + gfx1201 syntax check — for the manager (not run here)

This host (`mangonel`) has **no ROCm** (no `hipcc`, no `clang`, no `/opt/rocm`), so the HIP build and the gfx1201 device
compile could not be run here — the repo's own precedent leaves this to the manager (commit 1289740842: "the real HIP
compile left to the manager - no ROCm here"). On a ROCm host (mortar), in a **fresh scratch build dir** (never
`/opt/llm/saguaro`):

- `ROCM=/opt/rocm HIP_ARCHS=gfx1201 tools/qfn/build_hip.sh scratch/build-qfn-hip-gfx1201` — builds `saguaro-qfn` +
  every test target for gfx1201 (needs the llama.cpp checkout at `third_party/llama.cpp`, via `QFN_GGML_DIR`; that
  checkout is not present in this worktree). `tools/qfn/build_hip.sh:14` refuses a build dir that already exists.
- Or the CI's **`qfn-hip-compile`** workflow (`.github/workflows/tests.yml`, the ROCm 7.1 image): builds `saguaro-qfn` +
  every test target for gfx1201, compile only, runs no test (`docs/design/arch14/gpuless-ci.md:20`).
- Also worth a **CUDA** build to confirm the `#if defined(__HIPCC__)` guard leaves it untouched (`iq_down_format` and
  every new use are HIP-only).

What to watch for in the build (the risks a compiler would catch that CPU review cannot): the new template instantiations
`native_w11_kernel<T_IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS/IQ4_XS/Q4_K, false>` (and the `ALIAS` occupancy variant for the
i-quant / IQ4_XS downs) — each type is already instantiated as a gate/up (`<T, true>`), and the `GU=false` down epilogue
is generic, so these should compile; and the `KQD256` constexpr (a `__host__ __device__ constexpr` `iq_down_format(WT)`
in a constexpr context). Register counts / occupancy on gfx1201 with the current clang:
`-Rpass-analysis=kernel-resource-usage` (the file's `:1490` note is the baseline; clang 22+ gates the VGPR cap via
`nw_capped`).

## 6. GPU tests for the manager (listed, not run)

1. **The on-card A/B on the RX 9070 XT (gfx1201)** — the point of the port. Qwen4 with `SAGUARO_PF_FUSED_IQD=0` vs
   `=1` (plus whatever `SAGUARO_PF_FUSED` / `SAGUARO_PF_FUSED_KQ` the layer's gate/up needs), measuring prompt tok/s and
   the first-token KL against the MMQ / FP16 path (the golden / KL gate). The new downs engage only on a build whose
   expert n_ff is a multiple of 256 (Qwen4's 512) and only where the layer's gate/up is covered.
2. **`engines/qfn/tests/cuda/prefill_fused_iq_test`** on the gfx1201 card (the fused int8 expert parity/timing test) —
   **caveat**: as checked in, that test is the Flash-Next geometry (`N=2560, FF=640`, `prefill_fused_iq_test.cpp:41`),
   where `D_ROWS_K % 256 != 0`, so it does **not** exercise the new KQD256 down path. Covering the new downs needs a
   Qwen4-shape (n_ff 512) build of the test or the on-card Qwen4 A/B above. (Strata added a "Q4_K + Q4_K" pair for its
   q4_lite geometry; the equivalent here would need a Qwen4-shape test build — not done, the plan names no test module.)
3. **`ctest` on the HIP card** after the build (`tools/qfn/build_hip.sh:7-8`) — confirms no regression in the existing
   targets (the switch is off by default, so they should be byte-identical).

## 7. Open questions

1. **UD-Q4_K_XL's own downs.** Its down types are Q5_1 / Q8_0 (not Q4_K / int8), and those need `SAGUARO_PF_FUSED_KQ`
   (the gfx11 "Aurora" path). This port adds the Q4_K / i-quant / IQ4_XS downs (Strata #8795 / #8791's subjects); it
   does **not** change the Q5_1 / Q8_0 down coverage. Whether the manager's card run wants the Aurora Q4_K/Q5_K gate/up +
   Q5_1/Q8_0 down path engaged on gfx12 (the predicates are HIP-wide, but the code comments call that path "gfx11 only"),
   or whether the new iqd downs complement a different quant / geometry, is for the on-card A/B to settle.
2. **Q4_K gate/up on gfx12.** The Q4_K down via iqd pairs with a covered gate/up; a Q4_K / Q5_K gate/up needs
   `SAGUARO_PF_FUSED_KQ`. So a Q4_K-gate-up + Q4_K-down layer on gfx12 needs both switches. Whether to also bring the
   Q4_K / Q5_K gate/up (Aurora) to gfx12 under iqd — so Q4_K+Q4_K works with iqd alone — is a follow-up; this port
   changes only the down side, per the plan.
3. **Occupancy / register counts on gfx1201.** `occ_d` for the new i-quant / IQ4_XS downs follows Strata #8791 (they do
   not spill under the VGPR cap, as their gate/up instances); the Q4_K down keeps the plain launch (it spills 100+, per
   the file's measured note, which is from a clang before 22). The actual counts on gfx1201 with the current clang are
   for the manager's build to confirm (§5).
4. **(Minor, pre-existing) CHANGELOG duplicate header.** `CHANGELOG.md` has two `### Saguaro 1.3.6 (unreleased)` headers
   (a merge artifact: the first carries the 1.3.6 content, the second is empty). This port's line went under the first
   (the one with content). The duplicate was not touched (out of scope).

## 8. Commits (branch `saguaro/q1-port-hip-q4k-down`, named paths, no attribution lines)

- `34c189feaf` — qfn: gfx12 fused Q4_K / i-quant down projections behind SAGUARO_PF_FUSED_IQD (default off).
  `engines/qfn/src/prefill/moe_fused_iq.cu` (the port; the body carries the Strata #8795 / #8791 credit).
- `2018c60bcd` — qfn gfx12 fused Q4_K / i-quant down: CHANGELOG line under 1.3.6 + the Strata PR #8795 / #8791 credit in
  NOTICE.md. `CHANGELOG.md`, `NOTICE.md`.
- `9661cbe872` — classify `SAGUARO_PF_FUSED_IQD` in the repeatable-switch CI list as NEUTRAL (the port's new getenv
  read; `test_every_switch_read_is_classified` requires every read switch be classified). `tools/test_repeatable_switches.py`.
- (this REPORT) — `REPORT-port-hip-q4k-down.md` (force-added past the shared `info/exclude` that names `REPORT-*.md`,
  the house way; named-path commit of this file only).