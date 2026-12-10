# REVIEW-RESULT-port-hip-q4k-down

MERGE-WITH-NITS

Reviewed `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (branch `saguaro/q1-port-hip-q4k-down`, five
named-path commits `34c189feaf` code, `2018c60bcd` CHANGELOG+NOTICE, `9661cbe872` switch classification, `7d2bf50de1`
+ `4a2d6094bb` the report) against PLAN-port-hip-q4k-down.md and REPORT-port-hip-q4k-down.md. Changed files:
`engines/qfn/src/prefill/moe_fused_iq.cu` (+44 −3), `CHANGELOG.md`, `NOTICE.md`, `tools/test_repeatable_switches.py`,
`REPORT-port-hip-q4k-down.md`. `serve/qfn_engine.py` is not in the range. Read-only review; no code edited; no GPU,
engine, or anything outside the worktree run. The two CPU-only scratch verifications the report names were re-run here
(`scratch/iqd_logic_check`, `scratch/classify_check.py`), both pass.

The port is correct and safe to merge: it is opt-in and default-off, HIP/gfx12-only (the CUDA build is untouched), and
with the switch off the fused path is byte-identical to today (verified below). It is a faithful re-implementation of
Strata PRs #8795 / #8791 — checked against the captured diffs in `scratch/strata/` — adapted to this tree. The findings
are a test-coverage gap and disclosed residual risks, not defects.

## Findings by severity

### M-1 (medium) — no committed test exercises the new KQD256 down path

The only committed fused-path test, `engines/qfn/tests/cuda/prefill_fused_iq_test.cpp:41`
(`constexpr int N = 2560, FF = 640`), hard-codes the Flash-Next geometry. FF=640 → `D_ROWS_K = KG::kFF` = 640
(`moe_fused_iq.cu:82`) → `640 % 256 = 128 ≠ 0`, so `KQD256` (`moe_fused_iq.cu:847`) is false and `d_covered_on`
(`moe_fused_iq.cu:1393`) refuses the new types on that geometry. The test therefore never launches
`native_w11_kernel<T_Q4_K/IQ*/IQ4_XS, false>`; the new path has zero CI coverage. The switch classification is covered
(`tools/test_repeatable_switches.py`, see check 8), but that exercises the list, not the kernel. The new addressing's
only verification is `scratch/iqd_logic_check.cpp` — a CPU replica of the branches, gitignored, not a committed test (I
ran it: all checks pass) — and the planned on-card A/B. Disclosed in REPORT §4 and §6 item 2.

Not a merge blocker: the plan defers GPU runs to the manager ("no GPU runs (the manager card-tests)"), the switch is
default-off so existing behaviour is unchanged, and the addressing logic is CPU-verified. But the manager must run the
on-card A/B, and a Qwen4-shape (n_ff 512) build of the test — or a committed CPU addressing test — would close the gap.
(Strata added a "Q4_K + Q4_K" pair for its q4_lite geometry, `scratch/strata/pr8795.diff:52`; the equivalent here needs
a Qwen4-shape test build, which the plan did not name.)

### L-1 (trivial) — REPORT-port-hip-q4k-down.md has no trailing newline

Last byte is `.` (verified). Every code file in the range ends with a newline. The house has flagged the same on prior
review artifacts (qsa-tc-sm86 L-5, docs-win-rtx30 NIT-2). Cosmetic; the report is a documentation file.

### INFO-1 (low, disclosed) — the down's GPU memory layout is not verifiable CPU-only

The KQD256 walk (`moe_fused_iq.cu:847`, addressing `:884,:887`) assumes a down row's weights are 256-value
super-blocks contiguous within the row at stride `block_bytes(WT)` (144 B for Q4_K, `moe_fused_iq.cu:106`,
`sizeof(block_q4_K)==144` at `:99`). That is the layout the gate/up instances already decode, but the down's actual
device bytes cannot be confirmed without a card. Left to the manager's gfx1201 build + on-card A/B (REPORT §5, §7
question 3). Encouraging but not conclusive: Strata's #8791 measured the equivalent path on gfx1200 — prompt +23..34%
at 1K-24K tokens, first-token KL within run-to-run noise (`scratch/strata/pr8791.diff:100`) — on Strata's codebase, not
ours.

### INFO-2 (informational, disclosed) — benefit to the plan's named target model is indirect

Qwen4 UD-Q4_K_XL's down-projections are Q5_1 / Q8_0 (`moe_fused_iq.cu:1381`, behind `SAGUARO_PF_FUSED_KQ`, the gfx11
"Aurora" opt-in), which this port does not change; the port adds Q4_K / signed-i-quant / IQ4_XS downs
(`moe_fused_iq.cu:1393`). So on gfx12 UD-Q4_K_XL's experts still leave the fused path for MMQ unless
`SAGUARO_PF_FUSED_KQ` is also set. The port helps Q4_K / int8 / IQ4_XS-down quants — Strata's own motivation was
UD-IQ3_XXS, 40 of 40 layers fused (`scratch/strata/pr8791.diff:100-101`). Disclosed in REPORT §7 question 1; the
on-card A/B should settle whether the Aurora Q5_1/Q8_0 path is meant to engage on gfx12. Not a defect — the plan named
"the Q4_K down + the gfx12 int8 fused down" as the deliverable, and that is what landed.

## Checks performed (the brief's items)

1. **Correctness bugs — none found.** The KQD256 `unit`/`sub` walk (`moe_fused_iq.cu:884,887`) reproduces the gate/up
   256-value-super-block walk for a down. `scratch/iqd_logic_check` (re-run here, exit 0) confirms every
   (super-block, sub-block) pair is hit exactly once over `NS = D_ROWS_K/64` stages for all seven new down types at
   D_ROWS_K=512 (2 super-blocks × 8 sub-blocks), that the gate/up walk is unchanged (Q4_K gate/up 8×8 once), and that
   the existing downs keep their old addressing (Q5_1/Q8_0/IQ4_NL `block=2s+uj, sub=uj`; Q2_0 `block=s, sub=uj`). The
   coverage predicate (`d_covered_on:1393`) and the kernel gate (`KQD256:847`) agree on both the type set
   (`iq_down_format` ∪ {IQ4_XS, Q4_K}) and `D_ROWS_K % 256 == 0` — no type can be "covered" with mismatched
   addressing. The dispatch (`moe_fused_iq.cu:1559-1565`) gives every covered down type its own branch (no fall-through
   to the `T_IQ4_NL` default at `:1566`); the Q4_K down correctly keeps the plain launch (`occ_d` false at
   `:1498-1499` → `STRATA_NW_D` else-branch), matching Strata #8791's direct plain launch
   (`scratch/strata/pr8791.diff:59`). `iq_down_format` is exactly the five signed i-quants (`:119-121`), IQ4_XS named
   beside it at each use, as in #8791.

2. **Feature OFF → byte-identical — verified.** With `SAGUARO_PF_FUSED_IQD` unset or 0, `iqd_on()` (`:1355-1361`) is
   false, so `d_covered_on` (`:1393`) returns false for the new types and falls through to `d_covered` (`:1396`); they
   were uncovered before and remain so, so `native_supported` (`:1429`) / `experts_native` never reach them. `KQD256`
   is a constexpr that folds to false for every pre-existing instantiation (gate/up: `!GU`; existing downs Q2_0/Q5_1/
   Q8_0/IQ4_NL: type not in the set), so the `unit`/`sub` lambdas reduce to the pre-port expressions exactly
   (`(GU && WT != T_Q2_0) || false`). `occ_d` (`:1498-1499`) is unchanged for every existing d_type. The new kernel
   instantiations compile but are never launched. No output bit changes with the switch off.

3. **Locks / threads / stdout — clean.** No new locks, threads or output. `iqd_on()` (`:1355`) is a one-shot
   function-local-static `getenv`, thread-safe by the standard, the same pattern as `kq_on()` (`:1342`); no nested
   acquire of `dev_info()`'s mutex (`:1279`) is introduced (`iqd_on` takes no lock). The only stderr lines
   (`experts_native:1480,1502`) are pre-existing and untouched, so no new stdout/stderr interleaving.

4. **Generated file — rule not engaged.** `serve/qfn_engine.py` is not in the range (confirmed, 0 matches). The change
   is a hand-written kernel source, not a generated file.

5. **Tests that exercise the change — see M-1.** No committed test launches the new path; the existing fused test's
   geometry (FF=640) does not trigger KQD256.

6. **Paths / secrets — clean.** No absolute paths and no secret-looking strings in any added code line (grepped). The
   REPORT mentions `/data/llm/ref/strata-upstream` (a source the report says was **not** read) and `/opt/rocm` (the
   manager's build host) only as prose, not as code paths. The Strata PR diffs were captured to gitignored
   `scratch/strata/pr8795.diff` / `pr8791.diff` via `gh`, consistent with the report's method claim; both are present
   and are Strata's `engine/src/prefill/moe_fused_iq.cu` (a different codebase), supporting the re-implementation
   rationale.

7. **Faithful port — verified against the captured Strata diffs.** `d_covered_on` (`:1393`) and `occ_d`
   (`:1498-1499`) match #8791 line-for-line (switch renamed `STRATA_PF_FUSED_IQD` → `SAGUARO_PF_FUSED_IQD`,
   `iqd_hip_requested` → `iqd_on`); the dispatch matches #8791 (i-quant/IQ4_XS via the occupancy variant, Q4_K via the
   plain launch). `KQD256` is this tree's from-scratch equivalent of Strata's extension (`scratch/strata/pr8791.diff:9-11`)
   — our file had no KQD256 before. Two adaptations are sound: (a) Strata's KQD256 also lists Q5_K/Q6_K, absent here
   because this tree never covered K-quant downs and the plan names only the Q4_K down; (b) Strata's gate/up walk adds
   `WT != T_Q8_0` (`scratch/strata/pr8791.diff:12`), moot here — this tree has no Q8_0 gate/up (`gu_covered:1367-1377`,
   gate/up dispatch `:1534-1544`), and the port correctly keeps this tree's original `(GU && WT != T_Q2_0)` condition.

8. **Switch classification — correct.** `tools/test_repeatable_switches.py:422` adds `SAGUARO_PF_FUSED_IQD` to
   `NEUTRAL` in its alphabetical place (between `_FUSED` and `_FUSED_KQ`), the family its siblings `_FUSED` / `_KQ` /
   `_NATIVE` / `_SM75` / `_TILE` already sit in. I re-ran the test's own scan logic (`scratch/classify_check.py`, which
   imports the module's `switch_reads()`/`REVIEW`/`NEUTRAL` and reproduces the four relevant assertions): 691 switches
   read, `SAGUARO_PF_FUSED_IQD` read=True / in NEUTRAL / not in REVIEW, unclassified / overlap / neutral-stale /
   review-stale all empty, ALL OK. The unittest itself was not run (the plan names no test modules); the scan is a
   faithful reproduction of `test_every_switch_read_is_classified`, `test_the_lists_do_not_overlap`,
   `test_review_has_nothing_stale`, `test_neutral_has_nothing_stale` (`tools/test_repeatable_switches.py:745-765`).

9. **HIP-only guarding — CUDA build untouched.** `iq_down_format` (`:114-122`) is under `#if defined(__HIPCC__)`, and
   every use is HIP-only: `KQD256` sits in `native_w11_kernel` inside the `#if defined(__HIPCC__)` Aurora block
   (`:743`) under `#if STRATA_NAT_WMMA` (`:837`); `d_covered_on` (`:1389-1394`) and `occ_d` (`:1485`) are under
   `__HIPCC__`. So the CUDA build neither sees the helper nor references it (no unused function), matching the
   `sign_entries` / `signed8t` guards beside it (`:254-264`, also `__HIPCC__`). `iqd_on()` (`:1355`) is unconditional
   like its sibling `kq_on()` (`:1342`) — both are read only from HIP-guarded code (`:1374,:1381,:1393`) — so it adds no
   CUDA-build risk beyond the existing pattern. Preprocessor balance 39/39 at HEAD vs 38/38 at base (the +1 pair is the
   `iq_down_format` guard); the CUDA `experts_native` path (`:1573-1590`) is unchanged.

10. **CHANGELOG / NOTICE / commits — correct.** CHANGELOG adds one line under the first `### Saguaro 1.3.6
    (unreleased)` (`CHANGELOG.md:25`); the duplicate 1.3.6 header at `:27` is pre-existing (present at base `:26`) and
    disclosed (REPORT §7 question 4) — not introduced here. `NOTICE.md:17-20` carries the Strata #8795/#8791 credit and
    the "re-implementation, not a patch" note, and the code commit body (`34c189feaf`) carries the credit too — the
    plan's "credit in NOTICE.md + commit body" is met. Five named-path commits, no `git add -A`, no Co-Authored-By /
    Claude-Session / Assisted-by lines (grepped, none).

## GPU tests for the manager (carried from REPORT §5-6; M-1 / INFO-1 make them necessary)

1. **gfx1201 HIP build** (`tools/qfn/build_hip.sh` in a fresh scratch dir, or the `qfn-hip-compile` CI) **plus a CUDA
   build** to confirm the `__HIPCC__` guards leave it untouched. Watch the new template instantiations
   `native_w11_kernel<T_IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS/IQ4_XS/Q4_K, false>` (and the ALIAS occupancy variant) and
   the VGPR counts on gfx1201 (`-Rpass-analysis=kernel-resource-usage`; the Q4_K down keeps the plain launch per the
   `:1490` spill note).
2. **The on-card A/B on the RX 9070 XT (gfx1201)** — the point of the port: `SAGUARO_PF_FUSED_IQD=0` vs `=1` (plus
   whatever `SAGUARO_PF_FUSED` / `_KQ` the layer's gate/up needs), prompt tok/s and first-token KL against the MMQ /
   FP16 path. Per INFO-2, UD-Q4_K_XL's own downs are Q5_1/Q8_0, so a Qwen4-shape (n_ff 512) int8 / Q4_K-down quant — or
   the Aurora KQ path — is what actually exercises the new downs.
3. **`ctest` on the HIP card** after the build (switch off by default → existing targets should be byte-identical).
4. **`prefill_fused_iq_test` does not cover the new path as checked in** (Flash-Next geometry, M-1); a Qwen4-shape
   build of it would.