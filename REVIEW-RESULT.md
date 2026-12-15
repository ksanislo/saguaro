# REVIEW-RESULT - arch-nv-gating

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 482bf006e05f4410fa4501245d7d1528f2b0156d..HEAD` (5 commits: 66ad7d3673, 00091f8ac7, 8ec00404e6,
5ab5b15b76, e2360a0532) against PLAN-arch-nv-gating.md and REPORT-arch-nv-gating.md. No code was edited; this file is
the only write. No GPU command was run (no nvcc on this box, confirmed; nothing CUDA-built, nothing executed on a
card); the CPU tests below were built with g++ -std=c++17 into scratch/build/ and run.

## What was verified (with the evidence)

**The one code change is a true verbatim move.** The IL-table region of native_mmvq.cu (old lines 3413-3623, the
`native_mmvq_il_rows_for` body 3627-3661, and the four switches 3688-3701 at the base commit) was diffed
segment-by-segment against engines/qfn/include/strata/kernels/mmvq_il_table.hpp:27-236, :239-274, :276-289: the only
differences are the `inline` keyword on the functions and the rename `native_mmvq_il_rows_for` -> `rows_for`. Every
table cell, every condition, the `static_assert` (hpp:121), the lookup order (env-row override, then ncols==1, then
the per-card table loop, then the kQwen4 flip) are character-identical. `arch_allowed` (hpp:294-297) carries
il_arch_ok's old condition verbatim.

**Feature-OFF behaviour is unchanged by construction.** Same tables, same switches, same conditions; the read-once
statics (`il_t1_on`, `il_q3k_on`, `sm61_q8il_on`, `il_env_rows`, and the `wide`/`own120` locals in `rows_for`) are
function-local statics of inline functions - one instance per program (C++11 magic statics), so the move from an
anonymous namespace to a header changes nothing; `sm70_opt_in`/`sm60_table_on`/`sm61_table_on` were never
read-once and still are not. No lock is taken anywhere in the moved code (no nested-acquire risk), no threads are
added. The launch side keeps exactly three qualified call sites - native_mmvq.cu:3419 (`rows_for` delegate),
:3455 (`il_table::arch_allowed`), :3542 (`il_table::sm61_q8il_on`) - and no unqualified reference to a removed
symbol remains in the file (grep over the whole file). The header is pure C++ (deps: compiled_geo.hpp's
`strata::geo::kQwen4`, sm75_series.hpp's `strata::sm75_switch`, both CUDA-free; namespaces confirmed).

**The tests really exercise the change.** arch_kernel_map_test (engines/qfn/src/kernels/arch_kernel_map_test.cpp)
calls the moved `rows_for`/`arch_allowed`/switches themselves and pins the invariants; built -Wall -Wextra clean and
run: all four scenarios pass (`default`, `q8il`, `off`, `envrow` - each in its own fork/exec'd process with its own
environment, sequential via waitpid, so no stdout line interleaving; the parent unsets all 16 relevant SAGUARO_*
vars first, so runs are deterministic). I hand-checked the test's pinned cells against the tables (e.g. the Volta vs
Ampere Q6_K 2560x2-column 1-vs-0 at arch_kernel_map_test.cpp:90, the 1201-vs-120 split at :108, the Q8_0 sm_61-only
rows at :133-138, the kQwen4 flip at :114-118) - all correct. The REPORT's default-scenario map is byte-identical to
a fresh run's output (diffed modulo indentation). The plan-named nv_defaults_test and sm75_series_test were rebuilt
and re-run: both OK. tools/check_pre75.py over the repo root: rc 0, 184 sources - matching the report's claim (the
report's "184 sources, rc 0" is only reproducible with the repo root as argument, not `engines/qfn`; the claim
itself is right).

**The audit's file:line claims were spot-checked against the code and hold**, with one exception (nit 3 below):
dp4a.hpp:27-43 (strata_dp4a, four vmad), gemm.cu:1033-1044 (bf16_path; the `cc <= 0 || cc >= 80` return at :1040
does come before the forced-switch check at :1042 - item 3's central claim) and :1509-1513 (cublasGemmEx
CUDA_R_16BF/COMPUTE_32F), saguaro.py:613 (DS4_MIN_CC = 61) and :677 (DS4_GGUF_MIN_CC = 61), CMakeLists.txt:1051-1058,
moe_fused.cu:194-197/:208-224 (m16n8k32 s8 / m8n8k16 s8) and :645-660 (host gate), qsa_prompt_attn.cu:53-59
(STRATA_PA_SM80 trap), :1740 (700-749), :2740 (`g_pa_imma == 1 && !turing`), :2769 (launch70), ds4_kernels.cu:1338
(>= 750), :4783, :5496, kernels.cu:2357-2371 (gr_upmix mma bf16, >= 800 guard), gdn_chunk.hpp:98-103 (cc != 70 -> 0),
iq_kernels.cu:6278/:6493 (>= 700) and :6613-6617 (major < 7 -> false), q8_sm60.cuh:68-71 (STRATA_DP4A chain).
docs/MMVQ_IL_TABLE.md's three previously dangling references (native_mmvq.cu, native_mmvq.hpp, and the new hpp) now
resolve; every file the report and docs name exists (tests/dp4a_sm60_test.cu, tools/release_gate.py,
engines/qfn/src/kernels/mmvq_il_parity.cpp).

**Generated file, paths, secrets, commit hygiene.** serve/qfn_engine.py is untouched by the diff (last touched by
0c561f79cf, before the branch), so the source+generator rule is not engaged. No path outside the repo and no secret
in the diff (the test's `execv("/proc/self/exe", ...)` at arch_kernel_map_test.cpp:207 re-execs its own binary - the
sm75_series_test idiom, not a repo-external read). Five commits, one per plan step plus the report; no
Co-Authored-By / Claude-Session / Assisted-by trailers (grep clean). scratch/ is gitignored; nothing stray committed.

**The plan's items 1-3 produced an audit, not code changes, and that is defensible.** Item 1's "FP16 half2 dot, never
emulated dp4a" would be a numerics change to the bit-exact int8 dots (q8_sm60.cuh itself routes through STRATA_DP4A),
the design doc that would gate it (DESIGN-per-arch-kernels.md) is absent from the tree and history, and there is no
card or nvcc here to write and check a replacement - recorded as open questions 1-2 in docs/ARCH-NV-GATING.md:244-249
and REPORT-arch-nv-gating.md:191-214 rather than shipped unverifiable. Item 2's "add an sm_70 table if none exists"
does not fire (kIlRows_70 exists and is wired, hpp:49-55/:200). Item 3 found no BF16-weight hi/lo FP16 split at 80+
to replace. The manager should still ratify these calls; nothing in the code blocks the merge.

## Findings by severity

### Blocking

None.

### Nits (documentation only; none affects the code's behaviour)

1. **docs/ARCH-NV-GATING.md cites pre-move native_mmvq.cu line numbers.** Steps 1-3 wrote the doc against the old
   file; step 4's move (commit 5ab5b15b76) did not update it, so cites like "kIlRows_70 (native_mmvq.cu:3436-3441)",
   "kIlRows_60 ... native_mmvq.cu:3445-3450" (docs/ARCH-NV-GATING.md:39, :60, :132-138), "kIlRows_61
   (native_mmvq.cu:3455-3467)" (:90), "native_mmvq.cu:3492-3498" (:161), "il_arch_ok, native_mmvq.cu:3702-3715"
   (:68) and ":3427-3429, :3587-3591, :3664-3681, :3690-3698, :3711" (:135-136, :216-218) now point at unrelated
   code (il_cc, the delegates). The tables and switches are at mmvq_il_table.hpp:34-204/:276-297 now. The REPORT
   flags the move ("now mmvq_il_table.hpp:49-55", REPORT-arch-nv-gating.md:42-44) but the audit doc - the plan's
   named deliverable - was left stale.
2. **docs/ARCH-NV-GATING.md:240 - section 7 is still the placeholder "(to be filled by step 4 and the REPORT)".**
   Step 4 filled REPORT-arch-nv-gating.md's test section but never came back to the doc it promises to fill.
3. **docs/ARCH-NV-GATING.md:104 (repeated in commit 00091f8ac7's message) lists moe_fused.cu's compile gate as
   "`__CUDA_ARCH__ >= 750` (:181, :198, :230)", but :181 is `>= 800`** (the cp.async/m16n8k32 arm's guard; :198 and
   :230 are indeed >= 750). The row's verdict ("OK (>= 7.5)") is unaffected - 800 is stricter than 750 - but the cite
   is wrong as written.
4. **Minor inconsistency:** docs/ARCH-NV-GATING.md:245 says "1261 branches"; REPORT-arch-nv-gating.md:20 says
   "1264 local, 1107 remote refs". Cosmetic.
5. **The plan says "commit per part; tests + docs with each"; steps 1-3 committed docs only** (66ad7d3673,
   00091f8ac7, 8ec00404e6 each touch docs/ARCH-NV-GATING.md alone). Justified - steps 1-3 change no code, so there
   was nothing to test - but the deviation from the plan's letter is worth one line in the REPORT, which has none.

## GPU tests left to the manager (none run here, per the brief)

The report's card list (REPORT-arch-nv-gating.md:169-189) is the right one; restated for this review:

1. Engine build on mangonel (4x T4, CUDA 13) - the only unverified edit is native_mmvq.cu's move; build-engine.log
   must be clean. (No nvcc on this box, so the .cu was never compiled anywhere.)
2. ctest on the host: mmvq_il_parity, q8il_rows_test, q8sm60_order_test, dp4a_tab_test,
   q8il_one_copy_select_test, arch_defaults_test, gdn_chunk_arch_gate_test, gdn_chunk_sm75_gate_test,
   tuning_header_arch_family_test, image_arch_test (plus arch_kernel_map_test, nv_defaults_test,
   sm75_series_test, which I ran off-card).
3. The mangonel T4 regression load - `python tools/release_gate.py mangonel <ver>`: T4 must not change bitwise
   (the move is behaviour-neutral, so any divergence would be this branch's).
4. P100 / V100: the IL paths still launch; `mmvq_il_parity --bench --emit-table` to re-measure kIlRows_60/kIlRows_70.
   P40: SAGUARO_SM61_Q8IL investigation untouched, Q8_0 IL still default OFF.

## Reviewer's own runs (all CPU, all in-worktree)

| command | result |
|---|---|
| `g++ -std=c++17 -Wall -Wextra` build of arch_kernel_map_test (+ nv_defaults.cpp) | clean, no warnings |
| `./scratch/build/arch_kernel_map_test` | OK - all four scenarios; default map byte-identical to the REPORT's |
| `./scratch/build/nv_defaults_test` | OK |
| `./scratch/build/sm75_series_test` | OK |
| `python tools/check_pre75.py` (repo root) | rc 0, 184 sources |
| segment diffs of the moved code (scratch/oldA-C.txt vs the hpp) | identical modulo `inline`/rename |