# REVIEW-RESULT - hip-arch-select-audit

**Verdict: MERGE-WITH-NITS.** The fix (`e8ffe319f`) is correct, complete against the plan, and touches nothing else; the report's audit of all 14 named paths holds up under spot-checking. The nits are theoretical hardening and report-accuracy points, none blocking. The manager still owns the two `hip_syntax_check.py` compiles (gfx1201 + gfx1100, no runs) and the merge-target question in §7.1 of the report.

Reviewed: `git diff ec20e9978..HEAD` (commits `e8ffe319f`, `71dd4ff54`) against `PLAN-hip-arch-select-audit.md` and `REPORT-hip-arch-select-audit.md`. No code edited; no GPU touched; no test module run (the plan names none - see "Tests" below).

## Findings by severity

### Nits (no action required to merge)

1. **The new guard has no terminator check** - `src/ds4/ds4_iq.cu:1590-1592` and `src/hy4/ds4/ds4_iq.cu:1730-1732` match with a bare 7-char `strncmp(p.gcnArchName, g, 7)`, so a hypothetical longer name prefix-matches (`"gfx12010"` matches `"gfx1201"`; I confirmed this in a standalone run - see "Verification"). The closest siblings *do* check the terminator: `glmd_batch.cu:1895-1896` and `glmd_dec.cu:588-589` (`gcnArchName[7] == '\0' || ':'`), as does QFN's `gfx_arch_is` (`engines/qfn/include/strata/kernels/gfx_arch.hpp:16-19`). The fix's stated model, `ds4_gguf.cu:1396-1398`, has the same bare form, so the change is consistent with what it mirrors; and no 5-digit gfx name exists (the build side pins the rejection of `gfx12010` at `tools/test_hip_archs.py:44`). Optional hardening: adopt the terminator form. The report itself calls the glmd form "the strictest string match in the tree" (§3 row 11) without noting the new guard is one notch looser.

2. **Report row 9's "guard == body list" is a simplification** - `mla_wmma2_arch()` (`src/kernels/cuda/glm_batch.cu:2039-2062`) also returns 5 for `gfx942` / `gfx950`, which are *not* in `MAYA_ROCWMMA`'s list (`glm_batch.cu:13-16`). The verdict (Safe) still stands, for a reason the report does not state: `mla_wmma2_supported()` (`glm_batch.cu:2779`) excludes 5, so `mla_attn_path()` (`src/core/glm_prefill.cu:191`) returns F32 on CDNA before the trapping f16q kernel (`trap` at `glm_batch.cu:1664-1665`) can be reached - CDNA reaches the WMMA2 path only via the explicit `SAGUARO_GLM_PREFILL_ATTN=mfma` opt-in (`glm_prefill.cu:190`). Worth one sentence in the report if it is ever revised; not worth a re-commit now.

3. **Minor line-number drift in the report** - e.g. §3 row 11 cites `rdna_dec_cfg()` at `glmd_dec.cu:588-590`; the function starts at `:577` (the cited range is the list check inside it, `:587-589`). Everything else I checked landed on the named line or within a line or two.

### Observations (process, for the manager)

4. **Base mismatch is real and documented** - verified: `git diff ec20e9978 saguaro/release/1.3.5 -- src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq.cu` is empty (the two edited files are byte-identical on both bases) and `saguaro/release/1.3.5` is **not** an ancestor of HEAD. The report's §7.1 cherry-pick claim is plausible on that evidence; the merge target needs the manager's confirmation, as the report says.

5. **No automated test covers `tc_ok`** - the plan is "read + compile only" and names no test module, so none was added; the coder's standalone logic check is the verification, and I reproduced it independently (below). The existing source-text test `tools/test_ds4_w4a8_switch.py` scans `src/ds4/ds4_gguf.cu` (unchanged by this diff; `SRC` at `:38`) and its `SAGUARO_DS4_NO_TC` assertion (`:428`) is unaffected - the env line survives in both edited files (`src/ds4/ds4_iq.cu:1578`, `src/hy4/ds4/ds4_iq.cu:1719`). If a regression test is ever wanted, the natural home is a host-side unit test over the arch-string matcher, which needs no GPU.

## Checklist

- **Correctness of the fix**: the runtime list (`src/ds4/ds4_iq.cu:1591`, `src/hy4/ds4/ds4_iq.cu:1731`) matches `DS4_ROCWMMA`'s device-compile list (`src/ds4/ds4_iq.cu:26-27`, `src/hy4/ds4/ds4_iq.cu:26-27`) and `cmake/hip_backend.cmake:81` exactly - seven names, no `gfx1103` / `gfx1152`. The trap it guards (`src/ds4/ds4_iq.cu:1238`, `src/hy4/ds4/ds4_iq.cu:1157`) is unchanged. The F32 fallback via `launch_set` (`src/ds4/ds4_iq.cu:1804`, `src/hy4/ds4/ds4_iq.cu:1981`) is unchanged, so `gfx1103` / `gfx1152` now land on `set_kernel` instead of launching `__builtin_trap()`. The two files' hunks are identical. `<initializer_list>` availability: the same braced range-for already compiles in `ds4_gguf.cu:1398` under the same include set (`<algorithm>` … `<utility>`, `ds4_iq.cu:49-56` / hy4 `:50-`), so the claim in §4 holds.
- **Feature OFF unchanged**: the CUDA branch (`sm >= 7`) is byte-identical; the `SAGUARO_DS4_NO_TC=1` and `!MAYA_HAS_WMMA` early returns (`src/ds4/ds4_iq.cu:1574-1575`) are untouched. The only behaviour change anywhere is the intended one: `gfx1103` / `gfx1152` on a mixed-WMMA HIP build go trap -> F32. On every listed arch the pick is unchanged.
- **Locks / threads / stdout**: no new locks, no new output, no nested acquire; the pre-existing per-device `std::atomic<int> known[64]` cache (`src/ds4/ds4_iq.cu:1581`) is unchanged and the new code adds no I/O inside it.
- **Generated file**: `serve/qfn_engine.py` untouched - the diff touches only `src/ds4/ds4_iq.cu`, `src/hy4/ds4/ds4_iq.cu` and `REPORT-hip-arch-select-audit.md`.
- **Report's audit table (§3)**: I spot-checked every row against the code and all verdicts hold - notably row 1 (`qsa_select.cu:670-677` guard includes `gfx1103`, matching the body list at `:520-528`), row 3 (the `hipFuncGetAttributes` + `sharedSizeBytes` body check at `engines/qfn/src/prefill/moe_fused_iq.cu:1281-1288` and `moe_fused.cu:632-636`), row 5 (the bug, as fixed), row 6 (`ds4_gguf.cu:1394-1399` guard == body `:1112-1115`, both including `gfx1103` / `gfx1152`), row 7 (`ds4_kernels.cu:4413`, `:5077` prefixes over the `__GFX11__` / `__GFX12__` family-macro body at `:1092-1094`), row 8 (the v7 traps at `ds4_kernels.cu:4774`, `:5016` are CUDA-only; callers under `#if !defined(MAYA_USE_HIP)` at `:5169`), rows 9-12 (GLM, incl. the CDNA nuance in nit 2), row 13 (`exl3.cu:3459-3461` / `mm3_exl3.cu:2456-2458` prefixes over family-macro bodies `exl3.cu:2194`, `:2220`, `mm3_exl3.cu:1600`), row 14 (`test_hip_archs.py:44`). The startup guards check out too: `engines/qfn/src/core/device.cu:41-60`, `:224-247`, throw at `:307`; `src/ik2/ik2_main.cu:11099-11103` exact membership + RDNA3/4 requirement.
- **Paths / secrets**: nothing outside the repo, no secrets in the diff or the report. Commit messages carry no attribution lines; the REPORT was force-added past the shared `info/exclude` as the report states.

## Verification I ran (CPU-only, host `g++`, no GPU, no ROCm)

- Reproduced the coder's standalone check as `scratch/review_tc_ok_check.cpp` (gitignored): the post-fix HIP block verbatim against a stub `cudaGetDeviceProperties`, 19 arch names - the seven listed archs and their `:sramecc…:xnack-` suffixed forms take TC; `gfx1103`, `gfx1152`, `gfx90a`, `gfx1030`, `gfx942`, `gfx906`, `gfx1010`, empty take F32; `gfx12010` prefix-matches TC (nit 1, documented). All as intended. Compiles clean with `-Wall -Wextra`.
- Confirmed this host cannot do the HIP compile: no `hipcc` / `clang++` / `hipinfo` on PATH, no `third_party/llama.cpp` - so the report's delegation to mortar is correct, and `tools/hip_syntax_check.py` does cover `src/ds4/ds4_iq.cu` under all three variants (`:55-56`) and the hy4 copy (`:51-52`), as §6 claims.

## Left to the manager (GPU-host work, none run here)

1. `python tools/hip_syntax_check.py --rocm <ROCm install> --ggml third_party/llama.cpp --arch gfx1201 src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq.cu`
2. The same with `--arch gfx1100`.
3. Decide the merge target (report §7.1: cherry-pick `e8ffe319f` onto `saguaro/release/1.3.5`, or land on dev as it stands).
4. Optionally: the gfx1103 policy split (report §7.2) and a terminator-check hardening (nit 1) as follow-ups.