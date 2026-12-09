# REPORT - hip-arch-select-audit

**Task:** `PLAN-hip-arch-select-audit.md` - the AMD/HIP counterpart of the CUDA 12-09 lesson (on an RTX 3070 the host picked an `sm_80`-gated kernel by the device's compute capability while the image was built for an older arch, so the card ran a `__trap()` baked in at compile time). Read + compile only: for every RDNA3 / RDNA4 / CDNA path chosen at run time by the device's `gfx` name, what happens when the build's `--offload-arch` list lacks that gfx (built for `gfx1100`, run on `gfx1201`, or a generic target)? Read setup's HIP arch selection (`saguaro.py`) for a multi-GPU AMD box with mixed gfx. Fix guards where a wrong pick is possible. Hip syntax-check / compile on mortar for `gfx1201` + `gfx1100` only, no runs. REPORT with the list.
**Base:** the plan names `saguaro/release/1.3.5` (`d4762a34c`, v1.3.5-rc5). This branch was in fact cut from the dev line at `ec20e9978` ("Merge Saguaro 1.3.4 back into dev", `VERSION` = `1.3.5-dev`), and `release/1.3.5` is **not** an ancestor of it. The two edited files are **byte-identical** on both bases (`git diff --stat ec20e9978 saguaro/release/1.3.5 -- src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq.cu` is empty) and `release/1.3.5` carries the same `tc_ok` prefix bug (`ds4_iq.cu:1589`) and the same trap (`:1238`), so the fix below cherry-picks onto the plan's base with no conflict - see §7 question 1 for the exact command. The work was not rebased (unattended; the fix is committed and verified on the branch as it stands).
**Outcome:** one wrong-pick path found and fixed - `tc_ok()` gated the tensor-core `set_tc_kernel` on the `gfx11` / `gfx12` **prefix** while that kernel's device pass compiles to `__builtin_trap()` for any arch outside the build's exact WMMA list, so a `gfx1103` / `gfx1152` card on a mixed-WMMA build launched the trap. Fixed to the exact list (commit `e8ffe319f`), falling back to the F32 `set_kernel`, with one line saying why. Every other path the plan names is already correctly guarded - the build side, the QFN / ik2 startup guards, and the per-kernel exact-list or family-macro gates. Verified by a standalone host compile + a 14-arch logic run; the HIP compile is the manager's (no ROCm on this host). No GPU was used.

---

## 1. The question, and the answer

The hazard the plan names is specific: a runtime guard that selects a kernel by an **arch-name prefix** (`gfx11…`, `gfx12…`) while the kernel's **device pass** compiles to `__builtin_trap()` (or an empty body) for arches outside the build's exact WMMA list. A `gfx1103` or `gfx1152` card - a genuine gfx11 part - then passes the prefix gate and launches code that is not there. The trap is baked in at compile time, exactly as in the CUDA 12-09 case, and no run-time check downstream can see it.

**The answer: there was exactly one such path; it is fixed.** `tc_ok()` in `src/ds4/ds4_iq.cu` (and its `saguaro-hy4` twin `src/hy4/ds4/ds4_iq.cu`) gated the tensor-core `set_tc_kernel` on the `gfx11` / `gfx12` `gcnArchName` prefix, but that kernel's device pass is `__builtin_trap()` for every arch outside `DS4_ROCWMMA` = {gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200, gfx1201} - which excludes `gfx1103` and `gfx1152`. Fixed in `e8ffe319f` (§4).

Everything else the plan names is already safe, for one of three reasons (§3): the kernel body is gated by the `__GFX11__` / `__GFX12__` **family macro** (so every gfx11 / gfx12 part gets a real body and a prefix gate cannot reach a trap); the runtime guard is an **exact list** that matches the body's compile list; or the kernel is CUDA-only / has no trap and falls back inside.

## 2. How HIP arch selection works (what was read)

**Build side** (`saguaro.py`, `cmake/hip_backend.cmake`):

- `saguaro.py:137-142` defines the arch tiers - `HIP_ARCHS = ("gfx1100", "gfx1201", "gfx1151")`, `HIP_ARCHS_UNVALIDATED = ("gfx1030",)`, `HIP_ARCHS_WAVE64 = ("gfx908", "gfx906", "gfx942", "gfx950")` - filtered to what the box reports (`:1747`), sorted into the build's list (`:1867`), and handed to CMake as `-DCMAKE_HIP_ARCHITECTURES` (`:3469`).
- `cmake/hip_backend.cmake` validates each entry, strips any `:sramecc…:xnack-` suffix, exports the list to the sources as `MAYA_HIP_ARCHS`, and sets `MAYA_HAS_WMMA = 1` **only** when the list contains one of gfx1100 / gfx1101 / gfx1102 / gfx1150 / gfx1151 / gfx1200 / gfx1201.
- `tools/test_hip_archs.py` pins the rejection of malformed / unknown targets (`gfx12010`, `gfx90a`, `gfx1036`).
- **`gfx1103` and `gfx1152` are in none of setup's lists.** Reaching them needs a hand-set `CMAKE_HIP_ARCHITECTURES` - which is precisely the plan's "built for gfx1100, run on gfx1201, or a generic target" / mixed-gfx scenario, and the window in which the `tc_ok` bug below fires.

**Runtime side** - two defence layers, present or absent per engine:

1. **Startup guard** (the strongest): refuse to start when the card's gfx is not in the build's list.
   - QFN: `engines/qfn/src/core/device.cu` - `compiled_for` (`:41`), `arch_problem` (`:53`), `gpu_arch_problem` (`:224`), checked against `SAGUARO_HIP_ARCHS` (`:245`), throwing at `:307`; called from `device_main.cpp:59`.
   - ik2: `src/ik2/ik2_main.cu:11099-11100` - exact comma-delimited membership of the device's arch in `MAYA_HIP_ARCHS`, else `refuse("this build has no kernels for …")`; plus the RDNA3 / 3.5 / 4 requirement at `:11103` and the CUDA-side `sm_60` floor at `:11107` / `:11120`.
2. **Per-kernel guards.** The rule is stated once, in `engines/qfn/include/strata/kernels/gfx_arch.hpp:4-7`: *"a gfx11 part outside that list (gfx1152, …) gets an empty or trapping body. The runtime gates therefore match the SAME list, not the 'gfx11' prefix."* `gfx_arch_is` (`:16-19`) matches a name and requires a terminator (`'\0'` or `':'`), so `gfx1201:sramecc+-:xnack-` matches `gfx1201` and `gfx12010` does not.

A `gfx11` / `gfx12` **prefix** gate is therefore safe **only** when the kernel body is gated by the `__GFX11__` / `__GFX12__` **family macro** (`include/maya/kernels/rdna_wmma.hpp:11`, `MAYA_RDNA_WMMA = __GFX11__ || __GFX12__`), because then every gfx11 / gfx12 part - including `gfx1103` / `gfx1152` - compiles a real body. It is a trap selector when the body is gated by an exact list. The audit below classifies every path by that rule.

## 3. The list - every path the plan names

| # | Path (as named in the plan) | Runtime guard | Kernel-body gate | Verdict |
|---|---|---|---|---|
| 1 | QFN `sel_gfx12_device` / QSA selection - `engines/qfn/src/kernels/cuda/qsa_select.cu` | startup `compiled_for` / `arch_problem` + exact `gfx_arch_is_gfx11_wmma` / `gfx12_wmma` (`:674`, `:1449`; `STRATA_SEL_GFX12/GFX11` `:521-529`) | exact `__gfx1100__…__gfx1151__` / `__gfx1200__` / `__gfx1201__` | **Safe** - guard == body list, plus startup refusal |
| 2 | QFN gfx103x / gfx906 path | startup guard; `qsa_decode_attn.cu:900` exact `gfx906` + `warpSize == 64` | exact | **Safe** |
| 3 | QFN matrix-core prompt kernels - `engines/qfn/src/prefill/moe_fused_iq.cu`, `moe_fused.cu` | `hipFuncGetAttributes` + `fa.sharedSizeBytes >= 2*NW_ROWS*WLD` (`moe_fused_iq.cu:1281-1286`; `moe_fused.cu:633`) - the comment names the hazard ("has the trapping body, which hipFuncGetAttributes and the occupancy query still accept") and checks the **real loaded body** | exact list | **Safest** - a body-level check, not just an arch name |
| 4 | `SAGUARO_IK2_RDNA_*` - ik2 / hy4 RDNA kernels | startup `refuse("this build has no kernels for …")` (`ik2_main.cu:11099-11103`) | `MAYA_RDNA_WMMA` = `__GFX11__ ‖ __GFX12__` family macro (`rdna_wmma.hpp:11`) | **Safe** - all gfx11 / gfx12 get a real body |
| 5 | DS4 `set_tc_kernel` - `src/ds4/ds4_iq.cu`, `src/hy4/ds4/ds4_iq.cu` | `tc_ok()` - **was** the `gfx11` / `gfx12` prefix | `DS4_ROCWMMA` exact list (`ds4_iq.cu:24-44`, device list `:26-27`; no gfx1103 / gfx1152) -> `__builtin_trap()` elsewhere (`:1237-1238`; hy4 `:1156-1157`) | **Bug - fixed** (`e8ffe319f`, §4) |
| 6 | DS4 `ds4_gguf.cu` WMMA (`set_wmma` and friends) | `tc_ok()` exact list (`ds4_gguf.cu:1394-1399`) | body exact list incl. gfx1103 / gfx1152 (`:1112-1115`) | **Safe** - guard == body; the model #5 should have followed |
| 7 | DS4 `ds4_kernels.cu` index_score / attn_wmma | `gfx11` / `gfx12` prefix (`:4413`, `:5077`) | `__GFX11__` / `__GFX12__` family macro (`:1092-1094`; `:2184-2185` via `DS4_ATTN_WMMA`) | **Safe** - the prefix cannot reach a trap |
| 8 | DS4 `sparse_attn_v7*` | `attn_v7_now` / `attn_v7t4_now` return false on HIP (`:5038-5039`, `:5062-5063`); callers inside `#if !defined(MAYA_USE_HIP)` (`:5169`) | CUDA-only traps (`:4774`, `:5016`) | **Safe** - unreachable on HIP |
| 9 | GLM `glm_batch.cu` F16Q `mla_attn_f16q` | `mla_attn_path()` (`src/core/glm_prefill.cu:182-194`) -> `gb::mla_wmma2_supported()` -> `mla_wmma2_arch()` exact list (`glm_batch.cu:2039-2062`) | `MAYA_ROCWMMA` exact list (`:13-16`), trap `:1664-1665` | **Safe** - guard == body list; gfx1103 / gfx1152 take path 3 (F32) |
| 10 | GLM `glmd_batch.cu` | `index_score_wmma_fits` / `mla_prompt_h64_fits` false on HIP; `mla_prompt_rdna_ok` (`:1905-1911`) -> `rdna_wmma_device()` exact list (`:1886-1895`) | body exact list (`:1172-1173`) | **Safe** |
| 11 | GLM `glmd_dec.cu` | `rdna_dec_cfg()` (`:588-590`) exact list + terminator check (`gcnArchName[7]` is `'\0'` or `':'`) | body exact list (`:241`) | **Safe** - the strictest string match in the tree |
| 12 | GLM `glm_fast.cu` MV RDNA | `mv_rdna_device()` (`:5566`) `gfx11` / `gfx115` / `gfx12` prefix | sudot4 fast path exact list (`:2194`); **no trap** - a non-listed arch falls back inside the kernel | **Safe** - at most a perf note for gfx1152 (§7 question 4) |
| 13 | `exl3.cu` / `mm3_exl3.cu` | `gfx11` / `gfx12` prefix (`exl3.cu:2693`, `:3459`, `:3511`; `mm3_exl3.cu:2457`) | `__GFX11__` / `__GFX12__` family macro (`exl3.cu:305`, `:417`, `:490`, `:2194`, `:2220`) | **Safe** |
| 14 | Build-side list + validation (`saguaro.py`, `cmake/hip_backend.cmake`, `tools/test_hip_archs.py`) | n/a | n/a | **Sound** (§2) |

The decisive classification rule, applied throughout: a prefix gate is dangerous **only** when the body is gated by an exact list (row 5); a prefix gate over a family-macro body is safe (rows 4, 7, 13); an exact-list guard over an exact-list body is safe (rows 1, 2, 6, 9, 10, 11); and a CUDA-only or trap-free kernel is safe regardless (rows 8, 12).

## 4. The bug found and fixed - `tc_ok()` prefix vs trap body (commit `e8ffe319f`)

**Mechanism (before the fix).** `set_tc_kernel`'s device pass is `__builtin_trap()` for any arch outside `DS4_ROCWMMA`:

```
// src/ds4/ds4_iq.cu:1237-1238
#if defined(MAYA_USE_HIP) && !DS4_ROCWMMA
    __builtin_trap();   // (a device pass for a card without WMMA: never launched there - tc_ok)
```

`DS4_ROCWMMA` is set from the device-compile arch list at `:24-27` - the same seven names, no `gfx1103` / `gfx1152`. But `tc_ok()` gated on the prefix:

```
// src/ds4/ds4_iq.cu, before e8ffe319f
const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
```

`gfx1103` and `gfx1152` are gfx11 parts, so they passed. `tc_ok()` returns false early on a build with **no** WMMA arch (`:1574-1575`, `#if defined(MAYA_USE_HIP) && !MAYA_HAS_WMMA`), so the bug window is exactly a **mixed build** - one that carries a WMMA arch (so `MAYA_HAS_WMMA = 1` compiles the trapping `set_tc_kernel`, gated at `:1229`) beside a `gfx1103` / `gfx1152` card. That is the plan's scenario. The dispatch (`launch_set`, `:1798-1813`) falls back to the F32 `set_kernel` when `tc_ok()` is false, so the correct behaviour for those parts is the F32 kernel - which is what the prefix gate prevented.

**The fix.** Replace the prefix with the exact list, mirroring the sibling `ds4_gguf.cu:1394-1399` (whose comment already names this as the model), with one line saying why and falling back to the generic kernel - exactly the plan's "one line saying why, fall back to the generic kernel":

```
// src/ds4/ds4_iq.cu:1586-1597 (after)
#if defined(MAYA_USE_HIP)
        cudaDeviceProp p{};
        bool ok = false;
        // (an exact list, not the "gfx11" / "gfx12" prefix: a gfx11 / gfx12 part outside DS4_ROCWMMA's - gfx1103, gfx1152 -
        //  compiles set_tc_kernel's trap, which the prefix selected; the list leaves it to the F32 kernel below)
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess)
            for (const char* g : {"gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"})
                ok = ok || std::strncmp(p.gcnArchName, g, 7) == 0;
#else
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7;
#endif
```

The CUDA branch (`sm >= 7`) is unchanged. The braced range-for needs `<initializer_list>`, which arrives through `ds4_iq.cu:50-57`'s unconditional standard includes (`<algorithm>` … `<utility>`) - verified present in every target, including `saguaro-mm3`'s `MAYA_DS4_IQ_ONLY` and the `saguaro-ling` variant; the sibling `ds4_gguf.cu:1398` uses the same form with no direct include.

**Blast radius.** `gfx1103` / `gfx1152` are in none of setup's arch lists (§2), so this fires only on a hand-set `CMAKE_HIP_ARCHITECTURES` build - but that is exactly the mixed-gfx case the audit was asked about, and the failure is a hard crash (`__builtin_trap`), not a wrong answer.

## 5. Tests run (CPU / compile-only - no GPU touched)

The plan names no Python test modules, and none were run; no GPU work was done. What was run:

- **Standalone syntax + logic check** (host, needs no ROCm). The changed `tc_ok()` block was extracted verbatim into `scratch/tc_ok_check.cpp` (gitignored) against a stub host API (`cudaGetDeviceProperties`, `cudaDeviceGetAttribute`, …) and the real file's include set.
  - `g++ -std=c++17 -Wall -Wextra -fsyntax-only` -> **clean** (the only warning is a stub-only `-Wunused-function` for `cudaDeviceGetAttribute`, which feeds the `#else` CUDA branch this host never compiles; the real file's context does not produce it).
  - Run over 14 `gcnArchName` values -> **14/14 correct**: `gfx1100`, `gfx1101`, `gfx1102`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`, and the suffixed `gfx1201:sramecc+-:xnack-` and `gfx1100:srnecc+-` take the TC path; `gfx1103`, `gfx1152`, `gfx90a`, `gfx1030`, `gfx942` take the F32 path. The suffixed forms confirm the 7-char `strncmp` matches the base name and ignores the `:sramecc…:xnack-` tail, as `gfx_arch_is` does.
- **Not done here:** the HIP compile. This host (`mangonel`) has no ROCm clang on `PATH`, no `third_party/llama.cpp`, and `third_party/ggml` lacks the `ggml/include` layout `tools/hip_syntax_check.py:79` requires. The plan assigns the compile to mortar (§6).

## 6. Compile checks left to the manager (mortar - gfx1201 + gfx1100, no runs)

The plan's "hip syntax-check / compile on mortar for gfx1201 + gfx1100 only (no runs)". `tools/hip_syntax_check.py` runs ROCm's clang `-fsyntax-only` (host and device passes, no GPU, no link); passing the two edited files checks just them:

```
python tools/hip_syntax_check.py --rocm <ROCm install> --ggml third_party/llama.cpp --arch gfx1201 src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq.cu
python tools/hip_syntax_check.py --rocm <ROCm install> --ggml third_party/llama.cpp --arch gfx1100 src/ds4/ds4_iq.cu src/hy4/ds4/ds4_iq.cu
```

The tool checks `src/ds4/ds4_iq.cu` under all three of its target variants automatically - plain, `-DMAYA_DS4_IQ_ONLY` (saguaro-mm3), and the `saguaro-ling` minimal-forms build (`hip_syntax_check.py:55-56`) - and the hy4 copy under hy4's variant (`:51-52`). `--ggml` must point at the llama.cpp whose `ggml/include` exists (`:11`, `:79`). Expected: clean on both arches. The change is host-side C++ (a string-match loop) with no new device code, so the compile risk is minimal; the device-pass trap it guards is unchanged.

## 7. Open questions / notes

1. **Base mismatch (the plan's base vs this branch).** The plan names `saguaro/release/1.3.5` (`d4762a34c`); this branch is on the dev line (`ec20e9978`, `VERSION` `1.3.5-dev`), and `release/1.3.5` is not an ancestor. The fix was **not** rebased (unattended; "don't start over"; the commit is verified as it stands). Because the two edited files are byte-identical on both bases and `release/1.3.5` carries the same bug, landing the fix on the plan's base is a clean cherry-pick:
   ```
   git cherry-pick e8ffe319f        # onto saguaro/release/1.3.5 - no conflict (files identical)
   ```
   The manager should confirm the intended merge target. (The sibling `qsa-tc-sm86` task fast-forwarded `ec20e9978..d4762a34c` to the plan's base before committing; this branch did not.)
2. **gfx1103 policy is inconsistent across engines.** QFN's `gfx_arch_is_gfx11_wmma` **includes** gfx1103 (`engines/qfn/include/strata/kernels/gfx_arch.hpp:24`), while DS4's `DS4_ROCWMMA` and `cmake/hip_backend.cmake`'s `MAYA_HAS_WMMA` list **exclude** it. Both are internally consistent (guard == body), so neither is a bug - but if DS4's rocWMMA kernels in fact support gfx1103, adding it would be a perf win; if not, QFN including it should be checked against QFN's own build list. Needs someone who knows the silicon / rocWMMA support matrix.
3. **Engines without a startup guard.** QFN and ik2 refuse to start when the card's gfx is not in the build (`compiled_for` / `MAYA_HIP_ARCHS` membership). maya, GLM, DS4, mm3, hy4 and ling have no such startup check; they rely on the per-kernel guards (all verified safe in §3) and the serve layer's `HIP_VISIBLE_DEVICES` restriction (`serve/server.py:3571-3579`, mirrored in the generated `serve/qfn_engine.py`). Defensible, but a startup guard would turn a silent F32 fallback - or a future trap - into a clear message. Out of this plan's scope; noted.
4. **gfx1152 perf note in `glm_fast.cu`.** `mv_rdna_device()`'s prefix gate (`:5566`) selects `mv_rdna_kernel` on gfx1152, whose sudot4 fast path is exact-list only (`:2194`); the kernel falls back inside, so there is no trap - just a possibly slower pick than the portable path would give. Cosmetic; left alone.

## 8. Files changed / commits

- `e8ffe319f` - `src/ds4/ds4_iq.cu` and `src/hy4/ds4/ds4_iq.cu`: `tc_ok()`'s HIP branch, `gfx11` / `gfx12` prefix -> the exact `DS4_ROCWMMA` list, with one line saying why and the F32 `set_kernel` as the fallback. 2 files, +12 / -4.
- this REPORT, force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way); the PLAN stays uncommitted.

Files: `src/ds4/ds4_iq.cu`, `src/hy4/ds4/ds4_iq.cu`. Nothing else touched - no generated file (`serve/qfn_engine.py`), no build file, no test. `scratch/tc_ok_check.cpp` (the syntax / logic check) is gitignored and not committed.