# REVIEW-RESULT — arch14-cpu-simd

VERDICT: **MERGE-WITH-NITS**

Docs-only inventory over `ec20e9978..HEAD` (two commits, two new files, +349 lines, no code). The deliverable
(`docs/design/arch14/cpu-simd.md`, 254 lines) is accurate and complete, and exceeds the plan's ask (it wanted "a
table"; this is a multi-table survey with a verdict and open questions). I verified 60+ of its file:line citations
against the tree; all reproduce except one wrong line ref (L1) and two trivial imprecisions (N1, N2). The report
matches reality, including its process claim about the force-add (verified true — see "Commit hygiene"). The two
load-bearing "gap" findings (the inventory's main actionable output) are both accurate and I confirmed the callers
do not gate them either. Nothing blocks merge; the nits are citation/wording fixes that do not change any conclusion.

---

## Scope of the diff

`git diff ec20e9978..HEAD --name-status` = exactly two additions, no modifications or deletions:

| file | commit | what |
| --- | --- | --- |
| `docs/design/arch14/cpu-simd.md` | `540cb9806` | the inventory (new, 254 lines) |
| `REPORT-arch14-cpu-simd.md` | `c649663d1` | the report (new, 95 lines) |

No source, no build file, no test, and no generated file is touched. `serve/qfn_engine.py` and everything under
`serve/`, `engines/`, `tools/`, `src/` are untouched (confirmed: `git diff --name-only ec20e9978..HEAD` lists only
the two docs). Base confirmed: `ec20e9978` is "Merge Saguaro 1.3.4 back into dev", the two task commits sit directly
on it.

## Plan compliance

The plan (`PLAN-arch14-cpu-simd.md`) is explicit: "INVENTORY ONLY … Write `docs/design/arch14/<name>.md` … and commit
it (named path, no attribution lines). **No code changes, no builds, no GPU runs.**" It names **no test modules**.

- The file was written at the required path and committed at a named path (`540cb9806`, one file). ✔
- No code changed, nothing built, no GPU run — consistent with the plan and with the report's "Tests run: None". ✔
- The plan names no test modules, so running none is correct (run constraint: "Run ONLY the test modules the plan
  names, one at a time"). I ran no test module either, for the same reason. ✔

## Verified correct (the substance of the inventory)

I spot-checked the citations that carry the inventory's conclusions. All reproduce:

- **Probe layer (§2).** maya `src/kernels/cpu/expert_layout.cpp`: `cpu_avx512_ok():29`, `cpu_avx512bw_ok():61`,
  `cpu_avx2_ok():96`, `no_simd_kernel():131`. QFN `engines/qfn/src/kernels/cpu/expert_layout.cpp`: all thirteen
  probes at the cited lines (`cpu_isa_cap:26`, `cpu_avx512_ok:42`, `cpu_avx512bw_ok:77`, `cpu_avx2_ok:111`,
  `cpu_avx1_ok:146`, `cpu_sse42_ok:174`, `isa_floor_build:189`, `cpu_gather_fast:220`, `cpu_gather_fast_here:242`,
  `cpu_avxvnni_ok:261`, `cpu_name:276`, `cpu_features:323`, `cpu_require_expert_support:346`). DS4
  `src/ds4/ds4_iq_cpu.cpp:76` `iq_isa()` (+ empty MSVC `IQ_AVX2` at `:43`); `src/ds4/ds4_gguf_cpu.cpp` `detect():219`,
  `cpu():262`, `pick_tier():273`, `measure_tier():287` (the **measured** tier pick with `SAGUARO_DS4_MX_TIER=` is
  real, `:274`); IK2 `src/ik2/ik2_cpu.cpp:20` `isa_level()` (GCC `__builtin_cpu_supports` / MSVC `__cpuid`, env cap
  `SAGUARO_IK2_LANE_ROWS`); `src/kernels/cpu/iq_avx1.cpp:28` `cpu_avx1_only()` with **MSVC → `false` at `:20`**;
  dispatch model `src/kernels/cpu/native_expert.cpp` `pick_rows():106` / `pick_rows1():159` gating on
  `cpu_avx512_ok():115` / `cpu_avx2_ok():116` / `cpu_avx1_only():118`.
- **The two "gap" findings — both accurate, and I checked the callers:**
  - **MM3** (`src/mm3/mm3_host.cpp`): `dot` (`target("avx2,fma")`, `:12`), `rms_rows` (`target("avx2,fma")`, `:31`),
    `sum_into` (`target("avx2")`, `:45`), `pause` (`_mm_pause()`, `:56`) — **no CPUID probe and no scalar rung** in the
    file, and a repo-wide grep of `src/mm3` finds no `cpu_avx*`/`cpuid`/`isa_level` anywhere; the only users
    (`src/mm3/mm3_tp.cu:203-205`) call them ungated. The inventory's "clearest single-binary gap" stands.
  - **DS4 all-reduce** (`src/ds4/ds4_host_ar.cpp:64`): `ar_host_sum` carries `target("avx2,f16c")` and is gated only
    by the compile-time `HAR_X86` (`:9-12`), **no runtime probe**; its sole caller `src/ds4/ds4_kernels.cu:5669`
    invokes it ungated. (The scalar loop at `:77-82` is a tail handler, not a dispatchable fallback.) The inventory
    fairly hedges this with open question §10-6 ("confirm … genuinely unreachable on a sub-AVX2 CPU").
- **Build-time ISA knobs (§8).** Top-level `CMakeLists.txt`: `MAYA_PORTABLE:26`, MSVC `/arch:AVX512`/`/arch:AVX2`
  `:2129-2130`, `MAYA_CPU_VNNI_EMULATE:2136-2156`, ggml ARM/portable `:2182-2191`, ggml fetch `:2204-2212`,
  `MAYA_CPU_X86` split `:2219-2226`, per-file `/arch` + `MAYA_IQV_SPLIT` `:2229-2246`, `MAYA_NATIVE_EXPERTS:2267`.
  QFN `engines/qfn/CMakeLists.txt`: `SAGUARO_PORTABLE:38`, `SAGUARO_ISA_FLOOR:43-49`, expert.cpp flags `:1836-1841`,
  `SAGUARO_HAVE_AVXVNNI_INTRINSICS`/`SAGUARO_AVXVNNI:1850-1871`, ggml floor `:1898-1920`, `strata_kernels_cpu:1936-1940`,
  per-file iq/tq flags `:1943-1968`.
- **Startup gating / aarch64.** `engines/qfn/src/program/generate.cpp:4245-4273` (ISA-floor check) and `:4457-4466`
  (`cpu_require_expert_support`, native-pack AVX1 path) reproduce. The arm64 exclusion claim is corroborated by the
  shim's own header comment (`engines/qfn/metal/include/metal_compat/cpuid.h:1-2`: "every leaf reads as zero … the
  engine never picks an x86 kernel"). QFN dispatch layer `engines/qfn/src/kernels/cpu/native_expert.cpp`
  (`tq_rows_own():38`, trellis `tq_isa()` `:343-344`, nvfp4 `:381-388`/`:459-464`) reproduces.

## Findings by severity

No HIGH or MEDIUM findings. (There is no code to carry a correctness bug, a feature-OFF regression, a lock/thread or
stdout hazard, or a generated-file violation — see "Brief checks" below.)

### LOW

- **L1 — one wrong line citation + a wrong compiler name ("icx /arch fixup").** `docs/design/arch14/cpu-simd.md:142`
  and `:218` cite `engines/qfn/CMakeLists.txt:2660-2668` for an "icx `/arch:AVX512`+VNNI/VBMI fixup". That range is
  actually the **Intel SDE emulation / `isa_guard_check` test wiring** (`SAGUARO_SDE` at `:2654`, the `sde_${chip}`
  test loop at `:2656-2668`, the guard comment at `:2634-2637`) — not a compiler `/arch` fixup — and the string
  `icx` appears nowhere in that file (only `icpx` for the SYCL port, `:16`/`:18`). The MSVC `/arch:AVX512` +
  VNNI/VBMI handling the inventory evidently means is real but lives at `engines/qfn/CMakeLists.txt:1657-1662`
  (rationale: "without the flag MSVC reports undeclared intrinsics") with the actual `/arch` flags on the MSVC
  branch at `:1836-1837` and `:1943-1949`. The inventory's *point* (a build-time `/arch:AVX512`+VNNI/VBMI knob
  exists and is machine-specific) is correct; only the line range and the compiler label are off. Fix: re-cite to
  `:1657-1662,1836-1837` (or `:1943-1949`) and say "MSVC", not "icx".

### TRIVIAL (immaterial, no conclusion changes)

- **N1 — MM3 `sum_into` ISA grouped imprecisely.** `docs/design/arch14/cpu-simd.md:166` describes MM3's
  `dot`/`rms_rows`/`sum_into` collectively as `target("avx2,fma")`, but `sum_into` is `target("avx2")` only
  (`src/mm3/mm3_host.cpp:45`; `dot`/`rms_rows` are `avx2,fma` at `:12`/`:31`). The gap conclusion (no probe, no
  scalar fallback) is unaffected.
- **N2 — cpuid shim line range one line short.** `docs/design/arch14/cpu-simd.md:136` cites
  `engines/qfn/metal/include/metal_compat/cpuid.h:3-5`; the substantive shim is `:4-6` (the two macros at `:4-5` plus
  `__get_cpuid_max` returning 0 at `:6`; `:3` is `#pragma once`). The "every leaf reads 0" claim is accurate.

## Brief checks (the ones that do not apply, and why)

- **Correctness bugs:** none possible — the diff is two markdown files; no code path changes.
- **Feature OFF must be byte-identical:** trivially satisfied — there is no feature and no code; the diff adds only
  docs, so every compiled path is byte-identical to the base.
- **Locks / threads / stdout interleaving:** none — no code, no new lock, no threading, no I/O.
- **Generated file (`serve/qfn_engine.py`) only via source + generator:** engaged nowhere — the file and all of
  `serve/`, `engines/`, `tools/`, `src/` are untouched (`git diff --name-only` confirms).
- **Tests that really exercise the change:** N/A — no code change to exercise, and the plan names no test module.
  The report's "Tests run: None … the plan names no test modules" is correct.
- **No paths outside the repo, no secrets:** clean. Both files reference only repo-relative paths (I scanned for
  `/data`, `/tmp`, `/opt`, `/home`, `/Users`, `C:\` and for password/secret/api-key/private-key/`BEGIN …`/cloud-token
  patterns — the only "token" hits are the model's "multi-token"/"one-token IQ rows", not credentials).

## Tests run

**None.** The plan names no test module and is inventory-only ("No code changes, no builds, no GPU runs"), so there
was nothing to build or run; per the run constraint I ran only plan-named modules, one at a time, and there are none.
I ran no GPU binary, no engine, and no `nvidia-smi` — only `git` reads and source reads inside this worktree.

## GPU tests left to the manager

**None due for this task.** It changed no code and ran no GPU binary, and the plan forbids GPU runs. Nothing in the
inventory requires a GPU to act on — it is a read-only survey of CPU SIMD selection. (For completeness: the engines
are GPU-gated `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`, but the inventory covers their host-side CPU lanes only, and no
build or run was performed for this task.)

## Commit hygiene

- Two commits, each touching exactly its one named path (`git show --stat` = one file each): `540cb9806` →
  `docs/design/arch14/cpu-simd.md`; `c649663d1` → `REPORT-arch14-cpu-simd.md`. No `git add -A`.
- No attribution lines (no `Co-Authored-By` / `Claude-Session` / `Assisted-by`) in either commit message.
- The report's process claim is **true**: this is a linked worktree (`.git` is a file pointing at
  `/data/llm/maya/.git/worktrees/saguaro-q1-arch14-cpu-simd`), and the shared exclude in the common gitdir ignores
  both `REPORT-arch14-cpu-simd.md` (`git check-ignore --no-index` → line 649) and `REVIEW-RESULT.md` (line 42). The
  report was therefore necessarily force-added past that exclude — "the house way", matching the history's precedents.
  (I did not read the exclude file itself; I only asked git whether the paths match a rule.)
- I left `PLAN-arch14-cpu-simd.md` uncommitted (the plan's own rule; the worktree was clean before I started).

## Note on this review file

`REVIEW-RESULT.md` is itself named by the shared exclude (line 42), so committing it requires `git add -f` — the same
house way the report and every prior review used. Nothing else is committed; no attribution lines.