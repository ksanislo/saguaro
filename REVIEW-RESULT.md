# REVIEW-RESULT — arch14-d-cpu-dispatch (review of `ec20e9978..HEAD`)

**Verdict: MERGE-WITH-NITS.**

## Scope

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` is two new files, 538 insertions, no deletions:

- `docs/design/arch14/D-cpu-dispatch.md` (new, 438 lines, commit `12a7ce3d7`) — the runtime-CPU-dispatch design.
- `REPORT-arch14-d-cpu-dispatch.md` (new, 100 lines, commit `f928615a0`) — the coder's report.

No code, no build files, no tests touched — consistent with the plan ("DESIGN ONLY ... No builds, no GPU
runs") and with the report. Base `ec20e9978` is an ancestor of HEAD; branch `saguaro/q1-arch14-d-cpu-dispatch`
as claimed.

## Checklist (per REVIEW-BRIEF.md)

- **Correctness bugs:** no code in the diff, so none possible in behaviour. The design's load-bearing factual
  claims were re-verified against the tree (~60 citations spot-checked; all resolve):
  - both gap claims hold in source — MM3: `src/mm3/mm3_host.cpp:11-56` (`dot`/`rms_rows` `target("avx2,fma")`,
    `sum_into` `target("avx2")`, `pause()`), no CPUID probe anywhere in `src/mm3`, caller `src/mm3/mm3_tp.cu:203-205`
    ungated; DS4 all-reduce: `src/ds4/ds4_host_ar.cpp:63-82` (`target("avx2,f16c")` under `HAR_X86`, scalar loop
    `:77-82` is the vector loop's tail handler), sole caller `src/ds4/ds4_kernels.cu:5669` ungated.
  - probe families: all thirteen qfn probe names at the cited lines (`engines/qfn/src/kernels/cpu/expert_layout.cpp`
    `cpu_isa_cap:26`, `cpu_avx512_ok:42`, `cpu_avx512bw_ok:77`, `cpu_avx2_ok:111`, `cpu_avx1_ok:146`,
    `cpu_sse42_ok:174`, `isa_floor_build:189`, `cpu_gather_fast:220`, `cpu_gather_fast_here:242`,
    `cpu_avxvnni_ok:261`, `cpu_name:276`, `cpu_features:323`, `cpu_require_expert_support:346`); maya
    (`src/kernels/cpu/expert_layout.cpp:29/61/96/131`); engine probes `iq_isa` (`src/ds4/ds4_iq_cpu.cpp:76`),
    `detect()/pick_tier()/measure_tier()` (`src/ds4/ds4_gguf_cpu.cpp:219/273/287`), `tier_mask()/detect_tier()`
    (`src/kernels/cpu/exl3_cpu.cpp:1147/1159`), `isa_level()` (`src/ik2/ik2_cpu.cpp:20`).
  - env semantics: `SAGUARO_FORCE_ISA` cap mapping 3/2/1/0 and the warn-and-ignore at qfn `:36`; `SAGUARO_FORCE_AVX2`
    in the AVX-512 probes (maya `:31`, qfn `:44/:79`); qfn's `cpu_avx2_ok` requires F16C, maya's does not; both
    `cpu_avx512_ok` require VNNI+VBMI + XCR0 0xE6; the per-thread CPUID 0x1Ah gather check (qfn `:242-260`);
    `SAGUARO_FORCE_ISA` honoured only in qfn today — all as the design states.
  - build knobs: `SAGUARO_ISA_FLOOR`/`SAGUARO_PORTABLE` (`engines/qfn/CMakeLists.txt:38-52`), `MAYA_PORTABLE`
    (`CMakeLists.txt:26`), `GGML_NATIVE`/`win_cpu_guard` (`CMakeLists.txt:2192-2215`), `MAYA_CPU_X86` split
    (`CMakeLists.txt:2219-2225`, with `portable.cpp` at `:2122`), `MAYA_CPU_VNNI_EMULATE` + the Rocky 9 GCC 11 /
    binutils 2.35 comment (`CMakeLists.txt:2136-2146`), icx `/clang:` fixups (`CMakeLists.txt:2660-2671`), qfn's
    `SAGUARO_HAVE_AVXVNNI_INTRINSICS` compiler probe (`engines/qfn/CMakeLists.txt:1847-1871`), the ISA_FLOOR ggml
    settings (`:1898-1920`), the #1699 and #1235 comments — all present as described.
  - test surface: every cited test exists — `router_dot_parity(_avx)`, `iq_avx2_parity(_iq3s_mt1)`,
    `iq_avx1_parity`, `kq_avx1_parity`, `q8k_quant_parity(_avx)`, `tq_cpu_parity(_avx2)`, `q2_bitplane_parity`,
    `native_hadamard_test`, `dequant_q5_1_test`, `df2_head_q4_test` (qfn `:1988-2046`); `nvfp4_cpu_parity` (qfn
    `:2438`); `expert_multi_test` SKIP 77 (qfn `:2556`); `native_split_test`/`native_rows_exact_test`/
    `ds4_iq1_rows_nopdep`/`_measured`/`ling_gu_clamp_test`/`ds4_markov_q8_test` (root `:2273-2300`);
    `isa_guard_check` SKIP 77 (qfn `:2644-2652`); the SDE `hsw`/`adl` five-test loop (qfn `:2654-2667`, chip list at
    `:2655`); `dequant_bf16_test` 38 GB comment (qfn `:2546-2551`). The "trapped host-only tests" claim holds:
    `ds4_mx_rows`/`ds4_iq512_rows(_default)`/`ds4_iq_avx1_rows(_default)` sit inside
    `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` at `CMakeLists.txt:690-2075` (block boundaries verified).
  - dispatch models: `src/kernels/cpu/native_expert.cpp` `pick_rows():106-150` with `SAGUARO_NO_IQ512/IQ256/IQ128`
    and the `glm_cpu_bench` comment at `:114`, `pick_rows1():159`; qfn `native_expert.cpp` `tq_rows_own():38`,
    dispatch `:295-314`, trellis `:341-345`, nvfp4 `:381-388/:459-464`; `generate.cpp` floor walk `:4245-4275` and
    the `cpu_require_expert_support()` call at `:4457`.
  - tooling/platform: `engines/qfn/tools/check_isa_guard.py` exists (capstone/pefile Windows path at `:147-153`);
    `engines/qfn/metal/include/metal_compat/cpuid.h` reads every leaf as zero; `engines/qfn/cmake/hip_backend.cmake:117-120`
    (ROCm clang++ as the Windows HIP host); all sibling inventory branches (`saguaro/q1-arch14-cpu-simd`,
    `-build-flags`, `-gpuless-ci`, `-summary`, `-plan-draft`) exist locally, so the design's cross-branch citations
    are resolvable.
- **Feature-OFF behaviour unchanged (byte-identical paths):** N/A — no code path changed; the diff is documentation
  only.
- **Locks / threads / stdout interleaving:** N/A for this diff. (Design-side note: the `cpu_caps` singleton spec,
  D-cpu-dispatch.md:132-145, says "filled once, at first use (static init / call_once)" and keeps the per-core
  gather check out of the singleton (§4.4, D-cpu-dispatch.md:163-165) — consistent with today's `static const`
  initialiser pattern and with `std::call_once` already used in `native_expert.cpp:147`. No nested-acquire hazard
  introduced on paper.)
- **Generated file `serve/qfn_engine.py`:** untouched by this diff; no generator source changed either. N/A.
- **Tests that exercise the change:** the plan names no test module (design-only), so none were run. The design's
  §9 test plan is grounded entirely in test infrastructure that exists today (verified above); its two new tests
  (`cpu_caps_test`, `dispatch_table_test`) and the FORCE_ISA CI matrix are implementation-phase obligations, not
  gaps in this diff.
- **No paths outside the repo, no secrets:** grep of both committed files found no absolute paths outside the
  worktree, no tokens/keys/passwords; all references are repo-relative paths, env-var names and branch names.
- **Plan/report conformance:** the diff matches the report's "Files" section exactly (two files, the claimed
  commits, 438/100 lines). One process deviation — see N5 below.

## Findings

### Minor (documentation accuracy; no action required to merge)

- **N1** — D-cpu-dispatch.md:254 (§7.1): "`dot` already has a scalar tail at `:24`". The scalar tail loop is at
  `src/mm3/mm3_host.cpp:26-27`; `:24` is the accumulator store. Off by two lines; the claim (a scalar tail exists)
  is true.
- **N2** — D-cpu-dispatch.md:289 (§7.5): cites `ds4_gguf_cpu.cpp:31` for the empty MSVC `MX_TARGET` macro. The empty
  `#define MX_TARGET(s)` is at `src/ds4/ds4_gguf_cpu.cpp:30` (`:31` is `#endif`). Off by one. (The sibling citations
  in the same sentence check out: `ds4_iq_cpu.cpp:43` is the empty `IQ_AVX2`, `exl3_cpu.cpp:40-51` and
  `iq_avx1.cpp:20` are the empty/false MSVC paths.)
- **N3** — D-cpu-dispatch.md:22, :284, :321 (§1/§7.4/§8): `MAYA_IQV_SPLIT` is described as a CMake knob/"option" to
  "drop", but it is a `COMPILE_DEFINITIONS` (`CMakeLists.txt:2241/2245`, consumed at
  `src/kernels/cpu/iq2v_rows.cpp:57`, `src/kernels/cpu/iq3v_rows.cpp:59`); there is no `option(MAYA_IQV_SPLIT ...)`,
  and the `_z.cpp` split files are already compiled unconditionally under `if(MAYA_CPU_X86 AND MSVC)`
  (`CMakeLists.txt:2239`). The fold's intent (the split is the unconditional MSVC encoding) matches reality; the
  "drop the option" wording has no referent today.
- **N4** — D-cpu-dispatch.md:335-336 (§9.1): the parity-herd citation ranges (qfn `:1988-2046`, `:2534-2679`; root
  `:2273-2300`, `:2464-2518`) miss `nvfp4_cpu_parity`, which lives at `engines/qfn/CMakeLists.txt:2438-2439`. The
  test exists; the citation range is ~100 lines short.

### Process (disclosed; manager awareness)

- **N5** — The plan says "Commit the doc only ... never commit REPORT/PLAN files", yet the diff also commits
  `REPORT-arch14-d-cpu-dispatch.md` (`f928615a0`). The report itself discloses the conflict (REPORT-...md:98-100)
  and follows the sibling-branch house pattern: force-added past the shared exclude, which is real
  (`.git/info/exclude:855` names `REPORT-arch14-*.md`; verified via `git check-ignore --no-index`, not read).
  The run instructions require committing the report, so this is a workflow-level conflict resolved per house
  precedent. Flagging for the record, not as a coder error.

## Tests run / GPU

None. The plan is design-only and names no test module, so per the run rules none was run; nothing was built. No
GPU command of any kind was executed (no CUDA/HIP binaries, no engine, no nvidia-smi). Verification was source
reads and git reads inside this worktree only; temp output was not needed (nothing written outside the repo; this
file is the only artefact).

GPU obligations left to the manager: this design-only diff creates none. The implementation steps will owe the
list already recorded in the design's §9.3 and echoed in the report (per-tier expert-lane benches on real boxes
before/after the table unification, the GPU-gated parity herd, optional SDE-in-pipeline runs) — nothing new to
add here.

## Verdict rationale

No code changed, so no correctness, locking, threading, generated-file or feature-OFF risk exists in this diff.
The design is factually accurate against the tree on every load-bearing citation checked (~60, all resolving),
including both claimed gaps, the probe families, the env semantics, the knob inventory and the test surface. The
four minor findings are one-to-two-line citation slips and one loose wording; none changes a design decision.
MERGE-WITH-NITS.