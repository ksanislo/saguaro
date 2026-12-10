# REVIEW-RESULT-port-t4-int8-prompt

MERGE-WITH-NITS

Range reviewed: `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` — two commits, `7034af998d` (the port:
`engines/qfn/src/prefill/moe_fused_iq.cu` +23/-2, `CHANGELOG.md` +1/-2, `NOTICE.md` +6) and `365e4cf8a5` (the report),
against `PLAN-port-t4-int8-prompt.md` and `REPORT-port-t4-int8-prompt.md`. `serve/qfn_engine.py` is untouched (the
generated-file rule is not engaged). No correctness bug found; switch-OFF behaviour is unchanged; no lock, thread or
stdout issue; no path outside the repo and no secret in the diff. Nits and info below, then what I verified myself,
then the manager's GPU batch (nothing on a GPU was run here).

## Findings

**NIT-1 — the compile check covered one of the two shape TUs the build compiles.** The report's sm_75 check compiled
only `moe_fused_iq_qwen4.cu` (REPORT:105-110, "the only TU" — true of `#include`s, but `engines/qfn/CMakeLists.txt:2160`
also compiles `moe_fused_iq.cu` directly, as the Flash-Next shape's copy, `kernel_geo.hpp:71-86`). I compiled that TU
myself at sm_75: rc 0, with 4 unused-function warnings (`has_min` `moe_fused_iq.cu:109`, `kq_on` :1340, `f16_gu` :1348,
`f16_d` :1351 — all HIP-only helpers, unreferenced in a CUDA build) — and the base commit `39e2655b4f`'s copy of the
file emits the same 4, so they are pre-existing and this change adds no warning in either TU. The report's "zero
warnings" is accurate for the TU it compiled; the second TU's state is undisclosed (harmless: the build evidently does
not treat these as errors, or the base would not build either).

**NIT-2 — two stale comments the change makes inaccurate (logic still correct).**
`engines/qfn/tests/cuda/prefill_fused_iq_test.cpp:694-695` ("on Turing that is the only pair set up") and :708
("(Turing: the Q2_0 pair only)") describe the pre-change world; with `SAGUARO_PF_FUSED_SM75=1` the IQ pairs are set up
too. The skip logic itself queries `native_supported` (:693) and stays correct, so the test does exercise the new path
when the manager runs it with the switch on — only the comments lag. Likewise the public header
`engines/qfn/include/strata/prefill/moe_fused_iq.hpp:3` ("NVIDIA sm_80 and newer; sm_75 and HIP: MMQ") was already
stale at the base (the Q2_0 Turing opt-in predates this change) and is staler still; the diff does not touch it.

**NIT-3 — `d.occ` is shared, so switch-ON can move the Q2_0 pack's launch grid.** The new IQ setups fold into the
same `occ` minimum (`moe_fused_iq.cu:1311`, :1320-1325) that the grids at :1557-1558 use, and a failed IQ chain can
leave `occ` lowered by the setups that succeeded before the failure. On a T4 where an IQ kernel's occupancy is below
the Q2_0 kernels', the Q2_0 pack's grid shrinks with the switch on — a performance-only coupling, switch-ON only
(switch-OFF returns at :1310 before any of it). The report's "the Q2_0 pack's path must be unchanged" (REPORT:133) is
accurate about setup and `ww` but does not mention the shared occupancy; the manager's regression item covers the
path, and this is what it would catch.

**INFO-1 — `native_supported` admits one pair beyond what the comment says.** With `d.t75_iq`, the new gate
(`moe_fused_iq.cu:1447-1451`) allows `(Q2_0 gu, IQ4_NL down)` on Turing — the comment at :1445-1446 describes "the IQ
packs' codebook gate/up with IQ4_NL / Q2_0 down". Harmless: both kernels are set up at both widths (Q2_0 gu at :1314,
IQ4_NL down at :1323 via `setup_one` :1233), the launch is valid, and no Qwen4 pack uses that pair (the packs' pairs
are the ones at `prefill_fused_iq_test.cpp:660-671` / `moe_fused_iq.hpp:11-12`). Undocumented, benign.

**INFO-2 — the report's test-reference claim holds on a charitable reading.** REPORT:102-103 says the only references
to `native_supported` / `experts_native` / `moe_fused` are the two CUDA GPU tests; true for the IQ path's symbols
(verified over `engines/qfn/tests/` and `tests/`). `tests/hip/prefill_fused_parity.cpp:4` and
`tests/hip/prefill_fused_bench.cpp:8` match "moe_fused" but include the root engine's `maya/prefill/moe_fused_rdna4.hpp`
— a different component. No impact.

**INFO-3 — a run-rule tension in the report's wording.** REPORT:114-115 says "no `hipcc`, no ROCm (`/opt/rocm`
absent)" while REPORT:151 says nothing outside the worktree was read, listed or written; the parenthetical suggests a
filesystem probe of `/opt/rocm`. The deviation itself is plausible (`hipcc` is not on this host's PATH, and the change
sits in the CUDA `#else` branch after the HIP early-return, `moe_fused_iq.cu:1275-1300`), and I could not — and may
not — verify it from here. No artefact impact; noted for the record.

## What I verified myself (this worktree, CPU-only, relative paths)

- **sm_75 compiles, both shape TUs**: Qwen4 (`moe_fused_iq_qwen4.cu`) rc 0, zero warnings, 925,528-byte object — the
  report's figure exactly; Flash-Next (`moe_fused_iq.cu` direct) rc 0 with the 4 pre-existing warnings above (base
  identical). Outputs and logs under `scratch/` (gitignored).
- **The smem arithmetic is right**: `smem_bytes` (`moe_fused_iq.cu:118-121`) at `ww=2` on Turing (`host_astages()` = 2,
  :1209-1219; `ASTAGES_DEV` :76): base 2·128·96 + 2·128·80 + 128·4 = 45,568 B, + IQ2_S's 8,192 B grid (:114-116) =
  53,760 B ≤ 65,536; at `ww=4`: 59,648 + 8,192 = 67,840 B > 65,536 — the report's numbers check out. `native_kernel`
  uses only `extern __shared__` (:498), and `setup_ww`'s `cudaFuncSetAttribute` + occupancy query (:1220-1232)
  re-validates the fit at run time regardless.
- **Setup / admit / launch agree**: `t75_iq` needs the six codebook gate/up `ww=2` setups plus IQ4_NL down, gated on
  the Q2_0 path being up (:1319-1324); `native_supported` admits exactly {Q2_0} ∪ {six codebook} gu over {Q2_0,
  IQ4_NL} down (`d_covered` :1363-1369); `experts_native` forces `ww=2` for exactly the six codebook types and keeps
  `pick_ww` for Q2_0 (:1553), down launches at the same `ww` (:1568-1569) with both down formats set up at both widths;
  a `SAGUARO_PF_FUSED_TILE=64` (ww=4) force is correctly overridden for the codebook types on Turing.
- **Switch-OFF is unchanged**: `dev_info` returns at :1310 before any new code when `SAGUARO_PF_FUSED_SM75` is not
  `1` (the switch read, :1309, defaults off), so `d.t75` / `d.t75_iq` stay false and both new branches
  (`native_supported` :1447, `experts_native` :1553) are unreachable; sm_80+ and HIP paths untouched (the new code is
  inside the CUDA `#else` branch, :1300-1334). No new `getenv` read; `SAGUARO_PF_FUSED_SM75` is already in
  `tools/test_repeatable_switches.py`'s NEUTRAL list (:424), so that module needs no change.
- **Locks / threads / stdout**: `g_mu` (a `std::mutex`, :1204) is never nested — `dev_info()` returns (releasing it)
  before `gu_covered`'s own `dev_info()` re-entry (:1355, called from :1448 and :1553) — and the new `t75_iq` write
  is under the lock; no new threads, no new stdout/stderr output.
- **sm_61 deviation is factual**: CUDA 13.1's `nvcc --list-gpu-arch` has no `compute_61`.
- **ggml disclosure is accurate**: `scratch/llama-src` is a sparse clone of `ggml-org/llama.cpp` at `758aae5`, not the
  pin `3cf03257f2` (`CMakeLists.txt:2225`); the block sizes the kernels `static_assert` (:97-101) are what both TUs
  compiled against.
- **Credit and hygiene**: NOTICE.md:26-31 matches the source's own credit text (`scratch/REPORT-up-poly-1209.md:58-59`,
  MIT); the commit body credits PolyStrata `097a4628a` / #340 as the plan requires; two named-path commits, no
  Co-Authored-By / Claude-Session / Assisted-by lines; CHANGELOG's new bullet is one line under 1.3.6
  (`CHANGELOG.md:25`) with the duplicate empty header removed (disclosed, REPORT:78-79); working tree clean, both
  files end with a newline.
- **Plan items**: idea-port framing with the source disclosed as unreachable (not a code port), default-OFF switch,
  exactness stated (bits change → KL/top-1 gate, REPORT:124-131), "port only what is new" vs the existing MMQ /
  fused paths answered (REPORT:71-73), not-ported items recorded (REPORT:63-70). The plan names no test module; I
  ran none (the compile checks above are the plan's "sm_75 compile", not a test module).

## The manager's GPU batch (left to the manager; none run here)

1. Full engine build with the change — both shape TUs (`engines/qfn/CMakeLists.txt:2160`).
2. `engines/qfn/tests/cuda/prefill_fused_iq_test` on the T4: `SAGUARO_PF_FUSED=1` with and without
   `SAGUARO_PF_FUSED_SM75=1` — with the switch on it runs the IQ pairs (it queries `native_supported` per pair, :693)
   and exercises the new `ww=2` path; parity vs MMQ plus timing.
3. `engines/qfn/tests/cuda/prefill_fused_moe_test` — the Q2_0 pack's regression (its path keeps `pick_ww` and its own
   setup; watch the shared `d.occ`, NIT-3).
4. Engine prompt-read tok/s A/B and the KL / first-token top-1 gate against the FP16 path over the IQ packs
   (REPORT:118-133) — a KL gate, not a bits-hash gate: the output bits change.
5. HIP: `qfn-hip-compile` / `tools/hip_syntax_check.py` on a ROCm host if the house wants the syntax check closed —
   the change is inside the CUDA `#else` branch and the HIP path is untouched, so this is belt-and-braces.

Reviewer: local agent, unattended run. Wrote this file only; nothing else edited, nothing else committed. No GPU
touched (no CUDA/HIP test binary, no engine, no `nvidia-smi`); temp files and compile outputs under `scratch/`.