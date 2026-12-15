# REVIEW-RESULT - rdna-mall-residency (SAGUARO_RDNA_MALL)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff aaf9e5805a..HEAD` (c69efec76d steps 1-2, a63406506f step 3, d5214de7a3 step 4; 11 files,
+571/-86) read-only against PLAN-rdna-mall-residency.md and REPORT-rdna-mall-residency.md. No correctness bug;
the feature-OFF path is byte-identical; no new locks/threads; the generated switch table is current; the bench
port is faithful; rdna-followup's code is untouched; no out-of-repo paths, no secrets. Two NITs (neither blocks
the merge) and four INFOs below. I ran the CPU-only checks one at a time (all pass) and independently exercised
the new header's host side under g++; I ran nothing that touches a GPU.

---

## Findings by severity

### NIT 1 - no committed test exercises the change; the host logic was proven only in a throwaway scratch program

The plan names no test module, and the change is GPU-behaviour-only (load hints), so the real exercise is the
card test (REPORT section 6, the manager's). But the brief asks specifically about "tests that really exercise
the change", and no committed test imports or exercises `engines/qfn/include/strata/kernels/rdna_mall.hpp`. The
coder exercised the header's host side in `scratch/mall_hdr_check.cpp` / `scratch/mall_hdr_dbg.cpp` (REPORT
section 5), which are uncommitted and gone from this worktree.

I reproduced the check independently: `scratch/review_mall_host.cpp` (g++ -std=c++17, host side only - the device
helpers are guarded out under `#if defined(__CUDA_ARCH__) || defined(__HIPCC__)` at rdna_mall.hpp:97) compiles and
passes all six cases - the arch gate (`arch_ok` rdna_mall.hpp:67 true for gfx1201/gfx1200/gfx1100/gfx1151-with-
suffix, false for gfx906/gfx90a/sm_90/null), default-off, the registry (`mark_hot`/`hot`, null ignored), on-path
(`nt_arg` = 1 for a main-stream pointer, 0 for a hot-set pointer after `init("gfx1201")` with the env set), the
gfx906 refusal, and env-unset-off. So the host logic is correct; it is just not under a committed test.

This matches the house pattern (the SAGUARO_BURST_WIDE include-only precedent, verify_kernels.hpp:46, and the
int-1310c / ds4-stock-config-parity runs), so it is not a blocker - but a one-case CPU test of `init`/`arch_ok`/
`nt_arg`/`mark_hot` would put the policy's host side under CI the way the rest of the tree's switch logic is.

### NIT 2 - the MTP drafter's own draft head is not marked hot; the REPORT's "through the registry" line overstates it

`mark_hot` is called in exactly two places: mtp.cpp:410/411 and :452/453 (the `dense_ + t.off` / `dense4_ + off`
tensor bases, both load branches) and dmtp.cpp:561 (the DMTP draft head, in `bind`). The MTP drafter's *own*
draft head - `dhead_`, the row-subset copy built at mtp.cpp:1015/1041/1049 - is **not** marked, and neither is
the main head it falls back to (`head_->weights()`, mtp.cpp:1541).

Why this is a nit and not a bug: the draft-head logits call (mtp.cpp:1541 `native_mmvq(...)`) reaches the wired
`small_mmvq` only when the head type is one of the four wired formats **and** `ncols == 1` (native_mmvq.cu:1954
routes `ncols > 1` to the unwired `launch_multi`; only `ncols == 1` hits `native_small_mmvq_kernel` at :1966/1968).
In the stock configuration the head is Q6_K, which dispatches to the unwired `native_q6_k_mmvq` (native_mmvq.cu:3377)
and stays normal regardless of the registry; and a multi-token draft window (`ncols = T > 1`) also stays normal via
`launch_multi`. The one configuration where the draft head would stream non-temporal is `--mtp-q4 head` (which
re-quantises `dhead_` to Q4_0, mtp.cpp:300, so `native_mmvq` type 2 -> `native_q4_0_mmvq` -> wired `small_mmvq`)
**and** a single-token window (`ncols = 1`) - a degenerate, opt-in case, and performance-only (the tokens are
still byte-identical; the Q4_0 head is ~71 MB and does not fit the 64 MB MALL anyway).

The REPORT section 3 line "the drafter's / DMTP head's ncols = 1 calls stay normal through the registry" is
accurate for the DMTP head (marked, dmtp.cpp:561) but reads as if it also covers the MTP `dhead_`, which is not
in the registry. Worth a one-line clarification in the REPORT; no code change is owed for correctness.

---

## INFO (observations, no action owed)

- **INFO A - the HIP and CUDA compiles are unverified on this box (disclosed).** No ROCm and no nvcc here, so the
  engine's HIP build and a CUDA build of the touched sources are owed to the manager (REPORT section 6 item 1). The
  C++ reads as compilable: default arguments on `__global__` kernels have pre-existing precedent in this very file
  (`bf16_f32_mmvf_rows_kernel`'s `w_aux = nullptr, y_aux = nullptr, ldy_aux = 0` predate the change; the diff only
  appends `int nt_w = 0`), the device-helper guards are consistent (rdna_mall.hpp:97 `__CUDA_ARCH__ || __HIPCC__`;
  the `__ldcs` path further gated `__HIPCC__ && !SAGUARO_HIP_GFX906` at :104/:116/:128), and every launch site of
  the three changed kernels passes the new argument (grepped - native_bf16.cu:252/253/259/260/263/264/337-343,
  iq_kernels.cu:4087/4170/4217-4243/6489-6496, native_mmvq.cu:1966/1968). The host side compiles and runs under
  g++ (NIT 1).

- **INFO B - the uncovered streams are disclosed, not hidden.** The policy does not wire native_mmvq's per-format
  and multi-column kernels, the Split / per-entry expert family (including Qwen4 q36geo's expert down,
  `launch_down<13>`), or S26 (whose `NT=true` instantiation has never been compiled - confirmed dead: `STRATA_NT_LOAD`
  at iq_kernels.cu:3656, and every `S26Split<21/20, ...>::load` call site passes `false` at iq_kernels.cu:3808/3900/
  3922). REPORT open question 1 names each with its reason. A scope limit, not a defect.

- **INFO C - `mark_hot` runs unconditionally, switch or no switch.** mtp.cpp:410/411/452/453 and dmtp.cpp:561 insert
  into the static set at load even when `SAGUARO_RDNA_MALL` is unset. No observable effect (with the policy off,
  `on()` is false so `nt_arg` returns 0 - rdna_mall.hpp:93), a one-time negligible load cost, and it matches the
  existing lock-free `q8_packed_registry` pattern (native_mmvq.cu:2116), which is also populated unconditionally.
  Noted for the record only.

- **INFO D - the registry is write-once and never erased, so it is safer than the pattern it copies.** Unlike
  `q8_packed_registry` (which has `erase()` calls at native_mmvq.cu:2394/2420/2449), `hot_set()` is only ever
  inserted (rdna_mall.hpp:86) - marked at load, read-only at dispatch, no concurrent mutation. REPORT open question
  6 already notes the set grows for the process lifetime (bounded by the model's tensor count).

---

## Verified correct (the brief's check items, with evidence)

- **Feature OFF is byte-identical.** With the switch unset, `init` sets `state() = false` (rdna_mall.hpp:75), so
  `on()` is false and `nt_arg` returns 0 for every pointer (:93); every wired kernel therefore runs `nt_w = 0`. Each
  load helper then takes its plain-load path (`ld_i32`/`ld_b2pair`/`ld_u32`, rdna_mall.hpp:102/114/126), and the
  multi-column bf16 kernel keeps its `__ldg` read-only path verbatim on the off branch (native_bf16.cu:107/113). The
  substituted loads are value-identical to the ones they replace: `ld_i32(p)` == `p[i]` == `get_int_b4`
  (iq_kernels.cu:58); `ld_b2pair((uint16_t*)p + 2i)` == `get_int_b2`/`load_int_b2` (iq_kernels.cu:52,
  native_mmvq.cu:369) - the little-endian pair combine `x16[0] | (x16[1] << 16)` equals the single aligned int load
  the NT path emits; checked for every S27 format (iq_kernels.cu:1305-1440) and all four `small_q8_dot` overloads
  (native_mmvq.cu:723-790).

- **Load hints only - ON is byte-identical too.** `__ldcs` maps to `__builtin_nontemporal_load` (include/maya/
  hip_compat/intrinsics.hpp:199, force-included into every HIP source via cuda_runtime.h:182 + hip_backend.cmake's
  `-include`); a cache hint does not change the value. The 4-byte alignment guard (rdna_mall.hpp:104/116/128) falls
  back to the plain load on the addresses a 34-byte (Q4_0) / 110-byte (Q3_K) block stride misaligns, so no NT load is
  ever issued on a misaligned address.

- **Build-config safety.** CUDA: `init` is inside `#if defined(SAGUARO_USE_HIP)` (generate.cpp:3842/3862), so it is
  never called and `state()` stays false; the helpers' `__ldcs` path is gated out and they plain-load. gfx906 compat:
  `arch_ok` is false (gfx906 is in neither compiled list, gfx_arch.hpp:23/30) **and** the helpers are gated out by
  `!defined(SAGUARO_HIP_GFX906)` - doubly off. Metal/SYCL: the device helpers are guarded out (rdna_mall.hpp:97);
  only the host part (which compiles anywhere - pure `<unordered_set>`/`<getenv>` + the string-matching gfx_arch.hpp)
  is built, and `nt_arg` is 0 because `init` never runs.

- **Locks / threads / stdout.** No new lock. `hot_set()` and `state()` are function-local statics (magic-static
  init), marked at load (single-threaded) and read at dispatch - the same lock-free shape as `q8_packed_registry`
  (native_mmvq.cu:2116), and write-once (INFO D). `init` runs on the main thread at start, before any engine thread
  (generate.cpp:3862, in the same HIP-arch block as `apply_arch_defaults`). The one new output is a single `fprintf`
  to stderr - the `saguaro rdna-mall: ACTIVE (...)` marker and its refusal sibling (generate.cpp:3865-3870) - so no
  stdout line-interleaving concern.

- **Generated file.** `serve/qfn_engine.py` is **not** in the diff (untouched - the plan's engine change needed no
  Python; `engines/qfn/serve/` does not exist in this tree). `serve/env_switches.py` is the regenerated table
  (+`SAGUARO_RDNA_MALL`, one line) and `tools/gen_env_switch_table.py --check` is rc 0, so it matches the generator's
  output from source. `tools/test_repeatable_switches.py` scans `engines/qfn/src` only (test_repeatable_switches.py:23/
  771), so the include-only read is correctly invisible - the SAGUARO_BURST_WIDE precedent (verify_kernels.hpp:46),
  confirmed: 5 tests OK.

- **Bench port is faithful.** `tools/hip/mall_bench.hip`'s body is byte-identical to `ref/scoria-bench_mall_bench.hip`
  from the `#include <hip/hip_runtime.h>` line down (diffed `tail -n +18` vs `tail -n +6`: identical); only the
  header comment is new (credit, the two questions, scoria's gfx1100 numbers, the gfx1201 64 MB straddle note, the
  build lines). Standalone, no CMake target, as the original.

- **rdna-followup coordination honoured.** Every `iq_kernels.cu` hunk is confined to the S27 `load` traits
  (1305-1440), `s27_gu_kernel`/`s27_down_kernel` (4032-4170), `s27_launch`/`s27_launch_ts` (4205-4246) and the
  `native_expert_grouped` V2K branch (6479-6496). `kql_stage` (iq_kernels.cu:4446-4468), the grid_pad machinery and
  the WMMA code are byte-identical (no hunk touches them).

- **No out-of-repo paths, no secrets.** Scanned the full diff for `/home/`, `/Users/`, `/root/`, key/secret/token/
  password/PRIVATE-key patterns: none. `git diff --check`: clean (no whitespace errors).

- **CPU-only checks re-run here, one at a time, all pass** (matching REPORT section 5): `python3 -m unittest
  tools.test_repeatable_switches` 5 OK; `python3 tools/test_settings_doc.py` 5 OK; `/opt/llm/saguaro/.venv/bin/python
  serve/test_legacy_env_warn.py` 13 OK; `python3 tools/gen_env_switch_table.py --check` rc 0; `python3
  tools/check_hip_compat.py` rc 0.

- **Inventory citations spot-checked.** `STRATA_NT_LOAD` dead (iq_kernels.cu:3656; S26Split call sites :3808/3900/
  3922 all pass `false`); `STRATA_Q8P_LOAD` (native_mmvq.cu:2048, a gfx12 default); `kql_stage`'s `__ldcs` staging
  (iq_kernels.cu:4446-4468, off by default on RDNA); the `__ldcs` -> `__builtin_nontemporal_load` mapping
  (intrinsics.hpp:199); the gfx11/gfx12 arch lists (gfx_arch.hpp:23/30). The SETTINGS.md paragraph lands inside the
  Qwen4-35B-A3B section (docs/SETTINGS.md:2712-2793) and cites the DS4 `SAGUARO_DS4_EXL3_NT` precedent (:2283).

---

## GPU owed to the manager (none run in this review)

This box has no ROCm and no nvcc, and the cards serve other work, so nothing GPU was built or run here. Owed to the
manager, per REPORT section 6:

1. The engine's HIP build (`-DSAGUARO_ENABLE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES=gfx1201`) and a CUDA build of the
   same tree (the touched files: native_bf16.cu, iq_kernels.cu, native_mmvq.cu, mtp.cpp, dmtp.cpp, generate.cpp,
   rdna_mall.hpp) - the compiles this review could not run (INFO A).
2. `tools/hip/mall_bench.hip`: `hipcc -O3 --offload-arch=gfx1201` (and gfx1100 for the XTX box), run on an idle card.
3. The A/B: Qwen4-35B-A3B decode solo and 2 chats with MTP, `SAGUARO_RDNA_MALL` unset vs `=1`, same prompts, greedy -
   the `saguaro rdna-mall: ACTIVE` marker present/absent, **byte-identical answers** off vs on (any difference is a
   bug, not a trade), and the tok/s the policy is for.
4. The expert-stream arm on gfx1100 (`SAGUARO_EXPERT_V2K=1`, and `SAGUARO_KQL=3` for comparison), and the head2
   straddle question (`SAGUARO_MTP_HEAD2=1` vs the Q8_0 head).

(Review wrote only this file; no code edited, nothing committed, no GPU/engine/nvidia-smi touched, no sub-agents,
relative paths only, no cd, no git stash, no git add -A. scratch/review_mall_host.cpp is the reviewer's independent
host-side check, scratch/ stays out.)