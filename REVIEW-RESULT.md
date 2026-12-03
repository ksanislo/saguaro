# L11 review (local agent) - `git diff ce3106a0a..HEAD` vs PLAN-l11-ling-hip-elastic.md / REPORT-l11-ling-hip-elastic.md

## Verdict: MERGE-WITH-NITS

No correctness bug found in the port; nothing here blocks a merge. The nits are stale text, diagnostic
wording, and one pre-existing leak this change makes easier to reach. All CPU; no GPU touched by this
review.

## What was checked and holds (file:line)

- **CUDA / feature-OFF unchanged.** The CUDA branch ignores the new parameters (`(void) from_base; (void) why;`
  src/ling/ling_vmm.hpp:100,117-119) and still grants each chunk's own span; the new stderr lines in
  `kv_back_gpu`/`pool_back_gpu` fire only `if (!why.empty())` (src/ling/ling_model.cu:402,563,572) and CUDA never
  fills a `why` (verified against `git show ce3106a0a:src/ling/ling_model.cu` - strings otherwise byte-equal, the
  added `%s` prints the empty string); the gate keeps its CUDA wording under `#if defined(MAYA_USE_HIP)`
  (src/ling/ling_model.cu:1240-1244). `SAGUARO_LING_ELASTIC_KV=0` and an APU keep the old `why` strings
  (:1224,1241-1243). A HIP build without the API keeps the static stubs, signatures matched
  (src/ling/ling_vmm.hpp:305-315); only the gate's "no HIP virtual memory management" text changes on that build,
  which is the plan's own symptom line to fix.
- **The HIP branch mirrors the proven siblings.** `hip_alloc_step` (src/ling/ling_elastic.hpp:25-29) is
  hy4's rule verbatim (src/hy4/hy4_elastic.hpp:108-112); `granule()` (src/ling/ling_vmm.hpp:161-186) is hy4's
  `vmm_granule` (src/hy4/hy4_model.cu:412-436) - minimum is the support test, power-of-two RECOMMENDED >= min
  wins, floor at the step; alignment-0 reservation (src/ling/ling_vmm.hpp:190-198) as ik2/QFN; the grant block
  (src/ling/ling_vmm.hpp:230-266) is GLM's `grow()` (src/core/glm_multi.cu:258-300) - prefix-first, span-first
  learning, span-only behind gaps - with the handle KEPT in `rg.h` until the give-back (the QFN/GLM pairing, vs
  hy4's release-after-grant at src/hy4/hy4_model.cu:4591).
- **`from_base = (rg.off == 0)` is safe in Ling's layout.** Regions stand contiguous (src/ling/ling_elastic.hpp:42-51
  - next `off` = previous `off + cap`), each region's backing is a contiguous prefix (grown only from `rg.mapped`,
  src/ling/ling_model.cu:390; freed only from the top, :462-470, :521-527; shrunk-in-place pool regions re-back from
  0, :578-579), and the destructor / rollbacks unback per granule (:430, :465, :523, :2437-2441). So a grow of the
  `off == 0` region grants `[base, off+bytes)` - always fully mapped VA - and every other region (k_pe pairs, the
  drafter's LF1 pair, pool regions after the first) takes the span form. The drafter stays inside the one layout run
  (src/ling/ling_model.cu:355-362, :1351; layout unchanged in the diff). Report open Q1's combo is coherent on paper;
  the card row remains the real test.
- **Zeroing and refusal naming.** Fresh granule zeroed with a blocking `hipMemset` after the grant and before any
  kernel names it (src/ling/ling_vmm.hpp:281-290, hy4's rule at src/hy4/hy4_model.cu:4594-4607); failure paths
  unmap the fresh mapping and leave the handle to the caller, which releases it (src/ling/ling_model.cu:423, :575).
  `hip_why` names call + `hipGetErrorString` + KiB/MiB (src/ling/ling_vmm.hpp:146-153); KV grow, pool grow and
  make refusals all print it (:402-404, :416-422, :563-565, :572-574).
- **CMake.** The probe body is hy4's/ik2's/glm's verbatim (diff of CMakeLists.txt:915-937 vs 1344-1366: indentation
  only), `SAGUARO_LING_HIP_VMM=1` is PRIVATE on `saguaro-ling` only (CMakeLists.txt:1370), and
  `check_cxx_source_compiles` never executes - no GPU at configure.
- **Locks / threads / stdout.** No lock is added or nested; the grant-form memory is `std::atomic` statics inside
  the inline `back()` (src/ling/ling_vmm.hpp:234,261), the same per-process shape hy4 (src/hy4/hy4_model.cu:4548,4569)
  and GLM (src/core/glm_multi.cu:258,283) ship. All new output is one `fprintf` per line on stderr, like every
  existing `ling elastic:` line; no stdout line changes shape on CUDA.
- **Generated file / hygiene.** `serve/` is empty in the diff (`git diff ce3106a0a..HEAD -- serve/`), so
  `serve/qfn_engine.py` needed no extract; no paths outside the repo, no secrets; the four commits carry no
  Co-Authored-By / Claude-Session / Assisted-by lines.
- **Setup words.** `kv_elastic = not any(unified)` (saguaro.py:10697) keeps NVIDIA byte-equal (`cards` carry no
  `unified_memory` there, :10657-10658 -> truthy path unchanged), flips a discrete AMD card to the elastic words
  (intended, tests pinned), keeps the APU on the static words, and the does-not-fit hint follows the same flag
  (:10706-10709). `hip_unified_memory` (saguaro.py:1177-1181) is the gfx1151/integrated/name rule the other engines
  use; `pr.integrated` has ik2's card precedent (src/ik2/ik2_main.cu:10007,10733).

## Nits (fix when convenient, none block)

1. **Stale comment**: src/ling/ling_model.hpp:336 still calls `ling_vmm.hpp` "CUDA only" - untrue since this
   branch. Last stale claim of its kind in `src/ling` (grep-checked).
2. **Duplicated refusal line**: with `from_base`, form 0 and `off == 0`, `back()` retries the span form with the
   identical call (src/ling/ling_vmm.hpp:236-240 lacks hy4's `&& off != 0` guard, cf. src/hy4/hy4_model.cu:4555), so
   a first-grant refusal prints the same call twice ("...whole backed prefix refused..., and on the other grant form
   refused: hip 1..."). Harmless (inherited from GLM's copy, src/core/glm_multi.cu:263-268); diagnostic text only.
3. **Second-form label**: in the same block, when `g_form == 1` the remembered `rc2` was the PREFIX attempt but the
   `w2` line prints it with the grow's span size/offset (src/ling/ling_vmm.hpp:253-257; hy4 labels the two forms
   distinctly, src/hy4/hy4_model.cu:4574-4581, GLM carries the same quirk, src/core/glm_multi.cu:297-299).
4. **Pre-existing handle leak, now easier to hit**: when `vmm::back` fails at granule i, the handles made but not
   yet mapped (`got[i+1..]`) are not released on the early return (src/ling/ling_model.cu:423-435 - only `got[i]`
   and the j<i mappings roll back). Identical code at ce3106a0a, so not introduced here, but HIP's grant-refusal
   path gives it a way to happen. Worth a one-line follow-up: release `got[j]` for j > i.

## Info (report's open questions, confirmed and judged acceptable)

- HIP zeroes fresh granules, CUDA never did (src/ling/ling_vmm.hpp:277-280) - deliberate, documented.
- Gate asks the driver twice per GPU (`available` then `granule`, src/ling/ling_model.cu:1234; HIP
  `available()` calls `granule`, src/ling/ling_vmm.hpp:188) - four extra queries a start, left CUDA-shaped.
- `set_dev(gp.dev)` runs before every `back` (src/ling/ling_model.cu:378, :551), so the `hipSetDevice` inside the
  memset path changes nothing the caller had not already set.
- A discrete AMD card on a ROCm WITHOUT `hipMemCreate`/`hipMemMap` gets elastic setup words and the engine's static
  line at the load (saguaro.py:10690-10697) - the g20-accepted trade, now said in SETTINGS.md and LING.md rows.
- New messages keep the house `CUDA%d` prefix on HIP builds (e.g. src/ling/ling_model.cu:403), matching every
  other `ling elastic:` line; only the gate line was re-named, as the report says.
- The CHANGELOG draft header still says 1.2.8; the entry went under it and the rename stays with the release
  manager, as the report states.

## Tests run here (CPU only, one at a time; nothing GPU)

- `tests/ling_unit_test.cpp` on the tests.yml g++ line (.github/workflows/tests.yml:66): **ALL PASSED**, incl. the
  new `test_hip_alloc_step`.
- `tools/check_hip_compat.py`: **exit 0** (scans src/ for the HIP-compiled set, tools/check_hip_compat.py:200-203;
  its one `SyntaxWarning` reproduced from the base commit's own copy - pre-exists, as reported).
- `tools/test_setup_ling.py`: **37 OK** (AMD-discrete elastic words + the new gfx1151 APU row exercise the new
  `kv_elastic` paths through `set_up_ling`).
- `tools/test_ling_fit.py`: **13 OK**.
- Re-ran the coder's branch checks: g++ `-fsyntax-only` of `ling_vmm.hpp` clean both ways (stub branch plain
  `-DMAYA_USE_HIP`; VMM branch force-including the declaration-only `scratch/fakehip/hip/hip_runtime.h`, whose
  signatures match the real ROCm prototypes the hy4/GLM call sites use).
- `py_compile` not repeated; the two suites import `saguaro.py` and `tools/ling_fit.py` anyway.
- `tools/test_settings_doc.py` / `tools/test_docs_new_engines.py` were read, not run (not plan-named): the
  SETTINGS.md edit removes no env row and the LING.md edit is prose inside an existing bullet, so their checks
  (env-name presence, doc structure) stay green by what they check - the report's claim verified by reading.

## GPU work left to the manager (nothing here touched a card; as the report lists)

1. `build-hip` configure should print "Saguaro: saguaro-ling grows its K / V on HIP virtual memory"; real
   hipcc compile + link of `saguaro-ling` (the mock header is not that); `tools/hip_syntax_check.py` over
   gfx1100 / gfx1201.
2. RX 9070 XT rows: `ling elastic: kv=on` at the load, the reserved-address-space line with the drafter's cache,
   grows across a long read costing nothing, pool give-back under pressure, a refused grow naming the hip call +
   code (the one place nits 2-3 can show), `SAGUARO_LING_ELASTIC_KV=0` still starting and answering.
3. T4 CUDA regressions: unchanged `kv=on` start, drafting auto, LF1 drafter reservations, ctest
   `ling_unit_test` through a CPU configure.
4. gfx1151 APU row: engine `kv=off (an APU's VRAM is RAM)`, setup's static words.
