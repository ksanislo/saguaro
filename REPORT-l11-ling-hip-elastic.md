# L11 - Ling-3.2-air: elastic K/V on AMD (Saguaro 1.2.9) - REPORT

Branch `saguaro/q1-l11-ling-hip-elastic`: three steps, three commits - `ccf1b0b73` (step 1), `f8d2a72cb`
(step 2), `6fb04a323` (step 3). The RX 9070 XT's `ling elastic: kv=off (no CUDA virtual memory management)`
was Ling's CUDA-only gate (`src/ling/ling_vmm.hpp`: "under MAYA_USE_HIP every call reports unavailable"), so
the HIP engine carved the whole `--ctx` K/V at the load. The growing K/V and the give-way expert pool now grow
on ROCm's own virtual memory in the shapes this card accepted for Hy4 (G12/G15/G16, `src/hy4/hy4_model.cu`)
and GLM (g20, `src/core/glm_multi.cu`), behind a new `SAGUARO_LING_HIP_VMM` configure check. Ling's own span
layout (`src/ling/ling_elastic.hpp`, LF1 - the drafter's span inside the reservation) is kept: one layout run
once, the drafter's pair registered inside the reserved bytes; the port changes nothing about where regions
stand. No GPU touched, no server run; `serve/` and `serve/qfn_engine.py` are not in the diff (no extract
owed); nothing read or written outside this worktree.

## Step 1 - `ccf1b0b73`: the grow's HIP allocation step, pure arithmetic

- `src/ling/ling_elastic.hpp`: `ling::elastic::hip_alloc_step(min_gran)` - at least 2 MiB, rounded up to a
  whole number of the driver's MINIMUM granule; hy4's G15 rule (`el::hip_alloc_step`) and GLM's
  `glm_hip_alloc_step` in shape (gfx1201 reports a 4 KiB minimum and refused the sub-megabyte grows that
  minimum produced).
- `tests/ling_unit_test.cpp`: `test_hip_alloc_step()` beside the span-layout rows - 0 / 4 KiB / 64 KiB
  minima give the 2 MiB step, a coarser minimum wins (8 MiB stays 8 MiB), every answer is at least 2 MiB and
  a whole multiple of the minimum (an odd 1.5 KiB minimum rounds up past 2 MiB).
- Ran on the tests.yml g++ line (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling
  -Isrc/ds4`): ALL ling_unit_test PASSED (CPU only, re-run green at the end).

## Step 2 - `f8d2a72cb`: the elastic state grows on ROCm's virtual memory

- `src/ling/ling_vmm.hpp`: a `SAGUARO_LING_HIP_VMM` HIP branch in the plan's brief. **Grow maps whole 2 MiB
  granules**: `granule()` is hy4's `vmm_granule` - the MINIMUM is the support test, a power-of-two
  RECOMMENDED at or above it wins ("use the recommended granularity"), every answer floored at
  `hip_alloc_step`, so the 9070 XT's 4 KiB minimum grows in 2 MiB granules. Reservation at **alignment 0**
  (ik2's card row: a recommended-aligned reservation lands its offset-0 step and nothing past it). **One
  `hipMemCreate` / `hipMemMap` per granule** mapped at its own offset, the handle KEPT until the give-back
  (Ling's CUDA branch already holds `rg.h` per granule; the pairing is QFN's/GLM's - hy4's refused 12-02
  grant abutted a mapping whose handle it had released). **Access granted over the reservation's whole
  backed prefix from its base** where the grow extends that prefix (`from_base`: a KV/pool region whose
  `off` is 0 - hy4's G16), the grow's own span behind gaps (GLM's `grow()` rule - a prefix grant there would
  name unmapped VA), with hy4's per-process form learning as the retry. Fresh granules **zeroed** before a
  kernel names them (blocking `hipMemset`, hy4's HIP rule). **A refused grow names the HIP call + code**
  (`hip_why`: call, `hipGetErrorString` answer, KiB and MiB offset). `make` / `back` gained `why` (and
  `back` a `from_base`) that the CUDA branch ignores - the CUDA path is unchanged in behaviour, its strings
  included; a HIP build without the API keeps the static-carve stubs, signatures matched.
- `src/ling/ling_model.cu`: `kv_back_gpu` / `pool_back_gpu` pass `rg.off == 0` as `from_base` and a `why`
  the HIP primitives fill - a refused make/map names itself on stderr (the KV line grew the driver's answer
  into its existing region/reservation trace); CUDA never fills a `why`. The elastic gate's why-string says
  `no HIP virtual memory management` on a HIP build (the pre-L11 line blamed CUDA for an API a HIP run never
  had); `pr.integrated` (an APU's VRAM is RAM) still keeps the gate off on both platforms.
- `CMakeLists.txt`: the `saguaro-ling` HIP probe (`LING_HIP_HAS_VMM`, the same probe body as hy4's / ik2's /
  glm's), `SAGUARO_LING_HIP_VMM=1` PRIVATE on the target, status lines either way.
- CPU proofs (no CUDA/HIP toolchain here): both new header branches compile `-Wall -Wextra -Werror` on g++ -
  the stub branch plain under `-DMAYA_USE_HIP`, the VMM branch against a declaration-only
  `hip/hip_runtime.h` mock in `scratch/fakehip/` force-included the way `cmake/hip_backend.cmake` forces
  the compat header - so every hip name, argument list and the grant-form block is at least
  compiler-checked. `tools/check_hip_compat.py` green (exit 0; its one `SyntaxWarning` pre-exists at HEAD,
  verified against a `git archive` extract).

## Step 3 - `6fb04a323`: the setup's Ling memory sums on AMD follow the elastic start

- `saguaro.py` `set_up_ling`: `kv_elastic = not any(unified)` replaces `not amd` for the fit verdict, the
  past-trained-reach words and the does-not-fit hint - a discrete AMD card now reads the NVIDIA one (the
  load charges the 4,096-position `KV_START` span, the words say the elastic K/V costs a start only its
  span); an APU keeps the engine's own gate rule ("an APU's VRAM is RAM") and says the ceiling's cache
  stands in VRAM from the start. A ROCm without the API is invisible from the setup and said once by the
  engine at the load (g20's rule for GLM's config). Touched comment line-refs re-anchored (gate
  `ling_model.cu:1219-1250`, start span `:1352`, YaRN `:1250`).
- `tools/ling_fit.py`: docstrings tell the truth (the HIP engine grows on ROCm's VMM since 1.2.9 where its
  build has `hipMemCreate` / `hipMemMap`; the static row is `SAGUARO_LING_ELASTIC_KV=0`, an APU, or a ROCm
  without the API - not "AMD/HIP has no VMM").
- `docs/SETTINGS.md` (the `SAGUARO_LING_ELASTIC_KV` row), `docs/LING.md` (the cache paragraph: on AMD the
  same words hold where the build has the API), and the CHANGELOG draft (the entry, with the card rows
  named as owed) say the same thing.
- Tests re-pinned: `tools/test_setup_ling.py`'s AMD-discrete case now expects the elastic words (and NOT
  "the HIP engine's K/V is not elastic yet"), and a new gfx1151 APU case pins the static words;
  `tools/test_ling_fit.py`'s static-row comments follow.

## Tests run (CPU only, one at a time)

- `tests/ling_unit_test.cpp` on the tests.yml g++ line: ALL PASSED (new `test_hip_alloc_step` row; re-run
  after every step).
- `tools/check_hip_compat.py`: green, exit 0.
- `tools/test_setup_ling.py`: 37 OK.
- `tools/test_ling_fit.py`: 13 OK.
- `py_compile` clean on `saguaro.py` and the three touched tools files.
- g++ `-fsyntax-only` of `src/ling/ling_vmm.hpp`: stub branch and (mock-header) VMM branch both clean.
- Not run, not plan-named: `test_settings_doc.py` / `test_docs_new_engines.py` were read instead - the
  SETTINGS.md edit removes no env name and the LING.md edit is prose; both stay green by what they check.
  `tools/hip_syntax_check.py` needs the hip toolchain (absent here) - it is the manager's, below.

## Left for the manager (GPU - nothing here touched a card)

1. The HIP build itself: `build-hip` configure should print "Saguaro: saguaro-ling grows its K / V on HIP
   virtual memory"; compile + link `saguaro-ling` (the mock-header check is not the hipcc compile);
   `tools/hip_syntax_check.py` over gfx1100 / gfx1201.
2. RX 9070 XT card rows: a Ling start says `ling elastic: kv=on` (the plan's symptom line is gone) and the
   `state/KV reserved as address space` line with `the drafter's cache included` when drafting; the setup
   offers the 524288/1048576 rows charging the start span on a discrete card; grows across a long read cost
   nothing at the load; pool give-back (`layer N gives K expert slots`) under pressure; a refused grow names
   the hip call + code; `SAGUARO_LING_ELASTIC_KV=0` still starts and answers (the static carve).
3. CUDA regressions on the T4 box: an NVIDIA elastic start unchanged (`kv=on`, drafting auto), the LF1
   drafter reservations, ctest `ling_unit_test` through a CPU configure.
4. An APU (gfx1151) row: engine gate says `kv=off (an APU's VRAM is RAM)`, setup says the static words.
5. The CHANGELOG draft section still says "Saguaro 1.2.8 (unreleased - draft)" (dev is 1.2.9-dev per
   `ce3106a0a`); the entry went under it, the rename stays with the release manager.

## Open questions

1. `from_base = (rg.off == 0)` mirrors GLM's proven `grow()` rule, but the combination is new on this card:
   Ling's prefix grant covers a reservation's first region only - one MLA layer's lat rows, a grow ending
   mid-region - where hy4 grew ONE region per reservation and GLM's prefix region was its fixed part. The
   forms are all card-proven; this first-of-many-regions use of the prefix grant is the leg to watch on the
   card check.
2. The HIP branch zeroes every fresh granule (hy4's rule); Ling's CUDA path never did, and its tile-rounded
   MLA reads do touch backed-but-unwritten rows (masked there). Zero is the safe content, but it is a
   platform behavior difference inside one feature.
3. The setup assumes a ROCm WITH the API on a discrete AMD card (it cannot see the probe's answer); a ROCm
   without it gets the engine's static line after an elastic-shaped setup promise - the g20 accepted trade.
4. `hipDeviceProp_t.integrated` is the gate's APU test on HIP while the setup uses `hip_unified_memory`
   (arch / integrated flag / name); same rule, different predicates - a card where they disagree would
   read the fit wrong-way-round (none known).
5. `granule()` is asked twice per GPU at the gate (`available` then `granule`, the pre-existing CUDA
   shape); four extra driver queries per start, no behavior issue, left CUDA-shaped on purpose.
