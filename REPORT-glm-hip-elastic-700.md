# REPORT-glm-hip-elastic-700 — GLM Maya-L's HIP build refuses to start on mortar's RX 9070 XT: hip 700 in the elastic grow's zeroing fill; the fill now runs in the grant's bounded spans, and the fill itself is bisectable

Branch `saguaro/q1-glm-hip-elastic-700`. Plan: `PLAN-glm-hip-elastic-700.md`. Two commits on the
plan's base (`28c1305200`, the int-136b / rc1 tip — the plan names that base, and the failure's
error strings exist only there; the worktree had been cut from `saguaro/dev` and was
fast-forwarded to it before any work):

| step | commit | what |
|---|---|---|
| fix | `976f6a87f1` | the HIP elastic zeroing fill runs in `glm_vmm_grant_plan`'s bounded spans, each waited out; `SAGUARO_GLM_ELASTIC_ZERO` (on) bisects the fill (`src/core/glm_multi.cu`, +47/-22, HIP-only block) |
| docs | `19d2339f32` | the 1.3.6 CHANGELOG entry |

No GPU, no ROCm, no engine was run or built here — this host has no `hipcc`, no `/opt/rocm` and no
`third_party/llama.cpp` (ggml), so even a configure of the HIP target is impossible; every check run
is CPU-only and listed at section 4. The mortar repro, the gfx1201 build and the bisect are the
manager's — the steps are in section 5.

## 1. The failure the plan records

mortar's RX 9070 XT (gfx1201, ROCm 7.1.0), rc1's first GLM Maya-L start (`engine.log`, 178 lines):

- line 9: "KV streaming: the host-pointer attribute is refused here, but a registered page answers
  with its own address" — the KV path fell back as designed, no refusal there;
- line 21, the first error: `glm elastic: HIP0 layer 4 grow refused: hipDeviceSynchronize after the
  zeroing fill refused: hip 700 ... 2048 KiB at 302.000 MiB` — k4's attribution line, naming the
  expert pool's grow at its first granule of layer 4;
- then a run of `hipMemUnmap refused` lines (the roll-back's own unmaps answering 700), then
  "the expert pool (7460 MB) did not allocate" (`glm_fast_path.cu:2285`), then hipBLASLt 700.

`hip 700` (`hipErrorIllegalAddress`) is the sticky code: once a kernel faults, every later call can
answer it, so the sync that reports a 700 is not necessarily the call that faulted — the fault
preceded it. k4's guard (the per-granule fill + sync, `39412f6f4`) caught the refusal and named it;
it could not say whether the fault was this granule's fill or an earlier one.

## 2. What the code reading found

- **k4, k4b and k4c are already in the base.** The synced+attributed fill (k4, `39412f6f4`), the
  per-grow grant chunked at 32 granules (k4b, `fdd06d940`) and the card batch tool (k4c,
  `a41fadf6f4`) are all ancestors of `28c1305200` (verified with `git merge-base --is-ancestor`).
  Their reports are not in the tree at the tip; they are read with `git show <rev>:REPORT-...`.
  k4b's 58-granule wall (the grant answered success but was not applied past ~58 mappings) is
  cured by the base — this start gets past the pool's early granules, failing at layer 4 (~302 MiB
  in), not at granule ~58.
- **The KV streaming path does no device work at load.** `probe_registered_host_pointer()`
  (`glm_model.cu:925`) and `KvPinner::pin` (`glm_model.cu:901`, `cudaHostRegisterMapped|Portable`)
  are host-side; `GranuleArena` (`include/maya/core/granule_arena.hpp`) pins lazily. The line-9
  fallback is not a fault source.
- **The fill is the HIP-only addition.** CUDA's `vmm_back` (`glm_multi.cu:119`) creates, maps and
  grants access and zeroes NOTHING; the zeroing fill exists only on the HIP branch — the unproven
  part this card has not run at GLM's scale. The card-proven siblings do not fill either: ik2's
  `map_units` (`src/ik2/ik2_vmm.hpp`) maps and grants, QFN's `commit_run`
  (`engines/qfn/src/core/vmm.cpp`) commits and grants.
- **The one fill at GLM's scale is the elastic state's fixed part.** `el_create` / `seq_activate`
  back the fixed part in ONE `vmm_back` call — ~1500 granules, gigabytes at a long context — and
  before this fix its fill was ONE `hipMemset` over the whole grow: the largest single fill kernel
  any engine runs on this card (hy4's fills are MB-scale). k4's follow-up 2 and k4b's follow-up 5
  both name chunking that fill as the owed next step, and k4c §4 says it plainly: "chunking the
  ~3 GB fixed-part fill (k4 follow-up 2) if a fault is attributed to a fill rather than a grant."
  The rc136 log attributes the fault to a fill ("hipDeviceSynchronize after the zeroing fill
  refused"), so the named next step applies.
- **A late-processed fault travels.** If the driver processes the fixed part's fill fault after
  el_create's sync answered success, the sticky 700 latches and surfaces at a later sync — the
  expert pool's grow is exactly such a later sync. Bounding every fill kernel to the grant's own
  spans (k4b's card-proven 32-granule chunk) keeps no fill big enough to walk a gigabyte before its
  sync, and catches a fault at the span that raised it, named at its own offset.
- **Honest limit.** Where a grow is ONE granule — the expert pool's (`ElPool::grow` backs granule by
  granule) and `seq_grow`'s — the chunked form is exactly the one fill and one wait k4's guard
  always was: the chunking cannot shrink a 2 MiB fill further. If the card batch attributes the
  fault to the expert pool's OWN granule fill (not a sticky error from an earlier bulk fill), the
  chunking alone cannot cure it, and the fix is the other lever the reading names: the fill is the
  HIP-only addition the CUDA branch never made, and the expert pool's slots are overwritten with
  weights before any kernel reads them — `SAGUARO_GLM_ELASTIC_ZERO=0` (this fix's bisect switch)
  is what proves that lever before it is coded.

## 3. The fix (`976f6a87f1`)

`src/core/glm_multi.cu`, entirely inside the `MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM` block — the
CUDA branch is byte for byte unchanged:

- **`vmm_zero_fill()`** (:208): reads `SAGUARO_GLM_ELASTIC_ZERO` through
  `glmfast::glm_env_default_on` — ON by default (today's behaviour), explicit off-words disable.
  The bisect switch: a start that loads with it off and not with it on pins the fault on the fill.
- **The fill is the grant's own spans** (:327-349): the single `hipMemset((char*)base + off, 0,
  bytes)` + one `hipDeviceSynchronize()` becomes a loop over
  `glmfast::glm_vmm_grant_plan(off, bytes, gran)` — the planner k4b added for the grant, at most
  `kGlmVmmGrantChunkGranules` = 32 granules a span — each span `hipMemset`-ed then waited out with
  the same two attributed refusals k4's guard had ("hipMemset after the map",
  "hipDeviceSynchronize after the zeroing fill", each naming `g.bytes` at `g.off`), `hipGetLastError`
  cleared, the grow rolled back and refused on the first failure. Every fill kernel is now MB-scale
  (hy4's card-proven shape) and a fault is caught at the span that raised it. The planner's output
  is covered spans of this call's own range — `check_vmm_grant_plan` (`tests/glm_memory_test.cpp`)
  pins the arithmetic; the fill walks exactly what the grant walked.
- The grant loop above it (:296, k4b's) and `vmm_unback` are untouched.

No new env read reaches `serve/` or `saguaro.py`, so `docs/SETTINGS.md` and `test_settings_doc` are
unaffected; the switch is documented in the block's comments, as `SAGUARO_GLM_VMM_DEBUG` (k4's) is,
and in the CHANGELOG entry.

## 4. Checks run on this host (no GPU)

This host has no ROCm (`which hipcc` empty, no `/opt/rocm`), no ggml
(`third_party/llama.cpp` absent — a CMake configure of any target would fail on it) and no card, so
nothing GPU-side was built or run. Every check below is CPU-only:

- **HIP block syntax check** — the edited block (`glm_multi.cu:157-371`, the `vmm_zero_fill` +
  fill loop included verbatim) extracted to `scratch/hipcheck/hip_block.inc` and compiled
  `g++ -std=c++20 -fsyntax-only -Wall -Wextra -DMAYA_USE_HIP -DSAGUARO_GLM_HIP_VMM` against a
  minimal stub `scratch/hipcheck/hip/hip_runtime.h` (k4's approach): rc 0, no warnings. The stub,
  the TU and the extracted block are under `scratch/` (gitignored, not committed); this sees a
  C++/type error in the edited block, not a ROCm build.
- **`tools/check_hip_compat.py`** — rc 0: every CUDA name the HIP build compiles has a mapping, no
  inline PTX, no void\* arithmetic (the fill casts `(char*)base + g.off` before the pointer use, as
  the grant does).
- **`tools/check_pre75.py`** — rc 0: the 184 Pascal-tier CUDA sources still guard every sm_70+
  intrinsic (the change is host-side; no device code touched).

Not run here, and why: the plan names no test module, so none was run — the fill's own arithmetic
is `glm_vmm_grant_plan`'s (already pinned by `glm_memory_test`'s `check_vmm_grant_plan`) and the
switch's reading idiom is `glm_env_default_on`'s (already pinned by `check_elastic_words`); the
CMake target `glm_memory_test` exists (`CMakeLists.txt:1783`) for the manager if the merge wants a
belt-and-braces CPU pass. The real gfx1201 HIP build is owed to the manager (section 5) — this host
cannot configure it.

## 5. The mortar repro and the bisect (the manager's)

On mortar's RX 9070 XT (gfx1201), stock GLM Maya-L HIP config. No GPU was run here; the config path
is the manager's (`SAGUARO_TEST_EXE` per `tools/card_tests/cardrun.py`; k4c's batch tool
`tools/card_tests/k4c_glm_start_batch.sh` is in the tree and takes the build dir):

1. **Build** the HIP engine for gfx1201 (the real ROCm pass — this host syntax-checked the block
   against a stub only):

   ```
   cmake -S . -B build-glm700 -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_BUILD_TESTS=OFF \
     -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
     -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" \
     -DMAYA_GGML_DIR="$PWD/third_party/llama.cpp"
   ninja -C build-glm700 maya
   ```

   and the CUDA GLM build (`maya` → `saguaro-glm`, sm_75) to confirm the unchanged branch still
   compiles clean (it is byte-identical; this is the gate).
2. **Arm 0 — the fix's defaults**: one start with `SAGUARO_GLM_VMM_DEBUG=1` under
   `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1`. Three outcomes, each decisive:
   - the start loads → the bounded fill cured it (the fault was a late-processed one from the
     gigabyte-walking fixed-part fill); keep `SAGUARO_GLM_ELASTIC_ZERO` at its default and run the
     standing decode/answer checks;
   - a refusal at a named span (`hipDeviceSynchronize after the zeroing fill refused: hip 700 ...
     N KiB at M MiB`) → read `M` against the `SAGUARO_GLM_VMM_DEBUG` reservation lines: a span inside
     the elastic state's reservation vs the expert pool's reservation says which bulk fill was
     walking; `dmesg`'s faulting address maps the same way;
   - the SAME layer-4 refusal as rc136 → the chunking did not move it; go to arm 1.
3. **Arm 1 — the fill bisect**: the same start with `SAGUARO_GLM_ELASTIC_ZERO=0` (the fill skipped;
   the grant, the map and the syncs of k4b/k4's guard all still run).
   - loads → the fault is ON the fill; the fix is then to zero nothing the weights overwrite — the
     expert pool is not zeroed on the CUDA branch and ik2/QFN never fill — a follow-up that skips
     the fill where a writer immediately overwrites (the pool's slots), keeping it where a reader
     could see fresh pages (the growing regions). One-line-per-site change on the reading this
     report's section 2 frames;
   - still refuses → the fault is not the fill at all; the existing bisect continues —
     `SAGUARO_GLM_ELASTIC_POOL=0` (the pool static, the contexts elastic) then `SAGUARO_GLM_ELASTIC=0`
     (the state static, rc135's shape) — and the refusal's own named call (`hipMemSetAccess on the
     grow's span` vs the fill's) plus `dmesg` say which VMM step to read next.
4. **If a start loads in any arm**, run the standing answer/decode checks and a short conversation
   (the fixed part's grow fires on admit; the rows path on `--parallel`), and 10 clean starts as
   k4b's proof asked.

## 6. Open questions and follow-ups

1. **Which fill faulted — the fixed part's bulk walk (sticky, late-processed) or the expert pool's
   own 2 MiB granule?** The log attributes the fault to a fill but the sticky code cannot say which
   one. The chunking addresses the first; `SAGUARO_GLM_ELASTIC_ZERO=0` bisects both; the reservation
   lines map the answer. If it is the pool's own granule, the follow-up is the skip-the-fill-where-a-
   writer-overwrites change (section 5, arm 1) — the CUDA branch's own shape.
2. **Is the grant's success still a promise?** k4b cured the 58-granule wall by chunking the grant;
   this start got past the wall (layer 4, not granule 58), so the chunked grant holds. If a future
   start refuses at `hipMemSetAccess on the grow's span`, the grant-not-applied question is back and
   k4b's §6 items stand.
3. **The 32-granule span for the FILL.** The fill now walks the grant's spans (32 granules = 64 MiB
   at 2 MiB granules). hy4's proven fills are smaller; if arm 0 still refuses at a 64 MiB span,
   `kGlmVmmGrantChunkGranules` is the constant — but it is shared with the grant, so a fill-only cap
   would be a new constant, not a change to the shared one.
4. **`SAGUARO_GLM_ELASTIC_ZERO=0` is a bisect tool, not a shipping default.** With it off, fresh
   pages are not zeroed anywhere the elastic path backs them — safe only as long as every backed
   span is overwritten before a kernel reads it, which the pool's slots are and the growing
   regions' are not guaranteed to be. It ships ON; the off setting exists for the card batch.
5. **The base move.** The worktree was cut from `saguaro/dev` (722 commits behind); the branch was
   fast-forwarded to the plan's named base `28c1305200` before any work (the tree was clean,
   nothing lost). The plan's base names int-136b and the failure's strings exist only there, so the
   ff was the reading's own instruction; noted here because the branch's first-parent history now
   differs from a dev cut.

## 7. Files touched

- `src/core/glm_multi.cu` (+47/-22, `976f6a87f1`): `vmm_zero_fill()` (:208) and the bounded-span
  fill loop (:327-349), both inside the HIP-only block; the CUDA branch untouched.
- `CHANGELOG.md` (+1, `19d2339f32`): the 1.3.6 entry at the section's top (the house's newest-first
  order, per `9b36f941d1`'s precedent).
- This report, force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way,
  per k4b's and bl45's precedent); the PLAN stays uncommitted per the plan's rule.
- `scratch/hipcheck/` (stub, TU, extracted block): gitignored, not committed.

No attribution lines on either commit; both name their files only (`git add` never `-A`);
`serve/qfn_engine.py` untouched (no `engines/qfn/serve/server.py` change, so nothing owed to
`tools/saguaro/extract_qfn_engine.py`); no path outside the worktree read or written; no GPU, no
engine, no ROCm.