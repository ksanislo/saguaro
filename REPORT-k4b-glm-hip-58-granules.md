# REPORT-k4b-glm-hip-58-granules — GLM Maya-L's HIP expert pool hangs ~58 granules in: the grant is each grow's own span, chunked at 32

Branch `saguaro/q1-k4b-glm-hip-58-granules`. Plan: `PLAN-k4b-glm-hip-58-granules.md`. Two commits:
`c85064220` branches from `saguaro/q1-k4-glm-hip-start` (it carries k4's fix `39412f6f4`, which the
card batch showed did **not** cure the hang), and `fdd06d940` is the grant fix. No GPU, no ROCm, no
nvcc/hipcc and no card were used; every check run is on this host and is listed at section 4. The
mortar repro and the 10-clean-starts proof are the manager's — the steps are in section 5.

## 1. The failure the plan records

Card batch 12-05 on mortar's RX 9070 XT (gfx1201), stock `saguaro-l-hip.json`
(`~/scratch/cardbatch/logs/glm-fix-{1,2}-hang.log`, `glm-ctl-{1,2,3}.log`): **0/2 starts on the fixed
build (`39412f6f4`) and 0/3 on the unfixed beta** — every start hangs in `fast_setup` →
`el_pool_alloc` → `ElPool::grow` → `vmm_back` right after the pool's `reservation of 6404 MiB` line.
The zeroing `hipMemset` of the granule at offset ~`0x7200000`-`0x7400000` (~57-58 × 2 MiB granules
into the pool) never finishes: GPU 100 %, no fault, no hip 700, `dmesg` quiet. The wall is
deterministic to the granule.

k4's fix synced the zeroing fill and attributed its refusal at the granule (`39412f6f4`). It cannot
catch this one: the hang is **inside** the fill (the memset/sync never returns), not a refusal the
sync would name, and the access grant the fill would be attributed to reported `hipSuccess`. So the
plan's reading frames it: **one whole-prefix `hipMemSetAccess` over many mappings is not applied past
some count on this ROCm** — the grant answered success but never gave the high granules their access,
and the zeroing fill that named one spun.

## 2. What the code reading found

The GLM HIP VMM path (`src/core/glm_multi.cu`, the `MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM` block) was
read against the two card-proven siblings the plan names, and the pool's grow order was traced:

- **The pool's layer 0 grows the prefix grant one granule at a time, and that is where the wall is.**
  `el_pool_alloc` lays every MoE layer's slots into one reservation; `ElPool::grow`
  (`glm_multi.cu:416`) backs each layer granule by granule. The first layer sits at offset 0, so its
  `from_base` is true and the G16 form granted **the whole backed prefix** `[base, off + bytes)` on
  every granule: granule *k*'s grant covered *k+1* mappings. At granule 57 that is a 58-mapping
  `hipMemSetAccess` — exactly the plan's wall. Layers behind it (`from_base` false) already took the
  span form, so the prefix grant is the only shape the pool's first layer ever asked for.

- **hy4's G16 prefix form works on this card, but hy4's prefixes stay shallow.** G16
  (`src/hy4/hy4_model.cu:4525-4609`) grants the whole backed prefix because the 12-02 card check
  refused the abutting span form once — but hy4's rows grow by doubling (`el::vram_backed`,
  `src/hy4/hy4_elastic.hpp:118`), O(log) grows, so a prefix grant covered only a handful of mappings
  (k4's report §6: "hy4's G16 grants covered 1-4 mappings"). GLM's pool grows granule by granule, so
  its prefix reaches thousands. The prefix form was never card-proven at GLM's depth; this is the
  first time it was asked to.

- **The span form is the one this card has proven, three times over.** ik2's card-batch-6
  (`src/ik2/ik2_vmm.hpp:501-544`, `map_units`: one `hipMemSetAccess` over the freshly mapped span,
  handles released at the map), QFN's `commit_run` (`engines/qfn/src/core/vmm.cpp:397-415`: one grant
  over a run of freshly mapped chunks, handles kept), and — closest of all — **GLM's own CUDA branch**
  (`glm_multi.cu:118-141`), which has always granted each grow's own span and whose elastic runs (the
  4× T4 box, Maya-L since 1.2.5) are clean. The HIP prefix-first grant was the unproven addition
  borrowed from hy4; the span form is the proven one.

- **A large single grow is the same wall waiting.** `el_create` backs the elastic state's fixed part
  in **one** `vmm_back` call (`glm_multi.cu:777`, `e->back(0, fixed, …)`) — ~1500 granules for
  Maya-L's indexer rings, granted `[base, fixed)` in a single `hipMemSetAccess` under the old form.
  k4's follow-up 1 named this ("up to ~1500 mappings in one grant, larger than any grant this card has
  proven"). It has not run yet at the load (the fixed part is backed at conversation admission,
  `glm_model.cu:3918`, with `back_fixed=false` at the load, `glm_multi.cu:1220`), which is why the pool
  hangs first — but it would hang the same way once a conversation is admitted.

## 3. The fix (`fdd06d940`)

**`src/core/glm_memory.hpp`** — the grant planning as pure arithmetic, so it is checked without a
card (the house reason `glm_hip_alloc_step` and the env words live here):

- `kGlmVmmGrantChunkGranules = 32` (`glm_memory.hpp:433`) — the cap on the mappings one
  `hipMemSetAccess` may cover. 32 is the plan's figure and sits under the ~57-58 wall with headroom.
- `GlmVmmGrantRange` (`glm_memory.hpp:436`) — one grant range: `{off, bytes}` from the reservation's
  base.
- `glm_vmm_grant_plan(off, bytes, gran, chunk_granules)` (`glm_memory.hpp:447`) — the ranges a grow of
  `[off, off + bytes)` grants: **the grow's own newly mapped span**, cut into chunks of at most
  `chunk_granules` granules. The chunks cover `[off, off + bytes)` exactly and in order, each is a
  whole number of granules, none is longer than the cap. The prefix forms are gone, so this answers
  the same for every grow, abutting the base or behind a gap alike; `bytes` 0 (or no granule) grants
  nothing.

**`src/core/glm_multi.cu`** — the HIP `vmm_back` grant block (`glm_multi.cu:267-296`):

- The grant is now `glmfast::glm_vmm_grant_plan(off, bytes, gran)` issued as one `hipMemSetAccess` per
  chunk over the grow's own span. The pool's granule-by-granule grow becomes **one grant per granule**
  (the 58-mapping prefix grant is gone); the fixed part's ~1500-granule grow is cut into 32-granule
  chunks (k4's follow-up 1, closed as a side effect).
- The G16 prefix-first form, its per-process form learning (`g_form`) and the span/prefix retry are
  **removed** with the wall. `from_base` is taken and not used on HIP (`(void) from_base`,
  `glm_multi.cu:280`) — exactly as the CUDA branch already does (`glm_multi.cu:120`) — so every grow,
  first layer or behind a gap, is granted its own span. A refused chunk names the call, the driver's
  code, the bytes and the offset (`hip_why`), rolls the granule back, and fails the grow.
- The map loop, the zeroing fill, k4's post-fill `hipDeviceSynchronize` guard and the per-granule
  unmap give-back are unchanged; the CUDA branch is untouched.
- Comments that described the prefix-vs-span split (the file header, `vmm_back`'s doc and inline
  comments, `Grow::prefix`, `ElPool::grow`'s `from_base`, `el_create`'s region loop) now say the grant
  is the grow's own span; `prefix` and `from_base` remain as layout/signature markers only.

**`tests/glm_memory_test.cpp`** — `check_vmm_grant_plan` (`tests/glm_memory_test.cpp:226`, wired into
`main` at `:342`) checks the planner without a card: the pool's one-granule grow is one grant at its
own offset; the cap boundaries (31/32/33 granules, the wall's 58 as 32+26, a 3202-granule fixed part
as 101 chunks); a mid-reservation grow starting at its own `off`, never the base; the `chunk_granules`
parameter (1, 0→default, 16); the empty grow; and a coverage sweep over granules {4 KiB, 2 MiB, 3 MiB}
× sizes 1..200 × offsets — contiguous from `off` to `off + bytes`, whole granules, none over the cap.

The plan's two candidates — "grant each grow its own new span" and "grant the prefix in chunks of ≤ 32
granules" — are one shape here: the per-grow span **is** the plan's first candidate, and the 32-granule
cap **is** the second candidate's bound applied to that span. The per-grow span is the default because
it is the shape this card has proven three times (ik2, QFN, GLM's CUDA branch) and because it grants
each mapping exactly once (O(n), no re-granting) where the chunked prefix would re-grant the whole
prefix on every grow (O(n²)).

## 4. Checks run on this host (no GPU)

This host has no ROCm, no nvcc/hipcc and no card (`which nvcc hipcc` finds only `g++`/`c++`), so
nothing GPU-side was built or run. Every check below is CPU-only:

- **`glm_memory_test`** (the plan's named CPU unit test, `tests/glm_memory_test.cpp`) — built
  `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude`, run: `GLM memory policy checks passed (CPU
  only)`, rc 0. The new `check_vmm_grant_plan` is among the passing checks. (The CMake target
  `glm_memory_test` already exists, `CMakeLists.txt:1783`; the direct build matches the CI line the
  G20/G21 commits used.)
- **HIP block syntax check** — the `MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM` block (`glm_multi.cu:156-345`)
  extracted verbatim to `scratch/hip_block_body.inc` and compiled `-fsyntax-only -Wall -Wextra
  -DMAYA_USE_HIP -DSAGUARO_GLM_HIP_VMM` against a minimal stub `scratch/stub/hip/hip_runtime.h` (k4's
  approach, no ROCm here): rc 0, no warnings. The stub and the scratch TU are under `scratch/`
  (gitignored, not committed); this sees a C++/type error in the edited block, not a ROCm build.
- **`tools/check_hip_compat.py`** — rc 0: every CUDA name the HIP build compiles has a mapping, no
  inline PTX, no void\* arithmetic (the grant casts `(char*)base + off` before the `hipDeviceptr_t`
  cast, as before).
- **`tools/check_pre75.py`** — rc 0: the 176 Pascal-tier CUDA sources still guard every sm_70+
  intrinsic (the change is host-only; no device code touched).

Not run here, owed to the manager (section 5): the real gfx1201 HIP build and the CUDA GLM build.

## 5. The mortar repro and the 10-clean-starts proof (the manager's)

The plan scopes the card proof to a later SHORT prepared batch by the manager. On mortar's RX 9070 XT
(gfx1201), stock `saguaro-l-hip.json`:

1. **Build** the HIP engine for gfx1201 (the real ROCm pass — this host syntax-checked the block
   against a stub only) and the CUDA GLM build (`maya` → `saguaro-glm`) to confirm the unchanged CUDA
   branch still compiles clean.
2. **The 10-clean-starts proof**: 10 starts with `SAGUARO_GLM_VMM_DEBUG=1`. Each must get past the
   pool's `reservation of 6404 MiB` line and back the expert pool to completion (no hang at granule
   ~57-58), then admit a conversation (which backs the elastic fixed part — the ~1500-granule grow,
   now chunked) and decode. A start that hangs again names the granule and the call in the engine log
   and `dmesg`; the `SAGUARO_GLM_VMM_DEBUG` reservation lines map a faulting address onto its
   reservation (k4's permanent diagnostic).
3. **If a start still hangs or a grant is refused**, the engine log's `hipMemSetAccess on the grow's
   span refused: hip <code>` line and the refused range's offset say which shape to try next (section
   6, item 3).

No attribution lines on either commit; nothing outside the worktree was read or written;
`serve/qfn_engine.py` is untouched (no `engines/qfn/serve/server.py` change, so nothing owed to
`tools/saguaro/extract_qfn_engine.py`).

## 6. Open questions and follow-ups

1. **Is the wall the per-call mapping count?** The plan's hypothesis (a whole-prefix grant not applied
   past some count) is what the fix assumes; the 10-clean-starts batch is what confirms it. If the pool
   now backs past granule 58 and the fixed part backs cleanly, the reading holds. If a start still
   hangs at a granule, the fault is elsewhere and k4's follow-ups 2 (the ~3 GB fixed-part fill — chunk
   the memset, not just the grant) and 4 (a non-GLM-VMM writer, the P125z class) are the next reading.
2. **The exact count, and the cap's headroom.** The wall is at ~57-58 mappings; the cap is 32
   (`kGlmVmmGrantChunkGranules`). If the card batch shows grants failing below 32 mappings, the cap is
   a one-constant change (and the planner already takes it as a parameter). 32 was the plan's figure.
3. **Does the span form get refused on this card?** hy4's 12-02 check refused an abutting span grant
   once (hip 1) — but that was against a handle hy4 had released at the map, and ik2 (released handle)
   and QFN (kept handle, GLM's pairing) both run the span form clean on this card, so a refusal is
   unlikely. The fix has **no** automatic fallback: a refused chunk fails the grow with a named error.
   If the batch shows a refusal, the plan's other candidate — the whole prefix in ≤32-granule chunks —
   is the fallback to add (the planner already produces prefix coverage if `glm_vmm_grant_plan` is
   called with the prefix span; the retry/learning would return).
4. **The vestigial `from_base` / `prefix`.** Both are now markers only (the grant no longer branches on
   either). They are kept for the `vmm_back` signature and CUDA-branch parity; a follow-up could drop
   them from the HIP path entirely if the manager wants the dead parameter gone.
5. **The fixed part's fill size** (k4's follow-up 2) is unchanged — the grant is chunked, but the
   ~3 GB `hipMemset` of the fixed part is still one fill. If the batch attributes a fault to a fill
   rather than a grant, chunking the fill is the next step.

## 7. Files touched

- `src/core/glm_memory.hpp` — `kGlmVmmGrantChunkGranules`, `GlmVmmGrantRange`, `glm_vmm_grant_plan`
  (the pure grant planner) and their comments.
- `src/core/glm_multi.cu` — the HIP `vmm_back` grant block (per-grow span, chunked at 32; the G16
  prefix-first form and its form learning removed; `from_base` taken-and-not-used) and the comments
  that described the old split. The CUDA branch is untouched.
- `tests/glm_memory_test.cpp` — `check_vmm_grant_plan` and its `main` wiring.
- `REPORT-k4b-glm-hip-58-granules.md` — this report (force-added past the ambient `REPORT-*.md`
  exclude, the house way).

`c85064220` is the branch merge (k4's `39412f6f4` and its report under the 58-granule work); it changes
no source beyond what the merge brought in.