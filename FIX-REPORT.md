# FIX-REPORT - nc-ep-layer-142 (review of REVIEW-RESULT.md)

Every FIX-FIRST finding fixed; all three nits fixed. Two commits:
`4a0d7fd30a` (both High findings) and `20c39cdaa1` (nits).

## High - plan item 3: no bit-for-bit logits test with the switch ON

Fixed. New block in `models/nemochonk/tests/model_place_fake_test.cpp`
(after the H1 block): `SAGUARO_NC_EP_PER_LAYER=1` set before the `NcModel`
is built, then the H1 script through `NcModel::give_way` /
`refill_experts` / `take_back` - EP on and every expert resident at bind,
`same(..., ref)` at bind, after the give-way, after the refill, and after
take-back; EP off and every expert back to its owner after the give-way,
EP on again with the load's split and every expert resident after
take-back. `NcExperts::ep_per_layer()` (`nc_experts.hpp:121`) is asserted
true, so the block cannot pass on the legacy path by accident. The
pre-existing synthetic NcExperts block's stale comment ("pinned by the H1
block above ... switch off") was corrected to point at this block.

Honest limit: the tiny fixture's one 32-slot chunk holds every card-1
expert, so the NcModel give-way touches all 3 layers and cannot
discriminate per-layer vs whole-pair. That discrimination stays with the
synthetic 32-layer NcExperts block; this block proves the switch-ON
`give_vram` / `ep_on_per_layer` path through NcModel answers bit for bit.

## High - plan item 2, third clause: no recorded-step check under the switch

Fixed as far as gpu::fake allows, and the inherited part is marked here.

- Added to the switch-ON NcModel block above: `NcModel::can_capture(1, 1)`
  is asserted false (no step is ever recorded on gpu::fake, so none can be
  replayed stale), and `NcModel::graph_invalidations()` - new accessor
  (`models/nemochonk/model/nc_model.hpp`, next to `can_capture`, now
  public) over `GraphCache::invalidations()` - is asserted to increase
  after `give_way` and again after `take_back` with the switch on. So a
  give/take-back under per-layer EP is now exercised at NcModel level
  through the whole-cache drop, not only via `NcExperts` and the direct
  `invalidate()` call in `graph_fake_test`.
- Inherited-unchanged: `models/nemochonk/model/nc_model.cpp`'s
  give_way / take_back diff is still comments only; the drop is still
  whole-cache on any move, per-layer or not. Keeping an untouched layer's
  graph is step 6's scoped invalidation, unchanged by this branch.
- Not checkable here: an actual recorded graph replayed after a
  give/take-back needs a GPU backend with capture enabled (capture is
  gated off, `can_capture` returns false). That stays a card check - see
  "Still owed" below.

## Nits

- Partner expansion in `ep_on_per_layer` - fixed
  (`models/nemochonk/model/nc_experts.cpp`, `ep_on_per_layer`): the
  legacy `ep_on` expansion (layers whose `dev` is in the pair, `far_dev`
  still -1, not already a candidate) is now mirrored before the set
  check, so a pair's layers come back as one set whatever card the
  take-back came from.
- Header comment `nc_experts.hpp:138-139` - fixed: "one layer at a time
  back on" now reads "the layers the pair lost back on as a set".
- Past-cap tail slots in the need check - fixed
  (`models/nemochonk/model/nc_experts.cpp`, `ep_on_per_layer`): `have`
  now counts only slots below `P->cap` per allocated chunk
  (`min(kChunk, cap - c * kChunk)`), not `chunk.size() / slot_bytes`,
  so a tail chunk's `-2` slots no longer inflate the capacity the
  fallback's `layer_resident` check then has to rescue.

## Verification (CPU only, one test at a time; no GPU run)

- `nemochonk_model_place_fake_test`: 1100 checks, 0 failed (was 947).
- `nemochonk_model_place_fake_test_pooled` (`NEMOCHONK_LANE_POOL=1`):
  1100 checks, 0 failed.
- `nemochonk_graph_fake_test`: 58 checks passed (unchanged).
- HIP: `-fsyntax-only` through the existing
  `scratch/hip-syntax/configure/compile_commands.json` (674 entries,
  configured once by the reviewer) for only the two changed `.cpp`
  files, `nc_model.cpp` and `nc_experts.cpp` (the changed headers ride
  in those entries): both exit 0. The full 668-file sweep was not
  re-run. The test file has no HIP part (CPU `gpu::fake` build,
  `models/nemochonk/CMakeLists.txt:441-452`).
- CUDA: `nemochonk_model` forced rebuild of `nc_experts.cpp` and
  `nc_model.cpp` with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  arch 75, `-j6`: exit 0.

## Still owed (manager only, no GPU run here)

- The card test named in `REPORT-nc-ep-layer-142.md:69-79`:
  `nc-ep-layer-142` paired-card A/B, switch on vs unset, forced
  give-way mid-run and take-back at the next quiet point; pass rule
  unchanged (untouched layers stay paired, greedy tokens identical,
  all layers re-paired after take-back).
- With that: a recorded decode step replayed after a per-layer
  give/take-back on a capture-capable card (capture is gated off today,
  so only the whole-cache drop's count is pinned here).
