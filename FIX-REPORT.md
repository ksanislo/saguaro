# FIX-REPORT-ds4-layer-split-145 - fixes for REVIEW-RESULT.md findings

All findings from REVIEW-RESULT.md have been addressed. Two FIX-FIRST findings (F1, F2) and two cheap nits (F4, and F3 noted) were fixed. One disclosed limitation (F5) was left standing as the review recommended.

## Fixes committed

### F1 (HIGH): regions() consumed single-card state shape, not per-card

**Finding**: `Impl::regions` (ds4_runtime.cpp:57) assumed one `rings` part (host_state's shape), but `host_state_multi` emits one `rings` part per card for multi-card splits. This caused out-of-bounds device pointers for layers past the first card.

**Fix**: Modified `regions()` to detect multi-card mode (via `spec.placement->devices.size() > 1`), collect all rings parts, and for each layer find the right card's rings part using its `LayerRange`. Calculate the offset within that part as `win_at[i] - win_at[first_layer_on_card]`. Also handles kv and score compressor offsets correctly per card.

**Commit**: ba09b2d7c2 "F1: fix regions() to consume per-card state shape from host_state_multi"

**File**: models/ds4/ds4_runtime.cpp

### F2 (MEDIUM): PeerComm hand-off used cudaMemcpyPeerAsync without enabling peer access

**Finding**: The trunk hand-off's PeerComm branch (ds4_model.cu:5359) built a `PeerComm` via `make_comm(CommKind::Peer, ...)` without enabling peer access first. The Comm's contract (comm_impl.hpp:7-9) says peer access is the load's job. Without it, `cudaMemcpyPeerAsync` either fails or rides untested driver staging (#2666: on a host-bridge pair, it can return success having moved nothing).

**Fix**: Added peer access enabling and testing before creating the Comm, following peer_experts.cpp's established pattern (lines 154-169):
1. Check if peer access is possible with `cudaDeviceCanAccessPeer`
2. Enable peer access both ways with `cudaDeviceEnablePeerAccess`
3. Test that data can be copied in both directions with a small copy (16KB)
4. Fall back to `HostBounceComm` where enabling refuses or the test copy arrives wrong
5. Disable peer access if the test fails (peer_experts.cpp:167-168)

**Commit**: e676fdea4b "F2: enable peer access before creating PeerComm for hand-off"

**File**: src/ds4/ds4_model.cu

### F3 (NIT): per-card cache_slots read not a plan item

**Finding**: `describe_host`'s per-card `cache_slots` read (ds4_pack.hpp:656-661) is beyond the plan's items. It cannot fire in the host flow (host_main.cpp describes before assigning cache_slots, and ds4 defines no bound_layout), so it's a no-op today. It mirrors glm_pack.hpp:410-411 and is harmless.

**Decision**: Left standing. The review notes it "mirrors glm_pack.hpp" and "is harmless". Removing it would diverge from the glm pattern without benefit. The report does not name it, but it's consistent with the codebase.

**File**: models/ds4/ds4_pack.hpp (no change)

### F4 (NIT): refusal path left Placement::layout empty

**Finding**: The refusal path (ds4_pack.hpp:585-590) returned with `pl.layout` at its default `""` where the base had set `"single"` before the ok check. Cosmetic only - the refusal is read through notes - but a host line printing the layout would print an empty string.

**Fix**: Set `pl.layout = "single"` before the early returns at lines 585 and 593.

**Commit**: 997f5a45e0 "F4: set Placement::layout='single' before early returns in describe_host"

**File**: models/ds4/ds4_pack.hpp

### F5 (NIT, disclosed): pipe's per-slot bounce dead for trunk hand-off

**Finding**: The pipe's per-slot bounce (ds4_model.cu:29400-29413) is dead for the trunk hand-off, which moved to the Comm at step 3. The report discloses it: "left standing as the pipe is"; it costs pinned memory in the pipe path only.

**Decision**: Left standing. The review discloses it and the report says "left standing as the pipe is". Removing it would be cleanup, not a fix.

**File**: src/ds4/ds4_model.cu (no change)

## Tests run (CPU-only, no GPU)

### check_env_ban.py
```
env ban: 3194 reads, all in the allowlist (2347 pairs)
```
**Result**: PASS

### CPU test modules (from scratch/build-step2)
- `exec_choose_test`: 1754 checks OK
- `exec_comm_test`: 218 checks OK
- `ds4_pack_test`: 3469 checks, 0 failed
- `conv_arena_test`: 245 checks OK
- `ds4_giveway_test`: ok

**Result**: All PASS

### serve.test_ds4_host
```
Ran 23 tests in 0.022s
OK (skipped=2)
```
**Result**: PASS (2 skipped as expected - no built saguaro-model-toy)

### HIP syntax check
Checked the two changed TUs through the database's entries with `-fsyntax-only`:
- `src/ds4/ds4_model.cu`: OK
- `models/ds4/ds4_runtime.cpp`: OK

**Result**: 2/2 PASS

### CUDA build
Built the changed targets under `scratch/build-cuda` with nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `nice`:
- Deleted `ds4_model.cu.o` and `ds4_runtime.cpp.o` first
- Built `maya-ds4` and `saguaro-model`

**Result**: PASS (rc 0, both TUs compiled fresh, both programs linked)

## GPU tests left to the manager

Per the brief, no GPU tests were run. The following GPU tests are owed to the manager:

1. **The two-card split run** (step 3's owed run): the hand-off under load and the ring's staging. This will exercise F1 and F2's fixes at the first conversation attach and first hand-off on the P2P-capable pair.

2. **The old program's `--tp 1` multi-card run**: `forward_serial`'s hand-off rides the Comm there too.

3. The full HIP sweep (the database's 755 entries) and the full integration builds - the integration runs those once; not owed to this review.

## Summary

- **F1 (HIGH)**: FIXED - regions() now consumes per-card state shape correctly
- **F2 (MEDIUM)**: FIXED - peer access enabled and tested before PeerComm creation
- **F3 (NIT)**: Left standing (harmless, mirrors glm pattern)
- **F4 (NIT)**: FIXED - layout set to "single" before early returns
- **F5 (NIT)**: Left standing (disclosed, cleanup not fix)

All FIX-FIRST findings addressed. All CPU tests pass. HIP syntax and CUDA build pass. GPU tests left to manager.