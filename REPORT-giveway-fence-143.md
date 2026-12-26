# Report: giveway-fence-143 (bughunt-143, finding 2)

Branch saguaro/q1-giveway-fence-143, from b3ab99b709. Engine code in a2cbe24f10, more tests and the changelog line in b2730f7182.

## The bug, checked
Confirmed. When a reader outlasted the 250 ms wait, `relieve_ram_floor` returned with its local list of page runs lost. The
experts stayed cut, their pages stayed in RAM, and later reliefs looked only at live offsets.

A second fault in the same function, also real: a take-back running beside a waiting relief could make a place live again,
and the relief then discarded it, so the engine read zeros as weights. A locked page hides this, because the OS refuses to
discard it. With no page locks the old code fails tests 11 and 12.

## The remedy: remember the pages
Putting the offsets back was not chosen: each try would cut and restore again, and a long read would never let a relief finish.
- `complement_held_` lists the trimmed places not discarded yet, each with the fence epoch opened after its cut.
- **Next relief:** it first frees every listed place whose readers are done, then counts the rest toward its ask and cuts only
  what is still missing. Repeated time-outs for the same bytes therefore cut once.
- **Readers:** a place is discarded only after its own epoch is quiet, and under `complement_mu_`, one place at a time.
- **Take-back:** a listed place still holds its expert. It is made live again without a file read and leaves the list under the
  same lock. Only one take-back runs at a time, and a relief cancels a running background round.
- **Counts:** a relief returns the bytes the OS really released. `relievable_ram_bytes` includes the listed pages.
- Listed places under a GPU registration wait until it is gone, since pinned pages would not be freed.
- A take-back whose file read fails, or whose expert moved meanwhile, lists the pages it wrote. They were stranded before.

## The same pattern elsewhere (by reading, except where a test is named)
- Prefetch ring (opt-in): fixed. Holds of landed copies are dropped at a relief (test 10b).
- `ExpertVramEvictable::give_chunks`: fixed. After a failed wait the next give unmapped the chunks without uploading the card's
  residency table (test 2b).
- `kvg_ensure` in generate.cpp has the same shape as `give_chunks`. NOT changed: I found only a device error that triggers it.
- K/V host copies (layer.cpp), the K/V window, `ExpertCache::shrink`, runtime/ `DeviceArena` and `Store`: no case found.

## Checks (CPU only)
- `relief_fence_test`: 93 checks pass; `evict_experts_test`: 44 checks pass.
- Against the old engine code all seven new cases fail (one of them by a bus error).
- Thread sanitizer: the whole `relief_fence_test`, 0 warnings.
- HIP syntax (gfx1201): expert_source, evict_experts, remote_experts and peer_experts are clean. The two test files are not in
  the HIP compile database.

## Not covered
- The full engine was not built and the full ctest was not run.
- No test covers the path that unregisters pinned experts (`allow_unpin`), or AMD's locked ranges at run time.
- A card run should show: a long prompt read beside a growing chat with RAM short, the "relief waited 250 ms" line, then
  `available` rising at the next relief.
