# Review - mmproj-reserve-142

VERDICT: MERGE-WITH-NITS

Rules checked: D-069 (no decision by card product name; the loan decision reads `VisionSpec::on_card` only, host_plan.hpp:227; SPEC-saguaro.md itself is not present in this worktree, no other SPEC rule ids touched)

## Plan conformance

| Item | Status |
|---|---|
| 1. No card room reserved for a CPU encoder; card-encoder code path kept, decided by where the encoder really is | done (7ab432a47a, pinning pre-existing ef849fadf6; host_place_test.cpp:649-663) |
| 2. Picture encoding kept in host RAM, keyed by content hash and encoder file, small limit with oldest out, freed on unload | done (e0c79071f4: encode_cached, host_loop.cpp:940-1017; cap 64, host_loop.hpp:76; freed host_loop.cpp:229) |
| 3a. CPU test: plan with and without an encoder on the card | done (7ab432a47a, host_place_test.cpp:649-663) |
| 3b. CPU test: second turn encodes nothing | done (13d1668e76, host_pictures_test.cpp:530-537) |
| 3c. CPU test: another picture is encoded | done (13d1668e76, host_pictures_test.cpp:538-540) |
| 3d. CPU test: the limit holds (oldest out) | done (13d1668e76, host_pictures_test.cpp:543-565) |
| 3e. Encoder kernels and stop/abandon path untouched | done (diff touches neither; pic_build host_loop.cpp:1078 unchanged) |
| Finish with REPORT-mmproj-reserve-142.md (20 lines) | done (69322d9c2a, exactly 20 lines) |

No required item is missing or deferred by the coder. No test changed from answered to refused/fails; no assertion weakened.

## Findings

### Nits

- **Multi-picture merge is untested.** Every new cache case (host_pictures_test.cpp:515-583) uses single-picture blobs, so the filtered-blob encode, prompt-order merge, duplicate-in-one-blob dedup and partial-hit paths in encode_cached (host_loop.cpp:950-1004) are exercised only by inspection. The merge logic reads correct for those cases, and real towers (models/nemochonk/model/nc_vision.cpp:40-45, models/glimmer/vision/glm_vision.cpp:371-390) encode each picture independently of blob position; the toy tower's `which`-dependent rows (app/model_host/tests/toy_family.cpp:87) would mask a position-dependent bug, but it is not one in the real towers. Add a two-picture case (one cached, one new) if the next picture job touches this code.
- **Encoder-file keying is untested (and redundant within a loop's life).** The unload case (host_pictures_test.cpp:567-583) changes both the loop and `vision_file`, so it proves per-loop freeing, not that the key includes the encoder file. `HostConfig::vision_file` is fixed for a loop's lifetime and the cache is per-loop, so the key part cannot be exercised through the public API; harmless as defence, but the comment in host_main.cpp:968 overstates what the test pins.
- **The cache key is a 128-bit FNV fold, not a cryptographic hash.** host_loop.cpp:99-115 (seed `a` also drops a digit from the canonical FNV offset basis - the same pre-existing typo as toy_family.cpp:76, functionally harmless). The coder discloses this in REPORT-mmproj-reserve-142.md:16. Acceptable for the tree's no-SHA-256 constraint; a deliberate pixel forgery could collide.
- **Batch eviction can drop an entry encoded in the same batch** when a blob's misses alone exceed the cap (host_loop.cpp:1012-1015, while-loop pops front per insertion). QFN protects in-use entries (serve/qfn_engine.py:4193-4198); here the merged file is already written before insertion, so the current request is unaffected - only cache completeness. Nit only.

### Checked, no finding

- Correctness of the merge, hit LRU move-to-back, miss dedup, `start` preservation in the filtered blob (host_loop.cpp:130-134), SVE1 header order (host_loop.cpp:151 vs img1.hpp:120-128), and the two abandoned checks mirroring the old encode_loop path (host_loop.cpp:975-978, 1007-1011).
- Threads/locks: `pic_cache_` is touched only from the single encode thread and the destructor after `enc_th_.join()` (host_loop.cpp:228-229); no nested lock, no stdout added.
- Feature OFF: `pic_cache_cap <= 0` bypasses encode_cached and takes the old direct `tower_->encode` path (host_loop.cpp:1056-1057). (No CLI switch sets it; the plan required no OFF switch.)
- serve/qfn_engine.py untouched; no paths outside the repo, no secrets; `git diff --check` clean; D-069: no product-name decision anywhere in the diff.
- CUDA/HIP: no .cu/.hip/.cuh file changed and model.hpp's change is comment-only, so no CUDA build or HIP syntax check applies (stated, not deferred). CPU build of host_pictures_test and host_place_test rebuilt and both pass (ctest, scratch/build-cpu).

## Left for the manager (GPU)

- GPU-side verification that a real mmproj run on the card still reserves its loan and that CPU towers see the same rows through the cache (as the coder's report lists); plus a real-tower multi-picture filtered-blob run, for the same reason as the first nit.
