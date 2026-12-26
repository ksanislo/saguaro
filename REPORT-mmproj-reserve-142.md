# mmproj-reserve-142
- Step 1 was already done (commit ef849fadf6): picture_facts zeroes the vision loan for a
  CPU encoder (on_card false) and keeps it for a card one; this job pinned it in a plan test
  (7ab432a47a: card_demand through picture_facts, 4096 on-card, 0 CPU).
- Step 2: HostLoop now keeps each picture's encoding in host RAM (encode_cached in
  runtime/sched/src/host_loop.cpp), keyed by a 128-bit FNV fold of the pixels plus the
  encoder file (HostConfig::vision_file, set from the mmproj in host_main.cpp), LRU cap 64
  (HostConfig::pic_cache_cap, 0 disables), freed with the loop. Cache hits never reach the
  tower; misses encode once, in one filtered IMG1 blob, merged back in prompt order.
- Step 3: host_pictures_test CPU cases - a fresh read encodes nothing (same row_sum),
  another picture encodes, a cap of 2 evicts the oldest, and a new loop (other mmproj)
  encodes again. pic_build and the abandon path are untouched.
- Tests run: ctest -R '^host_pictures_test$' passes; host_place_test passes (step 1).
  CPU-only build (scratch/build-cpu); no HIP/CUDA touched (host files only, no syntax check
  needed), no GPU runs of any kind.
- Open questions: none blocking. The fold is not cryptographic (no SHA-256 in the C++ tree); a 128-bit collision would need deliberate forgery of picture pixels.
- Not done here, for the manager: GPU-side verification that a real mmproj run on the card
  still reserves its loan and that CPU towers see the same rows through the cache.
- Files: runtime/sched/{include/saguaro/sched/host_loop.hpp,src/host_loop.cpp}, app/model_host/{host_main.cpp,tests/host_pictures_test.cpp,tests/host_place_test.cpp}, include/saguaro/model/model.hpp.
- No push, per ref/RULES.md.
