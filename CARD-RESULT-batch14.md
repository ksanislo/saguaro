# p125u - mortar card batch 14 (test/p125-card14 = dev 74e9466f1 + g11 + p125z + p125u + g9, HIP gfx1201) - FAIL, one step further

ik2_kv_start.sh CONTEXTS="32768 262144" READ=20000 GROW=60000. At 262144:
- 20K read "alpha"; give-back 7 chunks (free 1.46 GiB) - as batch 12
- THE GIVE-WAY WORKS NOW (batch 6/8/12's pass bar): "kv: the expert tier gave way: 299 experts moved to host RAM, 1.00 GiB of
  VRAM returned to the card (asked 0.95 GiB, free now 1.61 GiB, 2773 slots left in VRAM, 299 experts demoted since the load)"
- no GPU fault this time (batch 12's kv_take illegal access is gone; no amdgpu page fault in the kernel log)
- then 46 s into the 60K growth read (37,888 of 39,044 tokens of a chunk read): "saguaro ik2: expert cache: no slot free"
  and the engine exits 1 (HTTP 503).
So after the give-way shrank the pool to 2773 slots, a read step asked the expert cache for a slot and it had none free -
the cache aborts instead of evicting. Find the "no slot free" site; after kv_take the cache must still evict (LRU / the
take_plan's survivors) - check that the shrunk pool's free list, owner/used arrays and n_slots/n_active agree after the
rebuild (ExpertCache::rebuild_free at ik2_main.cu ~2231), that a demoted expert's slot is not counted twice, and that a
read chunk's working set larger than the remaining slots streams (reads through the bus, as the give-way line says)
instead of needing a VRAM slot. Log: mortar /storage/llm/sag-cardtest/scratch/ik2-kv-start-card/engine-262144.log line 61
(give-way) .. 108 (exit). Rerun: the same test; pass = the growth read answers.
