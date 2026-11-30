# CARD RESULT (manager, mangonel 4x T4, 11-30 09:42-10:12 PST) - FIX-FIRST: the off-thread park does not keep the other chat streaming

FIX-FIRST

Run: tools/card_tests/park_beside.sh (dev b1c13472d + t4b) on a stage tree = dev + s7 + s8, the stage build's saguaro-mm3,
config /opt/llm/saguaro/configs/MiniMax-M3.1-Flash-Maya-S.json test copy, SIZE=100000, arms on / off (SAGUARO_MM3_PARK_MB=0).
Full output: ref/card-mm3-100k.out; the on arm's engine log: ref/card-mm3-100k-on-engine.log.

| | on (this branch, 4.0 GB pool) | off (inline park) |
| --- | --- | --- |
| A (100K tokens) saved while B streams | 7.88 GB in 19.5 s (NOTE 09:55:00.006, inside B's window) | 7.88 GB in 16.5 s |
| B's longest gap (outside C's prompt reads) | **22.218 s** | 19.438 s |
| B's p99 gap | 0.426 s | 0.402 s |
| A's restore | 100033 tokens reused, read back in 6.9 s | 100033 reused, 5.9 s |

The off-thread path ran ("conversations are set aside off the serve thread, into 4.0 GB of pooled RAM"), the park landed
inside B's stream, and B still stalled for about the park's whole duration - so the decode waits on the background park
somewhere: the pool (4.0 GB) is smaller than this 7.88 GB conversation - your own rule says a conversation bigger than the
free pool is written INLINE ("a conversation bigger than the free pool is written inline as today") - check first whether
this park took the inline fallback (and say so in the log: one NOTE line naming the path a park took); if it did, the pool
sizing (a quarter of kv_ram, clamped to [512 MiB, 4 GiB]) makes the feature a no-op exactly where it matters (100K+
conversations are 8 GB+). Then, for the background path itself: find every wait the serve/decode thread can hit while a
park job runs (park_capture's cudaEventSynchronize on the job's gate, the D2H on which stream, any lock the decode step
takes that the worker holds, the device pool / allocator), and remove it. Also: the save rate is 0.4 GB/s (7.88 GB in
16.5-19.5 s) on PCIe 3 x16 cards that copy at ~10 GB/s - say where the time goes (pageable D2H? per-layer small copies?
file write on the same thread?).
Acceptance (manager reruns the same script): on arm's max gap outside C's reads well below the off arm's (< 0.6x), A
restores, no errors. Keep NVIDIA/AMD both building; the HIP syntax check must pass.
