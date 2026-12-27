# Picture fixes for 1.4.3 (saguaro/q1-pictures-fix-143, from b3ab99b709)

Findings of `plans/q1/bughunt-143/REPORT-bughunt-143.md`. All of 1, 3, 4, 5, 6, 7 hold in the code; none was wrong. Finding 2
(QFN) is another job. CPU work only: no card, no engine, no server was started.

| Finding | Commit | What changed |
|---|---|---|
| 1 use after free | 64caf80b8f | the chats parked for an encode are kept by id; when the room goes back, one that is gone, in a file, leaving or another row's is skipped |
| 3 wrong card | 989d083446 | one card, `HostConfig::vision_dev` = the first of `--devices` (where the plan books the loan): its free memory, the chats' bytes on it, and the only card the vision program sees (`CUDA_`/`HIP_VISIBLE_DEVICES`, through this process's own list) |
| 4 two at once | d9a66a5fd4 | card or CPU and the parked chats belong to the job; the loop places and starts one encode at a time, after the last one's room went back; a failed card encode runs on the CPU; the asking chat is not parked while its own text is being read |
| 5 weights stay | bb722d21cd | the place asks for the loan and the mmproj's bytes (nothing while the program already runs there); the program ends before parked chats come back, else 10 s after the last encode (`pic_idle_s`) |
| 6 cache | 761b8195dc | at most 512 MiB (`kPicCacheBytes`), oldest out, booked as host memory in both demands |
| 7 smaller | 71d1dfb6fd | `alive()` waits for the child; a cancel or the host's stop ends a running encode; a file that cannot be written whole is removed; the log's count (put right by commit 1) has a test |

## Behaviour to know
- The plan's loan is unchanged (1.8 GiB): booking the weights too would cut context for pictures. On a tight card more encodes
  therefore park chats or run on the CPU than before; before, those would have run short of memory on the card.
- A picture more than 10 s after the last one, or one that parked chats, loads the tower again.
- A running program counts as holding all the room it needs. A much larger picture than its last one can still run short; the
  CPU retry covers that.
- A refused picture (not a memory problem) is tried a second time on the CPU before its request fails.
- A cancelled encode's parked chats now come back when it ends (they stayed parked).

## Tests
Each fix has CPU tests. Seen failing without the fix: 1 (address sanitizer, heap-use-after-free in restore_pics), 3 (the free
memory, with the head's card put back), 4, 5 (the program's end, in the loop), 6 (the byte limit), 7 (dead reader, cancel, stop, file
part). Not run without the fix: the program's one visible card (3), the weights in the place (5), the booking (6) - the old source has
no such call or constant - and the log count (commit 1 had already fixed it).
- ctest, CPU build, 18 of 18 passed: host_loop, host_pictures, host_place, host_devices, scheduler_replay, scheduler, store, restore,
  host_signals, host_ram, glm_tower (76 checks), glm_vision, glm_fake_host, glm_draft_loop, nemochonk_vision, nemochonk_vision_seat
  and the two fixture sets. glimmer_model_test passed as well (19 in all).
- Address sanitizer, final code: host_pictures_test and glm_tower_test clean (leak check off: the fake card's backend is never freed).
- Python: tools.glimmer.test_setup_pictures 9, serve test_picture_dirs + test_glimmer_encoding 42, all passed.
  tools/test_cfg7_completeness.py: 14 of 15; the failure is the branch point's (saguaro.py pins), fixed on 142d by 279b44a03e.

## Not proven
- Nothing ran on a card or with the real vision-glimmer. The room figures (loan + mmproj) are estimates.
- HIP: host_main, host_loop, store, glm_proc and glm_tower pass ROCm clang's syntax check (the CPU build's flags, not a HIP
  configure's). No HIP, CUDA or Metal build. The Windows half of glm_proc.cpp was compiled by nothing.
- serve/test_model_host.py was not run: it starts servers.
- host_pictures_test needs the target fake_vision_reader built first (CMake does not say so; as before).

## Card test owed
Glimmer with its mmproj, (a) one card and (b) a layer split over two unequal or unequally filled cards (T4 pair; 9070 XT for a):
1. Fill the first card until the loan does not fit, two idle chats; send a picture. Pass: the log says the park made room, the encode
   runs on the first card of `--devices` (nvidia-smi / rocm-smi: vision-glimmer there and on no other), both chats continue.
2. Read that card's peak during the encode. Pass: at most 1.8 GiB + the mmproj's size; correct `kVisionLoanEstimate` if not.
3. Within 10 s nothing is parked twice; 15 s after the last picture vision-glimmer is gone and its memory free.
4. Two pictures at once from two chats, then a long video cancelled half way. Pass: both answers right; the next picture starts
   within 1 s of the cancel.
