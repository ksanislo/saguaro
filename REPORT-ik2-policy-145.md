# REPORT-ik2-policy-145 - Inkling's eviction decisions become pure host policy in runtime/experts

Base 9227f1ac1c (the q1-int-145-prep line with ik2-lane-145 and quant-kernels-one-145 merged). One commit per
step (59587a70f8, bc339fe314, 8b0a5029ab, this one); no push. No card run, no model start, no nvidia-smi /
rocm-smi load: every gate here is CPU-only, and the card runs are listed at the end for the manager.

## What changed

The cut the plan names: ExpertCache (src/ik2/ik2_main.cu) mixed (a) the decisions - which slot a miss
takes, the S3-FIFO probation / main queues, the ghost history, the size classes' books, the slower
demotion with history - and (b) the device work - copies in flight, addresses, granules. (a) moved to
runtime/experts as experts::S3Fifo; (b) stayed and asks (a).

- Step 1 (59587a70f8): runtime/experts/include/saguaro/experts/s3fifo.hpp (150 lines) +
  runtime/experts/src/s3fifo.cpp (285) + the saguaro_experts_s3fifo library (CMakeLists.txt:13). The policy
  over plain slot numbers and an opaque item id: acquire (the slot, the victim, the ghost record and the
  window, the scan rule, the busy retry with one settle), note_hit, detach / clear_marks / move_marks /
  detach_last / give_back, resize_to / reset_and_resize / requeue, rebuild_free. "Is this slot's copy still
  in flight" is a Hooks function pointer the caller gives; no device call, no Inkling name in the library.
- Step 2 (bc339fe314): src/ik2/ik2_main.cu -324 / +127 lines. ExpertCache keeps its interface and calls the
  policy; its own queues, ghosts and class lists are deleted in the same commit: Pool's owner / used / sseq /
  qid / freq / prev / next / prob_* / main_* / free_head / ghost_seq and ExpertCache's ghost_at, push_back,
  pop_front, unlink, rebuild_free, evict_from_prob, evict_from_main, evict_scan, alloc_slot, kMaxFreq are
  gone; Pool keeps the device fields (data, the VMM range, hruns, the load figures) and a S3Fifo. Every
  caller drives the policy through its methods: get() -> acquire (the engine keeps the victim's un-placing
  in loc and the copy), kv_take's compaction -> detach / clear_marks / move_marks / reset_and_resize,
  cache_to_host / cache_to_card -> owner() / freq() / requeue, hosted_give / hosted_take -> detach /
  resize_to, lend / give_back -> detach_last / give_back, hot_do's swap -> set_owner. The lazy-copy ring
  answers the policy's hook exactly where alloc_slot did: cache_in_flight (the cheap check, the poll when it
  says maybe) and cache_settle (the stream sync, the landed-mark bring-up) between the two attempts. The
  pool sizing arithmetic (init / init_packed's grouping by size, the budget bisection, the profile's picks a
  byte) stays the engine's - it plans over the model's layers and budget, it is not a slot decision; the
  policy takes the slot count as given. No behaviour change: the port is order for order (the replay test
  below pins it against the old code).
- Step 3 (8b0a5029ab): runtime/experts/tests/s3fifo_test.cpp (453) + its ctest registration (9): the replay.
- Step 4: this report; no code changed by it.

Lines DELETED from src/ik2/ik2_main.cu: 324 (the queues and their links, the ghost book, the seven eviction
functions, the per-pool array initialisations, the call sites that manipulated the policy state directly).
Lines MOVED to runtime/experts: the decision core - push_back / pop_front / unlink / rebuild_free /
evict_from_prob / evict_from_main / evict_scan / alloc_slot (about 135 lines), get()'s ghost record, window
and insert (about 25), lend / give_back's books (about 20) - into s3fifo.cpp, which adds the API the engine's
device-side paths needed but the old code had inline (detach / move_marks / resize_to / reset_and_resize /
requeue / detach_last, about 90 more). ik2_main.cu's net is -197 lines; the shared library is 435 (header +
source) for every family to use.

## Files

- runtime/experts/include/saguaro/experts/s3fifo.hpp (new)
- runtime/experts/src/s3fifo.cpp (new)
- runtime/experts/tests/s3fifo_test.cpp (new)
- src/ik2/ik2_main.cu (rewired; the policy state deleted)
- CMakeLists.txt (the saguaro_experts_s3fifo library; saguaro-ik2's include + link, which ik2_engine copies;
  the experts_s3fifo_test registration)

## Tests run (CPU only, one at a time) and their results

- experts_s3fifo_test (new; ctest): 100,000 lookups - 50,000 uniform-random and 50,000 Zipf-skewed - over
  three size classes (48/200, 96/400, 24/100 slots/items), with a lend and a give_back inside both, streaming
  prefill passes with the scan rule on and off, copies in flight on a fixed landing schedule both sides
  read; through the old engine's code kept in the test alone as the reference (ik2_main.cu's ExpertCache at
  the base, order for order) and through experts::S3Fifo: same hits (11,727 / 34,214), same victims, same
  slots, same books at the end - 0 mismatches. Load-bearing: a mutated ghost window in the policy diverges
  at op 517 and fails the test (checked in scratch, then removed).
- experts_residency_test, experts_residency_sim_test, experts_source_test, experts_ring_lane_test (the
  runtime/experts suite beside the new test): all Passed.
- serve.test_ik2_host: 13 tests, OK.
- CUDA build (nvcc 13.1, -DCMAKE_CUDA_ARCHITECTURES=75, -j6, nice): saguaro-ik2 rc 0 and saguaro-model rc 0
  (ik2_engine compiles ik2_main.cu with SAGUARO_IK2_HOSTED=1 too). The warnings are all pre-existing on
  untouched lines: seven #177-D unused-variable in saguaro-ik2's ik2_main.cu (lines 189, 286, 2070, 4201,
  4209, 4280, 7574 - identical at the base) and one #128-D unreachable-loop in ik2_engine's (the hosted
  `continue` at :14371, the existing SAGUARO_IK2_HOSTED pattern). No new warning from any changed line.
- HIP: -fsyntax-only through the one-time configure's database (tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201, its
  full 668-file sweep stopped after the configure - the integration runs it once): the branch's changed
  files only - runtime/experts/src/s3fifo.cpp rc 0, src/ik2/ik2_main.cu rc 0 on both its database entries
  (saguaro-ik2 and ik2_engine). No other file of the branch has a HIP part (s3fifo.hpp is a header read
  through those entries; CMakeLists.txt and the test are host-side).
- tools/check_env_ban.py: rc 0 (3173 reads, all in the allowlist - the change adds no SAGUARO_* setting).
- tools/names_check.py --check: rc 0 (no name added or removed; saguaro_host_own_names(ik2 ik2_engine)
  untouched).

## Card runs owed (the manager's - none run here)

The change is a behaviour-preserving move, so the card runs must show nothing changed and nothing slowed:

1. tools/ik2/t4_check.sh and IK2-ON-HOST's ordered list 1-10 on one T4, then the pair - the units this
   change touches most: give (hosted_give's detach / resize_to), drive, RAM give-back (kv_take's compaction
   through detach / clear_marks / move_marks / reset_and_resize), the server unit; every answer identical.
2. ik2_off_test and ik2_card_test: the offload tier's dynamic cache (cache_to_host / cache_to_card's
   requeue), the decode-mode estimate's hit rate (the S3-FIFO decisions themselves).
3. Decode of ONE chat, then two chats, then prompt reads (RULES' measure): the eviction path now calls
   through function-pointer hooks per miss - the figures must match the base's (no per-token cost).
4. The AMD half: ik2_rdna_iq_test / ik2_rdna_pf_test / ik2_rdna_at_test and the RX 9070 XT run (the HIP
   build compiles here; the card is the manager's), and the 668-file HIP sweep at integration.
5. ik2_kernels_test (unchanged, listed for completeness with the above).

## Open questions

1. "Size classes" - the per-class policy (queues, caps, ghost windows, books) is the shared class's, but
   the GROUPING (init's by-size grouping, the budget bisection, the profile's picks-a-byte sizing, the
   smart-mode tail) stayed in the engine: it plans over the model's layers and budget, not over slots, and
   moving it would decide another family's budget arithmetic in this job. If the manager wants the grouping
   shared too, it is the next D1 piece.
2. The device-side dynamic cache (k::OffCache in ik2_off.cu: its own ghost clock, hand and freq array on
   the card) is untouched - it is (b), device work, and the plan keeps it; its ghost window (n * gmult) is
   a second ghost book beside the policy's. Unifying them is a later step's decision.
3. The hook indirection: acquire answers in-flight through a function pointer per candidate. The decode
   measurement (card run 3) is the check; if it shows a cost, the hook can be a template parameter later -
   not worth it before a figure.
4. The report is committed into the tree per the standing pattern (the merge drops it); the PLAN file stays
   out (ref/RULES.md 12-28).