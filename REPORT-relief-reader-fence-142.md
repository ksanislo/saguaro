# relief-reader-fence-142 - RAM given back only when no expert reader is still in it

PLAN-relief-reader-fence-142, base saguaro/q1-locked-ram-audit-142 (4844f1ff2c). CPU only: no card run, no engine
run. ref/RULES.md binds. The fault (ref/SECOND-LOOKS-142B.md section 1, fault 1): the expert RAM tier's relief
(FileExpertSource::relieve_ram_floor) flipped its offsets, slept SAGUARO_KV_RELIEF_GRACE_MS (250 ms) and discarded
anyway - a CPU-lane reader that latched a blob pointer before the flip and was slower than the window read zero
pages (silent wrong weights) or, with the range locked on AMD (SAGUARO_RANGE_LOCK, PROT_NONE), ended the process.
The sleep was a guess at "no reader is that slow"; the fence makes it a fact.

## Step 1 - every reader of the complement blobs, and how long it can hold a pointer

CPU lane - the readers the fence now marks (a per-thread window from the latch to the last touch of the bytes):
- engines/qfn/src/core/expert_source.cpp:3402 FileExpertSource::copy_blob (mark :3414) - the resident blob copied
  into the caller's staging buffer; holds it for the in-call memcpy (the whole call).
- engines/qfn/src/core/expert_source.cpp:3431 FileExpertSource::copy_blobs - the batch; each resident blob goes
  through copy_blob (marked), the rest are card-lane fills (below).
- engines/qfn/src/core/expert_source.cpp:5442 expert_pool_dispatch (mark :5450) - the decode pool's expert compute
  over the routed tokens, run in-call; holds each routed blob for the whole call.
- engines/qfn/src/core/expert_source.cpp:5595 expert_pool_dispatch_multi (mark :5602) - the verify window's batch
  dispatch; holds the blobs for its loop plus the pool waits, in-call.
- engines/qfn/src/prefill/prefill.cpp:5021/5252 the prompt path's CPU-expert thread (cpu_read_mark) - latches the
  blob and reads it on a std::async thread; the outer mark covers latch..launch, the thread's own mark
  (:5404 cpu_inner_mark) covers its reads, released once the mark is seen (:5450) or at its future's end (:6178).
  The widest window of the CPU lane: a whole async read.
- engines/qfn/src/prefill/prefill.cpp:4125 chunk_read_mark (the stream_all stager) and :5829 layer_read_mark (the
  per-layer stager) - the Stager threads copy the chunk's / the layer's blob; the mark covers the read window and
  ends after the stager's finish() (the Mark is declared before its StagerDone, so finish() runs first).

Card lane - CORRECTED by REVIEW-RESULT finding 2 (see FIX-REPORT.md): the device sync does NOT fence this lane.
The relief handler (engines/qfn/src/program/generate.cpp:7166-7175) queries device_sync() on every card and refuses
only on cudaErrorNotReady - that covers work already queued at the sync instant, not a reader that latched a pointer
before phase 1's flip and issues its async copy after it. Those holders now take an epoch-tagged async hold
(reader_fence::AsyncHold, via ExpertSource::mark_reads_async()) before the latch and release it once the copy
lands: the foresight filler (engines/qfn/src/core/expert_source.cpp:7429, sl.src stored for a later worker copy),
the adaptive tier (engines/qfn/src/program/generate.cpp:13752, resident_blob held to a_in_one's cudaMemcpyAsync),
PeerExperts::open/adapt (engines/qfn/src/core/peer_experts.cpp:229,374) and RemoteExperts::open
(engines/qfn/src/core/remote_experts.cpp:197).

CORRECTED by PLAN-relief-fence-fix-142 step 3 (this branch): the sentence that used to end this paragraph - "the
remaining async H2D fills (expert_hit_run, the evict fills) still rely on the handler's sync; that residual is
listed for the manager's card run" - was WRONG, and contradicted FIX-REPORT.md finding 1. Both classes were
fenced by the re-review fixes, before this branch: `expert_hit_run` (engines/qfn/src/core/expert_source.cpp:6121,
commit 983a8b4bea) takes an `AsyncHold` before `d.src->blob()` / `fill_slot` and parks the (epoch, event) pair in
`ExpertDispatch::hit_fill_holds`, released by `release_landed_hit_fills()` (engines/qfn/src/core/expert_source.cpp:6100)
only once the recorded event queries `cudaSuccess`; the K/V evict/refill fills (`kvg_trim`,
engines/qfn/src/program/generate.cpp:9444-9482, commit 88882b25d7) take one `AsyncHold` per refill via
`srcp->mark_reads_async()` before `srcp->blob_stable()` and drop them only after the `device_sync()` that lands
the copies. So there is no such residual left on the card lane, and nothing about it was left for a card run.
What IS left unfenced on this lane is the separate set the re-review's finding F1 named - seven latch-and-copy
sites the earlier rounds did not reach - which PLAN-relief-fence-fix-142 fences here (see
REPORT-relief-fence-fix-142.md).

Saves - not readers of these bytes: the QFN complement is never saved to disk (ref/SECOND-LOOKS-142B.md:55); the
expert profile save writes routing profiles (metadata), not blob bytes. Exchange writes are serialised by
complement_mu_, so no writer races the flips.

## Step 2 - the fence (commit 8037c46908)

engines/qfn/include/saguaro_qfn/core/reader_fence.hpp: a process-wide ReaderFence. A reader marks its window with
one per-thread slot (a thread_local cache line, assigned once): an epoch load and two stores to its own line - no
shared lock, no atomic read-modify-write on the hot path (the cost step 2 demands is next to nothing). The relief
opens an epoch AFTER phase 1's flips and waits (wait_quiet) for every mark that started before them; two seq_cst
fences close the store-buffer race (the publish/scan against the flip/offset-read). A reader that outlasts the wait
gets nothing back this time: the trims stay trimmed (their reads fall back to the files), the give-way says so once
per streak, and a later relief tries again. relieve_ram_floor phase 2 is now the wait, not the sleep (cap
kFenceWaitMs = 250, the old default). The CPU-lane readers above mark their windows; ExpertSource::mark_reads() is
the virtual the FileExpertSource override rides.

## Step 3 - the setting (commit 8037c46908)

SAGUARO_KV_RELIEF_GRACE_MS is REMOVED: nothing needs it once the wait is reader-driven (the cap is the constant
above). Decided, not asked: a correctness fix that replaces a guess needs no switch of its own, and the plan's
step 3 says remove it if nothing needs it. Removed from config/names.csv, config/env_reads_allow.txt,
tools/test_repeatable_switches.py and serve/env_switches.py (regenerated); names_check.py --check,
check_env_ban.py and the repeatable-switch / legacy-env-warn unittests all pass. RULES tension disclosed: the
fence is a correctness fix shipped without its own on/off switch (the old switch is gone); the reason is here.

## Step 4 - the CPU tests (commits 9e09aa3308, c37bb0fa2e)

engines/qfn/tests/core/relief_fence_test.cpp, on gpu::fake (the expert-cache test pattern), registered as
relief_fence_test (CMakeLists.txt): three cases the plan names.
1. A reader held open across the relief: the RAM stays until its mark ends and the discard lands after. NEGATIVE
   CONTROL - the same test against expert_source.cpp with the phase-2 wait removed (the old sleep set to 0) FAILS:
   "held-reader: the RAM stayed while the reader was in it (a zeroed read here is fault 1...)", rc 1.
2. Four readers reading in a loop while trim/restore reliefs run beside them: 240 reads, none zeroed or wrong.
   Under ThreadSanitizer (three runs): zero races. This surfaced a PRE-EXISTING data race - cache_complement_blob_
   fallback read complement_offsets_[index] with a plain load while relief's phase-1 flip and the take-back's
   restore flip it with an atomic release store (count_cache_complement already took the atomic view for this race;
   the reader path was never brought across). Fixed (9e09aa3308): the reader's offset view is now an acquire load -
   the same cost on x86, and the fence's synchronisation is what TSan was missing.
3. A reader that never ends: the relief gives up (waits its 250 ms cap, gives nothing back), and a later relief
   after the take-back gives the RAM back.
The target links the seats expert_source.cpp pulls in; the test never reaches the pool's GEMM compute, so the
unreachable expert kernels are trimmed at link time (--gc-sections / -dead_strip) rather than dragging the whole
kernel layer in. relief_fence_test passes under ctest (0.5 s).

## Step 5 - faults 2 and 3, the figures and the messages (commit 5d77a32de3)

Both are accounting: a give-back that claimed RAM returned when its lock step had refused, and a message that
guessed the wrong cause. Both failure paths are unreachable given the alignment argument (the mprotect operands are
page-aligned by construction), so this is honesty for the logs, not a behaviour change on a live path.
- include/saguaro/core/granule_arena.hpp: back_ and unback_ answer bool now. ensure() refuses with the real reason
  ("cannot make the pages at +N MB writable") instead of pinning against PROT_NONE and losing the cause to the
  driver's refusal. release() returns the bytes it really gave back - a granule whose SAGUARO_RANGE_LOCK mprotect
  failed kept its RAM resident (the MADV_DONTNEED never ran), so it is not counted; pinned_bytes() still reads 0
  (every granule was unregistered, which is what that figure counts). The callers ignore the new return.
- src/mm3/mm3_model.cu: kvh_register's mprotect failure said "not unlocked (RAM?)" - a misnomer, the lock is a
  range lock, not RAM; now "(range lock?)". kvh_unregister's mprotect failure returned true without locking or
  discarding; it answers false now, and kvh_release_conv counts only the bytes an unregister really gave back, so
  the freed figure the relief reports does not claim RAM it kept.

## Verification (CPU only, one module at a time)

- relief_fence_test: 21 checks pass; ThreadSanitizer clean (3 runs, 0 races); negative control fails as required.
- granule_arena_test 50 checks pass; granule_arena_lock_test (SAGUARO_USE_HIP, compiles the mprotect path) 55 pass.
- tools/test_repeatable_switches.py 5 OK; serve/test_legacy_env_warn.py 18 OK; names_check.py --check OK;
  check_env_ban.py OK (3167 reads, all allowlisted).
- CUDA: the maya-mm3 object (mm3_model.cu.o) builds with CUDA 13.1 (arch 80;90, sm_70 dropped by 13.1), rc 0, the
  only warnings pre-existing (mm3_os.hpp volatile compound-assign).
- HIP: tools/hip_syntax_check.py configured once, then -fsyntax-only on the changed translation units only (no
  668-file sweep), gfx1201: mm3_model.cu, expert_source.cpp, prefill.cpp and the granule_arena.hpp consumers
  glm_model.cu, hy4_model.cu - all clean. (The fault-2/3 mprotect paths are HIP-only; the lock test covers them on
  CPU, the syntax check covers them on the card's compiler.)

## What a card run must show

With the expert RAM tier active (a RAM-pressed host, conversations growing):
- The give-way still gives: relieve_ram returns bytes when RAM is short, the trimmed experts read from the files,
  and a take-back restores them - the relief is not stalled or deadlocked by the fence.
- No silent wrong weights and no deaths: under decode + prefill + card reads, no reader ever reads a zeroed or
  wrong blob page, and a locked range (PROT_NONE) never ends the process - fault 1's two failure modes are gone.
- The fence costs next to nothing: the reader-side marks do not measurably slow the decode/prefill hot path (one
  thread_local slot, an epoch load, two stores).
- The give-up is graceful: a reader slower than the 250 ms cap makes the relief give nothing back that round (one
  log line per streak) and retry later - no hang, no crash.
- Faults 2/3 are NOT exercised by a card run (their failure paths are unreachable by construction); the card run
  only confirms the honest figures do not misreport on the live path.

## Result

Four commits carry the work on saguaro/q1-relief-reader-fence-142: 8037c46908 (steps 2-3, the fence + the setting
removed), 9e09aa3308 (the pre-existing plain-load race, surfaced by step 4's TSan), c37bb0fa2e (step 4, the CPU
tests), 5d77a32de3 (step 5, faults 2 and 3); this report is the fifth. No GPU/card run, no engine run, per plan.