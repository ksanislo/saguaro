# P124y2 review (local agent, read-only) - FIX-FIRST

FIX-FIRST - the plan's work is not in the tree: no REPORT (step 1), nothing committed (step 2's
"commit each" - the whole change sits uncommitted in the working tree), and the delivered fix cannot
be the proven cause of the mortar crash: the state it refuses is unreachable in the base it ships on.
The three commits in `git diff f2e39c87..HEAD` are the two already-deployed fixes plus the fatal-signal
trace (plan calls them deployed context); reviewed here too - they are sound, nits only.

## HIGH

1. **Step 1 undelivered; the MANAGER proof requirement unmet.** `REPORT-p124y2-park-fallback.md`
   does not exist. `git log f2e39c87..HEAD` ends at `5aeb144a6` = the plan's own base ("branch =
   release/1.2.4-pre 5aeb144a6"), so the reviewed range contains none of this task's work. scratch/
   holds the investigation binaries (session_log_asan 04:22, turn_save_asan 04:24, conv_cache_asan
   04:25, conv_cache_asan_fixed 04:34) but no run output and no line-by-line ownership trace is
   recorded anywhere. "Fix the defect you prove" has no proof on file.

2. **The delivered fix cannot explain the crash it hunts.** The change (conversation_cache.hpp:276-299)
   refuses an external (view/alias) K/V at `retain()`. But the only production `retain()` call is
   generate.cpp:20719, already gated by the whole-image external guard at generate.cpp:20705-20720
   (commit 900c6fd17, an ancestor of the review base f2e39c87 - verified: `git merge-base
   --is-ancestor 900c6fd17 f2e39c87` true). The crashing build already had that guard: its log prints
   `saguaro_fatal_trace` (ref/mortar-crashes.txt:66), i.e. build >= 3b94f71dc (Nov 28 00:29), two days
   after 900c6fd17 (Nov 26). And the crashed park had no reuse at all: `reused_kv_bytes=0`,
   batch slot 0 (ref/mortar-crashes.txt:65), while a slot's park never consults reuse_
   (generate.cpp:11285). Even pre-guard the pre-fix consequence was not corruption: writing an
   external reuse buffer goes through `resize_for_overwrite -> resize -> own()`, which copies to owned
   segments first (conversation_buffer.hpp:166,201,301-311), and `visit()` refuses writes to external
   bytes outright (conversation_buffer.hpp:314-316), with `keep_` holding the source alive
   (conversation_buffer.hpp:342). So the change is correct defense-in-depth - the invariant belongs in
   the cache - but it does not fix the refused-adopt -> fresh-capture jump into the heap, which stays
   un-explained. What I verified on the ownership side (the trace the report owes): the capture is held
   strongly by `TurnHold::adopt_cap` (generate.cpp:11094-11110), copied to the park-local `turn_cap`
   (generate.cpp:11300-11301) *before* `hold.adopt_clear()` (11308), so `live_src`/`turn_cap` outlive
   `conversation_snapshot_save` (generate.cpp:11437-11440, conversation_state.cpp:356-368); the writer
   holds its own `job.turn` (generate.cpp:11194-11215); an adopted image's aliases pin the capture via
   `keep_` (conversation_state.cpp:480). The open 28 ms window (park line -> SIGSEGV at a heap ip,
   ref/mortar-crashes.txt:64-69) needs a report over generate.cpp:11410-11463 (refused-adopt re-admit,
   put, write) and the threaded copy of conversation_snapshot.cpp:200-231 - not delivered.

3. **Uncommitted work + stale step-3 build.** `git status`: M engines/qfn/include/strata/core/
   conversation_cache.hpp, M engines/qfn/src/core/conversation_cache_test.cpp - no commit per step as
   the plan requires. The delivered engine binary predates the delivered fix: build finished 04:22
   (scratch/build-p124y2.build.log, 180/180, CUDA arch 75 - step 3 done), header edited 04:32, test
   04:34. This review rebuilt `ninja -C scratch/build-p124y2 saguaro-qfn`: clean (pre-existing
   warnings only), so the header change compiles in generate.cpp.

## MEDIUM

4. **The test cannot "fail before it" as a test.** The new block (conversation_cache_test.cpp:704-743)
   references `ConversationCache::external_kv`, which does not exist pre-fix: red pre-fix only as a
   compile error, and ASan/UBSan cannot fire on it anyway - `alias_layer()`/`view_layer()` keep their
   owner alive via the shared_ptr, so nothing dangles. I demonstrated the behavioural red separately
   (scratch/review_pre_fix_probe.cpp against `git show HEAD:` of the header): pre-fix
   `retain(alias...)` retains it (retained_bytes=8580 - the next park's reuse prefix is read-only),
   post-fix refuses (0). The retain-refusal assertions should stand without the new API (or the report
   must state the compile-error red), so the pin survives a revert test.

## GREEN (verified)

- **Feature OFF byte-identical**: retain's new checks are pure refusals for external inputs, and the
  only production input is non-external (guard above), so no path or byte changes; no new prints.
  `session_host_trim` (session.cpp:289-300): `qsa_follow_trim` early-returns when
  `follow_elastic < 0` (layer.cpp:1891), so dropping it from the host trim is byte-identical with
  elastic follow off; its freed-bytes return was never added to the host count even before. The
  reset/slot-fit paths keep their follow trims (session.cpp:227,231,245,249) exactly as the commit
  claims, and qsa_follow_trim really unmaps shared-pool DEVICE chunks (layer.cpp:1890-1912) that
  generate.cpp:6350-6351 says the residency map may name - the fix is right in direction.
- **Locks**: no lock in the changed cache code (`external_kv` static/pure). The new publish loop
  (generate.cpp:13847-13851) takes g_slot_mu once per state via qsa_slot_backed_bytes
  (layer.cpp:1666-1668); its four call sites (generate.cpp:15287, 15958, 16013, 23414) hold no outer
  lock - no nested acquire of the non-reentrant mutex.
- **Threads/stdout**: `g_vl_slot_backed` (generate.cpp:2769) is written only by the serve thread and
  read relaxed by the beat - the beat no longer dereferences bslot_ss SessionStates, which is exactly
  the mangonel use-after-free (old vl_split body walked bslot_ss on the beat thread); no new beat-thread
  prints, no line interleaving change. Fatal handler (generate.cpp:2769-2790) writes to fd 2 only.
- **Generated file**: neither serve/qfn_engine.py nor engines/qfn/serve/server.py touched anywhere in
  the range or the working tree - no extractor run owed.
- **Scope/hygiene**: no paths outside the repo, no secrets in the range; the three commits carry no
  Co-Authored-By/Claude-Session/Assisted-by lines. The fix disables nothing: park_policy.hpp, the turn
  save (turn_capture, generate.cpp:11118-11222) and adopt_turn_capture (park_policy.hpp:201-204) are
  untouched; a refused retain only means the next park captures fresh - the fallback already logged.
- **Tests run, one at a time, no GPU**: (1) scratch/build-p124y2/conversation_cache_test (rebuilt
  first - the shipped binary predated the final test edit): 4818 checks passed; (2) same module under
  `g++ -fsanitize=address,undefined` (scratch/review_conv_cache_asan): 4818 checks passed, no ASan/UBSan
  report - with leak detection ON LeakSanitizer calls ~160 MiB leaked: that is the SAGUARO_PARK_POOL_MIB
  static pool (conversation_buffer.hpp:24-58) holding its 16 MiB blocks at exit by design, pre-existing;
  (3) the HEAD-vs-worktree probes above; (4) the saguaro-qfn rebuild noted in HIGH-3.

## LOW / nits

5. Comment/code mismatch, VramLive fix: generate.cpp:13484-13485 says the publish is "vl_publish_slots,
   once a second from batch_stat_line" - there is no `vl_publish_slots`, and the loop runs before the
   one-second gate (generate.cpp:13847-13854), i.e. every batch window (fine for freshness, wrong words).
6. The publish loop is not gated on `vram_report_s() > 0`, so with VramLive OFF the serve thread still
   walks bslot_ss per window (work only, no output) - gate it inside the same `if` if byte-cheap OFF
   matters.
7. Fatal handler (generate.cpp:2771-2784): `backtrace()`/`snprintf` are not formally async-signal-safe
   (backtrace_symbols_fd is), there is no sigaltstack so a stack-overflow SIGSEGV prints nothing, and a
   handler that faults on a corrupted stack dies by the kernel's hand (observed: the 3-frame trace,
   ref/mortar-crashes.txt:66-69). Acceptable for a debug aid; worth a sentence in the comment.
8. `external_kv` (conversation_cache.hpp:276-281) is a verbatim clone of the restore-site `external_image`
   lambda (generate.cpp:20708-20713); a follow-up should make the caller call the static (leaving it was
   the smaller correct change here).
9. The three in-range commits (signal trace, VramLive race, host trim) carry no unit tests - the plan
   asked for a test only for step 2, so informational.

## Verdict detail

MERGE-worthy pieces: the retain/external_kv hardening (with the test decoupling of MEDIUM-4), the
VramLive publish change, the host-only trim, the fatal-signal trace. Blocked on: the REPORT with the
line-by-line ownership trace or ASan stack for the ACTUAL refused-adopt -> fresh-capture crash (the
delivered change demonstrably cannot produce or prevent it), the per-step commits, and a step-3 engine
binary built after the final header. No 'fix' here disables the park, the turn save or the adopt -
that part of the manager line is satisfied.
