# REPORT - P124y2: mortar's 1.2.4-pre crash - the refused-adopt park's 28 ms, traced line by line

Branch `saguaro/q1-p124y2-park-fallback` (base `release/1.2.4-pre` 5aeb144a6), engine tree `engines/qfn`.
Evidence: `ref/mortar-crashes.txt` (96 GB box, solo + MTP, `--batch` slot via `SAGUARO_SLOT_SOLO`, RAM pressure
+ swap). Line numbers are this branch's tip (they include the two deployed fixes and the fatal-signal trace).
Nothing was run on a GPU here.

Crash 2 of that log is the one this card hunts (ref/mortar-crashes.txt:61-69, on the build WITH both deployed
fixes): memory pressure trims the park pool (61), `saving slot 0's conversation (81265 tokens) before it takes
another conversation` (62, generate.cpp:16326 from the BADM admit at :23710), the adoption refuses - `the
captured part is not one block to alias` (63, conversation_state.cpp:479 through generate.cpp:11417), the park
completes fresh (64-65, `reused_kv_bytes=0`, `(batch slot 0)`), and 28 ms later the engine takes SIGSEGV with the
instruction pointer IN A DATA PAGE - `0x7fb39e80ec80`, the `0x7f...` mmap arena where the 16 MiB park segments
live (crash 1's was `0x32000000`, a small-integer pattern); 3 frames, no unwind (66-69). That is an indirect call
or return through a corrupted pointer that now names recycled park data.

## 1. The trace the card asks for: refused-adopt -> fresh-capture, line by line (file:line)

### 1a. Who owns the turn capture's host copy, and who could free it mid-write

- The capture is a `std::shared_ptr<SessionLogTurn>` created at generate.cpp:11188 in `turn_capture`
  (:11118-11222). Two owners take it: the writer job `job.turn` (:11195, moved into `SessionDir::write_turn`
  at :11215) and the park hold `h.adopt_cap` (:11209 - HELD STRONG since b3166e0ff, the comment at :11094-11104
  is explicit that it must outlive the writer).
- The writer: `write_turn` moves the job into `turn_jobs_` under `mu_` (session_dir.cpp:365-372); `writer_loop`
  runs `turn_write` (session_dir.cpp:278-283, :374-452), which moves the job into local `j` (:375) and passes
  `*j.turn` to `session_log_save_turn` (:422). `j` - the writer's reference - dies when `turn_write` returns
  (:452). The save reads ONLY the turn's own buffers: `session_log_save_turn` -> `save_core`
  (session_log.cpp:500-510, :546+) hashes and writes `plan[i].tails = &turn.kv[i]` bytes; it touches no session
  state and no CUDA stream.
- The park: `turn_cap` is a strong COPY taken before anything is decided (generate.cpp:11300-11301), and
  `hold.adopt_clear()` (:11308) drops only the hold - `turn_cap` keeps the capture alive until `park_body`
  exits, after its log line (:11473-11476). So a refused adopt cannot free the capture out from under either
  reader: the last reference is the writer's `j` (if it is still writing) or the park frame's `turn_cap`, and
  the capture's `ConversationBuffer` segments go to the pool only when BOTH are gone.
- The capture's bytes are fully materialized at capture time, on the serve thread, synchronously:
  `conversation_snapshot_sources` (generate.cpp:11134/11143 -> conversation_state.cpp:392-411) records pool
  pointers plus the running-state copy, and `session_log_capture` (generate.cpp:11189 -> session_log.cpp:512-543)
  reads every part through `s.read` (:532-534) into `t.bytes[p]` before `write_turn` is even called. Nothing
  deferred, nothing referencing the session's pools survives the capture: `SessionLogTurn`
  (session_log.hpp:56-69) and `SessionTurnJob` (session_dir.hpp:35) hold shared_ptrs, PODs and owned buffers -
  no `std::function`, no raw pool pointers, no vtable. **Answer to the card: after the refusal, nothing frees,
  moves or reuses the capture while a writer or copy thread is still reading it.**

### 1b. The refusal itself (generate.cpp:11410-11432) publishes nothing partial

- `adopt` requires all six terms (park_policy.hpp:201-204; decision at generate.cpp:11304-11305), and
  `conversation_snapshot_from_capture` (conversation_state.cpp:426-488) validates BEFORE touching the caller's
  `image`: layer counts (:433-437), whole-capture (:438-440), per-part extent equality against this session's
  `layout` (:476), single-block contiguity (:478-479 - the crash log's refusal), and only then aliases parts
  with `ConversationBuffer::alias(base, n, turn)` (:480 - `keep_ = turn`, conversation_buffer.hpp:99-106,
  342: the alias pins the capture) and finally `image = std::move(captured)` on success (:485). A refusal
  destroys the local `captured` frame - the aliases it made release `keep_` harmlessly - and the caller's
  `image` stays empty (generate.cpp:11416 `image = {}` is belt-and-braces; it was never written).
- `state_reuse` is `!adopt && reuse_turn_state(...)` (:11306-11307): an adoption that was ATTEMPTED and then
  refused gets no host running-state either (`live_src` null at :11437-11438), so the fresh capture reads the
  running state off the device (conversation_state.cpp:368) - the capture's `meta.live` is not consulted on
  this path at all.
- The M1 re-admission (:11425-11431) recomputes `additional` without the `adopt_kv` subtraction (which was
  computed from `conversation_snapshot_kv_bytes` :11366-11367, an estimate of bytes never aliased) and re-runs
  the evict loop BEFORE the fresh capture allocates. Evictions free parked entries' exactly-16 MiB segments
  into the park block pool (conversation_buffer.hpp:272-281); `parked_block_pool_take/give/trim` are all under
  the pool's one mutex (:32-80), the pool only ever holds a block after its `std::vector` gave that capacity
  up (deallocate :277-280, matched to allocate :272-276 by the exact 16 MiB test), and the trim that returns
  free blocks to the allocator (:62-75) runs ONLY on the serve thread from `park_tick` (generate.cpp:18932-19018,
  trims at :18972 and :19017) - the same thread the park runs on, so the crash-log trim at 03:34:25.616 cannot
  pull a block a live buffer still names: it only pops blocks from the `free` list.

### 1c. The fresh capture: one source for every size, no async copy outlives the call

`conversation_snapshot_save` (generate.cpp:11439-11440 -> conversation_state.cpp:329-384) builds a LOCAL
`captured` and assigns `image` only after every part succeeded (:382); a mid-way failure leaves the caller's
image untouched.

- Sizes come from ONE place: `layout()` (conversation_snapshot.cpp:38-82), bounded by `valid()` against the
  state (:97-120: `upto <= max_cells`, cells within `n_pages`, pooled rows within `idx_pooled_rows`). The copy
  length is the same `sizes[i]`: `keep` (:297-298) is derived from that same layout's `cells`/`page_size`/
  `idx_block` and capped by `unchanged_tokens <= upto` (:278) - for this park `reuse` is EMPTY anyway (a slot
  park never consults `reuse_`: generate.cpp:11284-11285; the log's `reused_bytes=0` at :11475 says so), so
  `keep = 0` everywhere and every byte of `[0, sizes[i])` is written from `pools(st)` bases that `valid()`
  bounds the same way. The draft's shorter prefix (`unchanged - 1`, conversation_state.cpp:380-381) goes
  through the same `conversation_kv_save`. The alias route re-checks extents at conversation_state.cpp:476.
  **No write-past-allocation pair (size from one source, length from another) exists on this path.**
- The copies (`transfer_jobs` conversation_snapshot.cpp:215-231 -> `host_copy_threaded` :149-199, the log's
  `26 threaded / 39 single memcpy`): every spawned thread JOINS before the call returns (:196), the jobs
  vector is the caller's and only read by the threads, and the threaded memcpy runs only when BOTH sampled ends
  are host (`host_both` :128-136 front AND back of the jobs list - all jobs of one part share the two bases)
  and the caller passed `cpu_ends` (`pool_cpu` from `host_end_is_cpu`, :142-144 - prefix-mode elastic states,
  whose `host` pointers are device bases, keep every thread off, :206/:219). The fallback is
  `copy_nonblocking` (:203-212) which SYNCHRONIZES its private stream per copy (conversation_copy.hpp:124-137)
  - the park path never uses `queued = true`. Nothing copies asynchronously into or out of the buffers the
  writer thread or a later reader touches.
- The checkpoint tree copy `copy_checkpoints_beating` (conversation_state.cpp:344 ->
  conversation_copy.hpp:245-270) threads per-checkpoint into DISTINCT pre-sized slots (:248) and joins before
  returning (:263); a host OOM in a thread becomes the park's `bad_alloc` (:251-264). The running state
  (`live_src` null here) is queued copies plus ONE `copy_stream_done` wait (conversation_state.cpp:204) before
  returning, so a failed save cannot leave copies in flight into freed vectors (the comment at :192-193 is the
  same conclusion).
- After the capture: the floor re-check may drop the image (:11452-11460, segments to pool); `put` gives the
  cache a `shared_ptr` entry (conversation_cache.hpp:532-544) and `sdir->write(conversations.newest())`
  (generate.cpp:11463) queues a shared_ptr (session_dir.cpp:134-145), so an eviction cannot free the image
  while the writer walks it (`job.image.reset()` at session_dir.cpp:360 is the writer's own reference going).
  `turn_slot[slot].reset()` at :11464 drops the TRACK only (its file moves on); the capture was already
  consumed and its `adopt_clear` happened at :11308.

**Conclusion of the trace:** every object the refused-adopt window creates, copies, stores or frees is
refcounted or serve-thread-serialized, no size/copy-length pair diverges, and no indirect-callable object
(`std::function`, vtable) ever lives inside bytes that are freed or copied - the only `std::function`s involved
(`SessionKvSource::read`, conversation_snapshot.cpp:441-460) are consumed synchronously inside `turn_capture`
and never enter `SessionLogTurn`, the park image, or the writer queue. The refused-adopt path as written cannot
produce the observed corruption on its own.

## 2. The defect I can prove - and the fix

What I prove on this branch (probe on file at `scratch/review_pre_fix_probe.cpp`, the run in REVIEW-RESULT.md
MEDIUM-4/GREEN): a `ConversationCache::retain()` handed a K/V containing EXTERNAL bytes - a session-file
mapping's `view` or an adoption `alias` - stored it as the reuse prefix (pre-fix: `retained_bytes=8580` for an
alias input; post-fix 0). The restore site only guarded the WHOLE image (generate.cpp:20705-20715, 900c6fd17):
`mapped` short-circuits per image, and the check was a private clone at that one call site (the one production
`retain()`, generate.cpp:20719). A retained external prefix is a reuse the next park keeps READING as its
`keep` prefix for as long as `reuse_` lives, with lifetime no longer owned by the cache: an alias pins the whole
turn capture (RAM the budget does not see until the park), a view pins a mapping whose file the writer may
rewrite - and the cache's own rule ("the reused bytes are honestly owned") held only because one caller checked
it. That is the defect this card can pin down; the fix is the smallest correct change: make the invariant local
to the cache - refuse any external part at `retain()` (conversation_cache.hpp:271-299, `external_kv` + the
refusal), which is always safe: a refused retain means the next park captures fresh, exactly the fallback this
branch already logs. The park, the turn save and the adoption are untouched.

## 3. What the trace does NOT prove - the remaining suspicion, named

The delivered fix is defense-in-depth, and this report does NOT claim it is mortar's crash: the crashing park
was a slot park with `reuse` never consulted (generate.cpp:11285) and `reused_kv_bytes=0`. Section 1 shows the
refused-adopt window's ownership is clean, so the corrupted pointer was planted earlier or elsewhere, and the
same log names its own family: crash 1 (01:00:47 = 02:00 MST, the stack quoted in 5aeb144a6's own message) died
INSIDE `qsa_follow_trim <- session_host_trim <- solo_host_trim`, and that message calls unmapping through a
stale follow state "also a heap-corruption path (mangonel's malloc_consolidate abort at exit)". Fix 2 removed
that one call site (session.cpp:289-300 now trims host copies + the scratch only; the scratch is separately
guarded: its kernels never read past the live count, layer.cpp:1946-1949, 2038-2052). The crash-2 window -
`persist_slot` -> `copy_to_slot` -> `slot_admit_fit` (generate.cpp:14758-14819) -> `session_slot_fit`'s trim
(session.cpp:224-234/241-253, the `qsa_follow_trim` calls the reset rule keeps at :227/:231/:245/:249) - runs
that same follow unmap (`qsa_follow_trim`, layer.cpp:1890-1912) under its own rule: `all_quiet` + device syncs
(:14761-14764) and the state is re-zeroed right after (:14791-14797). On the host side every step of it is
accounted above; what cannot be audited from a GPU-free tree is the driver side - a VMM unmap/free racing a
resident mapping the residency map still names, or a `vmm_chunk_free` double - and its failure mode is exactly
this signature (indirect jump into recycled data, malloc-consolidate aborts). The decisive experiment for the
next mortar run is therefore environmental, not code: rerun with `SAGUARO_KV_VRAM_ELASTIC=0` (it takes
`g_follow_live` down and every follow/scores grow/trim to a no-op, layer.cpp:1817-1840, 1890-1891) beside the
usual settings. If mortar stops crashing, the follow-pool VMM rule owns the remaining bug; the park path above
is exonerated by this trace either way. The 24 GiB of swap behind crash 2 (ref/mortar-crashes.txt:61) also
means the first crash in the log may have consumed the trace the manager wants (the fatal handler,
generate.cpp:2775-2785, cannot unwind a stack whose return address was itself overwritten - 3 frames, and no
sigaltstack, so a stack-overflow SIGSEGV prints nothing).

## 4. Verification (CUDA-free, one module at a time, as the plan names)

- `conversation_cache_test`: the new block (conversation_cache_test.cpp:704-743) is red on the PRE-fix header
  as a RUNTIME failure, not just a compile error: the three `external_kv` detection checks are behind a
  detection idiom that compiles against the old header and skips, and the retain-refusal checks then fail
  exactly as the scratch probe showed (`retain(alias...)` retained 8580 bytes pre-fix). Post-fix: all checks
  pass, native and under `-fsanitize=address,undefined` (see FIX-REPORT.md for the runs; the LeakSanitizer
  ~160 MiB report is the pre-existing SAGUARO_PARK_POOL_MIB static pool, conversation_buffer.hpp:24-58).
- Step 3: `saguaro-qfn` built fresh for sm_75 AFTER the final header edit (scratch/, no GPU run) - binary
  newer than every source it compiles, closing REVIEW-RESULT HIGH-3's stale-build finding.
