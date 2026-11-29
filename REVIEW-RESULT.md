# P125x review - FIX-FIRST

FIX-FIRST. The step-2 invariant (a parked paused read is never on-disk, never written, never evicted)
and the step-3 RESUME branch are correct, dead-branch-for-dead-branch gated with the feature off,
lock-, thread- and stdout-clean, generator-reproduced and really tested - but ONE path still breaks
the invariant's own promise: a paused conversation whose RAM park is refused spills its session
file AFTER the guard that forbids that file was cleared, persisting the half-written cells as
complete - the exact corruption this branch exists to end. Nits are LOW/doc, none blocking.

Scope: `git diff 463c09b26..HEAD` - the two manager-resolved merges (77b98a439 P125j, 75b11fefd
P125k, read first, their round-6/round-5 verdicts in the log) plus the P125x steps (512d8ce08,
a6dd3a7ec, 05f114e5a, f377052d2, 5c972d2e2) and the round's card-test fix (fc02445be, 7c58799e3).
The pause chain was re-verified in full at HEAD: arm, capture, keep, park, adopt, resume, release.

## Findings

1. FIX-FIRST - a refused park spills a paused read's file with half-written cells as complete.
   park_body attaches the pause to the image and MOVES the rows into it (generate.cpp:11531-11546),
   then clears the record at generate.cpp:11547 (`drop_read_pause()`) BEFORE `put` (11550). If the
   RAM park is refused - `ConversationCache::put` says no when `n > budget_ - held` (the image now
   carries ~550 MiB of rows over a pool-shrunk budget - mortar's shape) or `make_room` cannot free
   enough (conversation_cache.hpp:432-454,463-477 - P125x made other paused parks immovable, which
   WIDENS this refusal) - the `if (!stored) spill()` at generate.cpp:11559 runs with
   `read_pause.pos < 0`, so spill_current's guard (generate.cpp:11285-11288, "never spill a
   conversation whose read is paused") passes and spill_from captures `live` - tokens THROUGH the
   paused chunk - from the session and writes it with `SessionDir::write_now`
   (generate.cpp:11096-11138). `write_now` has no pause guard: the P125x backstop lives only in
   `SessionDir::write` (session_dir.cpp:140), and a fresh capture can never carry a pause field
   anyway (conversation_cache.hpp:186-189). The next request then restores a complete-looking
   file whose cells above the pause hold only the layers below it - silently wrong decode, the
   trust cap (generate.cpp:20964-20990, 21161-21190) cannot apply to a disk image that never says
   it is paused. Introduced in this range (the P125j merge ordered the clear before the put);
   P125x's never-write/never-evict rules make the refusal path more likely, and the claim that a
   paused entry "leaves only UNSAVED, where nothing readable is pretended" (REPORT step 2) holds
   for release but not for this spill. Fix: skip the spill for a paused park - `if (!stored &&
   !parked_paused) spill();` (the read's rows are gone with the refused image either way; the
   honest loss then matches the policy's word). No test covers it: park_policy_test is the header
   alone and test_priority's fakes never reach the C++ park - worth a card note or a named case.
2. LOW (carried) - an abandoned paused park pins RAM to the hard floor at the default settings:
   the idle exit the policy documents (park_policy.hpp:166-175, 184-194) needs `lim.idle_s > 0`,
   and `SAGUARO_PARK_IDLE_S` defaults to 0 (generate.cpp:10938, park_tick gate 19152); with
   make_room/evict_oldest holding it (conversation_cache.hpp:438, 469) only the severe floor
   frees it - and parking OTHER conversations fails beside it (make_room false -> spill).
3. LOW - "never evicted" over-claims: drop_superseded still removes a paused entry (unchanged,
   conversation_cache.hpp:504-520, reached from put at 537); the report keeps it as an open
   question (genuinely superseded), which is defensible - but the invariant sentence should say
   make_room/evict/release, as the previous round asked and the wording still does not.
4. LOW - the batch driver's `reused` is one attribute shared by all slots: reset per request at
   engines/qfn/serve/server.py:2330, written by whichever read's RESUME the control reader sees
   (2001-2011); with batch_slots>1 concurrent reads the continued line's figure
   (serve/server.py:6000-6009) can carry another read's number. Same shape as the pre-existing
   `self.progress`; card and the new test are batch_slots=1, so unobserved.
5. LOW - lost_read.sh:203/210: `kill -0 "$LOW_PID"` succeeds for a dead-but-unreaped child, so
   the new instant bail can still spin the 90 s loop briefly; harmless for a card script.
6. DOC - the report's citations drifted against the merged tree (content verified at HEAD):
   the RESUME print is generate.cpp:21222 (report :21219), the park's `!parked_paused` write guard
   is 11551 (report :11549, block 11531-11549 vs its 11527-11549), saved()'s same-head clause is
   session_dir.cpp:196 (report :191), entries_of is park_release.hpp:19-29 (report :15-23 - the
   pre-fix file), the solo RESUME branch is engines/qfn/serve/server.py:3050 (report :3039).
7. DOC (carried) - report prose cites outside-repo paths (REPORT :118 the pinned ggml under
   /data, the .venv interpreter :78/:120, FIX-REPORT :59); no secrets - the diff's api_key lines
   all DROP the key from test copies, and the card scripts' /opt .venv default is the pre-existing
   convention (already at the base in three scripts).
8. DOC (carried) - serve/server.py:420-421 still says "a batch slot's read is never cut
   (keeps_stopped_read and not batch)" - stale since this range's P125m gate (6054-6058 cuts
   batch with pauses_batch_read). The carried P124v2 stale-stage_ms nit (:4644/:4830) also stands.

## What verifies

- Generated file: `tools/saguaro/extract_qfn_engine.py` re-run here reproduces serve/qfn_engine.py
  byte-identically (sha256 7f4587be before == after, tree clean); 05f114e5a carries source + regen
  together, the same 11-line hunk in both. No hand-edit.
- OFF path: every step-2 branch keys off `SavedConversation::paused()` (conversation_cache.hpp:189,
  immutable parked fields), true only after a captured layer pause - which needs
  `stop_between_layers != nullptr && layer_pause_wanted()` (prefill.cpp:3000-3001) at the single
  pause block (5546-5575). With that off, entries_of short-circuits to the old expression
  (park_release.hpp:24-25), plan()'s conditions reduce pass-by-pass (park_policy.hpp:156,165,187-192
  are no-ops for paused=false), the cache guards (438/469), the write refusal (session_dir.cpp:140)
  and the release guard (park_release.hpp:56) are dead. The step-3 RESUME parse runs with the
  feature off too, but `reused` has one consumer - the continued line, gated by `resume_note`
  (serve/server.py:6000-6009, 6010 falls back to the numberless wording) - inert otherwise.
- Locks/threads: the range's C++ diff adds no mutex/lock_guard/unique_lock/std::thread/std::atomic
  (scan empty). The pause hook is armed per run on the thread that runs it (PauseArm
  generate.cpp:21561-21565; the pipelined reader thread calls the SAME run lambda at 21838 and is
  joined before the hook/`stop_at_chunk` drop, 21850-21859), `stop_between_layers` is consulted
  only inside Prefill::run_impl (prefill.cpp:5549), and the stale-STOP risk is closed by the
  per-request reset (generate.cpp:19683). entries_of/plan/release all run on the serve-loop thread
  (park_tick 19116 <- 19513/19543/23514); the cache is lock-free by design; SessionDir::mu_ is
  taken only inside saved()/write()/claim(), never nested.
- Stdout: the RESUME branch prints nothing and yields nothing (line cadence through _control
  unchanged); the engine's RESUME printf is a whole line before its first PP (21222), so the
  continued line reads the engine's real figure at its exact moment - the shape fc02445be's
  fix-report documents against the mortar log.
- Tests real: park_policy_test.cpp's 8 new checks pin each new branch (stay under budget/pressure/
  pool-full, unsaved only at the hard floor, stale file never droppable - including the paused+
  on_disk pair - and idle unsaved with and without a folder); TheResumeLine's batch case drives the
  REAL qfn driver at a fake batch_slots=1 engine and asserts `reused == 42240` at the first
  heartbeat - red without the _control branch. fc02445be's card fixes check out: per-run session
  folder, named FAIL on a non-empty folder at readiness, instant bail on a returned low request
  (LOW_PID set at lost_read.sh:189, before the cuts), and the per-cut bar - each
  "continued: M reused" reaching its "paused at P" position - fails the plan's lost shape by name;
  the answer-pause line cannot match the pattern. bash -n clean.
- Report fidelity: the step-1 trace holds at HEAD - DONE keep 23871-23900 (any lp_pos >= 0, no
  first-pause special case), the mismatch guard 23961-23969, park capture + never-write 11531-11551,
  turn/spill guards 11181/11288, adopt re-arm + trust cap 20964-20990, go_on clamp 21161-21190,
  capture inline 21569-21573 / reader leg 21914-21943, periodic checkpoints 12007-12040, park_tick
  19116-19202.
- No secrets, no out-of-repo writes: code stays in-repo; configs drop api_key.

## What ran here

- serve.test_priority (the plan's module, alone): 83 tests OK (111.8 s),
  /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority.
- park_policy_test.cpp: compile-checked (`g++ -std=c++20 -fsyntax-only -I engines/qfn/include`);
  NOT run - the plan names only serve.test_priority. No build, no servers, no GPUs.
- tools/saguaro/extract_qfn_engine.py (byte-identical regen, tree left clean);
  bash -n tools/card_tests/lost_read.sh.
