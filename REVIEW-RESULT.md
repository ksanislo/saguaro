# P125x review (local agent, round 4) - range 463c09b26..HEAD (9c65ba069), plan PLAN-p125x-resume-keep.md, report REPORT-p125x-resume-keep.md + FIX-REPORT.md
MERGE-WITH-NITS

Scope: the branch's 18 commits off test/p125-jk (75b11fefd) are the P125x work; the older range content is the
merged candidate-2 series (P125j r6 / P125k / P125m / P124v2 / P124z / P125e), each reviewed on its own round -
re-checked here only where P125x rides over it. This round verifies the card-batch-3 fix (3e9d81676, the manager's
fb3f629f2 FIX-FIRST) and re-verifies the carried invariants, the generated file, the OFF path, locks and tests.

## What this round verified (file:line)

1. Card-batch-3 answer is evidenced: ref/card-mortar-c3/engine.log:291,298,311,313,323 - 'continued: 56,320 of
   80,198' at 00:21:58.964, the 60 s stall at 'reading the prompt (batched): layer 13 of the prompt chunk from
   token 42240', FATAL signal 6, 'done: 0 tokens in 93 s'. The read ended in ERROR, not a faster pass, so the
   fixed 60,000 cut 3 stays and the manager's read-derived-cut branch does not apply (tools/card_tests/lost_read.sh:46).
2. The deadlock fix is consistent: the stream loop still assigns seq_start[l]/pseq_start[l] BEFORE skipping
   (engines/qfn/src/prefill/prefill.cpp:3501-3513), so with l < l_from streaming nothing, seq_start[l_from] == 0
   and both consumer walks (prefill.cpp:4326-4366, 5374-5409) plus the peer releases (3479-3486, 4895, 5056)
   consume exactly [0, seq.size()) in order - the threaded issuer's throttle (3599-3603, a_consumed + ring) and
   wait_issued (3628-3631) can no longer starve; stager jobs (3519-3521) are built only for layers >= l_from, so
   every job is waited; the inline path issue_until (3624-3625) is consistent too. wait_issued(k-1) at 4348 sits
   under k > k0 (no underflow at k=0).
3. The ordinals fix is right where it matters: pause_.layer is the FIRST NOT-YET-RUN layer
   (engines/qfn/include/strata/program/layer_pause.hpp:26,41,5574), and the walk increments qsa_index/gdn_index
   once per layer it RUNS (prefill.cpp:3839, 4169) under the same predicate is_qsa_layer it branches on (3810);
   seeding via layer_pause::ordinals(l_from, ...) (prefill.cpp:3404-3406, layer_pause.hpp:70-74) therefore gives
   every running layer its own state index. l_from == LB unless lp_on adopted a pause (prefill.cpp:3250-3259,
   gate 3000-3001), so every non-resumed chunk seeds exactly the old loop. kv_prefetch_after(l_from, qsa_index)
   (prefill.cpp:3446) addresses the first QSA at or above the first RUNNING layer with its true ordinal
   (the lambda only advances the ordinal past kv_mode!=1 layers, 3411-3414). The 17 new layer_pause_test checks
   (layer_pause_test.cpp:148-186: the 48-layer/13-resume shape, stage [20,41) whole/21/23, all-QSA, no-QSA,
   negative) match hand-counted values.
4. Step-2 invariant stands at HEAD: entries_of never asks the folder for a paused image
   (engines/qfn/include/strata/core/park_release.hpp:22-26), plan skips it in the drop pass and the write_drop
   pass and releases it only unsaved under the hard floor (park_policy.hpp:156,165-174, hard = severe at :143)
   or idle (:187-191), release refuses the write (park_release.hpp:52-56), SessionDir::write refuses outright
   (engines/qfn/src/core/session_dir.cpp:134-140, before mu_, on the const image), make_room/evict_oldest hold it
   like a pinned prefix (conversation_cache.hpp:438,469), drop_superseded stays the stated exception, and the
   refused-park spill is skipped (`if (!stored && !parked_paused) spill();` generate.cpp:11564, after the
   record+rows moved into the image at 11531-11547; the RAM-floor spill at 11525 precedes the clear, so
   spill_current's guard still sees the pause there). paused() = pause_pos >= 0 && rows non-empty
   (conversation_cache.hpp:189); give_pause arms only with rows (generate.cpp:20969-20979), so record-implies-rows holds.
5. The resume path re-arms the NEWEST pause and goes on inside its chunk (generate.cpp:20969-20995 adopt with the
   diverging-branch clamp, 21166-21196 go_on/clamp, RESUME printed at 21227 with fflush 21229 before the first
   PP); the concurrent-reader leg captures the pause like the inline lambda (21919-21948, 21573-21578), and the
   DONE keep arms on rows (23876).
6. Step-3 line: _control's RESUME branch (engines/qfn/serve/server.py:2001-2010) parses into self.reused
   (per-request reset 2330, generated twin serve/qfn_engine.py:1556-1565/1885); the continued line reads it at
   its first item (serve/server.py:6006-6016, resume_note 6238) - a one-line print with flush, no interleaving,
   branch silent and non-yielding. The extractor reproduces serve/qfn_engine.py byte-identically (152
   definitions, tree clean after the run; sha256 prefix 7f4587be matches the round-2/3 marker).
7. Tests are real: TheResumeLine.test_the_batch_solo_driver_keeps_its_resume_figure (serve/test_priority.py:1543-1563)
   drives the real generated driver against a fake batch engine and pins reused==42240 at the first heartbeat -
   without the _control branch it stays at the per-request 0 and fails. park_policy_test's 8 P125x checks
   (park_policy_test.cpp, a6dd3a7ec: stays under budget/pressure/pool-full, stale file never droppable, hard
   floor unsaved, idle unsaved with and without a folder) exercise the policy where the fix lives. Ran here:
   `python -m unittest serve.test_priority` - 83 tests OK (117 s), once, alone (the plan's only named module);
   layer_pause_test.cpp and park_policy_test.cpp pass a host g++ -fsyntax-only here (not run, per the plan's
   single-module instruction); bash -n lost_read.sh OK; py_compile on both server files + qfn_engine.py OK.
8. Feature OFF: engine-side every new branch is dead-branch-for-dead-branch (lp_on 3000-3001 -> l_from == LB;
   paused() only ever set by the P125j park capture; the 11564 guard reduces to the old `!stored`). No new locks,
   threads or stdout writers in the P125x commits - SessionDir::mu_ is taken sequentially, never nested (write's
   guard runs before it, claim's wait releases it on the condvar, park_release.hpp:2's serve-loop-thread rule
   holds); ConversationCache has no lock and stays serve-loop-only; the issuer thread is pre-existing (D-5).
9. No paths outside the repo in any added line (only the card scripts' established PYTHON=/opt/llm/saguaro/.venv
   default, lost_read.sh:42, pre-existing), nothing destructive, no secrets anywhere in the range (the only
   api_key hits DROP the key from the test config copy, lost_read.sh:99, and the copy stays under --out with the
   pid+clock session folder 80-81 plus the named non-empty-folder FAIL 132-133).

## Nits (none blocking)

1. REPORT-p125x-resume-keep.md:37 still cites SessionDir::saved at session_dir.cpp:179-193; the function is
   184-200 (the same-head clause :196 cited beside it is right). Carried from round 3's report nit - the last
   citation not re-landed; a one-line report fix.
2. Carried, reasoned and unchanged by manager decision (recorded, re-verified true at HEAD): a paused park
   abandoned by its request pins RAM until the hard floor when SAGUARO_PARK_IDLE_S stays 0 (park_policy.hpp:166-174
   makes only Why::severe release it; conversation_cache.hpp:438/469 hold it), self.reused is one attribute for
   all batch slots (engines/qfn/serve/server.py:2001-2010) - display-only, unobserved at batch_slots=1, needs a
   slot-aware RESUME line, and the P124v2 round-4 belt/cumulative readout (serve/server.py ~4831/4669) still
   lives on saguaro/main - merge reminder, display-only.
3. Note (accepted shape, not a regression): the two read_hb clears (serve/server.py:4702, 4836) and the _control
   RESUME parse change output even with SAGUARO_LAYER_PAUSE=0 - both are display-only fixes belonging to
   features this same range ships (P124v2's own round-3 nit; the P124b '0 of N reused' lie the batch driver
   printed for ANY resumed read, paused or not). Engine read/write paths are untouched when the pause is off.
4. On a resumed chunk the heartbeat callback reports pass_i = l - LB including the skipped layers
   (prefill.cpp:5555); the server's share guard refuses a booking there (pos0 - reused goes negative when the
   whole paused chunk counted as reused), so the readout simply waits for the chunk end - cosmetic, P124v2 land.

## Position on the card

The plan leaves lost_read.sh on mortar to the manager and round-4's FIX-FIRST is answered in code with the pure
part unit-pinned; the ring-handshake half is prefill-internal threads, so the card run is its proof. The bar in
the script (each 'continued: M' >= its 'paused at P', M > 0, growing, exactly N pauses, one read's ms within
RATIO of the control, lost_read.sh:226-244,261-267) names today's failure and every lost-read shape; the FIX-REPORT's
expected post-fix log shape (beat moves past 56,320, cut 3 pauses at 70,400, last resume ~80,193, no 60 s line)
is the check to read against.
