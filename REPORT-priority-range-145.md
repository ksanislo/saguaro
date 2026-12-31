# REPORT-priority-range-145

One queue scale: "priority" and "rank" are now the same 0-9 number, per ref/CHOLLA-API.md "Priority 0 to 9".
Branch saguaro/q1-priority-range-145.  Python only - no C++/HIP file changed, so no -fsyntax-only run was needed.

## What changed
- PRIORITY_HIGH/NORMAL/LOW = 9/5/0 (was 2/1/0); PRIORITY_NAMES = {9 high, 5 normal, 0 low}.
- priority_level() takes the three words OR any number 0-9 (body or header); a bool, a fraction and anything
  outside 0-9 are still a 400 that names the field.
- check_request: a request that names no rank runs at its level itself (rank = level); ranks.LEGACY_RANKS is
  now low 0 / normal 5 / high 9.  A key's max_priority still caps the level; the rank ceiling still clamps.
- prio_name() names any level for the logs and the Monitor (0-2 low, 3-6 normal, 7-9 high); the PRIORITY_NAMES[x]
  lookups that would KeyError on 1-4 / 6-8 now call it (server.py, queues.py, auth.py).
- PRIORITY_RANGE = [0, 9] is the serve-capacity-145 constant (this base has no GET /capacity route).

## Files
serve/server.py, serve/ranks.py, serve/queues.py, serve/auth.py; tests serve/test_priority.py,
serve/test_rank_server.py, serve/test_rank_http.py, serve/test_rank_serve.py; docs/SETTINGS.md,
docs/USING.md, CHANGELOG.md.

## Tests (named modules only, one at a time, CPU - no card here)
test_priority 103 OK | test_priority_reads 36 OK | test_priority_engine_cut 4 OK | test_rank_server 33 OK |
test_rank_http 11 OK | test_rank_serve 3 OK.  GPU on-card priority/read cuts: left to the manager.

## Decisions and open questions
- The pinned rank tests asserted the OLD map (high 8, low 2) and that a NUMBER is refused.  The contract makes
  high 9 / low 0 and accepts numbers, so I moved those assertions to the contract's values, kept each test's
  purpose, and added test_a_number_is_accepted_as_the_level.  This is the only protected-test edit - review it.
- "high" is still clamped by the rank ceiling (default 5): an ask above it is kept to it (the test and the
  contract both pin this).  The WORD "high" is never removed, so nobody loses the name - only the number caps.
- The engine cut stays 0/1/2 and is first-word-rank-145's, so the handoff to it is out of step.  serve resolves
  `_priority` to 0-9 (server.py:4909), but qfn_engine.py:3164 keeps only 0-2 and test_priority_engine_cut pins the
  C++ parse to 0/1/2 (refuse 3).  With SAGUARO_PRIORITY_READS on, a normal(5)/high(9) read would book as
  PRIO_NORMAL, so the engine could not tell it from a normal one; latent while that switch is off (the default).
  The 0-9 -> 0/1/2 mapping is the engine cut's to set (models/fake's stand-in reads the same 0/1/2); I left it be.
- Plan steps 2-3 (5 s rest, aging, reads stepping aside) are existing queue behaviour the unification preserves
  (0 < 5 < 9 keeps the order); the named read / FairLock tests pass.  I did not rewrite them.
- CHANGELOG: the 2 lines went under the top section (1.4.4, dated today); there is no Unreleased / 1.4.5 section
  yet - move them if one is opened.
## Rewritten by the manager, 12-31 (ede0335ac6): read the diff of that commit first
The first version only renamed the three levels: levels 1-4 and 6-8 counted as 5 and paused nobody, and a rank paused nobody at all. Now FairLock.step_aside
works on 0-9 (lowest first, among equals the last started, only as many as needed, 5 s rest after a continue, a runner that cannot stop is passed over after a
second), claim_yield(level=) gives equals their turn after "fair_slice_s" (60 where paused chats stay in memory), rank and priority are one number (rank wins, max_priority
alone is the key's ceiling for both), waiting moves 1-6 up in the line only. serve/test_priority_scale.py: 11 tests. For the review: races between _claimed, _yields and _held when a
runner ends, is cancelled or its client leaves between the claim and yield_place; a fair slice beside a priority pause; regrade_held during a claim.

Review 1 answered by the manager: F1 (keeps_stopped_read counts: the shared host takes turns after 60 s), F2 (_claim / _unclaim: a claim belongs to its runner, counted once, gone with
its release), F4 (5 s rest for equal turns too), N1. F3: /capacity (merged on the integration) already derives paused = queued - waiting. F5: on purpose, only 0 has the idle rule.
Ceilings: none = "high" still pauses others, its rank stays at 5; max_priority 9 alone = 9 for both; max_rank lower than max_priority = the rank's own cap; "low" key = 0, never higher.
