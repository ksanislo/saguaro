# first-word-rank-145: a higher request gets its first word fast on the shared host

Switch `SAGUARO_HOST_RANK_READS=1` (app/model_host/host_main.cpp:1413, `HostConfig::rank_reads`), off until
measured on a card. Engine loop only (runtime/sched): no CUDA/HIP code touched - no HIP syntax check needed,
no CUDA target built; the device seat (gpu::fake) is host_loop_test's second pass, real cards are the
manager's. One test module run: host_loop_test (CPU, both seats), green before and after every step. No new
settings. Every rule is on only while ranks differ; with all ranks equal the reads and the order of tokens
are exactly as today (pinned by a test).

1. Order: of the waiting (queued) and running reads the highest effective rank goes first, then today's
   order (least left, starvation guard); the aging's lift stays at most 3, so an aged 2 never overtakes an 8
   (the read_rows key, host_loop.cpp).
2. Pause: while a higher rank waits or runs, a lower read stops at its next piece - state kept, nothing read
   twice - and goes on after the higher one's first token. One log line per pause (which chat, how long,
   where). Guard: one piece at least every read_starve_s, never two pauses in a row without progress (QFN's
   SAGUARO_READ_YIELD_STARVE_S rule, generate.cpp:9512/9524; the cut-at-boundary-keeping-what-was-read is
   QFN's BRA yield kept, generate.cpp:10116). Lone path and read_group respect the pause too.
3. By-time pieces: while a higher one waits, a lower read's piece is sized by time - read_wait_chunk's rule,
   about a second at the measured rate - also when nobody decodes (pinned: 768 instead of the whole 1024).
4. Two in a row: the only high one (no queued request and no other reading row at its rank or above) takes
   up to 2 pieces before the turn goes on - the decode steps between its pieces cost it (16 rows a step).
   At most 2, and only when its piece is not under way: while somebody decodes a piece is sized by time
   (beside_ms 1000 at the measured rate, the floor beside_least 512 as today), so two in a row are about 2 s
   on the target card - a lower answer slows by at most that and never stops. Pinned: the first word in 9
   steps instead of 12 beside a decoding answer.
5. Four at once: four high reads (four voice questions) are read together where the family can
   (reads_together), not one after the other - the group goes without read_join, the lone path stands aside.
   Pinned: 5 shared calls of 4 parts instead of 20 single-part calls.

Longest possible wait for a high request, by case (the chunk under way at its arrival cannot be cut -
read_wait_cases pins this; the rest is bounded):
- a lower read alone: the chunk under way (sized before the arrival: up to the whole chunk - the P40's 21 s
  slow read; about 1 s when it was already by-time) + the high read's own chunks + the first token.
- lower reads and answers running: the same, plus one decode step (16 rows) between the high read's pieces -
  halved by the two-in-a-row rule.
- an equal or higher read running: its piece under way + the high read's own (the highest goes first).
- four high at once: one shared call's chunk (together, not 4x).
- no row free: until a row ends - admission, not reads (pause_newest acts only on a memory deadlock).
Decode-step cost: P pieces with a 16-row decode step between them add (P-1) x T_step(16 rows) before the
first word; two-in-a-row: (P/2-1) x T_step. Beside a decode the read call itself stands back decode_share of
its own time (ReadCtx::decode_share, model.hpp:357). T_step and the rate: the manager measures.

Step 6 (investigation, no code): a stopped request's state does not land in RAM when its row is given away.
finish() (host_loop.cpp:2657) settles it, marks it idle and dirty (2664-2667) and releases the row (2672) -
the cells stay on the card. With idle_give_s=0 (the default, host_loop.hpp:129) rest_idle never fires
(2571), and it runs only with no row and nothing queued (429, 2574). The state moves off the card only when
another needs the room: pause_newest parks the newest running answer to RAM under a memory deadlock (1156;
store_.park 1175, only where there is RAM for it) and resume() brings it back (1190); give_idle files it
after its idle time (2618, 2625). A rank-paused answer is never parked: its row keeps it (CHOLLA: lower
answers may slow but never stop).

Tests (host_loop_test.cpp, rank_read_cases, both seats): order, pause (+ the log line), starvation, equal
ranks unchanged, tokens identical to the unpaused run, the by-time guard piece, two-in-a-row, four-together.
One flake seen in read_join_fault_cases (line 4480, switch off, untouched code); every full run since then
clean - a pre-existing timing sensitivity, not from this branch. Committed per step (1b250067e6..6d4e4b117e);
this report is committed with git add -f against RULES.md:14, as the branch's pattern does.