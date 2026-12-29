# REPORT-return-save3-144 — a pinned conversation's saved file is never taken over

Base: saguaro/q1-return-save3-144 off saguaro/q1-return-save2-144 (15f325505f). ref/RULES.md binds.
The branch closes F1 (ref/REVIEW-RESULT.md, ref/BLOCKED.md): a session file saved from a pin=N conversation records
the PIN as its deepest checkpoint (the pin rule, conversation_file.cpp:1418-1439), and save2's follow rule read that
as the last reply's start - so a chat sharing only the pinned opening still took the file over, replacing everything
past the pin. The cut is indistinguishable from an ordinary recorded pair at read time (F1), so the fix is on the
write side: the file says where its last reply starts, as a small figure of its own - no extra checkpoint, no 118 MB.
The manager's decision (plan header): close it, on this branch. CPU + CUDA build + HIP syntax only, no card ran.

## What changed

### Preamble (commit 51b04ae02a) — pin=N IS reachable today (the plan's correction to F1)

serve/test_server.py's SharedSettings harness gains
`test_the_clients_own_strata_prefix_rides_to_the_engine`: a client's own `"strata_prefix": {"tokens": 42}` posted to
/v1/chat/completions rides to the engine in the sampling dict (serve/server.py hands the request body's fields on),
and the QFN engine's line - serve/qfn_engine.py's strata_prefix read (now :2425-2431; the plan said :2512) - turns it
into `pin=42` on the engine's command line (bad shapes refused). serve.test_server: 254 tests OK. (The GLM driver's
StrataEngine, serve/server.py:1983, does not read strata_prefix; only the QFN one does - the hole is QFN's.)

### Step 1 (commit beb9c42072) — the file records where its last reply starts

The appending file's (v3, .sessionlog) header carries the figure in its own reserved place - reserved[0], the format's
own mechanism for an added field (session_log.cpp's layout comment, :4-6): the token count where the file's last reply
starts, 0: the file does not say. Written by header_bytes at file creation (:418 - the only place a header is written;
deltas append, and nothing a commit names is ever overwritten), read by open_log into Opened::figure (:465), and set
on the read image as SavedConversation::reply_start (session_log_read, :1075; conversation_cache.hpp:271, -1: the
conversation does not tell).

The figure's answer, from the conversation AT THE SAVE - also when a pin cut the recorded checkpoints:

- the turn capture answers it from the conversation's WHOLE chain, before the file's pick cuts it down
  (generate.cpp's turn_capture: session_reply_start_of(f.checks, f.ids, f.imgs) at :2243, meta.reply_start at :2265) -
  the sound answer where the pin rule kept only the pin (F1);
- a park's image holds the whole chain, so save_core's fallback derives the same figure for it
  (session_file_figure, conversation_file.hpp:395 - the one rule: the conversation's own answer, else the deepest
  recorded checkpoint that is a start of it, session_last_reply_start; save_core :779);
- spill and the exit save write .session (v1/v2), and Windows writes v1/v2 (append=false): those files carry no
  figure - the v1/v2 format stays frozen without it, for the two reasons below.

Why the figure rides v3's header and not v1/v2's: the v1 format is frozen by conversation_file_test's golden ("format
v1 is frozen. The fixed sample must produce these exact bytes"; 293 checks unchanged here), and 1.4.3's readers
refuse a non-zero reserved on read (v1.4.3 conversation_file.cpp:1536, :1712 - "invalid header fields", the file then
dropped as unreadable), so a figure there would make an older engine DESTROY the file. v3's header hash already
covered reserved (bytes 0..55), so the figure is invisible-but-valid to a reader that does not know it.

Compatibility (plan item 1 - which, with file:line): an OLDER ENGINE (1.4.3) STILL OPENS A NEW FILE, both formats -
it never has to read it anew. v3: 1.4.3's open_log (v1.4.3 session_log.cpp:431-460) checks magic, the header hash
(:451 - over the bytes including the figure, so it matches whatever the figure holds), version, hsize, model/config
and chunk - no reserved check - and opens the file as it opens any v3. v1/v2: byte-identical format (conversation_file.cpp
untouched; no figure is written), opened wherever v1/v2 open. A 1.4.3-OR-OLDER FILE still opens here: its reserved[0]
is 0 (header_bytes memsets the header and never wrote it) - the figure reads as absent, and the no-figure course
applies (step 2). Tests (3a)/(3b) pin both: a v1 file, and a v3 file with reserved[0] zeroed and the header hash
recomputed over it - exactly what 1.4.3's writer left.

### Step 2 (commits 253c7894da, cee1886315) — the rule and the writer read the figure

session_file_followable (session_dir.hpp:139): all of a file is always followed; a PART taken is followed when it
reaches at least max(SavedConversation::reply_start, session_last_reply_start) - the file's own figure (sound where a
pin cut the checkpoints; the recorded checkpoints' deepest start takes over where it is deeper, a figure left stale by
a step back not admitting what the checkpoints no longer would). A file that carries NO figure (:143) is not followed
on a part taken: a pin's cut and an ordinary pair are the same bytes at read time, so it cannot be told - the plan's
"if it cannot be told, not followed".

The plan's test ("the first file is untouched") then found F1's SECOND FACE: the admission's refusal was not the only
course onto a pinned file. The writer's fresh-track extension - a turn save extends an appending file whose deepest
checkpoint starts its live (the rewind case, session_dir.cpp's head_prefix/supersedes branch), and a parked write
extends one it supersedes - took the refused chat's save onto the file after all: where a pin cut the recorded
checkpoints the file's deepest IS the pin, and every chat over the pinned opening starts with it. Both gates now ask
extension_safe (session_dir.cpp:85): the save replaces the file's live past the shared start (shared_start, :66 - the
token count the two conversations agree on, the pictures below it agreeing), so the replaced part is the last reply
alone when the shared start reaches the file's last reply's start - the header's figure - and nothing at all when the
file's live IS the shared start (the same conversation grown; allowed whatever the figure, so an old file's
continuation costs one file and then the figure is there). The figure for the gate: SessionPeek::figure
(conversation_file.hpp:354) - read from the header by session_log_peek (session_log.cpp:1111), answered for a
just-written image by peek_of (session_dir.cpp:100) through session_file_figure, the one rule the header write uses.
Gates: the turn path at session_dir.cpp:769, the park write path at :590.

The cost for a file written by 1.4.3 (plan item 2 - said): its recorded checkpoints may still read as a reply start
(the pin, indistinguishable), but the file carries no figure, so a part taken is not followed and the file is not
extended past a pure continuation: the chat goes on with a file of its own - ONE WHOLE SAVE - and the next v3 save
writes the figure, so the file is followed after that. The pinned chat's own tail-gone return keeps the P40 outcome:
its conversation shares the file's live up to the figure, so the extension is safe and the save lands on its own
file, replacing the last reply alone (test (2) pins it).

### Step 4 (commit 6398e6dbb3) — the plan's tests; the save2 REPORT corrected

A return-save3-144 block in turn_save_test.cpp (:1202), four cases, 34 checks:

1. a pinned conversation's file (recorded checkpoints cut to the pin at 1000; the header's figure 2900 - the
   capture's answer from the whole chain - read back as reply_start 2900, the recorded checkpoints still reading the
   pin) and a second chat over the same pinned opening: it matches at the pin, the rule says NO (save2's rule read the
   pin and followed it - F1), its whole save is a file of its own carrying its own figure, A's file is byte for byte
   as before, whole and still opens; the figure is the line (a take at 2900 is followed, at 2899 is not) and the whole
   always is.
2. the pinned chat itself coming back with its tail gone: the fetch matches at the pin and the admission gives no
   track, but its conversation shares A's live up to the figure, so the writer's extension is safe and the save lands
   on A's file replacing the last reply alone - the file opens with the chat's new conversation, the figure still 2900.
3a. an old v1 (.session) file - the format frozen without the figure: reads with the conversation not telling
   (reply_start -1), the recorded checkpoints still read the pin (save2's rule would follow), a part taken is not
   followed, the whole is, the file is whole and still opens.
3b. an old v3 file as 1.4.3 wrote it - the same bytes with reserved[0] zeroed and the header hash recomputed over
   them (v1.4.3 session_log.cpp:451): opens as any file does, a part taken is not followed, the whole is, whole and
   still opens.

REPORT-return-save2-144.md's "The QFN side has no such window" line (:173) is corrected in place: the like window
existed after all - the pin's cut - and this branch closes it.

The pin rule for the recorded checkpoints stays as it is (plan item 3): conversation_file_test.cpp:455-459 untouched;
the golden (the fixed sample's exact bytes) passes unchanged.

### Step 5 — BLOCKED.md removed

The manager closed the scope decision (close the hole, on this branch - this plan); BLOCKED.md is git rm'd with this
REPORT's commit.

## Files

- engines/qfn/include/saguaro_qfn/core/conversation_cache.hpp - SavedConversation::reply_start (:271).
- engines/qfn/include/saguaro_qfn/core/conversation_file.hpp - SessionPeek::figure (:354); session_reply_start_of
  (:367), session_last_reply_start (moved from session_dir.hpp, :387), session_file_figure (:395).
- engines/qfn/include/saguaro_qfn/core/session_dir.hpp - session_file_followable reads the figure (:139, :143); the
  follow() doc and the rule's comment state it and the no-figure cost.
- engines/qfn/src/core/session_log.cpp - the layout comment (:4-6); header_bytes writes reserved[0] (:418); open_log
  reads it (:465); save_core writes the figure at file creation (:779); session_log_read sets reply_start (:1075);
  session_log_peek carries it into the index (:1111).
- engines/qfn/src/core/session_dir.cpp - shared_start (:66), extension_safe (:85); peek_of carries the figure (:100);
  the park write's extension gate (:590) and the turn save's (:769).
- engines/qfn/src/program/generate.cpp - turn_capture answers the figure from the whole chain (:2243, :2265); the
  admission-site comment states the rule.
- engines/qfn/src/core/turn_save_test.cpp - the return-save3-144 block (:1202), 34 checks.
- REPORT-return-save2-144.md - the "no such window" line corrected.
- serve/test_server.py - the preamble test (commit 51b04ae02a).
- BLOCKED.md - removed (step 5).

## Tests run (CPU only, one at a time; TMPDIR inside the worktree)

- serve.test_server (preamble): 254 tests OK.
- turn_save_test: 352 checks (318 before this branch's tests, all unchanged; 34 new) - rc 0.
- conversation_file_test: 293 checks - the golden and the pin rule unchanged - rc 0.
- session_dir_test: 241; session_log_test: 86; park_release_test: 25; stop_save_backlog_test: 626;
  session_log_hash_test: 20; write_pacer_test: 69; idle_host_ram_test: OK; park_stage0_device_test: 45 (generate.cpp's
  OnDevice sites; the two snapshot_sources(park_ss(f, 0)) calls still exactly two under their OnDevice blocks) -
  all rc 0.
- review_lint OK; check_env_ban: 3204 reads, all in the allowlist; gen_env_switch_table --check OK.
- Logs under scratch/return-save3-144/ (turn_save_test_step*.log and the rest, one per run).

## Build / syntax checks (no GPU ran)

- **HIP**: the branch's one-time configure (tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 → the 757-entry compile_commands.json under
  scratch/return-save3-144/hip; its sweep stopped - scratch/return-save3-144/hip_driver.py runs the tool's own
  configure and then the database's own commands, -fsyntax-only, over only the branch's changed files):
  engines/qfn/src/program/generate.cpp **rc 0**, engines/qfn/src/core/session_log.cpp **rc 0**,
  engines/qfn/src/core/session_dir.cpp **rc 0**. No HIP part, said: turn_save_test.cpp (a CPU test - no entry in the
  database); the changed headers (conversation_cache.hpp, conversation_file.hpp, session_dir.hpp - no entries of their
  own) ride the three sources above, which include them; conversation_file.cpp's own compatibility with them is
  proven by conversation_file_test (293 checks).
- **CUDA**: engines/qfn configured standalone with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, sm_75,
  -DSAGUARO_ENABLE_CUDA=ON, -DSAGUARO_GGML_DIR at the pin (the 3cf03257 checkout the HIP configure carries) -
  configure rc 0 (scratch/return-save3-144/cuda/configure.log). The changed files' objects built fresh under the
  build's own flags, -j6 nice -n 10: CMakeFiles/strata.dir/src/program/generate.cpp.o,
  CMakeFiles/strata_engine.dir/src/core/session_log.cpp.o, CMakeFiles/strata_engine.dir/src/core/session_dir.cpp.o -
  **rc 0, 0 warnings** (scratch/return-save3-144/cuda/build.log). The changes are host .cpp code (a figure computed
  and carried, two conditions and comments - no device code, no new symbol, nothing link-affecting); the .cu kernel
  objects of strata/strata_engine are unchanged and independent (no .cu includes them), so they were not recompiled
  here. The full saguaro-qfn rebuild is the manager's (card test 4 below).

## Card tests for the manager (ordered; none run here — no GPU on this host)

1. **QFN, the pin flow**: a client sends its own `"strata_prefix": {"tokens": N}` (reachable - the preamble test).
   The conversation runs and turn-saves: the file's header carries the figure - reserved[0] (bytes 40..47, little
   endian) holds the last reply's start, NOT the pin (a hexdump of the file, or a debug read: the image's
   reply_start). Then a second chat over the same pinned opening: confirm it gets a file of its own (its first turn
   save is a whole capture on a new file), A's file is byte for byte as before, and A comes back whole.
2. **QFN, the pinned chat's own tail-gone return** (the P40 shape on a pin file): confirm the first save after the
   return lands on the SAME file (the `turn save (slot N)` line shows most MiB "already in its file") and replaces
   the last reply alone; SAGUARO_TURN_SAVE_VERIFY=1 reports no differing chunk.
3. **QFN, an old file**: a file written before the upgrade (reserved[0] = 0): a part-taking chat is not followed (its
   first save is whole on a new file - one whole save - and the NEW file carries the figure, so a further return is
   followed); a whole-taking chat is; the old file still opens.
4. **The builds**: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch), the integration's one 757-file HIP
   sweep, then the 1.4.0 card soak.

## Residuals and costs (for the manager)

- **The figure is stale on a pin-cut file extended past its creation.** The header is written at file creation only -
  a delta appends, and rewriting the header mid-commit would show a torn header to a reader (the two-slot protocol
  exists so nothing in place is ever overwritten). For a pin-cut file the owner's pure-continuation saves grow it:
  the figure stays at the creation-time reply start R_0 while the current reply start R_now grows. A chat sharing an
  opening t in [R_0, R_now) passes the writer's extension gate (its shared start reaches the figure) and its save
  lands, replacing [t, live). The window is strictly narrower than save2's [pin, R_now) - everything before R_0 is
  refused now (test (1)) - and the admission still refuses such a chat outright (its match is the pin, below the
  figure); the course left is the writer's extension. Closing it entirely would need the figure per commit - a format
  revision, not this plan's "small figure of its own".
- **v1/v2 never carry the figure.** Spill (write_now), the exit save and Windows (append=false) write .session: those
  files are not followed on a part taken and are not extended past a pure continuation - the cost above (one whole
  save, then the v3 file's figure is there). The format's freezing (the golden; 1.4.3's readers dropping a non-zero
  reserved) is why.
- **No dedicated switch** (the standing tension with ref/RULES.md:7, routed as save2's was - the c648f3bfb1
  precedent, the manager's call): the plan directs the change; the figure rides the session-dir save path (the
  appending file's own format field), the follow rule sits under save2's SAGUARO_TURN_SAVE routing on the QFN side,
  and the extension gates sit in the writer's own paths. No new SAGUARO_* read (check_env_ban: 3204 reads, all
  allowlisted).
- **The owner and the opener are still the same bytes at the pin.** A pinned chat returning with a prompt that stops
  below the figure (an edit further back than its own last reply) is not followed and gets a file of its own - the
  rule cannot tell it from any other chat over the pinned opening, and by design refuses both. Its old file stays
  whole for the next whole-taking chat.