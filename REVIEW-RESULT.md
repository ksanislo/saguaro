# REVIEW-RESULT-return-save3-144

Verdict: MERGE-WITH-NITS

The diff `15f325505f05e192ff24e5e84d94ac272de40c93..HEAD` (six commits: 51b04ae02a the preamble, beb9c42072 step 1's
figure, 253c7894da + cee1886315 step 2's rule and gates, 6398e6dbb3 step 4's tests, c232428193 step 5's BLOCKED.md
removal + REPORT) read against PLAN-return-save3-144.md and REPORT-return-save3-144.md. F1's hole (a pinned
conversation's file read as followed on a chat sharing only the pinned opening, both at the admission and at the
writer's extension) is closed on the write side with the file's own header figure; every plan item is done on a
commit; every check re-run here CPU-only clean. No FIX-FIRST ground: nothing required is absent, no test weakened.

## Plan conformance

| Item (PLAN-return-save3-144.md) | Status |
|---|---|
| Header correction: confirm with a Python test of the line that goes to the engine that pin=N is reachable (the plan's :2512; the report says it moved) | done — 51b04ae02a; serve/test_server.py:2023 `test_the_clients_own_strata_prefix_rides_to_the_engine` (the client's own `"strata_prefix": {"tokens": 42}` rides to the engine's sampling dict and turns into `pin=42`, bad shapes refused); the cited line verified at serve/qfn_engine.py:2425-2431; re-run here: serve.test_server 254 tests OK, the preamble test passes |
| 1. The file says where its last reply starts as a small figure of its own (no extra checkpoint, no 118 MB), written from the conversation at the save, also when a pin cut the recorded checkpoints; the format's own way for an added field; 1.4.3-or-older files still open; an older engine still opens a new file or reads it anew without an error, said which with file:line | done — beb9c42072; v3's header reserved[0] (the layout's own reserved place): written by header_bytes at file creation (session_log.cpp:418), read by open_log (:465) into SavedConversation::reply_start (session_log_read :1075, conversation_cache.hpp:271), answered by the capture from the conversation's WHOLE chain before the pick and the pin cut (generate.cpp:2243, :2265), the park's fallback deriving the same (session_file_figure, conversation_file.hpp:395; save_core's write at session_log.cpp:779); the compatibility answer is given with file:line and re-verified here against tag v1.4.3: an OLDER ENGINE STILL OPENS A NEW FILE, both formats (v1.4.3 session_log.cpp open_log checks magic :450, the header hash :451 over bytes 0..55 - which cover reserved[0], version :455, hsize, model/config and chunk - no reserved check, so the figure is invisible-but-valid; v1/v2 byte-identical, conversation_file.cpp untouched by the diff); 1.4.3-or-older files open here (their reserved[0] is 0: the figure absent, the no-figure course applies), pinned by tests (3a)/(3b) |
| 2. session_file_followable uses the figure; a file without it: followed on a part taken only when that is still safe to know, if it cannot be told, not followed; the cost for 1.4.3 files said | done — 253c7894da (the rule) + cee1886315 (the writer's extension gates, F1's second face); session_dir.hpp:139-147: a part taken is followed when it reaches max(SavedConversation::reply_start, session_last_reply_start), a file carrying no figure (:143) is not followed on a part taken; the cost for a 1.4.3 file is said (REPORT:80-85: one whole save on a file of its own, then the next v3 save writes the figure and the file is followed) |
| 3. The pin rule for the recorded checkpoints stays as it is (conversation_file_test.cpp:455-459 unchanged) | done — conversation_file_test.cpp has an empty diff against the base; :455-459 (the pinned-prefix check) intact; the golden passes: re-run here conversation_file_test 293 checks rc 0 |
| 4. Tests: a pinned conversation and a second chat over the same pinned opening (the first one's file untouched, whole, still opens; the pinned chat itself coming back with its tail gone; an old file); correct the REPORT's "no such window" line | done — 6398e6dbb3: the return-save3-144 block in turn_save_test.cpp:1202, four cases, 34 checks (the second chat refused and given its own file, A's file byte for byte as before, whole and still opens; the figure is the line 2900/2899; the tail-gone owner lands replacing the last reply alone; the old v1 and the hand-patched old v3 with reserved[0] zeroed and the hash recomputed); REPORT-return-save2-144.md:173's "The QFN side has no such window" corrected in place (c232428193); re-run here: turn_save_test 352 checks rc 0 |
| 5. git rm BLOCKED.md; REPORT-return-save3-144.md | done — c232428193; BLOCKED.md absent from HEAD (the reference copy under ref/ untouched); REPORT-return-save3-144.md committed |

No PLAN-UPDATE or RCA file is named by the plan; ref/RULES.md binds (checked below).

## What was verified beyond the report's own claims

- The v1.4.3 citations checked against tag v1.4.3, not taken on trust: v1.4.3 session_log.cpp's open_log (magic,
  hash over 0..55, version, hsize, model/config, chunk - no reserved check) and v1.4.3 conversation_file.cpp's
  `r0 || r1` refusals at :1536/:1712 ("invalid header fields" - the reason the figure rides v3 alone); the current
  conversation_file.cpp still holds both refusals (:1536, :1712) and is untouched by the diff, so an old file with
  reserved 0 opens and a figure could never ride v1/v2.
- Every file:line the REPORT cites spot-verified at its line (session_log.cpp:418/:465/:779/:1075/:1111,
  conversation_cache.hpp:271, conversation_file.hpp:354/:367/:387/:395, session_dir.hpp:139/:143,
  session_dir.cpp:66/:85/:100/:590/:769, generate.cpp:2243/:2265, serve/qfn_engine.py:2425-2431).
- Locks, threads, stdout: shared_start (session_dir.cpp:66), extension_safe (:85) and peek_of (:100) are pure
  functions called under the writer thread's own lock (writer_loop's park gate, turn_write's fresh-track gate); no
  nested acquire of a non-reentrant lock, no new thread, no new stdout line (no say() added by the diff). The delta
  (followed-track) branch carries no new gate by design - the admission (session_file_followable at the fetch,
  generate.cpp:10810) already applied the rule to the image read from the file.
- The extension gates consult only v3 index entries (`entries_[i].log`), so v1/v2 files (which never carry the
  figure) are never extended; a just-written file's index peek carries the same figure the header will hold
  (peek_of through session_file_figure, the one rule save_core's header write uses), and a re-indexed file reads it
  from the header (session_log_peek:1111); session_file_peek leaves figure 0 for v1/v2.
- The tests exercise the change at the folder level: the block drives the real SessionDir/write_turn/session_log_capture
  path (header write, read-back, both gates, the old-file courses). Additive only - no existing check changed, no
  assertion weakened; the two FAIL logs under scratch/return-save3-144/ (turn_save_test_step4/4b) are the coder's
  pre-final iterations, the committed test passes (re-run here).
- Generated file: serve/qfn_engine.py is not in the diff (the preamble test exercises its existing line).
- No secrets, no paths outside the repo in the diff; D-069 clean (the six P40 mentions are measurement provenance
  and test labels, no decision by a card's product name).
- Behaviour where the change does not bite is unchanged: a whole-taking chat, and the same conversation's own
  continuation (the file's live IS the shared start - extension_safe's first course, session_dir.cpp:87), take the
  same paths as before; the deliberate behaviour change (a no-figure file not followed on a part taken) is plan
  item 2's ask. There is no OFF state - see R1.

## Findings

### Routed to the manager (not FIX-FIRST)

- **R1 - no dedicated switch (ref/RULES.md:7).** The change rides the session-dir save path with no new
  SAGUARO_* read (check_env_ban: 3204 reads, all allowlisted; gen_env_switch_table --check rc 0). Routed as save2's
  was and as c648f3bfb1 set the precedent - the plan directs the change and carries no switch item; the manager's
  call (REPORT:201-205 states it).
- **R2 - the figure is stale on a pin-cut file extended past its creation (the REPORT's own residual, REPORT:188-196).**
  The header is written at file creation only; for a pin-cut file the owner's continuation saves grow it, and a chat
  sharing an opening t in [R_0, R_now) passes the writer's extension gate and its save lands, replacing [t, live) -
  more than the last reply alone. The window is strictly narrower than save2's [pin, R_now) (everything below R_0 is
  refused now - test (1) pins it), and the admission still refuses such a chat outright; closing it entirely would
  need the figure per commit, a format revision beyond this plan's "small figure of its own". Accepted scope, stated.

### Nits

- **N1 - dead loop structure, session_dir.cpp:76-77.** shared_start's second check is a `for` whose body returns -1
  on its first pass - equivalent to the `if` it spells. Harmless; read as a style note only.

### Observations

- **O1 - the capture site is exercised only on a card.** generate.cpp:2243/:2265 (the answer from the whole chain,
  set on the image after the snapshot) has no unit test of its own: the turn_save_test block sets
  SavedConversation::reply_start by hand (turn_save_test.cpp:1227). The mechanism it feeds IS unit-tested
  (session_reply_start_of through session_last_reply_start, turn_save_test.cpp:1258) and the folder-level
  write/read/gates end-to-end; the card test 1 (the header hexdump on a real pin flow) is the capture site's proof.
- **O2 - the REPORT/REVIEW-RESULT commit pattern vs ref/RULES.md:14** is the branch's standing way (the plan's item 5
  itself requires the REPORT commit; named-path -f past the git-dir exclude); the manager already owns it from the
  save reviews.

## Card tests for the manager (ordered; none run here - no GPU on this host, and no GPU command was run)

1. **QFN, the pin flow**: a client sends its own `"strata_prefix": {"tokens": N}`; the conversation turn-saves; the
   file's header figure (reserved[0], bytes 40..47 little endian) holds the last reply's start, NOT the pin (hexdump
   or a debug read of the image's reply_start). A second chat over the same pinned opening gets a file of its own;
   A's file is byte for byte as before, whole and still opens; A comes back whole.
2. **QFN, the pinned chat's own tail-gone return** (the P40 shape on a pin file): the first save after the return
   lands on the SAME file (the `turn save (slot N)` line shows most MiB "already in its file") and replaces the last
   reply alone; SAGUARO_TURN_SAVE_VERIFY=1 reports no differing chunk.
3. **QFN, an old file** (written before the upgrade, reserved[0] = 0): a part-taking chat is not followed (its first
   save is whole on a new file - one whole save - and the NEW file carries the figure, so a further return is
   followed); a whole-taking chat is; the old file still opens.
4. **The builds**: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch), the integration's one 757-file HIP
   sweep, then the 1.4.0 card soak.

## Checks re-run here (CPU only, one at a time; TMPDIR inside the worktree; logs under scratch/review-save3-144/)

- **HIP** -fsyntax-only through the branch's one-time configure's own 757-entry compile database (the prescribed
  `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201` configure; its full sweep not re-run - the integration runs it once), the branch's changed files
  only: engines/qfn/src/program/generate.cpp **rc 0**, engines/qfn/src/core/session_log.cpp **rc 0**,
  engines/qfn/src/core/session_dir.cpp **rc 0** (scratch/review-save3-144/hip_driver.py). No HIP part, said:
  turn_save_test.cpp (a CPU test - no entry in the database); the changed headers (conversation_cache.hpp,
  conversation_file.hpp, session_dir.hpp - no entries of their own) ride the three sources above, which include
  them; conversation_file.cpp's own compatibility with them is proven by conversation_file_test (293 checks).
- **CUDA**: engines/qfn standalone (the branch's own configure re-used - nvcc 13.1 at
  /usr/local/cuda-13.1/bin/nvcc, sm_75, -DSAGUARO_ENABLE_CUDA=ON, -DSAGUARO_GGML_DIR at the 3cf03257 pin - with the
  test targets enabled), the changed targets' changed objects removed and rebuilt fresh, -j6 nice -n 10:
  CMakeFiles/strata.dir/src/program/generate.cpp.o, CMakeFiles/strata_engine.dir/src/core/session_log.cpp.o,
  CMakeFiles/strata_engine.dir/src/core/session_dir.cpp.o - **rc 0, no warnings**
  (scratch/review-save3-144/cuda-build.log); turn_save_test and conversation_file_test built fresh from the same
  configure (conversation_file.cpp compiled against the changed headers). The .cu objects are untouched by the diff
  and independent (no .cu includes the changed sources); the full rebuild is card test 4.
- **turn_save_test**: 352 checks passed, rc 0 (the 34 new return-save3-144 checks included).
- **conversation_file_test**: 293 checks passed, rc 0 (the golden and the pin rule unchanged).
- **serve.test_server**: 254 tests OK (the preamble test passes).
- review_lint OK (this file); check_env_ban: 3204 reads, all in the allowlist; gen_env_switch_table --check rc 0.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 + 12-28 and D-069
checked instead.