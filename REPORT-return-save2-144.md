# REPORT-return-save2-144 — only the same chat may write on in a saved chat's file

Plan: PLAN-return-save2-144.md (base saguaro/q1-return-save-144; ref/ has its report and review). ref/RULES.md binds.
CPU only; no GPU run of any kind (no card test, no engine start, no nvidia-smi/rocm-smi load). Four commits, one per
plan step. PR #58's commit (73a17226bb, StrikeDeader) and its authorship are untouched.

## What changed

### Step 1 (commit 9544fb0034) — QFN: a partly taken file is followed only at or past the file's last reply start

f352499b99 (the branch's previous unit) widened the follow admission to ANY partly taken file: any conversation that
shares a prefix with a file took the file over at its next save. Agents share a 10-20K token opening, so chat B,
opened from chat A's file, threw A's saved turns away. The plan refuses that trade.

**The rule** (session_dir.hpp:130 `session_last_reply_start`, :149 `session_file_followable`, used at the admission's
src_file site generate.cpp:10796-10804): a place follows a file — takes a track on it, its first turn save a delta
from the common length — only when

- it took the file's WHOLE conversation (PR #58's case, unchanged: its next turn goes on at the file's end), or
- it took at least up to the start of the file's LAST reply — `session_last_reply_start`: the deepest checkpoint the
  file records that is a start of the file's conversation (its ids a prefix of the live ids and its pictures the live
  ones below it, `session_peek_start`'s rule — the checkpoint the save made at a prompt's end), -1 when the file does
  not tell (no checkpoint of it).

Everything else — a chat that only starts like the file's, an edit further back — takes no track: `turn_restart`
(generate.cpp:10407) returns on the empty `src_file`, the slot's first capture is whole on a file of its own, exactly
as before f352499b99, and A's file is untouched. A file that does not tell where its last reply starts is not followed
on a part taken.

**Why the deepest checkpoint is the reply-start figure.** The folder's match (session_dir.cpp:951/969) resumes a read
only at a checkpoint the file holds (or at all of its live conversation): a read that diverges below the file's last
reply's start can only match at a checkpoint at or below the divergence, i.e. at or below the deepest one; a tail-gone
chat (the client left the last answer's thinking out, P40 12-28) diverges AT the reply's start, so its match lands
exactly on the file's deepest checkpoint. So "took at least up to the last reply's start" is, for a part taken, "took
the file to its deepest recorded checkpoint" — the tail-gone case follows by construction, every shallower take is
refused. What the file records is what it records: the checkpoint set the save made (`session_checkpoint_indexes`:
the deepest + the floor with SAGUARO_CKPT_SPREAD off, the spread set on; the run-time marks `pinned`/`msg_tail`/`root`
are not in the file — conversation_file.cpp's put_checkpoint/get_checkpoint), and the rule reads that set.

**The change** is the admission's condition plus the two pure helpers; `follow()` itself (session_dir.cpp:987) and the
session log needed no change. The whole-taken follow, the contributor's case and the branch's follow-partial case are
untouched (the latter now also pins the rule — step 3).

### Step 2 (commit 99edd90134) — the model host: the same question, answered with a test, and the same rule

**Does a chat opened from another chat's record or file ever write into that file? It did.** The host's fork
(host_loop.cpp's `open()`) covered one case — a different-hint chat matching a point with `point_every` on:
`mt.from_ckpt && r.req.hint && rec->hint && rec->hint != r.req.hint && point_every > 0 && fed > reuse`. Left open:
a chat with no hint of its own, a config with `point_every` 0 (the StoreConfig default), a fork with no room for the
copy (the old fallback, "no room for one: the history gives way", went on in the record), and the record's own chat
stepping back. In those cases the chat went on in the matched record, rolled it back to the match
(`restore_checkpoint` lowers `same`), and its appending save landed on the record's file — a growing file keeps its
name through `r.commit` (store.cpp:1975) — replacing the record's tail (the cells past the divergence simply stop
being named). store_test's new `follow_rule` case (1) shows it end to end: the file ends up holding the other chat.

**The same rule** (store.hpp:224 `record_followable` — QFN's, on the record's reply-start checkpoint `ckpt_tokens`;
a record that does not tell where its last reply starts, no checkpoint, is not written on a part taken): the fork
guard at host_loop.cpp:698 is now `mt.rec && mt.from_ckpt && fed > reuse && !conv::record_followable(*rec, reuse)` —
regardless of hints or `point_every`. A not-followable chat takes a copy (`Store::fork` — a new record, no commit, its
own file) and goes on with it; no room for a copy: it reads anew (`take_over`/`create`, the prompt read from 0) —
the only course left that keeps the record's file untouched. The guard moved before the create block so the
read-anew course falls through to it. The whole-taken and tail-gone continuations are unchanged (a tail-gone chat's
match lands on `ckpt_tokens` — the reply's start — so `record_followable` says yes and it writes on, as the P40 case
wants).

### Step 3 (commit 66257d3b9b) — tests, both engines: the plan's four cases

QFN (turn_save_test.cpp, new `follow-rule` block at the SessionDir level the admission's src_file decision drives;
A's file: a 3000-token chat, checkpoints at 2900 — the last reply's start — and 1000, an earlier turn's start within
the shared opening, the one a read diverging below the last reply's start matches at):

1. **thinking gone from the last answer -> one delta in the same file**: the follow-partial case now pins
   `session_file_followable` on the tail-gone read (the rule follows it: 2800 taken = the file's deepest checkpoint =
   its last reply's start), and the case's own saves show the one delta landing in the same file. Host: `follow_rule`
   (3) — the two-turn record's tail-gone chat diverges at the reply's start (1800), writes on, one delta in the same
   file (save_bytes < whole/3, "compared, 0 differ", save_bad 0), reads back 1825.
2. **the same opening only (2800 of the file's tokens) -> a new file, A's file byte for byte as before, A comes back
   whole after**: QFN `follow-rule` (1) — the shallow chat matches at the 1000 checkpoint, the rule refuses, its whole
   save is a file of its own, A's file compared byte for byte, A fetched back whole (ids, state, both checkpoints,
   K/V). Host `follow_rule` (2) — the rule pinned on the loaded record (whole and the reply's start followable; a step
   back to the point and an opening only not), two chats forked, each its own file, A's file byte for byte, A comes
   back whole (1820, state verified) and the two others read back as theirs.
3. **a step back of two turns -> as the rule says**: QFN `follow-rule-back` (2) — the file's own chat comes back with
   the last two turns left out, diverging below the last reply's start: not followed, a file of its own, A's file
   untouched. Host: `follow_rule` (1)/(2) — the step back to the 600 point of the 1800-checkpoint record is refused
   by the rule (shown as the hole first, then forked).
4. **two chats opened from the same file at once**: QFN `follow-rule-two` (3) — both read the file, both below the
   last reply's start, neither is followed, each gets a file of its own (3 files), A's file byte for byte as before,
   A comes back whole after. Host `follow_rule` (2) — both match at the point, both fork, both save to their own
   files, A untouched.

turn_save_test: **318 checks, 0 failed** (the base's 294 plus the new ones; no test weakened, the contributor's cases
untouched). store_test: **ok, 0 failed**.

### Step 4 (commit a26e666464) — the comments tell the rule

session_dir.hpp's `follow()` text (:262-271) now states the rule and points at `session_file_followable` /
`session_last_reply_start`; generate.cpp's three stale comments — `TurnHold::follow` (:2075), the `src_file` field
(:9728) — the two "whole conversation" comments the return-save-144 review flagged as nits — and `turn_restart`
(:10402-10404) now name the admission. The src_file site's comment (generate.cpp:10788-10801) states the rule and
its reasons. Comment-only.

## Files

- Step 1: `engines/qfn/include/saguaro_qfn/core/session_dir.hpp`, `engines/qfn/src/program/generate.cpp`
- Step 2: `runtime/conv/include/saguaro/conv/store.hpp`, `runtime/sched/src/host_loop.cpp`, `runtime/conv/tests/store_test.cpp`
- Step 3: `engines/qfn/src/core/turn_save_test.cpp`
- Step 4: `engines/qfn/src/program/generate.cpp`, `engines/qfn/include/saguaro_qfn/core/session_dir.hpp`

No new `SAGUARO_*` read; no generated file touched (serve/env_switches.py, docs/SETTINGS.md, config/env_reads_allow.txt
unchanged — check_env_ban: 3204 reads, all allowlisted, the base's figure). The contributor's commit 73a17226bb and its
authorship are untouched.

## Tests run (CPU only, one at a time; TMPDIR inside the worktree)

- `turn_save_test` (built g++ -std=c++20 from turn_save_test.cpp session_dir.cpp session_log.cpp conversation_file.cpp):
  **318 checks, 0 failed** — run twice (after step 3, and after step 4's comment-only change).
- `store_test` (built g++ -std=c++20 from store_test.cpp store.cpp session_io.cpp session_log.cpp): **ok, 0 failed** —
  run twice (after step 2, and after step 4; the step-4 change touches no file store_test builds).
- `python3 tools/check_env_ban.py`: **rc 0** — 3204 reads, all allowlisted (2350 pairs), unchanged (no new switch).
- `python3 tools/gen_env_switch_table.py --check`: **rc 0** — the generated table is what the scan gives.
- `python3 tools/check_tests_leave_nothing.py`: **rc 0** — 16 clean, 0 bad. The new cases follow their suites' own
  cleanup (store_test removes its root even when a CHECK fails; turn_save_test's check() exits on failure, as the
  suite has always done).

## Build / syntax checks (no GPU ran)

- **HIP**: the branch's one-time configure (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` → the 757-entry compile_commands.json under
  scratch/hip-syntax; its full sweep stopped — the integration runs it once). Then `-fsyntax-only` over only the
  branch's changed files that have a HIP compile entry, with the database's own commands:
  `engines/qfn/src/program/generate.cpp` **rc 0** (run twice — after step 1 and after step 4),
  `runtime/sched/src/host_loop.cpp` **rc 0** (step 2). No HIP part, said: `session_dir.hpp` and `store.hpp` are
  headers (inline functions and comments, no HIP part — covered through generate.cpp and host_loop.cpp, which include
  them and were checked); `turn_save_test.cpp` and `store_test.cpp` are CPU-only tests with no compile entry in the
  HIP database.
- **CUDA**: engines/qfn configured standalone with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, sm_75,
  `SAGUARO_ENABLE_CUDA=ON`, `SAGUARO_GGML_DIR` at the pin (the 3cf03257 checkout the HIP configure carries) —
  configure rc 0. The changed file's object `CMakeFiles/strata.dir/src/program/generate.cpp.o` removed and rebuilt
  fresh under the build's own flags, `-j6 nice -n 10`: **rc 0, 0 warnings** (run twice — after step 1 and after step
  4). The change is host .cpp code (a condition and comments — no device code, no new symbol, nothing
  link-affecting); the `.cu` kernel objects of `strata` are unchanged and independent (no .cu includes generate.cpp),
  so they were not recompiled here. The full `strata`/saguaro-qfn rebuild is the manager's (card test 4 below).

## Card tests for the manager (ordered; none run here — no GPU on this host)

1. **QFN, the plan's case**: a ~59K chat returns after a restart with the client leaving the last answer's thinking
   out. Confirm the first turn save after the return is still a delta on the SAME file — the file must carry a
   checkpoint at the last reply's start (its deepest recorded checkpoint) for the rule to follow it; with
   SAGUARO_CKPT_SPREAD off the file carries the deepest + floor, the deepest being the save's prompt-end checkpoint.
   The `turn save (slot N)` line shows most MiB "already in its file" and few "written"; `SAGUARO_TURN_SAVE_VERIFY=1`
   reports no differing chunk. Time the first save against the 686/709 ms baseline.
2. **QFN, the refusal**: an agent helper sharing the file's opening (a truly other conversation) — confirm it now gets
   a file of its own (its first turn save is a whole capture on a new file), A's file is byte for byte as before, and
   A comes back whole. (Before this branch the helper took A's file over — f352499b99's trade.)
3. **Model host, the tail-gone return and the second chat**: a chat returns, rolls back to its reply-start checkpoint
   and goes on — the first save is a delta on the same file (`[host] conv: ... saved: X of Y MB` with X small,
   SAGUARO_TURN_SAVE_VERIFY reports no differing piece). Then a second chat opened from the first's file (a different
   hint, with `point_every` on or off) — confirm it forks: its save goes to a new file, the first chat's file is
   untouched, and the first chat comes back whole.
4. **The builds**: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch), the top-level build carrying the
   host_loop change, the integration's one 668/757-file HIP sweep, then the 1.4.0 card soak.

## Open questions (for the manager)

- **The host's file records its checkpoint coarsely.** `file_ckpt` (store.cpp:1191, 15447e3f7d "the last end stands
  for the checkpoint") writes the deepest POINT within 1024 of the last read's ckpt as the file's checkpoint: for a
  record whose last turns are short (< 1024 tokens), the file's `ckpt_tokens` — and so `record_followable`'s
  threshold — sits below the true last reply's start by up to that window, and a chat diverging inside the window is
  allowed to write on. The rule is as tight as the file's record allows; tightening it would need the file to carry
  the exact reply-start position (a format change). The host's own match/restore semantics carry the same window (a
  tail-gone chat on such a record restores to the point, not the exact reply start) — pre-existing, not changed here.
  The QFN side's like window existed after all — this line was wrong, corrected in return-save3-144 (F1): a file saved
  from a pin=N conversation records the pin as its deepest checkpoint (session_deepest_checkpoint's pin rule,
  conversation_file.cpp:1418-1439), the follow rule read that as the reply's start, and a chat sharing only the pinned
  opening could take the file over - the cut is indistinguishable from an ordinary recorded pair at read time.  The
  fix: the appending file records the true reply start in its header's own figure place (reserved[0]), and both
  session_file_followable and the writer's extension gates read the figure; a file without it (v1/v2, or a v3 written
  before the fix) is not followed on a part taken.
- **The fork-failure course changed.** The old "no room for one: the history gives way" (continue in the record,
  write on its file) is now "reads anew" (`take_over`/`create`; the prompt read from 0) — the only course left that
  keeps the record's file untouched. Under sustained memory pressure a not-followable chat now holds and retries like
  any new chat instead of taking the record over. A behaviour change the rule requires; flagged.
- **The record's own chat stepping back now forks on the host** (and is not followed in QFN) — the plan's "a step
  back of two turns -> as the rule says". The old record stays in the store with its state whole; the chat's later
  requests match its own copy (the deeper reuse), and the old file leaves by the LRU like any file. The manager may
  want to weigh the extra file per step back against the untouched original.
- **No dedicated switch for the rule** (the standing tension with ref/RULES.md:7, routed with the c648f3bfb1
  precedent in the return-save-144 report — the manager's call). The rule sits under the existing SAGUARO_TURN_SAVE
  gate on the QFN side and the host's append/save path on the host side; SAGUARO_TURN_SAVE_VERIFY remains the
  measurement knob. Say the word and it goes behind its own OFF-until-measured switch with a load line.
- **The REPORT-commit pattern** (RULES 12-28 "REPORT files are never committed into the branch's tree" vs the plan
  naming this REPORT a deliverable): committed with -f past the repo's local exclude, per the branch's precedent
  (2245065358, 3c06a1c2b8) — the routing is the manager's, as the return-save-144 review left it.