# REVIEW-RESULT-return-save2-144

Verdict: FIX-FIRST

The diff `0088fbadb79473ec2b4dc804e0ce496a74635ec9..HEAD` (four commits: 9544fb0034 the QFN rule, 99edd90134 the
model host, 66257d3b9b the QFN tests, a26e666464 the comments; 792c88fd01 the REPORT) read against
PLAN-return-save2-144.md and REPORT-return-save2-144.md. The plan's four numbered items and its REPORT are all
done on commits, the host's hole is shown and closed with tests, both engines' four cases are pinned, and every
build and test check I ran here is clean (below). The FIX-FIRST ground is one correctness hole the plan's own
words forbid and the REPORT says does not exist: **a session file written from a conversation with a pinned
prefix (pin=N) records the pin as its deepest checkpoint, not the last reply's start - and the new rule reads
that pin as the reply start, so a chat sharing only the pinned opening still takes the file over** (F1). The
hole is latent (pin=N is unused end to end today) and the branch is strictly safer than its base, but the plan's
absolute - "chat B, opened from chat A's file, would throw A's saved turns away. That must not happen." - is not
met for pin-truncated files, and closing the hole needs a write-side change to the pin rule that an existing test
pins as "unchanged": a scope decision only the manager can make. ./BLOCKED.md names it; the manager decides
before the merge.

## What I verified (file:line)

**The QFN rule (step 1).** session_dir.hpp:130 `session_last_reply_start` (the deepest recorded checkpoint that
is a strict start of the file's live conversation - ids a prefix, pictures the live ones below it, the
`session_peek_start` rule of conversation_file.cpp:1400-1406) and :149 `session_file_followable` (whole taken, or
part taken at least up to that figure; -1/no checkpoint: not followed) are pure inline helpers with no locks,
threads or output. The admission at generate.cpp:10801-10805 adds `&& session_file_followable(*saved.image,
saved.tokens)` to f352499b99's condition; `saved.tokens` is the folder match (session_dir.cpp:951-967: live, then
the file's deepest checkpoint, then floor/starts) and `saved.image->live` the file's whole conversation, so the
helper's `tokens`/`live` pair is the plan's "took / holds" pair. The refusal course is unchanged from before
f352499b99: no `src_file`, `turn_restart` returns on the empty string (generate.cpp:10411), the first capture is
whole on a file of its own.

**Feature OFF (QFN).** The new condition is a pure call; the fields it feeds are consumed only in `turn_restart`,
gated by `turn_save_on` (generate.cpp:10411) - with SAGUARO_TURN_SAVE=0 the path is byte-identical, as the base
review verified.

**The host rule (step 2).** `record_followable` (store.hpp:224-229) is QFN's rule on the record's reply-start
checkpoint `ckpt_tokens` (the prompt-end figure `Store::checkpoint` assigns, store.cpp:1549; no checkpoint: not
followable). The guard (host_loop.cpp:698) fires on any partial, not-followable match - the old hint/point_every
conditions are gone, which is the plan's ask ("the same rule"): a chat with no hint of its own, a `point_every` 0
config, and the record's own chat stepping back are all covered now. The old hole is real and shown end to end by
the new store_test case (1) (store_test.cpp:755-783: the other chat's save lands on A's file, `read_file(a_file)
!= a_first`, the file reads back 625 - the other chat). I re-traced the guard's surroundings: `mt.rec` implies
`rec` non-null at :698 (every path that nulls `rec` also resets `mt`, host_loop.cpp:669-670, 687-689; the
img-keys path returns at :678); the fork-failure course (rec->busy = false, `mt = Match{}`, fall to
take_over/create at :712-718) lands on a NEW empty record - `take_over` builds one with the victim's views and
parks the victim (store.cpp:700-735), `create` a fresh one (:737-748) - so "reads anew" cannot write on the old
record's file; `claim` needs no un-claiming (store.cpp:2079-2086 acts only on a running save). The tail-gone
continuation is unchanged: the match lands on `ckpt_tokens` (store.cpp:339 - a strict prefix of the prompt) and
`record_followable` says yes, so the chat restores and writes on as the P40 case wants (pinned by store_test (3),
:849-857: one delta, "compared, 0 differ", reads back 1825). The whole-taken case never reaches the guard
(`rec->fed.size() > mt.reuse` false). One owner held: the guard runs on the sched thread, `Store::fork` takes no
locks (store.hpp:42-44), no lock/thread/print added anywhere in the diff.

**The tests (step 3) really exercise the change.** turn_save_test: the follow-partial case now pins
`session_file_followable` true on the tail-gone read (turn_save_test.cpp:982-983) and the new `follow-rule` block
pins it false on the same-opening-only (2800 of 3000, :1087), the two-turn step back (:1134) and two chats at once
(:1180), each with the write side end to end - whole save a file of its own, A's file compared byte for byte
(`bytes_of`), A fetched back whole (ids, state, both checkpoints, K/V). store_test: `record_followable` pinned in
all directions on a loaded record (store_test.cpp:796-798: whole/reply-start yes; step back/opening only/nothing/
more-than-there no), the two-chat fork with A byte for byte and A whole after (:786-830), the hole shown (1), the
tail-gone delta with append_verify (3). The diff is additive only - no line of either test removed or weakened
(`git diff` has no `-` lines in the test files), the contributor's cases untouched, 73a17226bb (StrikeDeader) an
ancestor of the base with its authorship intact.

**The comments (step 4).** a26e666464 is comment-only: session_dir.hpp's `follow()` text (:295-303) states the
rule, generate.cpp's TurnHold::follow (:2075-2076), the `src_file` field (:9729-9730), `turn_restart`
(:10404-10406) and the src_file site (:10790-10800) name the admission - the base review's N1 (the two stale
"whole conversation" comments) is fixed.

**Hygiene.** serve/qfn_engine.py and all of serve/ untouched (0 files under serve/ in the diff); no generated
file, no new SAGUARO_* read (check_env_ban rc 0, 3204 reads / 2350 pairs - the report's figure; gen_env_switch_
table --check rc 0); no secrets; no path outside the repo in the code (the REPORT's toolchain paths are the
configure commands' own provenance). D-069 clean: no decision by a card's product name - the P40 mentions are
measurement provenance in comments/report prose, the conditions read no card identity. check_tests_leave_nothing:
rc 0, 16 clean, 0 bad; both test runs left my TMPDIR empty.

## Findings

### F1 - FIX-FIRST ground (blocked on a manager scope decision; ./BLOCKED.md): a pin-truncated file is still taken over - the plan's refused trade remains for pin=N conversations

The rule reads "the start of the file's LAST reply" as the deepest RECORDED checkpoint that is a start of the
file's conversation (session_dir.hpp:130-142, 153). But with SAGUARO_CKPT_SPREAD=0 - the default (conversation_
cache.hpp:90-96; config/names.csv:93 "0 (off)") - a file written from a chain holding a pinned prefix records the
pin ALONE, not the last reply's start: `session_deepest_checkpoint` keeps the deepest PINNED checkpoint (conversation_
file.cpp:1418-1428), `session_floor_checkpoint` returns nullptr (conversation_file.cpp:1430-1439), and
session_checkpoint_indexes adds only the root (conversation_file.cpp:1381-1395) - "a pinned prefix: it alone, no
floor", pinned by conversation_file_test.cpp:455-459 ("the pin rule, unchanged"). The run-time `pinned` mark is
not in the file, so the read-back set ({pin, root}) cannot be told apart from an ordinary file's recorded pair -
the follow-partial case itself is exactly that shape (one checkpoint at the reply's start, live 200 past it,
turn_save_test.cpp:959-962).

The consequence, traced end to end: chat B sharing only the pinned opening matches the file AT THE PIN
(`SessionDir::match`'s `peek.deepest` arm, session_dir.cpp:956; peek_of stamps the pin as the file's deepest at
write, session_dir.cpp:75-77), takes the pin's tokens, and `session_file_followable` says yes (tokens >= at = the
pin) - the admission at generate.cpp:10801-10804 follows it, its first save replaces everything from the pin on:
the pinned conversation's saved turns are thrown away. That is the plan's refused trade - "any conversation that
shares a prefix with a file takes the file over at its next save ... That must not happen" - and the plan's
"When the file does not tell where its last reply starts: not followed" is not honoured: the file does not tell
(the pin sits below the last reply's start; what the save recorded at the last prompt's end was dropped by the pin
rule). pin=N is the engine's shared-document cut for exactly the plan's scenario - "a long document that many
short queries follow ... N queries cost one prefix" (docs/research/SHARED-OPENINGS.md:49-53) - and that doc's
next step is the server resolver that would name it (SHARED-OPENINGS.md:57-59: "The Qwen path is complete in the
engine, unused end to end"; `Service.resolve_prefix` does not exist - I verified, serve/ has no definition). So
the hole is LATENT today: reachable only by a client sending `pin=N` on the wire (the engine parses it,
generate.cpp:14816), not by the server's own flow.

Why this is FIX-FIRST and not a nit: the plan's requirement is absolute and its purpose clause ("so that what is
replaced is the last reply alone") is violated for these files - what is replaced is every turn since the pin;
and the REPORT states the opposite - "The QFN side has no such window (the file records the checkpoint set the
save made)" (REPORT:173) - which is wrong for pin-truncated chains: the recorded set CAN be pin-truncated, and
the pin is not the reply start. The report flags the host's analogous coarseness (the file_ckpt 1024 window,
store.cpp:1191-1198, REPORT:166-172) but misses QFN's, which is sharper - the pin can sit arbitrarily far below
the last reply's start.

Why the coder cannot fix it here (the BLOCKED ground): the truncation is undetectable at read time - {pin, root}
is structurally an ordinary recorded pair, and refusing single/low checkpoints would break the plan's own
tail-gone case (one checkpoint at the reply's start). Enforcing the plan's rule needs the file to record the true
reply start (or the true deepest checkpoint) alongside the pin - a write-side change to the pin rule that
conversation_file_test.cpp:455-459 pins as unchanged, at ~118 MB of read cost per extra checkpoint
(SHARED-OPENINGS.md:11-13) - a design decision, not a review-fixable slip.

Mitigation, for the manager's weigh: against the base (f352499b99 followed ANY partial take) this branch is
strictly safer - the pin case is unchanged from the base, not worsened; against the pre-f352499b99 behaviour the
plan restores ("as before f352499b99"), the pin case is the one not restored. What would unblock: (a) accept the
residual - state it in the branch's docs/REPORT and pin it with a test or comment, to be revisited when the
SHARED-OPENINGS resolver lands and pin=N becomes a live cut; or (b) widen the scope - record the reply-start
figure (or the true deepest) in pin-truncated files too, changing the pin rule and its test, with the RAM cost
booked. Either way the REPORT:173 claim should be corrected.

### F2 - info (routed by the REPORT, as before): the host's guard has no OFF switch (ref/RULES.md:7)

The guard at host_loop.cpp:698 runs unconditionally - there is no switch that restores the old course. The
REPORT's routing (REPORT:182-185) says the rule "sits under the existing SAGUARO_TURN_SAVE gate on the QFN side
and the host's append/save path on the host side"; the QFN half is exact (feature OFF byte-identical,
generate.cpp:10411), the host half is imprecise: `session_append` (app/model_host/host_main.cpp:330) gates the
appending SAVE, not the guard - a not-followable chat forks even with append off, so the guard's behaviour change
is live without any switch. The same standing tension as the base review's N2, routed with the c648f3bfb1
precedent - the manager's call whether an OFF-until-measured switch with a load line is wanted.

### F3 - info (routed by the REPORT): the fork-failure course and the record's own chat stepping back

Both are behaviour changes the rule requires and the REPORT flags honestly (REPORT:174-181): a not-followable
chat with no room for a copy now reads anew (take_over/create) instead of taking the record over, and the
record's own chat stepping back forks (the old guard's hint-mismatch condition is gone - the plan's "a step back
of two turns -> as the rule says"). The old record stays whole in the store; the extra file per step back is the
manager's to weigh. Noted so they stay in view; not defects.

### O1 - observation: the two condition lines have no unit harness

generate.cpp:10801's added condition and host_loop.cpp:698's guard are exercised through the helpers (both
directions, both engines) and the write/fork behaviour at the SessionDir/Store level; the lines themselves have no
unit harness (generate.cpp has none in this repo; the plan names the conv-level store_test, and host_loop_test -
CMakeLists.txt:4024 - is not a plan module, so I did not run it). Consistent with the repo's testing style and
the base review's O1; noted so the card tests' weight is visible.

## Plan conformance

| PLAN item | State |
|---|---|
| 1. QFN: a partly taken file followed only at or past the file's last reply start; the file not telling -> not followed; everything else a file of its own, A untouched | done (9544fb0034; comments a26e666464) for the plan's scenarios - with the hole at F1: pin-truncated files are followed ON THE PIN, where the plan says "not followed"; that is the FIX-FIRST ground, blocked on the manager's scope decision (BLOCKED.md) |
| 2. The model host: does a chat opened from another chat's record/file ever write into that file? Show it with a test; the same rule if it does | done (99edd90134): it did (the old fork's hint/point_every coverage - REPORT:46-54); shown end to end by store_test follow_rule (1) (store_test.cpp:755-783); the same rule applied (record_followable + the guard at host_loop.cpp:698, regardless of hints or point_every) |
| 3. Tests, both engines: thinking gone -> one delta in the same file; the same opening only -> a new file, A byte for byte, A whole after; a step back of two turns -> as the rule says; two chats opened from the same file at once | done (99edd90134 host side, 66257d3b9b QFN side): all four cases on both engines - QFN turn_save_test.cpp:982 (tail-gone), :1087 (opening only), :1134 (step back), :1180 (two chats); host store_test.cpp:849-857 (tail-gone delta), :796-798 + :786-830 (opening only, step back, two chats); both modules pass here (below), nothing weakened |
| 4. generate.cpp's comment and session_dir.hpp's follow() text tell the rule; PR #58's commit and its author stay as they are | done (a26e666464, comment-only; 73a17226bb an ancestor of the base, StrikeDeader's authorship intact, untouched) |
| REPORT-return-save2-144.md | done (792c88fd01): the report, the four card tests and the open questions; committed into the tree against ref/RULES.md 12-28 per the branch's standing pattern (2245065358, 3c06a1c2b8) - the manager's routing, as the base review left it (the report's own last open question) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - the plans/ tree does not exist in
this worktree); ref/RULES.md 1.4.1 + 12-28 and D-069 checked instead - D-069 clean (no decision by a card's
product name; the P40 mentions are measurement provenance), RULES.md:7's switch tension routed (F2), 12-28's
cleanup honoured (both runs left TMPDIR empty; check_tests_leave_nothing rc 0).

## What I ran (CPU only, one at a time; no GPU of any kind - no card test, no engine, no nvidia-smi/rocm-smi; the top-level CUDA configure never saw a card - its native detection found none and I named -DCMAKE_CUDA_ARCHITECTURES=75)

- **turn_save_test** (the plan's QFN module; built via the engines/qfn CMake target with
  SAGUARO_BUILD_CONVERSATION_TESTS=ON, scratch/review-2-144/qfn-test-build, -j6 nice -n 10; TMPDIR inside the
  worktree): **318 checks passed**, rc 0 - the report's figure, the new follow-rule cases among them.
- **store_test** (the plan's host module; built via the top-level CMake target, -j6 nice -n 10): **ok**, rc 0 -
  the report's figure, the follow_rule cases among them (the 625-token hole save, the two forked files, the 1825
  tail-gone read-back in the log).
- **HIP** (the branch's one-time configure reused as-is - scratch/hip-syntax/configure/compile_commands.json, 757
  entries, rocm-7.1-syntax + llama.cpp-3cf03257 at gfx1201; no re-configure, no sweep - the integration runs the
  sweep once): `-fsyntax-only` through the database's own commands (tools/hip_syntax_check.py's entry_command) on
  the branch's changed files that have an entry: **engines/qfn/src/program/generate.cpp rc 0**,
  **runtime/sched/src/host_loop.cpp rc 0** (driver: scratch/review-2-144/hip_changed.py). No HIP part, said:
  session_dir.hpp and store.hpp are headers (inline functions and comments), covered through the two .cpp files
  that include them (generate.cpp:86, host_loop.cpp:22); turn_save_test.cpp and store_test.cpp are CPU-only tests
  with no compile entry in the database.
- **CUDA** (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, only the targets the change touches, -j6 nice
  -n 10): (a) engines/qfn standalone (the branch's scratch/step1/cuda-build configure, sm_75, SAGUARO_ENABLE_CUDA=
  ON, GGML at the 3cf03257 pin): the changed target's changed object `CMakeFiles/strata.dir/src/program/generate.
  cpp.o` removed and rebuilt fresh under the build's own flags: **rc 0, 0 warnings**. (b) The top-level CUDA
  configure (scratch/review-2-144/top-cuda-build, MAYA_ENABLE_CUDA=ON, arch 75) building the changed target
  `saguaro_host` (host_loop.cpp's library, CMakeLists.txt:3925-3930): **rc 0**; host_loop.cpp itself compiled with
  **no warnings**; the two warnings in the log are in untouched files (store.cpp:1441 points_fit's unused
  parameter - last touched by 9576d2f555, pre-existing; engine_server.cpp:52). The change is host .cpp code (a
  condition, a guard and comments - no device code, no new symbol); the .cu kernel objects of strata are unchanged
  and independent. The full saguaro-qfn rebuild and the card's own arch remain card test 4 below - stated, not a
  deferral of anything owed here.
- **check_env_ban.py**: rc 0 (3204 reads, all allowlisted, 2350 pairs - the report's figure). **gen_env_switch_
  table.py --check**: rc 0. **check_tests_leave_nothing.py**: rc 0 (16 clean, 0 bad).
- **tools/review_lint.py**: OK on this file (run before committing).

## Card tests for the manager (ordered; none run here - no GPU on this host; the REPORT's four, restated)

1. **QFN, the plan's case**: a ~59K chat returns after a restart with the client leaving the last answer's
   thinking out. The first turn save after the return is a delta on the SAME file - the file carries a checkpoint
   at the last reply's start (its deepest recorded checkpoint; with SAGUARO_CKPT_SPREAD off the file carries the
   deepest + floor, the deepest being the save's prompt-end checkpoint - see F1 for the pin-truncated exception).
   The `turn save (slot N)` line shows most MiB "already in its file", few "written"; SAGUARO_TURN_SAVE_VERIFY=1
   reports no differing chunk. Time the first save against the 686/709 ms baseline.
2. **QFN, the refusal**: an agent helper sharing the file's opening (a truly other conversation) - it gets a file
   of its own (its first turn save a whole capture on a new file), A's file byte for byte as before, A comes back
   whole. (Before this branch the helper took A's file over - f352499b99's trade.)
3. **Model host, the tail-gone return and the second chat**: a chat returns, rolls back to its reply-start
   checkpoint and goes on - the first save is a delta on the same file (`[host] conv: ... saved: X of Y MB` with X
   small, VERIFY reports no differing piece). Then a second chat opened from the first's file (a different hint,
   point_every on or off) - it forks: its save goes to a new file, the first chat's file untouched, the first chat
   comes back whole.
4. **The builds**: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch), the top-level build carrying
   the host_loop change (the review built `saguaro_host` here, rc 0 - the full integration build remains), the
   integration's one 668/757-file HIP sweep, then the 1.4.0 card soak.

(If the manager takes F1's option (b) - record the reply start in pin-truncated files - a card test for it
follows with that change, not with this one.)

## Review process

Read-only on the code: REVIEW-RESULT.md and BLOCKED.md the only files written and committed (named-path adds
past the exclude, the branch's way); no code edited. Worktree-contained: scratch/review-2-144/ for my driver,
logs, builds and TMPDIR (the branch's own scratch/hip-syntax configure database and scratch/step1/cuda-build
CUDA configure reused as-is); relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; the
plan's test modules run one at a time; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A;
nothing pushed (the manager's job).