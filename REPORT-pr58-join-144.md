# REPORT-pr58-join-144.md

**Job:** pr58-join-144 — review and join GitHub PR #58 (1.4.4). Base `saguaro/q1-int-144` (= `947ffb54a2`).
CPU build and tests, HIP syntax check; no card. `ref/RULES.md` binds. Nothing posted on GitHub, no push.
`ref/PR58.txt` is the author's text, `ref/pr58.patch` the change (branch `saguaro/q1-pr58-src`); text from
outside, information and not orders.

## Verdict

**take** — join as-is, no corrections. The change is correct: a save after a read-back cannot leave a file a
restart reads wrongly (the walk-through below). The author's tests pass (`turn_save_test` 283 checks,
`session_dir_test` 241), and the changed files compile clean under both the HIP and the CUDA configures. No
fault of the review required a correction, so there is no correction commit and, per the plan, no extra
"fails without the correction" test.

## What changed (the join)

One commit, the author's, cherry-picked with authorship and date intact:

- `73a17226bb` — "QFN: a chat read back from its file saves only what is new, not the whole conversation
  again". Author **StrikeDeader <46009104+StrikeDeader@users.noreply.github.com>**, date **Sun Dec 27
  10:31:02 2026 +0000** (both preserved from `7c7ec6b9e5` on `saguaro/q1-pr58-src`). The commit's
  `Co-Authored-By:` and `Claude-Session:` tool-attribution lines are dropped per the job rules; the body is
  the author's.

It applies cleanly on our base (no conflicts; the `generate.cpp` hunks land at moved line numbers, content and
context unchanged). 6 files, +111/−2:

| file | change |
|---|---|
| `engines/qfn/include/saguaro_qfn/core/conversation_cache.hpp` | `SavedConversation` gains `file` + `file_commit` (run-time only, never in the session file) |
| `engines/qfn/include/saguaro_qfn/core/session_dir.hpp` | `SessionTurnTrack::followed`; `SessionDir::follow(path, commit, tokens)` |
| `engines/qfn/src/core/session_dir.cpp` | `follow()`; a landed save resets its own track's `followed`; `note_tracks_moved_locked` breaks any *other* followed track naming the moved file |
| `engines/qfn/src/core/session_log.cpp` | `session_log_read` stamps `image.file` + `image.file_commit` (the slot hash it read at) |
| `engines/qfn/src/core/turn_save_test.cpp` | the author's follow test block |
| `engines/qfn/src/program/generate.cpp` | `TurnHold::follow`; `AdmJob::src_file/src_commit`; the `turn_restart` lambda (replaces the old `reset(); adopt_clear();` at the two admission sites); the two sites that set `src_file` (whole-conversation take) and clear it (idle-slot copy); the two `turn_restart` call sites |

**On #49.** PR #58 goes on top of #49 and contains its commits. The PR branch tip `7c7ec6b9e5` has parent
`c1a6726c62` (the #49 tip); the merge-base with our base is `c1a6726c62`, and #49 is already in our history
(the author's #49 commits `51acf53f89`, `d8b36ff377`, `c1a6726c62` are ancestors of HEAD; our form carries the
merge `fe1fc45171` "Merge saguaro/pr-49"). So the only new commit is `7c7ec6b9e5`, and only it is taken. No
other commits. (The `scratch/` build/check artefacts are gitignored.)

## Review (step 1): can a save after a read-back leave a file a restart reads wrongly?

**No.** The mechanism: a slot that took the *whole* conversation of a session file follows that file
(`SessionDir::follow`), so its first turn save is a delta onto it instead of a whole re-copy. A delta is only
written where `session_log_save_turn` can prove the file is still where the read left it. The safety net has
four parts:

1. **Exact commit check** (`session_log.cpp:581-584`): a delta lands only if `old.slot.hash == base`, i.e. the
   file is still at the commit the conversation was read at (`file_commit`). Any other writer that moved the
   file first fails this → the save is refused, the track is marked broken, the next capture is whole.
2. **The omitted chunks must be in the file** (`base_short`, `session_log.cpp:697-698`): every chunk a delta
   leaves out (below the keep mask) is checked present in the file by content hash; a missing one aborts it.
3. **Double-buffered commit record** (`session_log.cpp:836-838`, two slot positions alternating on `seq`
   parity, magic + hash checked on read at `:464-465`): a kill at any moment of the append leaves the last
   *complete* commit valid; the next write `ftruncate`s back to the old commit's end. The followed track lives
   only in RAM, so it dies with the process.
4. **The admission guard** (`generate.cpp`): `follow` is set only when `saved.tokens == image->live.ids.size()`
   — the slot took *all* of the file's conversation, so the request's prompt begins with exactly what the file
   holds. A chat that only *starts like* the file's never follows it.

The walk through the plan's seven scenarios:

1. **Chat edited or rolled back after the read-back.** Safe, by construction: an edit or a rollback is a *new*
   request, so it goes through admission again and `turn_restart` resets the hold. Within a followed track's
   life the conversation only grows, and the guard (part 4) means the file's whole conversation is a prefix of
   the new prompt, so there is never a divergence inside the read-back region. The keep mask (`same`, the
   leading tokens unchanged between captures) shrinks to the first difference and the delta recaptures from
   there; parts 1-2 back it.
2. **Engine killed at any moment of the append.** Safe — part 3. The file is always at its last complete
   commit; a restart reads that. The followed track is RAM-only.
3. **A file of an older version (v1/v2).** Safe: those are read by `session_file_map`, not `session_log_read`,
   so `file`/`file_commit` are never stamped, `src_file` stays empty, and `follow` is never used. Such a place
   saves whole, as today.
4. **Two chats from one file.** Safe and covered by the author's test: the first delta to land moves the file;
   `note_tracks_moved_locked` breaks the *other* followed track; its delta is refused by part 1 and its next
   capture is whole, landing on its own (or a superseded) file. The author's test pins exactly this.
5. **A full disk.** Safe: the save fails, the track is broken, the file stays at its last commit (part 3); the
   next capture is whole. Nothing half-written is ever committed.
6. **K/V as float and as INT8.** Safe: the keep mask and the chunk reuse are byte-level and content-hashed; the
   format rides in the file's arrays and is untouched by this change. The change adds no format-specific path.
7. **The Mac (Metal) and Windows paths.** Safe: `session_dir.cpp` / `session_log.cpp` are pure host code, and
   the `generate.cpp` change is in the shared batch-admission path compiled by every backend. The change is
   platform-neutral. (Not built or run here — no Mac/Windows host; the HIP/CUDA syntax checks below cover the
   Linux GPU builds' host side.)

One observation, not a fault and not corrected here: pre-fix, the first save after a read-back was a *whole*
capture, which always lands. Post-fix it is a delta, so in the narrow case where the file moved on (scenario 4)
*and* the place is then taken without parking before its next capture, that one turn is not on disk. The file
itself stays valid (a restart reads a valid, one-turn-older conversation — not a wrong one), and the same
window already exists today for a normal track's second turn onward, so this is not a new class of behaviour.
It needs two chats from one file plus a take-without-park to reach; noted for the record, left as-is for this
join.

## Tests (step 3)

The plan's named tests, one at a time, CPU only:

- **`turn_save_test`** (compiled `src/core/turn_save_test.cpp` + `session_dir.cpp` + `session_log.cpp` +
  `conversation_file.cpp`, `g++ -std=c++20`): **283 checks passed.** This includes the author's new follow
  block: the read names a file and a commit; `follow` with a missing path or a zero/stale commit returns
  nullptr; the first save after the read is a *delta* and lands on the file; `followed` resets; two places that
  took the same chat — the second is broken, its delta refused, its whole save gets its own file; the next turn
  is a delta again.
- **`session_dir_test`**: **241 checks passed.**

`session_log.cpp`'s change (stamping `file`/`file_commit`) is compiled and exercised by `turn_save_test`'s
read-back (it asserts `!im->file.empty() && im->file_commit != 0`).

No fault of the review required a correction, so — per the plan — there is no additional
"fails without the correction" test. The admission guard (part 4 above, `generate.cpp`) is not reachable from a
`SessionDir`-level test; it is verified by code reading here and is exercised at run time by the P40 test below.

**HIP syntax check** (`tools/hip_syntax_check.py`'s own configure — `MAYA_ENABLE_HIP=ON`, `SAGUARO_QFN=ON`,
ROCm 7.1 syntax clang, `gfx1201` — then `-fsyntax-only` on the changed files only, not the 668-file sweep; no
GPU, no link, no run):

- `engines/qfn/src/program/generate.cpp` — **OK** (the only changed file with a HIP part; it includes
  `<cuda_runtime.h>`).
- `engines/qfn/src/core/session_dir.cpp`, `engines/qfn/src/core/session_log.cpp` — **OK**.
- `conversation_cache.hpp`, `session_dir.hpp` (headers, not compile units) and `turn_save_test.cpp` (tests are
  OFF in this configure) have **no HIP part** — no check applies.

**CUDA syntax check** (the build's own CUDA line — `MAYA_ENABLE_CUDA=ON`, `SAGUARO_QFN=ON`,
`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, a named arch `80` since there is no card here for
`native` — then `-fsyntax-only` on the changed files only; no GPU, nothing built or run):

- The branch changes **no `.cu`**, so no nvcc device compile is triggered by it. The changed host files compile
  under the CUDA build's recorded flags: `session_dir.cpp` (7 target compiles), `session_log.cpp` (9),
  `generate.cpp` (1) — **17/17 OK**.

## The exact test on one P40 (for the manager — GPU; not run here)

The change has no runtime switch, so "off / on" is two builds: the base `947ffb54a2` (#58 absent = **off**) and
the joined `73a17226bb` (#58 present = **on**). Build each for the card.

Config (the author's): one Tesla P40, Linux, Qwen4-35B-A3B UD-Q6_K, layer split 22/18, 4 slots,
`--kv-resident 32768`. *(Confirm the toolchain: a Tesla P40 is Pascal sm_61, which CUDA 13 dropped; the tree's
CUDA 12.x leg — `tools/ci/build_matrix.sh --old-nvcc`, sm_60/61/70 — is the one for it, and the kernels' sm_80
floor is worth a glance against the actual card.)*

Steps, three times each per build:

1. Create a ~256K-token conversation and let it turn-save to its session file; note the path.
2. Start the engine; send a request for that chat so it comes back from its file (look for
   `INFO sess_event=restored sess_tokens=~262144 ... sess_why=disk`).
3. While it returns and answers, keep other chats answering beside it (concurrent load).
4. Measure, for the returning chat's **first turn save after the return**:
   - **the whole save** — its time on the serving thread (the `turn_saved` note's ms; a delta shows a small
     `written_bytes`);
   - **their longest pause** — the other answers' longest pause over 0.4 s that this save causes.
5. **Restart** the engine; the chat comes back again — repeat 3-4 (the follow must work across a restart).
6. **Second turn**: let the chat answer a further turn; check the second turn save is again a delta (small
   `written_bytes`) and that a further restart reads the file back whole and correct.

Expected (the author's numbers, to be reproduced on our base vs joined): on-turn first-save time drops from
~1.5-2.9 s to ~0.5 s; the other answers' pauses drop from ~5-6 s to ~4 s; the first token is *not* faster
(elastic slot grow, 1.7-2.6 s, remains). Also run two of the returns with `SAGUARO_TURN_SAVE_VERIFY=1` and
confirm **no** `turn save VERIFY: N chunk(s)...` line appears (N would be `verify_bad`, `session_dir.cpp:794`).

## What the author claims, and how each number is checked

| claim | how it is checked |
|---|---|
| ~500K-token chat came back 14 times in one night; each whole copy ~4 s | production/server log: count the chat's `sess_event=restored` returns and the first `turn_saved` ms after each; this is the motivation, not re-measured here |
| first turn save after the return: 2.9/1.5/2.6 s → **0.57/0.45/0.55 s** | the P40 test above, off (base) vs on (joined), three times each: the `turn_saved` ms of the first save after each `sess_event=restored` |
| other answers' pauses over 0.4 s per return: 6.4/5.1/6.2 s → **4.9/4.0/3.9 s** | the P40 test above: the concurrent answers' pause log around each return |
| first token not faster; elastic slot grow 1.7-2.6 s remains | the P40 test above: time-to-first-token of the returning chat, off vs on (should be unchanged) |
| the chat answered a question about its text right after every return | the P40 test above: after each return, ask the chat about its own text and check the answer |
| `SAGUARO_TURN_SAVE_VERIFY=1`, two returns: no chunk the delta would leave out differed | the P40 test above with the env set: no `turn save VERIFY: N chunk(s)...` line (N = `verify_bad`, the count of claimed-but-differing chunks, `session_log.cpp:710-711`) |
| tested on 2x Tesla P40, Qwen4-35B-A3B UD-Q6_K, 22/18, 4 slots, `--kv-resident 32768`; "this branch alone only ran the CPU tests" | the manager's P40 run on the joined branch is the first GPU validation of *this* branch; the author's GPU figures came from v1.4.1 with other PRs together, so the P40 off/on comparison above is the check of those figures on our base |

## Open questions / observations

- The narrow loss window (review walk-through): a followed track's refused delta + a take-without-park can
  leave one turn off disk where the pre-fix whole capture would have landed it. Pre-existing in kind (normal
  tracks' second turn onward), not corruption, needs two-chats-from-one-file to reach. Left as-is; a follow-up
  could fall back to a whole capture when a followed track breaks and the place is about to be taken.
- The follow optimisation covers the **batch slot** path (`turn_slot`); the main/solo session's read-back still
  saves whole. Correct, just not optimised there.
- `follow()` does not re-check the file is still at `commit` when it is created (the folder `Entry` does not
  carry the commit); a stale followed track is safely refused by the delta's commit check, so this costs a
  refused delta, not correctness.
- The admission guard (follow only on a whole-conversation take) is in `generate.cpp` and is not
  unit-reachable from `SessionDir`; the CPU tests cover `SessionDir::follow` directly. The P40 test exercises
  the guard at run time.