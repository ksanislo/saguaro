# REPORT-pr-48-51-review-142 — PR #48 and #51 reviewed, one fault found and fixed

Branch `saguaro/q1-pr-48-51-review-142`, base `saguaro/q1-int-141l` (`10df0eb79d`). CPU-only host: no card was
run, nothing that touches a GPU was started. Steps 1-6 of `PLAN-pr-48-51-review-142.md` carried out; this report
is the deliverable.

## Verdicts

**PR #48 (a new chat of the same agent starts from a saved conversation's system prompt): TAKE WITH OUR FIXES.**
The design is sound and the slot-side and read-side code does what it says: the root (end of the run of leading
system turns, `root_scan`/`leading_run_end`, root_boundary.hpp) is marked on a batch slot's chain
(generate.cpp `slot_grid_settle` and the two admission pushes), kept against the thinning rules, written by
`session_checkpoint_indexes`/`session_save_selected`, offered by the folder's index through `SessionPeek::starts`
and `SessionDir::match`, and bounded on read by `spread_max_checkpoints` 2 -> 3. **But the write side was broken
through the engine's real paths**: every park capture copies a slot's chain with `copy_checkpoints_beating`
(conversation_copy.hpp), which copied `used`/`pinned`/`msg_tail` but not the new `root` — so the captured image
lost the mark and no session file written from it (turn save, spill, park-then-write) ever carried a root
checkpoint. The PR's own tests build images directly and could not see this; the author's measured 19,568-token
reuse could only have come from a slot still holding its chain in RAM, not from a file. Our fix commit
`e839a17593` routes the run-time marks through one helper (`conversation_checkpoint_copy_marks`) used by both
copy sites, with a CPU test. With the fix the PR's headline claim works by construction; the card test below
proves it on a card.

**PR #51 (a returning turn no longer pre-reads the file of what its slot holds): TAKE.** One assignment in
`slot_end` (generate.cpp:17613-17619), verified complete: `slot_end` is the only place a slot's answer ends
(only `sl.active = false` site, generate.cpp:17636; all nine call sites — cancel, nonfinite, normal, stuck-victim
— go through it), the guard `keep && !sl.img && !sl.tainted && o.prompt_cache > 0` mirrors `conv_place`'s
`cached && !img` (admission_parse.hpp:395-403), the snapshot is taken under `live_mu` before the BDONE line, and
a stale or missing snapshot is performance-only by design (`adm_saved`, generate.cpp:20559, still reads a file
that beats the slot inline). No unit test — the author says so; review plus the card test below is the coverage.

## What changed (files)

- Merges (authors' commits kept as they are): `fbfefb3430` merge saguaro/pr-48, `ea42520805` merge saguaro/pr-51.
- Our fix commit `e839a17593`:
  - `engines/qfn/include/saguaro_qfn/core/conversation_cache.hpp` — new `conversation_checkpoint_copy_marks`
    (used/pinned/msg_tail/root in one place); `conversation_checkpoints_split` now uses it.
  - `engines/qfn/src/core/conversation_copy.hpp` — `copy_checkpoint_beating` copies the marks through the helper
    (this is the fault fix: `root` rode the omission).
  - `engines/qfn/src/core/conversation_file_test.cpp` — three checks: a copy carries every run-time mark; a
    fresh checkpoint starts unmarked; a chain produced by a copy still carries the root to the file's rule.

## The fault, with file:line

`copy_checkpoint_beating`, engines/qfn/src/core/conversation_copy.hpp:260-276 (pre-fix): copied
`ids, imgs, gdn, ple, tails, dead, block_pos, rope_level, used, pinned, msg_tail, stage_parts` — **not `root`**.
Reach: `copy_checkpoints_beating` from `conversation_snapshot_save` (conversation_state.cpp:418),
`conversation_snapshot_sources` (:475 — the turn-save and spill captures), `conversation_snapshot_from_capture`
(:526). Writers pick with `session_checkpoint_indexes(s.checkpoints)` (conversation_file.cpp:857,
session_log.cpp:160), which reads the `root` flag — so the flag's loss dropped the root checkpoint from every
file written through those paths, and the folder's index (`SessionPeek::starts`, `SessionDir::match`) could
never offer one. The layer-split copy (conversation_cache.hpp:191) and `clear_marks` (checkpoint.hpp:309) did
carry/clear `root` — the omission was an oversight, not a decision. Fixed in `e839a17593`.

## Cost of PR #48, worked out from the code (plan step: 1, 10, 64 saved chats of one agent)

One checkpoint = its running state (GDN recurrence + PLE history + every QSA layer's indexer tails/dead/
block_pos, `conversation_state_sizes`, "~118 MB at this geometry" — the code's own figures,
conversation_cache.hpp:73-77 and generate.cpp:686's `--prompt-cache` help) + 4 bytes/token of ids (9.7K-19.5K
tokens -> 39-78 KB) + framing. The root's K/V is not extra: the file's K/V buffers already cover the whole
conversation; "about 118 MB before the file's own reuse" = the state, per current file (turn saves rewrite, the
folder's count/age rules drop old files, so the cost is per live file, not per write).

- **Disk**: +~118 MB per saved chat. 1 chat: ~118 MB. 10: ~1.18 GB. 64: ~7.55 GB.
- **RAM**: +~118 MB per batch slot whose chain keeps the root (bounded by `--batch`; the new cost — before, the
  grid rule dropped the root as the chat grew); +~118 MB per parked conversation (bounded by
  `--conversation-cache-slots` and the cache budget — the budget being what it is, fewer entries fit or
  eviction comes earlier); +~118 MB per in-flight file read (preload/fetch/pre-read images are whole).
- **One shared copy would do in principle**: the root state is a deterministic function of the shared token
  prefix (same model geometry, rope level, loop key, and the same engine-wide assumption reuse already rests
  on), so all chats of one agent with the same system prompt share one root state. The PR does not share: each
  file, slot chain and parked image carries its own copy. At 64 chats that is 7.55 GB where one shared copy per
  agent would be ~118 MB. Sharing would need a store keyed by the root ids with lifetime outliving every
  referencing file — a design option, not a defect; noted, not implemented.

## Downgrade: older version meets the new files — cache miss, never an error

The read limit is `session_max_ckpt_count(prompt_cache, max_context)` = `max(prompt_cache,
spread_max_checkpoints)` (env.cpp:142). The PR changed the off-rule bound 2 -> 3, but the default
`--prompt-cache` is 6, so an older version accepts a 3-checkpoint file unless `--prompt-cache` is 1-2 — the
PR's claim holds only in that window (worth a note, not a code change). When refused:
`conversation_file.cpp:950` / `session_log.cpp:963` fail the read ("more checkpoints or K/V layers than this
engine's limit"), `SessionDir` treats a non-memory failure as "unreadable" and drops the entry — deleting the
file (session_dir.cpp:1447-1448) — and the request proceeds with no reuse: a cache miss, never a client error
(the explicit SESSION restore command's `SERR` line is that command's own channel, reached only if someone
restores that file by hand). A new version reads old 2-checkpoint files unchanged (`starts` stays empty for
them). The `session_log_peek` path has no count limit (pre-existing); an old version's peek may match the root
as "floor" and then fail the whole read — same miss-and-delete outcome.

## Review findings beyond the fault (no code change)

- **Threads**: `SessionPeek::starts` is filled at peek time and read in `match()` under the folder's lock;
  PR #51's snapshot is under `live_mu`; `sl.ids` is copied on the step thread only. No race found.
- **One shared way for one and many chats**: the `root` flag mechanism is batch-only. The solo path's root is
  the pre-existing #26 retention (`root_length`, conv_cache.hpp) — `checkpoint_at` (generate.cpp:12678) never
  sets the flag, so a solo conversation's file carries no root either (pre-existing; the solo path is unaffected
  by this PR, and its RAM-side root retention still works). The batch path re-marks the root at every admission
  (`slot_grid_settle`, "a restored one is marked again here"), so restored chains and solo->slot hand-offs are
  covered.
- **`session_file_peek` adds deepest/floor lengths to `starts` too** (the log and `peek_of` paths skip them):
  harmless — `match()`'s early `conversation_prefix` checks subsume them, and a prompt that does not share the
  full prefix fails both checks identically.
- **`drop_superseded` keeps root-sharing conversations** (conversation_cache.hpp:629-630): a new chat that only
  shares the system prompt does not supersede its sibling's parked entry. Correct.
- **Mac**: the changed sources are the shared host sources the Metal archive compiles under `metal_compat`
  (backend_metal.cmake's `strata_metal_host`; metal_compat/cuda_runtime.h). Our fix is plain C++ with no
  include change; not buildable here (no Mac toolchain) — noted for the manager.
- `conversation_copy_fail_quiet_test.cpp` has no CMake target (pre-existing, untouched).

## Tests run (CPU-only, one at a time) and results

Built in `scratch/build-cpu` (`-DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, CUDA/HIP off), `nice -n 10 -j 12`.
All pass at HEAD (with our fix); counts in parentheses are after the fix — conversation_file_test gained 3:

| test | result |
|---|---|
| conversation_file_test | 293 checks passed (290 pre-fix) |
| session_dir_test | 241 checks passed |
| session_log_test | 86 checks passed |
| conversation_cache_test | 4864 checks passed |
| conversation_split_failure_test | 8/12/16 allocation-failure cases preserved (stages 1-3) |
| session_save_reclaim_test | 132 checks passed |
| loop_adapter_test | 344 checks, 0 failed |
| conversation_host_copy_test | 15 checks passed |
| root_boundary_test | 17 checks OK |
| root_batch_test | 20 checks OK |
| slot_grid_test | 36 checks OK |
| conv_cache_test | PASS |
| park_policy_test | 84 checks passed |

**The change taken out, its tests fail** (plan step 3), demonstrated and restored:
- all seven changed non-test files reverted to `10df0eb79d`: the PR's tests do not compile
  (`ConversationCheckpoint has no member named 'root'`, conversation_file_test.cpp:426/430/431);
- PR headers kept, the PR's session_dir.cpp hunks reverse-applied: `FAIL: the root is found in a file as
  written` (exit 1 — the test exits at the first failure);
- base conversation_file.cpp behaviours: `FAIL: the root is a third`;
- our fix: `o.root` removed from the helper: `FAIL: a copy carries every run-time mark` (teeth confirmed).

PR #51 has no unit test (the author's own statement); nothing in the CPU suite covers `slot_end` — its
verification is the review above plus the card test below.

## HIP and CUDA (steps 4)

- **HIP**: configured once with the tool's own `prepare`/`run_configure` (`scratch/hip_configure_only.py`,
  `--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`);
  the 668-file sweep was stopped and left to the integration run. `-fsyntax-only` with the database's own
  commands, after the fix, on every changed source that has an entry — conversation_file.cpp, session_dir.cpp,
  session_log.cpp, conversation_state.cpp, conversation_snapshot.cpp, generate.cpp: **all exit 0**. The changed
  headers (conversation_cache.hpp, conversation_file.hpp, checkpoint.hpp) have no entries of their own — they
  are covered by those translation units. The changed test files (conversation_file_test.cpp,
  session_dir_test.cpp) have **no HIP part and need no HIP check** (the HIP configure is tests-off).
- **CUDA**: `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=75`, only the
  objects of the changed TUs (strata_engine: conversation_file/session_dir/session_log/conversation_state/
  conversation_snapshot; strata: generate), `-j 4` (<= 6): **0 errors**, before and after the fix. The full
  fat-binary build was left to the manager (below).

## Card tests for the unmeasured claims (step 6) — for the manager, with pass rules

Not run here: no card, no engine start (RULES.md). Claims and the test that would prove each:

1. **PR #48's headline (after our fix): a new chat reads on from the saved root.**
   Setup: QFN as the author ran it — 2x Tesla P40 (and, per RULES.md, once on 1x RX 9070 XT), Qwen4-35B-A3B
   UD-Q6_K, `--batch 4`, `--kv-resident 32768`, elastic slots, picture encoder, session dir on,
   `SAGUARO_CKPT_SPREAD` off, `--prompt-cache 6`. Chat A: 19.5K-token system prompt, four turns; let its turn
   save land (folder log line); give A's slot back; start chat B with the same system prompt and a different
   continuation.
   **Pass rule**: B's admission shows reused >= the shared system prefix (author's figure: 19,568) and
   first-token time <= 2x the author's 2.8 s (v1.4.0 baseline on the same machine: 13.5 s; reused = 0 fails);
   A's session file carries the third checkpoint (folder file size ~118 MiB larger than the same conversation
   saved by v1.4.0, or the engine's peek shows three); the author's picture regressions (48/48 earlier-picture
   questions, 18/18 picture checks) still hold on the same build.
2. **PR #48's downgrade sentence.** Same folder, `--prompt-cache 2`, `SAGUARO_CKPT_SPREAD` off, v1.4.0 engine.
   **Pass rule**: v1.4.0 logs `read failed: ... unreadable` for the 3-checkpoint file, deletes it, and the chat
   proceeds with no reuse — a cache miss; no `SERR` reaches a client, no crash, and with `--prompt-cache 6`
   (default) v1.4.0 reads the file fine (three checkpoints accepted).
3. **PR #48's cost sentence.** Scripted N = 1, 10, 64 saved chats of one agent, session dir on; folder disk
   usage and the engine's `parked=` RAM line before/after each save.
   **Pass rule**: disk delta ~118 MiB per file (+/- 10%, plus 4 B/token of ids); ~118 MiB more resident per
   holding slot chain and per parked entry; no OOM and no admission refusal at 64 chats within the configured
   free-RAM floor.
4. **PR #51's zero-file-read claim.** 41K-token text chat, `SAGUARO_TURN_SAVE_DELAY_S` set so the turn save
   lands between turns (author: 135 s between turns), session dir on, folder read stats logged.
   **Pass rule**: every returning turn after the first logs `session dir: no pre-read: a slot holds N tokens of
   this request` and the folder's read counter adds 0 files/0 MB for that turn (v1.4.0: 735 MB + 946 MB); the
   answer is bit-identical to the same run on v1.4.0; time-to-answer within noise. Then the same with a STOP
   mid-decode (cancel end) and a nonfinite end before the returning request: the request still gets its file
   when it beats the slot (`adm_saved` reads inline) — a wrong skip may cost overlap, never tokens.

## GPU tests left to the manager (not run here)

- `conversation_snapshot_test`, `conversation_validation_test` (GPU-gated targets, skip-77) — the capture and
  restore units closest to our fix; `conversation_copy_streams_test` (links the GPU runtime).
- The full 668-file HIP sweep (`tools/hip_syntax_check.py`) — integration runs it once.
- The full CUDA fat-binary build of `strata`/`strata_engine` (we compiled only the six changed TUs).
- The four card tests above, on the RULES.md targets (4x/2x T4, 1x P40, 1x RX 9070 XT).

## Open questions

- The author's 19,568-token measurement predates our fix and, on this branch, could only have come from a slot
  still holding its chain in RAM. Whether the file side ever fired on their build ("we built this and our other
  changes together") needs their other changes or card test 1 — it does not block the merge: with our fix the
  file side works by construction.
- The PR's downgrade sentence is true only for `--prompt-cache` 1-2 (default 6 accepts the third checkpoint);
  decide whether README/CHANGELOG should say so.
- One shared root copy per agent (7.55 GB -> ~118 MB at 64 chats) is not implemented — a design option for a
  later plan, not a defect of this one.