# REPORT-pr-49-review-142: PR-49 "turns close together no longer copy the whole conversation every other turn"

Verdict: **TAKE** (author's three commits kept exactly as they are, merge commit on top;
our own commits on top add tests only - no code change to the PR was needed).
Base `saguaro/q1-int-141l` (9cb6cab422); merged `saguaro/pr-49` (c1a6726c62) with
`git merge --no-ff`, clean, 7 files (197 insertions, 16 deletions). No GPU run anywhere:
CPU tests, HIP `-fsyntax-only` on the two changed TUs, CUDA object compiles only.

## The fault, shown before the merge

`engines/qfn/src/program/generate.cpp:11978-11996` (pre-merge): the keep mask is capped at the
*landed* save, then extended by ids equality against the last **capture** (`h.ids`), and
`dirty` is reset to `INT64_MAX` after every capture (generate.cpp:12037). After a dropped
write-behind turn, `dirty` and `h.ids` describe the dropped capture, not the file, so a rewrite
below the landed save is not captured again: the file keeps the dropped reply's K/V under the new
tokens. Reproduction committed first (c44d32e2e7) in `engines/qfn/src/core/turn_save_test.cpp`:
first turn 3000 tokens lands; turn rewrites from 2000 to 3400, its delta is dropped by
`cancel_turn(..., only_deltas=true)`; next turn only appends to 3800. The pre-merge rule keeps
3000 (ids of the dropped capture match) and the file read-back differs from the live state.
Against the pre-merge tree the test fails at exactly that check; with the PR it passes
(keep = 2000, from `TurnBases::same_as(written_seq)`).

## What the PR does (reviewed as a stranger)

- `engines/qfn/include/saguaro_qfn/program/turn_bases.hpp` (new, header-only CPU): per-capture
  `same` = leading positions still as that capture left them; `wrote(at)` lowers every capture;
  `settle(seq)` drops older captures. `TurnHold::begin` now records `bases.wrote(at)`
  (generate.cpp:11758), `forget` clears it, and after each successful capture
  `settle(written_seq)` + `captured(seq, tokens)` (generate.cpp:12043-12044).
- Gapped captures (generate.cpp:11988-11999) base on the landed capture (`written_seq`) or, when
  nothing landed, on `SessionDir::whole_on_its_way` (a queued/writing whole capture, which FIFO
  writes before the deltas that continue it); `lim` is capped at `min(landed, stands)` / `stands`.
  `stands < 0` falls back to a whole capture. One path serves main and batch slots (one
  `TurnHold` per place, one `turn_capture`); no backend split - the logic is host-side, above
  CUDA/HIP/Metal, and touches no kernel, no `.cu`/`.hip` file, no saved-file format (old files
  read unchanged; `SessionTurnTrack` gains only in-memory atomics).
- `engines/qfn/src/core/session_dir.{hpp,cpp}`: drops now record `gap(seq)` (newest dropped
  seq); a successful write closes the gap only when `dropped_seq <= j.seq`
  (session_dir.cpp:778), so a save landing before a later dropped one keeps the gap open.
  `whole_on_its_way` reads the taken job (`turn_taken_`, c1a6726c62) plus the queue, under `mu_`.
- Threads/failure: `TurnBases`/`dirty`/`ids` are serve-thread only; track state is atomic;
  `whole_on_its_way` locks `mu_`. A refused capture (min tokens / budget) records a gap and the
  next capture re-bases; a failed/skipped write sets `broken` and the next capture goes whole
  (pre-existing guard, untouched). A capture that fails before `captured()` is not recorded.

## Second ways into the same fault - looked for, not closed by the PR

- **Parked chat**: `park_body` calls `reset_parked()` (`cancel_turn` all + `forget`), which
  clears the hold (and, merged, `TurnBases`); the park's image supersedes the queued saves.
  The spill path (`write_now`) writes a new file and leaves the hold, but the queued delta still
  lands on the old log file first (writer prioritises `turn_jobs_`). Not a second entry.
- **Slot change**: `reset()` lands queued saves (`land_turn`) then forgets; `other_conv` /
  `src_copy` / `yarn_mv` / `resume <= 0` all call `reset()` + `adopt_clear()`
  (generate.cpp:20317, 21005, 21747, 22464). No keep-mask reuse across conversations.
- **Picture chat**: `turn_capture`'s keep mask is ids-only, but admission decides continuation
  on tokens **and** picture keys (`slot_ids_continue` + `own_pics`, generate.cpp:20952;
  `slot_leaves_conversation` -> `other_conv` -> `reset`). A replaced picture is another
  conversation before any `begin()`. Guarded elsewhere; the PR neither fixes nor worsens it.
- **The file's own check**: `save_core`'s on-base/commit check (session_log.cpp:583) passes
  because kept chunks *are* in the file at that commit - just stale. `SAGUARO_TURN_SAVE_VERIFY`
  only counts `verify_bad` (session_log.cpp:710-711); it never refuses, but with verify on the
  capture copies everything (`from=0`), so the file is corrected. The fix belongs at capture,
  where the PR puts it.

No corrupting fault was found in the PR's own logic after tracing drop/land ordering
(FIFO writer, `dropped_seq` monotonicity, `settle` keeping the base entry, `captured` after
`++h.seq`). One test gap: c1a6726c62's "writer waits with" claim was only tested queued.
Our commit 25e9bd3eff pins it with the `write_block` stall (270 checks, passes).

## Tests run (CPU only, one at a time)

Merged tree, `scratch/build` (qfn standalone, `SAGUARO_BUILD_CONVERSATION_TESTS=ON`):

- `turn_bases_test`: 7 checks - pass
- `turn_save_test`: 270 checks - pass (includes PR's waiting-whole + counted/uncounted blocks,
  our pr49 repro on the merged rule, and the writing-whole case)
- `session_dir_test`: 236 checks - pass
- `session_log_test`: 86 checks - pass
- `session_log_hash_test`: 20 checks - pass
- `park_release_test`: 25 checks - pass
- `idle_host_ram_test`: OK - pass
- `stop_save_backlog_test`: 626 checks - pass
- `write_pacer_test`: 69 checks - pass

Change taken out: base tree (`git archive HEAD^1`, `scratch/base-src`) `turn_save_test`
fails at "pr49 repro: the file holds the rewritten turn's K/V..."; `turn_bases_test` does not
exist there. HIP: configured once with `tools/hip_syntax_check.py`'s own configure
(`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
--arch gfx1201`), then `-fsyntax-only` via `compile_commands.json` for only the two changed TUs
of 673: `engines/qfn/src/core/session_dir.cpp` OK, `engines/qfn/src/program/generate.cpp` OK
(full sweep not run, per plan). `turn_bases.hpp` is exercised through `generate.cpp`; the two
new/changed test files are CPU-only targets, no HIP part. CUDA: configured with
`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DSAGUARO_ENABLE_CUDA=ON`; compiled the
exact changed objects only (at most 6 jobs): `strata.dir/src/program/generate.cpp.o` and
`strata_engine.dir/src/core/session_dir.cpp.o` - both OK. Full `strata` link not attempted
(it would build every kernel; nothing in the PR touches kernel code).

## Unmeasured claims - card tests for the manager (pass rules)

1. **Close turns stop re-copying whole** (PR-49.md:14): Qwen4-35B UD-Q6_K, 4 slots,
   `--kv-resident 32768`, `SAGUARO_TURN_SAVE_DELAY_S=120`, ~200K-token chat, 11 turns < 120 s
   apart. Pass: `turn_saved` log shows exactly one whole capture, then 10 deltas; each delta
   writes < 1/4 of the whole's bytes; no turn-save capture on the serve thread > 1 s.
2. **A dropped rewrite reaches the file on a real engine** (PR-49.md:16 - author could not show
   this in an answer): re-render a reply from mid-conversation, append one turn, kill and
   restart, resume from the file (`SAGUARO_KV_VERIFY=1` + `SAGUARO_TURN_SAVE_VERIFY=1`).
   Pass: restored state prints "equal to what was saved" (running state and whole pages) and
   the resumed answer matches the live run; `turn_save_test`'s file-level counted case is the
   CPU shadow, not a substitute.
3. **Picture chats after a dropped turn** (PR-49.md:20): two pictures with identical placeholder
   tokens, drop the first picture's turn save, then follow up with the second. Pass: the second
   picture's follow-up reuses 0 tokens from the first's file (fetch by image key only) and the
   48 picture questions / 18 picture checks stay right.

## Open questions

- `whole_on_its_way` stands for a whole capture that will be dropped by the write budget while
  queued (budget drops happen in `writer_loop`, after queueing); the next capture then re-bases
  on `written_seq` - safe, but a turn may capture a delta onto a whole that then never lands.
  Acceptable waste? Manager to weigh; no correctness risk found.
- `SessionDir::write()` (park) moves `saved_tokens`/`commit` via `note_tracks_moved_locked`
  without `written_seq`/`gapped` (pre-existing); a gapped capture then bases on a stale
  `written_seq` and may fall back to a whole capture (`stands < 0`). Safe, possibly slower.
