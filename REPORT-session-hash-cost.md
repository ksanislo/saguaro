# session-hash-cost: the turn save hashes only what is new or different

Task: carry out `PLAN-session-hash-cost.md` - find why the engine's per-turn session-file save hashes
data it does not write, make it hash only what is new, measure off-card with a CPU test, add a
CHANGELOG line, commit each part, and report. This is the report.

Commits on `saguaro/q1-session-hash-cost` (named paths, no attribution lines):

- `93d8dc3893` - step 1: the measurement fixture, `session_log_hash_test`.
- `e0c2eb0532` - step 2: the fix, compare-then-decide in `save_core`.
- `d6334c9fe3` - step 3: the CHANGELOG line.
- this REPORT commit.

The base is `015264caea` (merge of `saguaro/q1-gh-speed-reports`). No GPU work was done or owed for
the change itself (host C++ only); the manager's list is below.

## Diagnosis - why the save hashed more than it wrote

The plan's production evidence (mangonel, 12-10): a 287K-token conversation's turn save wrote
282 MiB and hashed 561 MiB; 329 saves hashed 132 GB in 100 minutes; `strata::core::SessionHasher::update`
(`engines/qfn/src/core/conversation_file.cpp:907`) was 22.5% of the engine's CPU. The plan asked
which of three things dominated: the whole re-read tail, the K/V of every layer, or the checkpoint chain.

The answer, from the code: **the dominant waste is the re-read tail**, with the state arrays a
secondary, legitimate cost, and the checkpoint chain a third, switch-gated one.

1. **The re-read tail (the waste).** `save_core` in `engines/qfn/src/core/session_log.cpp` hashed
   every captured chunk to feed `place()`'s hash compare: a chunk the file's current commit already
   held at the same key and chunk length was hashed in full every turn only to be rediscovered equal
   and left in place. The keep mask (`from`, floored to chunk multiples, built by `turn_capture`'s
   `keep_of` at `engines/qfn/src/program/generate.cpp:12436`) stops K/V hashing at the resume point,
   but a conversation resumed from a checkpoint *behind* the last capture recaptures the cells between
   the resume point and the last capture. The engine reports those cells dirty - they were rewritten
   during decode - deterministically to the same bytes the file already holds (`lim = min(h.tokens,
   h.dirty, ...)`, `generate.cpp:12413`), so the keep mask does not cover them, the capture copies
   them device-to-host, and the save re-hashes them every turn. This is the 236-MiB-hashed-to-write-
   44-MiB shape the fixture reproduces (5.4x).
2. **The state arrays (legitimate).** The running state and the checkpoint state have no delta
   mechanism: they are captured whole every turn (`from = 0`) and fully hashed - but they are also
   fully written, so hashing what is written is the healthy 1:1 shape, not waste. (With
   `SAGUARO_CKPT_SPREAD` off - the default - the file carries one checkpoint; with spread on, the
   older spread checkpoints are immutable and were re-hashed every turn purely to be rediscovered
   equal - that part *was* waste, and the fix removes it.)
3. **The draft ring (not modelled by the fixture).** The draft layer's K/V ring is captured whole
   every turn (not positional - `keep_of` skips it); its unchanged bytes below the wrap were also
   re-hashed every turn. The fixture does not model the ring (a GPU-side layout detail); the fix
   covers it by the same comparison.

The plan's other branch - "skip the hash where nothing reads it" - was **rejected**: the per-chunk
hashes are read on every restore (`read_chunk` / `check_mapped`, `session_log.cpp:888` and `:906`,
error at `:1043`), so dropping them would weaken the corruption guarantee. The comparison branch was
taken instead: hash only what is new or different, keep every chunk's content hash exactly as it is.

The v1/v2 session-file path (`conversation_file.cpp`, whole-write, payload hash 1:1 with bytes
written, verified at `:1402`/`:1547`) never had this waste and is untouched.

## The fix

In `save_core` (`engines/qfn/src/core/session_log.cpp:590-650`), the hashing pass now compares
before it hashes. For each captured chunk, if the file's current commit holds a chunk at the same
key and chunk length, the chunk is `pread` from the file's own chunk (handling
`ConversationBuffer::visit`'s 16 MiB segment splits via an `at` accumulator) and `memcmp`'d against
the captured bytes:

- **equal** - the chunk takes the file's hash, so `place()` (`session_log.cpp:682`) leaves it where
  it is: never hashed, never written;
- **different or absent** - hashed as before (the old path, unchanged);
- **`pread` fails** - falls back to hashing: the comparison is an economy, never a necessity.

This is **exact by construction**: the bytes decide, not a hash match - a collision that today could
reuse a chunk whose bytes differ can no longer. The on-disk format is unchanged (the commit table
still keys by position and carries the same per-chunk hashes; the reader is untouched; old files read
as before). The delta rules are unchanged (a delta still lands only on its base commit; the
`in_old` / `base_short` checks in `place()` untouched). The keep mask is unchanged - the comparison
is a second mechanism on top of it, not a replacement. The verify pass (`SAGUARO_TURN_SAVE_VERIFY`)
becomes byte-exact instead of hash-exact.

Files changed in `e0c2eb0532`:

- `engines/qfn/src/core/session_log.cpp` - the compare-then-decide hashing pass; `old_by_key` moved
  above it; `hashed_bytes` now counts only bytes actually hashed; new `compared_bytes`.
- `engines/qfn/include/strata/core/session_log.hpp` - `SessionLogStats::compared_bytes`.
- `engines/qfn/src/core/session_dir.cpp` - the turn-save log line gains "N MiB compared with its
  file" (`session_dir.cpp:696-703`; the buffer 360 -> 400).
- `engines/qfn/src/core/session_log_hash_test.cpp` (new, `93d8dc3893`) + registration in
  `engines/qfn/CMakeLists.txt` (CPU-only, gated by `SAGUARO_BUILD_CONVERSATION_TESTS`).

## The identity guarantees the hash serves - and how each is preserved

1. **Per-chunk content hashes (corruption detection at restore).** Preserved exactly: every chunk
   still carries a content hash; an equal chunk takes the file's *own* content hash (which the
   restore verifier checks), so what `session_log_read` verifies at restore time is byte-for-byte
   what it verified before.
2. **The commit record's hash (`slot.hash`, `session_hash64(meta, kCommitSeed)`).** Unchanged -
   `open_log` still verifies it.
3. **The header and identity hashes (model/config fingerprints).** Unchanged.
4. **The delta rule (a delta lands only on its base commit).** Unchanged.
5. **The keep mask's guarantee (the capturing side knows the bytes were not rewritten).** Unchanged -
   the comparison adds a byte-exact mechanism on top; it does not replace the mask.
6. **The session-file format.** Unchanged; old files read as before.

## Measurement

The fixture (`session_log_hash_test`, step 1) is a production-like conversation: 65536 tokens to
start, 2048 a turn, a 32768-token re-read region, 6 KiB of K/V a token, a 16 MiB running state,
256 KiB chunks - scaled from mangonel's ~287K-token / ~118 MB-state / ~13 KB-K/V-a-token geometry.
It is saved whole once, then turn by turn the way the engine saves a conversation that stays where
it is: an append (the keep mask at the last capture), a re-read (resumed from a checkpoint kReread
tokens behind, so the cells between the resume point and the last capture are recaptured with the
bytes the file already holds), and a turn that changes nothing. Each save is timed and its
written / reused / hashed / compared MiB printed, mirroring the engine's turn-save line, and the
file is read back byte-identical after every save.

Before (`scratch/hash-before.txt`, pre-fix tree, 15 checks) vs after (`scratch/hash-after.txt`,
20 checks), this box (40 cores, ZFS, shared):

| shape | written | hashed before | hashed after | compared after | ms before | ms after |
|---|---|---|---|---|---|---|
| whole (65536 tok) | 416 MiB | 416 MiB | 416 MiB | 0 | 1137 | 1128 |
| append (67584 tok) | 44 MiB | 44 MiB | 44 MiB | 32 MiB | 119 | 125 |
| re-read (69632 tok) | 44 MiB | **236 MiB** | **44 MiB** | 224 MiB | 145 | 144 |
| unchanged turn | 0 MiB | **32 MiB** | **0 MiB** | 32 MiB | 6 | 7 |

The re-read turn - the waste shape - drops 5.4x on hashed bytes (236 -> 44 MiB; 224 MiB compared,
written unchanged at 44 MiB - the outcome is identical, only the hashing removed). The unchanged
turn hashes nothing and writes only its commit. The healthy shapes (whole save, append) are
unchanged. Wall time is flat on this box (the re-read turn 145 -> 144 ms; a one-off 91 ms reading
of the unchanged turn was a transient blip - instrumented, the hash pass was 3.7 ms).

Extrapolation to production: the re-read-heavy turn save's hashed bytes should fall from 561 MiB
toward what is written (~282 MiB) - the 22.5% hasher CPU share should fall correspondingly. The
exact split of the 561 MiB into tail / state / draft-ring is not decidable from the worktree
(the production logs are outside it); the new "compared with its file" figure on the turn-save line
plus the hashed figure lets the manager decompose it on-card.

**Cold-cache caveat.** The comparison trades hash CPU for a read of the file's own chunks (the
writer thread's, background). On this box (warm cache, ZFS) the wall time is flat. On a cold-cache
box the `pread`s can be slower than hashing - the production box's session files are written
continuously (warm), but the manager's on-card run should confirm. No knob was added (the house
prefers no dead knobs; the fixture shows the win); if the on-card run regresses, the options are a
disable knob or limiting the comparison to the K/V refs (halving the pread volume at the cost of the
unchanged-turn win).

A temporary `TEMP-INSTR` timing instrumentation was added to `session_log.cpp` during diagnosis,
used, and fully reverted (`grep -c TEMP-INSTR` = 0; not committed). Scratch artefacts
(`scratch/hash-before.txt`, `scratch/hash-after.txt`, `scratch/pread_probe.cpp`) are gitignored and
left on the branch for the manager; the fixture itself is the committed artefact.

## Tests run (CPU-only, one at a time, `TMPDIR=$PWD/scratch/tmp`)

Built with `cmake -G Ninja -B scratch/build-qfn -S engines/qfn -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`
(cmake 3.31.6, g++ 14.2, ninja 1.12.1).

- `session_log_hash_test` - 20 checks pass at the fix (the fixture's five new accounting checks:
  the append compares the ids chunk the file holds; the re-read region is compared, not hashed; a
  re-read turn hashes no more than it writes + 8 MiB; an unchanged turn hashes nothing and writes
  only its commit). Baseline (pre-fix): 15 checks pass.
- `session_log_test` - 85 pass (baseline 85).
- `turn_save_test` - 126 pass (baseline 126).
- `session_dir_test` - 186 pass (baseline 186).
- `park_release_test` - 25 pass.

All green at `e0c2eb0532`. The change is pure host C++ in `session_log.cpp` (the Windows branch is
untouched - the real implementation is `#ifndef _WIN32`; no `.cu`, no HIP, no kernel, no token
path), so no GPU test is owed for the change itself. No answer-affecting change: the session file is
persistence, and the read-back is pinned byte-identical by the fixture.

## The manager's list (no GPU work was done here)

1. **Engine binary build** (`saguaro-qfn`): the change is host C++ compiled into the engine; the
   tree-wide build is the manager's.
2. **On-card turn-save run** on mangonel-shaped traffic: confirm the new "compared with its file"
   figure and the drop in hashed bytes / `SessionHasher::update` CPU share; decompose the 561 MiB
   into tail / state / draft-ring. The previous task's log miner (`scratch/save-write-volume/
   mine_saves.py`, on that branch) can be extended with the compared figure.
3. **Cold-cache check**: the caveat above - if the on-card run shows a wall-time regression on the
   turn-save queue / exit flush, decide between a disable knob and limiting the comparison to the
   K/V refs.
4. **Standard conversation tests** on the manager's build tree (the modules above are CPU-only and
   already run here).

## Open questions and follow-ups

1. **The engine-side follow-up (the bigger win, GPU-side).** Extending the keep mask over the
   deterministic re-read region: the engine reports those cells dirty (`generate.cpp:12413`) but
   rewrites them to the same bytes every turn. If `turn_capture` could exclude the in-place
   deterministic re-read from `dirty` (or report the re-read region as unchanged), the save would
   skip the capture as well - removing the device-to-host copy on the serve thread, not just the
   hash. The byte-identity is the same determinism the whole reuse machinery already relies on, but
   the dirty reporting is engine-internal and needs the manager's card run. Left to the manager.
2. **The production split** of the 561 MiB (tail vs state vs draft-ring) - needs the on-card log.
3. **`SAGUARO_CKPT_LIVE_REUSE`'s hash side** (off by default): with that switch on, the checkpoint
   state is reused write-side against the live chunks, but the hash side still hashes them (the
   comparison against the checkpoint's chunks finds them different). A cross-key comparison (like
   `live_reuse`'s) could skip those hashes too - deferred (the switch is off by default; the earlier
   report deferred the spread-slide identity keying).
4. **Spread-on checkpoint chain**: the fix already removes the older spread checkpoints' per-turn
   hashing (compared equal -> reused). The spread-slide (the index shift rewriting the second-
   newest under a new key every turn) is the earlier report's deferred identity-keying item -
   unchanged here.