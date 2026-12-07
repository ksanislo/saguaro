# save-write-volume — REPORT

Base: saguaro/dev (`ec20e9978`). Commits on `saguaro/q1-save-write-volume`:
`e83f1fd00` (step 1 — the log miner), `50f826f71` (step 3 — `SAGUARO_CKPT_LIVE_REUSE`, the one fix that
qualified as clearly exact + small). PLAN-save-write-volume.md stays uncommitted (house rule).

## Evidence base

The plan's figures (mangonel production, 4x T4, 16 agent slots, Qwen4 UD-Q4_K_XL; NVMe Predator GM7000 2 TB,
~1400 TBW class, 44.4 TB written / 1%):

- turn saves **1.3-1.6 TiB/day** (12-05..12-07);
- 1.3.4's elastic-idle direct writes **~0.9 TiB in 12 h** on 12-07 (`SAGUARO_ELASTIC_IDLE_FAST_S=0` since 11:36).

The production logs (`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log`, Paul's P40 log on paulish) live
outside the worktree and the run rules keep this run from reading them — verified absent from the worktree and
from all of git history. So every number below that is not one of those lines is derived from the tree's code
(cited file:line, post-fix line numbers) and marked **(miner)** where the measured column waits for the manager
to run `scratch/save-write-volume/mine_saves.py` on the box (step 1's deliverable; `--selftest` passes, 21
samples OK; a sample multi-day log renders the full report).

## Step 2 — what writes what, and why 1.3-1.6 TiB/day

### The write paths (code map)

| # | path | when | what hits the NVMe | log line |
|---|------|------|--------------------|----------|
| 1 | turn save (`SAGUARO_TURN_SAVE`, on; generate.cpp:11872, :26454) | after every turn, conversation stays in place | **delta append**: K/V from `same` (unchanged-prefix skip), whole live running state, the pick-set checkpoint, commit+meta | session_dir.cpp:573 |
| 2 | turn save skipped | the previous save did not land / its file wants a rewrite | nothing (next one is written whole) | session_dir.cpp:541 |
| 3 | first save / capture after `reset()` | new conversation; restart / copy-in / restore / YaRN move | whole capture — appended to the place's own file when one is found, else a new file | "0 MiB already in its file" |
| 4 | background park write (`SessionDir::write`) | conversation leaves the cache | whole image **queued behind `write_delay`** (2 s with append on), claim-cancellable, coalesced (superseded queue entries dropped); appended with hash reuse where possible | session_dir.cpp:625 |
| 5 | refused park -> spill -> `write_now` (generate.cpp:11835) | park refused: RAM admission/budget, cache off, exit `live_how==3` | **whole new `.session` file** (v1/v2, never appended) | session_dir.cpp:661 "wrote (directly, low RAM)" |
| 6 | exit save | QUIT: `live_how==2` turn capture "exit" (delta), `==3` spill | as 1 / as 5 | session_dir.cpp:661 "...at exit" |
| 7 | compaction | `garbage > max(garbage_min=512 MiB, named)` (session_log.cpp:685) | **whole-file rewrite** (reads + writes every named chunk) | session_dir.cpp:625 "...rewritten whole" |
| 8 | deletions (superseded / evicted / cap) | folder cap, replacement | nothing written — space freed | session_dir.cpp:1109; `sess_event=deleted` carries the bytes |

### The plan's questions, answered

**"Why a turn save rewrites a whole 1.5 GB file instead of appending"** — it does not: steady-state turn saves
are delta appends (path 1). The whole-file lines are first saves (3), compactions (7), and refused-park spills
(5 — a brand-new `.session` file every time, the v1/v2 path never appends). What a steady-state turn save does
rewrite in full is the **running state** (~224 MiB/turn, below): the GDN recurrence is flat fp32 and every byte
moves every token, so the delta machinery (which only helps K/V) cannot shrink it.

**"New file per rewind/divergence?"** — no. A rewound conversation appends to the same file: it simply stops
naming the chunks past its divergence, and compaction (7) reclaims them once they pass the limit. New files
appear only for first saves, a missing/in-use own file, or the spill path (5).

**"Checkpoint spread rewrite?"** — only when `SAGUARO_CKPT_SPREAD` is **on** (default **off**, Ken 12-02:
conversation_cache.hpp:63-75). With it on, the file carries the spread set — the newest **two** message starts
plus one point every N tokens (conversation_file.cpp:1233-1254, `spread_keep(..., tail=2, ...)`). The chain
grows one message start per turn, so the tail window slides: the second-newest checkpoint moves from position
`j+1` to `j`, and checkpoint arrays are keyed **by position** (`key_of(image, kCkState, j, part)`,
session_log.cpp:105, :189) — the slid checkpoint's key changes, and chunk hashes are seeded by the key
(session_log.cpp:326-327), so its ~118 MB of state can never hash-match and is written again every turn even
though its bytes are unchanged. With the switch **off** (the default) the file carries the deepest checkpoint
alone (conversation_file.cpp:1256-1259), always at `j=0` — no slide. **(miner)**: the box's setting decides;
the per-turn written-vs-reused columns show it.

**"The 'superseded' path"** — superseded files are **deleted** (path 8): they free space, they write nothing.
The engine's `deleted` line carries no bytes; the `sess_event=deleted` line does, and the miner reads that.

**"Whether every turn must be saved at all when the conversation stays cached"** — the turn save is the
durability mechanism (a crash resumes the file, not the RAM). Its per-turn cost is dominated by the running
state, which is inherent: GDN cannot be rewound, only restored. The levers are policy, and the plan leaves them
to save-tuning: `SAGUARO_TURN_SAVE=0`, the write-behind delay (below), `garbage_min`, the spread spacing.

### The per-turn byte budget (the mechanism behind 1.3-1.6 TiB/day)

Running-state size, derived (plan.hpp:80-89 `state_bytes` — "36 GDN layers of fp32 state is 117.7 MB";
conversation_cache.hpp:72 "~118 MB"): 36 GDN layers x (128x48x128x4 + 3x10240x4) B = 117,669,888 B ≈ **118 MB
(112 MiB)** per snapshot (recurrence + conv history; PLE/QSA parts add ~0.4 MB).

Per steady-state turn (spread off, the default):

1. **live state — ~118 MB written** (whole array, `from=0`; the recurrence changed every byte). *Necessary* —
   it is the recovery point at the new position.
2. **new deepest checkpoint — ~118 MB written.** But its bytes are the **previous turn's end state**: the
   checkpoint at a message start is the state before that message's tokens (captured after running exactly the
   tokens before it, generate.cpp:19186-19197; `conversation_checkpoint_save`, conversation_state.cpp:210), and
   the tokens before the newest message start are the previous turn's whole conversation. The file **already
   holds those bytes** — as the previous commit's *live* state. The two sit under different keys
   (`kLiveState` vs `kCkState`, session_log.cpp:185 vs :189), and chunk hashes are seeded by the key
   (session_log.cpp:326-327), so `place()`'s hash compare (session_log.cpp:666) can never match: the state is
   written again, every turn. **This half is waste — fixed by `SAGUARO_CKPT_LIVE_REUSE` (below).**
3. **K/V delta — new tokens only** (page/chunk-aligned, unchanged-prefix skip). An agent turn of 1-2K tokens is
   tens of MiB. *Necessary.*
4. **commit + meta** — KB-MB.
5. **garbage added — ~224 MiB/turn before the fix** (the old live chunks and the old checkpoint chunks are both
   left unnamed; with the fix only the old checkpoint's ~112 MiB — the reused live chunks stay named by the new
   checkpoint array). Compaction (7) fires when garbage passes `max(512 MiB, named)`; at large contexts
   `named` (~1.5 GB file per the plan) is the binding term, so compaction rewrites the whole file every
   ~named/224-MiB ≈ 6-7 turns before the fix, ~2x less often after. Each rewrite reads + writes the named bytes.

Implied rate **(miner)**: 1.45 TiB/day at ~224 MiB of state per turn (plus K/V delta and amortized compaction)
is ~3,000-6,000 turns/day ≈ 8-16 turns/hour/slot ≈ one turn every 4-8 minutes per slot — plausible for the
agent churn; the miner's per-day counts and the per-place gap-to-next-save columns confirm or refute it.

## Breakdown table (causes ranked by bytes)

| rank | cause | mechanism (cite) | per turn | day-scale (plan's rate) | status |
|------|-------|------------------|----------|-------------------------|--------|
| 1 | live running-state rewrite | whole flat fp32 array, every byte moves (session_log.cpp:185, `from=0`) | ~112 MiB, **necessary** | ~0.3-0.6 TiB of the 1.3-1.6 | policy: save frequency / write-behind delay |
| 2 | new-checkpoint state rewrite — **bytes identical to the file's live state, rewritten under a new key** | key-position chunk hashes never match (session_log.cpp:326-327, :666) | ~112 MiB, **waste** | ~0.3-0.6 TiB | **fixed**: `SAGUARO_CKPT_LIVE_REUSE` (50f826f71, off by default) |
| 3 | compaction whole-file rewrites | garbage > max(512 MiB, named) (session_log.cpp:685) | every ~6-7 turns, whole file read+write | ~0.2-0.4 TiB **(miner)** | the fix halves garbage/turn -> ~2x later; threshold itself is policy |
| 4 | elastic-idle direct writes (refused-park spills) | write_now: whole new `.session` file (generate.cpp:11835, session_dir.cpp:661) | per refused park | 0.9 TiB/12 h on 12-07 | **operationally addressed** (`FAST_S=0` since 11:36); the rest is RAM policy |
| 5 | first-save whole captures of new conversations | nothing to extend ("0 MiB already in its file") | per new conversation | **(miner)** churn column | necessary (first copy); policy: none needed |
| 6 | CKPT_SPREAD slide (only if the box sets it on) | tail window slides one position per message start; positional keys (conversation_file.cpp:1254, session_log.cpp:105) | ~112 MiB when on | **(miner)** | not implemented — conditionally valuable (below) |

The plan's example fixes mostly **already exist in the tree**: append-only deltas on divergence (hash-reuse
append, session_log.cpp:666, + compaction reclaiming replaced chunks, :685); write-behind with a delay so a
returning turn never hits disk (parks: `write_delay` 2 s with append on, claim-cancelled — "write of N tokens
stopped after T ms: the conversation was taken back" — and expedited on eviction; turn saves deliberately never
wait out the delay, a durability choice); skipping re-hash/rewrite of unchanged prefixes (delta capture starts
at `same`, chunks before `from` keep the file's hash, session_log.cpp:606-620, :649-661); coalescing
(`SessionDir::write` drops superseded queue entries). What was missing is rank 2 — and rank 6 when spread is on.

## The fix implemented — `SAGUARO_CKPT_LIVE_REUSE` (off by default), commit `50f826f71`

`save_core` now compares a checkpoint state array's bytes against the chunks the file's previous commit holds
as its live state (pread + memcmp, chunk by chunk, the first difference aborts) and reuses them when identical
(session_log.cpp:615-635 `live_reuse`, hook at :646). Properties:

- **Exact by construction** — the bytes decide. Anything less than a full match writes exactly what it writes
  today; a key collision in the lookup cannot corrupt anything (the compared bytes would differ -> no reuse).
- **Format unchanged** — the commit table still keys by position; the reader is untouched; old files read as
  before. Only the append pass is affected (a compaction copies from the old file either way).
- **Cheap on the miss** — one chunk (256 KiB) is read before a mismatch aborts; on the hit the comparison reads
  ~112 MiB, and reads cost no TBW.
- **Wired** as `SAGUARO_CKPT_LIVE_REUSE` in the `SessionDir` ctor (session_dir.cpp:114-119 — the single point
  both turn saves and background writes pass through; nothing else sets `log_format`), as a
  `SessionLogOptions` field (session_log.hpp:31-37) so tests drive it directly. docs/SETTINGS.md gains the row.

**Estimated savings**: rank 2's ~112 MiB/turn of direct writes goes to zero, and garbage/turn halves
(~224 -> ~112 MiB), so compaction comes ~2x later — together up to **~half of the state-driven turn-save
writes, i.e. ~0.6-0.8 TiB/day at the plan's 1.3-1.6 TiB/day** (the exact share depends on the K/V delta and
context lengths; **(miner)** pins it: with the switch on, the turn-save line's "already in its file" column
grows by ~112 MiB/turn and `verify_bad` stays 0).

**Tests** (CPU-only, one at a time, `g++ -std=c++20 -Wall -Wextra -O1`; the modules are ctest targets in
engines/qfn/CMakeLists.txt:178-249):

- `session_log_test` — 85 checks. The new block pins: switch off -> the checkpoint state written again; on ->
  reused (`reused_bytes` >= the state's bytes, `written_bytes` smaller); a checkpoint that is **not** the live
  state -> nothing reused; both read back byte-identical. Verified the new checks **fail exactly** at "with the
  switch the checkpoint state is left in place, without it written again" with the hook compiled out.
- `session_dir_test` — 174 checks; `turn_save_test` — 97 checks; `park_release_test` — 25 checks. All pass at
  the change (the turn-save and background paths through the same `save_core`).

## Not implemented — and why

- **The spread-slide identity reuse** (rank 6): key checkpoint state by identity (a hash of its ids) instead of
  position-in-pick, with a byte-verified fallback — sketched, ~80 lines, format-compatible. Not implemented:
  `SAGUARO_CKPT_SPREAD` is off by default and the box's setting is unknown; the fix is conditionally valuable
  only. If the miner shows the slide (written-vs-reused stepping up at spread points), this is the follow-up.
- **Skip the spill when the file is already current** (rank 4/5): correct only if the last turn save provably
  landed, the file was not evicted in between, and no queued write is cancellable — the correctness argument
  rests on async ordering (the track's atomics, cap eviction, claim cancellation), so it is not *clearly*
  exact. Left for a design pass.
- **Policy levers** (the plan leaves these to save-tuning): turn-save frequency and a write-behind delay for
  turn saves (the mechanism exists for parks — extending it to turn saves trades a crash-window for wear; the
  miner's gap-to-next-save and within-10s/60s columns quantify exactly this), `garbage_min`, the spread
  spacing, `SAGUARO_TURN_SAVE_VERIFY`.

## The wear question (written vs read back; save -> next turn)

The miner reports, per day: bytes written vs bytes ever read back, and per place (main / slotN — the log carries
no conversation id on these lines, said on the output) the gap from one turn save to the next and the MiB
written by saves whose next one followed within 10 s / 60 s. Code-side: a turn save is read back on restore
(eviction, cross-day resume, divergence recovery — session_dir.cpp:1048); a conversation that stays cached and
finishes its work may never be read back, and its save is insurance against a crash, not a recovery path —
which is what the delay lever trades. **(miner)** fills the measured columns; the plan's "most agent turns
return in seconds" claim is testable against the gap distribution.

## For the manager (card scripts — the plan: "No GPU runs - the manager runs card scripts")

The fix is pure host code (session_log.hpp:8: "Pure host code: no CUDA") — **no GPU test is implied**. On the
box:

1. Run `scratch/save-write-volume/mine_saves.py` on
   `/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log` (and Paul's P40 log via ssh, read-only per the plan)
   to fill the **(miner)** columns and confirm the ranking (and whether `SAGUARO_CKPT_SPREAD` is set).
2. Restart the engine with `SAGUARO_CKPT_LIVE_REUSE=1`: the turn-save line's "already in its file" grows by
   ~112 MiB/turn, "written" drops by the same, and the VERIFY complaint (session_dir.cpp:580) stays silent.
3. Optional A/B: `nvme smart-log` written-bytes over 24 h with and without the switch.
4. The four CPU modules above are ctest targets if the project build is preferred over the direct g++ runs.

## Open items

- The production logs are off-limits under the run rules — the measured breakdown awaits the manager's miner
  run; the plan's evidence figures stand in until then.
- Whether the box sets `SAGUARO_CKPT_SPREAD` (default off) decides whether rank 6 applies; the miner shows it.
- The run rule "change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py" is stale for
  this tree: `serve/qfn_engine.py` is the source per its own header, `tools/saguaro/extract_qfn_engine.py` does
  not exist, and `engines/qfn/serve` was deleted by `3b064de7d`. This task touched no serve-side code, so the
  rule never engaged — disclosed for the record.

## Disclosures

No GPU run, no engine run, no nvidia-smi; nothing outside the worktree read, listed or written (the production
logs verified absent from it and from git history before being declared off-limits); named-path commits, no
attribution lines; this report is force-added past the shared info/exclude that names REPORT-*.md — the house
way; the PLAN stays uncommitted.