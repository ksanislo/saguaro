# Q11 report - a long conversation that diverges re-reads from 0: keep the checkpoints spread through it (Saguaro 1.2.8-dev, engines/qfn)

Commits (this branch, on top of `df410dc9e`):

- `23b686bb4` step 2: `SAGUARO_CKPT_SPREAD` + `core::spread_keep`, wired into the main chain, the batch slots, the
  slot reads and the session files (+ their CPU tests)
- `179450860` step 3: `conv_cache::token_lcp` / `history_rewrite_note`, called where the resume is final on both read
  paths (+ `conv_cache_test`)
- `00d54c5cd` docs: `docs/SETTINGS.md` env table and the `--prompt-cache` row, the 1.2.8 CHANGELOG bullet
- `1449ebea9` step 2 follow-up: the appending session file (format v3) picks the same set (`session_log.cpp`);
  `session_log_test` / `session_dir_test` / `turn_save_test` pin the off rule for their one-checkpoint expectations
- `fa8cbab50` step 2 follow-up: `spread_keep`'s root pin is explicit (default = no extra pin; the solo chain passes
  the `conv_cache` root index, so item 0 stays the pin it always was - #2228)

No GPU was touched: no CUDA/HIP toolkit exists in this worktree environment, nothing engine-shaped was built, no
server was started, no `nvidia-smi`. The CPU test modules listed below were compiled standalone
(`g++ -std=c++20 -I engines/qfn/include`) exactly as `engines/qfn/CMakeLists.txt` builds them, and run one at a time.
`serve/qfn_engine.py` was not edited and owes no re-extraction: `tools/saguaro/extract_qfn_engine.py` roots are
`engines/qfn/serve/server.py` definitions only, and `server.py` is untouched.

## 1. The retention policy as it was (file:line), and what one checkpoint costs

A checkpoint is `ConversationCheckpoint` - `engines/qfn/include/strata/core/conversation_cache.hpp:27-61`: the token
ids plus the arrays the Gated DeltaNet recurrent state needs and which the K/V cannot be rewound to: `gdn`, `ple`,
`tails`, `dead`, `block_pos` (line 30). Their sizes come from
`conversation_state_sizes` - `engines/qfn/src/core/conversation_state.cpp:134-156` - at the Qwen3.8-Flash-Next
geometry (`engines/qfn/include/strata/core/geometry.hpp:24-55`: 48 layers, every 4th full attention -> 12 QSA, 36
GDN; `ssm_state_size=128`, `ssm_v_heads=48`, `ssm_conv_channels=10240`, `ssm_d_conv=4`, `idx_key_dim=128`,
`idx_block=4`; `NG_HIST=9 x NG_HC_DIM=10240` - `engines/qfn/include/strata/kernels/ngram.hpp:39-40`):

| part | formula | bytes |
|---|---|---|
| `gdn` | 36 x (128*128*48 + 10240*3) x 4 | 117,669,888 (112.2 MiB) |
| `ple` | 9 x 10240 x 4 | 368,640 |
| `tails` | 12 x (4-1) x 128 x 4 | 18,432 |
| `dead` | 12 x 128 x 4 | 6,144 |
| `block_pos` | 12 x 4 | 48 |
| `ids` | 4 per token | 832 KiB at 208,038 tokens |

= **~118 MB per checkpoint** (118,063,152 B + ids), the figure the code already quotes at
`include/strata/program/conv_cache.hpp:18`, `include/strata/program/slot_grid.hpp:18`,
`include/strata/core/conversation_file.hpp` (the "disk write" comment) and the `--prompt-cache` help - it is the GDN
recurrence that costs; the indexer tails/dead rows are a rounding error next to it.

Where the keepers were (all pre-change):

1. **The main session's chain** (`checks` in the serve loop): capped at `--prompt-cache` N (default 6 -
   `src/program/generate.cpp:861`; periodic saves every `--prompt-cache-every` 16384 - line 888) by the eviction loop
   at `src/program/generate.cpp:12079`, whose victim is `conv_cache::eviction_victim` (root pinned, least-recent-use
   rotation - `include/strata/program/conv_cache.hpp:41`, policy header lines 1-29) or `conv_cache::spread_victim`
   with `--prompt-cache-spread` (geometric thinning from the end - lines 163, 185). A fresh 285K read takes ~17
   periodic checkpoints (the log's "20 checkpoints"); every later request pushes new ones and evicts down to 6, and
   the rotation is by *use*, not by *distance* - the deep points leave as the conversation grows.
2. **A batch slot** (`sl.checks`): `slot_grid_keep` - `include/strata/program/slot_grid.hpp:31-49` - keeps two
   checkpoints per *geometric* distance bucket (`slot_grid_bucket`, line 22; `SAGUARO_SLOT_GRID=N`, off by default:
   then the settle keeps none). Applied by `slot_grid_settle` at admission (`src/program/generate.cpp:17618`), by the
   read's saver (`slot_grid_new`, called at line 17983), and by the solo->slot hand-off copy (line 25112). Bucket -1
   (the last `every` tokens) keeps its oldest and newest only, and a from-the-end anchor re-thins the deep points
   every turn; a slot that grew in 5K turns never had points further back to keep. The 15:32 incident: slot 4's
   208,038 tokens held checkpoints only at 204,093 and 208,029, both `pre=0` - the divergence was below both, the
   GDN state cannot be rewound, so `resume=0` and the whole prompt was read again.
3. **Parked images**: carry the chain/slot's whole `f.checks` (`ConversationView` -
   `src/program/generate.cpp:11473`, split per layer-split stage at 11467) - so they inherit whatever 1 and 2 kept;
   `#342`'s `drop_superseded` (line 11455) only removes whole entries.
4. **Session files**: `session_checkpoints_to_save` (`src/core/conversation_file.cpp`, pre-change line 1229) wrote
   **the deepest checkpoint alone** - its comment says the earlier ones "only serve edits further back and cost
   ~118 MB each" - through `session_deepest_checkpoint` (a pinned prefix wins over a deeper periodic one), the
   `deepest_checkpoint_only` write option's `deepest_pick` (`src/core/conversation_file.cpp:737`), the same choice
   duplicated by the v3 appending log's `picks_of` (`src/core/session_log.cpp`), the save's RAM preflight
   `session_save_checkpoints`/`session_save_peak_bytes` and `session_save_reclaim`
   (`include/strata/core/session_save_reclaim.hpp:20`), and the read limit `max_checkpoints = --prompt-cache`
   (`src/program/generate.cpp` 16808/16813, 20715-20727 pre-change). A conversation saved to disk and restored days
   later came back with one checkpoint - the same hole, deeper.

## 2. What it keeps now: `SAGUARO_CKPT_SPREAD` (default 32768 tokens, on)

The rule, pure and CPU-tested: `core::spread_keep` - `include/strata/core/conversation_cache.hpp:89-112` - over the
chain's ascending lengths keeps

- the **newest two** items (the recent message starts a branch or a re-rendered reply is taken from - a slot's
  turn/message checkpoints land here as the conversation moves),
- **one item per `spacing` tokens anchored at the START**: for every target `k * spacing` below the newest item, the
  deepest item at or below it - so the walk's points do not move as the conversation grows (a spacing measured from
  the *end* re-thins the deep history every turn: the point below a new end target slides forward and the far points
  are dropped again; `conversation_cache_test` pins the stability: kept deep indexes survive the next turn),
- every **pinned** (pin=N) item and the **root** the caller names (the main chain keeps `conv_cache`'s
  `root_length`/`root_index` convention, so item 0 stays the pin it always was - #2228/#3090; the default is no
  extra pin, which is what a session file's old choice did).

`spacing` comes from `core::checkpoint_spread_tokens()` (`include/strata/core/conversation_cache.hpp:73`, read once,
like every other `SAGUARO_*` knob); `0` restores each old rule below exactly.

Wiring:

- **Main chain** (`src/program/generate.cpp:12043-12102`): when the knob is on, after each save the chain is reduced
  to `spread_keep`'s set in one pass (dropped checkpoints still go back to `SAGUARO_CKPT_POOL`); the
  cap+`eviction_victim`/`spread_victim` loop runs unchanged when it is off. `--prompt-cache 0` still means "no
  checkpoints at all". While the knob is on, `--prompt-cache N` no longer caps the chain's size (it still caps it in
  the off mode, and the parked-RAM budget `--conversation-cache-mib` plus the save/park RAM floors bound reality).
- **Batch slots**: `slot_grid_settle` (`src/program/generate.cpp:17618-17645`) keeps the slot's old points under the
  same rule (a slot keeps points even with `SAGUARO_SLOT_GRID` off - which the spread rule replaces); it orders its
  candidates by length before the walk, because the rule anchors its targets at the deepest item and the slot's chain
  is not length-ordered (a read appends its grid points and then the message / turn checkpoints) - the hand-off copy
  sorts for the same reason; a slot read
  saves the grid positions that hold a target via `spread_grid_new`
  (`include/strata/program/slot_grid.hpp:72-86`, called at `src/program/generate.cpp:17982`) - multiples of
  `--prompt-cache-every` whose window contains a multiple of the spacing, so at the defaults (16384 | 32768) the
  saved points sit exactly on the targets and recur turn after turn; the solo->slot hand-off (`25112-25140`) picks
  the same set, and its log line now says which knob ran.
- **Parked images**: unchanged code path - they carry the chain, so they carry the spread set (the incident's own
  parked copy at 15:32:41 held the same two points; it now holds ~8).
- **Session files** (both formats): `session_checkpoint_indexes` (`src/core/conversation_file.cpp:1225-1259`,
  declared `include/strata/core/conversation_file.hpp:204-232`) is the single choice - the whole spread set when the
  knob is on, `session_deepest_checkpoint`'s one when off (and for a chain that is not sorted by length). It feeds
  `session_checkpoints_to_save`, the `deepest_checkpoint_only` `deepest_pick` (`src/core/conversation_file.cpp:737`)
  and the v3 append log's `picks_of` (`src/core/session_log.cpp:138`, now the same helper). The save's RAM preflight
  counts every carried checkpoint twice (`session_save_peak_bytes_total`, `src/core/conversation_file.cpp:1275`), and
  `session_save_reclaim` (`include/strata/core/session_save_reclaim.hpp:20-60`) keeps exactly the same set under
  pressure through `session_save_selected` (`include/strata/core/conversation_file.hpp:216-241`) - an O(n) re-walk
  with no allocation, because the reclaim runs where allocating is what must not happen. The read limits raise
  `max_checkpoints` to `core::spread_max_checkpoints` (`include/strata/core/conversation_cache.hpp:117`;
  `session_max_ckpt_count`, `src/program/generate.cpp:330`) so a file the writer wrote is never refused.

  **The three writers, and the review's finding 1**: a file's set is what its writer hands the capture. The `SAVE
  <path>` command always did (`session_save_checkpoints`, `src/program/generate.cpp:20628`); the background writer of
  a parked image reduces the image's whole chain at the write (`deepest_checkpoint_only`); but the two automatic
  writers - the low-RAM spill (`spill_from`) and the per-turn save (`turn_capture`, `SAGUARO_TURN_SAVE` on by
  default), which is what a `--session-dir` box actually restarts into - pre-selected `session_deepest_checkpoint`'s
  ONE checkpoint, so the spread branch of `session_checkpoint_indexes`/`picks_of` was unreachable there and a long
  conversation restored after a restart came back with the one checkpoint §1.4's "same hole, deeper" describes.
  `disk_checks_of` (`src/program/generate.cpp:11234`) now picks the set at both call sites, asked through the same
  RAM preflight a SAVE runs (`SessionSaveLive` of the place being written, `--conversation-cache-min-free-mib`
  floor); when the host cannot hold ~T/spacing checkpoints the file still gets the deepest one alone - what these two
  writers wrote before, so a low-RAM spill never loses a conversation to the fix - with one line saying so. A
  layer-split park's spill *after its split* is unchanged: `conversation_checkpoints_split` has moved the chain into
  the per-stage lists by then, so that spill writes the live state without checkpoints, as it did before (the one
  taken before the split, and every single-stage spill, do carry the set).

Memory, why 32768 and why linear: a conversation of T tokens keeps ~T/32768 + 2 points, i.e. ~118 MB per 32K tokens
- 208K tokens: 8 points ~ 945 MB on top of that conversation's ~3 GB parked image (+20%; the log's entry 3 parked at
`snapshot_bytes=3,542,964,904` with two points). That is the price of "a divergence anywhere re-reads at most ~32K":
the geometric alternative (the old `SAGUARO_SLOT_GRID` buckets, <= 12 points whatever T) bounds the RAM but its far
buckets keep two points only, so a divergence 150K back re-reads up to ~128K - the plan asked for ~32K. Linear also
decays gracefully: the RAM floors, the make_room budget and `session_save_reclaim` shed whole conversations/points
under pressure, and `SAGUARO_CKPT_SPREAD=65536`/`0` is one env line away. The default equals
`SAGUARO_YARN_PLAIN_REUSE`'s 32768 by taste, not by dependency.

## 3. The rewrite note

`conv_cache::token_lcp` (`include/strata/program/conv_cache.hpp:244-256`, pure) - the longest common prefix of two
token lists and the two ids at the first difference - behind `history_rewrite_note` (lines 259-278): when a prompt of
>= 50,000 tokens reuses *less than half* of the deepest conversation it was matched against, one line

```
saguaro serve: <where>: a N-token prompt reuses R of the M-token conversation it was matched against:
longest common prefix P tokens; the first difference at P: prompt token X, conversation token Y
```

(or "... one of the two ends there"). The prefix walk runs only when the condition holds. Called where `resume` is
final on both paths:

- the main session's read: `src/program/generate.cpp:22033`, against a snapshot (`21331-21356`) of the deepest of
  the live state, the main chain, every consulted slot, the parked cache's deepest conversation of the steering
  mode (`ConversationCache::longest_cvec`, `include/strata/core/conversation_cache.hpp:497`) and a session file's -
  copied aside before those sources move into the restore;
- a batch admission: `src/program/generate.cpp:17938-17946`, against the conversation its own slot holds (the 15:32
  shape), skipped when the admission copied its start from another idle slot (which raises the resume itself).

Two things the review noted and the plan keeps: the note is NOT gated by `SAGUARO_CKPT_SPREAD` - step 3 asked for an
unconditional diagnostic, so the OFF mode's "unchanged" claim is about retention only - and the main-read snapshot is
the deepest of every source the read was matched against, so a genuinely new 60K prompt beside a parked 200K one logs
a line with an LCP near 0 on every request (open question 1: gate it on the entry that claims the conversation). Its
cost stays one copy of a `std::vector<int32_t>` (<= ~830 KB at 208K) per >= 50K request and no token walk unless the
condition holds.

## Files changed

`engines/qfn/include/strata/core/conversation_cache.hpp`, `.../core/conversation_file.hpp`,
`.../core/session_save_reclaim.hpp`, `.../program/conv_cache.hpp`, `.../program/slot_grid.hpp`,
`engines/qfn/src/core/conversation_file.cpp`, `engines/qfn/src/core/session_log.cpp`,
`engines/qfn/src/program/generate.cpp`, tests: `engines/qfn/src/core/conversation_cache_test.cpp`,
`.../core/conversation_file_test.cpp`, `.../core/session_save_reclaim_test.cpp`, `.../core/session_log_test.cpp`,
`.../core/session_dir_test.cpp`, `.../core/turn_save_test.cpp`, `engines/qfn/src/program/conv_cache_test.cpp`,
`engines/qfn/src/program/slot_grid_test.cpp`; `docs/SETTINGS.md`, `CHANGELOG.md`. (620 insertions, 68 deletions.)

## Tests run (CPU only, one module at a time, `g++ -std=c++20 -I engines/qfn/include`, binaries in `scratch/`)

| module | result | what the new cases pin |
|---|---|---|
| `conversation_cache_test` | 4839 checks OK | `spread_keep`: the newest two, one point per 32768, no gap > the spacing, a kept deep point survives the next turn, pins/root kept, `spacing 0` = newest only, the `spread_max_checkpoints` bound |
| `slot_grid_test` | 25 checks OK | `spread_grid_new`: the 16384 multiples that hold a 32768 target, a turn that crosses none adds none, a non-multiple spacing still covers every window, `held` not offered twice, spacing 0 = none |
| `conv_cache_test` | PASS | `token_lcp` (differ, identical, empty, one-ends), the note's condition: fires at 99999/0 reused, silent at exactly half, below 50K, no snapshot |
| `conversation_file_test` | 238 checks OK (1 m 39 s) | the file's pick = the spread set / pins / spacing 0 = deepest alone, an unsorted chain falls back, the peak counts every checkpoint (run with `-DSTRATA_NO_RLIMIT_TEST`: the fork/rlimit case does not finish in this sandbox) |
| `session_save_reclaim_test` | 124 checks OK | the spread set survives pressure; only points the file would not carry are reclaimed |
| `session_log_test` | 73 checks OK | appends and reads a file whose spread set was chosen by the off rule (pinned at main's start) |
| `turn_save_test` | 97 checks OK | as above for the turn save |
| `session_dir_test` | 86 checks OK | files still round-trip; the one-checkpoint expectations pin `SAGUARO_CKPT_SPREAD=0` |
| `conversation_cache_test` | 4839 checks OK | `spread_keep`: the newest two, one point per spacing, the start within one spacing, pins/root kept, `spacing 0` = newest only |
| `conv_cache_test` | PASS | `token_lcp` (differ / identical / empty / one ends) and the note's condition (fires at 99999 reused of 200000, silent at half and below 50K) |
| `slot_grid_test` | 25 checks OK | `spread_grid_new`: the 16384-multiples that hold a 32768 target, a turn between targets saves none, a spacing that is not a multiple covers every window, `held` not offered twice |

`git status` clean; the work's commits: `23b686bb4` (step 2), `179450860` (step 3), `00d54c5cd` (docs),
`1449ebea9`/`fa8cbab50` (the file pick and the root pin), plus the review's fixes `b7815aa55`..`129cb2160`
("q11 fix 1..4 of the review", each with its CPU runs) - see `git log`. **No GPU was touched**: no CUDA/HIP toolkit
exists in this environment, nothing engine-shaped was compiled or run, no server, no `nvidia-smi`.
`serve/qfn_engine.py` untouched and owed no re-extraction (`tools/saguaro/extract_qfn_engine.py` roots are
`engines/qfn/serve/server.py`, unchanged).

After the review the named modules were re-run, one at a time, with the fixes in - `conversation_cache_test` 4841
(its spread block gained the ordering case finding 2 needed), `slot_grid_test` 25, `conversation_file_test` 238
(`-DSTRATA_NO_RLIMIT_TEST`), `session_save_reclaim_test` 124, `session_log_test` 73, `turn_save_test` 97,
`session_dir_test` 86, `conv_cache_test` PASS - the `SAGUARO_*`-pinning suites still pin `SAGUARO_CKPT_SPREAD=0` at
`main()`'s start, so their one-checkpoint expectations still describe the off rule. Their scratch folders stay inside
the worktree (`TMPDIR=./scratch`: `session_dir_test`/`turn_save_test`/`session_log_test` write their folders under the
temp dir). `engines/qfn/src/program/generate.cpp` cannot be compiled anywhere in this worktree - `strata/core/
session.hpp` includes `<cuda_runtime.h>`, which exists only outside it - so its syntax belongs to the manager's
`ctest` build; the CPU-visible signatures the fixes call are pinned in `scratch/check_disk_checks_api.cpp`, and what
each fix changed (or why nothing did) is in `FIX-REPORT.md`.

## Manager's card-test list (CPU-only here, so these are unverified on hardware)

1. `ctest` in `engines/qfn` (all of the above plus the GPU-side modules), then a `saguaro serve --batch` run on
   Qwen3.8-Flash-Next.
2. The incident shape: one long conversation in one batch slot (~40 turns), then a request whose history diverges at
   ~40% depth. Expect exactly ONE `saguaro serve: batch slot N: a ...-token prompt reuses ... first difference at P:
   prompt token X, conversation token Y` line and a re-read of ~32K or less (before: `0 reused`, ~200K re-read).
3. The same on the solo/main-session path (no `--batch`): the line reads `the main session's read`.
4. Session files, BOTH writers: (a) `SAVE <path>` - its `session saved N tokens, K of M checkpoints` line is that
   command's only, and K must be > 1 now; (b) the automatic flow the review caught - grow a long conversation in one
   slot or the main session, let the per-turn save (or a park that spills, low RAM) write it, then restart the server
   and return with a mid-history edit: the restored chain must hold the spread points, so the resume lands near the
   edit instead of at 0 (a one-checkpoint file shows as a full re-read with the rewrite note naming an LCP near the
   edit). Check the append (v3) file and the plain (v1/v2) file, and `SAGUARO_CKPT_SPREAD=0` as the A/B baseline;
   under RAM pressure expect one `session dir: spill|turn save carries the deepest checkpoint of N (...)` line.
5. RAM watch: several parked long conversations - parked images now carry ~T/32768 checkpoints (~118 MB each at this
   geometry) instead of one, so watch `parked=`, `snapshot_bytes=` and the `make_room`/`session_save_checkpoints`
   refusals against the `--conversation-cache-mib` budget; `SAGUARO_CKPT_SPREAD=0` is the A/B baseline.
6. `SAGUARO_SLOT_GRID=N` still behaves with the knob off; with the knob on the spread rule replaces its thinning -
   confirm a compaction-summary resume reads near its cut either way.

## Open questions

1. The note fires for *any* prompt >= 50K that reuses less than half of the deepest conversation it was compared
   against - including a genuinely new 60K conversation parked next to a bigger one (the log then shows LCP ~0).
   Cheap and one line, per the plan; should it be gated to "the slot/cache entry that claims this conversation"
   instead?
2. `tail = 2` (newest message starts kept in every keeper) is a constant; if the card tests show branches taken from
   a point deeper than the newest two being re-read, the fix is a `SAGUARO_CKPT_TAIL` knob rather than a bigger
   constant.
3. While the knob is on, `--prompt-cache N` no longer caps the main chain's checkpoint count (documented in
   `docs/SETTINGS.md`). The RAM floors and the save preflight bound it in practice; confirm that is the behaviour the
   manager wants versus "the larger of N and the spread set".
4. Session files now grow by ~118 MB per extra spread point (~+700 MB for the 208K example). If the session dir budget
   (`--session-dir-gib`/`--session-dir-files`) bites on the card box, the writer could keep every second point while
   the in-RAM chain keeps them all.
5. `slot_grid.hpp`'s bucket keeper is now reachable only with `SAGUARO_CKPT_SPREAD=0`; remove it once the card tests
   settle on the spread rule.
