# FIX-REPORT - `REVIEW-RESULT.md` (the Q11 FIX-FIRST round) finding by finding

Branch `saguaro/q1-q11-qfn-ckpt-spread`, review at `222386760` over `6e6422aa1`. Five commits, one per numbered
step below: `b7815aa55` (finding 1), `de7d6c529` (finding 2), `2a01943a0` (nit 3), `129cb2160` (nits 4 + 7),
`347b248aa` (the report §2 correction, with the §3/§card-test lines the same findings touched). Nothing else in the
review needed a change; what it verified good was re-verified by re-running the eight CPU modules it named, one at a
time, with the fixes in (table at the end).

**No GPU was used anywhere**: no CUDA/HIP binary was built or run, no engine, no server, no `nvidia-smi`. Everything
below is host code, host tests and docs. The engine build and every card test are listed for the manager at the end.

## 1. High - the two automatic session-dir writers still carried one checkpoint. FIXED (`b7815aa55`)

`spill_from` and `turn_capture` pre-selected `session_deepest_checkpoint(f.checks)` and handed the writer a
one-checkpoint chain, so `session_checkpoint_indexes` / `deepest_pick` / `picks_of` were handed one item and their
spread branch was unreachable there: the default `--session-dir` box - which restarts into what the per-turn save
(`SAGUARO_TURN_SAVE`, on by default) or a low-RAM spill wrote - came back with exactly the one checkpoint Q11 exists
to remove, and only `SAVE <path>` carried the set.

What changed: one helper, `disk_checks_of` (`engines/qfn/src/program/generate.cpp:11234`), used by both call sites
(`spill_from` at :11288, `turn_capture` at :11372). With the knob on it asks `session_save_checkpoints` - the same
call, and the same RAM preflight, the `SAVE` command uses - so the file carries `core::spread_keep`'s set:

* the preflight's `SessionSaveLive` is built for the place being written (`park_ss(f, 0)` plus every stage's running
  state, the token/image counts, the K/V source directory), lines copied from the `SAVE` block at :20646-20668;
  `admit` is `conversation_memory_admit` against `--conversation-cache-min-free-mib`, as there.
* **the low-RAM case the review pointed at** ("mind the spill's low-RAM preflight - that is presumably why they kept
  one"): on a refusal the writer still gets `session_deepest_checkpoint`'s one checkpoint - what these two sites did
  before, so a spill on a machine that cannot hold ~T/32768 points x ~118 MB keeps saving - and one line says so:
  `saguaro serve: session dir: spill carries the deepest checkpoint of 8 (not enough RAM for the spread set ...)`.
* `SAGUARO_CKPT_SPREAD=0`: straight to the deepest checkpoint, no preflight, no new line - byte-for-byte the old
  write. So is an empty chain, which is what a layer-split park hands a spill while the split holds the checkpoints.
* `f.checks` itself is untouched (copied, as before), so the park's own `MergeBack`/`drop_superseded` logic and
  `write_now`'s supersede chain are unaffected.

Stale comments the fix made false are corrected with it: `SessionDir::write_now`'s "the file itself holds only the
deepest checkpoint" (`include/strata/core/session_dir.hpp:86`), `SessionWriteOptions::deepest_checkpoint_only`'s
"write only the deepest checkpoint" (`include/strata/core/conversation_file.hpp:151`), `peek_of`'s
"(deepest checkpoint only)" (`src/core/session_dir.cpp:30`) and the spill's own header note. `peek_of`'s answer was
re-checked rather than changed: the file's deepest (newest, or deepest pinned) is always inside the carried set,
because the rule keeps the newest two and every pin, so the supersede index keeps matching what a reader finds.

What is deliberately NOT changed: the spill a **layer-split** park takes *after* its split. `park_body` moves
`f.checks` apart at `generate.cpp:11525` (`conversation_checkpoints_split`, which clears the vector at
`conversation_cache.hpp:202`), so the four later `spill()` sites (:11610, :11643, :11710, :11749) see an empty chain
and write the live state alone - exactly what they wrote before this fix, when `session_deepest_checkpoint` of an
empty chain was also null. The spill taken before the split (parking switched off, :11489) and every spill of a
single-stage park (no split at all, so the chain stays whole) do carry the set now. Selecting inside a split means
picking per stage's parallel list, which is a bigger change than this review round asks for, so the report states the
limitation (REPORT §2 "The three writers") instead of re-plumbing `park_body`.

## 2. Medium - `slot_grid_settle` fed `spread_keep` an un-ordered chain. FIXED (`de7d6c529`)

The rule anchors its targets at `lens[n-1]`; the slot's chain is not length-ordered, because a read appends its grid
points and then the message / turn checkpoints unconditionally (`generate.cpp:18551-18552`, and the same shape at
:19358-19359), so a slot whose last checkpoint was shallower than an older grid point stopped the walk at
`floor(lens[n-1]/spacing)*spacing` and dropped that point - a re-read gap of up to ~2x the spacing.

`slot_grid_settle` now `std::stable_sort`s its `cand` by `ids.size()` before the walk (`generate.cpp:17694-17703`),
the way the hand-off copy at :25193-25203 already does; stable, so an equal length keeps its place and the same item
wins a tie as before. It is inside `if (ckpt_spread > 0)`: `slot_grid_keep` works on lengths, not order, so
`SAGUARO_CKPT_SPREAD=0` settles exactly as it did.

Tested, because the settle itself lives in `generate.cpp` and cannot run on CPU: `conversation_cache_test`'s spread
block gained the precondition case (`conversation_cache_test.cpp:827-843`) - the slot's shape
`{32768..212992} + a 150000 turn checkpoint` fed as it comes leaves a kept gap above the spacing, ordered first it
does not.

## 3. Nit - `session_save_checkpoints` allocated before `admit`. FIXED (`2a01943a0`)

The `sel` pointer vector is gone (`conversation_file.cpp:1297-1309`): the peak is summed from the pick's indexes
through `session_save_peak_bytes_total`, which the header already advertised as allocation-free, so a refusal copies
nothing and the only thing allocated before the answer is the pick's own small index vector. `conversation_file.hpp`
now says precisely that instead of "nothing was allocated", and points a caller that must not allocate at all at
`session_save_selected` + `session_save_peak_bytes_total` (the reclaim probe's route, untouched). The number `admit`
is asked for is the same sum, which `conversation_file_test`'s `asked == need` still pins; the pointer-list overload
of `session_save_peak_bytes` stays (tests use it).

## 4. Nit - the tail checkpoint's priority while the knob is on. DOCUMENTED (`129cb2160`)

No code change: the review called it harmless while the chain is unbounded and asked for one SETTINGS sentence. The
`SAGUARO_CKPT_SPREAD` row (`docs/SETTINGS.md:2239`) now says the main chain's cap does not evict with the knob on and
the tail keeps no priority of its own (the off mode's "the tail leaves before a periodic one") - it rides in the
newest two. The same row also gained the fallback line from finding 1.

## 5. Nit - the note can name an unrelated conversation. NOT CHANGED (documented)

Left as the plan wrote it and as the review framed it: step 3 asked for a cheap diagnostic against "the deepest
conversation it was matched against", the gate is one condition on the read's own resume, and the review's own
suggestion ("gate on the entry that claims the conversation") is REPORT open question 1 - a behaviour change for the
card box to ask for, not a review-round fix. Cost per >= 50K request stays one `std::vector<int32_t>` copy (<= ~830 KB
at 208K tokens) and no token walk unless the condition holds. §3 of the report now records the trait, with the LCP ~0
example, so nobody reads a log line as "the client rewrote history" without checking which conversation it names.

## 6. Nit - the note is not gated by `SAGUARO_CKPT_SPREAD`. NOT CHANGED (agreed, documented)

Correct as it is: plan step 3 is an unconditional diagnostic and the review agrees. The one thing worth having was
the reading of the OFF-mode claim, so §3 now states it: `SAGUARO_CKPT_SPREAD=0` is retention-only-unchanged, the note
fires either way.

## 7. Nit - "T / N + 3" against a bound that reserves `+2+2+8`. FIXED (`129cb2160`)

`checkpoint_spread_tokens`' comment (`include/strata/core/conversation_cache.hpp:71-73`) now says the rule keeps
about T/N points and quotes what `spread_max_checkpoints` actually reserves: T/N + 12 (targets, the newest two, room
for pins).

## Report §2 and the card-test list. FIXED (`347b248aa`)

§2's "Session files (both formats)" claim is now true because finding 1 made it true, and the paragraph says which
writer hands the capture what. The batch-slot bullet gained the ordering, §3 the two note traits (5, 6), the commit
list the fix commits, and card-test 4 was rewritten: its `session saved N tokens, K of M checkpoints` line is the
`SAVE` command's only, so it must be run twice - once through `SAVE <path>`, once through the automatic turn-save /
spill restart with a mid-history edit, for both file formats, with the RAM-pressure line and
`SAGUARO_CKPT_SPREAD=0` as the A/B baseline.

## CPU runs (this round, one module at a time, `g++ -std=c++20 -I engines/qfn/include`, binaries under `scratch/`,
`TMPDIR=./scratch` so the folder tests keep their files in the worktree)

| module | result |
|---|---|
| `conversation_cache_test` | 4841 checks passed (4839 + the 2 ordering-precondition checks) |
| `slot_grid_test` | 25 checks passed |
| `conv_cache_test` | PASS |
| `conversation_file_test` (`-DSTRATA_NO_RLIMIT_TEST`) | 238 checks passed |
| `session_save_reclaim_test` | 124 checks passed |
| `session_log_test` | 73 checks passed |
| `turn_save_test` | 97 checks passed |
| `session_dir_test` | 86 checks passed |

`serve/qfn_engine.py` is still untouched in this range, so no re-extraction is owed (`engines/qfn/serve/server.py`
unchanged too). No secrets, no paths outside the repo, no Co-Authored-By / Claude-Session / Assisted-by lines;
`git status` clean.

One thing this worktree cannot do: `engines/qfn/src/program/generate.cpp` needs `<cuda_runtime.h>` (through
`strata/core/session.hpp`), which exists only outside the worktree, so it cannot even be syntax-checked here - unlike
the review's environment. Its three touched regions are the review's own suggested shape, every call it adds
(`session_save_checkpoints`, `session_deepest_checkpoint`, `checkpoint_spread_tokens`, `sample_host_memory`,
`conversation_memory_admit`, `SessionSaveLive`) is pinned for signature and type by
`scratch/check_disk_checks_api.cpp` (compiles clean against `strata/core/conversation_file.hpp`), and the
`SessionSaveLive`/`ConversationStateSizes` arithmetic is copied line-for-line from the working `SAVE` block in the
same scope. The manager's `ctest` build is the first real compile of it.

## Left to the manager - GPU (deliberately NOT run here)

1. `ctest` in `engines/qfn` on the card box: the eight CPU modules above (first real build of `generate.cpp`,
   `session_log.cpp`, `session_dir.cpp`, `conversation_file.cpp`) plus every GPU-side suite.
2. The report's card-test list (`REPORT-q11-qfn-ckpt-spread.md`, "Manager's card-test list"): the 15:32 shape on the
   batch path and the solo path (one rewrite note, a ~32K re-read), **item 4 in its new two-writer form** - the
   automatic turn-save/spill restart is exactly what finding 1 fixed and what the old item could miss - the parked-RAM
   watch against `--conversation-cache-mib` with the spread points (~118 MB each), and `SAGUARO_SLOT_GRID` off/on
   against `SAGUARO_CKPT_SPREAD=0`.
3. The finding-2 shape specifically: a long conversation grown in one slot over many turns, then a request that keeps
   only a prefix - the resume should sit within ~one spacing of the cut (before: up to ~2x).
4. Under RAM pressure, the new line `session dir: spill|turn save carries the deepest checkpoint of N (...)` should
   appear only when RAM is genuinely short, and the file it writes should still restore the conversation.
5. The report's open questions 1-5 stay open (note gating, `tail = 2`, `--prompt-cache` no longer capping the chain,
   session-dir budget growth, removing the bucket keeper).
