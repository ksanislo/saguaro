# Review of `df410dc9e..HEAD` (Q11 — `SAGUARO_CKPT_SPREAD`, the spread checkpoint retention + the rewrite note)

**FIX-FIRST** — the rule, the wiring and the OFF switch are correct and CPU-tested, but the report's
"session files carry the spread set" claim is only true for the explicit `SAVE <path>` command: the two
automatic session-dir writers still hand the writer a one-checkpoint chain, so the default `--session-dir`
restart flow returns exactly the one checkpoint Q11 exists to eliminate. One commit at those two call
sites (and a corrected report §2) turns this into a merge.

Scope reviewed: `git diff df410dc9e9ae910821a74420ab192da21c1d000f..HEAD` (19 files, +835/−68) against
`PLAN-q11-qfn-ckpt-spread.md` and `REPORT-q11-qfn-ckpt-spread.md`. Working tree clean at `6e6422aa1`.

## High

1. **Session-dir files written automatically still carry only the deepest checkpoint — the report overclaims.**
   `engines/qfn/src/program/generate.cpp:11230` (`spill_from`, the park/low-RAM spill) and
   `engines/qfn/src/program/generate.cpp:11315` (`turn_capture`, `SAGUARO_TURN_SAVE`, **on by default**)
   both pre-select with `session_deepest_checkpoint(f.checks)` and pass that single checkpoint as the
   writer's chain. The spread-aware selectors the report lists (§2 "Session files (both formats)… the whole
   spread set") — `deepest_pick` (`engines/qfn/src/core/conversation_file.cpp:737`) and the reworked
   `picks_of` (`engines/qfn/src/core/session_log.cpp:138-149`) — then correctly ask
   `session_checkpoint_indexes` for the spread set, but their production input is already reduced to one
   item, so the spread branch is unreachable there (the `session_log.cpp` rework is exercised only by
   tests). Only the serve `SAVE <path>` command (`generate.cpp:20628` → `session_save_checkpoints`)
   actually writes the spread set today. Consequence: a long conversation saved by a turn save / spill and
   restored after a restart comes back with one checkpoint — the report's own §1.4 "the same hole, deeper"
   survives on the auto-save flow, and plan step 2's "carried into parked images and session files" is met
   only for parked images (they carry the whole chain, `generate.cpp:11471`) and for command-saved files.
   The manager's card-test #4 can also miss it: its `session saved N tokens, K of M checkpoints` line is
   the command path. Fix: pick with `session_checkpoint_indexes`/`session_save_checkpoints` at both call
   sites (mind the spill's low-RAM preflight — that is presumably why they kept one), or state the
   limitation in the report and `docs/SETTINGS.md`.

## Medium

2. **`spread_keep`'s documented ASCENDING precondition is violated by the slot-settle caller.**
   The rule (`engines/qfn/include/strata/core/conversation_cache.hpp:81-111`) anchors its targets at
   `lens[n-1]`; the slot chain is not length-ordered — the read appends grid points, then the message and
   turn checkpoints unconditionally (`generate.cpp:18483-18485`, `19290-19292`), so the last item can be
   shallower than an older grid point. `slot_grid_settle` feeds that order straight in
   (`generate.cpp:17636-17640`); the hand-off copy knows this and sorts first (`generate.cpp:25125-25141`),
   settle does not. Effect: when the slot's last checkpoint is below the deepest kept grid point, targets
   stop at `floor(lens[n-1]/spacing)*spacing` and that deeper grid point is dropped, opening a re-read gap
   of up to ~2× the spacing (~65K at the defaults instead of ~32K — still bounded, never 200K). Sorting
   `cand` in settle (as the hand-off does) restores the documented guarantee.

## Low / nits

3. `session_save_checkpoints` now allocates the `sel` pointer vector **before** `admit`
   (`engines/qfn/src/core/conversation_file.cpp:1297-1306`), while the header still promises "On a refusal
   nothing was allocated" (`engines/qfn/include/strata/core/conversation_file.hpp:256-262`). The reclaim
   probe path itself remains allocation-free as advertised; either fix the comment or pick without the
   temp vector.
4. With the knob on, the main-chain block (`generate.cpp:12053-12077`) ignores the tail-checkpoint
   priority (`tail_ckpt_len`, "the tail leaves before a periodic one" — `conv_cache.hpp` policy) — the tail
   simply rides in the newest-two. Harmless while the chain is unbounded, worth one SETTINGS sentence.
5. The main-read snapshot can name an unrelated conversation: every ≥50K request copies the deepest of
   live/chain/slots/parked/`fetched` (`generate.cpp:21341-21353`, `ConversationCache::longest_cvec`
   `engines/qfn/include/strata/core/conversation_cache.hpp:497`) before the note
   (`generate.cpp:22031`); a genuinely new 60K prompt beside a parked 200K one logs a line with LCP≈0 on
   every request. Already the report's open question 1; consider gating on the entry that claims the
   conversation. Per-request cost is one ≤ ~830 KB copy, no token walk unless the condition holds.
6. The step-3 note is not gated by `SAGUARO_CKPT_SPREAD` — it fires with the knob off too. That matches
   plan step 3 (an unconditional diagnostic), noting it only so the OFF-mode "unchanged" claim is read as
   retention-only.
7. Cosmetic: the `checkpoint_spread_tokens` doc says "at most about T / N + 3"
   (`conversation_cache.hpp:71-72`) while `spread_max_checkpoints` reserves `+2+2+8`
   (`conversation_cache.hpp:117-121`).

## Verified good (with the checks that back them)

- **Rule + invariance**: `spread_keep`'s greedy cursor keeps ≥ one item ≤ every reachable target whatever
  the order (items skipped at a deeper target are above all shallower targets), so coverage survives
  finding 2's mis-ordering; a removed unselected item never flips a kept item's answer, which is what makes
  the re-questioning erase loop in `session_save_reclaim`
  (`engines/qfn/include/strata/core/session_save_reclaim.hpp:20-62`) exact in both rules; its tie/unsorted
  fallback agrees with `session_checkpoint_indexes` (`engines/qfn/src/core/conversation_file.cpp:1225-1251`).
- **OFF byte-identity**: spread block skipped (`generate.cpp:12053`), settle/grid_at/hand-off conditions
  reduce to `slot_grid_buckets >= 2` and call the old `slot_grid_keep`/`slot_grid_new`
  (`generate.cpp:17639, 17975-17984, 25114-25141`); `session_max_ckpt_count` returns the old
  `max(prompt_cache, 1)` when off (`generate.cpp:330-334`) at all five read-limit sites (16808, 16813,
  20726, 20729, 20738); `session_checkpoints_to_save`/`deepest_pick`/`picks_of` reduce to the old
  pinned-wins-deepest choice (`conversation_file.cpp:1257-1273`); `session_save_peak_bytes(ptr)` is the
  old formula through the new total (`conversation_file.cpp:1275-1294`); `--prompt-cache 0` still means no
  checkpoints (`checkpoint_at` returns early at `generate.cpp:11918`).
- **Root/pin semantics preserved**: the solo chain passes `conv_cache::root_index` (which pins item 0 when
  there is no system-prompt root, `conv_cache.hpp:104-109`), matching `eviction_victim`/`spread_victim`
  (#2228); the file pick and the slot keeper take the no-extra-pin default, matching the old file choice.
- **Locks/threads/stdout**: no new locks, no nested acquire; `checkpoint_spread_tokens` is a function-local
  static (thread-safe init); the note is one unbuffered `fprintf(stderr, ...)`
  (`engines/qfn/include/strata/program/conv_cache.hpp:259-275`), consistent with the neighbouring serve
  lines; `.c_str()` of the temporary slot-label strings lives to the end of the full-expression; the parked
  pointer from `longest_cvec` is copied before anything can evict (snapshot block, `generate.cpp:21341`).
- **Generated file**: `serve/qfn_engine.py` and its only source `engines/qfn/serve/server.py` are untouched
  in the range (`git diff` empty; `tools/saguaro/extract_qfn_engine.py:9`), so no re-extraction is owed.
- **Tests really exercise the change**: the new cases pin the kept-set arithmetic, start-anchor stability,
  pins/root, the off rule, `spread_grid_new`, the file pick, the reclaim set and the LCP/condition
  boundaries (`conversation_cache_test.cpp:782-846`, `slot_grid_test.cpp:53-74`,
  `conv_cache_test.cpp:436-462`, `conversation_file_test.cpp:338-378`, `session_save_reclaim_test.cpp:113-140`);
  four suites pin `SAGUARO_CKPT_SPREAD=0` at `main()` start before the knob's first read.
- **Hygiene**: no secrets, no paths outside the repo in the diff; commit messages carry no
  Co-Authored-By/Claude-Session/Assisted-by trailers; `git status` clean.

## CPU test modules run (this review, one at a time, `g++ -std=c++20 -I engines/qfn/include`, binaries under `scratch/`)

| module | result |
|---|---|
| `conversation_cache_test` | 4839 checks passed |
| `slot_grid_test` | 25 checks passed |
| `conv_cache_test` | PASS |
| `conversation_file_test` (`-DSTRATA_NO_RLIMIT_TEST`) | 238 checks passed (1 m 19 s) |
| `session_save_reclaim_test` | 124 checks passed |
| `session_log_test` | 73 checks passed |
| `turn_save_test` | 97 checks passed |
| `session_dir_test` | 86 checks passed |

`engines/qfn/src/program/generate.cpp` additionally passes `g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION=...`
(host compiler only; no GPU code was built or run, and nothing here touched a card).

## Left to the manager (GPU — deliberately NOT run here)

- `ctest` in `engines/qfn` on the card box (the eight modules above plus all GPU-side suites).
- The report's card-test list 1-6 (`REPORT-q11-qfn-ckpt-spread.md:182-198`): the 15:32 incident shape on the
  batch and the solo path (one rewrite note + a ~32K re-read), the session-file round-trip (finding 1 makes
  the v3/append item fail until it is fixed — test it both via `SAVE <path>` and via the automatic
  turn-save restart), the parked-RAM watch with `--conversation-cache-mib`, and `SAGUARO_SLOT_GRID` off/on
  against `SAGUARO_CKPT_SPREAD=0`.
