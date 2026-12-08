# REVIEW-RESULT - evict-skip-saved (1.3.5)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (3 work commits + the REPORT) against
`PLAN-evict-skip-saved.md` and `REPORT-evict-skip-saved.md`. The change is small, correctly scoped, and does what
the plan asks for the dominant case: an eviction / slot-overwrite / park-to-disk write (`turn == false`) is skipped
when the session folder already holds exactly the slot's current ids. Feature-OFF behaviour is unchanged, there are
no nested-lock / thread hazards, and the two CPU test modules named by the plan pass. The findings below are all
nits or an acknowledged plan deviation; none is a demonstrable correctness bug. The one item worth a decision before
production is #1 (checkpoints), flagged MEDIUM.

## Findings

### MEDIUM

**1. `already_saved` does not compare the checkpoint chain; the plan asked for it.**
`SessionDir::already_saved` (engines/qfn/src/core/session_dir.cpp:745-758) decides "already saved" from
`peek.cvec` (:752), `peek.live.ids` (:753) and `peek.live.imgs` (:754) only. It never looks at `peek.deepest` or
the file's checkpoint chain. The plan is explicit that the decision must cover "its identity + token count / ids
hash ... **including checkpoints the restore needs**" (PLAN-evict-skip-saved.md:2). Turn saves are written with
`wo.deepest_checkpoint_only = true` (session_dir.cpp:547), so the saved file carries the deepest checkpoint, and the
skip trusts that a matching live-ids implies a matching checkpoint chain. The REPORT acknowledges this (open
question #1, REPORT-evict-skip-saved.md:98-102) and argues it is safe because an evicted conversation is idle, so
no checkpoint is taken after its last turn save. That argument holds for the elastic-idle eviction case (the 419/423
the plan targets), and I could not construct a concrete path where live ids stay equal while the slot's checkpoint
chain grows past the file's. But the invariant "ids equal => checkpoints equal" is neither enforced nor tested, and
it is the load-bearing assumption of the whole skip. Before leaning on this in production, either (a) compare
`SessionPeek::deepest` against the slot's deepest checkpoint (the peek already carries its ids), or (b) add a test /
assert documenting that a conversation's checkpoints cannot change while its live ids are stable. As it stands the
implementation is looser than the plan's literal spec.

### LOW / nits

**2. `turn_in_flight` header comment over-promises vs. its implementation.**
The declaration's comment says "Whether a turn save for `track` is still **queued or being written** (the writer has
not landed it yet)" (engines/qfn/include/strata/core/session_dir.hpp:211-212). The implementation
(engines/qfn/src/core/session_dir.cpp:760-766) only scans the `turn_jobs_` queue; it does not consult `turn_busy_`
(set/cleared at session_dir.cpp:543/557) nor a track whose file is in `State::writing`. A turn save already popped
and mid-write is therefore NOT reported. The REPORT is candid about this (open question #2, REPORT:103-106) and it
is safe - such a `persist_slot` falls through to a redundant-but-harmless write - but the header should say "queued"
(or the implementation should also check the writing state) so the comment does not overstate the guarantee.

**3. The REPORT's `session_dir_test` check-count is wrong.**
REPORT-evict-skip-saved.md:68 says the suite went "184 -> 186 ... **+2** from the new in-flight cases". The diff
actually **adds 12 `check(...)` calls and removes none** (verified against the diff; the `check` helper increments
once per call, session_dir_test.cpp:25-27), and the suite now prints 186 - so the baseline was **174** and the delta
is **+12**, not "184, +2". The coverage itself is fine (the 12 checks do cover the plan's decision table); only the
REPORT's arithmetic is off. Worth correcting so the record is accurate.

**4. Two small test-coverage gaps (not blocking).**
- The positive `already_saved` case is exercised only with a **null track** - the "any file of the folder" branch
  (session_dir_test.cpp:1212). The "track names a specific file" branch (`track->path` non-empty,
  session_dir.cpp:751) is never matched positively in a test.
- The skip block in `persist_slot` itself (engines/qfn/src/program/generate.cpp:17635-17649) has **no CPU test**;
  the unit tests cover the two `SessionDir` decision methods in isolation, and the integration is left to the card
  script. That is acceptable per the plan ("CPU unit tests for the 'already saved' decision" + a manager card
  script), but it means the wiring in `persist_slot` is only exercised on a real card.

## Verified clean (no finding)

- **Feature OFF is byte-identical.** `sdir` defaults to null (generate.cpp:11631) and is assigned only inside the
  `--session-dir` block (generate.cpp:17759). The new block is guarded by `if (!turn && sdir)`
  (generate.cpp:17635), so with the folder off the path through `persist_slot` is unchanged; with it on, behaviour
  changes only when a skip actually fires.
- **Exit save is untouched.** It hands `persist_slot` `turn == true` (generate.cpp:26789) and pre-filters with its
  own `on_disk` check (generate.cpp:26740-26743: `track && !broken && tokens == ids.size() && dirty == INT64_MAX &&
  ids == ids`). The new block is `!turn`-only, so the exit path is unaffected - the REPORT's claim checks out.
- **Solo (main-session) park does not share `persist_slot`.** It goes `spill_current` -> `spill_from` directly
  (generate.cpp:11981-11986, 11989); `persist_slot` is batch-slot-specific (indexes `bs[b]` / `turn_slot[b]`). The
  plan's "same check ... **if they share persist_slot**" condition therefore does not hold, and the REPORT's
  reasoning is accurate. (Note for scope: the solo park gets no skip - fine here, since the plan scoped the fix to
  `persist_slot` and the proven stall was a batch-slot eviction.)
- **Locks / threads.** `already_saved` and `turn_in_flight` each take the non-recursive `mu_` once via `lock_guard`
  (session_dir.cpp:748, 762) and call no other locking member, so there is no nested acquire. They are called from
  the serve loop, which holds no `SessionDir` lock; the new `fprintf`s run after the methods return (lock released),
  so nothing logs under `mu_`. No deadlock or data race introduced.
- **stdout/stderr interleaving.** The two new lines use the existing `std::fprintf(stderr, ...)` single-line pattern
  already used throughout `persist_slot` (generate.cpp:17639, 17644); `why` is always a string literal at the call
  sites, and the format specifiers match (`%d`, `%zu`, `%s`). No new interleaving hazard.
- **Generated file.** `serve/qfn_engine.py` is not in the diff and contains zero references to the changed symbols
  (`already_saved` / `turn_in_flight` / `persist_slot`); the change is internal C++ (two `SessionDir` methods + a
  `persist_slot` check) with no Python-interface surface, so there is nothing to regenerate. (Aside: that file's own
  header says "This file is the source: edit it directly", which differs from the "generated" framing in the brief -
  moot here since it is untouched and unaffected.)
- **Build is clean and the change is really compiled in.** `generate.cpp.o`
  (scratch/build-qfn-cuda/.../generate.cpp.o, 13:39) is newer than `generate.cpp` (12:44) and contains both new log
  strings; `scratch/build-generate-obj.log` shows a clean compile whose only warning is the pre-existing unused
  `w` at generate.cpp:17535, outside the ~17631 edit.
- **CPU tests pass (rebuilt, run one at a time, no GPU).** `session_dir_test`: 186 checks passed; `turn_save_test`:
  97 checks passed. The new `evict-skip-saved` block (session_dir_test.cpp:1189-1247) covers the plan's decision
  table: same length -> skip; longer / shorter / different ids / different cvec -> write; queued turn job ->
  `turn_in_flight` true; different track / null / nothing queued -> false.
- **Skip cannot strand a conversation.** A file a held turn track points to is protected from eviction
  (`evictable_locked`, session_dir.cpp:1250-1251), so the "already saved" file a skip relies on is not deleted out
  from under the slot while its track is held.
- **No paths outside the repo, no secrets.** The production change hardcodes nothing external; the test uses
  `fs::temp_directory_path()` (standard, removed with `fs::remove_all`). No keys/tokens in the diff.

## GPU runs left to the manager (none performed here)

Per the brief I ran no CUDA/HIP binary and no engine. Left to the manager, as the REPORT lists:
- The card check `scratch/evict-skip/run.sh <engine-log>` (agent-like `--batch` slots, `SAGUARO_ELASTIC_IDLE=1
  SAGUARO_ELASTIC_IDLE_S=300`, `--session-dir`): expect many `no write` lines, no `wrote (directly` for unchanged
  conversations, and the 17.8 s-class all-slot gap gone.
- A real-card eviction confirming VRAM is still freed when the write is skipped (`eidle_tick` proceeds to give the
  VRAM back and print `BIDLE`).
- Given finding #1, a card pass that specifically exercises an evicted conversation whose checkpoint chain could
  differ from its last turn save (or confirmation the invariant holds) would close the one MEDIUM item.