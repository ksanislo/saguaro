# REVIEW-RESULT - ckpt-usage (review of ec20e9978..HEAD on saguaro/q1-ckpt-usage)

VERDICT: MERGE-WITH-NITS

The diff is two commits over `ec20e9978` (saguaro/dev): `df345fafe` (step 2: always-on checkpoint-use telemetry - 3 engine files, +213/-3) and `2f2ee357c` (step 3: REPORT-ckpt-usage.md, force-added past the shared exclude per the house way, disclosed in the report itself). Step 1 is analysis and changes no files, as the report says. The telemetry is logging-only and verified behaviour-neutral; the step 1 answer (the segment encoder `c4f0b3254`, not an engine change, flipped `(checkpoint)` to `(live)`) is code-verified against this tree and its git history. Five nits (N1-N5 below), none blocking. No GPU was run in this review (no CUDA/HIP test binary, no engine, no nvidia-smi); GPU tests are left to the manager at the end.

## What was verified

### Step 1's analysis (REPORT-ckpt-usage.md, checked against the tree and history)

- The restore log line is byte-identical across the tags: `v1.3.3` prints it at `generate.cpp:22331`, `v1.3.4` at `:22998` (same format string, line moved only) - verified with `git show <tag>:... | grep`. `(live)` is not a rename, as claimed.
- The `v1.3.3..v1.3.4` `generate.cpp` diff has **no hunk between old lines 20585 and 23586** (the last hunk before the gap is the eidle region at `@@ -20585`): the request-start match + restore + park region - including the log line (old 22331), the `conversation_prefix`/`best` callers and the `incoming_live`/`from_live` assignments - is untouched. (The report says "old ~20595-23586"; see N3.)
- `conversation_cache.hpp` in `v1.3.3..v1.3.4` gained only bl31's `hold_growth` (4 hunks, all hold_growth); `conversation_prefix`/`best` unchanged (zero mentions in the diff).
- `turn_capture`/`TurnHold`/`live.swap`/`park_body` appear in no `v1.3.3..v1.3.4` hunk of `generate.cpp` - the turn-save capture did not change.
- Ancestry and dates all check out: `c4f0b3254` (2026-12-06 11:56) is an ancestor of `v1.3.4` and **not** of `v1.3.3` (`git merge-base --is-ancestor`, both directions); `92b457276` 11-05, `ed1bb3ec4` 11-28, `561d55be7` 12-03 (all predate `v1.3.3` at 12-05 23:30); `v1.3.4` tagged 12-06 23:46. The report's timeline table is exact.
- The mechanism claims read correctly against the code: `conversation_prefix` is all-or-nothing (`conversation_cache.hpp:276-289`, `std::equal` over the whole saved run, 0 otherwise), `best()` considers the whole `e.live` then shallower checkpoints (`:451-475`), the engine saves prompt+reply with reasoning at the token-id level (`live.swap(consumed)` `generate.cpp:26174`, turn save `:26628-26629`, `write_turn` `:12040`). Both of the plan's hypotheses are indeed wrong, as the report concludes.
- The report's caveat is honest: the production logs (`/opt/llm/...`) are outside the worktree, so the 12-06/12-07 counts are the plan's/manager's numbers, not re-derived here. Nothing in-worktree contradicts the conclusion.

### Step 2's code (commit `df345fafe`)

Every file:line citation in the report was checked against HEAD and is exact: `CkptUsage` struct `generate.cpp:11733-11742`, `live_since` `:11743`, kind enum `:11744`, `ckpt_use` lambda `:11748-11775`, emission at slot `:22923`/`:23258`, borrow `:23002`, ram/disk `:23081`, pin `:23288`, chain `:23292`, `ckpt_use_counted`/`ckpt_use_serial` `:22429-22430`, hourly summary `:20937-20949`, `w_park` `:12328-12329`, `w_save` `:12038-12039` (turn save) and `:11896-11897` (spill), the nine `live_since` stamps `:12397/:22032/:22927/:23008/:23087/:26179/:26193/:26220/:26263`, `SavedConversation.saved_at` `conversation_cache.hpp:245`, `Match.parked_at` `:317`, `best()` filling it `:469`, `session_dir.cpp` stamp `:1075-1082` called at both success returns `:1083`/`:1107`, `own_rewind` at `engines/qfn/include/strata/program/conv_cache.hpp:209-211`.

- **Correctness.** The counters ride existing decisions; no control flow changes. The one restructured call - `if (sdir->write_now(...))` at `generate.cpp:11895` - makes the same call as before, only consuming the result. `own_rewind_hit` (`:22777-22781`) mirrors the park decision's rule (`:22794-22797` via `conv_cache::own_rewind`, slack 1024) minus its park-specific guards, exactly as documented, and feeds only counters/lines. The once-per-use guarantee holds: every settle site sets `ckpt_use_counted` (`:22926`, `:23006`, `:23083`, `:23261`) and the fallback (`:23283-23293`) covers pin/chain/live only when unset; `from_live` is set at `:22442` (in-place continuation - counted as `use_live`), `:22915` (slot - counted at `:22923`) and `:23134` (incoming - counted at `:23081`), so no request is double-counted. The RAM age path is consistent: `ckpt_use_serial != 0` is only set where the entry came from `parked` (`:22636`, `:22841`, the latter via `index_of(parked.serial)`), so `parked.parked_at` always refers to the same entry; the disk-fetched-RAM case leaves serial 0 and reports `age_s=-1`. `saved_at` is runtime-only - it appears in no serializer (grep over `session_file.cpp`/`session_log.cpp` and the headers: no other reader/writer). The `stamp()` conversion in `session_dir.cpp:1075-1082` is the portable now-against-now move, error-code guarded, and `read_file` is const-clean (it touches only its parameters).
- **Feature-OFF behaviour.** The feature has no OFF switch - the plan demands always-on - so the requirement reduces to "no behaviour change at all", which holds: the diff adds only counters, stderr lines and inert stamps; no decision, ordering, lock or I/O changes (the `write_now` wrapper above is the only touched call).
- **Locks/threads/stdout.** No new locks anywhere in the diff (no `lock_guard`/`mutex`/`atomic` added), so no nested-acquire question. The single-thread claim checks out: every `ckpt_usage`/`live_since` mutation is on the serve thread - the request path (`:22429`+), `park_tick` called only from the serve loop (`:21511`, `:21541`, `:25770`), and `turn_capture`'s callers are all serve-thread (request path `:26646`, exit `:26956`, and `persist_slot` at `:17729` whose callers `:16041/:18843/:19606/:21187/:21326/:21386/:23787/:26453/:26962` are all admission/serve-loop/request paths); the session-dir writer thread never touches the counters (the hand-off at `:12040` counts before the move). Each line is one `fprintf` - no stdout/stderr line interleaving beyond the pre-existing shape; no new stdout writes.
- **Generated file.** `serve/qfn_engine.py` untouched (the diff touches exactly 3 engine files + REPORT); the generator rule is not engaged.
- **Hygiene.** No new `getenv` reads (no switch-classification debt for `tools/test_repeatable_switches.py`), no secrets, no absolute paths in code; the only out-of-tree path mention is the REPORT's `/opt/llm/...` data provenance, matching the plan's own citation.

### Tests

The plan names no test module ("serve tests CPU-only" is a constraint); the four C++ targets below are the coder's, re-run here one at a time (build confirmed current with `nice -n 19 cmake --build`, nothing recompiled; `TMPDIR` kept in-worktree):

| test | result |
|---|---|
| `conversation_cache_test` | 4841 checks, rc=0 |
| `session_dir_test` | 174 checks, rc=0 |
| `session_log_test` | 77 checks, rc=0 |
| `turn_save_test` | 97 checks, rc=0 |

All four match the report's numbers. They exercise the changed files (`best()`'s new `parked_at` fill, `read_file`'s new stamp) but assert nothing about `saved_at`/`parked_at` themselves, and the `ckpt_use`/`ckpt_summary` lines live in the serve program, which no CPU test drives - the report discloses both and leaves the GPU runs to the manager (below). `generate.cpp.o` in `scratch/build-ckpt-cuda` (CUDA sm_75, nvcc 13.1) is newer than `generate.cpp`, corroborating the report's "compiles clean, 1 pre-existing warning": the warning is the unused `w` at `generate.cpp:17607` (verified unused in its block `:17606-17640`; base code, outside the diff's ranges). Serve-side Python tests are unaffected - no `serve/*.py` changed.

### Git hygiene

Branch `saguaro/q1-ckpt-usage` based on saguaro/dev at `ec20e9978` (merge-base verified); `df345fafe` touches exactly the 3 named engine files; `2f2ee357c` is the REPORT alone; no attribution lines in either message; worktree clean; `PLAN-ckpt-usage.md` uncommitted. The exclude lines the report cites are exact (verified the house way, `git check-ignore -v --no-index`, without reading the shared file): `REVIEW-RESULT.md` :42, `REPORT-ckpt-usage.md` :729, `PLAN-ckpt-usage.md` :728. The REPORT-commit-vs-plan-rule conflict the report flags (plan says never commit REPORT/PLAN, the task said commit the REPORT) is resolved per the task and the house precedent (`2b175dccd`, `bb1249786` did the same, both disclosed) - accepted, and the report flags it for the manager as it should.

## Findings (by severity)

No HIGH or MEDIUM findings. Five nits:

- **N1 (LOW, telemetry edge case)** `generate.cpp:23081-23083`: the ram/disk `ckpt_use` line is printed with `incoming_tokens` **before** the paused-chunk cap at `:23116-23129` lowers it to `pause_pos` (and trims `live`/`checks`), while the actual resume (`:23133`) uses the capped value. In the rare "prompt branches inside a parked conversation's paused chunk" case the line's `tokens=`/`gap=` overstate the real resume and `sub` (`:23067-23071`) can misclassify first/deep. Logging-only; the decision path is untouched. A follow-up could move the line below the cap or print both.
- **N2 (LOW, summary timing)** `generate.cpp:20926-20929`: the hourly `ckpt_summary` lives in `park_tick`, which returns early while `park_busy` is set and on the 1 s throttle. Under sustained load the summary can slip past the hour mark; counters keep accumulating, so nothing is lost - only late. Self-correcting; noting it so a week of logs is read with that in mind.
- **N3 (LOW, report wording)** `REPORT-ckpt-usage.md:44`: "the hunks jump from old 20595 to old 23586" - the last hunk before the gap actually starts at old 20585 (`@@ -20585`, the eidle region), so the untouched span is ~20591-23586. The substantive claim (the match/restore/park region is untouched) holds exactly; the figure is off by ~10 lines and was tilde-qualified.
- **N4 (INFO, redundancy)** The `rewind=` field is always 0 on every line except `kind=chain`, because `own_rewind_hit` excludes incoming/borrow/pin/from_live/slot (`generate.cpp:22777-22780`). Harmless; the hourly `rewind=` counter covers all cases.
- **N5 (INFO, cosmetic)** Disk `age_s` can go negative when a session file's mtime is ahead of the local system clock (skew between writers): `session_dir.cpp:1075-1082` stamps from mtime, `generate.cpp:23074-23078` subtracts without clamping. Cosmetic only.

## GPU / production tests left to the manager

The report's list stands (REPORT-ckpt-usage.md:196-206), re-verified as sensible:

- Finish the full CUDA sm_75 `strata` link (`scratch/build-ckpt-cuda` is configured; `generate.cpp.o` compiles clean).
- Run the engine on GPU with a loaded Qwen4 model so the lines fire in the real request path: a multi-turn request that parks and restores (`kind=ram`/`disk`, and `sub=live` with `gap=0` would corroborate the step 1 answer), two concurrent requests sharing a prefix (`kind=borrow`), a fork or re-rendered tail (`sub=deep`), a batch-slot request (`kind=slot`), and a run past an hour boundary (`ckpt_summary`).
- On a HIP box: rebuild and re-check `generate.cpp.o` for HIP-side warnings/errors.
- Production: collect a week of `ckpt_use`/`ckpt_summary` lines per the report's "data to collect" section for Ken's checkpoint-policy decision (the `sub=first` hash question the report raises is a fair follow-up - the engine logs `serial=` but not the prompt hash).

## Run rules honoured

Read-only review: no code edited, nothing committed except this file (force-added past the shared exclude that names it at :42, the house way - `0cf19f656`, `8bbfe36af`, `4138a2bfb`, `65a15b912` did the same); no GPU anything (no CUDA/HIP test binary run, no engine, no nvidia-smi - the only builds were the already-current CPU test targets, incremental, `nice -n 19`); stayed inside the worktree (the shared exclude queried through `git check-ignore`, never read; nothing outside it read, listed or written); relative paths only, no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; ran unattended; scratch files (`scratch/diff-*.txt`, `scratch/test-*.out`) under `scratch/` only; no attribution lines in the commit.