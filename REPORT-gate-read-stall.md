# REPORT-gate-read-stall - the 1.3.5 stall gate: the cause of each gap, the fix that closes it, what the cards must confirm

Task: execute `PLAN-gate-read-stall.md` - the 1.3.5 RELEASE BLOCKER where the no-hard-stalls gate
(`tools/card_tests/stall_gate.sh`) FAILS on mortar and Paul - then write and commit this report.  Base:
`saguaro/q1-int-135e` (the 1.3.5 tree), fast-forwarded to its tip `5172c5b1f` before any work.  Branch:
`saguaro/q1-gate-read-stall`.  **This report is the fix round's update** (the plan's MANAGER note of 12-08 13:42:
"Update REPORT"): the manager's CORRECTION (13:10) and MANAGER FINDING (13:20) re-read the evidence logs and
superseded the round's first explanation of the gaps - 3 of the 4 were idle time the detector counted as stalls,
and the real gap was one 16K prompt chunk read beside live slots.  The fix round landed the CORRECTION's items
(a)-(d); the read-beside engine change the first round built was DROPPED under (c) because (b) does not need it.

| commit | what |
|---|---|
| `5172c5b1f` | the base tip's cherry-pick of `d047c29e0`: build_prompt's second sizing pass cast the scaled length to int (the workload fix) |
| `e4e8e757f` | the round's engine: read-beside on a single card (`SAGUARO_READ_BESIDE`) + the detector's read labels (TODO 2+3) - **the read-beside half dropped by `74c515898` below; the labels stay** |
| `63442cfb3` | the gate's analysis test: the detector's read phase markers, on mock engine lines (TODO 4, the label) |
| `0cf0296e5` | docs: the `SAGUARO_READ_BESIDE` row + the two guard lists - **reverted with the switch by `74c515898`** |
| `c5ee6ab20` | the 1.3.5 `CHANGELOG.md` line - **rewritten to the final state by `74c515898`** |
| `00801cfe8` | this report's first version |
| `481f3bc4a` / `565d65a60` / `ea0cfe7fc` | the review-fix round: the N1 mock line, the N2 monitor regex, the first FIX-REPORT |
| `3fbae97cc` | **fix round (a)**: idle gaps are not stalls - the detector restarts its gap at the admission that ends the engine's idle stretch (detector + stall_gate.py + unit test) |
| `945e2e1dd` | **fix round (b)**: a beside read's chunk is capped to ~1 s while >= 1 slot answers, labelled `prompt chunk beside` (pure cap + unit test) |
| `74c515898` | **fix round (c)**: drop the read-beside engine change - (b) does not need it; the docs row, the two guard entries and the CHANGELOG line follow the switch |
| `47dce0a22` | **fix round (d), item 5**: the test copy writes NOTHING into the install - every state path moves under `--out`, and a copy that still points into the install refuses to start |
| (this file) | the report, updated for the fix round (tracked; a named-path add updates it past the shared `info/exclude`, the house way); the PLAN left uncommitted |

No GPU of any kind was touched in any round: no CUDA/HIP binary, no engine build or run, no `nvidia-smi`.  Every
test below is CPU-only, with `CUDA_VISIBLE_DEVICES` empty.  The card work is the manager's (the last section).

---

## 0. The evidence, and what could not be read

The plan points at `/data/llm/logs/stall-watch/gate-20261208/{mortar,paul}/` (`engine.log`, `serve.log`,
`config.json`, `card.res`) as the evidence to read first.  **Those logs are outside this worktree and were not
readable from it** (the run rule is to stay inside the worktree).  The round's first version of this report
rested on the log lines the plan quotes plus the code, and marked every inference as such.

**The manager then read the logs directly** (the plan's CORRECTION 12-08 13:10 and MANAGER FINDING 12-08 13:20,
quoted in `PLAN-gate-read-stall.md`, which is in the worktree).  Those readings are the evidence this report now
rests on, and they supersede the round's first explanations of mortar `:291` and Paul `:646`/`:681`:

- **Paul `:681` (113,306 ms)**: slot 0's answer ended 10:27:11.166 and no slot decoded until 10:29:04 - the
  workload's pause.  **Idle time, not a stall.**
- **Paul `:646` (55,871 ms)**: slot 1's answer ended 10:26:11.912; slot 0 took the 90K at 10:27:06.955 - nothing
  decoded between.  During the read itself slot 1 DID decode beside it (10:25:59-10:26:11, 5 tok/s): **the read
  already went beside.**
- **mortar `:291` (10,051 ms)**: slots 0/1/3 all ended 11:22:53.17; slot 2 took the 90K at 11:23:03.10 - nothing
  decoded between.  **Idle time, not a stall.**
- **mortar `:253` (3,176 ms, `slot grow or end`) - the REAL gap**: one 16K prompt chunk read beside live slots
  0/1/3 (decoding at 5.6-8.2 tok/s).  The slots get a window only BETWEEN chunks: last window 11:22:48.386, the
  chunk's 'KV staged this read' 11:22:53.041.  `'slot grow or end' is the wrong label` (it named the next wrapped
  operation to exit, not the chunk that held).

---

## 1. The cause of each gap (final)

**Three of the four gaps were the detector counting idle time as a stall.**  The mechanism, verified at the code:
the detector's gap is measured from the last COMPLETED batch window (`window_done`, `generate.cpp:17128` et al)
and is never reset while the engine sits idle; `sl.active` goes true at ADMIT - before the request's first window
- and false when the answer ends; the "slots were decoding" predicate is `any b.active || pipe_inflight()`
(`generate.cpp:17496-17499`: the loop over the slots, then `return pipe_inflight()` - a pipelined group in flight
counts as decoding too, which is why (a)'s `was_idle` rule reads this predicate rather than `batch_on()` alone).
So when a request arrives after a pause, its slot is already active, and the first
wrapped operation that exits sees a gap spanning the whole idle stretch with `decoding` true - `stall_due` fires
(`stall_watch.hpp:42-47`) and names that operation.  The gate side added nothing: `stall_gate.py` parses every
detector line verbatim and FAILs on any line over the 2 s bar.  The workload's 3-120 s pauses between turns are
exactly the idle stretches the CORRECTION found - on a gate run they produced 55 s, 113 s and 10 s "stalls".

**The real gap (mortar `:253`, 3,176 ms) is the 16K chunk's own duration.**  Mortar's engine takes chunks up to
16384 tokens on gfx12 (`generate.cpp:3700-3709`: "gfx12: --prefill auto may take chunks up to 16384";
`:10628` "prompt chunk auto: 16384 tokens").  Read beside slots 0/1/3 - which the 1.3.5 base already did, through
the piecewise read's between-chunk decode - the slots get a window only between chunks, and at the host's measured
rate one 16K chunk is ~3.2 s: over the 2 s gate all by itself.  The label beside it (`slot grow or end`) named the
next wrapped operation to exit, not the chunk.

Paul's gaps need no read-side cause at all: both were pauses.  The round's first version of this report offered
candidates for Paul `:681` (a whole turn-save recapture, the solo->slot handoff, an unwrapped read); the CORRECTION's
log reading settles it - nothing decoded between the two timestamps, so the gap was the pause, and the detector
counted it.  Those candidates are retired.

---

## 2. The fix - what landed (the plan's fix round, MANAGER 13:42)

### (a) Idle gaps are not stalls (`3fbae97cc`)

The detector counts a gap only while a slot has an answer in progress:

- `engines/qfn/include/strata/program/stall_watch.hpp`: the pure rule `gap_anchor_after_admit(last_window,
  admitted_at, was_idle)` - when the admitted answer is the first since the engine went idle, the gap restarts from
  the admission; otherwise (a slot was answering, or a group in flight) the last window's anchor stands.
- `engines/qfn/src/program/generate.cpp`: `BatchStallWatch::answer_admitted(t, was_idle)` applies it and restarts
  the one-line latch with it (the pause ended the stall period: the next one is a new one and gets its line).  The
  four sites a slot goes active - the takeover's landing and the three admissions - call it before the slot's
  `active` goes true, reading `was_idle` from the detector's own `decoding` predicate.
- `tools/card_tests/stall_gate.py`: the analysis counts the detector's lines, so it counts busy stretches only;
  the docstring now states the rule.  `tools/card_tests/test_stall_gate.py` gains `TestIdleGap`: the pause-era log
  (an answer ends, the engine idles for the agents' pause, the next request is admitted - no line) PASSes, and a
  real gap after the pause still FAILs naming it.

### (b) A beside read's chunk stays ~1 s while >= 1 slot answers (`945e2e1dd`)

The GLM precedent's rule (`SAGUARO_GLM_PREFILL_BESIDE`: 1024-token chunks beside running conversations,
`docs/SETTINGS.md`), ported:

- `engines/qfn/include/strata/program/batch_read.hpp`: the pure cap choice `beside_chunk(chunk, tokens_per_s,
  budget_ms = 1000, floor = 512)` - the chunk a read beside live slots takes is ~1 s at the host's measured read
  rate, floored at 512 (a chunk under it trades its fixed cost for decode gaps - `SAGUARO_GLM_PREFILL_MIN_CHUNKS`'
  figure), never above the chunk (a solo read's big chunk stands).  Unmeasured (rate <= 0): the conservative
  512 tok/s default, under the slowest rate the gate's hosts measured (Paul's P40: a 49K read in 63.9 s ~ 767
  tok/s).
- `engines/qfn/src/program/generate.cpp`, the piecewise read: while >= 1 slot has an answer in progress
  (`batch_on()`), the piece is `beside_chunk` of the chunk, the cap following the read's own measured rate piece
  by piece (the first piece at the conservative default; the rate is the tokens read over the read's wall - the
  between-piece decode budgets it includes, so the estimate stays conservative); a solo read keeps the whole
  chunk.  The planned grid stands (a `--prefill-pipe` plan's chunks are the plan's) and the pipelined groups'
  pieces (`SAGUARO_PIPED_READ_PIECE`) are not capped: the gate's hosts and the CORRECTION's evidence are the
  single-card read.
- The label: a capped piece is wrapped `prompt chunk beside` (the manager's label for the gap); an uncapped piece
  keeps `a prompt read's piece`.

The chunk size changes the prompt's numerics beside live slots, as `--prefill N` does (the GLM precedent carries
the same caveat), and the read slows to share - the plan accepts both ("the reader may slow").

### (c) The read-beside engine change is dropped (`74c515898`)

The plan: "drop the read-beside engine change unless (b) needs it."  **It does not, so it is dropped.**  The
CORRECTION's evidence shows the read ALREADY went beside on both gate hosts in the 1.3.5 base (the piecewise read's
between-chunk decode: "the read already went beside"; mortar's slots "decoded beside the read") - the mechanism
(`SAGUARO_READ_BESIDE`'s `conc_beside`: the single-card control-line read on a thread of its own) was the round's
answer to the ORIGINAL reading of the logs (the read held the batch solo), and the CORRECTION superseded that
reading.  (b)'s cap fixes the real gap in the piecewise path with no reader thread involved.  1.3.5 keeps the shape
its own logs proved, and the unverified single-card shape (two host threads launching on one device - the first
review's INFO 3/4) leaves the release.

Dropped: the `read_beside` env switch, `conc_beside` and `control_read_beside` (the pure choice + its six unit
cases), the `|| conc_beside` on the concurrent block's gate (back to the base
`piped && (pr_conc || slot_admit) && ...`), the block's single-card shapes (doorbell section, rows count, pump,
log tag - all back to the base), the `docs/SETTINGS.md` row, the two guard-list entries, and the CHANGELOG line
(rewritten to the final state).  Kept: the `conc_off` hoist and `pr_conc`'s warning (verified equivalent to the
base's inline form at these exact bytes), and the detector's read labels (TODO 3 - and (b) labels through them).
The N1/N2 parser pins (`serve/test_qfn_engine_stats.py`'s mock `(read beside, ...)` line,
`tools/saguaro/check_monitor.py`'s `THREAD_RE` tag arm) stay as backward-compatible coverage of the parsers'
shared tag handling - the engine no longer emits the tag.

### (d) The test copy writes NOTHING into the install (`47dce0a22`, item 5)

On mortar the gate's test copy saved the expert profile into the production var dir
(`/opt/llm/saguaro/var/models/Qwen4-35B-A3B/expert-profile.bin`): the config copy rewrote only
api_key/port/log/`--session-dir`/SLOT_ENV/exe.  Now, in `tools/card_tests/cardrun.py` - the shared helper every
card tool builds on, so every tool inherits it:

- `test_config`'s rewrite set grows: the `expert_profile_save` key and the `--expert-profile-save` argument move
  under the out folder, and so does every learned-state file env (`STATE_ENV`: `SAGUARO_GLM_USAGE`,
  `SAGUARO_GLM_CPU_CAL`, `SAGUARO_HY4_Q4X_FILE`, `SAGUARO_HY4_ROUTE_FILE`, `SAGUARO_HY4_DRAFT_FILE`,
  `SAGUARO_HY4_HOT_FILE`, `SAGUARO_IK2_DRAFT_FILE`, `SAGUARO_IK2_LT_STORE` - the files the engines WRITE, verified
  against `serve/server.py`'s `child_env` and the GLM/Hy4/IK2 sources), beside the log, `--session-dir` and
  SLOT_ENV it already moved.
- `install_state_refusal(tc, live, out_dir)`: the backstop - `''` when no state path in the copy still points
  under the install's `var/` (`ROOT/var`, `serve/server.py`'s `VAR_DIR`) or under any folder the live config names
  its own state in; the copy's own out folder is exempt.  `test_config` raises `ValueError` on a refusal, so every
  caller inherits it; `stall_gate_run.py` catches it, says the reason and returns 2 BEFORE the server is started.

---

## 3. The detector's labels (TODO 3, kept)

The round wrapped the read so the line names the read, not the next wrapped operation to exit after it (the 1.3.5
`turn save capture` mislabel) - these stay, and (b) adds the capped-chunk label:

- the whole read (`run1(a0, b0)`, when the read is not piecewise): `a prompt read`;
- each piece: `a prompt read's piece` - or `prompt chunk beside` when the piece is capped (a beside read under
  (b)'s cap);
- the concurrent block's main loop (the pipelined groups' concurrent read, the base's): `a prompt read beside the
  slots`.

With (a), the lines that remain are gaps over the bar WHILE a slot has an answer in progress - the pause no longer
produces a line at all.

---

## 4. Unit tests (off-card, no GPU)

| test | what it pins |
|---|---|
| `stall_watch_test.cpp` (rebuilt, run CPU-only) | the bar's parsing, the one-line decision, and (a)'s anchor rule on the CORRECTION's own numbers: the three pauses (113,306 / 55,871 / 10,051 ms) restart the anchor; a busy admission keeps the window's anchor; the restarted gap still catches a real 60 s hold |
| `batch_read_test.cpp` (rebuilt, run CPU-only) | the piece rules, `concurrent_read_off`, and (b)'s cap choice: mortar's 16K at 5120 tok/s -> 5120, Paul's 8192 at 767 -> 767, unmeasured -> the 512 floor, the cap never above the chunk, a 500 ms budget halving it.  (`control_read_beside`'s six cases left with the switch, (c).) |
| `tools/card_tests/test_stall_gate.py` | the label test (TODO 4): the engine's read markers - now four, `prompt chunk beside` among them - parse and the gate names the read; plus (a)'s `TestIdleGap` (the pause-era log PASSes; a real gap after it still fails) |
| `tools/card_tests/test_card_checks.py` | (d)'s unit test, beside the `test_config` pins: "a config with each such key -> the copy has none left under the install", and the two refusal cases (a state path left under the install's var/; a path in a folder the live config names its state in) |

The plan's three fix-round unit tests (the detector's idle-gap rule, the cap choice, the test-copy state paths)
are the three above; the round's choice + label tests ride along.

---

## 5. Docs and the CHANGELOG

- `docs/SETTINGS.md`: the `SAGUARO_READ_BESIDE` row is REMOVED with the switch (`74c515898`).  No new switch:
  (b)'s cap is a pure rule with constants in `batch_read.hpp`, not an env knob (the plan asks for the cap, not a
  knob; the GLM precedent's knob is the other engine's).
- `tools/test_settings_doc.py` / `tools/test_repeatable_switches.py`: the switch's entries removed with it (both
  modules re-run green).
- `CHANGELOG.md`: the 1.3.5 bullet rewritten to the final state (`74c515898`): idle gaps are not stalls, a beside
  read's chunk stays ~1 s, the detector names the read - no switch.

---

## 6. Tests run (CPU-only) and results

One at a time, `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19` (logs under `scratch/fix-grs3/`, gitignored):

| check | result |
|---|---|
| `stall_watch_test` (rebuilt from source, (a)) | `stall_watch_test: all passed` |
| `batch_read_test` (rebuilt from source, (b) then (c)) | `batch_read_test: ok` |
| `tools/card_tests/test_stall_gate.py` (after (a), (b), (d)) | `Ran 31 tests ... OK` (the 29 before plus (a)'s two `TestIdleGap`; (b)'s fourth label rides the existing parameterised label test) |
| `tools/test_settings_doc.py` (after (c)) | `Ran 5 tests ... OK` |
| `tools/test_repeatable_switches.py` (after (c)) | `Ran 5 tests ... OK` |
| `tools/card_tests/test_card_checks.py` (after (d)) | `Ran 60 tests ... OK` (the 57 before plus three) |
| `generate.cpp -fsyntax-only` (after (a), (b), (c)) | clean - 0 errors; the only two warnings are the known pre-existing unused `w` (`:18269`) and `p2p_ok` (`:11189`), both in untouched code |
| `serve/test_qfn_engine_stats.py`, `tools/test_check_monitor.py` | NOT re-run: this round touched neither `serve/` nor the monitor (the N1/N2 pins stay as they were; the round ran both green - 5 and 16 OK) |
| `tools/test_repo_tidy.py` | not run (not plan-named); its red state over the tracked report files is the disclosed house state until the next merge drops them |

**Not run, disclosed:** the full `tools` suite (117 files) and the full `serve` suite (1795 tests).  The changed
files' own modules are green above; the full suites ride the manager / CI with the rest of the card list.  No
engine binary was built or run; no GPU touched.

---

## 7. Disclosures

- **The evidence logs were not read by this run.**  They are outside the worktree (section 0).  The cause now rests
  on the manager's own log readings, quoted in the plan's CORRECTION 13:10 / MANAGER FINDING 13:20 (in the
  worktree); every code-side claim was verified against the tree.
- **(c) is this run's decision under the manager's rule, made unattended.**  The first review called the drop
  "the manager's explicit call" (a decision on the CORRECTION's evidence); the 13:42 note gives the rule - "drop
  the read-beside engine change unless (b) needs it" - and this run applied it to the evidence: (b) does not need
  it (section 2(c)), so it is dropped.  The reasoning is stated in full so the manager can reverse it; reversing
  means re-landing `e4e8e757f`'s engine half (the review verified it mergeable) and its card A/B.
- **The chunk cap changes the prompt's numerics beside live slots** (the chunk size is the prompt's arithmetic's,
  as `--prefill N` and the GLM precedent's beside-chunk rule both say) and slows the read.  The gate does not check
  token identity; the re-run weighs the read's wall time.  Greedy answers of long-context requests can differ from
  the uncapped run - inherent to (b), disclosed here as it is in the GLM docs.
- **The generated-file rule is moot for this tree.**  The plan's task context says to edit
  `engines/qfn/serve/server.py` and run `tools/saguaro/extract_qfn_engine.py`; `3b064de7d` deleted the generator
  and `engines/qfn/serve` before the base, and `serve/qfn_engine.py:3` states "This file is the source: edit it
  directly".  This round touched neither file (the fix is engine-side and tool-side).
- **Known residue of (d), disclosed:** `serve/server.py`'s own `VAR_DIR` writes (`ik2_draft_ids`, `ik2_lt_store` -
  the ik2 family's measured-state files, written by the SERVER process, not named by the config) are outside
  (d)'s scope; the gate's family (QFN) does not reach them, and item 5 is about the config copy's state paths.
- **The N1/N2 pins stay though the engine no longer emits the `read beside` tag** (section 2(c)): they pin the
  parsers' shared tag handling, which is generic; removing them would undo the review-fix round's verified work
  for no gain.
- **This report is committed; the PLAN is not.**  The house pattern commits the report (tracked; a named-path add
  updates it past the shared `.git/info/exclude` that names it, line 869); `PLAN-gate-read-stall.md` (exclude
  line 868) is left uncommitted.  `test_repo_tidy` reads the tracked report files as a failure until the next
  merge drops them - the established house state.

---

## 8. Open questions (for the manager's card re-run to settle)

1. **Whether the capped pieces keep every gap under the bar on Paul's P40.**  The cap's first piece is the
   conservative default (512 tokens) and the rate ratchets up from the read's own measurement; the between-piece
   decode budget (`SAGUARO_BATCH_DECODE_SHARE` x the piece's time) runs windows that reset the gap.  If a gap
   remains over the bar, the detector's line now names it (`prompt chunk beside` for a capped piece,
   `a prompt read's piece` otherwise) - the re-run's log settles it.
2. **The read's wall time under the cap** - the cost of (b) ("the reader may slow"): a 90K read beside live slots
   takes many ~1 s pieces instead of six 16K ones.  The re-run's read log lines carry the figures.
3. **The numerics caveat** (section 7): greedy answers of long-context requests beside live slots can differ from
   the uncapped run.  The gate does not check identity; if the manager wants it weighed, the KL harness / same-prompt
   comparison is the card work.
4. **(d)'s proof on card**: the gate re-run must show the test copy writing nothing into the install's `var/` -
   the out folder holds the expert profile (and any usage/cal/session files), the install's `var/` is untouched,
   and a config carrying an unknown state path under `var/` refuses the start (exit 2, the reason said).

---

## 9. What the manager must re-run on cards

1. **The stall gate, both cards** - the plan's named re-runs, with this tree's engine:
   - mortar (gfx1201, 4 slots): `SLOTS=4 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`
   - Paul (P40, 2 slots): `SLOTS=2 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`

   Confirm: the worst all-slot gap is under the 2 s gate (`GATE_MS`); the workload's pauses produce NO detector
   line ((a) - the 55 s / 113 s / 10 s false stalls are gone); the beside read's chunks stay ~1 s (no over-bar
   gap at `prompt chunk beside`); and the test copy writes NOTHING into the install's `var/` ((d) - the out
   folder holds the state, the install's `var/` is untouched).  If any gap remains, the detector's line names the
   real holder.
2. **The builds** - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend: the fix is in the shared
   engine path (`generate.cpp`, `batch_read.hpp`, `stall_watch.hpp`); syntax-checked here (`-fsyntax-only`,
   clean), never built or run.
3. **The C++ unit modules under a tests-on build** - `batch_read_test` (the piece rules + the cap choice) and
   `stall_watch_test` (the detector's policy) compile and pass CPU-only here; a tests-on build runs them in place.
4. **The full `tools` and `serve` suites** in CI (not run here - section 6), and `test_repo_tidy` green once the
   next merge drops the tracked report files (section 7).
5. **No A/B rides this round**: the read-beside switch is gone ((c)), so there is no `SAGUARO_READ_BESIDE=1` vs
   `=0` to compare.  If the manager reverses (c), the round's A/B (identical tokens, the throughput trade) comes
   back with it.

---

*The round's six commits (`5172c5b1f`, `e4e8e757f`, `63442cfb3`, `0cf0296e5`, `c5ee6ab20`, `00801cfe8`), the
review-fix round's three (`481f3bc4a`, `565d65a60`, `ea0cfe7fc`) and this fix round's four (`3fbae97cc`,
`945e2e1dd`, `74c515898`, `47dce0a22`) + this report, each named-path, no attribution lines; the PLAN left
uncommitted; no GPU of any kind - no CUDA/HIP binary, no engine build or run, no `nvidia-smi`; every test
CPU-only with `CUDA_VISIBLE_DEVICES` empty; nothing outside the worktree read, listed or written (the evidence
logs remain unreadable from here and were not read; the manager's readings of them ride in the plan).*