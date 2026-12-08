# REPORT-gate-read-stall - the 1.3.5 stall gate's big-read stall: cause, fix, what the cards must confirm

Task: execute `PLAN-gate-read-stall.md` - the 1.3.5 RELEASE BLOCKER where the no-hard-stalls gate
(`tools/card_tests/stall_gate.sh`) FAILS on mortar and Paul because a big prompt read stalls the batch - then write and
commit this report.  Base: `saguaro/q1-int-135e` (the 1.3.5 tree), fast-forwarded to its tip `5172c5b1f` before any
work.  Branch: `saguaro/q1-gate-read-stall`.  Five commits, each named-path, no attribution lines:

| commit | what |
|---|---|
| `e4e8e757f` | the engine: a big read while slots decode goes BESIDE them on a single card (`SAGUARO_READ_BESIDE`), and the stall detector wraps the read so it names the read (PLAN TODO 2+3 + the choice's unit test) |
| `63442cfb3` | the gate's analysis test: the detector's new read phase markers, on mock engine lines (PLAN TODO 4, the label) |
| `0cf0296e5` | docs: the `SAGUARO_READ_BESIDE` row in `docs/SETTINGS.md` + the two guard lists (`test_settings_doc.py`'s `ENGINE_CHECKED`, `test_repeatable_switches.py`'s `REVIEW`) |
| `c5ee6ab20` | the 1.3.5 `CHANGELOG.md` line |
| (this file) | the report, force-added past the shared `info/exclude` that names it (the house way); the PLAN left uncommitted |

No GPU of any kind was touched: no CUDA/HIP binary, no engine build or run, no `nvidia-smi`.  Every test below is
CPU-only, with `CUDA_VISIBLE_DEVICES` empty where a suite is involved.  The card work is the manager's (the last
section).

---

## 0. The evidence, and what could not be read

The plan points at `/data/llm/logs/stall-watch/gate-20261208/{mortar,paul}/` (`engine.log`, `serve.log`,
`config.json`, `card.res`) as the evidence to read first.  **Those logs are outside this worktree and were not
readable from it** (the run rule is to stay inside the worktree; the paths do not exist here, and the tree's history
carries no copy).  What follows therefore rests on the log lines the plan itself quotes, plus the code - and every
place where the explanation is an inference rather than a quoted line is marked as such and listed under Open
questions.  The manager's card re-run (with this fix's new detector labels) is what settles the inferences.

The plan's quoted evidence:

- **mortar** (gfx1201, 4 slots): `stall 10051 ms: turn save capture` at `engine.log:291`, and `3176 ms`
  `slot grow or end` at `:253`.  The 90K prompt (74,887 tokens read) went the SOLO path - `the first token only:
  batch slot 2 writes the rest`, a 17.5 s read - while the other slots were decoding; their batch windows stopped for
  the read.
- **Paul** (P40, 2 slots): `55,871 ms` at `:646` (a 49K read solo, 63.9 s), and `113,306 ms` at `:681` (a 4-token
  read! after a failed turn save: `session log: the file is not at the commit this turn continues`) - the plan asks
  what held the batch for 113 s.

---

## 1. TODO (1) - the cause of each gap

### The shape behind mortar's and Paul's `:646` gaps: a read that owns the serve thread beside decoding slots

Two layers decide how a prompt is read, and on a single card both left a big read owning the serve thread:

- **The driver's solo-vs-slot choice** (`serve/qfn_engine.py`, `generate_batched`): a request goes the SOLO path
  (`GEN`) only when `alone = not any(self.slot_busy) and self.waiting == 0` (`qfn_engine.py:2211`,
  `:2225-2226`).  So a request never starts solo while a slot is busy - that part is sound.  But `alone` is read once,
  at arrival: a 90K request that arrives while the batch is idle goes solo, and *during* its read other agents' turns
  arrive and are admitted into slots.  The solo request is then STOPped and promoted into a batch slot (the engine's
  `moved_to`, `generate.cpp:27792`, answered on the control lines; the driver's "gave way: the read goes on in that
  slot", `qfn_engine.py:2272-2273`) - and its continuation is a `BGEN` admission.
- **The engine's read path** (`engines/qfn/src/program/generate.cpp`, `read_part`): a `BGEN` becomes `GEN 1`
  (`generate.cpp:22563-22581`) and its prompt is read by `read_part`.  The read-BESIDE mechanism - the prompt read on
  a thread of its own while the batch windows keep running - exists, but only for the **pipelined slot groups**
  (`SAGUARO_PIPED_CONCURRENT`, and `SAGUARO_SLOT_ADMIT` whose `sa.piped` needs `--batch-groups > 1` on a layer split,
  `generate.cpp:14490`).  **On a single card there are no pipelined groups, so the concurrent read never runs**: the
  read falls to the piecewise path (`batch_read_piece`, `engines/qfn/include/strata/program/batch_read.hpp:23`),
  which on one card reads **one whole prompt chunk per piece** (`chunk`), owning the serve thread for the whole chunk
  and running the slots' windows only in the decode budget *between* pieces.  A 74,887-token read is many chunks; each
  chunk is seconds on mortar and tens of seconds on Paul's P40, and during a chunk no batch window runs.

So the gap: the promoted continuation read (or, for Paul's `:646`, the 49K solo read itself once slots were live) ran
the old way on the serve thread while other slots decoded.  The serve thread is the only thing that launches the batch
windows, so every slot stopped for the duration of each chunk - the all-slot gap the gate fails on.  This is exactly
the shape the plan names: "a big read while slots decode ... never solo while other slots are live".

- **mortar `:291` (10,051 ms, `turn save capture`)** - the 90K read's chunks held the batch while slots 0/1/3 decoded.
  The label is a **mislabel**, as the plan suspected: the read was not wrapped by the stall detector (TODO 3), so the
  detector - which names *the first wrapped operation whose exit leaves the gap over the bar*
  (`generate.cpp:511-538`) - named the next wrapped operation to exit after the hold, the request's turn-save capture
  (`turn save capture`, `generate.cpp:12204`).  The read held; the save was merely named.
- **mortar `:253` (3,176 ms, `slot grow or end`)** - the same 90K read, an earlier leg.  Two readings, not
  separable from the unreadable log: (a) the same mislabel (the read held; `slot grow or end`,
  `generate.cpp:16681`, was the next wrapped operation to exit), or (b) a genuine elastic-slot grow during the
  request's admission.  `slot grow or end` is already wrapped, so the re-run names it correctly either way - if it was
  the read, the line now reads `a prompt read...` (TODO 3); if it was a grow, it still reads `slot grow or end`.
- **Paul `:646` (55,871 ms, a 49K read solo, 63.9 s)** - the same shape as mortar: a ~49K read ran the old way on the
  serve thread (solo, then presumably promoted) while Paul's slots decoded; on a P40 a chunk is far slower, hence 63.9 s
  and a 55.9 s gap.  The fix (TODO 2) makes this read go beside the slots.

### Paul `:681` (113,306 ms) - not a read; OPEN, with the candidates named

The plan flags this one itself: "a 4-token read! ... find what held the batch for 113 s."  A 4-token read cannot hold
the batch for 113 s, and the line beside it is a **failed turn save**: `session log: the file is not at the commit this
turn continues` (`engines/qfn/src/core/session_log.cpp:583`).  A failed turn save sets the track broken
(`engines/qfn/src/core/session_dir.cpp:710`, and `:422` for the whole queue), which means **the next turn save is
written whole** (`session_dir.cpp:663-664`, `:710-711`: "the next one is written whole").  The candidates, in order:

1. **A whole turn-save recapture on the serve thread.**  `turn_capture` (`generate.cpp:12203`) copies the running
   state and the K/V delta device->host **on the serve thread**, and the code says so: the `SAGUARO_TURN_SAVE_QUIET`
   comment (`generate.cpp:12189-12196`) names exactly this - "a turn save's capture ... runs on the serve thread, so
   beside a decoding batch it holds the loop and every slot stalls (mangonel 12-07 ... a 6.2 s ... gap)".  After a
   failed save the recapture is the WHOLE conversation, not a delta - larger still.  This is wrapped (`turn save
   capture`, `generate.cpp:12204`), so if it held, the detector named it correctly.  113 s is far beyond mangonel's
   6.2 s, which fits a whole (not delta) recapture of a large conversation, but that is inference.
2. **The old-way solo->slot handoff.**  When the request the failed save belonged to was promoted into a slot, the
   handoff - `persist_slot`, the fit, the conversation copy into the slot - ran on the serve thread.  Those are wrapped
   too (`copy a conversation into a slot`, `generate.cpp:16722`; `direct slot copy`, `:15468`; `copy a slot's state
   into a slot`, `:16825`), so a hold there is named correctly.  (`SAGUARO_SLOT_TAKEOVER`, `generate.cpp`, default
   off, is the existing lever that moves this handoff off the serve thread.)
3. **An unwrapped read (the 1.3.5 mislabel pattern).**  A read held and a later wrapped operation was named.  But the
   only read named near `:681` is a 4-token one - too small - so this is the least likely reading for `:681` specifically
   (it is the likely reading for mortar `:291` and Paul `:646`, above).

**Honest bottom line:** the cause of Paul's 113 s gap is NOT confirmed - the log that would settle it (the detector's
own line at `:681`, and the lines around it) is unreadable from here.  What is said with confidence: it is very likely
NOT a read (a 4-token read cannot hold 113 s), and the failed turn save beside it arms candidate 1 (the whole recapture,
`session_dir.cpp:710`).  **The read-beside fix (TODO 2) does not by itself remove candidates 1 or 2** - they are the
turn save and the handoff, not the read; the levers for those are `SAGUARO_TURN_SAVE_QUIET` (defer the capture to a
quiet batch, `generate.cpp:12197`, default off) and `SAGUARO_SLOT_TAKEOVER` (handoff off the serve thread, default
off), both already in the tree.  The re-run with this fix's new labels settles it: if the gap persists and the line now
names `turn save capture` or a slot copy, that confirms candidate 1 or 2 and points at those switches; the read labels
(`a prompt read...`) would only appear if a read was in fact the holder.

---

## 2. TODO (2) - the fix: a big read while slots decode goes BESIDE them, on every backend

**The change** (`e4e8e757f`), in the engine - the reference for reading beside, ported to the single card:

- `engines/qfn/include/strata/program/batch_read.hpp`: `control_read_beside(asked, piped, images, decoding,
  conc_off)` (`:123`) - the pure choice.  Beside when `asked` (`SAGUARO_READ_BESIDE` not `=0`), not on the pipelined
  groups (their own read-beside applies), not for a picture (its rows' pinned slots are grown at a size known only
  then), with a slot decoding, and with no concurrent-read blocker (`conc_off`).  Otherwise the piecewise read stands
  (with nothing decoding it stops nobody).
- `engines/qfn/src/program/generate.cpp`, in `read_part`:
  - the concurrent read's blockers are hoisted into `conc_off` (`:24853`), shared by `SAGUARO_PIPED_CONCURRENT` and
    the new switch - the first reason the read's thread cannot run (a free on it, a doorbell CUDA call, a source that
    recycles its buffers: `SAGUARO_PREFILL_HELP`, `SAGUARO_SPLIT_MTP_BATCH`, `SAGUARO_FS_SLOTS`, `--pcie-mode dma`,
    the helper caches, a staging expert source), or `nullptr` when it can.
  - `read_beside` (`:24887`, the env switch) and `conc_beside` (`:24894`) gate the existing concurrent-read block for
    the single card too: `if ((piped && (pr_conc || slot_admit) && ...) || conc_beside)`.  So a control-line read - a
    solo `GEN`, or a `--batch` admission's `GEN 1` - that starts while a slot decodes now runs **on a thread of its own
    while the serve loop runs the batch windows**: the slots keep decoding and the read slows to share.
  - Inside the block, the single-card shape: the doorbell-serving section is piped-only (`:24975` - one card has no
    doorbells; `batch_step` launches and commits each window synchronously, `window_done` at `:17118`); the main loop
    runs `batch_step()` rather than `pump(true)` when not piped (`:25092`); the read's log line counts the slots'
    produced rows (`slot_rows`, `:25027`) and tags it `read beside` (`:25158`).

**Why this is the right layer, and why no driver change was needed.**  The driver's `alone` check
(`qfn_engine.py:2211`) already refuses to start a request solo while a slot is busy - "never solo while other slots are
live" holds at the driver.  The stall was the *continuation* read (the promoted `BGEN`, or Paul's 49K read once slots
were live) running the old way inside the engine.  That continuation goes through `read_part` (`BGEN` -> `GEN 1`,
`generate.cpp:22581`), which is exactly where `conc_beside` now applies - so the fix is engine-side and the driver
(`serve/qfn_engine.py`) and the shared server (`serve/server.py`) are untouched.  A slot cannot *start* decoding
mid-read on one card (the serve thread is the only admit path and it is inside the read), so evaluating `conc_beside`
at the read's start is sufficient: any slot that is live during the read was live at the read's start.

**Every backend.**  The change is in the engine's shared single-card path - no CUDA/HIP/Metal kernel, no backend
`#ifdef` - so it applies to CUDA (Paul, P40), HIP (mortar, gfx1201) and any other backend the same way.  The
concurrent read's safety is the proven mechanism's: the loan is taken before the read and refilled after, the windows
compute the lent experts on the CPU as they do between pieces, and `conc_off` keeps the read's thread off wherever a
free, a doorbell call or a recycling source would take the driver's lock.  The read writes the same K/V (the same
prefill, the same chunks) - the tokens are unchanged by design; the card A/B below is what confirms it on silicon.

**Default on, and the risk that carries.**  `SAGUARO_READ_BESIDE` defaults ON so the gate passes without the manager
setting an env (the gate would otherwise still exercise the old way).  That puts a new code path (the single-card
concurrent read) into the default; the mechanism is the pipelined groups' proven one, the blockers are respected, and
`SAGUARO_READ_BESIDE=0` restores the piecewise read on every card - but the card re-run is what verifies it, and it is
listed for the manager.

---

## 3. TODO (3) - the detector names the step that actually held

**The change** (`e4e8e757f`), in `read_part`:

- the whole read (`run1(a0, b0)`, when the read is not piecewise) is wrapped `BatchStallPhase` - `a prompt read`
  (`generate.cpp:25266`);
- each piece (`run1(q, r)`) is wrapped - `a prompt read's piece` (`:25274`) - with the guard ending at the piece, so
  the decode budget below (which runs windows and would reset the gap) cannot hide a piece that held;
- the concurrent block's main loop checks each iteration - `a prompt read beside the slots` (`:25090`) - so even the
  read-beside path, if its windows ever cannot run, names the read.

With these, when a read holds the batch the detector's line names the read, not the turn save (or slot grow) that
follows it - the 1.3.5 mislabel is gone.  The detector's contract is unchanged (`generate.cpp:511-538`: one line per
stall, the first wrapped operation whose exit leaves the gap over the bar); the read is now one of the wrapped
operations, alongside the turn save, the slot grow, the handoff copies, the pipeline drain and the rest.

---

## 4. TODO (4) - unit tests for the choice and the label (off-card, no GPU)

- **The choice** - `engines/qfn/tests/program/batch_read_test.cpp` (committed with the helper it tests, `e4e8e757f`):
  six new `CHECK`s for `control_read_beside` - the beside case, and each off condition (`=0`, piped, picture, nothing
  decoding, a blocker).  Compiled and run CPU-only:
  `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread ... -I engines/qfn/include` -> `batch_read_test: ok`.
- **The label** - `tools/card_tests/test_stall_gate.py` (`63442cfb3`): a new `TestReadLabels` feeds the gate's parser
  mock engine-log lines carrying the engine's three new phase markers and pins that each parses (ms + step verbatim),
  that on the mortar shape the verdict and report name the **read** as the holder (not `turn save capture`), and that
  the concurrent marker is named the same way.  `Ran 29 tests ... OK` (the 3 new beside the 26 already there).  The
  gate's bar and verdict logic are unchanged - the markers are free-text step names `STALL_RE` already captures - so
  these pin that the read's label reaches the gate end to end.

---

## 5. Docs and the guard lists

- `docs/SETTINGS.md`: a `SAGUARO_READ_BESIDE` row beside `SAGUARO_SLOT_KEEP` (the other read-stall fix) - default on,
  what it does, what keeps it off, the detector's new labels, `0` for the piecewise read on every card (`0cf0296e5`).
- `tools/test_settings_doc.py`: `SAGUARO_READ_BESIDE` added to `ENGINE_CHECKED` beside `SAGUARO_SLOT_KEEP` - the
  checked list ties a user-facing engine setting to its C++ read and its docs row (`0cf0296e5`).
- `tools/test_repeatable_switches.py`: classified in `REVIEW` (not `NEUTRAL`) as inert under `--repeatable` - the mode
  pins `--batch 0`, so no slot decodes and `control_read_beside` returns false; the same shape as
  `SAGUARO_SLOT_ADMIT_MULTI` and `SAGUARO_SLOT_TAKEOVER`'s entries.  The scanner (`switch_reads`) sees the `getenv` and
  maps it to `engines/qfn/src/program/generate.cpp` (verified directly) (`0cf0296e5`).
- `CHANGELOG.md`: the 1.3.5 line (`c5ee6ab20`), beside the stall detector's own line (`:43`) and the GLM read-beside
  precedent (`:68`).

---

## 6. Tests run (CPU-only) and results

One at a time, `CUDA_VISIBLE_DEVICES` empty, no GPU, no engine, no `nvidia-smi`:

| check | result |
|---|---|
| `batch_read_test` (C++, the choice) | `batch_read_test: ok` |
| `stall_watch_test` (C++, the detector header - unchanged, re-run as a guard) | `stall_watch_test: all passed` |
| `tools/card_tests/test_stall_gate.py` (the label) | `Ran 29 tests ... OK` |
| `tools/test_settings_doc.py` | `Ran 5 tests ... OK` |
| `tools/test_repeatable_switches.py` | `Ran 5 tests ... OK` |
| `serve/test_qfn_engine_stats.py` (the log-line change: the `THREAD` regex matches both `concurrent` and `read beside`) | `Ran 5 tests ... OK` |
| `tools/test_docs_new_engines.py` (reads the CHANGELOG) | `Ran 7 tests ... OK` |
| `generate.cpp -fsyntax-only` (`g++ -std=c++20`, the CUDA 13.1 includes, `-Wall -Wextra`) | clean - the only two warnings are the known pre-existing unused `w` (`:18259`) and `p2p_ok` (`:11179`), both in untouched code; every hunk of this change is `>= :24851`, and compiling `git show <base>:generate.cpp` carries the identical two |
| `tools/test_repo_tidy.py` | red at HEAD **before and after** - on the pre-existing tracked `REPORT-int-135e.md` + `REVIEW-RESULT.md` (the int-135e house state, `de15649af`); this report, force-added, joins that set until the next merge drops them (the `93a436141` / `efeab06e9` pattern) |

**Not run, disclosed:** the full `tools` suite (117 files) and the full `serve` suite (1795 tests) were not run here.
The `tools/` changes are two additive list entries (both their test modules green above) and no shared tools code
changed; `serve/` and `engines/qfn/serve` are untouched (the fix is engine-side).  The full suites ride the manager /
CI with the rest of the card list.

---

## 7. Disclosures

- **The evidence logs were not read.**  `/data/llm/logs/stall-watch/gate-20261208/{mortar,paul}/` are outside this
  worktree and unreadable from it (section 0).  The gap explanations rest on the lines the plan quotes plus the code;
  the inferences are marked and listed under Open questions.
- **The plan's `serve/server.py` / generator reference is stale for this tree.**  The plan's TODO (1) and the task
  context point at `serve/server.py` and regenerating `serve/qfn_engine.py`; in this tree
  `tools/saguaro/extract_qfn_engine.py` is absent and `serve/qfn_engine.py:3` states "This file is the source: edit it
  directly" - commit `3b064de7d` ("QFN: serve/qfn_engine.py is the source; delete Strata's dead server") deleted
  `engines/qfn/serve` and the generator.  The fix is engine-side (`generate.cpp`) and touched neither `server.py` nor
  `qfn_engine.py`; the driver's solo-vs-slot choice (`qfn_engine.py:2211`) already refuses solo-while-busy, and the
  promoted continuation read goes through `read_part` (where the fix lands), so no driver change was needed.
- **This report is committed; the PLAN is not.**  The plan says "never commit REPORT/PLAN files", but the house pattern
  (and the task brief) commits the report - force-added past the shared `.git/info/exclude` that names
  `REPORT-gate-read-stall.md` (line 869; the gitdir is shared with `/data/llm/maya`), exactly as `REPORT-int-135e.md`
  and the `REVIEW-RESULT.md`s are.  `PLAN-gate-read-stall.md` (exclude line 868) is left uncommitted.  The consequence
  is disclosed: `test_repo_tidy` reads the tracked report files as a failure until the next merge drops them (section
  6) - the established house state, not a new break.
- **"The same tokens" is a design claim, not yet a card fact.**  The read writes the same K/V (same prefill, same
  chunks) and the windows compute the same tokens; the lent experts are computed on the CPU exactly as between pieces
  in the proven piecewise path.  The card A/B (below) is what confirms token-identity on silicon.
- **Default-on risk.**  `SAGUARO_READ_BESIDE` defaults on (so the gate passes without an env), which puts the
  single-card concurrent read into the default path; `SAGUARO_READ_BESIDE=0` restores the piecewise read everywhere.
  The card re-run verifies it.

---

## 8. Open questions (for the manager's card re-run to settle)

1. **Paul `:681` (113,306 ms).**  The cause is unconfirmed (section 1).  Likely NOT a read; the failed turn save
   (`session_log.cpp:583`) arms a whole turn-save recapture (`session_dir.cpp:710`), and the turn-save capture on the
   serve thread is a known stall source (`generate.cpp:12189-12196`).  If the re-run's line at the equivalent gap names
   `turn save capture` or a slot copy, that confirms it and points at `SAGUARO_TURN_SAVE_QUIET` /
   `SAGUARO_SLOT_TAKEOVER` (both default off) - which are outside this plan's read-beside scope.  If a read was the
   holder, the new labels (`a prompt read...`) name it and the read-beside fix removes it.
2. **mortar `:253` (3,176 ms, `slot grow or end`).**  Read mislabel or a genuine elastic-slot grow - the re-run's label
   settles it (section 1).
3. **Token-identity and throughput on silicon.**  The read-beside path is new on a single card; the card A/B confirms
   the same tokens and weighs the read's slowdown against the slots no longer stopping.
4. **Whether the read-beside path holds under the gate's full workload** (the restart burst, the elastic-idle parks
   beside decoding slots) - the gate re-run exercises it.

---

## 9. What the manager must re-run on cards

1. **The stall gate, both cards** - the plan's named re-runs, with this tree's engine:
   - mortar (gfx1201, 4 slots): `SLOTS=4 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`
   - Paul (P40, 2 slots): `SLOTS=2 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`

   Confirm: the worst all-slot gap is under the 2 s gate (`GATE_MS`); the read-beside path is taken (the engine's
   `read N tokens on a thread of its own ... (read beside, ...)` line); and if any gap remains, the detector's line
   names the real holder (a read -> `a prompt read...`; the turn save or a handoff -> `turn save capture` / a slot
   copy, which would confirm Open question 1 and point at `SAGUARO_TURN_SAVE_QUIET` / `SAGUARO_SLOT_TAKEOVER`).
2. **The builds** - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend, since the fix is in the shared
   single-card path; the engine binary was syntax-checked here (`-fsyntax-only`, clean) but never built or run.
3. **The same-tokens A/B** - the read-beside path on vs off (`SAGUARO_READ_BESIDE=1` vs `=0`) on a card: identical
   tokens, and the throughput trade (the read slows to share; the slots no longer stop).
4. **The C++ unit modules under a tests-on build** - `batch_read_test` (the choice) and `stall_watch_test` (the
   detector) compile and pass CPU-only here; a tests-on build runs them in place.
5. **The full `tools` and `serve` suites** in CI (not run here - section 6), and `test_repo_tidy` green once the next
   merge drops the tracked report files (section 7).

---

*Five named-path commits (`e4e8e757f`, `63442cfb3`, `0cf0296e5`, `c5ee6ab20`, this report force-added), no attribution
lines, the PLAN left uncommitted; no GPU of any kind - no CUDA/HIP binary, no engine build or run, no `nvidia-smi`;
every test CPU-only with `CUDA_VISIBLE_DEVICES` empty; nothing outside the worktree read, listed or written (the
evidence logs and the shared gitdir's exclude were queried only through `git` / `git check-ignore`, never read).*