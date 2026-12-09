# FIX-REPORT gate-read-stall - the review-fix round over REVIEW-RESULT.md (`9f433f9f1`, verdict FIX-FIRST)

REVIEW-RESULT.md's verdict is FIX-FIRST, and the review is explicit that it is **not a defect in what landed** -
the fix round's (a)-(d) are all in the diff and their own code is clean (the pure rules verify, the four named CPU
modules pass, the read-beside drop is complete and base-identical, the test-copy isolation is sound).  FIX-FIRST is
about COVERAGE: the engine has two single-card piecewise read paths, and the two engine fixes each covered one and
missed the other's - so on the plan's own evidence the release blocker's REAL gap is left uncapped (F2), and a
certain companion gap remains in (a) (F1).  This round closed both, fixed the two cheap report nits (N1, N2), and
re-ran the plan-named modules green.  Four commits, each named-path, no attribution lines:

| commit | finding | what changed |
|---|---|---|
| `fe73e7fb8` | F2 (HIGH) - (b)'s cap sits in `read_part`; the manager's "KV staged" evidence ties the real 3.2 s gap to the SLOT_ADMIT admission read, whose ~16K pieces (b) does not cap | the beside-chunk cap extended to the admission path's P sizing, while `batch_on()` |
| `602a25d1d` | F1 (MEDIUM) - (a)'s anchor reset covers four of the five sites a slot goes active; the fifth (the serial `read_part` path, `:27625`) is missed | `answer_admitted` added at the fifth site, guarded `!takeover` |
| `0283cc7d6` | N1 (LOW) - both reports cite the nonexistent `74c51589f` (actual `74c515898`) | REPORT's eight citations corrected; FIX-REPORT's three corrected by its rewrite (below) |
| `5e018a28a` | N2 (LOW) - the report's §1 drops the `pipe_inflight()` arm of the decoding predicate | the prose now carries `any b.active \|\| pipe_inflight()` |
| (this file) | - | the finding-by-finding disposition |

No GPU of any kind was run (no CUDA/HIP test binary, no engine build or run, no `nvidia-smi`): the cards serve
other work.  Every test below is CPU-only, run one at a time with `CUDA_VISIBLE_DEVICES` empty, repo venv,
`nice -n 19`; logs under `scratch/fix-grs5/` (gitignored).  Nothing outside the worktree was read, listed or
written; the gate config (`saguaro-qwen4.json`) and the evidence logs remain unreadable from here, and the
manager's readings of them ride in the plan.

---

## The findings -> what changed (or why not)

*Line numbers: each finding's "review's finding" paragraph cites positions as the review (`9f433f9f1`) saw them -
the code before this round's edits - because that is what the finding describes; the "what changed" / "disclosed"
paragraphs cite current-tree positions.  This round's two engine commits shift `generate.cpp` lines (the F2 cap now
sits at `:20836`, just below the admission P sizing `:20825`; the F1 reset at `:27642-27644`), so a review-cited
line and its current position differ by a few lines past those points; the current positions are authoritative for
navigating the tree.*

### F2 (HIGH) - the beside-chunk cap now reaches the SLOT_ADMIT admission read - FIXED (`fe73e7fb8`)

**The review's finding.**  The engine reads a prompt beside live slots through two separate piecewise paths on a
single card: (1) `read_part` (the serial GEN handler's control-line read), where (b)'s cap lives
(`generate.cpp:25284-25310`: `beside_chunk(piece, rate)` while `!piped && !planned && batch_on()`); and (2) the
SLOT_ADMIT admission read (`adm_multi_run`), whose pieces are cut at the P sizing (`:20825`,
`P = max(1, min(sp.chunk(), ...))` - on mortar `sp.chunk()` is the auto 16384, so `P ~ 16K`, exactly the "16K
prompt chunk" of the real gap) and enqueued to the prompt path (`queue_pieces` / `br_feed` / `cy_feed` all cut by
`P`).  `adm_multi_run` and `read_part` are separate scopes, so the admission path never reaches (b)'s cap; its
only limit was the static loan knob `SAGUARO_SLOT_ADMIT_CHUNK` (`adm_chunk_cap`, default 0 = uncapped) - a fixed
bound, not the plan's dynamic ~1 s rule.  The manager's MANAGER FINDING 13:20 dates the real 3,176 ms gap by the
chunk's "KV staged this read" line - logged ONLY by the admission path (`adm_multi_run`'s `finish`,
`:21220-21230`), not by `read_part`'s PP line nor the fast lane.  So (b) capped the wrong path for the release
blocker's real gap, and the gate re-run would still FAIL on the 3,176 ms chunk.

**What changed.**  At the admission read's P sizing (`adm_multi_run`, `generate.cpp:20825`), while >= 1 slot has an
answer in progress (`batch_on()`), the pieces are capped by the same `beside_chunk` rule (b) landed
(`batch_read.hpp:42-48` - the pure rule, already unit-tested): `if (batch_on()) P = beside_chunk(P, 0.0)`
(`:20836`).  One change at the sizing covers all three cut sites that consume `P` (`queue_pieces :21061`,
`br_feed :21296`, `cy_feed :21331`).  A run that starts while nothing answers keeps the big chunk (the plan: a
solo read keeps the big chunk).  The cap is the pure rule with constants, not a knob; `SAGUARO_SLOT_ADMIT_CHUNK`
stays the static loan bound it is.

**Why the conservative unmeasured default (rate 0 -> the 512 tok/s floor), not a measured ratchet.**  The admission
path cuts all of a read's pieces before any is read (`queue_pieces` cuts the whole `[at, n-1)` in one pass), so at
sizing time nothing of this run has been measured - unlike `read_part`, which ratchets the cap up from the read's
own progress piece by piece.  512 tok/s is the value the review verified as conservative for both gate hosts
(under Paul's P40 ~767 tok/s; mortar is ~5120 tok/s), so one 512-token piece stays well under ~1 s on both (and
~0.1 s on mortar).  The GLM precedent is likewise a fixed beside-chunk (`SAGUARO_GLM_PREFILL_BESIDE`'s 1024).  The
plan accepts the cost ("the reader may slow"); the REPORT §7 numerics/throughput caveat carries over unchanged.

**Why this closes F2 without confirming the gate's path (the review's open question).**  The review's disposition
was: "verify the gate's read path; if SLOT_ADMIT, extend the cap to the admission pieces ... If confirmed
`read_part`, F2 dissolves."  The gate's config (`saguaro-qwen4.json`) and the engine logs are OUTSIDE this worktree
and were not read, so whether the gate sets `SAGUARO_SLOT_ADMIT(_MULTI)` cannot be confirmed from here - the review
agrees ("whether the gate sets SAGUARO_SLOT_ADMIT cannot be confirmed from here").  Rather than spend a mortar +
Paul card run to learn what a code read already suggests, this round took the review's "or both" branch: capping the
admission path is correct under EITHER configuration.  If the gate's beside reads go through `read_part`, this cap
is inert (`read_part`'s own (b) cap already covers that path); if they go through the SLOT_ADMIT admission path (as
the "KV staged" evidence indicates, and as the plan's TODO(1) `SAGUARO_SLOT_ADMIT_MULTI` naming suggests), this
closes the real gap.  **The card re-run is therefore no longer blocked on settling the path first** - the review's
"settle the path and cover the site before spending the card" is satisfied by covering both paths and the missed
site (F1).  The re-run's log will still show which path ran (the "KV staged" line = the admission path; the PP line
= `read_part`) and whether the beside chunks stay under the bar - now conclusive either way, where before a
persistent 3.2 s gap would have named an uncapped path and left the result inconclusive.

**Disclosed scope (what this commit does NOT change).**
- The single-admission `adm_read` path (`SAGUARO_SLOT_ADMIT` without `MULTI`, `generate.cpp:19902`) is NOT
  piecewise - it reads in one `sp.run` (`:20127`), so it has no enqueued pieces to cap here.  The review's evidence
  ("KV staged", `:21220`) and its fix sites (`:20825` / `:21049`) are the MULTI pump, which is what this commit
  caps.  Capping the single-admission path would mean restructuring it into a piecewise read - beyond this fix
  round's scope, and not the path the plan's TODO(1) (`SAGUARO_SLOT_ADMIT_MULTI`) or the manager's evidence name.
- `batch_on()` is read at the run's P sizing (once per `adm_multi_run`), as the review's proposed fix specifies
  ("`beside_chunk` at `:20825` ... while `batch_on()`").  A slot that goes active AFTER sizing keeps the run's
  pieces as sized; the conservative direction is preserved (a run sized while busy stays capped for its life, so a
  beside read never grows back above the cap mid-run).  A read that starts genuinely solo (nothing answering) keeps
  the big chunk, per the plan.
- The cap's numerics caveat (the chunk size is the prompt's arithmetic's, as `--prefill N` does) and the read's slow
  under the cap are unchanged from (b) and disclosed in the REPORT §7/§8.

### F1 (MEDIUM, certain) - (a)'s anchor reset now reaches the fifth site a slot goes active - FIXED (`602a25d1d`)

**The review's finding.**  (a)'s rule (`gap_anchor_after_admit`, `stall_watch.hpp:58-62`, applied by
`BatchStallWatch::answer_admitted`, `generate.cpp:532-536`) is sound where applied, but the commit applies it at
only four of the FIVE sites a slot goes active - the takeover's landing (`:18539`) and the three admissions
(`:20365`, `:20554`, `:21183`).  The fifth, the serial GEN handler's `sl.active = !takeover` (`:27625`, the
slot-joins-the-batch step for a BGEN/GEN that went the old way and finished its `read_part` read), carries no
`answer_admitted`.  The assignment form (`= !takeover`, differing from the four covered `= true` sites) is the
likely reason it was missed.  The false positive is reachable through it, not merely theoretical: after a pause, a
serial-path request reads its prompt while the engine sits idle (no slot active, `batch_on()` false, so the piece
loop runs no decode budget and no window, `:25325`, and `last_window` stays at the pre-pause anchor); the slot then
goes active at `:27625` with NO reset; the next no-line main-loop iteration runs `eidle_tick()` BEFORE the first
`batch_step()`, and `eidle_tick` opens with an unconditional `BatchStallPhase "elastic idle tick"` whose destructor
calls `check()` - at that check `decoding` is true, `said` is false, and the gap spans the whole idle stretch plus
the read, over the bar for any long read, so `stall_due` fires and names "elastic idle tick".  The pause the fix is
meant to erase produces a line again on this path.

**What changed.**  The review's one-liner: `stall_watch.answer_admitted(Clock::now(),
!(stall_watch.decoding && stall_watch.decoding()))` before `sl.active = !takeover`, guarded by `!takeover`
(`generate.cpp:27642-27644`).  The guard matches the review's reasoning: the takeover arm leaves the slot
`reading`, not active (it lands at `:18539` via `takeover_land`, already covered by (a)), so the reset is for the
non-takeover arm only.  Same call and same `was_idle` predicate (the detector's own `decoding` =
`any b.active || pipe_inflight()`) as the four covered sites; the pure rule is unchanged and stays unit-tested.

**Why the severity is MEDIUM and the fix is still certain.**  Whether the GATE hits this path depends on the same
open question as F2 - if the gate's requests all go SLOT_ADMIT (`adm_multi_run`), `:27625` is not exercised and the
false positive stays latent.  But it would still bite a production config with `SAGUARO_SLOT_ADMIT` off, or any BGEN
`adm_decide` refuses - and it is a certain incompleteness against the fix's own claim ("the four sites a slot goes
active" - there are five).  One line, covered.

**Disclosed limit.**  This is wiring - which site calls `answer_admitted` - which no off-card unit test exercises
(the review's own limit on section 3: "F1 and F2 are both wiring gaps that no unit test catches; the card re-run is
the only verification of the wiring").  The `stall_watch_test` pure-rule cases are re-run green alongside; the card
re-run is what confirms the wiring (the workload's pauses must produce NO detector line on the serial path too).

### N1 (LOW) - the reports cite `74c515898`, not the nonexistent `74c51589f` - FIXED (`0283cc7d6` + this rewrite)

The review: `REPORT-gate-read-stall.md` cites `74c51589f` eight times (`:15`, `:17`, `:18`, `:23`, the section
heading `:125`, `:198`, `:203`, `:305`) and `FIX-REPORT.md` three times; `git rev-parse 74c51589f` fails ("unknown
revision"); the (c) drop is `74c515898` (`git rev-parse 74c515898` -> `74c51589893ee5...`).  An off-by-one in the
last character, systematic across both files.

Fixed: all eight citations in `REPORT-gate-read-stall.md` now read `74c515898` (`0283cc7d6`).  `FIX-REPORT.md`'s
three citations (`:16`, `:86`, `:177`) are corrected by this rewrite - the review's disposition is "fix the hash
where the reports are next touched", and FIX-REPORT is next touched by its rewrite, so fixing it there avoids a
throwaway edit to a file about to be replaced.  This document carries `74c515898` throughout.  `REVIEW-RESULT.md`
correctly cites the bad hash to DESCRIBE the nit, so it is left untouched (it is the review, not a report).

### N2 (LOW) - the report's decoding predicate carries the `pipe_inflight()` arm - FIXED (`5e018a28a`)

The review: `REPORT-gate-read-stall.md:62-63` stated the "slots were decoding" predicate is "`any b.active`
(`generate.cpp:17496-17499`)".  The predicate is `any b.active || pipe_inflight()` (`:17496-17499`: the loop over
`bs`, then `return pipe_inflight()`).  The `pipe_inflight()` arm matters - it is why (a)'s `was_idle` rule ("no slot
was answering, OR a group in flight", `stall_watch.hpp:54-56`) reads the detector's own predicate rather than
`batch_on()` alone - and the (a) commit message states it correctly.  The report's prose dropped the arm; the cited
line range did include it.

Fixed: the prose now reads `any b.active || pipe_inflight()` with the arm spelled out (a pipelined group in flight
counts as decoding, which is why (a)'s `was_idle` reads this predicate rather than `batch_on()` alone), so the
report matches the code it cites.  Verified against `generate.cpp:17496-17499`.

---

## What the review verified clean stays as it is

The review's section 3 (correctness of what landed, feature-OFF byte-identity, locks/threads/stdout, the generated
file, hygiene) verified the prior rounds' work as code; this round changed none of it.  The two engine commits add
wiring only (`beside_chunk` at one more site; `answer_admitted` at one more site) - no new pure rule, no new env
switch, no new stdout/stderr line, no cross-thread write (`stall_watch`'s plain fields and `bs[].active` are read on
the batch-loop thread, where `batch_on()` and `answer_admitted` already run at the four covered sites).  The prior
FIX-REPORT's carried-forward dispositions (N3 INFO, INFO 1-5, the (c) reversal path) stand unchanged and remain in
git history at `ea0cfe7fc` / this file's predecessor.

---

## Verification (CPU-only, one module at a time, `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19`)

The plan-named modules, rebuilt/run from source where C++, all green - matching the review's section 4 baseline
exactly (the same two known pre-existing warnings, the same test counts):

| check | result | log |
|---|---|---|
| `stall_watch_test` (rebuilt: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -I engines/qfn/include`) | `stall_watch_test: all passed` | `scratch/fix-grs5/stall_watch_test.log` |
| `batch_read_test` (rebuilt the same way, from `engines/qfn/tests/program/batch_read_test.cpp`) | `batch_read_test: ok` | `scratch/fix-grs5/batch_read_test.log` |
| `tools/card_tests/test_stall_gate.py` | `Ran 31 tests ... OK` | `scratch/fix-grs5/test_stall_gate.log` |
| `tools/card_tests/test_card_checks.py` | `Ran 60 tests ... OK` | `scratch/fix-grs5/test_card_checks.log` |
| `generate.cpp -fsyntax-only` (`g++ -std=c++20 -Wall -Wextra -DSTRATA_VERSION="0.1.49.2" -I engines/qfn/include -I the CUDA includes`) | rc 0, 0 errors; the only two warnings the known pre-existing unused `w` (`:18269`) and `p2p_ok` (`:11189`), both outside this round's hunks | `scratch/fix-grs5/syntax_f2f1.log`, `syntax_f1.log` |

Note on the syntax check's macro: the review wrote the flag shorthand `-DSTRATA_VERSION`; the CMake build defines it
as a quoted string (`engines/qfn/CMakeLists.txt:33`: `add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")`,
version `0.1.49.2`), because `generate.cpp` concatenates it into a string literal (`:14565` `engine=" STRATA_VERSION
"`).  The value-less `-DSTRATA_VERSION` makes the macro `1` and breaks that concatenation (a pre-existing error at
`:14565`, unrelated to this round); the correct `-DSTRATA_VERSION="0.1.49.2"` reproduces the review's clean baseline
(rc 0, the same two known warnings).  Disclosed so the manager's build uses the string form.

Not run, and why: the full `tools` (117 files) and `serve` (1795 tests) suites (the changed files' own modules are
green above; the suites ride the manager / CI with the rest of the card list); `tools/test_settings_doc.py` /
`tools/test_repeatable_switches.py` (not plan-named for this round; this round adds no env switch and touches
neither `docs/SETTINGS.md` nor the guard lists, so their base green state carries - the review verified this at
`9f433f9f1`); `test_repo_tidy` (not plan-named; its red state over the tracked report files is the disclosed house
state until the next merge drops them).  No engine binary was built or run; no GPU of any kind touched.

---

## GPU tests left to the manager

The review's section 5 list stands, with F2's addition now resolved by covering both paths:

1. **The stall gate, both cards** - `tools/card_tests/stall_gate.sh` with this tree's engine:
   - mortar (gfx1201, 4 slots): `SLOTS=4 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`
   - Paul (P40, 2 slots): `SLOTS=2 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`

   Confirm: the worst all-slot gap is under the 2 s gate (`GATE_MS`); **the workload's pauses produce NO detector
   line** - on the serial path too now (F1: the five-site anchor reset); **the beside read's chunks stay ~1 s on
   BOTH piecewise paths** (F2: the admission path's P sizing is capped as well as `read_part`'s piece loop), so no
   over-bar gap at `prompt chunk beside` (or at whatever operation the admission path's pieces exit under); and the
   test copy writes NOTHING into the install's `var/` ((d)).  If any gap remains, the detector's line names the real
   holder.
   - **The path question, settled for the cap but worth recording:** the re-run's engine.log shows which read path the
     gate's beside reads use - the "KV staged from RAM" line (source `:21231`, printed at the admission's first
     token) names the SLOT_ADMIT admission path; the `PP ...` line names `read_part`.  Both are now capped, so the
     re-run is conclusive either way; the manager need NOT settle the path before spending the card (the review's
     precondition is met by covering both).  Recording which path ran tells the manager whether (b)'s original
     `read_part` cap or this round's admission cap was the one that closed the real gap.
2. **The builds** - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend: the fix is in the shared engine
   path (`generate.cpp`); syntax-checked here (`-fsyntax-only`, clean), never built or run.  Use the string form of
   `STRATA_VERSION` (the verification note above).
3. **The C++ unit modules under a tests-on build** - `batch_read_test` (the piece rules + the cap choice) and
   `stall_watch_test` (the detector's policy): compile and pass CPU-only here; a tests-on build runs them in place.
4. **The full `tools` and `serve` suites** in CI (not run here), and `test_repo_tidy` green once the next merge drops
   the tracked report files.
5. **No A/B rides this round**: the read-beside switch is gone ((c), `74c515898`), so there is no
   `SAGUARO_READ_BESIDE=1` vs `=0` to compare.  If the manager reverses (c), the round's same-tokens A/B comes back
   with it.  The cap's numerics caveat (long-context greedy answers beside live slots can differ from the uncapped
   run, as `--prefill N` does) is weighed on card if the manager wants it.

---

## Hygiene

Five commits this round (`fe73e7fb8` F2, `602a25d1d` F1, `0283cc7d6` N1, `5e018a28a` N2, this report), each
named-path (`git add` of the changed files only, never `-A`), single author (Ken Sanislo), no Co-Authored-By /
Claude-Session / Assisted-by lines, no attribution trailers.  The reports are tracked (the shared `info/exclude`
names `REPORT-gate-read-stall.md` / `FIX-REPORT.md` / `REVIEW-RESULT.md`; a plain named-path add updates them past
it, the `6b22f4d10` precedent); `PLAN-gate-read-stall.md` stays uncommitted (excluded).  `scratch/` is gitignored.
No secrets; no outside-repo code paths in the changes (the path-like strings above are the plan's / review's own
prose).  No sub-agents, no `git stash`, no `pkill -f` / `pgrep -f`; relative paths only (plus the sanctioned
`/opt/llm/saguaro/.venv/bin/python` for the CPU-only test modules and the system CUDA includes for the
`-fsyntax-only` build - compiling, not running).  The GPU discipline of the brief held throughout: nothing that
touches a GPU was run, and the card work above is left to the manager.