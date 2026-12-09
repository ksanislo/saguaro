# REVIEW-RESULT gate-read-stall - MERGE-WITH-NITS: every FIX-FIRST finding of the round-3 review (`9f433f9f1`) is fixed and verified - F2's cap now covers the SLOT_ADMIT admission path the "KV staged" evidence names, F1's anchor reset reaches the fifth site a slot goes active, N1/N2's report prose matches the code - and the two new nits are disclosed, narrow and non-blocking. The release blocker's real gap is now capped on BOTH single-card piecewise read paths; the card re-run is conclusive either way and is no longer blocked on settling the path first.

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (286 commits) at `4bc154662` against
`PLAN-gate-read-stall.md` (as amended 12-08: CORRECTION 13:10, MANAGER FINDING 13:20, MANAGER 13:42),
`REPORT-gate-read-stall.md` and `FIX-REPORT.md`, read-only per `REVIEW-BRIEF.md`; this file the one write. The range
in the parts the prior reviews left it: the first 264 commits are unchanged ancestors of the round reviewed at
`de15649af` (that MERGE-WITH-NITS verdict stands); the round's six commits (`5172c5b1f..00801cfe8`) were reviewed at
`42037f5bc` (MERGE-WITH-NITS); the review-fix round's three (`481f3bc4a`/`565d65a60`/`ea0cfe7fc`) at `436599124`; the
fix round's (a)-(d) plus its two report updates at `9f433f9f1` (FIX-FIRST: F1, F2, N1, N2). **This review's subject is
the five new commits `9f433f9f1..HEAD`** - `fe73e7fb8` (F2), `602a25d1d` (F1), `0283cc7d6` (N1), `5e018a28a` (N2),
`4bc154662` (the FIX-REPORT rewrite) - 264 + 6 + 1 + 3 + 1 + 6 + 5 = 286. The prior rounds' verdicts stand for their
commits AS CODE; everything below is new ground or the four findings the FIX-FIRST review left open.

## 1. VERDICT: MERGE-WITH-NITS

The round-3 review's FIX-FIRST was about COVERAGE, not defect: the two engine fixes each covered one of the engine's
two single-card piecewise read paths. Both coverage gaps are now closed, each by exactly the fix the review proposed,
and verified below at the code and by the plan-named modules green at HEAD:

- **F2 (was HIGH)** - the beside-chunk cap now reaches the SLOT_ADMIT admission read (`fe73e7fb8`).
- **F1 (was MEDIUM)** - the idle-gap anchor reset now reaches the fifth site a slot goes active (`602a25d1d`).
- **N1 (was LOW)** - the reports cite `74c515898`, not the nonexistent `74c51589f` (`0283cc7d6` + the FIX-REPORT rewrite).
- **N2 (was LOW)** - the report's decoding predicate carries the `pipe_inflight()` arm (`5e018a28a`).

What remains are two LOW nits found in THIS review (section 2), both disclosed by the FIX-REPORT or inherent to the
review's own proposed fix, neither blocking the merge nor the card re-run. The path question the round-3 review put
in front of the card run is settled for the cap's purposes: the admission path is capped, `read_part` was already
capped, so the re-run is conclusive whichever path the gate's reads take - and the manager's own evidence ("KV
staged" line, `generate.cpp:21231`, printed ONLY by the MULTI admission's `finish`, over `j.pieces`) rules the
single-admission path out of the gate scenario by construction (it emits no such line).

## 2. Findings, by severity

### NIT-1 (LOW) - the plan's `prompt chunk beside` label does not reach the F2-capped admission pieces

The plan (MANAGER FINDING 13:20) says of the cap: "Label it 'prompt chunk beside'." That label exists at exactly one
site: `generate.cpp:25298`, wrapping a CAPPED PIECE OF `read_part` (`capped ? "prompt chunk beside" : "a prompt read's
piece"`). The F2 commit caps the admission path's pieces at the P sizing (`generate.cpp:20836`) but adds no label:
those pieces are enqueued (`sp.enqueue`) and read by the prompt path's own thread, and no `BatchStallPhase` wraps
them - the MULTI pump has none (the single-admission path's whole read is wrapped, `generate.cpp:19903`
"admission prompt read", but that is a different path). So if an over-bar gap ever remains on the admission path, the
line names the next MAIN-LOOP wrapped operation to exit - the same mislabel class the plan's item (3) set out to fix
(the real 3.2 s gap's old label `slot grow or end`, `generate.cpp:16691`, "named the next wrapped operation to exit,
not the chunk that held").

**Why LOW, not higher.** (1) The label is a diagnostic for the FAILURE case - the cap is the fix, and a working cap
keeps every admission piece ~0.1 s (mortar) / ~0.7 s (Paul) at 512 tokens, under the 2 s bar, so no line is said at
all. (2) The FIX-REPORT discloses it outright (`FIX-REPORT.md:211-212`: "no over-bar gap at `prompt chunk beside`
(or whatever operation the admission path's pieces exit under)"). (3) The round-3 review's own F2 disposition asked
only for the cap ("the same `beside_chunk` rule at the `P` sizing (`:20825`) or the cuts loop (`:21049`), while
`batch_on()`"), not for a label there, and the fix implements exactly that. (4) The re-run's log still names A real
holder and shows which path ran (the "KV staged" line vs the `PP` line), so the manager is not left blind - only
possibly misled about WHERE to look if a gap survives the cap. If the manager wants the plan's wording carried to the
last site, the follow-up is a phase marker (or a note on the admission's breakdown line) around the MULTI pump's
piece feed; it changes no behaviour.

### NIT-2 (LOW) - the admission cap is a sizing-time snapshot: a read sized while idle keeps the big chunk even if a slot goes active mid-run

`generate.cpp:20836` reads `batch_on()` ONCE per `adm_multi_run`, at the run's P sizing - `adm_multi_run` is called
once (`generate.cpp:21653`) and its pump runs to completion inside. `queue_pieces` then cuts the WHOLE `[at, n-1)` in
one pass (`generate.cpp:21060-21068`), so the cap is fixed for the run's life. Two directions follow:

- A run sized WHILE BUSY stays capped for its life - the conservative direction, and the one the gate's scenario
  needs (slots 0/1/3 already decoding when the 90K arrives: the manager's evidence has them decoding BESIDE the
  read, so `batch_on()` is true at sizing and the cap applies). Covered.
- A run sized WHILE IDLE keeps the big chunks even if a slot goes active DURING the read. Reachable: admission A1
  sized while the engine sits idle, a second admission A2 read quickly and its slot goes active (BRA 1) while A1 is
  still reading - A1's remaining pieces then cut at the big chunk while A2's slot decodes beside them, the plan's
  "while >= 1 slot has an answer in progress" condition true but the cap not applied to those pieces.

**Why LOW, not higher.** (1) The FIX-REPORT discloses it exactly (`FIX-REPORT.md:88-92`): "A slot that goes active
AFTER sizing keeps the run's pieces as sized; the conservative direction is preserved ... A read that starts
genuinely solo (nothing answering) keeps the big chunk, per the plan." (2) The round-3 review's proposed fix was
itself a sizing-time read ("`beside_chunk` at `:20825` ... while `batch_on()`"), and `queue_pieces`'s cut-all-pieces-
in-one-pass structure makes a per-piece re-check a larger change (the pieces are already enqueued; re-cutting them
mid-read is a redesign of the pump's feeding, `br_feed`/`cy_feed` included). (3) The gate's workload does not
produce the shape: the plan's TODO(1) and the manager's finding both describe the 90K arriving beside ALREADY-
decoding slots. (4) If the shape ever bites, the re-run's log shows it (an over-bar gap at a `PP`-less admission with
big `BRP` piece jumps). The plan's own rule ("solo reads keep the big chunk") is arguably satisfied by reading
"solo" at sizing time; the stricter per-piece reading is a follow-up knob-free change if the manager wants it.

### The four round-3 findings - all FIXED, verified

- **F2 (HIGH) - FIXED (`fe73e7fb8`).** `generate.cpp:20825-20836`: `P` (was `const`, now mutable) is capped by
  `if (batch_on()) P = strata::program::beside_chunk(P, 0.0);` - the SAME pure rule (b) landed
  (`batch_read.hpp:42-49`), at the admission run's P sizing. One change covers all THREE cut sites that consume `P`:
  `queue_pieces` (`:21061`), `br_feed` (`:21296`), `cy_feed` (`:21331`) - all three verified to cut by `P` and all
  defined after the cap (the `[&]` captures see the capped value). The arithmetic checks out: rate 0.0 is the
  unmeasured default (`batch_read.hpp:45`) -> `by_time = 512*1000/1000 = 512` -> the cap is `min(P, max(512, 512))`
  = `min(P, 512)`: never above P, never below it when P < 512, 512 tokens otherwise - ~0.1 s at mortar's ~5120 tok/s,
  ~0.7 s at Paul's P40 ~767 tok/s, both under the 2 s bar and under the plan's ~1 s budget. The conservative
  unmeasured default is right here and the commit message says why: `queue_pieces` cuts ALL pieces before ANY is
  read, so nothing of this run is measurable at sizing time (unlike `read_part`, which ratchets per piece,
  `generate.cpp:25289-25291`). The evidence chain holds at the code: "KV staged from RAM" is printed at
  `generate.cpp:21231` ONLY, inside `adm_multi_run`'s `finish`, over `j.pieces` - the MULTI path alone - so the
  manager's dated gap went through the path this commit caps, and the single-admission `adm_read` (no pieces, one
  `sp.run` at `:20127`, wrapped whole at `:19903`) is excluded from the gate scenario by the evidence itself, not
  merely by scope. The interaction with the loan is unchanged and consistent with the existing `SAGUARO_READ_YIELD`
  precedent: the loan is sized from `piece`/`o.prefill_chunk` (`:20745`, `:20790`) and `run_reach` (the prompt's
  reach), neither touched by the cap - as `cy_chunk` already caps pieces with the loan standing. `P`'s only other
  consumers are the three cut sites (verified by scan: `:20825` sizing, `:20836` cap, `:21061`/`:21296`/`:21331`
  cuts - nothing else reads it).
- **F1 (MEDIUM) - FIXED (`602a25d1d`).** `generate.cpp:27642-27644`: `if (!takeover) stall_watch.answer_admitted(
  Clock::now(), !(stall_watch.decoding && stall_watch.decoding()));` immediately before `sl.active = !takeover;`
  (`:27644`) - the review's one-liner, verbatim. Verified: (1) the call pattern is IDENTICAL to the four covered
  sites (`:18539`, `:20365`, `:20554`, `:21194`, each immediately before its `sl.active = true` at `:18540`/
  `:20366`/`:20555`/`:21195`); (2) the `!takeover` guard is right - the takeover arm leaves the slot `reading`
  (`sl.active = false`, `sl.reading = takeover`), and the landing carries its own reset at `:18539`; (3) the site is
  on the batch-loop thread (the handler's own comment: "Without the pipe the windows are batch_step's synchronous
  ones: none can be in flight while this handler runs", `:27584-27585`), so no cross-thread write to `stall_watch`'s
  plain fields; (4) the reset runs BEFORE the slot goes active, so `was_idle` reflects the OTHER slots - the pause-
  then-serial-read scenario the review traced gets its anchor restarted; (5) coverage is now COMPLETE: a scan of
  every `.active` assignment in `engines/qfn/src` finds exactly five slot-activation sites (the five above; the
  `= false` sites are deactivations, and `agate.active`/`G.active`/`ts.active`/`adm_active` are other objects), all
  five covered, and no activation site exists outside `generate.cpp`. The pure rule is unchanged
  (`stall_watch.hpp:59-63`, `generate.cpp:532-536`) and stays unit-tested.
- **N1 (LOW) - FIXED (`0283cc7d6` + `4bc154662`).** All eight `74c51589f` citations in `REPORT-gate-read-stall.md`
  now read `74c515898` (verified: zero `74c51589f` remain in the REPORT; the FIX-REPORT's remaining hits are its
  quotations of the review's finding text, correct as prose). `git rev-parse 74c515898` resolves.
- **N2 (LOW) - FIXED (`5e018a28a`).** `REPORT-gate-read-stall.md:62-64` now states the predicate as
  `any b.active || pipe_inflight()` with the arm spelled out - verified against the code at `generate.cpp:17496-
  17499` (the loop over `bs`, then `return pipe_inflight()`), exactly as the fix words it.

## 3. What verified clean (the brief's checklist)

- **Correctness of what landed.** See section 2: the cap's arithmetic, its three cut sites, the F1 call's placement,
  pattern and thread; the pure rules unchanged from the round-3 verification (`beside_chunk`
  `batch_read.hpp:42-49`, `gap_anchor_after_admit` `stall_watch.hpp:59-63`). `generate.cpp -fsyntax-only` at HEAD
  (re-run here, `scratch/review-grs5/syntax_head.log`): rc 0, 0 errors, the only two warnings the known
  pre-existing unused `w` (`:18269`) and `p2p_ok` (`:11189`) - matching the FIX-REPORT exactly, including its
  disclosure that the macro must be the STRING form (`-DSTRATA_VERSION="0.1.49.2"`; the CMake definition at
  `engines/qfn/CMakeLists.txt:33` and the concatenation at `generate.cpp:14565` verified - a value-less define
  reproduces the error the FIX-REPORT describes).
- **Feature-OFF byte-identical.** The only env feature in the range was `SAGUARO_READ_BESIDE`, removed completely by
  (c): zero references to `SAGUARO_READ_BESIDE`/`conc_beside`/`control_read_beside` anywhere in `engines/`, `docs/`,
  `tools/`, `serve/` (grep clean). This round adds NO new env switch (the two engine commits add no `getenv`), no new
  knob - the cap is the pure rule with constants, as the plan asked. `serve/`, `docs/`, `tools/test_settings_doc.py`
  and `tools/test_repeatable_switches.py` are byte-identical across `9f433f9f1..HEAD` (empty diff), so the doc tests'
  green state at base carries. The cap's behaviour change (beside reads take smaller chunks beside live slots, on
  every backend) is the plan's ask, unconditional by design, with its numerics caveat disclosed (`REPORT:240-243`,
  `FIX-REPORT:93-94`) - the same posture the round-3 review accepted for (b).
- **Locks / threads / stdout.** No new mutex, no new lock acquire of any kind (`answer_admitted` takes no lock;
  `batch_on()` reads `bs[].active` plain). The F1 site is on the batch-loop thread (verified above) - all six
  `answer_admitted` sites, `window_done` and `check()` remain single-threaded. The F2 site reads `batch_on()` on the
  same thread. NO new stdout/stderr line in either engine commit (the diff adds one comment block + one line at the
  P sizing, and a comment + two lines at the F1 site; zero added `printf`/`fprintf` - grep clean), so no new line-
  interleaving surface. The piece loop's `in_mu` usage is untouched base code.
- **Generated file.** Moot and untouched: `serve/qfn_engine.py` and `serve/server.py` have an EMPTY diff across
  `9f433f9f1..HEAD` (and the generator/`engines/qfn/serve` were deleted by `3b064de7d` before the base, as the
  report discloses at `REPORT:244-249`). The engine changes are in the hand-written `engines/qfn/src/program/
  generate.cpp`.
- **Tests exercise the change - with the disclosed wiring limit.** The four plan-named modules pass at HEAD
  (section 4) and pin the pure rules, the gate's reading of the labels (including `prompt chunk beside`,
  `tools/card_tests/test_stall_gate.py:89`) and the idle-gap rule (`TestIdleGap`, `:126-165`), and the test-copy
  isolation (`test_card_checks.py`, 60 OK). The two engine commits are WIRING (which site calls the rule) - no
  off-card unit test exercises wiring, as both the round-3 review and the FIX-REPORT state
  (`FIX-REPORT.md:126-129`); the card re-run is the wiring's verification, and it is now conclusive on the path
  question (section 1).
- **No paths outside the repo, no secrets.** The diff adds repo-relative comments and env names only (`batch_read.
  hpp`, `SAGUARO_SLOT_ADMIT_CHUNK`, `SAGUARO_READ_YIELD`); no key, token or secret in any added line; the path-like
  strings in the reports are the plan's evidence prose, marked as such.
- **Hygiene.** Five named-path commits (`fe73e7fb8` 1 file, `602a25d1d` 1, `0283cc7d6` 1, `5e018a28a` 1,
  `4bc154662` 1 - `git show --stat` each), single author (Ken Sanislo, author AND committer on all five), zero
  attribution trailers (no Co-Authored-By / Claude-Session / Assisted-by - grep clean). The reports are tracked
  (force-added past the shared `info/exclude` that names `REPORT-*.md` at line 28 and `REVIEW-RESULT.md`/
  `FIX-REPORT.md` at 42-43 - the house way); `PLAN-gate-read-stall.md` stays uncommitted (exclude line 868,
  `git check-ignore` confirms). Worktree clean at review time; `scratch/` gitignored (verified). `test_repo_tidy`'s
  red over the tracked report files is the disclosed house state until the next merge drops them (not plan-named,
  not run).

## 4. Tests run (CPU-only, one at a time, `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19`; logs under `scratch/review-grs5/`, gitignored)

| check | result | matches FIX-REPORT |
|---|---|---|
| `generate.cpp -fsyntax-only` at HEAD (`-std=c++20 -Wall -Wextra '-DSTRATA_VERSION="0.1.49.2"' -I engines/qfn/include -I the system CUDA includes`) | rc 0, 0 errors; the two known pre-existing warnings only (`w` `:18269`, `p2p_ok` `:11189`) | yes, exact |
| `batch_read_test` (rebuilt: `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -I engines/qfn/include`) | `batch_read_test: ok` | yes |
| `stall_watch_test` (rebuilt the same way) | `stall_watch_test: all passed` | yes |
| `tools/card_tests/test_stall_gate.py` | `Ran 31 tests ... OK` | yes |
| `tools/card_tests/test_card_checks.py` | `Ran 60 tests ... OK` | yes |

Not run, and why: the full `tools` (117 files) and `serve` (1795 tests) suites (disclosed, `FIX-REPORT.md:191-193`;
the changed files' own modules are green above); `tools/test_settings_doc.py` / `tools/test_repeatable_switches.py`
(not plan-named; the files they check are byte-identical to base and the round adds no env switch - their base green
state carries, as the round-3 review verified); `test_repo_tidy` (not plan-named; the disclosed house state). No
engine binary was built or run; no GPU of any kind touched (no CUDA/HIP test binary, no engine, no `nvidia-smi`).
The system CUDA headers for the `-fsyntax-only` build are compiling, not running; the sanctioned venv python ran the
two CPU-only Python modules.

## 5. GPU tests left to the manager (the FIX-REPORT's list, verified sensible - unchanged)

1. **The stall gate, both cards** - `tools/card_tests/stall_gate.sh` with this tree's engine: mortar (gfx1201, 4
   slots) `SLOTS=4 SAGUARO_TEST_EXE=<the built saguaro-qfn> ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`;
   Paul (P40, 2 slots) `SLOTS=2 ...`. Confirm: the worst all-slot gap under the 2 s bar (`GATE_MS`); the workload's
   pauses produce NO detector line on EITHER read path ((a) + F1's five-site reset); the beside read's chunks stay
   ~1 s on BOTH piecewise paths (F2 + (b)); the test copy writes NOTHING into the install's `var/` ((d)). Record
   which path ran (the "KV staged" line = the MULTI admission, `generate.cpp:21231`; the `PP` line = `read_part`,
   `:24593`) - it tells the manager which cap closed the real gap, and under NIT-1 an over-bar gap on the admission
   path would name a main-loop operation, not the chunk.
2. **The builds** - CUDA (Paul/P40), HIP (mortar/gfx1201) and any other backend: the fix is in the shared engine
   path (`generate.cpp`), syntax-checked here, never built or run; use the STRING form of `STRATA_VERSION`
   (`FIX-REPORT.md:184-189`).
3. **The C++ unit modules under a tests-on build** - `batch_read_test`, `stall_watch_test`: compile and pass
   CPU-only here; a tests-on build runs them in place.
4. **The full `tools` + `serve` suites** in CI, and `test_repo_tidy` green once the next merge drops the tracked
   report files.
5. **No A/B rides this round**: the read-beside switch is gone ((c), `74c515898`); if the manager reverses (c), the
   round's same-tokens A/B comes back with it. The cap's numerics caveat (long-context greedy answers beside live
   slots can differ from the uncapped run, as `--prefill N` does) is weighed on card if the manager wants it.

## 6. Disposition and the path to merge

MERGE-WITH-NITS. Both round-3 coverage gaps are closed and verified; the two new nits are disclosed, narrow (NIT-1
is a failure-case diagnostic; NIT-2 needs a two-concurrent-admission shape the gate workload does not produce), and
owe nothing to the release. Neither nit blocks the merge or the card re-run; both are one-line-scale follow-ups if
the manager wants them (NIT-1: a label/note on the MULTI pump's pieces; NIT-2: a per-piece re-check of `batch_on()`
in the pump's feeding). The card re-run (section 5) is the release blocker's verification and is now conclusive on
the path question - spend it.

*This review ran git reads, source reads and the CPU-only checks above inside the worktree; nothing outside it read,
listed or written (the system CUDA includes and the sanctioned venv python are compile/test, not data); no GPU of any
kind; no code edited. REVIEW-RESULT.md is the one write - tracked, a named-path add updates it past the shared
`info/exclude` (line 42), the house way; nothing else committed; no attribution lines.*