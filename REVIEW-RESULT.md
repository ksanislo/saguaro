# REVIEW-RESULT gate-read-stall - FIX-FIRST: the fix round's (a)-(d) are all in the diff and their own code is clean (the pure rules verify, the tests pass, the drop is complete, the test-copy isolation is sound), but the two engine fixes each cover ONE of the engine's two single-card piecewise read paths and miss the other's - (b)'s chunk cap sits in `read_part` while the manager's own "KV staged" evidence ties the real 3.2 s gap to the SLOT_ADMIT admission read, whose ~16K pieces (b) does not cap; and (a)'s anchor reset misses the fifth site a slot goes active (`generate.cpp:27625`), where the idle false positive the fix targets is still reachable. On the available evidence the release blocker's REAL gap is not closed, so the card re-run should not be spent until the path question is settled and the missed site is covered.

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (281 commits) at `c5c8a0fd4` against
`PLAN-gate-read-stall.md` (as amended 12-08: CORRECTION 13:10, MANAGER FINDING 13:20, MANAGER 13:42),
`REPORT-gate-read-stall.md` and `FIX-REPORT.md`, read-only per `REVIEW-BRIEF.md`; this file the one write. The range
in three parts, as the prior reviews left it: the first 264 commits are unchanged ancestors of the round reviewed at
`de15649af` (that MERGE-WITH-NITS verdict stands); the round's six commits (`5172c5b1f..00801cfe8`) were reviewed at
`42037f5bc` (MERGE-WITH-NITS) and the review-fix round's three (`481f3bc4a`/`565d65a60`/`ea0cfe7fc`) at `436599124`
(FIX-FIRST, for the missing (a)-(d)). **This review's subject is the six new commits `436599124..HEAD`** - the fix
round `3fbae97cc` (a), `945e2e1dd` (b), `74c515898` (c), `47dce0a22` (d), and the two report updates `1a7b879f7` /
`c5c8a0fd4` - 264 + 6 + 1 + 3 + 1 + 6 = 281. The prior rounds' verdicts stand for their commits AS CODE; everything
below is new ground or the (a)-(d) items the FIX-FIRST review found absent.

## 1. VERDICT: FIX-FIRST - and what that means here

No correctness bug was found in the diff's own code: the pure rules verify, the four named test modules pass, the
read-beside drop is complete and base-identical, and the test-copy isolation is sound (sections 3-4). FIX-FIRST is not
about a defect in what landed - it is about COVERAGE. The engine has two single-card piecewise read paths, and the fix
round's two engine fixes each cover one and miss the other:

- **(a) idle-gap anchor reset** covers the SLOT_ADMIT admission's activation sites (`generate.cpp:20365`, `:20554`,
  `:21183`) and the takeover landing (`:18539`) - but NOT the serial `read_part` path's activation site (`:27625`).
- **(b) beside-chunk cap** covers the `read_part` piecewise read's pieces (`:25284-25310`) - but NOT the SLOT_ADMIT
  admission read's pieces (`:21049`, sized by `P` at `:20825`).

The manager's MANAGER FINDING 13:20 ties the real 3.2 s gap's chunk to the engine's "KV staged" line - which is logged
ONLY by the SLOT_ADMIT admission path (`generate.cpp:21220-21230`), the path (b) does not cap. So on the evidence the
plan itself carries, **(b) caps the wrong path for the release blocker's real gap**, and the gate re-run would still
FAIL on the 3,176 ms chunk. That is the finding that drives FIX-FIRST; the missed activation site (F1) is a smaller,
certain companion. Both are small fixes. The card re-run is the designated verification, but spending mortar + Paul on
a run whose central fix may be inert is not - settle the path and cover the site first.

## 2. Findings, by severity

### F2 (HIGH, pending verification) - (b)'s cap is in `read_part`; the manager's evidence points at the SLOT_ADMIT admission read, which (b) does not cap

The engine reads a prompt beside live slots through (at least) two separate piecewise paths on a single card:

1. **`read_part`** (`engines/qfn/src/program/generate.cpp:24668-25360`, called only from `:25891` in the serial GEN
   handler) - the control-line read for a pure solo GEN and for a BGEN that did NOT go `adm_direct` (SAGUARO_SLOT_ADMIT
   off, or `adm_decide` at `:19200` sent it the old way). Its piece loop is `for (int64_t q = a0; q < b0;)` at
   `:25272`, piece `piece = piece_now()` at `:25256`. **(b)'s cap lives here** (`:25284-25310`: `beside_chunk(piece,
   rate)` while `!piped && !planned && batch_on()`).

2. **The SLOT_ADMIT admission read** (`adm_read`, `generate.cpp:19902-21400`) - the read for a BGEN that DID go
   `adm_direct`. Its pieces are cut at `:21049-21057` (`z = std::min(j.n - 1, a + P)`) with `P =
   std::max<int64_t>(1, std::min(sp.chunk(), ...))` at `:20825` - on mortar `sp.chunk()` is the auto 16384
   (`generate.cpp:10628` "prompt chunk auto: 16384 tokens"), so `P ≈ 16384`, exactly the "16K prompt chunk" of the real
   gap. The pieces are enqueued (`sp.enqueue`, `:21070-21072`) and read by the prompt path; the slots get a window only
   between pieces. **(b) does not touch this path.** Its only chunk limit is the static loan knob `SAGUARO_SLOT_ADMIT_CHUNK`
   (`adm_chunk_cap`, `:19361-19367`, default 0 = uncapped) - a fixed bound, not the dynamic ~1 s-at-measured-rate cap the
   plan asks for.

The two are genuinely separate: `adm_read` is defined before the main loop (`:22379`), `read_part` inside it, so
`adm_read` cannot reach `read_part`; the SLOT_ADMIT pieces go to `sp.enqueue`, not through `read_part`'s `run1`.

**Why this is the release blocker's gap.** The manager's MANAGER FINDING 13:20 (quoted in the plan and at
`REPORT-gate-read-stall.md:50-53`) identifies the real 3.2 s gap as "one 16K prompt chunk read beside live slots" and
dates it by "the chunk's 'KV staged this read' 11:22:53.041". `KV staged from RAM` is logged at `generate.cpp:21220`
into `sl.adm_notes` (printed at the admission's first token, `:15271`) - the SLOT_ADMIT admission breakdown. It is not
logged by `read_part` (the serial read's line is the `PP ...` at `:24593`) nor by the fast lane (`:17608` writes
"fast lane: ...", not "KV staged"). So the chunk that held the batch for 3,176 ms was read through the SLOT_ADMIT
admission path - the path (b) leaves uncapped. If the gate's beside reads go through SLOT_ADMIT, the 16K pieces are
still ~3.2 s at mortar's rate and the gate still FAILs on the real gap.

**The uncertainty, stated honestly.** The gate's config (`saguaro-qwen4.json`, "the newest in the repo root" per
`tools/card_tests/stall_gate.sh:17`) and the engine logs are OUTSIDE this worktree and were not read; whether the gate
sets SAGUARO_SLOT_ADMIT cannot be confirmed from here. Two things make it likely: the plan's TODO (1) names "the
SAGUARO_SLOT_ADMIT_MULTI read-beside choice" (MULTI implies SLOT_ADMIT - `adm_take` returns false without it,
`:19272`), and the manager read the SLOT_ADMIT-only "KV staged" line in the gate's own engine.log. But the coder's
report and the dropped `e4e8e757f` both consistently treat `read_part` as "the piecewise read" that runs beside the
slots, so either the coder believes the gate's reads go through `read_part` (contradicting the "KV staged" evidence) or
the SLOT_ADMIT path was overlooked. The card re-run would settle it empirically (a persistent 3.2 s gap names the
uncapped path) - but that is a mortar + Paul run to learn what a code read already suggests.

**What would close it.** Confirm which path the gate's beside reads use (the config's SAGUARO_SLOT_ADMIT, or the re-run
log's `KV staged` line). If SLOT_ADMIT (or both), cap the admission path's pieces too - the same `beside_chunk` rule at
the `P` sizing (`:20825`) or the cuts loop (`:21049`), while `batch_on()` - or set `SAGUARO_SLOT_ADMIT_CHUNK` in the
gate config as a stopgap (a static bound, not the plan's dynamic ~1 s rule). If the reads are confirmed to go through
`read_part`, F2 dissolves and only F1 + the nits remain (MERGE-WITH-NITS territory).

### F1 (MEDIUM, certain) - (a)'s anchor reset covers four of the five sites a slot goes active; the fifth (`:27625`, the serial `read_part` path) is missed, and the idle false positive is reachable through it

(a)'s rule is sound where it is applied: `gap_anchor_after_admit` (`stall_watch.hpp:57-61`) restarts the gap at the
admission that ends an idle stretch, and `BatchStallWatch::answer_admitted` (`generate.cpp:532-536`) applies it and
restarts the one-line latch. The commit applies it at "the four sites a slot goes active - the takeover's landing
(`:18539`) and the three admissions (`:20365`, `:20554`, `:21183`)". But there is a FIFTH site where a slot goes
active, and it carries no `answer_admitted`:

- `generate.cpp:27625`: `sl.active = !takeover;` - the serial GEN handler's slot-joins-the-batch step, reached for a
  BGEN/GEN that went the old way (`!adm_direct`) and finished its `read_part` read. The assignment form (`= !takeover`)
  differs from the four covered `= true` sites, which is the likely reason it was missed (the FIX-FIRST review's own
  site list - `:20352`/`:20539`/`:18528` - missed it too). At this site the slot goes inactive→active (a BGEN requires
  an inactive slot, `:22586`; nothing activates it between the BGEN and `:27625`), exactly the transition the other
  four reset.

**The false positive is reachable here, not merely theoretical.** After a pause, a serial-path request reads its prompt
while the engine sits idle - during that read no slot is active (`batch_on()` false), so the piece loop runs no decode
budget and no window (`:25325` `if (decode_share <= 0.0 || !batch_on()) continue;`), and `last_window` stays at the
pre-pause anchor. The slot then goes active at `:27625` with NO reset. The next main-loop iteration takes the no-line
branch (`:22441-22448`): `eidle_tick()` runs BEFORE the first `batch_step()` - and `eidle_tick` opens with an
unconditional `BatchStallPhase _stp(stall_watch, "elastic idle tick")` (`:22190`), whose destructor calls `check()`.
At that check `decoding` is true (the slot is active), `said` is false, and the gap spans the whole idle stretch plus
the read - over the bar for any long read - so `stall_due` (`stall_watch.hpp:42-47`) fires and names "elastic idle
tick". The pause the fix is meant to erase produces a line again, on this path. (The four covered sites reset the
anchor before this can happen; `:27625` does not.)

**Severity.** MEDIUM, not HIGH: whether the GATE hits this path depends on the same open question as F2 - if the gate's
requests all go SLOT_ADMIT (`adm_read`), `:27625` is not exercised and the false positive stays latent (it would still
bite a production config with SAGUARO_SLOT_ADMIT off, or any BGEN `adm_decide` refuses). But it is a certain
incompleteness against the fix's own claim ("the four sites a slot goes active" - there are five), and the fix is one
line: call `stall_watch.answer_admitted(Clock::now(), !(stall_watch.decoding && stall_watch.decoding()))` before
`:27625`'s `sl.active = !takeover` when `!takeover` (the takeover arm leaves the slot `reading`, not active - it lands
at `:18539`, already covered), or disclose the scope explicitly.

### N1 (LOW) - the reports cite a commit hash that does not exist: `74c51589f` (actual `74c515898`)

`REPORT-gate-read-stall.md` cites `74c51589f` 8 times (the commit table at `:15`, `:17`, `:18`, `:23`, the section
heading `:125`, `:198`, `:203`, `:305`) and `FIX-REPORT.md` 3 times. `git rev-parse 74c51589f` fails ("unknown
revision"); the (c) drop is `74c515898` (`git rev-parse 74c515898` → `74c51589893ee5...`). An off-by-one in the last
character, systematic across both files - anyone following the report's hashes to the drop lands on nothing. Fix the
hash where the reports are next touched.

### N2 (LOW) - the report's §1 simplifies the detector's "decoding" predicate

`REPORT-gate-read-stall.md:62-63` states the "slots were decoding" predicate is "`any b.active`
(`generate.cpp:17496-17499`)". The predicate is `any b.active || pipe_inflight()` (`generate.cpp:17496-17499`: the
loop over `bs` then `return pipe_inflight()`). The `pipe_inflight()` arm matters: it is why (a)'s `was_idle` rule
("no slot was answering, OR a group in flight", `stall_watch.hpp:54-56`) reads the detector's own predicate rather than
`batch_on()` alone - and the (a) commit message states it correctly ("nothing was in flight until it"). The report's
prose drops the arm; the cited line range does include it. Worth correcting so the report matches the code it cites.

## 3. What verified clean (the brief's checklist)

- **Correctness of what landed.** (a)'s pure rule `gap_anchor_after_admit` (`stall_watch.hpp:57-61`) is correct on
  every branch (the unit test pins it on the CORRECTION's own numbers - the three pauses restart the anchor, a busy
  admission keeps the window's, the anchor never moves before the last window, a restarted gap still catches a 60 s
  hold). (b)'s `beside_chunk` (`batch_read.hpp:42-49`) is correct: never above the chunk, floored at 512, unmeasured
  (rate ≤ 0) → the conservative 512 tok/s default (under the slowest gate-host rate, Paul's P40 ~767 tok/s), and the
  degenerate `chunk=0` guarded to 1 - all nine test cases check out by hand. (b)'s rate measurement is conservative as
  claimed: `rate = (q - a0) * 1000 / ms` with `ms` from `t_beside` spans the between-piece decode budgets, so the
  estimate under-reports the pure-read rate and the cap stays small (the first piece at the 512-token default). The
  cap's exclusions are right: `!piped && !planned` leaves the pipelined groups' pieces (`SAGUARO_PIPED_READ_PIECE`)
  and a `--prefill-pipe` plan's chunks alone, and a solo read (`!batch_on()`) keeps the whole chunk.
- **Feature-OFF byte-identical.** The only env feature in the range was `SAGUARO_READ_BESIDE`, and (c) removed it
  completely: no reference to `SAGUARO_READ_BESIDE` / `conc_beside` / `control_read_beside` / `read_beside` remains in
  any code, doc or test (grep clean; the two surviving hits are test METHOD names, not the switch). The concurrent
  block's gate is back to the base `piped && (pr_conc || slot_admit) && (req_imgs.empty() || slot_admit)`
  (`generate.cpp:24897`), the doorbell section / rows / pump / log tag are base, and `docs/SETTINGS.md`,
  `tools/test_settings_doc.py`, `tools/test_repeatable_switches.py` are BYTE-IDENTICAL to the base
  (`git diff 5172c5b1f..HEAD` over them is empty) - the switch's row and guard entries are gone with it, and the round
  adds no new env switch (the cap is a pure rule with constants, `batch_read.hpp:40-42`), so the doc tests' green state
  at base carries. The one kept deviation is the `conc_off` hoist (`generate.cpp:24869-24895`): verified
  side-effect-free - `concurrent_read_off` returns string literals only (`batch_read.hpp:64-72`), the setup builds
  from env reads and const getters (`stages_blobs()` is `const`, `expert_source.hpp:1015`), and `pr_conc`'s warning
  fires under exactly the base's condition (PIPED_CONCURRENT set nonzero AND a blocker named). (b)'s cap is
  unconditional (the plan asked for the cap, not a knob - `REPORT:198-200`), which is intended, not a feature-OFF
  violation; its numerics caveat is disclosed (`REPORT:240-243`).
- **Locks / threads / stdout.** `stall_watch`'s plain fields (`last_window`, `said`, `armed`) are touched only on the
  batch-loop thread: the four `answer_admitted` sites, `window_done` (`:17128`, `:17961`, `:18022`) and `check()` all
  run there; the takeover WORKER thread runs only `takeover_restore` (`:18574`, `:18616`) and lands via
  `takeover_land` on the loop thread (`:18593`) - so (a) introduces no cross-thread write and no nested acquire (it
  takes no lock). The round adds NO new stdout/stderr line (`git diff 436599124..HEAD` over `generate.cpp` has no
  added `printf`/`fprintf`; (c) restored the base's "concurrent" log tag verbatim), so no new line-interleaving
  surface. `in_mu` usage in the piece loop is unchanged base code.
- **Generated file.** Moot, as the report discloses (`REPORT:244-247`): `3b064de7d` deleted
  `tools/saguaro/extract_qfn_engine.py` and `engines/qfn/serve` before the base (both absent), and `serve/qfn_engine.py:3`
  states "This file is the source: edit it directly". The round touches neither `serve/qfn_engine.py` nor
  `serve/server.py` (`git diff 436599124..HEAD -- serve/qfn_engine.py serve/server.py` is empty).
- **Tests exercise the change - with a limit that matters here.** The four named modules pass (section 4) and pin the
  PURE rules and the gate/test-copy behaviour. But they do not - and cannot off-card - exercise the `generate.cpp`
  WIRING: which sites call `answer_admitted`, which read path the cap is on. F1 and F2 are both wiring gaps that no
  unit test catches; the card re-run is the only verification of the wiring. That limit is why the path question (F2)
  must be settled deliberately, not left to a run that may FAIL inconclusively.
- **No paths outside the repo, no secrets.** The code changes use repo-relative paths (`cardrun.ROOT`, "scratch/out",
  "var/..." fixtures). The path-like strings in the reports (`/opt/llm/saguaro/var/...`, `/data/llm/logs/...`) are the
  plan's evidence prose, marked as such - not code paths. No key, token or secret in any diff (the grep hits are report
  prose about "tokens"/"api_key").
- **Hygiene.** Single author (Ken Sanislo) across all six new commits; no attribution trailers (no Co-Authored-By /
  Claude-Session / Assisted-by); named-path commits matching the report's table per commit (`3fbae97cc` 5 files,
  `945e2e1dd` 4, `74c515898` 7, `47dce0a22` 3, the two report updates 1 each); the reports are tracked (force-added
  past the shared `info/exclude`), `PLAN-gate-read-stall.md` is untracked + ignored (`git check-ignore` confirms,
  exclude line 868) - the established house state, and `test_repo_tidy`'s red over the tracked report files is the
  disclosed house state until the next merge drops them (not re-run here; not plan-named).

## 4. Tests run (CPU-only, one at a time, `CUDA_VISIBLE_DEVICES` empty, repo venv, `nice -n 19`; logs under `scratch/review-grs4/`, gitignored)

| check | result | matches report |
|---|---|---|
| `stall_watch_test` (rebuilt, `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengines/qfn/include`) | `stall_watch_test: all passed` | yes (REPORT §6) |
| `batch_read_test` (rebuilt, same flags) | `batch_read_test: ok` | yes (REPORT §6) |
| `tools/card_tests/test_stall_gate.py` | `Ran 31 tests ... OK` | yes - 29 before + (a)'s two `TestIdleGap`; (b)'s fourth label rides the parameterised label test |
| `tools/card_tests/test_card_checks.py` | `Ran 60 tests ... OK` | yes - 57 before + (d)'s three |
| `generate.cpp -fsyntax-only` (`-std=c++20 -Wall -Wextra -DSTRATA_VERSION -Iengines/qfn/include -I/usr/local/cuda/include`) | rc 0, 0 errors; the only two warnings the known pre-existing unused `w` (`:18269`) and `p2p_ok` (`:11189`), both outside the round's hunks | yes (REPORT §6, exact) |

Not run, and why: `tools/test_settings_doc.py` / `tools/test_repeatable_switches.py` are not plan-named (the plan names
the detector, cap, gate-label and config-copy unit tests), so they were verified by READING instead - the three files
they check are byte-identical to base (section 3) and the round adds no env switch, so their base green state carries;
the report's "Ran 5 ... OK" for each is consistent with that. The full `tools` (117 files) and `serve` (1795 tests)
suites were not run (disclosed, `REPORT:224-226`); the changed files' own modules are green above. No engine binary
was built or run; no GPU of any kind touched.

## 5. GPU tests left to the manager (verified sensible, with one addition)

The report's §9 list stands and is correct: the stall-gate re-runs (mortar `SLOTS=4`, Paul `SLOTS=2`), the CUDA / HIP /
P40 builds (the fix is in the shared engine path, syntax-checked here, never built or run), the C++ unit modules under
a tests-on build, the full `tools` + `serve` suites in CI, and `test_repo_tidy` green once the next merge drops the
tracked report files. **One addition, from F2:** before spending the card re-run, settle which read path the gate's
beside reads use (the config's SAGUARO_SLOT_ADMIT, or the re-run log's `KV staged` line). If it is the SLOT_ADMIT
admission path, (b)'s cap is inert for the real gap and must be extended to `:20825`/`:21049` first - otherwise the
re-run FAILs on the same 3,176 ms chunk and the result is inconclusive (uncapped path vs some other cause). The same
re-run is what would confirm (a): the workload's pauses must produce NO detector line, and any remaining line must name
the real holder. No A/B rides this round ((c) dropped the switch, `REPORT:297-299`); if the manager reverses (c), the
round's same-tokens A/B comes back with it.

## 6. Dispositions and the path to merge

- **F2** - verify the gate's read path; if SLOT_ADMIT, extend the cap to the admission pieces (`beside_chunk` at
  `:20825`/`:21049` while `batch_on()`, or `SAGUARO_SLOT_ADMIT_CHUNK` in the gate config as a stopgap). If confirmed
  `read_part`, F2 dissolves.
- **F1** - one line: `answer_admitted` before `:27625`'s `sl.active = !takeover` (guarded `!takeover`), or disclose
  the scope.
- **N1 / N2** - fix the hash and the predicate prose where the reports are next touched.

Everything the round landed verifies as code (sections 3-4); the FIX-REPORT's finding-by-finding disposition is
accurate. FIX-FIRST is solely because the release blocker's REAL gap is, on the plan's own evidence, left uncapped (F2)
and a certain companion gap remains in (a) (F1) - both small, both better closed than spent on a card run that may not
be conclusive. With F2 resolved (capped or confirmed inert) and F1 covered, this is MERGE-WITH-NITS at worst.

*Reviewed read-only; `REVIEW-RESULT.md` the one write (tracked; a plain named-path add updates it past the shared
`info/exclude`, the `6b22f4d10` / prior-review precedent - the earlier verdicts stay in history at `42037f5bc` and
`436599124`). No code edited, nothing else committed, no attribution lines. No GPU of any kind - no CUDA/HIP binary,
no engine build or run, no `nvidia-smi`; every test CPU-only, one at a time, `CUDA_VISIBLE_DEVICES` empty, logs under
`scratch/review-grs4/`. Nothing outside the worktree read, listed or written (the gate config and the evidence logs
remain unreadable from here; the manager's readings of them ride in the plan).*