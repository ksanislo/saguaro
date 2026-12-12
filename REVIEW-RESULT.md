# REVIEW-RESULT — solo-loop-removal (role: reviewer, read-only, cycle 4)

Verdict: **MERGE-WITH-NITS**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` — 20 commits: the 6 the first review saw
(`ca966c1178`..`f3175a9d53`), cycle 2's two fixes and report (`4b9d97c52a`, `25ce279245`, `1a8194d48c`) and its
REVIEW-RESULT (`5110b15630`), cycle 3's five fixes and report (`12b3a40fdc`, `a7f01a4b27`, `bc4e474a0f`,
`f3efd521ce`, `108ded6fda`, `b686c86e5c`), cycle 3's REVIEW-RESULT (`d1c043a94e`), and this cycle's two fix
commits (`cb1c7ae395`, `7eeb2635b5`) with their FIX-REPORT (`6011ca23ed`) — against
`PLAN-solo-loop-removal.md`, `REPORT-solo-loop-removal.md`, cycle 3's REVIEW-RESULT (finding 1 + nits 2-3 + the
carry) and `FIX-REPORT.md` (cycle 4). No code was edited.

Cycle 3's three actionable items are each fixed in the commit they name, and I verified all three against the
code below — including an exhaustive check that no serve path reaches READY with zero slots any more. The
fourth-cycle carry (serve/qfn_engine.py's stale comment and dead `carry_leg`) is legitimate under the brief's
explicit no-hand-edit rule: the prescribed generator workflow does not exist in this tree (verified below), so
it stays carried. One new nit of mine (a one-shot `--repeatable` start-up WARNING) and the disclosed
follow-ups ride below. The merge is conditioned on the manager's card tests: the plan's bar ("nowhere slower
than the release before") can only be judged on a card, and no card was run or touched here.

---

## Cycle 3's findings — verified

### 1. [High] the `fit < 1` carve zeroed `--batch` AFTER the `--serve needs --batch` exit-2 check — FIXED (`cb1c7ae395`)

The `fit < 1` branch (generate.cpp:6882-6895) now prints the "not one slot session fits" WARNING, clears
`bslot_ss`, sets `o.batch = 0`, and — the fix — `if (o.serve)` prints the "--serve needs --batch 1 or more"
message and `return 2` (generate.cpp:6891-6895). Verified against the code:

- The message is byte-identical to the check above's (extracted both strings and diffed: identical).
- Both `return 2`s sit in the same function and scope (`main`; the diff hunk header confirms), so the new exit
  needs no cleanup the old check's exit did not also skip. `bslot_ss.clear()` before the return is pre-existing
  context (not added by this commit); the process exits, so the OS reclaims whatever `SessionState`'s plain
  struct (no user destructor — session.hpp:32) leaves behind.
- The fixer chose the in-branch re-check over moving the :6738 check below the carve, citing the review's own
  caveat. Correct call: `resolve_groups_auto` (:6766), the `--batch-groups` divide warning (:6767-6771) and
  `qsa_set_host_elastic_slots(o.serve && o.batch > 0)` (:6776) all read `o.batch` between the check and the
  carve, and the in-branch choice leaves every one of their orderings untouched.
- **The startup matrix is now closed — I enumerated every way `o.batch` can end at 0 under `--serve`:** the only
  two `o.batch = 0` sites in the file are the gate-off at :6725 (BEFORE the :6738-6742 serve check, so exit 2)
  and the carve at :6886 (now caught by the new re-check). `slots_in_windows` cannot return 0 (`kVerifyMaxT = 8`,
  verify_kernels.hpp:22, and the decrement loop stops at `cap`), and the Mac clamp sets `kMetalMaxSlots = 3`
  (batch_gate.hpp:15), never 0. `split_same` and negative `--batch` still exit 2 through the gate (:6723-6725 →
  :6738). So no serve run reaches READY with zero slots through the engine's own exit any more.
- The carve is serve-only in practice: the gate zeroes any non-serve `o.batch != 0` at :6725 ("it needs --serve",
  batch_gate.hpp:18) before the carve's `if (o.batch > 0)` at :6778, so the new `if (o.serve)` re-check is always
  in force where it lives, and the non-serve fall-through (`o.batch = 0`, one-shot path separate) is unchanged.
- The FIX-REPORT's account matches the code on every point I checked (the false cycle-3 claim corrected, the
  WARNING printing first, the new card-test row added).

### 2. [Nit] the comment misstated the old bug's outcome — FIXED (`cb1c7ae395`)

The comment beside the carve (generate.cpp:6877-6881) now says the old `fit < 2` bug turned the server's default
`--batch 1` off and that — the check running BEFORE the carve — "the engine then started with zero slots and
answered nothing - REVIEW-RESULT cycle 2 finding 1", and points at the new re-check. The record now teaches the
right sequence, as the review directed.

### 3. [Nit] the stale `a_pl_idle` comment block — FIXED (`7eeb2635b5`)

Comment-only reword (generate.cpp:14542-14547): the pipelined decode loop is described in the past tense, the
block says step 4 deleted it and `a_pl_idle` has had no setter since, the two rules "can never fire", and the
dead mechanism rides the disclosed dead-code follow-up. Verified: no `a_pl_idle = ` assignment remains anywhere
in the file; the only references are the declaration (:14618) and the guards (:14769, :14792), permanently inert
as the comment now says. The companion deletion holds too: `a_pl_settle` has zero references (bc4e474a0f).

### 4. [Carried] serve/qfn_engine.py's stale comment and dead `carry_leg` — carry verified legitimate, fourth cycle

The items are exactly as carried: the stale "main-context leg" comment (serve/qfn_engine.py:2380 — the retry
head is slot-only now), the "the engine runs one at a time" wording (:1105 — `self.batch or 'one at a time'`,
stale for any engine that reports zero slots, though finding 1's fix makes that state unreachable through the
engine's own exit), and the dead `carry`/`add_carry`/`carry_leg` (:2170 init, :2454-2455 the only use —
`carry` is never written since `carry_leg` has no caller, defs :4318/:4327). No behavior impact.

The carry's ground is sound and I re-verified it: the brief's rule is explicit ("Never edit serve/qfn_engine.py
by hand: change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py"), and that workflow
does not exist in this tree — `tools/saguaro/extract_qfn_engine.py` is absent and `engines/qfn/serve/` is
absent; both were deleted by `3b064de7d9` ("serve/qfn_engine.py is the source; delete Strata's dead server"),
which I verified is an ancestor of the base, and the file's own header (:3) declares "This file is the source:
edit it directly". The tension is worth the record: the coder did edit this file directly for the plan's
functional changes (`65682bfcd8`, `d6005f9b6f` — the only way those could be made), while the fixer declines
the cosmetic cleanup under the same prohibition. That reading is conservative and consistent with cycles 2-3;
the cleanup belongs to a follow-up allowed to touch the file directly, in one commit, per cycle 3's note.

---

## Findings (by severity)

### 1. [Nit] a one-shot `--repeatable` run now prints "--batch 1 is off: it needs --serve" at start-up

`apply_repeatable` (generate.cpp:4143-4152, before the gate block) pins `o.batch = 1` via repeatable.hpp:94
(the old pin was 0). A one-shot run (no `--serve`) with `--repeatable` — or `SAGUARO_REPEATABLE=1` (:4142) —
therefore enters the gate block (:6702, `o.batch != 0`), where `off_reason`'s `!serve` rule (batch_gate.hpp:18)
turns batch off with the WARNING "--batch 1 is off: it needs --serve" (:6724), and the run proceeds with
`o.batch = 0` as before. At base the pin was 0, so the gate block was skipped and no WARNING printed. Cosmetic
only — no behavior change (every downstream read sees 0 either way) and a rare mode (repeatable is a serve
feature; the server always passes `--serve` plus `--batch 1`) — but the WARNING names a setting the run did not
ask for, and the :4148-4151 line still says "batch 1 (the one slot)" for a run whose batch the gate then
zeroes. Worth a one-line guard in the follow-up (skip the pin when `!o.serve`, or skip the WARNING for the
mode's own pin); not worth a cycle.

### 2. [Carried] serve/qfn_engine.py's stale comment and dead `carry_leg` — fourth cycle; see above

One commit in the follow-up allowed to touch the file directly: :2380 (the "main-context leg" comment), :1105
(the "one at a time" wording), :2170 + :2454-2455 + :4318/:4327 (the dead `carry`/`add_carry`/`carry_leg`).
No behavior impact either way.

### 3. [Disclosed] the dead-code follow-ups and known regressions — stand as disclosed, no new finding

The REPORT's judgement calls are unchanged and correctly disclosed: the one-round block's unreachable
multi-round machinery (drafting/DraftPolicy/lookup-chain/burst under `first_window` guards), the read path's
`pl_pw`/`read_windows_pl` pipelining, the `a_pl_idle`/due-vector mechanism (now honestly commented, 7eeb2635b5),
the old way's first round (load-bearing — deleting it would empty the `SAGUARO_SLOT_ADMIT=0` admissions), and
the main context's memory (still a home for the old way, so it cannot go yet). The two known regressions are
disclosed and in the CHANGELOG under user words: Mac decode without drafts until per-slot drafting lands (the
bar's one exception — card test 6 quantifies it), and picture turns re-reading the whole prompt (step 2's
trade-off — card test 5 measures it). The step-4 deviation from the plan's ~1,400-line map (~700 engine +
~180 server lines, the map predating the tree) is stated plainly in the REPORT. None of these is a review
finding; they are the disclosed shape of the change, and the manager's card tests are the judge of the two
regressions against the bar.

---

## Gates run (all CPU-only, no GPU touched, nothing built with nvcc/hipcc, no engine started, no test binary run)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK — generate.cpp parses clean at HEAD |
| the same + `-Wall -Wextra` | 1 warning: the pre-existing `p2p_ok` stub artifact (generate.cpp:11689). Verified pre-existing: the branch diff has no hunk in the 11500-12000 region and never mentions `p2p_ok`/`DFLASH2` |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as REPORT/FIX-REPORT |
| `python3 tools/check_hip_compat.py .` | OK |
| `python3 -m py_compile` on all 8 touched serve files | OK |
| `g++ -fsyntax-only` of `batch_gate_test.cpp` and `repeatable_test.cpp` | both parse OK against the current headers (compiled, NOT run) |
| test modules | NONE run — the plan names no test modules (the run-only-plan-named rule); cycle 3's static traces of the two rewritten modules stand, and this cycle's commits touch no Python |

## Checked, no finding

- **Feature-OFF / unchanged paths**: this cycle's commits touch only serve-path code (the re-check is inside
  `if (o.serve)`) and comments. Non-serve one-shot runs keep `o.batch = 0` (the gate zeroes any asked batch
  before the carve, and the carve is serve-only); the `<= 1` retargets behave as the old `== 0` did there; the
  batch >= 2 slot decode, the old way's first round and the read path are untouched by the fix commits. The one
  deviation is nit 1 above (one-shot `--repeatable`'s start-up WARNING), cosmetic only.
- **Locks / threads / stdout**: the fix commits add no locks, no threads and no stdout writes — the new lines
  are stderr `fprintf`s at single-threaded start-up, in the same pattern as the existing check's message. The
  server's lock discipline (cycle 2/3 traces: `_leave_slot` raises outside `slot_cv`, `no_room` balanced in
  try/finally) is unchanged — this cycle does not touch serve/qfn_engine.py.
- **Generated file**: serve/qfn_engine.py is self-declared source (header :3; `3b064de7d9`, an ancestor of the
  base, deleted the generator and `engines/qfn/serve/`), and the fix commits do not touch it. The brief's
  "source + generator" rule has no generator half in this tree; the coder's direct edits to it (the two plan
  commits) were accepted by cycles 1-3 for the same reason.
- **No secrets, no out-of-repo paths**: scanned every added line of the full diff — the only path-like strings
  are in-repo references and `serve/test_lone_in_main.py:202`'s `"/tmp/pictures"` fixture, which predates the
  base and is a fake-engine identifier the fake never touches the filesystem with. No key/secret patterns.
- **Tests exercise the change, where CPU-checkable**: `batch_gate_test.cpp` pins the new gate exactly
  (`--batch 1` stays on, batch_gate_test.cpp:30, :50; negative `--batch` says "1 or more", :41-44) and
  `repeatable_test.cpp` pins the new mode (batch pinned to 1, explicit `--batch 1` no conflict, `--batch 2`
  refused naming it and leaving the view untouched). One weakness noted in passing, not a finding: the
  repeatable test's `batch_mtp` pin only covers the default-false case, though `apply` no longer forces it off
  (a stronger pin would set it true and check it stays). The two rewritten Python modules pin the server
  contract end-to-end (cycle 3's trace stands; `BROKEN` marker if `GEN`/`GENI` ever comes back). The
  engine-side changes (`fit < 1` exit, the Mac clamp, step 1's reclamation) have no CPU test — they rest on the
  manager's card tests, consistent with the plan's no-GPU rule.
- **Commit hygiene**: all 20 commits in the range name only their own paths (no `git add -A`); no
  Co-Authored-By / Claude-Session / Assisted-by trailers (grep clean across the range); REPORT/PLAN/REVIEW-BRIEF
  stay uncommitted (the shared exclude names them); the FIX-REPORT and REVIEW-RESULT commits touch only their
  own `.md`; the diff since cycle 3's review is exactly `generate.cpp` (23 lines) + `FIX-REPORT.md`.

## GPU / card tests left to the manager

None run here (no GPU, per the rule). Build fresh (new build dirs only) for CUDA, HIP and Metal. The current
list is cycle 3's REVIEW-RESULT as restated self-contained in FIX-REPORT.md (cycle 4), items 1-5 — all stand:

1. **Finding 1's gate (the new row).** A config where not ONE slot session fits (`--serve`, e.g. an oversized
   `--max-context` on a small card, or a hand `--batch 1` with a starved card) must refuse to start — exit 2
   with the "--serve needs --batch" message, after the "not one slot session fits" WARNING — not start with
   zero slots and fail every request.
2. **Card test 1 (one-mode soak) — the bar.** Default single-GPU config: the engine starts with `--batch 1`
   (INFO `batch_slots=1`, `slot_drafts=1` with `--mtp`), the server does not warn; the card benchmark vs
   1.3.6-rc5 (lone chat 97.5-100.5% / 99.7-101.6%, two chats RX 9070 XT 114 → 135-139 tok/s, 4 x T4 123 → 153,
   a long prompt beside a decoding chat, 32K context, idle VRAM give-back). Bar: nowhere slower than rc5 — and
   the long-prompt numbers decide cycle 2's finding 4 (the CPU prefill share at `--batch 1`, stands as
   disclosed).
3. **The Mac row.** `"parallel": 4` starts with 3 slots (WARNING + INFO `batch_slots=3`), `"parallel"` 1-3
   unchanged, a `split_same` config still exits 2; test 6's Mac decode-without-drafts number is owed (the bar's
   one known exception).
4. **Test 7 (no-room fallback).** With another request running, `BADM 0 ram`/`solo` waits and retries the slot;
   with nothing running the request fails `ram`/`vram`; and the direct path reclaims (cycle 2's card-7 note).
5. **CI (CPU-only).** The whole serve suite — the two rewritten modules (8/8 and 12/12 per cycle 3's
   FIX-REPORT), the five cycle-2 modules — plus `batch_gate_test`, `repeatable_test` and the plan's C++ CPU
   suite.

Plus REPORT-solo-loop-removal.md's items 2-12 (PcieAuto, tail-skip, repeatable, pictures, the old way's
byte-for-byte answer, the start-up refusals, GEN > 1's ERR), none of which the fix commits touch.

REVIEW-RESULT.md is the only file written and committed (it is tracked; the shared exclude names only
REPORT/PLAN/REVIEW-BRIEF); nothing else edited or committed; no attribution lines; no sub-agents; no GPU run,
no engine run, no nvidia-smi; every run CPU-only and in-worktree, one at a time; relative paths only; scratch
output under `scratch/` (`review_c4b_syntax.txt`, `review_c4b_wall.txt`, `fix1.diff`, `fix3.diff`, `msg1.txt`,
`msg2.txt`, `c4_files.txt`).