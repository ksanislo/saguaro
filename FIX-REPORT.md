# FIX-REPORT — solo-loop-removal (role: fixer, cycle 4)

Branch `saguaro/q1-solo-loop-removal`. Works through `REVIEW-RESULT.md` (cycle 3, verdict FIX-FIRST) against
`PLAN-solo-loop-removal.md`. No GPU was run or touched — every gate below is CPU-only, nothing was built with
nvcc/hipcc, no engine process started. The card tests are left to the manager and listed at the end. Each fix is
its own commit (named paths, no `git add -A`, no attribution lines).

## Summary

| # | finding (severity) | action | commit |
|---|---|---|---|
| 1 | the `fit < 1` carve zeroes `--batch` AFTER the `--serve needs --batch` exit-2 check — a card that cannot hold one slot session starts up and answers nothing, and cycle 3's FIX-REPORT claimed otherwise (High) | **fixed** — the `fit < 1` branch re-checks `--serve` and exits 2; the false claim is corrected below | `cb1c7ae395` |
| 2 | the fix's own comment misstates the old bug's outcome (Nit) | **fixed** — reworded in the same commit, as the review directs ("reword it while fixing finding 1") | `cb1c7ae395` |
| 3 | stale comment block for the dead `a_pl_idle` mechanism (Nit) | **fixed** — comment-only reword; the dead mechanism itself rides the disclosed dead-code follow-up, as the review says | `7eeb2635b5` |
| 4 | serve/qfn_engine.py's stale comment (:2380), the "one at a time" wording (:1105, per finding 1) and the dead `carry_leg`/`carry` (Carried) | **not changed — carried a fourth cycle**; the brief forbids hand-editing that file and the prescribed generator does not exist (re-verified below) | — |

---

## Finding 1 — [High, fixed] the `fit < 1` carve zeroed `--batch` past the exit-2 check

The review's chain is exactly right, and cycle 3's FIX-REPORT (old :36-38) was wrong: it claimed "A card where not
even one session fits still turns batch off and meets the `--serve` check's exit 2". It does not — the check
(then generate.cpp:6738-6742, now :6738-6742 unchanged) runs *before* the carve block (`if (o.batch > 0)` at
:6778), so the carve's `fit < 1` branch set `o.batch = 0` past the point of no return: the engine reached READY
with zero slots, the server printed "the engine runs one at a time" (serve/qfn_engine.py:1105 — a lie in that
state), `generate()` took the old GEN path and the engine refused every `GEN` above one token. Every request
failed on an install that looked alive — cycle 2's blocker shape in the one case the `fit < 1` fix left open, and
a regression against rc5, which answered that config through its solo loop. It is reachable through the normal
setup flow: the server passes `--batch 1` for every config that names none (serve/qfn_engine.py:3863-3864).

**What I changed** (`engines/qfn/src/program/generate.cpp`, commit `cb1c7ae395`). The review's first option —
the smaller one: inside the `fit < 1` branch, after `bslot_ss.clear()` and `o.batch = 0`, `if (o.serve)` print
the same "--serve needs --batch 1 or more" message the check above gives and `return 2`. I did not move the :6738
check below the carve: the review's own caveat ("the fixer must verify nothing between :6738 and the carve's end
depends on `o.batch` staying as asked") is real — `resolve_groups_auto` (:6766-6771), the `--batch-groups` divide
warning and `qsa_set_host_elastic_slots(o.serve && o.batch > 0)` (:6776) all read `o.batch` in between, and the
in-branch re-check leaves every one of their orderings untouched. The non-serve path is unchanged: `o.batch = 0`
still falls through (the gate returns nullptr at batch, and the one-shot decode path is separate), exactly as
before. The WARNING ("not one slot session fits ...") prints first, so the operator sees both why and what happens.

**Verified (CPU-only).** `bash scratch/syntax_check.sh` OK (Metal-compat stubs, `-fsyntax-only`); `-Wall -Wextra`
adds no new warning (only the pre-existing `p2p_ok` stub artifact at generate.cpp:11689); `tools/check_non_linux.py`
30/31 OK (`mtp.cpp` skipped, no ggml.h checkout); `tools/check_hip_compat.py` OK. The static trace: the new
`return 2` sits in the same function and scope as the existing :6741 `return 2` (the parser confirms); nothing
between the branch and the return needs cleanup the old check did not also skip (the process exits; `bslot_ss`
was already cleared, freeing the session states). The on-card confirmation is the new card-test row 1 below —
cycle 3's FIX-REPORT hid the hole by claiming coverage; this report lists it instead.

**The false claim, corrected.** Cycle 3's FIX-REPORT.md:36-38 stated the not-one-fits case "meets the `--serve`
check's exit 2". It did not, and this cycle's fix makes it true: a serve run on a card that cannot hold one slot
session now exits 2 with the same message, before READY.

## Nit 2 — [Nit, fixed] the comment misstated the old bug's outcome

Same commit (`cb1c7ae395`), as the review directs ("reword it while fixing finding 1 so the record does not teach
the wrong sequence"). The comment beside the carve said the old `fit < 2` bug meant "--serve then exited 2 with no
slots"; it did not — the check ran before the carve, so the engine started with zero slots and answered nothing.
The comment now says exactly that, names the ordering hole (cycle 2's finding 1) and points at the re-check that
closes it for the not-one-fits case (cycle 3's finding 1).

## Nit 3 — [Nit, fixed] the stale `a_pl_idle` comment block

Commit `7eeb2635b5`, comment-only. The block described the pipelined decode loop's two rules as live ("the tier
keeps two rules (a_pl_idle, set by that loop alone; ...)"), but step 4 deleted that loop and `a_pl_idle` has had
no setter since (verified: no `a_pl_idle = ` assignment remains; the only references are the declaration at
:14618 and the guards at :14769/:14792, which are permanently inert). The block now says the loop is gone, the
rules can never fire, and the dead mechanism itself — `a_pl_idle`, `a_back_due`/`a_in_due`/`a_ram_due`,
`a_gap_seq`/`a_ram_mark`, the `pl` branches in `a_gap`/`adapt_tick` — rides the disclosed dead-code follow-up,
the same class as the read-path `pl_pw` candidate (REPORT judgement call 3). I did not delete the mechanism: the
review grades this a nit with "no behavior impact" and explicitly folds the cleanup into that follow-up, and the
guards sit in live `--adapt-async 1` code where a deletion is a behavior question, not a comment.

## Finding 4 — [Carried, not changed] serve/qfn_engine.py's stale comment and dead code — fourth cycle

Unchanged, for the reason cycle 2 and cycle 3 gave and this review verified sound: the brief for this role is
explicit — "Never edit serve/qfn_engine.py by hand: change engines/qfn/serve/server.py and run
tools/saguaro/extract_qfn_engine.py" — and I re-verified the prescribed workflow does not exist in this tree:
`tools/saguaro/` holds no `extract_qfn_engine.py` and `engines/qfn/serve/` is absent (deleted by `3b064de7d9`,
an ancestor of the base). An explicit prohibition does not lift on my judgement even when the file's own header
(:3) declares "This file is the source: edit it directly"; cycle 3's review agrees the call belongs to "a
follow-up allowed to touch the file directly".

**The follow-up, in one commit** (now three items, per cycle 3's carried note): serve/qfn_engine.py:2380 (the
"main-context leg" comment — the retry head is slot-only), :1105 (the "the engine runs one at a time" wording —
stale for a serve run that ends with zero slots, though finding 1's fix now makes that state unreachable through
the engine's own exit; the server-side string is still wrong for any engine that runs fewer slots than asked) and
the dead `carry_leg`/`add_carry`/`carry = {}` init and its one `if carry and ...` block (:2170, :2454-2455, def
:4318/:4327). No behavior impact either way.

---

## Gates run (all CPU-only, no GPU touched, nothing built with nvcc/hipcc, no engine started)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK after each of the two engine commits — generate.cpp parses clean |
| the same + `-Wall -Wextra` | 1 warning: the pre-existing `p2p_ok` stub artifact (generate.cpp:11689, under `SAGUARO_HAVE_DFLASH2`, a region this branch never touches) — no new warning from either commit |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as cycles 2 and 3 |
| `python3 tools/check_hip_compat.py .` | OK |
| test modules | NONE run — the plan names no test modules (the run-only-plan-named rule); cycle 3's review ran none either and verified the two rewritten modules statically. This cycle touches no Python; the engine-side change has no CPU test — it rests on the manager's card test 1 below, consistent with the plan's no-GPU rule |

## GPU / card tests left to the manager

None run here (no GPU, per the rule). Build fresh (new build dirs only) for CUDA, HIP and Metal.
`REPORT-solo-loop-removal.md`'s items and cycle 3 FIX-REPORT's items stand, with cycle 3's REVIEW-RESULT list as
the current one — restated here so this report is self-contained:

1. **New row — finding 1's gate.** A config where not ONE slot session fits (`--serve`, e.g. an oversized
   `--max-context` on a small card, or a hand `--batch 1` with a starved card) must refuse to start — exit 2 with
   the "--serve needs --batch" message (after the "not one slot session fits" WARNING) — not start with zero
   slots, print "the engine runs one at a time" and fail every request.
2. **Card test 1 (one-mode soak) — still the `fit < 1` gate and finding 4's judge.** Default single-GPU config,
   no `"parallel"`: the engine starts with `--batch 1`, INFO `batch_slots=1` and `slot_drafts=1` (`--mtp`), the
   server does not warn; card benchmark vs 1.3.6-rc5 (lone chat, two chats, long prompt beside a decoding chat,
   32K context, idle VRAM give-back). Bar: nowhere slower than rc5. **Watch the long-prompt numbers — if they are
   slower than rc5, the CPU prefill share at `--batch 1` (cycle 2 finding 4, stands as disclosed) is real and
   single-GPU batch reads need their own share path.**
3. **The Mac row — cycle 2 finding 3's clamp.** `"parallel": 4` starts with 3 slots: WARNING "the Mac build runs
   at most 3 conversations at once, so 3 slots", INFO `batch_slots=3`, chats answer (undrafted — test 6's
   Mac decode-without-drafts number is still owed). `"parallel"` 1-3 unchanged. A `split_same` config still exits
   2 with its said reason.
4. **Test 7 (no-room fallback) — still owed for the step-1 reclamation.** With another request running,
   `BADM 0 ram`/`solo` waits and retries the slot; with nothing running the request fails `ram`/`vram`; and
   confirm the direct path now reclaims (cycle 2 FIX-REPORT's card-7 note).
5. **CI (CPU-only).** The whole serve suite — including the two rewritten modules (8/8 and 12/12 per cycle 3's
   FIX-REPORT) and the five cycle-2 modules — plus `batch_gate_test`, `repeatable_test` and the plan's C++ CPU
   suite.

## Housekeeping

Two fix commits (`cb1c7ae395`, `7eeb2635b5`) plus this report's commit; each names only its own paths; no
`git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines; REPORT/PLAN uncommitted (the shared exclude
names them); nothing written or read outside the worktree; temp files under `scratch/` (the `-Wall` output at
`scratch/syntax_wall_c4.txt`); no sub-agents; no question asked — every step decided and carried through.