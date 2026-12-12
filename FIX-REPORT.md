# FIX-REPORT — solo-loop-removal (role: fixer, cycle 3)

Branch `saguaro/q1-solo-loop-removal`. Works through `REVIEW-RESULT.md` (cycle 2, verdict FIX-FIRST) against
`PLAN-solo-loop-removal.md`. No GPU was run or touched — every gate below is CPU-only, and nothing was built with
nvcc/hipcc either (the gate set is the one cycle 2 re-ran: the Metal-stub syntax check, the non-Linux and HIP
compat checkers). The card tests are left to the manager and listed at the end. Each fix is its own commit
(named paths, no `git add -A`, no attribution lines).

## Summary

| # | finding (severity) | action | commit |
|---|---|---|---|
| 1 | `fit < 2` still turns `--batch 1` off — the one-slot mode never runs, a default install answers nothing (Blocker) | **fixed** — the carve is off only when not ONE session fits | `12b3a40fdc` |
| 2 | two test modules encode the removed behavior, CI is red (Blocker) | **fixed** — both rewritten to the new truth, run green | `f3efd521ce`, `108ded6fda` |
| 3 | Mac (Metal) + `"parallel"` >= 4: the engine refuses to start (Medium, undisclosed) | **fixed** — the Metal cap clamps to 3 slots the way `slots_in_windows` clamps | `a7f01a4b27` |
| 4 | the CPU prefill share is no longer armed at `--batch 1` (Medium, undisclosed) | **not changed — the soak must judge**; disclosed here and made a card-test item | — |
| 5 | `a_pl_settle` left behind by step 4 — dead code + a new `-Wall` warning (Low) | **fixed** — deleted with its comment and the stale pointer to it | `bc4e474a0f` |
| 6 | batch-0-only opt-ins a default install loses (Info) | **disclosed, no action** — all opt-in or edge, none on the plan's step-3 list | — |
| 7 | stale comment at serve/qfn_engine.py:2380 (Nit) | **not changed** — the brief forbids hand-editing that file; see below | — |
| 8 | dead `carry_leg`/`carry` (Carried nit) | **not changed** — same prohibition; cycle 2's stance, which this review verified sound | — |

---

## Finding 1 — [Blocker, fixed] `fit < 2` turned the server's default `--batch 1` off

The chain the review traced is exactly right: at `--batch 1` the session carve starts `fit = 1` and `fit` can only
fall, so `fit < 2` was always true — the WARNING printed, the slots were cleared, `o.batch` became 0 *after* the
`--serve needs --batch` exit-2 check had passed, and the engine started with zero slots: INFO carried no
`batch_slots`, `generate()` took the old GEN path, and the engine's new refusal killed every request. The branch's
central feature never ran.

**What I changed** (`engines/qfn/src/program/generate.cpp`, commit `12b3a40fdc`). The check is now `fit < 1` — the
carve is off only when not ONE session fits — with the message reworded ("not one slot session fits"). This is the
same step-3 assumption the gate itself already updated (`batch_gate.hpp`: "the gate takes one slot as well as two
or more"); this was the second site it survived in. At `fit == 1` the `else` branch's `slots_in_windows` clamp is a
no-op (one slot is within `kVerifyMaxT` rows, generate.cpp:6688-6690), so the one-slot mode runs exactly as step 3
intended. A card where not even one session fits still turns batch off and meets the `--serve` check's exit 2 —
the honest answer for a card that cannot hold a slot at all.

**Verified (CPU-only).** `bash scratch/syntax_check.sh` OK; `tools/check_non_linux.py` 30/31 OK (`mtp.cpp` skipped,
no ggml.h checkout); `tools/check_hip_compat.py` OK. The on-card confirmation is card test 1 (INFO `batch_slots=1`,
`slot_drafts=1` with `--mtp`) — nothing in this tree starts the real engine, which is why every CPU gate stayed
green through the bug.

## Finding 2 — [Blocker, fixed] two test modules encoded the removed behavior

Both modules are rewritten in place (the review allows delete-or-rewrite; rewriting keeps the pins worth keeping
and the file names CI discovers).

**`serve/test_lone_in_main.py`** (commit `f3efd521ce`) — the `lone_in_main` feature is retired, so the module's
`LoneInMain`/`CancelDuringAMove` classes (13 of 14 tests failing on the removed `solo_leg` attribute and the removed
`GEN 1`/`BSTOP`-move sequences) are gone. What survives: the fake engine and scaffolding, `SlotsThatDraft` (the
review: "still pins real behavior worth keeping"), and `idle()` without `solo_leg`. The new `OneSlotEverywhere`
class pins the one-slot truth in their place: a lone request on a draft-less engine (Mac, `slot_drafts=0`) answers
in its slot; neighbours and later requests take slots; pictures read into their slot as `BGENI` and stay (step 2);
five-at-once still works; a cancel frees its slot; and `no_main_context()` pins that no `GEN`/`GENI`/bare `STOP`
ever goes out for a batch request — the retired shape cannot come back silently. Also in this commit: the
`slot_drafts` INFO comment in generate.cpp still said "the server runs a lone request in the main context" (a
stale comment I found while working the finding; the string the module pins is unchanged).

**`serve/test_batch_admit_fallback.py`** (commit `108ded6fda`) — rewritten to the new contract (wait → retry →
honest failure), as the review asks. The fake engine now speaks the slot protocol for a completed admission (`T`
first token, `DONE`, `BADM <slot> 1`, then `BT`/`BDONE`) and notes `BROKEN` if the driver ever sends `GEN`/`GENI`
(the solo leg is gone). The tests: a refusal with nothing running fails the request `EngineOutOfRam`/
`EngineOutOfVram` saying which refusal it was — the 1.3.4 bug's shape (one token, finish length, silent) and the
retired `GEN` re-send are both pinned never to return; a refusal with another request running waits for its end
(saying so), retries the slot, and the answer completes across both admissions (the `read0:` shape — the slot's
windows ended the read for memory before any token — takes the same route); the unmarked-`BADM` scope pin and the
cancel-while-waiting pin survive (the latter minus the removed `solo_leg` attribute); `SeveralWithoutRoom` now pins
that several room-less requests each fail honestly and leave the engine clean (`no_room` back to 0, every slot
free, the engine alive) instead of the main context answering them one after the other; `EngineSpeaksIt` and
`SetupOneCardCheck` are unchanged. Also in this commit: `serve/test_slot_solo.py`'s docstring still called the main
context "the batch-admit fallback's emergency home" — now it says the main context is no longer a home at all
(docstring only; that module's tests are untouched and were not run).

**Verified (CPU-only).** `python3 -m unittest serve.test_lone_in_main -v` → 8/8 OK in 12.7 s (was 15
failures/errors in 101 s); `python3 -m unittest serve.test_batch_admit_fallback -v` → 12/12 OK in 3.4 s (was 4
failures + 2 errors); `py_compile` OK on all three touched test files.

**On the run rule.** The plan names no test modules; the two modules above are the subject of finding 2 (named in
`REVIEW-RESULT.md`, which directs this cycle), and a "CI is red" fix that was not run would not be a fix — so
exactly those two were run, one at a time, CPU-only, against fake engines (no engine process, no GPU). The five
modules cycle 2 updated test server-side defaults this cycle does not touch; CI runs the whole suite (card test 4).

## Finding 3 — [Medium, fixed] Mac + `"parallel"` >= 4 refused to start; it now clamps to 3 slots

The chain: the server passes `--batch 4` through (no Mac knowledge in it), the gate turns batch off on Metal
(`metal && batch > kMetalMaxSlots`), and the new `--serve needs --batch` check exits 2 — where rc5 warned, turned
batch off, and let the solo loop keep answering, and the server's contract is "the engine warns and adjusts
(recommend, never force)". Exit 2 is neither, and the regression was undisclosed.

**What I changed** (`engines/qfn/src/program/generate.cpp`, commit `a7f01a4b27`). The review's first option: on
Metal, with `--serve` and no `split_same`, a `--batch` above `kMetalMaxSlots` now clamps to the cap with a WARNING
naming it ("the Mac build runs at most 3 conversations at once, so 3 slots") — the same shape as the
`slots_in_windows` clamp above `kVerifyMaxT` just below it. `split_same` and a negative `--batch` keep the refusal
(the review: exit 2 is defensible there), `off_reason` and `batch_gate_test.cpp` are untouched, and the clamp sits
after the `--batch-mtp` Metal refusal, so the Mac's 3 slots run undrafted as before. The server needs no change:
it already handles the engine running fewer slots than asked ("parallel requests: N asked, the engine runs M").
This also fixes Mac `parallel` 1-3 together with finding 1 (the review's closing note: with `fit < 2` unfixed those
were broken too).

**Verified (CPU-only).** `bash scratch/syntax_check.sh` OK — it compiles with `-DSAGUARO_GPU_METAL`, so the clamp
path is the one parsed; `-Wall -Wextra` adds no new warning; `tools/check_non_linux.py` 30/31 OK;
`tools/check_hip_compat.py` OK. The on-card confirmation is card test 2 (Mac row).

**CHANGELOG.** No new line: the plan names one under 1.3.6 (it stands, CHANGELOG.md:33-38), and the clamp repairs
a regression this branch introduced before any release — a user never sees the exit-2 shape. The disclosure the
finding asks for is here and in the card-test list.

## Finding 4 — [Medium, not changed] the CPU prefill share is no longer armed at `--batch 1` — the soak judges

Disclosed as the review asks. `share_pool = o.batch <= 0 && !o.no_pool` (generate.cpp:10820) means the new default
`--batch 1` reaches `arm_cpu_share(false, ...)`: the prompt path no longer takes the idle CPU pool for missing
experts, where rc5's solo loop (batch 0) armed the share by default on one GPU
(`share_pool && stages.empty() && !multi_gpu && share_has_work`). The batch-side share path (`rt_share`) needs
`SAGUARO_SHORT_READS` and a layer split — neither is the single-GPU default. On the report's own target configs
(large MoE packs on RX 9070 XT / T4s, partially cached experts) this can slow prompt reads — the plan's bar is
"nowhere slower than the release before".

**Why I did not change it.** The review itself frames this as the soak's call: "if the soak shows a gap, single-GPU
batch reads need their own share path (as `rt_share` does for splits); if not, the measurement should still be
said." The soak is a card test the manager runs (card test 1: "a long prompt beside a decoding chat"), and no CPU
gate here can produce the numbers. Arming a share path on the default path unmeasured cuts the other way — it
changes what the CPU pool does for every single-GPU install on a hunch, which is exactly what the bar forbids.
So: disclosed here, and card test 1 says what to watch. If the soak shows a gap, the fix is a share path for
single-GPU batch reads (relaxing `share_pool` to `o.batch <= 1` and checking what else keys off it), measured
against rc5 before it lands.

## Finding 5 — [Low, fixed] `a_pl_settle` deleted

Its only caller was in step 4's deleted pipelined-decode block. Deleted with its comment, and the `pl_drain`
invariant's parenthetical that pointed at it ("the decode loop then settles the asynchronous tier's round,
a_pl_settle, see its end.") — that loop is gone too. Commit `bc4e474a0f`.

**Verified (CPU-only).** `-Wall -Wextra -fsyntax-only` (the project's warning set for generate.cpp) now flags only
the pre-existing `p2p_ok` Metal-stub artifact (its use sits under `SAGUARO_HAVE_DFLASH2`, a region the branch never
touches) — the `a_pl_settle` warning is gone; `bash scratch/syntax_check.sh` OK; `tools/check_non_linux.py` 30/31
OK; `tools/check_hip_compat.py` OK. The read-path `pl_pw` deletion stays the disclosed follow-up candidate
(REPORT judgement call 3), as the review says.

## Finding 6 — [Info, disclosed] batch-0-only opt-ins a default install loses

No action, as enumerated: `--draft dmtp` refusing `--batch` (generate.cpp:7043) is dead with `--serve` now needing
`--batch`, but it refuses with a message and nothing asks for it; `SAGUARO_PCIE_BALANCE=1` (needs `o.batch <= 0`,
silent) is an opt-in env the plan's step-3 list does not carry; `--kv-grow` (needs `o.batch == 0`, with a message)
is sound — the slots carve their own K/V; non-serve `--repeatable` losing the one-shot CPU share (batch pinned to 1
at repeatable.hpp:94) is an edge beside an unchanged one-shot path; `--draft dflash2` was already CLI-only. All
are opt-in or edge, none is on the plan's step-3 list, and the review grades them Info.

The stale setup hint in saguaro.py ("the solo path holds any context") is left: the review itself notes it is
outside the diff and the advice is correct (`--parallel 1` is still the way out), and rewording it would churn
`SetupOneCardCheck`'s pin for zero behaviour. A follow-up may reword it; the one slot holds any context either way.

## Findings 7 and 8 — [Nit / Carried, not changed] serve/qfn_engine.py's stale comment and the dead `carry_leg`/`carry`

Both live in `serve/qfn_engine.py`, and the brief for this cycle is explicit: "Never edit serve/qfn_engine.py by
hand: change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py." That prescribed workflow no
longer exists in this tree — I re-verified `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` are both
absent (deleted by `3b064de7d9`, an ancestor of the base) — but an explicit prohibition does not lift itself on my
judgement, and cycle 2 left the same dead code for the same reason, which this review verified as sound
("documented, stands"). The review notes the file's own header (:3) declares "This file is the source: edit it
directly", so **a follow-up allowed to touch serve/qfn_engine.py directly should do both in one commit**: the
stale `continue   # the loop head: the main-context leg, or a slot` comment at :2380 (the retry head is slot-only)
and `carry_leg`/`add_carry`/the `carry = {}` init/its one `if carry and ...` block. No behaviour impact either way.

---

## Gates run (all CPU-only, no GPU touched, nothing built with nvcc/hipcc)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK after each of the three engine commits — generate.cpp parses clean |
| the same + `-Wall -Wextra` | 1 warning: the pre-existing `p2p_ok` stub artifact; `a_pl_settle`'s is gone (finding 5) |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as cycle 2 |
| `python3 tools/check_hip_compat.py .` | OK |
| `python3 -m py_compile` on the three touched test files | OK |
| `python3 -m unittest serve.test_lone_in_main -v` | 8/8 OK in 12.7 s (was 15 failures/errors in 101 s) |
| `python3 -m unittest serve.test_batch_admit_fallback -v` | 12/12 OK in 3.4 s (was 4 failures + 2 errors) |

`batch_gate_test.cpp` / `repeatable_test.cpp` were not re-run: this cycle touches neither header nor their pins
(`off_reason` is unchanged; the clamp lives in generate.cpp). CI runs them (card test 4).

## GPU / card tests left to the manager

None run here (no GPU, per the rule). Build fresh (new build dirs only) for CUDA, HIP and Metal. `REPORT-solo-loop-
removal.md`'s items 2-5 and 8-12 stand unchanged (PcieAuto under one slot; tail-skip default; repeatable; pictures;
logit_bias; the start-up refusals; `GEN` > 1's `ERR`; the old way's byte-for-byte parity). The four that bear on
this cycle:

1. **One-mode soak (test 1) — finding 1's gate and finding 4's judge.** Default single-GPU config, no `"parallel"`:
   the engine starts with `--batch 1`, INFO `batch_slots=1` and `slot_drafts=1` (`--mtp`), the server does not warn;
   card benchmark vs 1.3.6-rc5 (lone chat, two chats, long prompt beside a decoding chat, 32K context, idle VRAM
   give-back). Bar: nowhere slower than rc5. **Watch the long-prompt numbers — if they are slower than rc5, finding
   4 is real and single-GPU batch reads need their own CPU-pool share path.**
2. **A Mac (Metal) row — finding 3's clamp.** `"parallel": 4` starts with 3 slots: WARNING "the Mac build runs at
   most 3 conversations at once, so 3 slots", INFO `batch_slots=3`, chats answer (undrafted — test 6's number is
   still owed). `"parallel"` 1-3 unchanged. A `split_same` config still exits 2 with its said reason.
3. **Test 7 (no-room fallback) — still owed for cycle 2's reclamation fix.** With another request running,
   `BADM 0 ram`/`solo` waits and retries the slot; with nothing running the request fails `ram`/`vram`; and with
   finding 1 fixed, confirm the direct path now reclaims (cycle 2 FIX-REPORT's card-7 note).
4. **CI (CPU-only).** The whole serve suite — including the two rewritten modules (8/8 and 12/12 here) and the five
   cycle-2 modules — plus `batch_gate_test`, `repeatable_test` and the plan's C++ CPU suite.

## Housekeeping

Five fix commits (`12b3a40fdc`, `a7f01a4b27`, `bc4e474a0f`, `f3efd521ce`, `108ded6fda`) plus this report's commit;
each names only its own paths; no `git add -A`; no Co-Authored-By / Claude-Session / Assisted-by lines; REPORT/PLAN
uncommitted (the shared exclude names them); nothing written or read outside the worktree; temp files under
`scratch/`; no sub-agents; no question asked — every step decided and carried through.