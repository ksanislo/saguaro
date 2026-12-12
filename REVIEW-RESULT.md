# REVIEW-RESULT — solo-loop-removal (role: reviewer, read-only, cycle 2)

Verdict: **FIX-FIRST**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` — 9 commits: the 6 the last review saw
(`ca966c1178`..`f3175a9d53`), the two fix commits of `FIX-REPORT.md` (`4b9d97c52a`, `25ce279245`) and the
FIX-REPORT commit itself (`1a8194d48c`) — against `PLAN-solo-loop-removal.md`, `REPORT-solo-loop-removal.md`,
the last round's REVIEW-RESULT (findings 1-4) and FIX-REPORT.md. No code was edited.

The last round's two actionable findings are fixed and verified (below). This cycle found two blockers the
CPU-only gates could not see: the engine's slot-session carve still turns `--batch 1` off — the server's new
default for every config — so the one-slot mode never runs and a default install answers nothing; and two test
modules that encode the removed behavior were never updated, so CI is red. Plus two regressions against rc5
that are not disclosed. These should be resolved before merge.

---

## The last round's findings — verified

### 1. [Blocker] two server tests failed on the stale "ordinary config gains nothing" assertion — FIXED (`4b9d97c52a`)

`serve/test_qfn_pool_cores.py:16` and `serve/test_qfn_repeatable.py:42` now expect `["--pack", "p", "--batch",
"1"]`, matching the production `parallel_args` (serve/qfn_engine.py:3863-3873: no `"parallel"`, no
`--batch`/`--slots` in the args → `["--batch", "1"]`; wired by `engine_args` at :3746/:3749;
`repeatable_sanitize` passes an ordinary config through at :3806-3807). FIX-REPORT records the fixer's runs
(25/25, 5/5). Not re-run here (the plan names no test modules); the assertions were verified statically against
the production code.

### 2. [High] step 1's RAM reclamation never fired on the default direct path — FIXED (`25ce279245`)

`ram_reclaim` gains the `adm_self` mode (engines/qfn/src/program/generate.cpp:23212) that `slot_admit_fit`'s
own loop sets (:17501). Verified in detail:

- the relaxed guard is sound: on the direct path `adm_active`/`in_prompt_read` (:22401-22402) and
  `conc_serving` (:22420) are the admission's OWN flags — `adm_run` sets them at the top of its run and
  `bells.stop` clears them (:22433-22434) — and the fit runs after `adm_quiet` and `pipe_drain`
  (:20559-20560), so nothing else is in flight; `share_live`, held reads (`cy_held_n > 0`) and
  `pipe_inflight()` still return 2 (:23212-23213).
- the skipped idle-slot park cannot touch the resume source (`adm_keep`, P125v); the replacement
  `conversations.evict_oldest()` (engines/qfn/include/strata/core/conversation_cache.hpp:577-592) skips
  pinned/paused/guarded entries and erases exactly one per success, so the loop at :17497-17503 terminates
  (each q==0 pass gives back one finite cached conversation; an empty or all-protected cache → false → q=1 →
  break).
- all three call sites pass the new argument: `solo_host_fit_r` :7164 (`-1, false`) and `slot_grow_or_end`
  :17594 (`b, false`) keep the strict guard (unchanged behaviour); the new loop fires only under
  `qsa_host_pin_failed()` (RAM short), and a q==2 break leaves the refusal exactly as before step 1.
- the copy_to_slot path's outcome is unchanged (its flags were already false; it now takes the cache route —
  the drop loop above rests the idle slots there too).

Card tests 7 and 1 remain the on-card confirmation (a memory-reclamation change; disclosed in FIX-REPORT).

### 3. [Low nit] dead `carry_leg`/`carry` code — documented, stands (FIX-REPORT finding 3)

Confirmed still dead: `carry = {}` (serve/qfn_engine.py:2170) is never mutated, so `add_carry`
(serve/qfn_engine.py:2454-2455, def :4327) never runs and `carry_leg` (def :4318) has no call sites. No
behaviour impact. The fixer's reason for leaving it (the brief forbids hand-editing serve/qfn_engine.py; the
generator is gone) is sound; note the file's own header (:3) declares "This file is the source: edit it
directly", so a follow-up may remove it directly.

### 4. [Info] the generated-file check — re-verified (FIX-REPORT finding 4)

No generator exists in this tree: `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` are both
absent (deleted by `3b064de7d9`, an ancestor of the base, "The generated file is now edited directly").
`serve/qfn_engine.py` is the only serve file changed and is self-declared source, so the brief's "source +
generator" requirement has no generator half here; the change is consistent with the file being source.

---

## Findings (by severity)

### 1. [Blocker] `fit < 2` still turns `--batch 1` off — the one-slot mode never runs, and a default install answers nothing

generate.cpp:6865-6870 — untouched by the diff (the base `3e72339715` carries the identical check at its
:6851):

```cpp
if (fit < 2) {
    std::fprintf(stderr, "... --batch is off: not two slot sessions fit ...");
    bslot_ss.clear();
    o.batch = 0;
}
```

The server's new default is `--batch 1` for every config that names no `--batch`/`--slots`/`"parallel"`
(serve/qfn_engine.py:3863-3865). At `--batch 1` the session carve at :6766 starts `fit = o.batch` = 1
(:6768) and `fit` can only fall (:6809, :6837), so `fit < 2` is always true: the WARNING prints, the slots
are cleared and `o.batch` becomes 0. This runs AFTER the new `--serve needs --batch` exit-2 check
(:6726-6730) has already passed, so the engine starts anyway — with zero slots. The chain then:

- INFO carries no `batch_slots` (the ternary at :15253), so the server sets `self.batch = 0`
  (serve/qfn_engine.py:1103);
- `generate()` takes the old GEN/GENI path (serve/qfn_engine.py:2743-2751) and sends `GEN <max_new>`;
- the engine refuses every GEN above one token (:23946-23951, the new refusal) → `engine_refusal` raises
  (serve/qfn_engine.py:2834-2836) → every request fails.

So the branch's central feature — "the one slot answers every request in turn" — never runs, and the default
install (no `"parallel"`) answers nothing. `--batch 2+` is unaffected (`fit = 2` passes the check), which is
why every CPU gate stays green: nothing in them starts the real engine (REPORT: "No GPU runs were possible
or attempted here"). The manager's card test 1 ("the engine must start with `--batch 1` (INFO
`batch_slots=1`...)") would catch this on a card; this review catches it before card time is spent.

The check encodes the pre-step-3 assumption that batch needs 2 or more slots — the same assumption the gate
itself updated (batch_gate.hpp:19) but this second site kept. Fix: `fit < 1` (off only when no session
fits), message reworded ("not one slot session fits"); the `else` branch's `slots_in_windows` clamp is then
a no-op at 1. Re-verify with card test 1 (INFO `batch_slots=1`, `slot_drafts=1` with `--mtp`) and the
one-mode soak.

### 2. [Blocker] two test modules encode the removed behavior and were never updated — CI is red

Neither file is in the diff; REPORT-solo-loop-removal.md:91-93 and FIX-REPORT.md:122-126 list only the four
modules that were updated and run.

- `serve/test_lone_in_main.py` — tests the `lone_in_main` feature this branch retires (REPORT judgement
  call 2). 13 of 14 tests fail: `idle()` (:153) reads `e.solo_leg`, an attribute the diff removed (no
  `solo_leg` remains in qfn_engine.py) → AttributeError in every test that calls `whole()` (:148);
  `LoneInMain`/`CancelDuringAMove` (:157-254) additionally assert the removed `GEN 1` / `BSTOP`-move command
  sequences — `generate_batched` no longer sends any GEN/GENI (the to_solo leg is gone). Only
  `test_the_engine_says_whether_its_slots_draft` (:269) passes (its slot_drafts INFO string survives at
  generate.cpp:15257). The module must be deleted or rewritten to the one-slot truth (its `SlotsThatDraft`
  class still pins real behavior worth keeping).
- `serve/test_batch_admit_fallback.py` — tests the fallback as "the driver continues the request in the solo
  session" (docstring :3-4). At least 5 tests fail and 2 error: the "goes on in the solo session" tests
  (:160, :178) and the "waits for its end"/"goes on in the main context" tests (:188, :210) — `_leave_slot`
  now waits for a running request and then either retries the slot or fails the request
  `EngineOutOfRam`/`EngineOutOfVram` (serve/qfn_engine.py:2516-2554), and the driver never sends the `GEN`
  lines these tests assert on; `SeveralWithoutRoom` reads the removed `eng.solo_leg` (:291) → AttributeError
  in both its tests (:295, :301). `EngineSpeaksIt` (:309) still passes (its three source strings survive at
  generate.cpp:17525/:27882/:28101). The module must be rewritten to the new contract (wait → retry → honest
  failure).

This is the same class as the last round's blocker (finding 1 there) — the branch does not pass its own
tests — and larger: two whole modules encoding removed features. Not run here (the plan names no test
modules; the run-only-plan-named rule); the failures are certain from the diff itself — a removed attribute
is read, a removed command is asserted on, and the fallback's contract changed in the diff.

### 3. [Medium — undisclosed regression] Mac (Metal) + `"parallel"` >= 4: the engine now refuses to start

Chain: the server passes `--batch 4` through untouched (serve/qfn_engine.py:3874; it has no Mac knowledge —
no platform check anywhere in it); the gate turns it off on Metal (`metal && batch > kMetalMaxSlots(3)` —
batch_gate.hpp:15/:20, pinned by batch_gate_test.cpp:35-36) → WARNING + `o.batch = 0` (generate.cpp:6710-6713)
→ the new serve check exits 2 (:6726-6730). rc5: the same config warned, turned batch off, and the solo loop
kept answering (one at a time); the server's own contract says "the engine warns and adjusts (recommend,
never force)" (serve/qfn_engine.py:3848-3852) — exit 2 is neither. The server retries the start, then every
request ends in EngineDied/503 (serve/qfn_engine.py:1049-1072). Not disclosed: REPORT's only Mac regression
is the draft-less decode (judgement call 2), and the CHANGELOG is silent. (The same shape hits `split_same`
+ `--batch` and a negative `--batch` — configs where exit 2 is defensible; the Metal case is the realistic
one, and `"parallel"` up to 8 is user-writable.) Fix options: clamp to `kMetalMaxSlots` on Mac the way
`slots_in_windows` clamps >8 (generate.cpp:6714-6720), or cap `"parallel"` server-side on Mac; at minimum
disclose it and add a Mac card-test row. Note the interaction with finding 1: with `fit < 2` unfixed, Mac
parallel 1-3 is broken too.

### 4. [Medium — undisclosed, the soak must judge] the CPU prefill share is no longer armed at `--batch 1`

`share_pool = o.batch <= 0 && !o.no_pool` (generate.cpp:10820) → at the new default `--batch 1`,
`arm_cpu_share(false, ...)` (:10871): the prompt path no longer takes the idle CPU pool for missing
experts. The batch-side share path (`rt_share`, :10844-10859) needs `SAGUARO_SHORT_READS` and a layer split
— neither is the single-GPU default. rc5's solo loop (batch 0) armed the share by default on one GPU
(`share_pool && stages.empty() && !multi_gpu && share_has_work`, :10871-10872). On the report's own target
configs (large MoE packs on RX 9070 XT / T4s, partially cached experts) this can slow prompt reads — exactly
the plan's bar ("nowhere slower than the release before", PLAN-solo-loop-removal.md:8) and the one-mode
soak's territory (card test 1's "a long prompt beside a decoding chat"). Not disclosed in REPORT. If the
soak shows a gap, single-GPU batch reads need their own share path (as `rt_share` does for splits); if not,
the measurement should still be said.

### 5. [Low] `a_pl_settle` left behind by the step-4 deletion — dead code + a new build warning

generate.cpp:14909-14925: its only caller was in the deleted pipelined-decode block (the base's
`a_pl_settle();` inside it); no caller remains in the tree. The project compiles generate.cpp with
`-Wall -Wextra` (engines/qfn/CMakeLists.txt:385-386; `-Werror` is opt-in, :393-394), so the build log gains
"variable 'a_pl_settle' set but not used". REPORT's gate (`scratch/syntax_check.sh`, no `-Wall`) could not
see it; my `-Wall -Wextra -fsyntax-only` run flags it (the `p2p_ok` warning beside it is a pre-existing
Metal-stub artifact — its use sits under `#if defined(SAGUARO_HAVE_DFLASH2)` at :11753, a region the diff
never touches). Runtime-harmless; clean it with the disclosed read-path `pl_pw` deletion candidate (REPORT
judgement call 3).

### 6. [Info] batch-0-only opt-ins a default install loses (undisclosed)

`--draft dmtp` refuses `--batch` (generate.cpp:7043, with a message) — dead with `--serve` now needing
`--batch`; `SAGUARO_PCIE_BALANCE=1` needs `o.batch <= 0` (:4642, silent); `--kv-grow` needs `o.batch == 0`
(:6461, with a message; sound — the slots carve their own K/V); non-serve + `--repeatable` loses the
one-shot CPU share (`o.batch <= 0` at :28499-28503, now that repeatable pins batch 1 at
repeatable.hpp:94). `--draft dflash2` was already CLI-only (:6999). None is on the plan's step-3 list or in
REPORT; all are opt-in or edge. The setup hint in saguaro.py still calls batch 1 "the solo path holds any
context" (pinned by test_batch_admit_fallback.py's SetupOneCardCheck) — stale wording, correct advice
(saguaro.py is outside the diff).

### 7. [Nit] stale comment

serve/qfn_engine.py:2380 — `continue   # the loop head: the main-context leg, or a slot`: the main-context
leg no longer exists (the retry head is slot-only).

### 8. [Carried] dead `carry_leg`/`carry` — documented, no action (see above, item 3)

---

## Gates run (all CPU-only, no GPU touched)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK — generate.cpp parses clean |
| the same + `-Wall -Wextra` (my addition) | 2 warnings: `a_pl_settle` (new — finding 5), `p2p_ok` (pre-existing stub artifact) |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as REPORT/FIX-REPORT |
| `python3 -m py_compile` on the changed and related serve files | OK |
| `batch_gate_test.cpp`, `repeatable_test.cpp` (`-fsyntax-only`) | OK (not run — the plan names no test modules) |

The five updated test modules were not re-run here (the plan names no test modules; the run-only-plan-named
rule); their assertions were verified statically against the production code, and FIX-REPORT records the
fixer's runs (25/25, 5/5, 6/6, 17 checks, repeatable OK). The two broken modules (finding 2) were verified
statically — the failures are certain from the diff itself.

## Checked, no finding

- **Step 2 (pictures into their slot)**: `adm_parse` takes `BGENI` in the server's exact shape (slot at
  offset 6, the keys loop stops at the first no-`=` token, the embeddings path, then ids —
  generate.cpp:19582-19634); the server's `img_keys` (serve/qfn_engine.py:1765-1768, lowercase hex,
  validated) parse with a graceful fallback to row hashing when absent or malformed
  (generate.cpp:20443-20446); `adm_load_images` (:20400-20467) mirrors the main context's GENI position
  build; `pos3` is in bounds (the table is `max_context + 64` cells, :5057, against the context check at
  :20490); the slot's `SlotRope` mirrors the copy path's (:27899-27907 vs :21243-21247), and
  `slot_rope_enabled()` is guaranteed on for every path that reaches it
  (`slot_rope_enable(o.vision && o.batch > 0 && !picture_serial)`, :5075 — the new path needs vision +
  direct admission, and direct admission needs `--serve` ⇒ `--batch` ≥ 1); the upload-failure path restores
  the identity table and says `BRE` (:20897-20903); partial/turn checkpoints carry the picture keys via the
  existing `imgs_below` (:13520; :20846, :21048, :21074); `sl.img` blocks slot reuse everywhere the old way
  did (:20525, :20574, :21361, :23003 — the disclosed per-turn re-read trade-off); `BGENI` is kept out of
  the queued-admission pieces at all four sites (:22258, :22373, :22530, :22562); the old way still answers
  (`picture_serial` → the `GENI 1` rewrite, :23518).
- **Step 3**: the gate takes batch 1 (batch_gate.hpp:19; the gate test updated to pin it); `--batch-mtp`
  auto-enables at batch ≥ 1 with `--serve` (:6655); tail-skip, PcieAuto and the prefill-helper source
  retarget to `o.batch <= 1` (:13995, :14002, :14018, :10777) — batch ≥ 2 behaves identically (both the old
  `== 0` and the new `<= 1` are false there); the pump's PcieAuto step refines `o.pcie_frac` and
  `drive.d.pcie_num` through `pcie_auto_step` (:14029-14044 — the local `share` is only the reference
  target; the refinement persists), and `req_pcie_hold` mirrors the solo loop's per-request-share hold
  (:18416, :23498, :26344; serve-thread only — the bells thread never touches it); `--repeatable` pins batch
  1 and refuses 2+ naming it (repeatable.hpp:79-80/:94; generate.cpp:4143-4146; the tests updated); the
  server's `repeatable_sanitize` keeps `--batch 0/1` and drops 2+ saying so (:3815, :3834-3836).
- **Step 4**: the one-shot (non-`--serve`) decode path is separate and untouched
  (`while ((int64_t) produced.size() < max_new)`, generate.cpp:29442); `GEN`/`GENI` above one token is
  refused at its parse (:23946-23951, single-line `ERR` + `fflush` + `continue`, serve thread); `GEN 1` —
  what the old way's admission rewrites a BGEN/BGENI to (:23518) — keeps the loop's first round as a
  one-round `do { ... } while (false)` (:27067), faithful to the old body; the server's `_leave_slot` is
  correct as written (`while not cancel.is_set()` + `else` → a cancelled request returns False for the
  caller's cancel check; `before` empty → break → the honest `ram`/`vram` failure; a running request ending
  or changing → False → the `again` retry, :2377-2380); the `before`-capture race is disclosed (REPORT
  judgement call 5); no dangling references to the retired server attributes remain (grep clean:
  `solo_leg`, `lone_in_main`, `to_solo`, `to_main`, `_claim_main`, `_left_alone`, `_end_solo_leg`,
  `TO_MAIN_MIN_LEFT`; `_ctl_mode` is only ever set to "batch" and the removed DONE-solo handler was dead
  with it; the removed `spec` local had no other user).
- **Feature-OFF / unchanged paths**: the diff's generate.cpp hunks are the serve block + start-up; in
  non-serve runs `o.batch` is 0, which satisfies the old `== 0` and the new `<= 1` gates identically (the
  one exception is the `--repeatable` edge, finding 6); the batch ≥ 2 slot decode is untouched; the old
  way's first round is preserved; `slot_admit_direct` is unchanged and still pinned by
  engines/qfn/tests/program/batch_read_test.cpp:111-113; `--pipeline-windows` is now unreachable under
  `--serve` (the gate refuses it with `--batch`, :5461, and `--serve` needs `--batch`) — disclosed as a
  deletion candidate (REPORT judgement call 3).
- **Locks / threads / stdout**: no new locks; `_leave_slot` checks under `slot_cv` and raises outside it;
  `no_room` is balanced in `try/finally`; the new stdout writes are single-line `printf` + `fflush` on the
  serve thread (the `BRE` image-upload failure, the `ERR GEN` refusal, the `_leave_slot` message with
  `flush=True`) — the existing interleaving pattern; the PcieAuto lines go to stderr.
- **No secrets, no out-of-repo paths** in any added line of the diff (scanned; the only path-like strings
  are in-repo test references inside FIX-REPORT.md).
- **Commit hygiene**: nine commits, each naming only its own paths; no Co-Authored-By / Claude-Session /
  Assisted-by trailers; REPORT/PLAN uncommitted (the shared exclude names them); FIX-REPORT.md committed
  (the fix-cycle house way — other branches do the same); the CHANGELOG bullet sits under the 1.3.6 section
  in user words (CHANGELOG.md:33-38).
- **Tests exercise the change, where CPU-testable**: the five updated modules pin the gate, the repeatable
  pins and the server-args defaults; the engine runtime (BGENI slot reads, the reclamation loop, the GEN
  refusal, start-up) has no CPU test and rests on the manager's card tests — consistent with the plan's
  no-GPU rule. The two untouched modules are finding 2.
- `session_file` (SAVE/RESTORE, serve/qfn_engine.py:2920) has no caller anywhere in the tree, so the
  engine's batch refusal of it (generate.cpp:23617) is currently unreachable; a future caller would meet it
  at batch 1 (note only).

## GPU / card tests left to the manager

None run here (no GPU, per the rule). REPORT-solo-loop-removal.md:97-131's items 1-12 stand, with these
additions/changes after the fixes above:

1. **One-mode soak (test 1) is the finding-1 gate**: after the `fit < 2` fix, the default config must start
   with INFO `batch_slots=1` and `slot_drafts=1` (`--mtp`), and the card benchmark vs rc5 must hold — it
   also decides finding 4 (the CPU prefill share): watch the long-prompt numbers.
2. **A Mac row for finding 3**: `"parallel": 4` on Metal must either start with 3 slots (clamp fix) or
   refuse cleanly with a said reason — and test 6's Mac decode-without-drafts number is still owed.
3. **Test 7 (no-room fallback)** is still owed for the reclamation fix: with another request running,
   `BADM 0 ram`/`solo` waits and retries the slot; with nothing running the request fails `ram`/`vram` —
   and with finding 1 fixed, confirm the direct path now reclaims (FIX-REPORT's card-7 note).
4. **CI**: the two broken modules (finding 2) fixed or deleted, then the whole serve test suite; the five
   updated modules re-run.

REVIEW-RESULT.md is the only file written and committed (force-added past the shared info/exclude that names
it, the house way); nothing else edited or committed; no attribution lines; no sub-agents; no GPU run, no
engine run, no nvidia-smi; every run CPU-only and in-worktree, one at a time.