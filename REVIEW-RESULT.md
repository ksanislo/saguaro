# REVIEW-RESULT — solo-loop-removal (role: reviewer, read-only, cycle 3)

Verdict: **FIX-FIRST**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` — 16 commits: the 6 the first review saw
(`ca966c1178`..`f3175a9d53`), cycle 2's two fix commits (`4b9d97c52a`, `25ce279245`) and its FIX-REPORT
(`1a8194d48c`), cycle 2's REVIEW-RESULT (`5110b15630`), and cycle 3's five fix commits (`12b3a40fdc`, `a7f01a4b27`,
`bc4e474a0f`, `f3efd521ce`, `108ded6fda`) with its FIX-REPORT (`b686c86e5c`) — against
`PLAN-solo-loop-removal.md`, `REPORT-solo-loop-removal.md`, cycle 2's REVIEW-RESULT (findings 1-8) and
`FIX-REPORT.md`. No code was edited.

Cycle 2's four actionable findings are each fixed in the commits they name, and I verified all four fixes
against the code below. One gap survives cycle 2's blocker, in the narrower case the FIX-REPORT claims is
covered: on a card where not even ONE slot session fits, the `fit < 1` carve still zeroes `--batch` AFTER the
`--serve needs --batch` exit-2 check has passed, so the engine starts with zero slots and every request fails —
the same "starts up and answers nothing" shape the branch exists to remove, and a regression against rc5, which
answered that config through its solo loop. The FIX-REPORT's claim to the contrary (FIX-REPORT.md:36-38) is
wrong, so the manager's card tests — which trust the report — do not cover it. One line of fix closes it.

---

## Cycle 2's findings — verified

### 1. [Blocker] `fit < 2` turned `--batch 1` off — FIXED for the universal case (`12b3a40fdc`), but the "not even one session fits" case still slips past the exit-2 check → finding 1 below

The check is now `fit < 1` (generate.cpp:6880) with the message reworded, and the `else` branch's
`slots_in_windows` clamp is a no-op at 1 as claimed (`slots_in_windows` returns `n` when `n <= kVerifyMaxT`,
generate.cpp:6688-6690). The gate already takes one slot (batch_gate.hpp:19-24, pinned by
batch_gate_test.cpp:29). A default install on a card where the slots fit now carves one session and runs —
card test 1 confirms (`INFO batch_slots=1`, `slot_drafts=1` with `--mtp`). What the fix did NOT close is the
ordering hole the carve shares with the check; that is finding 1 below, traced in full there.

### 2. [Blocker] two test modules encoded the removed behavior — FIXED (`f3efd521ce`, `108ded6fda`)

Both modules are rewritten in place and I traced them against the production code:

- `serve/test_batch_admit_fallback.py` drives the real driver (`QE.StrataEngine.generate_batched`,
  `_leave_slot`) against a fake engine that speaks the compiled engine's lines, and its assertions match
  production exactly: the BADM parse carries the marker into `_ctl_result[2]` (serve/qfn_engine.py:1859-1861,
  `f[3] if len(f) >= 4`); `_leave_slot` prints the pinned strings verbatim ("could not hold this conversation",
  "no RAM" / "no VRAM / no slot budget", "waits for one of N running requests to end", "fails: nothing else
  runs", serve/qfn_engine.py:2530-2534) and raises through `raise_bad_finish` mapping ram→`EngineOutOfRam`,
  vram→`EngineOutOfVram` (serve/qfn_engine.py:377-384, :2529, :2552); the unmarked-BADM scope pin rides the
  `raise_bad_finish(self._done_finish())` no-op at :2357-2358 (the fake's DONE carries finish "length", which
  `raise_bad_finish` does not raise on); `EngineSpeaksIt`'s three pins exist (generate.cpp:27878-27879,
  :28097). The wait/retry protocol is deadlock-safe: `_leave_slot` frees its OWN slot and notifies before
  capturing `before` (serve/qfn_engine.py:2522-2527), and a partner's end is caught either by the busy/live
  check (:2542) or by the finally's `slot_live[slot] = None` + `notify_all` (:2466-2467, :2506-2509) — so the
  SeveralWithoutRoom pile-up drains and every request fails honestly. The fake notes `BROKEN` if the driver
  ever sends `GEN`/`GENI` again (:69-71, :255-257) — the retired shape cannot come back silently.
- `serve/test_lone_in_main.py` keeps the scaffolding and `SlotsThatDraft`; the new `OneSlotEverywhere` pins the
  one-slot truth (lone request in its slot on a draft-less engine, neighbours, pictures as `BGENI`, cancel frees
  its slot) and `no_main_context()` (:144-147) pins that no `GEN`/`GENI`/bare `STOP` goes out for a batch
  request. Its `slot_drafts` pin matches generate.cpp:15253 (the INFO comment beside it was corrected in the
  same commit; the pinned string is unchanged). `idle()` no longer reads the removed `solo_leg`.
- The fixer's runs are recorded (8/8 in 12.7 s, 12/12 in 3.4 s — FIX-REPORT.md:76-78). Not re-run here: the
  plan names no test modules; the static trace above is my verification.

### 3. [Medium] Mac (Metal) + `"parallel"` >= 4 refused to start — FIXED (`a7f01a4b27`)

The clamp (generate.cpp:6711-6724) fires exactly when `off_reason` said Mac-cap and the refusal is avoidable:
`off != nullptr && on_mac && o.serve && !split_same && o.batch > kMetalMaxSlots` — which matches the gate's
semantics (batch_gate.hpp:18-24: the Mac-cap reason comes only with serve, a real batch, and no split).
Verified: it sits AFTER the `--batch-mtp` Metal refusal (generate.cpp:6659-6682), so the Mac's 3 slots run
undrafted as before; a negative `--batch` and `split_same` keep the refusal (the clamp needs `batch > 3` and
`!split_same`); `off_reason` and `batch_gate_test.cpp` are untouched and consistent (the test pins
`off_reason`, which did not change); and the server already handles the engine running fewer slots than asked
("parallel requests: N asked, the engine runs M", serve/qfn_engine.py:1104-1106). `syntax_check.sh` compiles
with `-DSAGUARO_GPU_METAL`, so the clamp path is the one parsed. Card test 2 (Mac row) confirms on a card.

### 5. [Low] `a_pl_settle` left behind — FIXED (`bc4e474a0f`)

The dead lambda is gone; my `-Wall -Wextra -fsyntax-only` run now flags only the pre-existing `p2p_ok`
Metal-stub artifact (generate.cpp:11678, under `SAGUARO_HAVE_DFLASH2`, a region the branch never touches) —
the `a_pl_settle` warning is gone. Behavior-safe: `a_pl_idle`'s only non-null setter was inside step 4's
deleted pipelined-decode block (the base's assignment sites — generate.cpp:14902, :26930, :27057 at base —
were all in deleted code), so nothing sets it now, `a_gap` (:14756) and `adapt_tick`'s pipelined branch
(:14779) are permanently inert, and rc5's serial path also ran with it null. The stale comment block beside
it is nit 2 below.

### 4, 6, 7, 8 — disclosures verified as stated

- Finding 4 (the CPU prefill share at `--batch 1`): `share_pool = o.batch <= 0 && !o.no_pool` stands
  (generate.cpp:10835), so the share is unarmed at the new default; "the soak must judge" is the right call —
  no CPU gate produces the numbers, and arming it unmeasured would change every single-GPU install on a hunch.
  Card test 1's long-prompt numbers are the judge. Stands as disclosed.
- Finding 6 (batch-0-only opt-ins): as enumerated; all opt-in or edge, none on the plan's step-3 list. The
  stale saguaro.py setup hint is outside the diff and the advice is correct. Stands.
- Findings 7 and 8 (serve/qfn_engine.py:2380 stale comment; dead `carry_leg`/`carry` at :2170, :2454-2455,
  def :4318/:4327): still present, still no behavior impact. The brief forbids hand-editing that file and the
  prescribed generator does not exist in this tree (re-verified: `tools/saguaro/extract_qfn_engine.py` and
  `engines/qfn/serve/` are absent; the file's own header, :3, declares "This file is the source: edit it
  directly"). Carried to a follow-up allowed to touch the file directly — third cycle now; see carried note.

---

## Findings (by severity)

### 1. [High] the `fit < 1` carve zeroes `--batch` AFTER the `--serve needs --batch` exit-2 check — a card that cannot hold one slot session still starts up and answers nothing, and the FIX-REPORT claims otherwise

The chain, all verified in the current tree:

- the only serve-needs-batch guard is generate.cpp:6738-6742 (`if (o.serve && o.batch == 0) { ...; return 2; }`);
  nothing re-checks it after the carve (grep: the only `o.serve && o.batch == 0` site in the file; the
  `return 2`s between the carve and READY at :15452 are all unrelated option conflicts — :7246, :8893, :9112,
  :9142, :9227, :9236, :9242, :9317, :10772).
- the slot carve runs at :6778 (`if (o.batch > 0)`), AFTER the check; its new `fit < 1` branch (:6880-6884)
  prints "not one slot session fits", clears `bslot_ss` and sets `o.batch = 0` — past the point of no return.
- so `--serve --batch 1` on a card where not one slot session fits (cudaMalloc/`session_init` failure, or the
  elastic budget failing slot 0 — the WARNING's own words: "a smaller --max-context or KV streaming,
  --kv-resident, makes them smaller") prints one WARNING among the start-up noise, reaches READY (:15452) and
  serves with zero slots: INFO carries no `batch_slots` (the ternary at :15247), the server sets
  `self.batch = 0` (serve/qfn_engine.py:1103) and prints "the engine runs one at a time" (:1105 — a string
  that is now a lie: nothing runs one at a time), `generate()` takes the old GEN path (:2743-2751), and the
  engine refuses every `GEN` above one token (generate.cpp:23942-23947) → every request fails. The install
  looks alive and answers nothing — exactly cycle 2's blocker shape, in the one case the fix left open.
- it is a regression against rc5: rc5 had no `--batch` by default, so the same card and config ran the solo
  loop and answered. It is reachable through the normal setup flow: `qfn_parallel_slot_check` passes the
  default (no `"parallel"`) straight through (pinned by test_batch_admit_fallback.py:369-371, `par=1`), and
  the server now passes `--batch 1` for every config that names none (serve/qfn_engine.py:3863-3864).
- the FIX-REPORT states the opposite (FIX-REPORT.md:36-38): "A card where not even one session fits still
  turns batch off and meets the `--serve` check's exit 2 — the honest answer for a card that cannot hold a
  slot at all." It does not meet the check — the check ran before the carve. Because the report claims
  coverage, no card-test row asks for it (REPORT's test 1 and FIX-REPORT's item 1 use a card where the slots
  fit), so the paper trail hides the hole rather than listing it.

Fix (small): inside the `fit < 1` branch, after `o.batch = 0`, `if (o.serve)` print the same
"--serve needs --batch 1 or more" message and `return 2` (or move the :6738 check below the carve block —
the gate-off cases at :6711-6724 then still exit 2, and the non-serve path is untouched either way; the
fixer must verify nothing between :6738 and the carve's end depends on `o.batch` staying as asked). Then add
the card-test row: a config where not one slot session fits (`--serve`, e.g. an oversized `--max-context` on
a small card) must refuse to start with exit 2 — not start with zero slots and fail every request. Note the
server's "the engine runs one at a time" wording (serve/qfn_engine.py:1105) is stale for a serve run that
ends with zero slots; it rides the same follow-up as findings 7/8 (that file is not hand-editable under this
brief).

### 2. [Nit] the fix's own comment misstates the old bug's outcome — generate.cpp:6877-6879

"the old `fit < 2` ... turned the server's default `--batch 1` off: `--serve` then exited 2 with no slots" —
the old bug did not exit 2; the serve check sits before the carve, so the engine started with zero slots and
answered nothing (that was cycle 2's finding 1; the commit body of `12b3a40fdc` states it correctly). The
comment is the permanent record of the fix and the ordering hole of finding 1 lives in the same ordering —
reword it while fixing finding 1 so the record does not teach the wrong sequence.

### 3. [Nit] stale comment block for the dead `a_pl_idle` mechanism — generate.cpp:14531-14534

"the tier keeps two rules (a_pl_idle, set by that loop alone; ...)" describes the pipelined decode loop, which
step 4 deleted, and `a_pl_idle` now has no setter anywhere (verified: no `a_pl_idle = ` assignment remains in
the file), so the block describes rules for a mechanism that can never fire. No behavior impact (the guards
hold; rc5's serial path also ran with it null). Same cleanup class as the disclosed read-path `pl_pw`
deletion candidate (REPORT judgement call 3): `bc4e474a0f` removed the `pl_drain` parenthetical that pointed
at `a_pl_settle` but missed this block. Fold into the disclosed dead-code follow-up.

### 4. [Carried] serve/qfn_engine.py's stale comment and dead `carry_leg`/`carry` — see above (findings 7/8)

Third cycle carried under the no-hand-edit rule; the follow-up allowed to touch the file directly should do
serve/qfn_engine.py:2380 (the "main-context leg" comment — the retry head is slot-only), :1105 (the "one at
a time" wording, per finding 1) and the `carry_leg`/`add_carry`/`carry = {}` dead code (:2170, :2454-2455,
def :4318/:4327) in one commit. No behavior impact either way.

---

## Gates run (all CPU-only, no GPU touched, nothing built with nvcc/hipcc)

| gate | result |
|---|---|
| `bash scratch/syntax_check.sh` (g++ `-fsyntax-only`, Metal-compat stubs) | OK — generate.cpp parses clean at HEAD |
| the same + `-Wall -Wextra` | 1 warning: the pre-existing `p2p_ok` stub artifact (generate.cpp:11678); `a_pl_settle`'s is gone |
| `python3 tools/check_non_linux.py` | 30 of 31 OK, `mtp.cpp` skipped (no ggml.h checkout) — same as REPORT/FIX-REPORT |
| `python3 tools/check_hip_compat.py .` | OK |
| `python3 -m py_compile` on serve/qfn_engine.py + the three touched test files | OK |
| test modules | NONE run — the plan names no test modules (run-only-plan-named rule); both rewritten modules verified statically above; the fixer's green runs are recorded in FIX-REPORT.md:76-78 |

## Checked, no finding

- **Feature-OFF / unchanged paths**: the fix commits touch only serve-path code — the clamp requires `o.serve`
  and Metal; the `fit < 1` branch lives inside the carve that runs only with `o.batch > 0`; non-serve runs keep
  `o.batch = 0`, for which the gate returns nullptr (batch_gate.hpp:19), the `<= 1` retargets behave as the
  old `== 0` did, and the one-shot decode path is separate and untouched (cycle 2's trace stands). The
  `a_pl_settle` deletion is behavior-neutral (above). The batch >= 2 slot decode, the old way's first round and
  the read path are untouched by the fix commits.
- **Locks / threads / stdout**: no new locks in the fix commits; `_leave_slot` raises outside `slot_cv`
  (serve/qfn_engine.py:2552, outside the :2541-2546 block) and `no_room` is balanced in `try/finally`
  (:2535/:2554); the fix commits add no engine stdout writes (the WARNING and clamp lines go to stderr), so
  the line-interleaving pattern is unchanged.
- **Generated file**: `serve/qfn_engine.py` is the only serve driver in the diff and is self-declared source
  (header :3); no generator exists in this tree (re-verified: `tools/saguaro/extract_qfn_engine.py` and
  `engines/qfn/serve/` absent — deleted by `3b064de7d9`, an ancestor of the base), so the "source + generator"
  rule has no generator half here. The fix commits do not touch it.
- **No secrets, no out-of-repo paths** in any added line of the six new commits (scanned; the only path-like
  strings are in-repo references; `serve/test_lone_in_main.py:202`'s `"/tmp/pictures"` fixture predates the
  base and the fake engine never touches the filesystem with it).
- **Commit hygiene**: the six new commits each name only their own paths (no `git add -A`); no
  Co-Authored-By / Claude-Session / Assisted-by trailers (grep clean); REPORT/PLAN remain uncommitted (the
  shared exclude names them); the FIX-REPORT and REVIEW-RESULT commits touch only their own `.md`.
- **Tests exercise the change, where CPU-testable**: the two rewritten modules pin the new server contract
  end-to-end against the driver (including the `BROKEN` marker if `GEN`/`GENI` ever comes back); the
  engine-side changes (`fit < 1`, the Metal clamp, the step-1 reclamation) have no CPU test — they rest on the
  manager's card tests, consistent with the plan's no-GPU rule. The `batch_gate_test`/`repeatable_test` pins
  are consistent with the fix commits (neither header nor `off_reason` changed; the clamp lives in generate.cpp).

## GPU / card tests left to the manager

None run here (no GPU, per the rule). REPORT-solo-loop-removal.md's items 1-12 and FIX-REPORT.md's items 1-4
stand, with these changes/additions:

1. **New row (finding 1 — the gate for the fix):** a config where not ONE slot session fits (`--serve`, e.g.
   an oversized `--max-context` on a small card, or a hand `--batch 1` with a starved card) must refuse to
   start — exit 2 with the "--serve needs --batch" message — not start with zero slots, print "the engine runs
   one at a time" and fail every request.
2. **Card test 1 (one-mode soak)** remains the `fit < 1` gate: default config starts with INFO
   `batch_slots=1`, `slot_drafts=1` (`--mtp`), the server does not warn; the card benchmark vs 1.3.6-rc5 holds
   — and the long-prompt numbers decide finding 4 (the CPU prefill share): slower than rc5 there means
   single-GPU batch reads need their own share path.
3. **The Mac row (FIX-REPORT item 2):** `"parallel": 4` starts with 3 slots (WARNING "the Mac build runs at
   most 3 conversations at once, so 3 slots", INFO `batch_slots=3`); `"parallel"` 1-3 unchanged; a
   `split_same` config still exits 2 with its said reason; test 6's Mac decode-without-drafts number is owed.
4. **Test 7 (no-room fallback)** is still owed for the step-1 reclamation: with another request running,
   `BADM 0 ram`/`solo` waits and retries the slot; with nothing running the request fails `ram`/`vram`; and
   confirm the direct path now reclaims (cycle 2 FIX-REPORT's card-7 note).
5. **CI (CPU-only):** the whole serve suite — including the two rewritten modules (8/8 and 12/12 per
   FIX-REPORT) and the five cycle-2 modules — plus `batch_gate_test`, `repeatable_test` and the plan's C++
   CPU suite.

REVIEW-RESULT.md is the only file written and committed (it is tracked; the shared exclude names only
REPORT/PLAN); nothing else edited or committed; no attribution lines; no sub-agents; no GPU run, no engine
run, no nvidia-smi; every run CPU-only and in-worktree, one at a time; relative paths only.