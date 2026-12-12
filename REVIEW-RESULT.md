# REVIEW-RESULT - int-137b, the follow-ups to the int-137a review (1.3.7, before rc1)

**Verdict: MERGE-WITH-NITS.**

`git diff 3d92ba2389e8c48f08be2f1df12ee1a4814c7ef4..HEAD` (5 commits: `179b36e56b` M-1, `0c561f79cf` N-1,
`9220dd12b8` N-2+N-3, `54e847a466` N-4, `0b774207c1` the REPORT; 5 files, +346/-131) reviewed read-only against
PLAN-int-137b.md and REPORT-int-137b.md. **No correctness bug.** All five int-137a review findings (M-1, N-1..N-4)
are addressed and verified; the migrated serve module re-runs green here (6/6, twice) and the whole serve suite is
green (1925 tests, OK, skipped=24, zero errors - the plan's gate). The single finding is a low-severity disclosure
nit on the N-3 report's wording (NIT-1): the batch-pin guard's blast radius is wider than "the WARNING, not the
behaviour" claims - it also changes what the four pre-gate `o.batch` reads see on a one-shot `--repeatable` run,
for the unusual `--draft dmtp` / `--loop-adapter` / `--kv-grow` / `--vision` combinations. Every such change moves
a one-shot `--repeatable` run *toward* the plain one-shot run's behaviour (batch 0 throughout, which the gate
enforces anyway), the serve path is byte-identical, and nothing regresses - so it is an awareness item for the
manager's card list, not a code fix. Merge once the manager has read NIT-1; nothing in the diff blocks on a fix.

## 1. Plan/report conformance (verified, not taken on trust)

- **The plan's four parts map to the int-137a review's five findings, all landed:** M-1 (migrate
  `serve/test_room_wait_bound.py`), N-1 (dead carry machinery + stale `qfn_engine.py` comments), N-2 (dead
  `pl_diag_print`) + N-3 (the `--repeatable` batch-pin guard), N-4 (the CHANGELOG's stale Mac clause). The
  int-137a report's follow-ups 6-8 (REPORT-int-137a.md:381-385 - merge 12c's slot-budget paths, 12d's profile-only
  cap, merge 8's handed-over nits) are 1.3.8 items the plan does not name and are correctly left out.
- **Per-part commits, named paths, no attribution lines:** each of the four code commits touches exactly one file
  (`git show --name-only`: M-1 -> serve/test_room_wait_bound.py, N-1 -> serve/qfn_engine.py, N-2+N-3 ->
  engines/qfn/src/program/generate.cpp, N-4 -> CHANGELOG.md), the REPORT commit -> REPORT-int-137b.md only; no
  Co-Authored-By / Claude-Session / Assisted-by / Signed-off trailer in any of the five (trailer scan clean).
- **The plan's gate - "the whole `unittest discover -s serve` must run green (or the exact pre-existing
  SIGINT-timeout ERRORs, named)"** (PLAN-int-137b.md:5-6): met *green* here, zero errors (section 5). CI's
  Server-tests step (.github/workflows/tests.yml:96-107, `unittest discover -s serve` with no exclusion - the
  M-1 blocker the int-137a review named) no longer reddens: the module is migrated and the suite passes with it
  included (1925 tests, up from the 1919 the int-137a runs carried by excluding it).
- **Tree hygiene:** no conflict markers in the diff; the generated-file rule is moot and verified (section 3).

## 2. Findings, by severity

### NIT-1 (low - disclosure; non-blocking, no code fix owed): the N-3 guard's blast radius is wider than the report states

The report (REPORT-int-137b.md:97-98) says of the one-line guard `o.batch = o.serve ? v.batch : 0;`
(generate.cpp:1146): *"The gate would have zeroed the batch anyway, so every downstream read sees 0 either way -
the change is the WARNING, not the behaviour."* That is true of the reads **after** the batch gate
(generate.cpp:6844, `if (o.batch != 0)`; the WARNING at :6866; `batch_gate::off_reason`'s `if (!serve) return
"it needs --serve"` at batch_gate.hpp:19), where the old code's pin (repeatable.hpp:94, `v.batch = 1`) was zeroed
either way. It is not true of the reads **between** `apply_repeatable`'s call site (generate.cpp:4208) and the
gate: on a one-shot `--repeatable` run those saw the pinned 1 before and see 0 now. Four such reads change what
they do for unusual one-shot `--repeatable` combinations:

- generate.cpp:4268 - `if (o.draft == "dmtp" && (o.batch > 0 || ...))`: before, `--repeatable --draft dmtp`
  one-shot switched dmtp->mtp (the pin tripped the "several conversations" refusal); now it keeps dmtp.
- generate.cpp:5155 - `slot_rope_enable(o.vision && o.batch > 0 && !picture_serial)`: before, a one-shot
  `--repeatable --vision` run enabled slot rope; now it does not - matching a plain one-shot `--vision` run, which
  already has batch 0 and disables it.
- generate.cpp:5797 - `if (o.batch > 0)` refuses `--loop-adapter` (exit 2): before, `--repeatable --loop-adapter`
  one-shot was refused; now it runs - the run *is* the one-shot generate the adapter's own message asks for.
- generate.cpp:6609 - kv-grow's `on = ... && o.batch == 0 && ...`: before, `--repeatable --kv-grow` (with a
  profile) one-shot had kv-grow off; now it turns on when its other conditions hold - again matching the plain
  one-shot run.
- (cosmetic) generate.cpp:6806 - the `--batch-mtp` why-list's first arm `o.batch < 1 ? "it needs --batch 1 or
  more"` now fires for a one-shot `--repeatable --batch-mtp` run where it previously fell through to a later arm;
  `batch_mtp` is switched off either way, only the reason string moves.

Every one of these moves the one-shot `--repeatable` run toward the plain one-shot run (which sees batch 0
throughout - the gate zeroes `--batch` on any one-shot run, "it needs --serve"), and the old behaviour was an
artefact of the transient pin the gate discarded. **The `--repeatable --serve` path - the mode's actual target -
is byte-identical** (`o.serve` true -> `o.batch = v.batch = 1`, unchanged; `o.serve` is parsed once at
generate.cpp:3618 and never rewritten, so the guard reads the final flag). No regression, no correctness bug; the
direction is a fix. What the review adds is the disclosure: the report's "not the behaviour" claim is accurate only
post-gate, and the manager's card list (section 6) should know the pre-gate sites differ for those combinations -
the `--repeatable` on the one slot card test is the serve path and is unaffected, but a one-shot `--repeatable`
run with any of the four flags above now behaves like its plain one-shot twin.

### INFO (observations, non-blocking)

- The `--repeatable` start-up line (generate.cpp:4213-4215) hard-codes "batch 1 (the one slot)" in its string and
  does not read `o.batch`; for a one-shot `--repeatable` run `o.batch` is now 0 from the pin onward, so the fixed
  wording sits a little further from the value. Pre-existing and unchanged by this diff (it printed "batch 1"
  before too, while the gate was about to zero it) - noted only so the manager is not surprised by it on the card.
- `ELDER_LOAD`'s fake flags a retired solo leg only for `GEN` (serve/test_room_wait_bound.py:81-83), while
  `GIVE_ROOM`'s flags `GEN` and `GENI` (:141-143). `GENI` is unreachable in these tests (the driver sends it only
  with embeddings, qfn_engine.py:2503; neither test passes any), so there is no coverage hole in practice - a
  symmetry nit at most.

## 3. The brief's checks, with evidence

- **Correctness bugs:** none found.
  - *M-1* - the migrated module's fakes speak the engine's own line contract, verified against the driver: the
    INFO/READY start-up lines are byte-identical to the proven sibling fake (test_room_wait_bound.py:57-59 vs
    test_batch_admit_fallback.py:51-53); `BGEN <slot> <left> <ids>` is parsed as the driver sends it
    (qfn_engine.py:2503/:2516); the refusal `DONE ...` then `BADM <slot> 0 solo` and the admission `DONE 1 ...`
    then `BADM <slot> 1` then `BT`/`BDONE` match `_control`'s BADM split (qfn_engine.py:2085-2088 ->
    `("badm", f[2]=="1", f[3])`) and the engine's "DONE then BADM" order (the `b0c2aea743` contract);
    `_parse_done`'s field guards (qfn_engine.py:1714-1735) accept both the 15- and 16-field `DONE` lines the two
    fakes print. The assertions target the one-mode contract for real: no `GEN`/`BROKEN` line ever (the fakes note
    `BROKEN` if the driver sends a retired solo leg), the whole answer in a slot (`r.out == REPLY`), the elder
    (`eng.room_elders`), the arrivals held behind it (`eng.room_blocked`), and `ContextTooLong` with its sizes -
    the `eng.solo_leg` / "GEN 777777" / "DONE solo 777777" assertions of the unmigrated module are gone.
  - *N-1* - the deleted carry machinery was dead, verified: `carry = {}` was never populated (its only writers
    were `carry_leg`/`add_carry`), `carry_leg` had no caller, and the `if carry and ...: add_carry(...)` in
    `generate_batched`'s finally was therefore always false; `grep -rn "carry_leg\|add_carry" serve/ tools/`
    returns nothing and the only remaining `carry` hits in qfn_engine.py are prose in unrelated comments. The stale
    comments the int-137a review's line list named are all fixed at their lines: `_control`'s docstring
    (qfn_engine.py:2020-2025 - the new "returns ("badm", continues, why) at BADM ... or ("queued", True) at BQ 1"
    matches the body at :2087/:2091), the elder-waits comments (:2308-2309, :2445-2446), `_shorter_waiting`
    (:2380 - an extra the list did not name, same staleness, correctly fixed), and `_leave_slot`'s ContextTooLong
    note (:2831-2832). `_WIN_DEVICES` is now last in the file (:4657) and the file ends cleanly.
  - *N-2* - the deleted `PlDiag` / `g_pl_diag` / `pl_diag_print` block had no caller (merge 13 removed the
    pipelined loop that held the only one); `grep -rn "pl_diag\|PlDiag\|g_pl_diag" engines/` returns nothing. The
    report's note is accurate: `Verifier::diag_pipelined` (verify.hpp:376, verify.cpp:5464) - the block's only
    other reader of that diagnostics shape - now has zero callers and is left in place (the follow-up named only
    `pl_diag_print`), a disclosed candidate for a later cleanup.
  - *N-3* - the guard is correct for its stated purpose (verified in section 2 / NIT-1): `apply_repeatable` is a
    no-op unless `o.repeatable` (generate.cpp:1113) and is called only at :4208; `o.serve` is final by then; the
    serve path is unchanged; a one-shot run now leaves batch 0 so the gate's `if (o.batch != 0)` is not entered and
    no WARNING prints, where before the pin put batch 1 through the gate's `!serve` arm (batch_gate.hpp:19) to the
    WARNING at generate.cpp:6866. The refusal path is untouched (repeatable.hpp:79 still refuses `--batch > 1`),
    and an explicit `--batch` on a one-shot *non-repeatable* run still reaches the gate's legitimate WARNING
    (`apply_repeatable` is not called, so the pin - and the guard - never apply).
  - *N-4* - the reworded CHANGELOG bullet (CHANGELOG.md's 1.3.7 "One decode path for everything") is accurate
    against the code: the batch-mtp auto-enable `if (o.batch >= 1 && o.serve) batch_mtp = true;`
    (generate.cpp:6803), the why-list with no platform check (:6806-6809), and batch_gate.hpp:3-6 (the Mac build's
    slots "draft too (--batch-mtp)"). The two historical "do not draft" mentions (CHANGELOG.md:712, :775 - the
    1.3.6 section and the layer-split note) are left untouched, correctly: they describe earlier releases.
- **Behaviour with the feature OFF unchanged (byte-identical paths):** M-1 is test-only (no production code); N-1
  removes provably-dead code and comments (no reachable path); N-2 removes a caller-less function; N-4 is the
  CHANGELOG. N-3's guard is inside `apply_repeatable`, which returns "" immediately unless `o.repeatable`
  (generate.cpp:1113) and is called only under `if (o.repeatable)` (:4207) - a run without `--repeatable` (and
  without `SAGUARO_REPEATABLE`, :4206) never reaches it, so its bytes are unchanged. The only behaviour this diff
  moves is the one-shot `--repeatable` path N-3 targets, and there it moves toward the plain one-shot run
  (NIT-1), never away from it; `--repeatable --serve` is byte-identical.
- **Locks, threads, stdout line interleaving:** the production diff adds no lock, no thread and no stdout line -
  N-1 is dead code + comments, N-3 *removes* a stderr WARNING. The migrated test adds test-side threads only
  (Request/stream threads, `hold_a_slot`'s Timer), the shape the sibling `test_batch_admit_fallback` already runs:
  `hold_a_slot` takes `eng.slot_cv` and releases it before the Timer's `end()` re-takes it (no nested acquire of
  the non-reentrant `slot_cv`), each fake engine is one process writing its own log (ELDER_LOAD's stdin reader
  thread only enqueues; the main loop is the sole log writer), and the driver's `redirect_stdout` capture is
  single-stream. No new interleaving risk beyond the file's existing discipline.
- **Generated file (serve/qfn_engine.py):** the rule is moot here, verified rather than assumed - the file's own
  header (qfn_engine.py:3) says "This file is the source: edit it directly"; the generator pair the brief names
  does not exist in this tree (`tools/saguaro/extract_qfn_engine.py` and `engines/qfn/serve/` are both absent;
  `git log --all -- tools/saguaro/extract_qfn_engine.py` ends at `3b064de7d9` "QFN: serve/qfn_engine.py is the
  source; delete Strata's dead server"). N-1's edit is therefore the sanctioned direct hand-edit the int-137a
  review (REVIEW-RESULT.md:193-200) and the report (REPORT-int-137b.md:46-49, :156-158) both describe; `py_compile`
  is clean on the edited file.
- **Tests that really exercise the change:** the migrated module re-ran green here twice (section 5) and inside
  the full suite; its assertions pin the post-solo-loop contract (no GEN ever, slot answers, the elder and the
  arrivals behind it, ContextTooLong) rather than the removed main-context leg, so a regression to the old
  contract would fail them. N-1/N-2 are dead-code removals with no behaviour to exercise (the full suite covers
  `qfn_engine.py`; `grep` confirms no dangling reference). N-3/N-2 are C++ with no off-card unit test covering
  `apply_repeatable` (the report discloses this, REPORT-int-137b.md:79-81); the manager's engine build is the
  compile confirmation (section 6).
- **No paths outside the repo, no secrets:** the added lines of the diff carry no secret-shaped assignment and no
  outside-repo path that code reads or writes (scanned `/home/`, `/Users/`, `/root/`, `/data/llm/`, `/opt/`,
  `/tmp/`, password/secret/api-key). The only `/opt/llm` hits are the house interpreter path in the REPORT's prose
  and the module's pre-existing docstring command (serve/test_room_wait_bound.py:24, unchanged context) - both the
  documented venv, not a repo path the code touches; the one `token=` hit is the fake's `kv_bytes_token=15360`
  INFO field, not a credential.

## 4. The report's own claims, spot-checked

The report is accurate where it matters. Verified against the tree: the five commit shas and their per-file
scopes (section 1); the line citations - generate.cpp:1146 (the guard), :4208 (the call site), :6803 (the batch-mtp
auto-enable), :6806-6809 (the why-list), :6866 (the WARNING), repeatable.hpp:79 (the `--batch > 1` refusal) and
:94 (`v.batch = 1`), batch_gate.hpp:4 (the Mac slots draft) and :19 (`!serve`), .github/workflows/tests.yml:96-107
(the Server-tests step), test_load_crash.py:348 and test_starting.py:451 (the two `p.wait(15)` SIGINT steps),
REPORT-int-137a.md:291-302 (the environmental SIGINT attribution), REVIEW-RESULT.md:9 and :255-256 (the int-137a
review's own zero-error idle-box run); the grep results (no `carry_leg`/`add_carry`, no `pl_diag`/`PlDiag`/
`g_pl_diag`, `diag_pipelined` at zero callers); the +4/-26 generate.cpp shape; the 1925-test suite count (my run,
section 5); and the generator-is-gone / file-is-source claim (section 3). One claim needed the nuance in NIT-1:
the N-3 "the change is the WARNING, not the behaviour" wording holds only for post-gate reads. The report's
full-suite verdict (section 6) is consistent with what I reproduce - green here, the two environmental errors not
firing on this idle box exactly as the int-137a review found.

## 5. This review's runs (off-card, CPU only, one at a time, no GPU of any kind)

1. **`serve.test_room_wait_bound`** (the M-1 module, the plan's named migration): **6/6 OK** - 11.174 s, then a
   second repeat **6/6 OK** in 11.134 s (the report's three repeats at ~11.1 s corroborated).
2. **The whole serve suite** (the plan's gate, CI's Server-tests shape): `unittest discover -s serve -p
   'test_*.py' -t .` - **Ran 1925 tests in 718.975 s - OK (skipped=24)**, rc 0. Zero failures, zero errors. The
   report's two environmental SIGINT-timeout errors (test_load_crash.RealCrash, test_starting.RealStart) did not
   reproduce on this idle box - the same result the int-137a review's own full run found (REVIEW-RESULT.md:9,
   :255-256), corroborating their load-sensitive, pre-existing attribution. The 24 skips are the environment's own
   (the same gates CI has).
3. **`py_compile`** on serve/qfn_engine.py and serve/test_room_wait_bound.py: clean (the N-1 hand-edit compiles).

No GPU was touched: no CUDA/HIP test binary, no engine start, no `nvidia-smi`. The C++ change (N-2/N-3) was
verified by reading, not compiled - generate.cpp pulls ggml through 186 includes and no off-card unit test covers
`apply_repeatable`, so the compile is the manager's (section 6).

## 6. GPU tests left to the manager

Nothing here ran on a card. The report's card-test list (REPORT-int-137b.md:136-150) stands, with one addition from
this review:

- **The engine build (CUDA and HIP) must compile `generate.cpp`** after N-2's deletion and N-3's guard - the
  off-card phase could not (section 5), and the report owes this compile (REPORT-int-137b.md:141-144).
- **Merge 13's card tests re-run with this tree:** `--repeatable` on the one slot (the serve path N-3's guard
  touches - byte-identical, but the card run confirms the compile and the behaviour) and the room-wait-bound
  interaction (the production premise the migrated fakes now simulate). The card A/B "nowhere slower than the
  release before" and the Mac left-alone decode (which N-4's reworded clause describes) stand as the int-137a
  report lists them.
- **Added by this review (optional, for NIT-1's awareness):** if the manager wants card coverage of the guard's
  wider blast radius, a one-shot `--repeatable` run with `--draft dmtp`, `--loop-adapter`, `--kv-grow` (with a
  profile) or `--vision` now behaves like its plain one-shot twin (batch 0 throughout) - none of these is a serve
  path and none is expected to move tokens, but they are the combinations NIT-1 names. The serve-path card tests
  above do not exercise them.

## 7. Boundaries of this review

Read-only against the diff: the only file written and committed is this one (REVIEW-RESULT.md, added by named path
past the shared info/exclude that names it at line 42 - the house way, cf. the int-137a review's own commit); no
code, test, plan or report file was edited or committed. No GPU of any kind: no CUDA/HIP test binary run, no
engine start, no `nvidia-smi`; the C++ change was read, not compiled. Relative paths only; no `cd`, no `git
stash`, no sub-agents, no questions asked; temp files and command output under `scratch/` (scratch/full.diff,
scratch/full_suite_review.log); the plan-named test modules run one at a time. Verdict line first, findings by
severity, file:line throughout.