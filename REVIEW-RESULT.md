# REVIEW-RESULT-rp1-repeatability-p40

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 787351163050e2b97debb6a37bf8f2f1d34aaecd..HEAD` (99cf64358, 0561451b6, 3ba7eeb11) against
PLAN-rp1-repeatability-p40.md and REPORT-rp1-repeatability-p40.md. The diff is four NEW files (the report and
three under tools/card_tests/); nothing existing is touched. No code was edited for this review; the one test
module run is the diff's own CPU-only module (the plan names no module), re-run here: **15 tests, OK**.

## What was verified clean (with file:line)

- **Feature-OFF behaviour / generated files**: the diff adds no code path that any existing tool or the engine
  can reach; `serve/qfn_engine.py`, `engines/qfn/serve/server.py`, `tools/card_tests/cardrun.py` and
  `p40_gpu_state.py` have zero changes (`git diff 7873511..HEAD --` those paths is empty), so the
  extract_qfn_engine.py obligation is not engaged and every existing path is byte-identical.
- **The plan's arms map onto switches that exist as the report says** (all spot-checked against the tree):
  - `SAGUARO_ELASTIC_SLOTS_GIVE` is read once, any value but "0" is on - arm B's env flip is the real switch
    (engines/qfn/src/program/generate.cpp:248-256). The report's caveat that the give path serves `--batch`
    slot sessions, so B may be a no-op at parallel 1, is honest (generate.cpp:14580-14624; tools/qfn_fit.py:110-111).
  - The plan's literal `--spec 0` is indeed unusable: a native pack refuses `--spec < 2` at start
    (generate.cpp:4455-4461), so arm C's `--mtp-max-t 1 --suffix-draft 0` substitution is justified.
    `S_mtp = min(mtp_max_t, spec)` (generate.cpp:14083) makes `--mtp-max-t 1` a one-token MTP window, and
    `--suffix-draft 0` (default 3, generate.cpp:926) removes the prompt-lookup drafts, so C is plain greedy.
  - Arm E's `--spec-min-p 0` really removes the shrink leg: the leg is gated on `req_spec_min_p > 0.0` and
    `req_spec_min_p` initialises from the engine's `--spec-min-p` (generate.cpp:21172, 24647-24649).
    `DraftPolicy::choose` is only reached under `o.suffix_draft > 0` (generate.cpp:24658-24666),
    `--lookup-chain` defaults 0 (generate.cpp:932) and `SAGUARO_SPEC_COST` is off by default
    (generate.cpp:14089), so with E's two flags every window is the `--spec` window - fixed, MTP on.
    The report's correction of the plan's `--adapt-every 0` (it is the adaptive-expert tier's interval,
    generate.cpp:827-829, not the drafting window) is right, and draft_policy.hpp:1-15 is quoted accurately.
  - Setup claims check out: saguaro.py:10791-10794 (`--spec 3 --spec-min-p 0.7 --mtp`), saguaro.py:10823-10824
    (parallel 1 on one card), saguaro.py:10135-10137 (the setup's own "drafting: off" layout uses
    `--mtp-max-t 1`), tools/qfn_fit.py:112-115 (GENERIC_ENV incl. the give keys) and :127 (PASCAL_ENV).
- **busy_check is a faithful port** of p40_sweep.sh:585-648: the same ACTIVE key set, the same descent into
  nested descriptors, busy -> stop, loaded-with-nothing-in-flight -> refuse unless idle_ok, an unrecognised
  row shape lands in the loaded (refuse) arm, and an empty SWAP_URL skips loudly (p40_repeatability.py:137-190).
  It runs before EVERY run (p40_repeatability.py:432) and EVERY prompt (:297), as the report claims.
- **The character-position proxy is honest**: the chat answer carries content + finish_reason + usage and no
  token ids (serve/server.py:7947, 8011), which is exactly what p40_repeatability_report.py:12-13 says, and
  the report's Open Question 4 flags the limitation.
- **The step-2 vs-reference fix is correct**: step 1's "first run only" column (`cell_vs_first`) was replaced
  by vs_reference's any-run minimum position, with the ref-missing branch fixed to bind `dfirst`
  (p40_repeatability_report.py:149-162); the removal of `cell_vs_first` leaves no caller behind.
- **Tests really exercise the change (for the report module)**: `python3 -m unittest
  tools.card_tests.test_p40_repeatability_report` re-run here -> 15 tests OK, matching REPORT §3. The tests
  pin first_difference (equal/mid/prefix/empty), majority's tie-break (1-vs-1 to the first run, clear
  majority wins), cell_verdict's identical/differing/first-diff, vs_reference's count and first position,
  load_runs' blank-skip and malformed-line SystemExit, and render carrying every arm/prompt/verdict plus a
  missing-ref tolerance. Temp files go under the git-ignored scratch/ (.gitignore:22).
- **No secrets, no outside-repo writes in the code**: the test config drops api_key (cardrun.py:95); the batch
  writes only under its out folder, which defaults outside any install tree and refuses an `--out` inside one
  (p40_repeatability.py:237-245, 365-369); sessions are removed the moment each run's server stops (:316-319).
- **GPU safety of the committed code**: the only card interaction is READ-ONLY nvidia-smi (the name check,
  p40_repeatability.py:205-207, and the three state samples, :286, 314-315); the config's gpu must name
  exactly the one `--gpu` card (default 1 - the plan's "GPU 1 ONLY - never GPU 0", :193-201) and a
  non-P40 card is refused unless ALLOW_OTHER_GPU (:210-211).
- **Locks/threads/stdout**: the new code is single-process, single-threaded, no locks - no nested-acquire
  risk and no stdout interleaving risk. (One re-entrancy edge, N7 below, is contained.)
- **The dry run touches nothing**: it returns before write_probes/server start (p40_repeatability.py:415-422)
  and skips the nvidia-smi name check (:387).

## Findings by severity

### Medium

- **M1 - the batch's pure fail-closed gates have no committed tests.** gpu_guard
  (tools/card_tests/p40_repeatability.py:193-212), apply_arm (:215-234), inflight/busy_check (:137-190) and
  the prompts/filler determinism (:114-131) are the safety-critical pure logic of the change - gpu_guard is
  the "never GPU 0" gate - yet only the report module has a test module. The house pattern pins exactly this
  kind of logic (tools/card_tests/test_card_checks.py does it for cardrun's helpers), and REPORT §3 honestly
  discloses that the gpu_guard/apply_arm/busy_check checks were ad-hoc, not committed. A future refactor that
  quietly loosens gpu_guard (e.g. accepts `[0]`) would run the batch on the production card with nothing
  failing. Recommend a follow-up test module (or extending test_card_checks.py) before the card window; not
  merge-blocking because the code is new, reviewed, and the plan asks for no tests.

### Low

- **L1 - apply_arm's bare/duplicate flag edges** (p40_repeatability.py:226-231): a bare arm flag
  (`--spec-min-p` with no value) at the end of args raises IndexError, and mid-list it lets the next flag be
  swallowed as the value - the --kv-streaming lesson cardrun.py:142-149 guards for --session-dir but apply_arm
  does not guard for its own flags. A flag occurring twice gets only its FIRST occurrence replaced, so the
  parser's last-value rule would keep the original while runs.jsonl claims the arm applied. Configs written by
  saguaro.py carry each flag once, so this is edge-only and fails closed (crash) in the bare case; worth a
  guard if the tool grows.
- **L2 - the report overstates the failed-run behaviour.** REPORT:86-87 says a failed run "stops the batch
  with the engine log's tail and still prints the table of what ran". True for the SystemExit paths (ask
  failure, p40_repeatability.py:303-305; context guard, :291-293), but a load failure raises RuntimeError out
  of CardServer.start/wait_ready (cardrun.py:313, 344-349), which `except SystemExit` (:435) does not catch:
  the batch dies with a traceback and no table. Still fail-closed; the claim should be read as "ask failures".
- **L3 - gpu_guard's int() is unguarded** (p40_repeatability.py:198): a non-numeric `gpu` entry raises
  ValueError - fail-closed, but an unhelpful traceback instead of a named refusal.

### Nits

- **N1 - the "before" card sample is taken after the model load** (p40_repeatability.py:286), while
  p40_gpu_state.py:35-37 defines "before" as the card at rest. Harmless for rp1: the table never reads
  gpu_state (p40_repeatability_report.py does not touch it); the samples are forensics only.
- **N2 - write_probes appends "\n"** (p40_repeatability.py:252), so an on-disk probe file's sha256 will not
  match the prompt sha the dry run prints (:410-412); cross-batch identity checks must use the printed shas.
- **N3 - the batch's --report-only has no --ref passthrough** (p40_repeatability.py:371-377); a reference
  other than C needs `p40_repeatability_report.py <runs.jsonl> --ref X` (REPORT §5 step 8 offers both, so
  this is discoverability only).
- **N4 - signal-handler re-entrancy**: a second SIGINT inside CardServer.stop()'s 60 s grace window re-enters
  stop() on the same object (p40_repeatability.py:255-264; cardrun.py:351-381). The handler's try/except
  (:260-262) contains it; worst case is a duplicate kill or a swallowed AttributeError. No lock is involved.

## GPU work left to the manager (never run here, per the owner rule)

1. **The card batch itself** on paulish - `CFG=... ./tools/card_tests/p40_repeatability.py` (~3.5 h, 25 runs):
   the plan's card protocol (CLAIM, unload production, run, reload, remove CLAIM) per REPORT §5 steps 1-8.
   This is the only thing that produces the per-arm answers; everything above is its preparation.
2. **`--dry-run` against the real CFG on the box** (prints the plan, the five prompt shas and the wall
   estimate; CPU-only but card-box specific) - REPORT §5 step 2.
3. **Every nvidia-smi-dependent path**: the gpu_guard name check and the three per-run state samples
   (p40_repeatability.py:205-207, 286, 314-315), none of which could run under this review's rule.

(End of REVIEW-RESULT.md)