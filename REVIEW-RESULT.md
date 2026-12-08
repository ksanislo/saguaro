VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md - port-card-batch, cycle 2 (review of the fix round over `git diff ec20e9978..HEAD`)

Scope: the whole range - the three original commits (b2d996b53 the tool, f768c01ac the tests, d84e488d0 the
REPORT), the cycle-1 review (35d53adb0), the eight fix commits (5f47d8b6b M1, 66987ba6f M2, c15792d2a M3,
f0fa5ad3d L1, 9e9bbab6e L2, 4339cbfa3 N1, 1f5ad3567 N2, c3a3aac57 N3) and the FIX-REPORT (c4faafe47).
Five files over saguaro/dev: tools/card_tests/port_batch.py (new, 921), tools/card_tests/test_port_batch.py
(new, 604), REPORT-port-card-batch.md, REVIEW-RESULT.md, FIX-REPORT.md. Nothing else touched.

Every one of cycle-1's eight findings is genuinely fixed - each verified in the current code below, not
just in the FIX-REPORT's claims - and the plan-named module re-run here is green: `python3 -m unittest
tools.card_tests.test_port_batch -v` -> **42 OK in 9.0 s** (the FIX-REPORT's count, from 34; the +8 pin
the fixes). One new LOW finding survives in the fix's own blind spot: the M2 re-filter does not cover
`--strict`'s post-conflict ports (L-strict below). It is opt-in, off the manager's list, and the default
path is correct and tested - hence MERGE-WITH-NITS, with L-strict cheap to fold in before any `--strict`
run.

## Cycle-1 findings: all eight verified fixed

* **M1** (CI pick-up) - test_port_batch.py:537-546: `setUpClass` catches the `SystemExit` from
  `collect()`/`resolve_base()` and raises `unittest.SkipTest`, and skips when the checkout's q1-port set
  differs from the pinned facts (`len(ports) < 38` or a named branch absent). The CI step is real
  (.github/workflows/tests.yml:109 `unittest discover -s tools -p "test_*.py"`, tools/card_tests is a
  package), and the module now degrades to the synthetic + pure-logic halves anywhere else - the house
  skip-on-missing-prerequisite shape. TestRealRepo passes here (the ref and the 38 branches resolve).
* **M2** (merge-BLOCKED ports measured on a tree without their code) - port_batch.py:754-760 drops the
  BLOCKED ports from every group after `merge_all`, :775-778 renders their MERGE-BLOCKED rows naming the
  conflicting file, and the shared-A/B note (:790-791) lists only the merged no-switch ports. Pinned by
  TestMergeBlockedRows (test_port_batch.py:250-293), which runs main()'s dry-run over a real synthetic
  conflict and passes. strata-mtp-vram's false NEU and glm-hc3-deadlock's false A/B citation are gone.
* **M3** (the engine-log DONE line never exists; 8K-read structurally dead) - the fix reads where the
  times actually land, and the server side checks out on this tree: `request_timings()`
  (serve/server.py:8043-8060) builds llama.cpp-named timings from the engine's parsed `last`, the final
  chunk carries them (:8312-8313) and `openai_collect` puts them on the chat-completion answer
  (:8479-8480) - cardrun.ask's non-streamed POST goes through that path. New `probe_figures()`
  (port_batch.py:519-548) reads `predicted_per_second` / `prompt_per_second` (recomputing from the
  ms/n fields when absent), keeps `parse_done` second and wall last, says which per probe (`src`), and
  `read_tps` is the read8k probe's only figure. Pinned by test_port_batch.py:411-430 (three-source order,
  read8k-only read, nothing-invented). The residual risk is exactly what FIX-REPORT manager item 4 says:
  a clock-less engine falls to wall / "-", said per probe - no longer a dead column.
* **L1** (`--switch` override dropped from the final row) - `port_row` takes `switch_over`
  (port_batch.py:636, :640) and the switch-port call site threads it (:890-892); the shared A/B rows are
  no-switch ports where no override can apply (correct - classification at :729 would have moved an
  overridden port into switch_ports). Pinned by test_port_batch.py:457-460.
* **L2** (the "no merged tree" guard could never fire) - both guards key on `merges["acc"]` now
  (port_batch.py:809-813 dry-run, :829-830 real run), and the underlying fact is pinned
  (test_port_batch.py:240-247: nothing merged -> `acc` None, `tree` = the non-empty base tree).
* **N1** (modify/delete conflict blocked with no reason) - the regex also captures
  `CONFLICT (modify/delete): <file>` (port_batch.py:364-365); the synthetic test
  (test_port_batch.py:213-229) runs a real del/mod merge on git 2.47.3 here and passes, so the stdout
  wording claim is verified on this box.
* **N2** (headerless `--results` file) - `update_results` seeds ROW_HEAD/ROW_SEP whenever the file
  carries no header line, absent OR existing-empty OR headerless (port_batch.py:484-489); pinned
  (test_port_batch.py:483-494).
* **N3** (typo'd `--exactness` KeyErrors after the measurement) - modes are validated against
  `("identity", "kl")` where the override map is built (port_batch.py:713-720), SystemExit before
  collect/merge/build/measure; pinned both ways (test_port_batch.py:296-323, incl. the empty mode).

## Findings (new, this cycle)

### L-strict (LOW) - under `--strict`, the ports AFTER the first conflict are still measured on a tree without their code

merge_all's strict path breaks at the first BLOCKED port (port_batch.py:372-375), so every later port
gets NO status entry. The M2 re-filter only drops statuses that start with "BLOCKED"
(port_batch.py:754: `.get(p["task"], "?").startswith("BLOCKED")` - a missing status reads "?"), so the
post-conflict ports stay in switch_ports/noswitch/cmake_ports and a real run measures them on the acc
tree that never carried their code - the M2 false-row class again, in the opt-in `--strict` path.
Verified with a synthetic probe under scratch/ (since removed): clash1 merges, clash2 BLOCKS (strict
stops), late1 - a switch-carrying port later in the merge order - comes back `late1 status present:
False`, keeps a normal "4 runs" planned row, and stdout's only warning is `merge ?: late1`
(port_batch.py:747-749); in a real run its arms would run on the merged engine and grade a switch that
is not in the tree. The dry-run has the same shape (the row names the switch and the plan, nothing says
"never merged"). Not on the default path (no `--strict`), and the manager's list never passes it - hence
LOW, not FIX-FIRST. Fix direction: after merge_all, drop from every group every port whose status is
not MERGED / MERGED-META (missing status included), and give those a row saying they were never merged
(strict stops); or make `--strict` end the run at the stop instead of carrying on. One synthetic test
alongside TestMergeBlockedRows would pin it.

### Observations (no action owed)

* **host_classes_for's run.sh fallback edge**: when a tracked run.sh parses to a host-class dict with NO
  "APPLIES" entry (e.g. all BUILD/NA), `graded` is empty and the curated table is consulted anyway
  (port_batch.py:292-299) - a run.sh that clearly denies every class could be overridden by a curated
  entry. Does not fire on today's tree (verified over the real 38: the three run.sh-tracked fallbacks -
  glm-hc3-deadlock, poly-draft-head, ple-reader-lock - fall back for the documented "?" / no-section
  reasons, and every APPLIES-bearing run.sh wins). Worth a line of thought if a future run.sh says
  "nothing applies".
* **The docs' "13 branches that track one" run.sh** (REPORT open question 3, FIX-REPORT item 6) reads as
  the 13 CODE-CARRYING run.sh ports; 15 branches track a run.sh at this checkout (verified over
  collect()), two of them no-code (poly-batchmtp-prefix, poly-indexer-tiled). Docs-only, the tool's
  behavior does not depend on the count.
* Cycle-1's observations stand as classified: `--dry-run` still runs merge_all (dangling objects,
  gc-reclaimed, disclosed); the OFF arm unsets only the primary switch and a config `env` section would
  win over the ON arm's process env (serve/server.py:3581-3583); the plan's "every PASSED port branch"
  is read as every q1-port-* minus review-BLOCKED.

## Checks that came out clean

* **Diff scope / feature-OFF**: exactly the five named files; serve/, engines/qfn/, serve/qfn_engine.py
  and tools/saguaro/extract_qfn_engine.py are outside the diff - the generated-file rule is not engaged.
  Nothing in the repo imports port_batch (grep over tools/ serve/ clean), so the feature-OFF paths are
  byte-identical by construction; the one cross-cutting effect was CI pick-up, M1, now fixed with skips.
* **Tests really exercise the change**: the plan-named module re-run here on the committed state,
  42 OK in 9.0 s (CPU only, no server, no card): synthetic repo under the gitignored scratch/ (listing,
  verdicts, switch detection incl. the report-text exclusion and the _DIR filter, chained merge incl.
  modify/delete and strict, export, the M2 dry-run rows, the L2 acc fact), the real repo (the 38-branch
  collection, known verdicts/switches/classes/families, dry-run main writing no run folder), and the pure
  logic (arms interleave, band edges incl. the NEG-inclusive -2.0, the three-source figure order, rows,
  results replace/append/header-seed, build lines, port guard). py_compile clean on both files. The
  measurement layer (build/server/probes) is untested by design - the GPU half is the manager's.
* **cardrun API usage matches** the helper's signatures: write_test_config's 3-tuple (cardrun.py:392),
  CardServer(cfg, port, out, python=) (:296) with start/wait_ready/stop and the engine_log attribute
  (:304), answer_of's 3-tuple (:232), ask (:219), model_id (:263), log_mark/read_log (:289/:279),
  port_pids (:177), family_of (:64 - the synthetic cfg's "maya-qfn" exe resolves to qfn, so the M2 tests
  exercise the family filter for real).
* **Locks/threads/stdout**: the tool is single-threaded and adds no locks; no nested-acquire surface.
  The server subprocess logs to serve.log/engine.log under --out (cardrun.py:322-325), never interleaving
  with the tool's stdout; the arm env mutations are restored in a finally (port_batch.py:859, :882-884).
* **Guards**: production port 5812 and the config's own port refused (port_batch.py:655-661, tested
  :514-523), an occupied port stops a real run (:825-827), everything written lives under --out (default
  scratch/), the config is read-only (the test copy moves under out via cardrun), and the merge step is
  objects-only (no ref moved, no worktree, nothing checked out - git 2.47.3 here supports
  `merge-tree --write-tree`).
* **Boundaries / hygiene**: no absolute out-of-repo paths and no secrets in either new file (grep clean);
  the test module's temp files live under the worktree's gitignored scratch/; named-path commits only
  (per-commit --name-only verified: the tool files and the doc files, never together out of pattern),
  0 attribution lines over the range, no `git add -A`; 39 saguaro/q1-port-* refs at this checkout,
  list_ports excluding the card-batch's own -> the 38 collected; REVIEW-RESULT.md is NOT covered by the
  shared info/exclude today (git check-ignore rc=1), so this file commits named-path without -f.
* No GPU of any kind in this review: no CUDA/HIP binary, no engine, no nvidia-smi. The only executions
  were the plan-named CPU test module, py_compile, read-only git, and two local probes under gitignored
  scratch/ (the run.sh/host-class collect probe and the --strict synthetic probe, both since removed).

## Manager's list (GPU / card-box - none run here)

The REPORT's seven items stand, with FIX-REPORT's item-5 change (the timings source on a real box
replaces the DONE-line assumption). Before any `--strict` run, fold in L-strict (or avoid the flag - the
default path is correct today). The two BLOCKED merge resolutions (glm-hc3-deadlock vs ds4-decode-graphs,
strata-mtp-vram vs strata-c1-drafting) still stand; with M2 they now render MERGE-BLOCKED rows instead of
false measurements.

## Reviewer boundaries

Read-only review inside this worktree: relative paths only, no cd/cd .., no git stash, no pkill/pgrep -f,
no sub-agents. No GPU run of any kind. This file is the only thing written or committed; named-path
commit, no attribution lines.