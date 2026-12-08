VERDICT: FIX-FIRST

# REVIEW-RESULT.md - port-card-batch (review of tools/card_tests/port_batch.py + its test module)

Scope reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` = three commits
(b2d996b53 the tool, f768c01ac the tests + the arms_for no-code guard, d84e488d0 the REPORT), three files,
+1457/-1: tools/card_tests/port_batch.py (new, 860), tools/card_tests/test_port_batch.py (new, 448),
REPORT-port-card-batch.md (new, 149). Nothing else touched: serve/, engines/qfn/ and serve/qfn_engine.py
are outside the diff, so the generated-file rule (source + tools/saguaro/extract_qfn_engine.py) is not
engaged and the feature-OFF paths are byte-identical by construction - no existing file imports the new
tool. The plan's testable half (collect / plan / table, CPU) is genuinely tested and green: I re-ran the
module the report names, `python3 -m unittest tools.card_tests.test_port_batch -v`, 34 OK in 11.2 s,
matching the report. The three FIX-FIRST findings are all in the parts the plan could not test here - the
CI pick-up of the test module, and the measurement layer's two structural defects, both provable from this
tree's own source and git history without a card. The fixes are small and local; none touches the tested
plan/table logic.

## Findings

### M1 (MEDIUM) - the test module kills the shared tools CI step on any checkout without this repo's local refs

tools/card_tests/test_port_batch.py:384 guards TestRealRepo with `skipUnless((REAL_REPO / ".git").exists())`
and :388-390 `setUpClass` calls `pb.collect(REAL_REPO, "saguaro/dev")`, pinning facts of THIS checkout (the
38 q1-port-* branches, the named verdicts/switches/classes). CI runs `unittest discover -s tools -p
"test_*.py"` (.github/workflows/tests.yml:109) on every push and PR (tests.yml:5-7), and tools/card_tests
is a package, so the module is discovered there. In a CI checkout:

* `saguaro/dev` does not resolve as a ref (it exists only as refs/heads/saguaro/dev in this manager's repo -
  no origin remote-tracking ref of that name; the checkout fetches a single ref), so resolve_base
  (port_batch.py:176-181) raises SystemExit - and a SystemExit from setUpClass is NOT caught by unittest:
  the whole discover run dies with rc=1, no summary, taking every other tools test down with it (verified
  empirically with a three-line probe under scratch/review/: one pass printed, then "boom", rc=1, no
  "FAILED" summary).
* Even where the ref resolves (a push to saguaro/dev itself), the collection finds 0 port branches, so
  test_collection_covers_the_port_branches (:392-396, assertGreaterEqual 38), test_verdicts, test_switches,
  test_host_classes, test_families and the dry-run test (:431-444, expects "hy4-lend" in the output) all
  fail.

Either way the branch is red the moment it lands on a pushed branch. The house convention is to skip on a
missing prerequisite, not to abort (tools/test_alloc_recovery.py:114-115 skipIf no model/GPU;
tools/test_crash_trace_page_parity.py:83-86, :148 skipTest on missing handlers/imports). Fix: skipUnless
the base ref resolves and the port-branch set is as expected (or convert the SystemExit in setUpClass to
SkipTest), so the module degrades to the synthetic + pure-logic halves anywhere else.

### M2 (MEDIUM) - merge-BLOCKED ports are measured on a tree WITHOUT their code and get clean, unmarked rows

merge_all (port_batch.py:343-375) skips a conflict-BLOCKED port's changes, but main() classifies
switch_ports/noswitch at :682-691 BEFORE the merge and never re-filters: the measurement loop (:801-821)
iterates switch_ports regardless of merges["status"], and the final rows (:828-842) carry no merge status.
This contradicts merge_all's own docstring (:348-349: "A conflicted port is BLOCKED (listed, skipped, its
row says MERGE-BLOCKED)") - only review-BLOCKED ports get a MERGE-BLOCKED row (:718-720); conflict-blocked
ports get normal rows. Concrete on today's tree, both BLOCKEDs the report names:

* strata-mtp-vram carries a switch (SAGUARO_MTP_VRAM_RESERVE - verified over its diff) and is blocked by
  strata-c1-drafting's merge (alphabetical order merges c1-drafting first), so on the first real run it is
  measured on the merged engine that lacks its code: the env toggles nothing, off==on, and the row reads a
  clean NEU "0.0%" - a false grade for a port that was never merged.
* glm-hc3-deadlock (no switch - verified) lands in noswitch and its row cites the shared A/B note
  (:732-736), implying it is in the merged build; it is not.

The merge status is printed to stdout (:703-706) but never reaches the row or --results output, which is
what the manager grades from. Fix: after merge_all, drop the BLOCKED tasks from switch_ports/noswitch and
render MERGE-BLOCKED rows for them (the docstring's promise).

### M3 (MEDIUM) - the engine-log DONE line never exists for any family: the plan's 8K-read figure is structurally dead, every decode figure falls to wall

measure_arm parses the DONE line out of the ENGINE log (port_batch.py:544 `parse_done(cardrun.read_log(srv.engine_log, mark))`;
the docstring at :44-46 calls it the exact-time source). But serve/server.py spawns the engine with
`stdout=subprocess.PIPE, stderr=self.log` (serve/server.py:1771-1772) and consumes the GEN/T/DONE protocol
in-process (`for line in self.proc.stdout:` at :1800; _parse_done at :2319-2326 stores it into the
engine object's `last`). The engine log carries only the engine's stderr. The single stdout-to-log mirror,
_ik2_log (:1939-1947, called at :1876, :2642, :2689), mirrors ik2's start lines and its "decode stats:" /
"prefill stats:" / "prefill sources:" lines - never a DONE line. So parse_done returns None for every
family (glm, hy4, qfn, ds4, ling, minimax, ik2):

* decode tok/s falls back to wall time on every row (the report discloses this - manager item 5 - and the
  rows say "wall", so the figures survive, degraded);
* but read_tps is set ONLY inside the DONE branch (port_batch.py:550-551) with no fallback, so the 8K-read
  tok/s - a plan-required measurement ("an 8K read") and a column of the row format (:61) - is permanently
  empty ("-" at :611-612) on every run, on every card. That consequence is not disclosed anywhere.

The repo's own history had already settled the question the report leaves open: the maya-960 review
(commit 25c812538, in this worktree's git log) established "the engine prints DONE to stdout ... serve.server
runs it with stdout=PIPE consumed in-process ... the only stdout mirror is _ik2_log, ik2's alone" - and that
review's cycle-1 FIX-FIRST was for exactly this class of defect (a card script whose timing read could not
work on the real box). Fix direction: read the timing where it actually lands - the server's parsed `last`
(serve/server.py:2319, already kept for the Monitor at :6978/:7123; expose or read it) or the engine's
stderr stat lines (the house pattern, cf. the maya-960 run.sh parser) - or say "wall" for decode and drop
the 8K-read column rather than ship a column that can never fill.

### L1 (LOW) - the final row drops the --switch override

port_row calls `port_switch(p)` with no switch_over (port_batch.py:601), while the planned row (:728) and
the measurement loop (:803) use the override. With `--switch task=ENV`, the row's switch column names the
first detected env while a different one was toggled. Thread switch_over through port_row.

### L2 (LOW) - the "no merged tree" guard can never fire

port_batch.py:769-770 tests `if not merges["tree"]`, but merge_all returns the BASE tree when nothing
merged (acc=base_ref, merged_any False -> {"acc": None, "tree": <base tree>}, :374-375) - the tree is never
empty. If every graded port is conflict-BLOCKED, the tool exports and builds the base tree instead of dying
with its own message. The guard should test `merges["acc"]`. (Compounds M2: with M2's fix the all-blocked
case has nothing to measure, but the tool would still build for nothing.)

### N1 (NIT) - a modify/delete conflict blocks with no reason

The conflict-file regex `[Mm]erge conflict in (.+)` (port_batch.py:363) matches content/add-add conflict
lines but not "CONFLICT (modify/delete): ..." wording, so files comes back empty and the status reads
"BLOCKED: " with nothing after it (:371 - merge-tree's conflict info is on stdout, stderr is empty). The
port is still blocked (the safe direction); only the reason is lost.

### N2 (NIT) - update_results seeds the header only when the file is absent

port_batch.py:479-483: an existing but empty --results file receives bare rows with no ROW_HEAD. Seed the
header when the file carries none.

### N3 (NIT) - a typo'd --exactness mode KeyErrors after the measurement

port_row indexes `{"identity": ..., "kl": ...}[exact_mode]` (port_batch.py:606-607) with the raw override
value; an unknown mode crashes the row pass after all arms ran (results.json is saved first at :825, so the
data survives - but the run dies at the last step). Validate the override at parse time or fall back.

## Observations (no action owed)

* --dry-run still runs merge_all, writing dangling objects into the object store (disclosed in the report;
  `git gc` reclaims them). "Runs nothing" = no build/measure/run-folder, which the test asserts
  (test_port_batch.py:444). Acceptable as disclosed.
* The OFF arm unsets only the primary switch (port_batch.py:805); other SAGUARO_* vars in the invoking
  shell leak into every arm (the comment's "every other env at default" holds for a clean shell only), and
  the config's own env section is applied OVER the process env at the engine (serve/server.py:3581-3583),
  so a config that set the port's switch would win over the ON arm's env. Both are unlikely shapes; worth
  a line in the docstring.
* The report's boundary claim (REPORT force-added past an info/exclude naming REPORT-*.md) is not
  checkable today - `git check-ignore` now flags only PLAN-port-card-batch.md (:834) and REVIEW-RESULT.md
  (:42) - the shared exclude is volatile; immaterial either way, the commit exists.
* The plan says "collect every PASSED port branch"; the tool collects every q1-port-* branch and excludes
  only review-BLOCKED verdicts, grading UNREVIEWED ports like any other. A defensible reading of "passed"
  (the branches that passed review into the program); noting it so the manager's eye lands on it.

## Checks that came out clean

* Diff scope: exactly the three named files (git diff --stat); serve/, engines/qfn/, serve/qfn_engine.py
  and the extractor untouched - the generated-file rule not engaged; nothing imports the new tool, so
  feature-OFF behaviour is byte-identical by construction (the one cross-cutting effect is CI pick-up, M1).
* Tests exercise the change: the module the report names covers listing/verdicts/switch-detection (incl.
  the report-text exclusion and the _DIR setting filter)/chained merge (clean, code-conflict, meta-conflict,
  strict)/export, the host-class and family rules, the arms, band edges, DONE parse, figures, rows,
  results replace/append, build lines, port guard - synthetic repo under gitignored scratch/ plus real-repo
  facts plus a dry-run main(). 34 OK re-run here on the committed state. The measurement layer is untested
  by design (GPU deferred to the manager) - which is where M2/M3 live, unexercised.
* cardrun.py API usage matches the helper's signatures (write_test_config's 3-tuple at cardrun.py:392-407,
  CardServer at :296-308, answer_of at :232-238, ask/model_id/log_mark/read_log/port_pids/family_of).
* Locks/threads/stdout: the tool is single-threaded and adds no locks; the server subprocess logs to files
  (serve.log/engine.log), never interleaving with the tool's stdout. No nested-acquire surface.
* Guards: production port 5812 and the config's own port refused (port_batch.py:616-622, tested :372-381),
  an occupied port stops a real run (:765-767), everything written lives under --out (default scratch/),
  the config is read-only (the test copy moves under out via cardrun).
* Hygiene: three named-path commits, no attribution lines (0 matches over the range), no `git add -A`;
  no secrets and no absolute out-of-repo paths in either new file (grep clean); the 38-branch count checks
  out (39 saguaro/q1-port-* refs including the card-batch's own, which list_ports excludes).
* git 2.47.3 here supports `merge-tree --write-tree` (>= 2.38); the chained commit-tree merge is objects-only
  (no ref moved, no worktree, nothing checked out) as claimed.

## Manager's list (GPU / card-box - none run here)

The report's seven items stand unchanged. Add before the first real run: land M1 (before any push), M2
(and strata-mtp-vram's false NEU rides on it) and M3 (the 8K-read column is empty until the timing source
is fixed) - the rows' verdicts and the 8K figure are the batch's whole output, and both are wrong or dead
today. L1/L2 are cheap to fold in with them.

## Reviewer boundaries

Read-only review inside this worktree: relative paths only, no cd/cd .., no git stash, no pkill/pgrep -f,
no sub-agents. No GPU of any kind (no CUDA/HIP binary, no engine, no nvidia-smi); the only executions were
the plan-named test module (CPU, 11.2 s), one local SystemExit probe under scratch/review/, and read-only
git queries (log/branch/for-each-ref/diff/check-ignore/show; one `git ls-remote --heads` count for the
saguaro/dev ref question - the shared info/exclude was probed only via git check-ignore, never read).
This file is the only thing written or committed; named-path force-add past the shared info/exclude line
that names REVIEW-RESULT.md (the house way, per 024750af0 / 25c812538 / 415f8b3d2 / 4cbae8c3e / 80e0dba21);
no attribution lines.