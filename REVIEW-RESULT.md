# REVIEW-RESULT: names-list-145 - config/names.csv is complete again and stays so

MERGE-WITH-NITS

`git diff bce2dfe2af0c980f7984e37d8d5ead3b8210dc56..HEAD` (5 commits: the plan's three steps - 82ba0da61b,
44080e6c56, ae55910e73 - plus the disclosed allowlist fixup ad23908ff2 and the report f28d3174b9; 6 files,
+2382/-1784) read against PLAN-names-list-145.md and REPORT-names-list-145.md, and re-run here CPU-only with
no GPU of any kind. No correctness bug found. Every number the report states was re-derived from the tree and
matched, with one exception (N2, a misrecorded occurrence count). All three plan steps are done on commits,
nothing deferred, no test assertion weakened (the test diff is purely additive), no engine code touched, no
paths outside the repo, no secrets, D-069 clean. Four nits, none blocking.

## HIP and CUDA

No HIP or CUDA part in any changed file - the diff touches tools/names_scan.py, tools/test_names_scan.py,
tools/test_names_check.py (new), config/names.csv, config/env_reads_allow.txt and REPORT-names-list-145.md:
Python tools and data only, no .cu/.cpp/.hpp/.hip/.cuh and no CMake target in the diff. A HIP -fsyntax-only
check of the changed files is inapplicable (nothing to check) and there is no CUDA target to build; the
integration runs its one full sweep as usual. I ran nothing on a GPU and loaded no card. What a manager's run
must show is only what the report says: the tools suite (tools/run_tests.py) green with the two new modules in
it - no card run is owed by this branch (it changes no engine, serve or setup behaviour).

## What I re-ran here (no card; outputs under scratch/)

- `python3 tools/names_scan.py` - 0 unclassified, 4057 read sites / 2471 names, rc 0; re-run stable. The
  7818 occurrences are internally consistent (4057 reads + 689 writes + 3072 nonreads) and scratch/ is
  excluded from the scan (names_scan.py docstring, the .py walk skips it; the C++ walk takes CPP_EXT only),
  so the count is the tree's own - see N2 for the report's differing figure.
- `python3 tools/names_check.py --check` - OK, rc 0: 2471 names / 4057 sites, 2488 rows, no unclassified
  occurrence, no stale row, no stale ledger - the exact numbers the report claims.
- `python3 tools/check_env_ban.py` - 3195 reads, all in the allowlist (2349 pairs) - the report's figures.
- `python3 tools/gen_env_switch_table.py --check` - rc 0 (the generated table is current; the branch touches
  no src//engines/ code).
- Test modules one at a time: `tools.test_names_scan` 28 ok (the report's 28), `tools.test_names_check` 8 ok
  (the report's 8; 132 s here against its two full-tree scans, the report's ~105 s on its box),
  `tools.test_check_env_ban` 13 ok (the report's 13), `tools.test_cfg7_completeness` 15 ok (the one other
  tools module that consumes config/env_reads_allow.txt - green with the two new pairs).
- `tools.test_repo_tidy` - red at the tip, see N1 (the known tracked-task-files pattern, not this branch's
  doing beyond the report file the harness told the coder to commit).

## Correctness - what I verified against the tree

- The seven new shapes, one rule each, each with a fixture test line (tools/names_scan.py's docstring and
  NamesList145Tests in tools/test_names_scan.py): R11 settings-helper - the three cited helper definitions
  verified (models/ds4/ds4_settings.hpp:24-28 config block first then getenv, models/glm/glm_pictures.hpp:44-58
  vision_setting/_int/_bool, models/mm3/mm3_spec.hpp:67-72 through ::mm3::env), and the scan yields exactly
  the 8 claimed sites (ds4_settings.hpp:35/45/57, glm_pictures.hpp:77-81), all reads. Message-format -
  models/glm/glm_pack.hpp:272-273's `said` lambda matches MSG_FORMATTER, and the scan splits the two
  occurrences correctly: glm_pack.hpp:278's getenv stays a read while :275/:279/:280's `said(...)` calls are
  nonread message-format, so SAGUARO_GLM_KV_RESIDENT remains read (CSV row 858 keeps glm_pack.hpp:278).
  R12 test-data - models/hy4/tests/hy4_spec_test.cpp:817 and models/qfn/tests/qfn_engine_test.cpp:294
  verified as the cited shapes; both now nonread test-data, and the fallback only fires after every read
  shape (a read in a test stays a read). cache-value - saguaro.py:3109 verified reading CMakeCache.txt, the
  :4033/:4034 sites nonread, and MAYA_KERNELS_METAL / MAYA_ENABLE_METAL correctly carry no CSV row (they
  are CMake cache entries, not env reads). P8 env-lambda - serve/qfn_host.py:254's `var` and :255's `on`
  (via `var`, the fixed point) and serve/families/ik2.py:167-168 verified; the log's 10 lambda sites
  (qfn_host.py:265-320, ik2.py:172) all classify as env-lambda reads, the names already carried by other
  read sites. P9 built-name generator - ik2.py:50 and qfn_host.py:63's `frozenset("SAGUARO_IK2_" + k for
  k in """...""".split())` verified; the loop at ik2.py:289 / qfn_host.py:361 reads 45 + 110 = 155 built
  names exactly as the report claims, and the two names read nowhere else (SAGUARO_IK2_SNAP,
  SAGUARO_IK2_SNAPSHOT_COPY_THREADS) reach the CSV. P10 prefix - ik2.py:50's `"SAGUARO_IK2_" + k` nonread,
  and `SAGUARO_IK2_` correctly carries no row.
- All 29 unclassified occurrences ref/names.log names are now classified (checked occurrence by occurrence
  against the scan's JSON ledger: 8 settings-helper reads, 4 message-format nonreads with their getenv
  reads beside them kept, 3 test-data, 2 cache-value, 1 prefix, 11 env-lambda reads), and all 37 log-named
  lacking names plus the 8 settings-helper names and the 2 P9 names are in the new CSV: 47 added, 0 removed
  (re-derived from the base CSV: 2441 -> 2488 rows, no name dropped, no duplicate). MAYA_ENABLE_METAL,
  MAYA_KERNELS_METAL and the `SAGUARO_IK2_` prefix are the three log names correctly not added.
- CSV classes spot-checked against the stated rules: the family host switches TUNING (like the
  SAGUARO_IK2_HOST precedent), SAGUARO_INSTALL_LOCK_PATH KEEP-SETTING by its _PATH suffix, the three
  tool/test-only reads (SAGUARO_QFN_HOST_ENGINE, SAGUARO_TEST_BUILD_TOP/QFN) and SAGUARO_QFN_STEP_TRACE
  DEBUG - all as the report says. 2488 rows = 2471 read names + the 17 DEAD ledger rows (counted, the DEAD
  class rows are exactly the ledger). The write_csv settings-helper fix verified: the 8 rows' default is
  'unset' with the does text carrying the behaviour (SAGUARO_DS4_MMAP_EXPERTS), never the config key.
- The catch-up diff verified: 1762 rows' where_read moved, 27 does and 4 defaults re-extracted (all four
  counted; see N3 for one of them), SAGUARO_ADAPT_CALLBACK_WARMUP now at models/qfn/qfn_engine.cpp:5932 and
  that line verified a getenv read.
- Overlap section re-derived exactly: allowlist 2349 pairs / 2035 distinct names, 2018 of its names are
  names.csv rows (99.2%), 2328 of its pairs are scan read sites (99.1%), the 21 the scan does not derive are
  all fixture/example strings or the two excluded tools (listed), names.csv carries 470 names the allowlist
  lacks; settings.toml cites 35 SAGUARO_ names, all 35 in names.csv, 40 KEEP-SETTING rows. The proposal is
  a proposal - nothing was deleted, as the plan requires.
- Step 3's placement verified: tools/test_names_check.py is discovered by the documented commands -
  `python -m unittest discover -s tools -p "test_*.py"` (docs/RELEASE-CHECKS.md:180), tools/run_tests.py's
  suite, and CI (.github/workflows/tests.yml:137). Its TreeToday tests scan the real tree (NC.check() with
  the default root), its FailureTests fixture trees go under ROOT/scratch with addCleanup rmtree (the house
  rule, also when they fail), and the check's own unclassified invariant is what stops a new read shape
  slipping in unnoticed - the staleness the plan names.
- The allowlist fixup verified minimal: the diff is exactly the two pairs (tools/test_names_check.py
  SAGUARO_TREE_READ at :87 - the line number the SYNTHETIC ledger entry names, verified; tools/test_names_scan.py
  SAGUARO_FIXTURE_MSG_FORMAT at :150, verified), inserted in sort order, 2347 -> 2349 pairs.
- No generated file changed: serve/qfn_engine.py is not in the diff (the CSV's serve/qfn_engine.py line-number
  moves are data catch-up to earlier-branch edits, not generator output). No engine, serve or setup code
  changed, so there is no OFF path to compare - the feature-OFF-unchanged check is inapplicable to this
  branch. No locks and no threads: the only new shared state is names_scan.py's _formatter_cache, keyed by
  (root, rel), filled once per file in a single-threaded scan, one scan per process; the test modules each
  get a fresh temp root (tempfile.mkdtemp), so the cache cannot serve stale content. No stdout interleaving
  surface added (the CLI prints its summary lines once).
- No paths outside the repo and no secrets: both new test modules stay under the worktree's scratch/
  (test_names_check.py's _scratch_root, test_names_scan.py's SCRATCH = REPO/"scratch"); the diff carries no
  absolute path, key or token (grepped).
- D-069 clean: the branch adds no decision logic at all; the card product names in the diff (T4, P40, sm_7x,
  RTX 3060 ...) are pre-existing does-text doc mentions re-extracted verbatim, not decisions.

## Plan conformance

| plan item | status | evidence |
| --- | --- | --- |
| 1. Teach the scanner the new read shapes, one rule per shape, a test line each | done (82ba0da61b) | 7 rules (R11, message-format, R12, cache-value, P8, P9, P10) in tools/names_scan.py; NamesList145Tests, 7 tests, one fixture line per rule; module 28 ok re-run here; 0 unclassified (was 29, all 29 verified classified) |
| 2. Regenerate the CSV; every new row classified by reading its use; rows whose name is gone leave | done (44080e6c56) | 2488 rows re-derived: 47 added / 0 removed; the classes spot-checked against the stated precedents; no name-gone rows existed (0 removals), the DEAD ledger's 17 rows intact; names_check --check OK re-run |
| 3. Run the check where the other tree checks run, as tools/check_env_ban.py is | done (ae55910e73) | tools/test_names_check.py, 8 tests ok re-run; discovered by RELEASE-CHECKS.md:180, run_tests.py and CI tests.yml:137; tree-pinned + five failure modes on scratch/ fixtures |
| 3b. Overlap with settings.toml / env_reads_allow.txt reported in numbers, propose do not delete | done (report) | every figure re-derived exactly (2349/2035/2018/2328/21/470; 35 doc-text names; 40 KEEP-SETTING rows); proposal stated, nothing deleted |
| No engine code changes | done | diff is tools/ + config/ + REPORT only |
| One commit per step | done | 82ba0da61b / 44080e6c56 / ae55910e73, plus the fixup ad23908ff2 (the two fixture pairs the new modules' strings force the ban to allow - the house answer its 8 older test_names_scan.py entries show) and the report f28d3174b9, both disclosed in the report |
| REPORT-names-list-145.md | done (f28d3174b9) | present and committed; every figure in it re-derived here except N2 |

No required item is absent, and no test changed from answered to refused or had an assertion weakened (the
test_names_scan.py diff removes one line only - the tuple terminator the fixture list replaces; all module
changes additive). The fixup commit is an addition the plan does not forbid and the report discloses; the
three numbered steps each sit on their own commit as the plan requires.

## Nits (none blocking)

- N1: tools/test_repo_tidy.py is red at the tip - test_no_task_files_tracked lists REPORT-int-145-prep.md,
  REPORT-names-list-145.md and REVIEW-RESULT.md as tracked. The known pattern from the int-145-prep review's
  N1: the harness tells the coder to commit the report while ref/RULES.md 12-28 says these files never enter
  the branch's tree; the test's own answer is "drop them at the merge" - the manager's. Disclosed, not this
  branch's code.
- N2: the report's test table says 7812 occurrences; the tree scans to 7818 (deterministic, re-run stable,
  scratch/ excluded). Every other figure in the table matched exactly - a misrecorded number, not a code
  issue.
- N3: SAGUARO_IK2_DRAFT_GPU's default column went '-1' -> 'unset' (its first site is now the built-table
  loop, where the extractor finds no literal); the code's effective default is -1 (src/ik2/ik2_main.cu:14605)
  and the does text still carries the =N semantics. One of the four re-extracted defaults the report
  discloses as a group; the does/default columns are documentation the check never reads.
- N4: tools/test_names_check.py has no trailing newline ("\ No newline at end of file") - the same carried
  cosmetic as the previous review's N4.

Observations, not findings: R12 turns a C++ test file's shapeless occurrence into a silent nonread where it
once would have failed loud as unclassified - the deliberate parity with the Python side's long-standing
test-data rule the plan asked for, and a *_test.cpp outside tests//bench/ still fails loud (the fallback
covers tests//bench/ paths only). P10's prefix rule treats `"SAGUARO_X_" + expr` outside the P7/P9 table
forms as nonread with no name scanned for the built result - the same table-driven convention P7/P9 already
carry.

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree, verified - no plans/
directory, no SPEC-saguaro.md in the tree); ref/RULES.md (1.4.1 and the 12-28 additions) and the brief's D-069
checked instead. On 12-28's new-read rule: the branch adds no new code read (the tree read the names before
it; the two allowlist pairs are test-module fixture strings the ban's literal scanner sees, allowed the way
its 8 older test_names_scan.py entries are), check_env_ban green at 3195/2349, gen_env_switch_table --check
rc 0, and the two other allowlist/table consumers (tools.test_cfg7_completeness, serve/env_switches.py's
--check) green - the rule's settings-doc and legacy-warn checks are not triggered by a branch that changes no
serve/ or saguaro.py read. Review lint run on this file: OK.

Housekeeping: REVIEW-RESULT.md the only file written and committed (named-path -f past the shared git-dir
exclude, the standing pattern); no code, config or report edited; scratch/ for every log and script
(diff_names_scan.txt, diff_tests.txt, names_base.csv, scan2.txt, occs.json, names_inventory.tsv); relative
paths only; no cd out, no git stash, no pkill -f/pgrep -f; no sub-agents; test modules one at a time; nothing
run on a GPU; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing pushed (the
manager's job).