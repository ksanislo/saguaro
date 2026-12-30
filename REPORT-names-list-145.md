# REPORT-names-list-145 - config/names.csv is complete again and stays so

Base int-145-prep. Plan: PLAN-names-list-145.md; rules: ref/RULES.md. No engine code changes.
Three numbered steps, one commit each (plus one allowlist fixup), then this report. No GPU of any
kind touched: the branch is Python tools and data only (no .cu/.cpp/.hpp/.hip changed - see "HIP and
CUDA" below). CPU-only tools tests, relative paths only, scratch/ for temp files, one test module at
a time, no sub-agents.

## What was wrong

`tools/names_check.py --check` reported 66 problems (ref/names.log): 29 unclassified occurrences -
read shapes the scanner (tools/names_scan.py) did not know - and 37 names the tree reads that
config/names.csv lacked. Nobody ran the check, so nobody saw it. The CSV itself was also stale: last
written at merge 9a4ebfb226, the tree had moved several merges since.

## Step 1 - teach the scanner the new read shapes (commit 82ba0da61b)

One rule per shape, a test line each (tools/test_names_scan.py, class NamesList145Tests - 7 new
tests, module 28 ok):

- **R11 settings-helper (read)** - a family's settings reader whose environment name is its
  argument, the helper getenvs it (config "settings" block first, environment as fallback):
  ds4_setting (models/ds4/ds4_settings.hpp:24-28), vision_setting / _int / _bool
  (models/glm/glm_pictures.hpp:44-58), mm3's setting (models/mm3/mm3_spec.hpp:67-72). The 8 sites:
  SAGUARO_DS4_MMAP_EXPERTS / _SSD_CACHE / _SSD_POLICY and the five SAGUARO_GLM_VISION_*.
- **message-format (nonread)** - glm_pack.hpp:272-275's `said("SAGUARO_GLM_SLOW", v)` formats the
  name into the refusal's message; the getenv beside it stays the read.
- **R12 C++ test-data (nonread)** - a C++ test file's shapeless occurrence is nonread, as the
  Python side's always was: hy4_spec_test.cpp:817's `CHECK(refuses(cfg, "SAGUARO_HY4_HOST"))` and
  qfn_engine_test.cpp:294's `has(bind_error(cfg), "SAGUARO_QFN_HOST_CONFIG")` - a check that the
  message names the switch (the table-check shape cannot see the nested call's argument).
- **cache-value (nonread)** - saguaro.py:4033's `cached_cache_value(BUILD, "MAYA_KERNELS_METAL")`
  reads CMakeCache.txt (saguaro.py:3109), not env.
- **P8 env-lambda (read)** - a lambda whose body reads its parameter through env.get /
  os.environ.get / getenv, or through another such lambda (a fixed point): qfn_host.py:254's `var`
  and its `on`, ik2.py:167's. `var("SAGUARO_TURN_SAVE")`, `on("SAGUARO_IDX_FP16")`,
  `var("SAGUARO_IK2_KV")` and the 7 other sites the log named are reads.
- **P9 built-name generator (read)** - `IGNORED_ENV = frozenset("SAGUARO_IK2_" + k for k in <key
  string>.split())` (ik2.py:50, qfn_host.py:63), the generator form of P7's built table: a loop
  reading the loop variable through a P8 reader is the read site. This surfaces
  SAGUARO_IK2_SNAP and SAGUARO_IK2_SNAPSHOT_COPY_THREADS - read nowhere else in the tree, only
  ik2.py:289's `if var(k)` - and adds ik2.py:289 / qfn_host.py:361 as a second site for the 155
  names the two tables build.
- **P10 prefix (nonread)** - `"SAGUARO_IK2_" + k` is a prefix operand, not a name.

Result: zero unclassified (was 29). The scan reads 2471 names / 4057 sites (was 2461 / 3882: +10
names - the 8 settings-helper reads and the 2 above).

## Step 2 - regenerate the CSV (commit 44080e6c56)

`python3 tools/names_scan.py --csv`: 2488 rows (2471 read names + the 17 DEAD ledger rows);
`names_check.py --check` OK. The diff:

- **47 rows added, 0 removed** - no name-gone rows existed (the check's stale-row half was silent
  too, so the plan's "rows whose name is gone leave" had nothing to leave). Added: the 37 names the
  log named as lacking (the model-host family switches SAGUARO_HY4_HOST / SAGUARO_LING_HOST /
  SAGUARO_QFN_HOST and friends, the give-way / read-stop / host-expert names,
  SAGUARO_INSTALL_LOCK(_PATH), SAGUARO_SERVER_HEAP_TRIM, SAGUARO_TEST_BUILD_TOP/QFN ...), the 8
  settings-helper reads, and the 2 P9 names.
- **Each added row's class reviewed against its use, not guessed**: the family host switches are
  TUNING like the SAGUARO_IK2_HOST precedent; the DS4 store and GLM vision knobs are TUNING like
  SAGUARO_DS4_SLOT_GB / SAGUARO_GLM_SLOT_GB; SAGUARO_INSTALL_LOCK_PATH is KEEP-SETTING by its _PATH
  suffix; the three tool/test-only reads (SAGUARO_QFN_HOST_ENGINE, SAGUARO_TEST_BUILD_TOP/QFN) and
  the TRACE one (SAGUARO_QFN_STEP_TRACE) are DEBUG by the tools-only / token rules.
- **One write_csv fix with the review**: a settings-helper call's second argument is the config key
  (`ds4_setting(cfg, "mmap_experts", ...)`), never a default - the same exclusion the arch-row shape
  already had - so those rows' default is "unset" with the does text carrying the unset behaviour
  (never guessed, the contract's own rule).
- The rest of the diff is the CSV catching up with the tree: 1762 rows' where_read line numbers had
  moved since merge 9a4ebfb226 (engines/qfn's generate.cpp lines shifted;
  SAGUARO_ADAPT_CALLBACK_WARMUP's read now lives in models/qfn/qfn_engine.cpp:5932), 27 does and 4
  defaults re-extracted at their new first sites.

## Step 3 - run the check where the other tree checks run (commit ae55910e73)

The check now runs in the tools suite - the discovery tools/run_tests.py and CI run, and
docs/RELEASE-CHECKS.md's one command - pinned the way tools/test_check_env_ban.py pins the env ban:
**tools/test_names_check.py** (new, 8 tests ok, ~105 s against its two full-tree scans):

- TreeToday.test_the_tree_passes_today - names_check.check() reports no problems on the tree as it
  is (2471 names / 4057 sites / 2488 rows); test_the_cli_passes_today - the plan's interface
  `python3 tools/names_check.py --check`, rc 0; test_the_cli_without_the_flag_prints_help - rc 2.
- FailureTests (fixture trees under scratch/, removed also when they fail, the house rule): an
  unclassified occurrence fails (a new read shape cannot slip in unreviewed), a name the tree reads
  and the CSV lacks fails (the CSV stays complete), a stale row fails (a name gone leaves), a
  DEAD-ledger row is exempt from the stale check, a bad header and a bad class fail with their own
  messages.

A name the scanner itself cannot classify fails the scan (tools/names_scan.py's own invariant), so
a new shape cannot slip in unreviewed and then go unnoticed - the staleness the plan names.

## The fixup commit: the two fixture strings ride the allowlist

The new test modules' fixture strings carry C++ `getenv("SAGUARO_...")` source text; the ban's
literal scanner sees the read shape and fails a new read on them - exactly as it does for the eight
older test_names_scan.py fixtures config/env_reads_allow.txt already carries (:2328-2335).
`check_env_ban.py --write` regenerated the allowlist: the diff is the two pairs
(tools/test_names_check.py SAGUARO_TREE_READ, tools/test_names_scan.py
SAGUARO_FIXTURE_MSG_FORMAT) and nothing else (2347 -> 2349 pairs); the ban now reports 3195 reads,
all in the allowlist. tools/names_scan.py gained the SYNTHETIC ledger entry for the first (the
house answer for a fixture string the ban's shape sees but is no read).

## Tests run and results (one module at a time; no GPU, no engine)

| command | result |
| --- | --- |
| `python3 tools/names_scan.py --csv` | 0 unclassified; 7812 occurrences, 4057 read sites / 2471 names; csv 2488 rows |
| `python3 tools/names_check.py --check` | OK - 2471 names / 4057 sites, 2488 rows, no unclassified, no stale row, no stale ledger |
| `python3 tools/check_env_ban.py` | 3195 reads, all in the allowlist (2349 pairs) |
| `python -m unittest tools.test_names_scan` | 28 ok (re-run after the write_csv and SYNTHETIC changes) |
| `python -m unittest tools.test_names_check` | 8 ok |
| `python -m unittest tools.test_check_env_ban` | 13 ok (after the allowlist --write; the base's one red REVIEW-RESULT.md named is gone on this tree) |

## HIP and CUDA

No HIP or CUDA device part in any changed file: the branch touches tools/names_scan.py,
tools/test_names_scan.py, tools/test_names_check.py (new), config/names.csv and
config/env_reads_allow.txt - Python tools and data only, no .cu/.cpp/.hpp/.hip changed, no CMake
target touched. A device `-fsyntax-only` check is inapplicable; the integration runs its one full
sweep and builds as usual. No card run is owed by this branch: it changes no engine, serve or setup
behaviour - what a manager's run must show is only that the tools suite (run_tests.py) is green with
the two new modules in it.

## Overlap: names.csv vs settings.toml and env_reads_allow.txt (propose, do not delete)

- **env_reads_allow.txt** (2349 (file, name) pairs, 2035 distinct names): 2018 of its names (99.2%)
  are rows of names.csv, and 2328 of its 2349 pairs (99.1%) are read sites in the scanner's own
  scan - names.csv's where_read column already carries the same file:line sites. The 21 pairs the
  scan does not derive are all fixture/example strings (the SYNTHETIC ledger's names in test
  modules, bench fixture rows) or the two tools the scanner excludes by rule
  (gen_env_switch_table.py, names_scan.py's own docstrings). names.csv carries 470 names the
  allowlist does not: reads in trees the ban's C++ half does not scan (models/, include/, tests/,
  runtime/), reads in shapes the ban does not look at, and the 17 DEAD rows.
  **Proposal**: the allowlist is a third list kept in step with what the scanner already knows -
  check_env_ban could compare its own (file, name) sites against names.csv's where_read lists and
  the allowlist could go, names_check's drift failure ("the tree reads X and the CSV lacks it")
  playing the ban's "a new read fails". Before retiring it: (a) pin that the ban's C++ read shapes
  (gen_env_switch_table's READS, which test_check_env_ban ties the ban to) are a subset of the
  scanner's read shapes, and (b) settle the 21 fixture/example pairs - the ban would consult the
  scanner's SYNTHETIC ledger or keep a small fixture exclusion. Ken's call; nothing was deleted.
- **settings.toml**: no row-level overlap - it holds config keys, not env names ("The env NAMES are
  not this file's", its own header). It cites 35 SAGUARO_ names, all 35 in names.csv as doc-text
  mentions. The 40 KEEP-SETTING rows are the legacy env surface the schema deliberately does not
  duplicate (CFG-2: a new setting goes to settings.toml, never to env).

## Open questions

1. **does-column gaps**: SAGUARO_DS4_SSD_POLICY, SAGUARO_GLM_VISION_MAX_TOKENS / _NO_FA,
   SAGUARO_HY4_HOST, SAGUARO_LING_HOST, SAGUARO_QFN_HOST / _HOST_CONFIG / _HOST_EXPERTS /
   _SHARED_EXPERTS, SAGUARO_IK2_SNAP / _SNAPSHOT_COPY_THREADS and others read "undocumented" -
   their explaining comment sits outside comment_near's 20-line window or its token match misses
   (the extractor is crude by design, feeding the does column only, never a classification). A
   per-name does override would be a scanner extension if Ken wants the text filled.
2. **SAGUARO_QFN_HOST_ENGINE**: its only read site is
   tools/test_qfn_host_load_no_exit.py:61's `assertNotIn('getenv("SAGUARO_QFN_HOST_ENGINE")', ...)`
   string - the name is a CMake compile definition with no env read anywhere. The row stays because
   env_reads_allow.txt audits the same site the same way; a "assertion of absence" shape could drop
   it, at the price of the two lists diverging.
3. **Two default-column artifacts of the bounded extractor**, both carried by the does text:
   SAGUARO_IK2_DRIVE_SLOTS shows '0' (the atoll fallback in the site's ternary) where the effective
   default is kDriveSlotsDefault = 8; SAGUARO_HY4_Q4X went '2' -> 'unset' on regeneration because
   its first read site moved to hy4_spec.hpp:415, where the extractor finds no literal.
4. **The allowlist-retirement proposal** above - the manager's/Ken's decision.