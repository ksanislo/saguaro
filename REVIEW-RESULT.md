# REVIEW-RESULT - arch14-legacy-names

VERDICT: **MERGE-WITH-NITS**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (commits 5c3e80be3 + 6d3a02ec0) against
PLAN-arch14-legacy-names.md and REPORT-arch14-legacy-names.md. The diff is exactly two added files -
`docs/design/arch14/legacy-names.md` (573 lines) and `REPORT-arch14-legacy-names.md` - no code, no generated
file, no build. The inventory itself is accurate, complete and reproducible: every family total, every
per-area row (except one catch-all, N1) and 259 of 268 scripted file:line checks reproduce against the tree;
re-running scratch/inventory.py regenerates identical data. The one substantive finding (M1) is a side effect
the plan could not have fixed inside its own "no code changes" rule; it needs a tracked follow-up, not a
re-do of this task.

How this review ran: read-only. Re-ran the scan (scratch/inventory.py, backed up first, coder's
inventory.json restored afterwards), recomputed every table from scratch/inventory.json, scripted the
document's file:line citations (scratch/review/check_citations.py, output scratch/review/citations.txt),
independently re-checked the two strong claims, and re-ran the four rename tools' `--check` modes (verified
read-only in source before running: they write only outside `--check`). No GPU command, no engine, no
nvidia-smi, nothing outside the worktree.

## Findings by severity

### M1 (medium) - the diff turns three of the four rename gates red at HEAD, all on the inventory doc itself

At base ec20e9978 all four `--check` gates pass (the report's claim, REPORT-arch14-legacy-names.md:52-54,
69-72, is true there). At HEAD three of them fail, each pointing at `docs/design/arch14/legacy-names.md`:

- `python3 tools/saguaro/rename_env.py --check` -> rc 1: "CHECK FAILED: 1 renameable uses left in 1 files ...
  docs/design/arch14/legacy-names.md: 1". The hit is the bare `MAYA_PYTHON3` at
  docs/design/arch14/legacy-names.md:488. The classification is whole-tree-context-dependent
  (plan(), tools/saguaro/rename_env.py:300-345: the PYTHON3 suffix gains "strong" status from elsewhere in
  the tree, which reclassifies the doc's bare word; the same file alone passes).
- `python3 tools/saguaro/rename_internal_maya.py --check` -> rc 1, output names
  docs/design/arch14/legacy-names.md.
- `python3 tools/saguaro/rename_upstream.py --check` -> rc 1: "1 file(s) would change, e.g.:
  docs/design/arch14/legacy-names.md". With `--check --diff` (writes nothing) the planned rewrite corrupts
  the inventory's own subject: `strata::` -> `maya::` at docs/design/arch14/legacy-names.md:38-39 and 82-88,
  `STRATA_KQ_LIB_NAME` -> `MAYA_KQ_LIB_NAME` at :56-57.

Root cause: the house skip list protects documents that "quote the old names to describe them" -
SKIP_NAME_RE (tools/saguaro/rename_rules.py:325) covers PLAN-/REPORT-/NEXT-/REVIEW-RESULT-/FIX-REPORT-*.md,
SKIP_PATHS (:319-321) covers docs/triage/, docs/UPSTREAM.md, and EXC_PATHS (:246) two more docs - but nothing
covers `docs/design/arch14/legacy-names.md`, a document whose whole purpose is quoting old names. (This
review file is protected by SKIP_NAME_RE; the inventory doc is not.)

Consequences and limits:
- No automated process breaks: no .github/workflows/*.yml references the tools, core.hooksPath is unset, and
  the only in-repo referrer outside tools/saguaro/ is the tools' own test (tools/test_rename_upstream.py).
  The gates are manual/intake-run.
- The real risk is a future non-`--check` run (intake, or the 1.4 rework itself): it would silently rewrite
  the doc and corrupt the inventory (the diff above is what it would do).
- The doc's :18-19 ("all pass `--check` at this base") and §4's handling "keep the `--check` gates"
  (:40, 209-210) are base-scoped and literally true, but at HEAD the gate §4 tells the rework to keep is red.
- Fix belongs in a follow-up and is small: add `docs/design/arch14/` (or the file) to rename_rules.py's
  SKIP_PATHS/EXC_PATHS, or extend SKIP_NAME_RE to design docs that inventory names; optionally reword :488
  for the rename_env piece. This task's plan forbade code changes ("No code changes, no builds, no GPU runs"),
  so the coder could not have done it here - which is why this is a follow-up, not a fix-first.

Until that follow-up lands, treat rename_env / rename_internal_maya / rename_upstream `--check` red on
docs/design/arch14/legacy-names.md as known, and never run those tools without `--check` on a tree that
contains the doc.

### N1 (nit) - §8's catch-all row does not match the data

docs/design/arch14/legacy-names.md:505 says "the rest 30/12". Actual from scratch/inventory.json:
**29 hits / 14 files**. The 16 enumerated rows (engines/qfn/src 684/49 ... engines/qfn/metal 13/5) and the
family total 2,436/260 are all exactly right; only this row is off (hits -1, files -2), and as printed the
rows sum to 2,437/258 + rest, which matches the stated total under no reading. The §2 and §3 area tables
(including their catch-alls) all match exactly - this is the only arithmetic slip in the document.

### N2 (nit) - §7.4 cites the wrong directory for gemm_autotune.hpp

docs/design/arch14/legacy-names.md:408 cites `engines/qfn/src/prefill/gemm_autotune.hpp:79`. The file is at
`engines/qfn/include/strata/prefill/gemm_autotune.hpp` (line 79 and the `kMagic = "STRATA_GEMM_AUTOTUNE_V1"`
content verified there). The neighbouring citations in the same table -
`engines/qfn/src/prefill/hipblaslt_tuning.hpp:47`, `engines/qfn/src/prefill/rocblas_tuning.hpp:52`,
`engines/qfn/tests/prefill/gemm_autotune_test.cpp:110` - are all correct.

### N3 (nit) - §5 conflates the two rename tools' path scopes, and §5a misnames the constant

- docs/design/arch14/legacy-names.md:214-215 says rename_log_prefixes.py "swept its five default trees
  (`src/`, `tools/vision/`, `include/maya/sycl_compat/`, `engines/qfn/src/`, `engines/qfn/tools/vision/`)".
  The tool's actual DEFAULT_PATHS is four trees, no sycl_compat
  (tools/saguaro/rename_log_prefixes.py:36-37; its docstring :18-19 says "src/, engines/qfn/src/ and both
  vision encoders"). The five-tree list is rename_rules.py:174's `LOG_SRC_PATHS`, consumed by
  rename_upstream.py:106 (which is what sweeps sycl_compat's log prefixes, via the upstream family).
- §5a (:221, :225, :238) and REPORT-arch14-legacy-names.md:23 (and commit 6d3a02ec0's message) then say the
  trees are missing from "rename_log_prefixes.py's LOG_SRC_PATHS" / "add the tree to LOG_SRC_PATHS" - the
  constant rename_log_prefixes.py reads is DEFAULT_PATHS; editing LOG_SRC_PATHS would not change what the
  log tool sweeps (it would change what rename_upstream.py sweeps). The suggested "or pass the trees
  explicitly" (:238) does work for the tool.
- The substantive §5a finding is verified correct: re-running
  `python3 tools/saguaro/rename_log_prefixes.py --check engines/qfn/metal engines/qfn/include` reports
  "check: 70 prefixes left to rename" (rc 1), and the default paths pass (rc 0, "no renameable prefix
  left") - exactly as REPORT-arch14-legacy-names.md:70-72 states.

### N4 (nit) - §7.9's two file counts use a wider scope than the document's own methodology

- :470 "64 files reference it" (strata_tokenizer): house-scope count (the scan's own skip list) is **59**;
  64 = 59 + five docs/ prose files (ERNIE55.md, GLM5-FLASH.md, HY4_PP.md, INKLING2-MINI.md, INKLING2.md).
- :472 "28 files" (maya_quants): house scope is **26**; 28 = 26 + CHANGELOG.md + docs/DIVERGENCE.md.
- Yet :11-14 excludes docs/ and CHANGELOG.md/NOTICE.md from the counts ("prose and recorded runs"). The
  underlying claims (rename the module + imports in one sweep) are unaffected.
- Related, same paragraph: :11-14 attributes the wholesale `docs/` exclusion to "the house skip list
  (tools/saguaro/rename_rules.py)", but rename_rules.py excludes only docs/triage/, docs/UPSTREAM.md and the
  two EXC_PATHS docs (:246, 319-322) - the wholesale docs/ exclusion is the scan's own choice
  (scratch/inventory.py:32, SKIP_PREFIXES). This is also why M1 exists: the scan never sees the doc the
  rename tools do.

### N5 (very minor) - the data-file row overstates what is on disk at this base

docs/design/arch14/legacy-names.md:540 lists `data/hy4-expert-hot-Hy4-Flash-Maya-{S,M,L,XS}.bin`. At this
base only the -S variant exists at data/ top level; the M/L/XS variants live under `data/hy4-hot-seed/`
(which the same row lists) and are gitignored downloads (.gitignore:84). The name family is real -
serve/server.py:116 builds the names, tools/test_setup_hy4.py:528-537 fixtures the XS - and the verdict
("stays", the quant name) is unaffected.

## The brief's checklist, item by item

- **Correctness bugs** - no code in the diff; document-level findings M1, N1-N5 above. Everything else
  checked out: all eight family totals (10/6, 11,415/1,186, 2,772/977, 5/1, 912/150, 168/10, 342/130,
  2,436/260; 2,151 files scanned) reproduce from scratch/inventory.json; re-running the scan regenerates
  identical per-category and per-file data (only `files_scanned` moves, 2,151 -> 2,152, because
  REVIEW-BRIEF.md entered the tree after the scan and scores zero hits); every §2/§3 area row and catch-all
  matches exactly; all §8 enumerated rows match; the top-file counts match (cat2: 2,015 / 1,007 / 399 / 284 /
  177 / 176 / 159 / 148; cat3: 128 / 111 / 111 / 57 / 53 / 47 / 40 / 23); §5e's 586 (tools/) / 133 (serve/)
  / 64 (saguaro.py); §6a's 65 and §6b's 60 target hits; STRATA_VERSION 11 hits / 5 files; the five kept
  tuning macros 15 hits, at most 2 files each; CMakeLists.txt's 239 MAYA_* hits; the file/directory list is
  complete (all 58 `find` paths outside docs/ and bench/results/ are covered by the table at :519-540).
- **Behaviour with the feature OFF unchanged (byte-identical paths)** - holds trivially and verifiably: the
  diff adds two markdown files; no code path, script, build file or generated file is touched, so every
  runtime and build path is byte-identical.
- **Locks (no nested acquire of a non-reentrant lock), threads, stdout line interleaving** - N/A: no code in
  the diff. (The doc's own §5c thread-name items are inventory content, not changes.)
- **Generated file changed only via source + generator** - holds: nothing generated is in the diff;
  serve/qfn_engine.py is untouched. The doc's provenance claims also check out: the generator
  (tools/saguaro/extract_qfn_engine.py) and engines/qfn/serve/ no longer exist - commit 3b064de7d ("QFN:
  serve/qfn_engine.py is the source; delete Strata's dead server", 2026-12-05) - the file's header says it
  is the source, rename_rules.py:329's "extracted copy" comment is stale exactly as the report says, and
  INTERNAL_SKIP_PATHS (rename_rules.py:331) does list serve/qfn_engine.py as :134-136 states.
- **Tests that really exercise the change** - N/A: the plan names no test modules and forbids builds and
  runs, and none were run (correctly - REPORT-arch14-legacy-names.md:66-67). For verification I re-ran the
  four tools' read-only `--check` modes (check modes, not test modules; confirmed write-free in source
  first) - which is how M1 surfaced - plus the scan and grep-level re-checks of the strong claims.
- **No paths outside the repo, no secrets** - holds: neither committed file contains an absolute path
  outside the repo (the `~/` mentions are home-relative inventory content: ~/.maya/, ~/.saguaro/), no
  credentials, tokens or keys (the only pattern hits are the words "tokenizer" / "tokens").

## Strong-claim re-verification (independent of the scan)

- §4 "no run-time reader of a MAYA_*/STRATA_* environment variable left" - holds: no getenv_s or
  GetEnvironmentVariable anywhere in src/, engines/, serve/, tools/, tests/; the only getenv-shaped hits are
  the five rename-tool test fixtures the doc lists (tools/test_rename_upstream.py:56, 62, 218, 246, 351);
  tools/maya_bench.py:1368 (`k.startswith("MAYA_")`) is a CMake-cache parser emitting -D flags, correctly
  characterised at :207-209; the os.environ loops in tools/test_maya_hip.py filter ROCM/HIP paths, not
  MAYA_/STRATA_.
- §2 separation ("no engines/qfn file uses maya::; no top-level file uses strata:: except
  tests/prompt_chunks_test.cpp and the rename tools' tables/tests") - holds: zero `maya::` under engines/qfn;
  top-level `strata::` appears only in tests/prompt_chunks_test.cpp and the rename tools' own files.
- §5a "the server DOES key on two prefix lines" - holds: serve/qfn_engine.py:743 and :443 match
  "saguaro serve: layer split: layers " and "saguaro mtp: "; the engine writes them at
  engines/qfn/src/program/generate.cpp:11157 and engines/qfn/src/core/mtp.cpp; protocol lines parse bare
  (serve/qfn_engine.py:1011 `line.startswith("INFO ")`), so none of the 70 remaining prefixes is parsed.
- §1 dlopen site - holds: engines/qfn/src/prefill/mmq_kq_loader.cpp:74,111 build the paths from
  STRATA_KQ_TAB_LIB_NAME / STRATA_KQ_LIB_NAME next to the engine; the report's corrected citation (not
  moe_mmq.cu) is right.
- Scan date 2026-12-07 (:6) matches the commit timestamps (5c3e80be3 / 6d3a02ec0, 2026-12-07).
- The report's list of citations corrected during review (REPORT-arch14-legacy-names.md:74-79) spot-checks
  clean on all six items.

## GPU tests left to the manager

None - agreed with the report. This is a documentation-only diff: no code path, build or runtime behaviour
changed, so no GPU (or CPU) test the rename could affect exists. The on-card batch the report names
(engines' own suites after the 1.4 sweep) belongs to the rework, not to this diff. For the record, this
review ran nothing on a GPU: no CUDA/HIP binary, no engine, no nvidia-smi; everything above was read-only
text tools, greps and the two Python scan/check scripts under scratch/, CPU-only, inside the worktree.

## Process notes

- Commits are clean: two commits on top of the base, named paths, no Co-Authored-By / session / assisted-by
  lines; the plan's rule held (no code, no builds, no GPU); PLAN and REVIEW-BRIEF left uncommitted and
  scratch/ gitignored per the house rule; the REPORT was force-added past the shared exclude as its commit
  message states.
- This review wrote only REVIEW-RESULT.md; scratch/review/ holds the verification scripts and outputs
  (check_citations.py, citations.txt, names_find.txt, the backed-up inventoryCoder.json). The coder's
  scratch/inventory.json was restored byte-identical after the reproducibility re-run.