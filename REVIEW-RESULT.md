# L7 review (local agent, read-only) - ae090f7e9..HEAD vs PLAN-l7-ling-docs.md / REPORT-l7-ling-docs.md

MERGE-WITH-NITS - every number the branch puts in the docs is one this repo measured, the only code touched
is a CMake comment (CUDA/off paths untouched), the four test modules the plan names are green here exactly
as the report says; the nits are wording and test-coverage, none blocking.

## What was verified (each against the tree, not the report's say-so)

* Scope: six commits, six files (`git diff --numstat`): docs/MODELS.md (+9/-7), README.md (+1),
  docs/SPEEDS.md (+11/-9), CMakeLists.txt (3/3 comment-only), ref/REPORT-a2-parity-127.md (+155),
  REPORT-l7-ling-docs.md (+95). No engine, server, wire, lock, thread or stdout site is in the diff -
  the brief's lock/thread/interleave checks are not applicable and nothing in the diff could regress them.
* Generated-file rule: `git diff ae090f7e9..HEAD -- serve/qfn_engine.py engines/qfn/serve/server.py` is
  empty - the extractor was owed nothing and none was done.
* Step 0: `ref/REPORT-a2-parity-127.md` is byte-identical to `ea56ad97d:REPORT-a2-parity-127.md` (the
  report's "re-extracted from commit ea56ad97d" holds; there the file sat at the repo root, here at ref/).
  Force-add past the shared exclude verified: info/exclude :28 `REPORT-*.md`, :39 `ref/`.
* Step 1 docs/MODELS.md: TOC :23, the glance row :39 (between Hy4 :38 and Inkling :40), the section note
  :246-251, the Maya-S "Runs on" cell :262 - all consistent with the Files table :262-264 (36.9/46.0/59.2
  GB; 48/~56/~68 GB at 262K -> "about 48-68 GB"), with tools/ling_fit.py (MIN_CC 61 :61-64, CONTEXTS
  8192..262144 :27, AMD_ARCHS gfx11/gfx12 = RDNA 3/3.5/4 :70-71), and with saguaro.py: NO_ENGINE :830-840
  has no "hip" entry, so `--setup --backend hip --model ling-3.2-air-maya-s` is offered (it falls through
  to check_hip_pc :1877); AMD-Windows is refused in set_up_ling's one line (:10631-10633), and
  build-hip/saguaro-ling is the AMD engine path (:10636). The "its context menu: 8192 to 262144 tokens"
  sentence test_models_doc.py:92,126-135 reads was left byte-identical (test green).
* Step 2 README.md:47 `| Ling-3.2-air | ✓ | ✓ | | |` - 6 pipes like every row of that table; ✓ T4
  (CHANGELOG.md:26-31: 4x Tesla T4, Maya-S, 131072 ctx, 32.0 with drafting / 25.2 without), ✓ RX 9070 XT
  (CHANGELOG.md:32-34), P40 blank with the run owed (plan:4), Mac blank (ling is in NO_ENGINE["metal"],
  saguaro.py:838-839).
* Step 3 CMakeLists.txt:1225-1227 - comment-only (every changed line starts with `#`; `set(_ling_os OFF)`
  :1228 and everything after untouched), so CUDA and non-ling paths are unchanged. The "the L6 review
  held this edit for exactly this step" claim checks out: 0e4cc8d33 ("fix with step 5, when the note
  itself goes") and aa42a49fe ("nit 2 ... deliberately left for step 5 because a CMakeLists edit re-hashes
  the engine sources"). gfx1100/gfx1201 and src/ling in the check: tools/hip_syntax_check.py:43,47-57,119
  (d96aed81f made the check compile every ling file's config).
* Step 4 docs/SPEEDS.md:6-13 - every table row 8 cells (9 pipes), header now seven model columns with
  Ling between Hy4 and Inkling. Numbers: 32.0 and 25.2 and "+27%" = CHANGELOG.md:30 (32.0/25.2 = 1.27);
  37.5 and "~1800" = CHANGELOG.md:34; 1806 = the L6 card note in merge 9d4e5d264 ("2K read 1806 tok/s,
  decode 37.45"); "32K ctx the setup offered" = CHANGELOG.md:33; the drafting sentence in the footnote
  :17-20 = CHANGELOG.md:29-30 (`--drafting auto` default again); P40/2x T4/1x T4/M2 cells left empty,
  covered by the "empty means not measured yet" line :15-16. No figure in the diff is unmeasured; the P40
  is nowhere claimed as run.
* Tests re-run here, CPU only, one module at a time (/opt/llm/saguaro/.venv/bin/python):
  tools.test_models_doc 6 OK, tools.test_docs_new_engines 7 OK, tools.test_settings_doc 5 OK,
  tools.test_rename_upstream 37 OK - the exact counts REPORT:63-69 claims. Nothing GPU/ROCm run.
* Hygiene: no forbidden trailers on any of the six commits; clean tree; no secrets; no repo-external path
  acted on (the sibling-worktree strings inside ref/REPORT-a2-parity-127.md:4-5 are the copied report's
  own prose, never touched here).

## Findings by severity

Medium: none.

Low / nits:

1. REPORT-l7-ling-docs.md:21 miscounts its own check: "nine pipes per row (header + separator + 7 model
   rows -> 9 after the insert)". The glance table (docs/MODELS.md:32-41) is nine columns = ten pipe
   characters per row, and after the insert it is header + separator + EIGHT model rows = ten lines (the
   GLM-5.3-Flash row predates this branch). The property that matters holds - all ten lines carry nine
   uniform cells - so the inserted row (docs/MODELS.md:39) is well-formed; only the report's arithmetic
   is wrong.
2. docs/MODELS.md:39 glance sub-line "42 layers, 512 experts a layer of which 8 run a token" compresses:
   only 40 of the 42 route (docs/LING.md:13 "40 of the layers route"; tools/ling_fit.py:8 "40 MoE layers
   x 512 experts top-8"). The pre-existing section text MODELS.md:253 uses the same compressed phrase, so
   the page is internally consistent - said for wording only.
3. Related leftover drift NOT in the report's open-questions list (pre-existing, outside this diff, and
   the plan forbade code edits - listed for the manager): saguaro.py:1869-1874 still carries the pre-L6
   comment "on AMD the engine's HIP compile has never been run, so --model ling* stops there" and a fail
   line quoting "the AMD check owed is tools/hip_syntax_check.py for src/ling". Dead code since L6 (no
   hip entry in NO_ENGINE, so the refusal never fires) but it now reads against the fresh CMake note and
   MODELS.md:246-251; report open Q1 (REPORT:85-90) names the same drift on the docs side only.
4. The three new table rows are not pinned by the plan's tests: test_models_doc.py keys its checks to
   '## ' section bodies (the glance table lives under "## All models at a glance"), and
   test_docs_new_engines.py:33-54 pins only the Hy4/IK2 "~" SPEEDS cells and the README/SPEEDS links, not
   the Ling cells. The modules are green, but "tests that exercise the change" is only true for the
   Ling-section edits (menu sentence, quant names) and the CMake comment (test_rename_upstream's 37); the
   glance/README/SPEEDS rows rest on the coder's manual shape check - see nit 1 for its accuracy.
5. docs/SPEEDS.md:8: the Ling T4 cell names writing only, and the footnote :17-20 explains the AMD 2K-prompt
   read and the drafting state but never says the T4 run measured no read figure; only the generic
   empty-cell sentence :15-16 backstops it. The report admits this (REPORT:51-53); acceptable as is.
6. Residual drift left untouched, and left correctly: docs/AMD_SAGUARO.md:16 and :312-323 still say the
   HIP compile "has never been run" and the setup refuses Ling on AMD; docs/LING.md:29-30 still says RX
   7000/9000 cards "have not been run here yet"; README.md:17's hero list and docs/MODELS.md:3 "runs six
   models" predate Ling/ERNIE. All four verified present, none test-pinned, and the plan's four files match
   ref/REPORT-a2-parity-127.md:82-86 exactly - so leaving them follows the plan; the report's open Q1
   discloses them. Say the word and they go the same way next round.

## GPU items confirmed left to the manager (nothing here runs a card)

The P40 Ling run (then the glance row's "its first P40 run still owed" at docs/MODELS.md:39 can go and the
P40 cells fill), the drafter-on 9070 XT MTP row (the docs quote 37.5 without naming drafting state -
REPORT:76-77), the expected one-time saguaro-ling rebuild after the CMake comment merges, and Ling past
262144 (menu still 8192-262144, tools/ling_fit.py:27 - untouched).
