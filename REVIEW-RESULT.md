MERGE-WITH-NITS

# Review - 15a262bc8..HEAD (T5 1.2.5: tools/test_docs_new_engines.py against the redesigned README)

Diff: `tools/test_docs_new_engines.py` (+20/-8) and `REPORT-t5-docs-test-readme.md` (+81). Nothing else -
no product code, no docs, no README. So the brief's byte-identical-with-the-feature-OFF rule, the
generated-file rule (`serve/qfn_engine.py` and its source `engines/qfn/serve/server.py` are untouched, so
their byte-identical status is unchanged) and the lock/thread/stdout rules are all satisfied vacuously; the
test module itself is single-threaded and prints only unittest output.

## Findings

MEDIUM 1 - a speed the plan's intent says is "said alike" is said differently on two user-facing pages, and
after this change nothing pins it. `docs/SPEEDS.md:9` gives Inkling 2 Mini on 2x Tesla T4 as `72.3 / 1456`
(BENCHMARKS.md's tensor-parallel-2, 128K-context run, `docs/BENCHMARKS.md:24`), while the 2-card layout the
setup writes is 51 / 1100 (`tools/ik2_fit.py:49`), quoted as `~51` at `docs/MODELS.md:34`, "about 51" at
`docs/MODELS.md:230` and `CHANGELOG.md:528`, and 51.3/1102 at `docs/INKLING2-MINI.md:105,117`. The new
sweep checks the Speeds page only on its `~` cells - 32 / 40 / 71 - and keeps 51 for CHANGELOG+MODELS
(`tools/test_docs_new_engines.py:49-53`), so the page that carries the fact for the 2-card case contradicts
the pages that quote the fit tool, with no test on either side. This is not a bug in the diff: the plan said
point the assertions at the page that carries the fact and do not put old text back, `docs/SPEEDS.md`
genuinely does not carry 51 (checked), and the report flags exactly this as open question 1. It still needs
a release-owner call (make the cell the setup's 2-card figure, or say in the cell that it is the 128K run)
before the release notes quote one of the two numbers.

LOW 1 - `~40` is ambiguous on the new page, so the moved assertion can be satisfied by the wrong cell. The
Inkling 1x Tesla T4 figure is `~40` (`docs/SPEEDS.md:10`) and the Qwen3.8-Flash-Next RX 9070 XT figure is
also `~40` (`docs/SPEEDS.md:11`), and the assertion at `tools/test_docs_new_engines.py:49-50` is a page-wide
`assertRegex(rf"(about |~){n}\b")`, so editing the Inkling 1x cell (say to `~41`) still passes while the
Qwen cell reads 40. Same looseness the old README/CHANGELOG/MODELS sweep had, but the Speeds page is a
table where the collision actually happens; matching the cell (e.g. `**~40** / ~840`) would pin it.

LOW 2 - the Speeds page's read cells are unpinned. The new loop takes index `[0]` only
(`tools/test_docs_new_engines.py:49`), so `~590` / `~840` / `~1670` (`docs/SPEEDS.md:8,10,11`) are never
checked against `hy4_fit.MEASURED` / `ik2_fit.MEASURED` / `MEASURED_AMD`; mutating the AMD read figure
1670 -> 1671 leaves `test_speeds_are_the_measured_ones` green (`scratch/mutation_check.py`), and the read
figures are pinned only to `docs/INKLING2-MINI.md` (`tools/test_docs_new_engines.py:37,44,96`). A typo in a
Speeds read cell would pass all 7 tests. Parity with the old sweep (which was write-only too), so a gap
rather than a regression; the write cells are correctly tied to the fit tools' numbers.

LOW 3 - the AMD requirement is not, in fact, said alike, and one page that says it differently is not in the
test at all. "RDNA 3 / 3.5 / 4" appears at `docs/INKLING2-MINI.md:18` and `docs/AMD_SAGUARO.md:233`, while
`docs/SETUP.md:80`, `docs/MODELS.md:34,235`, `docs/AMD_SAGUARO.md:14` and `saguaro.py --help` say
"RDNA 3 / 4"; `tools/test_docs_new_engines.py:79-83,88` pins only the narrow wording and
`test_inkling_on_amd_is_said_alike_everywhere` never looks at the Inkling page's GPU row, so its docstring's
"say alike" claim is narrower than the pages. The report's open question 2 attributes the wider wording to
`docs/AMD_SAGUARO.md` only and misses `docs/INKLING2-MINI.md:18`.

NITs
- `IK2F.MEASURED_AMD["offload"]` (`tools/test_docs_new_engines.py:49`) names a key for the first time in
  this file; a rename raises KeyError instead of an assert (loud, so acceptable, but new coupling).
- `](docs/MODELS.md)` in the README is asserted twice - `tools/test_docs_new_engines.py:31` and `:78`
  (the second inside the AMD-wording test); harmless duplication, but the link check sits in two tests.
- The README link assertions require the exact markdown form `](docs/...md)`; the README's own bottom nav
  uses HTML `<a href>` (`README.md:74-75`), so restyling `README.md:47-48` to HTML fails the tests although
  the reader still arrives.
- Nothing checks that `#what-you-need` (`README.md:48`, asserted at `tools/test_docs_new_engines.py:77`) is
  still a real heading; it is today (`docs/SETUP.md:7` "What you need"), and `test_links_resolve` skips
  anchors and skips targets without a HY4/INKLING/MODELS/README key (`:113-117`), so `docs/SETUP.md` and
  `docs/SPEEDS.md` links are never existence-checked there.
- Report accuracy: "README links the page twice (`](docs/SPEEDS.md)`)" (REPORT line 18) - the page is linked
  twice but only once in markdown (`README.md:47`); the second is an HTML href (`README.md:75`).

## What I checked (brief's list), all clean
- Diff scope and file list (`git diff --stat`): one test file + the report; no secrets, no absolute or
  out-of-repo paths in the added lines; both commits touch only their own files and carry no
  Co-Authored-By / Claude-Session / Assisted-by trailers.
- Tests run: `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_docs_new_engines -v` -> `Ran 7 tests
  ... OK`; `tools/test_docs_new_engines.py` is the only `tools/test_docs*.py` (`ls tools/`), so the plan's
  "any other tools/test_docs*.py" is nothing else; `py_compile` clean.
- The tests really exercise the change: the pre-change file (`git show 15a262bc8:...`, replayed over this
  tree from `scratch/run_old_test.py`) fails exactly the plan's three tests
  (`test_inkling_on_amd_is_said_alike_everywhere`, `test_setup_ids_are_the_setups`,
  `test_speeds_are_the_measured_ones`) and nothing else.
- The moved assertions bind, they do not pass vacuously (`scratch/mutation_check.py`): hy4 decode 32 -> 33
  fails at `tools/test_docs_new_engines.py:36`; ik2 1x 40 -> 41 and 2x 51 -> 52 fail at `:43`; AMD offload
  decode 71 -> 72 fails at the **new** line `:50`, i.e. the assertion that moved onto `docs/SPEEDS.md` still
  reads `ik2_fit.MEASURED_AMD`; hy4 read 590 -> 591 fails at `:37` and AMD read 1670 -> 1671 fails at `:96`
  (see LOW 2 for the one figure no assertion reads).
- The pages really say what the assertions now claim (checked, not trusted): the five `--model` ids in
  `docs/MODELS.md:33-34`; "one AMD RDNA 3 / 4 GPU of 12 GB or more" at `docs/MODELS.md:34` and
  `docs/SETUP.md:80`; "16-23 GB AMD RDNA 3 / 4 GPU" at `docs/MODELS.md:38` and `docs/SETUP.md:89`; README's
  "NVIDIA and AMD are equals" at `README.md:25` and the two links at `README.md:47-48`; the `~` cells at
  `docs/SPEEDS.md:8,10,11` with the page's own `~` convention at `docs/SPEEDS.md:16`; the fit numbers at
  `tools/hy4_fit.py:39` and `tools/ik2_fit.py:49,51`.
- Adding `docs/SPEEDS.md` to `PAGES` (`tools/test_docs_new_engines.py:19`) only adds checks (the `--model`
  sweep, link resolution, the upstream-name ban now cover the page); it cannot relax anything, and the page
  has no `--model` id, no `maya-hy4` / `maya-ik2`, and no unresolvable keyed link.
- Dropping the README-only assertions is right per the plan: the front page states no speed and no hardware
  minimum now (`README.md` read in full; its only tok/s text is the Monitor screenshot at `README.md:56-66`),
  and the "old claim is gone" guards are kept (`tools/test_docs_new_engines.py:75,85`).
- No other test was left asserting the pre-redesign front page: `README` in `tools/test_*.py` hits only
  `test_changed.py:104` (path -> group map), `test_setup_amd.py:74` (comment), `test_golden.py:44`
  (fixture names), `test_alloc_recovery.py:130` (README as a prompt corpus, no assertion),
  `test_rename_upstream.py:352` (a fake `engines/qfn/README.md`); `tests/` is C/C++ only.
- `docs/SPEEDS.md`'s 51 absence confirmed (`docs/SPEEDS.md` read in full), so keeping 51 off that page was
  forced, not a quiet weakening - the report says so and the numbers agree.
