# REVIEW-RESULT-ple-locked-double-count

MERGE

ple-auto-oom2's review LOW-1 is fixed correctly and plan-completely over f85d416c7..HEAD (the four commits: the
fix, the test, the CHANGELOG, the REPORT). The brief's ec20e9978..HEAD range additionally carries the
fast-forward onto the plan's base - 354 commits of already-reviewed-and-merged history (ple-auto-oom, reviewed at
32457ca2f; ple-auto-oom2, reviewed at f85d416c7; the rc2 release; and the branches merged along the way) - the
same convention the two previous reviews recorded; this review's scope is the task's own four commits. The fix
is the review's own suggested direction, minimal (one flag in one condition plus its comment), and every shape
except the locked Mmap table is byte-identical to before; the plan-named CPU module was rebuilt and run from the
committed tree (56 checks, rc 0, zero warnings) and the coder's type-check TU re-run (rc 0). No LOW or above
found; four INFOs, nothing owed. No GPU of any kind was run here.

## Scope of the diff

- ec20e9978..HEAD = 358 commits: the fast-forward onto the plan's base (the tip of saguaro/q1-ple-auto-oom2,
  f85d416c7 - verified: it is the branch's tip and an ancestor of the release/1.3.5 merge 91a54d5eb), then this
  task's 465709543 (the fix), a59ba53db (the test), 966beff95 (the CHANGELOG), 408fe5058 (the REPORT).
- This task's work (f85d416c7..HEAD), 4 files: engines/qfn/src/program/generate.cpp (+7/-1: the one condition
  line and its six-line comment), engines/qfn/src/core/ple_auto_test.cpp (+39/-1: the new locked-shape block and
  the header comment), CHANGELOG.md (+4: one line under the new unreleased section), REPORT-ple-locked-double-
  count.md (+152, force-added past the shared exclude, the house way). host_ram_plan.hpp, expert_source.cpp,
  ngram.cpp/hpp and ple_auto.hpp are untouched, as the report says. serve/qfn_engine.py is untouched by this
  task (and the generator rule is moot in this tree: the file is its own source, serve/qfn_engine.py:3, and
  tools/saguaro/extract_qfn_engine.py does not exist here).

## What was verified (file:line)

### The fix (465709543) - generate.cpp:10252-10254

- The condition is now `ple_table.is_open() && ple_table.mode() == PleIo::Mmap && !ple_table.locked()`; the
  true arm (the table's own bytes) and the false arm (`max(o.ple_row_cache, 0) * PLE_ROW_BYTES`, the row cache's
  want) are both byte-for-byte step 2's expressions. The comment (generate.cpp:10245-10250) records the
  locked/unlocked distinction and LOW-1.
- `locked()` is the right predicate and says exactly what the fix needs: declared at ngram.hpp:207-208 ("True
  when `PleIoOptions::lock` was asked for and the OS lock succeeded"), implemented at ngram.cpp:473 (a plain
  bool read, the same unlocked-read pattern as the existing `locked()` uses at generate.cpp:5075 and :7243);
  set true ONLY inside the Mmap + lock-requested branch and only on a FULL lock - Windows :361, :375-376 (a
  partial lock is given back at :378-379 and stays false), POSIX mlock :410-411 (failure :412-415 leaves it
  false) - and reset by close() (ngram.cpp:460). Direct mode never sets it.
- Every open/reopen site is consistent with the predicate: the provisional open (generate.cpp:4971-4972:
  `--ple-io mmap` -> Mmap with lock=false, `--ple-io ram` -> Mmap with lock=true, else Direct); the
  SAGUARO_PLE_AUTO_MMAP reopen (:5014-5016, Mmap, lock=false); the auto resolution's rebuild (:7220-7222,
  `pio.lock = ram`); the downgrade's reopen (:7273 via `rebuild(false, ...)`, :7221 -> Direct). The downgrade
  gate itself (:7264, `ch.ram && !ple_table.locked()`) already used the same predicate - the fix aligns the
  plan's counting with it.
- The ordering at the plan site is sound: the want is computed (generate.cpp:10251-10254) AFTER the auto
  resolution, the reopen and the downgrade (:7213-7284) - so the lock state is final - and BEFORE
  pin_cache_complement (:10261), which re-reads MemAvailable at expert_source.cpp:4006 (available_memory_bytes,
  expert_source.cpp:496-503 reading MemAvailable at :403). A mlocked table's pages are unevictable, so that
  reading already excludes them (kernel behaviour); an unlocked Mmap table's file-backed pages are reclaimable,
  so the reading still counts them and the plan must subtract them - the fix's two arms match the reading's two
  shapes exactly.
- Shape table, all verified: Direct (default, explicit, downgraded, provisional) -> the row cache's want,
  unchanged; closed -> the row cache's want, unchanged (is_open() false); UNLOCKED Mmap (explicit mmap, explicit
  ram with mlock failed before any downgrade, auto -> ram with mlock failed and the downgrade's gate not
  firing, the auto-mmap reopen) -> the table's bytes, unchanged from step 2 (the rc2 shape's accounting);
  LOCKED Mmap (ram or auto -> ram, mlock OK) -> the row cache's want - THE fix (step 2 counted the table's bytes
  here; the pin-time reading already excludes them). The only behaviour change is the intended one, and the plan
  line is display-only in every shape: the executed cut is the tier's alone (expert_source.cpp:4030), which
  cannot fire on an unchanged machine (the decision's own guarantee, established by ple-auto-oom2's review).
- Feature-OFF / unchanged-shapes check: the diff adds no env read, no branch outside the one condition, no new
  lock, no thread, no stdout line - still main()'s single-threaded init, and the ple_auto_test's new printf runs
  from the test's main thread (no interleaving surface).

### The test (a59ba53db) - ple_auto_test.cpp:346-380

- The new block pins the plan's side, the LOCKED shape, on the review's window (the report's figures check out
  arithmetically): the decision saw ~26.7 GiB = the 16 GiB pin-time reading plus the 10.73 GiB table, inside
  [tier+table+margin, tier+2*table+margin) = [22.73, 33.46) (ple_auto_test.cpp:352-353); the pin-time reading
  is 16 GiB beside the 8 GiB named tier (:359, :361).
- The fixed shape (:360-371): want = tier 8 GiB + the row cache's 0.088 GiB (1,048,576 rows x 90 B, :358 -
  the default `o.ple_row_cache`, generate.cpp:698, x PLE_ROW_BYTES, ngram.hpp:49); room = 16 - 4 = 12 GiB
  (host_ram_plan.hpp:31, :95); 8.09 <= 12 -> fits, four checks: `!over`, no consumer cut, `ple.bytes ==
  rowcache`, the line says "all as asked" (host_ram_plan.hpp:97-104). The line is printed (:371) - and it did
  print, with exactly the report's figures, in my re-run below.
- The double count, pinned as the contrast (:375-379): the SAME reading with the table's bytes counted again ->
  wanted 18.73 > room 12 -> over, the cut order (host_ram_plan.hpp:123-126: pinned, conversation, ple, tier)
  absorbs the 6.73 GiB overage in the ple want (10.73 -> 4.00), the tier untouched - the misleading "cut the
  PLE row cache" line the fix removes, and the tier (context) cut cannot fire. Two checks, both sound against
  the plan's arithmetic.
- The UNLOCKED rc2 shape's step-2 figures are unchanged: the existing pin (ple_auto_test.cpp:328-345 - the
  table counted beside the tier, over-committed on a 20 GiB-available host, the PLE cache giving way first, the
  tier keeping its ask) is byte-for-byte the same (the diff's hunk is purely additive after :345) and passes in
  my re-run. The module's header comment records the addition (:10-13).
- What the test does NOT exercise: generate.cpp's main()-level wiring (the `!locked()` flag at the plan site) -
  not executable without the model and the card, disclosed in the report ("the review reads it against the
  signature, as it did for step 2"), and the same disclosure step 2's review accepted. The strongest in-worktree
  check of the wiring is the coder's type-check TU (scratch/edit_typecheck.cpp, git-ignored): generate.cpp:
  10252-10254 mirrored verbatim against the REAL declarations - ngram.hpp's PleTable::locked()/mode()/rows()/
  row_bytes(), PleIo, PLE_ROW_BYTES, host_ram_plan.hpp's Wants - re-run here, rc 0, zero warnings. I verified
  the mirror line-by-line against the committed expression: it is verbatim, with `o.ple_row_cache` standing in
  as a local int64_t (the option's type, generate.cpp:698).

### CHANGELOG (966beff95) - CHANGELOG.md:22-24

- One line under a new `### Saguaro 1.3.6 (unreleased)` section, opened above the released
  `### Saguaro 1.3.5 (release candidate rc2, 2026-12-09)` section (:26) - newest-first, the file's order. The
  section header matches the int-136 integration branch's (`git show saguaro/q1-int-136:CHANGELOG.md`:22 is
  `### Saguaro 1.3.6 (unreleased)` - verified), so the manager folds the two at the merge if this lands through
  int-136 (the report's open question 3, disclosed). The line's content matches the fix and the test's figures.

### Hygiene

- Four commits, each naming only its paths (generate.cpp; ple_auto_test.cpp; CHANGELOG.md; the REPORT); no
  `git add -A`; single author; no Co-Authored-By / Claude-Session / Assisted-by trailers (grep over all four
  commit bodies: none). PLAN-ple-locked-double-count.md stays uncommitted (the shared exclude names it); the
  REPORT was force-added past the shared exclude that names REPORT-*.md; scratch/ is git-ignored
  (.gitignore:22) and holds the coder's TU + binaries and my re-run binary - nothing else.
- The test file's missing trailing newline is pre-existing and untouched: the file's last two bytes are `0a 7d`
  at HEAD AND at the base f85d416c7 (verified with xxd on both), and the diff's last hunk leaves the file's end
  as context. The build is clean with -Werror regardless.
- No paths outside the repo and no secrets in the diff's added lines (the report's mention of the CUDA toolkit's
  location is descriptive, as the previous reviews' were).

## Findings by severity

No LOW or above - nothing owed. Four INFOs:

### INFO-1 - two of the report's ple_auto_test.cpp line refs are a few lines off

The report cites the new locked block at ple_auto_test.cpp:346-378 (it is :346-380) and the existing step-2 pin
at :329-342 (it is :328-345). Both refs resolve to the right blocks; the block's last check (:377-379) sits
outside the cited range. Cosmetic, the same class as the previous review's INFO-1 stale refs.

### INFO-2 - the test's table constant is 72 B/row while its row-cache constant is 90 B/row

ple_auto_test.cpp:357 counts the table as 160003584 x 72 (the fixture convention ple-auto-oom2's decision pins
carry, :308-309 and :333 - the real IQ4_NL PLE_ROW_BYTES is 90, ngram.hpp:49) while :358's row cache is
1,048,576 x 90. Both are plain byte counts to plan_host_ram, which never decomposes them, and keeping 72 is
what preserves the step-2 figures byte-for-byte. No action.

### INFO-3 - the locked Mmap shape's want is the row cache's formula although Mmap mode carries no row cache

A locked table keeps `max(o.ple_row_cache, 0) * PLE_ROW_BYTES` (~90 MB at the default) although
row_cache_rows() is 0 in Mmap mode (ngram.hpp:212-214), so the want over-counts the locked shape's true
additional RAM (zero) by ~90 MB. This is exactly the pre-step-2 behaviour the ple-auto-oom2 review found correct
in that window, it is conservative (it can only push the plan toward a cut, never away), and the 4 GiB margin
absorbs it - the report's open question 2 discloses all of it and takes the review's first suggested direction.
No action.

### INFO-4 - the plan site's wiring is verified by reading + the type-check TU, not executed

The CPU test drives the pure policy (plan_host_ram) with the wants the fixed expression produces; the
expression itself (the `!ple_table.locked()` flag at generate.cpp:10252) is not executed by any test here -
that needs the model and the card, as with step 2. Disclosed in the report; the type-check TU (re-run here, rc
0) plus the reading above cover the wiring to the limit of the worktree, and the manager's full CUDA build and
the LOW-1 window's hardware run (below) close it.

## Tests run here (CPU only, the plan's module, one at a time; no GPU of any kind)

- `ple_auto_test` (engines/qfn/src/core/ple_auto_test.cpp) rebuilt fresh from the committed tree with the
  plan's flags `g++ -std=c++20 -Wall -Wextra -Werror -O2 -I engines/qfn/include` (g++ 14.2.0, Debian
  14.2.0-19): **zero warnings, build rc 0; run rc 0, 56 checks passed** (the 50 standing + the 6 new, matching
  the report). The locked shape's plan line printed with the report's exact figures: "host RAM plan: 32.00 GiB
  total, 16.00 GiB available, 12.00 GiB room (the 4.00 GiB kept beside every consumer): the expert tier
  8.00 GiB, the PLE row cache 0.09 GiB, ... - all as asked, the sum 8.09 GiB fits the room" - the row cache's
  0.09 GiB, not the table's 10.73 GiB: the fix. Binary under scratch/review_ple_auto_test (git-ignored).
- `scratch/edit_typecheck.cpp` re-run `-fsyntax-only -std=c++20 -Wall -Wextra -Werror -I engines/qfn/include`:
  **rc 0, zero warnings**.
- `generate.cpp` / `expert_source.cpp` full `-fsyntax-only`: NOT run here - both include `<cuda_runtime.h>`
  (generate.cpp:181, expert_source.cpp:34, verified) and the CUDA/HIP toolkit lives outside the worktree (the
  report's item 1; no CMakeCache and no build dir in the worktree either, verified), which this review's
  inside-the-worktree rule bars reading. Same line the two previous reviews took and the CI holds
  (.github/workflows/tests.yml's "no CUDA/HIP - the CPU blocks only"). Left to the manager, item 1 below.
- No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi, no card touched.

## The manager's list (GPU / card work - left undone here, the report's list carried)

1. The full CUDA and HIP builds of the engine and the binary, and `-fsyntax-only` of generate.cpp /
   expert_source.cpp with the real CUDA toolkit headers (the fix adds one `!ple_table.locked()` to an existing
   bool condition, type-checked against the real declarations - the compile risk is nil, but the full check is
   owed).
2. The LOW-1 window on hardware (ple-auto-oom2's manager list item 4, now fixed): a named
   `--resident-budget-gib` + `--ple-io ram` (or auto -> ram) + mlock OK on a ~23-30 GiB-available box must NO
   LONGER print the over-committed "cut the PLE row cache" line - the plan should read "all as asked" (the
   test pins the plan side; the card run pins the engine's pin-time reading and the `locked()` flag at the plan
   site).
3. The production shape's regression (Paul's `--resident-budget-gib 8` config, or any named tier): the
   host-RAM plan line still prints, and on a box where the table is UNLOCKED (mlock failed) the plan still
   counts the table's bytes (the rc2 shape's accounting, unchanged).
4. `ple_auto_test` in the tests-on tree (ctest), and the auto-ram-vs-auto-direct exactness gate (the same
   tokens in both modes - the mode code is untouched here, listed as before).

## Disposition

The fix is the review's own suggested direction taken minimally and correctly: one flag from the table in one
condition, every other shape byte-identical, the ordering (lock state final before the want, the want before
the pin-time re-read) sound, the predicate's semantics verified at every open/reopen site, the plan line
display-only in every shape. The test pins both shapes of the plan side on the review's window with sound
arithmetic and leaves the step-2 figures untouched; the CHANGELOG line is one, unreleased, header-matched to
int-136. The report is honest about every limit it has (the wiring's non-execution, the ~90 MB locked-shape
over-count, the label misnomer it scoped out, the 1.3.6 section's fold). MERGE.