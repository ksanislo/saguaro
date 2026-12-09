# REPORT-ple-locked-double-count: the host-RAM plan's locked-table double count (ple-auto-oom2's review LOW-1)

Base: saguaro/q1-ple-auto-oom2 (f85d416c7, the branch's tip - its review `REVIEW-RESULT.md` is MERGE-WITH-NITS with
the one LOW finding this task fixes; the branch merged into release/1.3.5 as 91a54d5eb). The branch was
fast-forwarded from ec20e9978 onto that base first (the same move ple-auto-oom and ple-auto-oom2's reports record).
Three commits, one per step plus the CHANGELOG, then this report; named paths only, no attribution lines.

## What the review found (LOW-1, recap)

ple-auto-oom2's step 2 (b8fd4cb9e) made FileExpertSource's host-RAM plan (`generate.cpp`'s `ram_others.ple`, fed to
`plan_host_ram` inside `pin_cache_complement`) count the PLE table's own bytes as a want whenever the table is open in
`PleIo::Mmap` - correct and necessary for the UNLOCKED Mmap table (the rc2 shape: mlock failed, no downgrade), whose
file-backed pages are reclaimable so MemAvailable still counts them and the plan must subtract them explicitly. But
the review's LOW-1: a LOCKED table (ram mode mlocks the mapping, `ngram.cpp:410-411`; mlock OK) has its pages
unevictable, so the pin-time reading - `expert_source.cpp:4006`'s `available_memory_bytes`, what
`pin_cache_complement` re-reads - ALREADY excludes them. Counting them again as a want double-counts: on a
~23-30 GiB-available box with a named `--resident-budget-gib` + `--ple-io ram` (or auto -> ram) + mlock OK, the plan
computed an overage of up to the table's bytes and printed an over-committed "cut the PLE row cache: 10.73 -> X GiB"
line on a machine that has room and cuts nothing. Bounded and display-only: the executed tier cut cannot fire on an
unchanged machine (the decision's own guarantee keeps tier + table + K/V + margin under available, so the overage is
at most the table's want, and the plan cuts pinned / conversation / ple before the tier - the ple want absorbs it;
`expert_source.cpp:4030` carries out the tier's cut alone). No OOM risk, no executed behaviour change on an unchanged
machine; the regression is a wrong startup line on the healthy shape.

The review's suggested direction: "pass the table's bytes only when the table is in Mmap mode AND not locked (the
committed bytes are already out of the reading then)". That is what the plan asks for, and what this fix does.

## What changed (per step, per commit)

### The fix (465709543) - `engines/qfn/src/program/generate.cpp`

- The `ram_others.ple` expression (generate.cpp:10251-10254) gains ONE flag from the table - `!ple_table.locked()`
  (`PleTable::locked()`, ngram.hpp:208, ngram.cpp:473: the OS lock's outcome - mlock on POSIX at ngram.cpp:410-411,
  the working-set minimum + VirtualLock on Windows at ngram.cpp:376). The table's bytes are now counted only when the
  table is in Mmap mode AND NOT locked:
  - `ple_table.is_open() && mode() == Mmap && !locked()` -> `rows() * row_bytes()` (the table's own bytes): the
    UNLOCKED Mmap table, the rc2 shape - unchanged from ple-auto-oom2 step 2, where the reading still counts the
    table's reclaimable file-backed pages and the plan must subtract them.
  - else -> `max(o.ple_row_cache, 0) * PLE_ROW_BYTES` (the row cache's want): a LOCKED Mmap table (its bytes already
    out of the reading - the fix), Direct, and closed. A locked table keeps the row cache's want, exactly as the
    pre-step-2 code did in that window (the review: the old code's ~90 MB row-cache want was near-zero there and the
    line was correct).
- The comment block (generate.cpp:10245-10250) records the locked/unlocked distinction and the review's LOW-1.
- `host_ram_plan.hpp` is untouched (the plan's order and arithmetic stand, as the review notes); `expert_source.cpp`,
  `ngram.cpp/hpp` and `ple_auto.hpp` are untouched (the pin reading already excludes mlocked pages - kernel behaviour,
  not code; `locked()` already existed; the decision is unaffected by the lock state).

### The test (a59ba53db) - `engines/qfn/src/core/ple_auto_test.cpp`

- The plan's side gains the LOCKED shape, beside ple-auto-oom2 step 2's pin (which models the UNLOCKED shape -
  available = 20 GiB as if the table were not committed), ple_auto_test.cpp:346-378. Pinned on the review's window:
  the decision saw ~26.7 GiB (the 16 GiB pin-time reading plus the 10.73 GiB IQ4_NL table, inside
  `[tier+table+margin, tier+2*table+margin)` = [22.73, 33.46), the "~23-30 GiB-available box"), ram chosen, mlock OK;
  the pin-time reading is 16 GiB (the table already paid for) beside the 8 GiB named tier.
  - The fixed want (the row cache's 0.09 GiB, NOT the table's 10.73 GiB): the plan FITS - "all as asked, the sum
    8.09 GiB fits the room", no consumer cut, the machine with room stays whole (four checks: `!over`, no cuts,
    `ple.bytes == rowcache`, the line says "all as asked"). The plan line is printed.
  - The double count, pinned as the contrast: the SAME 16 GiB reading with the locked table's bytes counted again is
    over-committed, and the ple want absorbs the overage - the misleading "cut the PLE row cache" line, and the tier
    (context) cut cannot fire on an unchanged machine (two checks).
- The UNLOCKED rc2 shape's step-2 figures are UNCHANGED: the existing plan pin (ple_auto_test.cpp:329-342 - the table
  counted beside the tier, over-committed on a 20 GiB-available host, the PLE cache giving way first, the tier keeping
  its ask) is byte-for-byte the same and still passes. The module's header comment records the addition.
- The module drives the pure pieces (`plan_host_ram` and the decision the engine calls); generate.cpp's main()-level
  wiring (the `locked()` flag at the plan site) is not executable without the model and the card - the review reads it
  against the signature, as it did for step 2. No GPU, no model, no temp file.

### CHANGELOG (966beff95) - `CHANGELOG.md`

- One line under a new `### Saguaro 1.3.6 (unreleased)` section (the plan's 1.3.6), opened above the released
  `### Saguaro 1.3.5 (release candidate rc2, 2026-12-09)` section. This tree's 1.3.5 section is rc2 (released), so the
  post-rc2 fix had no unreleased home; the section header matches the int-136 integration branch's
  (`saguaro/q1-int-136`:22, opened by b35e87eca "the int-136 merges file their lines here"), so the manager folds the
  two 1.3.6 sections at the merge if this lands through int-136. The line: the host-RAM plan counts the PLE table's
  bytes only when the table is NOT locked; the unlocked rc2 shape's accounting unchanged.

## Tests run (CPU only, the plan's module, one at a time; no GPU of any kind)

- `ple_auto_test` (engines/qfn/src/core/ple_auto_test.cpp), built fresh at HEAD with the plan's flags
  `g++ -std=c++20 -Wall -Wextra -Werror -O2 -I engines/qfn/include` (g++ 14.2.0): **zero warnings, rc 0, 56 checks
  passed** (50 standing + 6 new), rc 0. The locked shape's plan line printed: "host RAM plan: 32.00 GiB total, 16.00
  GiB available, 12.00 GiB room ...: the expert tier 8.00 GiB, the PLE row cache 0.09 GiB ... - all as asked, the sum
  8.09 GiB fits the room" (the row cache's 0.09 GiB, not the table's 10.73 GiB - the fix). Binary and output under
  scratch/ (git-ignored).
- `scratch/edit_typecheck.cpp` (git-ignored): the edited `ram_others.ple` expression mirrored verbatim against the
  REAL declarations - `ngram.hpp`'s `PleTable::locked()/mode()/rows()/row_bytes()`, `PleIo`, `PLE_ROW_BYTES`, and
  `host_ram_plan.hpp`'s `Wants` (`o.ple_row_cache` standing in as a local `int64_t`) - compiled
  `-fsyntax-only -std=c++20 -Wall -Wextra -Werror -I engines/qfn/include`: **rc 0, zero warnings**. This type-checks
  the fix's new symbol and the expression's shape without the CUDA toolkit.
- `generate.cpp` and `expert_source.cpp` full `-fsyntax-only`: NOT run here. Both include `<cuda_runtime.h>`
  (generate.cpp:181, expert_source.cpp:34); the only `cuda_runtime.h` files in the worktree are build-specific compat
  shims (HIP/Metal/SYCL) that forward to the CUDA/HIP toolkit, which lives OUTSIDE the worktree (`/usr/local/cuda-13.1`
  per ple-auto-oom2's report; no toolkit is in the worktree - checked: no CMakeCache, no build dir, the CMake
  `hip_compat` include is the HIP build's). This task stays inside the worktree (the CUDA toolkit's headers were not
  read), as ple-auto-oom2's REVIEW-RESULT did for the same reason ("the CUDA toolkit is outside the worktree, this
  review stays inside it") and as the CI does (`.github/workflows/tests.yml`: "no CUDA/HIP - the CPU blocks only"; the
  engine's CUDA build and GPU tests run on the maintainers' cards before a merge). The fix's edit is verified by the
  type-check TU above; the full syntax check of the two files (the unchanged 29k lines and the CUDA-dependent parts)
  is the manager's, item 1 below.
- No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi, no card touched.

## The manager's list (GPU / card work, left undone here)

1. The full CUDA and HIP builds of the engine and the binary, and `-fsyntax-only` of generate.cpp /
   expert_source.cpp with the real CUDA toolkit headers (only the type-check TU was run here; the toolkit is outside
   the worktree). The fix adds one `!ple_table.locked()` to an existing bool condition - type-checked against the real
   declarations - so the compile risk is nil, but the full check is owed.
2. The review's LOW-1 window on hardware (ple-auto-oom2's manager list item 4, now fixed): a named
   `--resident-budget-gib` + `--ple-io ram` (or auto -> ram) + mlock OK on a ~23-30 GiB-available box must NO LONGER
   print the over-committed "cut the PLE row cache" line - the plan should read "all as asked" (the locked table's
   bytes are out of the reading and not counted again). The test pins the plan side; the card run pins the engine's
   pin-time reading and the `locked()` flag at the plan site.
3. The production shape's regression (Paul's `--resident-budget-gib 8` config, or any named tier): the host-RAM plan
   line still prints, and on a box where the table is UNLOCKED (mlock failed) the plan still counts the table's bytes
   (the rc2 shape's accounting, unchanged).
4. `ple_auto_test` in the tests-on tree (ctest), and the auto-ram-vs-auto-direct exactness gate (the same tokens in
   both modes - the mode code is untouched here, listed as before).

## Open questions

1. **The plan line's "PLE row cache" label in the UNLOCKED Mmap shape (the review's INFO-3) is left as it is.**
   `host_ram_plan.hpp`'s line and cut entries say "the PLE row cache" (host_ram_plan.hpp:101, 125, 136) where the want
   is the table's bytes in the unlocked Mmap (rc2) shape - a cosmetic misnomer the review suggested folding into "a
   LOW-1 follow-up if one is made". This task IS that follow-up, but its plan scoped the fix to the COUNTING (the
   double count), not the printed label, and `host_ram_plan.hpp` takes numbers, not the table's mode - a correct label
   would need a mode-aware or generic wording (e.g. "the PLE cache"), a user-visible change to the start line the plan
   did not sanction. Flagged, not done; the locked shape's want is the row cache's, so the label is accurate there.
2. **The locked table's want is the row cache's formula even though Mmap mode carries no row cache.** A locked Mmap
   table keeps `max(o.ple_row_cache, 0) * PLE_ROW_BYTES` (~90 MB at the default) as its want, although
   `row_cache_rows()` is 0 in Mmap mode (ngram.hpp:212-214) - so the want slightly over-counts (~90 MB) the locked
   shape's true additional RAM (zero: the table is paid for, there is no cache). This is exactly the pre-step-2
   behaviour the review found correct in that window ("its ~90 MB row-cache want was near-zero and the table was
   already paid for"), and it is conservative (it can only push the plan toward a cut, never away); counting 0 instead
   would be the other reading of the review's "subtract the locked table's bytes" alternative. The fix takes the
   review's first suggested direction (the condition gains the flag; the else branch stands), which is the minimal
   change and keeps Direct / locked / closed on one formula. Noted; the ~90 MB is absorbed by the plan's margin.
3. **The 1.3.6 CHANGELOG section is opened here** (this tree's 1.3.5 is the released rc2, so the post-rc2 fix had no
   unreleased home). If this lands through int-136, the manager folds the two `### Saguaro 1.3.6 (unreleased)` sections
   (this branch's and `saguaro/q1-int-136`:22's) into one at the merge.

## Hygiene

Three commits, each naming only its paths (generate.cpp; ple_auto_test.cpp; CHANGELOG.md); no `git add -A`; no
Co-Authored-By / Claude-Session / Assisted-by lines. PLAN-ple-locked-double-count.md stays uncommitted (the shared
exclude names it, `git check-ignore -v --no-index` queried through git, the file never read directly - the house way);
this report is force-added past the shared exclude that names REPORT-*.md (the house way, same query). scratch/ holds
every temp file (the type-check TU and the test binary + its output - all git-ignored, `.gitignore`:22). Relative paths
only for everything read, listed or written; nothing outside the worktree touched (the CUDA/HIP toolkit's headers were
NOT read - the full syntax check is left to the manager, item 1). No GPU, no engine, no nvidia-smi. serve/qfn_engine.py
and serve/server.py untouched (the generator rule is moot in this tree: the file is its own source; no server change,
so no regeneration). The test file's missing trailing newline is pre-existing (the build is clean with -Werror
regardless); the fix's edit did not touch it.