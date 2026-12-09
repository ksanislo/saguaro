# REVIEW-RESULT ple-auto-oom: MERGE

MERGE - the 1.3.5 release blocker's fix is correct, plan-complete and clean. Reviewed `git diff ec20e9978..HEAD` per
REVIEW-BRIEF.md; as with the house's earlier rounds on this range, the first 339 commits are the branch's
fast-forward onto the plan's base b6d39b486 (ec20e9978 is an ancestor of b6d39b486, verified) - already-merged
history, other authors' work, not this task's. The reviewed work is the six commits b6d39b486..HEAD: the coder's
five (d3ad433d8 the decision counts the auto tier, da33f6dcf the mlock downgrade, 7b51ce1c2 the clamp's one
definition, ad7b655a5 the CPU test, 598f4fcb5 the CHANGELOG) + the report (4a0ff1bf6); 6 files, +338/-28.
Read-only per the brief; this file the one write. No GPU run, no engine run, no nvidia-smi.

## Findings by severity

No correctness bug, no blocking finding. Two INFOs (nothing owed):

- INFO-1 (the counted tier figure vs the whole-complement shape): the decision counts
  `clamp_resident_budget(kResidentWhatFits, ...)` - the what-fits figure (generate.cpp:7201-7203). But the tier's
  auto sizing has TWO shapes: with `o.resident_budget == 0` the first `pin_cache_complement` call (generate.cpp:10237)
  takes the unbudgeted path - `budget_bytes == 0` skips the clamp block (expert_source.cpp:4004) and the safety
  check at expert_source.cpp:4112-4140 pins the WHOLE complement when `bytes <= available - headroom` (no 256 MiB
  margin subtracted); only when that fails does the soft fallback (:10241-10245, `o.resident_soft`) run the
  what-fits clamp. So on a box where the whole complement fits, the tier takes `bytes`, which can exceed the
  counted figure by up to the clamp's 256 MiB (plus any read drift between the decision and the pin). The
  undercount is bounded by 256 MiB against the plan's 4 GiB margin (ple_auto.hpp:61, host_ram_plan.hpp:31) with
  the downgrade (generate.cpp:7243-7277) as the backstop - safe, but the report's "the counted figure is the most
  the auto tier can take - conservative by design" (REPORT:48-50) is exact for the what-fits shape and not
  strictly so for the whole-complement shape. Not owed: the direction, the bound and the backstop all hold; a
  note in the report's open question 1 would close it.
- INFO-2 (the downgrade at `left == 0`): if the post-lock read succeeds with `left == 0` exactly, `decide(pf)`
  takes the unknown-facts arm (ple_auto.hpp:62-66): still `direct` (safe), but `row_cache` is
  `kDefaultRowCacheRows` (1,048,576 rows, ~72 MiB at 72 B) instead of the direct arm's floor (65,536), and the
  printed reason says "the free RAM ... could not be read" where the real state is "read as nothing". The normal
  under-margin case (`0 < left < 4 GiB`) gets room 0 -> the floor (ple_auto.hpp:84-86) and the accurate reason.
  A successful read returning exactly 0 is near-unreachable; not owed.

Everything the plan asked for is in and correct - see the verification below. The report's disclosures
(open questions 1-4) are accurate; its citations resolve (checked: generate.cpp:7189-7204/:7216/:7243-7277,
expert_source.hpp:101-113, expert_source.cpp:108-110/:3998/:4034, host_ram_plan.hpp:31, ple_auto_test.cpp:173-238,
CHANGELOG.md:38, gguf_reader.hpp:442 - the file sits at engines/qfn/include/strata/artifact/gguf_reader.hpp:442,
the MAP_PRIVATE mapping as claimed). The report's "the same host_available_memory reading" claim for the tier
holds: FileExpertSource's `available_memory_bytes` is a thin wrapper over `detail::host_available_memory`
(expert_source.cpp:496-503), the same function and the same headroom (`o.resident_headroom`, passed to
`pin_cache_complement` at generate.cpp:10237/10244) the decision's count uses.

## The brief's checks, with file:line

1. **Correctness.** Step 1: `pf.tier == 0` iff no `--resident-budget-gib` (the flag requires N > 0 at parse,
   generate.cpp:3604-3606, and is the only writer of `o.resident_budget`); all three resident flag shapes set
   `o.resident_cpu_experts` (:3594 `--resident-cpu-experts`, :3596 `--resident-experts`, :3609
   `--resident-budget-gib` - the report's claim, verified), and `--resident-cpu-experts` without `--mmap-experts`
   + profile is refused at :3893-3896, so the condition at :7201 covers exactly the tier-on-auto shape. The count
   calls the tier's own clamp with the tier's own sentinel (`kResidentWhatFits = ~0ull`, expert_source.hpp:777)
   and the tier's own headroom - one plan covers both, the plan's first option. The ordering holds: the decision
   block is at :7179-7280, the tier pins itself at :10237/:10244 - after. On the evidence's shape the count is
   19.96 - 4 - 0.25 = 15.71 GiB, the room falls under the 4 GiB margin, the table is `direct` (the test pins the
   rounded shape: 15.75, room 0, direct, floor cache - run and verified below). Step 2: the downgrade fires only
   at `ch.ram && !ple_table.locked()` inside the `o.ple_io == "auto"` gate (:7179) - an explicit `--ple-io` never
   reaches it, as claimed; under auto the provisional open is Direct (:4971-4972), so `ch.ram` implies the
   locked reopen ran and `locked()` reflects the new open. `left < kReserveBytes` implies `need = tier + kv +
   margin > left` implies `room = 0` (ple_auto.hpp:70-72) implies non-ram - the comment "no room under the
   margin: direct" (:7257) is a guarantee, not an assumption. `down_cache` honours a hand-set `--ple-row-cache`
   exactly as `want_cache` does (:7208-7209 vs :7258-7259); the reopen's failure path returns 1 like the choice's
   (:7263-7266). The `rebuild` lambda (:7216-7231) is equivalent to the old inline options block line for line
   (mode, lock, max_inflight, cache_rows, io_thread, the two keepalive env reads, the keepalive zeroing - same
   order, same defaults, same `std::clamp` bounds), so the choice's reopen behaviour is unchanged. Step 3: the
   clamp body moved verbatim (min/room/requested-check/256 MiB margin - compared against the removed .cpp
   definition), same namespace (`strata::core::detail` both before - the .cpp's detail block at :89-334 - and
   after: the header's detail block :61-190 holds the inline at :107), ONE definition remains (grep: the header
   inline only; the .cpp carries a breadcrumb at :108-110), `<algorithm>` for `std::min` is already in the header
   (:33), and `file_expert_source_test.cpp:546`'s `using strata::core::detail::clamp_resident_budget` still
   resolves (the module syntax-checked clean by the coder; not plan-named, not re-run here).
2. **Feature OFF unchanged (byte-identical paths).** The whole decision/reopen/downgrade block is gated by
   `o.ple_io == "auto"` (:7179): an explicit `--ple-io direct/mmap/ram` skips all of it. Within auto: a named
   budget keeps `pf.tier = o.resident_budget > 0` and skips the new count (:7201); the arena shape (no resident
   flag) keeps `pf.tier = 0` as before (`o.resident_cpu_experts` false); an unreadable RAM keeps
   `pf.available = 0` and the unknown-direct as before (`hm_ok` false at :7184/:7201). No new env read anywhere
   (the downgrade's reopen reuses the same two keepalive reads through `rebuild`), so `test_repeatable_switches`'
   classification stands (the report's claim; the greps confirm nothing else reads a new switch). The changed
   decision line's content (the tier's size, now non-zero under auto-tier) is parsed by no tool/serve test -
   grep over tools/ and serve/ for the line's phrases ("room are left", "expert tier", "downgraded to direct")
   comes back empty of parsers (test_setup_qfn.py:3131-3141's "expert tier" is setup's own warning text).
3. **Locks, threads, stdout.** No lock added, acquired or nested (the clamp is a pure function; no mutex in any
   changed line). The two new/changed stderr lines print in main's init before any engine thread exists (the PLE
   block :7179-7280 runs long before the tier pin at :10237 and the serve threads) - single-threaded, no
   interleaving; the downgrade adds at most one line after the reopen's "locked in RAM / loaded (not locked)"
   line, which now reads as the story it is (chose ram, could not lock, downgraded).
4. **The generated file.** serve/qfn_engine.py: zero diff (not among the six files); this tree has no generator
   (tools/saguaro/extract_qfn_engine.py does not exist - checked) and the file's own header says "This file is
   the source: edit it directly" (serve/qfn_engine.py:3) - nothing owed to an extractor, as the report states.
5. **Tests that really exercise the change.** ple_auto_test (the plan's module) drives `pa::decide` with the
   tier figure computed by the SAME header-inline clamp the engine's decision calls (ple_auto_test.cpp:183-187,
   `kResidentWhatFits` from the real declaration) - not a copy of the rule. The four new shapes are the plan's
   asks: the fake 31 GiB host with the stock knobs chooses direct with the decision PRINTED carrying the tier's
   size ("less the 15.75 GiB expert tier") and the line checked to carry it (:196-198); a named 2 GiB tier keeps
   ram (:200-204); a 251 GiB host still chooses ram - no tier and a named 71 GiB (:205-219); the conservative
   consequence (tier on auto counts its what-fits size even on a big host) is pinned (:220-228). I rebuilt it
   from the committed tree (g++ 14.2.0, -std=c++20 -Wall -Wextra -Werror -O2, -I engines/qfn/include - the CMake
   target's exact include, engines/qfn/CMakeLists.txt:228-230): zero warnings; ran: **32 checks passed**, rc 0,
   the four decisions printed with figures matching the report exactly (scratch/review-pao/ple_auto_test.out).
   The engine's own half (the facts read, the close/reopen, the downgrade's re-read) needs the model and the card
   - correctly deferred, and the report's manager list is the right one (below).
6. **No paths outside the repo, no secrets.** No added line references a path outside the worktree or a secret;
   the plan's evidence files (paul-server.log, paul-beta-config.json) are not in the worktree and were not read
   by the coder either (REPORT open question 2 - disclosed, accurate).
7. **Hygiene.** Six commits, single author (Ken Sanislo), zero attribution trailers (grep over every commit's
   full message: clean), each commit touches only the files it names (verified per commit --stat; no `git add -A`
   artefact), the PLAN left uncommitted (untracked; the shared exclude names it at :886 - verified), the REPORT
   tracked force-added past the shared exclude that names REPORT-*.md at :887 (verified; the house way, disclosed
   in the report), worktree clean at review start, scratch/ gitignored. The test file's missing trailing newline
   is pre-existing (the base's last bytes are `0;}` with no newline - not introduced by ad7b655a5).

## Tests run (CPU-only, one at a time) and results

- ple_auto_test - the plan's one module, and the only one run: rebuilt fresh from the committed tree as above,
  zero warnings; run under nice -n 19: 32 checks passed, rc 0 (scratch/review-pao/). The four new decisions
  printed match the report's figures (31 GiB stock knobs -> direct, "less the 15.75 GiB expert tier"; 31 GiB with
  a 2 GiB tier -> ram; 251 GiB no tier -> ram; 251 GiB tier auto -> direct, the 245.75 GiB tier named).
- Not run: the coder's own syntax checks are cited from the report (generate.cpp / expert_source.cpp /
  file_expert_source_test.cpp -fsyntax-only, rc 0); I did not repeat them (no CUDA toolkit inside the worktree to
  check against, and the brief limits me to the plan-named module). The tools/ and serve/ suites: nothing they
  read changed (check 2's greps); not run, as the report discloses.

## GPU / card checks left to the manager (none run here - no GPU, no engine, no nvidia-smi)

The report's list, verified sensible and carried:
1. The plan's card check: the release gate's served smoke on Paul (the stock beta config must now start - expect
   the decision line to name the auto tier's size and choose `direct` on the 31 GB box, the engine serving, no
   OOM) plus the mangonel/mortar smoke.
2. The CUDA and HIP builds of saguaro-qfn at this tree (generate.cpp and expert_source.cpp were syntax-checked
   with headers, never compiled into a binary here); the engine binary itself.
3. The mlock-downgrade path on a card box (lowmem-sim / an RLIMIT_MEMLOCK-capped start): expect "PLE table loaded
   (not locked)", then under the margin the downgrade line and a direct read; over the margin, the table left
   unlocked and reclaimable, no line.
4. ple_auto_test and the other C++ unit modules in the card build's tests-on tree.
5. The exactness gate the feature owes: the same tokens auto-ram vs auto-direct on a box that can run both.

## Open questions dispositioned

1. The what-fits count's conservatism (REPORT open question 1): agreed as designed - the complement's bytes are
   unknown at the decision, `--ple-io ram` or a named tier are the ways to ask for the table in RAM beside an
   auto tier, and the test pins the consequence. INFO-1 above adds the one shape where the count can undercount
   (by <= 256 MiB) without changing the verdict.
2. The evidence files not in the worktree: agreed - the fix was verified against the code's mechanism and the
   plan's quoted figures; the Paul served smoke (manager item 1) is the confirmation.
3. The downgrade's single post-lock reading: agreed - a second reading at the pin would be a new design; the
   tier's own what-fits re-read and the pressure ladder are the backstops.
4. The arena shape counting no tier: agreed as out of scope - the plan's evidence names FileExpertSource's RAM
   plan; noted for a future box.

Nothing edited but this file. Force-added past the shared info/exclude that names REVIEW-RESULT.md (the house
way, as every prior round's review here), named-path commit of this file only, no attribution lines.