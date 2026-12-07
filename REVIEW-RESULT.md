# REVIEW-RESULT-bs1p5-suffix-drafter

Verdict: **MERGE-WITH-NITS** - no correctness bugs found; the port is faithful to the three basalt commits it
names, the growing-table adaptation is sound, the plan's test module passes, and the feature-off paths are
untouched. Three nits and two observations below; none blocks the merge.

Reviewed: `git diff 0c4602e872a2b4e86fc0faba7f5ae5af103576f6..HEAD` (3 commits: 6eeda7418, a740f0321, 87f4bb919;
NOTICE.md, include/maya/spec/suffix_drafter.hpp, src/spec/suffix_drafter.cpp, src/spec/suffix_drafter_test.cpp,
REPORT-bs1p5-suffix-drafter.md) against PLAN-bs1p5-suffix-drafter.md and REPORT-bs1p5-suffix-drafter.md.

## Findings

### Nits (fix in a follow-up, no re-card needed)

1. **Trailing newlines dropped.** include/maya/spec/suffix_drafter.hpp:71 and src/spec/suffix_drafter.cpp:157 now
   end without a newline (`\ No newline at end of file` in the diff; the base files ended with one - verified with
   `git show 0c4602e87...:include/maya/spec/suffix_drafter.hpp | tail -c`). Off repo convention and POSIX text
   practice; harmless to the compiler. Restore the newline in both files.
2. **Attribution could name the third commit's author.** NOTICE.md:17-20 credits all three basalt commits to
   "Jesús Gulfo" - correct as the MIT copyright holder (scratch/basalt/LICENSE: "Copyright (c) 2026 Jesús Gulfo"),
   and the three commit ids are cited, so authorship is traceable. But f790236b - the `sync()` + ctor-clamp code
   ported at src/spec/suffix_drafter.cpp:20 and :40-49 - is authored by Llr <larryllr@163.com> (basalt PR #715;
   see the header of scratch/f790236b.diff). The plan says "keep its attribution in NOTICE.md / the commit body";
   naming Llr for that commit beside the licence would be more complete. Not a licence violation - the MIT notice
   is preserved - hence a nit.
3. **Test gap: reset() after grow().** src/spec/suffix_drafter_test.cpp:135-147 exercises grow() (150K-token
   history) but never resets afterwards, so grow()'s `dirty_.clear()` + re-flag replay
   (src/spec/suffix_drafter.cpp:97-107) is the only dirty_-path coverage besides the small 40-token reset test
   (src/spec/suffix_drafter_test.cpp:122-134), which never grows. A regression in the re-flag (e.g. grow() forgetting
   to clear stale indices) would pass the suite. Correct by construction today - every insert flags dirty_
   (src/spec/suffix_drafter.cpp:72), grow() clears and re-flags - but one "grow then reset then propose" block would
   pin it. (Sync's incremental path never triggering a grow is the same shape of gap; lower value.)

### Observations (no action required)

4. **Idle allocation doubles with lookup off on ik2 only.** src/ik2/ik2_main.cu:15707's
   `static maya::spec::SuffixDrafter lk;` is constructed on first pass of the serve loop regardless of `g_lookup`,
   and the port doubles its eager allocation from 2 MB to 4 MB (two 65536-slot tables of 32-byte Slots;
   src/spec/suffix_drafter.cpp:23-25). ds4 (src/ds4/ds4_main.cpp:5217-5218) and mm3 (src/mm3/mm3_main.cpp:940-944)
   construct the drafter only when lookup is on, so their feature-off paths are byte-identical. No behaviour change;
   the report's memory note (REPORT-bs1p5-suffix-drafter.md:123-126) covers the at-ceiling numbers, which I
   re-derived: sizeof(Slot)=32, cap < 4xcapacity_tokens, so <256 B/token (hpp:10) and ~67.1 MB at the default
   1<<19 cap.
5. **The ctor-clamp fix is a no-op for every current consumer.** All engines pass max_match 64 or 32 (>= 3), so
   `max_match_(std::max(min_match_, max_match))` (src/spec/suffix_drafter.cpp:20) changes nothing for them; it only
   repairs the `min_match < 3 && max_match < 3` case, which the new test covers
   (src/spec/suffix_drafter_test.cpp:194-201). Member-init order is safe (min_match_ declared first, hpp:59).

## What I verified (and how)

- **Port fidelity.** Compared the port against the three upstream commits kept under scratch/ (read-only clone
  scratch/basalt at c12e85b5, per the plan): `long_key_at` (cpp:56-60), the two-slot propose with the long slot
  first and strict `>` keeping it on ties (cpp:135-148), the dirty reset (cpp:31-38, :72), `sync()` verbatim
  (cpp:40-49), the ctor fix (cpp:20), and the four new test blocks - all match basalt 97bf1f16 / d7558e4e /
  f790236b modulo namespace and this tree's growing tables. Basalt's serve-side wiring of sync() (f790236b's other
  hunks) and the later WAYS/propose_after/kFirstCap changes are correctly left out, as the report says
  (REPORT:44-47); the engines' reset()+append() sites the report cites are unchanged and real (ds4
  src/ds4/ds4_main.cpp:431-433, mm3 src/mm3/mm3_main.cpp:1219-1220, ik2 src/ik2/ik2_main.cu:15927-15928).
- **Growing-table adaptation is correct.** grow() doubles both tables to the same cap, replays the whole history
  (end >= 2 trigram, end >= 7 long - the same guards append uses, cpp:103, :119), re-flags dirty_, and resets both
  fill counts (cpp:89-108); the doubling trigger watches both fill counts (cpp:123); `push()` is null-safe and
  find_slot's table-full nullptr is handled in append/grow/propose (cpp:81, :140). The dirty-flag encoding cannot
  collide: slot indices are < cap_ (<= 2^20 at the default cap) and kLongBit is bit 31 (hpp:61); reset()'s decode
  `(d & kLongBit ? long_ : table_)[d & ~kLongBit]` (cpp:33) matches. long_key_at is only called with end >= 7
  (propose guards n >= LONG_ORDER, cpp:135). Replay-in-order leaves every key its WAYS most recent positions, so
  the header's equivalence claim (hpp:13-14) holds.
- **Tests really exercise the change.** I traced each new block by hand: the "old source behind a common trigram"
  block (test:106-121) works because the trigram slot's WAYS=4 positions are evicted by the 8 rounds, so only the
  8-gram table finds the source (match 12, out 1012..1015); the reset block (test:122-134) shows the dirty reset
  forgets the pre-reset history; the sync block (test:156-193) covers incremental/identical/divergent/shrink/empty
  including the nullptr case; the ctor block (test:194-201) the clamp. The --simulate mode is unchanged.
- **Ran the plan's test module (the only one named), CPU-only.** Fresh configure+build into a NEW dir
  (scratch/review-bs1p5-build; -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF -DMAYA_ENABLE_CUDA=OFF
  -DMAYA_ENABLE_HIP=OFF -DCMAKE_BUILD_TYPE=Release, nice -n 19): zero warnings; `ctest -R '^suffix_drafter_test$'`
  -> 1/1 Test #58 Passed 0.14 s; direct run prints "suffix_drafter unit tests: OK", exit 0. This reproduces the
  report's result (REPORT:62-72) independently. No other test module references the drafter (controller_test /
  draft_policy_test / draft_cost_test link maya_spec but grep clean for SuffixDrafter), so nothing else to run.
- **Feature OFF unchanged.** Every engine gates drafter construction behind its lookup flag (ds4 suffix_draft > 0,
  mm3 per-request lookup/suffix_draft, ik2 g_lookup for use), so with the feature off no code path touches the
  class; the public API is additive (only sync(), hpp:35), all consumers compile unchanged; the sole feature-off
  effect is observation 4's idle 4 MB on ik2.
- **Locks/threads/stdout.** No locks, threads or I/O introduced; no nested-acquire surface; the test prints one
  line at the end (no interleaving).
- **Generated files / repo hygiene.** serve/qfn_engine.py and engines/qfn/** are untouched (the diff touches only
  the five files above), so the "generated file only via source + generator" rule is not engaged - note
  tools/saguaro/extract_qfn_engine.py does not exist in this tree at all. No absolute paths or secrets in the
  diff; the only URLs are the attribution links. scratch/ (basalt clone, diffs, builds) is gitignored
  (.gitignore:22) and untracked; `git status` is clean; the base commit is an ancestor of HEAD.
- **Commit hygiene.** One commit per step, attribution in the commit bodies as the plan directs, and no
  Co-Authored-By / Claude / Assisted-by trailers (grep over the three bodies is clean).
- **The report's open questions stand as written.** REPORT-bs1.md is genuinely outside the worktree and no copy
  exists in it or its history (I globbed the tree too), so the acceptance note derived from the plan's own line +
  basalt's commit messages is the best available here; the manager should reconcile it against the bs1 intake row
  when convenient. The engines' sync() wiring sites and engines/qfn's own strata copy (which already carries
  propose_after) are correctly out of this plan's scope.

## GPU tests left to the manager (none run here - this review is CPU-only by rule)

As listed in the report (REPORT:98-106), plus my confirmation that the header change is additive:

- The card A/B on the drafting engines carrying this drafter: ik2's CUDA prompt lookup, the Metal engine's
  (src/ik2/metal - it compiles src/spec/suffix_drafter.cpp directly, src/ik2/metal/CMakeLists.txt:35), mm3's solo
  path, ds4's lookup beside DSpark. Arms per the report's three acceptance rows (answer identity; tokens-per-window
  on quoting-heavy work rises or holds; --simulate offline gate first).
- A card smoke of each engine after the rebuild (ik2_main.cu, mm3_main.cpp, ds4_main.cpp, the Metal spec header -
  all recompile against the changed header; no API break expected).
- `suffix_drafter_test --simulate` on the box's corpora (CPU-only; the manager's call where and on what text).
- The Mac/Metal build of src/ik2/metal (not this box's platform).