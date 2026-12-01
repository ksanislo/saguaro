# REVIEW-RESULT - C4: CHANGELOG 1.2.5 draft refreshed with dev's merges since c3

MERGE-WITH-NITS

Reviewed `git diff 81066f3b..HEAD` (two commits: 9874bbfdc CHANGELOG, 80b4f013a REPORT):
CHANGELOG.md 39 insertions / 0 deletions, REPORT-c4-changelog-refresh.md 97 added lines, nothing else.
The diff is prose only - no code, no `serve/qfn_engine.py`, no docs - so the code-side checks
(OFF-path byte-identity, lock nesting, threads, stdout interleaving, generated-file-only-via-generator)
are N/A to the diff itself; the prose's claims about those changes were checked against the merges.
The plan names no test module, so none was run (matches the report).

## High / Medium

None. Every added line traced to its merge message and, where present in history, the branch REPORT
(read from each merge's second parent); every number matched:

- p125z2 (3af39f49d): 181K-token fault 11-29, per-pool writer/give-back gating, moved base dropped +
  recaptured, silent 512-entry ring printed only on FATAL or SIGUSR1, "a run with no fault prints nothing
  new" verbatim from the branch report -> CHANGELOG.md:41-47.
- mp2 (48a1293b0): one warning, one-at-a-time, `--parallel` out of Metal configs; "dying at the first
  request" backed by the branch report (`_Exit(86)` in the first B4 stub, crash-looping) -> CHANGELOG.md:114-117.
- d1 (e4bd70e19): choice-not-recommendation, setup/Models/docs wording, RX 9070 XT Maya-S IQ2_S
  17.3 / 445; `QFN_METAL_CONTEXTS` untouched (saguaro.py:8787) -> CHANGELOG.md:157-159.
- a2 (91569c168): DS4 160 / 619 / 1097 at 2K/8K/32K (was 118/210/200), answers 14-31, `--ssd-cache auto`
  on AMD Linux and the "read around the page cache / off where every expert fits in RAM" parenthetical is
  the code's own comment (saguaro.py:7060-7064) -> CHANGELOG.md:174-177; MM3 69 / 118 (was 45 / 45),
  5.5 (was ~4.1), headroom / pool-registered / unbuffered-and-evicted (the O_DIRECT + evict-lane fixes)
  -> CHANGELOG.md:191-194. NVIDIA unchanged said both times, as the merge says.
- s7 (6f6026c78): pooled background park up to 32 GB / under half free RAM / touched once at open, log
  names every park's path, inline fallback, 14.5 s -> 7.5 s worst pause at 100K, 100033 tokens reused
  (all in the merge message; card numbers only there, not in the branch report - consistent) ->
  CHANGELOG.md:185-190.
- w1 (d53055f4f): `/v1/models` wake, llama-swap's own list, load/timer gating -> CHANGELOG.md:262-265.
- b1 (81066f3b4): other commit's engine built where it lives with this build's settings, one command
  builder, "-25.9 % decode" matches REPORT-b1 line 37 -> CHANGELOG.md:266-269.
- docs (6118d904e): 21.1 / 382 DS4 and 7.7 / 191 MM3 on 4 x T4, 25.6 / 721 on 2 x T4, 20.6 / 725 on
  one T4 - each cell present in that commit's docs/SPEEDS.md and docs/BENCHMARKS.md; "clocks locked as
  served" from the commit message; the commit's mangonel/machine naming and its Inkling 72.6 / 1453
  re-check (not in the landed tables) both correctly kept out -> CHANGELOG.md:281-283.

Coverage is exact: `git log --merges 15a262bc..HEAD` on the dev line yields exactly the 11 merges of
ref/merges-since-c3.txt, all ancestors of HEAD; 7 + the docs commit are covered, the 4 skipped are
correctly skipped and justified - t4b (b1c13472d, tools/card_tests only), t5 (50582ac95, test file only),
mp3 (eb73fc5e3, .github/workflows/macos.yml only), g13 (a3ac6bf39, test + METAL.md + a comment-only
saguaro.py hunk; the menu list is unchanged). The plan's guards verified already-present and untouched:
P40 sm_61 twins (CHANGELOG.md:120-124), Maya v1.1.79-84 intake (:271-275) and base line (:24), and the
saguaro-top item as the `monitor` bullets (:236-261) after s6's rename (fab4eee60) - no "saguaro top"
text anywhere. All 7 hunks land inside the 1.2.5 draft; 1.2.4 (CHANGELOG.md:307) and below untouched;
no mangonel/mortar or machine names in the new text; no absolute paths, no secrets; no Co-Authored-By /
Claude-Session / Assisted-by lines in either commit; every new line within the house wrap.

## Low

1. CHANGELOG.md:45 - "If a fatal fault does land, the engine restarts leaving a dump ...": the restart
   after a fatal fault is pre-existing serve-host behaviour (serve/server.py:1963 `restart()`; the rule is
   already in the pre-p125z2 comment at engines/qfn/include/strata/core/device_error.hpp:50, and the merge
   touches engines/qfn/** only). p125z2 adds only the ring dump (device_error.hpp:65-72). The sentence is
   true as written about today's behaviour and mirrors the plan's own highlight, but reads as if both
   halves are new; "leaves a ring dump in the log" alone would be tighter.
2. CHANGELOG.md:44-45 - "an ordinary grow or trim no longer stops the engine": true for routine bumps
   ("no exit on a routine bump"), but p125z2's review #13 (a9af96547, "Left open") records a *refused*
   grow still dying at the verify/drafter grow-first sites (branch verify.cpp:3125-3158, mtp.cpp:1655-1665).
   "ordinary" is load-bearing here; acceptable for release notes, worth knowing if the wording is revisited.
3. REPORT-c4-changelog-refresh.md:11 (and commit 9874bbfdc's message) - "8 new bullets" undercounts: the
   change adds 9 (CHANGELOG.md:41, 114, 157, 174, 185, 191, 262, 266, 281) - the report itself counts
   a2's two halves as two bullets (lines 23-30). Report/commit prose only; CHANGELOG.md unaffected.

## Info

- CHANGELOG.md:46 "a dump of its silent 512-entry ring": the ring is 512 static slots; the dump prints
  the last 64 on FATAL and the last 128 on SIGUSR1 (branch REPORT-p125z2 lines 59-66) - shorthand the
  merge message itself uses ("a silent 512-entry ring printed only on FATAL or SIGUSR1").
- The report's open questions check out: the "restore-side race" known issue (CHANGELOG.md:302) was
  correctly left (p125z2 touched conversation_snapshot.cpp but never claims the item closed, and the plan
  says do not touch other sections); the "about 9%" at :273 is c2's pre-existing text, not this diff; the
  g13 skip matches the plan's highlight list.
- The report's verification numbers are exact: hunk starts at new lines 41, 114, 157, 174, 185, 262, 281;
  `git diff --numstat` 39/0 + 97/0; scratch/ interim material stays uncommitted (working tree clean).

Files reviewed: CHANGELOG.md, REPORT-c4-changelog-refresh.md, ref/merges-since-c3.txt, merge commits
3af39f49d / 48a1293b0 / e4bd70e19 / 91569c168 / 6f6026c78 / d53055f4f / 81066f3b4 / eb73fc5e3 /
a3ac6bf39 / b1c13472d / 50582ac95 / 6118d904e and their second-parent branch REPORTs,
saguaro.py:7055-7064 and :8787, serve/server.py:1963-1992. Writes REVIEW-RESULT.md only.
