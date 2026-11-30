# REVIEW-RESULT - PR-eval-2 (diff 5e5ca2ada..020579667, round 2 - re-review after the fix round)

MERGE

## Findings

None blocking. Two record-only notes:

1. NIT (already self-recorded): commit `006ab4b14`'s message still says "2 of 8 hunks / the other 6" for #1307;
   the diff has 6 hunks (2 fail, 4 land). FIX-REPORT.md:81-85 records the slip and history is not rewritten - fine.
2. INFO: FIX-REPORT.md:21's pin-pass anchor "`hy4_model.cu:~4901`" is a dev line number; `patch --dry-run` reports
   the hunk landing at 4942 in the file shifted by hunk 2's +42-line helper. Same place: re-running the patch on a
   scratch copy puts the inserted `HY4_PIN_EXPERTS`/`pin_experts` block at applied :4947-4968 - inside the
   `if (pk.eg.modules > 0)` gate and just before the (applied :4979 = dev :4903) `HY4_EG_POPULATE` getenv.

## The five round-1 findings - all closed, each re-verified at HEAD

1. **Major 1 (#1307 never evaluated) - FIXED, and the row is true.** Re-verified independently: `pr-1307` fetched
   (head `bd01c1ee5`, state.tsv:57 `open`); `scratch/prs/pr1307.diff` is 148 lines over exactly 4 files
   (`CMakeLists.txt`, `hy4_main.cpp`, `hy4_model.cu`, `hy4_model.hpp`) - no test ships; 6 hunks (`grep -c '^@@'` = 6).
   I re-ran the checks myself: `git apply --check` fails exactly the recorded 2
   (`scratch/prs/apply.tsv:56`: `CMakeLists.txt:1009`, `src/hy4/hy4_model.cu:24`), and `patch -p1 --dry-run` on HEAD
   copies in `scratch/tmp/review1307/` lands the other 4 at **hy4_main.cpp:1970, hy4_model.cu:180, the pin pass,
   hy4_model.hpp:29** - every destination the row (REPORT-pr-eval-2.md:101) names. The row's substantive claims
   hold on the applied scratch copy: the pin pass sits **inside `if (pk.eg.modules > 0)`** (gate at dev :4861), the
   engram pin replaces the background populate (`eg_populate = (...) && !o.pin_engram`), opt-in and off by default
   (`hy4_model.hpp`: `bool pin_experts = false` / `pin_engram = false`), `HY4_PIN_REQUIRE=1` present. The row's
   context claims check too: `maya::platform::lock_resident` at `include/maya/platform/memory.hpp:21` +
   `src/platform/memory.cpp`; `maya_core` at `CMakeLists.txt:378` has `src/platform/memory.cpp`, `maya-hy4` at
   :832 does not and links `maya_kernels_cpu`/runtime/blas/Threads, not `maya_core`; body = 81.8+63.4 GB = 145 GB
   pins on a 247 GB host and "i dont think so its working" (pr1307.body.md:5,:9); `docs/SETTINGS.md:1140` RLIMIT_MEMLOCK,
   :1145 locked-mapping NUMA. LATER verdict with a hand-port + host A/B follows from all that.
2. **Minor 2 (the 66 arithmetic) - FIXED.** Title and :5-8 now say 67 with the reason (#1256 closed upstream ⇒
   80-13=67); the only remaining "66" is inside that correction sentence (:6). Artifacts made true: `state.tsv` 80
   rows, `apply.tsv` 79 with #1335 absent (the disclosed, defensible gap), 80 `pr-<n>` refs and 80 `.diff`s, 68
   `.body.md`s with the 12 named rows' bodies confirmed absent. Set equality: table ∪ carried = the 80 open PRs
   exactly (open−report = ∅, report−open = {1256}), 67 unique main-table rows, carried table = 14 PRs in 13 rows,
   no duplicates.
3. **Minor 3 (bare filenames) - FIXED.** `src/core/glm_fast_path.cu:1300` (:60) and `serve/test_inkling2_frontend.py`
   (:63, :164) - both paths exist as cited.
4. **Nit 4 (`git add -f` of the excluded reports) - no change, as agreed.** All four fix commits name their file
   (never `-A`) and say so.
5. **Nit 5 (the `/sys/.../defrag` read) - no change, card-side follow-up.**

## Verified (no finding)

- **Diff scope unchanged in kind**: `git diff --name-only 5e5ca2ada..HEAD` = `REPORT-pr-eval-2.md` + `FIX-REPORT.md`
  only. No code, no tests, `serve/qfn_engine.py` untouched - the brief's feature-OFF / locks / threads / stdout /
  generated-file checks stay vacuously satisfied. Working tree clean.
- **Read-only holds**: `git branch --merged HEAD | grep -cE '(^| )pr-[0-9]+'` = 0 (and the 258 merged local branches
  FIX-REPORT.md:74-76 counts is accurate); `origin/main` untouched, no merges, no GPU/server.
- **No tests run is correct**: the plan names no module; report :32 and FIX-REPORT:3-4 say so; none run here either.
- **Trailer-clean**: no `Co-Authored-By`/`Claude-Session`/`Assisted-by` in any commit message in the range.
- **No secrets, no out-of-repo paths** in the committed text (the `/sys/...` mentions are documentation of a future
  card-side read; the `/tmp/` grep hits are inside the strings `scratch/tmp/...`).
- **Round-1's verified list still stands** - the fix edits touch none of the spot-checked claims (CMakeLists :87-94,
  frontend.py :618-628, ds4_model.cu :6648-6660, hy4_model.cu :8020/:7969/:8301, ik2_main.cu :10101, apply-status
  rows CLEAN/FAIL all re-read unchanged).

**Bottom line**: the FIX-FIRST finding is closed with a #1307 row whose every number, failure and line reference
reproduces under independent re-run, and the count/reporting corrections are true against the recorded trail.
MERGE - the report is now a sound basis for the take-now list; the card A/B follow-ups stay correctly listed.

(Committed with `git add -f`: like the sibling rounds, `info/exclude` ignores REVIEW-RESULT.md.)
