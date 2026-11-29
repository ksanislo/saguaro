# C1 review (local agent, read-only): MERGE-WITH-NITS

Reviewed `git diff 753a47195..HEAD` (2 commits, 2 files, +199: `CHANGELOG.md` +118,
`REPORT-c1-changelog-125.md` +81) against `PLAN-c1-changelog-125.md` and
`REPORT-c1-changelog-125.md`. The diff is docs-only exactly as the plan scopes it: no code, no builds, no
servers, `serve/qfn_engine.py` untouched (nothing for the extractor to run), no absolute paths outside the
repo and no secrets in the added lines. The OFF-path / lock / thread / stdout / nested-acquire checks are
invariant here - no executable line is touched. The plan names no test module and the report ran none; nothing
was owed and nothing was run here either.

Verified before the findings: section placement (top of the Saguaro part, `CHANGELOG.md:22` above
`### Saguaro 1.2.4` at :137) and heading text as the plan words it; the "Coming in 1.2.5 (in progress)" note
left out; no internal task names anywhere in the new text (grep of :22-136); exactly one answer-changing
marker (:35-36) and the intro sentence saying so (:24-25); all five 1.2.4 known issues classified fixed-vs-open
(:120-136 vs the 1.2.4 list); 1.2.4's style (groups, bold leads, user-facing, numbers) followed. The report's
17 covered merges equal `git rev-list --count v1.2.4..753a47195 --first-parent` = 17, and its exclusions check
out: P124v2/P125l are ancestors of v1.2.4 (no new entry - right), P125r is not in HEAD (no entry - right),
s-refusal-words is a constant extraction with byte-identical strings
(engines/qfn/include/strata/core/read_backing.hpp `kRefusal*`, entry-free - right), s-reload-wording and
3774fdfab are log/test lines (entry-free - right). Every figure I could trace, traced: 35/31/48 tokens,
9.9->6.3 / 18->14 GB / 21K, act ~2.5 vs ~5.7 GB and the "unreadable"-file keep in 466962d1b's message;
64 KiB / 8 GiB and `LimitMEMLOCK=infinity` in the P125Q report (35d8bc8ae^2); ~16 s, the half-read cells
persisted as complete, the 60 s stall and done-0-tokens in REPORT-p125x-resume-keep.md:42-58 + card evidence
at bdf1204ed^2 REVIEW-RESULT; the 68 GiB giveaway and the give-way order + idle unpin in the p125y round-3
review (d30060e2b^2); 11 GiB over 83.6 GB IQ3_S and the empty panel in 817ed91c1 / aac993d9d; README 448 ->
242 (verified: 448 at v1.2.4, 242 at HEAD); `layer_pause=1`/`SAGUARO_LAYER_PAUSE` and the grace-left-at-5
(docs/SETTINGS.md:239, :2110, serve/server.py:10337-10340); 0-3600 / default 5 for `priority_idle_s`
(serve/server.py:4186); loopback-always, close-before-a-byte, logged-once and cannot-lock-itself-out
(serve/server.py:7710-7723, :9307-9313, :4159-4163); `SAGUARO_IK2_KV_START` 32768 and the quoted setup
sentence (tools/ik2_fit.py:57, :184) and "run to ... until the cache can grow" (src/ik2/ik2_main.cu:8067-8071);
offload-tier preload (ik2_main.cu:9263-9346); the open "PCIe prefix not re-registered" item matches the p125y
review's MEDIUM and nothing after d30060e2b touches engines/qfn/src/expert_source.cpp.

## Findings by severity

1. **MEDIUM (a claim the merged code contradicts) - `CHANGELOG.md:53-57`, the keepread item.** The last
   clause - "and where it does not (keep off, KV streaming or Q4, `--parallel`) the server no longer assumes
   it" - is not what shipped. A wordless READY still gets `keeps_stopped_read = True` from the older-binary
   fallback (serve/server.py:1651-1652), so a solo Inkling with keep off / KV streaming / KV-Q4 (or a drafter
   without `SAGUARO_IK2_DRAFT_SNAP`) is still assumed to keep; and `--parallel` was already never assumed
   (P125l's `not self.multi`, in v1.2.4). g2's own report says it outright - "**No behaviour changes for any
   engine built today**", with those shapes listed True (fallback) before and after
   (be7655d70^2:REPORT-g2-keepread-word.md:44-51), and serve/server.py:1601-1605 says the same ("unchanged
   results for today's engines either way"); the coder report's own open question 1 notes the fallback
   outliving its usefulness. Related: "Inkling 2 Mini low reads now pause mid-read and resume without
   re-reading where the engine keeps" describes the P125l behavior already shipped in v1.2.4 (P125l is an
   ancestor of v1.2.4; 1.2.4's own entry at CHANGELOG.md:163-166 simply never listed Inkling), so it reads
   as new in 1.2.5 when it is not in dev-new. What IS new is the protocol word: the engines say it, the
   server reads the word first and the per-engine rules become the fallback, skew-safe both directions
   (serve/server.py:1598-1610, src/mm3/mm3_main.cpp:606/1055, src/hy4/hy4_main.cpp:963,
   src/ik2/ik2_main.cu:10277-10278). Suggested wording: "the engines say it and the server believes the word;
   an engine that says nothing is read by the old rule as before" - and drop the "no longer assumes" claim.
2. **LOW (status call vs the docs in the same tree) - `CHANGELOG.md:120-122`.** The Apple Silicon known issue
   is marked fixed "for Qwen3.8-Flash-Next (sessions keep on Metal now...)". The M2 Max measurements are real
   (466962d1b, 821b603ee, 18 Metal parity tests), but the Mac doc in this tree still says the team "has not
   run it with the real model" (docs/METAL.md:13) and that Qwen-3.8-Flash-Next "are NVIDIA / AMD only for
   now" (docs/METAL.md:9). The coder report flags the docs follow-up as open question 2 (REPORT:75-77) yet
   the changelog states "fixed". Soften to "measured working on an M2 Max" or land the METAL.md/README
   follow-up at release; the draft's `maya-metal`-unchanged caveat is right and worth keeping either way.
3. **LOW (wording) - `CHANGELOG.md:43-45`.** "the stack print 1.2.4 shipped on Qwen3.8 is shared now": the
   QFN engine keeps its own identical copy (engines/qfn/src/program/generate.cpp:2832); the shared header is
   what the other five engines install, and its own comment spells it - "QFN's own copy ... is the same
   handler and the same line" (include/maya/platform/fatal_trace.hpp:8-9). "shared now" reads as if QFN moved
   onto the copy; "the same handler Qwen3.8 ships is installed on the other engines too" would be exact. The
   rest of the item checks out: all five mains install it as the first statement, before the model loads
   (src/ds4/ds4_main.cpp:4461, src/program/generate.cpp:5425, and the mm3/hy4/ik2 lines in 363ffd72d), and
   the Linux-only known issue matches the header's `#if defined(__linux__)` / no-op else.
4. **INFO - `CHANGELOG.md:135-136` ("catches it intermittently").** The record disagrees with itself: the
   P125t re-review measured the A/B/A snapshot check failing 6/6 deterministically on its host and called the
   report's "intermittent, 3/6" understated (361368e33^2 REVIEW-RESULT.md:80-89), while the coder's re-run at
   the same tip measured it intermittent again - 3/6 at HEAD, 4/6 with `SAGUARO_PARK_FAST=0`, 3/4 at the
   pre-merge sibling - and called the single-run reading the understatement (commit c9e9dc39d). The draft
   follows the newer multi-run re-measure, which is defensible; note the disagreement somewhere at release so
   the issue isn't filed as merely flaky if the card host sees it every run.
5. **INFO.** The keepread item's first half (engines announce the word, solo Inkling only where the keep
   stands) is exact; the report's "thin merge messages resolved via their REPORTs" method checks out on every
   thin merge I opened (35d8bc8ae, 463c09b26, 363ffd72d, a065bb515, 52bfdf3f4); the known-issues split covers
   all five 1.2.4 items with the right fixed/open calls, and the three draft-open items are real and still
   open at HEAD (p125y review MEDIUM; the P124e elastic-KV restore race, pre-merge attribution verified twice;
   the Linux-only trace).

## Verdict

MERGE - a docs diff with one claim to correct before the section ships (finding 1) and two wordings to
soften (2, 3); none of them blocks merging the draft, all of them are fix-inside-CHANGELOG.md, no code owes
anything.
