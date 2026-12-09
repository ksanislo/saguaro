# REVIEW-RESULT-docs-win-rtx30

MERGE-WITH-NITS

## Scope

The brief's range `ec20e9978..HEAD` carries the branch's fast-forward onto `saguaro/release/1.3.5` (d4762a34c,
v1.3.5-rc5) - already-merged history, disclosed in the report (REPORT-docs-win-rtx30.md:5-7), the house precedent.
The work reviewed is the four commits on top of d4762a34c: 83976e4fb (step 1), 82630b2fc (step 2), 839dc0133
(step 3), fc0460bf1 (the report). Docs only: `docs/WINDOWS.md` (+10/-2), `docs/TROUBLESHOOTING.md` (+7),
`REPORT-docs-win-rtx30.md` (new, 74 lines). No code, no build, no engine; `serve/qfn_engine.py` untouched, so the
generated-file rule is not engaged. No locks, threads or stdout (markdown only). No paths outside the repo, no
secrets in the diff. Four clean named-path commits, no attribution lines.

## What was checked, and holds

1. **The plan's three items are all covered**, short, user-facing, no task or branch names in any added text
   (docs/WINDOWS.md:35-37, :75-79; docs/TROUBLESHOOTING.md:21-23, :29-32).
2. **The factual claims verify against the tree:**
   - `SAGUARO_QSA_WARP` exists and is the pre-sm_80 arm (engines/qfn/src/kernels/cuda/qsa_select.cu:2191-2192,
     qsa_prompt_attn.cu:2479-2486); `--cuda-arch` exists (saguaro.py:14501) and 86 is the RTX 3070's architecture.
   - The engine's start line does suggest a number: "add --vram-reserve-mib %lld to the config's args"
     (engines/qfn/src/program/generate.cpp:14590-14592, and the request-time line at :22781-22784).
   - The 1536 MiB small-card rule (8-12 GB) exists on `saguaro/rc6-stage` (9b47205a8: `SMALL_CARD_RESERVE_MIB =
     1536`, `gpu_small_card` at 12.0 GB or less) - matching the doc's "8-12 GB" and "1536 MiB" (docs/WINDOWS.md:75-76).
   - The rc6 arch fix exists on `saguaro/q1-qsa-tc-sm86` (the sm_75-image / sm_86-card cause and its fix).
   - The `SETTINGS.md#the-expert-pools-size` anchor is the existing convention (docs/SETUP.md:371,
     docs/TROUBLESHOOTING.md:26, docs/WINDOWS.md:74).
   - **No test module reads either page** (the report's claim, REPORT-docs-win-rtx30.md:51-54): the only references
     to the two files in the tree are an error-message string (serve/qfn_engine.py:54), a workflow comment
     (.github/workflows/windows.yml:6) and an issue template (.github/ISSUE_TEMPLATE/test-report.md:49) - none
     reads the files; the CI docs-gap tests (tests.yml:44-50) cover SETTINGS.md / MODELS.md / USING.md only. The
     additions pin nothing and can break nothing.
   - The placement decision is sound and disclosed (report open question 1): docs/SETUP.md:13 and README.md:36,75
     only link to `docs/WINDOWS.md`, so the notes went to the canonical Windows page and the symptom page rather
     than being duplicated into the linking pages.
3. **Markdown style** matches the house's (bullet entries, relative links, bold symptom leads); both doc files end
   with a newline.
4. **Tests:** the plan names no test module (docs-only task), so none was run - consistent with the report. No GPU
   was run here; nothing is owed to the manager from this branch (the docs record the 12-09 tester's findings; the
   GPU verification of the rc6 behaviours belongs to the qsa-tc-sm86 / rc6-stage tasks).

## Findings

### NIT-1 - the report's "no existing line altered" is inaccurate

REPORT-docs-win-rtx30.md:51 says the changes are "additive markdown - new bullets and entries, no existing line
altered", but the step-1 change alters an existing line: docs/WINDOWS.md:35-37 splits the original "Open a **new
PowerShell or Command Prompt** after installing the prerequisites." sentence and inserts the new PATH / 0xC0000135
text before "Clone the repository". The report's own step-1 description (:17-19) acknowledges it ("the ... line now
says why"), so this is an internal inconsistency in the report, not a code issue. The change itself is correct and
user-facing.

### NIT-2 - the report file lacks a trailing newline

`REPORT-docs-win-rtx30.md` ends without a newline (git reports "\ No newline at end of file"); the house's own
review of qsa-tc-sm86 (finding L-5) flagged the same shape. Cosmetic.

### INFO-1 - the two rc6 claims are forward of this branch's base (disclosed; the manager's to dispose)

The doc states two behaviours that do not exist on this branch's rc5 base:
- "the setup writes 1536 MiB on a card this size" (docs/WINDOWS.md:76) - on this base `gpu_reserve_mib`
  (saguaro.py:1449-1461) returns 3072 / 1024 / 512 only; the 1536 small-card rule lives on `saguaro/rc6-stage`
  (9b47205a8).
- "Fixed in rc6 (the engine is now built for the card's own architecture)" (docs/TROUBLESHOOTING.md:31) - the fix
  lives on `saguaro/q1-qsa-tc-sm86`.

The plan itself asserts both ("the 1536 default there", "fixed in rc6"), and the report discloses both and asks the
manager to ensure they land in the shipping release (REPORT-docs-win-rtx30.md:68-71). Not a blocker for this docs
branch, but if the docs ship without those two branches merged, the pages describe behaviour the build does not
have - the manager should confirm the pairing.

### INFO-2 - the report's open question 3 is accurate

docs/SETTINGS.md:509 still gives the engine's 700 MiB default and its 300 MiB auto floor for `--vram-reserve-mib`;
the plan did not name SETTINGS.md, so it is untouched. The 1536 figure is the setup's small-card display rule, a
different figure - leaving the row as-is is defensible; flagged for the manager's call.

## Verdict

MERGE-WITH-NITS. The docs are correct, additive, match the plan's three items, and every factual claim verifies
against the tree (the two rc6 behaviours excepted - disclosed, per the plan, and the manager's to pair with the
shipping release). The two nits are report wording and a trailing newline; nothing in the docs themselves needs
changing before merge.