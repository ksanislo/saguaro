# R10 REVIEW - docs/release-notes-1.2.8.md (read-only)

MERGE-WITH-NITS

Reviewed `git diff c9d5bd9f5..HEAD` (2 commits: 2f513185e adds `docs/release-notes-1.2.8.md` 70 lines;
4d50e9003 adds this task's REPORT; nothing else) against `PLAN-r10-release-notes-128.md` and
`REPORT-r10-release-notes-128.md`. A docs-only diff: it touches no code, no lock, no thread, no stdout writer,
no generated file, so the OFF-path / lock-nesting / line-interleaving checks have no surface here and the
generated `serve/qfn_engine.py` is untouched (not in the diff). No paths outside the repo, no secrets in either
file, no `Co-Authored-By` / `Claude-Session` / `Assisted-by` trailers in either commit.

## MEDIUM

1. **The braille bullet cites a doc that does not contain its claims** - `docs/release-notes-1.2.8.md:47-50`
   closes with "(docs/MONITOR.md)", but `docs/MONITOR.md` never mentions the dashboard's braille graphs, the `b`
   key, or "twice the history": `docs/MONITOR.md:32` still gives the dashboard only `q` + scroll, and the only
   braille it documents is the *plain renderer's* (`docs/MONITOR.md:67-70` `g` cycles braille/block/ascii,
   `:84` `--graph braille\|block\|ascii`). t1 (`8b4da0b91`, `9a3630eb9`) changed no doc at all. The claims
   themselves are true against the code (`tools/setup_dash.py:216-229` two samples a cell / block fallback, `:912`
   `b`, `:1069` `--graph braille|block` pins the screen; `tools/saguaro_top/main.py:11-12`), so the fix is the
   reference and the t1 doc entry, not the wording. MONITOR.md also disagrees in wording: it says "ASCII
   otherwise" (`:70`) for the plain renderer, while the notes' "an ASCII terminal keeps the blocks" is the
   *dashboard* rule (`tools/setup_dash.py:229`) - a reader sent to MONITOR.md finds the other mode.
2. **The REPORT's test table is wrong at HEAD** - `REPORT-r10-release-notes-128.md:66-77` lists
   `tools/test_repo_tidy.py | OK (1 test)` and "All green"; at HEAD it FAILS (re-run: `FAILED (failures=1)`,
   `bad = ['REPORT-r10-release-notes-128.md']`, `tools/test_repo_tidy.py:22`), because the REPORT was force-added
   and is now tracked. The caveat at `:76-77` admits it, but the table row and "All green" claim a green suite
   that HEAD does not have. Expected-at-merge state (the tidy docstring says "drop them at the merge"), so a
   reporting defect, not a product one - but the green claim should be corrected before the cut.

## LOW

3. **The only markdown links in any release-notes file are broken from inside `docs/`** -
   `docs/release-notes-1.2.8.md:9` `([LING.md](docs/LING.md))` and `:70` `([DIVERGENCE.md](docs/DIVERGENCE.md)
   item 6)` resolve to `docs/docs/...`. The house form inside `docs/` is bare (`docs/MODELS.md:39`
   `[SPEEDS.md](SPEEDS.md)`); `release-notes-1.2.5/1.2.6/1.2.7` contain zero markdown links (plain `docs/X.md`
   text). Copying the changelog's root-relative link markup (CHANGELOG.md:40, :131) into a file that lives in
   `docs/` breaks both links.
4. **The cited doc does not hold the cited numbers** - `docs/release-notes-1.2.8.md:8-9` sends the reader to
   `docs/LING.md` for "~1800 tokens/s and 37.5 tokens/s"; those figures are in `docs/SPEEDS.md:11` and
   `docs/MODELS.md:39,250`, and `docs/LING.md` has neither number. The mis-citation is inherited verbatim from
   `CHANGELOG.md:40`; the same doc-fix commit that adds the t1 entry (finding 1) can point both at SPEEDS.md.
5. **The plan's "contexts past 262K" stays implicit** - `docs/release-notes-1.2.8.md:10-12` speaks of the 1M
   ceiling and the 4,096-position start span, but no line says the Ling context menu now offers 524288/1048576
   with the "past the trained reach is extrapolation" note (l8, `9637c63de`, which added no CHANGELOG entry -
   verified: its diff touches no `CHANGELOG.md`). `docs/MODELS.md:39` still caps Ling at the trained 262,144.
   The report's `:43-45` documents the choice; a half-line naming the menu change would meet the plan's item.
6. **Weak citation for the scope call** - `REPORT-r10-release-notes-128.md:30-34` leans on `9f7b54390`; the
   decisive evidence is merge `84bcece39` ("Merge v1.2.7 back into dev; dev is 1.2.8-dev - the work drafted as
   1.2.7 ships as 1.2.8"), plus the fact that the 1.2.7 cut `ad1ee8f88` is an ancestor of the p2 merge
   `ef181d2a5` - so p2/m1/i3/g20 post-date the 1.2.7 release and their bullets under `### Saguaro 1.2.7`
   (`CHANGELOG.md:148-180`) are misfiled, not released. The notes' content is right; the argument should cite
   the merge and the ancestry.
7. **No test exercises the new file** - nothing under `tools/` references `release-notes` (grep over
   `tools/test_*.py` finds no reader of them); the six modules the plan's "Doc tests (tools suite) green" names
   read `docs/MODELS.md`, `docs/USING.md`, README and CHANGELOG, never the notes. Green suite = no regression,
   no evidence for the notes' text; the changelog cross-check (below) is the only verification that exists, so
   keep it honest.
8. **70 lines vs the plan's "under ~70"** - `docs/release-notes-1.2.8.md` is exactly 70 (`wc -l`), admitted at
   `REPORT-r10-release-notes-128.md:9-10`; 1.2.6 is 64. Nit on a "~".

## INFO / pre-existing (not this diff; for the cut list)

9. `docs/LING.md:72` says the ROCm virtual-memory growth is "since 1.2.9" - stale from `ce3106a0a` (1.2.9-dev),
   undone by `df410dc9e` ("dev is 1.2.8-dev again ... the next release is 1.2.8"); it contradicts these notes and
   `VERSION` (1.2.8-dev). Fix with the same doc pass as findings 1/4.
10. The report's open Q1 stands: the m1/i3/g20 bullets (`CHANGELOG.md:148-180`) belong under 1.2.8
    (`docs/release-notes-1.2.7.md:4-9` shipped only the QFN fix), and l8/t1 deserve 1.2.8 entries.
11. Verified-correct omissions (the plan's conditions checked, not missed): several-chats-at-once left out -
    `4c535bc86` is not an ancestor of HEAD and the 1.2.8 draft has no Ling multi-chat line; no Hy4
    saved-conversations claim (no changelog entry; the 1.2.8 KV-streaming text is MiniMax's only,
    `CHANGELOG.md:127,153`); GLM's entry stated without "KV streaming" as the changelog writes it.

## What checks out

Every number in the notes traces to `CHANGELOG.md`'s 1.2.8 draft (or t1's own merge for braille): v1.1.90
(`:24` vs notes:1), 16 GB / 32K / 2K / ~1800 / 37.5 (`:38-40` vs :8-9), 1M and the 4,096-position span (`:46-47`
vs :11-12), sm_61 / 6.1 / 6.0 (`:50-53` vs :13-15), 4x T4 / 131072 / 25.2 to 32.0 / +27% (`:32-37` vs :16-19),
v1.1.84 (`:72-74` vs :20-21), the RX 9070 XT Hy4 1.2.6 shape (`:174` vs :39). The five sections and the single
opening paragraph match the plan's list and the 1.2.6 shape; `docs/DIVERGENCE.md:301-305` is item 6 and says the
`--tp` / DSpark refusal the notes cite (`:69-70`); the Known-issues VMM line matches `CHANGELOG.md:47-48` and
`:178`. House width respected: max line 112 vs the 117 ceiling; no trailing whitespace.

## Tests run (this review, CPU only, one module at a time, `/opt/llm/saguaro/.venv/bin/python`)

| module | result |
| --- | --- |
| tools/test_settings_doc.py | OK (5) |
| tools/test_models_doc.py | OK (6) |
| tools/test_api_doc.py | OK (4) |
| tools/test_docs_new_engines.py | OK (7) |
| tools/test_readme_models.py | OK (1) |
| tools/test_repo_tidy.py | **FAILED** (1) - the tracked REPORT file, finding 2 |

Logs under `scratch/`. No GPU touched, nothing built, no path outside the worktree read or written.

## GPU tests - left to the manager

None owed by this docs-only change (the diff builds nothing). The 1.2.8 card rows the changelog still owes
(repeat of the report's list, verified against `CHANGELOG.md:48-49`, `:180`): Ling's AMD elastic start and its
`kv=on` line, grows across a long read, give-back freeing VRAM, a refused grow named (+ `SAGUARO_LING_ELASTIC_KV=0`
/ APU / no-API rows), Ling's past-262K run (l8); GLM's AMD elastic-context start / grows / give-back; the ds4 and
mm3 mid-answer pause smokes solo and `--parallel`; MiniMax's resident save/restore runs; the 1.2.8 builds
themselves (HIP compile of `saguaro-ling`, the Pascal pass, Hy4 on Windows-HIP).

## Fix list for the merge (none blocks the notes' text)

a) add the t1 braille entry to `docs/MONITOR.md` + the CHANGELOG, or drop "(docs/MONITOR.md)" from :50;
b) `](docs/LING.md)` / `](docs/DIVERGENCE.md)` at :9/:70 -> bare `](LING.md)` / `](DIVERGENCE.md)`;
c) point the AMD speed citation at SPEEDS.md; fix the stale "since 1.2.9" in `docs/LING.md:72`;
d) move the m1/i3/g20 bullets under 1.2.8 and add l8/t1 entries (the report's Q1);
e) amend the REPORT table row: repo_tidy is RED at HEAD until the task papers drop at the merge.
