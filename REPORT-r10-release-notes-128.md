# R10 REPORT - Saguaro 1.2.8 release notes (docs/release-notes-1.2.8.md)

Branch `saguaro/q1-r10-release-notes-128`, on top of c9d5bd9f5. Plan: `PLAN-r10-release-notes-128.md`
(one step - draft the notes from the CHANGELOG's 1.2.8 draft, in the shape of docs/release-notes-1.2.6.md,
doc tests green, no code, no GPUs).

## What changed

- **Added `docs/release-notes-1.2.8.md`** (commit 2f513185e, the only file touched): 70 lines (plan: under
  ~70; 1.2.6's notes are 64), same house shape - opening paragraph ("Based on Project Maya v1.1.90" + what a
  user gets), then **New and widened model support** (Ling on AMD with the RX 9070 XT's ~1800 / 37.5 tok/s
  rows; Ling's growing K/V on AMD - the 1M ceiling costs a fresh chat the same 4,096-position start span as on
  NVIDIA; Ling on Pascal second class, sm_61; drafting back on by default with the 4x Tesla T4 25.2 -> 32.0
  tok/s / +27% figures; the Hy4 Windows-HIP build fix), **Every engine closer to the same features** (the
  real mid-answer pause on DeepSeek-V4.1 / ERNIE-5.5-Flash / MiniMax-M3.1; MiniMax saved conversations in the
  resident layout and under `--parallel`; Inkling 2 Mini's multi-conversation read keep and its
  `new_read=` / `read_ms=` fields; GLM's growing cache on AMD; Ling's `<|role_end|>` stop-list fix), **Monitor
  and web page** (braille graphs, AMD card names, the dashboard on a service-only PC), **Setup and upgrade
  notes** (the one-line Intel Arc refusal; the usual update lines), **Known issues** (the AMD elastic caches'
  ROCm virtual-memory requirement; MiniMax saves refused for `--tp` and a DSpark drafter).
- Every number is the changelog's (Ling AMD read/write, the drafting pair, 4096/1M, v1.1.84, sm_61/6.0); no
  number is invented; no claim the changelog does not make.

## Scope decisions (plan items vs the changelog)

- **"several chats at once if l9 is in the changelog" - NOT included.** L9 (Ling `--parallel`) is not merged
  into this branch (`git merge-base --is-ancestor 4c535bc86 HEAD` fails; there is no Merge-l9 commit on HEAD
  and no Ling several-at-once line in the CHANGELOG). The plan's condition is not met, so the notes stay
  silent on Ling multi-chat.
- **m1 / i3 / g20 are covered even though their CHANGELOG bullets stand under `### Saguaro 1.2.7`.** The
  1.2.7 release shipped only the QFN stall fix (docs/release-notes-1.2.7.md), those cards were merged for the
  next release (9f7b54390: "p2..., m1..., i3..., g20... merged", VERSION is 1.2.8-dev), so their bullets are
  1.2.8 content and belong in these notes. The CHANGELOG itself was not edited (docs-only task) - see open
  questions.
- **"saved conversations on MiniMax and Hy4 beside streaming" - only MiniMax is claimed.** The changelog's
  saved-conversations entry (m2, 1.2.8 Known issues) covers MiniMax only ("everywhere the other engines do");
  no changelog text adds Hy4 saved conversations in this release, so the notes say MiniMax.
- **"GLM's growing cache with KV streaming" - written as g20, without "KV streaming".** The changelog's GLM
  growing-cache entry (elastic context + elastic expert pool on ROCm virtual memory, `SAGUARO_GLM_ELASTIC=0`
  gone from AMD configs) says nothing about KV streaming; the notes state exactly that entry. The only KV-
  streaming statements near these items are MiniMax's (m1: streaming untouched by the pause; m2: saves no
  longer need streaming) and they are covered under their own engine.
- **"contexts past 262K":** l8's merge (9637c63de) added no CHANGELOG entry; the notes phrase this strictly
  with the 1.2.8 section's own words - the growing K/V now works on AMD, and "a 1M ceiling costs a fresh chat
  ... the same 4,096-position start span it costs on NVIDIA".
- **"braille graphs":** t1 (merge 8b4da0b91, follow-up 9a3630eb9) added no CHANGELOG entry either. The plan
  names the item, so the line is written from the merge commits' own claims only (btop-style braille where the
  output carries UTF-8, two samples a character = twice the history at the same width, `b` switches braille /
  block, `--graph braille|block` pins, ASCII terminals keep blocks, docs/MONITOR.md); no numbers beyond
  "two a character" appear.
- **In the 1.2.8 changelog but left out of the notes** (not in the plan's section list, and the ~70-line cap):
  GLM's opt-in MFMA prompt attention for CDNA (`SAGUARO_GLM_PREFILL_ATTN=mfma`, off, contributor's ~+28% at
  25K on an MI350P); the GLM DSA-indexer Pascal compile fix (the changelog itself: our build is unchanged,
  "nothing moves on any other card"); the Inkling 2 CPU-lane NUMA placement and ISA test switches (internal);
  the three.js Neptune scene spec (idea text only); the upstream v1.1.89-v1.1.90 intake bookkeeping; the
  "card runs are owed" notes. Add any of these if the manager wants a wider cut.

## Files

- `docs/release-notes-1.2.8.md` - new, 70 lines, max line width 112 (house max is 117).
- `REPORT-r10-release-notes-128.md` - this file (force-added past the shared `REPORT-*.md` exclude, the house
  way; `tools/test_repo_tidy.py` keeps task files out of the product tree at the merge).

## Tests run (one module at a time, CPU only - plan: "Doc tests (tools suite) green")

| module | result |
| --- | --- |
| tools/test_settings_doc.py | OK (5 tests) |
| tools/test_models_doc.py | OK (6 tests) |
| tools/test_api_doc.py | OK (4 tests) |
| tools/test_docs_new_engines.py | OK (7 tests) |
| tools/test_readme_models.py | OK (1 test) |
| tools/test_repo_tidy.py | OK (1 test) |

Run with `/opt/llm/saguaro/.venv/bin/python`, from the worktree root, after the doc was written. All green.
`test_repo_tidy` ran before this REPORT was committed: with the task papers force-added it flags exactly
those (drop them at the merge, as its docstring says).

## GPU tests: none run, none owed by this task

No GPU was touched, nothing built (a docs-only change). Nothing in this task needs a GPU test. For the
release itself the changelog still owes these card rows (the manager's list, quoted from the 1.2.8 section -
none of them are tests this REPORT claims): Ling AMD elastic start and its `kv=on` line, grows across a long
read, the give-back freeing VRAM, a refused grow named (plus the `SAGUARO_LING_ELASTIC_KV=0` / APU / no-API
rows); GLM's AMD elastic-context start, grows across a long read, the give-back freeing VRAM; the mid-answer
pause smokes solo and `--parallel` (ds4 and mm3) and MiniMax's resident save / restore runs; the 1.2.8 builds
themselves (HIP compile of saguaro-ling, the Pascal pass, Hy4 on Windows-HIP).

## Open questions

1. **CHANGELOG bookkeeping before the cut:** the m1 / i3 (x2) / g20 bullets sit under `### Saguaro 1.2.7`,
   which reads as released 1.2.7 content - they (and p2's siblings' Known-issue notes) should move under the
   1.2.8 heading, and l8 (past-262K menu) and t1 (braille graphs) deserve 1.2.8 entries of their own. The
   notes already treat all six as 1.2.8; a one-line changelog fix at the merge would make the two agree.
2. **"saved conversations on ... Hy4 beside streaming":** is there a Hy4 saved-conversations change I could
   not find (no changelog entry, nothing merged on HEAD)? If yes, name the card and I will add the line; if
   the plan meant "everywhere the other engines - Hy4, GLM - already do", the notes' MiniMax line says it.
3. **"GLM's growing cache with KV streaming":** read as g20 (the AMD elastic contexts). If a separate
   GLM-plus-KV-streaming item exists somewhere, it is not in this branch's changelog.
4. **Braille line source:** written from t1's merge commits because the changelog has no entry - confirm that
   wording (especially "twice the history at the same width" and the `--graph braille|block` pinning) or send
   the t1 doc paragraph to copy.
5. **`./saguaro.sh monitor` naming:** the notes call Textual "its library (Textual)" exactly as the changelog
   does - fine unless the house wants "the dashboard's Textual library" spelled differently.
6. **Left-out items:** GLM MFMA is user-facing but opt-in, off by default and "can change answers" - left out
   per the plan's section list; say the word and it gets a two-line entry.

No GPU was used; no path outside the worktree was read or written; serve/qfn_engine.py and all code untouched.
