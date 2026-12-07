# REPORT-speeds-mac-mtp

The plan (PLAN-speeds-mac-mtp.md): docs/SPEEDS.md gains the Mac run (Mac 12-07 09:38: Qwen4-35B-A3B UD-Q4_K_XL +
Unsloth's Dec 7 MTP, M2 Max 32 GB, v1.3.4-rc2 `./saguaro.sh --bench`, experts streamed from the SSD, 14.4 GB arena) and
the mortar run (RX 9070 XT 16 GB, beta engine, single conversation, ~900-token answers: the built-in older MTP against
the Dec 7 MTP), each row saying which MTP it used. Base: saguaro/dev (ec20e9978, the branch tip - `git rev-list
--count HEAD..saguaro/dev` = 0). Docs only. One commit: 7896020f6, `docs/SPEEDS.md` only.

## What changed (docs/SPEEDS.md, four edits in one commit)

1. **The M2 Max row's Qwen4 cell** (the table's existing row - see decision 1 below) stacks the new run under the
   kept resident one: `**17.2** / 317` with the sub line "UD-Q4_K_XL, experts streamed from the SSD (14.4 GB arena),
   drafting with the Dec 7 MTP (86 % accepted), v1.3.4-rc2". The reading figure is the 8K one, per the note's column
   definition; the plan's 2K figure is also 317, so no 2K caveat was needed (cf. the Ling cell's "the read is a 2K
   prompt"). The decode range (15.5-19.0) is left out - table cells carry no ranges (BENCHMARKS.md does; open
   question 1). Entry order follows the file's stacked-cell convention (faster first: 62.0 before 17.2, as the 4x T4,
   RX 9070 XT and 2x P40 rows stack).
2. **The RX 9070 XT (mortar) row's Qwen4 cell** stacks the A/B above the kept v1.3.2-rc1 record: `**113.0**` with the
   sub line "UD-Q4_K_XL, beta engine, one conversation, ~900-token answers: 105.0 with the built-in older MTP, 113.0
   and 109.6 with Unsloth's Dec 7 MTP"; the older entry keeps `**108.6** / 4438` and its sub line now says
   "drafting (built-in MTP), v1.3.2-rc1" so both entries name their MTP (the plan's "say which MTP each row used").
   The new entry has no reading figure because the run had none - a decode-only bold entry has precedent (the 4x T4's
   Ling cell, `**32.0**` with no read). "113.0 / 109.6" is rendered "113.0 and 109.6" to keep the cell's bold "W / R"
   slot unambiguous (open question 2).
3. **"Several conversations at once"** gains a paragraph in the section's own wording: "On the Apple M2 Max,
   Qwen4-35B-A3B UD-Q4_K_XL with its experts streamed from the SSD writes **10.8** tokens/s for one conversation and
   **10.1** for two, counted together (5.2 and 5.1), with prompt reading included." The plan's 1-at-once / 2-at-once
   figures are that section's kind (the 4x T4's 37.3 / 61.1 / 95.0, "prompt reading and queueing included"); no
   explanatory clause was added beyond the numbers (open question 4).
4. **The note below the table**: the Qwen4 provenance sentence now names each entry's run (the one-P40 cell and the
   RX 9070 XT's older entry the v1.3.2-rc1 `--bench` runs, the RX 9070 XT's newer entry a beta-engine run of
   ~900-token answers with no 8K read, the Mac's streamed entry a v1.3.4-rc2 `--bench` run); "The Mac's Qwen4 and
   Inkling cells ... come from METAL.md" narrowed to "The Mac's Inkling cell, its resident Qwen4 cell ..." so the
   streamed entry is not claimed to be a METAL.md figure; and one sentence defines the MTPs: "The Dec 7 MTP is the
   updated MTP draft layer (blk.40) in unsloth's 2026-12-07 re-upload of the GGUF; the built-in older MTP is the draft
   layer of the previous release's files." That definition is the sibling qwen4-mtp-graft task's own wording
   (commit 1ba512ff0 on saguaro/q1-qwen4-mtp-graft, NOT merged into dev - this tree's tools/qwen4/models.json still
   pins the old revision; open question 3).

## Decisions the plan left open

1. **"Add the Mac row" -> stacked entry, not a new table row.** The file's format is one row per machine, with
   several measurements of one model stacked in a cell with their own sub lines (the 4x T4's two Flash-Next quants,
   the RX 9070 XT's two, the 2x P40's two), and the note says "Qwen4-35B-A3B's cells fill in as each machine's run is
   made". A second "Apple M2 Max" row would leave the other seven model cells empty, which the note's own convention
   ("an empty cell means we have not measured that pairing yet") would read as unmeasured pairings that the row above
   has measured. The plan's "follow the file's existing table format and wording" was taken to govern here. The
   mortar instruction ("the mortar row") likewise lands in the existing RX 9070 XT row. If the manager meant a
   literal new row, it is a two-line change to redo.
2. **Only docs/SPEEDS.md touched.** The plan names that one file ("Named-path commits"); earlier SPEEDS commits
   (756c4a960, eeda1ebed, 0cd42791a) also added matching BENCHMARKS.md rows - open question 1.
3. **"beta engine" carried verbatim** - the plan does not say mortar's engine version (the Mac's is v1.3.4-rc2); if
   it is the same rc2 build the cell could name it (open question 5).

## Checks run (all CPU-only, in the worktree; no GPU, no engine, no nvidia-smi)

- No test module was run: **the plan names none** (docs-only change), and the run brief allows only plan-named
  modules. The one module that reads docs/SPEEDS.md is `tools/test_docs_new_engines.py` (found by grep); its pins
  were checked against the real fit modules instead of running it: `hy4_fit.MEASURED["maya-s"][0]` = 32,
  `ik2_fit.MEASURED[1][0]` = 40, `ik2_fit.MEASURED_AMD["offload"][0]` = 71 - all three `(about |~)N` regexes still
  match (the cells carrying them are untouched); its link check (METAL.md, INTEL_ARC.md, BENCHMARKS.md all resolve)
  and its `maya-hy4` / `maya-ik2` absence check hold for the edited text. Table structure: every machine row still
  has its 9 cells (counted with a scratch script).
- The 14.4 GB arena figure agrees with docs/METAL.md:63 ("13.4 GiB (14.4 GB) on a 32 GB Mac with pictures,
  UD-Q4_K_XL"), and the streamed-UD-Q4_K_XL-on-32-GB shape with METAL.md:29-34.
- No paths outside the worktree were read, listed or written; nothing under scratch/ was needed; no sub-agents.

## Tests left to the manager

- None on hardware: the change is documentation only; no code, no engine, no build was touched. The two runs behind
  the figures are the manager's own (the Mac 12-07 09:38 bench and the mortar A/B), so there is nothing new to
  re-measure. If the manager wants the figures double-checked on the cards, the commands would be the manager's own
  `./saguaro.sh --bench` on the M2 Max (v1.3.4-rc2, UD-Q4_K_XL streamed) and the mortar beta-engine A/B - not run
  here, by the no-GPU rule.

## Open questions

1. **BENCHMARKS.md has no rows for either run.** The plan scoped the task to SPEEDS.md, but the file's own "More"
   section points readers to BENCHMARKS.md for "every measured row, with its range, prompt sizes and settings", and
   the earlier SPEEDS commits added matching BENCHMARKS rows in the same commit (756c4a960's M2 Max row carries
   "(58.2-63.7)" and "1 at once 35.6 total"). The detail that would go there: Mac - 17.2 (15.5-19.0), 2K 317 / 8K 317,
   MTP 86 % accepted, 1 at once 10.8, 2 at once 10.1 total (5.2 + 5.1); mortar - 105.0 vs 113.0 / 109.6 on the beta
   engine, ~900-token answers, one conversation. Wanted, or left for a later docs sweep?
2. **"113.0 / 109.6" is unlabeled** in the plan (the 105.0 is called a median; these two are not). Rendered as
   "113.0 and 109.6" with **113.0** bolded. If they are two runs (or something else), the sub line could say so.
3. **The Dec 7 MTP definition sentence** rests on the qwen4-mtp-graft branch's catalog wording (1ba512ff0: "the
   updated MTP draft layer built into every quant's shard 1, blk.40", unsloth's 2026-12-07 re-upload, revision
   400b9113, previous release 85a51187). That branch is not merged into dev; if its landing changes the wording or
   the graft machinery supersedes the description, this note may need a touch.
4. **The Mac's two-at-once (10.1) is below its one-at-once (10.8)**, and 5.2 + 5.1 = 10.3 against the stated 10.1
   total - the plan's figures are carried verbatim (rounding?). The section states no reason; METAL.md:77-78 has
   "MTP drafts only while one conversation runs" and the SSD-bounded streamed decode, if the manager wants a clause.
5. **"beta engine"** - if mortar's engine is the same v1.3.4-rc2 as the Mac's, naming the version in the cell would
   match the file's habit of pinning versions.
6. The plan's session label "(Mac 12-07 09:38)" was treated as identifying the measurement, not as text to publish
   (no table cell carries a date); it is recorded here instead.

## Housekeeping

- Commit 7896020f6 (docs/SPEEDS.md only; named path, no attribution lines). This report is force-added past the
  shared info/exclude that names REPORT-*.md - the house way (precedents 35d475ca4, 06c6fa916, 14b3f385c); the PLAN
  file is left uncommitted per the plan's own rule. The task brief's "commit the REPORT" is read as overriding the
  plan's "never commit REPORT/PLAN files" for the report alone; the docs commit itself carries neither.