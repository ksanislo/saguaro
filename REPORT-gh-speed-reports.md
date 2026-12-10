# REPORT-gh-speed-reports

The plan's work is done: the community 2x P40 / 1x P40 speed reports (GitHub issues #9-#12, reporter
Bg983HjPD992, Saguaro 1.3.4 = 372b3e413 + the one-line #7 fix) are on the speed pages, and ERNIE's
"One GPU" wording is fixed to "one GPU a layer" (the layer split works and is intended). Docs only:
no code, no engine, no build, no GPU of any kind. Two work commits + this report, named paths.

## 0. The plan's input file was missing - what I used instead (disclosure)

The plan names ./issues-9-12.md as the input (the issues' text - DATA). It is not in the worktree
and has no git copy (the tree was clean at the start; a glob for the name and `git log --all
--diff-filter=A -- '*issues*'` are empty). The issues are this repo's own (#9-#12 on
ksanislo/saguaro), so I fetched their texts with the authenticated `gh` CLI (`gh issue view {9,10,11,12}
--repo ksanislo/saguaro --json title,body,author`) and saved them under scratch/ (gitignored):
scratch/issue-{9,10,11,12}.json. Every figure and claim in the docs below traces to those four bodies;
nothing was invented. The reporter, version and hardware match the plan's header (Bg983HjPD992; 1.3.4,
372b3e413 + the #7 fix; 2x Tesla P40 24 GB, driver 580.95.05; 2x Xeon E5-2697 v2, AVX only; 200 GB RAM
in an LXC container; GPU0 PCIe 3.0 x8 / GPU1 x16, no P2P).

## 1. What changed

### Step 1 - the speed rows (commit cd2c81ded2, the plan's "one commit", 4 files)

**docs/BENCHMARKS.md** - four new rows in "Measured on Saguaro" (after the #4 row), each marked
"a community report (#N, Bg983HjPD992)" with the issue link and the machine's hardware notes
(driver 580.95.05, GPU0 x8 / GPU1 x16, no P2P, AVX only, 200 GB RAM in an LXC container, models on a
PCIe 4.0 NVMe at 3.0, Saguaro 1.3.4 + the #7 fix):

- #10 GLM-5.3-Flash Maya-S24, 131072 context, MTP drafting (88 % accepted), both cards: decode
  **19.5** (19.1-22.1), prompt 2K 123 / 8K 179; the #8 workaround (`SAGUARO_GLM_ELASTIC_KV_GB=1.5`,
  `--vram-reserve-mib 2560`) costs nothing measurable (19.3; 121 / 179); eight 35-37K-token code
  reviews read ~180 and wrote 13-16 tok/s.
- #11 GLM-5.3-Flash Maya-L, same machine: **12.2** (11.7-13.0), 97 / 155 (with the workaround:
  11.9; 96 / 157); reviews read ~160-170 and wrote 10-11.
- #9 ERNIE-5.5-Flash Maya-M, the layer split over both cards (layers 0-22 on GPU0, 23-42 on GPU1,
  `--prefill-chunk 8192`, 5,422 experts in VRAM against ~600 on one card): decode **12.9**; reads
  unchanged (67 tok/s on a 35K prompt, GPU1 alone at chunk 8192: 67); 12-17 % over GPU0 alone (11.5
  on `--bench`; ~9.3 in the reviews) and no faster than GPU1 alone (x16); the bench's own prompt
  figures read low on the split (9 / 8, "prompt reuse seen") - the row points at ERNIE55.md.
- #12 ERNIE-5.5-Flash Maya-M on GPU0 (the x8 card of the machine above), one GPU, --tp 1: decode
  **11.5** (11.2-11.8), 76 / 63; a 94K-token document read at 56.7 (chunk 8192, ~28 minutes, no
  error); the row points at ERNIE55.md for the per-card / per-chunk read table.

**docs/SPEEDS.md** - a new machine row "**2x Tesla P40** 24 GB / 200 GB RAM (an LXC container)" with
the two GLM-5.3-Flash cells (write / 8K read, the page's own convention; the sub lines carry quant,
128K context, MTP + 88 % accepted, v1.3.4, both cards, the issue link + reporter, and the 2K read:
123 and 97), and a footnote sentence marking the issue-linked cells as community runs with the
machine's hardware notes. No ERNIE column was added - see 3.

**docs/ERNIE55.md** - §6 Measured gains a "Reported by users, not by us" block: the machine's
hardware notes; the #12 one-card bench line (decode 11.5 (11.2-11.8), prompts 76 / 63, the bench
line's "128K DSpark, 33 % of drafts accepted" recorded as reported, with the page's own "ERNIE drafts
nothing" contradiction noted - the reporter flagged the same in the issue); the 94K-document read
(56.7 tok/s, ~28 minutes, no error) and the two 35-37K reviews (~9.3 tok/s); the per-card /
per-chunk prompt-read table (GPU0 x8 and GPU1 x16 at chunks 2048-16384, 35K and 94K prompts; VRAM
free 0.9 GB at every chunk; 8192 where reading stops improving, the setup writes 2048); the #9
layer-split table (the four configurations: 35K reads 51 / 60 / 67 / 67, `--bench` decode 11.5 /
12.9, the reviews ~9.3 / 10.9); and the surrounding facts - the split no faster than GPU1 alone (the
CPU lane's share of expert calls 71.6 / 51.7 / 53.3 % against 71.3 / 49.5 / 52.7 %; decode 10.2 /
11.3 / 10.6 against 11.4 / 11.6 / 11.8; routed experts held in RAM 16,123 / 87.7 GB against 20,863 /
112.9 GB - the expert profile already puts the hot experts on the card), the bench-prompt caveat, the
greedy-output drift (one card not repeatable on two of four short prompts; of the two that repeated,
the math answer identical, the capital answer diverged at character 97 into near-synonym wording -
the CONTRIBUTING last-bits drift, not a fault), the 81 % vs 33 % draft acceptance, and the
`SAGUARO_DS4_PROF` / `SAGUARO_DS4_CPU_STATS` zeros on ERNIE's decode path.

**docs/MODELS.md** - the ERNIE Maya-M row's "Runs on" cell gains the P40 measurements (11.5 tokens/s
writing, prompts 76 / 63 at 2K / 8K, a 35K prompt read at 51-67 tok/s by card and chunk, the layer
split over two P40s writing 12.9 with the reads unchanged; #12, #9, Bg983HjPD992).

### Step 2 - the "One GPU" wording (commit ecf6a64de7, the plan's ALSO, 2 files)

**docs/ERNIE55.md** - the config example's note (the paragraph after the JSON) said "One GPU", which
reads as one card in all. It now says: one GPU a layer, not one card in all - `--tp` stays 1 (no
tensor parallel; the engine turns a `--tp` above 1 down at the preflight, verified by reading
src/ds4/ds4_model.cu's ernie_supported: it prints "tensor parallel is not covered: --tp %d -> 1 (one
GPU a layer)" and sets o.tp = 1) - and the config's `"gpu"` list may name several cards, the layers
splitting over them; that works and is intended, with the #9 numbers (reads unchanged, decode 12-17 %
over the x8 card alone from the ~9x experts in VRAM, 5,422 against ~600 on one card) and a pointer to
§6. The rest of the sentence (text only, one request at a time; the DSpark / n-gram / `--threads` /
tensor-parallel-off list) is kept.

**docs/MODELS.md** - the same wording class in the two ERNIE cells: the big table's hardware cell
("one GPU" -> "one GPU a layer - a `"gpu"` naming several cards splits the layers over them (no
tensor parallel)") and the Maya-XS row's "Runs on" cell (the same fix; the Maya-S / Maya-M cells say
"the same"). Judgment call, disclosed: that hardware cell's "V100 and newer" became "Pascal (a Tesla
P40 measured, #12) and newer" - the measurement now on the page, and the setup's own "any NVIDIA GPU
from Pascal 6.1 on" wording (saguaro.py's choose_ernie_quant), contradict "V100 and newer"; leaving it
would have made the row disagree with the section below it.

**saguaro.py** - untouched, per the plan. Checked: its ERNIE comments say "one GPU a layer" (the
config writer's `--tp 1` note, the calibrate sweep note) - correct, they stay; no ERNIE-facing
wording there reads as "one card in all" (grepped "one GPU" / "single GPU" near ernie: only the
correct comments).

### Step 3 - this report

Committed named-path, force-added past the shared info/exclude that names REPORT-*.md (the house
way); the PLAN stays uncommitted.

## 2. Files

Changed (4): docs/BENCHMARKS.md (+4 rows), docs/SPEEDS.md (+1 row, +footnote sentence),
docs/ERNIE55.md (§6 block, +46 lines; the §2 note reworded), docs/MODELS.md (the ERNIE big-table row,
the Maya-XS and Maya-M cells).

Checked, not changed: saguaro.py (no wording fix needed - 1), docs/GLM5-FLASH.md and docs/MODELS.md's
GLM section (no measured per-hardware speeds to add - 3), serve/qfn_engine.py and
engines/qfn/serve/server.py (untouched; the generated-file rule not engaged), CHANGELOG.md (3),
README.md (quotes no speeds since the redesign), tools/test_models_doc.py and
tools/test_docs_new_engines.py (read, not run - 4).

Scratch (gitignored, uncommitted): scratch/issue-{9,10,11,12}.json (the fetched issue texts),
scratch/check_tables.py (the table-column check).

## 3. Deliberate non-changes (scope)

- **No ERNIE column in docs/SPEEDS.md's table**: the page has one column per model and no ERNIE
  column; adding one would change the page's format for every row ("keep the pages' own formats").
  The ERNIE numbers are on ERNIE55.md §6 (the full detail incl. the chunk table), in BENCHMARKS.md's
  rows, and in MODELS.md's ERNIE section.
- **docs/GLM5-FLASH.md**: a study document; its only speed figures are §5's estimates, explicitly
  "study estimates, not measurements" - the plan's "if they list speeds" is not met, so nothing was
  added there. MODELS.md's GLM section likewise lists quant quality, not per-hardware speeds.
- **MODELS.md's big-table GLM hardware cell** ("measured with two P40s (#212)") names Project Maya's
  issue, not Saguaro's; the new GLM runs are carried by the SPEEDS.md / BENCHMARKS.md rows. Left.
- **No CHANGELOG entry**: the plan scopes the work to the named docs pages ("Commit docs only, named
  paths"); the 1.3.6 unreleased section is the manager's to extend if a docs note is wanted.
- **The bench lines' "DSpark, 33 % / 81 % of drafts accepted"** is recorded as reported (the issues'
  own words) even though ERNIE55.md and the engine (o.dspark = false, "a GGUF set has no draft
  blocks") say ERNIE drafts nothing; the reporter flagged the same discrepancy in #9. Recorded, not
  resolved (open question 2).

## 4. Tests run and their results

The plan names no test module, so none was run (the run rule: only the plan's modules, one at a
time). The change is docs-only: no code, no engine, no build, nothing that uses a card.

Verification done instead (CPU, in-worktree):

- scratch/check_tables.py - every markdown table in the four edited pages has consistent cell counts
  across all its rows (the new BENCHMARKS rows are 4 cells, the new SPEEDS row 9, the new ERNIE55
  tables 4 and 4): all four pages "all tables consistent".
- The new rows' cell counts checked individually (SPEEDS 9 cells; the four BENCHMARKS rows 4 each).
- Every figure re-read against the fetched issue texts (scratch/issue-*.json) before committing; no
  number in the docs is absent from them.
- The engine's `--tp` downgrade verified by reading src/ds4/ds4_model.cu (ernie_supported).
- Read the two existing CPU-only docs tests that read the edited pages - tools/test_models_doc.py
  (the Models page names what the setup offers) and tools/test_docs_new_engines.py (SPEEDS.md /
  MODELS.md quotes) - and confirmed by reading their assertions that the edits are additive and
  remove none of the strings they check. They were NOT run (the plan names none). The manager / CI
  may run them: `python tools/test_models_doc.py`, `python -m unittest tools.test_docs_new_engines`.

**GPU tests left to the manager: none** - the change is docs-only; nothing was built, nothing run, no
card touched, no nvidia-smi. (The community figures are the reporter's own runs on their own box.)

## 5. Open questions (for the manager)

1. Issue #9 asks whether ERNIE tensor parallel is wanted, and whether an outside contributor may take
   it (the DeepSeek path has it with a host all-reduce that works without P2P; ERNIE is held to
   `--tp 1` at the preflight - "tensor parallel stays out of this port"). The docs now say the layer
   split works and is intended; the TP question itself is untouched and unanswered.
2. The bench lines report "DSpark, 33 % / 81 % of drafts accepted" for ERNIE while ERNIE55.md and the
   engine say ERNIE drafts nothing (the reporter flagged it in #9). Recorded as reported in the docs;
   whether the bench mislabels the drafter or ERNIE gained one is for the engine owner.
3. Issue #9's `--bench` prompt figures on the layer split (9 tok/s at 2K, 8 at 8K, "prompt reuse
   seen") look wrong where the direct 35K read was 67 - possibly a bench / prompt-reuse bug under a
   layer split. Recorded in the docs as "the bench's prompt figures, not the read"; a card run would
   confirm.
4. Issue #9: `SAGUARO_DS4_PROF=1` / `SAGUARO_DS4_CPU_STATS=1` print zeros for every stage on ERNIE's
   decode path (the reporter's logs are attached in the issue) - the ERNIE decode path does not reach
   those timers; an instrumentation gap if a timing breakdown of ERNIE decode is ever wanted.
5. The GLM #10/#11 long runs needed the #8 workaround (`SAGUARO_GLM_ELASTIC_KV_GB=1.5`,
   `--vram-reserve-mib 2560`) - without it every 35-37K prompt failed 84 s into reading; the
   workaround costs nothing measurable on the bench. Whether #8 is fixed in 1.3.6 is outside this
   task; the rows note the workaround as the reporter gave it.
6. The reporter's machine (2x P40, 2x E5-2697 v2, 200 GB RAM) resembles BENCHMARKS.md's #4-row box
   (same GPUs/CPU/RAM); the docs keep them as separate rows because the reported version differs
   (1.3.4 vs 1.3.1) and the issue does not say they are one machine - merging them is a manager's
   call. SPEEDS.md likewise keeps the 200 GB row separate from the existing 256 GB 2x P40 row.