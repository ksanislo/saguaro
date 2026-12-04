# REPORT - D4: docs/TUNING.md + docs/MODELS.md, Qwen4 on several GPUs (1.2.11-1.2.13)

Plan: `./PLAN-d4-tuning-qwen4.md`. Role: coder. Docs-only; no GPU, no engine, no code. Carried out step by step and
committed per section. Base: `saguaro/dev` at `aef295ff3`.

## What changed

A Qwen4-35B-A3B-on-several-GPUs section was added to the tuning guide and the model page's Qwen4 section was brought up
to the 1.2.11-1.2.13 features, citing only numbers that are in the CHANGELOG (each with its machine), per the plan's
citation rule.

**docs/TUNING.md** (new `### Qwen4-35B-A3B on several GPUs` subsection under "## 2. By machine shape", right after the
layer-split subsection; +50 lines):

- `--split-gpus N` / `--split-layers`: every card of a matching box, the fewest that hold the experts on mixed cards;
  each card keeps its layers' hottest experts and K/V, the rest computed on the CPU from RAM; T4 clocks locked for any
  split (CHANGELOG 1.2.10).
- The measured 4x Tesla T4 curve (clocks locked, UD-Q4_K_XL), alone / two chats: **33.3 / 54.6** one card,
  **46.1 / 81.0** two, **47.8 / 83.7** four (CHANGELOG 1.2.10); since 1.2.11 every expert fits in VRAM on 2 T4s and
  ~1 GB more per card (`SAGUARO_Q36_VRAM_LEDGER=1`).
- The 1.2.12 uneven-split fix: the MMQ row-table pad (4096 spare entries, 32 KB a card, answers unchanged;
  `SAGUARO_Q36_MMQ_PAD=0` is the crash repro).
- Drafting on a split (1.2.11): MTP block on the last card, on for one conversation alone (`--mtp 3`), **1.28-1.31x**
  alone on 4x T4; since 1.2.13 **1.42x** over no drafting (`--draft-vocab` first 65536 token ids, chain on the GPU);
  several together do not draft - broke even - so the setup writes `SAGUARO_Q36_MTP_BATCH_MAX=0` for a MoE split
  (engine default 4).
- Pipelined conversations (1.2.13): `"parallel"` / `--batch N`, each GPU on another conversation's window
  (`SAGUARO_Q36_PIPE=n`, default 4 with the head split else 2, `0` off); on 4x T4 counted together **1.22x** at 2,
  **1.38x** at 4, **1.70x** at 8 (8 conversations **144 -> 253** tok/s), same text.
- The head split (1.2.13): output head over the last two cards on P2P (`SAGUARO_Q36_HEAD_SPLIT`, on by default then,
  f = 0.5); **+4.5%** alone, **+19%** at four on 4x T4.
- Diagnosis knobs (`SAGUARO_Q36_VRAM_LEDGER=1`, `SAGUARO_Q36_MTP_TRACE=3`).
- int8 K/V (~15 KB a position vs ~46 KB; `SAGUARO_Q36_KV=f32` changes the answers), the `--kv-resident 32768` RAM spill
  past 32K (same bytes, same answer), and the 1M context (menu 32768-1048576; **1M on one T4 with 64 GB of RAM**)
  (CHANGELOG 1.2.10).
- Cross-references added in **section 3** ("Several conversations at once" - the Qwen4 pipelined curve) and **section 4**
  ("Per engine" - a Qwen4-35B-A3B bullet pointing at the new section and the SETTINGS.md anchor).

**docs/MODELS.md** (two bullets in the Qwen4 section edited; the 1.2.10 curve and the int8 K/V / `--kv-resident` / 1M
"What it needs" bullet are unchanged):

- Engine-path bullet: dropped the stale "no drafting while split"; added the 1.2.13 split features with their CHANGELOG
  numbers (pipelined `SAGUARO_Q36_PIPE` 1.22x / 1.38x / 1.70x, 144 -> 253 tok/s at 8; head split `SAGUARO_Q36_HEAD_SPLIT`
  +4.5 % / +19 % on P2P) and a pointer to the new TUNING.md section.
- Drafting bullet: replaced "and while split" with the split-drafting reality - one conversation alone drafts (1.2.11:
  4 T4s 1.28-1.31x, same text; since 1.2.13 1.42x via `--draft-vocab`'s 65536-token head and the on-GPU chain), several
  together broke even so the setup writes `SAGUARO_Q36_MTP_BATCH_MAX=0` for a MoE split.

## Files

- `docs/TUNING.md` (modified, +50 lines)
- `docs/MODELS.md` (modified, two bullets)
- `REPORT-d4-tuning-qwen4.md` (this file; force-added past the shared `REPORT-*.md` exclude, the house way)

No code, no `serve/qfn_engine.py`, no `engines/qfn/serve/server.py`, no engine or GPU binary touched. No temp files
(`scratch/` unused - pure doc edits).

## Tests run and their results

Only the module the plan names, run one at a time (per the run rules):

- `tools/test_tuning_doc.py` (with `/opt/llm/saguaro/.venv/bin/python`) - run twice: once after the TUNING.md edit and
  once as the final check against the committed tree. Both runs: **3 tests OK** -
  `test_env_names_are_documented`, `test_flags_are_real`, `test_anchor_links_land`. Every `SAGUARO_Q36_*` / `--flag`
  the new section names has a row in `docs/SETTINGS.md` (or is a real `saguaro.py` option), and the SETTINGS.md /
  MODELS.md anchor links land on real headings. No other test module was run (the plan names none).

The MODELS.md anchor `TUNING.md#qwen4-35b-a3b-on-several-gpus` and the in-page `#qwen4-35b-a3b-on-several-gpus` links
were checked by hand against the new heading's GitHub slug (no automated test covers MODELS.md or in-page anchors).

## Commits

- `365cd5280` docs: TUNING.md - a Qwen4-35B-A3B on several GPUs section (the 1.2.11-1.2.13 features)
- `bc4de4c02` docs: MODELS.md - Qwen4 on several GPUs brought up to 1.2.13 (the plan's second file)
- (this report) docs: REPORT-d4-tuning-qwen4.md

No Co-Authored-By / Claude-Session / Assisted-by trailers; each commit `git add`ed only its own file(s).

## GPU tests left to the manager

**None.** This is a documentation-only change: no GPU code, no engine build, no CUDA/HIP test binary, no engine run,
no `nvidia-smi`. There is nothing to run on a card. (The run's own constraint - no GPU - was respected throughout.)

## Open questions

1. **The plan's measured curve is not in the citable sources.** The plan asks for "the measured curve on 4 T4s
   (1 ~58 tok/s / 74 drafting, 2 ~108, 4 ~175, 8 ~252 tok/s together)" but also says "Cite only numbers that are in the
   CHANGELOG / SPEEDS / BENCHMARKS (say the machine)." Those five numbers (58 / 74 / 108 / 175 / 252) appear in
   **none** of CHANGELOG, SPEEDS.md or BENCHMARKS.md - nor anywhere in this worktree or its git history (searched
   `git log --all -S` for each, all branches; BENCHMARKS.md has no Qwen4 row at all and SPEEDS.md's Qwen4 T4 cells are
   empty). So, following the plan's own citation rule, I did **not** cite them and instead gave the documented curve:
   the 1.2.10 per-card numbers (33.3/54.6, 46.1/81.0, 47.8/83.7) and the 1.2.13 pipelined multipliers (1.22x / 1.38x /
   1.70x; 144 -> 253 tok/s at 8). Two of the plan's figures line up with documented ones - its 8-chat ~252 is the
   CHANGELOG's "253 tokens/s" at 8 conversations, and 74/58 ~= 1.28 matches the 1.2.11 solo-drafting multiplier
   (1.28-1.31x) - but the absolutes 58 / 108 / 175 are not documented anywhere I can cite. **If the manager has a T4
   bench report carrying 58 / 74 / 108 / 175 / 252, point me at it (or commit it) and I will fold that curve in as the
   "what to expect" row;** otherwise the section stands on the CHANGELOG numbers.
2. **SPEEDS.md Qwen4 cells.** SPEEDS.md's Qwen4-35B-A3B column is empty for the T4 rows ("fill in as each machine's run
   is made"). The plan does not name SPEEDS.md as an edit target (title: TUNING.md + MODELS.md; body: "Add to
   docs/TUNING.md a Qwen4 section"), so I left it. Natural follow-up: put the 1.2.10 4x T4 numbers (33.3/54.6 etc.) in
   the 4x Tesla T4 Qwen4 cell - say the word and it is a one-cell change.
3. **BENCHMARKS.md has no Qwen4 row.** The plan lists BENCHMARKS.md as a citation source, but it carries no Qwen4
   figures, so the new section cites the CHANGELOG (and SETTINGS.md for the switch defaults). Adding a Qwen4 BENCHMARKS
   row is a separate task, not in this plan.
4. **MODELS.md scope.** The plan's title names "docs/TUNING.md + docs/MODELS.md" but its body only says "Add to
   docs/TUNING.md a Qwen4 section." I read the MODELS.md part as "bring its Qwen4 section (which was stale - 'no
   drafting while split', and missing the 1.2.13 features) up to 1.2.11-1.2.13 and link the new TUNING section" - a
   minimal, factual two-bullet update, not a rewrite. If a larger MODELS.md change was intended, tell me and I will
   expand it.
5. **`--draft-vocab` default wording.** CHANGELOG 1.2.13 says the draft head reads "the first 65536 token ids";
   SETTINGS.md's `--draft-vocab` row lists the default as "all". I followed the CHANGELOG (the plan's named source) for
   the 1.2.13 feature description and did not claim a default. Worth a look if the two are meant to agree.