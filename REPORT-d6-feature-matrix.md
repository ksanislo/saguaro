# D6 report - docs/FEATURES.md: every engine feature we have built, per engine, from the commits

Plan: `PLAN-d6-feature-matrix.md` (base `saguaro/dev` @ `5f32e9315`). Role: coder. Done unattended; five commits,
one per plan step, named files only, no trailers.

## What changed

`docs/FEATURES.md` (new, 667 lines) in the plan's three sections, plus the two links and this report:

1. **`576f1cf21` - header + "QFN - the reference engine"** (the plan's PRIORITY): every feature, switch and
   behaviour of `engines/qfn` + the `serve/qfn_engine.py` driver + the config keys, grouped by area (prompt reads,
   decode/drafting, memory/KV, conversations, several GPUs, pictures, server/API, setup/fit, hardware tuning), each
   with how it works in one line and where (commit hash + file, or the SETTINGS.md table row). Sources walked:
   `scratch/log_engines_qfn.txt` (428 commits, the whole post-import history), `docs/SETTINGS.md`'s QFN section
   (lines 2188-2481: the env table, the Turing/Volta/Pascal switch tables, the args table, the config-keys table,
   the CYBER-FROST section), `tools/qfn_fit.py`'s env classes, the CHANGELOG's Saguaro 1.2.x/1.3.0 sections.
2. **`4e3b65944` - the feature matrix**: the union of every feature built in any engine. Columns QFN, Qwen4, GLM,
   DeepSeek, MiniMax, Hy4, Inkling, Ling; rows grouped per the plan (prompt reads, decode, memory, conversations,
   several GPUs, pictures, server/reporting, setup, hardware), each row tagged [contract] (user-visible behaviour
   every engine should have - the product contract) or [model] (model-specific, why given). Every `yes` cites a
   commit or a CHANGELOG version/section; cells without a citation are `?` and all of them are listed together at
   the end of the section (the plan's rule). The Metal (Mac) builds have their own table (QFN, Qwen4, GLM, Inkling;
   DS4/MM3/Hy4/Ling declared NVIDIA/AMD-only by METAL.md). Per-engine logs walked: `scratch/log_src_core.txt`,
   `log_src_ds4.txt`, `log_src_mm3.txt`, `log_src_hy4.txt`, `log_src_ik2.txt`, `log_src_ling.txt`, `log_serve.txt`.
3. **`2f288e5c0` - "Dropped work"**: 17 ranked gaps (worst user-visible first), each with what is missing, the
   reference implementation to port from (engine + commit + file), an hours estimate and the user impact - the work
   queue. Top of the list: Hy4 one-conversation-at-a-time, Ling's one-GPU `--parallel`, Qwen4's missing layer
   pause / checkpoint spread / vision lend / Turbo (the live comparison), Hy4's saves-off-by-default and
   pictures-not-saved, GLM's not-taken TP, Turbo missing on Hy4/Inkling/Qwen4, the QFN-only contract rows
   (VRAM give-way, equal chunks, crash page), and the verification debt (card runs owed, not code). Ends with the
   Qwen4-vs-QFN summary: what Qwen4 already has against the reference and what it still lacks.
4. **`d433f8e5f` - the links**: `docs/NEW-MODEL-CHECKLIST.md`'s top now names FEATURES.md as "the feature list to
   compare against" (row-by-row check; an unfillable row is a gap to port, not a new build); README's docs nav has
   a Features link. `python -m unittest tools.test_readme_models` run after: OK (1 test).

## Files

- `docs/FEATURES.md` (new)
- `docs/NEW-MODEL-CHECKLIST.md` (one paragraph at the top)
- `README.md` (one nav link)
- `REPORT-d6-feature-matrix.md` (this file, `-f` past the shared `REPORT-*.md` exclude, the house way)

## Tests

- `python -m unittest tools.test_readme_models` - the plan's named module - **OK** (README "## Tested on" table
  still has a row per FAMILIES entry; the nav link does not touch it).
- No other tests: the task is docs-only. No engine code, no `serve/qfn_engine.py` (untouched, so the generator
  owes nothing), no build.

## Deviations and notes

- **The live QFN config was not read.** The plan names
  `/opt/llm/saguaro/configs/Qwen3.8-Flash-Next-UD-Q4_K_XL.json`; that path is outside the worktree and the
  operator's rules forbid reading outside it. Its contents are mirrored in-tree by `tools/qfn_fit.py`
  (`T4_ENV`, `T4_ONLY_ENV`, `GENERIC_ENV`, `PASCAL_ENV`, `SPLIT_ENV`, `TOPOLOGY_ENV` - "the live configs' T4
  tuning env", lines 85-134) and `saguaro.py`'s `write_config_qfn` (line 9313), and every arg/env key those write
  is covered in the QFN section; the deviation is stated in FEATURES.md's sources note so a reader knows.
- **REPORT-a4.md - corrected in the fix round.** This bullet originally claimed the a4 report "had not landed (not
  in the worktree, not in `git log --all`)". False: `git reflog show saguaro/q1-a4-checklist-audit` shows the report
  committed at `2ac594512` (2026-12-04 16:19:21) and reviewed at `7ff1ba8d3` (16:29:37), both before this round's
  first commit (`576f1cf21`, 17:31:17); `git log --all` lists it from 16:19 on, and it reads in-worktree with
  `git show saguaro/q1-a4-checklist-audit:REPORT-a4-checklist-audit.md`. The fix round folds it in: the matrix
  cells, the `?` list and the Dropped work ranking (items 2-9 are a4's ranked gaps; the old items renumbered) -
  see FIX-REPORT.md.
- **docs/PERF-LEDGER.md does not exist** in this tree (the plan said "if present"); noted in FEATURES.md's intro.
- **`?` cells are honest gaps in the citation base**, not unknown features: the engines' older histories live in
  the upstream Project Maya/Strata CHANGELOG sections (v1.0.0-v1.1.90) and in code comments; the `?` list at the
  end of the matrix section is the verification work queue for a future round (it is large for GLM/DS4/MM3 because
  their feature commits predate the Saguaro rename and sit in upstream-named commits).
- The engine logs used are in `scratch/` (gitignored): `log_engines_qfn.txt`, `log_src_core.txt` (GLM),
  `log_src_ds4.txt`, `log_src_mm3.txt`, `log_src_hy4.txt`, `log_src_ik2.txt`, `log_src_ling.txt`, `log_serve.txt`.

## For the manager

- **No GPU work was done and none is owed by this task** - docs only, one CPU test module run. No CUDA/HIP test
  binaries, no engine runs, no `nvidia-smi`, no path outside the worktree read or written (the forbidden config
  path above was not touched).
- The card-side items the matrix surfaced (Dropped work item 17 - item 26 after the fix round's a4 fold-in
  renumbering) are yours when cards are free: Ling past the
  trained 262144 (offered since 1.2.8, no card run yet), MiniMax past 256K end to end, Hy4 pictures on Tesla T4s,
  the Volta sm_70 series confirmation, and the Pascal twins via `tools/card_tests/p40_sweep.sh`.
- The Dropped work list is ranked and sized; items 1-10 are the ones that change what a user sees per model.

## Open questions

- Whether a future round should chase the `?` cells from the engines' pre-rename histories (the upstream
  v1.0.0-v1.1.90 CHANGELOG sections and the `pr/` merge subjects name most of them) - the citations exist, they
  are just not yet pinned per cell.
- Whether the Dropped work's hour estimates should be re-estimated against the a4 audit's code-level findings
  when REPORT-a4.md lands.