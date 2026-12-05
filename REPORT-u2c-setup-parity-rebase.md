# REPORT - u2c: u2b (setup parity gaps) rebased onto the current saguaro/dev

The plan: start from saguaro/dev, cherry-pick u2b's code commits (skipping the REPORT/REVIEW/FIX/PLAN files),
resolve keeping BOTH - dev's pipe/one-engine expectations and u2b's context/per-pair behaviour - and land the
plan's test bar green.  No GPU; no attribution lines; one commit per step.

## 1. What was done

The branch started at saguaro/dev's tip (787351163, already the merge-base with
`saguaro/q1-u2b-setup-parity-gaps` at b2b2f7157 + the three u2b steps), so the rebase is the three cherry-picks
of u2b's code commits, original messages kept (the repo's cherry-pick convention - no `-x` trailer, per
52eedd10d on the t4b rebase):

- `10fc70ebf` = u2b step 1 (8cdaa086d): the QFN split's recommended context is the YaRN reach (1048576, the live
  4 x T4 box's own) wherever the pinned K/V of a full context at the layout's default answers at once fits in the
  RAM the expert tier and the system leave; else the split's 262144; one card keeps its measured 65536.
  `qfn_fit.split_recommended_context` + `SPLIT_PARALLEL` + `ctx_label`, `plan()` hoists the budget above the
  context, the plan's lines say "1M"/"256K".
- `6e4f508c9` = u2b step 2 (4bd32e7e4): `MODELS["Maya-L"]` gains `"context": 1048576` ungated (the elastic caches
  make an unused context free at the load; the Mac keeps its measured 131072 via recommended_context's metal
  branch); `serve/test_think_budget.py` gains GlmMayaLContext; docs/MODELS.md says the new default.
- `823bc3522` = u2b step 3 (a1a4f2def): `ik2_config_path(gguf, cards)` names the config after the card selection
  too (`-gpu01` / `-gpu23`, a base-named config whose "gpu" is exactly these cards adopted in place, `cards=None`
  keeping the base name); `write_config_ik2` hands it pc's indices; docs/SETUP.md and docs/INKLING2-MINI.md say
  the new name.

u2b's report commit (2f33c8896, REPORT-u2b-setup-parity-gaps.md only) was skipped per the plan; the u2b branch
carries no other REPORT/REVIEW/FIX/PLAN files in its code commits.  Steps 2 and 3 cherry-picked clean (steps 2's
docs/MODELS.md and saguaro.py hunks and step 3's docs/SETUP.md and saguaro.py hunks auto-merged against dev's
newer versions - spot-checked: the Maya-L entry, recommended_context and ik2_config_path read whole).  The
whole rebase is 9 files, +234/-57:

    docs/INKLING2-MINI.md      docs/MODELS.md          docs/SETUP.md
    saguaro.py                 serve/test_think_budget.py
    tools/qfn_fit.py           tools/test_qfn_fit.py   tools/test_setup_ik2.py   tools/test_setup_qfn.py

## 2. The conflicts and how both sides were kept

The plan named tools/test_qfn_fit.py and tools/test_setup_qfn.py; both conflicted exactly as expected (dev's
k2 `--prefill-pipe auto` work since u2b's base).  tools/qfn_fit.py auto-merged (u2b's constants/plan() hunks and
dev's pipe_arg/pipe_seed + args hunk do not overlap) - verified by eye: `plan()` carries u2b's hoisted budget +
`split_recommended_context` and dev's `pipe_arg(...)` in the same args line.

1. **tools/test_qfn_fit.py, FourT4.test_the_live_split_ud_q4** - u2b changed the context expectation (262144 ->
   1048576) and added `assertIn("a 1M context", p["said"])`; dev changed the adjacent args line's pipe
   expectation ("1536" -> "auto:1536").  Kept both: context 1048576 + the 1M said, args `auto:1536`.
2. **tools/test_setup_qfn.py, LiveT4Parity.test_the_written_args_are_the_live_args** - u2b dropped
   `--max-context` from the machine_free exclusion (setup now recommends the live box's own 1048576) and asserts
   it; dev added `--prefill-pipe` to the exclusion (the config's `auto:<rate>` vs the live box's plain rate) and
   asserts `auto:` + the live rate.  Kept both: machine_free excludes the paths, `--vram-reserve-mib` and
   `--prefill-pipe` (not `--max-context`), then dev's pipe assertion and u2b's `--max-context == "1048576"`
   assertion (replacing dev's 262144).  The class docstring and `written()` (which now feeds write_config_qfn
   the plan's context) auto-merged to u2b's versions.
3. **tools/test_setup_qfn.py, Layouts1To4T4.test_four_t4s_256_gb_ud_q4_is_the_pinned_live_config** - the same
   pair on the machine_free lambda: kept both exclusions minus `--max-context` (paths, `--vram-reserve-mib`,
   `--prefill-pipe`), with u2b's explicit `--max-context == "1048576"` assertion and dev's
   `--prefill-pipe == "auto:1536"` assertion both present.

The rest of both files auto-merged whole: u2b's SplitContext1M, the Layouts1To4T4 context row (65536 one card /
1048576 at 256 GB / 262144 at 96 GB) beside dev's pipe row (`auto:1536` / `auto:6144` / `auto`), dev's PipeArg
class and NvidiaConfig `auto:1536` row, dev's SessionSaves and bench-log tests.  Nothing of dev's
pipe/one-engine code changed (the rebase diff touches no prefill-pipe identifier; saguaro.py's
RESIDENT_PREFILL_PIPE at :10746 and the fitted-once/pipe-seed code are untouched).

## 3. Tests run and their results (the plan's bar, one module at a time, TMPDIR=scratch/tmp, no GPU)

All 20 modules the plan names, on the final tree:

- OK (16 of the 18 `tools/test_setup_*.py`): `all_gpus` 4, `amd` 37, `buildlog` 6, `data_folder` 14, `download` 5,
  `ds4` 84, `hy4` 35, `ik2` 70 (step 3's per-pair shapes), `intel` 14, `memlock` 9, `mm3` 31, `qfn` 187 (+1 skip
  - the pre-existing `ref/live-ud-q4.json` check, `ref/` not in the repo), `qwen4` 95, `server_settings` 11,
  `tui` 25, `vswhere` 10.
- OK: `tools.test_qfn_fit` 54 (u2b's 53 + dev's PipeArg).
- `dash` 45: not green, all pre-existing - run 1 failed 6 (the 3 GraphModes braille goldens + IdleScreen + two
  Start tests), run 2 failed exactly the 4 the u2b report documents as allowed (the 3 braille goldens + the
  flapping maya-tabs Start test).  A/B'd against the dev base in a throwaway `scratch/basewt` worktree (removed
  after): the base failed 6 too - the same 3 braille goldens and both Start tests, plus an Attach test that did
  not fail on this tree's run 1 - so the non-braille failures are timing flakes that move between runs and
  trees; the rebase touches no dash/TUI code.
- `ling` 37: 1 failure, `Steps.test_model_step_checks_the_sha256` - the pre-existing intermittent ZFS sha256
  flake the u2b report documents (`.maya-verified.json` caches on size + mtime and this box's ZFS has coarse mtime
  ticks).  Intermittent here too (fail, fail, pass over three runs on this tree) and it reproduces identically at
  the base (4/4 base runs, same test, same assertion); the rebase touches no sha256, model-step or ling path.
- `tools.test_settings_doc` 5: 1 failure, `test_server_and_installer_reads_are_documented` -
  `SAGUARO_UPDATE_REEXEC` (read at saguaro.py:3634) has no row in docs/SETTINGS.md.  Pre-existing dev-side, not
  from this rebase: the read arrived with 0910c2318 ("update: continue as the checked-out version's saguaro.py",
  third from dev's tip), which added no SETTINGS.md row, and the failure reproduces byte-identically at the base
  (787351163) in the scratch/basewt worktree.  The plan's bar says green, but it is red on dev itself for a
  reason unrelated to u2b; left as-is rather than widening the rebase - the manager's call (section 5, Q1).

The base A/B runs used the same venv and TMPDIR; logs are under `scratch/` (bar-*.log, base-*.log,
mine-ling-*.log), untracked.

Not run, per the run rule (only the plan's modules): u2b's own due-diligence modules `serve.test_think_budget`
(step 2's GlmMayaLContext) and `tools.test_maya_models` - neither is named in the plan; their files cherry-picked
clean (dev touches neither), and the setup paths step 2 could affect ran green above (download, amd, tui, dash's
non-flaky set).  No GPU work of any kind was run.

## 4. GPU tests owed to the manager (none were run here)

Carried from the u2b report's section 7 (unchanged by the rebase), plus the one interaction the rebase creates:

- One start + a short prompt + a stop per written config on the T4 box, each against its real engine:
  - QFN UD-Q4_K_XL and Q8_0 at the new 1M default - and now together with dev's `--prefill-pipe auto:<rate>`
    (the rebase keeps both): a fresh config's start is the run that confirms the engine measures the pipe at 1M
    and the YaRN 4x path holds there (the live box ran 1M with a hand-raised config; a fresh config's start is
    the confirmation).
  - GLM Maya-L at 1M (docs/BENCHMARKS.md:23 is the measurement; a fresh `saguaro-l.json` start confirms the
    written config - and with `SAGUARO_GLM_ELASTIC` unset, the 0 MiB-pinned-at-load INFO line).
  - Inkling `-gpu01` and `-gpu23` (the two-pair shape, both starts on the one box).
  - The adoption path on a machine whose setup wrote the base-named Inkling config (its next start reads the
    adopted file).
- The ledger migration rehearsal from U2 section 5 still stands (unchanged by u2b/u2c).

## 5. Open questions (the manager's and the owner's calls)

1. **`tools/test_settings_doc` is red on dev itself** (new, section 3): `SAGUARO_UPDATE_REEXEC` (0910c2318) has
   no SETTINGS.md row.  One line in docs/SETTINGS.md would green it; it is dev-side and outside this rebase's
   scope, so it was left - say the word and it goes in as its own dev commit.
2. **The live diff still needs access** (u2b Q1, carried): `/opt/llm/saguaro/configs/*` is outside the worktree;
   diff each live config against a fresh setup's output.  u2b removed UD-Q4's one tuning delta
   (`--max-context`); the rebase adds dev's `--prefill-pipe auto:1536` beside it - the live box's config holds a
   plain `1536`, so a re-setup there would change the pipe flag's form too (the engine measures either way).
3. **DeepSeek's GSQ-RCO IQ2_XS pins** (u2b Q2, carried): the setup's table cannot produce the exact live file
   without its pins; the repo carries none for a DS4 GSQ-RCO repo.
4. **The other Maya quants' context** (u2b Q3, carried): the elastic path is per-engine, so Maya-S / S24 / M /
   M-Derisked could ask for the 1M reach too; step 2 scoped Maya-L, the live quant.
5. **The QFN 512K band** (u2b Q4, carried): where 1M's pinned K/V does not fit but 512K's does, the split still
   recommends 256K; `split_recommended_context` is the one place if the owner wants the ladder.
6. **The ledger's state-file location** (u2b Q5, carried) and **the live box's `--vram-reserve-mib` 700 vs the
   display rule's 512** (u2b Q6, carried): both stand as the u2b report left them.

## 6. Notes

- No CHANGELOG entry: the plan does not ask for one (u2b's went in as U2's changelog pass's sibling, b2b2f7157);
  a u2c line belongs to the release's changelog pass if the manager wants one.
- This report is force-added past the ambient exclude (`REPORT-*.md`), per the run instructions and the house
  convention (the u2b report did the same).
- Commits: one per cherry-pick with the original message, then this report; `git add` named the changed files
  only; no attribution lines; nothing outside the worktree was read, listed or written (the base A/B ran in a
  throwaway `scratch/basewt` worktree, removed after; logs under `scratch/`, untracked).