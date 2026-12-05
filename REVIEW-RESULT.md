# REVIEW-RESULT - t4b: t4's Qwen4 fit model rebased onto saguaro/dev

**Verdict: MERGE-WITH-NITS** - no blocking finding. The two nits below are informational; one is disclosed by the
report itself. Everything the brief asks to check was checked, and every number and test claim in
REPORT-t4b-qwen4-fit-rebase.md was re-verified on this tree (CPU-only; no GPU touched).

Scope reviewed: `git diff 4d9f70d28..HEAD` - `52eedd10d` (t4's `200e0827b` cherry-picked, 7 code files) and
`b2dc47862` (the report), against PLAN-t4b-qwen4-fit-rebase.md.

## What was verified

**Scope and generated files.** The diff touches exactly the files the plan names (`saguaro.py`, `tools/qwen4_fit.py`,
`docs/MODELS.md` conflicted; `tools/qwen4/models.json`, `tools/qwen4_dayone.py`, `tools/maya_quants.py`,
`tools/test_setup_qwen4.py` auto-merged) plus the report. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are
untouched in the diff (empty `git diff` for both) - no engine change, so there is nothing to extract; the
source + generator rule is not engaged.

**Conflict resolutions, audited against both parents.** `tools/qwen4_fit.py` vs t4's original (`200e0827b`) differs
only in the one-engine naming and the dropped `NO_METAL` guard - the guard came from t4's old base
(`ddb3c6902:51`), dev's tip removed it with the one-engine merge, and the rebase keeps dev's side: no `NO_METAL`
reference remains anywhere in the tree. The `metal_kv_gib` conflict (tools/qwen4_fit.py:340-345) keeps dev's docstring
and t4's inlined geometry; the defaults (2 heads, 256) are the old `RUNTIME_KV_GEOMETRY` numbers and the catalog's
35b-a3b geometry carries neither key, so the Metal figures do not move. `saguaro.py` keeps dev's side whole:
`fitted` is computed once (saguaro.py:10731) and reused for the `--prefill-pipe` seed (saguaro.py:10737-10739,
`MEASURED_PREFILL_PIPE` on 4x T4 / `RESIDENT_PREFILL_PIPE` when every expert is in VRAM / else "1", through
`QF.pipe_arg`) and for `default_parallel` (saguaro.py:10756); t4's side lands where the two meet - the `path`
parameter gone from the fit/max_cards/default_context calls, `"qwen4_path": "compiled"` as the installer literal
(saguaro.py:10798, 11128) where dev's `path` variable went, and the `qwen4_engine` key gone (it survives only inside
dev's `migrate_qwen4_engine`, saguaro.py:13102-13109, which pops it). `tools/qwen4_dayone.py` and
`tools/maya_quants.py` are byte-identical to t4's originals; dayone's `paths` dict feeds only its dry-run output
(tools/qwen4_dayone.py:321), and `maya_quants.qwen4_catalog` reads at call time (tools/maya_quants.py:250-252), so
the tests' catalog patching works.

**Feature OFF is unchanged.** Every hunk is inside the Qwen4 family's paths. The only shared code touched is the
unknown-`--model` error string (saguaro.py:12996-13000), which intentionally stops listing the dropped `qwen4-27b` /
`qwen4-flash`; other families' setup paths are byte-identical. No caller of the deleted fit API (`runtime*`,
`KV_SHARE`, `path_of`, `has_ple`, `spills`, `SPILL_SLOTS_GIB`, `max_cards(..., path)`, `default_context(..., path=)`)
remains in `saguaro.py` or `tools/` (grepped).

**Locks / threads / stdout.** The diff adds no lock, no thread and no print; the `ok()`/`warn()` lines in
`write_config_qwen4` are dev's, untouched. No interleaving or nested-acquire surface.

**Tests really exercise the change.** Ran the plan's list, one module at a time, CPU-only:
`python -m unittest tools.test_setup_qwen4` - **94 tests, OK**; `python -m unittest tools.test_setup_qfn` -
**181 tests, OK**, the 1 skip the pre-existing "ref/ is not in the checkout"; `test_qwen4_fit*` matches no module
(repo-wide `find`, as the report says - the fit's tests live in test_setup_qwen4). The method arithmetic checks out
(base 93 at `ddb3c6902`, dev tip 95, HEAD 94). The resolved conflict points carry assertions: the installer literals
(`"qwen4_path": "compiled"`, `assertNotIn("qwen4_engine")`, tools/test_setup_qwen4.py:744, 1144), the pipe seeds on
the fitted-reuse path (`auto:500` on the 2x P40 vram split, `auto:1536` on 4x T4, tools/test_setup_qwen4.py:562, 726),
the signature changes (`max_cards`/`default_context` without `path`), the dropped names (`qwen4-27b` / `qwen4-flash`
resolve to None, tools/test_setup_qwen4.py:466-467), and the dense/one-engine paths via the `next_model()` synthetic
catalog. `py_compile` clean on all edited files; `tools/qwen4/models.json` parses.

**Numbers re-run independently.** `scratch/fit_numbers.py` re-executed here reproduces the report's AFTER column
exactly (4x T4 vram 0.0 / 2.5 / 1048576 / 8; P40 ram 1.43 / 3.7 / 1048576 / 1; 9070 XT ram 9.43 / 3.7 / 1048576 / 1 -
UD-Q4_K_XL and `--kv-resident 32768` throughout), and `scratch/before_numbers.py` re-executed over `scratch/base/`
(whose three files are byte-identical to `ddb3c6902`'s, diffed) reproduces the BEFORE column. Both columns equal
t4's report's tables read from git (`502e96cbb:REPORT-t4-qwen4-fit-compiled.md`). The 15 GB-card / 32 GB-RAM case was
recomputed by direct calls: spill 10.43 + engram 10.73 + 8 headroom + 2.58 pinned K/V at 256K = 31.74 <= 32 ->
`ram_holds` True, `best_quant` ud-q4_k_xl, `default_context` 524288. `fitted["where"]` is unchanged on all three
hosts (vram / ram / ram), so the pipe seeds do not move. MODELS.md's table is line-identical to
`python tools/qwen4_fit.py --table` on this tree (diffed). The M2 Max column's change from "no engine" to fit values
is not this rebase's doing: the dev tip's own `table()` emits the same values (its code run from git here) - the old
doc cell was stale, and the regenerated table corrects it.

**Paths and secrets.** No path outside the repo is read or written by the changed code (the `/opt/llm/models` line in
qwen4_dayone.py's docstring is a pre-existing example, unchanged; the tests' `/tmp/x` is the pre-existing mocked
`subprocess` pattern). No secret or token appears in the diff. Neither commit message carries an attribution line.

**Report accuracy.** Every claim checked above; the follow-ups are real and pre-existing: MODELS.md:446-452 still
cites `SAGUARO_Q36_MTP_BATCH_MAX` and "the runtime driver lends no VRAM", TUNING.md:89,108 is q36-era,
docs/SETUP.md:430 still calls the compiled build `saguaro-qfn-qwen4` (dev-side), and `installer.qwen4_path` is
write-only - written at saguaro.py:10798 and 11128, read nowhere (grepped).

## Findings

### Blocking

None.

### Nits (no action owed before merge)

- **N1** - `52eedd10d` keeps t4's original commit message, whose text names the retired `saguaro-qwen4-qwen4` engine
  and points at `REPORT-t4-qwen4-fit-compiled.md`, a file that lives on t4's branch, not this one. Inherent to the
  cherry-pick the plan ordered, and disclosed by the report's §4; this file and the report are the record here.
- **N2** - The interactive `set_up_qwen4()` (saguaro.py:10840-10870) has no direct unit test on either parent - the
  suite covers `set_up_qwen4_mac`, `write_config_qwen4` and `qwen4_choice`. The rebase's two changed lines there are
  call-site updates to APIs that are directly tested with the same signatures (tools/test_setup_qwen4.py's `Context`
  class), so the gap is pre-existing structure, not a regression - but it is the one place the diff changes that no
  test executes end to end.

### Pre-existing follow-ups (listed by the report, not introduced here)

- The stale-doc items of t4's §5 (MODELS.md's Drafting/Saved-conversations bullets, TUNING.md's Qwen4 section, the
  engine's `SAGUARO_QWEN4_PATH` read, the write-only `installer.qwen4_path`) and dev-side `docs/SETUP.md:430`.

## GPU tests left to the manager (none run here, per the plan)

- Optional confirmation on any Qwen4 host after a pull: `./saguaro.sh --setup --model qwen4-35b-a3b --yes` should
  recommend context 1048576, write `"qwen4_path": "compiled"` and no `"qwen4_engine"` key; on the 4x T4 box the split
  `11,22,33` with `--prefill-pipe auto:1536`; on a 15 GB-card / 32 GB-RAM box, if one exists, UD-Q4_K_XL at 524288.
- The one-engine merge's own engine-side GPU test (saguaro-qfn running Qwen4-35B-A3B on CUDA / HIP / Metal, and the
  `migrate_qwen4_engine` / `qwen4_mac_retired` / `qwen4_mac_vision` config rewrites) - dev's merge's obligation, not
  this rebase's; nothing here changes the engine, its arguments or production's layer splits and `--parallel`.