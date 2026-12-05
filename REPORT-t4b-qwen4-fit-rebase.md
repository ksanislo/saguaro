# REPORT - t4b: t4's Qwen4 fit model rebased onto saguaro/dev (one-engine + prefill-pipe)

Base: saguaro/dev's tip `4d9f70d28` (the one-engine merge: one saguaro-qfn for Flash-Next and Qwen4 on every backend,
the separate Qwen4 build and the qwen4 path/geo parameters gone, `migrate_qwen4_engine` in; plus the issue #4 merge,
`--prefill-pipe auto` seeded by `RESIDENT_PREFILL_PIPE` on resident splits).  Branch
`saguaro/q1-t4b-qwen4-fit-rebase`, one commit: `52eedd10d` - t4's code commit `200e0827b` cherry-picked (its report
commit `502e96cbb` skipped, per the plan).  Conflicts exactly where the plan said: `saguaro.py`, `tools/qwen4_fit.py`,
`docs/MODELS.md`; `tools/qwen4/models.json`, `tools/qwen4_dayone.py`, `tools/maya_quants.py` and
`tools/test_setup_qwen4.py` auto-merged.  Resolved keeping BOTH: dev's one-engine + pipe code and t4's fit model.
No GPU run, no attribution lines, `serve/qfn_engine.py` untouched (no engine change, nothing to extract); every
number below comes from CPU-only scripts in `scratch/` (gitignored).

## 1. The resolutions, file by file

**`tools/qwen4_fit.py`** - t4's rewrite applied whole (the runtime driver's constants and functions gone: `KV_SHARE`,
`RUNTIME_KV_GEOMETRY`, `RUNTIME_CONTEXTS`, `RUNTIME_KV_RESIDENT`, `SPILL_SLOTS_GIB`, `runtime*`, `spills`, `path_of`,
`has_ple`, the `path` parameters; `kv_pinned_gib`, the new `default_context`, `ram_holds` and `fit` in).  The one
conflict was `metal_kv_gib`: dev had reworded its docstring (the Metal engine is retired), t4 had inlined the geometry
defaults its body took from `RUNTIME_KV_GEOMETRY`.  Kept both: dev's docstring, t4's body - the defaults (2 heads x
256) are the same numbers, so the Mac's fit does not move.

**`saguaro.py`** - dev's side kept whole: `write_config_qwen4`'s single `fitted = Q4F.fit(...)` computed before the
split args and reused for both the `--prefill-pipe` seed and `default_parallel`, the issue #4 seeding (4 x T4's
measured `MEASURED_PREFILL_PIPE`; any other split with every expert in VRAM `RESIDENT_PREFILL_PIPE`; else "1", through
`QF.pipe_arg`), `merge_env`, the `qwen4_engine` installer key gone, `qwen4_engine_path`'s `exe` parameter (default
saguaro-qfn), `set_up_qwen4_mac`, the QFN_TARGET builds and the `migrate_qwen4_engine` / `qwen4_mac_retired` /
`migrate_qwen4_mac_vision` migrations.  t4's side kept: `path` gone from the `Q4F.fit` / `Q4F.max_cards` /
`Q4F.default_context` calls (the parameter is deleted with the driver), `"qwen4_path": "compiled"` as the installer's
literal (dev's `path` variable went with the one-engine merge - the two changes meet here: the literal replaces it),
`qwen4_about()` and the `--model` error listing `qwen4-35b-a3b` alone.  The Qwen4 section comment is t4's
compiled-only text with the engine named `saguaro-qfn` (t4's `saguaro-qfn-qwen4` is no longer a build in this tree).

**`docs/MODELS.md`** - t4's regenerated fit table (verified identical to `python tools/qwen4_fit.py --table` on this
tree), t4's intro / "Engine" / "What it needs" bullets and the TOC line, with the engine named `saguaro-qfn`
(`--print-path` asked of saguaro-qfn, the one engine) and dev's Mac sentence ("QFN's Metal engine, the same
`saguaro-qfn` as Qwen3.8-Flash-Next") in place of t4's retired `saguaro-qwen4-metal` one.

**`tools/qwen4/models.json` / `tools/qwen4_dayone.py` / `tools/maya_quants.py`** - t4's clean (catalog names
Qwen4-35B-A3B alone, no `"path"` keys; dayone's dry-run and `--engine` help; the resolver docstring).  The catalog's
`_` text lost t4's `(saguaro-qfn-qwen4)` parenthetical - the first clause already names saguaro-qfn, and that build is
gone; `qwen4_fit.py`'s docstring likewise says "saguaro-qfn, its kernels compiled for these sizes too".

**`tools/test_setup_qwen4.py`** - auto-merged, both sides whole: dev's 5 one-engine migration tests and t4's
compiled-only catalog fixtures (`{"35b-a3b"}`, no `"path"` key), the `next_model()` synthetic-dense helper, the
`Context` / `kv_pinned_gib` / `default_context`-rule tests and `Names.test_ids`'s `qwen4-27b` / `qwen4-flash` -> None
assertions.  The test-method arithmetic checks out: base 93, dev dropped 3 (the retired Metal engine's) and added 5,
t4 dropped 3 (the runtime driver's: `test_cell_bytes`, `test_paths`, `test_runtime_moe_one_card_or_split`) and added
2 (`test_kv_bytes`, `test_moe_one_card_or_split`) - 94 here, every one green, including the installer assertions
(`"qwen4_path": "compiled"`, `assertNotIn("qwen4_engine")`).

## 2. BEFORE / AFTER re-run - equals t4's report's AFTER table

`scratch/fit_numbers.py` runs the setup's own calls in its own order (`best_quant` -> `default_context` ->
`fit` -> `default_parallel`, as `set_up_qwen4` / `write_config_qwen4` do them) on the plan's three hosts;
`scratch/before_numbers.py` runs the same hosts through the MERGE BASE's code (`scratch/base/`: ddb3c6902's
`qwen4_fit.py` / `qfn_fit.py` / `models.json`, extracted from git) - both CPU-only, the host facts handed in.
Outputs in `scratch/before.txt` and `scratch/after.txt`.  All three hosts keep **UD-Q4_K_XL, the 1M context and
`--kv-resident 32768`**; the AFTER column equals t4's report's AFTER table exactly, and the BEFORE column its BEFORE
table:

| host | where | spill (experts off the cards) | per-card GiB | context | answers at once |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 4x T4 (15945 MiB each, 251 GiB RAM) BEFORE | vram | 0.0 | 2.6 | 1048576 | 8 |
| 4x T4 AFTER | vram | 0.0 | **2.5** | 1048576 | 8 |
| 1x P40 (24 GB, 128 GB RAM) BEFORE | ram | 1.95 | 4.2 | 1048576 | 1 |
| 1x P40 AFTER | ram | **1.43** | **3.7** | 1048576 | 1 |
| 1x RX 9070 XT (16 GB, 96 GB RAM) BEFORE | ram | 9.95 | 4.2 | 1048576 | 1 |
| 1x RX 9070 XT AFTER | ram | **9.43** | **3.7** | 1048576 | 1 |

t4's §3 case also reproduces: a 15 GB card with 32 GB of RAM now defaults to **UD-Q4_K_XL at 524288** - the RAM check
reads 10.43 (spill) + 10.73 (table) + 8 (headroom) + 2.58 (256K's pinned K/V) = **31.74 <= 32** (the old numbers
read 32.99 > 32 and dropped to UD-IQ3_XXS at 256K).  The docs' fit table is identical to `--table`'s output on this
tree (diffed line for line).

**Against issue #4's pipe seeding**: `fitted["where"]` is the same before and after on all three hosts (vram / ram /
ram), so the `--prefill-pipe` seeds do not move - 4 x T4's split still seeds `auto:1536` (its measured rate), the
single-card hosts write no split args at all.  `default_parallel` is untouched by this task, as in t4: 8 on the 4 x
T4 box (vram, 251 >= 192), 1 written for either single-card host (the setup writes 1 for any single-card split).

## 3. Tests (the plan's list, one module at a time, CPU-only)

- `python -m unittest tools.test_setup_qwen4` - **94 tests, OK** (t4's report had 92; dev's 5 migration tests minus
  the 3 runtime-driver tests t4 dropped, plus t4's 2, give 94).
- `python -m unittest tools.test_setup_qfn` - **181 tests, OK** (1 skip, the pre-existing environmental
  "ref/ is not in the checkout", which t4's report also notes; t4's count was 174 before dev's additions).
- `test_qwen4_fit*` - **no module matches that glob** (checked by listing and by `unittest discover -p
  'test_qwen4_fit*.py'`: 0 tests) - the fit's tests live in `tools/test_setup_qwen4.py` (the `Fit`, `Ladder`,
  `Context` and `DefaultParallel` classes), as t4's report says.

`py_compile` clean on every edited file; `tools/qwen4/models.json` parses.  A sweep for callers of the deleted fit
API (`runtime*`, `KV_SHARE`, `path=`, ...) finds none outside the tests above.

## 4. Open questions / follow-ups

- t4's report §5's stale-doc items still stand (this rebase does not touch them): MODELS.md's "Drafting and
  pictures" and "Saved conversations" bullets still cite the q36 driver's knobs, TUNING.md's Qwen4 section is
  q36-era, the engine still reads `SAGUARO_QWEN4_PATH`, and `installer.qwen4_path` stays a write-only record.
- Dev-side, untouched by this rebase: `docs/SETUP.md:430` still calls the compiled build `saguaro-qfn-qwen4`
  ("`--geo qwen4` builds ... the setup's compiled path") - a one-engine naming follow-up for whoever owns that page.
- The cherry-picked commit keeps t4's original message, whose last line points at `REPORT-t4-qwen4-fit-compiled.md`
  - that file lives on t4's branch, not this one; this report is the record here.

## 5. For the manager (the GPU runs this box could not do)

- Nothing in the rebase changes the engine, the engine's arguments or what production runs: the three hosts keep 1M
  context, UD-Q4_K_XL, the same layer splits and the same `--parallel` the operators set.  No rebuild or re-measure
  is owed for the fit.
- Optional confirmation after a pull, on any Qwen4 host: `./saguaro.sh --setup --model qwen4-35b-a3b --yes` should
  recommend context 1048576, write `"qwen4_path": "compiled"` and no `"qwen4_engine"` key, and on the 4x T4 box
  split `11,22,33` (re-derived here: `Q4F.layer_split` on 4 x 15945 MiB T4) with `--prefill-pipe auto:1536`; on a
  15 GB-card-with-32 GB-RAM box, if one exists in the fleet, the new 524288 / UD-Q4_K_XL pair (§2).
- The engine-side GPU test of the one-engine merge (saguaro-qfn running Qwen4-35B-A3B on CUDA / HIP / Metal, and the
  `migrate_qwen4_engine` configs it rewrites) is dev's merge's own, not this rebase's - left to the manager per the
  plan's no-GPU rule.