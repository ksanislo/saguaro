# REPORT - low-memory docs check (Qwen4-35B-A3B, 1.3.4 measured floors)

Base `saguaro/dev` (branch `saguaro/q1-lowmem-docs-check`), docs only. One commit with the two
fixes (`e42b6e466`, named paths `docs/MODELS.md docs/SETUP.md`); this report force-added past the
shared `info/exclude` that names it - the house way. PLAN left uncommitted, per the plan.

Checked against the code that owns the numbers: `tools/qwen4_fit.py`
(`ENGINE_FLOOR_GIB = {"default": (6.0, 12.0)}`, `OS_ALLOWANCE_GIB = 4.0`,
`RAM_HEADROOM_GIB = 8.0`, `QUALITY_FLOOR_QUANT = "ud-iq3_xxs"`, `KV_BYTES_LAYER = QF.KV_BYTES // 12`
= 1056 B, `kv_layers("35b-a3b")` = 40 // 4 = 10), `tools/qfn_fit.py` (`KV_BYTES = 12672`,
`KV_RESIDENT = 32768`), `tools/ram_budget.py` (`ASK_RAM_MAX_GIB = 64`), `saguaro.py` (Qwen4/QFN
setup wording), `tools/qwen4/models.json`.

## Fixes (1 commit, 2 files)

1. **docs/MODELS.md, Qwen4 section, ladder lead-in** (was lines 391-394). Said, of low RAM: "the
   setup recommends the largest row RAM and VRAM hold:" - the pre-floor rule. Replaced with the
   1.3.4 rule (`036f2dea9`): never under UD-IQ3_XXS where that runs (the sizes below answer
   noticeably worse; picked only where UD-IQ3_XXS cannot run, UD-IQ1_M last), and above the floor
   the page cache decides (a larger row is recommended even with part of its experts read from the
   SSD, as long as that share fits the page cache the PC can spare - its RAM less the engine's
   measured 64K floor and the OS allowance). Sentence still ends ":" into the unchanged table.
2. **docs/SETUP.md:363, `--qwen4-quant` row.** "else the largest row RAM + VRAM hold" - same
   pre-floor rule; appended ", but never under UD-IQ3_XXS where that runs".

## Places checked, verdicts (the plan's five items)

| Place | States | Verdict |
| --- | --- | --- |
| docs/SETUP.md:392 (`--ram-budget-gib` row) | 6 GB bare-minimum line fills a 64K context / 12 GB a 256K one (measured); PC wants 10 GB RAM (16 GB for 256K); 8 GB line on PCs of 16 GB or less; Qwen4 offered first on PCs of 64 GB or less | matches `qwen4_fit.py` (6/12 + 4 OS) and `ram_budget.py` (64). No change |
| docs/MODELS.md:391-396 (ladder lead-in) | quality floor missing | **fixed** (above) |
| docs/MODELS.md:396-404 (quant menu table, "Picked for") | one row per card size | matches `tools/qwen4/models.json` ladder (IQ1_M 8, IQ2_XXS 12, IQ2_M 16, IQ3_XXS 20, Q4_K_XL 24, Q6_K 32, Q8_0 None). No change |
| docs/MODELS.md:408-420 ("Where each one fits") | fit table | byte-identical to `python tools/qwen4_fit.py --table`. No change |
| docs/MODELS.md:435-440 ("What it needs") | ~10 KB/position over 10 attention layers; 0.3 GB resident window (`--kv-resident 32768`); ~2.6 GB at 256K; 10.3 at 1M | matches 1056 B x 10 layers = 10560 B/position: 0.322 GiB @32768, 2.578 @256K, 10.31 @1M (~0.645 GiB/64K). No change |
| docs/SETUP.md:75-90 (Qwen4 entry) | card-size menu mapping; "+ n-gram table + 8 GB"; "a smaller row only when RAM is short" | 8 GB matches `RAM_HEADROOM_GIB`; the smaller-row sentence is still true (RAM shortage remains a necessary condition) though incomplete about the floor - see open question d. No change |
| docs/SETUP.md:370 (`--context` row) | "1M on one T4 with 64 GB of RAM" | matches `default_context`. No change |
| docs/METAL.md:5-6, 86-100 | Qwen4 the Mac default on 64 GB-or-less Macs; Mac arena 8/12/16 GB | separate Mac measurements; no conflict with the NVIDIA/AMD floors. No change |
| CHANGELOG.md:34-38 (1.3.4) | Mac-side Qwen4 default | states no floors - completeness gap, not a mismatch (open question c). No change |
| saguaro.py setup wording | `QFN_BARE_WORDS` ("experts read from the disk (up to a 64K context)"), min-RAM warning (~10 GB / 16 GB at 256K), quality warning when a sub-floor quant is picked, `family_fit` (Qwen4 first on <=64 GB PCs), `QFN_RAM_TIER_FLOOR_GIB` 8 / `_SMALL` 4 (the 8 GB line) | all match the code's own constants. No change (setup wording, not docs) |
| docs/FEATURES.md, SETTINGS.md, TUNING.md, USING.md, README.md, WINDOWS.md, AMD_SAGUARO.md, SPEEDS.md, BENCHMARKS.md, RELEASE-CHECKS.md, TESTING.md, NEW-MODEL-CHECKLIST.md | - | state no floor numbers (SPEEDS/BENCHMARKS hits are measured card+RAM configs, not minimums). No change |

## Tests

- The plan names no test modules, so none were run (constraint).
- Doc pins verified by inspection, not run: `tools/test_models_doc.py` - the Qwen4 context menu
  ("Its context menu: 32768 to 1048576 tokens") still appears exactly once (the MENU regex
  matches nothing in the new text), every quant name the pins assert is untouched (the edits only
  add occurrences of UD-IQ3_XXS / UD-IQ1_M), no links added or removed; `tools/test_docs_new_engines.py`
  - no `--model` ids or links touched. Neither test pins the edited sentences (no test contains
  "largest row" or "RAM + VRAM hold").
- `python tools/qwen4_fit.py --table` (CPU only, `/opt/llm/saguaro/.venv/bin/python`) reproduces
  the docs' fit table byte-for-byte; `best_quant` spot-checks match the documented behaviour
  (16 GB RAM -> UD-IQ3_XXS; 32/64 GB -> UD-Q4_K_XL).

## GPU tests left for the manager

None needed - docs-only change. The card tests that produced the measured floors, for reference
(not run here): `tools/card_tests/lowmem_sim.sh`, `lowmem_minram.sh`, `lowmem_ask.py`,
`lowmem_ask3.py`, `lowmem_quality.py`, `lowmem_holder.cpp` / `lowmem_holder.cu`.

## Open questions

a. The plan says "6 GiB VRAM at 64K and 12 GiB at 256K", but the code records
   `ENGINE_FLOOR_GIB` as the engine's **host-RAM** floor (cgroup `MemoryMax`, measured on mortar
   with `--resident-budget-gib 0.01`), and the docs frame it as the RAM budget
   (`--ram-budget-gib`). The docs match the code; if the plan's wording meant VRAM, the docs would
   need different sentences - flagging for the manager.
b. docs/SETUP.md:16 (Disk row) still says "22.3-59.4 GB for Qwen4-35B-A3B by its quant" - stale
   since `a5becc3f5` (Q8_0 is now 49.0 GB in 3 shards; the largest offered quant is UD-Q6_K at
   50.9 GB, so the range should be ~22.3-50.9). Not a floor number, outside this plan's scope -
   left untouched.
c. CHANGELOG.md's 1.3.4 entry states none of the measured floors (6/12, 10/16 GB, the quality
   floor, the <=64 GB default). A completeness gap, not a mismatch; the plan is docs-matching, not
   docs-adding. Left untouched.
d. docs/SETUP.md:81 "a smaller row only when RAM is short" is true but incomplete about the
   page-cache rule above the floor. Left as-is; can be extended if the manager wants.