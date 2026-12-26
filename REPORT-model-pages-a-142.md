# REPORT-model-pages-a-142 - user pages for GLM, DeepSeek, MiniMax and Hy4

Plan: `PLAN-model-pages-a-142.md`, base `saguaro/q1-merge-142b` (HEAD `d4bdf7d066`). Documents only, no
engine code; CPU only - nothing was built or run on a card, and no GPU test was needed (none exists for a
docs-only change). `ref/RULES.md` binds.

## What changed

Four user pages, each following `ref/glimmer.md` (the released version): same headings, same order, 60-130
lines, plain words, no engine internals (links to the existing documents instead), no word "new", no version
history. Sizes, defaults, contexts and menus come from the code (`families/`, `saguaro.py`'s setup menus,
the `download*.json` manifests) where text and code differ; speeds come only from `ref/SPEEDS.md` /
`ref/BENCHMARKS.md` rows with their machine. `README.md` and `docs/MODELS.md` were not touched (step 4:
`model-pages-link-142` does that).

| File | Lines | Commit |
| --- | ---: | --- |
| `docs/models/glm-5.3-flash.md` | 81 | `73e5aa723d`, `7705c03378` |
| `docs/models/deepseek-v4.1-flash.md` | 94 | `fcf91d888b`, `38d602ebda`, `8105211d01` |
| `docs/models/minimax-m3.1-flash.md` | 75 | `2edacf125f` |
| `docs/models/hy4-flash.md` | 76 | `825b925dec` |

Each page: what the model is (size, active parameters where the repo names them, maker, link), what to know
first (machines, pictures/text, one speed line linking `../SPEEDS.md`), the licence with its notice, the
files the setup offers (sizes, which is the default, where the experts live), context, several cards,
thinking and sampling, not supported yet, links back.

## Checks run

- `wc -l`: 81 / 94 / 75 / 76 lines - inside 60-130.
- `grep -in -w new` over the four pages: no match.
- Heading order matches `ref/glimmer.md` (What it is / The licence / The files / Context / Several cards /
  Thinking and sampling / Not supported yet).
- Every relative link target exists (`test -e` on all of them: `../MODELS.md`, `../../README.md`,
  `../SPEEDS.md`, `../GLM5-FLASH.md`, `../deepseek-prompt-format.md`, `../HY4-FLASH.md`,
  `../SETTINGS.md`, `../LICENSE.minimax-m31`, `../LICENSE.hy4-flash`, `../bench/results/MAYA-S.md`).
- No engine-internal switches or env vars on the pages (only user-facing `--model`, `--ds4-quant`,
  `--parallel`, `--no-vision`, `--draft`, `--gguf-dir`, `--hy4-quant`); the words "kernel"/"HIP" appear
  only in the machine-support sentences that mirror `docs/SETUP.md` and `docs/MODELS.md`.
- `git status` clean; `git diff --stat d4bdf7d066..HEAD` touches only the four new files.
- Fact extraction used throwaway scripts under `scratch/` (`summarize.py`, `sizes.py`, their outputs);
  `scratch/` is ignored and nothing there is committed.

## Tests run and results

None: the change is documents only - no engine code, no HIP or CUDA compilation, no test binaries built or
run (the CPU-only constraint would have barred a card run anyway). **GPU tests left for the manager:
none** - there is no code change to test. The checks above are the whole verification.

## Where text and code differ (step 2: the code is right; the pages follow the code)

1. **DeepSeek's default.** `families/deepseek.py`'s `QUANTS["default"] = "gguf-q8"` is stale. The setup
   (`saguaro.py`'s `choose_ds4_quant` / `ds4_default_quant`, the 12-22 menu) puts unsloth's UD sizes on the
   first screen and defaults to **UD-IQ2_XXS** (~166 GB of VRAM + RAM) where the PC holds it, else
   **UD-IQ1_S** (~123 GB); the Maya, EXL3 and abliterated quants sit under "more published files" and are
   never the default. The page says UD-IQ2_XXS / UD-IQ1_S (matching `docs/MODELS.md`).
2. **MiniMax's default.** `families/minimax.py`'s `QUANTS["default"] = "exl3"` is not what the setup does:
   `choose_mm3_quant` has no fixed default - it recommends the EXL3 quant where VRAM + RAM hold its ~250 GB,
   else the largest Maya GGUF that fits, else the smallest. The page says so (matching `docs/MODELS.md`).
3. **DeepSeek download sizes.** The manifests' raw file sums include each GGUF's own Engram table shard
   (e.g. UD-IQ2_XXS: 300.5 GB total, 165.3 GB without its table). The setup displays the download with the
   quant's table shard replaced by Saguaro's shared 161 GB Q6_K tables (`ds4_own_table`), which is what
   `docs/MODELS.md` and the pages list (284 / 301 / 327 / 361 / 395 GB).
4. **UD-Q8_K_XL's tables.** `saguaro.py` hardcodes its displayed download at **508 GB** and its menu text
   says its 203 GB MXFP8 n-gram tables are read from the SSD and are **not shareable** with the Maya quants'
   Q6_K tables, while `docs/MODELS.md`'s row says "467 GB, with Saguaro's n-gram tables". Code wins: the
   page says 508 GB download, ~306 GB hold, MXFP8 tables beside it. (`docs/MODELS.md` was not touched -
   step 4.)
5. **UD-IQ3_S is offered, not by hand.** `saguaro.py`'s `DS4_MORE_LISTED` keeps UD-IQ3_S under "more
   published files" (424 GB, ~262 GB hold, sharing the Q6_K tables with the Maya quants); only UD-Q4_K_XL
   and UD-Q3_K_XL are by hand. The page says so.
6. **Hy4's default matches the code.** `families/hy4.py`'s `QUANTS["default"] = "maya-s"` agrees with
   `choose_hy4_quant` (Maya-S recommended where the memory holds it, else the largest fitting size, never
   past Maya-S on cards measured only with it). No difference.
7. **GLM's default matches the code.** `families/glm.py`'s `DEFAULT_QUANT = "Maya-S-v2-IQ2_XXS"` (Maya-S)
   agrees with the setup's recommendation (Maya-S, Maya-S24 on cards of 24 GB or less). No difference.
8. **DeepSeek's Maya-M is listed but unpublished.** It is in the family's quant list, but
   `tools/ds4/download_gguf.json` has no files for it (`ds4_maya_published` false): named, the setup says
   so. The page says "listed but its files are not published yet" (matching `docs/SETUP.md`).

## Open questions (decided here, reasons kept)

- **Hy4 saved conversations:** `docs/MODELS.md` says "no saved conversations yet" while
  `docs/HY4-FLASH.md` says they are off unless a folder is named (`SAGUARO_HY4_SLOT_DIR`). The page follows
  `HY4-FLASH.md` (the more detailed document; the engine's slot code was not read under the CPU-only,
  docs-only constraint). Whoever links the pages should pick one wording.
- **`docs/MODELS.md`'s UD-Q8_K_XL row** (467 GB, "with Saguaro's n-gram tables") contradicts the setup's
  menu (508 GB, MXFP8 tables not shareable). It was left untouched per step 4; `model-pages-link-142` or a
  later fix should correct it.
- **The pages are not linked from `README.md` / `docs/MODELS.md` yet** - that is `model-pages-link-142`'s
  job; step 4 forbade touching them here.
