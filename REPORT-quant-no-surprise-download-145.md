# REPORT-quant-no-surprise-download-145 - --quant finds our own files, the setup asks before it downloads

12-30 on mangonel (1.4.4-rc1): `--setup --yes --plain --no-start --model qwen3.8-flash-next --quant UD-Q4_K_XL --gguf-dir <4 shards>`
started a 115 GB download of unsloth's NEWER upload and would have ended without a config: `UD-Q4_K_XL` matched no own quant (the
loop is case-sensitive), the catalog's newer revision won, and the catalog path downloaded with no question and the --gguf-dir
ignored.  All four plan items are fixed.  No GPU of any kind was used - no engine, no card binary, no nvidia-smi; CPU-only tests.

## What changed (4 commits + this report) - the plan's four items

- `df956dcc53` item 1: `own_pin_owner` / `own_quant_leaf` read the family's own pin manifests, never the catalog - an own quant in
  any case, or `publisher:<name>` where our pins are that maker's, answers as the family's own flow key in `quant_option`,
  `tree_leaf_is_flow` and `tree_route`; the pinned revision is used, the catalog's newer publish never starts.  Table test over
  EVERY own quant of EVERY family x every form (leaf, upper/lower, shown, publisher:leaf), plus the mangonel command.
- `fbffc3a1ea` item 2: `tree_leaf_take` asks before it downloads, as `offer_download` does - size, folder and free space in the
  question, the exact curl commands beside it; `--yes` takes no, `--download-model` answers yes; a no ends the setup with the
  command said.  Audit: the GLM DFlash2 `drafter_step` was the last setup path that fetched without asking - it asks the same way
  now (a no falls back to the MTP block, as ds4's companions do).  `metal_cpp_step` (1 MB Apple build header) and
  `glimmer_license_step` (licence files) also fetch unasked but are not model downloads; the tools/ fetchers are standalone
  benches, not setup paths.
- `76a2c58029` item 3: a `--gguf-dir` / `--model-dir` folder is looked in first for a published-file pick - used in place when the
  files are the ones (size, and the published sha256 where one is pinned), else a plain refusal naming what is missing; the models
  folder and the download question are not reached.  The option is never ignored.
- `bf062d79db` item 4: the open item (the setup cannot write a config for the file yet) is said BEFORE the download question.

## Tests (CPU-only, fake fetches, no network, no engine)

- `tools.test_quant_tree_wiring` 65 ok (+13: `QuantOptionOwnNames` 3, `TreeLeafTakeAsks` 4, `TreeLeafTakeGivenDir` 5 - the question
  before the download, --yes / --download-model, the note's order; the given-dir in place / missing / wrong sha256 / partial).
- `tools.test_quant_tree` 17 ok.  Regressions: `test_setup_quant_choices` + `test_setup_download` 13 ok; `test_setup_preview` +
  `test_setup_menus` 48 ok; `test_unattended_start` 7 ok; `test_maya_metal` + `test_maya_models` 90 ok.

## GPU runs owed to the manager

None: the change is pure Python routing and asking - no engine, no card binary, no HIP/CUDA target touched (nothing to
syntax-check, no nvcc run).  The mangonel reproduction is a CPU-side setup run; the manager may re-run it to see the question.