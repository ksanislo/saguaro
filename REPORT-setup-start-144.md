# REPORT-setup-start-144 - the setup offers only what can start

Base: saguaro/q1-int-144 (b707ee98bb). Plan: PLAN-setup-start-144.md (issues #67, #70, #72 by Bg983HjPD992 and
Maro-Valenday; ref/i67.md, ref/i70.md, ref/i72.md; rules ref/RULES.md). Four commits, one per plan step, plus
this report. CPU only: no GPU, no network, no pushes, nothing posted. The branch changes no C/C++/CUDA/HIP file
(14 files: saguaro.py, serve/models.py, tools/nemochonk/{setup.py,models.json}, docs, CHANGELOG, six test
modules) - see section 5 for what that means for the HIP/CUDA checks and the card runs.

## 1. What changed, per plan step

### Step 1 - #67: NemoChonk's split files (commit b933cc71b5)

The plan's first path - read split GGUFs with the shard reader the other families use - is **not the small
change**, so the plan's fallback stands. The shard reader is found and named here, as the plan asks:

- **`ling::GgufSet`** (src/ling/ling_gguf.hpp:50-123) - the model host families' shard reader: a GGUF whole or
  in llama.cpp's shards (`NAME-00001-of-0000N.gguf`), the tensors of every shard in one list, each read from the
  shard that holds it, each shard's split.no/split.count agreeing with its name, tensor names unique across the
  set. (GLM's host-side geometry reads a folder pack's first shard the same way - models/glm/glm_spec.hpp's
  geometry_from_gguf, :403; the loader-side refusal GL0.2 still stands at models/glimmer/loader/gguf_loader.hpp:417.)
- Why porting it into NemoChonk's loader is not small: the loader holds **one** `maya::GgufFile`
  (models/nemochonk/loader/gguf_loader.hpp:1002, and load_mtp()'s :1186), and the engine reads tensors through
  the loader's **sidecar expert index** - `ExpertIndex` v1 is one file's address space: a single `model` name,
  one `data_start`, and per-record absolute offsets (`build_expert_index`, gguf_loader.hpp:1285-1345;
  `expert_index_to_text`/`expert_index_from_text`/`expert_index_verify` at :1347-1392; the engine's own bounds
  check at :1388). Split support would change the index's text format (per-shard file references), the engine's
  read path, and the MTP loader - a format change with a card-tested engine on the other side, not a setup-day
  change.

So, the plan's fallback, done:

- `tools/nemochonk/setup.py`: `pack_is_split()` (:198 - a pack with more than one "model" file, or a
  `-NNNNN-of-NNNNN` name) and `split_refusal()` (:211 - the refusal's words: the parts, the one-shard loader,
  the single-file packs); `about()`'s Nano row names UD-Q8_K_XL as not offered, pins on record; the catalog's
  `_` records the hold (tools/nemochonk/models.json). The pins stay byte-identical: the file returns as
  published once the loader reads split files.
- `saguaro.py`: `choose_nemochonk_pack` leaves split packs off the menu (the `offered` filter), the tree's gate
  carries the same refusal (`nc_gate`), and `nemochonk_entry` refuses a split pack named past the menu
  (`--quant`, a tree leaf) **before any download** - `fail()`: the exit code is not 0, the refusal's words.
- All of Flash's packs are split too (three shards each), so Flash's menu refuses with the split's words instead
  of the pinned-one message; Flash is not offered in this release anyway (the geometry hold stops it first).

### Step 2 - #70: zstd before a Strata pack (commit 52f4bc7a96)

CMake's strata_fmt block looks for `zstd.h` + `libzstd` (CMakeLists.txt:2142-2143); without them the engine
builds without `SF_HAVE_ZSTD` and refuses a `.strata` pack at load - "this build reads .strata packs without
zstd: rebuild with libzstd" (src/strata_fmt/strata_pack.cpp:135). The reporter's machine had `libzstd1` and the
`zstd` program but no `libzstd-dev`, and CMake's `find_library` takes neither (its cache said NOTFOUND).

- `saguaro.py`: `zstd_available()` (the header in a standard include dir **and** the library - `libzstd.so`/`.a`/
  `.dylib`, not the runtime's `.so.1` - in a standard lib dir; the probe's dirs are parameters, so the tests run
  on fakes), `ik2_strata_refusal()` naming `libzstd-dev` (Debian/Ubuntu), `libzstd-devel` (Fedora) and `zstd`
  (Arch) plus the unsloth GGUF, and `ZSTD_PACKAGES` for `--check`.
- The setup checks before it **recommends or accepts**: `ik2_recommend` and `choose_ik2_quant`'s menu leave the
  `strata-` keys out without zstd (the 24 GB card's SQ-20 recommendation becomes UD-Q4_K_XL - the issue's exact
  case); a strata pack named by `--ik2-quant`/`--model` or found in `--model-dir` is refused before the download;
  the tree's gate (`ik2_gate`) carries the same refusal.
- `--check`'s ik2 branch lists the gap and the packages.
- **Rebuild once the headers are there** - the oneMKL precedent in `build_step`: `compile_engine` and
  `compile_engine_hip` record `"zstd": zstd_available()` in the build record; `build_step`'s CUDA and HIP skip
  rebuilds for the ik2 target when the record says `False` and the headers are there now (an older record without
  the key is left alone, as with oneMKL's).

### Step 3 - #72: the DMTP drafter leaves the offers (commit dde12a5776)

Maro-Valenday measured 38.9 tok/s with DMTP against 74.6 with the normal MTP drafts on a P40, and the API server
does not use it: `serve/qfn_engine.py`'s `parallel_args` adds `--batch 1` and the QFN start guard falls back to
the MTP drafts. (serve/qfn_engine.py needed no edit - "existing configs keep starting (MTP drafts, as today)" is
today's behaviour, left as it is.)

- `saguaro.py`: the `--draft dmtp` download is gone - `set_up_qwen4` says in one sentence that the server does
  not use it and that it measured slower (38.9 against 74.6 tokens/s on a Tesla P40, Maro-Valenday) and writes
  the MTP config (`dmtp=None`); `write_config_qwen4` keeps the dmtp path and its test stands (the engine's code
  stays); the `--draft` help and the `DRAFTS` comment say the choice is no longer offered.
- `serve/models.py` (the Models page): the QFN family's draft choices are `mtp`/`none` (the `dmtp` entry and
  `qwen4_dmtp()` are gone); a config naming `--draft dmtp` reads as `"mtp"` - the MTP block is what runs - a
  payload naming `"dmtp"` is refused by the existing check ("Drafting: MTP or none"), and saving such a config
  drops the DMTP flags (`--spec 3`, the MTP's window). A hand-written config keeps starting with the MTP drafts.
- `docs/SETTINGS.md` (the DMTP section + the `drafter` key row) and `docs/models/qwen4-35b-a3b.md` say so.

### Step 4 - the header check after any download (commit 05be2c9eed)

- `saguaro.py`: `nemochonk_header_check()` mirrors the loader's own refusals - `load()`'s split.count
  (gguf_loader.hpp:1004, load_mtp()'s :1188: "a split GGUF of N shards: N0.2 reads a single shard") and
  `geometry_from_meta`'s architecture (:220: "this loader requires 'nemochonk'") - and runs in
  `nemochonk_model_step` after the sha256s, before the config is written. `ik2_header_check()` mirrors
  `Pack::open()`'s header checks (strata_pack.cpp:107-118: a page at least, the `STRATA\0\x01` magic, six
  section entries, each on a page boundary inside the file - "a cut download?"), or reads a GGUF as a whole v3
  header, and runs in `ik2_model_step`. A file that cannot start is reported in words, exit code not 0.
- Scope, decided and stated: the two families this plan's issues are about (#67's split file, #70's pack). GLM
  already reads its files' architecture after download (saguaro.py's `model_step`, GLM_ARCHS). Glimmer's header
  check is job glimmer-files-144 per the plan. The remaining families (qwen4/qfn, ds4, ernie, hy4, ling, mm3)
  keep the sha256 + completeness checks (`file_incomplete`/`incomplete`) - extending the header check to them is
  follow-up work, not in this plan's list.

## 2. Files changed

| Step | Files |
|---|---|
| 1 (#67) | saguaro.py, tools/nemochonk/setup.py, tools/nemochonk/models.json, tools/test_setup_nemochonk.py, tools/test_setup_menus.py, CHANGELOG.md |
| 2 (#70) | saguaro.py, tools/test_setup_ik2.py, tools/test_quant_tree_wiring.py, CHANGELOG.md |
| 3 (#72) | saguaro.py, serve/models.py, serve/test_models.py, tools/test_setup_qwen4.py, docs/SETTINGS.md, docs/models/qwen4-35b-a3b.md, CHANGELOG.md |
| 4 | saguaro.py, tools/test_setup_nemochonk.py, tools/test_setup_ik2.py, tools/test_setup_model_folder.py, CHANGELOG.md |

## 3. MENU texts - the hold point: every changed menu line

1. **NemoChonk Nano pack menu** (`choose_nemochonk_pack`): the **UD-Q8_K_XL row is gone**; the "more published
   files" row's summary now reads "every other pack the setup offers: UD-Q2_K_XL, UD-Q3_K_XL" (was "... UD-Q2_K_XL,
   UD-Q3_K_XL, UD-Q8_K_XL"). The first screen (Q2_K, MXFP4) and the row sizes/fit lines are unchanged.
2. **NemoChonk's about row** (`tools/nemochonk/setup.py about()`, the model list's NemoChonk line): reworded -
   "... beside them unsloth's UD-Q2_K_XL and UD-Q3_K_XL under \"more published files\" ... unsloth's UD-Q8_K_XL
   is not offered: it comes in two parts and the engine's loader reads one shard only (issue #67); its pins stay
   on record so it returns as published".
3. **New refusal texts** (not menu rows, shown instead of a menu or download): `split_refusal()` - "UD-Q8_K_XL
   comes in 2 parts and the engine's NemoChonk loader reads one shard only ... Single-file packs: MXFP4, Q2_K,
   UD-Q2_K_XL, UD-Q3_K_XL."; Flash's all-split refusal ("NemoChonk flash's packs all come in several parts ...").
4. **Inkling 2 files menu** (`choose_ik2_quant`): without zstd the three **Strata SQ rows are not offered** (the
   menu carries unsloth UD-Q4_K_XL alone); with zstd the menu is as before. The tree's gate and the
   `--ik2-quant`/`--model-dir` refusals use `ik2_strata_refusal()`'s words (names the three packages).
5. **`--check`'s Inkling 2 line**: a new line when zstd is missing - "... Strata packs are not offered here: this
   PC has no zstd.h + libzstd ... Install the development package - libzstd-dev (Debian/Ubuntu), libzstd-devel
   (Fedora) or zstd (Arch) ... meanwhile Inkling 2 Mini · unsloth UD-Q4_K_XL is offered".
6. **`--draft` option's help** (the setup's argument list): dmtp now reads "Qwen4-35B-A3B's DMTP block drafter -
   not offered any more (#72: the server does not use it and it measured slower than the MTP drafts); the setup
   says so and drafts with the MTP block".
7. **The Models page's Qwen4/QFN draft choice list**: the **"dmtp" entry is gone** - `["mtp", "dmtp", "none"]`
   is now `["mtp", "none"]` (a config naming dmtp reads as "mtp"; saving normalises it).

## 4. Tests run and their results

All under `/opt/llm/saguaro/.venv/bin/python` (the system python3 lacks jinja2, which serve.frontend needs),
one module at a time, CPU only, fake files, no network, no card:

| Module | Result |
|---|---|
| tools.test_setup_nemochonk | 39 OK (the split hold: pack_is_split on every pack, the refusal's words; step 4: the loader's two refusals + a foreign file in words, the MTP head read for the split alone, the model step's wiring) |
| tools.test_setup_menus | 23 OK (the menu screens now carry UD-Q2_K_XL + UD-Q3_K_XL only; the split pack never shows and nemochonk_entry refuses it; the fit confirm re-pinned on MXFP4/Q2_K; Flash's all-split refusal) |
| tools.test_setup_ik2 | 87 OK (the zstd probe on fakes incl. the libzstd.so.1-alone case; the refusal's words; the recommendation with and without zstd; the rebuild's four cases; step 4: the pack's four header faults in words, the GGUF path, the model step's wiring) |
| tools.test_quant_tree_wiring | 53 OK (the strata pins patched zstd-on; the no-zstd refusal + UD recommendation pinned) |
| tools.test_build_stamp | 42 OK |
| tools.test_setup_plan | 62 OK |
| tools.test_setup_qwen4 | 134 OK (the flow test: --draft dmtp says the sentence, downloads nothing - qwen4_part_files fails the test if called - and writes dmtp=None; test_write_config_dmtp stands: the writer keeps the path) |
| serve.test_models | 73 OK (the page: choices mtp/none, the dmtp config reads mtp, the payload refused, the save normalises) |
| tools.test_settings_doc | 5 OK |
| tools.test_models_doc | 7 OK |
| tools.test_setup_model_folder | 35 OK (its folder-finding test's fake GGUF now carries a whole v3 header) |
| tools/check_env_ban.py | clean - 3207 reads, all in the allowlist (no new SAGUARO_* setting was added) |

No test was weakened: the changed pins track the plan's changes (the menu no longer offers UD-Q8_K_XL; the
strata recommendation is zstd-conditional and the tests patch the probe on for the with-zstd pins), and the new
tests pin the new behaviour harder (the split refusal, the no-zstd refusal, the rebuild's four cases, the header
checks' every fault).

## 5. GPU / CUDA / HIP - what the branch does and does not need

The branch changes **no C/C++/CUDA/HIP file** (section 2's list is all Python, JSON and Markdown), so:

- **HIP**: no HIP check needed - no changed file has a HIP part (nothing under src/, models/, engines/ or
  include/ changed; the `-fsyntax-only` sweep through compile_commands.json was not run, per the rule that files
  with no HIP part need none).
- **CUDA**: no CUDA target was touched, so there was nothing to compile (the rule's "never defer it" has no
  target to defer).
- **GPU tests left to the manager: none** - there is no GPU code on this branch to run. A card run would have
  nothing new to show; the changes are the setup's offers and refusals, checked above on fakes.

## 6. Open questions / follow-ups

1. **Step 1's loader port** stays open: if the manager wants UD-Q8_K_XL (and Flash) to run, the work is the
   GgufSet-style wrapper in models/nemochonk/loader/gguf_loader.hpp + an expert index format v2 with per-shard
   file references + the engine's read path + load_mtp - a card-tested change, not a setup-day one. Until then
   the pack's pins stay on record and the menu refuses it (the plan's fallback, done).
2. **Step 2's rebuild** covers `build_step`'s skip for the ik2 target (CUDA and HIP), the oneMKL precedent. The
   engine stamp verdict (`--update`, the start's `refresh_engine`) does not know zstd - an engine built without
   it is rebuilt on the next setup run, not on a start's refresh; and the model host carrying the ik2 family
   (SAGUARO_HOST_IK2) is not in the skip's condition (only IK2_TARGET is). Both follow the precedent's scope;
   say the word if either should widen.
3. **Step 2's probe vs CMake**: the probe reads the standard include/lib dirs; a CMake configure with a custom
   prefix could find zstd where the probe does not - the setup would then refuse a Strata pack the build could
   read (the conservative direction: the unsloth GGUF instead).
4. **Step 4's scope**: nemochonk + ik2 done (the plan's issues); GLM already checks; Glimmer is
   glimmer-files-144; the other families keep sha256 + completeness - extending the header check to them is
   follow-up work the plan does not list.
5. `tools/test_repo_tidy.py` flags the tracked REPORT file - the branch's known state since 0b6fd9ecc8 (the
   merge drops it), as with REVIEW-RESULT-many-cards-145.

## 7. Rules checked (ref/RULES.md)

- No card run, no model start; nothing compiled (no C++ changed); CPU tests only, run after the changes, one
  module at a time.
- QFN/DS4 as references: not applicable - no engine code changed; the setup's own precedents were followed
  (the oneMKL rebuild, GLM's post-download architecture check, the catalog gates).
- No new SAGUARO_* setting: check_env_ban clean; no docs/SETTINGS.md row needed for a switch (the two doc edits
  are the #72 notices, and tools.test_settings_doc passes).
- Tests remove everything they make (TemporaryDirectory + addCleanup); the zstd probe's dirs are parameters, so
  no test reads this PC's system state (the 12-29 rule); the strata/zstd pins are patched per case.
- No Project Maya / peasantsmith code read; no upstream ref needed.
- Commit per step; this report and BLOCKED.md (none needed - nothing was blocked) are the task's files;
  named-path `git add`, never `git add -A`; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed.
- Relative paths only; scratch/ for the one probe experiment's temp files; no sub-agents; no git stash, no
  pkill/pgrep; serve/qfn_engine.py needed no edit (step 3's "keep starting as today" is today's behaviour).