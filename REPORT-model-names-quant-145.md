# REPORT-model-names-quant-145 - the setup's model name says which quant it is

What changed (3 commits, 1f42152e82..8e13effacb):
1. Steps 1+2+4 (fae18e9bcf): the helpers `gguf_stem` / `model_gguf_stem` (saguaro.py:9911 - the file's name without
   the shard suffix `-00001-of-00002` and `.gguf`/`.strata`; the pack's own files - mtp-, mmproj-, dspark-,
   drafter-, dflash- - are not the model), the model_name of every family's NEW config (below), the own/keep split at
   every write site (an existing config keeps its model_name - item 2; a legacy maya-*.json file keeps its name too),
   and the five config paths item 4 needed - ds4_config_path, ernie_config_path, ling_config_path,
   nemochonk_config_path, glimmer_config_path. Steps 1, 2 and 4 share the own/keep split at every write site, so
   one commit.
2. Steps 1-2-4 follow-up (5888384989): the adoption rule is "no installer record, or this quant's record - the
   install's own file, kept in place as ever" (a hand-made or older config is adopted, its name kept; a fresh
   first-quant install keeps the one file's name as ever, and only a second quant gets a file of its own); the DS4
   model resolution scans the family's configs when the config before carries no record (a bare re-run cannot lose a
   quant's identity); the DS4 config path strips the model's head robustly (this model's, or the sibling's).
3. Step 5 (8e13effacb): tools/test_setup_model_names.py (19 tests - a new config per family, an existing one kept,
   two quants side by side, the helpers and the five config paths) + the 2 CHANGELOG lines under 1.4.5.

What each family writes (item 1's list - a NEW config's model_name; an existing one keeps its own):
- GLM-5.3-Flash: the GGUF's stem (GLM-5.3-Flash-Maya-S-v2-IQ2_XXS); an EXL3 download (safetensors, no GGUF):
  GLM-5.3-Flash-EXL3-3.05bpw (the quant key); a folder of the user's own: its own name. File: per quant, as ever.
- DeepSeek-V4.1-Flash-1017: the GGUF's stem (DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS); EXL3 (no GGUF):
  DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw / -3.5bpw (invented - see below); 1214: DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw.
  File: saguaro-ds4.json while it records this quant, a second quant's its own (saguaro-ds4-1017-ud-iq2_xxs.json,
  saguaro-ds4-1017-exl3.json).
- ERNIE-5.5-Flash: the folder's first GGUF's stem (its GGUFs are not pinned yet - tools/ds4/download_ernie55.json's
  quants are empty; a --model-dir folder names it), a folder of none: ernie-5.5-flash-preview as ever. File:
  saguaro-ernie55.json, a second tier's saguaro-ernie55-ernie-m.json.
- MiniMax-M3.1-Flash: the GGUF's stem; an EXL3 folder: the folder's own name (MiniMax-M3.1-Flash-EXL3-3.5bpw).
  File: per quant / per own folder, as ever (Q.config_stem's).
- Hy4-Flash: the GGUF's stem (Hy4-Flash-Maya-S-IQ2_S); a folder of none: hy4-flash as ever. File: per quant, as ever.
- Inkling-2-Mini: the GGUF's stem (Inkling-2-Mini-UD-Q4_K_XL). File: per file, as ever (ik2_config_path).
- Ling-3.2-air: the GGUF's stem (Ling-3.2-air-Maya-S-IQ2_XXS). File: a Maya size one config a size, as ever; a GGUF
  of the user's own one config a file (saguaro-ling-3.2-air-maya-l-iq3_s.json), as Inkling's.
- NemoChonk: the model file's stem (NemoChonk-Nano-95B-A7B-Preview-MXFP4). File: per geometry, a second pack's its
  own (saguaro-nemochonk-nano-ud-q8_k_xl.json).
- Muse Glimmer: the model file's stem (Muse-Glimmer-1.5-30B-INT4-Q4_K). File: the one file, a second pack's its own
  (saguaro-muse-glimmer-1.5-30b-ud-q5_k_m.json).
- Qwen4 / Qwen3.8-Flash-Next: the entry's name, which carries the quant already (Qwen4-35B-A3B-UD-Q4_K_XL,
  Qwen3.8-Flash-Next-Q8_0) - they only gained the keep. CYBER-FROST keeps the catalogue's canonical
  CYBER-FROST-3.8-PS (its one file is CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf; one quant, nothing to collide with).
- The plan's premise, corrected: it said Inkling and Glimmer "already have the quant in the name" - only Qwen4 and
  Flash-Next did; Inkling's and Glimmer's names did not (only Inkling's FILE was per quant). Both are fixed above.

Item 3 (serve/ recognises no model by the old constants): the grep found nothing to change. The old constants' names
appear in serve/ only as serve/savings.py:80 (a docstring example), serve/web/lib.js:147 (a display comment),
serve/server.py:4614/13545/13754 (fallback defaults, "qwen3.8-flash-next") and serve/test_savings.py:124-130 (test
data); recognition goes through the family (config_family / maya_quants.family_of) everywhere. data/api-prices.json's
"match" patterns are case-insensitive substrings and match the new names. No serve/ file changed.

Invented, as RULES asks me to say: DeepSeek's EXL3 names - DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw,
DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw, DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw. An EXL3 folder holds safetensors, so
there is no GGUF name to read; the quant's key carries the bits, and the model's name with them is the rule's shape.
Every other family's name is a file's own, read off the disk.

Tests run (CPU only, no GPU of any kind - /opt/llm/saguaro/.venv/bin/python; the system python3 lacks jinja2), one
at a time: tools.test_setup_ds4 137 OK, test_setup_mm3 38, test_setup_hy4 39, test_setup_ik2 87, test_setup_ling 41,
test_setup_nemochonk 38, test_setup_glimmer 50, test_setup_qfn 241 (1 skipped), test_setup_qwen4 134,
test_setup_preview 26, test_setup_model_names 19 (new), and the 20 further setup modules (all_gpus, amd, buildlog,
clangcl, dash, data_folder, download, engine_env, find_models, intel, matrix144, memlock, menus, model_folder, plan,
quant_choices, restored, server_settings, tui, vswhere) - all OK. tools.test_repo_tidy OK. The assertions updated:
the model_name of a new config per family (Inkling-2-Mini-UD-Q4_K_XL, Ling-3.2-air-Maya-S-IQ2_XXS,
NemoChonk-Nano-95B-A7B-Preview-MXFP4, Muse-Glimmer-1.5-30B-INT4-Q4_K, DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw, the MM3
test folder's own name), and the 4x T4 golden's one changed field (below).

No CUDA, no HIP: the branch is Python only - no C++, no .cu, no engine source, nothing to compile; no card run, no
model start (RULES). The 668-file HIP sweep and the full builds are the integration's, and this change cannot break
them: they do not read model_name.

GPU tests for the manager: none owed by this change (serve/ untouched, the setup's writers are what changed and the
tests above run them without a card). What a card run must show, if one re-runs a setup on a real install: the
config's model_name is the model's name on disk with its quant, a setup again keeps it, and a second quant of one
family writes its own config file beside the first's, leaving it untouched. The standing integration runs (the full
serve suite) cover the server side.

Notes: the 4x T4 golden (test_setup_preview's T4_HY4_CONFIG, PLAN-t40-support-141's "byte for byte") has exactly one
field changed - model_name hy4-flash -> Hy4-Flash-Maya-S-IQ2_S, the GGUF's stem; the comment above it says so. A
fresh first-quant install keeps the old base config file's name (saguaro-ds4.json and its family's), so an update
changes no path an install, a run script or llama-swap points at; only a second quant's config is new.

Housekeeping: RULES.md keeps REPORT- out of the branch's tree - this file is committed with git add -f per the
standing pattern (the merge drops it; precedent eed2daf9c6); tools.test_repo_tidy is green at the tip. scratch/
(gitignored) holds smoke_names.py, check_legacy.py and preview.log. No push.