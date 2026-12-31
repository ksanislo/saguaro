# REVIEW-RESULT-model-names-quant-145 - the setup's model name says which quant it is

MERGE-WITH-NITS

The diff `1f42152e82..HEAD` (4 commits: fae18e9bcf steps 1-2-4, 5888384989 the adoption follow-up, 8e13effacb step 5,
96e215d9c2 the report - 11 files, saguaro.py +228/-44, CHANGELOG.md +8, tools/test_setup_model_names.py new 326, 7
updated test modules, the REPORT committed -f per the standing pattern) read against PLAN-model-names-quant-145.md and
REPORT-model-names-quant-145.md, every hunk traced to its write site, and the plan's test module re-executed here
CPU-only: `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_model_names -v` - 19/19 OK (no GPU, no
network; the module's own docstring says the same and its temp folders are cleaned by addCleanup, RULES 12-28). No
BLOCKED.md: nothing blocked, no FIX-FIRST ground. Four findings, none blocking (F1-F2 LOW, F3-F4 NIT), plus the
conformance table and the two standing lines below.

## What I verified myself (not taken on the report's word)

- Every hunk of the saguaro.py diff read; all twelve write sites traced: GLM (saguaro.py:8247-8259), DeepSeek
  (12325-12330), ERNIE (12727-12729), MiniMax (13327-13329), Hy4 (16704-16706), Inkling (17434-17437 and the metal
  writer 17741-17743), Ling (18090-18093), NemoChonk (18765), Glimmer (18820), QFN (14655-14656 and 16313-16314),
  Qwen4 (15600-15601 and 16067-16068). The report's per-family list (REPORT:19-43) matches the code at each.
- The helpers: `gguf_stem` (saguaro.py:9915) strips the shard suffix `-\d{5}-of-\d{5}$` and `.gguf`/`.strata`
  (case-insensitive), Windows paths handled; `model_gguf_stem` (9926) globs `*.gguf`, skips the pack's own files
  (mtp-/mmproj-/dspark-/drafter-/dflash-, 9912), returns the first sorted model shard's stem, None on no GGUF or an
  unreadable folder. On a real DS4 GGUF folder the only .gguf files are the model shards: download_gguf.json's
  drafter/vision files are safetensors, and the Maya quants' Engram tables are inside the shards ("everything in it",
  saguaro.py's own comment above DS4_GGUF_MANIFEST).
- The adoption rule ("no installer record, or this quant's record" - 5888384989): a fresh install keeps the base
  file's name (ds4_config_path saguaro.py:12221 `not inst -> base`, ernie_config_path:12685, ling_config_path:18020,
  nemochonk_config_path:18715, glimmer_config_path:18735), and a re-run of the same quant/model/pack adopts the base
  - so no path an install, a run script or llama-swap points at changes for a single-quant install, and only a second
  quant's config is new. The rule mirrors the existing `ds4_dir` adoption check (11868) and `config_key`'s
  "before their quants were recorded are the EXL3 quant's" convention (tools/maya_quants.py:556-560). Legacy
  maya-*.json files are found by CN.locate either way (tools/config_names.py:120-128) and kept in place (tested).
- The DS4 model-resolution scan (saguaro.py:12252-12257) is safe: `config_family` reads an ERNIE config as
  "deepseek" (tools/maya_quants.py:550), but ERNIE's installer records `ds4_quant` ernie-xs/s/m since ERNIE's own
  introduction (539d91149d) and set_up_ds4 branches to ERNIE before write_config_ds4 (12401), so an ERNIE config can
  never match a DS4 quant key; `configs()` is most-recently-used first (664-672), the "family's most recent config
  recording this quant" the report claims; the filter requires installer.quant truthy before `c["installer"]["quant"]`
  is read.
- The `_set_up` argument change (`shards[0] if metal else None` -> `shards[0] if shards else None`, 10954): for
  non-metal the gguf argument feeds only the new model_name branch (write_config's metal args branch is not reached;
  `cfg["installer"]["gguf"]` is the separate `local` variable), so nothing else changes; for metal it also removes a
  latent IndexError on empty shards (unreachable - model_step fails first). No other behaviour change at the site.
- Item 3's grep, re-run here: the old constant names appear in serve/ only at serve/test_savings.py:124-130 (test
  data built from the maya constants); their values at serve/savings.py:80 (a docstring example), serve/web/lib.js:147
  (a display comment), serve/server.py:4614/13545/13754 (the "qwen3.8-flash-next" fallback defaults),
  data/api-prices.json (regexes) and test files. Recognition goes through the family: maya_quants.family_of /
  config_family (serve/server.py's LoadState `family=` line). All 11 price "match" regexes match the new names
  (re.search + re.I at serve/savings.py:98 - verified each against every family's new name, including hy4's anchored
  `(?:^|[/_.-])hy...` against "Hy4-Flash-Maya-S-IQ2_S" at ^). serve/ is byte-identical to base (the diff touches no
  serve/ file), so the server side cannot regress here.
- NemoChonk / Glimmer: NC.host_config's model_name is the geometry's name (tools/nemochonk/setup.py:342) and
  GL.host_config's the model's name (tools/glimmer/setup.py:298); the writers overwrite both with own-or-model-file
  stem (18765, 18820) - intentional, commented at the sites. The installer records `quant` = pack_name at both
  (18785, 18840), the same value nemochonk_config_path / glimmer_config_path compare (18715, 18735), and both
  families' installer records carry it since their introduction (539d91149d), so the adoption comparison is sound.
- The test diffs are assertion updates to the new names with more realistic fixtures (the glimmer/nemochonk wiring
  tests now use their real packs' model file names) - no weakened assertion, nothing flipped from answered to
  refused/fails. The T4 golden (test_setup_preview.py:76) has exactly one field changed, model_name, with the comment
  above it (67-70) recording the deviation from PLAN-t40-support-141's "byte for byte" - inherent to this plan's
  item 1 and disclosed; that plan names nothing here as binding over this one.
- The report's premise correction is accurate: the base wrote IK2_MODEL_NAME "inkling-2-mini" (513) and Glimmer's
  host name without a quant; only Qwen4 / Flash-Next carried it. The invented DeepSeek EXL3 names are disclosed
  (REPORT:51-54) as RULES requires ("Invent only where neither has an answer, and say so"); the test pins them
  (test_setup_model_names.py:135-139) and the DS4 test's 1214 case the sibling form.
- No new lock, thread or stdout write (the diff adds no ok()/say() call); no generated file changed
  (serve/qfn_engine.py untouched - the diff is Python only); no new SAGUARO_* setting read, so no
  env_reads_allow.txt / gen_env_switch_table / SETTINGS.md obligation (RULES 12-28); no secrets and no path outside
  the repo in the diff (the tests write only tempfile folders, removed on failure too).

## Findings

F1 LOW - GLM's new model_name is pinned by no test. write_config's new block (saguaro.py:8247-8259) has branches no
test asserts: the kept name (8251-8252), the GGUF stem reached through _set_up's changed argument (8253-8254, 10954),
and the two fallbacks `quant.lower().startswith("glm")` / `f"{Q.MODEL['glm']}-{quant}"` (8255-8259). No module that
exercises GLM's writer asserts model_name (checked: test_maya_hip / _metal / _own_quants / _prefill / _profile,
test_settings_readers, test_setup_find_models - none mention it; test_setup_preview pins only the Hy4 golden). Item
5's "a new config per family" is therefore pinned for nine families (DS4 both quants, ERNIE, Ling, NemoChonk,
Glimmer, Inkling, MM3, Hy4) but not GLM; QFN / Qwen4 / CYBER-FROST keep their already-quantised names and their
one-line keep is the same pattern the new module tests. The writer itself is exercised (the metal tests run it
through, no crash) and the logic mirrors the tested families - a GLM pin (a stem, an EXL3 quant key and a kept name)
is owed as a follow-up, but item 5 is implemented and passing, not missing or deferred.

F2 LOW - a second quant's new config inherits nothing from the install's base config. write_config_ds4 reads `old`
from the quant's own file only (saguaro.py:12258-12259), so on a quant's first setup `old` = {} and the kept-keys
loop (12332) and `merge_env(... old.get("env") ...)` start empty: the install's hand-set host / api_key /
cors_origins / mcp_servers / env on the base are not carried into the second quant's config. Before the branch a
second quant overwrote the base and did keep them - the overwrite being the bug item 4 fixes. Same at ERNIE's tiers
(12703-12704, 12733). The plan does not require inheritance and self-contained per-quant configs are defensible (the
report frames each quant's file as the install's own for that quant) - but a user who hand-set an api_key on the base
finds the second quant's server keyless unless they pass --api-key at that setup. The manager may want the install's
keys carried; not a plan violation either way.

F3 NIT - ds4_config_path's quant-specific file carries no "-hip" suffix (saguaro.py:12231), unlike the DS4 base
config (12218: maya-ds4-hip / saguaro-ds4-hip). Within one install - one backend - the name is unambiguous; only a
backend-switched install would have CUDA and HIP write the same second-quant file (functional - the config carries
the current backend - but unlike the base's per-backend split). ERNIE / NemoChonk / Glimmer have no -hip variants at
all, consistent with their bases.

F4 NIT - REPORT-model-names-quant-145.md is committed into the branch's tree (96e215d9c2, git add -f per the
standing pattern, REPORT:81-83) against ref/RULES.md 12-28 ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are
never committed into the branch's tree"), and the report's "tools.test_repo_tidy is green at the tip" (REPORT:82)
cannot hold at the tip: tools/test_repo_tidy.py:12,22 fails on any tracked REPORT-/REVIEW-/PLAN- file and `git
ls-files` lists REPORT-model-names-quant-145.md. The mm3 review hit the same and called it F8 (e1dba007c2): disclosed,
the merge drops it, harmless. (This review's own REVIEW-RESULT.md follows the same standing pattern.)

## Plan conformance

| # | Plan item (PLAN-model-names-quant-145.md) | Status | Commit / evidence |
|---|---|---|---|
| 1 | Every family's setup writes a NEW config's model_name as the model's name on disk with its quant (the GGUF's name without the shard suffix and .gguf); check all families, list what each writes | done | fae18e9bcf, 5888384989 - all twelve write sites traced (the list above); the report's per-family list (REPORT:19-43) matches the code, the premise correction for Inkling/Glimmer accurate, the invented DeepSeek EXL3 names disclosed |
| 2 | An existing config keeps its model_name (setup again, --update): a client may use it | done | fae18e9bcf, 5888384989 - the keep line at every write site (the own/keep split, e.g. 12325, 14655, 15600, 17434, 18090, 18765, 18820); a legacy maya-*.json keeps its name too; tested for DS4/ERNIE/Ling/NemoChonk/Glimmer (test_setup_model_names.py:141-145, 202-206, 248-251, 315-322) |
| 3 | Nothing in serve/ may recognise a model by the old constant name (LING_MODEL_NAME etc.): grep, and use the family instead | done (no code change needed) | my own grep: constant names only in serve/test_savings.py:124-130 (test data); values in a docstring example (savings.py:80), a display comment (lib.js:147), fallback defaults (server.py:4614/13545/13754), price regexes (api-prices.json - all 11 match the new names, savings.py:98) and test files; recognition goes through maya_quants.family_of / config_family; serve/ byte-identical to base |
| 4 | The config FILE name must differ by quant too where two quants would overwrite each other's file; an existing file keeps its name | done | fae18e9bcf, 5888384989 - ds4_config_path (12210), ernie_config_path (12678), ling_config_path (18012), nemochonk_config_path (18702), glimmer_config_path (18722); the adoption rule keeps a fresh first-quant install on the base file's name (no path an install points at changes) and an existing file its name while it records this quant; the other families' files were already per quant (config_stem, ik2_config_path); two quants side by side tested per family |
| 5 | Tests: a new config per family, an existing one kept, two quants side by side. Changelog: 2 lines under 1.4.5 | done | 8e13effacb - tools/test_setup_model_names.py 19 tests (re-run here: OK) + the 7 updated modules' assertions (no weakening) + CHANGELOG.md's 2 bullets under 1.4.5. Note F1: GLM's new name is pinned by no test |

Nothing missing, nothing deferred by the coder. No test changed from answered to refused/fails; no weakened
assertion. Pushing is the manager's job: the four commits on the local branch satisfy the plan's steps.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - no plans/ directory in this
worktree); ref/RULES.md (1.4.1 and the 12-28 additions) and the brief's D-069 checked instead.

D-069: clean - the diff decides nothing by a card's product name: pure Python config naming, no generation / memory /
figure logic touched; the T4 golden is a test fixture pinning what the setup writes, and the preview's clock-note
items are untouched by this branch.

CUDA / HIP: neither owed - the branch is Python only (`git diff --name-only 1f42152e82..HEAD`: saguaro.py,
CHANGELOG.md, nine tools/test_*.py, REPORT-*.md; no .cpp/.cu/.hpp/.cuh, no compile_commands.json entry affected, no
serve/qfn_engine.py): no C++ file changed, so no CUDA build and no HIP -fsyntax-only - files with no HIP part need no
HIP check, and there are none with a HIP part. The 668-file sweep and the full builds are the integration's, and this
change cannot break them: no serve/ or src/ file changed and nothing they read changed.

GPU tests for the manager: none owed by this change - serve/ is byte-identical to base and the setup's writers are
pure Python (the tests above run them without a card). What a card run must show if one re-runs a setup on a real
install (the report's list, concurred): a new config's model_name is the model's name on disk with its quant, a setup
again keeps it, and a second quant of one family writes its own config file beside the first's, leaving it untouched.
The standing integration runs (the full serve suite) cover the server side.

Housekeeping: REVIEW-RESULT.md the only file written and committed (named path -f past the shared git-dir exclude,
the standing pattern - f922e86801, e1dba007c2); no code edited; scratch/rv_* holds this review's logs (gitignored);
relative paths only; no cd out, no git stash, no pkill -f / pgrep -f; no sub-agents; the plan's test module run one
at a time (tools.test_setup_model_names, 19/19 OK); no GPU test binary, no engine, no nvidia-smi / rocm-smi load;
no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; nothing pushed (the manager's job).