# FIX-REPORT - REVIEW-RESULT.md's findings, fixed on `saguaro/q1-ds4-1214-pack`

Every FIX-FIRST finding (1-6) and every nit is fixed, one commit each (below); one review observation is addressed in
the report's open question 1. Nothing outside the worktree was read, listed or written; no GPU, no engine, no
`nvidia-smi` - the four CPU test modules were run one at a time (`TMPDIR` under `scratch/`), and the GPU / real-file
tests are listed for the manager at the end. Temp/debug files stayed under `scratch/`.

| # | finding | verdict | commit |
|---|---------|---------|--------|
| 1 | the converter's `attn_output_a.weight` -> `mtp.N.attn.wo_a.slice` (drafter would not load) | fixed | `da7c4ec2a7` |
| 2 | `--import-model` places 1214's drafter GGUF where the setup never looks | fixed | `8b9ecf00ce` |
| 3 | 1214's setup silently uses 1017's vision tower; the report never mentions vision | fixed (refusal + open question 6) | `804e6090e9` |
| 4 | a bare `--setup` re-run on a 1214 install reverts to 1017 | fixed | `6ae734d6c0` |
| 5 | `--check` does not know 1214 | fixed | `c90fc86fb8` |
| 6 | the converter's own-`dspark.*`-keys branch writes names `dspark_fill` cannot read | fixed | `7f725eeeef` |
| n1 | `saguaro.py:641` comment names `drafter_gguf_pack.py` | fixed | `611ce965db` |
| n2 | `REPORT-ds4-1214-pack.md:27`'s memory_gb wording | fixed | `9a939fee6b` |
| n3 | `tools/ds4/download_gguf.json` lost its trailing newline | fixed | `2187cb168f` |
| o1 | the report reads as if only "spellings" are unsettled (open question 1) | fixed (one plain sentence added) | `f84bf7e597` |

## Finding 1 (HIGH) - `attn_output_a.weight` mapped to a name the drafter cannot load

`tools/ds4/drafter_pack_gguf.py`: `map_name()` now maps `attn_output_a.weight` (whose `pg.LAYER` entry is the trunk's
post-split spelling `attn.wo_a.slice`) to `mtp.N.attn.wo_a.weight` - the one name `pack_gguf.py`'s drafter path
(`:649`) splits into the engine's `mtp.N.attn.wo_a.slice.<gi>.weight` entries (`src/ds4/ds4_model.cu:8404-8405`,
`:4929-4933`); a 3-D `[groups][o_lora][in]` tensor is flattened to 2-D first, as `pack_gguf.py:602-603` does for the
trunk. The module docstring and `map_name`'s docstring say so. `tools/test_drafter_pack_gguf.py`: the synthetic
dflash GGUF now carries an `attn_output_a.weight` per block, and
`test_the_grouped_output_projection_maps_to_the_packs_split_name` pins the 2-D and the 3-D case (name, flattened
shape, bytes). `tools.test_drafter_pack_gguf`: 8 OK.

Note for the manager: the target name is pinned by the pack's own split rule (`*.attn.wo_a.weight`), not by the real
file - `--list` on the real file still confirms the spelling exists there (GPU/manager test 1 below).

## Finding 2 (MEDIUM) - `--import-model` placed the drafter GGUF where the setup never looks

`saguaro.py` `import_catalog`: `base = d / "dspark"` (was `d.parent / "dspark"`), so the catalog carries 1214's
dflash GGUF at `DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/dspark/` - the model folder's own `dspark/`, where
`ds4_1214_drafter_step` looks for it; the wrong comment with it. `tools/test_setup_ds4.py`
`test_import_model_finds_them` pinned the wrong place ("the places the setup uses") - corrected to the same path.
`REPORT-ds4-1214-pack.md` §1's line corrected with it. `tools.test_setup_ds4`: 115 OK.

## Finding 3 (MEDIUM) - 1214's setup silently used 1017's vision tower

Fixed the "better" way the review names - an explicit refusal until pinned (a 1214 vision pin needs data the
worktree does not have; whether 1214's tower is 1017's cannot be checked here):

- `saguaro.py` `ds4_vision_step` takes `model` and, for `DS4_1214`, refuses the step with a warning (the model reads
  text only) instead of downloading 1017's checkpoint shard 1 / unsloth's mmproj and packing another model's tower
  into 1214's pack; `set_up_ds4` passes `model`. 1017's path is untouched (the default `model = DS4`).
- `REPORT-ds4-1214-pack.md` gains open question 6 (confirm 1214's tower and pin it in `download_gguf.json`'s 1214
  section to turn pictures on).
- `tools/test_setup_ds4.py` `test_1214_refuses_until_its_own_tower_is_pinned` pins the refusal (no download asked,
  no folder made).

## Finding 4 (MEDIUM) - a bare `--setup` re-run on a 1214 install reverted to 1017

`saguaro.py`: new `ds4_model_for(a, prev)` - the model is `--model`'s when given, else read from the config before's
`installer.quant` when it is `DS4_1214` (the ERNIE precedent's `Q.ernie_key(prev)` restore). `set_up_ds4` uses it
(the step-2 line then names the model for 1214 too), and `write_config_ds4` takes an optional `model` (set_up_ds4
passes it; default: `ds4_model_for(a, old)` from the config it reads), so a bare re-run neither leaves the 1214
folder's identity nor overwrites `saguaro-ds4.json`'s `model_name` / `installer.quant` with 1017's.
`tools/test_setup_ds4.py` `test_bare_rerun_keeps_the_models_identity` pins the helper and a two-run config
re-write. `tools.test_setup_ds4`: 115 OK.

## Finding 5 (LOW) - `--check` did not know 1214

`saguaro.py`'s `--check` block: `DS4_1214` added to the `ds4` predicate (it fell to `fam = "glm"` and reported the
GLM engine's card rules), and the finding-4 prev-restore applied for a bare `--check` re-run (the config before's
`installer.quant == DS4_1214` sets `a.model`). `tools.test_setup_ds4`: 115 OK (the check path itself is driven from
`main()` and not unit-tested; the predicate change is the review's own fix text).

## Finding 6 (LOW, latent) - the converter's own-`dspark.*`-keys branch

`tools/ds4/drafter_pack_gguf.py` `geometry()`: the dflash file's own `<arch>.dspark.<leaf>` keys are mapped through
`DSPARK_GGUF_KEYS` to the pack's names (`block_size` -> `dspark_block_size`, `expert_count` ->
`dspark_n_routed_experts`, ... - the same mapping the trunk's `deepseek41.dspark.*` branch uses), instead of the
dotted `dspark.block_size`-style names `pack_gguf.dspark_fill` / `DSPARK_KEYS` cannot read. Unknown leaves are
dropped (they were silently ignored before, under a name nothing reads); the six known keys keep the file's own
values. `tools/test_drafter_pack_gguf.py`: `write_dflash` grew an `extra_kv` parameter (GGUF v3 uint32 / uint32-array
metadata) and `test_the_files_own_dspark_keys_map_to_the_packs_names` pins the mapping against a file whose geometry
differs from V4.1-Flash's. `tools.test_drafter_pack_gguf`: 8 OK.

## Nits

- n1 `611ce965db`: `saguaro.py`'s 1214 comment now names `tools/ds4/drafter_pack_gguf.py`.
- n2 `9a939fee6b`: the report's `memory_gb` line now says ceil of the 165.3 GB the other five shards hold (the
  300.5 GB less the 135.2 GB table shard), the manifest's own rule - the value 166 was right, the wording said the
  165.3 GB was the table shard.
- n3 `2187cb168f`: `tools/ds4/download_gguf.json`'s trailing newline back (JSON re-verified valid).

## Observations - not changed, and why

- **o1 (the report vs `main_proj`/`main_norm`/`norm.weight`)** - addressed in `f84bf7e597`: open question 1 now says
  plainly that the stock command's drafter step refuses the real file until `map_name()` grows those entries. The
  entries themselves are NOT added: the real file's spellings for them are unsettled (open question 1's `--list`
  run settles them), and the converter's rule is refuse-never-guess.
- **`SAGUARO_DS4_DRAFTER` ignored for 1214** - by design (the inline comment at the call site carries the 1214
  rule; the review agrees). Untouched.
- **the template's DSML tags not checkable in the worktree** - left to the manager (test 5 below), as the review
  suggests ("worth one line on the card checklist").
- **`geometry()`'s `--trunk` bare `StopIteration` on a GGUF-less folder** - not changed: the setup never passes
  `--trunk` (the dflash file's own keys or the V4.1-Flash fallback cover 1214), and the review files it as an
  observation, not a defect.
- **`dspark.bin` written in place (no `.part`-then-replace)** - not changed: the review notes it is self-healing
  (the step checks both files) and files it as asymmetric with the house pattern, not a defect.
- **the markov-head dequant covers Q8_0 only** - not changed: the real file's heads are BF16
  (`ref/dspark-README.md:14`); a defensive gap only, and a BF16 pass-through failing the engine's BF16 check is the
  loud failure the converter wants.

## Tests run here (CPU only, one module at a time, `TMPDIR` under `scratch/`)

- `python -m unittest tools.test_setup_ds4` - **115 OK** (the branch's 113 + the finding-3 refusal + the finding-4
  identity test; the finding-2 catalog test corrected in place)
- `python -m unittest serve.test_ds41_conformance` - **37 OK** (unchanged by the fixes; re-run for the record)
- `python -m unittest tools.test_drafter_pack_gguf` - **8 OK** (the branch's 6 + the finding-1 wo_a test + the
  finding-6 own-keys test)
- `python -m unittest tools.test_ds4_drafter` - **11 OK** (1017's drafter path, unchanged; re-run for the record)

No GPU, no engine, no `nvidia-smi`, no CUDA/HIP binary; `serve/qfn_engine.py` (the generated file) untouched; every
commit names its files (no `git add -A`); no attribution lines; no sub-agents.

## GPU / real-file tests left to the manager (none run here)

1. `python tools/ds4/drafter_pack_gguf.py --dflash <model>/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --list`
   on the real file (CPU): confirm every tensor maps - `attn_output_a.weight` now maps to `mtp.N.attn.wo_a.weight`
   (finding 1), and settle the `main_proj` / `main_norm` / `mtp.<last>.norm.weight` entries `map_name()` still lacks
   (report open question 1; until they are added the stock command's drafter step refuses the file).
2. The real conversion + pack build, then the engine load with the drafter on (`--dspark on`): the `mtp.0..2`
   blocks, the `mtp.N.attn.wo_a.slice.<gi>` entries the split now produces, the markov head's BF16 /
   `vocab x rank x 2` check (`ds4_packinfo.cpp:293-297`) - the card half of step 3.
3. The load-based parity set against docs/BENCHMARKS.md's measured 4x T4 bar (agent_bench, lost_read, park,
   save_restore, stall_gate) and the drafter's acceptance rate on/off (report open question 5).
4. The stock command end to end on the card box: `./saguaro.sh --setup --model DeepSeek-V4.1-Flash-1214 --model-dir
   /opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` - now including the vision step's refusal (finding 3; pin
   1214's tower first to see pictures on, report open question 6) and a bare `--setup` / `--check` re-run without
   `--model` (findings 4-5: the 1214 folder and identity kept, saguaro-ds4's card rules checked).
5. 1214's own `encoding/encoding.py` vs the vendored `serve/ds41_encoding.py`, and whether 1214's GGUF template
   carries the DSML tags (report open question 3 + the observation above - if not, the server would render with the
   jinja instead of the pinned encoder); the 1214 repo revision and the licences (open questions 2, 4).