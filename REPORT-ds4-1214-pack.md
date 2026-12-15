# ds4-1214-pack - the STOCK setup packs and runs DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS with its own drafter

Plan: `./PLAN-ds4-1214-pack.md`. Base: `saguaro/q1-ds4-1214-bringup` (its REPORT is in `./ref/`). Branch
`saguaro/q1-ds4-1214-pack`, three commits, one per step (the report is the fourth, force-added past the shared
`info/exclude` that names `REPORT-*.md`, the house way).

Worked **off-card and inside the worktree**: no engine, no GPU, no `nvidia-smi`, nothing outside the worktree read,
listed or written. The 1214 GGUFs and the dflash drafter are on the manager's cards
(`/opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`), so every check below is a CPU one - the setup's own test
harness and synthetic GGUFs - and what only the real files can settle is named as an open question, not guessed past.

| # | plan step | what landed | commit |
|---|-----------|-------------|--------|
| 1 | a manifest entry for 1214 | its own model id, the 6 shards pinned by size + sha256, the table pin, `memory_gb`, the drafter file; `--import-model` finds them | `5f52261317` |
| 2 | the chat template | the pack writes 1214's own `tokenizer.chat_template` (`--gguf-template`); 1017 keeps `chat_template.jinja`; the encoder's parallel tool calls pinned by a round-trip test | `a5963b074a` |
| 3 | the drafter | `tools/ds4/drafter_pack_gguf.py` converts the dflash GGUF to `dspark.json` + `dspark.bin`; wired into `ds4_drafter_step` for the model's own `dspark/`; 1017's drafter path untouched | `5c67ca549a` |
| 4 | the stock command | below | this file |

## 1. The manifest entry (step 1)

`tools/ds4/download_gguf.json`'s new top-level `"DeepSeek-V4.1-Flash-1214"` section pins, from
`ref/ds4-1214-shards-sha256.txt` (verified on mangonel 2026-12-14):

- the 6 UD-IQ2_XXS shards by size + sha256, `bytes` 300475475709;
- `table` = shard 6 (`...-00006-of-00006.gguf`, the Q5_K Engram table) - the setup's Engram rule keys on the pinned
  SIZE, so 1214's own Q5_K shard is what Saguaro keeps, never the 1017-derived Q6_K pair (the bringup's warning);
- `memory_gb` 166 (ceil of the 165.3 GB the other five shards hold - the 300.5 GB less the 135.2 GB table shard -
  the manifest's own rule, as 1017's UD-IQ2_XXS takes: rest 165.303 -> 166);
- `drafter.files`: `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, 7976914912 B, sha256 `adb95a4e...`.

`saguaro.py`: `DS4_1214 = "DeepSeek-V4.1-Flash-1214"`, `DS4_1214_SECTION`, `DS4_1214_QUANT = "gguf-iq2_xxs"`,
`DS4_1214_MODEL_NAME = "deepseek-v4.1-flash-1214"`; `ds4_manifest`, `ds4_gguf_model`, `ds4_memory_gb`,
`ds4_own_table`, `ds4_dir`, `ds4_model_step` all take a backward-compatible `model` parameter; `import_catalog`
emits 1214's 6 shards under `DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/` and the drafter under
`DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/dspark/` (the model folder's own `dspark/`, where `ds4_1214_drafter_step`
looks for it); `choose_family` maps `DS4_1214` to `"deepseek"`; `model_option` resolves
`--model DeepSeek-V4.1-Flash-1214` (and refuses a contradictory `--ds4-quant`), setting `a.ds4_quant`;
`set_up_ds4` threads `model` through and keeps 1214's own table shard; `write_config_ds4` writes `model_name`
`deepseek-v4.1-flash-1214`. `tools/maya_quants.py`: `DS4_1214` + `DS4_1214_IDS`, `resolve()` returns
`("deepseek", None)`.

The repo revision is `REVISION-PENDING`: every file is pinned by size + sha256 (`--import-model` matches on those,
and a download's sha256 check holds whatever the repo moves to), so the revision only says where a fresh download
reads - the manager pins the exact one before downloading (open question 2).

## 2. The chat template (step 2)

The dump (`ref/ds4-1214-dump.txt:24`): the pack wrote `tools/ds4/chat_template.jinja` (1017's) instead of the GGUF's,
and they DIFFER; 1214 changed tool calling (parallel tool calls); the GGUF's template is 19061 chars.

- `tools/ds4/pack_gguf.py`: a `--gguf-template` flag and `choose_chat_template(repo_template, kv, use_gguf)`. With it
  the pack writes the GGUF's own `tokenizer.chat_template`; without it the repo's `chat_template.jinja` still wins (so
  a GGUF and a safetensors pack chat alike), falling back to the GGUF's when that file is absent. 1017 is unchanged.
- `saguaro.py`: `ds4_pack_command(...)` (the pack builder's command line, extracted from `ds4_pack_step` so it is
  testable) adds `--gguf-template` only for `model == DS4_1214`; `ds4_pack_step` takes `model` and `set_up_ds4`
  passes it.
- **The encoder check.** The server renders DeepSeek with `serve/ds41_encoding.py` (the pinned 1017 encoder), not the
  jinja - `serve/frontend.py:174` routes `self.deepseek` to `encode_messages`. That encoder already writes several
  `<｜DSML｜ invoke>` blocks inside one `<｜DSML｜ calls>` block (`render_message`, ds41_encoding.py:674), reads them
  back (`parse_tool_calls`, :895), sorts a turn's tool results by call order (`sort_tool_results_by_call_order`, :238)
  and merges them into one user turn (`merge_tool_messages`, :189). **So 1214's parallel tool calls need no encoder
  change** - pinned by `serve/test_ds41_conformance.py::Rendering::test_parallel_tool_calls_share_one_block_and_round_trip`
  (a two-call turn renders one block with two invokes and parses back to both calls). The pack's jinja is what the
  server reads to classify the family (`self.deepseek`, frontend.py:73 - 1214's template carries the DSML tags), so
  writing 1214's own keeps that classification honest.

What a real 1214 template still has to settle is named as open question 1.

## 3. The drafter converter (step 3)

`ref/dspark-README.md` + `ref/ds4-1214-dump.txt:25-33`: the drafter is `dflash`, 78 tensors (2 BF16 / 42 F32 /
9 MXFP4 / 25 Q8_0), three `mtp.0..2` blocks, no embeddings or LM head (it borrows the trunk's), **0 `mtp.*` tensors**
("other names need mapping"), no `dspark.*` metadata of its own. The pack takes a drafter from `dspark.json` +
`dspark.bin` (`drafter_pack.py`'s formats), never a GGUF (`pack_gguf.py:455` refuses a non-`deepseek41` architecture
among the shards), so the dflash file is converted, never dropped beside the shards.

`tools/ds4/drafter_pack_gguf.py` (new):

1. parses the dflash GGUF with the pack's own `Gguf` reader, checks `general.architecture == "dflash"`;
2. **names**: maps the file's `blk.N.<name>` the way `pack_gguf.py` maps the trunk's - its `LAYER` table
   (`attn_q_a.weight` -> `attn.wq_a.weight`, `ffn_gate_exps.weight` -> `ffn.experts.w1`, ...) - under `mtp.N.` rather
   than `layers.N.`, plus the two drafter-only heads (`markov_head`, `confidence_head`) the trunk's table has no entry
   for. A stacked `ffn_gate_exps` (`[n_exp][out][in]`) becomes an entry an expert (`mtp.N.ffn.experts.E.w{1,2,3}.weight`),
   the engine's own counting names (`ds4_packinfo.cpp:262`/`:305`);
3. **bytes copy as they are** - the GGUF already holds the pack's ggml types (MXFP4 / Q8_0 / BF16 / F32), no
   requantisation; the one conversion is the markov head: a Q8_0 one is dequantised to BF16 for the engine's
   tensor-parallel head check (`ds4_packinfo.cpp:293` wants `mtp.N.markov_head.embed.weight` BF16,
   `vocab x markov_rank x 2` bytes);
4. **`dspark.bin`** in `drafter_pack.py`'s order - the plain tensors sorted, then each role's experts back to back,
   256-byte alignment between groups (`drafter_pack.order`, lifted to module level so both packers share it);
   **`dspark.json`** `{"from": [...], "tensors": [[name, dtype, offset, bytes, shape], ...], "config": {...}}`;
5. **geometry**: the dflash file's own `dspark.*` keys when it carries any, else `--trunk`'s
   `deepseek41.dspark.*`, else DeepSeek-V4.1-Flash's own (`pack_gguf.DSPARK_V41_FLASH` = block_size 5, noise_token_id
   128799, markov_rank 256, 128 experts, top 3, target_layers [37,38,39]) - which is exactly 1214's, confirmed by
   `ref/ds4-1214-dump.txt:21`. `pack_gguf.dspark_fill` takes the same fallback at pack time.

`saguaro.py`: `ds4_1214_drafter_model()` (the manifest's 1214 / drafter) and `ds4_1214_drafter_step(a, d)` (download
the dflash GGUF, convert with `drafter_pack_gguf.py`); `ds4_drafter_step` takes `model` and routes `DS4_1214` there -
1017's path (alt / quant / maya / checkpoint) is untouched. `set_up_ds4` puts 1214's drafter in the **model folder's
own `dspark/`** (`d / "dspark"`, a flat folder has no per-repo parent to share one in - the bringup's open question 4)
and names it explicitly (`--drafter dspark/dspark.json`), since `pack_gguf.py`'s default is the parent's `dspark/`.
The dflash GGUF is left beside the converted files (it is the pinned source, not the setup's own download).

**The one thing a synthetic file cannot settle** (open question 1): the dflash file's own tensor spellings. The bringup
deferred them to the file ("the file's own tensor names settle item 2", `ref/REPORT-ds4-1214-bringup.md:264`), and the
dump counts `mtp.*` = 0 without listing the rest. The converter therefore maps what `pack_gguf.LAYER` + the two heads
cover and **REFUSES and lists any name it does not map** - it never guesses a spelling into a wrong tensor. The
manager confirms the real file with:

```
python tools/ds4/drafter_pack_gguf.py --dflash <model>/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --list
```

which prints every tensor, its type and shape, and the `mtp.*` name it maps to (or `UNMAPPED`); anything `UNMAPPED`
is added to `map_name()`. The conversion itself is exercised end to end by `tools/test_drafter_pack_gguf.py` on a
synthetic two-block dflash GGUF (names map, experts split an entry each, the markov head BF16 - dequantised from a
Q8_0 one too - the geometry falls back to V4.1-Flash's, and `pack_gguf.drafter_experts` / `dspark_fill` take the
result).

## 4. The stock command (step 4), and what the pack step writes

In the saguaro-beta install, against the manager's files:

```
./saguaro.sh --setup --model DeepSeek-V4.1-Flash-1214 \
    --model-dir /opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS
```

`--model DeepSeek-V4.1-Flash-1214` is the model id of its own (step 1): `model_option` resolves it to `DS4_1214` and
its one quant (`gguf-iq2_xxs`), so no `--ds4-quant` is needed and a contradictory one is refused - the cleaner form
the bringup's §2.5 waited for (it had to pass `--model ...1017 --ds4-quant gguf-iq2_xxs` against the manager's 1214
folder). `--model-dir` is honoured by `ds4_dir` first, so the setup works on the files already there. `--yes` makes it
unattended; `--no-start` sets up without starting the dashboard.

What the setup then does, and what the pack step (step 6, `ds4_pack_step` -> `pack_gguf.py`) writes into
`<model>/maya-ds4/`:

- the 6 shards are checked against the manifest's sizes + sha256 (already there via `--model-dir`);
- the drafter: `dspark/` holds the converted `dspark.bin` + `dspark.json` (the dflash GGUF converted on the spot, or
  downloaded first if absent);
- `pack_gguf.py --model <model> --drafter <model>/dspark/dspark.json --gguf-template --shards <the 6>` writes:
  - `ds4.txt` - the geometry, including the `dspark_*` keys (block_size 5, noise_token_id 128799, markov_rank 256,
    128 experts, top 3, target_layers 37/38/39) the engine loads the drafter's blocks under;
  - `tensors.txt` - the file list (the 6 shards + `dspark/dspark.bin`) and every tensor: the trunk's, the Engram
    tables', and the drafter's `mtp.0..2.*` blocks (counted by `mtp.N.attn.wq_a.*`, their experts by
    `mtp.N.ffn.experts.E.w{1,2,3}`, the markov head BF16);
  - `engram.bin` - the Engram hash tables;
  - `tokenizer/` - `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, and `chat_template.jinja` =
    **1214's own** (`--gguf-template`), not 1017's;
  - the sources record (`PACK_SOURCES`, the tools' hash - so a changed `pack_gguf.py` rebuilds it).

The drafter's `dspark.bin` is referenced, not copied (tensors.txt lists it; the `mtp.*` entries point into it). The
generated config (`write_config_ds4`) carries `--dspark none` - the writer's until-measured rule for a pack that holds
the drafter; setup step 9's `--drafting` / `--speed-calibration` settles `on` or `off`, and the manager's parity test
arms `on` (the bringup's §3.4, §4).

## Open questions for the manager (the card box)

1. **The dflash tensor spellings** (step 3). The converter maps `blk.N.<name>` via `pack_gguf.LAYER` + the two heads
   and refuses anything else; run `--list` on the real file and add any `UNMAPPED` name to `map_name()`. Until then
   the conversion is proven on a synthetic dflash GGUF, not the real one. Note: besides the spellings, the engine also
   wants `mtp.0.main_proj.weight` / `mtp.0.main_norm.weight` and `mtp.<last>.norm.weight`
   (`src/ds4/ds4_model.cu:8508-8509`, `:4985`, `:8456`), for which `map_name()` has no entries yet - so the stock
   command's drafter step REFUSES the real file (naming what it does not map) until those entries are added; `--list`
   shows them as `UNMAPPED`.
2. **The repo revision** (step 1). `REVISION-PENDING` in the manifest; pin the exact `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`
   revision before a fresh download (the files are pinned by size + sha256 regardless).
3. **The encoder against 1214's own** (step 2). `serve/ds41_encoding.py` is vendored from 1017 and handles parallel
   DSML tool calls (pinned). Diff 1214's checkpoint `encoding/encoding.py` against it for any NEW token or tag
   structure 1214 introduced - off-worktree, so not checkable here. The pack now carries 1214's own jinja; the server
   still renders DeepSeek with the pinned encoder.
4. **The licence** (step 1). The manifest says `MIT` (the 1017 repo's); confirm the 1214 repo's and the dflash
   drafter's actual licence before it ships (the bringup's checklist §5: a third-party drafter's licence checked,
   opt-in if none declared).
5. **The card test** (the bringup's §4). Nothing here touches a GPU: the load-based parity test (agent_bench, lost_read,
   park, save_restore, stall_gate against docs/BENCHMARKS.md's measured 4x T4 bar), the drafter's acceptance rate, and
   the real 1214 header/template/drafter reads are the manager's.
6. **1214's vision tower** (review finding 3). The manifest's `vision`/`mmproj` pins are 1017's checkpoint's
   (`deepseek-ai/DeepSeek-V4.1-Flash-1017` + unsloth's mmproj of it), and whether 1214's tower is the same cannot be
   checked in the worktree - so 1214's setup now REFUSES the vision step (the model reads text only) rather than
   silently downloading and packing another model's tower. Confirm 1214's tower (same as 1017's, or its own) and pin
   it in `download_gguf.json`'s 1214 section to turn pictures on (`--no-vision` says the same thing explicitly).

## Tests and commits

CPU only, no GPU, no engine, no network, one module at a time:

- `python -m unittest tools.test_setup_ds4` - **113 OK** (steps 1-3: the manifest + model id, `--import-model`,
  `choose_chat_template` + `ds4_pack_command`, the 1214 drafter model + step + the 1017 routing guard);
- `python -m unittest serve.test_ds41_conformance` - **37 OK** (step 2: the encoder's parallel-tool-call round trip +
  the 36 existing);
- `python -m unittest tools.test_drafter_pack_gguf` - **6 OK** (step 3: the converter on a synthetic dflash GGUF);
- `python -m unittest tools.test_ds4_drafter` - **11 OK** (step 3: 1017's drafter path, after `drafter_pack.order`
  was lifted to module level - no regression).

Commits on `saguaro/q1-ds4-1214-pack`: `5f52261317` (step 1), `a5963b074a` (step 2), `5c67ca549a` (step 3), this
file (step 4 + the report). No attribution lines; named-path commits; no sub-agents; no questions asked.