# REPORT-ds4-1214-bringup.md - DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS on mangonel: the four items of PLAN-ds4-1214-bringup.md, off-card

Branch `saguaro/q1-ds4-1214-bringup`, base `482bf006e0`. The plan's four steps (the GGUF headers, the stock run
config, the DSpark drafter, the card test plan) plus the manager's PLAN-UPDATE-ds4-1214-bringup.md (12-14 22:00,
the drafter OK'd and downloading). No GPU, no engine, no nvidia-smi was run; nothing tracked changed - the run's
artifacts are under `scratch/ds4-1214/` (git-ignored, the house rule) and this report carries their key content,
so nothing depends on the scratch surviving.

## 0. What this run could and could not reach (the constraints, disclosed first)

The run stayed inside the worktree: no path outside it was read, listed or written. The plan names four things
that live outside it, so each is either reproduced from the repo or handed to the manager as a named check:

- **The 1214 GGUFs** (`/opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/`, 6 shards, 300.5 GB): the headers
  could not be read here. What the repo pins instead - 1017's UD-IQ2_XXS, the quant 1214's files mirror - is in
  §1.1, the engine's full contract a header must satisfy is in §1.2, and §1.3 hands the manager the dump script
  (Appendix A, smoke-tested here) that reads the real headers on the box.
- **The live 1017 GSQ-RCO-IQ2_XS config** (`/opt/llm/saguaro/configs/`) **and its llama-swap entry**: unreadable
  here. What the repo records about that config (docs/BENCHMARKS.md's 4x T4 row: 1M context, DSpark; the EP setup
  commit's "what mangonel ran by hand") is carried in §2.3; the rest of the live file is an open question for the
  manager to diff (§2.3's uncarried list).
- **The two AB logs** (`logs/maya/AB-ds4-three-quants.md`, `logs/maya/AB-ds4-gsq-vs-udq2kxl-20261123.md`): not in
  this repo or its history (verified - `git log --all` name and pickaxe searches for `AB-ds4`, `three-quants`,
  `gsq-vs-udq2kxl`, `udq2kxl` all empty). The parity plan (§4) compares against docs/BENCHMARKS.md's measured 4x
  T4 row instead; the manager folds the AB arms in if they add any (the names suggest a three-quant arm and a
  GSQ-vs-UD-Q2_K_XL arm the repo does not carry).
- **The drafter file** (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, 7.98 GB, still downloading per PLAN-UPDATE):
  its shape is what PLAN-UPDATE states (architecture `dflash`, 78 tensors, borrows the target's embeddings + LM
  head, MXFP4 routed experts, Q8_0 FP8-source projections); §3 answers the plan's item 3 from that plus the
  engine's own readers, and the dump script's `--drafter` mode reads the real file when it lands.

What the repo DID hold and was used: the 1017 UD-IQ2_XXS pins (`tools/ds4/download_gguf.json`), the U2
setup-parity report recovered from git history (`51d7bff9ad^:REPORT-u2-setup-parity-mangonel.md` - mangonel's
hardware shape and what the stock setup writes for DeepSeek on it), the MI50 DeepSeek configs
(`fa5bc1bc62:docs/mi50/configs/` - a committed DS4 config's shape), the engine's own readers
(`tools/ds4/pack_gguf.py`, `src/ds4/ds4_packinfo.cpp`, `src/ds4/ds4_model.cu`), and the setup's writers
(`saguaro.py`'s `write_config_ds4` / `ds4_pack_step` / `ds4_drafter_step`, run through their own test harness's
patches - §2).

## 1. The 1214 GGUF headers against what the ds4 engine reads (plan step 1)

### 1.1 The baseline: 1017's UD-IQ2_XXS, which 1214's files mirror

The setup already offers 1017's UD-IQ2_XXS (`--ds4-quant gguf-iq2_xxs`), pinned in
`tools/ds4/download_gguf.json` (`quants.UD-IQ2_XXS`, repo `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, revision
`8a6ec9cf118e785a362ea94ee123c61c70553be6`):

| shard | bytes | |
|---|---:|---|
| 00001-of-00006 | 5,780,923 | (the header shard) |
| 00002-of-00006 | 49,955,895,008 | |
| 00003-of-00006 | 49,950,675,200 | |
| 00004-of-00006 | 48,971,469,632 | |
| 00005-of-00006 | 16,419,622,240 | |
| 00006-of-00006 | 135,172,021,792 | **the Engram tables, Q5_K** (the manifest's `table` pin) |
| total | 300,475,464,795 | 300.48 GB; `memory_gb: 166` (the files but the tables) |

The manifest's own words for it: "experts IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / Q2_K / IQ3_XXS by layer, dense
weights Q5_K / Q6_K / Q8_0 / BF16, the Engram tables Q5_K (in its last shard)". The plan's 1214 description -
6 shards, 300.5 GB, shard 6 at 135.2 GB "the Q5_K Engram table (same size as unsloth's engram/...-Q5_K)" -
matches this shape shard for shard (135.2 GB is 135,172,021,792 rounded). Two consequences, both for the manager:

1. **sha256-compare the 1214 shards against these pins** (the download is sha256-verified per the plan). Identical
   hashes would mean 1214 is 1017's UD-IQ2_XXS under a new repo name - every switch and number then carries over
   unchanged and the header dump is a formality. Different hashes mean the header diff is real and §1.2's checks
   are the gate. This is open question 1.
2. **The setup's Engram rule keys on the pinned SIZE** (`saguaro.py`'s `set_up_ds4`: a quant whose table shard is
   present whole keeps its own tables; one missing or a byte off is trimmed from the file list and Saguaro's Q6_K
   tables - 1017-derived - are downloaded instead, `ds4_own_table` / `ds4_abl_engram_step`). A 1214 manifest entry
   must pin 1214's own sizes, and if 1214's tables differ from 1017's the Q6_K substitution would be the WRONG
   tables for the new checkpoint - 1214's own Q5_K shard (present, whole) is the right one, and the pack reads it
   in place from the SSD.

### 1.2 The contract a 1214 header must satisfy (every check the engine and the pack apply)

- **Architecture**: `general.architecture` must be `deepseek41` - the pack refuses anything else
  (`tools/ds4/pack_gguf.py:455`); a `deepseek41-engram` file is the tables' own side set. The 1214 drafter's
  `dflash` is NOT a model architecture (§3) and must stay out of the shard folder - the `dspark/` placement the
  manager used is the right one.
- **Tensor types**: the pack reads F32, F16, Q8_0, BF16, MXFP4, MXFP8 (ggml 67 or unsloth's 43), and the low-bit
  expert types Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS,
  IQ1_M (`pack_gguf.py` TYPES); any other ggml type refuses the file. The engine's kernels: routed experts take
  MXFP4 + those K/IQ types (`ds4_model.cu:4038`), dense matrices take BF16/F16/F32/I32 plus the low-bit types but
  NOT MXFP4 (experts only, `ds4_model.cu:3787`), the token embedding takes BF16/Q8_0/Q4_K/Q5_K/Q6_K
  (`ds4_packinfo.cpp:362`), the Engram tables take Q6_K/Q5_K/IQ4_NL/MXFP8/F8_E4M3 (`ds4_packinfo.cpp:354`).
  1017's UD-IQ2_XXS mix (the per-layer expert types above, Q5_K/Q6_K/Q8_0/BF16 dense, Q5_K tables) sits inside
  all of these; 1214's must too - the dump script lists every type it finds and flags the rest.
- **Names**: every tensor must map - `blk.N.<name>` through the LAYER table or `token_embd` / `output_norm` /
  `output` through GLOBAL; an unmapped tensor REFUSES the pack (`pack_gguf.py:602`). Newer converters' spellings
  are translated (NEWER_KEYS: `kv_source_layer_ids`, `index_source_layer_ids`, the candidate-indexer keys,
  `dspark_target_layer_ids`, the `engram.layer_ids` family), llama.cpp's `ple.*` Engram metadata and its one
  `per_layer_token_embd` tensor are split back into the per-layer names (`ple_to_engram`, `split_ple`), and the
  Engram hash parameters as I32/I64 tensors are read (`HASH_TENSORS`). Metadata the pack does not know is ignored
  (the dump script lists the unknown architecture-prefixed keys for the review); there is no other place for
  "metadata the engine does not know" to hurt - except the chat template, below.
- **Geometry gates** (`ds4_packinfo.cpp:250`): `head_dim == 512`, `index_head_dim == 128`, experts a token <= 8,
  `hyper_connection.count <= 8` - a 1214 that changed any of these CANNOT load, and the dump script says so.
- **The drafter's geometry lives in the trunk's metadata**: `dspark.block_size`, `dspark.noise_token_id`,
  `dspark.markov_rank`, `dspark.expert_count`, `dspark.expert_used_count`, `dspark.target_layers` (or the newer
  spellings). Missing, they are filled from the drafter's `.json`, or - only when the trunk is
  DeepSeek-V4.1-Flash's (hidden 5120 / 40 layers / 384 routed experts) and the vocabulary passes the noise token -
  from DeepSeek-V4.1-Flash's own values (5 / 128799 / 256 / 128 / 3 / layers 37,38,39) (`pack_gguf.py`
  `dspark_fill`, `DSPARK_V41_FLASH`). And the engine loads the drafter's blocks ONLY while `compress_ratios` has
  entries past the trunk's layers (`ds4_packinfo.cpp:266`/`:271`) - 1017's GGUFs carry them; 1214's header must
  too, or the drafter never loads.
- **Engram metadata**: `engram.layers` / `max_ngram_size` / `head_count` / `head_dim` / `token_map` /
  `multipliers` / `primes` / `offsets` / `pad_token_id` (or `ple.*`, or the hash tensors, or `engram.file` naming
  the tables' file); `write_engram`'s counts must agree (multipliers = layers x ngram, primes = offsets =
  layers x (ngram-1) x heads).
- **MTP / DSpark presence in the GGUF**: the GGUF carries no drafter blocks - the engine's drafter is the DSpark
  blocks packed from the drafter file (§3); what the GGUF carries is the `dspark.*` geometry above. (The ds4
  engine has no `--mtp` path - that is QFN's; DS4 drafts with DSpark only.) The dump script prints the `dspark.*`
  keys it finds and the `compress_ratios` count against the layer count.
- **Tokenizer**: `tokenizer.ggml.tokens` / `merges` / `token_type` / `bos` / `eos` / `pad` (the pack's
  `write_tokenizer`); the chat template - note the pack writes `tools/ds4/chat_template.jinja`'s template OVER the
  GGUF's own whenever the repo's exists (`pack_gguf.py:674-676`): if 1214 changed its template, the pack would
  silently keep the 1017-era one. The dump script compares the two and says DIFFERS when they differ.

### 1.3 The dump (the manager's, on the box)

`scratch/ds4-1214/dump-header.py` (Appendix A) reuses the pack's own reader (`pack_gguf.Gguf`, the newer-key /
ple / split mappings), so it reports what the pack would see; smoke-tested here on synthetic GGUFs
(`scratch/ds4-1214/smoke-dump.py`, PASS - §5). On mangonel:

    <install>/.venv/bin/python <worktree>/scratch/ds4-1214/dump-header.py \
        /opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS \
        --drafter /opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf

It prints, per the contract above: the architecture verdict, the gates' verdict, `compress_ratios` against the
layer count, the Engram layers / types / counts, the per-role expert and dense types against the kernel lists,
the `dspark.*` keys, the unknown-key list, the tokenizer and the template comparison - and the same for the
drafter file (architecture, `mtp.*` tensor count and blocks, types, embeddings presence, `dspark.*` keys). Exit
0 when nothing refuses. Until it runs, step 1's answer is: **the engine's contract is §1.2, the 1214 files match
the 1017 UD-IQ2_XXS shape the contract was built for, and the sha256 comparison (open question 1) plus this dump
are what closes the item.**

## 2. The run config the stock setup would write (plan step 2)

### 2.1 How it was produced (the tools path, not a hand config)

`scratch/ds4-1214/generate-config.py` (Appendix B) calls the setup's OWN writer - `saguaro.py`'s
`write_config_ds4`, the way `tools/test_setup_ds4.py`'s Config harness calls it - with mangonel's shape from the
recovered U2 report (4x Tesla T4 sm_75 compute-only ~15.0 GiB each, 2x Xeon E5-2660 v2 AVX1, 252 GB RAM;
`docs/RELEASE-CHECKS.md:43` agrees: "mangonel | 4x Tesla T4, CUDA 13, AVX1, llama-swap"), the quant
`gguf-iq2_xxs` (1214's files are that quant's layout, §1.1), and a pack state as it will be after the model
files are there and the drafter is packed in (§3): the context comes from the setup's own
`ds4_recommended_context(60, 252, 166, 4, 1)` = 262144. The machine-specific block (exe / cwd / pack / tokenizer
/ model_dir / slots / log paths, port) carries the generator's stand-in paths; on mangonel the setup itself writes
the real ones. The plan wants the file in the saguaro-beta install's configs - a setup writes
`saguaro-ds4.json` beside `saguaro.py` (`tools/config_names.py`'s rule), so on the beta install that is
`<beta install>/saguaro-ds4.json`; until the two gaps in §2.4 close, the manager copies the generated file there
with the real paths (or runs the stock command of §2.5 after they close).

### 2.2 The generated config (the writer's output; the stand-in paths rendered as placeholders)

    {
     "exe": "<install>/build/saguaro-ds4",
     "args": ["--pack", "<models>/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/maya-ds4",
              "--max-context", "262144", "--tp", "2", "--vision", "off",
              "--dspark", "none", "--reserve-mib", "512",
              "--expert-profile", "<install>/var/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/expert-profile.bin"],
     "cwd": "<install>",
     "tokenizer": "<models>/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/maya-ds4/tokenizer",
     "model_name": "deepseek-v4.1-flash",
     "gpu": [0, 1, 2, 3],
     "sampling": {"temperature": 1.0, "top_p": 1.0},
     "reasoning_effort": "high",
     "lib_dirs": [],
     "port": 8080,
     "env": {"SAGUARO_DS4_EP": "1", "SAGUARO_DS4_EP_PAIRS": "0:1,2:3",
             "SAGUARO_DS4_SLOT_DIR": "<install>/var/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS/slots"},
     "log": "<install>/saguaro-ds4.log",
     "installer": {"family": "deepseek", "models_dir": "<models>",
                   "quant": "DeepSeek-V4.1-Flash-1017", "ds4_quant": "gguf-iq2_xxs",
                   "model_dir": "<models>/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS", "written": "2026-12-14 22:13"}
    }

(the generator's stand-in paths rendered as `<install>` / `<models>`; the raw file keeps the literal scratch
paths. The run script `run-saguaro-ds4.sh` comes with it.)

### 2.3 The 1017 GSQ config's shipped DS4 switches: carried, and not carried

The live 1017 GSQ-RCO-IQ2_XS config and its llama-swap entry are outside the worktree (§0), so nothing could be
read from them; what the repo records about that config is carried where it still applies, and the rest is listed
as uncarried:

| switch | in the generated config | from / carries? |
|---|---|---|
| `--tp 2` | yes | the stock `min(2, gpus)` rule - matches mangonel's 2+2 pairing; the 1017 GSQ run was on the same four cards |
| `SAGUARO_DS4_EP=1` + `SAGUARO_DS4_EP_PAIRS=0:1,2:3` | yes | expert-parallel decode - what mangonel "ran by hand" per `saguaro.py`'s `ds4_ep_pairs` comment ("so a stock --setup on a multi-GPU box no longer misses what mangonel ran by hand", commit `6e8ca4a456`, 12-06); stock on HEAD, so it carries |
| `--reserve-mib 512` | yes | the stock headless-compute-only rule (`gpu_reserve_mib`: 512 on cards with no display, T4s included) |
| `--dspark` | `none` | the writer's until-measured rule (`saguaro.py:9202`: the pack has the drafter, so `--dspark none` until the speed calibration finds that drafting pays). The 1017 GSQ live run was measured WITH DSpark (docs/BENCHMARKS.md's row says so) - so the parity test arms `on` (§4) and the manager's `--speed-calibration` / `--drafting` decides the production value |
| `--max-context` | `262144` | the stock recommendation for this machine. The 1017 GSQ live ran **1M** (same BENCHMARKS row) - carry `1048576` only once 1214's header confirms its `context_length` / `max_position_embeddings` reach 1M (§1.2); until then the stock value stands |
| `SAGUARO_DS4_SLOT_DIR` (+ keeping on) | yes | stock: the install's own state folder; `SAGUARO_DS4_SLOT_KEEP=0` turns keeping off (the MI50 prod config's `MAYA_DS4_SLOT_KEEP=1` is the old name's keeping-on, the default now) |
| `--expert-profile` | yes | stock: the install's state copy, seeded from `data/expert-profile-ds4.bin` (40 layers x 384 experts - 1214 must keep that geometry or the seed is refused, §1.2) |
| sampling 1.0/1.0, effort `high`, `model_name deepseek-v4.1-flash` | yes | the model's own (`MODEL_DEFAULTS["deepseek"]`), every setup |
| `--vision off` | yes | stock for this quant with no vision tower in the pack; the UD quants CAN take unsloth's mmproj (`ds4_vision_step`) - whether 1214's repo ships one is part of the pins (§2.4) |
| `--ssd-cache auto` | no | AMD-only: the setup writes it for HIP Linux, and the engine turns it off where every expert fits in RAM - it does not apply on CUDA mangonel (the 9070 XT figures that carry it are a different machine) |
| `--parallel` | no (stock writes nothing) | mangonel's agent count drives it (checklist §4: the production profile's `--parallel` matches the agent count) - open question 5 |
| the live file's env tuning, `--prefill-chunk`, host / api_key / port, log paths, llama-swap's entry env | **could not carry** | the live config and the llama-swap entry are outside the worktree (§0); the manager diffs them against this file - everything the repo does NOT record about that config is in this line |

One identity note: the stock writer records `installer.quant: "DeepSeek-V4.1-Flash-1017"` (the family constant
`DS4`) and `model_name: "deepseek-v4.1-flash"` even for 1214's files - a 1214 config carries the 1017-era names
unless the manager wants a 1214 identity (a setup-side naming change, out of this plan's scope; open question 6).

### 2.4 What stands between 1214 and the stock setup (the two data gaps)

1. **No pins for 1214's files.** `download_gguf.json` pins 1017's; `--import-model` matches by the published
   size + sha256 (`tools/maya_import.py`), so it cannot see 1214's files either. Today a stock `--setup` pointed
   at the 1214 folder would try to DOWNLOAD 1017's files into it. The fix is a U8-style manifest entry: repo
   `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, its revision, the 6 shards' sizes + sha256 (the manager's verified
   hashes), the `table` pin (shard 6, §1.1's rule), `memory_gb`, and the drafter file(s) (§3). Open question 2.
2. **The drafter conversion** (§3): until a tool packs the `dflash` GGUF into `dspark.json` + `dspark.bin`, the
   setup's drafter step would fall through to the 1017-era drafter (the shared Maya `dspark.bin` or the 1017
   checkpoint's shards) - the WRONG checkpoint's drafter for a 1214 trunk (weak drafts; the target verifies, so no
   wrong tokens, but the measurement is meaningless and the manager OK'd 1214's own drafter).

### 2.5 The stock command once the gaps close

    ./saguaro.sh --setup --model DeepSeek-V4.1-Flash-1017 --ds4-quant gguf-iq2_xxs \
        --model-dir /opt/llm/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS      # (in the saguaro-beta install)

(`--model-dir` is honoured by `ds4_dir`; the manifest entry of §2.4 makes the file checks pass on 1214's own
shards. A 1214 model id of its own - `--model DeepSeek-V4.1-Flash-1214` - is the cleaner form once the setup
carries the name; open question 6.)

## 3. The DSpark drafter: what the engine needs to load 1214's (plan step 3 + PLAN-UPDATE)

### 3.1 What 1214 ships, and the size corroboration

PLAN-UPDATE: `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, 7.98 GB, `general.architecture = dflash`, 78 tensors,
borrows the target's embeddings + LM head, MXFP4 routed experts, Q8_0 FP8-source projections; a BF16 variant also
exists (not downloaded). The engine's own shared drafter (`download_gguf.json`'s `maya.drafter`:
`dspark/dspark.bin`, 7,967,616,768 B = 7.97 GB) is "DeepSeek's FP4 experts as released, its FP8 dense weights in
Q8_0 (the engine's formats: used as it is)" - the SAME recipe at the SAME size. 1214's Q8_0 file is that drafter
in a GGUF container.

### 3.2 Which the engine can load - the contents yes, the container no

- **The contents: yes, both variants.** MXFP4 routed experts are the engine's own expert format - the trunk runs
  them on unsloth's Q8/Q4 quants, the loader's expert list includes MXFP4 (`ds4_model.cu:4038`), the pack reads
  ggml type 39 (`pack_gguf.py` TYPES), and the drafter's experts go through the same expert layout as the trunk's
  (`ds4_packinfo.cpp` maps `mtp.N.ffn.experts.E.w{1,2,3}` through the same kernel table). Q8_0 dense matrices are
  read as they are (`ds4_model.cu:3787`: BF16, Q8_0, or the low-bit types), BF16 dense likewise. **Nothing to add
  to the kernels.** The engine's drafter is the pack's `mtp.*` tensors; it borrows the trunk's embeddings and head
  exactly as the dflash file does (the markov head's embed is the drafter's own tensor, `vocab x markov_rank`).
- **The container: no.** The pack takes the drafter from `dspark.json` + `dspark.bin` (`drafter_pack.py`'s
  formats; `pack_gguf.py --drafter`); nothing in the tree reads a drafter GGUF, and `pack_gguf.py:455` refuses a
  non-`deepseek41` architecture among the model's shards - so the `dflash` file must stay in `dspark/` (the
  manager's placement is right) and be converted, never dropped beside the shards.
- **Q8_0 or BF16: take the Q8_0.** 7.98 GB against the BF16 variant's roughly double, the same recipe the engine
  measured with (the shared 7.97 GB drafter), and the dense weights' checkpoint source was FP8 anyway - Q8_0 keeps
  more than the source. The BF16 variant adds no measured acceptance. License: the 1017 GGUF repo is pinned MIT in
  the manifest; confirm the 1214 repo's licence before it ships (checklist §5: a third-party drafter's licence
  checked, opt-in if none declared) - open question 3.

### 3.3 The pack step the engine needs (the conversion spec)

A converter - a new tool (e.g. `tools/ds4/drafter_pack_gguf.py`, or a `--gguf` mode on `drafter_pack.py`), CPU
only, no GPU:

1. Parse the GGUF with the pack's own `Gguf` reader; check `general.architecture == "dflash"` and that the
   tensors are the drafter's blocks (the README.md beside the download, or the dump script's `--drafter` mode,
   lists them - the file's own tensor names settle item 2).
2. **Names**: the engine counts the drafter's blocks by `mtp.N.attn.wq_a.*` and its experts by
   `mtp.N.ffn.experts.E.w{1,2,3}` (`ds4_packinfo.cpp:262`/`:305`). If the dflash file spells them otherwise, the
   converter maps them to the checkpoint's `mtp.N.*` names (the names `dspark.json` lists and `tensors.txt`
   carries).
3. **`dspark.bin`**: the tensors in `drafter_pack.py`'s order - the block's plain tensors, then each role's
   experts back to back (expert e of a role at the first one's offset + e x its size, "as the GGUF stacks them"),
   256-byte alignment between groups - and **`dspark.json`**: `{"from": [...], "config": {the dspark_* keys from
   the GGUF's metadata}, "tensors": [[name, dtype, offset, bytes, shape], ...]}` with the pack's dtype names
   (MXFP4 / Q8_0 / BF16 / F32). The MXFP4 and Q8_0 bytes copy as they are (no requantisation).
4. **The markov head**: the engine's tensor-parallel head check wants `mtp.N.markov_head.embed.weight` BF16,
   `vocab x markov_rank x 2` bytes (`ds4_packinfo.cpp:293`; mangonel runs `--tp 2`) - dequantise it to BF16 in
   the conversion if the file stores Q8_0 (Q8_0 -> BF16 rounds; it biases drafts only, the target verifies every
   draft).
5. **The geometry**: the GGUF's `dspark.*` metadata into `dspark.json`'s `"config"` - `pack_gguf.dspark_fill`
   takes it when the trunk GGUF leaves the keys out, else falls back to DeepSeek-V4.1-Flash's own
   (5 / 128799 / 256 / 128 / 3 / [37,38,39]) ONLY for a 5120 / 40 / 384 trunk whose vocabulary passes the noise
   token. 1214's values come from its header (§1.2's dump prints them); a trunk that changed geometry needs its
   own values, not the fallback.
6. **Then the stock pack**: `pack_gguf.py --model <1214 folder> --drafter <folder>/dspark/dspark.json --shards
   <the 6>` - the setup's `ds4_pack_step` passes `--drafter` itself. One layout note: the setup's default drafter
   folder is the quant folder's PARENT's `dspark/` (shared by a repo's quants), and `pack_gguf.py`'s default is
   `model.parent/dspark/` - for a flat single-folder model like 1214's, `<1214>/dspark/` needs the explicit
   `--drafter` (the setup's `dj` gives it when `ds4_drafter_step` finds it) or a one-line tweak / symlink so the
   drafter folder is the model folder's own. Open question 4.
7. **Trunk-side check**: the trunk GGUF's `compress_ratios` must carry entries past the trunk's layers or the
   converted drafter never loads (§1.2) - the dump script's line answers it.

### 3.4 In the config

The generated config (§2.2) carries `--dspark none` - the writer's until-measured rule for a pack that holds the
drafter. Once the conversion lands and the pack is rebuilt with it, setup step 9 (`drafting_choice` /
`--speed-calibration` / `--drafting`) settles `on` or `off`; the manager's parity test arms `on` (§4) because the
1017 GSQ baseline was measured with DSpark.

## 4. The card test plan for the manager (plan step 4 - the checklist's LOAD-BASED parity test)

The gate is docs/NEW-MODEL-CHECKLIST.md §1: "Run the same agent-style workload on the old engine and the new one,
same cards, clocks locked... The new engine must match or beat the old one before agents, Hermes or a production
default move to it." Short-prompt benches are not enough (the checklist's Qwen4 lesson).

### 4.1 Before any card time (off-card, no GPU)

1. The header dump (§1.3) - exit 0, gates OK, `compress_ratios` past the layers, the Engram types in the reader's
   set, the template comparison read.
2. The sha256 comparison against the 1017 UD-IQ2_XXS pins (§1.1) - it decides how much of this plan is a formality.
3. The pack built (`ds4_pack_step`, §3.3's command) and `build/saguaro-ds4 --pack <pack> --pack-info`: the
   engine's own description, "without a GPU and without reading its weights" - exit 0 says it can load; its
   drafter line (blocks, block size, noise token, markov rank, experts, target layers), its Engram line, the
   expert types per layer and the file lengths are the read. (`--pack-info` runs the engine binary but touches no
   GPU; it is listed here because this run runs no engine at all.)
4. The config of §2.2 in place (the manager's copy with the real paths, or the stock command of §2.5 once the
   gaps close), `--dspark on` armed for the parity arms.

### 4.2 The gate's arms (checklist §1, on mangonel, clocks locked, BOTH engines)

Old engine: the live 1017 GSQ-RCO-IQ2_XS config. New: the 1214 config. Same cards, same clocks:

1. **4 conversations decoding** at about 30K, 100K and 250K tokens of context - `tools/ds4/agent_bench.py
   --agents 4` (the seeded agent workload: turns of a system prompt + task then tool results, every agent at once,
   `--parallel 4`), or the live traffic replayed (`--trace` replays a rig's served log's busiest window).
2. **A long prompt read (64K+) arriving while 3 conversations decode** - agent_bench's read-beside shape;
   `tools/card_tests/lost_read.sh` additionally proves an interrupted ~100K read RESUMES with the engine's own
   reuse instead of re-reading from 0.
3. **A conversation displaced (more conversations than slots) and brought back** - `tools/card_tests/park.sh`
   (1K / 30K / 100K conversations parked and restored, the park/restore times from the engine log).
4. **The engine reloaded with all of them saved** (the cold start after a restart or a config change) -
   `tools/card_tests/save_restore.py` (a displaced conversation read back from disk after a restart, the next
   turn paying only for what is new); `tools/card_tests/stall_gate.sh` adds the mid-run restart to a slot-load
   workload and fails if any all-slot gap exceeds 2 s.

Measure, for both engines: prompt-read tok/s; decode tok/s of the others DURING the read; restore time (RAM /
disk); total tokens a minute over 10 minutes; per-card busy % (`nvidia-smi dmon`); and look for any stretch where
every card and the bus sit at 0 (`stall_gate.sh`'s gate).

### 4.3 The bar (the 1017 figures in the repo)

The plan names the two AB logs; they are not in the repo or its history (§0), so the bar is docs/BENCHMARKS.md's
measured 4x T4 row - the same machine, the same family:

- **DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XS, 1M context, DSpark** (v1.2.5-dev e4bd70e19, clocks locked):
  **21.1 tokens/s decode (17.9-21.6)**, **171 / 382 tokens/s prefill (2K / 8K)** - docs/BENCHMARKS.md:30 and
  docs/SPEEDS.md:8 agree (21.1 / 382).
- The new engine matches or beats those on the same cards before anything moves (checklist §1/§7). The manager
  folds in the AB logs' arms if they carry figures the repo does not (a three-quant arm and a GSQ-vs-UD-Q2_K_XL
  arm are named by the file names; neither quant's figures are in the repo beyond the row above).
- Drafting arms: `--dspark on` vs `none` on the 1214 config (the baseline ran DSpark); the drafter's acceptance
  via `SAGUARO_DS4_ROUND_LOG` and the bench line's drafter label (checklist §5: drafting alone / in a batch /
  across the split, near-identical text vs none).
- The 9070 XT row (docs/BENCHMARKS.md:47: GSQ-RCO IQ2_XS 64K `--ssd-cache auto`, 14.6 / 252 / 729) is a different
  machine - context only, not mangonel's bar.

### 4.4 Fit notes for the run (what the numbers will lean on)

- 300.5 GB of files against 60 GB VRAM + 252 GB RAM: the model beyond the tables needs ~166 GB (`memory_gb`), so
  the expert profile, the EP pairing (`SAGUARO_DS4_EP_PAIRS=0:1,2:3`) and the CPU lane carry the placement; the
  135 GB Engram table is read row by row from the SSD / page cache - watch the read rate and the stall gate on the
  first long prompts.
- The expert profile seeds from `data/expert-profile-ds4.bin` only at 40 x 384 (§2.2) - if 1214's header says
  another geometry, the seed is refused and the engine learns its own (slower first hours).
- Checklist §7 for the move itself: do not reload a live model while agents are busy (each reload drops every
  conversation's VRAM state); hosts move one at a time with the old profile kept for a quick way back - on
  mangonel the old profile is the live 1017 GSQ config + its llama-swap entry, untouched until the gate passes.

## 5. Files, tests and process

- **Tracked files changed: none.** The run's artifacts are all under `scratch/ds4-1214/` (git-ignored, the house
  rule - no scratch file is tracked): `generate-config.py` (Appendix B), `dump-header.py` (Appendix A),
  `smoke-dump.py` + `smoke/` (the dumper's self-check), `install/` (the generated config + run script +
  setup-stdout.txt), `models/` (the stand-in model folder + pack the generator fakes), plus the recovered
  references: `u2/REPORT-u2-setup-parity-mangonel.md` (git history `51d7bff9ad^`), `mi50/*.json`
  (`fa5bc1bc62:docs/mi50/configs/`), `community/results.json` (`bad7d784fb:docs/bench-results/...` - a V4-Flash
  5070 Ti run, not V4.1; not used as a bar). Steps 1-4 therefore produce no per-step commits; this report is the
  run's only tracked file, committed per the task's instruction (force-added past the shared `info/exclude` that
  names `REPORT-*.md`, the house way).
- **Tests run (CPU only, one at a time; the plan names no test module, so no repo test module was run):**
  - `scratch/ds4-1214/smoke-dump.py` - PASS (rc 0): synthesises a tiny `deepseek41` model GGUF and a `dflash`
    drafter GGUF, runs `dump-header.py` over them, checks the expected verdict lines (architecture, gates, Engram
    types, expert/dense types, the drafter's `mtp.*` count and types, the unknown-key list, the template
    comparison).
  - `scratch/ds4-1214/generate-config.py` - run clean (the config of §2.2; the context 262144 from the setup's own
    `ds4_recommended_context(60, 252, 166, 4, 1)`; the writer's own lines in `scratch/ds4-1214/setup-stdout.txt`:
    the 512 MiB reserve, the EP pairing, the slot folder, the seeded expert profile).
  - No GPU, no engine, no nvidia-smi; nothing outside the worktree read, listed or written; no sub-agents; no
    questions asked; relative paths only, no cd, no git stash, no `git add -A`; the two PLAN files stay untracked
    per the shared exclude; no attribution lines.

## 6. Open questions (the manager's calls)

1. **The 1214 headers** (§1.3): run the dump on the box; and sha256-compare the 6 shards against the 1017
   UD-IQ2_XXS pins (§1.1) - identical hashes make this a rename, different ones make §1.2's checks the real gate.
   Until then step 1 stands as: the contract is written, the shape matches, the read is owed.
2. **The manifest entry** (§2.4): 1214's repo, revision, the 6 shards' sizes + sha256, the `table` pin,
   `memory_gb`, the drafter file(s) - without it neither `--setup` nor `--import-model` can see the files, and a
   setup pointed at the folder would download 1017's into it. The verified hashes are on the box.
3. **The drafter's licence** (§3.2): the 1214 repo's terms before the drafter ships (checklist §5); the 1017
   GGUF repo is pinned MIT, the 1214 one is unconfirmed here.
4. **The drafter folder's home** (§3.3 item 6): `<1214>/dspark/` (the manager's placement) needs the explicit
   `--drafter` or a one-line setup tweak / symlink - the stock default looks one level up (shared by a repo's
   quants). The manager's call which way.
5. **`--parallel` and the context** (§2.3): mangonel's agent count sets `--parallel` (the stock writes nothing);
   the 1M context of the live 1017 config carries only once 1214's header confirms its trained reach.
6. **The 1214 identity** (§2.3): the stock config carries `deepseek-v4.1-flash` / `DeepSeek-V4.1-Flash-1017`
   names; a 1214 model id (setup + llama-swap entry + the API's id) is a naming change this plan did not scope.
7. **The live 1017 GSQ config + the AB logs** (§0, §2.3, §4.3): the uncarried switches (env tuning,
   `--prefill-chunk`, host / key / port) and the AB arms are the manager's to diff / fold in - neither is in the
   repo or its history.

## Appendix A - scratch/ds4-1214/dump-header.py (the header dump; copy to the box and run per §1.3)

```python
"""scratch/ds4-1214/dump-header.py - the 1214 GGUF headers against what the ds4 engine reads (plan step 1).

The 1214 files are outside this worktree (/opt/llm/models/...), so the comparison runs on the box that holds
them.  It reuses tools/ds4/pack_gguf.py's own reader (the pack's Gguf class, the newer-key / ple / split mappings),
so what it reports is what the pack would see:

    /opt/llm/saguaro/.venv/bin/python <worktree>/scratch/ds4-1214/dump-header.py <model-dir> [--drafter <dflash.gguf>]

<model-dir> holds the 6 UD-IQ2_XXS shards.  --drafter names the dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf beside
it (the model folder's dspark/).  Exit 0 when nothing refuses; the verdict lines say what the engine would do.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ds4"))
import pack_gguf as P  # noqa: E402

# the engine's own geometry gates (src/ds4/ds4_packinfo.cpp:250) and the Engram/embedding reader's types
GATE = {"head_dim": 512, "index_head_dim": 128, "k_max": 8, "hc_mult_max": 8}
ENGRAm_OK = {"Q6_K", "Q5_K", "IQ4_NL", "MXFP8", "F8_E4M3"}          # ds4_packinfo.cpp:354-356
# the keys the pack reads (geometry() + write_engram + the tokenizer + dspark_fill); anything else under the
# architecture prefix is metadata the engine does not know (ignored by the pack, listed for the review)
READ = set()
for _k in ("block_count", "embedding_length", "attention.head_count", "attention.key_length", "rope.dimension_count",
           "attention.q_lora_rank", "attention.output_lora_rank", "attention.output_group_count", "expert_count",
           "expert_used_count", "expert_feed_forward_length", "attention.sliding_window", "hyper_connection.count",
           "hyper_connection.sinkhorn_iterations", "hyper_connection.epsilon", "attention.indexer.head_count",
           "attention.indexer.key_length", "attention.indexer.top_k", "attention.indexer.candidate_source_layer",
           "attention.indexer.candidate_top_k_blocks", "attention.indexer.candidate_block_size",
           "rope.scaling.original_context_length", "rope.scaling.factor", "rope.scaling.yarn_beta_fast",
           "rope.scaling.yarn_beta_slow", "attention.layer_norm_rms_epsilon", "expert_weights_scale",
           "swiglu_clamp_exp", "rope.freq_base", "attention.compress_rope_freq_base", "attention.compress_ratios",
           "attention.kv_source_layers", "attention.indexer.source_layers", "engram.layers", "context_length",
           "dspark.block_size", "dspark.noise_token_id", "dspark.markov_rank", "dspark.expert_count",
           "dspark.expert_used_count", "dspark.target_layers",
           "engram.max_ngram_size", "engram.head_count", "engram.head_dim", "engram.token_map", "engram.multipliers",
           "engram.primes", "engram.offsets", "engram.pad_token_id", "engram.file",
           "split.count", "tokenizer.ggml.eos_token_id"):
    READ.add(_k)
for _t, _o in P.NEWER_KEYS:
    READ.add(_t)
for _h in P.HASH_TENSORS:
    READ.add(_h)


def sha_head(path: pathlib.Path, n: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:16]


def inventory(gs, kv):
    """(mapped types by role, per-layer expert types, engram types, unknown names, refused types)."""
    have = {}
    for g in gs:
        for name, typ, dims, off in g.tensors:
            have[name] = (g, typ, dims, off)
    types_by_name, unknown, refused = {}, [], []
    for name, (g, typ, dims, off) in have.items():
        if typ not in P.TYPES:
            refused.append((name, typ))
            continue
        tn = P.TYPES[typ][0]
        m = re.match(r"blk\.(\d+)\.(.+)$", name)
        if m and m.group(2) in P.LAYER:
            role = "blk.%s.%s" % (m.group(1), P.LAYER[m.group(2)])
        elif name in P.GLOBAL:
            role = P.GLOBAL[name]
        else:
            unknown.append(name)
            continue
        types_by_name.setdefault(role, {})[tn] = types_by_name.get(role, {}).get(tn, 0) + 1
    return have, types_by_name, unknown, refused


def report_shards(model: pathlib.Path):
    shards = sorted(model.glob("*.gguf"))
    print("== %s: %d .gguf files" % (model, len(shards)))
    for p in shards:
        print("   %14d B  %s  head-sha %s" % (p.stat().st_size, p.name, sha_head(p)))
    gs = [P.Gguf(p) for p in shards]
    side = [g for g in gs if g.kv.get("general.architecture") == "deepseek41-engram"]
    gs = [g for g in gs if g not in side]
    if side:
        print("   (deepseek41-engram side file(s): %s)" % ", ".join(g.path.name for g in side))
    kv = next((g.kv for g in gs if "general.architecture" in g.kv), None)
    if kv is None:
        print("VERDICT: no shard carries general.architecture - not a pack the engine can read")
        return 2
    arch = kv["general.architecture"]
    print("== general.architecture: %r%s" % (arch, "" if arch == "deepseek41" else
          "   <-- the pack takes 'deepseek41' only (pack_gguf.py:455); anything else refuses the model"))
    split = int(kv.get("split.count", 1))
    print("== split.count %s; shards here %d%s" % (split, len(gs),
          "" if split == len(gs) else "   <-- the pack checks split.count == the shards named"))
    try:
        P.newer_keys(gs, kv)
        P.ple_to_engram(kv)
        for g in gs:
            P.split_ple(g, kv)
    except SystemExit as e:
        print("VERDICT: the pack's own mappings refuse these files: %s" % e)
        return 2
    a = arch
    g = lambda k, d=None: kv.get("%s.%s" % (a, k), d)  # noqa: E731
    nl, ne, k, dim = g("block_count"), g("expert_count"), g("expert_used_count"), g("embedding_length")
    hd, ihd, hcm = g("attention.key_length"), g("attention.indexer.key_length"), g("hyper_connection.count")
    print("== geometry the engine gates: block_count %s, expert_count %s, expert_used_count %s (<= %d), "
          "embedding_length %s, attention.key_length %s (== %d), attention.indexer.key_length %s (== %d), "
          "hyper_connection.count %s (<= %d)"
          % (nl, ne, k, GATE["k_max"], dim, hd, GATE["head_dim"] if "head_dim" in GATE else 512, ihd, 128, hcm, 8))
    bad = []
    if hd != 512:
        bad.append("head_dim %s != 512" % hd)
    if ihd != 128:
        bad.append("index_head_dim %s != 128" % ihd)
    if k is None or k > GATE["k_max"]:
        bad.append("expert_used_count %s (the engine takes at most %d a token)" % (k, GATE["k_max"]))
    if hcm is not None and hcm > GATE["hc_mult_max"]:
        bad.append("hyper_connection.count %s > %d" % (hcm, GATE["hc_mult_max"]))
    print("   %s" % ("GATES OK" if not bad else "REFUSED: " + "; ".join(bad)))
    ratios = list(g("attention.compress_ratios", []))
    print("== attention.compress_ratios: %d entries for %d layers%s"
          % (len(ratios), nl or 0,
             "" if nl and len(ratios) > nl else "   <-- the engine loads the drafter's blocks only when there are "
             "entries past the trunk's layers (ds4_packinfo.cpp:266,271)"))
    print("== context: context_length %s, rope.scaling.original_context_length %s, rope.scaling.factor %s "
          "(yarn %s/%s)" % (g("context_length"), g("rope.scaling.original_context_length"), g("rope.scaling.factor"),
                            g("rope.scaling.yarn_beta_fast"), g("rope.scaling.yarn_beta_slow")))
    # Engram
    layers = list(g("engram.layers", []))
    ngram, heads, hd2 = g("engram.max_ngram_size"), g("engram.head_count"), g("engram.head_dim")
    tm = list(g("engram.token_map", []))
    mult, primes, offs = list(g("engram.multipliers", [])), list(g("engram.primes", [])), list(g("engram.offsets", []))
    cols = (ngram - 1) * heads if ngram and heads else 0
    print("== Engram: layers %s, max_ngram_size %s, head_count %s, head_dim %s, pad_token_id %s"
          % (layers, ngram, heads, hd2, g("engram.pad_token_id")))
    print("   token_map %d (vocab %s), multipliers %d (want %d), primes %d (want %d), offsets %d (want %d)"
          % (len(tm), kv.get("tokenizer.ggml.tokens") and len(kv["tokenizer.ggml.tokens"]),
             len(mult), (len(layers) * ngram) if ngram else -1, len(primes), (len(layers) * cols) if cols else -1,
             len(offs), (len(layers) * cols) if cols else -1))
    print("   engram.file: %r" % g("engram.file"))
    have, types_by_name, unknown, refused = inventory(gs, kv)
    eg_types = sorted({t for r, ts in types_by_name.items() if ".engram." in r for t in ts})
    print("   engram tensor types: %s%s" % (eg_types, "" if all(t in ENGRAm_OK for t in eg_types) else
          "   <-- the reader takes Q6_K, Q5_K, IQ4_NL, MXFP8 or FP8 (ds4_packinfo.cpp:354)"))
    exp = sorted({r for r in types_by_name if ".ffn.experts." in r})
    by = {}
    for r in exp:
        for t, n in types_by_name[r].items():
            by.setdefault(t, 0)
            by[t] += n
    print("== routed experts: %d roles mapped, types overall %s" % (len(exp), by))
    for t in by:
        if t not in {"MXFP4", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S",
                     "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M"}:
            print("   VERDICT: expert type %s has no kernel (the loader's list is ds4_model.cu:4038)" % t)
    dense = sorted({t for r, ts in types_by_name.items()
                    if ".ffn.experts." not in r and ".engram." not in r for t in ts})
    print("== dense / other mapped types: %s" % dense)
    print("== embed.weight: %s (the reader takes BF16, Q8_0, Q4_K, Q5_K or Q6_K)"
          % sorted(types_by_name.get("embed.weight", {})))
    if unknown:
        print("== VERDICT: %d tensors the pack does not map (it refuses): %s%s"
              % (len(unknown), ", ".join(unknown[:12]), " ..." if len(unknown) > 12 else ""))
    if refused:
        print("== VERDICT: %d tensors of a ggml type the pack does not read: %s"
              % (len(refused), ", ".join("%s:%d" % (n, t) for n, t in refused[:12])))
    # the drafter's geometry keys
    dkeys = {kk: kv[kk] for kk in sorted(kv) if ".dspark." in kk}
    print("== dspark.* metadata: %s" % (dkeys or "none - a drafter packed from this GGUF would need the values "
          "filled (pack_gguf.py dspark_fill: the drafter's .json config, or DeepSeek-V4.1-Flash's own when the trunk "
          "is 5120 / 40 / 384 and the vocabulary passes its noise token)"))
    # metadata the engine does not know
    known = {k for k in kv if k.startswith("tokenizer.") or k.startswith("general.") or k in READ
             or any(k.startswith("%s.%s" % (a, r)) for r in READ)}
    odd = sorted(k for k in kv if k not in known and not k.startswith("tokenizer."))
    print("== architecture-prefixed keys the pack does not read (ignored; listed for the review): %s"
          % (odd or "none"))
    # the tokenizer and the chat template
    toks = kv.get("tokenizer.ggml.tokens") or []
    print("== tokenizer: %d tokens, %d merges, token_type %s, bos %s eos %s pad %s"
          % (len(toks), len(kv.get("tokenizer.ggml.merges") or []), "yes" if "tokenizer.ggml.token_type" in kv else "NO",
             kv.get("tokenizer.ggml.bos_token_id"), kv.get("tokenizer.ggml.eos_token_id"),
             kv.get("tokenizer.ggml.padding_token_id")))
    tpl = kv.get("tokenizer.chat_template")
    own = (ROOT / "tools" / "ds4" / "chat_template.jinja")
    if tpl is not None:
        same = own.is_file() and hashlib.sha256(tpl.encode()).hexdigest() == hashlib.sha256(
            own.read_bytes()).hexdigest()
        print("== chat_template: in the GGUF (%d chars); the pack writes tools/ds4/chat_template.jinja's when it "
              "exists instead%s" % (len(tpl), " - IDENTICAL" if same else " - DIFFERS (the pack's wins)"))
    else:
        print("== chat_template: not in the GGUF (the pack's tools/ds4/chat_template.jinja is written)")
    return 1 if (bad or unknown or refused) else 0


def report_drafter(path: pathlib.Path):
    g = P.Gguf(path)
    kv = g.kv
    arch = kv.get("general.architecture")
    print("== drafter %s: %d B, general.architecture %r, %d tensors"
          % (path.name, path.stat().st_size, arch, len(g.tensors)))
    names = [t[0] for t in g.tensors]
    mtp = [n for n in names if n.startswith("mtp.")]
    blocks = sorted({n.split(".")[1] for n in mtp if n.startswith("mtp.")})
    print("   mtp.* tensors: %d (blocks %s)%s" % (len(mtp), blocks,
          "" if mtp else "   <-- the engine's drafter is the pack's mtp.* blocks; other names need mapping"))
    by = {}
    type_names = {v[0] for v in P.TYPES.values()}
    for n, typ, dims, off in g.tensors:
        by.setdefault(P.TYPES.get(typ, ("type %d" % typ,))[0], []).append(n)
    for t, ns in sorted(by.items()):
        print("   %s: %d tensors%s" % (t, len(ns), "" if t in type_names else "   <-- a ggml type the pack does not read"))
    emb = [n for n in names if "embd" in n or n in ("output.weight", "token_embd.weight")]
    print("   embeddings / head tensors: %s%s" % (emb or "none",
          " (the drafter borrows the trunk's - as DeepSeek's checkpoint's is)" if not emb else ""))
    dkeys = {k: v for k, v in kv.items() if ".dspark." in k or "dspark" in k}
    print("   dspark.* metadata: %s" % (dkeys or "none"))
    print("   the pack's drafter path reads dspark.json + dspark.bin (drafter_pack.py's formats), never a GGUF: "
          "the conversion this file needs is REPORT-ds4-1214-bringup.md §3")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="the folder of the 1214 UD-IQ2_XXS shards")
    ap.add_argument("--drafter", help="the dspark-...-Q8_0.gguf (architecture dflash) to report on too")
    a = ap.parse_args()
    rc = report_shards(pathlib.Path(a.model).expanduser())
    if a.drafter:
        rc |= report_drafter(pathlib.Path(a.drafter).expanduser())
    return rc


if __name__ == "__main__":
    sys.exit(main())
```

## Appendix B - scratch/ds4-1214/generate-config.py (the config's generator; §2.1)

```python
"""scratch/ds4-1214/generate-config.py - the run config the STOCK setup writes for DeepSeek-V4.1-Flash-1214
UD-IQ2_XXS on mangonel's shape, produced through saguaro.py's own write_config_ds4 (the setup's writer, the way
tools/test_setup_ds4.py's Config harness calls it - not a hand config).

mangonel's shape (REPORT-u2-setup-parity-mangonel.md, recovered from git history 51d7bff9ad):
  4 x Tesla T4 (sm_75, compute-only, ~15.0 GiB usable each), 2 x Xeon E5-2660 v2 (AVX1), 252 GB RAM.

The quant is the setup's own gguf-iq2_xxs (UD-IQ2_XXS) - 1214's files are that quant's layout on the new
checkpoint (6 shards, 300.5 GB, shard 6 the 135.2 GB Q5_K Engram table; the 1017 UD-IQ2_XXS pins in
tools/ds4/download_gguf.json are the same shape: 300475464795 bytes, shard 6 at 135.17 GB).

Run:  /opt/llm/saguaro/.venv/bin/python scratch/ds4-1214/generate-config.py
Writes: scratch/ds4-1214/install/saguaro-ds4.json (the writer's output) + scratch/ds4-1214/setup-stdout.txt
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # the worktree
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402

INSTALL = HERE / "install"                  # the stand-in install root (where a setup writes saguaro-ds4.json)
MODELS = HERE / "models"                    # the stand-in models folder
D = MODELS / "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS"
PACK = D / "maya-ds4"

# mangonel's four compute-only T4s, as S.gpus reports them (display False: gpu_headless -> the 512 MiB reserve)
GPUS = [{"index": i, "name": "Tesla T4", "vram_gb": 15.0, "arch": "7.5", "display": False, "vram_used_gb": 0.0}
        for i in range(4)]


def args(**kw):
    base = dict(model=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda", yes=True, port=None, host=None,
                api_key=None, env=[], no_vision=False, vram_reserve_mib=None, parallel=None, gpus=None, gpu=None,
                ds4_quant=None)
    base.update(kw)
    return SimpleNamespace(**base)


def fake_pack():
    """The pack as the setup finds it AFTER the model files are there and the DSpark drafter is packed into it:
    the geometry rows the engine's checks read, and one mtp.* tensor so CDS.has_drafter sees the drafter (the
    real mtp.* blocks come from the 1214 drafter GGUF through the pack step REPORT-ds4-1214-bringup.md §3 names)."""
    PACK.mkdir(parents=True, exist_ok=True)
    # (the geometry rows the writer itself reads: num_hidden_layers x n_routed_experts size the shipped expert
    #  profile it seeds - 40 x 384, V41_FLASH_TRUNK's, the 1017 GGUF's; the rest is the real pack's business)
    (PACK / "ds4.txt").write_text(
        "hidden_size 5120\nnum_hidden_layers 40\nn_routed_experts 384\n"
        "format gguf\nmodel_dir %s\n" % D, encoding="utf-8")
    (PACK / "tensors.txt").write_text(
        "file 0 DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf\n"
        "t mtp.0.attn.wq_a.weight BF16 0 0 2 1 1\n", encoding="utf-8")


def main() -> int:
    import shutil
    if INSTALL.exists():
        shutil.rmtree(INSTALL)              # (a fresh setup every run: nothing kept from an earlier generation)
    INSTALL.mkdir(parents=True, exist_ok=True)
    fake_pack()
    vram = sum(g["vram_gb"] for g in GPUS)
    need = maya.ds4_memory_gb("gguf-iq2_xxs")
    rec = maya.ds4_recommended_context(vram, 252.0, need, len(GPUS), 1)
    lines = []
    note = lambda *a: lines.append(" ".join(str(x) for x in a))  # noqa: E731
    out = io.StringIO()
    patches = [
        patch.object(maya, "ROOT", INSTALL),
        patch.object(maya, "CAL_STORE", INSTALL / "cal.json"),
        patch.object(maya, "mem_gb", lambda: (252.0, 240.0)),
        patch.object(maya, "say", note),
        patch.object(maya, "ok", note),
        patch.object(maya, "step", lambda n, what: lines.append("STEP %d: %s" % (n, what))),
        patch.object(maya, "warn", note),
    ]
    for p in patches:
        p.start()
    try:
        with redirect_stdout(out):
            cfg_path = maya.write_config_ds4(args(), {"gpus": GPUS, "backend": "cuda"}, {"lib_dirs": []},
                                             PACK, rec, MODELS, D, "gguf-iq2_xxs")
    finally:
        for p in patches:
            p.stop()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    (HERE / "setup-stdout.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("context recommended: %d (vram %.0f + ram 252 - need %.0f GB)" % (rec, vram, need))
    print("config: %s" % cfg_path.relative_to(ROOT))
    print(json.dumps(cfg, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```