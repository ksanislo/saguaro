# REPORT-docs-host-check-144: what a user reads about 1.4.4 is what 1.4.4 does

PLAN-docs-host-check-144.md executed on `saguaro/q1-docs-host-check-144` (base `saguaro/q1-int-144`, start HEAD
`50c222fd6d`). Docs only: no code, no build, no card. Every statement below was read as a user would read it and
checked against the code at HEAD; each fix is a doc edit, each proof a `file:line`. Fixes are committed in
`aeaeeae56e` (five files, +26/-8); this report is committed after it.

Checks run (CPU only, `/opt/llm/saguaro/.venv/bin/python`):

- `tools/check_env_ban.py` - rc 0: "env ban: 3204 reads, all in the allowlist (2350 pairs)".
- `tools.test_settings_doc` - 5 tests OK.
- `serve.test_legacy_env_warn` - 18 tests OK.
- `tools/gen_env_switch_table.py --check` - rc 0.
- Read-only computations against the tree's own modules (`families/ik2.py`, `families/ling.py`,
  `families/qwen4.py`) for the capacity/fit claims, listed under each.

No HIP syntax check and no CUDA build is owed: no source file was touched (five markdown files). No GPU test is owed
to the manager: nothing here needs a card - the findings are documentation corrections and the open questions below
are measurement records only the manager's test logs can settle.

## Fixes (statement -> refutation -> proof of the fix)

### 1. `docs/models/qwen4-35b-a3b.md:32` - "The 20 B n-gram table sits at layer 2" -> "layer 1"

Refuted. The tree's 0-based block convention puts the PLE (n-gram) lookup at blk.1, and every code site says
"layer 1":

- `engines/qfn/include/saguaro_qfn/core/geometry.hpp:86-104` - `qwen4_35b_a3b()` sets `ple_layer = 1`,
  `n_ple_layers = 1`.
- `engines/qfn/include/saguaro_qfn/core/family_layout.hpp:207-218` - a GGUF whose `ple.layers[0]` differs from the
  compiled `1` is refused, so every Qwen4 file carries `ple.layers=[1]`.
- `engines/qfn/src/core/native_dense.cpp:168,232,284,305` - the tensors are `blk.1.ple_key.weight` /
  `blk.1.ple_value.weight`.
- `engines/qfn/src/program/load_helpers.cpp:646` - the engine's own warning: "WITHOUT IT LAYER 1's PLE IS SILENTLY
  SKIPPED".
- `docs/SETTINGS.md:2693` (`--ple-io` row) - "layer 1's lookup" (the settings doc the user cross-reads).
- `tools/qwen4/make_synthetic.py:144` writes `ple.layers=[1]`; `tools/qwen4/test_qwen4_tools.py:46` asserts it.

The page's "layer 2" matches only `tools/qwen4/models.json:56` (`"ple_layer_ids": [2]`) - catalog metadata no code
reads (a tree-wide grep finds no reader; it appears to be 1-based). Left untouched: it is tool data, not docs, and
the plan is docs only. See Observations O-1.

### 2. `docs/models/qwen4-35b-a3b.md:19` - the 43.6 tokens/s citation "([MODELS.md](../MODELS.md))" -> "([SETUP.md](../SETUP.md))"

Refuted (a stale file-name claim). The figure is no longer in `docs/MODELS.md` (a grep finds no "43.6" there):
`abd81484bc` ("MODELS.md: short paragraphs linking each model page; facts moved to pages") moved it out on
2026-12-26, hours after `3e260e70bd` had added the citation while `docs/MODELS.md:406` still carried the figure.
The figure lives on today in `docs/SETUP.md:95` ("one T4 with 70 % of the experts in RAM writes 43.6 tokens/s") and
`CHANGELOG.md:2256`; the page now cites SETUP.md, which carries it with its machine.

### 3. `docs/models/inkling-2-mini.md:58-60` - the setup's context recommendation

Refuted in two of its figures. The page said "up to 256K on one NVIDIA card of 24 GB or more (128K with the FP16
cache), up to 128K on one AMD card of 24 GB or more". The code recommends **262144 (256K) for a 24 GB card on both
backends, FP16 included**:

- `families/ik2.py:345-350` (`recommended_context`) / `:417-420` (`big_context`) - the largest context up to
  `RECOMMEND_MAX` (`:60`, 262144) whose plan is resident; `:32` CONTEXTS 32768..1048576; `:66` `DEFAULT_KV = "f16"`.
- `families/ik2.py:148-178` (`plan`) - at 262144 with f16 the whole cache (need 26.3 GiB) does not fit a 24 GB card
  (room 23.5), but the committed start step does (`KV_START` `:86` = 32768; `kv_committed` `:126-130`;
  `DENSE_GIB + ex + ck_gib + PLAN_RESERVE_GIB <= room`), so the plan is resident and 262144 is recommended.
- `families/ik2.py:432-475` (`layout`) - the resident path takes `big_context(v0, kv)`; `:498-517` (`amd_layout`)
  takes `recommended_context(vram, DEFAULT_KV, True, ex)`.
- Ran the tree's own functions: `layout([{'vram_gb': 24, 'arch': 60}])` -> context 262144 (resident);
  `layout([{'vram_gb': 24, 'arch': 75}])` -> 262144; `amd_layout({'vram_gb': 24, 'arch': 'gfx1100'})` -> 262144;
  `layout([{'vram_gb': 16, 'arch': 75}])` -> 32768 (the offload path, `:466-474`, matching the page's "32K on one
  16 GB card"); `TWO_CONTEXT` `:73` = 131072 for the two-card case, matching the page.

The page now reads "up to 256K on one card of 24 GB or more that holds every expert - on NVIDIA and on AMD". The
"32K on one 16 GB card" and "131,072 on two cards" figures were verified and kept. The FP16/FP8 nuance the old
parenthetical tried (and got wrong) to carry is engine behaviour (`SAGUARO_IK2_KV_START`, the verdict line "chats
run to 32K until they can grow"), not what the setup writes; the following sentence ("The K/V is FP16 by default;
the Models page offers FP8 for half the bytes") is untouched and true.

### 4. `docs/models/ling-3.2-air.md:71` - "3-4 at the full 262K" -> "3 at the full 262K"

Refuted in its upper figure. `families/ling.py:354-373` (`max_parallel`, the number "the setup refuses a number the
card does not back" against, `:2878` of `saguaro.py`) returns **3** at the full 262K on a 24 GB-class card, and 4 is
unreachable at that class:

- Constants: `:345` `PARALLEL_CONV_SHARE = 1/3`, `:346` `PARALLEL_POOL_MIN_GIB = 0.5`, `:340` `PARALLEL_MAX = 32`,
  `:98` `HEADROOM_GIB = 1.25`.
- Ran it: `max_parallel(24, 262144)` = 3 for vram 23.0/23.5/24.0/24.5/25.0/26.0, for every quant
  (maya-s/m/l/xs), for f16 and fp8, and with `reserve_gb=2.0`. `conv_gib(262144)` = 2.32; a 4th conversation needs
  the one-conversation share >= 3 x 2.32 GiB, i.e. a ~28 GB+ card - not "24 GB-class".
- The same run confirms the figures kept: `max_parallel(24, 32768)` = 16 (23-24 GB) - the page's "16 conversations
  at 32K"; `max_parallel(8, 262144)` = 1 - the page's "an 8 GB-class card usually one" (left as written: hedged,
  and true at the full context; at 32K an 8 GB card takes 2).

### 5. `CHANGELOG.md:36-38` (pre-edit; the bullets are now at :36-39) - the Hy4 and MiniMax host bullets

Refuted: both bullets listed a drafter the server-side ports refuse at HEAD.

- Hy4 said "drafting with its MTP layer (off until measured on a card)". `serve/families/hy4.py` refuses every
  drafter setting by name: `:62-64` (`--mtp`, `--dfly2`, `--draft-trial`: "the model host serves no Hy4 drafters
  yet (a later unit)"), `:113-118` (`--drafting` on), `:119-124` (`--draft` > 0). Pinned by
  `serve/test_hy4_host.py:128-130,208-211,229-233`. The family's C++ MTP drafter is built (`587550656c` merging
  hy4-draft-144 - `models/hy4/*`, `src/hy4/*`; that merge did not touch `serve/families/hy4.py`;
  `docs/design/HY4-ON-HOST.md:158-160`: "Built behind `--draft` ... default 0 - off until measured on a card") but
  nothing sets the host's `draft` key for Hy4, so a config cannot reach it: `--draft`/`--drafting`/`--mtp` are
  refused, and neither `serve/server.py` nor `serve/families/host_port.py` sets a `draft` key generically (greps).
  What the host does serve for Hy4 is pictures (`serve/families/hy4.py:13-15`, unit 7, hy4-pictures-144) - and it
  refuses several cards (`:126-127`), the K/V streaming (`:58`) - so the bullet now names those.
- MiniMax said "the CPU lane, pictures and the DSpark drafter; on several cards its stages run at once, on by
  default". `serve/families/mm3.py` refuses the drafter: `:49-51` (`--dspark-conf`, `--dspark-cost`,
  `--suffix-draft`), `:117-122` (`--dspark` on: "its drafters are a later unit"; off: a note, "none run"). Pinned by
  `serve/test_mm3_host.py:123-124`. The C++ side is written but not served (`docs/design/MM3-ON-HOST.md:3`:
  "units 1 to 6 and 8 are written, not run on a card"; `:82-85`: the draft switch "Off until a card measures it").
  What the bullet keeps is verified: the CPU lane (`models/mm3/mm3_runtime.cpp:152` - the host sets
  `o.cpu_threads = CpuLane::auto_workers()`; `docs/design/MM3-ON-HOST.md:286`), pictures through the pack's vision
  tower (`serve/families/mm3.py:12-13,123-129`), and the stages on by default
  (`models/mm3/mm3_spec.hpp:192-195` `stages_on()`, `docs/design/MM3-ON-HOST.md:112-121` unit 6). The added refusal
  list is the module's own (`serve/families/mm3.py:12-13`: "the drafters, tensor parallel and the measuring modes
  are refused by name").

The other four bullets were verified true and left (below, V-5).

### 6. `docs/SETTINGS.md` - the six model-host family switches had no rows (RULES 12)

`serve/families/*.py` reads `SAGUARO_IK2_HOST` (`serve/families/ik2.py:23,81`), `SAGUARO_LING_HOST`,
`SAGUARO_DS4_HOST` (`serve/families/ds4.py:22`), `SAGUARO_GLM_HOST`, `SAGUARO_HY4_HOST`, `SAGUARO_MM3_HOST` - from
the config's `"env"` or the shell - and `ref/RULES.md:12` requires "a row in docs/SETTINGS.md when serve/ or
saguaro.py reads it". The rows were missing (an exact-name grep of the old `docs/SETTINGS.md` finds none; the
`SAGUARO_MM3_HOST_FREE`/`_STAGE` rows at `:2310`/`:2313` are different switches). `tools/test_settings_doc.py` does
not catch the gap: its read regexes are literal (`:29-34`) and the families read through a variable
(`os.environ.get(SWITCH, "")`, `serve/families/ik2.py:81`) - see Observations O-2.

The new section (`docs/SETTINGS.md:2924-2940`, between the Ling and Live-API-price sections) states, per the code:
the six names; the config's `"env"` or the shell, the config winning (`serve/families/ik2.py:81`, the same shape in
`serve/families/host_port.py`); `0`/unset = the old engine (`HOST_DEFAULT = False` - `serve/families/ik2.py:24`,
`ds4.py:23-25`, and the same constant in the other four; `switch()`/`wanted()` - `ik2.py:78-84,99-110`,
`host_port.py:152-168`); `1` = the model host, a config it cannot serve refused with the reason and without `1`
falling back with one line (`host_port.py:170-177`); a Mac keeps the old engine whatever the switch says
(`ik2.py:100-101`, `host_port.py:156-157`); the setup builds the host carrying Inkling 2 and Ling only
(`saguaro.py:3353` `HOST_PAIRED = {IK2_TARGET, LING_TARGET}`), `=1` where the installed host does not carry the
family refused in plain words with the way back (`host_port.py:173-176`, pinned by
`serve/test_hy4_host.py:213-226`); every old option translated or refused by name (the six modules' docstrings and
`to_host`, e.g. `serve/families/ds4.py:8-14`).

## Statements verified true (statement -> proof)

Selected; the check covered every settings/defaults/file-name/command/limit statement on the plan's reading list.

### V-1. CHANGELOG 1.4.4: the six ports are off by default; the switch's shape

- "all off by default - the old engine serves them until their card tests pass" (CHANGELOG:22-23):
  `HOST_DEFAULT`/`DEFAULT_HOST = False` in all six (`serve/families/ik2.py:24`, `ling.py`, `ds4.py:23-25`,
  `glm.py`, `hy4.py`, `mm3.py:21-22`); `wanted()` falls through to False when unset (`host_port.py:161-162`).
- "`SAGUARO_IK2_HOST=1` and `SAGUARO_LING_HOST=1` serve ... and the setup builds that host for these two, so an
  ordinary install has them" (CHANGELOG:23-25): `saguaro.py:3353` `HOST_PAIRED`.
- "the other four ... an install does not build a host that carries them - a plain line says so and names the way
  back" (CHANGELOG:25-27): `host_port.py:173-176` + `serve/test_hy4_host.py:213-226`.
- "The switches go in the config's `"env"` or in the shell; `0` or unset starts the old engine" (CHANGELOG:27-28):
  `serve/families/ik2.py:81` (config env wins, shell beside), `:78-84` (`switch()`), `host_port.py:158-162`.
- "Every option of the old engine is translated or refused by name, never dropped in silence" (CHANGELOG:28-29):
  the six modules' `to_host` (e.g. `serve/families/ds4.py:8-14,37-39`; `serve/families/ik2.py:165-267`).
- The three off-until-measured host switches (CHANGELOG:66-72): `SAGUARO_HOST_READ_JOIN`
  (`app/model_host/host_main.cpp:1329-1333`, on only at `'1'`; the load line matches the bullet's wording),
  `SAGUARO_HOST_POINTS` (`host_main.cpp:1163-1166`; Glimmer and NemoChonk declare `point_every = 16384` at `'1'` -
  `models/glimmer/glm_spec.hpp:185,280`, `models/nemochonk/model/nc_spec.hpp:243,318`, "Qwen's grid"),
  `SAGUARO_READ_STOP_LAYER` (`engines/qfn/include/saguaro_qfn/prefill/prefill.hpp:420-427`; read at
  `models/qfn/qfn_read.cpp:98-100`, off unset). `SAGUARO_HY4_HOST_JOIN` (`models/hy4/hy4_spec.hpp:455-456`,
  `join_on()`, atoi == 1; the bullet's "with its drafter on, the rows run one after the other whichever switch is
  on" matches `docs/design/HY4-ON-HOST.md:22-24`). `SAGUARO_IK2_HOST_GIVE` on by default, `=0` keeps the start room
  (`src/ik2/ik2_main.cu:13263-13266`; CHANGELOG:78-82).

### V-2. CHANGELOG: the model host's sampling defaults (CHANGELOG:126-129)

- "a request that names no `top_p` is no longer cut at 0.95": `runtime/serve/src/engine_server.cpp:67-68` -
  `p.top_p = 1.0f` with the comment naming QFN's own default (`engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp:221`
  declares `top_p = 1.0f`, `:279` assigns it).
- "a `min_p` above 1 is limited to 1": `engine_server.cpp:72` (`std::clamp(x, 0.0, 1.0)`, citing
  `admission_parse.hpp:282` - `r.sp.min_p = std::clamp(min_p, 0.0f, 1.0f)`).
- "a `penalty_last_n` outside 0 to 4,096 is limited to those values": `engine_server.cpp:78-79`
  (`std::clamp(x, 0.0, 4096.0)`, citing `admission_parse.hpp:283`'s `std::max(last_n, 0)` and the engine's cap -
  `engines/qfn/src/program/generate.cpp:1085` `kPenaltyWindowCap = 4096`, applied at `:17100`).
- "a `penalty_last_n` of -1 ... now counts over the whole context instead of the last 64": `serve/model_host.py:266-270`
  (-1 goes out as `PENALTY_WINDOW_MAX` = 4096, `:45-47`; the same mapping as the line driver's
  `serve/server.py:2706-2707`).

### V-3. CHANGELOG: "A HIP build takes `--gpus 0` as `--gpu 0` does" (CHANGELOG:179)

`saguaro.py:1539-1553` - the HIP check parses `--gpus`, `1 <= len(want)` admits a lone `--gpus 0` (the comment at
`:1540`: "one number runs that card alone (as --gpu N does - host-small-144 item 1)"); the `--yes` keep takes either
shape (`saguaro.py:2054-2068`). Commits `3ee0dd97e1`/`60c2fdc585`.

### V-4. The Qwen4 page's file names, sizes and limits

- "UD-IQ2_XXS fits a 16 GB card whole" (page:19-20; the setup says the same at `saguaro.py:14938`): true. The model
  file is 11.88 GB (the 23.4 GB catalog size is model + the 11.52 GB table, `tools/qwen4/all_quants.json` UD-IQ2_XXS
  entry; `families/qwen4.py:208-215` `quant_bytes` counts the model file only, `:199-205` `engram_gib` the table,
  "never VRAM"). Ran the tree's fit: `Q4F.fit("35b-a3b", "ud-iq2_xxs", [16.0], 64.0)` -> where "vram", "every
  expert in VRAM (11.1 GB in all); its 11 GB n-gram table in RAM". The ladder (`tools/qwen4/models.json:391-418`)
  picks UD-IQ2_M for 16 GB (it also runs there, higher quality) - consistent with the page's table (page:49-50) and
  with `--qwen4-quant` (`docs/SETUP.md:407`).
- Quant sizes (page:47-56): UD-IQ2_XXS 23.4 GB, UD-IQ2_M 26.6 GB, UD-Q4_K_XL the default - `tools/qwen4/all_quants.json`
  (23.4 / 26.61) and `models.json` (default_quant ud-q4_k_xl); the n-gram table 11.5 GB (IQ/Q4 ladder), 15.4 (Q5),
  21.8 (Q6_K+/Q8) - `all_quants.json`/`models.json`, matching `docs/SETTINGS.md:2697-2699`.
- DMTP: "--draft dmtp (0.7 GB)" (page:61) - `tools/qwen4/models.json:437-451` (model.safetensors 717,727,840 B =
  0.67 GiB); "a 5-layer drafter the next six" - `families/qwen4.py:35` (`DRAFTER` names dmtp), `saguaro.py:236`.
- The engram folder's other precisions (page:63): BF16 41 GB, Q8_0 21.8 GB - `models.json` engram entry
  (40,960,917,696 B = 40.96 GB; the Q8 table 21.76 GB rounds to 21.8).
- Geometry "40 layers, 10 of them full attention", the 20 B table, the 2 B MTP (page:32-34):
  `engines/qfn/include/saguaro_qfn/core/geometry.hpp:86-104` (40 layers at `:89`; `qsa_interval = 4` at `:27` ->
  10 full-attention layers, `:80`), `tools/qwen4/models.json` (params_b 35, active_b 3, engram_b 20).
- Thinking levels none/low/high(default)/xhigh (page's Thinking section): `serve/web/state.js:188-190`.
- "2x Tesla T4 86-94 / 1535-1635 ... All figures: SPEEDS.md" (page:21-23): the cells are in `docs/SPEEDS.md` and
  agree with the page (checked cell by cell); BENCHMARKS.md's older 2x-T4 rows (77.1 / 97.9) are earlier releases'
  measurements on a different machine (Xeon Gold 6152, user reports #2/#6) - not a contradiction.

### V-5. CHANGELOG: the other four family bullets (CHANGELOG:30-35)

- Inkling 2 "drafting, pictures, and K/V that slides past the card; several chats share one step with the experts in
  RAM, on by default. The CPU lane, expert pairs, four cards and Strata packs are refused by name":
  drafting translated (`serve/families/ik2.py:228-237`, "the host does it, so it is translated, not refused"),
  pictures (`:205-217`), `--kv-streaming` translated (`:195-203`), refusals
  (`:59-62` REFUSED_ENV - `SAGUARO_IK2_EP`/`_TP`/`_CPU`/`_LANE*`; `_is_strata` `:153-157`; `--gpus` > 2 refused
  `:189-190`). The experts-in-RAM sharing is the host's default (`SAGUARO_IK2_HOST_GIVE`, `src/ik2/ik2_main.cu:13263`).
- Ling "drafting with its MTP layer, and pictures": `serve/families/ling.py:297-340` (`--drafting`/`--spec-k`/
  `--mtp` translated to the host's draft key at the family ceiling), `:370-376` (pictures via `--mmproj`).
- DeepSeek "one card; drafting with its DSpark layer (off); pictures through the vision tower its pack carries.
  Tensor parallel, several cards and the RAM/SSD expert store are refused by name": `serve/families/ds4.py:106,128-149`
  (`--dspark` translated: on -> `SAGUARO_DS4_HOST_DRAFT=1` + the window's width; off/none noted),
  `:110-118` (vision translated), `:123` (`--tp` refused), `:126-127` (several cards refused), REFUSED `:60-61`
  (`--ssd-cache`/`--ssd-policy`/`--mmap-experts`).
- GLM "drafting and pictures through its own vision tower": `serve/families/glm.py:90-94` (`--mtp`/`--spec`
  translated - the host's drafter is the pack's MTP/NextN block, unit 4), `:73-81` (pictures, unit 6); `--dflash`
  refused (`:52`) - the bullet does not claim DFlash.

### V-6. README, SPEEDS and the model pages' shared facts

- README's port 8080 and the eleven model links: `saguaro.py:8147`; every `docs/models/*.md` link resolves; the
  README carries no "Maya" mention (grep: 0) - the plan's hold, untouched.
- README "Tested on": see U-1 (measurement claims, not settleable from code).
- `docs/SPEEDS.md` vs the model pages: every cell checked against its page agrees (Inkling ~40/~840, 72.3/1456,
  ~71/~1670, 35.9/442; Ling 32.0 @131072 / 25.2 drafting-off, 37.5/1806; Qwen4 86-94/1535-1635, 108.6/4438,
  84.0/917, 87.0/1409, 62.0/635, 17.2/317). No new speed claim was added anywhere (the plan's hold).
- Ling's `GPU_MAX_HW_QUEUES=8`: `serve/server.py:4106-4111` (family ling, backend hip, key absent, arch gfx120*).
- Ling's cache bytes (f16 8064 / q8 4704 a token): `families/ling.py:73-74`, matching `docs/models/ling-3.2-air.md:63`,
  `docs/LING.md:70`, `docs/design/LING-ON-HOST.md:53-54`.
- Ling's shape and menu (42 layers = 35 KDA + 7 MLA; 40 route, 512 experts, 8 a token; contexts 8192..1048576,
  trained 262144; sampling temp 1.0 / top_p 0.95 / top_k 20; quant sizes 36.91 / 45.97 / 59.18 GB):
  `families/ling.py:31`, `tools/ling/download.json`, the page and `docs/LING.md` agree.
- Inkling 2's sizes and limits (GGUF 17,629,759,456 B = 17.63 GB; mmproj 0.64 GB; drafter 0.40 GB "the model's own";
  contexts 32768..1048576; parallel up to 8 via Models page/config; RECOMMEND_MAX 262144; `SAGUARO_IK2_KEEP` 4;
  sampling temp 1.0; thinking none/low/medium/high(default)/max): `tools/ik2/download.json`,
  `families/ik2.py:32,35-37,60`, `src/ik2/ik2_main.cu:15729`, `serve/web/state.js:182-184`,
  `tools/ik2/chat_template.jinja`, `docs/INKLING2.md:588` - all agree with `docs/models/inkling-2-mini.md` and
  `docs/INKLING2.md`.
- The setup's menu texts were not touched (the plan's hold); the README was not touched.

## What I could not settle (listed per the plan)

- **U-1. README "Tested on" checkmarks (README:38-52).** Hardware-test claims; no code settles them. The records
  this branch carries: BENCHMARKS.md - Qwen4 on 2x T4 (`:36-37`, a different machine: Xeon Gold 6152, user reports
  #2/#6), 2x P40 (`:38`), P40 (`:51`), M2 Max (`:43`), RX 9070 XT (`:50`); Inkling on 2x T4 "of the same machine"
  (`:31` - the 4x T4 machine) and 1x T4 (`:48`); CHANGELOG 1.4.4's host measurements on Tesla T4s for Ling, MiniMax
  and Inkling (`CHANGELOG:96-104`) and Ling's P40 plan fix (`:84-88`), Inkling's P40 expert cache (`:78-82`). The
  Qwen4 4x-T4 cell has no speed row on this branch (its T4 rows are the 2x machine), and the CHANGELOG's "on Tesla
  T4s" runs name card counts, not the machine - consistent with the 4x T4 box but not proof of it. The manager's
  test logs would settle the checkmarks; nothing here contradicts them.
- **U-2. The CHANGELOG's and pages' speed figures.** Measurement claims (e.g. CHANGELOG:70-72's stop-layer timings
  "4.6 s on two and four Tesla T4s, 3.1 s on an RX 9070 XT; saguaro-qfn stops in 2.5 s"; the host-parity figures at
  CHANGELOG:96-104; the model pages' speed lines). The plan forbids new speed claims, so none were added and none
  were altered; the code checks above confirm the figures' surrounding facts, not their measurements.
- **U-3. The Qwen4 page's DMTP reference figures (page:61-63).** "3.99 tokens per verify step on code, 2.74 on
  prose ... 1.93 / 1.82 (the model card: HumanEval 3.82, Alpaca 2.62)" - the page names its source (the model
  card); these are external benchmark claims no code in this tree can confirm or refute.
- **U-4. Ling "an 8 GB-class card usually one" (ling page:71-72).** Left as written: hedged, and
  `max_parallel(8, 262144)` = 1 confirms it at the full context; at 32K an 8 GB card takes 2
  (`max_parallel(8, 32768)` = 2), which "usually" covers.
- **U-5. The Inkling page's RAM figures (page:50-52).** "about 6 GiB of RAM beside the system with one 16 GB card"
   and "RAM and VRAM together need about 24 GB" are the tree's own plan outputs - ran
   `families/ik2.py`'s `plan(16.0, 32768)`: offload path, `ram_gib` 5.5 (the page's "about 6 GiB"); `MIN_TOTAL_GB`
   (`families/ik2.py:68`) 24.0 (the page's "about 24 GB"). The numbers come from the plan; the engine's real-world
   use of them is a card matter, not settleable here.

## Observations for the manager (no action taken; each is outside this plan's docs-only scope)

- **O-1. `tools/qwen4/models.json:56` `"ple_layer_ids": [2]`** - catalog geometry no code reads (tree-wide grep);
  it appears 1-based while the tree's convention and every code site are 0-based blk.1 (`geometry.hpp`'s
  `ple_layer = 1`, `family_layout.hpp`'s refusal, `blk.1.ple_*`). If anything ever starts reading that key, the
  convention should be settled first.
- **O-2. `tools/test_settings_doc.py`'s blind spot.** Its read regexes are literal (`:29-34`), so a switch read
  through a variable - all six `SAGUARO_*_HOST` (`serve/families/*.py`'s `os.environ.get(SWITCH, ...)`) - passes
  undocumented. The six rows now exist (fix 6), but the test would not have caught their absence, and would not
  catch a future one. Tightening it is a code change (out of scope here).
- **O-3. `serve/families/hy4.py:12-13`'s header** says "one card, one conversation at a time" - stale since
  hy4-joined-144 (the joined pass serves several chats on one card, `docs/design/HY4-ON-HOST.md:20-24`). A code
  comment, not user-facing; the CHANGELOG's lead-in ("serves several chats at once") is accurate.
- **O-4. SPEEDS.md's Ling RX 9070 XT cell (37.5) vs the "40 -> 75" HW-queue figures** in the CHANGELOG/ling page's
  history: different measurements of different things (the cell is a 1.4.x run; 40 -> 75 is the
  `GPU_MAX_HW_QUEUES` effect). Not a contradiction; left alone (no new speed claims).
- **O-5. The Hy4 and MiniMax drafters are built in the families' C++ but refused by the server ports** (fix 5). If
  the ports land before 1.4.4 ships (hy4-draft-144's `--draft` path, mm3 unit 5), the CHANGELOG bullets should be
  revisited to say "drafting ... (off until measured)" as Hy4's old bullet did; until then the bullets match HEAD.

## Commit

- `aeaeeae56e` - the five doc files (named-path add; no `-A`).
- This report - committed after it with `git add -f` (the shared git-dir's `info/exclude:28` excludes `REPORT-*.md`;
  the branch's standing pattern).

Nothing else was written outside the worktree; `scratch/` holds no required artefacts (every computation above is
reproducible from the cited modules with the venv python). No sub-agents, no `cd`, no `git stash`, no `pkill -f`/
`pgrep -f`, no `git add -A`, no pushes; no Co-Authored-By/Claude-Session/Assisted-by lines; relative paths only
(except the sanctioned `/opt/llm/saguaro/.venv/bin/python`).