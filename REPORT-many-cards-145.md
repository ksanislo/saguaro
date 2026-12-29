# REPORT-many-cards-145 - six and eight cards in one machine: what works, what is capped, what breaks

Base: saguaro/q1-int-144. No GPU run: fakes, planners and reading only (ref/RULES.md). This report starts with
the plan's item 1 table, then each step's record. Steps 2-5's code and tests follow below the table.

## 1. The table: every family at 5, 6, 7, 8 (and 16) equal cards, and 8 = 2 kinds x 4

The one figure above all of them: **16** - the cards a layer split runs on in one process. saguaro.py:188
(`MAX_GPUS = 16`, "the layer split's parts at most (glm_model.hpp, kMaxParts)"), include/saguaro/core/
glm_model.hpp:136 (`kMaxParts = 16`), the engines' per-device tables (step 2 raised the two of 8 to 16), and
tools/config_values.py:105 (the server's figure, new in this job). A card over a limit is refused by name,
never mapped to card 0 (step 2).

The plan's FIRST TARGET - a user with 6x Tesla T10 (compute capability 7.5, 16 GB each, no peer copies assumed,
host RAM unknown, so priced at 64, 128 and 256 GB) - is covered by the table below and pinned by its own tests
(tools/test_many_cards.py FirstTarget).  D-069: never decide by the name T10 - the cards are named "Tesla T10"
in those tests and every answer comes from their compute capability and VRAM, as in the code (no name is keyed
on).  On that machine, from the planners (no GPU run): QFN lays the 48 layers out six ways (split 8,16,24,32,40)
and fits at 64, 128 and 256 GB - slow at 64 (the experts do not all pin; the layout scales down, never refused),
the comfortable layout at 128 and 256; Qwen4's 35b-a3b runs with everything on the cards at all three (2.4 GB a
card); Ling's trunk fits and Hy4 takes the engine's own split (six cards are not the measured four); and both
Qwens' pickers take all six (step 4's lifted cap - the engine's reach is 16).

### Summary (what the setup offers -> what the engine and the host accept)

| family | 5 / 6 / 7 equal | 8 equal | 16 equal | 8 = 2 kinds x 4 | the cap that binds today |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Qwen4 (qwen4) | **refused** (setup) | **refused** (setup) | **refused** (setup) | **refused** (setup) | QF.MAX_GROUP = 4 (families/qfn.py:112) - lifted in step 4 |
| Flash-Next (qfn) | **refused** (setup) | **refused** (setup) | **refused** (setup) | **refused** (setup) | QF.MAX_GROUP = 4 - lifted in step 4 |
| GLM (glm) | all 5/6/7, layer split | all 8 | all 16 | all 8, parts per card | none (kMaxParts 16 = the figure) |
| DeepSeek (deepseek) + ERNIE | all, --tp 2: pairs + a lone tail | 4 pairs | 8 pairs | pairs within a kind; a kind change leaves a lone card | none found (vector groups) |
| Ling (ling) | all, engine's even split | all | all (engine); **host refuses > 2** (serves via saguaro-ling) | all, even split | serve/families/ling.py:26 HOST_CARDS = 2 (host only) |
| Inkling (ik2) | **refused** (setup, by name) | **refused** (setup) | **refused** (setup) | **refused** (setup) | families/ik2.py:390-392 (setup); the ENGINE takes 1..8 (kMaxPeers 7) |
| MiniMax (minimax) | --tp 4 (5: head + 4), --tp 2 (6: 3 groups, 7: head + 3) | --tp 4 (2 groups) | --tp 2 (8 groups) or --tp 4 (4 groups) | groups by position, no kind check | mm3_tp.cu:608 (--tp 1\|2\|4 only) |
| Hy4 (hy4) | engine's own: --tp auto (largest one-kind group) else layer split | same | same | --tp auto takes one kind's 4 | families/hy4.py:96 (the measured layout needs exactly 4) |
| Glimmer (glimmer) | host --devices: single / layer split / TP | same | same | TP over one kind's group (glm_place.hpp) | none found (vectors) |
| NemoChonk (nemochonk) | host --devices: single / layer split | same | same | layer split over all 8; TP groups <= 8 | nc_tp_comm.hpp:63 kNcTpMax = 8 (TP groups only) |

### Per model, with the words and the file:line

**Qwen4 (family qwen4) and Flash-Next (family qfn)** - one engine, saguaro-qfn (families/qwen4.py:24).
- The setup today: `--gpus` past 4 is refused for both (saguaro.py:2085-2087: "Qwen3.8-Flash-Next
  (saguaro-qfn) splits its layers across up to 4 GPUs (the measured layout: 4x Tesla T4): --gpus 0,1,2,3";
  the same line for Qwen4 under its shown name). Without `--gpus`, the pickers take at most 4: QFN's
  choose_qfn_gpus (saguaro.py:2174-2187) through QF.best_gpus (families/qfn.py:617-634: one card of 20 GB or
  more alone, else equal_group of up to 4, families/qfn.py:448-457); Qwen4's choose_qwen4_gpus
  (saguaro.py:2191-2209) through Q4F.best_cards(usable, QF.MAX_GROUP) (families/qwen4.py:323-325).
- What the fit would do with more: QF.plan (families/qfn.py:670) lays any n >= 2 out - layer_split
  (families/qfn.py:520-532) takes the measured 4x T4 splits only at exactly four sm_75 T4-sized cards
  (families/qfn.py:132, 527), else proportional_split (families/qfn.py:532-549): the 48 layers in proportion
  to each card's VRAM, bounds strictly rising, every card at least one layer. Q4F.layer_split
  (families/qwen4.py:565-583) does the same over the model's layers with the 35b-a3b head bias. Q4F.fit
  prices at most max_cards = 4 cards (families/qwen4.py:354, 270) - a silent slice step 4 lifts with the cap.
- The engine: --layer-split takes one part per visible card - "auto" or the FIRST LAYER of each later GPU's
  share, one rising number per GPU after the first, from 2 (serve/qfn_engine.py:4706-4746; the server writes
  n-1 numbers, serve/qfn_engine.py:4814-4815). The engine's own reach: its per-device tables (step 2:
  engines/qfn/src/prefill/gdn_chunk.cu:521 w[16]; engines/qfn/src/kernels/cuda/loop_adapter.cu:27,318
  kMaxDevices = 16; the cc / opt-in tables are 64, gdn_chunk.cu:543,563,652-653) and the warm mask's 32
  (engines/qfn/src/prefill/prefill.cpp:1625-1631, guarded, skips - never a card 0 map). The stages are a
  vector (no fixed count found in generate.cpp); the search refuses "no valid split for %d GPUs" with the
  model's layer count (engines/qfn/src/exec/split_search.cpp:622).
- 8 = 2 kinds x 4: proportional_split weights by VRAM (families/qfn.py:535); equal_group groups by rounded
  GB and takes the larger count's kind, ties keeping the PC's (larger-first) order (families/qfn.py:448-457).
- The words today, 5-16 cards: the refusal above. Step 4 lifts the cap to 16 with "more than four cards are
  planned but not measured by us" beside it (section 4).

**GLM (glm)** - engine saguaro-glm (families/glm.py:15).
- The setup: the generic picker (saguaro.py:2074-2151): `--gpus` 1..16, each number once, every number a card
  of the PC at the family's compute capability (saguaro.py:2097-2099: "GPU {i} cannot be used (not found) ...
  use one of: ..."); without `--gpus`, more than two cards offers all (best[:MAX_GPUS], saguaro.py:2119), then
  two, then one.
- The engine: the layer split's parts at most kMaxParts = 16 (include/saguaro/core/glm_model.hpp:136);
  boundaries are refused past it or under 2 by name (src/core/glm_model.cu:1514-1516: "... boundaries (2..16
  devices)"); the devices are every visible one but the expert helper's, up to max_parts, and a named list
  (SAGUARO_GLM_DEVS) is refused by name when it repeats a device or names the helper
  (include/saguaro/core/glm_split_devices.hpp:13-40). The per-part state is fast[kMaxParts]
  (src/core/glm_rows.cu:1062-1063).
- 5/6/7/8/16 equal: accepted, one card a part. 8 = 2 kinds x 4: parts are per card - no kind rule.

**DeepSeek (deepseek), ERNIE riding its engine** - engine saguaro-ds4 (families/deepseek.py:19,
families/ernie.py:19).
- The setup: the generic picker; the question says "pairs of equal GPUs split each of their layers (tensor
  parallel), the pairs take the layers in turn" (saguaro.py:2134-2137). The config writes `--tp min(2, gpus)`
  (saguaro.py:12194: "two equal GPUs per group (a GPU without an equal neighbour runs its layers alone)");
  ERNIE writes `--tp 1` (saguaro.py:12613: "one GPU a layer").
- The engine: `--gpus` is a list, parsed whole-number by whole-number (src/ds4/ds4_main.cpp:5397-5398,
  parse_ids at :147 - "0,1,...,10" reads 10 as ten); `--tp` at least 1 (src/ds4/ds4_main.cpp:5414), default 2
  (src/ds4/ds4_model.hpp:62). tp comes down until the experts' FFN blocks and the heads divide (the line says
  so: "tensor parallel %d -> %d: ... each GPU its own layers", src/ds4/ds4_model.cu:4958-4964). The groups:
  runs of tp devices of one kind - one kind within 0.5 % of the larger total (src/ds4/ds4_tp_kind.hpp:13-21)
  - a device unlike the next alone, a short tail run as single devices, and tp == the card count one group of
  all whatever the kind (src/ds4/ds4_model.cu:4975-4999). No device-count cap found (vectors throughout).
- 5: two pairs + a lone card. 6: three pairs. 7: three pairs + a lone card. 8 equal: four pairs. 16: eight
  pairs. 8 = 2 kinds x 4: pairs form inside each kind's run; where the kinds meet, the change leaves the last
  card of a run alone unless tp == 8 (tp_all). ERNIE (--tp 1): every card its own layers, any count.

**Ling (ling)** - engine saguaro-ling (families/ling.py:19).
- The setup: the generic picker (no family picker of its own; set_up_ling, saguaro.py:17897, reads pc["gpus"]).
  The config writes the cards as the engine counts them - `--gpus 0,...,N-1` (saguaro.py:17812-17814) - and no
  --layer-split: the engine's even split (families/ling.py:196-204 mirrors it: layer gi's range
  [(gi*42)//n, ((gi+1)*42)//n)).
- The engine: `--gpus` / `--device` a list (src/ling/ling_main.cu:2866); `--layer-split` given as per-GPU
  counts, refused when its count is not the GPU count (src/ling/ling_main.cu:1393-1410: "saguaro ling:
  --layer-split count (...)"); `--tp` heads likewise (src/ling/ling_main.cu:1420-1431). No count cap found.
  --parallel runs on one GPU only (families/ling.py:363-364 returns 1 for more; the engine refuses --tp and a
  layer split beside it, families/ling.py:333-339). AMD: more than one card refused by name
  (families/ling.py:399-401: "Ling-3.2-air on AMD runs on one GPU for now: pick one (--gpu N)").
- The host: the model host serves a Ling config only at 2 cards or fewer - HOST_CARDS = 2
  (serve/families/ling.py:26, 135-137); a wider config is served by saguaro-ling instead (serve/families/
  ling.py's served(), the fallback's one line). So 5-16 cards run on saguaro-ling's even split, and the host
  step of the gate sees 1-2.

**Inkling (ik2)** - engine saguaro-ik2 (families/ik2.py:19).
- The setup: 3 or more cards refused by name (families/ik2.py:390-392: "Inkling 2 Mini runs on one or two
  NVIDIA GPUs for now (three or more are not in it yet): pick one or two (--gpu N, --gpus N,M)"; the picker's
  own line, saguaro.py:2083-2084: "Inkling 2 Mini runs on one GPU or two: --gpu 0, or --gpus 0,1"). The pick:
  one card where the largest holds every expert, else two, the larger first (families/ik2.py:432-473,
  saguaro.py:2088-2089). AMD: one GPU (families/ik2.py:387-388).
- The engine: `--gpus N` takes N up to 8 - kMaxPeers = 7, "a mark is a byte, the peers' rows one take each"
  (src/ik2/ik2_main.cu:4318) - refused by name past it (src/ik2/ik2_main.cu:11865-11866: "--gpus N: Inkling 2
  runs on 1 .. 8 GPUs"). Two cards: the split (EP or TP, src/ik2/ik2_main.cu:496-501); 3..8: GPUs 1..N-1 each
  a TwoGpu of its own with a further share of the experts (src/ik2/ik2_main.cu:4261, 6150). So the engine's
  reach (8) is past the setup's (2) - a gap the plan leaves (step 4 lifts only the two Qwens); the volunteer
  commands (step 5) name it.

**MiniMax (minimax)** - engine saguaro-mm3 (families/minimax.py:19).
- The setup: the generic picker ("runs best on all of them: the GPUs share the layers (or split them in groups
  where that measures faster)", saguaro.py:2129-2131). The config writes `--tp` in groups of 4 or 2, the first
  card alone when the others make whole groups (saguaro.py:13192-13199): 5 -> tp 4 (head + one group of 4),
  6 -> tp 2 (3 groups), 7 -> tp 2 (head + 3 groups), 8 -> tp 4 (2 groups), 16 -> tp 2 (8 groups) or tp 4
  (4 groups); a GGUF pack takes the layer split, no --tp (saguaro.py:13192).
- The engine: --tp 1, 2 or 4, refused by name otherwise (src/mm3/mm3_tp.cu:608-611: "--tp N: 1, 2 or 4 (a
  member: 16 query heads a KV head)"); the FFN widths must cut in 128s (:612-615); the GPUs in groups - the
  first alone when the others make whole groups, else all in groups, else refused by name (src/mm3/mm3_tp.cu:
  639-655: "--tp N: M GPUs make no groups of it (all, or all but the first)"); a named card past the visible
  count refused by name (src/mm3/mm3_tp.cu:622-625: "tp: no CUDA{id}"). Groups form by position - no kind
  check; a mixed box's tightest member sets a group's room as everywhere.
- 8 = 2 kinds x 4: tp 4 takes the first card alone + one group of 4 (the order the config's cards are in), or
  tp 2 takes 4 groups - the kinds interleave by position, nothing refuses them.

**Hy4 (hy4)** - engine saguaro-hy4 (families/hy4.py:18).
- The setup: the measured layout needs exactly four equal cards (families/hy4.py:96: equal_group only at
  len(cards) == T4_GROUP = 4, families/hy4.py:54, 81-87 - a kind is a name + VRAM pair): --tp 4, --chunk
  2048, --reserve-gb 0.5, a 131K context (families/hy4.py:55-57, 109-114). Fewer or more: the engine's own
  split (--tp auto), a 32K context (families/hy4.py:115-117), and under four cards the warning "Hy4-Flash is
  made for four cards: on N most of its experts run on the CPU" (saguaro.py:16644-16646).
- The engine: `--gpus` a list (src/hy4/hy4_main.cpp:2318); --tp N or auto, auto the default
  (src/hy4/hy4_model.hpp:41, src/hy4/hy4_main.cpp:2335-2338): auto takes the largest group of GPUs of one kind
  (name + major + minor, src/hy4/hy4_model.cu:2814-2821) when it holds everything, one GPU fewer at a time
  while it does not (src/hy4/hy4_model.cu:2860-2870, SAGUARO_HY4_TP_DOWN), and the layer split when no group
  of 2 or more does (src/hy4/hy4_model.cu:2802-2806 - an INFO line says why). No count cap found.
- 5/6/7/8/16: auto takes the largest one-kind group that holds the model (up to all of them), else the layer
  split. 8 = 2 kinds x 4: auto takes one kind's four (the measured layout's shape) or the layer split over
  all eight.

**Glimmer (glimmer) and NemoChonk (nemochonk)** - the model host, saguaro-model (families/glimmer.py:22,
families/nemochonk.py:23).
- The setup: the generic picker; the config carries the cards as "devices" (tools/glimmer/setup.py:310-311,
  tools/nemochonk/setup.py:349-350) and the driver passes `--devices` (serve/model_host.py:76-78).
- The host: `--devices` any list, one number or many, replacing the defaults (app/model_host/host_main.cpp:
  170, 351-373); a CPU-only build refuses named devices by name (app/model_host/host_main.cpp:55-63). The
  placement is the family's: Glimmer - single, layer split (one card a stage, the cut by priced bytes,
  models/glimmer/glm_place.hpp:341-346), TP over one card set (TP2 a pair, TP4 over four; TP2 x 2 stages for
  a 2+2 socket box, models/glimmer/glm_place.hpp:13-16, 205-213); NemoChonk - one card, a layer split in the
  listed order (models/nemochonk/model/nc_model.hpp:144-146, nc_place.hpp:840-850), or a TP row: one group
  over every card, or the cards paired in order as pipeline stages (nc_place.hpp:842-846); its TP group is at
  most 8 (kNcTpMax, models/nemochonk/model/nc_tp_comm.hpp:63), out of range refused by the plan's false
  (nc_tp_comm.hpp:94, 149), and its per-device launch tables are 16 with a clean nullptr refusal past them
  (models/nemochonk/kernels/mm_launch.cu:84-88, 117-121; moe/moe_gpu.cu:955-959, 984-988).
- 5-16 equal: the layer split or the TP rows over all of them (NemoChonk's TP group stops at 8 - a 16-card
  box runs the layer split or tp-stages, not one TP16). 8 = 2 kinds x 4: tp-stages pairs in order; the layer
  split takes the order as it is.

### What breaks at 8 and over today (the reading's answer)

1. The two Qwens: the setup refuses past 4 (saguaro.py:2085) - step 4 lifts it to 16.
2. The two per-device workspace tables of 8 - a device index of 8 or more shared card 0's workspace silently
   (engines/qfn/src/prefill/gdn_chunk.cu:518-524 and models/nemochonk/kernels/gdp_chunk.cu:1328-1334 before
   this job) - step 2 raises them to 16 and refuses a device past the table by name.
3. Inkling's engine reaches 8 cards but the setup offers 2 (above) - left as it is, named for the volunteers.
4. Ling's host serves 1-2 cards; wider boxes run on saguaro-ling (above) - by design, HOST_CARDS.
5. Nothing maps a card over a limit to card 0 any more (step 2's sweep: the warm masks are guarded and skip,
   prefill.cpp:1625-1631 and src/kernels/cuda/glm_fast.cu:5582-5584, 6344-6346; the per-device cc/attr tables
   are 64; loop_adapter's table is 16 and CUDA_VISIBLE_DEVICES - serve/qfn_engine.py:5309-5311 - keeps the
   engine's own indices within the named cards).

## 2. Step 2 - the fixed-size arrays, masks, digit parses and per-device tables

The sweep (engines, hosts, server, setup): every device-indexed table, every `1 << device` mask, every digit
parse of a card list. What changed:

- engines/qfn/src/prefill/gdn_chunk.cu:521 - the workspace table w[8] -> w[16]; ws() now returns Ws* and a
  device past the table is refused by name (one line per thread: "saguaro qfn: CUDA%d is past the 16-device
  workspace table - the run is refused (name at most 16 cards, --gpus)"), the caller fails clean (the chunked
  GDN path returns false - its fallback recurrence runs, as for any refused path). Never card 0's workspace.
- models/nemochonk/kernels/gdp_chunk.cu:1331 - the same for the model host's chunked GDP prefill
  (ws_reserve and the prefill call fail clean past the table).
- tools/config_values.py:105-118 - MAX_GPUS = 16 and check_gpu_cap(cfg): the config's "gpu" naming more cards
  than the engines run is a ValueError naming the cards past the limit ("GPU 16, 17 are past the limit and
  would not run - name at most 16 cards").
- serve/qfn_engine.py:44-45, 4768-4776 - engine_args refuses a config past MAX_GPUS by name (the qfn start
  path; the message names the cards).
- serve/server.py:3927-3933 - the same refusal on the generic start path (CV.check_gpu_cap).
- saguaro.py:1547-1552 and 2090-2095 - the setup's --gpus refusals now name the entries past the 16 the split
  runs on ("GPU 16, 17 are past the 16 the split runs on"), not only the count.

Audited, no change needed (the largest index each takes, and how an over-limit card is met):
- engines/qfn: loop_adapter.cu:27,318 kMaxDevices = 16 (its >= 16 -> 0 backstop is unreachable: the server's
  CUDA_VISIBLE_DEVICES, serve/qfn_engine.py:5309-5311, keeps the engine's indices within the named cards, and
  the setup refuses past 16); the cc/opt-in tables 64 (gdn_chunk.cu:543,563,652-653); the warm mask guarded
  < 32, skips (prefill.cpp:1625-1631); split_search / the stages: vectors, the search's own refusal names the
  GPU count (split_search.cpp:622).
- src (GLM/DS4/Hy4/IK2/Ling/MM3 engines): GLM kMaxParts = 16, refused by name (glm_model.cu:1514-1516);
  DS4/Hy4/Ling/MM3 device lists and groups are vectors (no fixed count found); IK2's kMaxPeers = 7 refuses
  "--gpus" past 8 by name (ik2_main.cu:4318, 11865-11866); MM3's tp 1|2|4 and group shapes refuse by name
  (mm3_tp.cu:608-655); the digit parses read whole numbers (strtol / atoi: ds4_main.cpp:147-158,
  hy4_main.cpp:136-158, ling_main.cu:58-73) - "0,1,...,10" reads 10 as ten; the per-device note masks are
  guarded < 32 and skip (glm_fast.cu:5581-5587, 6343-6349); multiprocessors' table is 16 with a constant
  fallback (glm_fast.cu:6353-6355).
- The model host and the families on it: --devices any list (host_main.cpp:170, 351-373); NemoChonk's TP group
  8 by design, refused by the plan's false (nc_tp_comm.hpp:63,94); its launch tables 16, nullptr refusal
  (mm_launch.cu:84-121, moe_gpu.cu:955-988).
- The server's config readers: "gpu" parses whole numbers per entry (config_values.py:120-129 _numbers,
  gpu_list); qfn_engine's gpu_list reads the roles file or the "gpu" key the same way (serve/qfn_engine.py:
  4635-4646) - no index is truncated, and the cap refusal above names what is past the limit.
- The port families on the model host: the cards go as the host counts them - devices = range(count)
  (serve/families/host_port.py:213-220) - and Ling's host takes 2 cards or fewer (serve/families/ling.py:26,
  135-137).

HIP: the branch changes engines/qfn/src/prefill/gdn_chunk.cu and models/nemochonk/kernels/gdp_chunk.cu.
gdp_chunk.cu compiles for HIP (the nemochonk_kernels target): -fsyntax-only through the configure's own
compile_commands.json (tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201, the full 668-file sweep stopped after the configure -
the integration runs it once): **rc 0**, the only warnings the ROCm toolchain's own headers carry (unused
__fns/__fns64, amd_device_functions.h). gdn_chunk.cu has **no HIP part**: it is a CUDA-only source (its
dispatch is Volta-only; engines/qfn/CMakeLists.txt:1523-1527 adds it under SAGUARO_ENABLE_CUDA alone), so the
HIP database carries no compile for it - nothing to check.

CUDA: -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, the two targets the change touches only
(strata_prefill - gdn_chunk.cu, and its qwen4 variant strata_prefill_qwen4_gdn_chunk - and nemochonk_kernels
- gdp_chunk.cu), -j 6, nice -n 10: **rc 0**, 240 of 240 steps; no warning in either changed file (the build's
289 warning lines are the tree's own pre-existing #177-D unused-variable/function ones in other files).

Python changed: serve/qfn_engine.py, serve/server.py, tools/config_values.py, saguaro.py - all compile
(py_compile) and the two refusal paths answer as above (checked by hand: an 18-card config is refused naming
GPU 16, 17; 3 cards pass).  Test modules run (one at a time, CPU-only): tools.test_setup_all_gpus (the
choose_gpus pickers, 4 OK), serve.test_qfn_pool_cores and serve.test_qfn_q36_config (the engine_args paths,
5 and 6 OK).  The refusal paths' own tests are in the step 3 module (CapRefusals, below).

## 3. Step 3 - the planner tests with 6 and 8 fake cards

New module tools/test_many_cards.py (fake PCs only - no GPU, no engine, no network; the step 3 planner tests
below, plus step 4's QwenCap and the plan's first target's FirstTarget - 39 tests in all, all OK, under 0.4 s):

- The plan's FIRST TARGET - the 6x Tesla T10 machine (cc 7.5, 16 GB each, host RAM priced at 64, 128 and 256 GB;
  D-069: named "Tesla T10", decided by compute capability and VRAM, never by the name): QFN lays the 48 layers
  out six ways (split 8,16,24,32,40), fits at all three RAMs - slow at 64 (the experts do not all pin, the layout
  scales down, never refused), comfortable at 128 and 256 - with no card over its VRAM; Qwen4's 35b-a3b runs with
  everything on the cards at all three; Ling's trunk fits and the 42 layers are placed once; Hy4 takes the
  engine's own split; both Qwens' pickers take all six (step 4's lifted cap).

- QFN (families/qfn.py): QF.plan over 6, 8 and 16 equal 15 GB sm_75 cards, over 8 = 2 kinds x 4 (4x 24 GB +
  4x 16 GB) and over the uneven 5 and 7: every plan fits, the split's bounds are one per later card,
  [0] + bounds + [48] strictly increases with at least one layer per stage, and QF.card_min_gib's per-card figure
  stays at or below each card's VRAM (no card over its memory).  proportional_split's invariants hold over every
  count from 2 to 16.  The 16-card plan is measured: well under 5 s per call (50 calls, pure arithmetic - the
  search may grow with the number of cards, the plan says measure it).
- Qwen4 (families/qwen4.py): Q4F.fit and Q4F.layer_split over the same counts on the catalog's 35b-a3b (40
  layers): the fit runs, per_card_gib stays at or below the smallest card's VRAM, the bounds cover the 40 layers
  exactly once.  Measured under 5 s.
- Hy4 (families/hy4.py): layout - four equal 16 GB sm_75 cards take the measured four-card layout (T4_CONTEXT
  131072, T4_ARGS --tp 4 --chunk 2048 --reserve-gb 0.5); 2, 3, 5, 6, 7, 8, 16 cards and 2 kinds x 4 take the
  engine's own split (no --tp, PLAIN_CONTEXT 32768) and every one fits.  (The fake cards must share a name:
  equal_group keys on (name, VRAM), families/hy4.py:85 - as real boxes list them.)
- Ling (families/ling.py): plan over 6, 8, 16, 2 kinds x 4, 5 and 7: fits_trunk, one contiguous share per card
  covering the 42 layers exactly once, every card keeps at least 0.25 GiB free before the pool (no card over its
  memory), max_parallel 1 at every count.  Measured under 5 s.
- Inkling 2 Mini (families/ik2.py): layout stays at two GPUs or fewer over 3, 5, 6, 7, 8 and 16 cards asked;
  unsupported("cuda", n, cards) refuses n >= 3 with "three or more are not in it yet" (the engine's two peers,
  ik2_main.cu:4318 kMaxPeers 7 - the family's own reach is the setup's two).
- The generic picker: choose_gpus over 5, 6, 7, 8 and 16 cards for GLM, DeepSeek, MiniMax, Hy4 and Ling takes
  every suitable card, best first (saguaro.py choose_gpus; the families' own minimum CCs from check_pc).
- Item 2's refusals, now tested rather than checked by hand: tools/config_values.py check_gpu_cap,
  serve/qfn_engine.py engine_args and saguaro.py choose_gpus --gpus refuse 17 named cards by name ("GPU 16 ...
  past the limit"), 16 pass.

Not covered here, they need a GPU (listed for the volunteers in section 5): the engines' own C++ split_search
timing and the hosts' placements (the P7 planners - glm, DS4, MM3, NemoChonk have no Python-side planner to ask;
MM3's tp group shapes are the engine's own, mm3_tp.cu:608-655, cited in section 1).  The two Qwens' setup cap of
four was step 4's business: this module's QwenCap class pins the lifted answers (below), and the capped answers
that tools/test_setup_qwen4.py (Qwen4Gpus) and tools/test_setup_qfn.py (QfnGpus) used to pin are updated with it.

## 4. Step 4 - the two Qwens' cap of four, lifted to what the engine takes

Step 3 showed nothing against it (every planner lays out 6, 8 and 16 cards, the searches are quick), so the
setup's cap of four is lifted to the engine's reach - 16, the one figure above all (saguaro.py:188 MAX_GPUS,
glm_model.hpp:136 kMaxParts, the two workspace tables step 2 raised):

- families/qfn.py:113-116 - new MAX_SPLIT = 16 (the cards the engine's layer split runs on in one process);
  MAX_GROUP stays 4, the measured equal-group size (the live configs: MEASURED_SPLITS, families/qfn.py:136).
  best_gpus takes up to MAX_SPLIT equal cards now (families/qfn.py:637); plan()'s "no cards were named" line
  names the new reach and says more than four are planned but not measured by us (families/qfn.py:688-690).
- families/qwen4.py:63-64 - MAX_SPLIT = QF.MAX_SPLIT; max_cards returns it (families/qwen4.py:289-292), so
  fit's and default_context's card slices (families/qwen4.py:272, 356) price every card up to the reach; the
  docs table's dense fallback follows (families/qwen4.py:692 - no output change: no HARDWARE entry lists more
  than four cards).
- saguaro.py:2086-2092 - the --gpus refusal for qfn and qwen4 names up to 16 and lists the cards past it
  ("GPU 16 are past the 16 the split runs on"), saying more than four are planned but not measured by us;
  choose_qfn_gpus (saguaro.py:2179-2196) and choose_qwen4_gpus (saguaro.py:2198-2218) take every suitable card
  up to MAX_SPLIT, best first, and their intro lines carry the same words; the stale "up to four" docstrings at
  saguaro.py:600-602, 14760-14764 and 15577-15579 say the new reach.
- Kept at exactly four, on purpose: MEASURED_SPLITS (families/qfn.py:136) and layer_split's measured gate
  (families/qfn.py:524-532 - four "16 GB" sm_75 cards take the live configs' own splits; every other count,
  five and seven included, takes proportional_split, whose invariants step 3 tests over 2..16).
- Uneven counts: five and seven equal cards now go through both Qwens' pickers and take every card (the QwenCap
  tests below); the pair/group models' uneven layouts were checked in step 3 (Hy4 5 and 7: the engine's own
  split, fits; MM3's and DS4's group shapes are the engines'/setup's own, cited in section 1).

Tests (one at a time, CPU-only): tools.test_many_cards 35 OK at this step - the five new QwenCap tests: both Qwens'
pickers take 5, 6, 7, 8 and 16 equal cards, --gpus 0,1,2,3,4 is accepted now, 17 cards refused naming GPU 16 and the
"planned but not measured by us" words; best_gpus/max_cards reach 16 while MAX_GROUP stays 4.  (The plan's first
target's FirstTarget - four more, section 3 - joins the module after this step: 39 in all.)  tools.test_setup_qwen4
133 OK (its three pins updated: max_cards == MAX_SPLIT, six cards all taken, five named cards accepted and 17
refused).  tools.test_setup_qfn 241 OK (the "up to 4 GPUs" pin is now "up to 16 GPUs" with the not-measured
words; five cards accepted).  tools.test_setup_all_gpus 4 OK (the 4-card boxes' answers unchanged).

## 5. Step 5 - what only a real machine can answer (a volunteer with 6-8 cards)

Everything below needs real cards: the engines' own split_search timing, the kernels on 5-16 cards, the hosts'
placements.  Each is a question this job could not answer from reading; each carries the command(s) to run and
what to report back.  Setup is `./saguaro.sh --setup --yes --model <id> --gpus 0,1,...`; `--no-start` sets up
without starting, and a second `./saguaro.sh` starts the installed model.

1. **The two Qwens past four cards** (step 4 lifted the cap to 16; nothing past four is measured by us):
   - `./saguaro.sh --setup --yes --model qwen3.8-flash-next --gpus 0,1,2,3,4,5` then start and chat.  Report:
     does it set up, start and answer; the engine's layer-split line (the bounds it chose); read/write tok/s.
     Repeat for `--gpus 0,1,2,3,4,5,6` (7) and `--gpus 0,1,2,3,4,5,6,7` (8), and against the measured four-card
     layout `--gpus 0,1,2,3` (the reference the live server runs).
   - `./saguaro.sh --setup --yes --model qwen4-35b-a3b --gpus 0,1,2,3,4,5,6,7` likewise.
   - A 2-kinds box (e.g. 4x 24 GB + 4x 16 GB) with `--gpus 0,1,2,3,4,5,6,7`: does the proportional split give a
     useful layout (no card over its VRAM, every layer placed)?  Report the bounds and tok/s.
   - The engine's own split_search past four cards (engines/qfn/src/exec/split_search.cpp:622, never timed on a
     real machine past 4): time setup + first token on the 6- and 8-card runs against the 4-card run; report the
     difference.  A refusal there says "no valid split for %d GPUs" with the model's layer count.

2. **NemoChonk's 16-device workspace table** (step 2 raised gdp_chunk.cu:1331 w[8] -> w[16]; before, device 8+
   shared card 0's workspace silently):
   - `./saguaro.sh --setup --yes --model nemochonk --gpus 0,1,2,3,4,5` then start and chat.  Report: does the
     chunked GDP prefill run on 6 cards (each with its own workspace slot), and at what speed?  (Its TP group is
     8 by design, models/nemochonk/model/nc_tp_comm.hpp:63 - a wider box runs the layer split or tp-stages.)

3. **Inkling's engine past the setup's two** (the named gap: the engine takes up to 8, ik2_main.cu:4318
   kMaxPeers 7; the setup refuses 3+, families/ik2.py:390-392 - left as it is, per the plan):
   - Set up on two cards (`--model inkling-2-mini --gpus 0,1`), then hand-edit the installed config's "gpu"
     list to 3-8 cards and start.  Report: does the engine run with 3+ peers (each GPU 1..N-1 a TwoGpu of its
     own, ik2_main.cu:4261, 6150), and how fast?  Past 8 it refuses by name ("--gpus N: Inkling 2 runs on 1 .. 8
     GPUs", ik2_main.cu:11865-11866).

4. **Ling's wider boxes** (the host serves 1-2, HOST_CARDS = 2, serve/families/ling.py:26, 135-137; 5-16 run on
   saguaro-ling's even split):
   - `./saguaro.sh --setup --yes --model ling-3.2-air-maya-s --gpus 0,1,2,3,4,5` then start.  Report: does the
     server fall back to saguaro-ling and serve; does the even split (42 layers over the cards,
     families/ling.py:196-204) run; tok/s.

5. **MiniMax's tp group shapes past four** (the config writes --tp in groups of 4 or 2, saguaro.py:13192-13199;
   the engine refuses a shape that makes no groups, mm3_tp.cu:639-655):
   - `./saguaro.sh --setup --yes --model minimax-maya-s --gpus 0,1,2,3,4` (tp 4: head + one group of 4),
     `...,5` (tp 2: three groups), `...,6` (tp 2: head + three groups), `...,7` (tp 4: two groups).  Report for
     each: which shape ran, and tok/s.

6. **DeepSeek's pairs past four** (--tp min(2, gpus), saguaro.py:12194; pairs of equal GPUs, a lone card runs
   its layers alone, ds4_model.cu:4958-4999):
   - `./saguaro.sh --setup --yes --model deepseek-maya-s --gpus 0,1,2,3,4,5` (three pairs) and `...,6` (three
     pairs + a lone).  Report: does it run, tok/s.  ERNIE rides the same engine at --tp 1 (one GPU a layer, any
     count): `--model ernie-s --gpus 0,1,2,3,4,5`.

7. **GLM's parts past four** (kMaxParts = 16, one card a part, glm_model.hpp:136; boundaries refused past it or
   under 2 by name, glm_model.cu:1514-1516):
   - `./saguaro.sh --setup --yes --model glm-maya-s --gpus 0,1,2,3,4,5` and `...,6`.  Report: does it run, tok/s.

8. **Hy4 past the measured four** (the measured layout needs exactly four equal cards, families/hy4.py:96;
   fewer or more take the engine's own --tp auto, hy4_model.cu:2814-2821, 2860-2870):
   - `./saguaro.sh --setup --yes --model hy4-flash-maya-s --gpus 0,1,2,3,4,5` and `...,6`.  Report: which the
     engine took (the largest one-kind group that holds, or the layer split), and tok/s.  On a 2-kinds box, does
     auto take one kind's four (the measured shape) or the layer split over all?

**The GPU test binaries for the manager** (need a GPU; not the setup - run from a configured build):
- QFN's arch gates around the raised w[16] table: `gdn_chunk_arch_gate_test`, `gdn_chunk_sm75_gate_test`
  (engines/qfn/CMakeLists.txt:803-812); on an AMD box, the HIP-side prefill tests `hip_gdn_rec_head` and friends
  (engines/qfn/CMakeLists.txt:1765-1768) - though gdn_chunk.cu itself is CUDA-only (its dispatch is Volta-only).
- NemoChonk's chunked-GDP gates around the raised w[16] table: `nemochonk_gdp_chunk_test`,
  `nemochonk_gdp_chunk_gate_test` (models/nemochonk/CMakeLists.txt:261, 266).