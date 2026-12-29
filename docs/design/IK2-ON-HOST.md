# Inkling 2 on the model host

`saguaro-model` runs Inkling 2 as the family `ik2` (models/ik2) behind `include/saguaro/model/model.hpp`. The family
calls today's engine, built a second time as the library `ik2_engine` (src/ik2 with `SAGUARO_IK2_HOSTED`), so every
kernel exists once. `saguaro-ik2` stays the default program for this model until the host path is measured on cards.

## What the engine does today, and who does it on the host

| Today (src/ik2) | On the host |
|---|---|
| `main`: arguments, the GGUF, the fit, the weights' load | the same code, run on the engine's own thread by `ik2::host::load` |
| `main --serve`: request lines, chats, turns, the fair order | app/model_host |
| the answer loop, stop ids, the sampler | the host; the family returns the last position's logits |
| `bind_slot`, slots, K/V growth and give-way | the host's Store; the family takes addresses with each call (`hosted_bind`) |
| saved conversations and checkpoints | the host's saves over the declared parts |
| the memory fit | the host's plan (ik2_spec.hpp); the engine's own check stays as a second refusal |
| `forward`, `fast_token`, `tp_forward`, `tp_token` | the engine, called by `prefill` and `decode` |
| `spec_step`, `fast_block`, ik2_draft.cu (drafting) | `hosted_window` runs a window over `fast_block(kLogits)` under the engine's own gate for the block path (`g_fast || g_off_dynamic`, ik2_main.cu:10448/:17943), and over the token path where it does not - drive ON forces the cache path (g_off_want false, ik2_main.cu:13094), so a window there runs through the token path (ik2-joined-144); ik2_draft.cu as `spec::ModelDrafter` (`hosted_draft`; unit 2, done) |
| `par_step` (several chats in a step) | the engine, called by `decode` with several rows (`hosted_par`) |
| experts in RAM behind a VRAM cache (one card) | the engine's dynamic offload path over runtime/experts' RAM store |
| the CPU lane, expert pairs | not yet |
| K/V streaming (a chat's K/V past the card) | the host's K/V window: `kv_global` is `Tier::both`, the store slides it, the engine reads the host rows through its staging pair (ik2-kvstream-144, done); the engine's streaming ring is not run |
| pictures, Strata packs, src/ik2/metal | pictures: the host's picture input with the family's tower behind `vision::Tower` (ik2_tower.hpp, driving vision-glm over the mmproj; ik2-pictures-144, done). Strata packs, src/ik2/metal: not yet |

## The conversation's state

Every state belongs to a layer visit (the looped core visits its layers several times), so `kv_cap` and the addresses
are per visit. Three parts a card, declared in models/ik2/ik2_spec.hpp:

- `kv_global`: the full-attention visits' K and V, per position. FP16 as today, or FP8 with `SAGUARO_IK2_KV=fp8`.
- `kv_ring`: the sliding visits' rings, `window + chunk` rows, fixed.
- `conv_hist`: the short convolutions' last three inputs, fixed and recurrent. A chat therefore continues only at its
  own length or at a checkpoint.

The one-token CUDA graphs hold these addresses. The engine keeps eight slots, each a chat's addresses and its graphs;
a chat at new addresses (grown, restored) takes the slot longest unused and records its graphs again.

## Experts in RAM (one card)

The plan declares the experts as a cache: `cache_slots` = all, at least one layer's worth. When the engine finds that
they do not all fit beside the state at the full context (`Config.keep`, from `host_keep`), it asks the family for them:
`HostExperts` (ik2_experts.hpp) loads every expert into the RAM store in layer order, so a layer's experts lie at one
stride, and the engine pins them and fills its cache from there. Too little RAM is refused by name (2 GiB stay free),
before the card takes any weights where the plan's slots already say that experts go to RAM.
The state grows with the chats and the pool gives way to them (`SAGUARO_IK2_HOST_GIVE`, on unless `0`: then the state is
reserved at the full context from the start)
(`hosted_give` / `hosted_take`, unit 3, done) and under `SAGUARO_IK2_HOST_DRIVE` the experts' RAM gives back too - every
expert is then served through the host and no page of the store is registered, so a give-way never returns a page the
card reads, and the miss re-reads the pack file (`hosted_give_ram`; ik2-drive-144, done).

## Several chats

Rows of one token each go through one `par_step` pass where one card holds every expert, up to eight; more rows take
further passes. With experts in RAM, or on a pair, the rows run one after another: the answers are right, without the
gain. A full visit's rows are found at `position % cells`, so chats of different sizes share a pass at the largest.

## What is refused, by name

A pair that cannot hold every expert, too little RAM for the experts (refused by name only with
`SAGUARO_IK2_HOST_DRIVE` off; with it on the rest is read from the pack file), q4 K/V, cards
not numbered from 0, more than two cards, two cards without tensor parallelism, builds without CUDA or HIP. Drafting is
not refused any more (unit 2, and serve/families/ik2.py translates it since ik2-joined-144).  Nor is `--kv-streaming`
(unit 5, ik2-kvstream-144: the host slides its own K/V window - serve/families/ik2.py translates it; the window is one
card's, so a pair and more than two cards refuse it by name).

## Feature, by where it runs (unit 9: serve/families/ik2.py)

A saguaro-ik2 config runs over the host with `SAGUARO_IK2_HOST=1` (one constant, `HOST_DEFAULT`, flips the default once
the card tests pass; until then saguaro-ik2 is the default and the host path is opt-in).  "Job" points at the units left
below, or says what is done.

| Feature | saguaro-ik2 | the host (family ik2) | Job |
|---|---|---|---|
| Chat template, tool calls, thinking, stop words | the server's frontend (tools/ik2/chat_template.jinja) + the engine's EOS | the same frontend; the same token ids in the bgen; the server closes the thinking, cuts at the stop ids, and sends the stop ids too | done - server code, engine-blind |
| Sampling | the GEN line's keys (temperature, top_p, top_k, min_p, seed, penalties); the engine samples | the bgen's sampling kv; the host samples; no temperature = greedy on both | done |
| Usage figures | the DONE line (generated, prompt_tokens, prompt_ms, decode_ms, finish, hits, lookups) | the bdone (the same keys but hits/lookups) | done; the Monitor's expert panel stays empty (no hits/lookups) |
| One card / a pair | `--gpus 1` / `--gpus 2` (the engine's own split) | layout `single` / `tp2`; `--tp 1` on a pair, `--tp 2` on one card, >2 cards: refused by name | done |
| The chunk | `--chunk 1024/2048/8192`, auto on Pascal | `--chunk N` up to 8192 (ModelConfig::read_chunk: buffers and rings are booked at it); auto (0) is the engine's pre-Volta rule (`auto_chunk`, ik2_spec.hpp): on a known pre-Volta single card the largest of 8192/4096 the K/V at the chunk, the work buffers' growth, the other conversations' rings and the engine's reserve leave half a GiB beside every expert - with the give-way on the K/V is priced at the load's cells (`kv_hold_bytes`, ik2-room-144) - else 2048 | auto on Pascal |
| Experts in RAM behind a VRAM cache | the engine's dynamic offload path | `HostExperts` over runtime/experts' RAM store, the cache's slots from the plan (ik2_model.cpp:33) | done |
| Several chats in a step | `par_step` | `decode` with several rows (`hosted_par`, ik2_model.cpp:93) | done |
| Saved conversations | `SAGUARO_IK2_SLOT_DIR` | the host's `--session-dir`: a `host` folder beside the old engine's, its files never read by the other | done |
| Drafting (`--drafting`, `--draft`) | `spec_step`, `fast_block`, ik2_draft.cu | the verify window (`hosted_window`, `decode` at width > 1) over the prompt lookup and the DSpark drafter; `--drafting on/auto` and `--draft` translate to the host's `draft` / `mtp_pack` (serve/families/ik2.py, ik2-joined-144), `--drafting off` stays the default; a pair serves the prompt lookup only | done - unit 2, translated since ik2-joined-144 |
| K/V formats | f16, fp8 (and q4 through the engine) | f16, fp8 only; q4 refused (kv_value_bytes, ik2_spec.hpp:112) | a later unit |
| K/V streaming | `--kv-streaming on` | the host slides its own K/V window: `kv_global` is `Tier::both` (ik2_spec.hpp's `window_cells`), the store keeps the newest cells on the card and the older ones in the pinned host tier, the engine reads them through its staging pair (`stage_visit`, ik2_main.cu); translated as a HOST_WAY note (serve/families/ik2.py), the window is one card's (a pair and >2 cards refuse it by name); the engine's streaming ring is not run | done - ik2-kvstream-144 |
| The CPU lane | `--threads` (the engine's lane) | refused - the host's path has no CPU lane | unit 4 |
| Expert pairs, four cards | the engine's pair path | refused (>2 cards) | unit 6 |
| Pictures | GENI + the vision tower | the host's picture input: the family's tower (`ik2::Ik2Tower`, models/ik2/ik2_tower.hpp) drives vision-glm over the config's mmproj behind the `vision::Tower` seat; the server sizes every picture to the tower's grid and budget (serve/families/ik2_vision.py) and the rows are seated at the prompt's image tokens (`Row::pics`, ik2_host.hpp); a picture that does not fit ends that request alone | done - ik2-pictures-144 |
| Strata packs | the engine reads them | refused by the pack's magic (read_geometry, ik2_spec.hpp:58) | unit 7 |
| Cards not numbered from 0 | the engine's own `--peer-device` | refused: the engine numbers its cards from 0 (ik2_spec.hpp:133) - use CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES | none |
| Mac (Metal) | saguaro-ik2-metal (src/ik2/metal) | not there yet; the Mac keeps saguaro-ik2 | unit 8 |

## What the host lacks for this model

- **RAM for experts in the plan.** `host_bytes` carries it only when the card's size is known and too small; the
  Placement field being added for the shared tier replaces that rule.
- **Free at unload.** The engine's allocations live as long as its process. The host runs one model a process today, so
  nothing breaks; a host that swaps models inside a process would need a teardown.
- **Logits on the card.** A single row's logits still pass through host memory, one copy each way a token; a shared
  step copies them on the card. A cost to measure, not a missing feature of the host.
- **Placement figures.** `work_bytes` lists the engine's work buffers one by one, `offload_bytes` the fetch stage, the
  cache's tables and the 1 GiB the engine leaves free, `pinned_bytes` the pinned staging. They are a second copy of
  the engine's sizes: the first card run must compare them with the memory used.
- **A failed call.** An exception in the engine ends that call with its words and refuses every later one
  (src/ik2/ik2_hosted_call.hpp): what the engine's tables hold then is not known. The process must be started again.

## The units, where each stands

Each is at most about 2,000 moved lines and builds alone.

1. Card check of what is here: one card, then the pair; fix what it finds; logits written to the card directly.
   **Not done** - no card in any of these worktrees; the ordered list below is its plan, and its figures are the
   plan's, not measured.
2. Drafting. `decode` with width > 1 over `fast_block(kLogits)`. The host takes a window back by sending a position
   inside it, so the engine must undo the convs then (`block_rollback`). The records it needs (`rec_old`, `rec_x`, about
   14 MiB a chat, and the window's position) become a state part, as NemoChonk keeps its window: they must follow the
   chat through a park or a save. Prompt lookup first (the host's own), then ik2_draft.cu as `spec::ModelDrafter`.
   **Done** (REPORT-ik2-draft-144, commits c00d894616 / be0c63f79f / ab82f2f6d4). ik2-joined-144 added what reading the
   four jobs together found: the window runs through the token path where the block path does not run (drive ON), and
   every call path rolls a conversation's convs back through its last window's records and clears the window after
   itself (`window_open`, `hosted_rollback`; the family's `run` reads and clears `draft_meta`) - a width-1 step
   between two windows (the drafter silent, a row near its end, DSpark's context taken over by another chat) no longer
   reads the rejected tail's conv history.
3. The pool gives way to chats instead of the state reserved at full context: planned below.
   **Done** (REPORT-ik2-give-144: `hosted_give` / `hosted_take`, `SAGUARO_IK2_HOST_GIVE`) - and its RAM half landed
   with the drive (REPORT-ik2-drive-144: `hosted_give_ram`, `SAGUARO_IK2_HOST_DRIVE`, the miss re-reading the pack
   file so a given page is never read).
4. A shared step with experts in RAM: **done, on by default** (SAGUARO_IK2_HOST_JOIN; two chats on a T4 20.7 tok/s each, one after another 17.1). The CPU lane: **not done** (with experts in
   RAM the rows run one after another).
5. K/V streaming: the `kv_global` part as `Tier::both`, the engine's reads of host rows by `split`.
   **Done** (REPORT-ik2-kvstream-144, commits 32db364a46 / 3238f8d7df / c79027ae9c / 8f8f1d84d7): the family's
   `kv_global` is `Tier::both` with `cfg.kv_window > 0` on one card (ik2_spec.hpp's `window_cells`, the plan books
   the window's cells and the staging pair once); the store slides it (runtime/conv's `StoreConfig::window_cells`);
   `visit_states` places a windowed visit - the host tier's rows ride with it (`hk` / `hv`), the card's pointer sits
   `split` rows before its run (ik2_state.cpp); the engine reads them through its prompt staging pair
   (`stage_visit` / `stage_write_back`, ik2_main.cu - the engine's own `--kv-streaming` ring is never run here, the
   load passes it "off"); the serve side translates `--kv-streaming` as a HOST_WAY note, the window is one card's
   (serve/families/ik2.py).  The window's reads, the verify window and park / restore / checkpoint with cells in RAM:
   ik2_store_test's windowed round-trip.
6. Expert pairs and four cards. **Not done.**
7. Pictures through the host's picture input; Strata packs. **Pictures done** (REPORT-ik2-pictures-144: the tower
   behind `vision::Tower` with its loan booked - `kVisionLoan`, 1290 MiB, the T4 measurement docs/INKLING2.md keeps -
   the rows seated at the prompt's image tokens through `Row::pics`, the family's tower driving vision-glm over the
   mmproj, and the server sizing every picture to the tower's grid and budget so the tower's own preprocessor rules
   are a no-op on what it receives; serve/families/ik2_vision.py). **Strata packs: not done.**
8. Metal: src/ik2/metal behind the same `ik2_host.hpp` calls. **Not done.**
9. serve/families/ik2.py is in (unit 9, commits a5140668a1 / 2aad2d0096 / 805d73f3f0 - its REPORT-ik2-server-144.md
   was never committed, so this file and those commits are its record): a saguaro-ik2 config translates to the host
   behind `SAGUARO_IK2_HOST=1`, and setup builds the family into saguaro-model. ik2-joined-144 added the drafting
   translation (`--drafting on/auto`, `--draft` -> the host's `draft` / `mtp_pack`; `--spec` refused by name; the old
   program's default, `--drafting off`, stays the default). **Left**: the card tests (the list below), then flipping
   `HOST_DEFAULT`; then `main`'s serve half is deleted.

## The card tests, in order (one T4 first)

The verify window's kernels exist on Turing and newer (the sm_70-class refusal, ik2_main.cu:12836, does not fire on a
T4), so one T4 runs first and the pair after. Every step's answers are compared with the no-switch run's: the host
verifies every token, so a switch or a drafter can only change speed - a flip is a finding, not noise. Built from
REPORT-ik2-give-144.md, REPORT-ik2-drive-144.md, REPORT-ik2-draft-144.md and unit 9's commits (its report was never
committed). No card has run in any of these worktrees.

Build (one T4, sm_75; the host path, the old program and the family's card tests):

    cmake -S . -B build-t4 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DSAGUARO_HOST_IK2=ON -DMAYA_BUILD_TESTS=ON
    cmake --build build-t4 -j6 --target saguaro-model saguaro-ik2 ik2_card_test ik2_kernels_test

1. **The family without the host** - the greedy baseline every later step is compared with (`ik2_card_test` prints
   "generated:" ids as saguaro-ik2 does):

       build-t4/ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @scratch/ik2-ids.txt --gen 64
       build-t4/ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @scratch/ik2-ids.txt --gen 64 --chats 2
       build-t4/ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @scratch/ik2-ids.txt --gen 64 --slots 4

   Pass: the three `generated:` lines; `--chats 2` gives several conversations alone and in shared steps the same ids;
   `--slots 4` (at most 4 expert cells in VRAM, the rest in RAM) answers the same.
2. **The engine's health on the card** (the old program, untouched by these units - its numbers before the host's):

       tools/ik2/t4_check.sh --gpus <T4 id> --build build-t4

   Pass: the check's own pass line.
3. **The host baseline, no switch** - the reference answers for steps 4-8:

       build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 --parallel 2 \
           --max-context 65536 --cells 2048 --serve

   Pass: the answers, whole; the load's placement figures against the plan's booked ones (this file's "Placement
   figures" is the first thing to compare here).
4. **The give-way** (`SAGUARO_IK2_HOST_GIVE`; the host's plan must size the cache below all experts for it to be
   booked - `gives_way()`, host_main.cpp:535). Grow one chat from 2K to 64K tokens beside a short one, end it, go
   idle, three times, then the same run with the family's own check:

       SAGUARO_IK2_HOST_GIVE=1 build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 \
           --parallel 2 --max-context 65536 --cells 2048 --serve
       SAGUARO_IK2_HOST_GIVE=1 build-t4/ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @scratch/ik2-ids.txt \
           --gen 64 --max-context 8192 --slots <N below n_layer*E> --give 512

   Pass: the answers of step 3, free VRAM back at its first figure, no refusal; the load line ("SAGUARO_IK2_HOST_GIVE
   is on: ..."), `[host] card 0: mem.give ...`, `saguaro ik2 give: the expert tier gave ... GiB back`, and the free
   VRAM returning at each take; the card check's `generated:` equals step 1's and its "free now ... first figure ..."
   stand at one figure. Then speed: a short chat with the switch on against off, decode and read, and the share of
   picks found in VRAM.
5. **The drive** (`SAGUARO_IK2_HOST_DRIVE`; what the granted RAM does not hold is read from the pack file). This is
   also the first exercise of ik2-joined-144's window fallback: drive ON forces the cache path (g_off_want false,
   ik2_main.cu:13094), so every verify window runs through the token path:

       SAGUARO_IK2_HOST_DRIVE=1 build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 \
           --parallel 2 --max-context 65536 --cells 2048 --serve
       SAGUARO_IK2_HOST_DRIVE=1 build-t4/ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @scratch/ik2-ids.txt \
           --gen 64 --max-context 8192 --slots <N below n_layer*E> --ram-grant <M MiB below the experts' total>

   Pass: the answers of step 3, no refusal; the load line ("SAGUARO_IK2_HOST_DRIVE is on: ...") and the family's note
   ("N of M experts stay on the drive, read through the host"); the card check's `generated:` equals step 1's and the
   load names how many experts stayed on the drive.
6. **The RAM give-back under the drive** (`SAGUARO_HOST_GIVEWAY_TABLE=1` beside step 5's host run): grow a chat under
   RAM pressure - the `expert_ram_tier` source gives, the drive serves the given experts, and the quiet points read
   them back in again. Pass: the answers hold (the answers of step 3), and the give and the refill show in the host's
   report line.
7. **Drafting, the prompt lookup** (the host's own drafter, no second pack). Two configs, the same greedy request
   against each, and the answers must be byte-identical:

       scratch/ik2-draft-off.json:  {"engine": "model-host", "exe": "build-t4/saguaro-model", "family": "ik2",
           "pack": "<ik2 pack>", "devices": [<T4 id>], "draft": 0}
       scratch/ik2-draft-on.json:   the same with "draft": 7
       /opt/llm/saguaro/.venv/bin/python -m serve.server --config scratch/ik2-draft-on.json --port 18977
       curl -s localhost:18977/v1/chat/completions -H 'content-type: application/json' \
           -d '{"model":"ik2","messages":[{"role":"user","content":"Write a haiku about winter."}],"temperature":0,"max_tokens":64}'

   Pass: the same answer from both runs. Two chats at once (the same request twice in parallel; both answers come out
   whole - the window path's records are per conversation) - this is also where a width-1 step between two windows
   runs (a row near its end trims drafting for every row of that step, host_loop.cpp:1845-1847), so it exercises
   ik2-joined-144's rollback and window clear. A chat parked mid-answer (cancel one request mid-stream, then ask the
   same chat again; the session resumes from disk and the answer continues right - the records follow the chat through
   park and save). The engine's INFO line: `dspark=0` (the lookup is the host's own; the engine does not know it).
8. **Drafting, DSpark** (needs the DSpark drafter GGUF the engine's `--draft` reads): one more config key beside the
   lookup's - `scratch/ik2-dspark.json`: the lookup's "on" config with `"mtp_pack": "<dspark drafter gguf>"` added.
   Pass: the engine's INFO line `dspark=1`, `drafting=on`; the per-request draft line (`[host] slot N done (...):
   ... drafts X of Y accepted ...`, host_loop.cpp:2325, which tools/card_tests/draft_measure.py reads); the booked
   buffers land as booked (`draft_rec` about 14 MiB a chat in VRAM, `draft_meta` 16 bytes a chat in host memory).
   Where the pack does not fit the load leaves it out and says so in a NOTE line, and the answers are the same without
   drafting's speed.
9. **The pair** (unit 1's "then the pair"): step 3's run on two cards (`--devices 0,1`, layout tp2), then step 7's
   lookup config on the pair (a pair serves the prompt lookup only - no `mtp_pack` is named there, ik2_model.cpp:36-39).
   Pass: the load takes the pair, the answers come out whole and equal the single-card run's where the request is
   greedy (the layout changes where the math runs, not what it computes).
10. **The server unit** (`SAGUARO_IK2_HOST=1`; reconstructed from unit 9's commits - its report was never committed):
    the production-shape config (the installer's: `--model/--max-context/--gpus/--chunk/--threads/--drafting off`) with
    the switch on starts on the host, every translation named in `host_notes`, and the same greedy request as step 3's
    reference gives the same answers; the same config with `--drafting on` gives the host's command line `--draft 7`
    (serve/families/ik2.py's DRAFT_WIDTH), with `--draft <path>` gives `--mtp <path>`; a pair config goes as tp2 with
    one note; on a card below Pascal 6.1 the setup builds saguaro-ik2 alone (2aad2d0096). Pass: all of it.

    Then the two constants flip: `HOST_DEFAULT` in serve/families/ik2.py (one line), and only after it `main`'s serve
    half is deleted.
11. **Pictures** (ik2-pictures-144; needs the reader built and the mmproj file). Build vision-glm against the pinned
    llama.cpp with the Inkling 2 tower patched in, then run the same picture request through the host and through the
    old program and compare:

        python tools/vision/inkling2v_patch.py third_party/llama.cpp
        cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DLLAMA_DIR=third_party/llama.cpp -DMAYA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
        cmake --build build-vision -j6 --target maya-vision

    The config is the old program's own with the `"vision"` entry (docs/INKLING2.md's "To run it"); `SAGUARO_IK2_HOST=1`
    makes the server translate it through serve/families/ik2.py's `to_host` and start the host:

        SAGUARO_IK2_HOST=1 /opt/llm/saguaro/.venv/bin/python -m serve.server --config ik2-mini.json --port 18977
        curl -s localhost:18977/v1/chat/completions -H 'content-type: application/json' \
            -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":[
                   {"type":"text","text":"What is in this picture?"},
                   {"type":"image_url","image_url":{"url":"data:image/png;base64,<the picture>"}}]}],
                 "temperature":0,"max_tokens":64}'

    Pass: the answer names what is in the picture; the load's placement figures book the tower's loan (the plan's
    card demand counts `kVisionLoan`, 1290 MiB - D-031, host_plan.hpp:188; a card that cannot hold it is refused by
    name); the host's announcement carries `images=1` (caps, host_main.cpp:918). Then the same request without the
    switch (the old program, the reference) gives the same answer.
    Then traffic: `tools/card_tests/picture_beside.py --url http://127.0.0.1:18977` (its #35/#36/#37 checks - the
    picture beside other requests, the resume past a picture, the idle stop under load). A picture the tower refuses
    (a corrupt blob, an unreadable file) ends that request alone - the server says so and the conversation stays.

## Unit 3: experts give way to chats (plan)

**Done** (REPORT-ik2-give-144, branch saguaro/q1-ik2-give-144; the RAM half with REPORT-ik2-drive-144). The card test
below is step 4 of the ordered list above. The steps as planned:

**Gain.** On a card short of its experts, the state of every `--parallel` chat at the full context stands empty while the
chats are short. The bytes that can move: `host_keep` at the full context less `host_keep` at the load's cells. No
answer depends on it. Where every expert fits beside the full context nothing changes: that load has no RAM copies.

**What is in the way.** A pool is one `cudaMalloc` block on the offload path (`EC.pools_vmm` is off there), so a part of
it can not go back to the driver. The one-token graphs hold `OffCache` by value (`dc.n`, `dc.data`), and the kernels
hold the slots' owners on the card (`dc.owner`, `dc.loc`), not `EC.loc`.

**Steps.** Switch `SAGUARO_IK2_HOST_GIVE`: on since 1.4.4 (`0`: off). Each step builds alone.

**Measured** on a Tesla P40 (IQ3_XXS, two chats at once): every expert on the card at the start, 42 tok/s alone, 27 + 27 for two
short chats. Two chats of 73K and 49K tokens: the experts gave 4.7 GiB as the first grew, both answered from their own text and
wrote side by side at 17 + 17, none refused, and a short chat after them wrote at 35.

**The plan's half** (ik2-room-144, done). The engine's cache is sized with `keep_now`; the host's plan still booked the
whole must beside the cache at load, priced its slots at the average expert's bytes where the engine's pools stand in the
largest, and priced the read chunk's K/V at the full context for every chat - on the RX 9070 XT that left the plan at
9.21 GiB of cache where the old engine kept 11.44, and two chats on a P40 taking 2048-token chunks where the engine and
`--parallel 1` take 4096. With the give-way on, `cache_fit` sizes the cache at load past the must less the growth
transient (`card_demand` says it in `ModelDemand::device_transient_bytes`, carried by the plan's `DeviceLine`) and the
load's state - never below what the first chat's start needs without a give (`DevicePlace::cache_gives_at_load`);
`describe`'s one slot size stands in the largest expert's bytes rounded to 256, as the engine's one pool does; and
`auto_chunk` prices the K/V at the load's cells (`kv_hold_bytes`). `SAGUARO_IK2_HOST_GIVE=0` leaves all three as they
were. Where every expert fits the card the cache stands full either way - the figures change nothing there.

1. `Config` gets `keep_now` (the state at the load's cells) beside `keep`. The choice between "all in VRAM" and the offload
   path keeps using `keep`; only the offload path's cache is sized with `keep_now`.
2. The offload pools on `vmm::Range` (`pool_vmm_open`, 64 MiB units) under the switch, hosted only. One pool whose range does
   not open: the switch goes off for the load and the cache is sized with `keep`, before any expert is copied.
3. `hosted_give(bytes)`, a second kind of `HostedCall`, on the engine's thread, both streams idle and `g_ahead` finished:
   take whole units from the pools' ends, from the pool with the most slots over a layer's `E` first; new `n` = whole slots
   below the new end. For the slots past it: `dc.owner` read back, `dc.loc[key] = -1`, `owner = -1`. No copy back: an expert
   in VRAM is a copy of the RAM one. Then `dc.n`, `dc.ghost_win`, `hand %= n`, `EC.pools[p].n_active`, `EC.loc` from
   `dc.loc`, `hosted_drop` of every slot's graphs, `off_tables`, `Range::shrink`. Returns the bytes `mapped` fell by.
4. `hosted_take(bytes)`: `Range::commit` up to the pool's first size, the new slots free, the same refresh. They fill by misses.
5. The arithmetic (which pool, how many units, the new `n`, the floor) as a function without CUDA, tested on the CPU: never under
   `cache_min_slots`, whole units, the sum of gives and takes back to the first size, two pools of different slots.
6. `Ik2Model::give_way` and `take_back` call 3 and 4. The host rounds to slots (`CardBudget::make_room`), the units are larger: a
   request above zero gives one unit more, and the answer is what was really given. The plan needs no new field.
7. While the graphs are recorded again a chat's next token costs one recording: gives are few (64 MiB units).

**Card test.** Step 4 of the ordered list above (one T4, IQ3_XXS, `--parallel 2`: grow one chat from 2K to 64K tokens
beside a short one, end it, go idle, three times; the answers of the switch-off run, free VRAM back at its first
figure, no refusal - then speed).

## Measured (Tesla T4, 2026-12-28, UD-Q4_K_XL, greedy; `saguaro-ik2` = the old program)

| | host | `saguaro-ik2` |
|---|---|---|
| one card, 300 tokens, 32K context | 40-44 tok/s, first word 0.1-0.6 s | 42-43 tok/s, 0.7-0.8 s |
| ... with pictures and the DSpark drafter on | 38-41 tok/s | 36-42 tok/s |
| a pair (`--tp 2`), 131K | 70 tok/s, first word 0.1-0.5 s | 72 tok/s, 0.3-0.5 s |
| a pair, a 78K read, chunk 8192 (80K context) / 4096 (131K: what fits) | 58.2 / 63.4 s | 59.0 s |
| a pair, two chats at once (65K, `--parallel 2`) | 35 + 35 tok/s | not measured with `--parallel` (one after the other without) |
| a picture (shapes, colours, text) | right; the next turn 2.0 s | right; 1.7 s |
