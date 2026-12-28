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
| `spec_step`, `fast_block`, ik2_draft.cu (drafting) | not on the host path yet |
| `par_step` (several chats in a step) | the engine, called by `decode` with several rows (`hosted_par`) |
| experts in RAM behind a VRAM cache (one card) | the engine's dynamic offload path over runtime/experts' RAM store |
| the CPU lane, expert pairs, K/V streaming | not yet |
| pictures, Strata packs, src/ik2/metal | not yet |

## The conversation's state

Every state belongs to a layer visit (the looped core visits its layers several times), so `kv_cap` and the addresses
are per visit. Three parts a card, declared in models/ik2/ik2_spec.hpp:

- `kv_global`: the full-attention visits' K and V, per position. FP16 as today, or FP8 with `SAGUARO_IK2_KV=fp8`.
- `kv_ring`: the sliding visits' rings, `window + 2048` rows, fixed.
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
The state is reserved at the full context from the start; the pool does not give way yet (`give_way`, a later unit).

## Several chats

Rows of one token each go through one `par_step` pass where one card holds every expert, up to eight; more rows take
further passes. With experts in RAM, or on a pair, the rows run one after another: the answers are right, without the
gain. A full visit's rows are found at `position % cells`, so chats of different sizes share a pass at the largest.

## What is refused, by name

A verify window (drafting), pictures, a pair that cannot hold every expert, too little RAM for the experts, q4 K/V, cards
not numbered from 0, more than two cards, two cards without tensor parallelism, builds without CUDA or HIP.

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
| The chunk | `--chunk 1024/2048/8192` | fixed at 2048 (kChunk, ik2_spec.hpp:29); a config's other chunk runs at 2048, said at the start | none yet |
| Experts in RAM behind a VRAM cache | the engine's dynamic offload path | `HostExperts` over runtime/experts' RAM store, the cache's slots from the plan (ik2_model.cpp:33) | done |
| Several chats in a step | `par_step` | `decode` with several rows (`hosted_par`, ik2_model.cpp:93) | done |
| Saved conversations | `SAGUARO_IK2_SLOT_DIR` | the host's `--session-dir`: a `host` folder beside the old engine's, its files never read by the other | done |
| Drafting (`--drafting`, `--draft`) | `spec_step`, `fast_block`, ik2_draft.cu | refused by name | unit 2 |
| K/V formats | f16, fp8 (and q4 through the engine) | f16, fp8 only; q4 refused (kv_value_bytes, ik2_spec.hpp:112) | a later unit |
| K/V streaming | `--kv-streaming on` | refused | unit 5 |
| The CPU lane | `--threads` (the engine's lane) | refused - the host's path has no CPU lane | unit 4 |
| Expert pairs, four cards | the engine's pair path | refused (>2 cards) | unit 6 |
| Pictures | GENI + the vision tower | refused | unit 7 |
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

## Units left

Each is at most about 2,000 moved lines and builds alone.

1. Card check of what is here: one card, then the pair; fix what it finds; logits written to the card directly.
2. Drafting. `decode` with width > 1 over `fast_block(kLogits)`. The host takes a window back by sending a position
   inside it, so the engine must undo the convs then (`block_rollback`). The records it needs (`rec_old`, `rec_x`, about
   14 MiB a chat, and the window's position) become a state part, as NemoChonk keeps its window: they must follow the
   chat through a park or a save. Prompt lookup first (the host's own), then ik2_draft.cu as `spec::ModelDrafter`.
3. The pool gives way to chats instead of the state reserved at full context: planned below.
4. A shared step with experts in RAM (the offload plan over several rows); the CPU lane.
5. K/V streaming: the `kv_global` part as `Tier::both`, the engine's reads of host rows by `split`.
6. Expert pairs and four cards.
7. Pictures through the host's picture input; Strata packs.
8. Metal: src/ik2/metal behind the same `ik2_host.hpp` calls.
9. serve/families/ik2.py is in (unit 9, REPORT-ik2-server-144.md): a saguaro-ik2 config translates to the host behind
   `SAGUARO_IK2_HOST=1`, and setup builds the family into saguaro-model.  Left: the card tests (unit 1), then flipping
   `HOST_DEFAULT`; then `main`'s serve half is deleted.

## Unit 3: experts give way to chats (plan)

**Gain.** On a card short of its experts, the state of every `--parallel` chat at the full context stands empty while the
chats are short. The bytes that can move: `host_keep` at the full context less `host_keep` at the load's cells. No
answer depends on it. Where every expert fits beside the full context nothing changes: that load has no RAM copies.

**What is in the way.** A pool is one `cudaMalloc` block on the offload path (`EC.pools_vmm` is off there), so a part of
it can not go back to the driver. The one-token graphs hold `OffCache` by value (`dc.n`, `dc.data`), and the kernels
hold the slots' owners on the card (`dc.owner`, `dc.loc`), not `EC.loc`.

**Steps.** Switch `SAGUARO_IK2_HOST_GIVE=1`, off. Each step builds alone.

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

**Card test.** One T4, IQ3_XXS, `--parallel 2`: grow one chat from 2K to 64K tokens beside a short one, end it, go idle, three
times. Pass: the answers of the switch-off run, free VRAM back at its first figure, no refusal. Then speed: a short chat with
the switch on against off, decode and read, and the share of picks found in VRAM.
