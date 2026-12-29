# tools/gate

## What the gates run today (PLAN-gate-families-145 step 1's table)

The release gate's steps (`tools/release_gate.py`, per host, in order) and the card gates (`tools/gate/*.py`,
the manager runs them on the cards).  "Config" is what each step loads the model from; "family" is the engine
family that results (`tools/maya_quants.py`'s `family_of`).  The last column is what the step would miss - the
table the families step (below) was planned against.

### The release gate's steps (tools/release_gate.py)

| step | what it runs | config | family | what would be missed |
|---|---|---|---|---|
| update | the stock install/update: clone when missing, fetch, checkout, `./saguaro.sh --yes --no-start` | none | none | nothing - no model is loaded |
| stock-start | a FRESH `./saguaro.sh --config $CFG --port <gate port>`, one 4-token chat, stop; on a second-card host also a `"gpu": [1]` copy (`_step_stock_start`, release_gate.py:1476) | the install's own run config: `--config`, else its most recently used `saguaro-*.json` (`_config_pick`, release_gate.py:1344) | whatever that config is - ONE family per host: the beta install's model | every other family on the host; the chat is a 4-token "ping" - no shape below it |
| build-log | the build/setup logs scanned for stop ([X]) / error lines | none | none | nothing - no model is loaded |
| report | `./saguaro.sh --report` writes saguaro-report.txt | none | none | nothing - no model is loaded |
| prod-configs | `tools/check_production_configs.py --install`: read-only, production configs against the tuning table | the production install's configs (read, never run) | all of them audited, none run | nothing runs - it is an audit |
| served-smoke | `tools/qwen4/served_smoke.py`: answer / stream / thinking / tool / parallel / drafting | the install's own run config, copied with only its port, log and saved conversations moved | the install's config's | every other family; no first-24K-read, no chat-beside-a-read, no restart shape |
| monitor | `./saguaro.sh monitor --once` against the install's own server (started with the stock start when none is up) | the install's own config | the install's config's | as served-smoke |
| page | `tools/page_check.py`: the web app headless against the install's own server | the install's own config | the install's config's | as served-smoke |
| restart-saves | `tools/qwen4/vision_smoke.py --saves`: a picture conversation, the server restarted, the follow-up read back from disk | the install's own config | the install's config's - and the tool is Qwen4/vision-shaped (its picture items need the config's vision entry) | the restart-with-read-back shape exists ONLY here: one config, one family, no host-default family filter |
| long-answer | `tools/qwen4/long_answer_check.py`: one 6000-token thinking answer, the watchdog's lines scanned | the install's own config, derived copy | the install's config's | every other family |
| long-ctx | `tools/qwen4/long_ctx_check.py` per production engine: a conversation grown to 200K, restarted and restored (the needle), then two >=128K at once | `engine_plan` (tools/config_names.py:188): the most recently used config per production family | qfn, deepseek, glm ONLY (`PRODUCTION_ENGINES`, config_names.py:155) | Ling/ik2/hy4/mm3/glimmer/mistral5 on the host get no long-context or restore shape at all; the restore shape runs at 200K on those three, not at chat scale on the host-default families |
| ram-growth | `tools/ram_growth.py run`: 300 short answers, the engine's RAM ledger judged | the install's own server/config (started like monitor) | the install's config's | every other family; Mac/win print NOT-RUN (no /proc) |
| small-ram | `tools/gate/small_ram.py` per model: (a) a fresh start whose first request is a 20K+ read; (b) a RAM-capped start, three shorts, a long read, a follow-up; (c) a short chat 2 s and 20 s into a long read; (d) the stock config unchanged | the install's own model list: every config it serves (`list_configs`) plus the tree's Inkling reference configs (`configs/Inkling-2-Mini-UD-Q4_K_XL*.json`), deduped by model path; a model file not on the host is SKIPped with a line | every installed family - no host-default filter | the restart-with-cached-tokens shape (no scenario has it); two chats beside a read (one chat, two turns); the family dimension - a family not installed on the beta (Ling on a host whose beta carries Qwen4) never runs, and nothing follows a family's DEFAULT_HOST flip |
| load | `--load` only: `tools/parity_load.py --steady-s <n>` (SKIP - the tree has no such tool) | none named | none | n/a |
| soak | rc tags by default: the install's own server, then `tools/qwen4/ckpt_reuse_bench.py` in a loop - slots+2 conversations at once, 12K system prompts, 8 turns | the install's own config | the install's config's | every other family |

Around every model step the gate claims the cards, stops production and ALWAYS restores it, takes the card
hold (`tools/card_hold.py`, `_card_hold_block` release_gate.py:782) and waits for production's in-flight
answers (`MODEL_STEPS`, release_gate.py:289).

### The card gates (tools/gate/*.py - not the release gate; the manager runs them on the cards)

| tool | what it runs | config | family |
|---|---|---|---|
| run.py | the one entry for every card gate (`--gate GS/G0-G4`): the clean-build/stamp checks, the config checks, the card claim, the clock lock - then the named gate | `--config` (required, caller-named) | the config's |
| g0.py | G0 build-identical: two builds' `.text/.rodata/.nv_fatbin` sections and kernel list equal | none run (binaries compared) | n/a |
| g1.py | G1 greedy-identical: a fixed greedy prompt set (short, 32K, 120K, picture) answered repeatedly, tokens identical | caller-named | qfn (Qwen4 on CUDA today) |
| g2.py | G2 KL: one KL runner over any family, the base-vs-base floor in the same session, KL <= 1.5x the floor | caller-named | caller-named (ds4's script among them) |
| g3.py | G3 speed: clock-locked interleaved A/B, the candidate no slower than the baseline beyond same-build noise | caller-named | the config's |
| g4.py | G4 behaviour: the behaviour scripts (pause, save-restore, end marker, elastic start, ...), each a step with its rule tag | caller-named | the config's |
| cards.py | the one "wait for the cards to empty" (a helper, no model) | - | - |
| hold_unloaded.py | the hold-unloaded mechanism (a helper, no model) | - | - |
| small_ram.py | the release gate's small-ram step (the table's row above) | per model, the install's list | every installed family |

### What the faults of 12-28/12-29 would have missed

Found by hand, on the families where they live (Ling on the model host - DEFAULT_HOST since 1.4.4,
serve/families/ling.py:25; Inkling and the others follow): a first question of 24K tokens, two chats beside
a long read, a chat back after a restart, a RAM cap.  Today's gate: the first-long-read and the RAM-cap shapes
exist (small-ram a/b) but only on the models the beta install carries, and no step knows a family's
host-default constant; the chat-beside-a-read shape is one chat, not two, and again only on installed models;
the restart-with-cached-tokens shape exists only inside restart-saves (one Qwen4-shaped config) and long-ctx
(qfn/ds4/glm at 200K) - never per host-default family at chat scale.  The families step (below) is the gate's
answer: per installed model of a host-default family (or a `--families`-named one), the shapes on fresh starts
the step stops again.

## --hold-unloaded URL,MODEL,KEYFILE (PLAN-bench-hold-unloaded)

A fronting llama-swap can reload the model mid-measurement - a client request two minutes into a Q6_K A/B
reloaded production Qwen4 on mangonel 12-20 and every run then failed on "1.75 GiB free" - so the gate's
measuring runs (the plan names the G3 and p3_exit paths) take the optional `--hold-unloaded URL,MODEL,KEYFILE`:
before the measurement the gate takes the card hold (PLAN card-hold, `tools/card_hold.py`: while it lasts every
production start on the box refuses at once - llama-swap's load fails in a second instead of filling the cards;
the measurement's own servers pass it, its token rides in their environment; it ends with the gate's process)
and POSTs `URL/api/models/unload/MODEL`. There is no watcher any more (unloading again and again was never a
hold): at the end one read of `URL/running` - the model there (a production older than the card hold) is logged
with its time, unloaded, and the run is marked `"disturbed"` in the result JSON (`hold_unloaded`: the spec's
keyfile path, the flag, the events) so the verdict can drop or flag it; nothing is reloaded - the caller does
that. The API key is read from
KEYFILE and sent as the `x-api-key` header from the file - never on a command line, never in a URL, never in a
log line or the result JSON; a malformed spec or an unreadable keyfile refuses before any measurement. The
mechanism is `tools/gate/hold_unloaded.py` (pinned by `tools/gate/test_hold_unloaded.py` against a fake HTTP
server - no card, no real llama-swap), and `tools/p3_exit.py --hold-unloaded` rides it on its g3 check.