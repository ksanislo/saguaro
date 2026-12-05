# FEATURES.md — every feature built, per engine

Back to the [README](../README.md). The [new-model checklist](NEW-MODEL-CHECKLIST.md) compares a new model or engine
path against this table, row by row: it is the complete list of what this repo has built, so a new engine never has to
re-derive a feature that already exists somewhere.

**Sources.** `git log --no-merges` over the whole history (plus the merges' subjects — the `pr/` topic branches name
features), [CHANGELOG.md](../CHANGELOG.md) (the Saguaro 1.2.x/1.3.0 sections and the upstream Project Maya / Strata
history below them), [SETTINGS.md](SETTINGS.md) (every switch names a feature), the engines' own docs
([METAL.md](METAL.md), [LING.md](LING.md), [HY4-FLASH.md](HY4-FLASH.md), [INKLING2.md](INKLING2.md),
[INKLING2-MINI.md](INKLING2-MINI.md), [AMD_SAGUARO.md](AMD_SAGUARO.md), [SPEEDS.md](SPEEDS.md)), and the fit code
(`tools/qfn_fit.py`, `saguaro.py`'s `write_config_qfn`). docs/PERF-LEDGER.md does not exist in this tree.

**Notation.** A cell is `yes` / `partial` (what is missing) / `no` / `n/a` (why) / `?` (unsure — listed at the end).
Every `yes` cites a commit (short hash) or a CHANGELOG version/section. Rows tagged **[contract]** are user-visible
behaviour every engine should have — the product contract; rows tagged **[model]** are model-specific (why is given).
Backends: CUDA (NVIDIA), HIP (AMD), plus the per-arch tiers (Turing sm_75, Volta sm_70, Pascal sm_60/61) and Metal (Mac).

**Engines (columns).** QFN (Qwen3.8-Flash-Next, `engines/qfn` compiled path), Qwen4 (the q36 runtime driver,
`engines/qfn/src/qwen35`), GLM (`saguaro-glm`, `src/core`), DeepSeek (`saguaro-ds4`, `src/ds4`), MiniMax
(`saguaro-mm3`, `src/mm3`), Hy4 (`saguaro-hy4`, `src/hy4`), Inkling (`saguaro-ik2`, `src/ik2`), Ling
(`saguaro-ling`, `src/ling`) — and the Metal (Mac) builds of each where they exist, in their own table below.

## QFN — the reference engine

QFN is Qwen3.8-Flash-Next on `saguaro-qfn` (the tree in `engines/qfn`, imported wholesale from Strata at `4f780fe71`,
2026-11-19; everything after that is built on top of it here). It is served by the batch-protocol driver
`serve/qfn_engine.py` — GENERATED from `engines/qfn/serve/server.py` by `tools/saguaro/extract_qfn_engine.py`, so a
driver feature is fixed in `engines/qfn/serve/server.py` and extracted again, never by hand in the generated file.
Settings sit in three places: the engine's args (the config's `"args"`), the engine's `SAGUARO_*` env (the config's
`"env"`) and the server's config keys. The full switch tables are in [SETTINGS.md's QFN section](SETTINGS.md#qwen38-flash-next-saguaro-qfn);
this section is the feature list — every feature, switch and behaviour, how it works in one line and where it came from.

> **Sources note.** The plan names the live config `/opt/llm/saguaro/configs/Qwen3.8-Flash-Next-UD-Q4_K_XL.json`; it
> lives outside this worktree and could not be read. Its tuning is mirrored in-tree by `tools/qfn_fit.py`
> (`T4_ENV`, `T4_ONLY_ENV`, `GENERIC_ENV`, `PASCAL_ENV`, `SPLIT_ENV`, `TOPOLOGY_ENV` — "the live configs' T4 tuning
> env", `tools/qfn_fit.py:85-134`) and `saguaro.py`'s `write_config_qfn` (`saguaro.py:9313`). Every arg/env key those
> write is covered below. Features that arrived with the Strata import carry the import commit plus the file where
> they live.

### Prompt reads

- **Batched prompt reads, auto chunk sizing** — `--prefill CHUNK|auto`: the largest chunk up to 8192 whose buffers the
  expert cache can lend (`auto:16384` / `auto:32768` / `SAGUARO_PREFILL_AUTO_MAX` allow bigger) — SETTINGS.md args;
  `engines/qfn/src/program/`.
- **Equal chunks, no short tail** — `SAGUARO_QFN_EVEN_CHUNKS` (on): a prompt longer than one chunk reads in n equal
  chunks (256-token tile) instead of full chunks + a short last one; a last chunk below 1024 tokens moves only its own
  routed experts — PF1, `3be55513a`, `prefill_plan.hpp` (+ `prefill_plan_test`, `796c742a6`).
- **Read heartbeat (RHB)** — `rid= stage= done= new= reused= pass= ms=`, at most one line per ~1 s per reading
  request, from host points — `8477e8189` (engine, `read_progress.hpp`); the driver parses it into `read_live`
  (solo + per slot) `a07c6ed53`; `/metrics` carries each reading chat's state every second `2982523b4`.
- **Read progress per request, in real terms** — every read line carries the read's own tokens and ms `4d9e61a2a`;
  the figure is one per reading request, shared by every host point of a split read `2683276b2` + `6e54f3afa` (U5b,
  `read_progress_test` `7c98aac0e`).
- **Reads beside decoding slots (slot admit)** — `SAGUARO_SLOT_ADMIT`: an admission's prompt reads into its slot
  beside the decoding slots (`slot_admit=1`; the slot drafter's stream takes the highest priority so reads never
  delay the drafts); `_MULTI` runs more than one queued read at once, `_CHUNK` lends at most N tokens (the T4 setups
  run 4096) — SETTINGS.md; the admission takes the deepest source the solo path would take `d300182f6` (P125v), the
  admitted line says what was reused and from where `91f4ee06e`, `INFO slot_keepread=1` rides with it `d442f0169`.
- **Read yield (give way to a waiting text request)** — `SAGUARO_READ_YIELD` (needs `_MULTI`): beside-reads go in
  `_CHUNK`-token pieces (2048), the one with the least left first (starve guard `_STARVE_S`, 20), and at a piece
  boundary give way to a waiting text request, held in their slots with the loan kept — SETTINGS.md; the beside-read
  breakdown line `9ee21f8ca`.
- **Batched SSD reads** — `SAGUARO_BATCH_READS`: one batch carries the experts several queued prompt reads all want
  (≤ `_MAX` segments per read, default 4, kept 2..16); `_FAST` (512) treats a short read as urgent;
  `_DECODE_WINDOWS` (2): while slots decode beside the reads, decoding takes turns for N windows between read
  boundaries (`_DECODE_SHARE` 0.3, bounded by `_DECODE_MAX_MS` / `_DRAIN_MS`) — SETTINGS.md.
- **Fast lane** — `SAGUARO_FAST_LANE` (needs `SAGUARO_PIPED_MTP`): a read of at most `_FAST_LANE_MAX` (96) tokens
  runs through its group's windows as all-kept rows, so a short request decodes from the next window; the limit is
  context-aware past the max (rows × measured lane ms/row under the prompt's share) `339c7d360` — SETTINGS.md.
- **Pipelined MTP across slots** — `SAGUARO_PIPED_MTP`: a group's window carries each live slot's token plus its MTP
  drafts while at most `_MAX` (2, 0: never) conversations decode; `_DRAFTS` per slot and window — SETTINGS.md.
- **Layer pause** — `SAGUARO_LAYER_PAUSE` (on): a prompt read a priority cut (or a cancel) catches mid-chunk finishes
  the current LAYER, keeps that chunk's residual rows with the conversation and ends as a cut read; the next request
  of the same prompt goes on at the saved layer — P125j `56755db44` (+ `layer_pause_test.cpp`), armed ONLY at the
  read that captures it `500517c39`; covers `--batch` and the concurrent reader thread since P125m `b1eb4ed3f`; a
  read resumed inside its newest paused chunk runs that chunk's layers from the saved point `3e9d81676` (P125x).
- **A stopped read keeps what it read** — a cut/cancelled batch read keeps its deepest state live and the engine goes
  on — G10 `b6c8946d1`, the driver books a kept batch read `978917f01`, a mid-run cancel restores its deepest
  checkpoint before keeping `870dc9960`, refused checkpoints return to the pool `537552230`, the queued-phase keep
  wait and spill ride on `slot_keepread` `e65493d88`; a parked paused read survives every release — P125x
  `a6dd3a7ec`, a refused park of a paused read moves the pause rows into the image `acad11587`.
- **Read-prefix keep** — `SAGUARO_KV_PREFIX_KEEP`: a read keeps each QSA layer's staged K/V prefix on the card and
  copies only what is new — `e0003152b`.
- **Staging loan** — laid out for the conversation's reach plus a quarter's headroom so a growing chat does not
  re-lend `06589cc4d`; coverage asked of the conversation being read `d72f04e32` (P124q); a queued run sizes its one
  shared loan from the largest elastic need `6a724e108`.
- **A refused read fails its request, not the engine** — `e5946d15a` (P124q, with the drain-before-answer blocker
  `c20741fd0`), a refused SOLO read too `962de83cc`, a RAM-refused read returns instead of livelocking `aeb80e5cd`
  (P125t, test `e0c7193c0`); the refusal texts are named constants `d4a3a54bc`, pinned `e8c0f3244`.
- **Verify timeout (#267) ends the request, not the engine** — a drained timeout ends the request `652b1cd63`
  (P124x rule d); the escalation names which side stalled `8b08f1c51` (P124s), `d84913f32`.
- **Turbo, live and per request** — a request carries `turbo {"drop": N, "skip": tier}`: drop keeps a row's 10-N
  heaviest picks renormalised as the router does `08d672eda`; a dropped pick costs nothing `001448168`; skip=ram live
  (a pick not resident in VRAM) `34bea2c04`, skip=ssd by the RAM tier's own fact `99cbd9f79`; skip keeps the
  residency learning (a per-card skip_usage table) `7cfb2cd32`; one counter line per request `96b818b84`; the wire
  values fixed `2519feb13`, `c7967c42c`, `443af911f`, `f467a5848`, `b559abcdd`; per-request Turbo end to end
  `d79062341`, its routing fix in the generated source `936183783`, slot stages carry it `c03451d13`.
- **CPU lane / PCIe share** — `--pcie-frac` (the share of the RAM-tier experts computed by the GPU over PCIe; a lone
  GPU refines it in its first decode windows), `--pool-workers` / `--pool-cores` / `--pool-affinity`, `--host-core`,
  `--aux-cpus` — SETTINGS.md; Pascal takes the CPU prefill share up to 3072-token chunks by default `dd590ad4f`.
- **MMQ int8 prompt kernels** — `SAGUARO_MMQ_KQ`: the K-quant experts' prompt products through llama.cpp's MMQ int8
  kernels instead of the FP16 dequant path (the `strata_kq` library beside the engine; other rounding — changes the
  answers), `_LAYERS` picks layers; `_DIRECT` reads the resident experts in place in their cache slots (bitwise the
  same as gathering; `2`: the guard layout A/B); `_KTAIL` skips a row's padded zero tail; `_SWIGLU_Q8` fuses SwiGLU
  into the down product's q8_1 quantize (changes the answers) — SETTINGS.md; the HIP parity test `1bc41fa7f`.
- **Short reads** — `SAGUARO_SHORT_READS`: a layer split's stages take the idle CPU pool too, for staged chunks of at
  most 3072 tokens, while no slot decodes — SETTINGS.md.
- **NUMA placement of the read path** — `SAGUARO_NUMA_PLACE` (the experts' RAM copies and the prompt buffers on the
  GPU's NUMA node; `bind` also pins the reading threads), `SAGUARO_NUMA_POOL` (the CPU pool's workers split across
  nodes, tried where there are 2+) — SETTINGS.md; `TOPOLOGY_ENV` in `tools/qfn_fit.py`.

### Decode and drafting

- **Batch slots** — `--batch N` / `--slots N`: up to N requests decode together, each slot a full session on its own;
  `--batch-mtp`: each slot also verifies one MTP proposal per window; `--batch-groups G`: the slots in G groups
  pipelined through the split's GPUs — SETTINGS.md; the server writes `"parallel"` as `--batch`; above 8 the
  eight-row windows carry more with `--batch-mtp`; the verify batch is bounded by what its slots have actually backed
  `ae4391f3e` (P124w, `batch_rows_test` `98f8c6094`).
- **MTP drafting** — `--mtp DIR`, `--spec N` (3 on the T4 configs), `--spec-min-p` (0.5-0.7 written), `--mtp-max-t`;
  prompt-lookup drafts (`--suffix-draft`) grow the window — SETTINGS.md; a GGUF that carries an in-file NextN block
  runs it as the drafter `db2e65562` (CYBER-FROST blk.48); `INFO mtp=` so the Monitor shows MTP drafting `65f5d8134`;
  the config's `"drafting"` key: `auto` / `mtp` / `dflash2` / `off`, an unappliable choice starts the MTP and leaves
  the reason in `/metrics` (`drafting_note`) — SETTINGS.md config keys.
- **Decode CUDA graphs** — the token/verify windows replay as captured graphs (TokenGraph); a stale graph re-captures
  instead of ending the engine `0378df758` (P125z2 FIX-FIRST 6); a deferred (or last) batch window recaptures its
  commit graph when another window's host grow dropped it `5682969af`.
- **Batch stats** — QFN under `--batch` reports its per-window VRAM hit etc. `0ba83823b` (+ `serve/test_batch_stats.py`);
  the `"batch_telemetry"` config key / `SAGUARO_BATCH_TELEMETRY` prints the engine's per-window batch telemetry.

### Memory and K/V

- **Expert cache, adaptive** — `--expert-cache N|auto` (the free VRAM less the reserve), `--expert-profile FILE`
  pre-loads the VRAM tier in the profile's order (tools/make_profile.py), `--expert-profile-save` saves what the
  adaptive tier learned at QUIT / every 10 min — SETTINGS.md; a loan lands the adaptive round's pending swaps first
  `1b7b183ea` (#879); `SAGUARO_XCACHE_VERIFY` checks resident experts against their source blobs `518498679`.
- **VramLive / elastic VRAM** — `--vram-elastic` + `--vram-segment-mib` (512): the expert cache in segments, so
  `POST /v1/vram` gives VRAM to other programs between requests and takes it back — SETTINGS.md; the live beat
  publishes it `b17004235`, stopped before teardown `86ebd9c0d`.
- **K/V formats** — `--kv fp16|int8|q4_0|k8v4`: int8 half the VRAM (the model card's own choice), k8v4 exact INT8 K
  plus rotated Q4_0 V, q4_0 both rotated 4-bit; any of them rounds the attention differently than fp16 — SETTINGS.md.
- **KV streaming** — `--kv-resident N` (the setup writes 32768): N cells of each attention layer in VRAM (min 20480),
  the whole K/V in pinned RAM, the freed VRAM to expert slots — SETTINGS.md; the host copy grows with use, not
  `--max-context` `747fe1908` (P124e), the batch slots' and drafters' too `b910fa1ab`; a grow makes room BEFORE it
  pins `4a18bdbd4`; the growth sizing is a unit-tested helper `ee8e3dc89` (`kv_host_growth.hpp`); a grow's line
  carries the milliseconds `9d452f5c4`.
- **Elastic VRAM pools (solo session)** — `SAGUARO_KV_VRAM_ELASTIC` (on): the solo session's VRAM pools and pooled
  keys grow with its context (`session_vram_fit`) instead of being carved for `--max-context` at load — `d47ab4634`;
  one fit grows and gives back both halves `6174c6abb`; the follow pools (page table, indexer's pooled keys, block
  scores) `f330df376`; entries made on map `d49bedb40`.
- **Elastic batch slots** — `SAGUARO_ELASTIC_SLOTS`: the slots' sessions hold their VRAM as growable pages filling
  with the conversation (budget `_MIB` 1024 MiB a card, steps `_STEP` 4096 cells) instead of carving every slot's
  whole `--max-context` at load; `_GIVE`: the expert cache gives the slots room from below its prompt loan and takes
  it back; `_IDLE` (+ `_IDLE_S` 120, the T4 setups run 300): a slot idle that long parks its conversation and hands
  its VRAM back (`BIDLE`) — SETTINGS.md.
- **VMM growth everywhere** — every growth-time VRAM allocation takes room from the expert cache BEFORE mapping
  `e758a5b07` (P124e r7); the give path runs on the file expert tier too `ec68da4a8`; a mapping failure names the
  driver call that refused `a83743418`; the cache giving its chunks back says so `374bac012`; the four elastic grow
  paths hand taken chunks over `7c42be546` (a double-release fixed `fec15b0cc`); tests `vmm_grow_test` `f8f6ff2c0`,
  its give-way order for each growth allocation pinned `0434ba69d`.
- **Resident budget rules** — the resident tier keeps a real margin beside it `624f95f58` (P124x rule a,
  `resident_policy.hpp`); the expert cache sizes against the engine's own paging floor `1c190a03a` (rule b,
  `vram_policy.hpp`; knob `SAGUARO_VRAM_RESERVE_FLOOR` `29fed29e2`); swap in use voids the parks' own-RAM credit
  `c54ba610d` (rule c); the margin counts the K/V the host copies COMMIT, never the `--max-context` ceiling
  `1dc74054a`; the reserve stays at least 1024 MiB `bfa290a42`.
- **RAM pressure order** — under RAM pressure the expert RAM tier gives back its coldest experts BEFORE a parked
  conversation is dropped `ec66d35d8` (P125y); the give-way is measured against the HOST `1f81a2392`; the P124x swap
  bar reads MOVEMENT, not the level `74aeecd34`.
- **Free-RAM floor** — defaults to 16 GiB or an eighth of the host's RAM, whichever is less `63ca2b293`.
- **Partial pinning** — `SAGUARO_PARTIAL_PIN` caps the paced complement's registration `adec69b88`; automatic with
  the elastic K/V host copy `f8ab034eb`.
- **Pinned memory** — 2 MB large pages for the resident pool when the OS gives them (`SAGUARO_NO_LARGEPAGES` skips);
  an mlock failure names what it hit `bbf211719` (P125q, `lock_resident_ranges`).
- **Verification knobs** — `SAGUARO_KV_VERIFY`: a place's K/V fingerprint tracked across moves `518498679`.

### Conversations

- **Prompt cache** — `--prompt-cache N` (6; ~118 MB of RAM each), `--prompt-cache-every N` (checkpoints every 16384
  fresh prompt tokens) — SETTINGS.md.
- **Checkpoints spread** — `SAGUARO_CKPT_SPREAD` (32768 tokens, on): the newest two message starts AND one every N
  tokens back to the START (the slot, the parked images and the session files all carry them), so a prompt that
  diverges anywhere re-reads at most ~N tokens instead of the whole conversation `23b686bb4` (Q11); the two automatic
  session-dir writers carry the spread set `b7815aa55` (+ `2a01943a0`), the appending file (format v3) carries it
  `1449ebea9`, `spread_keep` anchors ordered `de7d6c529`; a 50K+ prompt reusing less than half of its deepest match
  says so `179450860`; doc nit `129cb2160`. (Older form: `SAGUARO_SLOT_GRID` distance buckets, replaced.)
- **Session files** — `--session-dir DIR`: one appending file per conversation (format v3, `*.sessionlog`), written
  in the background 2 s after parking and appended to as it grows `f275b54fb`, `759f2ff7d`; the log's validity rules
  `5db154103`, `33d882865`; a file the writer is extending is not deleted as superseded `26b8ea183`; a re-park keeps
  the park clock `5a811128f`.
- **Turn saves** — `SAGUARO_TURN_SAVE` (on): a conversation's finished turn is appended to its session file in the
  background without parking it `7826afcc6`, `cd781388b`; a reply the server continues leaves its turn checkpoint as
  the file's resume point `4f8ba1627`; turn saves as plain lines and in `/metrics` `c8819a765`; the draft layer rides
  with `mtp_first` `310ddbdd3`; a slot skips the main turn save only when its own save will `6a17c52f2`.
- **Park in RAM** — `--conversation-cache-mib N|auto` (auto: the parked share the live K/V's pool of positions and
  leave when RAM runs short; `SAGUARO_PARK_MIB=auto` wins) `9e54f92e4`; `--conversation-cache-slots` (4, 64 with
  auto), `-min-tokens`, `-min-free-mib` (2560); the release policy `park_policy.hpp` `fbe5cb78e` (+ tests `b1277aa58`,
  `568c15a16`); park-fast `SAGUARO_PARK_FAST` (on: no zero fill, threaded host copies from 4 MiB, parallel
  checkpoints) `62200d92d`; a park adopts its turn save's running-state copy instead of copying the same bytes
  `175e4a8f1`, `b3166e0ff`; park/restore waits only for its own bytes `6c856de6c` (P125k, wait-set tests `4cdf20c9a`);
  the park's lost seconds are timed `0c8d5a6f6`.
- **Disk ordering** — with a session folder a parked conversation never leaves RAM before its file is COMPLETE
  `5f91ad6bb` (P125y c3); a spill or turn save whose RAM preflight refuses writes the deepest checkpoint alone and
  logs one line (SETTINGS.md `SAGUARO_CKPT_SPREAD` row).
- **Exit-time saves** — `--session-dir-exit-s` (10) caps the engine's exit-time session save `a1329b684` (P125d);
  `SAGUARO_SHUTDOWN_S` (15 s) bounds the server-side shutdown `b3acbff1c`; every shutdown wait prints where it is
  `293980bf9`.
- **Slot keep / solo routing** — `SAGUARO_SLOT_KEEP` (on): a conversation with a batch slot keeps it when it goes
  solo — its next request is routed back to that slot instead of paying a re-read into the main context `aaf1b50fd`,
  fixed in the generated source `f6592ec3e`; `SAGUARO_SLOT_SOLO` (on): a lone request runs in the main context and
  lets the free slot keep its conversation `ef7cfddb1`; `SAGUARO_PARALLEL_SOLO`: a slot that finds itself alone goes
  back to the solo path with its MTP drafts; the main context's outgoing conversation is not parked when the request
  only rewinds its own reply `7f5ffc989`.
- **Reply reuse / wrap spill** — `SAGUARO_REPLY_REUSE`: the next turn's prompt keeps the reply's own token ids up to
  where its text differs, and a thinking budget's stop keeps the tokens generated past it; `SAGUARO_BATCH_WRAP_SPILL`:
  the tokens run past a budget's stop join the wrap-up under `--batch` — SETTINGS.md.
- **Message-boundary checkpoints** — `SAGUARO_CACHE_MESSAGE_BOUNDARY`: the turn checkpoint an admitted read takes
  also lands on a message boundary inside the turn — SETTINGS.md.
- **Admission copy direct** — `SAGUARO_SLOT_COPY_DIRECT`: an admission copies the session's state GPU-to-GPU across
  the split's stages instead of the checkpoint image's host round trip (~40-90 ms per admission on a 4-card split) —
  SETTINGS.md.
- **Crash handling** — a fatal signal prints the engine's stack to its log `3b94f71dc`; a crash mid-load shows a page
  with the engine's exit code and its last ~20 log lines, load-again / last-good `b99538ed5` (P125m part 3); a sticky
  device fault names itself once and exits — no zombie engine `7c96adf64` (P125z, `SAGUARO_FATAL_EXIT_S` override
  `294b96d1b`); the weight arena waits for a just-exited process's memory `36876f923` (I1 5); stale session `.tmp`
  files a killed server left converge `1691601cc` (I1 4).
- **Session-state race hardening (P125z2)** — the reader gate is re-entrant per thread `7c42be546`, the stale-epoch
  check runs inside the gates at every replay/launch entry `2395e22c5`, the session captures stamp `host_epoch` at
  entry `177b283fb`, no host-gate guard spans a synchronize `40f882779` / `db82e4a8f`, the prefill path's host-copy
  reads enter the gate too `6e6efd1d9`, `host_ring::dump` is async-signal-safe end to end `2183b5c61`, an ordinary
  epoch bump no longer ends the process `7526509e1`, the restore-refresh writers are gated `bb04a0d07`,
  `host_gate_test.cpp` + `host_ring.hpp` committed `549c2e38d`, the review rounds' nits `23d24a97d`, `80808dc08`,
  `25cbcdfc9`, `9a50e8678`, `958440e43`, `42f6c077b`, the report `573c2c356`, `902f72f51`.

### Several GPUs

- **Layer split** — `--layer-split A,B,C` (the server adds it from `"layer_split"`, `auto`), `--split-skip-if-fits`
  (an auto split runs on the first card alone when it holds everything), `--trim-stage-weights` — SETTINGS.md; the
  planner in `tools/qfn_fit.py` (`stage_bounds`, `layer_split`, `proportional_split`, `card_min_gib`, `ram_min_gib`,
  `best_gpus`, `equal_group`).
- **Pipelined groups** — `--batch-groups G` + `SAGUARO_PIPED_MTP`: the slots pipelined through the split's GPUs —
  SETTINGS.md.
- **P2P handoff** — `SAGUARO_P2P_HANDOFF` (1: a stage boundary whose writer can reach the reader's VRAM hands off
  peer to peer instead of through host memory; 2: the prompt path's chunks too) — SETTINGS.md.
- **Stage serve** — `SAGUARO_STAGE_SERVE`: each stage of a layer split gets its own CPU expert pool on its GPU's NUMA
  node and its own Drive; with pipelined groups one pinned thread per stage serves its doorbells (`split`: the
  earlier always-own-pool form) — SETTINGS.md; `SPLIT_ENV` in `tools/qfn_fit.py`.
- **Prefill pipe** — `--prefill-pipe R`: size the prompt chunks so the stages read at once — R is this PC's b/a in
  tokens (`--calibrate` measures it); `1` only evens out the buffers' chunk count — SETTINGS.md.
- **Peer device** — `--peer-device N`: a second GPU as an adaptive expert-cache tier over P2P (it also computes its
  experts' prompt rows); not with `--layer-split` — SETTINGS.md.
- **Replicas** — `"replicas"`: N data-parallel replicas, one engine per card group, each with its own log and CPU
  cores (`"replica_cpus": false` drops the pinning, `"replica_load_tokens"` is the load the balancer weighs);
  `SAGUARO_REPLICA_START=serial` for cards that fail a simultaneous start — SETTINGS.md.
- **VRAM lines per card** — `--serve` prints a VRAM line per CUDA device it uses (the Monitor's format,
  serve/gpu_map.py: weight arena, native projections, head, session state, `--batch` slot sessions, expert cache,
  MTP drafter, layers; `act` besides the named parts; remote/peer expert cards get a line) `b5f4c45f7`; the K/V
  budget fields ride every line `a3d9fb60a`; the lines follow the cards when bookkeeping says a split moved `eb091d70c`.

### Pictures

- **Vision tower** — `--vision`: the engine answers GENI requests whose embeddings come from the picture encoder
  (`vision-qfn`); the server writes it when `"vision"` names an encoder — SETTINGS.md; the driver's own header lists
  the vision encoder among what it owns (`serve/qfn_engine.py:1-4`).
- **Elastic encoder, VLEND / VRECLAIM** — CUDA0 lends the picture encoder's VRAM while the batch slots decode (the
  engine's INFO says `vision_lend=1`; `VLENT free_mib= cache_mib=`; `VRECLAIMED cache_mib=`; an engine without
  `vision_lend` keeps plan 1's `vram_reserve` path) `0f75be496`; the idle stop in two — the VRAM goes back at
  `elastic_idle_s` (30 s by default) and the cheap restart follows `f9b11d663`; `--warmup-lazy` warms up at the full
  size after the first picture instead of before READY `c5e122bd5`; a pending VLEND/VRECLAIM no longer waits for a
  quiet CUDA0 — the next window boundary holds back card-0 windows and runs the give `d7789c322`; the pause fires
  under piped MTP `a1bd5cf6e`; VLEND is read by the stdin reader thread, not the serve loop `425607d6f`; log lines
  place the wait `bef100558`; a pending lend pre-empts a long prompt read at its next piece `40eb08257`.
- **Pictures on every 1-4 T4 layout** — the elastic encoder starts on VRAM the engine lends it and there are exactly
  two lend paths — `c38fc4e80` (U7 step 4).
- **Vision config keys** — `"vision"`: `"exe"` / `"mmproj"` / `"model"` (the files it reads), `"gpu"` (true: on its
  card with ~700 MiB of the engine's VRAM kept free for it; false: on the CPU), `"resident"` (the encoder runs beside
  the model and holds its VRAM, instead of the on-demand start that lends the tail of the expert cache; Metal is
  always like this), `"threads"` (CPU encode), `"max_tokens"` / `"min_tokens"` per picture (1024 GPU / 300 CPU
  defaults), `"no_flash_attn"`, `"elastic"` (start with the first picture, stop `elastic_idle_s` 30 without one,
  `elastic_mib` 2048 lent by the engine's expert cache, weights kept file-cache hot for `elastic_keep_s` 600; needs
  `"vram_elastic"`) — SETTINGS.md.
- **Vision ready waits** — `SAGUARO_VISION_READY_S` / `SAGUARO_VISION_ENCODE_S` (300 each) — SETTINGS.md.

### Server and API

- **Batch protocol** — BGEN / BDONE / BSTOP, the server-side slot admission, wrap spill, session files, the vision
  encoder — the driver's own header (`serve/qfn_engine.py:1-4`, generated from `engines/qfn/serve/server.py`).
- **First-class engine** — `engine_kind=qfn`, TIER_SETS.qfn, qfn thinking fields `1c2b09929` (QFN-first T1); the
  program is named `saguaro-qfn` as shipped `0eefe1aa4`, log prefixes "saguaro <part>:" `e082cb94a`.
- **/metrics** — `read_states`: each reading chat's RHB state every second `2982523b4`; the session folder's state
  (saved conversations, files, bytes on disk) `40cbc04c7`; turn saves `c8819a765`; the parked conversations' count
  and budget `773d3b3d4`; `kv_bytes_token` / `kv_ram_bytes` — the K/V cost of one position, every engine reports it
  and the UI sizes the context from those, never a constant `c37f47324`; `drafting_note`.
- **STAT lines** — the tier line in solo decode with `promo=` `811f7a93d`; every solo decode path prints it
  `aac993d9d`; `ram_used`/`ram_gb` are what the resident complement holds NOW and the SSD tier is reported `817ed91c1`;
  one pass under `complement_mu_` `7a129ca62`.
- **Context set live** — `QfnEngine.set_context`: reload with a new `--max-context` instead of refusing — the driver
  rewrites its spawn command `6889a7835`; the Settings > Model slider reaches the elastic YaRN 1M with a YaRN hint
  and a cost line `316592573` (C18 step 3).
- **Server config keys** (SETTINGS.md config-keys table, all engines': `exe`, `args`, `user_args`, `cwd`, `env`,
  `log`, `gpu`, `hip_ordinal`, `gpu_order`, `backend`, `arch`, `lib_dirs`, `model_name`, `label`, `aliases`,
  `tokenizer`, `host`, `port`, `api_key` (a list entry may be an object giving that key a default level, a ceiling
  and a label), `allowed_hosts`, `trusted_proxies`, `cors_origins`, `allow` (CIDR lists; loopback always in),
  `priority_idle_s`, `trusted_origins`, `max_queue`, `queue_timeout`, `idle_unload_s`, `pin_model`,
  `min_free_vram_mib`, `parallel`, `drafting`, `layer_split`, `split_skip_if_fits`, `vram_elastic`, `pool_cores`,
  `reasoning_effort`, `reasoning_budget_tokens`, `sampling` (+ `strata_tune`), `repeat_stop_tokens`,
  `reasoning_loop_recovery`, `reasoning_close_retry`, `answer_room`, `fit_max_tokens`, `tool_call_recovery`,
  `anthropic_thinking`, `codex_thread_titles` / `codex_compaction_cache`, `env_to_user`, `effort_position`,
  `images`, `prevent_sleep`, `lazy_load`, `engine_ready_s`, `engine_silence_s`, `batch_telemetry`, `event_log`
  (+ `event_log_days`), `log_time`, `api_monitor`, `telemetry_read_key`, `open_browser`, `replicas`,
  `expert_profile_save` (+ `_every`), `slot_save_path`, `before_load` (+ `_timeout_s` / `_ignore_failure` /
  `_strict`), `vision`).
- **Server env** — `SAGUARO_ADMIT_SHORT_FIRST` (short requests take the control lines first; a long one counts as
  short once it waited `_MAX_WAIT_S` 30), `SAGUARO_KEEP_LEFTOVERS`, `SAGUARO_REQUEST_LINES`, `SAGUARO_BATCH_TRACE`,
  `SAGUARO_MAX_BODY_MIB` (256), `SAGUARO_HTTP_BACKLOG` (256), `SAGUARO_ENGINE_NICE` (+5 on a built-in Radeon APU
  desktop), `SAGUARO_LOG_TIME` (on), `SAGUARO_ENGINE_STALL_S` (90: a frozen engine is ended and restarted),
  `SAGUARO_START_RETRIES` (3: a ROCm `hsa_exception` death is retried), `SAGUARO_DROP_CACHE_ON_EXIT`,
  `SAGUARO_OFFLINE`, `SAGUARO_NO_ACQUIRE`, `SAGUARO_REQUIRE_SIGNED_COMPONENTS` (+ `SAGUARO_UPDATE_TRUSTED_KEYS`),
  `SAGUARO_HIPBLASLT_TABLE`, `SAGUARO_TELEMETRY_KEY`, `SAGUARO_OWNER_ATTEST_KEY`, `SAGUARO_HOME` /
  `SAGUARO_PROFILE_DIR` / `SAGUARO_INSTALL_DIR` / `SAGUARO_RUNTIME_DIR` / `SAGUARO_STATE_DIR`,
  `SAGUARO_COMPONENTS_DIR` / `SAGUARO_ENGINE_BACKEND`, `SAGUARO_SYCL_BIN`, `SAGUARO_LIFELINE` /
  `SAGUARO_RUNTIME_PROFILE`, `SAGUARO_API_KEY`, `SAGUARO_ALLOW`, `SAGUARO_ALLOWED_HOSTS`, `SAGUARO_ENGINE_READY_S` —
  SETTINGS.md env table.
- **Dropped settings** — `SAGUARO_BATCH_READS_OVERTAKE` and `SAGUARO_PARK_STAGING_MIB` are set in some live configs
  but read nowhere any more (SETTINGS.md note — droppable at the next edit).

### Setup and fit

- **The fit** — `tools/qfn_fit.py`: the quant ladder (gsq-iq3_s … ud-q8_0, cyber-frost-q5_k_m), `resident_budget_gib`,
  `page_cache_tier`, `kv_vram_gib`, `dense_gib`, `kv_resident_gib`, `yarn_scale`, `kv_pinned_gib`, `stage_bounds`,
  `card_min_gib`, `ram_min_gib`, `unsupported` / `comfortable` / `slow_why`, `equal_group`, `layout_env`;
  `saguaro.py`'s `write_config_qfn` (`saguaro.py:9313`) writes the config from it.
- **The live T4 tuning** — `T4_ENV` (SM75_PERF/STACK/Q8G, KQL=3, …), `T4_ONLY_ENV` (ARGMAX_ROWS_SM70, GDN_KEYHEAD —
  only where every card is cc 7.5), `GENERIC_ENV` (PARK_FAST, ELASTIC_SLOTS, ELASTIC_SLOTS_GIVE, …), `SPLIT_ENV`
  (STAGE_SERVE, PARALLEL_LOAD, P2P_HANDOFF, …) + `SPLIT_ENV_QUANT`, `TOPOLOGY_ENV` (NUMA_PLACE) —
  `tools/qfn_fit.py:85-134`; the env's own switch wins over the series in both directions (SETTINGS.md).
- **Contexts** — the setup offers up to the trained 262144 and past it in whole 64K steps to 1048576 on the elastic
  YaRN (`--rope-scaling yarn`, `--rope-scale` the chosen max over 262144, `--yarn-orig-ctx 262144`,
  `SAGUARO_YARN_ELASTIC=1`); past the trained context the setup says what a choice costs (~12.7 KB of pinned RAM a
  context token a conversation in INT8; a context × answers-at-once whose K/V exceeds the RAM is refused) —
  SETTINGS.md "Long contexts".
- **Elastic YaRN** — a conversation reads plain RoPE until a request of it passes `--yarn-orig-ctx`
  (`SAGUARO_YARN_ELASTIC_THR` overrides), then reads the YaRN table; short chats never feel the extension (their
  tokens differ from an always-YaRN run's by design) — SETTINGS.md.
- **Speed calibration** — `--calibrate` measures the PC's b/a for `--prefill-pipe` — SETTINGS.md.
- **CYBER-FROST-3.8-PS** — the family's `cyber-frost-q5_k_m` quant (peasantsmith's 112.5 GB GGUF, pinned by
  `tools/qfn/download.json`): the drafter built from the in-file NextN block (`tools/mtp_from_gguf.py`), the model's
  own template (thinking always on, effort = reasoning effort: xhigh/medium/low, `none` closes the block), the base
  model's mmproj for pictures (kept byte for byte), card defaults temp 1.0 / top-p 0.95 / top-k 20 — SETTINGS.md
  "CYBER-FROST" section; `db2e65562`.
- **AMD setup** — `--model qwen3.8-flash-next` on AMD (experimental), `saguaro-cyber-frost-hip.json` `4307a88f5`;
  old-engine configs rewritten for `saguaro-qfn` once, keeping context/port/sampling/model files (SETTINGS.md).

### Hardware tuning

- **Turing (sm_75) series** — K1: the bitwise arch-kernel switches default ON on a compute-7.5 card `24ee93d3b`
  (`sm75_series.hpp`, mirroring `sm120_series.hpp`; `SAGUARO_SM75_PERF=0` turns the series off, `SAGUARO_EMULATE_CC=75`
  lets a 75-virtual build run it), the CPU default table pinned by `sm75_series_test` `a0946ae57`. The members, each
  with its own switch that wins over the series in both directions: `SM75_STACK` (sets ADAPT_NOWAIT=1, ADAPT_LAG=2,
  SIDE_MIXER=2, ATTN_DAILY=1, QSA_ROWS=1, KQ_SPLIT=1, EXPERT_V2K=1, SM75_Q8ROWS1=1 unless set by hand), `SM75_Q8G`
  (Q8_0 GEMVs at 2-8 columns on the Turing row kernel; `_ROWS` 2, `_MIN_OUT` 2048), `KQL=3` (K-quant and Q8_0
  experts' rows staged into shared memory before the dots; `_GU_P` / `_D_P` / `_WARPS`), `GDN_KEYHEAD` (the sm_80+
  GatedDeltaNet recurrence kernel on sm_75 with plain copies), `ARGMAX_ROWS_SM70` (sm_8x's one-block greedy argmax
  in `sample_tokens`), `ATTN_V3` (INT8 decode attention on the reduced-shuffle kernel — pure SIMT FP32, same tokens),
  `SELECT_SM75` (tiled sparse-attention block scores — changes the answers; `_TPC` key tiles per CTA) — SETTINGS.md
  Turing table.
- **Volta (sm_70)** — `SAGUARO_SM70_TABLE` (on): PR 1401's three exact paths — the expert rows' shared-memory layout
  (mode 8), the interleaved multi-column GEMVs (`mmvq_il_parity` bitwise), the GR fast path ("V100-SXM2: 50.9 -> 46.7
  us a read at T 1, bitwise") — SETTINGS.md.
- **Pascal (sm_60/61)** — a supported tier since 1.2.5: the build is arch-driven, the STRATA_EXPERIMENTAL_SM60 gate
  is gone `ea4fe0ecc` (S11); the opt-in exact twins (until `tools/card_tests/p40_sweep.sh` measures them):
  `Q8_SM60` / `MTP_Q8_SM60` (the drafter's Q8_0 head and projections on the Pascal GEMV `67b4a9805`), `DENSE_F32`,
  `PATTN_SM60` (sm_6x prompt attention without partials `fd9cafe78`), `DOWN_WS` (decode down projection staged in
  shared memory `795497c3d`), `GDN_CHUNK` with an arch gate and an sm_61-sized kkt tile `776675dfd` (the gate asks
  the CARD its opt-in ceiling, not a cc table `8195aa33f`; the rules pinned header-only `95afbc75a`, the test follows
  the new rule `c7e75df67`), `SM61_DEFAULTS` (`nv_default_env()`'s empty scaffold with its own off switch
  `0da6b67b0`), `ARGMAX_ROWS_SM61` `88f467e67`, `SM61_Q8ROWS1` `9e1109d50`, `ATTN_V3` honoured on cc 6.x `e639c9571`;
  a twin that took no effect says so in the engine log `0dce4a14b` (P40a fix 3).
- **BF16 tensor cores** — `SAGUARO_BF16_TC` (1: the BF16 projections — SSM, router, indexer, HC mix, PLE — through
  the FP16 tensor cores on a card that would not by default; 2: force anywhere for tests; the tensor-core sums round
  differently — changes the answers), `_SKIP` (which of indexer/router/ssm/hc/ple keep cuBLAS's BF16 GEMM so the
  selections they feed see the default path's sums) — SETTINGS.md; the live T4 configs carry `BF16_TC_SKIP` /
  `SELECT_SM75` per quant (`t4_env`, `tools/qfn_fit.py:279`).
- **HIP / AMD** — the build on Saguaro's shared hip_compat layer, gfx1201 compiles `c2edfb3d4`; the decode GEMVs'
  warp sum in registers on RDNA (DPP / v_permlanex16, not ds_bpermute), same bits `988154c68`; the nodiscard fixes
  `e3d707bea`; the restore's first-use VRAM guard 192 MiB on ROCm 7.1 `786b49e20`; the MMQ parity test skips the
  trellis ids past GGML_TYPE_COUNT `0c4ac68f7`; measured hipBLASLt kernel tables via `SAGUARO_HIPBLASLT_TABLE` —
  SETTINGS.md.
- **Metal (Mac)** — `engines/qfn/metal` (Strata's Metal engine, imported `312f0320e`), built against Saguaro's QFN
  host code `e98b488d8`, `f2e39c87d`; the streamed arena uses `--expert-profile` and fills its floor slots
  `7ed548c1f`; the decode window's K/V grows with the conversation (lazily backed, as CUDA's elastic pools)
  `821b603ee`; conversation save/restore through the decode window, macOS memory readings, an honest GPU map
  `466962d1b`; the `cudaGetErrorName` shim `805107242`; the `--batch` off-gate's Metal arm `3b0df8469` (MP2: the
  engine says once that several conversations at once are not supported); a stale build-metal cache is
  re-configured `f7f654685` (S11). The Mac figures are in [SPEEDS.md](SPEEDS.md); two streaming quants are offered,
  no picture tower and no draft layer there yet ([METAL.md](METAL.md)).
- **CPU** — pool workers/cores/affinity, host-core, aux-cpus, NUMA (above); the engine's threads are named
  saguaro-host / saguaro-pool-N / saguaro-* `aae096007`.
- **Build hygiene** — CMake options renamed STRATA_* → SAGUARO_* with no aliases, one clear refusal `be8aeed53`, the
  old-name guard runs before project() `7958d955b`, the deliberately-kept tuning macros survive `8ce02c940`, three
  stale comments renamed `d2ac2bcae`; settings are SAGUARO_*, not MAYA_*/STRATA_*, no aliases `3e0ef5fd6`; the
  prune: Saguaro uses QFN's engine, its build and the generator's code, not the vendored whole product `f5ec61040`.

<!-- SECTIONS -->