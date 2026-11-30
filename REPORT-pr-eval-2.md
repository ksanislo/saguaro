# PR-eval-2: the other 67 open upstream Project Maya PRs against Saguaro (read-only pass, 2026-11-30)

`ref/open-prs.txt` lists 80 open PRs (fetched 11-29). `ref/previous-eval.md` decided 14 PRs on 11-29 morning:
#1335 #1243 #1256 #1337 #1345 #1347 #1316 #1312 #1310 #1334 #1371 #1355 #1369 #1370 - re-checked only for
"changed since", section "Carried decisions" below. Only 13 of those 14 are still in the open list (#1256 has since
closed upstream), so this pass covers the other **67**, not 66 - the count in the title and here was off by one, and
that is how **#1307** fell through: it is now evaluated (fetched as `pr-1307`, diff/body/apply-check in
`scratch/prs/`, row and verdict in the table after #1309). The 67 include the plan's Ling/1.2.6 set
(#1346 #1343 #1342 #1326 #1247 checked against **`saguaro/q1-u84b-ling`**, not dev) among them - and ERNIE #1360
(a note for Ken).

## State since the last pass (all of this is new context for the verdicts)

- dev = this worktree `saguaro/q1-pr-eval-2` @ `5e5ca2ada`, VERSION 1.2.5-dev. **u84a (upstream v1.1.79..84) is
  merged into dev** (`c581e882b`); merge-base with upstream = `de96dcbf6` v1.1.84. The glmd_* files the last pass
  flagged as missing now exist in dev.
- **pr-take-1 already landed** the previous pass's take-now list: #1335 (`2e8c27a49`), #1256 (`a17693f5d`, with the
  `SAGUARO_LINK_PICK` alias), #1371's `hy4_tp.cpp` half (`78520a49a`). #1256 is meanwhile **closed** on GitHub (its
  content went into upstream v1.1.86 as `d80bc51fc`), and its 2x T4 `LINK_PICK` card test is still owed.
- **upstream released v1.1.85 (53 commits) and v1.1.86 (47 commits)**; `origin/main` = `38f1b77fd`. v1.1.86 merged
  several of our open PRs into the release branch and then **reverted** most of them (`git revert` messages state no
  reason): merged+reverted: #1310 #1312 #1316 #1375 #1347 (#1227 #1272 #1366 too); merged and kept: #1256 #1336
  #1337 #1231 #1299 (+#1385 --parallel-from-setup, the inkling2_loop GGUF reader, SIGTERM fix). The GitHub PRs of
  the kept ones still show "open" (content landed through the release branch); all 80 were re-checked with
  `gh api` - none merged through its own PR, none closed except #1256.
- intake branches in flight: **`saguaro/q1-u84b-ling`** (Ling 1.2.6 wiring, review round 1 in progress) and
  **`saguaro/q1-u84c-ik2-upstream`** (v1.1.84-based ik2 train with our elastic rounds; review round 6 passed).
- Ken's 1.2.5 rule applied throughout: upstream gains for any supportable hardware are welcome (our tuning on top),
  so "not our card" alone is not SKIP when the PR is inert for us and cheap to carry; SKIP is reserved for
  conflicts with our design, mechanisms dev does not carry, and upstream-reverted work.

## Method (read-only; nothing built, no server, no GPU; **tests run: none** - the plan names no module)

- `gh api repos/mw00/project-maya/pulls/<n>` for state/updated/head of all 80 -> `scratch/prs/state.tsv` (80 rows);
  heads compared against the last pass; body -> `scratch/prs/pr<n>.body.md` for the 68 whose description was read -
  the 12 carried-decision/U85 rows `1243 1299 1310 1312 1316 1334 1335 1337 1345 1347 1355 1371` have no body file
  (decided on the last pass' text plus the head/merge state; #1256 is not in the open list at all).
- `git fetch origin pull/<n>/head:pr-<n>` for all 80; diff = `git diff $(git merge-base origin/main pr-<n>) pr-<n>`
  -> `scratch/prs/pr<n>.diff` + stat (80 refs, 80 diffs).
- `git apply --check` against this worktree (dev HEAD) -> `scratch/prs/apply.tsv`, 79 rows - every PR on the list but
  **#1335**, which dev already carries (`2e8c27a49`), so nothing was checked for it; the same through a scratch index
  (`GIT_INDEX_FILE`) against the committed **u84b** and **u84c** trees for the Ling PRs and the ik2/ds4 cluster.
  `docs/SETTINGS.md` / `docs/INKLING2.md` hunks fail on every PR by design (our `MAYA_`->`SAGUARO_` rename layer),
  noted once here instead of per row.
- Per-hunk truth with `patch -p1 --dry-run` on files copied from HEAD into `scratch/tmp/<n>/` for every candidate
  and every special-attention PR.

## Table

Verdicts: **TAKE NOW** = take into dev now, separately from the intakes; **LATER** = good, but needs our-card A/B
or rides the U85 (v1.1.85/86) / hy4 / ik2 intake; **U85** = its content is already in upstream v1.1.85/86, it
arrives with the intake - nothing to take now; **SKIP** = conflicts with our design or a mechanism dev does not
carry; **1.2.6** = Ling, applies to u84b as noted; **1360** = note for Ken.

| PR | Engine | Exact? | Opt-in? | Relevance to our hardware | Verdict | Why |
|---|---|---|---|---|---|---|
| 1406 | ik2 (Inkling) | claims 100% greedy parity (sm_120 only) | default-on, `IK2_PAR_BATCH=0` restores | our serve runs ik2 `--parallel`; batched conv/attn path is taken on sm_75 ("falls back on Volta and RDNA") - untested here; at our concurrency (2-3 slots) the PR's own table shows +10% | LATER | rides the U85 ik2 rewrite (won't apply to dev or u84c); T4 parity+speed A/B before shipping default-on |
| 1405 | ik2 | same parity claim | default-on, `IK2_PAR_GROUP=0` restores | shared experts read once per step across slots - helps exactly our multi-conversation T4 run; +1..17% measured only on a 5090 | LATER | companion of #1406; same train, same A/B |
| 1403 | glm | same kernels on non-capture layers | matters only with KDA graphs on | our GLM config sets `SAGUARO_GLM_KDA_GRAPH=0` (gain flat on T4, DIVERGENCE:114) | SKIP | inert for our stack; sm_120-tested; matters again only if KDA graphs are re-A/B'd |
| 1402 | glm | unchanged (pool size) | no - unconditional 8->16 | fixes >8-missing-pick verify windows reusing foreign scratch (non-finite route poisons every later route); costs +8 expert blobs a card on our VRAM-tight T4 fast pool | LATER | hand port (hunk fails at dev `src/core/glm_fast_path.cu:1300`); first establish our GLM runs windows >8 (DFlash2?) |
| 1400 | ds4 (vision) | bit-identical token ids | automatic on Linux+HIP | our RX 9070 XT box: vision store 924 MiB pinned -> pageable + two 24.5 MiB staged buffers; first-image latency better, encode 70->131 ms | LATER | port into our diverged `ds4_vision.cu` (vision hunks land at +40/+55 offsets; the `ds4_model.cu` fprintf hunk is one word); needs the HIP syntax check + card check |
| 1399 | ik2 | claims greedy parity | `IK2_PAR_*` default-on | superset of #1405/#1406 plus Volta sm_70 Q8_0/R=2 work (not ours); its sm_75+ fusion parts are the same exposure as #1405/06 | LATER | overlaps #1405/#1406 (they look like the cleaned split of it) - take one family, with U85, T4 A/B |
| 1395 | serve | fixes tool-loop prompts (bug) | always for the inkling template | **same bug in our tree**: our `openai_to_messages` (serve/frontend.py:618-628) drops `tool_call_id`/`name` and the call `id` - the Inkling template names a result by them | **TAKE NOW** (adapted) | small port + our `serve/test_inkling2_frontend.py`; check the GGUF's own template consumes the keys before claiming the gain |
| 1393 | ds4 | exact (only the read-ahead set changes) | opt-in `MAYA_DS4_READAHEAD_PICKED` | copy-picks-only read-ahead on our 9070 XT staged reads | LATER | A/B on the card; base `DS4_READAHEAD_MB` exists in dev |
| 1391 | docs | - | - | `MAYA_DS4_ARENA_THP=1` where THP defrag is `defer`: +14-19% prompts on one 7900 XTX | SKIP (note) | one docs line; first read `/sys/kernel/mm/transparent_hugepage/defrag` on our AMD box, add the row there if `defer` |
| 1390 | ds4 | answers unchanged (yield point moves) | opt-in `MAYA_DS4_LAYER_YIELD` | read pauses between layers for running answers (6.9 s -> 0.5 s) - same problem our PAUSE/fair-read chain solved differently | LATER | reconcile with our tested PAUSE/keepread semantics first, then A/B |
| 1389 | ik2 | greedy byte-identical | opt-in (KV/HEAD splits, PUSH) | headline gains **require peer copies** ("a pair without a bridge keeps the defaults") - our two T4s on two sockets are precisely that pair; Turing right, NVLink wrong | SKIP | off is our state; also based v1.1.84/dirty vs v1.1.86; carries on the ik2 train if it survives upstream |
| 1388 | ds4 | exact | opt-in `MAYA_DS4_MOE_LATE_PART` | group-of-two (TP2) decode MoE only - our DS4 is one card | SKIP | not our config; arrives with U85 anyway |
| 1387 | ik2 | **changes answers** (host re-quant of dense weights to Q8_0) | opt-in, off by default | dense-weights one planar matrix: +108% on a 5080; our dense path on T4 could gain too | LATER | opt-in off in any config until it clears our KL bar (UPSTREAM §6) on T4 |
| 1386 | tools (ds4) | - | tool behavior only | `pack_gguf.py` single-file `--engram` + replacing Engram tables; our DS4 model prep | **TAKE NOW** | CLEAN apply to dev, tools-only, ships its own test module (run `tools.test_ds4_pack_gguf` on a box with Python) |
| 1382 | ds4 | exact (waits reorder only) | no | waits for the previous staging copy before queueing ring reuse - **our tree carries the exact unfixed shape** (`ds4_model.cu:6648-6660`), our staged CPU-lane copies are the live path | **TAKE NOW** | 6-line manual port (context moved +412); author's follow-up notes the long wait can still recur, but the buffer-dependency fix stands |
| 1381 | ik2 | exact (which experts get pinned) | no | our live Inkling config is `--gpus 2`: experts placed on GPU 1 are host-pinned today; skipping them saves ~a tier's RAM pinned and the pin pass at load (Fixes #1320) | **TAKE NOW** (adapted) | manual port into our elastic-rewritten start (`ik2_main.cu:~10101`): our name is `g_two.own`, not `g_held`; `two_setup`/`pfx_reserve` before `pin_later` must respect the p125u give-way pricing; 2x T4 load card test |
| 1380 | ds4 | state byte-identical | no setting; changes the folder format | slot-folder piece store (22.5 vs 63.9 GiB) would help our multi-user DS4 box | LATER | 1.4k lines reworking the slot save/drop block we diverged for keepread (P124k/u, g8); takes with U85, then re-validate our keepread wire |
| 1375 | ds4 | exact | no | startup zeroing skip | SKIP | merged into v1.1.86 and **reverted** there - wait for upstream's re-land |
| 1374 | ik2 | answers unchanged | opt-in env (`IK2_SESSION_CACHE_DIR`) | disk session cache overlaps our park/slot-folder design (p124a/p125k), which is shipped and tested | SKIP | 2.7k new lines beside our own mechanism; conflict with our design, not just context |
| 1373 | hy4 | claims 0-miss bypass exact | opt-in `HY4_TP_FFN0_FAST` | GPU0 FFN overlap for our `--tp 4` | LATER | A/B on the four T4s |
| 1372 | hy4 | same lane results | opt-in `HY4_LANE_SMALL_FAST` | small-batch CPU-lane dispatch - our lane runs on the AVX1 Xeons | LATER | A/B; watch the AVX1 build (CPU-side C++, no intrinsics added) |
| 1365 | ds4 | - | reporting only | one INFO naming the indexer `DS4_INDEX_TC` picked | LATER | trivial; take with U85 |
| 1361 | ik2 | unchanged (new formats load) | no | Q2_0 experts + BF16 weights/embeddings for GSQ-RCO GGUFs - our Inkling file is UD-Q4_K_XL, doesn't need it yet | LATER | becomes a requirement the day a GSQ-RCO Inkling quant is offered; rides the ik2 train |
| 1360 | ds4 | new model | new model id | **ERNIE-5.5-Flash-Preview (ernie55): decode, chunked prompts, 128K, server** | **NOTE for Ken** | ~4.5k lines across ds4+serve, dirty vs v1.1.86; a 1.2.6 model-support candidate, not a 1.2.5 take |
| 1359 | tools | - | opt-in | runs Qwen3.8-Flash-Next on external "Strata" engine 0.1.67 | SKIP | our Qwen runs on our QFN engine; runner contradicts our engine design (useful only as a bench comparison) |
| 1358 | hy4 | exact | opt-in `HY4_TP_HOT=1` | between-request expert swaps across our TP ranks | LATER | A/B on `--tp 4` |
| 1357 | hy4 | exact | configurable (default as today) | stage slot count tunable | LATER | pair with #1349/#1350 A/B |
| 1354 | ds4+serve | reporting | - | turn totals by shared answers - our Monitor is ours | SKIP | upstream server reporting we don't carry |
| 1351 | ds4 | logging | - | PP line at read start | SKIP | our read-progress lines are our own (p124z) |
| 1350 | hy4 | exact | opt-in `HY4_TP_PSTREAM=1` | missing routed experts streamed from NUMA-local pinned RAM - built for our two-socket host | LATER | promising for `--tp 4`; A/B with our G3 elastic arena |
| 1349 | hy4 | exact | opt-in `HY4_TP_STAGE_REUSE=1` | reuse resident stage slots across partial misses | LATER | A/B |
| 1348 | hy4 | pinning only | default-on Linux, `HY4_TP_RESPECT_AFFINITY=0` restores | TP threads stay inside a taskset/cpuset-inherited mask - operator-correctness on our box if we ever pin the server | LATER | context fails (CMake/tests); small hand port if we adopt taskset starts |
| 1346 | ling | claims matrix-core path same answers | opt-in `MAYA_GLMD_MLA_DEC_RDNA` | gate is RDNA3 (RX 7000); our AMD card is gfx1201 (RDNA4) | 1.2.6 | **applies CLEAN to dev and u84b**; ships with the Ling engine; not our AMD card |
| 1344 | ik2 | fixes wrong window conv rows + exact IQ4_XS window rows (answers) | bug part unconditional, unfused path opt-in | bug is in the *resident* fused path with a drafter; our T4 profile runs the offload path | LATER | verify greedy drafting-on vs off parity on our tree (cheap card test); port fixes with the ik2 train |
| 1343 | ling (setup) | - | - | setup for several AMD cards | 1.2.6 | conflicts with u84b's own rewritten setup/tests - re-take by hand on that branch |
| 1342 | ling | decode path default | `MAYA_GLMD_MLA_DEC` still forces | Radeon RX 7000 decode without the env; our card gfx1201 | 1.2.6 | context fails on u84b's glmd_dec - re-take there |
| 1339 | ds4 | rework of helper path | existing helper settings | multiple helper GPUs - **dev carries no `ds4_rhelper.inc` at all** (excluded at u84a; our read-help is our own) | SKIP | mechanism not shipped; revisits only if helper mode returns |
| 1336 | ds4 | exact | opt-in `MAYA_DS4_LANE_JOBS` | smaller CPU-lane jobs on our Xeon lane | U85 | merged into v1.1.86 (`a86309ca7`) - arrives with the intake |
| 1330 | ik2 | new drafter family | auto-detect (GGUF keys) | DFlash2 drafter for Inkling - we ship DSpark drafting | LATER | with the ik2 train; only useful once a DFlash2 drafter file exists for Inkling |
| 1326 | ling | fit-margin env, unset default | - | RAM headroom so a near-fit Ling stays off the SSD | 1.2.6 | docs conflict on u84b; the 15-line `ling_model.cu` hunk ports with adaptation |
| 1318 | ds4 | logging | - | handshake flags/counters in the log | SKIP | our READY/DONE wire and Monitor are ours |
| 1317 | hy4 | claims answers unchanged | opt-in `HY4_ARENA_LEND` | idle prompt arena lent to experts during answers (+5% long answers) | LATER | our G3 elastic arena does a neighboring job - reconcile before both run; then A/B |
| 1311 | hy4 | - | `--lend` flag | arena buffers lent as expert slots - same idea as #1317, older | SKIP | if either, take #1317; our G3 already ships a form of this |
| 1309 | hy4 | - | `--prefill-pipe` flag | replaces the micro-chunk staging our G5/G3 work builds on | LATER | large rework (391 lines into hy4_model.cu); A/B with the hy4 cluster after U85 |
| 1307 | hy4 | exact (page residency only - no arithmetic touched; a pin replaces the `HY4_EG_POPULATE` background populate) | opt-in `--pin-experts` / `--pin-engram` (`HY4_PIN_EXPERTS` / `HY4_PIN_ENGRAM`), off by default; `HY4_PIN_REQUIRE=1` fails the start on a range that stays pageable | the routed-expert pages our CPU lane reads when the plan keeps experts out of VRAM, plus the Engram table - the pages the `--tp 4` + AVX1-lane profile lives on (rows #1372/#1350); the author held 145 GB of pins on a 247 GB host, and ours is the RAM/memlock-tight two-socket box (open question 6, our own `RLIMIT_MEMLOCK` and locked-mapping NUMA notes at `docs/SETTINGS.md:1140`/`:1145`) | LATER | dev carries the mechanism (`maya::platform::lock_resident`, `include/maya/platform/memory.hpp`, `src/platform/memory.cpp`) but `git apply` FAILs on 2 of its 6 hunks: the CMake source line (our `maya-hy4` target is restructured at `CMakeLists.txt:832` and does not link `src/platform/memory.cpp` - only `maya_core` at :378 does) and the include block at `hy4_model.cu:24` (our G3 includes); `patch -p1` lands the other 4 (hy4_main.cpp:1970, the helper at hy4_model.cu:180 and the pin pass at ~4901, hy4_model.hpp:29) - and it lands **inside `if (pk.eg.modules > 0)`** (:4861), so `--pin-experts` does nothing on a pack with no Engram table (same placement upstream); the PR's own body doubts it works and no test ships - hand port with the hy4 cluster, then a host A/B: `RLIMIT_MEMLOCK` raised, the G3 arena's headroom kept, `numastat -p` per node, answers identical |
| 1299 | hy4 | **answers can change** | opt-in `HY4_KV_GROW` | latent-cache room lent to experts (adjacent to our G3) | U85 | merged into v1.1.86 (`87407334a`) - arrives with the intake; keep off in our config, our own elastic is the tuned path |
| 1290 | serve | API conformance | no | POST with no `messages` answers 400 (m3code compat) | LATER | our server diverged; hand port must keep a message-less POST = preload/unload on our Ollama API (the PR itself wrestles with this) |
| 1284 | glm | new feature | `--control-vector`/`--ablate` | projective steering - dev carries no ablation/cvec path at all | SKIP | design we do not have (same finding as the last pass' ablation notes) |
| 1280 | hy4 | verified drafts, exact | **default-on** `--lookup` (`HY4_LOOKUP=0` off) | copy drafts: +34% on repetitive served text at 256K TP - our Hy4 profile is `--tp 4` | LATER | default-on + touches the drafter we tune; A/B with MTP/DSpark on our box |
| 1279 | ds4 | exact | opt-in `MAYA_DS4_BATCH_MARKED_TAIL` | batched marked prefill tails | LATER | A/B with U85 |
| 1278 | ds4 | new mode | opt-in | AMD lead whose VRAM holds no full expert set - needs rhelper (absent from dev) | SKIP | mechanism not shipped in 1.2.5 |
| 1277 | hy4 | state exact | `MAYA_HY4_SLOT_KEEP` off by default | hy4 conversation slots (5.2k lines, big tests) | SKIP | too large for a 1.2.5 side-take; upstream reverted its sibling slot PR (#1272) in v1.1.86 - let the area settle, revisit 1.2.6 |
| 1275 | glm | fixes start failures | helper settings | GLM AMD helper GPU - dev carries no GLM helper mode | SKIP | not shipped |
| 1268 | glm/kernels | new formats | no | Qwen UD expert/embedding quant kernels for the maya core engine | SKIP | our Qwen runs through QFN (our own engine), not maya-core GGUF native experts; lands with U85 regardless |
| 1267 | core | loader correctness | `MAYA_EXPERT_DIRECT` path | v4 expert packs with gate/up/down in different shards | LATER | only bites for multi-shard packs; take with U85 |
| 1266 | tools+glm | PLE conv format fix + fail-closed check | no | packs written by upstream `iq_pack.py` could carry an invalid conv our runtime misreads | LATER | audit whether any of our GLM packs came from that packer; port the fail-closed guard with U85 |
| 1258 | ds4 | exact | opt-in `MAYA_DS4_RESUMED_BATCH_MIN` | batched prefill for short resumed suffixes | LATER | A/B with U85 |
| 1247 | ling (tools) | - | - | tools/ling_quant: Maya quants + KL eval vs FP8 | 1.2.6 | CLEAN on u84b (new directory only) - queue it for the Ling branch |
| 1246 | ds4 | exact | opt-in `MAYA_DS4_LK_REUSE` | reuse the lookup index across conversations (served drafting) | LATER | A/B; base exists in dev (`src/spec/suffix_drafter.cpp`) |
| 1245 | ds4 | stall fix (bug) | - | HIP-lead mixed-GPU stall - the file it patches (`ds4_rhelper.inc`) is not in dev | SKIP | mechanism not shipped |
| 1241 | build | - | no | sets the CUDA-arch default **before** `enable_language(CUDA)` (CUDA 13 silently defaults sm_75 - wrong answers past a few K tokens on other cards) | **TAKE NOW** | CLEAN apply; dev still has the wrong order at `CMakeLists.txt:87-94`; our own builds pass the arch explicitly so this protects user/CI builds |
| 1238 | ds4 | exact | opt-in `MAYA_DS4_PEER_VMM` | TP2 peer access for small BAR1 - our DS4 is one card | SKIP | not our config; keep the note for any future P40/TP2 pairing |
| 1236 | ds4 | placement heuristic | changes `DS4_SPLIT` auto choice | weigh layer split by host link - single-card DS4 | SKIP | not our config |
| 1231 | glm | claims identical cells | sm_80+ decided per device | decode DSA indexer one-call - never on sm_75/HIP | U85 | merged into v1.1.86 (`5ad020ece`); verify the per-device gate at the U85 merge (the last pass' skip reason is then satisfied) |
| 1228 | glm | experimental | opt-in | `--parallel` across a network link between rigs | SKIP | 4.6k lines, two-rig topology we don't run |
| 1226 | glm | exact | opt-in `MAYA_GLM_SPLIT_SHARED=1` | decode shared-expert split out of moe_gate_up - our T4 decode could gain | LATER | A/B on the GLM box |
| 1223 | glm | FP16 path same tokens? (claims speed) | default on sm_80+ only | sm_80 FP16 expert prompt path - inert on sm_75 | SKIP | not our hardware; arrives with U85, confirm the arch gate at merge |

## Carried decisions (from `ref/previous-eval.md`, re-checked only where state changed)

| PR | Changed since 11-29? | Now |
|---|---|---|
| 1335 | no - **already taken** | dev carries it (`2e8c27a49`); its card test (cancelled short-prompt leak) is still owed on the GLM box |
| 1256 | closed upstream (content in v1.1.86) | dev carries it (`a17693f5d`); 2x T4 `SAGUARO_LINK_PICK` measurement still owed |
| 1371 | same head; u84a merged without the rest | **second half TAKE NOW**: 8/10 `hy4_model.cu` hunks land on dev (offsets +86..+513, hunk 2 at fuzz 2 - review it), hunks 6/7 (`kv_load_mu` around `kv_host_rows` :3931 and the `kv_said` INFO :4179) need a manual pass into our G3-elastic block; the CMake hunk fails (add `hy4_tp_summer_test` by hand); the PR's `hy4_tp.cpp` hunks are already in dev - do not re-apply |
| 1355 | same head; now **CLEAN against dev** | upgraded to **TAKE NOW**: our `streamed_pipe` still calls `lane->parallel_for` unguarded (`hy4_model.cu:8020`, guards at :7969/:8301); the 10-line lock is inert unless both `HY4_PP` and `HY4_STREAM_PIPE` are set - take it as insurance the u84a merge never carried |
| 1310 / 1312 | heads new (07bcfca48/bc9c99740): `hc_wsum_buf`/`rms_wsum_buf` = per-device buffer under a lock - the exact hazard our last pass flagged; upstream merged both into v1.1.86 and reverted both; maintainer comment: re-lands "the next release" after 1/2-GPU/`--tp 2` checks | LATER (was "skip unless per-device scratch + T4 numbers"): scratch condition now met upstream; still wait for the v1.1.87 re-land and run the T4 `--tp 4` identity+decode A/B |
| 1316 | same head; merged+reverted in v1.1.86 | LATER, no action - upstream itself stepped back |
| 1347 | same head; merged+reverted in v1.1.86 | SKIP stands (dev still has no fixed_moves; the revert agrees with us) |
| 1337 | head new (6ce069143); **merged into v1.1.86** (per-device sm_80 decision) | U85 - arrives with the intake; our last SKIP is satisfied by the gate, re-verify at merge that sm_75/HIP never take the new headers' path |
| 1243 | unchanged | stands: take the code opt-in (`SAGUARO_DS4_MXFP4_WMMA_FP8` pinned off in our AMD config) after a KL run of our 9070 XT quant |
| 1345 | unchanged | stands: skip the PR; our own yield-at-chunk branch idea |
| 1334 | unchanged | stands: LATER, hand port after the slot area settles |
| 1369 | unchanged | 1.2.6: **applies CLEAN to u84b** |
| 1370 | unchanged | 1.2.6: CMake hunk conflicts with u84b's renamed `saguaro-ling` target - hand-adapt there; the glmd gap it used to need is closed |

## TAKE NOW list, in apply order

1. **#1241** - CMake CUDA-arch order. `git apply` clean on dev. No runtime effect on our own builds (we pass
   `-DCMAKE_CUDA_ARCHITECTURES`); prevents silent sm_75 builds of 1.2.5 sources on CUDA 13.
2. **#1355** - hy4 `streamed_pipe` lane lock. `git apply` clean (10 lines). Inert for our configs; removes the
   crash pair `HY4_PP`+`HY4_STREAM_PIPE` would otherwise ship with.
3. **#1382** - ds4 staging-copy wait order. Manual ~6-line move at `src/ds4/ds4_model.cu:6648-6660`:
   `cudaEventSynchronize(c.filled[half])` before `cudaStreamWaitEvent(c.cs, c.freed[half])`, split the combined
   `reuse`/`use_stage` conditions as in the PR. Card test: a long prefill with the CPU lane on the 9070 XT - no
   `copy_ahead` minute-waits; answers unchanged.
4. **#1371 second half** - hy4 `x16_*` into `Gpu` + `kv_load_mu`. `patch -p1` lands hunks 1,3-5,8-10 (hunk 2 with
   fuzz 2 - check the moved `x16_*` fields read as one block); hunks 6/7 by hand into our elastic
   `kv_host_rows`/`kv_said` sites; CMake line for `tests/hy4_tp_summer_test.cpp` by hand (its source file applies
   clean); **skip the `hy4_tp.cpp` hunks - dev already carries them**. Card test: repeated `--tp 4` starts +
   first-prompt answers (the Summer test covers the mechanism on CPU).
5. **#1381** - ik2: skip host pinning for GPU-1-held experts. Manual port into `src/ik2/ik2_main.cu` ~:10101
   (conflicts: our elastic-start rewrite; our name is `g_two.own` where the PR says `g_held`; `tab_blob`/`tab_sc`
   alloc + `pfx_reserve`/`two_setup` must move before `pin_later` without disturbing the p125u give-way room
   math). Card test: `--gpus 2` load on two T4s - the pin pass shrinks, pinned MiB line down, answers identical.
6. **#1395** - serve: keep tool-call ids/names for the Inkling template. Port to our `serve/frontend.py`
   (`openai_to_messages`/`anthropic_to_messages` pass `id`/`tool_call_id`/`name` when the template is inkling;
    `inkling_messages` keeps them) + our `serve/test_inkling2_frontend.py`. Verify against the shipped GGUF's own
    chat template that it consumes them before claiming the fix (our repo copy of a jinja is a different template).
7. **#1386** - tools/ds4/pack_gguf single-file `--engram` + Engram table replacement. `git apply` clean
   (tool + test only). Run `python -m unittest tools.test_ds4_pack_gguf` on the box.

Not run in this pass (no GPU/build/server per the plan): every card check above is a listed follow-up. `gh`, `git`
and `patch` were the only programs used; one index-only `git read-tree` into `scratch/idx-*` briefly touched the
worktree index and was restored (`git reset`, 0 entries changed).

## Open questions

1. **U85 shape**: v1.1.85 and v1.1.86 are out and v1.1.86 contains merges *and* reverts of PRs on this list. Do we
   intake both tags in one U85 (recommended - 86 is the fixed 85), and who tracks the "merged then reverted" set
   (#1310 #1312 #1316 #1375 + #1227 #1272 #1366) for the v1.1.87 re-land? The revert commits state no reason -
   worth asking upstream; it changes three verdicts here.
2. **ik2 train split**: u84c is v1.1.84-based and these ik2 multi-slot PRs (#1405/#1406/#1399) are written against
   the v1.1.86 ik2. Do we wait for U85's ik2 rewrite before touching `par_launches`, or hand-back-port to u84c's
   base? Waiting is cleaner; u84c stays the card-fix train.
3. **#1395**: our Inkling GGUF carries its own chat template - does it actually read `tool_call_id`/`name`? The
   fix's value depends on the template version shipped in the model file; check with a render pass over a two-call
   round before the port lands.
4. **#1402**: does our live GLM profile run verify windows longer than 8 tokens (DFlash2/DSpark window size)? If
   yes the 8-slot scratch pool is a real wrong-answer exposure on our box and should jump the list.
5. **#1290**: what should a message-less POST answer on our endpoints? The PR's own tests show the preload/unload
   trade-off; we need the same per-route decision (OpenAI/Anthropic 400, Ollama preload stays welcome).
6. **#1400**: accept encode 70 -> 131 ms per picture on the 9070 XT in exchange for ~900 MiB less pinned RAM and
   better concurrent decode? Our box is RAM-tight (the p125q memlock work says so) - measured answer needed.
7. **#1266**: were any of our GLM model packs produced by upstream `iq_pack.py` after PLE convs existed? If yes
   they must be repacked, not just guarded.
8. **#1360 ERNIE-5.5-Flash-Preview** (for Ken): upstream built full support on the DS4 engine (decode, chunked
   prompts, 128K, server). 1.2.6 model candidate? Dirty vs v1.1.86, so an intake decision should come before any
   porting.
