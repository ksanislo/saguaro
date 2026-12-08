# REPORT-port-poly-basinkv — BasinKV sparse KV offload (PolyStrata top-10 item 3)

Task: `PLAN-port-poly-basinkv.md` (role: coder). Date: 2026-12-08. Base: `saguaro/dev` @ `ec20e9978` (VERSION 1.3.5-dev). Target: 1.3.6 (the CHANGELOG line is the merge's, the house rule — noted here per the plan).

Three commits on the task branch: `2a0c12b14` (step 1, the subsystem + tests + CMake), `a8108581a` (step 2, the switch surface + its gates), `0db748069` (step 3, the card script), plus this REPORT force-added past the shared `REPORT-*.md` exclude (the house pattern the plan's "never commit REPORT/PLAN" rule and the run instruction's "commit it" resolve to — 4c2bc90ee/4335a9de9's precedent; the PLAN stays uncommitted, as the rule says).

## 0. The item, and the two gates the plan puts first

**Applicability (the plan's "evaluate/conditional" rule).** The cited item — REPORT-up-poly-1207.md §2 item 3, BasinKV sparse KV offload (`a4bc58274` + `654eab842` + `4d7c4b34c`, PRs `557`/`569`/`500`) — is marked **PORT**, not "evaluate" (item 10, the Looped Qwen4 sidecar, is the evaluate one). It applies: the mode's flagship target is Qwen4-35B-A3B (`qwen4exp`), our flagship, and we run Inkling 2 too (`4d7c4b34c`'s target); the report's own evidence is a measurement on our exact card (RX 9070 XT, `4b1adf73f`: 505K context, 8/8 NIAH, MTP decode 76-87 tok/s, VRAM flat 13.7-14.3 GB). The report's open question Q2 ("BasinKV appetite ... needs a manager call before committing") is answered by the plan itself: this task exists to port item 3, so the call was made upstream of the plan. The report copied into the worktree: `scratch/port-poly-basinkv/REPORT-up-poly-1207.md` (from the survey branch's git history, `24c790e68` — the survey's own input files and `/data/llm/ref/` clone do not exist inside this worktree, exactly as the survey report §0 records).

**License (the plan's rule).** PolyStrata is MIT; the port carries the credit the house way: a `NOTICE.md` paragraph (the X13 branch's pattern — its `NOTICE.md:12-15` credits PolyStrata for the staged-tiles ports; this branch's NOTICE had none, so the paragraph is new) and each ported file's header naming its source. BasinKV's own lineage is clean-room from Zellige AI's `basinkv` (Apache-2.0) and the OasisKV paper (arXiv:2608.08097) — upstream's attribution, kept in the file headers and the NOTICE paragraph. Nothing in the item is under the Project Maya Attribution License or unlicensed (the survey's §1 finding holds).

**The switch rule.** The mode is numerics-changing (sparse block selection changes attention), so it lands **behind a switch, default OFF** — `SAGUARO_BASINKV` + six knobs, §3 below. The bit-identical-proof rule does not apply (it is for exact ports); the mode's own bit-identity claim is the short-context parity the GPU test pins (Test 4).

## 1. What the upstream commits do, and what landed

The item's stack, taken at `refs/poly/pr557` — the PolyStrata branch tip carrying the whole feature: `a4bc58274` (the subsystem + the Qwen35 wiring), `654eab842` (the Qwen4 wiring), `4d7c4b34c` + `868ca4edf` (the Inkling 2 wiring + its prefill/stream/VMM hazard fixes), `60e90045b` (the HIP `cudaHostGetDevicePointer` fix), PR `557`'s `adbf809da`/`9c39b7fdf`/`7b603259c` (`--basinkv-qsa`: the model's own QSA indexer as the block scorer — the report says "if we port BasinKV, use that approach", so the port includes it). PRs `569` (multi-sequence batch) and `500` (the Metal door) are open PRs the item cites but the report does not require ("Metal door via PR 500 **if wanted**"); both are deferred (§6).

**Landed (step 1, `2a0c12b14`)** — the standalone subsystem, new dir `engines/qfn/src/basinkv/`:

| File | Lines | What it is |
| --- | --- | --- |
| `basinkv.hpp` | 272 | the pool's API + the config/validation/footprint contracts (upstream's, verbatim but for the header) |
| `basinkv.cpp` | 241 | host side: window partitioning, config validation, footprint estimate, WHT signs, the host-only stub lifecycle (`STRATA_BASINKV_HOST_ONLY`) |
| `basinkv.cu` | 3814 | the CUDA/HIP implementation: fixed FP16 zero-hole hot slab (sink + per-head sparse + local ring + open tail), Quest INT8 shrunk-box and SphereIndex INT4 WHT block indices, INT8/WHT-INT4 pinned host KV (UVA zero-copy + staged fallback), 1-launch Radix Top-K + 1-hop successor co-fetch + LRS eviction, graph-capturable decode, exact chunked prefill materialization, export/import rows, and PR 557's `basinkv_qsa_reduce_blocks` + `submit_select_from_scores` |
| `basinkv_host_test.cpp` | 185 | the CPU unit test (config, partitioning, footprint, WHT signs) |
| `basinkv_test.cu` | 1370 | the GPU test: upstream's 10 tests, incl. PR 557's Test 9 (QSA reduce) and Test 10 (external score plane drives admit/evict) |
| `basinkv_opts.hpp` | 92 | **house addition (step 2)**: the `SAGUARO_BASINKV*` environment in place of upstream's CLI flags |

Fidelity: `basinkv.hpp/cpp/cu` and both tests are byte-identical to upstream's post-change versions **but for the disclosed adaptations**, verified by diffing each file against its `refs/poly/pr557` source (the deltas are exactly: the file headers naming their source; upstream's `STRATA_USE_HIP` guard → this tree's `SAGUARO_USE_HIP`, two sites in `basinkv.cu`; the test binaries' print prefixes `poly_basinkv_*` → `basinkv_*`; the stub comment's build paths; and in `basinkv_test.cu` the one real adaptation below). Namespace `strata::poly` stays — qfn keeps namespace strata (the rename tool's own rule), and `rename_upstream --check` is green over the new files.

**The one real adaptation, in `basinkv_test.cu`:** upstream's Tests 4 and 6 compared the pool against the engine's own `store_f16()` / `attend()` (`strata/poly/kernels.hpp`) — a 23-parameter production attention kernel system this tree does not have (our Qwen4 attention is the cell/page QSA arena's `qsa_decode_attn` family, different shapes and mappings). The test now carries **test-local dense FP16 references under the same names and signatures**: a `__float2half` store (the pool's own conversion — `basinkv.cu:1606`'s comment says the hot-slab write is "bit-identical to store_f16", so the byte-identity assertion keeps its meaning) and a deterministic single-token grouped-GQA attention that reads the key count from the device under graph capture (the `d_eff_pos` wiring Test 6 exercises). Both sides of every comparison go through the same reference, so what the tests check is unchanged: the pool's layout, its FP16 store path, and the position wiring. The graph instantiation uses this tree's mapped `cudaGraphInstantiate(&exec, graph, 0)` (`include/maya/hip_compat/cuda_runtime.h:168`, the form `mtp.cpp`/`dflash2.cpp`/`verify.cpp` already use) in place of `cudaGraphInstantiateWithFlags` — the same call with flags 0. Everything else in the test is upstream's, assertion for assertion.

**Not landed — the model-side wiring, and why.** The item's `qwen35.cpp`/`qwen4.cpp`/`inkling2.cpp` hooks (the +282/+296/+250-line model integrations: the pool created per full-attention layer, KV writes routed through `append_*_f32`, attention reads through `hot_k`/`hot_v` + `effective_pos`, the indexer feeding `submit_select_from_scores`, the graph-capture and keep/truncate hooks) are **not portable as-is**: this tree's KV is the cell/page QSA arena (`QsaState`: `page_size` 4-cell pages, `page_table`, `kv_mode` 0/1/2 VRAM/streamed/ring, the elastic VMM pools, the conversation host tier, the MTP drafter's ring), not upstream's monolithic row-major NHD cache with its `attend()`/`fdec_f16()`. Upstream's wiring edits their engine's block structure (`Block::basin_layer`, `head_key`, `on_keep_truncate`, `attn_basinkv*`); our equivalents are `qsa_layer` (core/layer.cpp), the decode attention kernels (kernels/cuda/qsa_decode_attn*.cu) and generate.cpp's session/step machinery. Doing that is the report's own L-sized estimate (40-80 h) **with a card gate at every step** — and this host has no nvcc/hipcc, so nothing GPU-side could even be compile-verified here. Landing a half-wired answer-changing path unverified is what the house rules forbid; the pool therefore lands **standalone and inert**: no engine target links it, the switch has no production reader, and the wiring is the mapped follow-up (§6). The subsystem's correctness vehicle until then is its own GPU test, which needs no model.

## 2. Files changed (all three commits)

```
2a0c12b14  engines/qfn/src/basinkv/basinkv.hpp            (new, ported)
           engines/qfn/src/basinkv/basinkv.cpp            (new, ported)
           engines/qfn/src/basinkv/basinkv.cu             (new, ported)
           engines/qfn/src/basinkv/basinkv_host_test.cpp  (new, ported)
           engines/qfn/src/basinkv/basinkv_test.cu        (new, ported + the disclosed adaptation)
           engines/qfn/CMakeLists.txt                     (basinkv_host_test in the CPU test section;
                                                           basinkv_test in the GPU-backend section,
                                                           SKIP_RETURN_CODE 77, TIMEOUT 300)
a8108581a  engines/qfn/src/basinkv/basinkv_opts.hpp       (new, house: the SAGUARO_BASINKV* switch surface)
           tools/test_repeatable_switches.py              (the seven reads classified REVIEW-inert)
           tools/test_settings_doc.py                     (the seven names in ENGINE_CHECKED's Qwen section)
           docs/SETTINGS.md                               (the row beside SAGUARO_KV_VRAM_ELASTIC)
           NOTICE.md                                      (the PolyStrata credit paragraph, the X13 pattern)
0db748069  scratch/port-poly-basinkv/run.sh               (new, force-added: the manager's card script)
+          REPORT-port-poly-basinkv.md                    (this file, force-added)
```

No `serve/`, `saguaro.py`, `CHANGELOG.md` or generated file is touched (the switch has no server/installer reader until the wiring; the CHANGELOG line is the merge's). `serve/qfn_engine.py` untouched (its generator rule is moot on this base — 3b064de7d deleted the generator — and nothing here needs it).

## 3. The switch surface (step 2)

`engines/qfn/src/basinkv/basinkv_opts.hpp` reads the environment the way the rest of engines/qfn does (`std::getenv` of the `SAGUARO_*` name) and builds the `BasinKvConfig` the pool's `init()` validates — the same seven knobs, defaults and parsers as upstream's flags:

| Switch | Default | Upstream flag | Meaning |
| --- | --- | --- | --- |
| `SAGUARO_BASINKV` | off | `--basinkv` | the mode (1: on) |
| `SAGUARO_BASINKV_RESIDENT` | 2048 | `--basinkv-resident` | hot-slab tokens (multiple of 256) |
| `SAGUARO_BASINKV_CAP` | 8 | `--basinkv-cap` | cold blocks admitted per KV head per step (1..64) |
| `SAGUARO_BASINKV_INDEX` | quest | `--basinkv-index` | `quest` (INT8 shrunk-box) or `sphere` (WHT-INT4 centroids) |
| `SAGUARO_BASINKV_KV_QUANT` | int8 | `--basinkv-kv-quant` | `int8` or `wht_int4` pinned host tier |
| `SAGUARO_BASINKV_ALPHA` | -1 (auto) | `--basinkv-alpha` | Shrunk-Box radius weight |
| `SAGUARO_BASINKV_BETA` | 0.10 | `--basinkv-beta` | SphereIndex subspace radius weight |

`basinkv_config_from_env(geometry..., max_seq_len, device_id)` is the wiring's future call (the geometry the QSA layer supplies). The seven reads are classified **REVIEW-inert** in `tools/test_repeatable_switches.py` — honest today: the pool has no production caller, `--repeatable` never turns the mode on, and the classification is what the test's own instruction demands of a new read ("a switch the tree starts reading that is in neither list fails here until its author classifies it"). `docs/SETTINGS.md` carries the row (the wiring-pending state said on it) and the seven join `ENGINE_CHECKED`. The setup/installer passthrough (upstream's `terminal/setup.py` + `server.py` + `test_setup_basinkv.py`) is deferred with the wiring — a passthrough writing an env nothing reads would mislead (§6).

## 4. Tests run and their results (all CPU-only, nice -n 19, nothing outside the worktree)

| What | How | Result |
| --- | --- | --- |
| `basinkv_host_test` (the ported CPU test) | standalone `g++ -std=c++20 -O2 -Wall -Wextra -DSTRATA_BASINKV_HOST_ONLY=1` into `scratch/port-poly-basinkv/build/` | zero warnings; **ALL PASSED** (rc 0) |
| the same via the repo's build | `cmake -S engines/qfn -B scratch/port-poly-basinkv/build/cmake-cpu -DSAGUARO_BUILD_TESTS=ON` (fresh dir; configure clean) + `--target basinkv_host_test` + `ctest -R ^basinkv_host_test$` | **1/1 Passed** |
| the opts probe (`scratch/port-poly-basinkv/build/opts_probe.cpp`) | `g++ -std=c++20 -Wall -Wextra` clean; runs the env → config path | **OK**: `SAGUARO_BASINKV=1 _RESIDENT=4096 _INDEX=sphere _KV_QUANT=wht_int4` → on, 4096 tokens as 4 sink + 240 sparse + 12 local, sphere/wht_int4 parsed |
| `run.sh host` (the card script's CPU gate, end to end) | fresh configure + build + ctest in `scratch/port-poly-basinkv/out/build-host` | **HOST GATE: ALL PASSED** (1/1) |
| `run.sh` off-card checks | `bash -n`; the four dry modes (host/build/run/hip-build print the expected cmake+ctest commands with the right dirs and args); the error paths (unknown mode, run without BUILD, `BACKEND=x`, dry with too many args) | syntax OK; dry output correct; every error path exit 1 |
| `tools.test_repeatable_switches` | `python3 -m unittest` | **5 OK** (the seven reads classified, neither list stale, no overlap) |
| `tools.test_settings_doc` | `python3 -m unittest` | **5 OK** (every checked name on the page) |
| `rename_upstream --check` | over `engines/qfn/src/basinkv`, then `engines/qfn`, then the whole tree | **CHECK OK** all three (the `tools/test_check_pre75.py` MAYA_* hits are the pre-existing reported-kept ones; an explicit-file run over `engines/qfn/CMakeLists.txt` flags one pre-existing HEAD line — `strata: pack/full/experts.bin absent` at HEAD:556 — which the directory walks skip; not this port's) |
| port fidelity | `diff` of each ported file against its `refs/poly/pr557` source | the deltas are exactly the disclosed adaptations (§1) |

No GPU was touched: no CUDA/HIP test binary, no engine, no `nvidia-smi`; this host has no nvcc/hipcc, so the `.cu` files' real compile is the manager's (§5).

## 5. GPU tests left to the manager (the list the plan asks for)

Per host class (the plan's 12-07 rule — `scratch/port-poly-basinkv/run.sh`'s header names them):

| Class | Applies | What runs | What it proves |
| --- | --- | --- | --- |
| T4 sm_75 (CUDA) | YES — the QFN home class | `run.sh build` (`BACKEND=cuda ARCH=75`) then `run.sh run <dir>` | the CUDA compile of `basinkv.cu`/`basinkv_test.cu` at sm_75 + all 10 tests' assertions (the pool's intrinsics floor is sm_30: shuffles/ballot/atomicAdd/`__float2half`, no dp4a/tensor cores/cp.async — grep-verified) |
| RX 9070 XT gfx1201 (HIP) | YES — the class BasinKV is production-relevant on (upstream bench `4b1adf73f` ran Qwen4+BasinKV 505K on it) | `run.sh build` (`BACKEND=hip`, ARCH default gfx1201) then `run.sh run <dir>` | **the HIP compile is the first gate** (the `SAGUARO_USE_HIP` shuffle/ballot guards, `60e90045b`'s `cudaHostGetDevicePointer` fix — both in the ported tip); Tests 5/10's UVA arms then exercise the zero-copy host tier on the class that needs it |
| P40 sm_61 (CUDA) | YES to a single-P40 QFN build | `run.sh build` (`BACKEND=cuda ARCH=61`) then `run.sh run <dir>` | same, at sm_61 (the floor admits it; no owed survey row) |
| Mac Metal | NO | — | the pool has no Metal path (upstream's door is PR #500, a follow-up; the host-only stub throws on init; no Metal target links the pool) |

The script's `run` mode prints the two grading lines per class: **EXACTNESS** (basinkv_test's bit-identical assertions — Test 4 hot slab + attention output vs the dense FP16 reference, Test 6 graph==eager across the linear→sparse and block boundaries, Tests 3/10 page-table bijection + byte-identical untouched layers, Tests 1/2/5/7/8/9 the index/gather/truncate/export-import/#444/QSA-reduce coverage; FAIL = exit 2 with the log) and **SPEED on vs off — N/A for this step, printed as such** (the pool has no production caller; an engine run with `SAGUARO_BASINKV` on vs off changes nothing by construction). The manager grades this step's row on the EXACTNESS line; SPEED/KL/NIAH stay PENDING until the wiring lands.

Owed to the **wiring** step (the report's §5 P3 list, recorded so nothing is forgotten): KL vs dense KV + NIAH at 128K/256K/505K on the 9070 XT, the HIP UVA check in production, the VRAM-flat confirmation, and the engine's on-vs-off A/B (the switch then has a reader, and the inert classification is replaced by the mode's real one).

## 6. Deferred, with the map (the follow-up's work list)

1. **The QSA-layer wiring (the big one).** Integration points, mapped: `qsa_layer`'s K/V writes (`kcur`/`vcur` FP32 `[n_head_kv, head_dim]` → `append_decode_token_f32` / `append_prefill_chunk_f32`; the pool takes FP32 NHD, ours is per-head rows — a layout adapter); the decode attention reads (`QsaAttnPools`' page mapping → `hot_k`/`hot_v` + `effective_pos`, with our `page_size` 4 against the pool's block 16 — the selection width differs: our cell-topk `ids` vs the pool's block slots; PR 557's path fits: our indexer's per-block scores (`cell_scores`, already block-granular at `idx_block`) reduce through `basinkv_qsa_reduce_blocks` onto the pool's blocks and drive `submit_select_from_scores` — the report's recommended scorer, and the one upstream measured); the graph capture (`append_decode_token_graph_f32` + `submit_lookahead_graph_f32` + `join_bg_in_capture` against our captured QSA layer's device-step protocol); conversations (`export_rows_f16`/`import_rows_f16` against the conversation snapshot/host-copy machinery); the MTP drafter's ring and the batch slots (upstream is single-sequence; PR 569's multi-sequence work is the reference if `--batch` must combine). The refusals the upstream engine gate makes (`--kv-resident`/`--kv` conflicts, batch > 0) belong to the wiring's gate function.
2. **Inkling 2 wiring** (`4d7c4b34c` + `868ca4edf`'s ik2 half): we run ik2; same deferral. `868ca4edf` also fixes stream/VMM hazard classes (settle-before-read, mirror-sync, lent-clear-per-map) that touch our VMM/stager paths — an audit item for that step, its `basinkv.cu` part already in the ported tip.
3. **Qwen35 wiring** (`a4bc58274`'s model half): N/A — the q36 driver was removed in 1.3.0 (the survey's §4; `docs/SETTINGS.md:2565`). The subsystem is model-agnostic and carries on.
4. **PR 569 (batch multi-sequence) and PR 500 (Metal door):** open PRs, deferred; the report calls 500 "if wanted". The Metal door would also settle `engines/qfn/metal`'s side (upstream stubs it in `unported.cpp`; ours has no BasinKV symbol at all).
5. **The setup/server passthrough** (`terminal/setup.py`, `terminal/serve/server.py`, `test_setup_basinkv.py`, upstream's `docs/BASINKV.md`): deferred with the wiring — the flag needs a production reader first; our equivalents are `saguaro.py` + `serve/qfn_engine.py` + a `docs/BASINKV.md` adapted to the `SAGUARO_*` names and our measurements.
6. **Upstream's `kernels.cu` fix** (`a4bc58274`'s `!ml_out` guard on the dim==256 flash-attention fast path in `attend_batch`): no counterpart here (our tree has no `attend_batch`); recorded so the diff is accounted for.
7. **X13's NOTICE paragraph:** this branch's NOTICE had no PolyStrata credit (X13 is unmerged); if X13 merges first, the two paragraphs reconcile (both name the same repo/license).

## 7. Provenance and one deviation

The plan names the upstream clone as "/data/llm/ref/ or the saguaro-dev-merge origin remote" — neither holds PolyStrata (the worktree's `ref/` is the llama.cpp reference for the GLM docs; the remotes are project-maya/saguaro). Everything needed was reconstructed inside the worktree, the way the survey task itself did: a read-only fetch of `https://github.com/simplexai-labs/PolyStrata` into **this repo's git objects** — `refs/poly/pr557`, `refs/poly/pr569`, `refs/poly/pr500` (the PR heads; the whole `a4bc58274`..`7b603259c` stack is reachable from `pr557`) — and the survey report copied from the local history (`git show saguaro/q1-up-poly-1207:REPORT-up-poly-1207.md`). No path outside the worktree was read, listed or written; the fetched refs stay local (nothing pushed), and the reviewer can diff every ported file against them (`git diff refs/poly/pr557 -- ...` does not apply across trees, but `git show refs/poly/pr557:engine/src/poly/basinkv.cu` does — the §4 fidelity diff used exactly that). The extraction copies live under `scratch/port-poly-basinkv/upstream/` (gitignored).

## 8. Open questions

1. **The wiring's selection width.** Our indexer pools at `idx_block` 4 and top-k's cells; the pool selects 16-token blocks. PR 557's reduce (max over each pool block's indexer blocks) is the bridge upstream built for exactly this — but whether our Qwen4's indexer scores transfer 1:1 onto the pool's per-KV-head plane (our scores are summed over indexer query heads; the pool's plane is `[n_kv, max_blocks]`) needs the wiring step's first experiment.
2. **`kv_mode` interaction.** Our streamed mode (1) already keeps an authoritative host copy with a device-side map; BasinKV's host tier is a different structure (quantized, block-granular, prefetch-driven). Whether the wiring replaces `kv_mode` 1 for long contexts or sits beside it (a mode 3) is a design call for that step — the report's P3 evidence (flat VRAM, NIAH) is the gate either way.
3. **The batch question.** Upstream v1 is single-sequence (`--batch 0`); our agent workloads are batched. PR 569 exists but is open; if the wiring must serve `--batch > 1`, that work rides with it.
4. **`SAGUARO_BASINKV_RESIDENT` sizing on our fleet.** Upstream's defaults (2048 tokens; 4+112+12 at B=16) are tuned for their models; our Qwen4's hot-slab bytes per layer (2 × W·B·H_kv·D·2 B) and the 9070 XT's flat-VRAM figure (13.7-14.3 GB at 505K) are the starting points, the KL/NIAH gate the verdict.
5. **The 1.3.6 CHANGELOG line** (the merge's, per the house rule) should carry: the BasinKV subsystem port, the `SAGUARO_BASINKV*` switches, and the wiring-pending state.

## 9. Bottom line

The item applies and is ported to the limit this host and the house's rules allow: the **whole BasinKV subsystem** (the pool, both index modes, both host quantizations, the lookahead prefetch, the graph-capturable decode, PR 557's QSA scorer path) lands byte-faithful under its own tests — CPU test green here, GPU test registered for every card class — behind a **default-off** switch with its seven reads classified and documented, credited in NOTICE the X13 way. The **model-side wiring** is the remaining L-sized piece, mapped integration-point by integration-point in §6, and it is the piece that owes the card the KL/NIAH gate; until it lands, the switch is inert by construction and the manager's card window for this step is `run.sh build` + `run.sh run` per class (§5).