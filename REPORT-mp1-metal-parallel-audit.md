# MP1 audit — Apple Silicon: what it takes for the Metal engine to answer several conversations at once

Read-only audit of Saguaro 1.2.6-dev (branch `saguaro/q1-mp1-metal-parallel-audit`, base `097e5758b`).
**No code changed, no GPU used, no tests run** — the plan names no test modules and forbids changes.
What follows is code-level analysis only; every claim carries a `file:line` anchor in this tree.

The subject is the Qwen3.8-Flash-Next Metal engine (`engines/qfn/metal`, program `saguaro-qfn`, built into
`build-metal/qfn` by `saguaro.py:2816-2830` / `engines/qfn/metal/setup_mac.py`) — not the older `maya-metal`
GLM engine in `src/metal` that `docs/METAL.md` describes. Ken's `--bench` on the M2 Max 32 GB
(QS QFN GSQ-RCO IQ3_S, 256K, no drafting): decode 10.5 tok/s, prompt 162/169 tok/s
(`docs/BENCHMARKS.md:29`), and the parallel rows say `(2, 4 not measured: this engine runs 1 answer at a
time)` — that string comes from `tools/maya_bench.py:780`, which prints it because the engine reported
`batch_slots=0` (places = `s.multi or s.batch or cfg_places`, `tools/maya_bench.py:750`).

---

## 1. How the CUDA/HIP batch path works (what Metal must one day speak)

**Server side** (`engines/qfn/serve/server.py`, extracted verbatim into `serve/qfn_engine.py` by
`tools/saguaro/extract_qfn_engine.py` — header `serve/qfn_engine.py:1-4`; never hand-edit the extract):

- `"parallel": N` in the config (or `--parallel N`) turns into the engine argument `--batch N`
  (`engines/qfn/serve/server.py:4077-4095`); the family gate is `PARALLEL_FAMILIES` in `saguaro.py:2212-2223`
  (qfn is allowed regardless of backend).
- The driver reads how many slots the engine actually runs from its INFO line:
  `self.batch = int(self.info.get("batch_slots") or 0)` (`server.py:1348-1352`) — an engine that says nothing
  is driven solo ("the engine runs one at a time").
- One `queue` per slot (`server.py:1369`), slot busy/held bookkeeping (`server.py:1380-1399`), and
  `generate_batched` (`server.py:2375`) drives one request: solo `GEN` while it is the only turn, then a
  `BGEN <slot> <max_new> …` handover into a free slot (`server.py:2564`), with `pick_slot` preferring the
  slot that still holds the prompt (`server.py:2980`, `_slot_holding` 2962) and refusal retries (#1994,
  `server.py:2235-2238`).
- Per-slot lines `BT / BDONE / BRP / BRA / BRE` (`server.py:937-938`); with the slot-admit machine
  (`slot_admit=1`, engine word at `engines/qfn/src/program/generate.cpp:13396-13410`) a BGEN is answered
  `BQ <slot> 1` at once and the admission reads the prompt **beside the decoding slots** on the slot's own
  lines (`BRP <slot> <done> <total> …` progress, `BRA <slot> 1 prompt= reused= read_ms= wait_ms=` when it
  starts, `BRA <slot> 0 cancel kept=<n>` when a stopped read keeps its part in the slot — G10
  `slot_keepread=1`).
- Request priority (R122: body `priority` / `X-Saguaro-Priority`) is a server-level rule — FIFO grant order,
  a LOW answer/read steps aside for a waiting higher one — and the batch half of it is the **priority cut**:
  a cut batch read keeps its part (`BRA 0 cancel kept=<n>`) and the next BGEN of that prompt continues in
  that slot (`serve/test_priority.py:1-22`, `server.py:1373, 2822-2833`). Slots themselves carry no engine-side
  priority; the engine just obeys `BSTOP <slot>` / `BYIELD`.

**Engine side** (`engines/qfn/src/program/generate.cpp`, one `main()`; `--batch`/`--slots` parsed at 3149-3150):

- Gate: `--batch` needs `--serve`, ≥ 2 slots, and no same-GPU layer split (`generate.cpp:5999-6005`).
  **There is no Metal arm in this gate** — see blocker B8.
- Slots are real sessions: for every stage, `o.batch` extra `SessionState`s are carved like the solo one
  (`generate.cpp:5999-6160`), sized by `session_bytes`, allocated with `cudaMalloc` under a
  `DeviceNote`, and — with `SAGUARO_ELASTIC_SLOTS` — backed through VMM in chunks from a per-device slot
  budget (`generate.cpp:6088-6135`, `qsa_set_host_elastic_slots` 6048, `SAGUARO_ELASTIC_IDLE` park-and-give
  6099-6108). ≤ `kVerifyMaxT` = 8 slots without `--batch-mtp` (`strata/kernels/verify_kernels.hpp:21`).
- INFO reports `batch_slots=… slot_cache=… batch_groups=… [slot_admit=1 slot_keepread=1]`
  (`generate.cpp:13396-13414`).
- `struct BSlot` (`generate.cpp:13901-13953`): the slot's next token `x`, position `p`, its own token list
  `ids` (the slot prompt cache `cached`), MTP proposal `draft`, checkpoint list, partial-read state, per-slot
  sampler stats anchors.
- The scheduler is `batch_step` (`generate.cpp:15323`): each step it builds a window from the active slots —
  rotating the start slot (`next_slot`), one row per slot (two with `--batch-mtp`), skipping slots held back
  by elastic-YARN/grow guards — then one call
  `ver.run_slot_rows(rows, S, tok, pos, …)` (`generate.cpp:15408`) and `ver.commit_slots(err)` /
  `commit_slot_prefixes` (`15465`). Per slot it emits `BT`, ends on `BDONE`, and (with `--batch-mtp`) drafts
  per slot on per-slot drafters. The serve loop dispatches `BGEN`/`BSTOP`/`BYIELD` at
  `generate.cpp:20238-20274` and steps between prompt chunks too (22761); `pump` runs the pipelined
  `--batch-groups` variant (20188).
- `Verifier` batch mechanics (`engines/qfn/src/core/verify.cpp`):
  - `init_slots` (3612-3648) takes the per-slot `SessionState` pointers, checks they are carved like the
    stage's, and allocates the batch commit staging.
  - `run_slot_rows` (4104-4214): `stage_batch` (3937-4061) validates the row layout (`batch_rows_error`,
    include `strata/core/batch_rows.hpp`), checks each row against **its slot's** `max_cells` and its elastic
    backed cells (P124w, 3949-3966), stages per-row tokens/positions/turbo/PLE rows, then launches the
    captured CUDA graph for the (rows,S) layout, `exec_bm_[bkey(rows,S,0)]` (4111), served layer-by-layer
    through the host doorbell loop (4150-4201) and sampled per row by `sample_rows` (4264-4277, per-slot
    `SamplerParams`, Philox counter = the row's position).
  - The graph itself is recorded by `record_window` with `batch_rec_=true`
    (`capture_batch` 3651-3693); in that mode the mixer state comes from the row's own slot:
    `slot_ss = [&](int t){ return batch_rec_ ? *slots_[brow_[t]] : ss; }` (verify.cpp:1249), and the per-layer
    kernels are the multi-row family — GDN: `gdn_conv_l2_multi` per slot group (1550-1560),
    `gdn_step_norm_multi` / `gdn_step_norm_groups` per slot (1597-1621); QSA: block scores/top-k/attention with
    each row's own indexer pools — `qsa_block_scores_rows` + `qsa_block_topk` + `qsa_decode_attn_batch_rows`
    (SAGUARO_BATCH_ATTN_ROWS, 1896-1913), `qsa_block_scores_slots` + `qsa_decode_attn_slots`
    (1915-1947), or the plain per-row loop over the row's slot pools (1948-1960); MoE: multi-row grouped
    experts + `native_moe_combine_multi` + `native_router_top10_multi`.
  - `commit_slot_prefixes` (4222-4262): one keep-prefix per slot (a rejected draft row never enters the
    recurrent state), committed by the captured `commit_bm_` graph; PLE history advanced per slot.
- Solo path for contrast: `Verifier::run` with one `ss_`; on **Metal the whole solo window hands over** to the
  Metal engine (`verify.cpp:2990-2996`), as do the logits read (3467, 4742) and the commit (3537). The batch
  trio (`run_slot_rows`, `init_slots`, `commit_slot_prefixes`) has **no such hook** — blocker B3.

---

## 2. How the Metal path is built, and where "one conversation" lives

**Build** (`engines/qfn/metal/CMakeLists.txt`): macOS only (18-20). The engine is the **shared QFN host
sources, unchanged** (`../src/core/…`, `../src/program/generate.cpp`, `../src/prefill/prefill.cpp`,
lines 92-129), compiled against `include/metal_compat` — a CUDA-runtime façade (allocations become
`MTLBuffer`s, streams become command-queue + open command buffer + `MTLSharedEvent` timeline, CUDA graphs
become recorded dispatch lists re-encoded per launch, `strata/gpu/runtime.hpp:1-14`,
`src/gpu/runtime.cpp:1-14`) — over the Metal device runtime `src/gpu/runtime.cpp` and the kernel library
`src/engine/*.cpp` + `kernels/*.metal` (MSL compiled at run time). Entry points with no Metal port stop the
engine with their name (exit 86): `src/engine/stubs.cpp` (generated, 256 stubs), `stubs_0145/023/144/gyro/
saguaro.cpp`, `missing.cpp:15-22`.

**The three handover points** (the shared host code keeps running; the device work is the window's):

- Decode window: `Verifier::run` → `window_run` (`verify.cpp:2992-2995`), logits → `window_copy_logits`
  (3467-3477), commit → `window_commit` (3537-3538). Implementation:
  `engines/qfn/metal/src/engine/window.cpp` — the GGUF's shard 1 is mmap'd and wrapped no-copy as one
  `MTLBuffer` (weights read where they lie; unified memory), **one window = one command buffer** as a
  dependency graph (`run_ds`: `cx_->run_graph(c.ds)`, or with SSD streaming `run_graph_seg` in 48 segments
  with a host turn after every MoE router — `stream.h:9-12`, `window.cpp:1246-1248`), encoded once per
  (T, head, history-parity) and cached with only the positions patched (`wcache_`, `window.cpp:286-291`).
- Prompt read: `Prefill::init` → `window_ensure`, `Prefill::run` → `prompt_run` (`prefill.cpp:1537-1543`,
  6229-6236; `window.cpp:2729-2774` — chunks through the window's prompt chain / GEMM path).
- MTP drafter: `MtpDrafter::load/prefill/draft` → `mtp_load/mtp_prefill/mtp_draft`
  (`mtp.cpp:273-283, 1509-1513, 1734-1746`; `window.cpp:2702-2728`), a draft layer **beside that window**
  with its own lazy K/V (`mkq_…`, `window.cpp:1710-1711`).
- Conversation save/park/restore: checkpoints read/write the **window's** state (`verify`
  `conversation_state.cpp:170-250` → `window_checkpoint_save/restore/check`, `window.cpp:2668-2693`,
  1525-1601) — this is the 1.2.5/1.2.6 Mac fix (CHANGELOG "Conversations keep on Metal").

**Where the single-conversation assumption lives** (the plan's "one K/V, one state, one command buffer"):

1. **One decode window per process**: `window.cpp:2623-2630` — `g_the_window`, comment says it outright;
   every free function routes to it (`window_run` 2659, checkpoint 2668-2693, `prompt_run` 2743,
   `mtp_draft` 2779-2783).
2. **The conversation state is inside that one Window, not in the `SessionState` the batch machinery
   switches**: `window.cpp:5-9` ("the engine's SessionState buffers are not used by it, except the PLE token
   window and table"). The state members: `gst_` (GDN recurrence), `ghist_[2]` (conv histories),
   `kq_/vq_/ksc_/vsc_/tail_/dead_/pooled_` (per-QSA-layer K/V, scales, pooled index keys),
   `pleHist_`/`ple_hist_`, `hp_`/`pend_fold_` (`window.cpp:250-257, 329-335`), the drafter's `mkq_…` (380).
   Allocated per layer at `window.cpp:573-590` (48 layers: `l%4!=3` → 36 GDN; `l%4==3` → 12 QSA).
3. **One command buffer per window, and the streaming handshake serves exactly one window at a time**:
   the per-layer cut reads `cut_ids_ ? cut_ids_ : ids_` and `seg_T_` — one window's routed ids (`window.cpp:304-327`;
   `stream.h:9-12`). Two concurrent windows cannot share that host turn; they must be rows of **one** window.
4. **The MSL kernels assume rows of one sequence**: `kernels/qsa.metal:40-43` (`QsaArgs{pos0, pos_base,
   max_cells, n_tok}`), and everywhere `cell = a.pos0 + uint(t)` (104-125, 163, 195, 285, 352) — the row's
   cell and absolute position follow one contiguous sequence, and the layer's K/V/indexer buffers are the
   single bound state sets. The MoE/router/gemv kernels already take `n_tok` rows (`MoeArgs`/`GemvArgs`,
   `window.cpp:58-63`; `moe.metal`) — rows-per-window is not the problem, **per-row state is**.
5. **The MTP drafter is global to that window**: `g_window` + `mtp_load` (one drafter),
   `window.cpp:2702-2728`; the per-slot drafters the batch path builds (`generate.cpp:6295-6306,
   10700-10719`) all hand over to the same object (`mtp.cpp:273-283`), so `--batch-mtp` on Metal would make
   every slot draft the same conversation.

---

## 3. The exact blockers

**B1 — one `Window` per process.** `window.cpp:2623-2630`. Everything (decode, prompt, drafter, checkpoints,
vision M-RoPE staging `window.cpp:401-419`) routes to `g_the_window`. Two conversations need ≥ two state sets.

**B2 — the batch path's per-slot state is `SessionState`; on Metal it is dead.** The slots carved at
`generate.cpp:5999-6160` and the pointers handed to `init_slots` (`generate.cpp:10722-10733`,
`verify.cpp:3612`) drive the batch kernels via `slot_ss` (`verify.cpp:1249`) and `stage_batch`
(`verify.cpp:3950-4050`) — but the Metal window reads none of those buffers (`window.cpp:5-9`). Even with
every kernel ported, the batch window would run on state the window never touches. Corollary: the slot
prompt-cache machinery that copies the main session into a slot session
(`direct_slot_copy`, `generate.cpp:14136-14170`) is a `SessionState`→`SessionState` device copy — a no-op for
the window; slot-cache reuse must move to checkpoint-shaped copies of the window's own state
(`window.cpp:1525-1601`, `checkpoint_sizes` 1571-1576).

**B3 — no Metal handover on the batch trio.** `run_slot_rows` `verify.cpp:4104` (launches captured graphs
`exec_bm_` at 4111), `capture_batch` 3651, `commit_slot_prefixes` 4222/4245, `sample_rows` 4264 (calls
`strata::kernels::sample_tokens`, a stub: `stubs.cpp:323`) — versus the solo handovers at 2992/3537/3467.

**B4 — every multi-row/batch kernel the batch window records is a stub on Metal** (calling one prints
"… has no Metal implementation yet" and `_Exit(86)`, `missing.cpp:15-22`). The record_window batch branches
hit, among others: `gdn_conv_l2_multi` (`stubs.cpp:209`, called `verify.cpp:1557`), `gdn_step_norm_multi`
(`stubs.cpp:215`, `verify.cpp:1617`), `gdn_step_norm_groups` (`stubs_0145.cpp:128`, `verify.cpp:1608`),
`qsa_block_scores`/`qsa_block_topk` (`stubs.cpp:299/301`, `verify.cpp:1951-1953`), `qsa_decode_attn_batch`
(`stubs.cpp:302`, `verify.cpp:1943/1957`), `qsa_block_scores_rows` + `qsa_decode_attn_batch_rows`
(`stubs_0145.cpp:132/133`, `verify.cpp:1907-1913`), `qsa_block_scores_slots` + `qsa_decode_attn_slots`
(`stubs_144.cpp:60/62`, `verify.cpp:1931/1938`), the batched commit kernels `gdn_commit_layers` /
`native_qsa_indexer_append_steps_layers` (`stubs_144.cpp:26/28`, `verify.cpp:2743/2772`),
`native_qsa_indexer_append_steps` (`stubs.cpp:284`), `kv_append_q8_steps` (`stubs.cpp:230`),
`native_qsa_indexer_append_batch` (`stubs.cpp:283`), `native_router_top10_multi` (`stubs.cpp:292`),
`native_moe_combine_multi` (`stubs.cpp:270`), `moe_grouped_s2` (`stubs.cpp:250`), `shared_expert_multi`
(`stubs.cpp:327`), `qsa_step_fill` (`stubs.cpp:307`, `verify.cpp:4001`), `embedding_gather`
(`stubs.cpp:192`), `sample_tokens` (`stubs.cpp:323`). The window's own kernels
(`kernels/*.metal`, `src/engine/msl/*`) implement none of these entry points — the solo decode path simply
never calls them.

**B5 — per-row state is not just a kernel change.** `qsa.metal` rows derive cell/pos from one `pos0`
(anchors above) and read one bound K/V set per layer; the CUDA design gives the kernels **arrays of per-row
pool pointers** (`QsaAttnPoolsRows`, `verify.cpp:1898-1913`). The MSL arg structs and the window's per-layer
binding need the same, plus per-row positions/cell lists; `wcache_` (`window.cpp:286-291`) must key on the
slot set, not only (T, head, hp).

**B6 — the SSD-streaming handshake serves one in-flight window** (`stream.h:9-12`,
`at_cut`/`cut_ids_`/`seg_T_`/`predL_` `window.cpp:296-327`). A single **batched** window fits it unchanged
(one host turn per layer, the window's rows' ids at `ids_`), but two independent windows cannot interleave —
this forces the one-window-with-N-state-sets shape and rules out "just run two `Window`s".

**B7 — one global MTP drafter** (`window.cpp:2702-2728` + `mtp.cpp:273-283` binding every `MtpDrafter` to
it). Per-slot drafting needs per-slot draft state (`mkq_…` sets, `dout_/dprob_` round buffers).

**B8 — nothing refuses `--batch` on Metal, so today `--parallel` on a Mac is a crash loop, not a no-op.**
The off-gate (`generate.cpp:5999-6005`) has no Metal arm; the slot carve, `init_slots` and the
`batch_slots=` INFO (13396) all run through the `metal_compat` shim (`host_alloc`/`cudaMalloc` are real
`MTLBuffer`s), `elastic_slots_mode()` returns lean=1 on Metal (`generate.cpp:232-243`, VMM compiled out
`vmm.cpp:4`). The engine then accepts its first `BGEN`, `batch_step` (`generate.cpp:15323`) →
`run_slot_rows` (`verify.cpp:4104`) → `stage_batch`/`capture_batch` → the first B4 stub → `_Exit(86)`.
(The driver side is honest about a 0-slot engine — `server.py:1348-1352` — but that never gets said,
because the engine *claims* slots and then dies. Claim derived from the code paths above; not run — no Mac
here, and the plan forbids GPU runs.)

**B9 — process blocker: no CI touches this engine.** `.github/workflows/macos.yml` builds **maya-metal**
only (72-84); `docs/METAL.md`'s parity gates are that other engine's. The QFN Metal engine broke silently
once already in 1.2.5 (the `STRATA_*`→`SAGUARO_*` rename: `7aee4a31d` "so the Metal engine compiles again",
`d2ac2bcae`, `f7f654685`). Any porting work needs this job first, or it lands unmeasured.

---

## 4. Phased plan (smallest first)

**P0 — honest refusal (should land regardless, hours).** One branch in the `--batch` gate
(`generate.cpp:6001`): on `SAGUARO_GPU_METAL`, warn "not in the Metal build yet" and set `o.batch=0`. The
server then prints "the engine runs … one at a time" (`server.py:1352`) and `--bench` keeps saying
"(2, 4 not measured)" instead of the B8 crash loop. No server change (the driver already handles it);
no `serve/qfn_engine.py` edit — if an INFO word ever changes, re-extract via
`tools/saguaro/extract_qfn_engine.py`.

**P1 — slot the Window (state only, no new kernels).** Move the per-conversation members (B2's list:
`gst_`, `ghist_[2]`, `kq_/vq_/ksc_/vsc_/tail_/dead_/pooled_`, `pleHist_`/`ple_hist_`, `hp_`/`pend_fold_`,
`last_*`, and with drafting the `mkq_…`/round buffers) into a `ConvState` struct; `Window` owns
`vector<ConvState>` with slot 0 = today's, the rest allocated `alloc_lazy` per its session's `max_cells`
(exactly the 1.2.5/1.2.6 lazy-K/V scheme, `window.cpp:579-588`). Add the missing handover: a Metal branch in
`Verifier::init_slots` (`verify.cpp:3612`) → `window_init_slots(slots)`; checkpoint save/restore/check take a
slot index (the shared-side hooks at `conversation_state.cpp:170-250` just gain the parameter). Weights
`W_`/`Q8_`, scratch, the arena and the prompt path stay shared (they are conversation-independent; the
prompt path keeps using slot 0 until P4).

**P2 — two conversations at once: interleaved single-token steps.** Implement `run_slot_rows` for Metal as
`window_run_slot_rows(rows, S, tok, pos)`: for each active slot, encode its cached T=1 window with **that
slot's** `ConvState` bound (`wcache_` keyed by slot), run it, sample with the window's own head pick, commit
via the existing per-window `commit(n_keep)` — all inside one `batch_step`. No MSL kernel is added: the
dispatches already take the state buffers as arguments; each slot gets its own cached dispatch list.
`batch_step`, `BSlot`, the `BGEN/BQ/BRP/BRA/BT/BDONE/BSTOP` protocol, slot priorities, the G10 read-keep,
`pick_slot` reuse — all unchanged, they are protocol-level and backend-blind.
Expected shape: both conversations answer together at roughly half rate each (the GPU still serializes
windows), but each finishes ~as fast as serial, the expert arena warms across both, and everything the
CUDA batch path carries (slot cache, per-turn reuse, priority step-aside, per-slot stats) comes for free.
Gate like `metal_model_window` (GLM's parity table, `docs/METAL.md:88-94`): two interleaved chains equal two
solo chains, greedy bit-exact.

**P3 — batched decode kernels (the throughput step).** Make rows carry separate state, porting CUDA's
per-row families to MSL:
- `kernels/qsa.metal` (+ `qsa_prompt.metal`, `qsa2.metal`): replace `cell = pos0 + t` (40-43, 104-125, 163…)
  with per-row cell/abs-pos arrays and per-row state-base pointers (a device uint64 array, read like CUDA's
  `QsaAttnPoolsRows` at `verify.cpp:1898-1913`); the score/top-k/attend loops are already row-parallel.
- GDN (`gdn.metal`): per-row (state, conv-history, gate/beta offset) groups — mirror `verify.cpp:1550-1621`
  (one dispatch per row group per layer is already what the CUDA lean path records).
- Router/MoE/shared: already `n_tok`-row — feed the union of the slots' top-10 ids through the same
  streaming pass (one arena read per layer for all rows is the actual win on a 32 GB Mac); the sampler
  (`sample.metal`, `lsmp_`) gains S rows with per-row `SamplerParams` (the `slot_sp_` shape,
  `verify.cpp:4264-4272`).
- `window_run_slot_rows` then encodes **one** window with S rows in one command buffer; the segment/streaming
  path (`at_cut`) is unchanged because the ids it hands the host are the batch window's own.
Row cap: `MAXT=8` (`window.cpp:55`) matches `kVerifyMaxT=8` — up to 8 slots, or 4 with `--batch-mtp`'s two
rows/slot (`generate.cpp:15361-15372`), with no new ceiling anywhere.

**P4 — prompt reads beside decoding slots on Metal.** Point the admission path at a slot's `ConvState`:
`Prefill::init/run` hooks (`prefill.cpp:1537/6229`) take a slot, so the engine's slot-admit machine
(`generate.cpp:17056-17075`: `BQ 1`, `BRP`, `BRA`, keep-on-cancel) works on Metal — a long prompt streams
in while other slots decode (two command buffers on two streams; the runtime already has streams +
shared-event waits, `runtime.cpp:11-14`). Mind the arena: the streaming prompt path already reserves its
own region (`prompt_bytes`, `stream.h`/`window.cpp:313`).

**P5 — MTP and memory polish.** Per-slot drafter state (split `window.cpp:2702-2728` + `mtp.cpp` hooks by
slot), `--batch-mtp` verify windows, per-slot park/keep with the conversation cache (give a parked slot's
lazy pages back through `purge_device_allocations`, `window.cpp:49`), and per-slot M-RoPE/YaRN state
(single `mrope_` table `window.cpp:404/414-419` and single RoPE table 563-570 assume one conversation —
needed before pictures or YaRN re-rotation work beside a second slot).

---

## 5. Memory on a 32 GB M2 Max (Ken's case: IQ3_S, 256K, streamed experts) and elastic K/V

Per-conversation state the Metal window actually holds (from `window.cpp:573-590, 538`, geometry: 36 GDN +
12 QSA layers, `N=2560`, `TOPK=10`):

| Piece | Bytes | Anchor |
| --- | ---: | --- |
| GDN recurrence, eager | 36 × 4·128·48·128 = 113.25 MB | `window.cpp:575` |
| GDN conv history, eager (×2 parities) | 36 × 2 × 4·10240·3 = 8.8 MB | `window.cpp:576-577` |
| PLE history | 4·9·10240 = 0.37 MB | `window.cpp:538` |
| indexer tail+dead ×12 | ~30 KB | `window.cpp:586-587` |
| QSA K/V + scales, **lazy** | 12 layers × 1056 B/token = **12.4 KiB/token**; 3.32 GB *virtual* at the 256K ceiling, resident follows the cells written | `window.cpp:579-588` |
| MTP draft layer (if `--mtp`) | its own lazy K/V + tail/dead | `window.cpp:1710-1711` |

Measured today on the same M2 Max 32 GB, 1.2.6 (CHANGELOG, "Apple Silicon (Qwen3.8-Flash-Next)" block,
lines ~94-107): at the 256K ceiling the lazy K/V took what was 3.7 GB of always-resident cache down to
page-by-page backing — after a short request the Metal buffers are **6.3 GB instead of 9.9** and the process
footprint **14 GB instead of 18** (**16 GB after a 21K-token conversation**); the Monitor's `act` residual on
a 32 GB Mac is ~2.5 GB. The expert arena is sized by `arena_budget.h:1-17` (keep ≥ max(7 GB, 15 % of RAM),
−0.5 GB for the PLE row cache, −1 GB under the GPU working set, filled in steps re-checking free memory) —
decode at 10.5 tok/s is SSD-read-bound with most experts outside (`docs/METAL.md:47-49`, stream design
`stream.h:1-16`).

What a second conversation costs, phase by phase:

- **P2 (interleaved): ≈ +122 MB eager** (a second `ConvState`'s GDN/PLE/tails) **+ 12.4 KiB/token × that
  conversation's length** (lazy), plus host-side dispatch caches. The arena is re-planned at start
  (`arena_budget.h`), so the arena simply starts ~0.15 GB smaller — a few % off the expert hit rate, partly
  paid back because both conversations share the arena and overlapping routing hits resident slots.
- **The tempting wrong shape — a second `Window` — does not fit**: it would duplicate the ~2.5 GB of scratch
  (and its own arena). One window with N state sets is the only 32 GB-sized option (also forced by B6).
- **P3 (batched rows): ~no new memory** — same rows/scratch buffers (`MAXT=8` already sized), one arena
  pass per layer for all rows; that is where total tok/s can beat one conversation on a Mac bound by expert
  streaming rather than by FLOPs.
- 256K × 8 slots would be 8 × 3.32 GB *virtual* lazy K/V + ~1 GB eager — fine as address space on unified
  memory; real RAM follows written cells and macOS compresses the idle part. On 32 GB, plan 2–4 slots and
  treat the arena re-plan (P5 park/idle) as the pressure valve.

**How elastic K/V applies.** On CUDA, slots are elastic in the VMM sense: `SAGUARO_ELASTIC_SLOTS=2` carves
K/V per slot from a per-device budget in growable chunks, with `SAGUARO_ELASTIC_IDLE` parking idle slots and
giving their memory back to the expert cache (`generate.cpp:6048, 6088-6135`), and `stage_batch` refuses rows
reading past a slot's backed cells (P124w, `verify.cpp:3954-3966`). Metal has **no VMM** (compiled out,
`vmm.cpp:4`; `elastic_slots_mode()` caps at lean, `generate.cpp:232-243`), and does not need it: the 1.2.5/1.2.6
`alloc_lazy` K/V (`window.cpp:579-581` — every cell is written before anything reads it) *is* the elasticity,
page-backed by macOS, with `purge_device_allocations` as the give-back channel. So P1 slots inherit elasticity
for free — a new slot costs the eager ~122 MB until it writes tokens; what must be ported is the *policy*, not
the mechanism: cell bounds stay checked (`verify.cpp:3949-3953`), and idle-slot parking/give-back becomes the
P5 checkpoint-park + purge, not `SAGUARO_ELASTIC_IDLE` (a no-op on Metal).

---

## 6. What can be tested off-Mac, what needs the Mac

The mangonel agents run Linux with no Metal. Split:

**Run anywhere (CPU only, no GPU, this machine included)** — these pin the *protocol and shape* the Metal
engine must satisfy, so they are the regression net for P0/P1/P2 host-side work:

- `engines/qfn/serve/test_parallel.py` — driver vs a scripted GEN/BGEN/BT/BDONE/BADM/BSTOP engine.
- `engines/qfn/serve/test_slot_admit.py` — `BQ/BRP/BRA/BRE` admission machine, G10 `BRA 0 cancel kept=`.
- `engines/qfn/serve/test_parallel_yield.py`, `test_slot_alloc.py`, `test_slots.py`,
  `test_batch_stats.py`, `test_perreq_stats.py`, `test_admit_order.py`, `test_replicas.py` — yields beside
  slots, allocation, stats lines.
- `serve/test_priority.py` (top level) — R122 priorities incl. the batch keep-words (`slot_keepread`,
  `layer_pause`); a Metal engine that later speaks these words can be added to its scripted set.
- `tools/test_bench.py` — the `--bench` places logic and the "(N not measured: this engine runs X answers at
  once)" line (`:528, :638`).
- `engines/qfn/tests/core/batch_rows_test.cpp` — the batch row-layout rules (header-only, CPU; compile
  directly with `g++`, the full QFN build needs CUDA).
- `engines/qfn/metal/tests/arena_budget_test.cpp` — the arena sizing arithmetic, explicitly "No GPU: plain
  arithmetic" (`:1-3`); `metal/CMakeLists.txt:18-20` refuses non-Apple, so compile it standalone.

**Need real Apple Silicon** (contributor Macs; GitHub's runners are not enough for this engine):

- Everything under `engines/qfn/metal`: the build itself (`CMakeLists.txt:18-20` macOS-only, needs
  `METAL_CPP_DIR` + the pinned llama.cpp ggml), all `tests/*_parity.cpp` / `token_chain` / `prompt_chain`
  (they run MSL through `mtl_rt`), and any new MSL from P3.
- P2/P3 acceptance: interleaved/batched decode **equals solo decode** (greedy bit-exact; GLM's Metal gates,
  `docs/METAL.md:88-94`, are the template: streamed = batched within 1e-5, windows = plain decoding),
  `--bench` with 2/4 places, a 32 GB memory-pressure soak against the arena rules (`arena_budget.h`'s panic
  history), two-slot SSD-streaming throughput, save/park/restore per slot, and a `--serve` parallel soak.
- P4/P5 concurrency and drafter parity: Mac-only, same reasoning.

**CI gap to close first (B9):** `macos.yml` builds only maya-metal (72-84). A job mirroring
`saguaro.py:compile_engine_metal_qfn` (`:2816-2830` — download metal-cpp, `cmake -S engines/qfn/metal
-DMETAL_CPP_DIR=… -DSAGUARO_GGML_DIR=<pinned llama.cpp>`, build the `strata` target) plus the GPU-free test
(`arena_budget_test`, §6) would have caught the 1.2.5 S11 breakage
(`7aee4a31d`). GPU parity needs Apple7 silicon; GH's virtual Macs don't offer it reliably (the workflow
itself probes for it, `macos.yml:29-63`), so parity gates stay contributor-Mac territory.

---

## 7. What changed / files / tests in this session

- **Changed:** nothing but this report (read-only audit per the plan; no code, no docs touched).
- **Read (main):** `engines/qfn/metal/{CMakeLists.txt, setup_mac.py, include/strata/gpu/runtime.hpp,
  include/metal_compat/cuda_runtime.h, src/gpu/runtime.cpp, src/engine/{window.cpp, stream.h,
  arena_budget.h, missing.cpp, stubs.cpp, stubs_0145.cpp, stubs_144.cpp}, kernels/qsa.metal}`,
  `engines/qfn/src/{program/generate.cpp, core/verify.cpp, core/conversation_state.cpp, core/mtp.cpp,
  prefill/prefill.cpp}`, `engines/qfn/serve/server.py`, `serve/{qfn_engine.py, test_priority.py}`,
  `tools/maya_bench.py`, `.github/workflows/macos.yml`, `docs/{METAL.md, BENCHMARKS.md}`, `CHANGELOG.md`,
  `saguaro.py`.
- **Tests run:** none — the plan names no test modules and rules out GPU runs; the off-Mac lists in §6 are
  recommendations for the implementation phases, not runs performed here.

## 8. Open questions

1. **Target:** "2 conversations at ≈ solo each" or "total tok/s up"? On the streaming 32 GB Mac decode is
   SSD-bound (10.5 tok/s), so P3's gain depends on how much two conversations' routings overlap. A cheap
   measurement before writing MSL: log the arena hit bytes of two alternating solo conversations
   (`SAGUARO_METAL_STUBS=log` aside, the stream report `window.cpp:314-321` already prints per-window-class
   timing) and compute the union-of-top-10 read growth at 2 vs 1 rows.
2. **Slot count to build for:** 2 is what the bench row asks; `MAXT=8` allows 8 (or 4 with `--batch-mtp`) —
   more `wcache_` host memory and more arena pressure per slot argue for 2–4 on 32 GB.
3. **Slot prompt-cache mechanism:** memcpy-style swap of `ConvState`s (~122 MB + backed KV per switch —
   tens of ms on unified memory) vs. pointer-rename of the state sets; the latter is nearly free but every
   cached dispatch list must bind through an indirection first.
4. **Vision + YaRN beside a second slot** (single `mrope_` and one RoPE table, §4 P5): are picture turns and
   YaRN-re-rotated conversations expected in the first Mac-parallel targets, or acceptable solo-only in v1?
5. **P0 timing:** land the honest refusal in the next release regardless of the port, so `--parallel` on a
   Mac degrades to "one at a time" instead of the B8 crash loop? (This audit says yes.)
6. **Parked-slot memory give-back:** park already writes checkpoints through the window
   (`conversation_state.cpp:170-250`); should a parked slot also `purge_device_allocations` its lazy K/V and
   hand the arena room (Mac twin of `SAGUARO_ELASTIC_IDLE`), and at what pressure threshold (the
   `arena_budget`/memory-pressure readings from `466962d1b` exist)?
