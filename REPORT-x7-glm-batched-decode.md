# REPORT - X7: GLM batched decode on the layer split (elastic contexts)

Plan: `PLAN-x7-glm-batched-decode.md`. Branch `saguaro/q1-x7-glm-batched-decode`, base dev `c13dfb561`.
Commits: `f1bf3bb86` (host rules + CPU tests), `6150d99ea` (engine glue + docs), this report.

`docs/PERF-LEDGER.md` and `logs/strata/FUTURE-IMPROVEMENTS.md` are **not present in this worktree**
(same note as the X4 report), so the ledger cross-check and the "may win on other cards" entry could not be
read or written here - carried as open questions. Nothing was run on a GPU; every command here was CPU-only.

## 1. What the plan asked, and what the code shows

"First: the MULTI_MTP windows and the rows paths write K/V without seq_grow - make them grow the elastic
context; then check every path is reachable with our config (kv-streaming? shadow cache?) and list the switch
set for the card A/B."

The audit confirms the gap exactly:

* The elastic contexts (`SAGUARO_GLM_ELASTIC`, on by default since 1.2.5, `glm_multi.cu`) reserve a context's
  address space and **back it granule by granule as positions are written** (`seq_grow`, stepping 256 positions
  ahead - `el_step_positions`). The single-token paths back before they write: `fast_layers` and `fast_mtp`
  both run `if (!el_.empty() && !seq_grow(seq_index(), p + 1, err))` (glm_fast_path.cu:7756, :8126), and the
  pipelined `multi_issue` binds the sequence first (glm_multi.cu:1281) so that grow names the right sequence.
* The batched-rows paths bind **no** sequence and run **no** `fast_layers`: `rows_bind` (glm_rows.cu) did
  `kv_pin` + `pool_reserve_seq` only, `rows_bind_win` / `mtpw_draft_queue` (glm_mtp_rows.cu) likewise. A row's
  `dsa_prep` writes the latent cache, the pooled indexer keys and the streamed host rows at its position - on
  the elastic state, positions past the last backing are **unbacked address space**. Before this change a
  batched step was safe only while the conversation's last token-path step had stepped the backing ahead of
  it; with a budget-tight card (`seq_grow` falls back to backing *exactly* the asked positions when the step
  does not fit) or a long rows-only stretch, the rows write unbacked VA.
* The `SAGUARO_GLM_MULTI_MTP` windows are worse: a window writes `W` consecutive positions in one step and the
  NextN block's cache rows + draft chain write up to `2W - 3` positions past the round's start; and the
  window scheduler (`use_win`, generate.cpp) called `elastic_room` **never at all** (the plain-rows and the
  per-request paths call it per request), so the budget was never asked for a round's writes.

## 2. What changed

### Step 1 (`f1bf3bb86`) - host-side rules, CPU-tested

`include/maya/core/mtp_rows.hpp` (the file the multi-mtp host rules already live in) gains the back-until
arithmetic, in the same "kept apart so they can be tested without a GPU" spirit:

* `mtp_rows_back_tokens(p, counts)` - a window's rows at `p .. p + counts - 1`: first position past them.
* `mtp_drafts_back_tokens(p0, keep, drafts)` - after a commit at `p0`: the block's cache rows `p0 .. p0 + keep - 2`
  and the draft chain `drafts` steps from `p0 + keep - 1`: first position past everything they write.
* `mtp_round_back_tokens(p, W)` - what a whole round at `p` (widest window `W`, longest answer `W - 1` drafts)
  can write: `p + 2W - 2`; the scheduler's price for a request before a window is issued.

`tests/core/mtp_rows_test.cpp`: table checks for all three, plus the load-bearing property -
**a round backs every window and answer it can carry** (`rows_back`/`drafts_back` <= `round_back` for all
`W <= 8`, all legal `k`, `d`). `mtp_rows_test: all passed` (g++ 13 `-std=c++20 -Iinclude`, CPU only).

### Step 2 (`6150d99ea`) - `SAGUARO_GLM_ROWS_ELASTIC` (off by default)

* `Glm5Model::seq_grow_rows(s, tokens, err)` (glm_multi.cu, declared next to `seq_grow_all`): `seq_grow` plus
  the counters `rows_el_grows_ / rows_el_positions_` (glm_model.hpp) and the INFO line that proves the feature
  ran: `glm rows elastic: CUDA<d> the batched rows backed N more positions of sequence s (g grows, p positions
  in all)` - once per sequence's first grow, then every 64th grow. No-ops when `el_` is empty (static carve).
* `Glm5Model::rows_elastic_setting()` (glm_rows.cu) reads `SAGUARO_GLM_ROWS_ELASTIC` (unset/0 = off).
* `rows_bind` (covers `multi_rows` and `multi_issue_rows`, run on **every part**): backs the row's position
  (`mtp_rows_back_tokens(r.p, 1)`) before the existing `kv_pin`, mirroring `fast_layers`' grow-then-pin order.
* `rows_bind_win` (every part, per conversation): backs the whole window span (`p + k`), and with
  `--kv-streaming` pins the host copy's rows to `p + k - 1` - `rows_bind`'s pin only covered the window's
  **first** row, so rows t >= 1 wrote unregistered host granules (P125g gap, fixed under the same switch).
* `mtpw_draft_queue` (last part): backs through `mtp_drafts_back_tokens(p0, keep, d)` before the cache rows /
  draft rows write, and pins the same span - the draft **rows** never pinned past the cache rows, while each
  `fast_mtp` step (`SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS=0`) pins its own position. (`d`'s computation moved a few
  lines up; no other change to the loop.)
* generate.cpp: `elastic_room(g, ahead)` takes how far past the request's next position its next step can
  write - existing three call sites pass `2` (identical arithmetic to before); the window path's ready-list
  keeps `max(2, min(mtp_round_back_tokens(0, setting + 1), max_ctx - 1 - pos))` of budget per request before a
  window joins a group (off: the check is skipped entirely - the pre-change scheduler). The context clamp
  matters near `max_ctx`: `mtp_rows_count` caps a window at `room` and the `nd` clamp (generate.cpp:3345)
  caps the draft chain at `max_ctx - 2`, so `seq_grow` there can never hit its
  "positions exceed the context" error; the price is the nearer of round-width and context.

**Why off is bit-identical:** every new call is guarded by `rows_elastic_setting()`; off, the rows/window code
runs exactly the previous statements (one untaken branch), the scheduler's window loop runs no check, and the
three touched `elastic_room` calls carry the same `+2` as before. `seq_grow_rows` itself never maps when the
positions are already backed (`seq_grow` returns at `tokens <= e.tokens`), so even ON the switch only maps
pages - it cannot change any logits.

### Docs

`docs/SETTINGS.md`: a `SAGUARO_GLM_ROWS_ELASTIC` row beside the other batched-decode switches (the C++
development switches are not in `tools/test_settings_doc.py`'s `ENGINE_CHECKED` list - their house rule is the
SETTINGS row + source comments; the test passes with the new row). `CHANGELOG.md`: one bullet in the 1.2.9 draft.

## 3. Reachability of the paths under our config

Entry conditions (unchanged by this work, verified by reading the gates):

| path | gate | elastic grow after this change |
|---|---|---|
| one GPU, `SAGUARO_GLM_SEQS>1`, batched step | `model.rows_ok()` (rows_ allocated at context init whenever `n_parts_==1`, glm_multi.cu:1243) | `rows_bind` per step |
| split, `SAGUARO_GLM_SPLIT_ROWS=k` | `split_rows_ok()` + per-part rows_ | `rows_bind` per part in `multi_issue_rows` |
| windows (`SAGUARO_GLM_MULTI_MTP=d`) | `mtpw_ok()`: rows_ + mtpw_ every part, NextN block on the last, `--parallel`, no `--dflash`; `n_run <= SAGUARO_GLM_MULTI_MTP_MAX` | `rows_bind_win` every part + `mtpw_draft_queue` last part + scheduler round price |
| multi bench (manager GPU harness in generate.cpp) | bench mode | same engine-side grows (it does not call `elastic_room`; budget headroom is its own concern) |

* **kv-streaming (`--kv-streaming` / G21)**: reachable with the rows (rows_dsa resolves each row's own map;
  ROWS_ATTN resolves a conversation's run in one call). The ring layout is handled by `seq_grow` itself -
  `el_need_bytes` follows `glm_kv_ring_backed` and `seq_grow` refreshes every map's `ctl[kKvCtlBacked]` clock
  via `kv_ctl_ring` - so backing a streamed ring through `p + k` / the draft chain is the same single call.
  The streamed **host** rows needed their own fix, which was the missing `kv_pin` for window rows t >= 1 and
  for draft rows (both now covered under the switch).
* **shadow cache (`SAGUARO_GLM_CONV_*`)**: the conversation switches only feed expert-residency hints
  (`shadow_running_set`, route tags via `row_seq_`); they touch no cache-position machinery, so the rows paths
  stay reachable beside them and this change is orthogonal. Card-verify as part of A/B (below).
* **P40 / sm_61 (first class)**: the change is host-only - no new device code, no new intrinsic, no new CUDA
  API name (`check_pre75` and `check_hip_compat` pass). The CUDA 13.1 toolkit in this box cannot even target
  sm_61, so an sm_61 **compile** is on the manager's list; the rows kernels' runtime gates decide P40 behavior
  (`gf::mla_rows_ok` needs compute 8.0 + kv_lora 512, so on a P40 `SAGUARO_GLM_ROWS_ATTN` steps down to
  one-launch-a-row attention while `mv_nt` batching, `SAGUARO_GLM_ROWS_BATCH` / `_SKIP_EMPTY` /
  `SAGUARO_GLM_GROUP_EXPERTS` remain - confirm on the card).
* **HIP**: the grow lives in `seq_grow`, which since G20 runs on ROCm's VMM (`SAGUARO_GLM_HIP_VMM`); where the
  build has no VMM the state is static (`el_` empty) and `seq_grow_rows` no-ops. `check_hip_compat` passes.
* **MTPW_CREWS** (`SAGUARO_GLM_MTPW_CREWS=1`): the per-part workers run `mtpw_part` -> `rows_bind_win`, so the
  grow runs on each worker with its own part's `el_`/`el_mu_` (locked inside `seq_grow`); the two stat counters
  are plain `uint64_t` (stats-only, benign race across the host/worker and across parts - noted).

## 4. Tests run here (all CPU, no GPU touched)

| check | result |
|---|---|
| `tests/core/mtp_rows_test.cpp` (g++ `-std=c++20 -Iinclude`, then rerun post-change) | **all passed** (incl. the 22 new back-until checks) |
| `tools/check_hip_compat.py` | pass (every CUDA name mapped, no void* arithmetic) |
| `tools/check_pre75.py` | pass (167 sources, unchanged for the Pascal tiers) |
| `tools/test_settings_doc.py` (after the SETTINGS.md row) | **OK** (5 tests) |
| `nvcc 13.1 -c -arch=sm_75` on `glm_rows.cu`, `glm_mtp_rows.cu`, `glm_multi.cu`, `glm_model.cu`, `glm_window.cu`, `glm_mtp.cu`, `glm_fast_path.cu`, `glm_prefill.cu` | all compile (the pre-existing `w_rq` #549-D warning in glm_fast_path.cu:5550 stands, untouched); used a **stub `ggml.h`** in `scratch/` (not committed) because the ggml tree is normally fetched at configure time |
| `g++ -fsyntax-only` on `generate.cpp` | clean |
| full cmake build | not possible here (needs the llama.cpp/ggml FetchContent; no network) - on the manager's list |

No engine run, no nvidia-smi, no GPU binary was executed; `scratch/` holds only the stub header and objects
(git-ignored).

## 5. Card A/B for the manager - switch set and what to watch

Baseline is the **same binary** with `SAGUARO_GLM_ROWS_ELASTIC` unset (off = today's dev behavior).

Switch set (per the plan's "2 and 4 chats, short-reply latency"):

* core: `--parallel` (`SAGUARO_GLM_SEQS=4..8`), `SAGUARO_GLM_SPLIT_ROWS=2` and `=4`, and the one-GPU
  batched-step leg (`rows_ok` path) on a single card.
* this feature: `SAGUARO_GLM_ROWS_ELASTIC=1` - the pair to A/B on top of each rows configuration above.
* the planned batched-decode extras: `SAGUARO_GLM_GROUP_EXPERTS=1`, `SAGUARO_GLM_ROWS_BATCH=1`,
  `SAGUARO_GLM_ROWS_ATTN=1` (sm_80+), `SAGUARO_GLM_ROWS_SMALL=1`, `SAGUARO_GLM_SKIP_EMPTY=1`,
  `SAGUARO_GLM_EVEN_GROUPS=1`.
* windows: `SAGUARO_GLM_MULTI_MTP=1..4` with `SAGUARO_GLM_MULTI_MTP_MAX` (4), `_ROWS` (16 default),
  `_DRAFT_ROWS` (on) / `=0`, `_VOCAB`, `SAGUARO_GLM_MTPW_CREWS=1` (4-way splits), `SAGUARO_GLM_MTPW_TRACE=1`
  for the round phases.
* config legs to repeat each point on: default elastic; `SAGUARO_GLM_ELASTIC=0` (static carve - the switch must
  be inert, proving the no-op path); `--kv-streaming` (`SAGUARO_GLM_KV_RESIDENT`); a
  `SAGUARO_GLM_CONV_SHADOW` conversation set; and one budget-tight run (`SAGUARO_GLM_ELASTIC_KV_GB` /
  `SAGUARO_GLM_ELASTIC_POOL` small enough that the budget actually bites - that is where the off-arm faults
  and the on-arm must simply work).

Measure: per-request short-reply latency (tok/s and time-to-first-token) at 2 and 4 chats, aggregate tok/s,
`glm rows elastic:` lines (proof the feature ran; expect them only on budget-tight or long rows-only runs -
with headroom the token-path steps already backed ahead), and VRAM.

VRAM accounting to log (all allocated before the expert pool, so the pool is what shrinks):

* `SAGUARO_GLM_GROUP_EXPERTS`: **8 scratch expert slots per extra row** - `(R-1) x 8 x sstride` with
  `sstride` = the largest expert blob rounded to 256 B (glm_fast_path.cu:1502); the load prints
  `grouped rows' experts ... N MB of scratch slots and M MB of route state`.
* rows activations arena ~8 MB/GPU (SETTINGS, `SAGUARO_GLM_SPLIT_ROWS`); `SAGUARO_GLM_ROWS_ATTN` ~30 MB/GPU at
  16 rows / 512K; MULTI_MTP's per-request recurrent copies + pinned rows (load line
  `glm multi mtp: ... N MB of VRAM, M MB pinned`).
* this feature's elastic growth: up to `2W-2` (W = `min(1+drafts, cap)` -> at most 14 at 7 drafts) positions
  of budget per running window request - bytes = positions x (per-DSA-layer `lat_bpt` + pooled-keys
  `idx_key x 4 / idx_kpool`), i.e. MB-level per conversation, charged against `SAGUARO_GLM_ELASTIC` budget
  (expert slots give way per the existing rules); off, exactly zero.

GPU tests this work needs (nothing here could run them):

1. Full cmake build (CUDA + AMD) - the engine-side changes were TU-compiled with nvcc only, never linked.
2. OFF-bit-identical: dev baseline vs this branch, default config, greedy prompts (bench script) - must match
   token for token (no switch reads on the off path).
3. ON sanity + proof: rows / windows run with the switch on; `glm rows elastic` line appears at least once in
   a budget-tight run; greedy answers equal the off-arm on short prompts (mapping-only change).
4. The fault reproduction the plan implies: budget-tight elastic (small `SAGUARO_GLM_ELASTIC_KV_GB`), 2-4
   long-running chats through `SAGUARO_GLM_SPLIT_ROWS` / `SAGUARO_GLM_MULTI_MTP` - rows step past the 256-step
   horizon must fault (illegal memory access) **off** and run clean **on**.
5. `--kv-streaming` x windows with `SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS` 1 and 0 (the newly pinned host rows),
   plus a streamed-elastic conv under rows.
6. Shadow cache (`SAGUARO_GLM_CONV_SHADOW`) beside rows/windows - path reachable by inspection, untested.
7. `SAGUARO_GLM_MTPW_CREWS=1` on 4 GPUs with the switch on (per-part workers doing the grows).
8. HIP/RDNA build + one `SAGUARO_GLM_HIP_VMM` elastic run with rows on (G20 grow shapes).
9. P40 (sm_61) build and a rows smoke where the model fits; note ROWS_ATTN steps down there (needs 8.0+).
10. Speed A/B per the plan's headline (upstream reference already in SETTINGS.md: rows=2, 8 requests on 4x
    RTX 4000 Ada, Maya-M: 94.5 tok/s aggregate, +27% over the 74.42 median - our T4/P40 cards reprice it).

## 6. Off-card numbers

* Back width per round: <= `2W - 2` = 14 positions/request at 7 drafts, clamped by the context; a plain batched
  step: 1 position/row (price stays `+2`).
* Zero arithmetic change: no kernel, no launch, no ordering change on any path (host VMM maps + pins only).
* The window scheduler's new per-round `seq_can_grow` is arithmetic on cached byte counts (microsecond scale);
  the parts' `seq_grow_rows` early-returns when the span is already backed - the common case with budget
  headroom, where the only added work per bind is one `getenv` + a `tokens <= e.tokens` compare.

## 7. Open questions

1. `PERF-LEDGER.md` / `FUTURE-IMPROVEMENTS.md` are absent from this worktree - the ledger row for this trial
   and (if the card A/B says exact-but-breakeven here) a "may win on other cards" note must be added wherever
   those files live.
2. Should `SAGUARO_GLM_ROWS_ELASTIC` flip to default-on **when the rows paths are on** once the card A/B
   passes? Off + rows-on keeps today's latent fault window (it is exactly the manager test that closes it);
   the plan says default-off until the card test - the flip is the manager's call.
3. A mid-step budget refusal in `seq_grow_rows` (another conversation's reserve winning the race after
   `elastic_room`) fails the step -> `multi_fail` resets the engine. The single-token path has the same shape
   (`elastic_room` then `fast_layers`); softening both to a request end would be a separate change.
4. The streamed-host `kv_pin` gap for window rows t >= 1 / draft rows was fixed **under the same switch** (the
   bit-identical-off rule); if the manager wants streaming correctness without the grow, split it out.
5. `rows_el_grows_` / `rows_el_positions_` are non-atomic (benign under MTPW_CREWS); if they ever drive a
   dashboard number, make them `std::atomic<uint64_t>`.
