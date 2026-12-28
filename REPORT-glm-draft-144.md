# REPORT-glm-draft-144 — GLM-5.3-Flash MTP / NextN drafts on the shared model host (unit 4)

Task: `./PLAN-glm-draft-144.md` — implement unit 4 of `docs/design/GLM-ON-HOST.md` (MTP / NextN drafts for
GLM-5.3-Flash on the shared model host), then this report.  Rules: `./ref/RULES.md`.

Status at the end of this run: **the engine half is done, built and CPU-tested and committed
(`de8c10a52f`); the family half (the plan, the spec's fourth part, the Model's drafter and its begin/keep
routing, and the CPU test that fails without the change) is NOT done** — see *Not done*.  The feature is
gated off by default (`host_drafts()` unset), so the old program (`saguaro-glm`) and the host's width-1
path are byte-for-byte unchanged; nothing here is reachable until the family half lands.

No GPU was used: every check below is a build, a `-fsyntax-only`, or a CPU-only test.  The card runs are
listed under *Card runs* for the manager.

## Done — the engine half (`de8c10a52f`)

The engine's host path (`src/core/glm_host.cu`) gains the verify window, the commit's rollback and the
NextN block's drafts.  Public API in `include/saguaro/core/glm_model.hpp`:

- `host_drafts(int)` / `host_draft_width()` — the drafts a window carries at most (clamped to
  `rows_max() - 1`); `0` (the default) serves none.
- `host_window(lane, rows, on_device, err)` — a decode step as a verify window: every row's `width` tokens
  (`HostRow::toks`, its anchor and its drafts) at `pos .. pos + width - 1` through every part as batched
  rows, one conversation's rows consecutive at consecutive positions so its recurrent states run forward in
  row order (`rows_layers`' `dup` rule → the per-row KDA, never the rows' one-launch KDA).  Runs to
  completion within the call (the host loop's one thread); the window's logits land at `HostRow::logits`
  (`width × n_vocab`).
- `host_commit(lane, keeps, err)` — the kept rows: every recurrent layer's states replay from the fixed
  part's record up to `keeps[i]` (`mtpw_commit_part`'s batched replay) and the position mark becomes
  `pos + keeps[i]`, so the next call at that position is served.  The DSA rows past it a later token
  rewrites before any query reads (as the program's verify commit).
- `host_draft_run(reqs, out, err)` — the NextN block's drafts (the family's `Model::drafter()` over these):
  per conversation the block's DSA caches are filled from the window's trunk hidden states and the tokens
  after them (`mtpw_cache_rows`), then the chain is drafted (`mtpw_draft_queue`'s).  A request whose record
  is gone or whose anchor does not stand on it gets `n = 0` — the host verifies without drafts, which ends
  no answer.
- `host_draft_forget(conv)` — a conversation's read ended; its record goes.
- `HostPart` gains `rec_bytes` / `mtp_ring_bytes` / `hx_bytes`; `HostState` gains `drafter` /
  `drafter_bytes`; `HostRow` gains `width` / `toks` / `conv`.

Where the window's record stands (the design's "fixed part carries it", `docs/design/GLM-ON-HOST.md`
unit 4): `host_open` lays out, in the conversation's fixed part above the layers —

- `rec_bak`: each of this part's recurrent layers' states as they were before the window (one `run_floats`
  run a layer, `kin_of` order);
- `rec_kin`: the window rows' KDA inputs (one `kin_layer = width × (3·d_inner + 2·kda_head_dim + n_head)`
  run a layer, `kda_in`'s layout — what `rows_layers`' `kda_gather` writes and the commit's replay reads);
- on the part holding the NextN block (`mtp_il_ == n_layers`, one layer past the trunk so `rows_layers`
  over `[l0, l1)` never runs it): `mtp_ik` / `mtp_ig` (the block's two indexer rings) and `hx` (the window
  rows' trunk hidden states, `width × n_embd`); the block's latent rows in the `drafter` part, its pooled
  keys in the indexer part's run past the trunk's.

So a park carries the record (it is in the conversation's memory) and a restore is served: the proposal
reads `hx` / `bak` / `kin` from the regions the request carries, not from addresses held across calls.

Supporting changes:

- `host_drafts_` propagates to every split part (`glm_model.cu`'s two load paths); `host_bind` accepts a
  loaded NextN block when `host_drafts()` is on (`host_open` then requires the `drafter` part);
  `load_mtp`'s gate admits host mode with drafts on; `rows_alloc` runs for a window even with one
  conversation; `fast_setup`'s host branch takes `mtp_cache_setup` + `mtp_draft_setup(false)` + the
  window's / the drafts' working buffers (`host_draft_alloc`, before the pool) and the commit's replay
  scratch.
- `mtpw_window()` / `mtpw_kin_offset()` are host-aware (the host's width and its record's per-layer
  offset); the old program's values are unchanged.
- `mtpw_cache_rows`' pooled-keys base reads the binding's pool base for the program (re-read after the
  reserve, a growth may have moved it) and the conversation's fixed part for the host, where there is no
  `seq_` to look up and the reserve is a no-op.  Equivalent for the program (`mtpw_bind` sets
  `r.pool = pool_rows_base(sq)`).

### Built and checked

- CUDA: `ninja maya_engine glm_model glm_host_pack_test glm_spec_test glm_mem_route_test -j 6` with
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90`
  — clean (the two `glm_fast_path.cu` warnings are pre-existing, in code this change does not touch).
- CPU-only, all pass: `glm_spec_test: ok`, `glm_host_pack_test: 78 checks, 0 failed`, `glm_mem_route_test: ok`.
- HIP: the changed files are CUDA engine sources (`src/core/glm_host.cu`, `glm_model.cu`,
  `glm_mtp_rows.cu`, `glm_fast_path.cu`) and the shared header; there is no HIP-only source in this diff.
  If the manager's HIP build compiles these through its hipify path, the per-file `-fsyntax-only` commands
  are the ones in `scratch/hip-syntax/configure/compile_commands.json` for those objects (the tool has no
  file filter; its 668-file sweep was not run here).

## Not done — the family half (the follow-up)

None of this is reachable until it lands; the engine above is inert with `host_drafts()` unset.

1. `models/glm/glm_pack.hpp` — `describe_placed` must book, per conversation: the fixed part's
   `rec_bytes + mtp_ring_bytes + hx_bytes` (the engine's `host_part` already reports them) and the
   fourth ("drafter") part's cells (one latent row and one pooled key row of the NextN block a position);
   set `caps.drafts` and the work bookings.  This is the natural home of the CPU test that FAILS without
   the change (assert the plan books the drafter part and the record; revert the change to prove it).
2. `models/glm/glm_spec.hpp` — size the fourth part (`glm_spec.hpp` already declares a `"drafter"`
   `StatePart` with `bytes_per_cell = kv_row_bytes(g)`; the pool / indexer placement follows the trunk's).
3. `models/glm/glm_model.cpp` — stop forcing `SAGUARO_GLM_NO_MTP=1` when drafts are on; call
   `engine->host_drafts(...)`; hand the fourth part's regions in `regions()`; route `begin` (width > 1) to
   `host_window` and `keep` to `host_commit`; add the `GlmDrafter` over `host_draft_run` and `drafter()`.
   The drafter's pure logic stays in a header-only core so a CPU test can exercise it.
4. `runtime/sched`'s host loop already drives `propose` / `begin` / `finish` / `keep`
   (`host_loop.cpp:1883/1942/1968/2034`); no change expected there, but the width > 1 `begin` and the
   `keep` routing are the family Model's to provide.

### Known gaps in the engine half (for the card runs to confirm)

- The draft chain runs **per conversation** (one row a step), not batched across conversations as
  `mtpw_draft_queue` does; correctness is unaffected (the window verifies), throughput is.  Batching is
  the follow-up if it matters.
- `host_draft_run`'s chain-start convention mirrors `mtpw_draft_queue` (`d_p = p0 + keep - 1`,
  `dh = hx[keep - 1]`, `d_tok = text[p0 + keep - 1]`, the cache filled at `p0 .. p0 + keep - 2` from
  `text[p0 + 1 ..]`).  The request's `anchor` is taken to be the anchor's **position**
  (`rec.p0 + rec.keep`); the family's `GlmDrafter` must hand it that, not the token.  A wrong draft is
  rejected by the window (`accepted_prefix` stops at the first mismatch), so the greedy-equals-no-drafts
  invariant holds even if this is off — it would cost speed, not correctness.
- `host_win_commit` writes the position mark per part per conversation (a park carries it, a restore is
  served); `host_draft_free` / the `host_win_` teardown are defined but not yet wired into the destroy
  path (the family half wires the lifecycle).

## Memory booked

Per conversation, the fixed part grows by the engine's `host_part` (reported, booked by the family's plan
once `glm_pack.hpp` lands):

- `rec_bytes = n_kda × (run + kin) × 4`, `run = d_inner·kda_head_dim + 3·d_inner·(d_conv − 1)`,
  `kin = width × (3·d_inner + 2·kda_head_dim + n_head)` — every part with recurrent layers;
- `mtp_ring_bytes = 2 · idx_key · ik_ring × 4` and `hx_bytes = width · n_embd × 4` — the NextN part only.

Plus the fourth ("drafter") part: one latent row and one pooled key row of the NextN block a position
(`kv_row_bytes(g)` a cell).  Exact figures need the real GLM-5.3-Flash header (not in the worktree; the
synthetic fixtures carry no MTP block — `tools/glm_synth_gguf.py`'s `BIG` shape is the reference cadence).
The engine's working buffers (`host_draft_alloc`, `rows_max()` rows) are booked against the pool's spare,
before the conversations' regions, as the program's `mtpw_alloc` does.

## Card runs (for the manager — none run here)

Build the model host with the GLM family and a pack that carries the NextN block, then the four invariants
(`ref/RULES.md`: switches off until measured):

```
# drafts OFF (the switch's other half - the reference)
saguaro-model --pack <glm5.3-flash pack> --draft 0 --pick card  <prompt>   > off.txt
# drafts ON, greedy
saguaro-model --pack <glm5.3-flash pack> --draft 7 --pick card  <prompt>   > on.txt
diff off.txt on.txt                       # same tokens with drafts on/off (greedy)
# one seed = one text
saguaro-model --pack ... --draft 7 --pick card --seed 1 <prompt> | sha256sum   # twice, equal
# two chats at once, and a chat parked mid-answer (park / restore keeps the record in its fixed part)
```

`--pick card` checks the picks on the card; `--draft-fixed` fixes the width.  The family's CPU fake-card
tests (`glm_host_pack_test` and the new one under *Not done*) cover the plan without a card.

## Commits

- `de8c10a52f` glm host: the verify window and the NextN block's drafts - unit 4's engine half.
- (this report) — to be committed with the family half, or on its own if the run ends here.