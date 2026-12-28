# REPORT-glm-draft-144 — GLM-5.3-Flash MTP / NextN drafts on the shared model host (unit 4)

Task: `./PLAN-glm-draft-144.md` — implement unit 4 of `docs/design/GLM-ON-HOST.md` (MTP / NextN drafts for
GLM-5.3-Flash on the shared model host), then this report.  Rules: `./ref/RULES.md`.

Status at the end of this run: **both halves are done, built and CPU-tested** - the engine half (`de8c10a52f`,
plus the review's engine fixes in `344296d86d`) and the family half (the plan's booking, the spec's fourth
part, the Model's drafter and its begin/keep routing in `fec9158eb3`, and the CPU test that fails without the
change in `3c3a234cbf`); see *Done - the family half* and *How a family does it*.  The feature is gated off
by default (`ModelConfig::draft` unset -> `host_drafts()` 0), so the old program (`saguaro-glm`) and the
host's width-1 path are byte-for-byte unchanged; the drafts' path is reachable with `--draft N` on a pack
carrying the NextN block.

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
- CPU-only, all pass (final state, after the review's fixes and the family half): `glm_spec_test: ok`,
  `glm_host_pack_test: 78 checks, 0 failed`, `glm_mem_route_test: ok`, `glm_draft_test: 38 checks, 0 failed`.
- HIP: the branch's changed files that the HIP build compiles are the four CUDA engine sources
  (`src/core/glm_host.cu`, `glm_model.cu`, `glm_mtp_rows.cu`, `glm_fast_path.cu` - in `maya_engine`, one
  entry each) and the family's `models/glm/glm_model.cpp` (one entry - a host `.cpp` that reaches
  `<cuda_runtime.h>`, the beta.11 `strata_exec` class).  Each was run `-fsyntax-only` through its own
  entry in the HIP configure's `compile_commands.json` (ROCm clang++, gfx1201, the entry's flags, nothing
  added): **all five clean**.  The shared headers (`include/saguaro/core/glm_model.hpp`,
  `models/glm/glm_model.hpp`, `glm_pack.hpp`) have no compile entry of their own and are covered by those
  TUs; `glm_draft_test.cpp` is not in the HIP build (the configure does not build tests).  No changed file
  that the HIP build compiles lacks a check.  The configure's `compile_commands.json` lives under
  `scratch/` (not committed); it is reproducible via `tools/hip_syntax_check.py --rocm <rocm-7.1-syntax>
  --ggml <llama.cpp-3cf03257> --arch gfx1201` (the tool's 668-file sweep is the integration's to run once;
  this run checked the changed files only, via `scratch/hip_check_changed.py`).

## Done — the family half (`fec9158eb3`, the test in `3c3a234cbf`)

The engine above is inert with `host_drafts()` 0; the family half is what makes it reachable with
`--draft N` on a pack carrying the NextN block.

1. `models/glm/glm_pack.hpp` — `fixed_bytes` gained the window's record the engine's `host_part` adds with
   `host_drafts()` on (each recurrent layer's states before the window + its rows' KDA inputs; the NextN
   part's two indexer rings + the rows' trunk hidden states); `draft_work_bytes` books
   `host_draft_alloc`'s buffers against the pool's spare; `place` books them and refuses a last card
   without a DSA layer (the block's pooled keys ride in its indexer part's run past the trunk's);
   `describe_placed` declares the fourth ("drafter") part on the card holding the NextN block, sizes that
   card's indexer part one run more, and sets `caps.drafts` - all under `draft_width_of` (what the host
   asked for, capped at `rows_max() - 1`, the engine's clamp), so the drafts-off declaration is
   byte-identical to before.  `glm_spec.hpp` needed no change (its `"drafter"` `StatePart` already
   declared `bytes_per_cell = kv_row_bytes(g)`; the placed spec's part follows the trunk's placement).
2. `models/glm/glm_model.cpp` — `bind` stops forcing `SAGUARO_GLM_NO_MTP=1` when the config wants drafts
   (refusing `NO_MTP` then, at the load, rather than letting every window refuse later), calls
   `engine->host_drafts(...)` before the load, hands the fourth part's regions in `regions()`, and builds
   the `GlmDrafter`; `begin` routes a width the window holds to `host_window` (the engine runs exactly its
   own width - a row the loop can only draft short of the window drafts nothing, so the step goes width 1,
   the greedy path, which ends no answer); `keep` replays the kept rows through `host_commit` (a width-1
   step takes as none); `decode` keeps the window it ran; `prefill` drops the conversation's stale record.
   The drafter hands `host_draft_run` the anchor's **position** (`rec.p0 + rec.keep`), the engine's
   convention.
3. `runtime/sched`'s host loop needed no change: it already drives `propose` / `begin` / `finish` / `keep`
   (`host_loop.cpp:1883/1942/1968/2034`), and `app/model_host` already passes `--draft` into
   `ModelConfig::draft` and the plan's demand.
4. The CPU test that fails without the change: `models/glm/tests/glm_draft_test.cpp` (38 checks) - shown
   to fail with the family files reverted to `563f2484e7` (18 of 38 fail, exit 1), restored, 38/0.

## How a family does it (the references the plan names)

- **models/nemochonk**: `NcDrafter` (models/nemochonk/model/nc_model.cpp:145-157) - a
  `sm::spec::ModelDrafter` over the model's own MTP head: `kind() = mtp`, `max_drafts()` from the layout,
  `propose` -> `NcModel::draft_rows` (nc_model.cpp:2849), which validates the output spans before writing
  (`n.size() < reqs.size() || tokens.size() < reqs.size() * stride` -> fail, nc_model.cpp:2852-2854);
  `NcModel::drafter()` (nc_model.cpp:243) hands it out while the MTP head is on.
- **models/glimmer**: `GlimmerDrafter` (models/glimmer/glm_model.cpp:361-466) - the DFlash-2 block's
  drafter: the same span checks (glm_model.cpp:406, :419-422), the drafter's own part handed per request
  (`r.row.kv.parts[kPartDrafter]`, glm_model.cpp:423-428), and an error turning it off for the load -
  "answers go on without drafts until the model is loaded again" (glm_model.cpp:374-383);
  `GlimmerModel::drafter()` (glm_model.cpp:3027).
- **engines/qfn**: `MtpDrafter` (engines/qfn/include/saguaro_qfn/core/mtp.hpp:43) - the old program's
  draft layer, its K/V in the conversation's memory through `bind_kv` (mtp.hpp:58), reached through
  `drafter()` (mtp.hpp:612).

The family's `GlmDrafter` (models/glm/glm_model.cpp) follows nemochonk's shape - a `ModelDrafter` over the
model's own head, the engine running the chain - and the engine's `host_draft_run` validates the spans as
`draft_rows` does (the review's L-1).

### Known gaps in the engine half (for the card runs to confirm)

- The draft chain runs **per conversation** (one row a step), not batched across conversations as
  `mtpw_draft_queue` does; correctness is unaffected (the window verifies), throughput is.  Batching is
  the follow-up if it matters.
- `host_draft_run`'s chain-start convention mirrors `mtpw_draft_queue` (`d_p = p0 + keep - 1`,
  `dh = hx[keep - 1]`, `d_tok = text[p0 + keep - 1]`, the cache filled at `p0 .. p0 + keep - 2` from
  `text[p0 + 1 ..]`).  The request's `anchor` is taken to be the anchor's **position**
  (`rec.p0 + rec.keep`); the family's `GlmDrafter` hands it that (`q.anchor = r.row.pos`,
  models/glm/glm_model.cpp), not the token.  A wrong draft is rejected by the window
  (`accepted_prefix` stops at the first mismatch), so the greedy-equals-no-drafts invariant holds even if
  this is off — it would cost speed, not correctness.
- `host_win_commit` writes the position mark per part per conversation (a park carries it, a restore is
  served); `host_draft_free` / the `host_win_` teardown are wired into the destroy path
  (`~Glm5Model`, beside `host_free()` - the review's M-4, `344296d86d`).

## Memory booked

Per conversation, the fixed part grows by the engine's `host_part` (reported, and now booked by the
family's plan - `glm_pack.hpp`'s `fixed_bytes` re-derives the same arithmetic, `glm_draft_test` checks it):

- `rec_bytes = n_kda × (run + kin) × 4`, `run = d_inner·kda_head_dim + 3·d_inner·(d_conv − 1)`,
  `kin = width × (3·d_inner + 2·kda_head_dim + n_head)` — every part with recurrent layers;
- `mtp_ring_bytes = 2 · idx_key · ik_ring × 4` and `hx_bytes = width · n_embd × 4` — the NextN part only.

Plus the fourth ("drafter") part: one latent row of the NextN block a position (`kv_row_bytes(g)` a cell),
and the block's pooled keys in the head card's indexer part's run past the trunk's (`pool_row_bytes(g)` a
cell).  Exact figures need the real GLM-5.3-Flash header (not in the worktree; the synthetic fixtures carry
no MTP block — `tools/glm_synth_gguf.py`'s `BIG` shape is the reference cadence).  The engine's working
buffers (`host_draft_alloc`, `rows_max()` rows; `draft_work_bytes`) are booked against the pool's spare,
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
tests (`glm_host_pack_test` and `glm_draft_test`) cover the plan without a card.

## Commits

- `de8c10a52f` glm host: the verify window and the NextN block's drafts - unit 4's engine half.
- `344296d86d` glm host: the review's engine fixes (M-1..M-4, L-1..L-4) - see FIX-REPORT-glm-draft-144.
- `fec9158eb3` glm family: the drafts' half - the plan books the record and the fourth part, the Model serves them.
- `3c3a234cbf` glm family: the test that fails without the drafts' plan (shown to fail, then pass).
- `0cd9c39103` docs: GLM-ON-HOST unit 4's state (done, CPU-tested; card).
- (this report + FIX-REPORT-glm-draft-144.md) - this run.