# REPORT-hy4-draft-144 - Hy4 on the model host: the MTP drafter (unit 6, first half)

Base `20f402e0ba` (Merge hy4-give-144 into 1.4.4), branch `saguaro/q1-hy4-draft-144`. Three code commits, one per
step of PLAN-hy4-draft-144.md plus the state and this report:

- `634c864f7e` - **step 1**: the drafter's state parts and their memory in the plan, drafting on and off.
- `543680a04a` - **step 2, with the mechanism of step 3**: the drafter - its seat, its mark and the width > 1 window.
- `078d490d56` - **step 4**: drafting beside several chats, after park and restore, after a give-way (the tests).
- this one - the state in `docs/design/HY4-ON-HOST.md` (unit 6's row, the `hring`/`mtp_done` notes, a new
  "Unit 6 in detail" section) and this report.

CPU build and tests, CUDA + HIP compile of the changed files, per the plan: **no card, no engine run, no model
start**. The old program's draft loop is never called or wrapped - `saguaro-hy4` is untouched and stays the default -
and drafting is behind `--draft` (the host's switch, `cfg.draft`; default **0**, off until measured on a card). No new
`SAGUARO_*` is read, so no line joins `config/env_reads_allow.txt` and no `docs/SETTINGS.md` row.

## Why steps 2 and 3 ship in one commit

The plan's step 2 is `spec::ModelDrafter` for Hy4 and step 3 is "steps of width > 1, partly accepted windows rolled
back exactly". They are one change because the drafter's seat cannot function without a width it can run and a mark
that must be committed: `propose()` binds a conversation's rows and asks the MTP block for `W` drafts, and the answers
are only correct once `keep()` rolls a partly accepted window back exactly. Splitting them would leave a drafter that
proposes but cannot commit, or a rollback with nothing to roll back. `543680a04a` carries both; this report maps them
to the plan honestly.

## Done (in the tree, built, CPU-tested)

### Step 1 - the drafter's state parts and their memory in the plan (`634c864f7e`)

- `src/hy4/hy4_state.hpp`: `StateShape` carries the drafter's geometry - `hring` (the trunk's last states the MTP block
  reads a position later: ring rows of `n_embd` F32) and the MTP block's rows laid out as an indexed trunk layer's (a
  latent row a position, pooled keys a group, the value | gate ring). `StateView` carries the pointers to them.
  `state_holds` refuses a bind whose memory carries none - their absence is a refusal of the drafters, not a silent
  zero (the design's words, `docs/design/HY4-ON-HOST.md` line 47).
- `models/hy4/hy4_spec.hpp`: `mtp_block`'s gate (one MTP block, an indexed one - every Hy4-Flash pack's is,
  `tools/hy4/pack_gguf.py`'s geometry: "the MTP block always owns an indexer"); `state_shape`'s draft fields; the four
  parts after the conversation's (`hring` and `mtp_ring` fixed, `mtp_latent` and `mtp_pool` per cell - `parts_of(true)`
  says how many a call carries); `caps.drafts = {mtp}`; the notes (asked and not there: why, by name, serving text only
  - mm3's shape; on: what a conversation keeps and where the block's room is).
- The plan's room: `mtp_room()` (`hy4_spec.hpp:223`) - the engine's own plan's figures (`mtp_block_bytes`: the block's
  tensors under Q8_0 rounding, plus `mtp_rows_bytes`: five F32 rows a token for the pass's rows) beside the drafts'
  head (`output.weight` re-coded Q4_K where the head is BF16) in `work_bytes`, and `h_emb` (a chunk's pinned embedding
  rows) in `host_bytes`. The engine's `Model::state_shape` fills the same draft fields from the loaded block's geometry,
  so the family's bind compares declaration against load.
- Off (`--draft 0`, the host's default): the parts, the caps and the room are as unit 5 left them.

### Steps 2 + 3 - the drafter, its mark, and the width > 1 window (`543680a04a`)

- **The state rides the view** (`src/hy4/hy4_state.hpp:90`): `StateView` gains `mtp_done` (the mark - the block's rows
  valid up to it, contiguous from 0), `text`/`text_n` (the conversation's tokens beyond the tail's 8). The mark rides
  `SeqView::mark`, the slot the Store carries through parks and saves (`runtime/conv/src/store.cpp:1117`, `:1169`,
  `:1551` `mount_root` copies the root's, `:1649` restart zeroes it, `:2034` load restores it) - the same slot QFN's
  RoPE level rides (`models/qfn/qfn_host_engine.cpp:323`, `kv = want ? 1 : 0`). The text rides the view because the
  engine's own `tokens` hold only the tail's 8 after a bind, while the block's catch-up rows read `tokens[q]` for `q`
  in `[mtp_done, pos)` - a gap of up to `W-1` after a verify and up to the ring's reach after a restart - and zeros
  there corrupt the block's pooled keys.
- **The engine binds and catches up** (`src/hy4/hy4_model.cu`): `bind_state` (`:13927`) binds the drafter's parts
  (`hring`, the block's `kv`/`pooled`/`ivg`) when the MTP block is loaded, fills `tokens` from the view's text and sets
  `mtp_done` clamped to `pos`. `Model::mtp_catch_up(upto)` (`:13995`) advances the block's rows to a bound
  conversation's end - idempotent below the mark, refused beyond the text's reach - so the mark the Store carries says
  exactly what the block's rows hold. `external_refusal` now refuses only DFly2 (the MTP drafts ride with
  `external_state`). `forward_rows` (`:14970`) refuses a drafter's bind (`:14982`): the batched window's `store_rows`
  would write several conversations' states into one `hring`, so with the drafter on the step's rows run one after the
  other (mm3's precedent, `models/mm3/mm3_runtime.cpp:220`).
- **The family's drafter** (`models/hy4/hy4_draft.hpp`, new): `Hy4Drafter::propose` (`:46`, `spec::ModelDrafter`,
  `kind() = mtp`) seats the row's state (`seat_view`, `hy4_run.hpp:23`), binds, asks `Model::draft`
  (`hy4_model.cu:15076`) for `W` drafts, writes them and their probabilities out, raises the mark to `pos + 1` and
  keeps the request's tokens in the `DraftBook` (`hy4_run.hpp:72`, keyed by conversation). A drafter error never ends
  an answer: it is said once (`[hy4] the drafter failed (...): answers go on without drafts until the model is loaded
  again`), every count is zeroed and the drafter stays off until the next load (mm3's shape, `mm3_runtime.cpp:41`).
- **The window and its rollback** (`models/hy4/hy4_run.hpp`): `run_window` (`:170`) runs the row's `W` tokens and
  commits nothing (the tail and the mark stay - the host picks yet). `keep_window` (`:197`) commits the kept cells:
  their tokens into the tail and the book, the conversation bound at the kept end, `mtp_catch_up` to it and the mark to
  it. A row count or width mismatch is refused before anything moves.
- **The gate** (`models/hy4/hy4_spec.hpp:210`): `draft_on` - asked (`cfg.drafter && cfg.draft > 0`) and the pack carries
  the MTP block as an indexed layer (`mtp_block`, `:184`) - else why, by name, text only (mm3's shape). Bind no longer
  refuses `--draft`; a pack without the block serves text only and the placement's note says why.
- **The family** (`models/hy4/hy4_family.cpp/.hpp`): bind builds the shape with `draft_on`, sets `o.mtp`, compares the
  engine's draft shape fields against the declaration after load, checks `has_mtp()`, creates the drafter and prints its
  two load lines; `prefill()` passes the book's tokens and mark and raises the mark once a chunk covers a draft's reach
  (`:225-233`); `decode()` records the window, runs it row by row with the drafter on and refuses `width != 1` without
  one; `keep()`/`drafter()`/`settle()` override the host's hooks.

### Step 4 - beside several chats, after park and restore, after a give-way (`078d490d56`)

The tests below (all in `models/hy4/tests/hy4_spec_test.cpp`, on the fake card):

- **Beside several chats**: A proposes, keeps a width-3 window down to two cells and proposes again while B proposes
  between A's turns - A's mark and book stand through B's (the book keyed by conv, 7 and 9 apart), A's tail and mark
  follow the kept end and A's next proposal carries A's own mark and tokens, not B's.
- **After park and restore**: a fresh engine over the restored state - the Store's mark at the fed's end - proposes with
  the block's gap empty (the mark seen at the fed's end, no catch-up needed); and the restart that zeroes the mark
  proposes over the whole context (the mark seen at 0, all the fed's tokens carried, the engine re-deriving the gap from
  the trunk's states).
- **After a give-way**: the experts give way and take back (`give_way_to` / `take_back_to` over the engine) and the
  chat's mark and book stand untouched; the next proposal is the conversation's own.

## Verification

- **CPU** (`scratch/build`, `-DSAGUARO_HOST_HY4=ON -DMAYA_BUILD_TESTS=ON`): `hy4_spec_test` **186 checks, 0 failed**
  (137 after step 1, the drafter's seat block after step 2, the step-4 block after step 4).
- **Fail-before** (the plan's "one that fails without the change"): reverting the mark's ride over the view
  (`seat_view`'s `v.mtp_done = mark`) turns **8** of the checks red (exit 1); the header restored gives 0. The step-4
  block's per-conversation mark/book checks and the restore's empty-gap check are among them - a drafter that kept one
  mark or one token vector for all chats would mix them up.
- **CUDA**: nvcc 13.1 (`-DCMAKE_CUDA_ARCHITECTURES=90`), the touched target `hy4_model` (the family over the engine)
  builds clean - `hy4_model.cu` compiled, only the pre-existing `mm3_os.hpp` / `hy4_kernels.cu` / `hy4_model.cu:10412`
  warnings, none in the changed regions.
- **HIP**: `tools/hip_syntax_check.py`'s own one-time configure (ROCm 7.1 syntax toolchain
  `/data/llm/toolchains/rocm-7.1-syntax`, the pinned ggml `/data/llm/toolchains/llama.cpp-3cf03257`, gfx1201), then
  `-fsyntax-only` over **only the three branch-changed files the HIP database carries** - `src/hy4/hy4_model.cu`,
  `models/hy4/hy4_family.cpp`, `models/hy4/tests/hy4_host_check.cpp` - never the full sweep. All three clean (the
  warnings are pre-existing `nodiscard` ones, none in the changed regions). The changed headers (`hy4_state.hpp`,
  `hy4_model.hpp`, `hy4_spec.hpp`, `hy4_run.hpp`, `hy4_draft.hpp`, `hy4_family.hpp`) are covered through those includes;
  `hy4_spec_test.cpp` has no HIP part (a CPU test).

## Exact card test commands (the manager's - one card first, then scale)

Placeholders: `<hy4-pack>` the packed Hy4-Flash folder (`hy4.txt`, `tensors.txt`, `engram.bin`); `--family hy4` is
required for a folder pack (`docs/design/HY4-ON-HOST.md` "What the host lacks" item 6).

1. Build the host with the family (CUDA; touched targets only, `-j6` max per RULES 1.4.1):

   ```sh
   cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_HY4=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   cmake --build scratch/build-card --target saguaro-model -j6
   ```

2. Drafting on vs off, same chats, same seeds - the accepted tokens must be identical (the drafts only propose; the
   window verifies the trunk's greedy tokens either way). The load line names the drafter when it is on:

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family hy4 --pack <hy4-pack> --draft 0 --serve   # off (default)
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family hy4 --pack <hy4-pack> --draft 3 --serve   # on
   ```

   Expect: the same answer text either way; with `--draft 3` the load's two drafter lines (drafts offered; the step's
   rows run one after the other) and a shorter draft phase per step - the measurement that decides whether `--draft`
   stays at 0 by default.

3. Several chats drafting at once (`--parallel 4`, 4+ chats), the multi-chat path step 4's tests cover:

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family hy4 --pack <hy4-pack> --draft 3 --parallel 4 --serve
   ```

   Expect: identical answers to a single chat each; no chat's drafts move another's.

4. Park and restore on a card: a chat parked mid-answer and resumed (`--session-dir`), its mark carried by the Store -
   the resumed chat's first proposal must have the block's gap empty (the mark at the fed's end).

5. The engine-vs-host harness (`models/hy4/tests/hy4_host_check.cpp`, `EXCLUDE_FROM_ALL` - build it by name). Note it
   sets `cfg.draft = 0` (`hy4_host_check.cpp:88`): it checks the host path against today's engine, **not** drafting -
   the drafter's card test is the `--draft` launch above.

   ```sh
   cmake --build scratch/build-card --target hy4_host_check -j6
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/models/hy4/hy4_host_check --pack <hy4-pack> --mode engine --gpu 0 --ctx 8192 --gen 48
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/models/hy4/hy4_host_check --pack <hy4-pack> --mode host   --gpu 0 --ctx 8192 --gen 48
   ```

   Expect: the two modes' one-line-a-token hashes are the same file.

## Memory booked

Booked in the placement (`models/hy4/hy4_spec.hpp`), only when the MTP block is loaded and drafting is on:

- **Card** (`DevicePlace::work_bytes`, `:485`): `+ mtp_room(geo.pack, kChunk)` - `mtp_block_bytes` (the block's tensors
  as `layer_bytes` counts them under Q8_0 rounding) + `mtp_rows_bytes` (five F32 rows a token for the pass's rows) +
  the drafts' head where the block adds one (`output.weight` re-coded Q4_K where the head is BF16, its rows whole
  blocks).
- **Host** (`DevicePlace::host_bytes`, `:503`): `+ kChunk * n_embd * 4` - `h_emb`, the MTP block's pinned embeddings (a
  chunk's rows of `n_embd` F32; the block dequantises its tokens' embeddings there).

Off (`--draft 0`): neither is added; the placement is as unit 5 left it. No new buffer beyond these - the mark rides
the conversation's existing `SeqView::mark` slot and the book's tokens are host vectors the family already carries.

## Known gaps (honest)

1. **DFly2 is not done.** `external_refusal` still refuses `o.dfly2` (`src/hy4/hy4_model.cu`): DFly2's state is not a
   part yet. This unit is unit 6's first half ("`hring` as a part, the MTP block's rows as parts, **then DFly2**").
2. **A sliding-window MTP block is refused.** `mtp_block`'s gate refuses an SWA block (`s.mtp_swa = false`,
   `hy4_spec.hpp:255`); every Hy4-Flash pack's block is indexed, so this is latent, but an SWA block would serve text
   only with the note saying why.
3. **The batched `forward_rows` path is unusable with the drafter on.** `forward_rows` refuses a drafter's bind
   (`hy4_model.cu:14982`), so the step's rows run one after the other - a cost a card run must measure. `SAGUARO_HY4_ROWS=1`
   (unit 3) and the drafter do not compose on this path.
4. **`SAGUARO_HY4_MTP_EAGER` stays off on this path** (`hy4_family.cpp:223`): an eager block pass in a rows window would
   write one conversation's rows. It is an existing switch (already in `config/env_reads_allow.txt:1860`), not added
   here.
5. **The card harness does not draft.** `hy4_host_check` sets `cfg.draft = 0`; the drafter is exercised only by the
   `--draft` launch (commands 2-4 above), which no card has run here.
6. **No card has run any of this** (the plan's constraint), and `--draft` stays **0 by default** until a card measures
   it - by design ("off until measured"). `saguaro-hy4` and its draft loop are the default and untouched.
7. **The plan's "FIRST merge saguaro/q1-int-144 into your branch" was not performed on this branch.** The branch is
   based on `20f402e0ba`; `saguaro/q1-int-144` is 156 commits / 191 files ahead. It touches **neither** `src/hy4` nor
   `models/hy4`, and the shared interfaces this unit depends on are unchanged there - `SeqView::mark`,
   `spec::ModelDrafter`, `DraftReq`/`DraftOut`, the Store's mark persistence and `host_loop`'s drafter calls all match;
   int-144's 9-line `model.hpp` addition (`PartRegion::ring`/`ring_live`, `expert_ram_noted()`, `read_chunk`) is
   backward-compatible. The merge is therefore orthogonal to this unit and is left to integration (the manager merges
   this branch into int-144 / 1.4.4, where there are no hy4 conflicts); the host tests should be re-run after that
   merge. Every precedent this report and the design cite (`models/mm3/mm3_runtime.cpp`, `models/qfn/qfn_host_engine.cpp`,
   `runtime/conv/src/store.cpp`, `tools/hy4/pack_gguf.py`, `models/ling/ling_draft.hpp`) is present in this branch's
   tree, so the file:line citations are valid here.

## Rules checked

No card ran anything, per the plan. Worktree-contained (relative paths only; the brief's toolchain paths for the CUDA
and HIP compiles excepted); `scratch/` for every build log and the HIP configure; no `cd`, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; tests one at a time; named-path `git add` (the new `models/hy4/hy4_draft.hpp` and
this report with `-f` past the repo's local exclude, per the branch's precedent); no `git add -A`; nothing pushed (the
manager's job); no Co-Authored-By / Claude-Session / Assisted-by lines; `serve/qfn_engine.py` untouched; no new
`SAGUARO_*` read, so no env-table or `docs/SETTINGS.md` change.