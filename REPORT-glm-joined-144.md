# REPORT-glm-joined-144 — the three GLM units joined on the shared model host

This branch joins the three separately-reviewed GLM units onto the shared model host: **glm-draft** (MTP drafts,
unit 4), **glm-kvwindow** (the K/V window, unit 5) and **glm-pictures/ports-server** (pictures + the serve side,
unit 6 and the serve paragraph). Two merges carry them in: `6b081db9cf` (q1-int-144 = glm-draft +
glm-pictures/ports-server) and `2cd665db09` (q1-glm-kvwindow-144). CPU build and tests only, per the plan: **no
card, no engine run, no model start.** The old program (`saguaro-glm`, src/program/generate.cpp) is untouched and
stays the default. The plan's six items are answered below with file:line. Items 2 and 4 carry code + tests; items
1, 3 and 5 are engine readings recorded in docs/design/GLM-ON-HOST.md (`b017b56b01`); item 6 is that doc.

## The six items read together (the plan's items, with file:line)

### 1. Drafts with the K/V window - do the verify window and the draft chain read and roll back the right cells?

**The draft-specific cells do. The trunk attention's reads across the split are an unimplemented gap inherited from
glm-kvwindow, not introduced by the join.**

- The draft chain (`host_draft_run`, src/core/glm_host.cu:1075) reads the right cells: the NextN block's DSA latent
  rows live in the **drafter part - whole, in VRAM, not windowed** (glm_host.cu:197; `dsa_lat_host` is null at the
  block's index, :152); the block's pooled keys ride the head card's indexer part's run past the trunk's (:198); the
  block's two rings and the window's trunk hidden states `hx` stand in the chat's **fixed part** (:190-194). The
  chain's cache fill (`mtpw_cache_rows`, :1151) and each step's DSA / MoE (:1190, :1196) bind to those per-chat
  regions (the `HostConv` opened at :1125-1172).
- Rollback reads and rolls back the right cells: the window records each recurrent layer's pre-window state in the
  **fixed part** (`rec_bak` / `rec_kin`, glm_host.cu:185-188), and `host_win_commit` replays the kept rows from there
  onto the live KDA states (also fixed part) and synchronizes (:999-1038, :1054). None of it touches a windowed cell.
- The verify window's own rows sit at positions `>= split` (the most recent), and their trunk latent rows are read
  through the `-split`-offset `dsa_lat_` (glm_host.cu:169-171), landing correctly in the card's window.
- **The gap.** The trunk DSA attention's reads of positions **below split** (the host's pinned region) are not written.
  The engine records `dsa_lat_host_` / `host_split_` (glm_host.cu:172-173, :216-217; declared
  include/saguaro/core/glm_model.hpp:544-545) but **no kernel reads them** - the only readers of `dsa_lat_` are
  glm_prefill.cu, glm_rows.cu, glm_mtp.cu, glm_model.cu, glm_fast_path.cu, glm_mtp_rows.cu and glm_window.cu, and
  none consults the host-tier run. So once `ctx > window`, the indexer - whose pooled keys are whole-context
  (glm_host.cu:144 passes `s.cells`; the indexer scores every completed pool a token, glm_rows.cu's `dsa_score`) - can
  select a position below split, and the attention reads `dsa_lat_ + p*lat_row` = card_window_base + (p - split)*lat_row,
  **before the card's window - wrong memory.** This touches every path (prefill, decode, verify window) whenever the
  context passes the window, drafts included.
- This is the glm-kvwindow branch's documented "next step" (merge `a06e4d213f`: "The reads across the split (the mla
  kernels, the rows / window / token paths) are the next step - with no window every path is byte-identical"), which
  the join inherits. Fixing it is engine work (the mla / rows / window / token kernels must read `dsa_lat_host_` for
  `p < split`), not verifiable without a card.
- Recorded in docs/design/GLM-ON-HOST.md, unit 5 and "What the host lacks" item 2. Card test: GLM-ON-HOST.md
  "Card tests" #6 (expected to fail today - that is the gap; `--kv-window 0` serves the same context correctly).

### 2. The plan books the drafter, the window staging and the tower each once, all on and all off

**Verified correct in the merge; pinned with 15 new checks. No bug to fix.**

- The merged plan (models/glm/glm_pack.hpp's `describe_placed`, which takes `draft_width_of(cfg, g)` at :517) books
  each part once: the fourth ("drafter") part on the card holding the NextN block, the window staging (the kv part as
  `Tier::both`: `[0, split)` host-pinned + `[split, split + lat_cells)` on the card), and the vision tower's loan on
  the first card's `must`. All on gives four parts; all off gives three (no drafter, no vision, K/V all on the card).
- Added two blocks (15 checks) to models/glm/tests/glm_kvwindow_test.cpp pinning both states. All on asserts
  `kv_resident_cells == W`, `device_window_bytes_per_token[0] == kv_cell`, `device_kv_bytes_per_token[0] == ix_d + 64`
  (`ix_d = 4*16`), `vision_loan_bytes == v.peak_bytes`, and `device_window + device_kv == kv_cell + ix_d + 64` (no part
  in two places). All off asserts `kv_resident_cells == 0`, empty `device_window`, `vision_loan_bytes == 0`,
  `device_kv == kv_cell + ix_cell`.
- The booking was already correct in the merge, so the +15 are **regression pins, not a fix** - they pass against the
  merged tree (`glm_kvwindow_test`: 39 checks, 0 failed) and guard against the join having double-booked or dropped a
  part. The underlying window booking carries its own fail-before proof from glm-kvwindow step 1 (`5934d1d59b`:
  glm_pack.hpp reverted, 8 of 24 fail, exit 1; restored, 24/0).

### 3. A give-way while a drafted step runs

**Safe under the single-threaded host-loop contract; the invariant is documented, not enforced. No bug.**

- `host_window` issues the window's kernels then `cudaStreamSynchronize`s the stream before returning (glm_host.cu:938,
  :947); `host_draft_run` synchronizes **every** draft step (`cudaEventRecord` + `glmfast::wait_event`, :1213-1214) and
  completes within its call. Both therefore finish their GPU work - including the expert-pool reads (the draft chain's
  `rows_moe`, :1196; the window runs the trunk's experts) - before they return.
- Give-way (`host_give` -> `give_ram` -> `pool_give`, glm_host.cu:611-630) frees / moves expert slots. It is called from
  the store's `host_room` (the pin path, runtime/conv/src/store.cpp:489, via `host_alloc` :503 and `place_part` :535)
  and `settle` (the LRU path, :2512), both driven by the host-loop thread (`store_.service` / `store_.settle`,
  runtime/sched/src/host_loop.cpp:376, :679) at quiet points between steps. The only other GPU-using thread - the
  encode thread (host_loop.cpp:1445) - runs the vision tower and never gives way.
- `host_quiet` (glm_host.cu:537-542), which `host_give` / `host_take` call first, settles only the lanes
  (`host_lane_`). That is correct under the contract: by the time `host_give` is reached on the loop thread no window or
  draft is in flight (they synchronize within their calls), and lanes are the only structure that can stay busy across
  calls (`host_begin` issues async, `host_finish` settles). The code says so: "the pool moves with nothing in flight"
  (:613, :634); "the host loop's one thread drives begin / finish / keep and the drafter's propose" (:664-666).
- **Caveat (latent fragility).** The safety is contractual, not enforced - `host_quiet` does not actively quiesce an
  in-flight window/draft, and glm_host.cu holds no lock around the expert pool. Were give-way ever triggered off the
  host-loop thread, `pool_give` would race `rows_moe`'s expert reads. No such path exists off-thread today (the store's
  workers do file I/O and device copies, not giving pins). The invariant must hold: give-way only at the host loop's
  quiet points.
- Recorded in docs/design/GLM-ON-HOST.md, unit 4. Card test: GLM-ON-HOST.md "Card tests" #5 (draft load + forced
  give-way: no corruption, the drafts verify, every answer completes).

### 4. serve/families/glm.py - drafting, K/V window and picture settings translated; nothing refused that the host now does

**Fixed; three new tests, fail-before shown. Committed `23304d5412`.**

- Before: glm.py refused `--kv-resident` and `--mtp` (drafts) by name and did not wire pictures, though the joined host
  now does all three.
- After (serve/families/glm.py, `GlmPort.translate`):
  - `--kv-resident N` -> config `kv_window = N` -> the host's `--kv-window N` (serve/model_host.py maps
    `kv_window` -> `--kv-window`; host_main.cpp:209-215).
  - `--mtp <pack>` -> config `mtp_pack` -> the host's `--mtp <pack>` (host_main.cpp:158).
  - `--spec N` -> config `draft` (N >= 2 -> N - 1). The old `--spec` is the round's window width in tokens
    (src/program/generate.cpp:2910, `n_max = spec - 1`); the host's `--draft` is the drafts a window carries, width
    `1 + draft` (app/model_host/host_main.cpp:182, :549 `card_demand(..., 1 + a.draft, ...)`;
    models/glm/glm_pack.hpp:175 `draft_width_of`).
  - `--vision-mmproj` and the config's "vision" entry (`mmproj`, `exe`) -> config `mmproj` / `vision_exe` -> the host's
    `--mmproj` / `--vision-exe` (host_main.cpp:159-160).
  - `--kv-resident` dropped from `REFUSED`; the `--dflash` message updated - DFlash stays open and refused by name (the
    host serves no DFlash drafts; the host's drafts are the pack's MTP / NextN block).
- Tests (serve/test_glm_host.py): three new - `test_the_kv_resident_window_becomes_the_hosts_window`,
  `test_mtp_drafts_go_to_the_hosts_drafter`, `test_pictures_go_to_the_hosts_mmproj_and_vision_exe`;
  `test_what_the_host_does_not_do_is_refused_by_name` updated (drops the kv-resident and picture cases).
- **Fail-before shown:** against the pre-item-4 (merged) glm.py the three new tests error - `--kv-resident` / `--mtp` /
  pictures refused by name. With the translation they pass (`serve.test_glm_host`: 22 tests OK, 1 skipped - no
  `MODEL_HOST_TEST_TOY`).

### 5. Drafts per conversation, not batched - batch as mtpw_draft_queue does, or say with numbers from the code why not

**Saying with numbers why not, in this branch. Correctness is unaffected; batching is a throughput follow-up.**

- The engine-side draft run is serial: `host_draft_run` loops the requests one at a time (glm_host.cu:1113
  `for i < reqs.size()`), and each request's chain is `want` steps of **single-row** kernels (mv_nt n=1 :1183/:1206;
  `rows_dsa` 1 row :1190; `rows_moe` 1 row :1196), each step synchronized (:1214). So R conversations x W draft steps
  are **R*W single-row launches and R*W syncs**; the GPU runs one conversation's draft at a time.
- The old engine batches: `mtpw_draft_queue` takes n <= 16 conversations (src/core/glm_mtp_rows.cu:1011), builds one
  `RowSeq` per conversation (`base[gf::kMaxMvNt]`, :1041), and with `SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS` on by default
  (:1035) runs "the conversations' draft steps as batched rows of the NextN block" - n conversations' step j as one
  batched row, so ~W batched launches/syncs instead of n*W.
- Why not batch here:
  1. **Correctness is unaffected.** The verify window verifies: a wrong, missing or serially-produced draft is simply
     not accepted (`host_win_commit` keeps only what verifies; a failed draft step breaks cleanly, glm_host.cu:1215-1216).
     The glm-draft review said as much: "correctness is unaffected (the window verifies), throughput is. Batching is the
     follow-up if it matters."
  2. **Drafts are a small fraction of a decode step.** The verify window (`host_window`) runs `width` rows through the
     full trunk (all layers, batched `rows_pass`, glm_host.cu:859-866); the draft runs a **single** NextN layer (1 of
     n_layers + 1) for W single-row steps. The R*W -> W launch saving on the small block is minor end to end, at the
     host's typical chat counts (group_min = 4, GLM-ON-HOST.md "How a call works").
  3. **Not verifiable without a card.** Batching is a substantial .cu rewrite (interleaving per-conversation cache rows
     + pooled keys into batched NextN rows, mirroring `mtpw_draft_queue`'s per-conversation `mtpw_bind` /
     `mtpw_cache_rows` / `pool_reserve_seq`, glm_mtp_rows.cu:1051-1075). This branch is card-free; a half-verified
     engine rewrite is a risk, not a deliverable.
  4. **The scheduler already batches at the API level.** `drafter_->propose(reqs, out)` takes all rows in one call
     (host_loop.cpp:1883), so the host receives every conversation together; the engine-side serial run is a pure
     throughput optimization, not a correctness or integration one.
- Recorded in docs/design/GLM-ON-HOST.md, unit 4. If card profiling shows draft throughput matters, batching
  `host_draft_run` to mirror `mtpw_draft_queue` is the follow-up (the numbers: R*W synced single-row launches vs W
  batched).

### 6. docs/design/GLM-ON-HOST.md - the state of every unit and ONE ordered card test list

**Done; committed `b017b56b01`.**

- The joined-state header: the three units merged; the serve side translates drafts / the K/V window / pictures and no
  longer refuses them by name; DFlash, the profiles and the refused engine switches still are.
- "Who does what": the MTP / DFlash row now reads "unit 4, joined (host_draft_run over the window's record); card gate
  below. DFlash: open, refused by name."
- "What the host lacks" item 2: the window is joined (`host_open` offsets by `-split`, records `dsa_lat_host`) but the
  reads across the split are open (no kernel reads the host tier yet).
- Unit 4: joined; the item 3 (give-way safe) and item 5 (drafts serial, with the numbers) findings appended. Unit 5:
  joined structure / booking (`glm_kvwindow_test` 39) + the reads-across-split open. Unit 6: glm.py's translation noted.
- A new "## Card tests" section: **one ordered list (8 tests)** with commands and expected results - plan/describe
  all-on / all-off (item 2), unit 2 one chat on 1..16 cards, unit 3 rows together + the RAM tier, unit 4's four draft
  invariants, item 3 give-way under draft load, unit 5 / item 1 the window with `ctx > window` (reads-across-split
  expected to fail - the gap; `--kv-window 0` correct), unit 6 pictures (REPORT-glm-pictures-144.md's commands), and
  the serve-side translation (item 4). The build commands use CUDA, touched targets only, `-j6` (RULES 1.4.1).

## The extra bug the reading found (fixed)

- **No code bug beyond the plan's items.** The join introduced no regression: all seven GLM CPU tests and
  `serve.test_glm_host` are green against the merged tree.
- **Doc staleness from the merge, fixed in item 6:** GLM-ON-HOST.md still said drafts and KV-resident were "refused by
  name" (contradicting item 4's translation) and unit 6 still attributed `serve/families/glm.py` to ports-server-144.
  Both corrected.

## Done / not done (honest)

**Done (in the tree, built, CPU-tested, committed):**
- Item 2 - the booking verified and pinned with 15 regression checks (`ead435e2fe`).
- Item 4 - glm.py translates drafts / the K/V window / pictures; three tests, fail-before shown (`23304d5412`).
- Item 6 - GLM-ON-HOST.md's joined state + ONE ordered card test list (`b017b56b01`).
- Items 1, 3, 5 - answered with file:line and recorded in GLM-ON-HOST.md (`b017b56b01`) and here. Engine readings
  only; no code change, because they are existing engine behaviour / gaps, not join regressions, and the fixes are not
  CPU-verifiable.

**Not done (honest):**
- **No card ran any of this** (the plan's constraint). Every card gate is the manager's (GLM-ON-HOST.md "Card tests").
- **Item 1's reads-across-split is not implemented** (engine work, needs a card): a chat whose context passes the window
  is not served correctly until the mla / rows / window / token kernels read the host tier. Documented, not fixed.
- **Item 5's draft batching is not implemented** (justified with numbers; a throughput follow-up if it matters on a card).
- **The merged `glm_host.cu` shows a CUDA check but no HIP check** (glm-kvwindow `a06e4d213f`, nvcc 13.1 arch 90); the
  joined branch targets gfx1201 (AMD), so a targeted HIP `-fsyntax-only` on it is advisable before an AMD build (below).
- `saguaro-glm` stays the default (`DEFAULT_HOST` in serve/families/glm.py); the flip is after the card tests (unit 9).

## Tests run and their results

CPU build: `cmake -S . -B scratch/build -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON -G Ninja`; targets built
`-j6`. The plan-named test modules, run one at a time, fresh against the joined tree:

| module | result |
|---|---|
| glm_spec_test | ok |
| glm_host_pack_test | 89 checks, 0 failed |
| glm_draft_test | 38 checks, 0 failed |
| glm_mem_route_test | ok |
| glm_pic_tower_test | 104 checks, 0 failed |
| glm_pictures_test | 21 checks, 0 failed |
| glm_kvwindow_test | 39 checks, 0 failed (item 2's +15) |
| serve.test_glm_host | 22 tests OK, 1 skipped (no MODEL_HOST_TEST_TOY) (item 4) |

**Fail-before shown:**
- Item 4: against the pre-item-4 (merged) serve/families/glm.py the three new translation tests error (`--kv-resident` /
  `--mtp` / pictures refused by name); with the translation they pass.
- Item 2: the booking was already correct in the merge, so the +15 checks are regression pins (they pass against the
  merged tree). The window booking's own fail-before proof is glm-kvwindow's `5934d1d59b` (glm_pack.hpp reverted, 8 of
  24 fail, exit 1; restored, 24/0).

## GPU tests left to the manager (I ran none - no card)

Per the plan: no card, no engine run, no model start. The ONE ordered card test list is docs/design/GLM-ON-HOST.md
"## Card tests" (8 tests, commands + expected results). Left to the manager specifically:
- **Unit 5 / item 1** - the reads-across-split (card test #6): expected to fail today (the gap); `--kv-window 0` serves
  the same context correctly.
- **Item 3** - give-way under draft load (card test #5): no corruption, the drafts verify, the answers complete.
- **Item 5** - draft throughput (serial vs batched): profile on a card if it matters.
- **Units 2-4, 6** - the standard card gates against `saguaro-glm` (same prompt and seed -> same output).
- **HIP** - the merged src/core/glm_host.cu (this branch's only GPU diff from base) shows a CUDA check but no HIP check;
  before an AMD (gfx1201) build, run a targeted HIP `-fsyntax-only` on it (tools/hip_syntax_check.py's own configure +
  entry_command for that one file, as glm-pictures-144's transient scratch/hip_check_changed.py did - never the
  668-file sweep, which the plan says to skip).

## CUDA / HIP for this branch's changes

**This branch's own work changed no GPU source file**, so there is no CUDA / HIP `-fsyntax-only` check to run on it:
item 2 is a CPU-only test (models/glm/tests/glm_kvwindow_test.cpp), item 4 is Python (serve/families/glm.py,
serve/test_glm_host.py), item 6 is docs, and items 1 / 3 / 5 are readings of existing engine code (no change). Per the
plan's "files with no HIP part: say so", that is the statement. The merge-borne `glm_host.cu` is addressed under "GPU
tests left to the manager" above.

## Known gaps

1. **Reads-across-split (item 1).** An attention read below split is wrong until the mla / rows / window / token
   kernels read `dsa_lat_host_`. Affects every path once `ctx > window`. Engine work, needs a card (GLM-ON-HOST.md
   "What the host lacks" item 2).
2. **Drafts serial, not batched (item 5).** R*W synced single-row launches vs W batched. Correctness unaffected; a
   throughput follow-up if it matters on a card.
3. **Give-way safety is contractual (item 3).** `host_quiet` does not quiesce windows/drafts; it relies on the
   single-threaded host loop. Keep the invariant: give-way only at the loop's quiet points.
4. **`glm_host.cu`'s HIP check is unverified** (merge-borne, CUDA-checked only) - see above.
5. **The picture loan is an estimate** (2 GiB, `kVisionLoanEstimate`) until `vision-glm --measure` measures it
   (glm-pictures-144's gap, inherited).
6. **The draft path's interleaving gap** (glm_mtp_rows.cu:887-888 reads the image rows; a text chat's empty seat clears
   them before an image chat's window-cache fill reads them) - inherited from glm-pictures-144, not CPU-verifiable, a
   card check.

## Open questions

1. Should the reads-across-split (item 1) be prioritized? It is the main functional gap in joined unit 5: it blocks
   correct serving of any long-context chat with the K/V window on.
2. Should draft batching (item 5) be done at all? Only if card profiling shows draft throughput matters; the window
   verifies either way.
3. Should the manager run a targeted HIP check on the merged `glm_host.cu` before an AMD build? (glm-kvwindow checked
   CUDA only.)

## Commits

- `6b081db9cf` - Merge q1-int-144 into glm-joined-144 (glm-draft + glm-pictures/ports-server).
- `2cd665db09` - Merge q1-glm-kvwindow-144 into glm-joined-144 (the K/V window).
- `23304d5412` - item 4: serve/families/glm.py translates the drafts, the K/V window and the pictures (3 tests, fail-before shown).
- `ead435e2fe` - item 2: the plan books the drafter, the window staging and the tower each once, verified (+15 checks).
- `b017b56b01` - item 6: GLM-ON-HOST.md's joined state + ONE ordered card test list; records items 1 / 3 / 5.
- items 1 / 3 / 5: analysis only, no code change; their findings live in `b017b56b01` and in this report.