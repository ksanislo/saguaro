# FIX-REPORT-ling-draft-144 - the review's findings fixed (two critical, five nits)

Base: efdc8a6897 (the reviewed HEAD). Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST). Six commits, one per finding
(d796e0ad62 fix 1, b550f0d129 fix 2, ddf7e01aef nit 3, fd366b1122 nit 4, 4f1fc607cf nit 5, f1d2c4914e nit 7) and this
report. CPU only: no GPU, no engine, no model start; every path stayed inside the worktree (the tests ran with
TMPDIR=scratch/tmp).

## Finding -> what I changed (or why not)

### 1. CRITICAL - draft_row() leaves the conversation's meta.len at -1 - CHANGED (d796e0ad62)

bind_row()'s in-call sentinel (meta.len = -1) is restored by run() and keep() but not by draft_row(), so the host's
propose-before-decode step hit the fresh-position check with the chat standing at -1: the first drafted step killed
its request, with it the step's other rows.

- **models/ling/ling_spec.hpp**: `MetaGuard` next to StateMeta - it holds the meta part and the conversation's own
  length, and its destructor puts the length back on every exit of the scope it lives in, a failure included.
- **models/ling/ling_host.cu**: `draft_row()` holds `const MetaGuard guard{b.meta, req.row.pos}` from the successful
  `bind_row()` to its return. A draft writes no new trunk rows - the conversation stands where it stood - so the
  sentinel can no longer outlive the call. run() and keep() restore by hand as before: a call that fails half way
  leaves the sentinel standing on purpose (only a call at 0 is taken after it), so the guard is drafter-only.
- **Pinned** (the review's ask: a test that drives draft_row's contract around bind_row/restore): `meta_guard()` in
  models/ling/tests/ling_draft_test.cpp - the sentinel stands inside the call, the exit puts the conversation's
  length back, and a failed draft puts it back too.
- **Shown to fail without the fix**: the guard's put-back taken out (the mutation, nothing else) -> ling_draft_test
  **2 failed** (FAIL 140/147, `m.len == 42`); restored -> **34 checks 0 failed**. The engine-side path itself (the
  real draft_row over a card) stays card-test-only - no CPU test reaches the real engine - so the pin covers the
  bind_row/restore contract, which is the part that was wrong.

### 2. CRITICAL - the mtp_kv part's layout overlaps itself under the engine's addressing - CHANGED (b550f0d129)

The engine writes the block's K/V as two contiguous arrays indexed by absolute position (src/ling/ling_kernels.cu:510,
520, 533: `lat + p * lat_row_bytes`, `k_pe + p * n_rot`; its own allocation proves it - a ctx-wide lat allocation and
a SEPARATE k_pe one, src/ling/ling_model.cu:942-944, as the trunk's host binding gives each its own part). The
declared interleaved cell (lat row then k_pe row, one run a cell) put the lat row of position 1 over k_pe row 0 and
back again from there: every position >= 1 corrupted in FP16 and INT8, the block's attention reading garbage, drafts
rejected at best and card run 3's acceptance unable to pass.

- **The block's K/V is now declared the way the trunk does it** (the review's first option; the store's runs cannot
  carry two unlike sizes in one part): two per-cell parts - `mtp_lat` (bytes_per_cell = lat_row_bytes, the format the
  config asks) and `mtp_kpe` (bytes_per_cell = n_rot * 2), each one run (blocks 1) on the block's card. The bytes a
  position takes are unchanged (the two cells sum to the old one), so the booking stands.
- **PartIndex / state_parts / drafter_states** (models/ling/ling_spec.hpp): `mtp_kv` became `mtp_lat` + `mtp_kpe`
  (`mtp_h` unchanged); `drafter_states()` binds each from its own region - the `lat_row` parameter is gone, because
  the engine's stride now IS the part's bytes_per_cell, declared, not recomputed. `draft_row()`'s room check
  (models/ling/ling_host.cu) reads both regions.
- The store grows, windows, parks and saves a region run by run, so the two parts move exactly as the trunk's
  mla_lat/mla_kpe do; the round trip carries them.
- **Re-pinned** (the review's ask): `declaration_mtp` - the drafter is three parts (state 8 on one card, 10 on two),
  the sizes the engine's own (KL * 2 and R * 2 in FP16, the part names mtp_lat/mtp_kpe/mtp_h, the dev and the layer
  range); `store_round` now writes each part **the way the engine strides it** (`lat + p * lat_row_bytes`,
  `k_pe + p * n_rot`), so the round trip checks the layout the reader interprets, not the layout the writer declared.
  Without the change the pin fails: the pre-fix spec declares one part named `mtp_kv` whose cell is neither pinned
  size, so `find_part("mtp_lat")` is null and the declaration checks fail on it.

### 3. NIT - two new -Wsign-compare warnings - CHANGED (ddf7e01aef)

`placement_of()`'s loop was widened to `size_t i` but `n` stayed `int` (models/ling/ling_spec.hpp:515,518). `n` - the
card count - is `size_t` now; both comparisons are clean. The CUDA rebuild shows zero warnings and the HIP pass on
register.cpp zero (they were that file's only warnings).

### 4. NIT - the load line lies under --draft 0 - CHANGED (fd366b1122)

`max_drafts()` returned kWindow - 1 whenever `cfg_.draft <= 0`, so the host's default (host_main's `a.draft = 0`,
`hc.max_draft = 0`, no drafts offered) still printed "the MTP block drafts: up to 3 drafts a row". `max_drafts()` now
reads the host's switch first - 0 when `cfg_.draft == 0` offers none, the drafter's own most when the config is
negative (ModelConfig's default), the host's number capped by the engine's window otherwise - and the load line says
**"the MTP block is loaded, but the host offers no drafts (--draft 0)"** when it is 0 (ref/RULES.md: the load line
says what the drafter will offer). The spec's declaration is unchanged: the block's parts are in the layout either
way (DRAFT-3), and the host's own line still prints "draft 0" (host_main.cpp:951-953).

### 5. NIT - keep()'s defensive early return leaks the previous row's book - CHANGED (4f1fc607cf)

The refusal at `r >= views_.size()` (unreachable with the current host - WindowLog clamps to the step's rows) now
unbinds the row before's book before returning, as the review says: one line out of order.

### 6. NIT - books_ is never pruned - NOT CHANGED (decision; the fix is the manager's)

Neither of the review's two options is cheap here, and the unsafe one is worse than the leak:

- **"Drop it when the conversation ends"**: the Model interface has no conversation-end hook. `settle(conv)` fires
  per request (host_loop's finish()/fail()) and before a move (park) - not when a conversation ends; records outlive
  requests (store_.touch, idle_at, multi-turn chats). Adding the hook is a cross-cutting interface change (Model +
  HostLoop + every family), not a nit fix.
- **"Bound it"**: the only bound is eviction, and evicting a LIVE conversation's MtpBook is not provably safe on CPU
  and likely wrong. A fresh book (done = 0, tokens empty) drops mtp_draft's catch-up start to the ring's reach
  (ling_model.cu:6496); the re-derivation then reads ring rows the previous draft's speculative mtp_step calls may
  already have overwritten, and mla_decode reads the block's WHOLE K/V history (the engine's own words at
  src/ling/ling_model.cu:374-375), so garbage would persist for that conversation's life - trading a bounded RAM
  leak for corrupted drafts, unverifiable without a card.
- The growth itself is modest and leak-free in kind: conversation ids are never reused (store.cpp's `next_id_++`),
  so the map holds one entry per chat that ever drafted, one int a position (~1 MiB at 262,144), and no book is
  ever swapped into the wrong conversation. Left as is. If the manager wants it bounded, the clean fix is a
  conversation-end hook (or a store-side callback) that drops `books_[conv]` when the record leaves the store - an
  interface change and a decision for the manager, not something to guess at here.

### 7. NIT - missing trailing newlines - CHANGED (f1d2c4914e)

models/ling/ling_draft.hpp, ling_window.hpp, ling_host.cu and tests/ling_draft_test.cpp each end with a newline now.
(The branch's other files - ling_spec.hpp, tests/ling_spec_test.cpp, register.cpp, models/ling/CMakeLists.txt -
already did.)

## What I ran (all in this worktree, CPU only, no GPU touched)

- **CUDA build of the targets the fixes touch** - scratch/build-cuda as configured (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  sm_75): `ling_model` (carries ling_host.cu and register.cpp), `ling_spec_test`, `ling_draft_test`, `ling_unit_test`,
  each rebuild forced over the changed files, `nice -n 10 ninja -j 6`: **rc 0, zero warnings** (the review's two are gone).
- **The plan's test modules, one at a time** (TMPDIR=scratch/tmp, inside the worktree): `ling_spec_test` **180 checks,
  0 failed** (178 before; +2 from the re-pinned declaration); `ling_draft_test` **34 checks, 0 failed** (31 before;
  +3 from meta_guard); `ling_unit_test` **ALL PASSED**.
- **The fix-1 pin shown to fail without the fix**: MetaGuard's put-back taken out -> ling_draft_test 2 failed;
  restored -> 34/0 (above).
- **HIP -fsyntax-only on the three branch-changed files with a HIP part** - through the commands in the configure's
  compile_commands.json (the once-run `tools/hip_syntax_check.py --rocm ... --ggml ... --arch gfx1201` configure; its
  full sweep stays stopped, per the brief): models/ling/ling_host.cu, src/ling/ling_model.cu, models/ling/register.cpp
  - **all rc 0**. register.cpp: zero warnings (the review's two were its only ones); ling_host.cu: the warning set
  shrank by exactly the four placement_of warnings (the review's two source lines, each appearing twice);
  ling_model.cu: unchanged, 146 warnings identical to the review's log, all pre-existing. Output under scratch/fix-hip/.
- **No HIP part, so no check needed**: models/ling/ling_spec.hpp, ling_draft.hpp, ling_window.hpp, ling_host_seam.hpp
  (untouched this round), the two test files and models/ling/CMakeLists.txt (untouched this round) - none is in
  compile_commands.json; the headers compile inside the two .cu above.
- **serve/qfn_engine.py**: not touched by this diff (as at review; no generator/source change owed).

## Card runs left to the manager (none run here, per the brief)

The branch report's eight (REPORT-ling-draft-144.md "The card runs left to the manager", T4 first) stand, with three
updates from these fixes:

1. **Run 1's expected output changes**: the describe now carries `mtp_lat` / `mtp_kpe` / `mtp_h` (not `mtp_kv` /
   `mtp_h`) - three parts past the trunk's (8 on one card, 10 on two).
2. **Runs 3-7 could not pass before and can be run as written now**: finding 1 killed the first drafted step (run 3's
   drafted answer could not be produced at all) and finding 2 made the block's K/V garbage (run 3's "drafts accepted
   x of y" could never be non-zero). Both are fixed and pinned on CPU; the figures are the manager's to measure.
3. **Run 8 gets a new line to eyeball**: a default host run (`--draft 0`, the host's default) now prints "the MTP
   block is loaded, but the host offers no drafts (--draft 0)" (nit 4), where before it claimed 3 drafts a row.

## Rules

- **D-069**: no decision by a card's product name anywhere in the diff (the room rule reads `vram_bytes` only;
  drafter_on, models/ling/ling_spec.hpp).
- **ref/RULES.md**: the load line now says what the drafter will offer (nit 4). Feature OFF stays byte-identical (the
  review's checked-and-clean section stands): none of these commits touches the off path - MetaGuard is drafter-only,
  the parts' declaration changes what a DRAFTER conversation holds, and --draft 0's offer is unchanged at none.
- No push: the commits carry locally; pushing is the manager's job.