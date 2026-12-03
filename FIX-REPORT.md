# H5 fix round (card) - the manager card's FIX-FIRST + the open round-2 nits (Hy4 saved conversations, Saguaro 1.2.7)

Plan: `./PLAN-h5-hy4-stream-saves.md`. Review: `REVIEW-RESULT.md` (manager card, RX 9070 XT,
FIX-FIRST). Branch `saguaro/q1-h5-hy4-stream-saves`, fixing on top of the card commit 86f5d7663.
One FIX-FIRST finding, two cheap round-2 nits fixed, one left with its reason; commits
70668444f (the fix), 4c75f604e (its CPU test), 7e8c1e9e7 (nit 2), 514e3685e (nit 3). Engine rebuilt
with nvcc after every change that touched it (**compile only - no GPU was ever touched, no server
started, no nvidia-smi**); every test run CPU-only, one module at a time. The previous round's
report (the review's findings 1-5) stands in git at commit c76f28934.

## Finding (card, FIX-FIRST) - displacement saved nothing with `--kv-streaming on --mtp`. **Fixed** (70668444f 4c75f604e). The drafter blocked it; streaming did not.

**Which of the two blocks it, and why.** The displacement call (hy4_main.cpp, where the short chat's
GEN finds `from` past the shared start and drops the cached conversation) was guarded by
`state.size() == m.end()`, mirroring `Model::state_save`'s `n != x.end` refusal. With a drafter
loaded, an answer that ends on a step **with a rejected draft** leaves those rejected drafts' rows
in the caches at positions `[state.size(), end)`: `end` tracks the rows the last verification
forward read (`window()`: `end = pos0 + done`; the draft step reads `k + 1` rows at
`pos .. pos + k`, hy4_model.cu:12983) while the serve loop's token list ends at the conversation's
last real token - the card's turn 1 "kept 27 of 40 drafts" is exactly that population, and the
answer ended on `stop`. So the equality was false, no save was attempted (no `not saved` note in
the log - the guard fires before `save`), and the QUIT save of such a state would have met the same
refusal inside `state_save`. The card's first shutdown then correctly saved nothing anyway (the
cache held the 53-token short chat, below `HY4_SLOT_MIN`), and its second one saved 3073 tokens
because that turn happened to end with `end == state` - matching the card's read of the traces.
Streaming is innocent: it decides *where* a row stands (VRAM / pinned / spill tier / drive), never
how far `end` runs - without a drafter `end` tracks the tokens read one-for-one and the guard holds
for every step, which is why the control (`--kv-streaming off --drafting off`) saved 3,049 tokens
on displacement and read 3,005 back.

**Both covered.** The fix removes the layout- and drafter-sensitivity from the decision, so any
combination of the two flags saves:

- `src/hy4/hy4_conv.hpp`: `save_on_displace(from, n_state, end, min_tokens, pics)` - the serve
  loop's decision, pure and CPU-tested: worth a file (`min_tokens`, the `from + min / 2` margin),
  no pictures, and `n_state <= end` instead of equality - the rows `[0, n_state)` are the
  conversation's real ones whatever sits past them, and the file's rows are positions, so the
  streamed layout, the spill tier and the drafter's rows all ride it either way. `save_lo`'s doc
  now says plainly that its `end` is the end the *caches* run to.
- `src/hy4/hy4_main.cpp`: the displacement call routes through `conv::save_on_displace` (the old
  worth/pictures terms unchanged); the QUIT save needed no guard change - `state_save` was the
  blocker there, and no longer is.
- `src/hy4/hy4_model.cu` (`state_save`): takes `n <= x.end` (the comment says whose rows the range
  is); the ring rows start at `save_lo` of **`x.end`**, where the stale drafts have written over
  the oldest conversation rows below it (`min()`-clamped at the whole-ring-wrap edge no drafter
  bound reaches - such a file carries no ring rows and every resume face refuses it rather than
  mis-reading a stale one); `mtp_valid` cuts the block to `[0, n)` as always. A file saved
  mid-draft reads back by the prefix route fix 1 of the last round cleared (`md <= n_file`, the
  mark comes back clamped to the read length, the rest re-derives at the next draft step), so the
  restore side needed no change.
- `tests/hy4_conv_test.cpp`: the decision's area (4c75f604e) - the card's two runs (end at the
  conversation; two and a step's worth of stale rows ahead of it), `end` *behind* the list still
  refused, the short chat itself not saved, the `min`/`from + min/2`/picture edges,
  `HY4_SLOT_MIN=1`, and 5,000 random shapes.

## Round-2 nit 1 - `krows`' floor of 1 outruns `buf` for a latent row past 32 MiB. **Not taken - not cheap.**

A single row bigger than the 32 MiB `buf` cannot pass through `get_stream`'s row-chunked copy *at
all* at any floor value - removing the floor would just move the overflow from a stall to a
zero-row spin, and making it truly safe means re-structuring the buffer (or refusing formats the
file scheme does not need - `kv_rb()` is a few KB for any pack that can exist). The `min()` alone
is the bound that holds for every real row size; the round-2 review itself graded this latent and
harmless. Left as fixed in 546b14638, with the comment saying which part is the correctness bound.

## Round-2 nit 2 - `mtp_done` came back clamped even for a drafter-less load. **Fixed** (7e8c1e9e7).

`state_load`'s restore is now `(f_mtp && x.M.mtp) ? std::min(md, n) : 0` - the mark is the
drafter's own state and a start that runs no drafter keeps 0, gated like the block's reads, the
header bit and every consumer already are. Behavioural no-op (nothing consumed it; the forward's
anchor needs `mtp_apos`, which only `draft()` sets), but the mark now cannot come back at all where
no block will draft.

## Round-2 nit 3 - "three engine lists" were two. **Fixed** (514e3685e).

`serve/server.py` names engines in two comments (`_pp_read_fields`' docstring :2121, the solo-path
comment :2414 - `git show 0825e2e63` touched exactly those two lines); the tagged-path comment
names none. REPORT-h5-hy4-stream-saves.md's section 4 and its file table now say two.

## Re-ran here (all CPU, one module at a time; engine built, never run)

- `cmake --build build --target maya-hy4` after each commit touching C++/CUDA: clean, 0 errors;
  the only warnings are the pre-existing pair the reviews name (`hy4_model.cu:8761`/`:8833`,
  `mm3_os.hpp:159`).
- The 8 hy4 CPU ctest set, rebuilt and run one module at a time: `hy4_conv_test` (with the new
  displacement area), `hy4_ring_test`, `hy4_elastic_test`, `hy4_snap_test`, `hy4_plan_test`,
  `hy4_pstream_test`, `hy4_populate_test`, `hy4_tp_summer_test` - 8/8 ok.
- The serve and tools suites were not re-run: no commit this round touches a Python, serve or
  tools file (`serve/server.py` and `serve/qfn_engine.py` unchanged, so its generator was not run
  either); they were green under the round-2 review at c06899fcf.

## Left to the manager (cards - nothing here was run on a GPU)

1. **The card's own scenario on these commits** (`--kv-streaming on --mtp`): 3,000-token turn,
   displacement by a short chat, restart, continue - expect a `saved a conversation of ~3050
   tokens` note at the displacement (the drafter's stale rows no longer block it), `read back a
   saved conversation` after the restart with the continuation reusing it (no full re-read), and
   the answers matching the displaced-in-place run. Repeat with `--mtp` alone and
   `--kv-streaming on --drafting off` to close "cover both" on the card; the OFF/OFF control should
   read as before. A displacement landing on an all-accepted last step saves the whole thing -
   several displacement cycles make the rejected-draft shape near-certain.
2. The spec-on prefix continuation owed since round 1 fix 1 (regenerate / cut-back into a file
   saved mid-draft) - run it on a build that includes these commits.
3. The previous report's list 1-7 stands unchanged (slot_keep's seven scenarios plain / `--tp 2` /
   `--kv-resident` / `--kv-resident --kv-spill-res`; the layout-conversion and drafter matrices;
   the spec-on A,B,A exactness run; tp 2 with streaming; live-server `new_read=`/`read_ms=`; conv1
   retirement; the HIP build + RX 9070 XT run and the sm_70/75 builds), and round 1 fix 2's swa-MTP
   pack audit (a config audit, not a run).
