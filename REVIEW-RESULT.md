# H5 review round 3 (local agent, read-only) - the card's FIX-FIRST fixed: the drafter blocked the displacement save, the <= fix is right and OFF-invisible

MERGE-WITH-NITS

Round over the card round's commits (86f5d7663 card result -> 70668444f fix, 4c75f604e its test, 7e8c1e9e7 +
514e3685e the round-2 nits, a959d5dba FIX-REPORT); the base..HEAD invariants re-checked to stand as rounds 1-2 left
them. **No finding this round.** The card's gap is closed and closed the right way:

- **The diagnosis is true of the logs.** ref/card-rch5-engine.log (streaming+drafter): four `0 saved
  conversation(s)`, only the two exit saves of 3073 tokens, **no `not saved` note** - the guard fired before
  `save` - and the population named: `kept 27 of 40 drafts`. ref/card-rch5c-engine.log (control): displacement
  saves 3049, the restart reads 3005 back. `end` runs past the token list only with a drafter: `window()` sets
  it to `pos0 + done` per read chunk (hy4_model.cu:12991) and every `mtp_done` bump sits behind `M.mtp`
  (:10387), so with the flags OFF `end` tracks the conversation one-for-one and the card's innocent-streaming
  reading is confirmed.
- **`conv::save_on_displace`** (src/hy4/hy4_conv.hpp:103-105) is the old worth/pictures terms with equality
  relaxed to `n_state <= end`; the call (src/hy4/hy4_main.cpp:1082) passes `!held.empty()` as the picture term,
  reproducing the old `held.empty()`. The added `n_state >= min_tokens` term is not a behaviour change:
  `SlotStore::save` returns on exactly that term (hy4_main.cpp:879), so where the new guard stays quiet the old
  path called `save` which did nothing. HY4_SLOT_DIR unset leaves the whole branch behind `slots.on` (:1076) -
  OFF path untouched.
- **`state_save` takes `n <= x.end`** (hy4_model.cu:12504) after `mtp_settle()` before any device work
  (:12508) - the displacement save of a still-pending draft pass settles first. Ring rows start at
  `min(n, save_lo(x.ring_lo, x.end, x.ring))` (:12520): the rings physically hold [save_lo(x.end), end), and
  positions in [save_lo(x.end), n) still own their slots `p % ring` (stale drafts stand in [n, end) only); the
  min() covers only a whole-ring wrap no draft step reaches (`end - n` is a step, `ring` >= window + chunk), and
  a file that shape would carry no ring rows - `load_ok` admits `lo == n_file` (hy4_conv.hpp:60-61) while
  `resume_ok(n, n, back)` refuses every read (hy4_conv.hpp:70-71, checked before any cache is touched at
  hy4_model.cu:12663-12666) and `SlotStore::load` treats that face as "read normally" without deleting the file
  (hy4_main.cpp:943). With OFF, `x.end == n` and `ring_lo <= pos0 <= n` (post-forward, by the #1091 update at
  :12957 plus `ring_holds`) make both changes exactly round 2's code - byte-identical. `md = mtp_valid` cuts the
  block to [0, n) (hy4_model.cu:12521): rows below `n` are the conversation's own derivations, zeros past its
  mark as always.
- **The nit-2 gate is sound**: every `mtp_done` consumer is gated by `M.mtp` (the window bumps at
  hy4_model.cu:10387/:10411/:10415; `mtp_catch_up`/`draft` at :9379/:9521/:9548 run only under it; the anchor at
  :12962 needs `mtp_apos`, which the load sets to -1 at :12910) - so a drafter-less load keeping 0
  (:12908 `(f_mtp && x.M.mtp) ? std::min(md, n) : 0`) is the behavioural no-op the commit claims, and the
  dead upstream `slot_save`/`slot_load` readers (:12198, :12229, open question 1) stay dead.
- **The CPU test really exercises the decision**: `displace_area` (tests/hy4_conv_test.cpp:212-244) pins the
  card's two runs and the stale-rows-ahead shapes, keeps the end-behind refusal, walks the min/margin/picture
  edges (255/256, `from + min/2` strict at 3049/3050, the 53-token displacing chat, HY4_SLOT_MIN=1) and drives
  5,000 random shapes counting both branches - the card's ask, met.
- Round 1's five fixes re-found where they were left: md <= n_file + the load's clamp (hy4_conv.hpp:64,
  hy4_model.cu:12908), kFlagMtpSwa both sides (hy4_conv.hpp:34/:63, hy4_model.cu:12516-12519/:12670-12674), the
  krows bound (:12791), the `sp_done` read under `sp_mu` (:12595, one acquire per helper, no nesting), the
  forward's grow order host-rows-pools (:12695-12702).

Nits (none blocking):

1. hy4_main.cpp:116 - the new `#include "hy4_conv.hpp"` sits after hy4_pack.hpp in the alphabetical block
   (lane/model/pack) - cosmetic.
2. FIX-REPORT cites the old refusal at hy4_model.cu:12500; the guard stands at :12504 now (its own comment
   block shifted it by +4) - an anchor drift of its own making, harmless.
3. `displace_area`'s random loop recomputes `want` with the function's own formula (:234) - it pins against a
   future refactor of either side, not against a shared misreading; the fixed hand-worked cases carry the spec,
   as in the file's other areas. Noted, not a change ask.
4. Round-2 nit 1 (krows' floor of 1) left with a reason - I checked the reason and it holds: `T * rb <=
   kStateChunk` for every row that fits the buffer, a floor of 1 at least keeps `a += krows` (:12796) moving
   where a floor of 0 would spin, and a row past 32 MiB cannot pass the fixed `buf` at any floor - `kv_rb()` is
   a few KB for any pack that can exist. Accepted as designed; the comment at :12792-12793 says which part is
   the correctness bound.

Verified clean this round: the range adds no Python, serve, tools, CMake or generator file since c06899fcf
(serve/server.py's engine-list comments are exactly the two nit-3 names its :2121-2122/:2414 - checked in the
file; serve/qfn_engine.py and engines/qfn absent from the whole base..HEAD diff, so its generator was owed
nothing); no new locks, threads or prints; both conv2 error faces return before the caches are touched
(hy4_model.cu:12653-12666); the two card logs added under ref/ are the manager's traces - no secrets; no
Co-Authored-By/Claude-Session/Assisted-by trailers in the range; the only added line naming a path outside the
repo is prose inside ref/REPORT-a2-parity-127.md, the byte-identical history copy verified in rounds 1-2;
worktree clean.

CPU runs here, one module at a time, no GPU touched, engine built but never run: forced maya-hy4 recompile of
the touched TUs (mtime only, content untouched) - 0 errors, only the pre-existing :8761/:8833/mm3_os.hpp:159
warnings; `hy4_conv_test` (with the new displace area), `hy4_ring_test`, `hy4_elastic_test`, `hy4_snap_test`,
`hy4_plan_test`, `hy4_pstream_test`, `hy4_populate_test`, `hy4_tp_summer_test` - **8/8 passed**. serve/tools
suites not re-run: nothing touched them since their green at c06899fcf, checked by diff.

Owed to the manager (cards, all GPU): FIX-REPORT's list - the card's own scenario on these commits with
`--kv-streaming on --mtp` plus `--mtp`-alone and `--kv-streaming --drafting off` controls, the spec-on prefix
continuation of round-1 fix 1, and the report's original list 1-7 (slot_keep's seven scenarios across
plain/tp2/streaming/spill, the layout-conversion and drafter matrices, spec-on A,B,A exactness, tp2+streaming,
live `new_read=`/`read_ms=`, conv1 retirement, the HIP + RX 9070 XT and sm_70/75 builds) with the swa-MTP pack
audit. One measurement worth watching on the card: a prefix read of a file saved with stale draft rows needs
`ring >= (N - bl) + back + stale` (the file's ring section starts `save_lo` of the caches' end) - when it
doesn't hold the answer is the safe "read normally" face, never a mis-read, but it decides whether such a file
saves the re-read.

Read-only review: nothing written but this file; no GPU touched; nothing outside the worktree.
