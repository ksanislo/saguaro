# Future improvements

Decisions that stay closed on our cards but should reopen elsewhere. One section per idea, newest first: what was
measured here, and the concrete condition under which the idea wins.

## May win on other cards

### X5: decode work stealing on a layer split (SAGUARO_DECODE_WORK_STEAL) - 2026-12-03

An idle stage card computes some of the busy stage's routed expert rows (from its own cache or the resident RAM
copy, rows back over PCIe). The rules and the cost model are in
`engines/qfn/include/strata/core/work_steal.hpp` (`work_steal_test` pins them, CPU only); the data path was not
built because the off-card estimate on the fleet rig is 0 against the plan's 3 % bar.

Measured/broken-even here (docs/media/monitor-4xT4.svg, 4x Tesla T4, 8 chats decoding): the busy cards' PCIe links
are under 4 % busy, so a steal cannot move a miss cheaper than the copy engine already does, and a cold 3 MiB blob
costs the idle card 0.27 ms to copy before a row that takes 0.02 ms to compute - against the 0.12 ms of CPU-pool
time it removes (break-even link ~29 GiB/s). A warm row always pays (the shipped helper: 59 ms against 34 ms per
window, `remote_expert_opt`), but a split's stage caches only its own layer range, so cross-stage warm hits are ~0.
The Tesla P40 (Gen3, sm_61) is the same verdict: the copy dominates, its DP4A rows even more so.

It reopens where:
* the link is at or above the ~29 GiB/s break-even (PCIe 5.0 x16 ~45 GiB/s, or NVLink) AND the busy stage's step
  waits on its CPU row tier (price it first: the model in `work_steal.hpp`, or a SAGUARO_DECODE_TIMING=1 run);
* a stage card genuinely idles mid-window (the split's own `--pipeline-windows 2` bubbles, few slots), and its
  window covers the steal: `warm_rows_within`;
* and the same (layer, expert) is hot on both sides, so the idle card caches it (a shadow tier): the warm rule
  then prices the steal at compute + a row return only.

Until a rig meets those terms the switch stays unset and the engine carries no code path for it.
