# REVIEW-RESULT - qwen4-ep-build (SAGUARO_QFN_EP), diff aaf9e5805a..HEAD vs PLAN/REPORT-qwen4-ep-build

**VERDICT: MERGE** - this is the second pass over the branch: the first review (dc98a94638) returned FIX-FIRST on one
high (H1, the unguarded concurrent-holder race) and four nits (N1-N4); the fix round (1eb001899a, 6eb52fed4f,
241fcecbde, e3809e8533, FIX-REPORT 1f106c123e) is in HEAD. I re-read the whole diff hunk by hunk against
PLAN-qwen4-ep-build.md, REPORT-qwen4-ep-build.md and ref/DESIGN-qwen4-ep.md, verified each fix landed and is correct,
and ran the plan's named CPU tests myself. H1 is fixed and its coverage holds; N1/N3/N4 are fixed; N2 is
deliberately not changed and the reason stands. I found no new correctness bug, no switch-off behaviour change, no
lock/thread/interleaving defect, and no path or secret leak in the code. Nothing blocks the merge; the only items left
are the build's own disclosed limitations and the manager's GPU A/B (listed at the end).

Reviewed `git diff aaf9e5805a68cb598fca0620db7a5a79ad56b708..HEAD` (14 commits: the seven DESIGN 4.5 steps 1-7, the
report, the first review, the four fixes, FIX-REPORT; 15 files, +1680/-27 incl. the three reports) at HEAD
`1f106c123e`.

## The first round's findings, verified at HEAD

### H1 (high) - FIXED, coverage holds

The race was real: one `EpGroup` (`drive.d.ep`, generate.cpp:9866) is shared by every stage's Drive (`drive_sync`
copies `d.ep`, generate.cpp:1784; each stage sets its own `ep_self`, generate.cpp:1808, :12713, :19022), and under
`SAGUARO_STAGE_SERVE` the stages' threads serve windows at once, so two stages could call the same holder's
`PeerExperts::launch`/`finish`/`release` with no lock in the path (peer_experts.hpp carries no mutex; `launch` writes
the shared `h_meta_`/`h_x_`/`row_of_`/`launched_rows_` and enqueues on the holder's stream, peer_experts.cpp:305-386).
The build made the `EpGroup` counters atomic for that concurrency (expert_source.hpp:505-513) but not the objects.

The fix is the one line the review named, in the `SAGUARO_STAGE_SERVE` guard list beside the peer-device refusal:
`if (off == nullptr && drive.d.ep != nullptr) off = "SAGUARO_QFN_EP (the group's holders take one window at a time)"`
(generate.cpp:18976-18977), with the why in the comment above it; `off != nullptr` prints "SAGUARO_STAGE_SERVE is off
beside ..." and skips the stage-serving setup (generate.cpp:18979-18982), so the mode turns STAGE_SERVE off with the
reason. Both `=1` and `=split` pass through this list (generate.cpp:18955). docs/SETTINGS.md's `SAGUARO_QFN_EP` row
names it, as the review asked.

I re-checked the coverage the fix report claims, and it holds:

- Without STAGE_SERVE the dispatch is serial. `Verifier::service` calls the pool callback synchronously on the calling
  thread (`pool(user, ...)`, verify.cpp:5674 body, the call at verify.cpp:5757), and the pipelined loop / `pl_drain`
  service one verifier at a time on the host thread (generate.cpp:13091). `--pipeline-windows` makes the *GPU* work of
  two windows overlap, not the host dispatch: each window's layers are still served to completion by the host thread
  before the next is serviced. The EP launch/finish (expert_source.cpp:5809, :6103) run on that thread.
- `expert_pool_dispatch_multi` is the only EP site; the single-token `expert_pool_dispatch` carries no EP and refuses a
  native pack outright (expert_source.cpp:5405-5410), and EP refuses a non-native pack at load (generate.cpp:9413), so
  the two can never meet.
- The prompt path's concurrent reads (`SAGUARO_PIPED_CONCURRENT`, generate.cpp:27184-27208; slot admit, :16109) run
  prefill's own MoE kernels and never set or read `d.ep` - the only two writes of `d.ep` are generate.cpp:9866 and the
  `drive_sync` copy at :1784. So `ConcurrentReadSetup` need not name EP, and the guard at the one site that can serve
  windows concurrently closes the race.

The per-holder mutex (the review's other way) was rightly not taken: concurrent serving beside EP is not what the
design asks for, and a mutex would put lock contention into the A/B the mode exists for.

### N1 - FIXED

`ep_refill`'s `filled == 0` path is split out and now sets `e = "the re-partition left this card no experts"` before
returning false (generate.cpp:9581-9586); the `verify_slot` check stands unchanged for `filled > 0` (generate.cpp:9588).
The caller prints `"SAGUARO_QFN_EP=1, CUDA%d: %s"` with it (generate.cpp:9596), so a card left with no experts is
refused with the card and the why, as every other EP refusal carries. The old short-circuit's no-index property is kept
(`filled == 0` iff the card's list is empty, so `ep_per[c][0]` is never indexed on that path).

### N2 - deliberately NOT changed; the disposition stands

`test_parity` (qfn_ep_test.cpp:241) exercises the real `qfn_ep_partition`/`qfn_ep_write_residency`/`qfn_ep_holder` and
checks the misroute property that matters (every entry written exactly once, parts and combine bit-equal to the unsplit
run), but the exchange mechanics (launch/finish/zeroing/flag ordering) are re-implemented in the mock, not called. The
first review framed this as an honesty note, not a defect, and the fix report's reasons hold: the exchange is
CUDA-facing, a CPU mock of it would test the mock rather than the code (the design's "on a CPU-only mock where
possible", DESIGN 4.5 step 7), and the real witness is the manager's KL A/B (REPORT section 2). The zeroing
interaction's premise - `launched_direct()` uniform across holders - holds statically: `direct` is set once per
dispatch from the same value for every holder (peer_experts.cpp:307-308) and `EpGroup::launched_direct()` reads it
(expert_source.cpp:5537-5542). Noted so the A/B is not read as double-covered.

### N3 - FIXED

Of the review's two ways out, "ignore the flag's value for these reads" is taken (refusing the pairing would undo step
1's design-asked lift). The peer tier is not opened beside the group (generate.cpp:9834, `!qfn_ep_on()`), so the flag
is inert, and the four reads that keyed the absent tier now gate on it: the `SAGUARO_PEER_HOT` re-rank
(generate.cpp:5798, which beside the group would also reorder the profile the re-partition reads), the NUMA bind list
(generate.cpp:6648), the session-dir refusal (generate.cpp:20321) and its session-files twin (generate.cpp:24953, gated
with the dir so the two agree). The conservative feature-off reads (`--pipeline-windows`' auto-default and refusal,
`SAGUARO_PIN_BY_NEED_SKIP`, the vram-follow give, the `o.peer_device < 0` conditions) are left, as the review
classifies them - turning a feature off beside an inert flag breaks nothing.

### N4 - FIXED

REPORT-qwen4-ep-build.md:62 now names the install's venv python the way the repo's own docs do (`.venv/bin/python`, as
docs/INKLING2.md and bench/card-138 name it), not the box's path; the jinja2 note stands. Prose only.

## Findings of my own (none blocking)

No high, no medium, no nit that warrants a fix commit. Three low observations, recorded for completeness:

- **L1 (process doc, not code).** FIX-REPORT.md:78 quotes the pre-fix external venv path while describing what N4
  changed. It is a quotation inside a fix report documenting a fix, not a dependency - the build report itself is clean
  (N4) - and removing it would make the fix report less clear. Left as it is. (This review names `.venv/bin/python`,
  not the box's path.)
- **L2 (defensive dead code, harmless).** The `n_ep > EpGroup::kMax` refusal (generate.cpp:9616-9621) is unreachable:
  the split validation already caps `split_devs.size() < SplitDrive::kMax` (generate.cpp:4086, `kMax = 8`), so
  `n_ep = 1 + stages.size() <= 8`. It sits after the refill, so were it ever reachable it would refuse after expensive
  work - but it cannot fire. Harmless; a belt-and-braces check.
- **L3 (disclosed limitation, the build's, not new).** `finish()`'s spin is unbounded - a stuck holder hangs the pool
  thread; `SAGUARO_QFN_EP_DEBUG` names it past 10 s (peer_experts.cpp:400-409) but bounds nothing, and `release()`'s
  2 s bound runs only after a failure (peer_experts.cpp:421-437). This is REPORT section 7.1's open question, not a
  regression; a bounded finish is the obvious follow-up and is owed to the manager's A/B, not to this merge.

## The brief's checklist, item by item

- **Correctness bugs.** None found beyond the (fixed) H1. The re-partition arithmetic is sound: `qfn_ep_partition`'s
  per-card caps and the hot-set `keep_caps` sum to at most the cache room (generate.cpp:9505-9511), the candidate bytes
  and the refill's room check and `open_sized`'s slot layout all use the same `slot_stride(blob, slot_guard)`
  (generate.cpp:9497-9499, :9560-9566; expert_cache.hpp:151), and the share-1.0 fit refusal names the leftovers
  (generate.cpp:9532-9540). The exchange moves rows at the router's index into the owner's parts buffer before the
  untouched combine (rows not partial sums), so a homogeneous group stays bit-exact by construction (DESIGN 4.3);
  `finish` spins on each holder's stream in turn (expert_source.cpp:6103-6116), so every kind-2 row is in `out` before
  the dispatch returns. The capacity counters are consistent across the partition, the refill and the cache.
- **Feature-OFF byte-identity.** Holds at every site, read hunk by hunk. `qfn_ep_on()` is read once, default off
  (generate.cpp:451-456). The refusal keeps its words and `return 2` without the switch (`ep_lifts`, generate.cpp:4504);
  `set_peer_portable(o.peer_device >= 1 || qfn_ep_on())` reduces to the old expression (generate.cpp:3991); `ep_fill`
  is false so the profile fill (generate.cpp:9058-9060) and the stage fills (:9311-9317) are unchanged; the whole EP
  block is behind `if (qfn_ep_on())` (generate.cpp:9345) and leaves `ep_own` empty, `ep_group.n = 0`, `ep_holders`
  default-constructed (a no-op: `close()` returns on `device_ < 0`, peer_experts.cpp:103); `drive.d.ep` is null
  (generate.cpp:9866); every dispatch EP path is behind `d.ep != nullptr` (expert_source.cpp:5632, :5643, :5693, :5759,
  :5776, :5809, :5994, :6103) and reduces to the base behaviour when null; the `PeerExperts` external-cache reads
  (`has`/`slot_ptr`/`launch`/`adapt`/`close`) all branch on `ext_ != nullptr` and are the base when null
  (peer_experts.hpp:57-71, peer_experts.cpp:108, :328-336, :443); the `ep_self` writes are inert ints while `d.ep` is
  null; the four N3 reads gate on `!qfn_ep_on()` and are the old `o.peer_device >= 1` when off.
- **Locks / threads / stdout interleaving.** No new lock is acquired anywhere, so there is no nested-acquire question;
  the only new shared state is the atomic `EpGroup` counters (expert_source.hpp:505-513), correctly atomic, and the one
  concurrency that could reach the holders (STAGE_SERVE) is now refused (H1). The periodic line's "exactly one thread
  per multiple" holds via the increment's own value (`const int64_t ls = ++d.ep->layers_served`,
  expert_source.cpp:5842). Every new output is a single `fprintf` per line - the load line (generate.cpp:9675), the
  periodic line (expert_source.cpp:5858-5868), the stall line (peer_experts.cpp:405-407), and each refusal - so no line
  interleaving; the periodic line's `pk > 0` guard divides by nothing.
- **Generated files.** `serve/qfn_engine.py` is not in the diff (the design says so explicitly, DESIGN 4.2 - the server
  only passes the environment through; the mode is an engine-side read). `serve/env_switches.py` is the generator's
  output and `tools/gen_env_switch_table.py --check` passes (rc 0); the mode's four switches are the diff. The NEUTRAL
  classification in `tools/test_repeatable_switches.py` is honest: `apply_repeatable` (generate.cpp:1135) and
  `repeatable.hpp` carry no `SAGUARO_QFN_EP*` term, and the report leaves "should --repeatable pin EP off" to the
  manager (REPORT section 7.5). The four SETTINGS.md rows sit beside the DS4 EP ones (docs/SETTINGS.md:1058-1061) as
  the design asks, and the `SAGUARO_QFN_EP` row names the STAGE_SERVE refusal.
- **Tests exercise the change.** `qfn_ep_test` drives the real `qfn_ep.hpp` the load path and the dispatch use
  (`qfn_ep_partition`/`qfn_ep_write_residency`/`qfn_ep_holder`), including a routing-vs-repartition agreement sweep
  (qfn_ep_test.cpp:205-227) and the once-per-entry parity check that catches the misroute a zero row would hide
  (qfn_ep_test.cpp:241-317); registered in engines/qfn/CMakeLists.txt:458-463 beside route_window_test. The gap is N2
  (the exchange mechanics are mock-side), disclosed and dispositioned above.
- **No paths outside the repo, no secrets.** The code carries none. The diff's only absolute paths are in the
  review/fix artifacts' prose (L1); the build report's is fixed (N4). No key/token/password-shaped strings. The commit
  messages carry no attribution trailers (checked: 0 Co-Authored-By / Claude-Session / Assisted-by).
- **Kernel files / hc-fuse coordination.** None touched - the diff is host code, headers, the CPU test, CMake, the two
  python files and the doc; no `.cu`/`.cuh`. The hyper-connection kernels are untouched, and the overlap (the per-layer
  window/dispatch code) is named in REPORT section 6 for the second merge to re-verify.
- **The design's asks, present.** DESIGN 4.5 steps 1-7 all landed as one commit each; rows-not-partial-sums with the
  untouched combine; the sync rides the existing in-graph flag wait with the note beside `wait_handoff` (verify.cpp,
  comment-only, +6) and a bounded `release` for failed windows (peer_experts.cpp:421); the gates with reasons (Metal
  generate.cpp:4512-4523, sync-only :9376-9382, dmtp-unless-P2P :9391-9406, fit :9532-9540, prerequisites :9408-9446);
  the load + periodic counters and the `EP_DEBUG` stall line; answer 6 (the 2x P40 box) answered as the report says -
  EP runs with host-memory hops, dmtp is the only P2P requirement. The dmtp gate checks consecutive boundaries while
  the dm_split rule is a star; the report discloses the difference and the fallback (REPORT section 7.3), and the
  fallback still guards.

## What this review ran (CPU only, nothing that touches a card)

- `qfn_ep_test` (the plan's named CPU test) compiled and run under `-std=c++17` and `-std=c++20` (`-Wall -Wextra`,
  clean): all checks passed (both, from the final tree at HEAD).
- `python3 tools/gen_env_switch_table.py --check`: rc 0 (the four switches are what the tree's reads give).
- `python3 -m unittest tools.test_repeatable_switches`: 5 OK.
- Independent `-fsyntax-only` with the scratch CUDA stub (`scratch/cudastub/`, this review's only temp files):
  `generate.cpp` clean under `-std=c++20 -Wall -Wextra -DSAGUARO_HAVE_DFLASH2 -DSTRATA_VERSION='"1.3.10"'`; the
  no-DFLASH2 arm carries only the pre-existing `p2p_ok` unused note (generate.cpp:12545, present at the base);
  `expert_source.cpp` and `peer_experts.cpp` clean; `verify.cpp`'s diff is comment-only (its stub errors are
  pre-existing stub gaps, not the change).
- `#if`/`#endif` balance vs the base on every touched file: generate.cpp 156/156 against the base's 154/154 (+2/+2, the
  `SAGUARO_HAVE_DFLASH2` and `SAGUARO_GPU_METAL` blocks), 0 delta elsewhere - the RDNA lesson holds.
- No GPU work of any kind was run here (no engine, no CUDA/HIP test binary, no nvidia-smi load); the GPU list below is
  the manager's, as REPORT section 5 and FIX-REPORT already have it.

## GPU tests owed to the manager (none run here - the cards serve other work)

REPORT section 5's list stands, confirmed against the code, of the post-fix tree (the fix round touched generate.cpp):

1. The mangonel 4x T4 on-vs-off A/B: clocks locked, the shipped config (`--layer-split 11,22,33`, UD-Q4_K_XL,
   `--spec 3 --spec-min-p 0.5`), `SAGUARO_QFN_EP=1` against the default - 1 chat with drafting, 4 chats, a long read -
   against the 79/133/176 tok/s baseline (answer 3, locked, drafting on).
2. The KL witness against the unsplit run (design 4.3) - the exactness claim's witness - and the load/periodic lines'
   live behaviour: the load line's profile split (generate.cpp:9675), the periodic line every 16384 layer windows
   (expert_source.cpp:5858), and `enqueued 0` over many windows as the fallback tell.
3. The gates' live behaviour: the dmtp refusal on mangonel (1->2 is not P2P), the sync-only gate on a no-MTP run, the
   fit refusal on a tighter box (the named card), the `SAGUARO_QFN_EP_DEBUG` stall line past 10 s on a stuck holder.
4. The 2x P40 box (the #16 reporter's, answer 6): the sm_61 kernel family first (DESIGN-per-arch-kernels item 1), EP
   after (design 4.4's order). No P2P there: the exchange runs host memory; dmtp is refused as everywhere a boundary is
   not P2P.

Plus, from the fix round (FIX-REPORT's list, confirmed):

5. H1's guard, live: `SAGUARO_QFN_EP=1` beside `SAGUARO_STAGE_SERVE=1` over a layer split must print "saguaro serve:
   SAGUARO_STAGE_SERVE is off beside SAGUARO_QFN_EP (the group's holders take one window at a time)" and serve serially.
6. N1's refusal, live, on a tighter box where a card's cap absorbs nothing: the refusal must name the card and "the
   re-partition left this card no experts", not print a blank reason.
7. N3's inert flag, live: EP + `--peer-device` + the session dir / session files now proceeds (the tier's refusals no
   longer fire on the inert flag) - confirm on the A/B boxes that the session paths behave as under EP without the flag.