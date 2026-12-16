# FIX-REPORT - qwen4-ep-build: REVIEW-RESULT's findings fixed, one commit each, and what is owed to the manager

REVIEW-RESULT.md (dc98a94638) on the diff aaf9e5805a..HEAD: one high (H1), four nits (N1-N4).
Verdict: H1, N1, N3, N4 fixed, one commit each; N2 deliberately not changed, with the reason below.
Every check here is CPU-only - nothing that uses a GPU (no CUDA/HIP test binary, no engine, no
nvidia-smi load); the cards serve other work and the GPU list at the end is the manager's.

## FIXED

### H1 (high) - the shared holders were not concurrency-safe, and nothing refused the concurrent configurations - commit 1eb001899a

The fix is the one line the review names, beside the peer-device refusal in the SAGUARO_STAGE_SERVE
guard list (engines/qfn/src/program/generate.cpp:18976):

    if (off == nullptr && drive.d.ep != nullptr)
        off = "SAGUARO_QFN_EP (the group's holders take one window at a time)";

with the why in a comment above it (the group's holders are shared by every stage's Drive - drive_sync
copies d.ep, each stage sets its own ep_self - and the stages' threads serve windows at once, so two
stages dispatching different layers would call the same holder's PeerExperts::launch/finish/release
with no lock in the path; the peer-device refusal above is the precedent: a shared cross-card tier
that cannot take concurrent serving turns this off). docs/SETTINGS.md's SAGUARO_QFN_EP row names it,
as the review asks ("the row lists the refusals and does not name this one"): beside SAGUARO_STAGE_SERVE
the mode turns that off, with the reason.

Why the guard and not a per-holder mutex (the review's other way): concurrent serving beside EP is not
what the design asks for (DESIGN-qwen4-ep builds the mode for the serial A/B), the codebase's own
precedent for exactly this situation is the refusal, and a mutex would make the A/B measure lock
contention instead of the exchange.

Scope checked while placing it: --pipeline-windows rides the same shared group through StageServe's
second verifier, so the guard covers it (the second verifier exists only under STAGE_SERVE); without
STAGE_SERVE the windows serve on the host thread serially and the EP dispatch - expert_pool_dispatch_multi
is the only EP site; the single-token expert_pool_dispatch carries no EP at all - is not reached
concurrently; the prompt path's concurrent reads (SAGUARO_PIPED_CONCURRENT) never touch the group.
So the guard at the one place the review names closes the race.

### N1 - a card that ends up holding nothing was refused with an empty reason - commit 6eb52fed4f

ep_refill's `filled == 0 || !cc.verify_slot(...)` is split: filled == 0 now sets
e = "the re-partition left this card no experts" (the review's words; the reachable reading - the
ring's earlier cards' caps absorbed everything this card's cap could have taken, uneven cache rooms at
share 1.0, the hot-set pass only covering share < 1.0 - is in the comment) before returning false, and
the verify_slot check stands as it was for filled > 0. Same refusal, same caller line
("SAGUARO_QFN_EP=1, CUDA%d: %s"), now with a reason as every other EP refusal carries. The old
short-circuit never indexed ep_per[c][0] when filled == 0 (filled == 0 iff the card's list is empty),
and the split keeps that exactly.

### N3 - EP + --peer-device was allowed but meaningless, and some reads took it as live - commit 241fcecbde

Of the review's two ways out, "ignore the flag's value for these reads" is taken; "refuse the pairing
outright" would undo step 1's deliberate lift, which the design asks for (DESIGN-qwen4-ep 4.5 step 1:
"Behind SAGUARO_QFN_EP=1 allow the combination"). Four reads now gate on !qfn_ep_on() - the peer tier
is not opened beside the group (generate.cpp:9834), so the flag is inert and these no longer key on a
tier that is not there:

1. the SAGUARO_PEER_HOT re-rank (generate.cpp:5798) - and beside the group the re-rank would also
   reorder the profile the re-partition's hot set and greedy fill read, for a tier that is not there;
2. the NUMA bind list (generate.cpp:6648) - the group's cards are the split's (already in the list),
   the flag's card is not a participating one;
3. the session-dir refusal (generate.cpp:20321) and 4. its session-files twin (generate.cpp:24953) -
   the review names the session dir; the twin is the same refusal one path over ("session files do not
   support --peer-device") and is gated with it so the two agree. Both refusals are the peer tier's,
   and EP itself is no bar to the session files: EP without the flag allows them today, and the flag
   changes nothing about EP, so the refusals no longer fire on an inert flag.

Left alone, as the review classifies them ("all are conservative (they turn features off or refuse),
so nothing breaks"): the reads that turn a feature OFF beside the flag - --pipeline-windows'
auto-default and its "not with --peer-device" refusal (generate.cpp:5629, :5645), SAGUARO_PIN_BY_NEED_SKIP
(:8148), the vram-follow give (:8403, :8409), and the o.peer_device < 0 conditions (:6716, :14950,
:14955, :14971). Turning a feature off is safe; turning one on beside EP is a new path for the
manager's A/B, not for this nit.

### N4 - the report cited a venv path outside the repo - commit e3809e8533

REPORT-qwen4-ep-build.md section 4's serve.test_legacy_env_warn line now names the install's venv
python the way the repo's own docs do (`.venv/bin/python`, as docs/INKLING2.md and
bench/card-138/README.md name it), instead of the box's `/data/llm/saguaro-test-136/.venv`; the
jinja2 note stands. Prose only - no code or test depends on the line.

## NOT CHANGED, deliberately

### N2 - the parity test verifies the routing arithmetic, not the exchange

No code change, for the reasons the review itself gives and one more:

- The review frames it as "the design's 'on a CPU-only mock where possible' taken to its limit, and
  the report is honest that the real witness is the manager's KL A/B ... noting it so the A/B is not
  read as double-covered" - an honesty note, not a defect. The test does what the design asks of a
  CPU mock: it drives the REAL qfn_ep.hpp (the routing the load path and the dispatch use -
  qfn_ep_partition/qfn_ep_write_residency/qfn_ep_holder) and checks the property that matters for
  misrouting: every entry written exactly once, parts and combine bit-equal to the unsplit run.
- The exchange itself (the launch/finish/zeroing/flag ordering in expert_source.cpp and
  peer_experts.cpp) is CUDA-facing: a CPU test of it would re-implement the exchange in the mock - a
  test of the mock, not of the code, which is exactly the gap the review describes. Building a mock
  surface worth trusting (holder streams, mapped rows, in-graph flag waits) is not a cheap nit fix;
  it is a second test program whose own correctness would still need the card to witness.
- The zeroing interaction (expert_source.cpp:5993-5995: kind-2 rows skipped from zeroing when any
  holder went direct) rests on launched_direct() being uniform across holders, which holds statically
  and the review read hunk by hunk: `direct` is set once per dispatch from the same value for every
  holder (peer_experts.cpp:307-308), and EpGroup::launched_direct() (expert_source.cpp:5537) reads
  it. Nothing to pin on a CPU mock that the code does not already guarantee by construction.
- The witness stands as the report says: the manager's KL A/B (REPORT section 2), listed below.

## Checks run (CPU only; nothing that touches a card)

- qfn_ep_test (the plan's named CPU test): all checks passed under -std=c++17 and -std=c++20
  (-Wall -Wextra, clean) - re-run after H1, N1 and N3 (the fix pass touches no qfn_ep.hpp code; run
  per the house pattern, one at a time).
- generate.cpp: -fsyntax-only clean under -std=c++20 -Wall -Wextra -DSAGUARO_HAVE_DFLASH2
  -DSTRATA_VERSION='"1.3.10"' after each of H1, N1, N3, with the scratch CUDA stub
  (scratch/cudastub/, gitignored). The stub was extended with the device-attribute surface
  generate.cpp reads - cudaDeviceProp's fields, cudaGetDeviceProperties, cudaDeviceGetPCIBusId,
  cudaLaunchHostFunc, cudaRuntimeGetVersion/CUDART_VERSION, cudaDevAttrClockRate/MultiProcessorCount
  - the surface the review stopped at (it checked the headers, not generate.cpp).
- #if/#endif balance: generate.cpp 156/156 against the base's 154/154 (+2/+2 from the build's
  SAGUARO_HAVE_DFLASH2 and SAGUARO_GPU_METAL blocks; this pass added none), braces balanced.
- python3 -m unittest tools.test_repeatable_switches: 5 OK.
- python3 tools/gen_env_switch_table.py --check: rc 0.
- python3 tools/test_settings_doc.py: 5 OK (after the SETTINGS.md row edit; the row stays well-formed).
- serve.test_legacy_env_warn: not run here - the plan does not name it (the build ran it, 13 OK) and
  no fix touches serve/ or the env table; N4's edit is prose in the report that names it.
- No GPU work of any kind: no CUDA/HIP test binary, no engine run, no nvidia-smi load.

## GPU owed to the manager (none run here - the cards serve other work)

REPORT-qwen4-ep-build.md section 5's list stands, confirmed against the code:

1. The mangonel 4x T4 on-vs-off A/B: clocks locked, the shipped config (--layer-split 11,22,33,
   UD-Q4_K_XL, --spec 3 --spec-min-p 0.5), SAGUARO_QFN_EP=1 against the default - 1 chat with
   drafting, 4 chats, a long read - against the 79/133/176 tok/s baseline (answer 3, locked,
   drafting on). The build of the A/B must be of the post-fix tree (this pass touched generate.cpp).
2. The KL witness against the unsplit run (design 4.3) - the exactness claim's witness, and the
   load/periodic lines' live behaviour: the load line's profile split, the periodic line every 16384
   layer windows, and `enqueued 0` over many windows as the fallback tell.
3. The gates' live behaviour: the dmtp refusal on mangonel (1->2 is not P2P), the sync-only gate on a
   no-MTP run, the fit refusal on a tighter box, the SAGUARO_QFN_EP_DEBUG stall line past 10 s.
4. The 2x P40 box with the sm_61 kernel family first (design 4.4's order).

Plus, from this pass:

5. H1's guard, live: SAGUARO_QFN_EP=1 beside SAGUARO_STAGE_SERVE=1 over a layer split must print
   "saguaro serve: SAGUARO_STAGE_SERVE is off beside SAGUARO_QFN_EP (the group's holders take one
   window at a time)" and serve serially. The review's pre-guard note ("if SAGUARO_STAGE_SERVE is
   ever run beside EP before the guard lands, treat any oddity as the race") is moot - the guard
   lands with this pass.
6. N1's refusal, live, on a tighter box where a card's cap absorbs nothing: the refusal must name the
   card and "the re-partition left this card no experts", not print a blank reason.
7. N3's inert flag, live: EP + --peer-device + the session dir / session files now proceeds (the
   tier's refusals no longer fire on the inert flag) - confirm on the A/B boxes that the session
   paths behave as they do under EP without the flag.