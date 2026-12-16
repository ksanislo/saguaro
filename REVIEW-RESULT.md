# REVIEW-RESULT - qwen4-ep-build (SAGUARO_QFN_EP), diff aaf9e5805a..HEAD vs PLAN/REPORT-qwen4-ep-build

**VERDICT: FIX-FIRST** - one high finding: the group's shared `PeerExperts` holders are not synchronised, and
`SAGUARO_QFN_EP=1` beside `SAGUARO_STAGE_SERVE` is an unguarded path to concurrent `launch`/`finish` on the same
holder (a data race that corrupts expert rows silently). The fix is small (the guard the codebase already has for
the legacy peer tier). Everything else checks out: the switch-off path is byte-identical, the named CPU tests pass,
the generated files went through their generators, and no kernel file is touched. One high, four nits; no other
correctness bug found.

Reviewed `git diff aaf9e5805a68cb598fca0620db7a5a79ad56b708..HEAD` (8 commits: steps 1-7 + the report; 13 files,
+1345/-22 incl. the report) against PLAN-qwen4-ep-build.md, REPORT-qwen4-ep-build.md and ref/DESIGN-qwen4-ep.md.

## What this review ran (CPU only, nothing that touches a card)

- `qfn_ep_test` compiled and run under `-std=c++17` and `-std=c++20` (`-Wall -Wextra`, clean): all checks passed.
- `python3 tools/gen_env_switch_table.py --check`: OK (the four switches are what the tree's reads give).
- `python3 -m unittest tools.test_repeatable_switches`: 5 OK.
- `python3 tools/test_settings_doc.py`: 5 OK.
- `serve.test_legacy_env_warn` with the allowed venv python (`/opt/llm/saguaro/.venv/bin/python`): 13 OK.
- Independent syntax check with a scratch CUDA stub (`scratch/cudastub/`, this review's only temp files):
  `peer_experts.cpp` and `expert_source.cpp` are `-fsyntax-only` clean under `-std=c++20 -Wall -Wextra
  -DSAGUARO_HAVE_DFLASH2 -DSTRATA_VERSION='"1.3.10"'`. `verify.cpp`/`generate.cpp` need a larger stub surface
  (graph nodes, device attributes) than was worth building here; `verify.cpp`'s diff is a comment, and every
  symbol `generate.cpp`'s new block calls was checked to exist (`ExpertCache::open_sized/admit/fill_slot_blocking/
  verify_slot/slot_of/slot_stride/bytes/slots`, `ExpertSource::blob_stable`, `expert_layout().blob_bytes`,
  `PeerExperts::open_external`, the `qfn_ep_*` set).
- `#if`/`#endif` balance vs the base on every touched file: generate.cpp +2/+2 (the `SAGUARO_HAVE_DFLASH2` and
  `SAGUARO_GPU_METAL` blocks), 0 delta elsewhere - the RDNA lesson holds.
- No GPU work of any kind was run here (no engine, no CUDA test binary, no nvidia-smi load); the GPU list below
  is the manager's, as the report's section 5 already has it.

## HIGH

### H1. The shared holders are not concurrency-safe, and nothing refuses the concurrent configurations

`SAGUARO_QFN_EP=1` makes one `EpGroup` (generate.cpp:9855, `drive.d.ep`) shared by every stage's Drive -
`drive_sync` copies it per stage (generate.cpp:1784) and each stage sets its own `ep_self`
(generate.cpp:1797, :1808, :12702, :19004). Under `SAGUARO_STAGE_SERVE` the stages' threads serve windows at once
("stages working at once take their own", generate.cpp:19057-19060; one Drive per verifier, generate.cpp:1828-1829),
and two stages dispatching different layers both route kind-2 entries to the same holder card and call that
holder's `PeerExperts::launch`/`finish`/`release` with no lock anywhere in the path (peer_experts.hpp has no
mutex; `launch` writes the shared `h_meta_`/`h_x_`/`row_of_`/`launched_rows_`/`entries_` and enqueues on the
holder's stream, peer_experts.cpp:305-386). Interleaved calls corrupt both windows' plans silently - A's
`memcpyAsync(d_meta_)` can capture B's plan, and A's `finish` can memcpy with B's `row_of_` - wrong expert rows,
no error, no line.

The build knew about this concurrency: the commit's own rationale for the atomic `EpGroup` counters is "SAGUARO_STAGE_SERVE
and --pipeline-windows run the pool threads at once" (expert_source.hpp:500-513), and the counters are atomic - but the
objects they describe are not. And the codebase's own precedent for exactly this situation is a refusal: STAGE_SERVE
is turned off beside "a peer device" (generate.cpp:18959) - the legacy shared cross-card tier - because it cannot
take concurrent serving. The EP group is the same kind of shared tier and is not in that guard (generate.cpp:18953-18962)
nor in `ConcurrentReadSetup` (batch_read.hpp:51-61), and the EP block's refusals (generate.cpp:9326-9676) do not name
it either. `--pipeline-windows` on a two-GPU split (the report cites it for the same concurrency) rides the same
shared group through StageServe's second verifier (generate.cpp:1828).

Reachability: both switches are opt-in, and the default mangonel A/B (EP alone, serial serving) does not hit it -
which is why this is a guard fix and not a redesign. But nothing refuses the combination today, the failure is
silent corruption rather than a hang or a refusal, and the fix is the one line the peer-device guard already shows:
beside generate.cpp:18959, `if (off == nullptr && drive.d.ep != nullptr) off = "SAGUARO_QFN_EP (the group's
holders take one window at a time)";` (or a per-holder mutex in `PeerExperts` if concurrent serving beside EP is
meant to work). Whichever way, say it in SETTINGS.md's `SAGUARO_QFN_EP` row, which lists the refusals and does not
name this one (docs/SETTINGS.md:1058).

## Nits

### N1. A card that ends up holding nothing is refused with an empty reason

`ep_refill` returns false on `filled == 0` without ever setting `e` (generate.cpp:9577), and the caller prints
`"SAGUARO_QFN_EP=1, CUDA%d: %s\n"` with it (generate.cpp:9583-9588) - a blank reason. Reachable when the ring's
earlier cards' caps absorb everything this card's cap could have taken (share 1.0 with uneven cache rooms; the
hot-set pass only covers share < 1.0). Set `e` on that path ("the re-partition left this card no experts" or
whatever the intended reading is) so the refusal names the card and the why, as every other EP refusal does.

### N2. The parity test verifies the routing arithmetic, not the exchange

`test_parity` (qfn_ep_test.cpp:241-317) exercises the real `qfn_ep_partition`/`qfn_ep_write_residency`/
`qfn_ep_holder` and checks the property that matters for misrouting - every entry written exactly once, parts and
combine bit-equal - but the exchange itself (the launch/finish/zeroing/flag ordering in expert_source.cpp and
peer_experts.cpp) is re-implemented in the mock, not called. That is the design's "on a CPU-only mock where
possible" taken to its limit, and the report is honest that the real witness is the manager's KL A/B (REPORT
section 2); noting it so the A/B is not read as double-covered. The zeroing interaction in particular
(expert_source.cpp:5993-5995: kind-2 rows skipped from zeroing when any holder went direct) has no CPU test -
it rests on `launched_direct()` being uniform across holders, which holds only because `direct` is the same for
every holder in a dispatch (peer_experts.cpp:307-308).

### N3. EP + `--peer-device` is allowed but meaningless, and a few `o.peer_device >= 1` conditionals read it as live

Step 1 lifts the refusal for the combination (generate.cpp:4503-4510), and the peer tier is then not opened
(generate.cpp:9823, `!qfn_ep_on()`), so the group runs and the flag does nothing - the code says so
(generate.cpp:9815-9818). But several unrelated conditionals still branch on `o.peer_device >= 1` as if the tier
existed: the `SAGUARO_PEER_HOT` re-rank (generate.cpp:5796), the NUMA bind list (generate.cpp:6644), the
session-dir refusal (generate.cpp:20301). All are conservative (they turn features off or refuse), so nothing
breaks - but a user passing `--peer-device` beside EP gets behaviour keyed on a tier that is not there. Either
refuse the pairing outright under EP (it has no meaning with the group) or ignore the flag's value for these
reads; today it is neither.

### N4. The report cites a venv path outside the repo

REPORT-qwen4-ep-build.md:62 names `/data/llm/saguaro-test-136/.venv` as where `serve.test_legacy_env_warn` ran.
Prose only - no code or test depends on it, and this review re-ran the same test with the allowed
`/opt/llm/saguaro/.venv/bin/python` (13 OK) - but per the no-paths-outside-the-repo check it is worth a word:
the report should name the switch, not the box's path, so the result is reproducible from the repo alone.

## Checked and found sound (the brief's list, item by item)

- **Switch-off byte-identity.** Every EP site is behind `qfn_ep_on()`, `d.ep != nullptr`, `ext_ != nullptr` or
  `ep_group.n > 0`, and each was read hunk by hunk: the refusal keeps its words and its `return 2`
  (generate.cpp:4503-4510); the profile fill, the stage fills, the peer tier open, `set_peer_portable`
  (generate.cpp:3994), the dispatch's nmiss/tail-skip/lane-plan/zeroing/launch/finish paths
  (expert_source.cpp:5631, :5641, :5758, :5774, :5794+, :5993, :6103) and `PeerExperts`' `has`/`slot_ptr`/`close`/
  `launch`/`adapt` (peer_experts.cpp:106-110, :328-336, :442-444) all reduce to their base behaviour when the
  switch is off. The new `ep_self` writes are inert ints while `d.ep` is null. `ep_holders[8]` default-constructs
  and destructs as no-ops (`close()` returns on `device_ < 0`, peer_experts.cpp:102).
- **Locks/threads/stdout.** No new lock is acquired anywhere, so no nested-acquire question; the new shared state
  is the atomic counters (correctly atomic, one thread per multiple via the increment's own value,
  expert_source.cpp:5842-5843) - except H1. Every new output is a single `fprintf` per line (the load line
  generate.cpp:9664-9675, the periodic line expert_source.cpp:5858-5871, the stall line peer_experts.cpp:405-407,
  the refusals), so no line interleaving; the periodic line's counters are read mid-window by design (DS4's shape)
  and its `pk > 0` guard divides by nothing.
- **Generated files.** `serve/qfn_engine.py` is not in the diff - the design says so explicitly (DESIGN 4.2: the
  server only passes the environment through) and the mode is an engine-side read. `serve/env_switches.py` is the
  generator's output and `--check` passes; the four switches come from the tree's real `getenv` reads.
  `tools/test_repeatable_switches.py`'s NEUTRAL classification is honest: `apply_repeatable` (generate.cpp:1135-1173)
  and `repeatable.hpp` carry no EP term, and the report leaves "should --repeatable pin EP off" to the manager
  (REPORT section 7.5). The SETTINGS.md rows sit beside the DS4 EP ones (docs/SETTINGS.md:1058-1061) as the design
  asks (DESIGN 4.2), and `test_settings_doc` passes.
- **Tests exercise the change.** `qfn_ep_test` drives the real header the load path and the dispatch use
  (`qfn_ep.hpp`), including a routing/partition agreement sweep (qfn_ep_test.cpp:205-227) and the once-per-entry
  parity check that catches the misroute a zero row would hide; registered in CMakeLists.txt:458-463 beside
  route_window_test. The gap is N2 (the exchange mechanics are mock-side).
- **No paths outside the repo, no secrets.** The diff's only absolute path is N4's report prose. No key/token/
  password-shaped strings. The commit messages carry no attribution trailers (checked).
- **Kernel files.** None touched - the diff is host code, headers, the CPU test, CMake, the two python files and
  the doc, as the report's hc-fuse coordination section (REPORT section 6) claims; the hyper-connection kernels
  are untouched and the overlap is the per-layer window/dispatch code, which the report names for the second
  merge to re-verify.
- **The design's asks, present.** Steps 1-7 of DESIGN 4.5 all landed as one commit each; rows-not-partial-sums
  with the untouched combine (layer.cpp:571's `moe_combine_parts` is not modified); the sync rides the
  existing in-graph flag wait with the note beside it (verify.cpp:2670-2675) and a bounded `release` for failed
  windows (peer_experts.cpp:421-437, DS4's 2 s); the gates with reasons (Metal generate.cpp:4512-4523, sync-only
  :9370-9378, dmtp-unless-P2P :9387-9401, fit :9528-9540, plus the prerequisites :9403-9444); the load + periodic
  counters and the `EP_DEBUG` stall line; answer 6 (the 2x P40 box) answered as the report says - EP runs with
  host-memory hops, dmtp is the only P2P requirement. The dmtp gate checks consecutive boundaries while the
  dm_split rule is a star; the report discloses the difference and the fallback (REPORT section 7.3), and the
  fallback still guards (generate.cpp:12629-12642).
- **Report accuracy.** The per-file table, the test results and the commit list match what is in the tree (the
  +1254/-22 is the diff minus the report itself; 1899 switches verified by `--check`; the line numbers quoted in
  REPORT sections 1/3/5 resolve).

## GPU tests owed to the manager (none run here - the cards serve other work)

As REPORT section 5 already lists them, confirmed against the code: the mangonel 4x T4 on-vs-off A/B (clocks
locked, shipped config, 1 chat with drafting / 4 chats / a long read, against the 79/133/176 baseline), the KL
witness, the load/periodic lines' live behaviour incl. the `enqueued 0` fallback tell, the gates' live behaviour
(the dmtp refusal where 1->2 is not P2P, the sync-only gate, the fit refusal, the `EP_DEBUG` stall line past 10 s),
and the 2x P40 box with the sm_61 kernel family first. Add to that list, from H1: if `SAGUARO_STAGE_SERVE` is ever
run beside EP before the guard lands, treat any oddity as the race, not the mode.