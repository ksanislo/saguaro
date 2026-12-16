# REPORT-qwen4-ep-build - SAGUARO_QFN_EP: expert-parallel decode beside the layer split (option (a), built)

Branch `saguaro/q1-qwen4-ep-build`, base `aaf9e5805a` (int-1310d), 7 commits, 12 files, +1254/-22. The mode re-divides the expert caches across the layer split's cards - each card holds a share of every layer's experts, sized by heat - and exchanges the window's expert rows through `PeerExperts`, so decode's expert work runs on the split's cards instead of one owner. DESIGN-qwen4-ep 4.5 steps 1-7 are the seven commits below, one step each; step 0 (the measurement) was the manager's and is done (the six answers in the plan's header, card-t4-profile-1215.md); step 8 (the card A/B) is the manager's and is owed - section 5. The mode is opt-in: no setup path writes `SAGUARO_QFN_EP*` (unlike the DS4 EP setup rule), so the A/B decides whether it ships.

## 1. What the plan asked, and what landed

The plan (`PLAN-qwen4-ep-build.md`) implements DESIGN-qwen4-ep 4.5 steps 1-7 as one commit each, with the report at the end. The seven commits:

1. `ed7266bf41` - step 1: lift the `--peer-device` + `--layer-split` refusal behind `SAGUARO_QFN_EP=1`. The refusal that kept the two features apart (generate.cpp:4504, `ep_lifts`) becomes the mode's entry gate: with the mode off, the refusal stands exactly as it was.
2. `d7c41ead88` - step 2: the heat-ordered static re-partition. `engines/qfn/include/strata/core/qfn_ep.hpp` (new, 179 lines): pure-CPU arithmetic - `qfn_ep_partition` lays each layer's experts out over the pairs' cards by heat, `qfn_ep_write_residency` fills the residency table, `qfn_ep_holder` answers who holds what. The load path forces the adaptive tier off (said at load, answer 5) and refuses with a reason where a card cannot hold its share (answer 5's "refuse with a clear reason"). CPU test `engines/qfn/tests/core/qfn_ep_test.cpp`, registered in engines/qfn/CMakeLists.txt beside route_window_test.
3. `afa8c73a10` - step 3: the exchange through `PeerExperts` into the owner's parts buffer. `EpGroup` (expert_source.hpp:484) carries the group's holders; the dispatch routes kind-2 entries (experts held elsewhere, expert_source.cpp:5693) to every holder, each computes the ones its residency places on it, and the rows land in the owner's parts buffer at the router's index - rows, not partial sums (the design's 4.3 point: the combine stays the untouched `moe_combine_parts`, layer.cpp:571).
4. `9d8a06616b` - step 4: the sync, in-graph. The group's finish is a device-side wait captured into the graph (the window stays one capture); `PeerExperts::release` bounds the release of a failed window (2 s, the DS4 `ep_release` shape).
5. `3b6c864c10` - step 5: the gates - refusals with reasons, the design's 4.2 table: Metal (generate.cpp:4512-4523, `return 2` - no CUDA graphs here); sync-only decode (generate.cpp:9370-9378 - DS4's rule, EP runs on async windows only); dmtp unless every boundary is P2P (generate.cpp:9387-9401, `cudaDeviceCanAccessPeer` over consecutive `ep_devs`, `return 2` with the reason). Answer 6's question - the 2x P40 box, no P2P - is answered here: EP runs with host-memory hops (the exchange is host memory by design, step 3); only `--draft` dmtp is refused where a boundary is not P2P.
6. `ba00c97c30` - step 6: the counters. One INFO line at load (generate.cpp:9664 - pairs, ring, share, per-card holds, the profile's three-way split), a periodic line every 16384 layer windows (picks, self_vram, cpu_lane, enqueued - `enqueued 0` is the fallback tell), and the `SAGUARO_QFN_EP_DEBUG` stall report in `finish()`'s spin (peer_experts.cpp, past 10 s, names the layer).
7. `16315d93c8` - step 7: the parity test (`qfn_ep_test.cpp`'s `test_parity`: the window's picks route through the real re-partition, the exchange runs as the dispatch runs it, every entry written exactly once, the parts buffer and the combine equal to the unsplit run's bit for bit - the mock's rows are deterministic functions of (layer, expert, token), the bit-identical-rows property in one function) and the registration: `serve/env_switches.py` regenerated (1899 switches, the mode's four are the diff, `--check` passes), the four classified NEUTRAL in `tools/test_repeatable_switches.py` (`--repeatable` never reads them), four rows in docs/SETTINGS.md beside the DS4 EP ones as the design says.

How the build used the plan's six answers (measured by the manager on mangonel, card-t4-profile-1215.md):

- Answer 1 (experts ~25-30% of a stage, SPLIT_OVERLAP and P2P_HANDOFF neutral): the design's 4.1 bar was "at least ~30%" - the measurement lands just under it, and the plan's header carries Ken's "build it" (12-15), so the build proceeded on that instruction. The A/B is what settles whether option (a) pays (section 5).
- Answers 2-3 (two cards do not beat four; today's numbers 79/133/176 tok/s at 1/2/4 chats, locked, drafting on): four cards stay; the A/B's baseline is these numbers, not the older 92.
- Answer 4 (T4 BAR1 256 MiB; P2P only within a pair): the exchange's transport is host memory (portable mapped rows, step 3); P2P within a pair is the deferred second role of `SAGUARO_QFN_EP_PAIRS` (design step 3: "A VMM transport is a later commit, not this one").
- Answer 5 (static re-partition losing the adaptive tier: acceptable on 4x T4; refuse where a card cannot hold its share): exactly what step 2 built - the tier is forced off at load (said at load) and the fit refusal names the card.
- Answer 6 (the 2x P40 box, no P2P - "say which"): the build allows EP with host-memory hops there (the exchange is host memory by design); dmtp is the only P2P requirement, and it is refused with a reason where a boundary is not P2P (step 5).

## 2. Where the window is bit-exact, and where it cannot be

The plan asks to keep the layer split's bit-exactness where the design says it can, and to state exactly where it cannot. The claim, in both directions:

- Where it holds - a homogeneous group (mangonel's four T4s run the same kernels): the exchange moves rows, not partial sums. A holder computes with the same kernels as the owner's hit path, from the same activation values the owner published (peer_experts.hpp's bit-identical-rows property), and the row lands in the owner's parts buffer at the router's index before `moe_combine_parts` runs - the combine is untouched (layer.cpp:571). So the window's output is bit-exact against the unsplit run by construction. The in-graph sync (step 4) adds no host-side ordering that could change values.
- Where it cannot hold - a mixed-arch group (e.g. a T4 and a P40 in one split): the holding card's kernels differ, so its rows differ by rounding. The KL witness against the unsplit run is the check either way (design 4.3), and it is the manager's A/B (section 5).
- What the re-partition changes, exactly: which card computes what. The residency table is static (answer 5): built at load from the profile's heat, forced against the adaptive tier (said at load), refused where a card cannot hold its share. Within a window the picks route through it deterministically - the parity test (step 7) checks exactly this: every entry written exactly once, the parts and the combine bit-equal to the unsplit run.

## 3. What changed, per file

| File | Change |
|---|---|
| `engines/qfn/include/strata/core/qfn_ep.hpp` (new, 179) | The re-partition's pure-CPU arithmetic: `qfn_ep_partition`, `qfn_ep_write_residency`, `qfn_ep_holder`, the pair-ring layout. No CUDA. |
| `engines/qfn/src/program/generate.cpp` (+422) | The mode's entry gate and the `ep_lifts` refusal (4504); the three gates (Metal 4512-4523, sync-only 9370-9378, dmtp-unless-P2P 9387-9401); the load path - the fit refusal, the holders' wiring, the INFO line (9664). |
| `engines/qfn/include/strata/core/expert_source.hpp` (+47) | `EpGroup` (484): the group's holders, the residency table, the counters (511-513: picks, self_vram, cpu_lane). |
| `engines/qfn/src/core/expert_source.cpp` (+122) | The dispatch's EP routing: kind-2 entries to the holders (5693), the launch (5809), the finish (6103), the miss count (5632), the periodic line. |
| `engines/qfn/include/strata/core/peer_experts.hpp` (+36) | `open_external` (54): the holder tier - a card's share opened as a peer cache; `release`; `device()`; the debug members. |
| `engines/qfn/src/core/peer_experts.cpp` (+112) | The holder tier's implementation, the in-graph finish's wait, the bounded release, the `SAGUARO_QFN_EP_DEBUG` stall report. |
| `engines/qfn/src/core/verify.cpp` (+6) | Step 4's note at the window's wait site - the capture-side comment beside `wait_handoff`. No kernel change. |
| `engines/qfn/tests/core/qfn_ep_test.cpp` (new, 334) | The named CPU test: the re-partition (step 2), the routing, the parity mock (step 7). Pure CPU. |
| `engines/qfn/CMakeLists.txt` (+6) | The test's registration beside route_window_test. |
| `serve/env_switches.py` (+4) | Regenerated: `SAGUARO_QFN_EP`, `_EP_PAIRS`, `_EP_SHARE`, `_EP_DEBUG` (1899 switches). |
| `tools/test_repeatable_switches.py` (+4) | The four classified NEUTRAL - `--repeatable` does not touch them. |
| `docs/SETTINGS.md` (+4) | The four rows beside the DS4 EP ones (1058-1061), each with what the mode does, what it refuses and why, and that the A/B is the manager's. |

No kernel files (`.cu`/`.cuh`) are touched anywhere on the branch - see section 6.

## 4. Tests run and their results (CPU only)

No GPU, no engine run, no CUDA compile on this host (the plan's note; the cards serve other work).

- `qfn_ep_test` (the named CPU test): all checks pass under both `-std=c++17` and `-std=c++20` (`-Wall -Wextra`, clean). The re-partition, the routing, and the parity mock (step 7).
- `g++ -fsyntax-only -std=c++20 -Wall -Wextra -DSTRATA_VERSION='"1.3.10"' -DSAGUARO_HAVE_DFLASH2` on generate.cpp, expert_source.cpp, peer_experts.cpp, verify.cpp: clean. The Metal arm (`-DSAGUARO_GPU_METAL`) carries the same 4 pre-existing `strata::gpu` errors as HEAD (generate.cpp:16192/16193/16522/16523 - not increased); the no-DFLASH2 arm carries only the pre-existing `p2p_ok` note.
- Brace balance vs HEAD: delta-of-delta 0 on every touched file; every `#if`/`#endif` pair closed (checked per file).
- `python3 -m unittest tools.test_repeatable_switches`: 5 OK (the four switches are the diff; NEUTRAL).
- `python3 tools/gen_env_switch_table.py --check`: OK (1899 switches).
- `python3 tools/test_settings_doc.py`: 5 OK (the four rows well-formed).
- `serve.test_legacy_env_warn`: 13 OK - with the install's venv python (`.venv/bin/python`, as docs/INKLING2.md and bench/card-138 name it; the system python3 lacks jinja2, as int-1310d recorded).

## 5. GPU owed to the manager (nothing was run here - the cards serve other work)

DESIGN-qwen4-ep 4.5 step 8, "the card A/B - the manager's":

1. **Mangonel's 4x T4, on vs off, clocks locked**, the shipped config (`--layer-split 11,22,33`, UD-Q4_K_XL, `--spec 3 --spec-min-p 0.5`), `SAGUARO_QFN_EP=1` against the default: one chat with drafting, 4 chats, a long read. Baseline: 79/133/176 tok/s at 1/2/4 chats (answer 3, locked, drafting on). The design's estimate is +26% bandwidth-bound (3.5); 1.7's overhead-bound reading caps the gain near the sync savings - the A/B is what settles which reading the box follows (answer 1 measured experts at ~25-30% of a stage, under the design's ~30% bar; Ken said build it).
2. **The KL witness** against the unsplit run (design 4.3) - the exactness claim's witness, and the load/periodic lines' live behaviour: the load line's profile split (9664), the periodic line every 16384 layer windows, and `enqueued 0` as the fallback tell (the mode silently fell back to the owner's hit path).
3. **The gates' live behaviour**: the dmtp refusal on mangonel (1->2 is not P2P - EP + `--draft` should refuse with a reason, step 5); the sync-only gate on a no-MTP run; the fit refusal on a tighter box (answer 5's named card); the `SAGUARO_QFN_EP_DEBUG` stall line on a stuck holder (past 10 s, names the layer).
4. **The 2x P40 box** (the #16 reporter's, answer 6): the sm_61 kernel family first (DESIGN-per-arch-kernels item 1 - the shared staged expert-kernel family on sm_61), EP after (design 4.4's order). No P2P there: the exchange runs host memory (the build's answer to answer 6 - allow, with host-memory hops); dmtp is refused there as everywhere a boundary is not P2P.

The three free A/Bs the design listed are already settled by answer 1 (VERIFY_PROFILE measured; SPLIT_OVERLAP and P2P_HANDOFF neutral, +/-2.4%) - not owed again.

## 6. The hc-fuse coordination (the plan's note)

The plan notes the hyper-connection fusion (`qwen4-hc-fuse`, in review) touches the same layer code, and asks this build to stay off its kernels and coordinate in the report:

- **Stayed off**: no kernel files (`.cu`/`.cuh`) are touched anywhere on the branch - the diff is host code, headers, tests, tools, docs (section 3). The hc-fuse kernels are untouched.
- **The overlap is the per-layer window code**: `verify.cpp` (+6 - step 4's note at the window's wait site, beside `wait_handoff`) and the dispatch (`expert_source.cpp`). The two features are orthogonal in computation - EP moves expert compute between cards; hc-fuse fuses the hyper-connection projections - but both edit the per-layer window/dispatch code, so whichever merges second must re-verify the other's region. Concretely: if hc-fuse changes the window graph's capture, the EP wait site (step 4) should be re-checked against it.

## 7. Open questions (for the manager)

1. **`finish()`'s spin is unbounded**: a stuck holder hangs the pool thread forever; `SAGUARO_QFN_EP_DEBUG` names it past 10 s but bounds nothing (`release()`'s 2 s bound runs only after a failure). A bounded finish - fail the window, release the share - is the obvious follow-up; not built here because it is a behaviour change the A/B should see first.
2. **Per-hop P2P/VMM row transport** (the deferred second role of `SAGUARO_QFN_EP_PAIRS`, design step 3: "a later commit"): the exchange runs host memory today; P2P within a pair (answer 4: 0<->1, 2<->3) would cut the row latency. Owed as its own commit after the A/B.
3. **The dmtp gate checks every consecutive boundary** (the design's "every boundary is P2P"); the dm_split star check (every stage reaches the drafter's card) remains below as the tap copies' guard - a box with every consecutive boundary P2P but a failing star would fall back to the MTP under EP (with its reason), not refuse. If the manager wants the star refused up front under EP too, that is a one-line widening.
4. **The load line's three-way split reads the profile's pairs** (the profile carries no counts) - a share of the profiled experts, not a weighted pick share. The periodic line's shares are the real ones (counted per window).
5. **EP + `--repeatable`**: the four switches are NEUTRAL (`--repeatable` does not touch them - `apply_repeatable` pins adapt/pcie/batch and never reads `SAGUARO_QFN_EP*`). If the manager wants `--repeatable` to pin EP off (the mode is a bounded experiment), that is a repeatable.hpp decision - not made here.
6. **The design's 4.1 bar**: experts measured ~25-30% of a stage (answer 1) - under the design's "~30%" build bar; Ken said build it (the plan's header). The A/B settles whether option (a) pays: +26% (bandwidth-bound reading) against near-zero (overhead-bound reading, 1.7's concurrency row).
7. **The static re-partition's cost** (answer 5): the adaptive tier's swaps are forced off at load (said at load) - on 4x T4 with ~9 GB free a card is neutral, but a tighter box loses the rebalance, and the fit refusal names the card. EP beside a working adaptive tier would be a different design (the residency table would have to follow the swaps).
8. **The 2x P40 box's order**: sm_61 has dp4a and no FP16 - the EP exchange runs whatever kernels the owner's hit path runs there, so bit-identical rows survive, but the kernel family work (DESIGN-per-arch-kernels item 1) comes first (design 4.4's order: kernels first, EP after).