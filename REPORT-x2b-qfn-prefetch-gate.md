# X2b - fix round: QFN prefetch - solo gate, lane-plan guess, per-token counters (Saguaro 1.2.9)

Plan: `PLAN-x2b-qfn-prefetch-gate.md`, on the X2 branch (`REPORT-x2-qfn-prefetch.md`, review
`REVIEW-RESULT.md`). Switch: still `SAGUARO_QFN_PREFETCH=1`, **default OFF**; off = not a byte or a line changes.
HIP rides the CUDA path; **Metal untouched**. No GPU touched by this worktree: builds and CPU tests only; the card
rows stay the manager's (list below). Exactness is untouched and by construction: every change moves bytes or
prints numbers - the window's own plan still decides who computes each expert.

## What the card rows said (12-03, `ref/t4-qfn-ab.log`)

4x T4: solo 24.8 vs off 24.0 tok/s (+3 %, off spread +-2 %) - the idea earns its keep alone. 2 chats: one load
46.2/46.9 vs off 52.5-55.0 / 63-70 (the repeat run lost the warm-cache jump), the other load normal (53.6/64.0) -
with two chats decoding, the ring's copies compete with the second chat's own expert traffic over the same link.
Reads unchanged. RX 9070 XT: neutral at 1/2/4 chats although it handed ~268K guesses (4-5x the T4's) - "the
copies are not the experts the CPU lane was going to compute": heat ranks a corpus rather than this conversation,
and a full router-pick list hands copies to experts the GPU computes anyway (and, since the hook's `skip` knows
only the cache table, to tail-skipped ones nobody computes at all).

## The three changes

**(1) The solo gate** (`engines/qfn/.../qfn_prefetch.hpp`, `expert_source.cpp` hook untouched, `generate.cpp`).
`QfnPrefetch` grows `decoding` - the conversations the serve loops have decoding right now - and `ask()` turns
every layer step away above 1, counting it as gated (`gated_count`); `record()` goes on regardless (the recents
cost nothing and carry the conversation over the spell). The count is maintained where only the batch loop knows
window lives: a group window's `G.active` slots join at its first stage's successful launch (`k == 0`) and leave
when its last stage completes, when the MTP verdict path closes it, and when a later stage's launch finds no VRAM;
the solo paths (serial, `--pipeline-windows`, a lone slot) run one conversation at a time and leave the count 0 -
which keeps the gate open, so a solo decode and a batch run with one conversation prefetch exactly as X2 did.
Idle (count 0) is open too, and the hook only fires during decode windows anyway.

**(2) The lane-plan guess, single card** (`qfn_prefetch.*`, `expert_source.cpp`, `generate.cpp`). `lane_plan`
(generate.cpp wires `= !multi_gpu`; `SAGUARO_QFN_PF_LANE=0/=1` forces; the hook stands it down at run time when a
peer or helper card is present): with it the dispatch hook's `record` stamps **only the experts its lane is about
to compute** - the window's `kind == -1` entries at that layer: not resident, not the PCIe share, not
tail-skipped, not a dropped repeat - and `list_locked` drops the heat step: candidates are the lane's own recent
misses, newest first. The next window's likely CPU work is the lane's recent work; every hand is a CPU-lane
candidate by construction, and a hit is CPU time saved. Multi-card layouts keep X2's rule (recents of all picks +
heat) untouched; `pf_lane=` rides the INFO line so the card run reads which rule ran.

**(3) The counters** (`foresight_swap.hpp`, `expert_source.cpp`, `qfn_prefetch.cpp`, `generate.cpp`).
`take()` grew a `cpu_lane` flag (default false; the one caller passes it): the plan loop tracks each miss's place
in the **full-miss routing order** (`nmiss` already counts a slot-served expert as a miss, tail-skips are out of
both), and a hit at position `p < nmiss - m` is one whose expert the PCIe share would NOT have taken without the
ring - a hit on the CPU lane, counted `cpu_hits`. `Slot` grew `served` (set by the `take` that reads a fill); a
slot reused before anything read its fill counts `wasted` (a copy that landed and earned nothing) -
exchange-dropped slots carry `kDropped` (< 0) and stay the `dropped` counter's, so `wasted` is a floor (a slot
still holding when the request ends is not counted). `ForesightSwap::report()` now prints
`... %llu hits on guessed slots (%llu on the CPU lane), %llu never-served copies, ...`; the prefetch's line names
the gated layer steps; and since both counters are start-up totals, the serve loop prints one new per-request
row, diffing a request-start snapshot the way the decode-timing line beside it does:

    saguaro serve: qfn prefetch, this request: 1.234 guesses, 1.012 copies issued, 0.345 hits (0.301 on the
    CPU lane), 0.234 wasted copies per token - 600 tokens, 0 layer steps gated

**Why it is exact.** Nothing here touches who computes an expert: `lane_plan` changes what `record` stamps and
what the candidate list contains; the gate changes when `ask` hands nothing; `cpu_lane` is a label the plan loop
computes from counts it already had, on a branch (`take` success) that was already a GPU group either way;
`served`/`wasted` are pure bookkeeping in `take`/`request_locked` (the slot choice itself is untouched -
`ring_pick_slot` did not move). With the switch off: no `pf`, the pump's four gate sites are one null check each,
no line prints; the report lines' new fields exist only where the ring exists.

**Interactions.** The RouterLookahead's feed of the ring (review finding 1, `expert_source.cpp` run() ->
`predict`) is left in place: its prediction IS the lane's next-layer plan computed from the real router on the
real activation, so the single-card ring is fed by both honest sources, and a row with `SAGUARO_LOOKAHEAD=0`
still separates them. The per-request row prints at the end of the solo/pipelined decode paths only (as X2's
reports did); batch runs read the cumulative lines. `SAGUARO_VERIFY_DEVICE_PLAN` keeps refusing the ring. The
Metal host list compiles the same `qfn_prefetch.cpp` (std-only), the switch stays unwired there.

## Files (commits, oldest first)

| commit | what |
|---|---|
| `9fb00d6a3` | step 1: the solo gate - `QfnPrefetch::decoding` + gated `ask` + `gated_count`, the four batch-loop maintenance sites (launch k==0, both poll closes, the vram-short abort at k>0), five new gate checks in `qfn_prefetch_test` |
| `746ed594f` | step 2: the lane plan - `lane_plan` (hpp docs, `list_locked` heat step, the hook's `kind == -1` record, `SAGUARO_QFN_PF_LANE` + `pf_lane=` in generate.cpp), `ForesightSwap::take(cpu_lane)` + `cpu_hits`, the plan loop's `seen_miss` classification, four new lane checks |
| `a8bd16846` | step 3: the counters - `Slot::served`, `wasted` in `request_locked`, the grown ring report line (`on the CPU lane`, `never-served copies`), the gate note in the prefetch line, the per-request per-token row + `PfSnap` snapshot in generate.cpp |
| (this commit) | CHANGELOG 1.2.9-draft line rewritten for the fix round + this report |

`engines/qfn/serve/server.py` and `serve/qfn_engine.py` were **not** touched and none is owed: the engine child
inherits the environment, and the INFO line (now carrying `pf_lane=`) rides the existing multi-kv `INFO ` parser.

## Tests run here (CPU only - one module at a time, no GPU, no engine run)

* `qfn_prefetch_test` (the plan's CPU tests), now **33 checks** - the 24 X2 ones unchanged, plus the five gate
  checks (hands nothing above 1; a gated step counts as gated, never as a layer step or a guess; one chat and
  none counted are open; a gated spell's recent still leads when the gate opens; four chats gate too) and the
  four lane checks (heat alone guesses nothing; the lane's recorded picks are handed in recents order with heat
  absent; the flag off hands recents AND heat - X2's rule intact).
  - plain `g++ -std=c++20 -Wall -Wextra`: clean; ran: `all checks passed` (scratch/).
  - CPU-only `cmake` configure (no toolkit) + `--target qfn_prefetch_test` + `ctest -R '^qfn_prefetch_test$'`:
    **1/1 OK**; the same target rebuilt and passing in the CUDA configure too.
* Real CUDA configure (nvcc 13.1, `CMAKE_CUDA_ARCHITECTURES=75`, `SAGUARO_BUILD_TESTS=ON`, configure OK):
  **built the whole `strata_engine`** (expert_source.cpp, qfn_prefetch.cpp and every device file, build's own
  flags) **and the `strata` executable** (`saguaro-qfn`, links - nothing executed): the only warnings are
  pre-existing ones on untouched code (the `611-D` partial-override notes on `expert_source.hpp:719/1311,` the
  `moe_fused_iq.cu`/`q36_engine.cu` unused ones, and generate.cpp's unused `w` in the batch timing line - the
  same text the X2 report recorded at the base revision).
* `g++ -fsyntax-only` host view (CUDA headers) clean for `expert_source.cpp` and `generate.cpp`.
* Not run (no GPU here, and the plan leaves them): anything that opens a device, the engine itself, and every
  other test module (only the plan-named one was run).

## Card test and builds - the manager's list (no GPU here)

1. **CUDA engine build + link** for the T4s (sm_75) and the P40 (sm_61 needs a CUDA 12 box - 13.1 refuses
   Pascal); HIP build (the new code adds no device code and no API the ring did not already use).
2. Full `ctest` on a build machine.
3. **Card rows, live config, T4 + the RX 9070 XT**: solo / 2 chats / a long read, `SAGUARO_QFN_PREFETCH=1` vs
   unset, **answers on == off token-for-token** (the exactness gate), tok/s delta on/off. Read the new rows:
   `INFO ... pf_lane=1` (single card) / `=0` (a split); on the 2-chat row the gate - guesses stop and
   `layer steps gated` grows; the per-request row's hits/CPU-lane/wasted per token; the ring line's
   `never-served copies` should drop from X2's figure with the lane plan on.
4. One comparison row per single card with `SAGUARO_QFN_PF_LANE=0` (X2's rule) to see what the lane plan earned,
   one with `SAGUARO_LOOKAHEAD=0` (pure guess counters, review finding 1), and the slow `SAGUARO_FS_VERIFY=1`
   byte check stays worth one row.
5. Bit-identical default check: a regular run without the switch logs nothing new.

## Open questions

1. **The gate's undercount edges.** The count covers batch group windows; a solo-path window running beside a
   batch window carrying exactly one conversation reads 1 and stays open (two conversations, unclosed), and two
   engine processes on one card are outside any in-engine count. Conservative where it matters (two chats in one
   batch window always close it); the 2-chat card row is the test.
2. **The `nmiss - m` classification** measures this window's plan: the counterfactual lane of a hit expert is
   where the plan *as published* would have put it (the PCIe share `m` was already computed from the full miss
   count, and adaptive residency moves between windows shift it slightly). A good-enough attribution for the
   card rows, not a ledger.
3. **`wasted` is a floor**: a slot still holding its fill when the run ends, and fills killed by an exchange
   (counted `dropped`), are not called wasted.
4. **Recents are still shared across batch slots** (one dispatch, one stamping table) - the gate closes hands
   while several decode, but a solo turn after a duo spell guesses from the union. Per-slot recents stay parked
   (X2 open question 3) unless the card rows say the solo-after-duo guesses miss.
5. **Lookahead vs guess attribution** on a single card: both feed the ring and both set `by_guess`; the
   counters mix them by design now (both are honest lane-plan sources), `SAGUARO_LOOKAHEAD=0` separates them
   if the rows need to know which one earns the hits.
6. **Per-token row prints at the end of solo decodes only** (as X2's reports did) - batch BDONE lines carry
   none; if the 2-chat rows want per-token numbers, the batch path needs its own snapshot pair.
