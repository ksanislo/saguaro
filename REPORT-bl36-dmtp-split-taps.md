# REPORT-bl36-dmtp-split-taps

Qwen4 DMTP on a layer split: taps captured on every stage and gathered to the drafter's card.
Base: `saguaro/dm1-dmtp` (tip `31afae02f`) merged into this branch (`13859ec11`); the four plan steps are
`d3d7ce4e8`, `448738a65`, `a31a961da`, `7c9535266`. No GPU was run; the engine was built (CPU compile only)
and the plan's CPU tests run.

## Step 0 — the survey check, written down for dm1's notes

The survey's finding (acceptance ~5 % without "block-input" taps in the PROMPT path, 70-87 % with) is already
covered by DMTP on ONE card, and the reason it does not extend to a split is a single gate in three places.
On the dm1 base the prompt path taps are allocated only by a stage that holds every layer:
`engines/qfn/src/prefill/prefill.cpp:3431` guards the staging with
`stage_lb_ == 0 && (stage_le_ < 0 || stage_le_ == g.n_layers)`, and the verifier does the same at
`engines/qfn/src/core/verify.cpp:871` (`lb_ == 0 && le_ == g.n_layers`). The taps themselves are correct on one
card — prefill captures layer L+1's attention mix for DMTP's tap of layer L and the final mixer for the last
layer (`prefill.cpp` `dm_tap_rows` / `fused_gr_read_multi` into `tap_dev_`, handed to the drafter through
`on_taps`), and `Verifier` captures the same rows per window (`verify.cpp` `tap_mslot_` / `tap_final_`). Because
no stage of a split holds every layer, neither path ever tapped on a split, so the engine turned DMTP off on any
multi-GPU config (`generate.cpp:3879` and the load-time `why` at `:6515` both list `multi_gpu`), and the setup
wrote `dmtp` for one card only (`saguaro.py:11086-11088`, `31afae02f`: "a layer split drafts with the MTP
alone"). Mangonel's 4-T4 Qwen4 split therefore never drafted with DMTP. This brief removes exactly those gates:
every stage now captures the taps its own layers produce and they are gathered to the drafter's card.

## What changed

A pure header states the mapping, and the two capture paths and the setup follow it.

- **`engines/qfn/include/strata/prefill/tap_split.hpp`** (new): `tap_rows_for_stage(tap_layers, n_layers, lb,
  le, mix)` — the taps a stage owning `[lb, le)` captures. A DFlash2 tap of layer `l` is produced by layer `l`;
  a DMTP (`mix`) tap of layer `L` is layer `L+1`'s attention mix, and the last layer's tap is the final mixer
  (produced by the last layer). `tap_local_slot` maps a global slot to the stage's own order. Pure, no CUDA.
- **Step 1 — prompt path (`prefill.cpp` / `prefill.hpp`)**: each stage captures the taps it owns (`tap_split.hpp`)
  into its OWN slice `tap_local_` (`[cap_rows][owned][n_embd]`, owned-only as the plan asks); the gatherer (the
  last stage, `on_taps`'s stage) carries the full `tap_dev_` (`[cap_rows][n_taps][n_embd]`) and captures its own
  taps at their global slots. Before a chunk is handed on, a source stage copies its slice into the gatherer's
  staging peer to peer (`dm_tap_rows`, one row-strided copy per owned tap, `prefill.cpp:6112`). The copy rides the
  source's compute stream, ordered before the hand-off's events; each stage's hand-off waits for the one before it,
  so transitively every earlier stage's copy has landed by the time the last stage reads its chunk — `on_taps`
  fires on the drafter's card with no full sync of the other stages (the plan's "event wait, no full sync").
  `set_taps_gather(gather_dev, gather_dev_id)` names the target; `alloc_tap_staging` pre-allocates it (the target
  must exist before the first chunk). One card is unchanged (`whole` → full staging, `on_taps` from it).
- **Step 2 — verify path (`verify.cpp` / `verify.hpp`)**: the same per-stage capture (`tap_slot_` / `tap_mslot_` /
  `tap_final_` at the owned slots, `tap_dev_` sized to the owned taps). A source stage's window graph copies its
  taps into the gather staging at the hand-off point (`verify.cpp:2435`, captured inside the graph so the chain's
  own hand-offs order them); the gatherer copies its own in at the end of its window (`verify.cpp:2557`). The
  drafter's graphs are captured against the gather staging (`dm.prepare`), and `dm.draft` reads it.
- **Step 3 — the refusal lifted (`generate.cpp`)**: `--draft dmtp` no longer turns itself off on a multi-GPU
  config (`generate.cpp:3879` now refuses only `--batch` / `--pipeline-windows`; the load-time `why` at `:6515`
  likewise). The drafter lives on the LAST stage's card — it holds the head, as the MTP does — so `dm.load` puts
  it there (`:6522`) and the gather staging is allocated on it (`:10886`). `mtp_first` (the first-card drafter)
  needs `--pipeline-windows`, which DMTP refuses, so it cannot coincide; the choice is stated here. A split where
  a stage cannot reach the drafter's card peer to peer is refused at setup (`:10887`, the MTP drafts with its own
  window — `S_mtp = min(S_mtp, 3)` already covers a DMTP that falls back).
- **Step 4 — the setup (`saguaro.py`)**: `write_config_qwen4` no longer clears `dmtp` on a split
  (`:11087`); the 4-T4 split writes the same `--draft dmtp --spec 8` beside `--mtp`, and the installer records the
  DMTP folder. The serve layer (`serve/models.py`) is already split-agnostic for dmtp (it applies `--draft dmtp`
  from the config's flag with no card gate), so no `serve/qfn_engine.py` re-extraction is owed.

## Files

```
engines/qfn/include/strata/prefill/tap_split.hpp   (new)  the pure per-stage tap mapping
engines/qfn/src/prefill/tap_split_test.cpp         (new)  its CPU test
engines/qfn/CMakeLists.txt                         tap_split_test target
engines/qfn/include/strata/prefill/prefill.hpp     set_taps_gather / alloc_tap_staging / tap_local_ / tap_owned_
engines/qfn/src/prefill/prefill.cpp                per-stage capture + peer copy + on_taps on the gatherer
engines/qfn/include/strata/core/verify.hpp         set_taps_gather / set_taps_gather_self / tap_owned_ / gather staging
engines/qfn/src/core/verify.cpp                    per-stage capture + in-graph gather + the gatherer's own copy
engines/qfn/src/program/generate.cpp               refusal lifted, drafter on the last card, gather wiring, dm.load device
saguaro.py                                         dmtp allowed on a split
tools/test_setup_qwen4.py                          test_write_config_dmtp extended to the split
```

## Tests run and their results (CPU only, one at a time)

- `tap_split_test` (the plan's CPU-side unit test of the per-stage slot mapping): **OK** — built standalone
  (`g++ -std=c++20 -Wall -Wextra`) and through CMake/ctest (`Test #216 tap_split_test ... Passed`). Pins: one card
  owns every tap; the 4-T4 split `11,22,33` puts each DMTP tap on exactly one stage with the final mixer on the
  last; a two-way split and out-of-range layers; the local-slot order.
- `tools/test_setup_qwen4.py`: **103 tests OK** (`python -m unittest tools.test_setup_qwen4`, the venv python),
  including the extended `test_write_config_dmtp` (the 4-card split now writes `--draft dmtp --spec 8` beside
  `--mtp` with the installer recording the DMTP folder).

## Build (compile only — no GPU run)

Full `saguaro-qfn` build on mangonel (`tools/qfn/build.sh scratch/build-bl36`, CUDA 13.1 nvcc, `sm_75`,
`SAGUARO_HAVE_DFLASH2=1`, `nice -n 19`): **exit 0**, `scratch/build-bl36/qfn/saguaro-qfn` linked (106 MB). The
three touched translation units compiled (`verify.cpp.o`, `prefill.cpp.o`, `generate.cpp.o`); the only warnings
naming them are pre-existing and in code this brief did not touch (`verify.cpp:3713` unused `f` in `raise_flag`'s
Windows-only branch; `generate.cpp:17162` unused `w` in the batch timing line — neither is in the diff). The
pinned `llama.cpp` (`3cf03257`) was shallow-fetched to `third_party/llama.cpp` (gitignored) for the build.

## Left to the manager (GPU — none run here)

1. **P2P on the 4-T4 rig first.** The tap copies ride the peer link (the hand-off's rule; `SPLIT_ENV` already
   sets `SAGUARO_P2P_HANDOFF=1`). Check `nvidia-smi topo -p2p r` / `cudaDeviceCanAccessPeer` between the T4s. If
   peer access is OFF, DMTP-on-split refuses at start ("cannot reach CUDA%d peer to peer ... the MTP drafts
   instead") and the host-staged fallback below is needed before the feature activates there.
2. `tools/qwen4_dmtp/dmtp_check.py` on the mangonel 4-T4 split, clock-locked: the gathered taps equal the
   one-card taps per row (the plan's card step).
3. Acceptance + solo decode vs MTP on the split (dm1's `ab.sh`).
4. The untouched reference parities and the full build green on the manager's box.

## Open questions / deviations

- **Host-staged fallback not implemented (the one plan detail left out).** Plan step 1 asked for
  `cudaMemcpyPeerAsync` "or host-staged where peer access is off - follow how the stage hand-off copies the
  residual". This branch implements the peer-to-peer path and refuses DMTP on a split with no peer access (a safe
  degradation: the engine starts, the MTP drafts). A correct host-staged gather needs a shared portable mirror
  with per-stage regions plus a table for the gatherer to scatter from (the sources cannot reach the gatherer's
  VRAM, and the strided `[rows][n_taps][n_embd]` layout cannot be assembled by a contiguous copy), and it cannot
  be GPU-verified from here — so it is left as a focused follow-up rather than risked unverified in working code.
  It is only needed if question 1 finds the T4s lack P2P.
- **The plan's two read-first files are outside this worktree** (`/data/llm/logs/opencode-dev/plans/q1/...`),
  which this run must not read; the writeup above is from the plan's own description of the survey and the code.
- **Ordering is by the hand-off chain, not a new event.** "on_taps fires ... once all stages of that chunk are in"
  is satisfied transitively: a source's tap copy is enqueued before its hand-off copy on its stream, and each
  stage's hand-off waits for the one before it, so the gatherer's chunk start implies every earlier stage's copy
  has landed. No additional cross-stage event or host sync was added (matching "no full sync of other stages").
- **`split_same`** (a "split" with every stage on one GPU) is `multi_gpu == false` by construction, so it takes
  the one-card path — DMTP there is the existing single-card behaviour, unchanged.
- **Exactness**: drafts only propose; the target's tokens are never affected by the gather (the copied rows are
  the same floats the one-card path taps), so the verified output is unchanged by construction. The card step
  (question 2) confirms it per row.
- **The gather assumes the stages share chunk geometry.** A source copies its chunk's tapped rows at the same
  `[p0, p0+T)` the gatherer reads, which holds when every stage runs the handed-off chunk as one chunk. That is
  the case for a homogeneous split (every stage inits with the same `--prefill` chunk, and a later stage's
  `plan_chunk` returns 0 for a handed-off chunk, so `C = m.T >= n`); a heterogeneous split whose per-stage buffer
  sizes differ could re-cut a handed-off chunk, and the tap gather would then need the hand-off's piece machinery
  (the residual hand-off already has it; the tap copy does not). Not hit by the 4-T4 target.