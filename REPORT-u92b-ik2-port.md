# REPORT-u92b-ik2-port (1.2.9): upstream v1.1.91/v1.1.92's Inkling 2 Mini engine changes re-ported onto our ik2 (2026-12-03)

Base: the u92 branch at `c2690d70e` (v1.1.92 merged, `src/ik2/ik2_main.cu` + `ik2_kernels.cu/.cuh` +
`ik2_draft.cu/.hpp` + `ik2_rdna.inc` held at our state). Method is u90b's (`ref/REPORT-u90b-ik2-port.md`):
port each held feature onto OUR engine (its TP, elastic VMM start, layer pause and saves), one commit per
upstream commit, the SETTINGS rows u92 dropped back in with `SAGUARO_` names, and every upstream default flip
held OFF here and listed for the cards. **No GPU was run for anything - and this box has no nvcc/hipcc at all**
(verified: `which nvcc hipcc` - not found), so unlike u90b's box no CUDA/HIP target could even be compiled here:
every GPU compile and every GPU test below is the manager's (house F7, same situation as the u92 merge report).
All work was CPU-only: file ports, the CPU gates, and the CPU test binaries.

## The commits (newest upstream first in the plan's grouping; the branch runs them in upstream topological order)

| Commit | Upstream | What |
|---|---|---|
| `6ca29309a` | `e2981325a` | the drafting window from the drafter's own probability (argmax_gemv_i8 `(conf, ids)`, SpecCtl choose_conf/took_conf/DRAFT_REST, spec_drafts, DRAFT_VOCAB, SPEC_LOG, plain_meas) - prerequisite of the takeover the plan names |
| `5738a3116` | `0062fec17` | the probability partials in the argmax partials' own array (kLseM/kLseS rows of g_argmax_v) |
| `555240bf6` | `180ebe40c` | lane parity v1: the size chosen in the first answer's tokens, kept per PC + layout; LANE_WAIT (main.cu half - the lane.cpp/hy4_lane half landed dead with the u92 merge and got its callers here) |
| `4406661ab` | `e3161035d` | lane parity: the size tried round by round, exact token boundaries (`lane_tune_break()` at four sites), noise-kept sizes, the windowed busy-PC rule |
| `c73f65d7b` | `a9132b27d` | lane parity: the trial after kLtWarm tokens, no size dropped on one block, two slow blocks to stop climbing |
| `29d3fc22e` | `d16c7f7a1` | lane parity: the 1.4x stop rule in a clean round, more standard errors while rounds are few |
| `e9dededb7` | `9a80ef01c` | lane parity: never under the load's own size; the load's candidates by the process's CPUs |
| `013bf0f7e` | `fbec109ea` | lane parity: **a thread a core but one** at least (the plan's named commit; the five above are its inseparable machinery - the trial did not exist in this tree, see the order note) |
| `f632181da` | `ccbdcbb73` | **the learned drafting window takeover** (the plan's named commit): warm start by position + costs as before, record learns from those windows, the probability rule takes over per request kind at DRAFT_LEARN=16 judged drafts a bin; wc()/split; SPEC_LOG `H` line |
| `889c863d3` | `ba5dfa098` | Windows pinning held to the budget, the experts over it read from the model files (#1378): pin_budget_left/room, PIN_BUDGET_GB/PIN_KEEP_RAM, the refused-pin die line, the working-set print; the PIN row into SETTINGS |
| `0ed9307d2` | `4e8ad1025` | SAGUARO_IK2_WIN_PROF: the g_wprof/wp_lap machinery (folded in from `a0a5d83f5`, where upstream introduced it) + the fast_block outside-graph condition; the rdna_pf.inc half already landed final with the merge, its test stays out |
| `d3ed919bb` | `03657457a` | **AMD prompt attention wired** (the plan's "landed dead, wire it"): ik2_rdna.inc tries `attn_flash_rdna_g` first and includes the .inc, kernels.cuh gains `attn_flash_rdna_set`, `tests/ik2_rdna_at_test.cu` + its CMake `if(_ik2_hip)` block come across; the .inc's `IK2_RDNA_AT` renamed with its reader and flipped OFF here |
| `e15c0eb20` | `7e553367a` | wording round, applied where this tree has the lines (the DRAFT_VOCAB row; the .inc files landed post-wording; the rest of its hunks sit in texts the held commits left out) |
| `9823be0c5` | `bcb7e31ca` | **the early split gated**: Windows + NVIDIA + looped model + only where the pinning would be refused (budget left or free RAM), SAGUARO_IK2_SPLIT_EARLY=1/=0, g_split_early mode-A gate, the marked-without-a-GPU check, the split-left-out fall-back; the Linux load returns to v1.1.90's shape (our `611567283` had it unconditional) |
| `05a170ef2` | - | follow-up: the PIN/SPLIT rows' double-prefixed name cells fixed |
| `56839ffd3` | `4805ce865` | Intel A-series main.cu part: pools/staging/headroom split into pieces below max_alloc (Pool.at()/lend_room(), our VMM pools keep one range), dalloc names the limit, intel_defaults() (i915 direct submission, XE_ROWS/XE_Q8_ROWS/STAGE, ARC_TUNE), the ARC_TUNE row |
| `3becfb897` | - | settings pass: the TIER_CACHE_MIN row says what the pinning port made of it |
| `ca9edc869` | - | the 1.2.9 CHANGELOG entry rewritten for the re-port |

The plan's other named commits: `a9c98bff6` (`--gpus 2` experts-before-pin) was already this tree's since
`611567283` (Nov 30 - verified hunk by hunk: the early two_setup, the g_held marking of the pins, the split
entry's take-instead-of-setup); the bcb7e31ca port restored v1.1.90's Linux behavior around it. `376556acc`
(the Intel build's group-kernel guard) has nothing to guard here: our held `ik2_kernels.cu` never took the
`rq_down`/`rq_gu` calls it moves under `MAYA_USE_HIP` - verified, no commit.

## Default-OFF flips, for the manager's card A/B (2x T4 --tp and single, the RX 9070 XT, the P40)

One run per card per row, same prompts, then the flip. Upstream ships all four ON by default; here they are
opt-in until the cards answer:

| Feature | Upstream's default | Here now | Ask the cards |
|---|---|---|---|
| `SAGUARO_IK2_DRAFT_CONF` (+`_START`/`_LEARN`/`_REST` riding on it) | on (a GGUF Q8_0 drafter on the model's GPU) | `=1` opt-in (drafter `want_conf` and `conf_on` share the knob; `=0` or unset is byte-for-byte the old path) | drafting stays exact - the tokens are the model's; measure tok/s with a GGUF drafter on the T4 and the 9070 XT, and the warm-takeover's first-answer behaviour after a start (`SAGUARO_IK2_SPEC_LOG`'s H line marks the handover) |
| `SAGUARO_IK2_LANE_TUNE` | on (lane parity, the size left to the engine) | `=1` opt-in | the lane-size trial on the T4 boxes' decode (answers identical at every size); `=N` sets the re-check distance; `SAGUARO_IK2_LANE_TUNE_LOG=f` |
| `SAGUARO_IK2_LANE_WAIT` | on (lane parity, NVIDIA) | `=1` opt-in | the pause-wait at a token's end beside lane parity on the T4s (upstream: the lane's sibling thread keeps ~a quarter more speed) |
| `SAGUARO_IK2_RDNA_AT` | on (AMD: the bias-read-early prompt attention, one head a block) | unset = `0`: the one-head kernel, exactly 1.2.8's bits; `=1` the new kernel, `=12/13/16` the multi-head measurements | the 9070 XT's prompt speed with it on (partials bit for bit per upstream; `tests/ik2_rdna_at_test` holds that - build + run it on gfx12 and gfx11) |

Windows (`SAGUARO_IK2_SPLIT_EARLY`, the pin-budget hold) and Intel (`SAGUARO_IK2_ARC_TUNE`) code is
compiled-not-run here exactly as upstream says: no Windows or Intel card in reach, and `--backend intel`
still refuses until the SYCL engine lands. `SAGUARO_IK2_WIN_PROF` is a measurement, off everywhere.

## Tests run (all CPU-only, one module at a time; nothing GPU was built or run)

| What | Result |
|---|---|
| `tools/check_hip_compat.py` | exit 0 (after each step touching it; its one pre-existing SyntaxWarning aside) |
| `tools/check_pre75.py` | exit 0 - 167 sources, unchanged count (the wired `ik2_rdna_at.inc` joins a reader, not the source list); it passed at every step |
| `tools/saguaro/rename_upstream.py --check` | exit 0 at every gate run (no new MAYA_ names; the `IK2_*` renames are hand-done per the u92 rule) |
| `ik2_tier_test` (g++ -std=c++20, the tests.yml shape) | ok - before any change, and re-run green at HEAD |
| `ik2_plan_test` (same shape) | ok - baseline and at HEAD |
| `ik2_cpu_test` (g++ + ik2_cpu.cpp, -pthread) | all passed - baseline and at HEAD |
| `win_pin_plan_test.cpp` (g++, -Iinclude) | passed - baseline and at HEAD (shared header, untouched by the ports) |
| `tools/test_settings_doc.py` | OK (run with the settings commits; the round's rows carry no ENGINE_CHECKED names) |

## Not built here - the manager's gates (this box has no CUDA/HIP compiler at all)

1. **saguaro-ik2 CUDA sm_75 (T4) build** - main.cu grew ~1100 lines of ported code; it must compile.
2. **saguaro-ik2 P40 sm_61 build** (the plan's first-class line): the ported CUDA paths touch dalloc/
   ExpertCache/serve-loop code compiled for sm_61; `check_pre75` passes but only a build proves it.
3. **saguaro-ik2 + ik2_kernels HIP build on gfx1151 AND gfx1201** (the 9070 XT first-class line): `ik2_kernels.cu`
   now compiles `ik2_rdna.inc` + the wired `ik2_rdna_at.inc`; `tools/hip_syntax_check.py`'s configs should cover
   both, and `ik2_rdna_at_test` (new CMake target, `if(_ik2_hip)`) builds and runs on the card.
4. **GPU tests**: `ik2_kernels_test` (regression - the argmax_gemv_i8 signature grew defaults, the existing
   cases must pass unchanged); `ik2_off_test` (the offload path the lane/pin hunks sit in);
   `ik2_rdna_at_test` (the .inc against the one-head kernel, bit for bit); `ik2_tier_test`/`ik2_plan_test`/
   `ik2_cpu_test` under ctest.
5. **Engine smokes**: a looped Mini start on the T4 and on the 9070 XT, and on the P40, with everything unset -
   answers and the decode-mode lines as 1.2.8 shipped (the one live default change: a plain token's FIRST
   measured time now sets the widths not measured yet - `plain_meas`, upstream-shipped ungated; watch the
   first-answer speed, nothing else should move); then one run per flip row above; `SAGUARO_IK2_PIN_BUDGET_GB=N
   SAGUARO_IK2_TIER_CACHE_MIN=2` runs the whole ba5dfa098 file-read path on Linux as upstream tested it.
6. **Windows + NVIDIA (if the manager's box is up)**: the bcb7e31ca/ba5dfa098 code compiles-not-runs here;
   never run on our fleet.
7. No GPU was touched by this branch's making: no CUDA/HIP binary was built or run, no nvidia-smi load,
   every command CPU-only.

## Deltas from upstream (what the ports had to bend)

1. **Prerequisites folded by commit, not skipped**: `ccbdcbb73` is a takeover of `e2981325a`'s rule (it landed
   as its own prerequisite commit + `0062fec17`), and `fbec109ea` a refinement of a series the tree never had
   (`180ebe40c`..`9a80ef01c`, each its own commit) - a bare cherry-pick of either has no target code.
2. **`g_wprof` came with `4e8ad1025`** from `a0a5d83f5` (where upstream added the knob): the measurement half
   only - that commit's AMD drafter-product kernel and window-parts timing beyond the laps stay held.
3. **`a9c98bff6` needed nothing** (already ours as `611567283`); the `bcb7e31ca` port then put it back in the
   box upstream built: Windows-NVIDIA + pin-would-fail only. Its `two_early_done ? 0 : split_unpin_plan`
   shortcut is gone - Linux runs `split_unpin_plan` again, v1.1.90's shape, and the early marks' RAM check
   (`pin_ram_check`) keeps counting the peers' experts as unpinned ones.
4. **Our pfetch deferral rides the early split**: upstream's `two_setup` has no `early` parameter; ours defers
   `pfetch_setup`'s timing copies to the split entry (they read pinned host experts). The gated early call keeps
   it, and the entry's `g_pfetch_def` consumption runs under the new Windows-only early path too.
5. **`forward()`/`fast_token` shapes**: the lane-tune break sits before our `wl_back(M)` (upstream has a
   PFX_WIN comment there); the pause-wait sits before our `fast_token`'s single stream sync (no `two_mail_check`
   tail here); the serve loop keeps our elastic `room`/`lroom` lines, the `LOOKUP_MATCH` `took_verify` line
   and our `BACKOFF` `gap`/`looked` lines inside `took_spec` (upstream has no backoff).
6. **`intel_defaults` sets `SAGUARO_IK2_XE_ROWS` / `_XE_Q8_ROWS` that no kernel in this tree reads yet** (the
   SYCL XE kernels stayed held since u90b) - kept upstream's exact behaviour for the day they do; the pool/
   staging/headroom pieces are all `MAYA_USE_SYCL`-guarded and our elastic VMM pools are excluded from
   splitting (`first = n_slots` there, so `at()` is the old address arithmetic).
7. **`drafter_propose` remote (`g_drem`) answers conf with -1** exactly as upstream's `pf1_peer` branch; our
   `spec_drafts` passes `nullptr` for `lm_f16` where upstream passes `g_draft_head16` (our propose reads the
   planar Q8 head - the DRAFT_VOCAB path therefore binds to the FP16-fold drafter, as upstream's too).
8. **Tests and CMake blocks** for `ik2_rdna_{pf,iq,rg}` stay out with their dead .inc files (u92's rule, the
   engines they link are still held); only `_at` was wired, per the plan. `docs/INKLING2.md`'s AMD-kernels
   paragraph still describes what does not run and stays out; `docs/SPEEDS.md`'s Arc A770 row keeps its
   held-tuning caveat (`--backend intel` refuses).

## Open questions

1. **`plain_meas` is live by default** (upstream ships it ungated): the first measured plain token of a start
   resets the unmeasured widths' costs and `c_plain`. Window *decisions* in the first tokens after a start can
   differ from 1.2.8 on slow cards (tokens are always the model's). Kept faithful; flag it if the review wants
   it behind the conf knob instead.
2. **The RDNA_AT default flip is recorded only in source + this table** - upstream has no row for it and our
   SETTINGS keeps engine dev-switches in the code comments; say if a row is wanted.
3. **`ik2_kernels_test` has no case for the new `(conf, ids)` path** (upstream added none either). A CPU-side
   conf check is impossible (device kernels); worth one GPU case next time the kernels test is touched.
4. **The lane trial and our PAUSE/pause-images rework**: `lane_tune_break()` sits at prompt-chunk, window and
   request-start boundaries; a pause-resume reads as a new request's start (break) - the trial treats it like
   upstream does a new GEN. Confirm at card test (`SAGUARO_IK2_LANE_TUNE_LOG` shows the gaps).
5. **`SAGUARO_IK2_XE_ROWS` set-but-unread** (delta 6): harmless, but the SYCL port should name the reader the
   same or rename this setter when the kernels come.

## File list (this branch's tree vs u92 `c2690d70e`)

11 files (+1545/-124): `CHANGELOG.md`, `CMakeLists.txt`, `docs/SETTINGS.md`,
`src/ik2/{ik2_main.cu,ik2_kernels.cu,ik2_kernels.cuh,ik2_draft.cu,ik2_draft.hpp,ik2_rdna.inc,ik2_rdna_at.inc}`,
`tests/ik2_rdna_at_test.cu` (new). Held further (unchanged here): the RDNA `pf/iq/rg` .inc files and their
tests, `ik2_lane.*`/`hy4_lane.*` (already landed), `serve/qfn_engine.py` and `engines/qfn` (untouched -
nothing was owed to `extract_qfn_engine.py`), `include/maya/sycl_compat/cuda_runtime.h` (landed with the
merge). `docs/INKLING2.md`, `docs/DIVERGENCE.md`, `docs/SPEEDS.md` unchanged (DIVERGENCE's u92 paragraph
already anticipated the renames done here).
