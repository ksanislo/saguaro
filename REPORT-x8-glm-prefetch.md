# X8 report - GLM: idle-link expert prefetch (SAGUARO_GLM_IDLE_PREFETCH)

PLAN-x8-glm-prefetch.md, on dev, default OFF, CPU-only work: no GPU was touched (no CUDA/HIP binary,
no engine, no nvidia-smi). Answers change nothing by construction; the exactness gate rides the manager's
card test.

## The gap (what GLM already prefetches, and where the link still sits idle)

logs/maya/ and docs/PERF-LEDGER.md are NOT in this worktree (the sibling plans' same finding) - the
"GLM shadow" state was read from the code instead. What already moves experts without waiting:

1. **Intra-token, this token's route** (`src/core/glm_fast_path.cu`): `SAGUARO_GLM_PREFETCH_N`/`_PF_CE`
   copy up to 2 of the NEXT layer's *predicted* (this layer's router output) missing experts into that
   layer's spares while it computes; `SAGUARO_GLM_AHEAD` reads ranks past the top-k from disk into RAM.
   Off by default; capped at 2; only bytes this token will likely fetch.
2. **The conversation target** (`CONV_EXPERTS`/`CONV_UNION`/`CONV_SHADOW` publish it):
   `SAGUARO_GLM_CONV_PREFETCH` (conv_preload_locked) streams it RAM -> VRAM, level down, into free slots
   or over CHURN-lower victims - but ONLY at a token boundary (mode 0, 275/s, burst 32), beside a prompt
   read (mode 1, 64/s) or as a read's start kick (mode 2, 64). The boundary additionally refills spares
   and runs its own promote/refill (SAGUARO_GLM_PROMOTE/_FILL).

Where the link stayed idle: **between turns and requests no boundary fires at all** (boundaries come
from tokens; between requests there are none) - the conversation's frozen shadow set gets churned by
whoever runs meanwhile and the resumed read pays its misses on its critical path, seconds after a link
that served nothing; and a pipelined verify window's boundary comes once per its tokens (bnd_tokens up
to 8), so its preload is a burst at a boundary where the card - and the link - were busy until then.

## The feature

The card's own service thread, in its quiet ring (no route waited 200 ms - the card computes, or nothing
runs) takes F->mu and runs `Glm5Model::idle_preload_locked`: the published target's RAM-resident,
non-resident experts into the card's FREE slots on the preload stream, best level first. The rule is
`conv_preload_locked`'s conservative half, the half that is safe while the card is NOT parked:

* a FREE slot only - never a victim (any resident may be mid-read; only a slot no table entry names is
  provably unreadable), no table edit either: the copy goes live at the next boundary's landing step,
  the unchanged one (a route that fetches the expert first finds its RAM entry, and the landing's
  duplicate rule at fast_boundary's step 5a frees the later copy);
* no pass while a prompt is read (its fetches own the link: pf_bg / g_conv_reading) or while the
  lending holds the moves (bg_hold); under the boundary arm's in-flight cap;
* the card's ONE link bucket: the boundary arm's credit/last/stream statics moved to file scope and are
  bound to their old names by references, so the boundary pass is untouched and both arms fill the same
  bucket at CONV_PREFETCH_RATE (275/s default) up to the burst - the idle arm's rate/burst override with
  `IDLE_PREFETCH_RATE`/`_BURST`;
* hands by the pure rule (`maya::core::live_pf_plan`): level down, ties layer then expert, each into its
  layer's first free slot, `IDLE_PREFETCH_MAX` (8) hands a pass and `_LAYER` (2) of one layer, a look
  every `_MS` (10) ms.

A hand changes WHEN bytes move, never which expert computes a token: the tiers' states, the tables, the
plans and the kernels are untouched, so the answers are exact with the switch on, and with the switch
off the only new thing on any path is one env-cached bool test in the service thread's poll branch -
nothing else reads, allocates or prints. CONV_SHADOW_WARM's in-window bookkeeping follows the boundary
arm. serve/qfn_engine.py and serve/server.py are untouched (and none owed); Metal has its own tree
(src/metal, no FastState) and is untouched by the change and by the switch.

Proof it ran (INFO counters): `glm fast: CUDA%d idle-link expert prefetch on ...` at start; `glm idle
prefetch: CUDA%d: N passes, N copies, X MiB over the idle link, bucket B t=...` every `_LOG` (512)
copies; the moves are the boundary preload's bg moves with its pf flag, so `glm conv: rN end: preload
... up/landed/GB` (generate.cpp's existing line) counts them too.

## Files and commits

* `include/maya/core/glm_live_pf.hpp` - live_pf_credit / live_pf_plan, pure host (step 1: 48deab622)
* `tests/glm_live_pf_test.cpp` + CMakeLists.txt registration (step 2: be41c8ea8)
* `src/core/glm_fast_path.cu` (switch, statics, idle_preload_locked, service-thread call, start line) +
  `include/maya/core/glm_model.hpp` (declaration) (step 3: 170281461)
* `docs/SETTINGS.md` row + CHANGELOG 1.2.9-draft bullet (step 4: 3e60efd23)

## Run here, one module at a time, all CPU (no toolkit on this box - the sibling plans' finding)

* `g++ -std=c++20 -Wall -Wextra -Iinclude tests/glm_live_pf_test.cpp` -> OK (header clean too)
* CPU-only `cmake` configure (CUDA/HIP off) + `--target glm_live_pf_test` +
  `ctest -R ^glm_live_pf_test$`: 1/1 OK (suite registered with -DMAYA_BUILD_TESTS=ON; the default CPU
  configure still builds the target by name, the house shape)
* the inserted engine function compiled VERBATIM (awk-extracted) against a stub of its whole surface -
  scratch/idle_pf_harness.cpp, `-Wall -Wextra` clean; stub field types checked against the real
  declarations (pf_bg at glm_fast_state.hpp:482, BgMove field order, the two state enums)
* tools/check_hip_compat.py: exit 0 (pre-existing <string> SyntaxWarning); every cuda* call the new host
  code makes was already used in this file, so HIP takes the same path
* tools/check_pre75.py: exit 0 (host-only change; the GLM engine is not in the Pascal-tier set - its own
  minimum is sm_75, docs/GLM5-FLASH.md:427)
* tools/test_settings_doc.py: 5 OK

## Left to the manager (GPU)

1. CUDA builds (sm_75 stack; the GLM engine's minimum is sm_75, so P40/sm_61 gets no GLM binary - the
   P40 first-class rule lands on the engines that do build there, none of which this diff touches; note
   CUDA 13 refuses Pascal, the P40 rows ride CUDA 12) + full ctest on the card box, incl. glm_live_pf_test.
2. HIP build (hip_syntax_check / the AMD CI compile) - the change compiles into the same TU; hip_compat
   has all its calls.
3. Card A/B on the 4x T4 (and every box whose config runs CONV_*): the live shadow config
   (CONV_EXPERTS=1 CONV_SHADOW=1 CONV_PREFETCH=1, the DIVERGENCE item-2 settings) with
   IDLE_PREFETCH=0 vs 1: solo, 2-chat (turn gaps - the window this closes), long-read-beside; the
   bit-identical-answers gate on/off; the counters (start line, `glm idle prefetch` rows, the `glm conv:
   end: preload` deltas, vram_hits lines); SAGUARO_GLM_BOUNDARY_TIMING=1 rows to see boundary bursts
   flatten; and the risk row: a decode beside an idle pass reads tok/s unchanged (the pass only runs
   when no route waited 200 ms, but a route can start 1 ms after a copy - the rate/burst are the brake).
4. If it breaks even on our cards but would likely win elsewhere (bigger experts, a slower link, the
   APU): logs/strata/FUTURE-IMPROVEMENTS.md "may win on other cards" - that tree is the manager's, not
   in this worktree (with docs/PERF-LEDGER.md, which is why the gap analysis above was made from code).

## Open questions

1. Defaults: MAX 8 / LAYER 2 / MS 10 / rate = CONV_PREFETCH_RATE are safe-side starts - the card sweep
   decides, and whether IDLE_PREFETCH should default on inside the live CONV_SHADOW config.
2. The shared bucket is the design's one behavioral coupling with the boundary arm (idle passes consume
   dt the boundary would otherwise bank). The alternative (a second bucket) risks 2x the link rate; the
   card row reads which behaves.
3. The idle>=1 gate reuses SERVICE_IDLE_MS (200 ms) - a deep-idle-only variant (idle >= 2/3, between
   requests only) is one comparison away if the mid-compute variant ever measures harmful.
4. Free slots only: where the steady state keeps every slot resident, the idle pass hands nothing (the
   victim half stays a boundary privilege) - the card counters (copies=0 with copies pending) will show
   how often that is; a CHURN-guarded victim arm is conceivable later, not here.
5. CONV_PAIR's "freed slot refills at the next boundary" could move into this pass (a slot freed by a
   landing is free long before the next boundary) - left out to keep the diff to one new arm.
