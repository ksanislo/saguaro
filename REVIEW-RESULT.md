# Review - nc-ep-layer-142 (re-review of fix commits 4a0d7fd30a, 20c39cdaa1, 74022c10a6)

MERGE

## Findings

None blocking. The two High findings from the previous REVIEW-RESULT are fixed, and the three
nits are fixed or addressed at their root cause:

- Switch-ON logits (was High): `models/nemochonk/tests/model_place_fake_test.cpp:584-646` sets
  `SAGUARO_NC_EP_PER_LAYER=1` before the `NcModel` build, asserts `X.ep_per_layer()` (line 599),
  then runs `give_way` / `refill_experts` / `take_back` with `same(..., ref)` after each move
  (lines 618, 631, 633, 640) and `homes() == home` after take-back (line 639). The synthetic
  32-layer block (lines 659-734) discriminates per-layer vs whole-pair. Honest limit, stated in
  the test and FIX-REPORT: the tiny fixture's one chunk touches all 3 layers, so discrimination
  stays with the synthetic block; this block proves the switch-ON `give_vram` / `ep_on_per_layer`
  path through `NcModel`.
- Recorded step under the switch (was High): `models/nemochonk/tests/model_place_fake_test.cpp:616`
  asserts `!can_capture(1, 1)` (capture gated off, so no recorded step exists to replay stale)
  and lines 630, 637 assert `graph_invalidations()` increases after `give_way` and after
  `take_back` with the switch on. `models/nemochonk/model/nc_model.cpp`'s give_way / take_back
  diff remains comments only (whole-cache drop inherited, safe, never a stale replay); scoped
  invalidation is explicitly step 6, out of this plan.
- Partner expansion in `ep_on_per_layer` (`models/nemochonk/model/nc_experts.cpp:654-665`):
  present, mirroring legacy `ep_on` at lines 726-729.
- Header comment `models/nemochonk/model/nc_experts.hpp:139-140`: "back on as a set", matches
  the set check at `nc_experts.cpp:641-688`.
- Past-cap tail slots (`models/nemochonk/model/nc_experts.cpp:684-685`): `have` counts only
  `min(kChunk, cap - c * kChunk)`; the fallback at lines 700-704 remains as a safety net.
  `ep_on_per_layer` returning true after a fallback turn-off is legacy-consistent
  (`ep_on` at lines 768-769 also returns true when `fill_free` leaves a layer non-resident,
  recording it in `all_resident_`) and has no observable caller effect: `take_vram`
  (`nc_experts.cpp:592-594`) uses the return only to publish dirty layers, which the fallback
  also marks.

## Checked, no findings

- Switch OFF: legacy `give_vram` branch kept at `models/nemochonk/model/nc_experts.cpp:493-499`,
  `ep_off` delegates per layer at lines 628-639 (same pair computation, same evict/set order as
  before), `ep_on` dispatch at line 714; `nc_model.cpp` diff is comments only plus the
  `can_capture` move to public in `models/nemochonk/model/nc_model.hpp:199-202` (access only).
  No behaviour change when unset/0.
- Locks: every `ep_off_layer` / `ep_on_per_layer` caller runs under `mu_` (`give_vram`
  `nc_experts.cpp:488`, `take_vram` line 569); the helpers take no lock. One stderr line at
  build, `nc_experts.cpp:245-246`.
- `serve/qfn_engine.py` untouched. No secrets, no paths outside the repo. No D-069: production
  code decides by dev number only (`nc_experts.cpp:651, 662`); the "Tesla T4" string at
  `models/nemochonk/tests/model_place_fake_test.cpp:56` is a pre-existing fixture name, not a
  decision. Test diff is additive: no removed or weakened CHECKs.
- No GPU code added; `nc_experts.cpp` / `nc_model.cpp` are host code compiled into the GPU
  libraries, checked below. The test file has no HIP part (CPU `gpu::fake` build,
  `models/nemochonk/CMakeLists.txt:441-452`).

## Verification (run by reviewer, CPU only)

- `nemochonk_model_place_fake_test` (forced rebuild of `nc_experts.cpp`, `nc_model.cpp`,
  `model_place_fake_test.cpp`): 1100 checks, 0 failed.
- `nemochonk_model_place_fake_test_pooled` (`NEMOCHONK_LANE_POOL=1`): 1100 checks, 0 failed.
- `nemochonk_graph_fake_test`: all 58 checks passed.
- CUDA: `nemochonk_model` forced rebuild of `nc_experts.cpp` + `nc_model.cpp` with the
  configured `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 75, `-j6`: exit 0.
- HIP: `-fsyntax-only` through the existing `scratch/hip-syntax/configure/compile_commands.json`
  (674 entries, gfx1201) for only the two changed files, `nc_model.cpp` and `nc_experts.cpp`:
  both exit 0 (pre-existing header warnings only). Full 668-file sweep not re-run.
- GPU/card test not run here (manager only): `nc-ep-layer-142` paired-card A/B as named in
  `REPORT-nc-ep-layer-142.md:69-79`, including the recorded-step replay check owed with it
  (`FIX-REPORT.md:87-90`).

## Plan conformance

| Item | Status |
|---|---|
| 1. Read §4 against today's code; do not clash with speed2 `77d97405ea` | done (commit `eb484a221a`, `REPORT-nc-ep-layer-142.md:7-18`) |
| 2. Fake-card test: one chunk given, other layers keep their partner | done (commit `319708f04e`, `models/nemochonk/tests/model_place_fake_test.cpp:648-734`) |
| 2. Fake-card test: chunk comes back, layer paired again | done (same test, lines 723-728) |
| 2. Fake-card test: recorded step of an untouched layer stays valid or is dropped safely | done as far as `gpu::fake` allows (commit `4a0d7fd30a`, lines 616, 630, 637: capture gated off, whole-cache drop pinned by count; actual replay owed on a card, named in `FIX-REPORT.md:87-90`) |
| 3. Answers stay the same (fake model logits bit for bit), switch ON | done (commit `4a0d7fd30a`, `models/nemochonk/tests/model_place_fake_test.cpp:584-646`) |
| 4. Name the card test and its pass rule | done (`REPORT-nc-ep-layer-142.md:69-79`) |
| Finish with `REPORT-nc-ep-layer-142.md` | done (commit `2943c66881`, plus `FIX-REPORT.md` at `74022c10a6`) |

Rules checked: none touched
