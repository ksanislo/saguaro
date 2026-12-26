# Review - nc-ep-layer-142

FIX-FIRST

## Findings

### High - plan item 3: no bit-for-bit logits test with the switch ON
The new test at `models/nemochonk/tests/model_place_fake_test.cpp:575` exercises only
`NcExperts` residency and `dev_of` homes over `gpu::fake`. The bit-for-bit logits
check is the pre-existing H1 block above it, run with the switch off; the new
block sets `SAGUARO_NC_EP_PER_LAYER=1` only around an `NcExperts` build, never
around an `NcModel` build, so no `NcModel::give_way` / `take_back` runs under
per-layer EP. `REPORT-nc-ep-layer-142.md:53-55` states this plainly ("pinned by
the H1 block above (the same give/take-back through NcModel, switch off)"). The
new `ep_on_per_layer` set-check / fallback path (`models/nemochonk/model/nc_experts.cpp:641-697`)
is therefore not proven answer-identical, only home-identical after a full
take-back. Fix: run the H1 give/take-back script with the env set before the
model build and assert the logits equal the single-card reference after both
moves.

### High - plan item 2, third clause: no recorded-step check under the switch
The new test covers "one chunk given, other layers keep their partner" and
"chunk comes back, layer re-paired", but no recorded step is exercised: the
`nc_model.cpp` diff (`models/nemochonk/model/nc_model.cpp:2860-2891`) is
comments only, and `nemochonk_graph_fake_test` tests
`NcGraphCache::invalidate()` directly (`models/nemochonk/tests/graph_fake_test.cpp:112-129`),
not a give/take-back with the switch on. Whole-cache drop is inherited and
safe, but the plan's "stays valid or is dropped safely" clause is not
exercised for this change. Either add the check or mark the clause explicitly
as inherited-unchanged in the report.

### Nits
- `models/nemochonk/model/nc_experts.cpp:648-652` (`ep_on_per_layer`) lacks
  the legacy partner-expansion of `ep_on` (`models/nemochonk/model/nc_experts.cpp:712-715`).
  With disjoint P2P pairs the `dev`/`ep_dev` candidate test reaches both sides,
  so no bug is observable in the planned layout; mirror the expansion or state
  the disjoint-pair assumption.
- `models/nemochonk/model/nc_experts.hpp:138-139` says "one layer at a time
  back on"; `ep_on_per_layer` restores as a set (`models/nemochonk/model/nc_experts.cpp:641-674`).
  Fix the comment.
- `models/nemochonk/model/nc_experts.cpp:669-672` counts allocated slots
  including past-cap tail slots (`models/nemochonk/model/nc_experts.cpp:342-344`
  marks them `-2`); the need check can pass while `fill_free` cannot fill.
  The fallback at `models/nemochonk/model/nc_experts.cpp:686-690` turns such a
  layer back off, so answers stay safe, but `ep_on_per_layer` still returns
  `true`. Count only `slot < P->cap` or return the fallback outcome.

## Checked, no findings
- Switch OFF: legacy branch kept at `models/nemochonk/model/nc_experts.cpp:493-499`,
  `ep_off` delegates per layer at `models/nemochonk/model/nc_experts.cpp:628-639`,
  `ep_on` dispatch at `models/nemochonk/model/nc_experts.cpp:699-700`;
  `nc_model.cpp` diff is comments only. No behaviour change when unset/0.
- Locks: all new code runs under the existing `mu_` in `give_vram` /
  `take_vram` (`models/nemochonk/model/nc_experts.cpp:488,569`); no nested
  acquire. One stderr line at build, `models/nemochonk/model/nc_experts.cpp:245-246`.
- `serve/qfn_engine.py` untouched. No secrets, no paths outside the repo.
  No D-069: card identity by dev number only (`models/nemochonk/model/nc_experts.cpp:651`).
  No weakened assertions; the test diff is additive.

## Verification (run by reviewer, CPU only)
- `nemochonk_model_place_fake_test`: 947 checks, 0 failed.
- `nemochonk_model_place_fake_test_pooled` (`NEMOCHONK_LANE_POOL=1`): 947 checks, 0 failed.
- `nemochonk_graph_fake_test`: 58 checks passed.
- CUDA: `nemochonk_model` forced rebuild of `nc_experts.cpp` + `nc_model.cpp`
  with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 75, `-j6`: exit 0.
- HIP: `-fsyntax-only` via the existing `compile_commands.json` (674 entries)
  for the two changed files (`nc_model.cpp`, `nc_experts.cpp`): both exit 0.
  The test file has no HIP part (CPU `gpu::fake` build,
  `models/nemochonk/CMakeLists.txt:441-452`).
- GPU/card test not run here (manager only): `nc-ep-layer-142` paired-card
  A/B as named in `REPORT-nc-ep-layer-142.md:69-79`.

## Plan conformance

| Item | Status |
|---|---|
| 1. Read §4 against today's code; do not clash with speed2 `77d97405ea` | done (commit `eb484a221a`, `REPORT-nc-ep-layer-142.md:7-18`) |
| 2. Fake-card test: one chunk given, other layers keep their partner | done (commit `319708f04e`, `models/nemochonk/tests/model_place_fake_test.cpp:575-666`) |
| 2. Fake-card test: chunk comes back, layer paired again | done (same test, take-back block) |
| 2. Fake-card test: recorded step of an untouched layer stays valid or is dropped safely | missing (see High finding) |
| 3. Answers stay the same (fake model logits bit for bit) | missing for the switch-ON path (see High finding) |
| 4. Name the card test and its pass rule | done (`REPORT-nc-ep-layer-142.md:69-79`) |
| Finish with `REPORT-nc-ep-layer-142.md` | done (commit `2943c66881`) |

Rules checked: none touched
