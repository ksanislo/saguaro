# REPORT-split-free-room-145: the layer splits price each card at its free memory in every family

Base: `saguaro/q1-split-free-room-145` (from `saguaro/q1-int-144`). Plan: `./PLAN-split-free-room-145.md`.
`ref/RULES.md` binds. CPU + CUDA build only, no card. Three commits: `0321da37f8` (step 1),
`207ee8a754` (step 2), `4f4919b935` (step 3).

## What changed

`REPORT-int-review4-144`'s finding L1: mm3, qfn, glimmer and nemochonk still split their layers by the
cards' TOTAL memory, while ling, ds4 and glm already price their buffers off the measured free room
(`vram_free_bytes ? free : total`). A card with a desktop on it gets too large a share and the load is
refused although another split fits.

One shared helper, `exec::plan_room_bytes` (`runtime/exec/include/saguaro/exec/facts.hpp:42`) - the free
bytes when known, else the total, 0 when neither is - at every place L1 names:

| family | site | was |
|---|---|---|
| mm3 | `card_vram`, `mm3_spec.hpp:144` (feeds `stages_of`'s per-card cap) | `d.vram_bytes` |
| qfn | `split_cuts`'s `room[i]`, `qfn_spec.hpp:428` | `...devices[i].vram_bytes` |
| glimmer | `row_plan`'s layer-split vram, `glm_place.hpp:329` | `topo.devices[i].vram_bytes` |
| glimmer | `row_plan`'s tp_stages NUMA weight, `glm_place.hpp:369` | `d.vram_bytes` |
| glimmer | `place_config`'s `split_by_time` vram, `glm_spec.hpp:451` | `f.vram_bytes` |
| nemochonk | `place`'s `NcCard` room, `nc_place.hpp:760` | `f->vram_bytes` |
| nemochonk | `place_tp`'s `NcCard` room, `nc_place.hpp:645` | `f->vram_bytes` |
| nemochonk | `ep_parts`'s `over`, `nc_place.hpp:1011` | `d.vram_bytes` |

A fixed split in the config still wins: qfn's `--layout` cuts and nemochonk's `NcPlaceOpts::cuts` /
`::rooms` are read before the capacity path, so they are untouched. The helper is the precedent's own
shape (`ling_spec.hpp:608`, `ds4_pack.hpp:398`, `glm_pack.hpp:323,417`) factored once because four
families now need it; those three already carry the rule inline and were left as they were (L1 names the
four that still read the total). Nemochonk's standalone main already read the free figure for its rooms
(`run_main.cpp:155-157`); the host path now matches that precedent through the facts.

No switch, and why: this is a planning fix, not a speed job, and its safety property is that equal free
room keeps exactly today's split (pinned by tests, step 2) - the ling/ds4/glm free-room changes it
follows (`ling-plan-figures-144`, `ports-hip-paths-144`) carry no switch either. Output is bit-identical
for a fixed placement: the split decides which card holds which layer, not the computed result - the layer
order and the weights are unchanged - so no KL check is owed. No new buffer; 1M context and elastic memory
untouched. No `SAGUARO_*` setting added (`check_env_ban` rc 0, 3205 reads, all in the allowlist).

## Files

Changed (step 1): `runtime/exec/include/saguaro/exec/facts.hpp`, `models/mm3/mm3_spec.hpp`,
`models/qfn/qfn_spec.hpp`, `models/glimmer/glm_place.hpp`, `models/glimmer/glm_spec.hpp`,
`models/nemochonk/model/nc_place.hpp`.
Tests (steps 2-3): `models/mm3/tests/mm3_spec_test.cpp`, `models/qfn/tests/qfn_spec_test.cpp`,
`models/glimmer/tests/glm_place_test.cpp`, `models/nemochonk/tests/place_test.cpp`.

## Tests run (all CPU, one at a time; TMPDIR inside the worktree)

Build: `cmake -DMAYA_BUILD_TESTS=ON` (no CUDA/HIP) + the touched test targets, `-j 6`, `nice -n 10`:
rc 0, the only warnings the pre-existing set (none in a changed file). The glimmer / nemochonk fixture
GGUFs were generated first (`tools/glimmer/goldens.py`, `tools/nemochonk/goldens.py`).

| check | result |
|---|---|
| `mm3_spec_test` | 288 checks, 0 failed (+26: the equal-free and failing-case blocks) |
| `qfn_spec_test` | OK (+ the equal-free and failing-case blocks) |
| `glimmer_place_test` | 63 checks, 0 failed (+10) |
| `glimmer_spec_test` | 54 checks, 0 failed |
| `nemochonk_place_test` | 205 checks, 0 failed (+23) |
| `nemochonk_model_place_fake_test` | 1132 checks, 0 failed |
| `tools/check_env_ban.py` | rc 0 |

**Step 2 - equal free room keeps exactly today's split** (`207ee8a754`). Each family's split is built
twice over the same card set - the free figure measured equal to the total, and the free figure unknown
(0, `plan_room_bytes` falls back to the total, today's path) - at 1, 2 and 4 cards, and the two splits are
asserted equal (the refusal, if any, equal too). Where a split answers, the layers / blocks are covered
and rise, so the pin is not vacuous. The even split is named so it is not vacuous either: qfn's cut at 24
(two cards) and 12/24/36 (four); glimmer's 26 (two) and 13/26/39 (four) over the 52 layers.

**Step 3 - L1's failing case** (`4f4919b935`): A 16 GiB total / 2 free beside B 16/16. The split now
prices A at its 2 GiB free and gives it a smaller share, so the over-committed 50/50 the plan's
free-priced per-card check refused is gone:

| family | A's share now | the totals' 50/50 would give |
|---|---|---|
| mm3 | 1 layer of 6 (B: 5) | 3 / 3 |
| qfn | cut at 5 of 48 (A: 5 layers) | cut at 24 |
| glimmer | 5 of 52 layers (B: 47) | 26 / 26 |
| nemochonk | 5 of 40 blocks (B: 35) | 20 / 20 |

mm3 additionally runs the whole host plan on paper - `card_demand` + `mem::plan` over the cards' free
room - and answers **valid**, both cards ok, A's must the smaller of the two (372124100 < 411755140 B):
plannable and loadable, not refused. The other three families' tests pin the split-level fix (the changed
code); their packs are either smaller (the split fits before and after) or, for nemochonk's `nano`
(~50 GB), larger than the 18 GiB the two cards free - so the host would refuse that with the true
over-commitment, never a misleading SHORT from the split. A right-sized model (4-18 GiB, so the totals'
50/50 over-commits the 2 GiB card but the free-priced split fits) turns the load from refused to loaded;
that is the card run below.

## HIP and CUDA

The branch changed six headers; the only GPU source that includes a changed header is
`models/glimmer/glm_mem.cu` (`device_api.hpp` -> `comm.hpp` -> `facts.hpp`). The five family spec headers
are host-only: no `.cu`/`.cuh`/`.hip` includes them, directly or transitively (`glm_mem.cu`'s only
glimmer header, `glm_mem.hpp`, reaches none), and no `.cu` includes `saguaro/model/model.hpp` or
`saguaro/exec/facts.hpp` directly. So `glimmer_model` is the only touched CUDA target and `glm_mem.cu`
its only CUDA TU.

- **CUDA**: `glimmer_model`'s `glm_mem.cu.o` built fresh, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `CMAKE_CUDA_ARCHITECTURES=75` (pinned - the `native` default would query the GPU, and none may run),
  `MAYA_BUILD_TESTS=OFF`, `-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY` (nothing run), `-j 6`,
  `nice -n 10`: rc 0, no new warnings. No other CUDA target is touched.
- **HIP**: configured once with `tools/hip_syntax_check.py`'s own `prepare` + `run_configure`
  (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201`, build under `scratch/hip-syntax`), then `-fsyntax-only` the one GPU TU the changed
  `facts.hpp` reaches - `glm_mem.cu`, the database's single entry for it - rc 0. The full 668-file sweep
  was **not** run (the integration runs it once). The five family spec headers and the four test files
  have no HIP part (host / CPU-only; no GPU TU includes them), so they need no HIP check.

## GPU tests left to the manager (none run here)

No card was used: no card test, no engine start, no `nvidia-smi`/`rocm-smi` load. The card runs that
would confirm the fix on real hardware:

1. **The failing case on a real box** - a multi-card machine with a desktop riding one card (A 16 total /
   2 free beside B 16/16), each family: `--plan` over the real topology shows the split giving A the
   smaller, free-priced share, and the load the totals' 50/50 refused now loads (mm3 with a right-sized
   pack; qfn / glimmer / nemochonk likewise).
2. **A homogeneous box** (equal free room): the split is unchanged from before this branch (the step-2 pin
   on hardware) and decode is bit-identical.
3. **The plan's per-card check** (`card_demand` over the free room) passes where the totals' split said
   SHORT, for each of mm3 / qfn / glimmer / nemochonk.

## Open questions

1. `exec::plan_room_bytes` is now the one shape; ling (`ling_spec.hpp:608`), ds4 (`ds4_pack.hpp:398`) and
   glm (`glm_pack.hpp:323,417`) carry it inline. Folding those three onto the helper is a later
   consistency pass - out of scope here (L1 names the four families that still read the total, and those
   three are already correct).
2. Nemochonk's host path could feed `NcPlaceOpts::rooms` from the facts explicitly rather than let
   `NcCard` read them; the facts path is the one L1 names and the one that changed, and it now matches the
   standalone main. A shape question, not a fix owed.
3. The failing case reproduces end to end only on mm3 (a pack that fits both ways); the other families'
   test packs bracket it (smaller, or - nemochonk's `nano` - larger than the 18 GiB free). The split-level
   fix is pinned for all four; the card run with a right-sized model (open question above) is what shows
   the load turn from refused to loaded on hardware.

## Constraints honoured

CPU + CUDA build only, no card: no GPU test binary, no engine start, no `nvidia-smi`/`rocm-smi` load; the
CUDA arch was pinned so nothing queried a GPU. Worktree-contained (the sanctioned venv python for the
tools and the two named toolchain paths for the HIP configure excepted); every log and both builds under
`scratch/`; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the
test modules run one at a time; one commit per plan step, `git add` by name (never `-A`); no
Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed (the manager's job). This report is
committed with `-f` per the standing pattern: `REPORT-*.md` matches the repo's local exclude
(`ref/RULES.md` line 14) and the plan names it the deliverable.