# REPORT - X14: keep a long read's chunk activations in host RAM, several chunks per layer

Plan: `PLAN-x14-chunk-activations-ram.md`. Base branch `saguaro/q1-x14-chunk-activations-ram` off `dev`.
Done 12-03. **No GPU was run** (none here); no GPU binary, engine or `nvidia-smi` was invoked.

## What changed

Delivered the DS4 design for `SAGUARO_DS4_READ_GROUP=<chunks>` (default OFF) and the code behind it, exact by
construction, with INFO counters, plus the GLM follow-up note. The DeepSeek engine's single-GPU layer-major read
(`run_dev_layers` / `lm_begin`) runs layer-after-layer through every chunk, so a layer's experts are read once per
run; it holds every chunk's state and a whole layer's cache and fails when host RAM is short, falling back to
chunk-major (experts streamed once per chunk). The switch runs the layer-major read in groups of consecutive
chunks - each group layer-major on its own - so one expert upload serves the group's chunks and only one group's
states are pinned, trading streamed bytes for host RAM.

Design decisions and the maths (passes / bytes streamed / host state traffic / the worth-it rule, a worked
example, "how many chunks fit", and the GLM note) are written up in `ref/DESIGN-ds4-read-group-20261203.md`.

- **Exact by construction:** the grouped order is a permutation of the run's `(chunk, layer)` units for every group
  size (proven by the CPU test), so the per-unit math and the logits are unchanged; grouping only moves when an
  expert is resident and how far a layer-cache entry is reused.
- **Default OFF, byte-identical:** unset / `0` / `1` / a size `>= chunks` leave the all-chunks layer-major order
  and every touched decision on the branch the engine already took; the added group loop degenerates to a single
  all-chunks pass (`gsz = nk`).

## Files

Committed (3 commits + this report):
- `src/ds4/ds4_read_group.hpp` (new) - the whole policy as a pure seam: `read_group_parse/active/count/range/keep/
  next/units/passes/expert_bytes/state_traffic/worth_it`. Header-only, no CUDA.
- `tests/ds4_read_group_test.cpp` (new) - CPU-only checks for the seam.
- `CMakeLists.txt` - `ds4_read_group_test` target + `add_test` (next to `ds4_path_policy_test`).
- `.github/workflows/tests.yml` - a standalone `c++ ... ds4_read_group_test` CPU step (next to the DS4 CPU-row step).
- `src/ds4/ds4_model.cu` - the wiring: `#include`; `Chunk::read_group` / `rg_groups`; `lm_begin` parses the switch,
  sizes the held chunk states to one group, uses the grouped pass count in the gate, sets `c.read_group`;
  `flow_next1`'s layer-major branch calls `read_group_next`; `flow_claim`'s layer-cache keep calls `read_group_keep`;
  `run_dev_layers`'s run loop and Engram prepass gain an outer group loop and lay chunk state at `k % gsz`; the
  `lm_layers` progress store moves to the last group; `DS4_FLOW_STATS` and a `--verbose` line report the groups.
- `CHANGELOG.md` - a 1.2.9 draft bullet.

Not committed (locally excluded - intentional, see below): `ref/DESIGN-ds4-read-group-20261203.md`, `ref/PERF-LEDGER.md`
row. `ref/` is this worktree's locally-excluded working material (`.git/info/exclude:39 ref/`), exactly where the
referenced `DESIGN-read-time-layout-20261109.md` and every other `DESIGN-*`/`SURVEY-*`/`maya/AB-*` note already
live uncommitted. The design and ledger edits sit there for the manager; they are deliberately not force-added
(that would fight the exclude). `serve/qfn_engine.py` was not touched (no qfn re-extraction owed - the diff is
DS4-only + a new standalone test).

## Tests run and results (CPU only, one module at a time)

- `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror tests/ds4_read_group_test.cpp` then ran it: **PASS** (switch
  parse, group-outer order is a permutation for every size / equals the engine's order when off / group-outer when
  on, unit-count invariance, bounded layer-cache keep, byte and worth-it maths).
- `python tools/test_settings_doc.py`: **5/5 OK** (I did not add to the checked list or SETTINGS.md; the switch is
  a default-off engine development switch, documented in source comments and `ref/DESIGN-*`, the house rule).
- A scratch probe (`scratch/probe.cpp`, deleted from any commit) compiled the exact `.cu` call-site integer types
  against the header under `-Wall -Wextra -Werror`: clean (no type/sign/unused issues in the seam calls).

## GPU / build items for the manager (cannot be done here - no nvcc/hipcc on this box)

The plan says "build GPU code"; this worktree has only `cmake` and `g++` (no CUDA or ROCm toolchain), so **the
`.cu` was never compiled**. The engine change is host-side control flow + host RAM sizing (no new intrinsics,
nothing under `__CUDA_ARCH__`) and should build for sm_75 / sm_61 / AMD unchanged, but it must be verified:

1. Build `saguaro-ds4` for sm_75, sm_61 and AMD (gfx1201 / RX 9070 XT).
2. DS4 single GPU, a long read (>= 8 chunks; hold RAM back so the all-chunks pass would fail), with
   `SAGUARO_DS4_READ_GROUP=2/4`, `DS4_FLOW_STATS=1`, `--dump-logits`: the grouped run's logits **bit-identical** to
   the OFF layer-major run on the same prompt/weights/frozen profile (the exactness claim); the INFO line names the
   groups; `it_file` down and `it_lc` up versus chunk-major.
3. KL / quality vs the all-FP16 reference (qkl.py-style): expect exactly zero drift (identical logits).
4. Host RAM held during the read (`lm_state` + `lc`) at `g` vs the all-chunks pass: expect about `g / nk`.

## Open questions / known limitations

- **ON-path not compiled or run.** No CUDA/HIP toolchain here. The OFF path is byte-identical by construction and
  is what every default run takes, so the risk to live traffic is nil; the grouped ON path is unvalidated until
  the manager builds and runs it on a card.
- **Progress coarseness under grouping (by design).** `lm_layers` (the read's progress share) is now stored only
  from the last group, so a grouped read reports `0` through the earlier groups then sweeps `1..nl` - a coarser
  read-progress bar, not unsafe (`lm_layers` feeds only the advisory `progress` callback, no watchdog). Left for a
  follow-up if a unit-count-based progress is wanted.
- **A group size that does not pay falls back to chunk-major.** The gate is `E*(nk-passes) > moved`; since a
  grouped read saves less than the all-chunks pass, a small `g` can make a read unworthwhile and drop it to
  chunk-major (it never runs layer-major against the rule). This is the intended "trade bytes for RAM, opt-in"
  behaviour; flag if "fall back to the all-chunks pass instead" is preferred.
- **`SAGUARO_DS4_READ_GROUP` is a DS4-only switch and single-GPU only** (it only applies while `lm_begin` enables
  the single-GPU layer-major path; `DS4_LAYER_MAJOR=0` disables both). GLM has no equivalent path yet (design §6).
- `ref/` is locally excluded, so the design doc and ledger row are not in the commit - confirm that matches intent
  or say if the design should be committed elsewhere (e.g. `docs/`).
