# REPORT-ports-ready-142

## What changed

One new file, no code: `docs/design/PORTS-ROADMAP.md` (178 lines, committed
`c709af6514`). It is the plan's deliverable: one summary table on top, one
short section per engine (GLM, DeepSeek + ERNIE, MiniMax, Hy4, Inkling 2,
Ling), the shared host gaps, a proposed release order, and the 1.4.2 verdict.

## Short version

- **None of the six is on `saguaro-model` yet.** Every `q1-p7-*` branch is at
  the declaration stage: a `models/<family>/` family behind the ARCH 3
  interface plus a Ledger route for allocations, with the old engine path
  still the default. `saguaro-model` links only `nemochonk_model`,
  `glimmer_model` and `qfn_model` (`CMakeLists.txt:3728`); DS4/GLM families
  exist in this tree but only inside the legacy engine binaries, and MM3,
  Hy4, IK2 and Ling have no `models/` directory at all.
- **Best branch per engine:** GLM - `p7-glm-port-1` (part 1) plus the
  `p7-glm-kernels-merge-1/-2` build-side work; DS4 - `p7-ds4-port-3`
  (Broker give-way, MERGE, OFF by default) on top of a partial, still
  FIX-FIRST `p7-ds4-port-2`; MM3 - `p7-mm3-port-2` (routing landed, still
  FIX-FIRST); Hy4 - `p7-hy4-port-2` (lane merge done, Hy4-2 remains); IK2 -
  `p7-ik2-port-1` (fix pass done, re-review owed); Ling - `p7-ling-port-1`.
- **Host lacks (shared):** any family linked into `saguaro-model`,
  `ReadPipeline` (`model.hpp:287`), a planner-sized bind for any family, and
  any engine reading `Residency`/`DeviceArena`/`Scheduler`/`exec::Comm` -
  the libraries exist, nothing consumes them yet. Serve-side, LegacyDriver
  exists but is imported by neither `server.py` nor `model_host.py`.
- **Order proposed:** 1.4.4 GLM (most used; forces the shared host pieces),
  1.4.5 Ling (easiest, one `L` unit, no TP), 1.4.6 Hy4 (Hy4-1 done),
  1.4.7 IK2 (all four machines; `ik2_main.cu` refactor risk), 1.4.8 MM3
  (TP + saves under TP), 1.4.9/1.4.10 DS4 + ERNIE (largest, ERNIE split).
- **1.4.2: none.** Every port is inert and ungated (no G2/G3/G4/GM/GS run,
  no Windows build, allowlist entries in place); two branches are still
  FIX-FIRST at their tips. 1.4.2 is P5's release; the closest releasable
  piece, the GLM kernels merge, changes no user-visible behaviour and still
  owes its preregistered G3 card run.

## Files

- `docs/design/PORTS-ROADMAP.md` (new, 178 lines).
- `REPORT-ports-ready-142.md` (this file).

No source, generated file, or `serve/qfn_engine.py` was touched.

## Tests run and their results

None - the plan is a survey and names no test module; no code changed, so
there was nothing to build or run. Verification was read-only: every
`models/`/`src/`/`app/model_host/`/`runtime/` claim was checked at this base,
and each branch's `REPORT-p7-*.md` / `REVIEW-RESULT.md` verdict was read at
its tip (logs under `scratch/ports/`). No GPU, no engine, no `nvidia-smi`.

GPU work owed to the manager: everything card-side in the P7 exit list
(`ref/PLAN-migration.md:284-290`) for all six engines - G2 parity, G3
clock-locked decode/read rows, G4 save/restore, GM memory, Windows (clang-cl)
build, raw-allocation allowlist removal - plus each branch's own owed card
list in its report (e.g. the GLM kernels merge's preregistered G3, DS4's
1214 + xs2 rows and decode-during-a-32K-read, the 149 GPU-linked tests for
DS4 unit 1). None of that is in scope here.

## Open questions

Carried from the roadmap: (1) `p7-glm-kernels-merge-2` and `p7-hy4-port-1`
have no review file at their tips and `p7-ik2-port-1`'s fix pass has no
re-review - count them as done or review first? (2) DS4 port-2's
helper-GPU scope: unit 2 or E2? (3) ERNIE E2 deferred to P9 or inside the
DS4 row? (4) Does MM3 port-2's fix pass unblock MM3-2, or does MM3-2 wait
on the `exec::Comm` card gates? (5) When does the raw-alloc lint extend
from `engines/` to `src/`, and whose allowlist entry leaves first?
