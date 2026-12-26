# FIX-REPORT: mac-shortslot-review-142 fixes

Finding -> what changed (or why not). No GPU run: no engine, no CUDA/HIP test binary, no nvidia-smi.

- HIGH, fault 1 mechanism wrong (review doc + REPORT): **fixed in docs.** The queued call passes `ram=true`
  (6th argument of `persist_slot`, generate.cpp:19278/20947 in the shortslot tree) and the guard is
  `sdir || conversations.enabled()`, so the early `return true` is not vacuous there. The real defect is the
  discarded return: a busy/failed save still falls through to `window_kv_take`. Review doc fault 1 and
  REPORT-mac-shortslot-review-142.md fault 1 rewritten to say so; prescribed fix corrected from "pass ram=true"
  to "abort on `false`".
- HIGH, underlying code: queued admission proceeds after `persist_slot` returns `false`: **fixed.**
  `engines/qfn/src/program/generate.cpp` (adm_prepare): on `false` the admission is aborted with `no_room(...)`
  (BRA 0, slot untouched) after unguarding `saved.serial` — mirroring the fast lane, which falls back on `false`.
- MEDIUM, fault 2 numbers: **fixed in docs.** `kv_take_cap(262144, 151001, ...)` returns 196608 and `kv_trim_cap`
  keeps 196608; the resize does not discard 150K-200K. Loss is `used = min(used, from)` (window.cpp:3847) plus the
  new prompt overwriting from its 150K resume, leaving only the checkpoint.
- MEDIUM, underlying code: shared-opening divergence skipped the save (`from_this` on any checkpoint prefix):
  **fixed, both admissions.** Queued: the gate no longer exempts checkpoint-prefix resumes and calls
  `persist_slot(b, false, ...)` whenever `next` does not continue `sl.ids`; `persist_slot`'s own wanted /
  already-saved checks still skip unneeded saves. Fast lane (`read_beat.hpp`): same exemption removed; a failed
  light save still falls back to the queued way. `j.other_conv` (turn-slot reset) is unchanged.
- LOW, image exclusion cited as read_beat.hpp:182: **fixed** — it is :180.
- LOW, abort-leaves-stale-note nit: **not kept.** After an abort the slot is idle and the next admission calls
  `window_kv_take` (generate.cpp:21090 / read_beat.hpp:249), overwriting `shrink_to`/`taken` before any step;
  no path to a step consuming the stale note was shown. Removed from the review doc as a nit; noted as checked.
- Cheap nits otherwise: none left in the review doc; the unified-drain regrow nit is performance-only and stands.

Builds (CPU-only, no card): HIP — configured once via `tools/hip_syntax_check.py` (gfx1201, syntax toolchain);
`-fsyntax-only` from its compile_commands.json for the two changed TUs (`engines/qfn/src/program/generate.cpp`,
`engines/qfn/src/serve/read_beat.cpp`): both OK. CUDA — configured with
`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (sm_75) and built only the two touched objects
(`strata.dir/src/program/generate.cpp.o`, `strata_serve.dir/src/serve/read_beat.cpp.o`, -j 6): both built.
Docs-only commits need no HIP/CUDA check. No GPU tests run.

Tests: the plan names no test modules, so none were run. For the manager (GPU/Metal, on a merged tree):
the shortslot branch's `kv_grow_test` / `mac_facts_test` / `unified_drain_test` (none covers the cut, the
abort, or `ram`), plus an engine run on Metal: a long chat idle in a batch slot, then a short chat admitted
queued with a forced-busy save, and a prompt sharing a long opening then diverging — both must leave the old
chat saved, and the second must not be cut below its resume.
