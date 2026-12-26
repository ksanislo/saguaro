# Review: glimmer-docs-142

VERDICT: MERGE-WITH-NITS

Docs only (`git diff cb7477162d7f8b39ad58bb5280c0c967d64b3317..HEAD`: `docs/models/glimmer.md`,
`docs/models/nemochonk.md`, `docs/MODELS.md`, `REPORT-glimmer-docs-142.md`). No code, CUDA/HIP, lock, thread,
stdout, or generated-file (`serve/qfn_engine.py`) concerns; no paths outside the repo, no secrets, no
product-name decision (D-069: T4 appears only as the measurement platform for published speeds).

Rules checked: none touched (no `plans/arch-next/SPEC-saguaro.md` in this worktree; docs-only change, no SPEC
rule ids apply)

## Plan conformance

| # | Plan item | Status |
| --- | --- | --- |
| 1 | `ref/FOLLOWUPS-141.md` "Glimmer docs": name a sensible limit for long thinking | done (91c2b08609; `docs/models/glimmer.md:79-84`) |
| 2 | Read glimmer/nemochonk/MODELS pages against the code; correct wrong, remove obsolete; change no speeds, list unsourced | done (88a125cfd9; unsourced-speed list in `REPORT-glimmer-docs-142.md:57-62`) |
| 3 | Plain sentences for a user, no internal names, no "experimental" | done (verified: no "experimental" in the three pages; added text uses only user-facing config keys) |
| 4 | Run the docs tests in `tools/` | done (rerun below) |
| — | `REPORT-glimmer-docs-142.md` finish: what changed (file:line), tests with counts, what still needs a card | done (10929cfec1) |

## Findings

### Nits

- `docs/models/glimmer.md:68` and `docs/models/nemochonk.md:67` say "two chats at once on each copy".
  Verified only that `tools/glimmer/setup.py:279,291` and `tools/nemochonk/setup.py:328,343` write
  `"parallel": 2` in the single-copy host config; the copies-instantiation path was not checked to confirm
  each copy inherits it. Wording is likely right; confirm or soften to "on the setup's install".
- `docs/models/nemochonk.md:81` "Drafting is on as the setup installs it" holds only when the pack has an
  `mtp` entry (`tools/nemochonk/setup.py:346-348`); all offered Nano packs do (`tools/nemochonk/models.json`),
  so the statement stands as installed, but the conditional is worth keeping in mind if a future pack lacks one.

### Verified against the code

- Thinking guidance (`docs/models/glimmer.md:81-84`): Glimmer has no default limit —
  `tools/maya_quants.py:123,136-138` (`QUANT_THINK_BUDGET` covers only `("glm", "Maya-XS")`; Glimmer gets
  `NO_THINK_BUDGET = 0`); the server only rescues limits of 1024 or fewer (`serve/server.py:1199,8218-8221`).
  16,384 / 8,192 are presented as guidance, not as a measured default, and are listed under "what still needs a
  card" in the report.
- Copies (`docs/models/glimmer.md:64-66`): holder kept unless another copy saves `MARGIN_S` (1.0 s) or more —
  `serve/host_copies.py:15,49,601`.
- Saved conversations (`docs/models/glimmer.md:72-73`, `docs/models/nemochonk.md:69-70`): neither setup writes
  `session_dir`; the host default `keep = 64` (`app/model_host/host_main.cpp:99`) caps in-memory conversations
  when no dir is set (`runtime/conv/src/store.cpp:1233-1236`).
- `logprobs` (`docs/models/glimmer.md:94`): matches `ref/FOLLOWUPS-141.md:117` (accepted, no entries, no error).
- NemoChonk speeds/pictures/files/drafting: MXFP4 22.1, Q2_K 8.0, UD-Q2_K_XL ~0.9 (`ref/FOLLOWUPS-141.md:38,45`);
  `mmproj` held in `tools/nemochonk/models.json:184,193-197`, CPU tower `models/nemochonk/model/nc_spec.hpp:354`,
  hand-added `"mmproj"` mapped at `serve/model_host.py:54-55`; first-screen order Q2_K then MXFP4
  (`tools/nemochonk/models.json:180-183`); `DRAFT = 3` at `tools/nemochonk/setup.py:323,346-348`, host default 0
  (`app/model_host/host_main.cpp:99`). No speed number was changed.
- `docs/MODELS.md:515-517` now agrees with `docs/models/nemochonk.md:17-18` (early 4x T4 figures).

## Tests (rerun, CPU only, one at a time)

- `tools/test_models_doc.py` — 6 tests, OK
- `tools/test_docs_new_engines.py` — 7 tests, OK
- `tools/test_setup_quant_choices.py` — 8 tests, OK

No other `tools/test_*doc*` module references the changed pages, so no further docs test applies. No GPU
tests run (none named; CPU-only plan); the card-dependent confirmations are listed in
`REPORT-glimmer-docs-142.md:64-70`. No CUDA build or HIP syntax check applies: the diff touches no engine or
GPU code.
