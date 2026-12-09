# REPORT — arch14-d-handshake

Task: carry out `PLAN-arch14-d-handshake.md` — the 1.4 phase 1 design (engine/server version handshake +
on-disk format versions, merged from the arch14-handshake and arch14-ondisk-formats inventories) as
`docs/design/arch14/D-handshake.md`. DESIGN ONLY: no code changed, nothing built, nothing run on a GPU.

## What changed

- **Added `docs/design/arch14/D-handshake.md`** (406 lines), the design itself. It merges the two inventories
  into one contract covering PLAN-DRAFT items 1.5 and 3.1's format half:
  - **Part A — the handshake:** two-stage transport (a `--handshake` argv call that prints one JSON line
    before any GPU is touched, extending the existing `--version`/`--families` pattern at
    `engines/qfn/src/program/generate.cpp:3091-3100`, plus an additive pipe stage where `READY`/`INFO` are
    checked against the declaration); the `saguaro-handshake/1` schema (version, per-protocol versions,
    min/max bounds, capabilities, INFO keys, argv flags, families, env vars, channel groups, on-disk profile
    versions); the server decision matrix (typed refusals vs declared degrades, legacy mode for old binaries);
    generalizing the `engine_component.py` manifest to every engine and shrinking MAYA-BUILD.json; protocol
    versions with four `schemas/*.json` and a CPU-only C++↔JSON drift gate; the declared env channel
    (one `child_env`); the path/name conventions retired; and the old↔new rollout matrix with the
    one-release legacy window (the C122 precedent, committed as the OQ-8/window-rule decision).
  - **Part B — on-disk format versions + migration hooks:** the `EXPF` header (magic+ver+nl+ne+flags) for the
    three raw expert-profile formats with a size-only legacy read and read-old-write-next-save migration,
    shipping before any rename of `expert-profile.bin`; parsed version keys for the pack text indexes
    (`format_version` for the `key value` files, a parsed first line for the fixed-record ones, replacing
    `native_experts.txt`'s comment-line version); one session-identity schema on LING's `LRP2` template with
    a dual-read window; the tuning-magic unification (`SAGUARO_HIPBLASLT_TUNING_V1` + dual-read of the two
    old magics); schema keys for every unversioned server JSON; and the migration-hook mechanism + registry
    with the read-old/write-new/one-window/`*.migrated` house pattern.
  - **C.** Implementation plan (8 steps, C1–C8, rough agent-hours mapped to PLAN-DRAFT 1.5 + 3.1).
    **D.** Test plan (7 CPU-only test groups; the GPU list below). **E.** 7 open questions carried from the
    inventories.
- No other file touched. `serve/qfn_engine.py`, engine sources, build files: untouched (design only).
- `scratch/` holds the extracted reference docs (`PLAN-DRAFT.md`, `handshake-inventory.md`,
  `ondisk-formats-inventory.md`, `SUMMARY.md`) — untracked, not committed.

## Sources read

- `PLAN-arch14-d-handshake.md` (the plan).
- `docs/design/arch14/PLAN-DRAFT.md` from `saguaro/q1-arch14-plan-draft` (phase 1 item 1.5, phase 3 item
  3.1, risks, OQ list).
- `docs/design/arch14/handshake.md` from `saguaro/q1-arch14-handshake` (the handshake inventory).
- `docs/design/arch14/ondisk-formats.md` from `saguaro/q1-arch14-ondisk-formats` (the on-disk inventory).
- `docs/design/arch14/SUMMARY.md` from `saguaro/q1-arch14-summary` (G1–G5, C5 rows for cross-checks).
- `ref/` present (glm.py, ling.py, load.py, upstream-llama.cpp/): per both inventories it holds parity
  reference code and the GGUF loader and touches nothing about discovery, versioning or the wire protocol —
  re-verified by inspection, not designed around; noted in the doc's header.
- Spot-checked the design's key anchors against this checkout (base `ec20e9978`, same as the inventories'):
  `generate.cpp:3091-3100` (`--version`/`--families` pre-GPU), `serve/server.py:27-40` (`engine_kind`
  name-sniffing), `engine_component.py:1-37` (manifest schema 2 + typed refusals), `ling_restore.hpp:170-185`
  (LRP2 56-byte header), `generate.cpp:14146` (`engine=STRATA_VERSION` INFO line), `session_log.cpp:390-400`
  (header/version write). All confirmed at the cited lines.

## Files

- `docs/design/arch14/D-handshake.md` — added (commit `a6f3c4f6d`).
- `REPORT-arch14-d-handshake.md` — this file (committed after, per the task instruction; the plan's own
  "never commit REPORT/PLAN files" note is overridden by the task wrapper, matching the precedent on the
  sibling arch14 branches where the REPORT was committed on the task branch).

## Tests run

- None. Design-only task: the plan says "No builds, no GPU runs", and there is no code to test. The design
  doc's section D lists the CPU-only test groups the implementation must add (handshake stub matrix, schema
  drift gate, profile round-trips, index version parsing, tuning dual-read, JSON schema validation, identity
  dual-read) and the GPU tests for the manager.

## GPU tests left to the manager (never run here)

1. The handshake end-to-end on a card box: every engine binary started through `serve/`, old server ↔ new
   engine and new server ↔ old engine both degrading as declared.
2. Session/slot restore across the upgrade on a card box (current release writes, 1.4 build resumes, and the
   reverse where the format allows).
3. Pack reading on cards after the index-version work: a `.strata` pack, a native-expert pack, DS4/HY4
   `engram.bin`, the shipped expert profiles (old size-only and new `EXPF` header).
4. The tuning-table dual-read on a card box with an existing `tools/hip/*.txt` table (old magic).
5. The legacy-mode note path on a real old binary next to a new server.

## Open questions

Carried in the doc's section E (and unchanged from the inventories where noted):

1. `data/expert-profile-qwen4.bin` referenced (`saguaro.py:789`) but not in the repo — generated or dead?
2. The two engram formats (`DSE1` vs `HYE1`) — converge or declare both?
3. Session identity: declared in the handshake as well as written to files (this design's choice) or
   file-internal only?
4. `.strata` container vs strata-pack — converge or keep two declared containers?
5. Which engines set `SAGUARO_GLM_SLOT_KEEP=1` on a stock install (one grep before the folder layout changes)?
6. `min_server`/`max_server` bounds: refuse or warn on a newer server (this design says refuse)?
7. `--handshake` JSON-only (this design's choice) vs a human-readable mode?

Plus the inherited ones the design depends on but does not decide: PLAN-DRAFT OQ-1 (namespace name), OQ-7
(the wire release-window rule — this design commits to the one-release C122 precedent, Ken can override),
OQ-2 (MSVC), OQ-3 (ggml-cpu scope).

## Commits

- `a6f3c4f6d` — `docs/design/arch14/D-handshake.md` (the design; named path, no attribution lines).
- the commit right after the one above — this REPORT.

Branch: `saguaro/q1-arch14-d-handshake`, base `saguaro/dev` @ `ec20e9978`. Nothing else on the branch; no
pushes, no merges.