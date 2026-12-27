# Review — hunt-setup-143 (diff f637beddfd..HEAD)

VERDICT: MERGE-WITH-NITS

Rules checked: none touched (SPEC-saguaro.md is not present in this worktree; D-069 and the VER-6 lint format from REVIEW-BRIEF.md / tools/review_lint.py were checked instead — no card-product-name decision was introduced).

## Plan conformance

The plan (PLAN-hunt-setup-143.md) has no numbered items; it is prose. Its binding requirements, mapped:

| Plan requirement | Status |
|---|---|
| Read `git diff v1.4.2...HEAD -- saguaro.sh setup.py saguaro.py tools/ families/` and the code around each change | done — REPORT-hunt-setup-143.md:3, scope 32 files |
| Hunt the named fault classes (half-done update, old configs, plan fit, hidden/added cards, no space/network, blank paths, non-numeric answers) | done — REPORT-hunt-setup-143.md:5–32 |
| A finding counts only with a failing test/script run by the coder; reading-only findings in a second, unproven list | done — 3 proved with tests (REPORT:5–23), 6 unproven listed separately (REPORT:25–32) |
| Fix what was proved when small and certain, one commit each with its test | done — 3c5d7f5931, 56a89828cb, eb002222c6 (+ follow-ups f51b559eba, 9c8244315f) |
| At most the ten worst, worst first, user-visible effect, file:line, how to show it, new in 1.4.3 or older, fixed or open | done — REPORT-hunt-setup-143.md:5–23 (3 findings, all fixed) |
| Push the branch | satisfied by local commits — pushing is the manager's job (REVIEW-BRIEF.md:15–17) |

No required item is missing or deferred. No test was weakened or changed from answered to refused.

## Findings

No correctness bugs found in the diff. The three fixes are correct and match the pre-existing patterns:

- `saguaro.py:4400` (`refresh_vision`): the `vision_exe` branch uses the same basename guard as `do_update`, picks `GLIMMER_VISION_SRC`/`GLIMMER_VSTAMP`, and passes `qfn=kind != "glm"` — i.e. backend-checked for Glimmer, as `glimmer_vision_reader` already does at `saguaro.py:12761` and as `compile_vision_glimmer` records at `saguaro.py:12748–12750`. The HIP `pc["rocm"]` fill at `saguaro.py:4431–4434` covers Glimmer's Windows `hip_toolchain` call.
- `saguaro.py:5522–5533` (`do_update`): Glimmer's stamp now goes into `reader_records`, so a failed vision rebuild restores it via the existing `put_files_back`/`restore_reader_prev` path (`saguaro.py:5604–5605`).
- `saguaro.py:12702–12744` (`compile_vision_glimmer`): `migrate_reader_folder`/`finish_reader_migration` wrap the configure/build exactly as `compile_vision` (`saguaro.py:6797–6852`) and `compile_vision_qfn` (`saguaro.py:12584–12627`) do; `cmake_steps` failure and `BaseException` both restore the old folder, success deletes `.prev`. The `pick_cmake() is None` early return correctly precedes the migration.
- `tools/qfn/speed.py:39–41`: the `--batch=N` form is dropped, leaving only the pinned `--batch 1` at `tools/qfn/speed.py:44`.

Feature-off behaviour is unchanged: every new branch is gated on a `vision_exe` naming `vision-glimmer`, a `--batch=` flag, or a non-Ninja build folder. No locks, threads, or stdout interleaving are touched. No generated file (`serve/qfn_engine.py`) was changed. No secrets and no paths outside the repo appear in the diff. `tools/test_cfg7_completeness.py:462` correctly pins the new `vision_exe` read in `saguaro.py`'s table.

Nits (neither blocks merge):

1. `saguaro.py:4411` — in `refresh_vision`, a `vision` dict whose exe is named `vision-glimmer` would be routed to `compile_vision` (kind `"glm"`), whereas `do_update` at `saguaro.py:5532` routes it to `GLIMMER_VSTAMP`. No shipped config writes a `vision` dict for Glimmer (only top-level `vision_exe` + `mmproj`, `tools/glimmer/setup.py:303–308`), so this is an unreachable inconsistency, not a bug on shipped configs.
2. The new `compile_vision_glimmer` tests (`tools/test_update_cli.py:1493–1524`) exercise only the CUDA path with faked `cmake_steps`; the HIP branch's migration is covered by the shared helpers, but not directly tested.

## Verification run by the reviewer (CPU only, `/opt/llm/saguaro/.venv/bin/python`, one module at a time)

- `tools.test_update_cli` — 88 OK (includes the new `VisionRefresh` Glimmer test and both `VisionReaderFolderMigrates` Glimmer tests).
- `tools.test_speed_kl_fake_engine` — 7 OK (includes the new `--batch=N` test).
- `tools.test_cfg7_completeness` — 15 OK.
- `tools.test_setup_glimmer` + `tools.glimmer.test_setup_pictures` — 43 OK.

No CUDA or HIP check was run, and none is owed for this diff: it changes no `.cu`/`.cpp`/`.hpp`/`.hip` file — `tools/glimmer/vision/glimmer_vision.cpp` is host-only (no HIP/CUDA part) and unchanged in this range; the diff only wraps the existing `compile_vision_glimmer` configure call in the shared migration helpers. The GPU/card steps the coder lists as owed (real `--update` rebuild of `vision-glimmer`, non-Ninja migration on CUDA and HIP hosts, `speed.py` sweep against a real engine) remain for the manager.
