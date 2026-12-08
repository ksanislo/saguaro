# REVIEW-RESULT-i4-setup-find-models

VERDICT: MERGE-WITH-NITS — this is the re-review after the previous cycle's FIX-FIRST (this file, commit
`443b1bb96`): both MEDIUM findings (M1 the MTP/mmproj/DMTP download offers were not wired into the search, M2 the
scan ran unconditionally and trusted what it found) and the LOW test gap (L1) are all fixed, re-verified below
against the code and by running the plan-named modules (19 / 106 / 14 OK, matching the FIX-REPORT exactly). What
remains are three cosmetic/documented items (N1-N3), none blocking.

## Scope

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` at HEAD `710032b43`: 5 named-path code/test commits —
`c0abb07d2` (`saguaro.py` +61), `3514219c7` (`tools/test_setup_find_models.py` +176, new), then the fix cycle
`dc3d5605c` (`saguaro.py`, M2), `63c1cdefa` (`saguaro.py`, M1), `6b5a68877` (`tools/test_setup_find_models.py`,
the new test cases) — plus the report files (`REPORT-...` `429c3bbad`, the previous `REVIEW-RESULT.md`
`443b1bb96`, `FIX-REPORT.md` `710032b43`; the PLAN stays uncommitted, per the plan's rule). Each commit touches
only its named path; no attribution lines (grep over all messages: none); working tree clean. Against
`PLAN-i4-setup-find-models.md`, `REPORT-i4-setup-find-models.md` and `FIX-REPORT.md`.

## The previous findings, re-verified

**M1 (was: only the quant's own files were wired; the issue's own 51 GB counts the 2 GB MTP drafter) — FIXED.**
`qwen4_part_files` (`saguaro.py:11103-11118`) now sits beside `qwen4_download` and is wired into all three part
offers in `set_up_qwen4`: the picture tower (`saguaro.py:11559`), the MTP drafter (`:11570`) and the DMTP drafter
(`:11575`). Checked against the old direct calls, the not-found path is byte-identical in destination and
arguments: the catalog (`tools/qwen4/models.json`) gives mmproj `folder=''` → `dl = d` (old:
`qwen4_download(a, d, ...)`, `:11559`'s predecessor), mtp `folder='MTP'` → `dl = d / "MTP"` (old:
`d / e["mtp"]["folder"]`), dmtp `folder='DMTP'` → `d / "DMTP"` (old: `d / e["dmtp"]["folder"]`), and
`qwen4_download(..., need=False)` is kept for all three (`:11118`; the old calls all passed `need=False`).
`dmtp = got[0].parent` (`:11576`) is still the folder holding `config.json` + `model.safetensors` whether the
files were downloaded or found, so `--draft-model` (`:11379`) gets the same kind of value. The scan runs only
while the part's own copy is missing/incomplete (`:11111` — exactly when `qwen4_download` would offer, `:11091`),
and a found copy is taken only whole (`:11114`). The issue's own case is now covered end to end: a Q8_0 re-setup
with the model outside the default folder finds the quant **and** the MTP drafter where the configs point, says
where, and offers no download.

**M2 (was: the scan ran unconditionally and used whatever it found; a truncated copy became a new silent failure
path and could shadow a whole default-folder copy) — FIXED.** `qwen4_files_step` now gates the scan on
`any(file_incomplete(ent, src / n) ...)` (`saguaro.py:11145`): a whole copy in this setup's own folder skips the
scan entirely and goes to `qwen4_download`, which uses and sha256-checks it (`:11091-11099`) — so nothing
elsewhere can shadow it. A found folder must pass `whole=lambda p: file_incomplete(ent, p) is None`
(`:11148`), the published-size convention the adjacent `--gguf-dir` path uses (`:4164-4172`, `:11133-11140`), and
`find_model_on_disk`'s new `whole` parameter (`:2776-2788`) skips a truncated folder and moves to the next root,
so a partial copy is neither used nor allowed to shadow. The `--gguf-dir` branch and the not-found fall-through
(`got = qwen4_download(a, src, ent, ...)` at `:11152`, unchanged from the base's `:11066`) are untouched. The
residual — a found copy is size-checked but not sha256-checked — is disclosed in the FIX-REPORT ("Not changed
(why)"), matches the `--gguf-dir` convention (which also does not hash an in-place folder), and was what the
previous review asked for (`file_incomplete`); hashing a 49 GB found copy was a considered refusal. Accepted.

**L1 (was: no test for either interaction) — FIXED.** `tools/test_setup_find_models.py` grows 13 → 19 cases
(+6, `6b5a68877`), all temp dirs, no GPU, no network, and they really exercise the fixes: `find_model_on_disk`
with `whole` skips a truncated root and takes the next (`test_a_truncated_folder_is_skipped_when_whole_is_asked`);
`qwen4_files_step` offers the download on a truncated config-named copy
(`test_a_truncated_copy_in_a_config_folder_is_not_used`, asserting `qwen4_download` is called) and never shadows a
whole default copy (`test_a_whole_copy_in_a_config_folder_does_not_shadow_a_whole_default_one`, asserting the
call's folder argument is the default `src`); `qwen4_part_files` finds the MTP files where a config points with
`qwen4_download` mocked to raise (so "no download offered" is a hard assertion), offers into `d / "MTP"` when not
found (asserting the destination), and skips a truncated MTP copy. The end-to-end "found" case now lays files at
their published size (`make_model_files`'s `sizes`, sparse), matching the whole-only rule.

## Findings (this cycle)

None at MEDIUM or above. Nits:

- **N1 (LOW, documented deferral — sound).** The Mac picture tower (`qwen4_mac_pictures`, `saguaro.py:11598`)
  still offers its `mmproj` download with no search, so the plan's "before offering **any** download" is met on
  the Linux/Windows path the issue describes but not on Metal. The FIX-REPORT leaves it deliberately, and the
  reason checks out: the Mac tests (`tools/test_setup_qwen4.py:1207-1208`) mock `qwen4_download` /
  `qwen4_files_step` and never patch `maya.ROOT`, so wiring the scan there would have `config_model_dirs` /
  `DF.existing(ROOT)` read the real project's sibling data folders — outside the worktree — during those runs.
  The Mac path also has no separate MTP download to wire: `draft` is false when `qwen4_mtp_separate`
  (`saguaro.py:11647-11648`, `:11676`) and it drafts from the in-file block. Out of the issue's scope (2x P40,
  Linux); fine as the documented follow-up.
- **N2 (LOW, documented).** Found copies are checked by published size, not sha256 (`saguaro.py:11114`,
  `:11148`) — a same-size-different-content copy would pass, the same residual risk the pre-existing
  `--gguf-dir` path carries (`:11133-11140` does not hash either). `qwen4_download` still sha256-checks
  everything it downloads (`:11096-11099`). Disclosed in the FIX-REPORT; accepted, as under M2 above.
- **N3 (cosmetic).** `tools/test_setup_find_models.py` has no trailing newline (its last line is
  `unittest.main()` with no `\n`). Purely cosmetic; no lint in the repo pins it.

Observation (not a finding, scope as previously accepted): the other families' download paths (GLM's
`model_step`, ds4 / ernie / MiniMax / QFN / Hy4 / Ik2 / Ling) are still unwired — the original report's open
question 1 — while the helpers are general and ready for them. The issue's concrete case is Qwen4 and that is
what is wired and tested.

## Checkpoints that pass, re-verified at this HEAD

- The helpers read **every** config (`configs()`, `saguaro.py:962-966` — both the `saguaro-` and the older
  `maya-` families), not just the setup's `prev`, an improvement over `models_folder` (`:2717-2731`); the
  resolved models folder is excluded by resolved key and the list is deduped (`config_model_dirs`,
  `:2734-2773`), existing directories only, and the earlier default data folders' `models/`
  (`DF.existing`, `tools/data_folders.py:34-38`) are appended in order.
- `rel` is `<model folder>/<part folder>` at both wiring sites (`:11112`, `:11146`) with the empty-folder guard,
  and each root is tried as a models folder and as the folder holding the files directly (`:2783-2788`).
- The scan is read-only and silent: the only new stdout is the `ok("...: already on disk - used from <folder>
  (no download)")` line when something is found (`:11116`, `:11150`) — the plan's "say where it found them".
  No locks, no threads, no interleaving concern (setup is single-threaded; `ok` prints whole lines).
- Behaviour with the feature effectively off is unchanged: `--gguf-dir` given → the pre-existing branch returns
  or fails before the scan (`:11128-11140`); a whole copy in the default folder → the scan is skipped and
  `qwen4_download` runs with identical arguments; nothing found → `qwen4_download(a, src, ent, ...)` at `:11152`
  and `qwen4_download(a, dl, ent, what, need=False)` at `:11118`, byte-identical to the base's calls.
- No test reaches the new scan with the real `ROOT`: `tools/test_setup_qwen4.py`'s direct `qwen4_files_step`
  calls pass `--gguf-dir` (`:893`, `:898` — that branch never scans), its Mac tests mock `qwen4_files_step` /
  `qwen4_download` (`:1207-1208`), and the new module patches `maya.ROOT` to a temp dir
  (`tools/test_setup_find_models.py`, `FindModelsBase.setUp`), so `config_model_dirs` / `DF.existing` read only
  the temp tree.
- `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched (the diff's stat shows only `saguaro.py`,
  `tools/test_setup_find_models.py` and the report files), so the generated-file rule is not engaged.
- No secrets; the runtime out-of-repo reads are the feature by design (folders the configs name).
- CI picks the new module up: `.github/workflows/tests.yml:109` runs `unittest discover -s tools -p "test_*.py"`.

## Tests run here (CPU-only, one at a time, `TMPDIR=scratch/tmp`, `/opt/llm/saguaro/.venv/bin/python`)

| module | result |
| --- | --- |
| `python -m py_compile saguaro.py tools/test_setup_find_models.py` | clean |
| `tools.test_setup_find_models` (the changed module) | **19 OK** (matches the FIX-REPORT) |
| `tools.test_setup_qwen4` (regression — `qwen4_files_step` / `set_up_qwen4` edited) | **106 OK** (matches) |
| `tools.test_setup_data_folder` (regression — the data-folder rule the search leans on) | **14 OK** (matches) |

## GPU tests for the manager

None owed: the whole change is CPU-only setup / path logic — no GPU code, engine or card script was touched,
built or run, and none of the three modules needs a card. The optional end-to-end the FIX-REPORT suggests: a
Qwen4 Q8_0 re-setup with the model outside `saguaro-data/models` and recorded in a config — after M1/M2, confirm
the quant **and** the MTP drafter are both found and said, no download offered, and no truncated file used.

## Reviewer run

Read-only in the worktree: relative paths only, no `cd`, no `git stash`, no `pkill -f` / `pgrep -f`, no
sub-agents, no GPU binary / engine / `nvidia-smi` load, no network; temp files and test output under
`scratch/` only (`TMPDIR=scratch/tmp`); ran only the three test modules the plan/report name, one at a time;
this file is the only one written or committed (force-add not needed — it is tracked; the previous cycle's
exclude note no longer applies at this HEAD), nothing else edited, no attribution lines.