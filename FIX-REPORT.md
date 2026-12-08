# FIX-REPORT-i4-setup-find-models

Fixes for `REVIEW-RESULT.md` (VERDICT: FIX-FIRST). The review's two MEDIUM findings (M1, M2) and its LOW test-gap
finding (L1) are all addressed; nothing in the review is left unfixed. Base `ec20e9978`, branch
`saguaro/q1-i4-setup-find-models`. CPU-only setup / path logic: no GPU code, engine or card script was touched,
built or run.

## M1 — the MTP drafter / picture tower / DMTP drafter downloads were not wired into the search

**Finding.** The plan says look where the configs point before offering **any** download, but only the quant's own
files were wired. The issue's own 51 GB is the Q8_0 quant (49 GB) **plus its 2 GB MTP drafter**
(`qwen4_mtp_separate` is true for ggml-org's Q8_0, whose model file carries no MTP block), so a re-setup that had
the model outside the default folder still saw the ~2 GB MTP download offer; the picture tower (mmproj) was latent
the same way for picture models.

**Changed.**
- New helper `qwen4_part_files(a, d, ent, what)` in `saguaro.py`, beside `qwen4_download`: before offering, it looks
  in `config_model_dirs(d.parent)` for the part's files (`rel` = `<model name>/<its folder>`, the MTP entry's folder
  being `MTP`) and uses them in place, saying where, only while they are whole; otherwise `qwen4_download` offers the
  download into the part's folder exactly as before.
- `set_up_qwen4`'s picture-tower, MTP-drafter and DMTP-drafter downloads now go through it. DMTP is beyond the
  review's explicit M1 list, but it is the same "any download" gap in the same step and the helper covers it for
  free; the opt-in `--draft dmtp` path is unchanged in every other respect.

**Why not the Mac picture tower (`qwen4_mac_pictures`).** Left as it was, deliberately. Its setup tests do not patch
`maya.ROOT`, so a search there would read the sibling data folders outside the worktree during the run — the exact
problem the report's open question 1 raises, and against this task's ground rules. The Mac path also has no separate
MTP download to wire: it drafts with `--mtp <shard 1>` (the in-file block) and sets `draft=False` when
`qwen4_mtp_separate`, so the MTP half M1 is about does not arise there.

## M2 — the search ran unconditionally and trusted what it found

**Finding.** The scan ran before `qwen4_download` in every no-`--gguf-dir` setup — including when the quant's files
were already whole in the default folder — and a found copy was used with no integrity check. A truncated or stale
copy in a config-named folder (an interrupted download is common in exactly this re-setup scenario) was silently
reported "already on disk - no download" and only failed later at engine load, where the base behaviour offered the
download; and a second copy elsewhere could shadow a whole, sha256-checked copy in the default folder.

**Changed.**
- `find_model_on_disk` gains an optional `whole` predicate: a folder whose files are not all whole is skipped, so a
  truncated copy is neither used nor allowed to shadow a whole one, and the search moves on to the next root.
- `qwen4_files_step` now runs the scan **only** when this setup's own copy (`src`) is missing/incomplete — i.e. only
  when `qwen4_download` would actually offer the download — and takes a found folder only while its files pass
  `file_incomplete` (the published size, the same check the adjacent `--gguf-dir` path and `qwen4_download` use).

**Effect.** A whole copy in the default folder is never shadowed (the scan is skipped, `qwen4_download` uses and
sha256-checks it); a truncated config-named copy falls through to the download offer, as before the feature — so the
new failure path the review flags is gone. The `--gguf-dir` branch and the not-found path are untouched.

**Not changed (why): sha256 on found files.** The review's fix is `file_incomplete` (published size), matching the
`--gguf-dir` convention, which also does not sha256 an in-place folder; hashing a 49 GB found copy would read it
whole. `qwen4_download` still sha256-checks everything it downloads.

## L1 — test gaps for the two items above

**Changed** (`tools/test_setup_find_models.py`, 13 -> 19 OK, +6 cases, all temp dirs, no GPU, no network):
- `find_model_on_disk` with `whole`: a folder whose files are present but truncated is skipped for the next root, and
  not taken when it is the only root.
- `qwen4_files_step`: a truncated copy in a config-named folder is not used (the download is offered, as before); a
  whole copy in the default folder is used and a copy a config names elsewhere never shadows it.
- `qwen4_part_files` (M1): the MTP drafter's files are found where a config points and used in place, saying where,
  with no download offered; not found, `qwen4_download` is offered into the MTP folder under the model folder; a
  truncated MTP copy is not used.
- The existing end-to-end "found in a config folder" case now lays the files down at their published size (whole),
  since the search only takes a whole copy; `make_model_files` grows an optional `sizes` (name -> published bytes,
  sparse) for this, and stays 1-byte (a truncated copy) when `sizes` is not given.

## Commits (named paths, one file each, no attribution lines)

- `dc3d5605c` — `saguaro.py` (M2: `whole` predicate + the gated / integrity-checked scan).
- `63c1cdefa` — `saguaro.py` (M1: `qwen4_part_files` + the picture-tower / MTP / DMTP wiring).
- `6b5a68877` — `tools/test_setup_find_models.py` (L1 + the M1/M2 cases).
- this report, force-added past the shared exclude that names `FIX-REPORT.md` (the house way, as with
  `REVIEW-RESULT.md`).

## Tests run (CPU-only, one at a time, `TMPDIR=scratch/tmp`; interpreter `/opt/llm/saguaro/.venv/bin/python`)

| module | result |
| --- | --- |
| `tools.test_setup_find_models` (the changed module) | **19 OK** (was 13; +6) |
| `tools.test_setup_qwen4` (regression — `qwen4_files_step` / `set_up_qwen4` edited) | **106 OK** (matches the review) |
| `tools.test_setup_data_folder` (regression — the data-folder rule the search leans on) | **14 OK** (matches the review) |

Plus `python -m py_compile` clean on `saguaro.py` and the test module. The two regression counts match the review's,
so nothing regressed. (The qwen4 module's `qwen4_files_step` calls pass `--gguf-dir` or mock the function, and the
Mac tests mock `qwen4_download` / `qwen4_files_step`, so no test reaches the new scan with the real `ROOT` — the
runs stayed inside the worktree.)

## GPU tests for the manager

None owed: the changes are CPU-only setup / path logic — no GPU code, engine or card script was touched, built or
run, and none of the three modules needs a card. The optional end-to-end the review suggests: a Qwen4 Q8_0 re-setup
with the model outside `saguaro-data/models` and recorded in a config — after M1/M2, confirm the quant **and** the
MTP drafter are both found and said, with no download offered and no truncated file used.

## Ground rules kept

Relative paths in every command; stayed inside the worktree (temp dirs under `scratch/tmp` via `TMPDIR`); no `cd`,
`git stash`, `pkill -f` / `pgrep -f`; no sub-agents; no GPU binary, engine or `nvidia-smi` load; no network; ran only
the three test modules the review/plan name, one at a time; named-path commits with no attribution lines;
`serve/qfn_engine.py` and `engines/qfn/serve/server.py` untouched, so the generated-file rule is not engaged.