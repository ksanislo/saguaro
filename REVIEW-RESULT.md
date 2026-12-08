# REVIEW-RESULT-i4-setup-find-models

VERDICT: FIX-FIRST — the issue's main pain (the 49 GB blocking offer that needed `--models-dir`) is fixed and
tested, but two items should land before merge: **M1** the plan's "before offering **any** download, look where the
existing configs' model paths point" is unmet for the MTP drafter download the issue itself counts (the 51 GB was
49 GB quant **+ 2 GB MTP**, and the report never mentions it), and **M2** the search runs unconditionally and uses
whatever it finds with no size/sha256 check — a truncated or stale copy in a config-named folder is now used
silently where the base behaviour offered the download, a new failure path in exactly the re-setup scenario the
issue describes. Both fixes are small and local to `saguaro.py`.

## Scope

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD`: 3 named-path commits — `c0abb07d2` (`saguaro.py`,
+61, pure additions), `3514219c7` (`tools/test_setup_find_models.py`, +176, new), `429c3bbad`
(`REPORT-i4-setup-find-models.md`, +112, committed separately at the end — the house way; the PLAN is left
uncommitted as the plan's rule requires). No attribution lines (grep over the three messages: none). Working tree
clean. Against `PLAN-i4-setup-find-models.md` (issue #4 comment 7498378448) and the report's claims.

## Findings

### M1 (MEDIUM) — the MTP drafter (and mmproj) downloads are not wired; the issue's own 51 GB includes the MTP

The plan: "Before offering **any** download, look where the existing configs' model paths point ... and say where
it found them." Only the quant's own files are wired (`qwen4_files_step`, saguaro.py:11120-11126). In the same
setup step, two more downloads are still offered into the default model folder with no search:

- the MTP drafter: saguaro.py:11544-11547, `qwen4_download(a, d / e["mtp"]["folder"], ...)` — and the issue's
  quant is exactly the case where this fires: `qwen4_mtp_separate` (saguaro.py:11035-11039) is true for
  ggml-org's Q8_0 ("mtp_in_file": false — the docstring names it), i.e. the tester's Q8_0 + its 2 GB MTP.
- the picture tower (mmproj): saguaro.py:11533-11535 (only for picture models; 35B-A3B has none, so this one is
  latent).

So after this fix the tester's re-setup no longer sees the 49 GB offer but still sees the ~2 GB MTP download
offer (`offer_download` asks, saguaro.py:4625-4627; `need=False` makes declining possible, but the offer — the
complaint — remains, and declining writes a config without the drafter). The report's open questions
(REPORT:80-105) discuss the other model families at length but never mention qwen4's own MTP/mmproj steps, so
the gap is undisclosed. The fix is the same helper already in the tree: the MTP entry's `rel` is
`<model name>/MTP` (`qwen4_entry(m, "mtp")["folder"] == "MTP"`, asserted at tools/test_setup_qwen4.py:884), so
one `find_model_on_disk(config_model_dirs(...), ...)` call before each download covers it — or the report should
state plainly why the MTP half is left offered.

### M2 (MEDIUM) — the search runs unconditionally and trusts what it finds (no size/sha256 check)

saguaro.py:11120-11126 runs the scan **before** `qwen4_download` in every no-`--gguf-dir` setup, including when
the quant's files are already whole in the normal place (`src == d / ent["folder"]`), which the old code used
after `file_incomplete` + sha256 checks (saguaro.py:11085-11097). Two consequences:

1. **A found copy is used with no integrity check at all.** `find_model_on_disk` (saguaro.py:2776-2786) tests
   only `is_file()`; the wiring returns `[found / n ...]` (saguaro.py:11126) with no `file_incomplete` (published
   size, saguaro.py:4161-4169) and no sha256. The adjacent `--gguf-dir` path — the tree's own convention for
   "a folder the user/config names" — fails loudly on an incomplete file (saguaro.py:11112-11117). A partially
   downloaded or stale-quant copy in a config-named folder (an interrupted download is common in exactly this
   re-setup scenario) is now reported "already on disk - used from <folder> (no download)" (saguaro.py:11125) and
   only fails later at engine load, where the base behaviour offered the download. The report discloses the
   partial-file half (REPORT:99-102, open question 3) but defers it as a follow-up; the base-comparison half is
   not mentioned.
2. **Shadowing.** Because the resolved models folder is excluded (saguaro.py:2749-2759) but any other config-
   named root is not, a second copy elsewhere can win over a whole, sha256-checked copy in the default folder.
   Which copy *should* win is arguable, but silently preferring an unverified one is not.

The plan's own wording ("**before offering any download**, look where ...") implies the scan should run only when
the download would actually be offered — i.e. gated on the `src` copy being missing/incomplete — and the found
files should pass `file_incomplete` (matching the `--gguf-dir` path) before being used. Both are a few lines in
`qwen4_files_step` / `find_model_on_disk`.

### L1 (LOW) — test gaps for the two items above

The new module (tools/test_setup_find_models.py) covers the helpers well and the issue's own case end to end
(13 OK, re-run here), but there is no test for: the MTP download path (unwired, M1); a partial file in a
config-named folder (M2); or the "already whole in the default folder" interaction (M2). When M1/M2 are fixed,
each wants one case in the same module.

## Checkpoints that pass (re-verified)

- **Helpers' correctness.** `config_model_dirs` (saguaro.py:2734-2773) reads **every** config, not just the
  setup's `prev` — a real improvement over `models_folder`, which reads only `prev`'s installer
  (saguaro.py:2717-2731) and misses the family-switch / non-most-recent-config case (the report's claim,
  REPORT:34-36, checks out). It collects `installer.models_dir`, `data_dir`'s `models/`, `files_dir` /
  `model_dir` / `gguf_dir`, the `gguf` file's folder, then every data folder's `models/` beside the project
  (tools/data_folders.py:34-38 — the earlier `Saguaro-data` / `Maya-data` defaults), existing dirs only,
  deduplicated by resolved key, the resolved `models` itself left out (saguaro.py:2749-2759). Every config
  writer records `models_dir` alongside `model_dir` (saguaro.py:5507, 8813, 9166, 9725, 11432), so the
  model-folder-root miss I probed for does not arise in practice. `find_model_on_disk` (saguaro.py:2776-2786)
  tries each root as a models folder (`root/rel`) and as the direct folder, and requires **all** of `names`.
  The wiring's `rel` is right: `<model name>/<quant folder>` with the empty-folder guard (saguaro.py:11122),
  and `d = models / e["name"]` at both call sites (saguaro.py:11521, 11782's caller) makes `d.parent` the
  resolved models folder. The found folder is said (saguaro.py:11125) — the plan's "say where it found them".
- **Feature-OFF / not-found behaviour.** The `saguaro.py` diff is pure additions (+61, -0): when nothing is
  found, `qwen4_download` is called with the identical arguments (saguaro.py:11127), and the `--gguf-dir`
  branch (saguaro.py:11107-11119) is untouched. The scan is read-only and prints nothing, so no stdout change
  on the not-found path. (The found path's behaviour is M2 above.)
- **Locks / threads / stdout.** No locks involved; the setup is single-threaded; the one new `ok()` line goes
  out before the download offer. No interleaving concern.
- **Generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched (the diff is
  `saguaro.py` + the new test module + the REPORT only), so the source+generator rule is not engaged.
- **Commits.** Named paths, one file each (verified with `git show --name-only`); no attribution lines; the
  REPORT committed separately per the house way (precedent 8e51df2ef, 1f07793fc), the PLAN uncommitted.
- **No secrets; no out-of-repo paths in the code under review.** At runtime the scan stats config-named
  directories outside the repo — that is the feature (the tester's `/opt/models/saguaro`), by design. My test
  runs stayed inside the worktree (below).
- **The report's scope decision** (REPORT:82-94: only `qwen4_files_step` wired; other families' tests would
  read sibling data folders without patching `ROOT`) is sound and honestly stated; the plan's concrete case is
  Qwen4, so the scope itself is defensible — the MTP half of qwen4's own step (M1) is what the omission
  misses.

## Tests run here (CPU-only, one at a time, TMPDIR inside the worktree)

Interpreter `/opt/llm/saguaro/.venv/bin/python`, `TMPDIR=scratch/tmp` so every temp dir stayed in the worktree:

| module | result |
| --- | --- |
| `tools.test_setup_find_models` (the new module) | **13 OK** — matches the report |
| `tools.test_setup_qwen4` (regression, `qwen4_files_step` edited) | **106 OK** — matches the report |
| `tools.test_setup_data_folder` (regression, the data-folder rule) | **14 OK** — matches the report |

Plus `python -m py_compile saguaro.py` — clean. I verified by reading the code that `test_setup_qwen4` never
reaches the new scan with the real `ROOT` (its two `qwen4_files_step` calls pass `--gguf-dir`,
tools/test_setup_qwen4.py:893/898, and the third mocks the function, :1208), so no sibling-data-folder probe
left the worktree during the regression run. The tests do exercise the change: the new module's
`Qwen4UsesModelsOutsideDefault` runs the issue's own case through `qwen4_files_step` and asserts `qwen4_download`
is never reached and the folder is said (tools/test_setup_find_models.py:151-164).

## GPU tests for the manager

None owed: the change is CPU-only setup / path logic — no GPU code, engine, or card script was touched, built or
run, and none of the three modules needs a card. The optional end-to-end the report suggests (REPORT:110-112) is
worth running on the tester's shape if wanted: a Qwen4 Q8_0 re-setup with the model outside `saguaro-data/models`
and recorded in a config — after M1/M2 land, confirm the quant **and** the MTP drafter are both found and said,
with no download offered and no truncated file used.

## Reviewer run

Read-only in-worktree; relative paths only (plus the allowed venv python); no `cd`, no `git stash`, no
`pkill -f`/`pgrep -f`, no sub-agents; no GPU binary, engine, or `nvidia-smi` load; no network; scratch under
`scratch/` only; nothing edited or committed except this file (force-added past the shared exclude that names
`REVIEW-RESULT.md`, the house way), named-path commit, no attribution lines.