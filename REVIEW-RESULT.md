**FIX-FIRST** (manager) - merge conflicts with today's dev, see MERGE-RESULT.md; otherwise MERGE (review round 4 below).

# Code review - U84a upstream intake v1.1.79..v1.1.84 (diff ab28e4d4a..30fe793b0, round 4)

**MERGE**

Both round-3 findings are fixed and verified against the live tree, and the delta since round 3
(`6b23ee277..HEAD`) is exactly one test file restored to dev plus the two report documents - zero src/
include/serve lines, so round 3's sm_75 build gate (`scratch/review3-build.log`: rc=0, the edited TUs
recompiled, all four engines relinked) and every earlier verification (OFF paths, locks/threads and the
DP-line stdout protocol, the kept-ours zero diffs, the rename pass, the qfn generator rule) carry over
unchanged. The plan's four modules, re-run one at a time on this HEAD, match the baseline exactly:
183 OK / 80 OK / 29 with only the pre-existing template error / 13 OK. Nothing left blocks the merge.

## Verified fixed (round 3)

1. **Blocker - `tools/test_setup_vswhere.py`'s `ToolsetChoice`.** `git diff ab28e4d4a..HEAD -- tools/test_setup_vswhere.py`
   is empty (file back to dev, the parent's `VswhereDiscovery` is the only TestCase, `py_compile` clean), no
   `ToolsetChoice` reference remains anywhere in `tools/`, and `setup.py` is zero-diff vs dev with still zero hits
   for `msvc_toolsets` / `vcvars_args` / `BAD_MSVC_CUDA` - the AttributeError source under CI's
   `unittest discover -s tools` (`.github/workflows/tests.yml:65`) is gone. Recorded as required: `482ea7d2b` (#992)
   now sits in REPORT-u84a-merge.md:116-122 beside the `4421340ec`/`57afec8b4` maya.py setup deferrals as U84b's
   one decision (helpers + `find_vcvars` call site together or not at all), and the Tests section names the hunk
   with the round-2 pair it joins (`REPORT-u84a-merge.md:198-202`). The bring-forward alternative was rejected
   against the plan's kept-ours setup - consistent with the deferral made twice before; accepted.
2. **Nit - the unlisted comment knob.** The exception sentence (FIX-REPORT.md:47-50, "Not done" list) now names
   `MAYA_GLMD_IDX_WMMA` (`src/kernels/cuda/glmd_batch.cu:1904`, `include/maya/kernels/glmd_batch.hpp:164`) beside
   `MAYA_GLM_UPLOAD_MIN_ROWS` (`include/maya/kernels/glmd_batch.hpp:90,103`). Re-checked the facts under it: no CMake
   target names any `glmd_*` file, no code reads either name, and the knob reads in those files really are
   `SAGUARO_GLMD_PF_RDNA` (`glmd_batch.cu:1907`) and `SAGUARO_GLMD_MLA_DEC` (`glmd_dec.cu:315`), matching
   REPORT-u84a-merge.md:130-132. No action on the `-Wreturn-type` nit at `src/hy4/hy4_model.cu:7596`, as the review
   itself stated - upstream's `streamed_pipe` code, maintainer gates only.

## Observations (non-blocking, no action required)

- `tools/strata_tokenizer.py`'s new `bailingmoe2` pre-tokenizer (additive vs dev: one gate-list name and one new
  `_re` branch that fires only for that scheme, so every existing scheme's path is unchanged) leaves the
  unknown-scheme `ValueError` message's "known:" list without it - upstream text, error-wording only.
- The REPORT's open questions (Volta default for `mv_heads_rows_kernel`, the manager's confirm that #1290 stays out,
  `serve/test_read_rate_true.py` until #1271, the Maya-L `--tp 2` / Inkling elastic-ctx reconciliation) and the KL
  card list are U84b/U84c/manager cards, not gates on this merge.

## Re-verified on this HEAD (no action)

- **Delta hygiene:** the three changed files are `tools/test_setup_vswhere.py` (restored) and the two .md reports;
  no secrets, no real outside-repo paths in the delta. The standing zero diffs still hold at this HEAD:
  `tools/test_maya_quants.py`, `tools/test_maya_refresh_targets.py`, `tools/test_bench.py`,
  `serve/test_read_rate_true.py` all empty vs `ab28e4d4a`; `serve/` whole and `serve/qfn_engine.py`,
  `engines/qfn` and `tools/saguaro/extract_qfn_engine.py` zero-diff (the generator rule stays moot).
  `getenv("MAYA_` occurs nowhere in the built tree - the only hits are the rename tool's own fixtures
  (`tools/test_rename_upstream.py:46,236,335`), the documented exception.
- **The failing-class sweep, once more over the full diff's `tools/` set:** the only *modified* existing files are
  `tools/ds4/download_gguf.json` (data), `tools/ds4/ref_gguf.py` (imported only by the new
  `tools/test_ds4_ref_gguf.py:64-69`, whose numpy/gguf/torch imports are all guarded and whose classes carry the
  `@needs` skipUnless - the module loads under the discover loader clean here, 13 cases, and skips without torch,
  which CI's venv has none of) and the additive tokenizer change above. The added test files were verified in the
  earlier rounds (`test_direct_read.py` self-contained, `test_ling_fit.py` planner-only) and are untouched since.
- **The plan's four modules, one at a time on this HEAD:** `serve.test_server` OK 183; `serve.test_priority` OK 80;
  `serve.test_tools` Ran 29, errors=1 - only `JsonMode.test_schema_reaches_the_model` on
  `tools/ds4/chat_template.jinja` (template and test both zero-diff vs dev, so pre-existing as reported);
  `tools/run_qfn_serve_tests.py` OK 13.
