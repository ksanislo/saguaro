# U84a review round 3 - finding -> what was done (FIX-REPORT)

Branch `saguaro/q1-u84a-merge`, on top of `6b23ee277` (REVIEW-RESULT round 3), against REVIEW-RESULT.md.
One commit per finding (hashes below); this file is the last commit. Round 1's report keeps its
record in `0ee952a73:FIX-REPORT.md` and round 2's in `53d5e6dd4:FIX-REPORT.md` (the REVIEW-RESULT's
line references into them stay readable there); this round's text replaces the working-tree copy.

The one decision the review asked for was already made twice before: **deferral**, same as round 2's
blockers - the hunk is an upstream tools test riding in against a kept-ours file, not content this
intake ships.

## Blocker

**1. `tools/test_setup_vswhere.py`'s merged `ToolsetChoice` tests setup.py helpers this tree does
not have - CI red on arrival.** Fixed in `389bf7409`.
- The merged +55 append *is* the whole diff of the file vs the parent (the file rode in byte-identical
  to `v1.1.84`): four tests calling `S.vcvars_args` / `S.msvc_toolsets` on the repo-root `setup.py`.
  Both helpers - `BAD_MSVC_CUDA` too - come from upstream `482ea7d2b` (#992, CUDA 13.3 x MSVC 14.52),
  which changed `maya.py` + `setup.py` + that test together; our `setup.py` is kept at dev (zero diff)
  and defines none of them - `grep vcvars_args\|msvc_toolsets\|BAD_MSVC_CUDA setup.py`: zero hits -
  so CI's `unittest discover -s tools` (`.github/workflows/tests.yml:64-65`, which runs every
  TestCase regardless of class name) ERRORs all four with AttributeError.
- Fix: `git checkout ab28e4d4a -- tools/test_setup_vswhere.py` - the file is zero-diff vs the parent
  again, its `py_compile` clean, the parent's `VswhereDiscovery` unchanged and the step back green
  (what runs there today is what ran at the parent, where CI is green).
- Recorded in the report beside the `4421340ec` / `57afec8b4` maya.py setup deferrals: `482ea7d2b` is
  **U84b's as one decision** - the three helpers and the same commit's `find_vcvars` call-site hunks
  belong to the kept-ours-file question together, or not at all. The alternative (bring the three
  pure helpers into our `setup.py`) contradicts the plan's kept-ours setup and the deferral
  precedent, so it is not taken.
- The report's Tests section now names this hunk next to the round-2 pair it joins: four restored
  files back to dev, the step's state still verified by CI running it.

## Nits

- **`MAYA_GLMD_IDX_WMMA`.** Fixed in `e631a9159`: the comment at `glmd_batch.cu:1904` (and the line
  at `glmd_batch.hpp:164`) keeps upstream's text - no code reads or builds that name and neither file
  builds by any target - and the exception sentence of this file's "Not done" list now names it
  beside `MAYA_GLM_UPLOAD_MIN_ROWS` instead of covering only that one. U84c's rename pass covers
  both either way.
- **`-Wreturn-type` at `src/hy4/hy4_model.cu:7596`.** No action, as the review says: upstream's
  `streamed_pipe` `fill` lambda - the `CK` macro's returns make it non-void and the fall-off-end
  value is never used; present in the round-2 gate log at the same line; maintainer gates only.

## Not done / left as-is (standing from round 2, re-checked to hold at this HEAD)

- `serve/test_read_rate_true.py`'s `include/strata` mention (pre-existing qfn false positive) and
  the comments naming `MAYA_GLM_UPLOAD_MIN_ROWS` (`glmd_batch.hpp`) / `MAYA_GLMD_IDX_WMMA`
  (`glmd_batch.hpp` + `glmd_batch.cu:1904`) - none of these names is read by any code here; upstream
  text in files no target builds, U84c's rename pass covers them if they ever wire.
- The `ling-3.2-air-maya-*` ids in `tools/ling/download.json` and `docs/LING.md` stay: those are the
  engine's own files/docs, which per the plan merged as files; U84b's is the setup/Models-page
  wiring that makes the ids offerable.
- The round-1 leftovers stand unchanged: upstream's pre-M1 `ds4_iq.cu` body (engine
  reconciliation, manager's call), lane-parity `pexp` wiring (U84b), HIP syntax check (CI-only).

## Verification on the final HEAD

- The plan's four modules, one at a time: `serve.test_server` OK 183; `serve.test_priority` OK 80;
  `serve.test_tools` Ran 29, errors=1 - only the pre-existing `JsonMode`
  `test_schema_reaches_the_model` on `tools/ds4/chat_template.jinja`; `tools/run_qfn_serve_tests.py`
  OK 13. Exactly the round-3 review's baseline.
- `tools/test_setup_vswhere.py` zero diff vs `ab28e4d4a`; `setup.py` zero diff vs dev with still zero
  hits for the three helper names; `py_compile` clean on the one .py touched; no other
  `ToolsetChoice` reference anywhere in `tools/`.
- This round touched one test file and two .md documents and no src/include line, so the review's
  sm_75 gate re-run on the round-3 HEAD (`scratch/review3-build.log`: rc=0, the edited TUs
  recompiled, all four engines relinked) still covers the tree; nothing to rebuild.
