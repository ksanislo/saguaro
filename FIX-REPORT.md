# U84a review round 2 - finding -> what was done (FIX-REPORT)

Branch `saguaro/q1-u84a-merge`, on top of `fa1c22cf9` (REVIEW-RESULT round 2), against REVIEW-RESULT.md.
One commit per finding (hashes below); this file is the last commit. Round 1's report keeps its
record in `0ee952a73:FIX-REPORT.md` (the REVIEW-RESULT's line references into it stay readable
there); this round's text replaces the working-tree copy.

The decision the review asked for once (deferral vs bring-forward) is **deferral**, both blockers:
bringing the ling hunks forward means shipping U84b's `maya_quants` QUANTS/SHOWN family, the
`serve.models` Models-page entry and `saguaro.LING_EXE`, and bringing `LayoutFingerprint` forward
means taking `maya_bench.py`'s three upstream helpers into a file this merge kept at ours - and
even then its companion class `SetupWording` could not pass, since it asserts `saguaro.py`'s
`VISION_BUILD_TIME` wording, which our kept-ours `saguaro.py:3932` ("...kernels: a few minutes")
deliberately does not have. U84b brings the wiring, the two log parsers and the wording decision.

## Blockers

**1. Merged tools tests reference U84b's ling wiring and fail at run time.**
Fixed in `519b35176`, recorded in the report next to the deferred pair.
- `tools/test_maya_quants.py` and `tools/test_maya_refresh_targets.py`: the merge's *only* hunks in
  these files were the ling ones (the three `ling-3.2-air-maya-*` IDS and the `maya-ling` refresh
  block), so the files are restored to the pre-merge parent - verified zero diff vs `ab28e4d4a`.
  Their loops calling `Q.resolve/setup_id/shown("ling", ...)` and the
  `patch.object(maya, "LING_EXE", ...)` are gone with them.
- `tools/test_ling_fit.py`: kept - the planner itself (`tools/ling_fit.py`) is here and its six
  tests exercise only it. The `serve.models` parity test (`:96-112`) and its
  `from serve import models` import are removed (zero-diff `serve/models.py` gives that cfg the
  glm family, so the kv/parallel/`--kv` assertions cannot hold before U84b); the docstring says so.
- The report's set-aside section now lists these three hunks with what U84b must bring, beside
  `test_setup_ling.py`/`test_win_cpu_guard.py` (F3).
- Honest scope note: this sandbox's run gate was the plan's four modules only, so CI's
  `unittest discover -s tools` is what *runs* this step; here the reviewer's enumerated failing
  references are gone (grep finds no `ling` family, no `LING_EXE` patch, no models import in
  `tools/`), and the three files compile.

**2. Half-ported `LayoutFingerprint` (and `SetupWording`) in `tools/test_bench.py`.**
Fixed in `0ec6e4490`, same deferral. The whole merged append (`GLM_LOG`, `LayoutFingerprint`,
`SetupWording`) is dropped - `tools/test_bench.py` is byte-identical to the parent again - because
`SetupWording` cannot pass with kept-ours `saguaro.py` either (see above), so a mixed take would
leave the step red anyway. The alternative the review offered (take `layout_facts`/`layout_diff`
into `maya_bench.py`) stands for U84b together with the rest of that file's upstream changes.
The report's Tests section no longer claims "loads clean again" as the step's state: it says the
step **runs** the tests, what failed in it after the merge, and that coverage beyond the four
plan modules is verified by CI running it, not by a load in this sandbox.

## Should fix before merge

**3. The CHANGELOG v1.1.79-84 section.** Fixed in `04266d307`. The matrix-vector bullet now reads
heads-rows "on by default on AMD gfx1100 only (`SAGUARO_IQ_MV_RW`; upstream's Volta default came
in nowhere here)" - matching the report and `src/hy4/ds4/ds4_iq.cu`. The Server bullet is rewritten
to "nothing new this time": #1220 already was ours, #1290 stays out against our preload semantics
(manager to confirm), #1271 is U84b.
**4. `docs/SETUP.md`.** Fixed in `7f68436f1`: `--env SAGUARO_GLM_CPU_LANE=...` (the tree reads zero
`MAYA_*` env names; SETTINGS.md documents `SAGUARO_GLM_CPU_LANE`).

**5. Saguaro knobs under upstream names.** Fixed in `3186e2761`, plus one more of the same class in
`c64fe1077`:
- `src/core/glm_fast_path.cu:3951` now reads `SAGUARO_GLM_CPU_LANE_CHECK` like the same function's
  other three reads (`:3916`, `:3930`, `:4318`, `:4384`). (The rename tool left this one by design:
  with the Saguaro name already in the tree it is a "collision - left, review"; fixed by hand.)
- Comment/message names corrected to what the code actually reads: the NUMA note in
  `glm_fast_path.cu:693` and `include/maya/core/glm_numa_diag.hpp` (both knobs, header :4/:6/:18)
  to `SAGUARO_GLM_ROW_HALVES` / `SAGUARO_GLM_CPU_SHARED`; `native_expert.hpp` to
  `SAGUARO_GLM_CPU_MT`; the two hy4 comments to `HY4_SLOT_*` (what `hy4_main.cpp:795-797,959`
  reads); `glm_model.cu`'s `dump_logits` comment now says *upstream's* `harness/glm/oracle.sh` (not
  in this tree); `include/maya/core/prefill_chunks.hpp:40` to `SAGUARO_GLM_PREFILL_MB` (read at
  `src/core/glm_prefill.cu:1224`, documented at SETTINGS.md:99) - the review's list plus this one;
  and the merge-new `tools/test_ds4_ref_gguf.py:39` reads `SAGUARO_GGUF_PY` (what `saguaro.py`
  sets), the tool's other flagged collision.
- The no-build files: rather than only mentioning them, the intake's own rename command
  (`tools/saguaro/rename_upstream.py`) was run over the five merge-new files (`glmd_batch.cu`,
  `glmd_dec.cu`, the two taken `glmd_*.hpp`, `ds4_lane_parity.cpp`): `MAYA_GLMD_MLA_DEC`,
  `MAYA_GLMD_PF_RDNA`, `MAYA_DS4_LANE_PARITY_SCALAR` and the `ds4:` log prefix became
  `SAGUARO_GLMD_*`, `SAGUARO_DS4_LANE_PARITY_SCALAR` and `saguaro ds4:`. The report's no-build
  section now records all of it.
- Gate: `getenv("MAYA_` now occurs nowhere in `src/`, `include/`, `tools/`, `serve/` (outside the
  rename tool's own fixtures), and `rename_upstream --check` is red on exactly one file:
  `serve/test_read_rate_true.py`'s `engines/qfn/include/strata/...` - pre-existing (zero diff vs
  the parent), and *correct* as written: that directory really is `include/strata` (qfn keeps the
  old internal names); the tool's internal-family rule false-positives there. Left for a product
  pass, like the `tools/qfn/kl.py` `STRATA_LOGPOS` entry on the documented exceptions list.
- Compile note: the C++ edits are string literals and comments only (one getenv name, one fprintf
  name, comment text); no CUDA rebuild was run in this round (the sandbox's run gate is the plan's
  four modules), CI compiles them.

## Nits

- **Mode flip.** `6c55726e2`: `scratch/card-test-lost-read.sh` back to the parent's 644 (blob was
  already identical; `git add -f` since `scratch/` is gitignored and the file is force-tracked).
  The file's diff vs `ab28e4d4a` is now empty.
- **KL card list.** `f8b0562ae`: a `#1254` bullet joins the answer-affecting list -
  `prefill_pool_fit` (`include/maya/core/prefill_chunks.hpp:52`, called at
  `src/core/glm_prefill.cu:1263`) trims the prestage ring first and only then lets `--prefill auto`
  take a smaller chunk when the pool is short, so which chunk/prestage runs can differ from dev;
  batched prefill is meant to be chunk-stable and the card is where that gets checked. The
  `SAGUARO_PREFILL_FAST_DEQUANT` entry now states in its own sentence that it is a **default change
  vs dev**. (One nit in the review's cited line numbers corrected: the CTest wirings are
  `CMakeLists.txt:228,272,276,623,731`.)
- **CTest is not a CI gate.** Same commit: the report's Tests section says the new host tests are
  wired into CTest but `tests.yml` has no ctest step (same as before the merge) - they run on the
  maintainers' boxes and must not be counted as gates.

## Not done / left as-is

- `serve/test_read_rate_true.py`'s `include/strata` mention (pre-existing qfn false positive above)
  and the comments naming `MAYA_GLM_UPLOAD_MIN_ROWS` (`glmd_batch.hpp`) / `MAYA_GLMD_IDX_WMMA`
  (`glmd_batch.hpp` + `glmd_batch.cu:1904`) (none of these names is read by any code here; upstream
  text in files no target builds, U84c's rename pass covers them if they ever wire).
- The `ling-3.2-air-maya-*` ids in `tools/ling/download.json` and `docs/LING.md` stay: those are
  the engine's own files/docs, which per the plan merged as files; U84b's is the setup/Models
  wiring that makes the ids offerable.
- The round-1 leftovers stand unchanged: upstream's pre-M1 `ds4_iq.cu` body (engine
  reconciliation, manager's call), lane-parity `pexp` wiring (U84b), HIP syntax check (CI-only).

## Verification on the final HEAD

- The plan's four modules, one at a time: `serve.test_server` OK 183; `serve.test_priority` OK 80;
  `serve.test_tools` Ran 29, FAILED errors=1 - only the pre-existing `JsonMode`
  `test_schema_reaches_the_model` on `tools/ds4/chat_template.jinja`; `tools/run_qfn_serve_tests.py`
  OK 13. Exactly the round-2 review's baseline.
- `python -m py_compile` on every edited Python file: clean. `tools/test_maya_quants.py`,
  `tools/test_maya_refresh_targets.py`, `tools/test_bench.py`: zero diff vs `ab28e4d4a`.
- `rename_upstream --check`: one pre-existing false positive (`serve/test_read_rate_true.py`),
  everything else this review listed is green.
