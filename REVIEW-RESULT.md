# Code review - U84a upstream intake v1.1.79..v1.1.84 (diff ab28e4d4a..53d5e6dd4, round 3)

**FIX-FIRST**

Round 2's findings (blockers 1-2, should-fix 3-5, all three nits) are all fixed and verified against the live tree,
and everything else still holds: kept-ours zero diffs, the renamed knobs consistent, the OFF paths, the locks and the
stdout protocol unchanged since round 2's verification (the only src edits since are literals and comments - every
line of `git diff fa1c22cf9..HEAD -- src/ include/` checked), and the sm_75 build gate re-run by this review on the
final HEAD (the gate artefact predates the round-2 C++ edits): rc=0, the three edited TUs recompiled, all four engines
relinked. What keeps this off MERGE is **one more hunk of exactly the class round 2 blocked twice**: an upstream tools
test that runs in CI's tools step against a kept-ours file that does not have the helpers it tests - and, unlike the
two fixed hunks, it is recorded nowhere. One commit to set it aside like the others, then MERGE.

## Blocker

1. **`tools/test_setup_vswhere.py`'s merged `ToolsetChoice` tests setup.py helpers this tree does not have - CI red
   on arrival.** The class (`tools/test_setup_vswhere.py:110-163`, file byte-identical to `v1.1.84`) calls
   `S.vcvars_args` (`:128,:159,:160`) and `S.msvc_toolsets` (`:133,:134`) on the repo-root `setup.py`
   (`:10 import setup as S`). Both come from upstream `482ea7d2b` (#992, CUDA 13.3 x MSVC 14.52), which changed
   `maya.py` + `setup.py` + that test together; upstream's `setup.py:652-692` defines `BAD_MSVC_CUDA`,
   `msvc_toolsets`, `vcvars_args` - our `setup.py` (zero diff vs dev, kept-ours per the plan) defines neither
   (grep: zero hits). The CI step `.github/workflows/tests.yml:64-65` (`unittest discover -s tools -p "test_*.py"`,
   which runs every TestCase subclass regardless of class name - the parent's `VswhereDiscovery` runs there today)
   therefore ERRORs all four `ToolsetChoice` tests with AttributeError. The fix round's grep gate (FIX-REPORT.md:33)
   searched only for the ling references round 2 enumerated, so this rode through, and it is recorded nowhere:
   neither REPORT-u84a-merge.md nor FIX-REPORT.md mentions #992, vswhere or vcvars (the maya.py setup deferrals they
   do list, REPORT-u84a-merge.md:96-100, stop at `4421340ec`/`57afec8b4`). Same one-line decision as blockers 1-2 -
   deferral: drop the merged append (`git checkout ab28e4d4a -- tools/test_setup_vswhere.py`, file back to zero diff,
   the parent's `VswhereDiscovery` unchanged and green), and record `482ea7d2b` beside the other deferred setup
   changes as U84b's (its `vcvars_args` call-site hunks in `find_vcvars` belong to the same kept-ours-file question -
   U84b takes the helpers and the call site, or not, as one decision). Bring-forward (take the three pure helpers into
   our setup.py) contradicts the plan's kept-ours setup and the deferral precedent.

## Nits (not blocking)

- `src/kernels/cuda/glmd_batch.cu:1904`'s comment still names `MAYA_GLMD_IDX_WMMA` after the rename pass took the
  two knobs actually read: nothing reads or builds that name (the file builds nowhere), so it is exactly the
  "upstream text in a file no target builds" exception FIX-REPORT.md:106-107 documents for `glmd_batch.hpp`'s
  `MAYA_GLM_UPLOAD_MIN_ROWS` - but unlike that one it is not on the exception sentence. Name it there too (U84c's
  rename pass covers it either way).
- The build prints one `-Wreturn-type` warning at `src/hy4/hy4_model.cu:7596` (upstream `streamed_pipe`'s `fill`
  lambda: the `CK` macro's returns make it non-void and the fall-off-end value is never used). Present in the
  round-2 gate log at the same line - upstream's code, maintainer gates only. No action.

## Verified (no action)

- **Round 2's blockers:** `tools/test_maya_quants.py` and `tools/test_maya_refresh_targets.py` zero diff vs
  `ab28e4d4a` (their ling IDS/loops and the `LING_EXE` patch gone), `tools/test_ling_fit.py` keeps only the planner
  tests (the `serve.models` parity test and its import removed, docstring says so - all symbols it now uses exist in
  `tools/ling_fit.py:28-54`), `tools/test_bench.py` zero diff again; no `LING_EXE` / ling-family / `serve import`
  references left anywhere in `tools/*.py`; the deferred pair (`test_setup_ling.py`, `test_win_cpu_guard.py`) absent.
  REPORT's Tests section now says the tools step runs and what failed in it (REPORT-u84a-merge.md:187-194).
- **Round 2's should-fix:** the CHANGELOG v1.1.79-84 section (`CHANGELOG.md:128-149`) matches what ships - heads-rows
  gfx1100-only with "upstream's Volta default came in nowhere" (true: `mv_heads_rows_kernel` occurs zero times in
  `src/ds4/ds4_iq.cu`; the hy4 fork's default at `src/hy4/ds4/ds4_iq.cu:2238-2246` is gfx1100-only), the Server
  bullet rewritten to "nothing new this time" (#1220 ours at `serve/loop_guard.py:299`, #1290 out, #1271 U84b);
  `docs/SETUP.md:143` reads `--env SAGUARO_GLM_CPU_LANE`; tree-wide zero `getenv("MAYA_` and zero `MAYA_*` env reads
  in Python. The round-2 finding-5 renames are all literal/comment edits (every src/include line re-diffed):
  `SAGUARO_GLM_CPU_LANE_CHECK` now consistent at all four reads (`src/core/glm_fast_path.cu:3916,3930,3951,4318`),
  the NUMA/prefill/slot/MT comment names match the code, `tools/test_ds4_ref_gguf.py:39` reads `SAGUARO_GGUF_PY`,
  the five no-build files carry `SAGUARO_GLMD_*`/`SAGUARO_DS4_LANE_PARITY_SCALAR`/`saguaro ds4:` and build by no
  target (no CMake reference). `rename_upstream --check` re-run: red on exactly the pre-existing
  `serve/test_read_rate_true.py` false positive (zero diff vs the parent).
- **Round 2's nits:** `scratch/card-test-lost-read.sh` zero diff vs the parent (mode 644); the KL list carries the
  #1254 `prefill_pool_fit` bullet and states FAST_DEQUANT as a default change (REPORT-u84a-merge.md:141-151), and
  the CTest-not-a-CI-gate wording is in (`:177-180`).
- **The build gate, re-run here on this HEAD** (the committed artefact predates `3186e2761`/`c64fe1077`):
  `make -C scratch/u84a-sm75-cuda maya maya-ds4 maya-hy4 maya-mm3 -j12` (CUDA 13.1, arch 75, SAGUARO_QFN=OFF) - rc=0,
  zero errors, the edited TUs (`glm_fast_path.cu`, `glm_model.cu`, `hy4_model.cu`) plus the header consumers
  recompiled, `saguaro-glm/ds4/hy4/mm3` all relinked (`scratch/review3-build.log`). The two no-build CUDA files
  (`glmd_*.cu`) stay compile-free as documented.
- **Kept ours:** zero diff vs dev for `serve/` (so `serve/qfn_engine.py` untouched - the generator rule is moot;
  `engines/` and `tools/saguaro/extract_qfn_engine.py` too), `setup.py`, `saguaro.py`, `VERSION`, `src/ik2`,
  `tools/ik2`, the AVX1 rows and their test. The only deletions in the diff are `tools/ds4/requant_gguf.py` and
  `recipe_maya_s_test.json`, no remaining references.
- **Behaviour/protocol spot-checks at this HEAD:** `DP` one printf per request immediately before `DONE` on the
  serve-loop thread (`src/ds4/ds4_main.cpp:2110-2114` single, `:2444-2448` multi, both inside `serve()` at `:771`),
  unknown to our reader's `_TAGGED` (`serve/server.py:1768`); the answer-affecting anchors as the report states
  (PAIR default `src/ds4/ds4_iq.cu:1722-1724`, `split_gu` act-agnostic `:1859`, FAST_DEQUANT opt-in
  `src/prefill/moe_mmq.cu:300-303`, `prefill_pool_fit` `include/maya/core/prefill_chunks.hpp:52` called at
  `src/core/glm_prefill.cu:1263`, `Args::pexp` 0 `src/ds4/ds4_iq.cuh:74`); the opt-ins off-by-default:
  `HY4_PSTREAM`/`HY4_STREAM_PIPE`/`HY4_PP` (`src/hy4/hy4_model.cu:1857,7558,9292`), slot keep
  (`src/hy4/hy4_main.cpp:959`), `Held` in place (`:738-742`). No lock or thread code changed since round 2 verified
  those paths.
- **Hygiene:** none of our 18 commits (the range minus `v1.1.84`) carries Co-Authored-By / Claude-Session /
  Assisted-by; no secrets, no real outside-repo paths in the tracked diff (the `/mnt/...` hit is a usage docstring in
  `tools/hy4/slot_keep_test.py`, the huggingface URL a public model repo); `py_compile` over all 473 tracked .py:
  clean; `tools/test_direct_read.py` is self-contained, `tools/test_ds4_ref_gguf.py` skips without torch (CI's venv
  has none - it cannot error, only skip).
- **The plan's four modules, re-run one at a time on this HEAD:** `serve.test_server` OK 183; `serve.test_priority`
  OK 80; `serve.test_tools` Ran 29, errors=1 - only the pre-existing `JsonMode.test_schema_reaches_the_model` on
  `tools/ds4/chat_template.jinja` (fixture and test zero diff vs dev); `tools/run_qfn_serve_tests.py` OK 13. Exactly
  the report's numbers.
