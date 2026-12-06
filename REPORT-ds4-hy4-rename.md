# REPORT - ds4-hy4-rename (q1 worktree, 12-05)

Role: coder. Plan: ./PLAN-ds4-hy4-rename.md (HANDOFF 12-05 + LEFT items a-e).
Worktree: saguaro-q1-ds4-hy4-rename, branch `saguaro/q1-ds4-hy4-rename` (was at dev tip e51502227, 1.3.4-dev).

## What changed

The HANDOFF's branch `saguaro/ds4-hy4-rename` (7 commits, base 787351163) was never merged into dev, and dev
moved on (1.3.4-dev: batch129-intake's DS4 expert-parallel / stream-shared / read-group / module-warm, the
12-05 docs rulings, the Mac batch). This worktree's branch was cut at the dev tip, so the rename work was
brought onto it as a merge (not redone - the plan says continue, do not start fresh):

- **92310271a** Merge `saguaro/ds4-hy4-rename` onto dev 1.3.4-dev. Conflicts and how they were resolved:
  - `src/ds4/ds4_model.cu` - git's rerere applied a recorded resolution of the same merge (from an earlier
    attempt elsewhere); verified: 0 conflict markers, the diff vs dev is rename-only (every added line carries
    SAGUARO_/saguaro_env), all of dev's new code present (module_warm_on, ep_reserve, WinSharedHist,
    read-group, EP code reading via saguaro_env / SAGUARO_ getenv), no `ds4_env`/`dense_req_env` left anywhere.
  - `docs/AMD_SAGUARO.md`, `docs/DIVERGENCE.md` - also rerere-resolved; verified marker-free. The bare names
    they keep are the ones the reviewed branch kept on purpose: `HY4_AMD_RECOMMENDED` (a Python identifier in
    saguaro.py, out of the rename's scope) and `DS4_ENGRAM_DECODE_KEEP` / `DS4_SETTLE_FEED` (historical
    rejected-experiment names in DIVERGENCE.md; the engine reads neither any more).
  - `docs/FEATURES.md` - dev rebuilt the matrix (7 columns, Qwen4 folded into "QFN (+ Qwen4)") after the
    rename branch's tree; kept dev's table and applied the rename to every bare setting name in it: the
    branch's four (DS4_DSPARK_SAMPLE, DS4_ELASTIC_CONV, HY4_SLOT_DIR, HY4_SUM_PER) plus three occurrences dev
    added after the base (HY4_SLOT_DIR once more, HY4_PP, HY4_KV_VRAM_ELASTIC) - seven occurrences, six distinct
    names, all settings the engine reads under the SAGUARO_ name (checked in src/hy4).
  - `docs/SETTINGS.md` - two conflict blocks:
    - streaming section: the branch's renamed rows kept, plus dev's seven new rows (SAGUARO_DS4_STREAM_SHARED,
      _EP, _EP_SHARE, _EP_PAIRS, _EP_DEBUG, _MODULE_WARM, _READ_GROUP - dev wrote those with the SAGUARO_
      names already) inserted at dev's positions, their bare cross-references renamed (DS4_STREAM_SLOTS,
      DS4_RECENT, DS4_TP_GGUF_UNEVEN).
    - prompt-skip/DSpark section: dev's newer rows kept (the 12-05 answer-identity wording), row names
      renamed (DS4_YOCO_FLOW, DS4_DSPARK_LAZY) and cross-references renamed (DS4_FLOW_TP, DS4_DSPARK_MAX,
      DS4_DSPARK_DUMP). The engine log quotes ("draft cost (DS4_DRAFT_COST)", the STREAM_SHARED histogram)
      and the "`DS4_X=1` works too" sentences are kept as dev wrote them: the engine's messages still print
      the bare names (plan item d, deferred) and the bare form does still work through saguaro.py's config
      migration / `--env` rename - flagged below.
    - Left as the reviewed branch left them: the `DS4_CPU_LANE_ORDER.md` file link, `DS4_CUDA_PEER_AR` (a
      CMake option, not an env setting), `DS4_TEST_FILE_DIR` (a bench-tool knob).
  - Everything else auto-merged (saguaro.py, serve/server.py, serve/test_server.py, src/ds4/ds4_kernels.cu,
    src/ds4/ds4_main.cpp, the tools' tests, the other docs).

No hand edits to `serve/qfn_engine.py` (none needed; nothing in the plan touches it).

## Tests run (venv /opt/llm/saguaro/.venv/bin/python, from the worktree root, one at a time)

Python modules the plan names (HANDOFF "Tests run"):

| module | result |
|---|---|
| tools.test_engine_env_names | 8/8 OK - no bare DS4_*/HY4_* reads left in src/include/tests on the merged tree, helper has no fallback, migration green |
| tools.test_setup_ds4 | 85/85 OK (the branch had 84; dev's count moved on) |
| tools.test_setup_hy4 | 35/35 OK |
| tools.test_ds4_prompt_skip | 2/2 OK |
| tools.test_docs_new_engines | 7/7 OK |
| tools.card_tests.test_card_checks | 57/57 OK |
| serve.test_server | 223/223 OK |
| serve.test_priority | 101/101 OK (136 s) |
| serve.test_load_progress | 12/12 OK (the recorded engine log line still matches - messages unchanged) |
| serve.test_hy4_frontend | 34 OK (3 skipped) |
| serve.test_new_engines_ui | OK |
| tools.test_settings_doc | 5/5 OK - the HANDOFF's pre-existing SAGUARO_UPDATE_REEXEC failure is fixed on dev (444cd6b1d added the row) |

## Step a - build + ctest (this worktree)

The old worktree's build-rn is outside this worktree and off limits, so the build was redone here:
`cmake -S . -B build-rn -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON`
(NOTES: MAYA_ENABLE_CUDA defaults OFF and tests/CMakeLists.txt is not in the published source, so MAYA_BUILD_TESTS
had to be passed explicitly - the old build-rn must have been configured the same way.)

- `cmake --build build-rn -j 24 --target maya-ds4 maya-hy4` (PATH=/usr/local/cuda-13.1/bin, nice -n 19):
  OK - build-rn/saguaro-ds4 + build-rn/saguaro-hy4, rc=0, no errors. (The merge's C++ - dev's +933 lines in
  ds4_model.cu among them - compiles.)
- Test targets: the 47 ds4/hy4 test+bench targets built by name (`cmake --build build-rn -j 24 --target ...`,
  same flags): OK, 0 errors. Excluded: the three EXCLUDE_FROM_ALL GPU tests of the `foreach(_t ds4_index_score_tc
  ds4_router_rows_test)` block + ds4_multi_attn_test ("need a GPU, no model; built by name") - and
  `tests/ds4_index_score_tc.cu` does not compile at all (pre-existing, see open questions).
- `ctest --test-dir build-rn -R 'ds4|hy4' -E 'hy4_(experts|kernels|vision)_test' --output-on-failure`:
  **38/38 passed, 0 failed, 17.4 s** (rc=0). The three excluded are genuine GPU tests (their sources cudaMalloc
  and launch kernels; CMakeLists says "(GPU)") - left for the manager per the no-GPU rule. hy4_tp_summer_test
  and hy4_elastic_test were checked and ARE CPU-only (HY4_TP_HOST_ONLY build definition / host-side
  hip_alloc_step arithmetic); the other 36 registered ds4/hy4 tests have no cuda/hip runtime calls in their
  sources.

## Step b - HIP syntax check

NOT RUN here: tools/hip_syntax_check.py needs a ROCm install (--rocm /opt/rocm or a clang-20 copy); this build
host has no hipcc/clang on PATH (it is the CUDA box). The HANDOFF ran it on mangonel. The merge does touch the
HIP-relevant paths (src/kernels exl3's literals came over with the rename; src/ds4 + src/hy4 are in the check's
scope), so the manager should re-run it on mangonel:
`python3 tools/hip_syntax_check.py --rocm /opt/rocm` for src/ds4 + src/hy4 (the exl3.cu hip path included).

## Step c - card smoke: LEFT TO THE MANAGER (GPU)

Per the plan: on mangonel (claim /tmp/gpu-status), start a COPY of the beta install's DeepSeek GSQ config
(not /opt/llm live) through `saguaro.sh --config` on port 8091+; confirm the config was rewritten to
SAGUARO_DS4_* and the log shows the settings on (read helper / reader / COPY_DIRECT load ~107 s, not ~530 s).
Same for Hy4 (HY4_Q4X=0 kept). Not run here: it needs a GPU and /tmp, both off limits for this run.
Reminder from the HANDOFF: do NOT run a 1.3.1 engine with a migrated config; deploy engine + saguaro.py together.

## Step d - optional message renames: DEFERRED (decision)

The engine's user-facing message strings still say e.g. "DS4_DRAFT_COST" / "DS4_STREAM_SHARED=..." (ds4_model.cu,
ds4_main.cpp). The plan marks this optional ("rename later if wanted"); the reviewed state (ca4972efc) kept them,
serve/test_load_progress.py's recorded line depends on them, and dev's new rows quote them verbatim. Deferring
keeps the merge's docs and the engine's logs consistent; if the manager wants them renamed, it is a small follow-up
(plus the test_load_progress line and the docs' log quotes).

SAGUARO_DS4_EP: the HANDOFF's open question ("live, read nowhere in src/") is ANSWERED by dev itself - dev's
batch129-intake code reads it (ds4_model.cu's module_warm_on() and ep_reserve(); SETTINGS.md carries the row).
No action needed; it is a live setting again.

## Step e - merge into saguaro/dev: LEFT TO THE MANAGER

The plan says merge after review; that is the manager's call (and the deploy order matters: engine + saguaro.py
together, never the new saguaro.py with an old engine). This branch is ready for that review: the rename is whole
on top of 1.3.4-dev, the plan's Python tests are green, and the engines build.

## Open questions / notes for the manager

1. `tests/ds4_index_score_tc.cu` does not compile - `class "Case" has no member "edge"` (line 50; the struct at
   line 41 has no `edge`). PRE-EXISTING: the file is byte-identical to the base 787351163 on dev and on the rename
   branch (no commit touched it since); it is an EXCLUDE_FROM_ALL GPU test ("built by name"), not in ctest, and
   unrelated to the rename. Left untouched; whoever owns that test should add the member (or drop the use).
   The same EXCLUDE_FROM_ALL block holds ds4_router_rows_test and ds4_multi_attn_test (GPU tests, not built here).
2. docs/SETTINGS.md keeps dev's "`DS4_STREAM_SHARED=1` works too" / "`DS4_DRAFT_COST=1` works too" sentences:
   true for a config's env block (saguaro.py migrates bare keys at start) and for `--env DS4_X=` (parse_env
   renames with a warning), but a bare name in a raw shell env is NOT read by the engine (server.py prints its
   NOTE). If that nuance should be spelled out in the rows, it is a doc tweak.
3. The build host was at load 45-160 during the test-target build (other work); the builds ran at nice 19 and
   completed, just slowly.
4. GPU tests left for the manager (none run here): step c's card smoke; the 3 GPU ctest tests
   (hy4_experts_test, hy4_kernels_test, hy4_vision_test - built, not run); the EXCLUDE_FROM_ALL GPU tests
   (ds4_multi_attn_test, ds4_index_score_tc, ds4_router_rows_test) were not built or run.