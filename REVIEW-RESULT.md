# REVIEW-RESULT: glm-dead-145 (A1 dead-weight deletion + A4 layout-search move)

MERGE-WITH-NITS

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (38 files, +686/-7,950: A1's deletions, the
A4 move, CMake, the two generated/config files, the report) read against PLAN-glm-dead-145.md and
REPORT-glm-dead-145.md, and every gate re-executed here CPU-only with no GPU of any kind. No correctness
bug found. Nine nits, none blocking, listed below.

## What I re-ran myself (not taken on the report's word)

- **CUDA build of the changed targets** - fresh configure `scratch/build-cuda-review` (nvcc
  `/usr/local/cuda-13.1/bin/nvcc` 13.1.115, `-DCMAKE_CUDA_ARCHITECTURES=75`, `-DMAYA_ENABLE_CUDA=ON`,
  `-DSAGUARO_HOST_GLM=ON`, `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests OFF),
  `maya` (saguaro-glm) + `saguaro-model`, `-j 6` nice: **rc 0**, then a no-op re-check ("ninja: no work
  to do", both binaries relinked at 23:48). An early FAILED link of saguaro-model in my log
  (`scratch/review/cuda-build.log:453`, undefined `Glm5Model::fast_stats` & co.) was an artifact of my
  own interrupted first run leaving partial objects - it does not reproduce: the resumed and re-checked
  builds are clean. Warnings, all pre-existing and outside the diff: `weights.cpp:144` format (file
  untouched), `glm_ffn.cu:11` dsigmoid unused, `glm_fast_path.cu:6284` w_rq (the report's
  byte-identical ones), and **three** `generate.cpp` `Slot::data` missing-field-initializer sites
  (:1623, :1811, :1879 - all outside the diff's hunks). No warning in `glm_model.cu` or
  `glm_layout.hpp`.
- **HIP syntax of the changed files** - through the one-time configure's 754-entry database
  (`scratch/hip-syntax/configure/compile_commands.json`), `-fsyntax-only`, gfx1201, only the branch's
  entries (no full sweep): `src/core/glm_model.cu` **rc 0**, `src/program/generate.cpp` **rc 0**.
  `models/glm/glm_layout.hpp` has no entry of its own and is reached through `glm_model.cu` - the sole
  TU that includes it (grep over src/models/engines/runtime/tests/tools/bench/app/include). The 31
  deleted files have no database entry (configure ran on this tree); `CMakeLists.txt` is not C-family;
  `serve/env_switches.py` and `config/env_reads_allow.txt` are Python/config with no HIP part. No
  changed file went unchecked.
- **CPU build + ctest** - `scratch/build-cpu` (MAYA_BUILD_TESTS=ON) up to date ("no work to do"),
  `ctest -j 6`: 290/291; the one failure `host_loop_test` **Timeout** (120 s cap) under the box's load,
  **passes alone** (87 s, `scratch/review/` rerun) and is untouched by this branch (no diff hunk in
  runtime/host or serve's host loop) - so effectively **291/291**, matching the report.
- **A1's "no caller" re-checks** - the deleted prefill symbols (gr_*, gdn_*, blob_dequant, swiglu_*,
  copy_i32, gather_rows16, moe_combine, rms_rows, split_q, gate_attn, kv_append, to_f16/to_bf16,
  round_f16): every remaining hit is another target's own definition or its own copy (`glm_batch.cu`
  defines its own rms_rows/copy_i32 at :3188/:3206; ik2/mm3/ds4 have their own kernels; the qfn hits
  are `saguaro_qfn/prefill/kernels.hpp`, a different header). The 11 inert `--native-*` fields and the
  `--cvec` fields: at base each appears only in its declaration + parse (write-only, verified on
  `a13b49abf2:src/program/generate.cpp`), and no serve/saguaro.py/tools/tests file passes any deleted
  flag to saguaro-glm (the two `--control-vector-scaled` hits are docstrings about QFN's own consumed
  keys). No dangling reference to the 10 deleted harness targets in CMakeLists.txt, tests/, tools/ or
  serve/. Unknown flags now exit 2 (`generate.cpp:6123-6127`) - the intended consequence of removing
  dead flags, and serve never passed them.
- **A4's move is a cut, not a copy** - two independent diffs: base `glm_model.cu:1660-2244` (585 lines)
  vs `glm_layout.hpp:14-598` body: **identical**; and the diff's 585 removed lines from `glm_model.cu`
  vs the same extraction: **identical**. The include sits at the exact old site (`glm_model.cu:1663`),
  the call sites are unchanged below it (`:1745` glm_search_bounds, `:1750` glm_auto_bounds), the
  functions keep static linkage in the one TU that includes the header. No shadowing: the sole
  `"glm/..."` include in src/ is this one, and no maya_engine TU includes any other `models/`
  subdirectory name.
- **The report's line counts reconcile exactly** - `ninja -t inputs saguaro-model` in my fresh build:
  187 source-form files; 145 tracked sources = 111,862 lines; 18 generated = 1,482; 24 toolchain =
  61,722; total **175,066** - the report's after figures to the line. `generate.cpp` 6,261 -> 6,184
  (-77) and `glm_model.cu` 4,427 -> 3,846 (-581) verified by wc.
- **Env gates** - `tools/check_env_ban.py` rc 1 on exactly one site, `tools/gate/small_ram.py:677`
  `SAGUARO_IK2_SLOT_DIR`: pre-existing at base, verified (file unchanged a13b49abf2..HEAD, the read
  present at base, the pair absent from the base allowlist). The allowlist diff is exactly the six
  deletions the report names; the three glm_model.cu reads moved byte-identically into
  `glm_layout.hpp` (:303, :349, :489) and `SAGUARO_SPLIT_COVER_B` stays in SWITCHES via the QFN read
  at `engines/qfn/src/exec/split_search.cpp:191`. `gen_env_switch_table.py --check` rc 0 (table -2
  lines), `gen_settings_doc.py --check` rc 0 (docs/SETTINGS.md unchanged). `serve/qfn_engine.py`
  untouched (not in the diff).
- **Hygiene** - no new threads/locks/stdout in the diff (the moved code's thread use is byte-identical
  to what was there, spawned and joined within the function; its prints go to stderr as before); no
  paths outside the repo added (only the three sanctioned toolchain pins in report text); no secrets;
  D-069 clean (the moved code reads `prop.name` for a stderr line only - `glm_layout.hpp:377`, :566 -
  every decision reads driver figures); three commits, one per step, no Co-Authored-By/Claude-Session/
  Assisted-by trailers; branch local only (the manager's push, per the brief).

## Plan conformance

| # | PLAN item | status |
|---|---|---|
| 1 | A1: delete exactly the files and flags A1 names, re-checking each on CUDA/HIP/Metal/Windows; a test that only tests a deleted file goes with it; what turns out to be used stays, said where | **done** - `109aee33f2`. The deletion list matches map A1 (src/prefill/kernels.cu + its header, kv_q4.cu + kv_q4_parity, kv_q8.cu, router_top10.cu + router_top10_parity, the 15 merge-excluded kernels + 8 harnesses, cmake/glm_kernel_merge.cmake with its include and FILTER loop, 18 `_maya_kernel_sources` entries, 10 harness targets, the 11 inert `--native-*` fields/help/parse, the `--cvec` plumbing); no remaining consumer found by my greps; stays disclosed with reasons (kv_stream.cu + qsa chain headers until B3 per A1's note, cvec until B1, the orphaned headers, the five flags outside A1's ranges, QFN's own copies) |
| 2 | A4: the layout search moves (cut, no copy) to models/glm beside place(); the old program calls the moved one; same results: its tests before and after | **done** - `3d56a65629`. Byte-identical cut verified two ways; include at the old site, call sites unchanged; CUDA build rc 0. No test exists for the search (no file in tests/ or bench/ references glm_search_bounds/glm_auto_bounds/host_read_bps - static, GPU-only), so "its tests before and after" is vacuous; the map's A4 row owes no card ("no (card test 1 covers the load)") |
| 3 | CPU build + ctest; CUDA build of saguaro-model and saguaro-glm (arch 75); HIP syntax of every changed file; tools/check_env_ban.py; settings docs regenerated | **done** - `f460708e4e`, and every gate re-executed above: ctest 291 (the one load-timeout green alone), CUDA build rc 0 for both targets, HIP rc 0 for both changed C++ files + the header through its sole TU, check_env_ban's one red verified pre-existing at base, both generators --check rc 0 |
| 3b | REPORT: lines before/after (ninja -t inputs saguaro-model), what stayed and why | **done** - `f460708e4e`; the numbers reconcile exactly (above) |
| 3c | One commit per step | **done** - 109aee33f2 / 3d56a65629 / f460708e4e, named-path adds |

Nothing missing, nothing deferred. The map's A4 row says "engine and old program call the moved copy";
the binding PLAN item 2 says "the old program calls the moved one", which is done - the host engine's
place() still splits by the cards' memory (`glm_proportional_bounds`, `models/glm/glm_pack.hpp:324-326`)
and does not call the moved search yet. The report frames this as the map's own open question 5 (move
first, rewrite later - the search prices a miss with glm_model.cu's pack helpers that stay until D3),
and the map lists that question as the manager's. Not a missing item; noted below as N6.

## Findings by severity

No blocking finding. Nits:

- **N1 (report accuracy)** `REPORT-glm-dead-145.md:30` says A1 deleted "`kv_q8.cu` +
  `kv_q8_parity.cpp`" - `kv_q8_parity.cpp` did not exist at base (it went with qsa.cu in T8b,
  `4aefd90ab5`); only `kv_q8.cu` was deleted by this branch. The map's A1 row names no kv_q8 parity
  either. No tree effect; the sentence overstates.
- **N2 (report accuracy)** `REPORT-glm-dead-145.md:30` calls the `generate.cpp:1623`
  missing-field-initializer warning "the one warning in a changed file"; a fresh compile shows **three**
  sites (`generate.cpp:1623`, `:1811`, `:1879`). All three are pre-existing and outside the diff, so
  the conclusion stands; the count does not.
- **N3 (whitespace)** `src/program/generate.cpp:6019-6020` and `:6087-6088` carry nine leading spaces
  where the surrounding chain has eight - introduced by the edit (visible in the diff's re-added
  `--gr-native-mmvf`/`--cpu-oracle-q8-0`/`--mtp-max-t`/`--no-spec-split` lines). Cosmetic.
- **N4 (scope, disclosed)** the five flags `--native`, `--native-head-gguf`, `--native-dense-gguf`,
  `--gr-native-mmvf`, `--cpu-oracle-q8-0` (`generate.cpp:6019-6023`) are **equally inert** - I verified
  their fields are write-only at HEAD - but sit outside A1's named ranges, so the plan's "delete exactly
  what A1 names" keeps them. The report discloses them. A later step should name them; the manager
  should know they are dead too.
- **N5 (coverage gap, disclosed)** the three reads that moved into `models/glm/glm_layout.hpp`
  (`SAGUARO_GLM_SPLIT_LAYER_MS`, `SAGUARO_GLM_SPLIT_LOG`, `SAGUARO_SPLIT_COVER_B` at :303/:489/:349)
  now live in a tree the scanner does not cover (`tools/gen_env_switch_table.py:23` TREES = src,
  engines, models/qfn, runtime/mem), so `check_env_ban` cannot track them and two of the names left the
  legacy-name warning set (`serve/server.py:4044`); the reads still execute and the moved code is
  byte-identical. Same root cause for the three dropped allowlist pairs. The fix is the scanner's tree
  list (or the D3 move that brings the search home), not this branch.
- **N6 (map vs plan wording, disclosed)** the map's A4 row wants "engine and old program call the moved
  copy"; the host engine does not call it yet (the binding plan asks only for the old program, and the
  map's own open question 5 leaves the rewrite to the manager - see Plan conformance). Flagging so the
  manager sees the gap while it is cheap to close.
- **N7 (environment)** `host_loop_test` timed out under `ctest -j 6` on a contended box (my orphaned
  builds plus another worktree's); it passes alone (87 s vs the 120 s cap) and the branch does not
  touch it. No action.
- **N8 (paper rule, standing pattern)** `REPORT-glm-dead-145.md` is committed into the branch, which
  RULES 12-28 ("REPORT- ... files are never committed into the branch's tree") and
  `tools/test_repo_tidy.py` both frown on - the same tension the base review's N1 disclosed for
  `REPORT-int-145-prep.md`, and the house answer is the manager's merge dropping it. The report also
  lacks a trailing newline.
- **N9 (process, disclosed)** the coder ran the full 754-entry HIP sweep to completion; RULES 1.4.1
  says never run the full sweep (the integration runs it once). The run is green (0 FAIL) and changed
  no code - no action - but the manager should know the sweep is already done and need not repeat it.

## GPU runs left to the manager (none run here)

- The map's A4 owes **no card** ("no (card test 1 covers the load)"): card test 1 - the host's load -
  exercises the moved search on real cards. The old program's split search (`--layer-split auto`)
  behaves identically by construction (byte-identical code, same TU), so a card spot-check of the split
  is optional, not owed.
- The deleted kernels' parity harnesses are gone with the kernels - no card run owed for them.
- The CUDA binaries' behaviour on cards (saguaro-glm, saguaro-model) is the manager's, as always.
- The full HIP sweep needs no re-run: the coder's 754-entry pass was 0 FAIL (N9).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 12-24,
12-28 and 12-29 and the brief's D-069 checked instead; review_lint OK.

REVIEW-RESULT.md is the only file written and committed (named-path `-f` past the shared git-dir
exclude, the standing pattern); no code edited; scratch/review/ holds every log and script; relative
paths only (the three sanctioned toolchain pins absolute); no cd out of the worktree, no git stash, no
pkill -f/pgrep -f (my own interrupted-run orphan builds were stopped by PID); no sub-agents; test
modules one at a time; no GPU binary run; no Co-Authored-By/Claude-Session/Assisted-by lines; no
git add -A; nothing pushed (the manager's job).