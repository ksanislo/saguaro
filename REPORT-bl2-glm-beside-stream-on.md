# REPORT-bl2-glm-beside-stream-on - GLM reads beside answers under --kv-streaming ON by default, step 2 of 2

Branch: `saguaro/q1-bl2-glm-beside-stream-on` (the worktree's; the plan names `saguaro/bl2-glm-beside-stream-on`,
which does not exist in this repo - as in bl1's open question 2). Base: `22172e69d` (dev) **plus bl1 merged in** -
the branch was cut from dev before bl1 landed, so the first commit merges `saguaro/q1-bl1-glm-beside-stream`
(`164ea1241`, clean auto-merge: CMakeLists.txt and docs/SETTINGS.md kept both sides). bl1's PLAN.md is not in this
worktree (the shared exclude keeps PLAN-*.md out); its REPORT-bl1-glm-beside-stream.md (read from git at
`ae050d7c3`, now in the tree via the merge) carried the plan's substance, as bl1's own report notes.

Four commits, one per plan step (step 4 verified, no change needed - below):

| step | commit | what |
|---|---|---|
| 1 | `e9a2e32ee` | `SAGUARO_GLM_BESIDE_STREAM` defaults on (`env_flag(..., true)` at the gate) |
| 2 | `12af2b22e` | `SAGUARO_GLM_PREFILL_BESIDE_STREAM` (default 1024): the streamed read's own chunk knob; the chunk said once in the read's start line |
| 3 | `407d43640` | docs: SETTINGS.md rows, FEATURES.md's GLM cell, CHANGELOG 1.3.3 entry |
| 4 | (none) | verified: nothing to make true - no READY//health advertisement of reading-beside exists (below) |

## What changed, per step

### Step 1 - the default on (e9a2e32ee)

- `include/maya/core/glm_model.hpp`: `prefill_beside_ok()`'s gate reads
  `maya::glmenv::env_flag("SAGUARO_GLM_BESIDE_STREAM", true)` - was `false`. The default lives in the engine, not
  the setup (the house rule the plan names): the setup's configs set no env for the switch (grep: the only readers
  are the gate and the docs), so `0`/`off`/`false`/`no` is the opt-out and unset is on.
- The Reader's other guards stay exactly as they were (`src/program/generate.cpp:3998`, the plan's 3928 - the
  numbers drifted as in bl1's open question 5): `!gens.empty() && model.fast() && !prefill_fg && !use_gaps &&
  !prompt_piece && model.prefill_beside_ok()`. The in-thread modes `SAGUARO_GLM_PREFILL_GAPS` / `_INTERLEAVE`
  (generate.cpp:1261-1270, the plan's 1257-1266) keep priority when set: `use_gaps` / `prompt_piece` refuse the
  Reader before the gate is reached.
- Comments updated to the new default: the gate's (`glm_model.hpp`), `glm_beside_stream.hpp`'s header, and
  `tests/glm_beside_stream_test.cpp`'s header. The test's truth-table checks are unchanged - the pure rule takes
  the switch's value as a parameter, so it holds whatever the default; the header now says so.

### Step 2 - the streamed read's chunk knob (12af2b22e)

- `src/core/glm_prefill.cu` (`prefill_begin`'s background block, the plan's 4486-4491 - now 4506-4529): a beside
  read under streaming takes its cap from `SAGUARO_GLM_PREFILL_BESIDE_STREAM` (default the same 1024, `0` = the
  full chunk, same parsing as `SAGUARO_GLM_PREFILL_BESIDE`: rounded down to a multiple of 64); an unstreamed read
  keeps `SAGUARO_GLM_PREFILL_BESIDE`. "Streamed" is read as the gate reads it: any part's `kv_ != nullptr` (the
  read's sequence is bound at `prefill_begin`, so that is its stream). Why a separate knob: under streaming every
  chunk also copies the read's host rows into the stage (`prefill_half`'s `kv_stage` copy, the plan's
  2594-2604 - now 2617-2627) over the PCIe link the decode's resolves use, so the streamed read's chunk cost
  differs from the unstreamed one's. The card batch sweeps 512/1024/2048 through the env, no code changes.
- The chunk the read chose is said once in its start line: `glm multi: request N reads M prompt tokens beside K
  decoding (chunks of C)` (`src/program/generate.cpp:4016`). The chosen figure is the new
  `Glm5Model::pf_beside_chunk_` / `prefill_beside_chunk()` (`include/maya/core/glm_model.hpp`): `prefill_begin`'s
  Tmax once the cap is applied - the planned chunk, not the layout-shrunk one (the per-chunk stage line
  `glm prefill: CUDA%d chunk %d/%d, %d tokens ...` shows what each chunk actually ran at). Written on the
  caller's thread in `prefill_begin`, read there right after - no new threading surface; the segment-mark re-reads
  (generate.cpp:3685) re-derive the same value and print no second line, so the figure is said once per read.

### Step 3 - docs (407d43640)

- `docs/SETTINGS.md`: the `SAGUARO_GLM_BESIDE_STREAM` row reads `1` (on) now, `0` the opt-out (bl1's default);
  a new `SAGUARO_GLM_PREFILL_BESIDE_STREAM` row beside `SAGUARO_GLM_PREFILL_BESIDE` (1024; the PCIe/stage reason;
  the start line says the chunk chosen). The `SAGUARO_GLM_PREFILL_FG` row needed no change - "not with
  --kv-streaming unless SAGUARO_GLM_BESIDE_STREAM is on" stays true with the default on.
- `docs/FEATURES.md`: the "Read beside decode" contract's GLM cell now says yes under `--kv-streaming` too
  (`SAGUARO_GLM_BESIDE_STREAM`, on by default, `0` opts out; the read's own chunk knob).
- `CHANGELOG.md`: the bl1+bl2 entry at the top of "Saguaro 1.3.3 (unreleased)" (the section's newest-first order,
  as the stall-132 bullet above it).

### Step 4 - READY/server: verified, nothing to change (no commit)

The plan's step 4 is conditional: *if* the serve READY line or /health's capabilities advertise reading-beside
for GLM, make it true under streaming. The greps it names find no such advertisement:

- `src/program/generate.cpp`'s READY print (`:5122-5123`): `READY <max_context> stop pause [multi=<n>]` - the
  words are `stop`, `pause`, `multi=`; the wire contract comment above it (`:5118-5121`) lists them. The INFO
  facts line (`:1171`, the Monitor's) carries no beside figure either.
- `serve/server.py`'s READY parser (`:1738-1760`) reads `stop` / `pause` / `multi=` / `keepread` - no beside word;
  `capabilities()` (`:4002-4010`, what /health carries at `:9294`) is engine / logprobs / images / parallel /
  max_context - no beside key; the web UI's "beside" hits are rate-display comments, not a capability.

So there is nothing to make true: the feature is not advertised on the wire before or after this work, and the
default flip changes no protocol. Adding a new READY word or a capabilities key would be a wire-contract change
beyond the plan's conditional - left for the manager to ask for if wanted. `serve/qfn_engine.py` untouched (the
extraction rule was not engaged; no serve/ file changed at all).

## Tests run and their results (all CPU-only; no GPU touched)

Build (no GPU run): `cmake -S . -B build-bl2 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` (scratch/configure.log), then
`nice -n 19 cmake --build build-bl2 --target maya glm_beside_stream_test glm_model_test -j 16` - **rc 0** at every
step's end, no new warnings (the glm_fast_path.cu 549-D/177-D pair and generate.cpp's missing-field-initializer
pair are pre-existing; the glm_model.hpp change rebuilt every glm_*.cu clean). `MAYA_BUILD_TESTS=ON` as in bl1
(its open question 4).

- `ctest --test-dir build-bl2 -R "glm_beside_stream_test"` - **1/1 passed** (0.09 s; scratch/ctest-step1.log);
  the bl1 unit test, updated for the new default (header comment; truth table unchanged, as step 1 explains).
- `python3 tools/check_hip_compat.py` - **rc 0** after steps 1 and 2 (scratch/hip_compat-step*.log; the docs and
  step 4 add no CUDA names).
- `python3 tools/test_settings_doc.py` - **5 tests OK** (scratch/test_settings_doc-step3.log), after the SETTINGS.md
  rows changed.
- `python3 -m pytest serve -k beside` - **pytest is not installed** (neither the system python3 3.13.5 nor
  /opt/llm/saguaro/.venv), and the serve suite is unittest-based (CI runs it with
  `python -m unittest discover -s serve -p "test_*.py"`, .github/workflows/tests.yml:81-86), so the plan's command
  was run as its unittest equivalents - the two tests whose names carry "beside":
  - `DecodeBesideARead` (serve/test_read_rate_per_second.py:250): **1 test OK**
    (scratch/test_serve_beside.log; the system python3 lacks jinja2 - pre-existing, as in bl1's open questions -
    so the venv's python ran it).
  - `test_jsonl_beside_the_log` (serve/test_turn_metrics.py:199), run as its whole module: **14 tests OK**
    (scratch/test_serve_beside2.log).
- Not run - GPU (the manager's, below): `glm_model_test --selftest` (built, build-bl2/glm_model_test).

Logs under `scratch/`: configure.log, build-step1*.log, build-step2.log, build-final-test.log,
build-glm_model_test.log, ctest-step1.log, hip_compat-step*.log, test_settings_doc-step3.log,
test_serve_beside*.log, merge-bl1.log, commit-step*.log.

## Left for the manager (GPU / card steps - none run here)

1. `glm_model_test --selftest` (build-bl2, from the repo root) - stays green (bl1's bar for the card batch).
2. **The card batch** (the plan's CARD BATCH section): mangonel 4xT4 clock-locked, GLM-5.3-Flash-Maya-L-IQ3_S
   config from the stock setup, own port, own var/sessions-test; and mortar 9070 XT Maya-S-v2 under the mortar test
   protocol. One chat decoding a long answer, then a 64K prompt arrives:
   (a) the decoding chat's tok/s during the read (today ~0 with the switch off),
   (b) the read's time vs a foreground read,
   (c) greedy: the read conversation's first 64 tokens identical / within the KL floor vs the same read alone,
   (d) a save + restore of the read conversation afterwards,
   (e) `SAGUARO_GLM_PREFILL_BESIDE_STREAM` 512/1024/2048 - the start line's `(chunks of C)` confirms each.
   Ship if (a) > 0 with (b) within ~15 %.
3. The opt-out A/B: `SAGUARO_GLM_BESIDE_STREAM=0` behaves as before this work (the read stops the others; bl1's
   report's switch-off bar).
4. HIP: the real gfx1201 build and `python3 tools/hip_syntax_check.py` on the touched files (glm_prefill.cu,
   glm_model.hpp, generate.cpp) - needs ROCm's clang++, not on this host (as in bl1's report).

## Open questions

1. **The base had to be built, not found.** The plan says "Base: saguaro/dev with bl1 merged", but the worktree's
   branch was cut from dev (`22172e69d`) before bl1 landed and carried none of it (no `glm_beside_stream.hpp`, the
   gate still refused every streamed read). The merge of `saguaro/q1-bl1-glm-beside-stream` (`164ea1241`) is that
   base; bl1's five commits arrive as-is, its REPORT-bl1-glm-beside-stream.md with them (tracked; the shared
   exclude only keeps *new* PLAN/REPORT files out).
2. **The branch.** The plan names `saguaro/bl2-glm-beside-stream-on`; the worktree is on
   `saguaro/q1-bl2-glm-beside-stream-on` and no `bl2-` branch exists in the repo - the commits are on the
   worktree's branch (bl1's open question 2, again).
3. **bl1's PLAN.md was unreadable from here.** The plan says to read it first; it is not in this worktree (the
   shared info/exclude lists `PLAN-bl1-glm-beside-stream.md`, and it was never committed). bl1's REPORT (in the
   tree via the merge) summarises the plan's four steps and every site they touched, and stood in for it; nothing
   in bl2's steps needed more.
4. **Step 4 found nothing to change** (above) - the plan's conditional is false on this tree. If the manager wants
   reading-beside advertised (a READY word or a /health capabilities key), that is a new wire contract item: the
   engine's print, serve/server.py's parser and the docs' route list would all move together.
5. **The plan's line numbers drift** (generate.cpp:3928 -> 3998, :1257-1266 -> :1261-1270; glm_prefill.cu:4486-4491
   -> :4506-4529, :2594-2604 -> :2617-2627) - the base moved (bl1's open question 5); every site was located by
   content.
6. **`pf_beside_chunk_` says the planned chunk, not the run one.** The start line's `(chunks of C)` is Tmax after
   the cap (what the knob chose); the layout-fit loop can still shrink a chunk, and the per-chunk stage line shows
   the actual sizes. For the card batch's sweep (e) the cap is the figure that matters - it is what the env sets.
7. **pytest absent.** The plan's `python3 -m pytest serve -k beside` cannot run on this host (no pytest in either
   python); the unittest equivalents CI itself uses were run instead (above). The serve suite needs jinja2, which
   the system python3 lacks and `/opt/llm/saguaro/.venv` carries.