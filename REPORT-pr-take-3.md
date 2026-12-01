# PR-take-3: the TAKE NOW list of REPORT-pr-eval-3, applied to dev (1.2.5), 2026-12-01

Branch `saguaro/q1-pr-take-3`, base `b48fcafa2`. Four PRs taken, one commit each, the upstream author kept, the
house message style, no forbidden trailers. Nothing was run on a GPU: this fence has no nvcc and no ROCm, so the
GPU builds and checks named by the plan are listed as owed to the manager (they are exactly the ones pr-take-2
left owed for the same reason). Every test run here is CPU-only, one module at a time.

## Base check first (the plan's "skip what v1.1.88 already carries")

`git merge-base --is-ancestor v1.1.88 HEAD` - **false**: u88 (v1.1.88) is still on `saguaro/q1-u88-merge`, not
merged into this base - the R2 review's M1 (its `468940246`) is still open, and this take ran on the pre-u88 dev
the plan assumed merged. `--is-ancestor origin/pr/<n> HEAD` for #1417 #1413 #1428 #1412: all false, and the
content check agrees (`src/kernels/cuda/glm_dense_mv.cuh` absent, no `DS4_EXL3_NT` or `GLM_DENSE_MV` anywhere,
no markup-rejection gate). So **nothing was skipped**: all four were taken.

## The commits (apply order)

1. `75817c477` **upstream #1417** (author yezeguang) - `src/ds4/ds4_pool.hpp`, the single hunk applied clean: the
   idle spin reads the steady clock every 256th spin only (the vDSO `clock_gettime` each iteration was a third of
   the lane's samples). No setting, timing only; the wake check still sees a new batch on the spin that loads it.
2. `bd2014e1d` **upstream #1413** (author Kanorin) - new `src/kernels/cuda/glm_dense_mv.cuh` (445 lines) + the
   two `glm_fast.cu` hunks, applied clean with `git apply -3`; `MAYA_GLM_DENSE_MV` renamed to
   `SAGUARO_GLM_DENSE_MV` (the two code sites, the header comment, the log line); `MAYA_GRID_CONSTANT` and
   `MAYA_USE_HIP` stay (internal macros the rename layer keeps - `MAYA_USE_HIP` is on its ALLOW list, and dev's
   own `glm_fast.cu` defines the first). The `docs/SETTINGS.md` row went in by hand at the upstream position
   (right above `SAGUARO_GLM_PREFILL_TAIL_SKIP`; the PROMPT_DSA rows it sat between upstream do not exist in our
   table). The gate - sm_80+ and a 163,840 B shared-memory opt-in per card - keeps every current Saguaro card
   (T4, P40, V100, AMD) on mv's kernels; `SAGUARO_GLM_DENSE_MV=0` gives them back.
3. `5220e5e2c` **upstream #1428** (author Josef Gattermayer) - `src/kernels/cuda/exl3.cu` applied clean, the
   `DS4_EXL3_NT` section applied verbatim into our `docs/SETTINGS.md` (the MV1-section anchor survived verbatim
   in our copy). The env name keeps its upstream spelling - it carries no `MAYA_` prefix - and
   `rename_upstream.py --check` passes over it. One adaptation: our `exl3.cu` had no `<string>` include and the
   new per-device name uses `std::to_string`, so the include was added. Default off = the same kernels compiled
   as before; the NT forms are HIP-only (`#if defined(MAYA_USE_HIP)`), CUDA untouched.
4. `e8fc36dc4` **upstream #1412** (author J) - hand port onto our diverged serve pair. `serve/frontend.py`:
   `_TOOL_PROTOCOL_MARKUP`, the `reject_tool_protocol` init flag, `sunknown` in `_reset_scan`, `scheck_unknown`
   in `_start_call` (our schemas read `(v or {}).get("type")` directly - no `_declared_type`/unions layer here),
   `_raw_prefix`, the held prefix in the GLM `between` branch, and the two value sites (`_scan`'s raw arm and
   `_close_scan`). `serve/server.py`: the gate with the **glm_effort half only** (`glm_dsa` is not a Saguaro
   template - same note as the `quoted_think_end` line above), `_api in ("openai", "web")` as upstream.
   `serve/test_server.py`: the PR's `GlmToolProtocol` class, verbatim except that the script's end-of-turn token
   is the `IM_END` constant of `serve/server.py` joined onto the f-string instead of the literal - semantically
   identical (same `encode(..., parse_special=True)` ids); no literal of it is written in this pass. The
   ValueError -> 400 / stream-error-chunk path is the tree's existing one (`serve/server.py`'s
   `except ValueError` at the request loop, which #1395's strict path already drives). The generated
   `serve/qfn_engine.py` was re-derived with `tools/saguaro/extract_qfn_engine.py`: **byte-identical** (153
   definitions) - engines/qfn was not touched.
5. `5e77d601e` **CHANGELOG** 1.2.5 draft: one line per user-facing change - #1417 and #1428 in
   DeepSeek-V4.1-Flash, #1413 in GLM-5.3-Flash, #1412 (the Fix) in Server, Monitor and tools. Each says what
   stays unchanged; none changes an answer.

Files changed overall: `src/ds4/ds4_pool.hpp`, `src/kernels/cuda/glm_dense_mv.cuh` (new),
`src/kernels/cuda/glm_fast.cu`, `src/kernels/cuda/exl3.cu`, `docs/SETTINGS.md`, `serve/frontend.py`,
`serve/server.py`, `serve/test_server.py`, `CHANGELOG.md`.

## Tests run (CPU only, one module at a time)

- `tests/ds4_pool_test.cpp` (`g++ -std=c++17 -O2 -pthread -I src/ds4`, per its header line): **all passed** -
  run against the tree after #1417.
- `serve.test_server`: **215 OK**, including the ported `GlmToolProtocol` (run again alone: OK - all five cases
  x stream/non-stream: the closed-schema and unclosed-value smuggles get the 400 / error chunk naming the field,
  the valid call, the plain extra field and the open schema keep their arguments).
- `serve.test_inkling2_frontend`: **45 OK** (skipped=1).
- `tools/check_hip_compat.py`: clean after #1413 and after #1428.
- `tools/saguaro/rename_upstream.py --check` over every touched path: clean.
- `tools/saguaro/extract_qfn_engine.py`: re-derives `serve/qfn_engine.py` byte-identical.
- **tests.yml python job on a clean checkout** (`git archive HEAD | tar -x` into `scratch/checkout`, the venv
  Python, each step as the workflow writes it, logs under `scratch/`): `check_hip_compat` OK; `glm_memory_test`
  OK; `ds4_cpu_prepare_rows_test` and its stub OK; `ling_unit_test` ALL PASSED; `hy4_tp_summer_test` PASS;
  Server tests (`unittest discover -s serve -p "test_*.py" -t .`): **Ran 1364, OK (skipped=16)**; Installer and
  tools tests (`discover -s tools`): **Ran 1542, OK (skipped=84)**. CI's sparse llama.cpp checkout
  (gguf-py / mtmd) does not exist in this fence, so the handful of patch tools tests that need it skip - within
  the 84.

## GPU / toolchain list for the manager (nothing GPU was run or even compiled here)

- Build **saguaro-ds4** with #1417 in it (`cmake -DMAYA_ENABLE_CUDA=ON` fails at configure here: no
  CMAKE_CUDA_COMPILER; recorded, like pr-take-2's "no nvcc/ROCm here").
- #1413: an **sm_75 build of glm_fast.cu** (the author's compile claim) and `tools/hip_syntax_check.py` for the
  touched TU set - the header itself is CUDA-only and check_hip_compat passes, but the HIP compile of
  glm_fast.cu should still run on a ROCm box.
- #1428: `tools/hip_syntax_check.py` on `src/kernels/cuda/exl3.cu` (the new NT template arms are HIP code).
- #1428: **9070 XT (gfx1201) A/B** of `DS4_EXL3_NT=1/2/3` (outputs identical, tok/s) before any config turns it
  on - the author's figures are gfx11 and RDNA4 maps the builtin to different cache controls (pr-eval-3 OQ6).
- #1413: an sm_80+ box A/B (+ the author's KL/top-token identity check) only if such a card ever joins -
  inert on the current fleet either way.
- #1417: the lane's profile should now show the vDSO clock read gone (perf only, answers untouched).

## Open questions

1. **u88 lands after this take, not before**: the plan assumed a post-u88 base. When `saguaro/q1-u88-merge`
   merges, these files sit in its diff area - `exl3.cu`, `docs/SETTINGS.md`, `serve/frontend.py`,
   `serve/server.py` - and the merge should re-check the four hunks (the SETTINGS rows and the serve gate
   included).
2. **Commit messages**: upstream #1413/#1428 carry a `Co-Authored-By: Claude Opus 5.5` trailer this fence
   forbids, and their bodies name `MAYA_*` / `maya.sh`; the kept-author commits therefore carry house messages
   with the substance (gate, defaults, owed items), and the verbatim upstream messages are preserved under
   `scratch/prs/pr<n>.msg` (with the diffs) for the merge review.
3. `serve/test_server.py` has its `if __name__ == "__main__"` block in the middle of the file (pre-existing);
   the ported class was appended at EOF, where CI's discovery - the way the file is really run - is unaffected.
4. The plan's ds4 ask says "build saguaro-ds4" - owed (no toolchain); the named CPU test of that step passed,
   so the port itself is verified to the depth this fence allows.
