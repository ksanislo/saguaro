# REPORT-bl44-glm-cpu-row-timed

bl44: GLM: the prompt CPU share plans a row's cost timed with the CPU lane, not a fixed 0.05 ms
(upstream #1500, for 1.4). Ported by hand from upstream `f3090dca4` (the PR #1500 commit; its merge
`88d13ab7b` carries the same change - `docs/SETTINGS.md`, `src/core/glm_fast_path.cu`,
`src/core/glm_fast_state.hpp`, `src/core/glm_prefill.cu`, +108/-14 for the PR, the merge's own
resolution +109/-14, no unrelated refactors - read with `git show f3090dca4` / `git show 88d13ab7b`
from this repo's own history) into this tree's layout and `SAGUARO_*` names. Two commits:

| step | commit | what |
|---|---|---|
| 1 | `c6ca56c5c` | the row's cost timed at the cal step (`time_rows`), kept in `FastState::cpu_row_ms` and the cal file's `" row <ms>"` field, backward compatible (an old line re-times only the row); `cal_vals` / `cal_parse` / `cal_put` extracted to `include/maya/core/glm_cal.hpp` + `tests/core/glm_cal_test.cpp` |
| 2 | `053fab878` | the split's first plan starts from the timed row cost (`PrefillState`'s `row_set` / `kRowMs0`); `SAGUARO_GLM_PREFILL_CPU_ROW_MS` still fixes it; the SETTINGS.md row |

mangonel's Xeon E5-2660 v2 (AVX1) is far from upstream's 0.056 ms reference, so a row timed on the
lane - not the fixed 0.05 - is what the split should plan with here. The change is placement-only:
the row cost decides how many rows the CPU takes per layer, so which experts land on the CPU (and
their accumulation order) can differ from the fixed plan, which can shift greedy tokens at the
margins (rounding). The answer distribution must not move; the card batch below measures it.

## What changed

### Step 1 - `c6ca56c5c`

`include/maya/core/glm_cal.hpp` (new, the cal file's format and parse, out of the CUDA translation
unit so the CPU-only test holds them to the file; `namespace maya::core`, all `inline`):

- `cal_vals(c, p, ps, ref, row)` (:22): the line's values. The three timings and the drift reference
  by `"%.4f"` as before; the row's `" row <ms>"` appended only when `row > 0`, after the numbers -
  so a build before the field reads the first numbers and passes over it. Buffer 128 -> 160 for the
  extra field.
- `cal_parse(v, c, p, ps, ref, row)` (:33): the parse of the part after the key's tab. The leading
  numbers by `sscanf("%lf %lf %lf %lf")` (returns 3 or 4; the caller refuses below 3 or a
  non-positive timing), the row by `strstr(" row ")` clamped at 0. A line from before the row field
  parses with `row == 0` - the engine then re-times only the row.
- `cal_put(file, key, vals)` (:41): replace key's line (empty `vals`: drop it), moved verbatim from
  the static in `glm_fast_path.cu`.

`src/core/glm_fast_state.hpp` (:939): `FastState::cpu_row_ms` - the lane's timed cost of a prompt
row beyond `2 x cpu_c_ms` an expert (0: not timed).

`src/core/glm_fast_path.cu` (all inside `Glm5Model::fast_cpu_lane_setup` unless noted):

- The static `cal_put` / `cal_vals` (:3777-3804 before) removed; the header's included and brought
  in with `using maya::core::cal_parse / cal_put / cal_vals` (:85-88), and
  `maya/kernels/cpu/kq_avx512.hpp` included for the row timer's AVX-512 guard.
- `r_ms` joins `c_ms / p_ms / ps_ms` (:4259); the cal line's parse is `cal_parse` (:4286), so an old
  line reads `r_ms = 0` and a new one its `" row"` value.
- `time_rows` (:4321-4377): the row's cost, timed with the prompt path's own kernels on the pinned
  pool - one RAM-tier expert's gate/up and down rows for `kRowCal = 32` tokens
  (`native_quant_act` -> `native_gu_rows_split` (`n_ff / kGu` jobs, `kGu = 32`) -> `native_quant_h`
  -> `native_down_rows_split` (`E / kDn` jobs, `kDn = 64`)), the thread pinned as `time_c` pins it
  (RAII restore), 100 ms of the same work to ramp the clocks, then the fastest of 8 calls:
  `(best - 2 x c_ms) / kRowCal`, floored at 0.005. The constants and the shape are upstream's
  verbatim. Skipped (returns 0) where AVX-512's packed rows take a prompt's experts
  (`kq_avx512_ok()` and the layer's gu/down type is a `kq` one - their cost is `kRowMs0`'s) or on
  EXL3 / a degenerate shape / an empty `cal_all`.
- `r_was = r_ms; r_ms = time_rows();` (:4450-4451) after the packed placement (the row's cost
  depends on the lane's pinning); the `cal_keep` block restores `r_ms = r_was` when the PC keeps an
  earlier timing and it carried a row (:4498); the main `cal_put` writes `r_ms` (:4500); and the
  backward-compatible branch (:4501-4505): a kept line from before the row's cost
  (`cached && !redo && !(r_ms > 0.0)`) times only the row and adds it to the line - the lane's other
  timings stay the kept ones, no full re-time for the row's sake.
- `F->cpu_row_ms = r_ms` and a stderr line naming the override (:4511-4514):
  `glm fast: CUDA<n> CPU lane: a prompt row <r> ms beyond an expert's 2 x <c> (...
  SAGUARO_GLM_PREFILL_CPU_ROW_MS overrides)`.
- `lane_drift_check` (:5374): its reference re-write passes `F->cpu_row_ms`, so the drift path keeps
  the row field.

`tests/core/glm_cal_test.cpp` (new) + `CMakeLists.txt` (:854-862): the CPU unit test of the cal
file's format and parse, registered standalone (`enable_testing`, `add_executable`, the include dir,
`add_test`, `TIMEOUT 60`) with no `maya_engine` and no GPU linked - header-only, like
`file_expert_source_test`. It covers `cal_vals` / `cal_parse` / `cal_put` with and without the row
field, a non-positive row writing no field, a negative row clamping to 0, the `redo` / `node` markers
passing over, a pre-row line parsing with `row == 0`, two numbers and garbage refused, and the file's
replace-in-place (a replaced key's old values gone, another key surviving, empty `vals` dropping the
line). Its temp file is the CWD's `glm_cal_test.tmp`, removed on exit.

### Step 2 - `053fab878`

`src/core/glm_prefill.cu`:

- `PrefillState` (:818-821): `kRowMs0 = 0.05` (the start where the row was not timed - one 3090
  beside 2x Xeon 6152: ~0.056 ms), `row_ms` initialised to it, and `row_set` (the start taken once).
- `prefill_half` (:2570-2575): at the first plan, `S->row_ms = F->cpu_row_ms > 0.0 ? F->cpu_row_ms
  : PrefillState::kRowMs0`, then `row_set = true`. The split's first plan therefore starts from the
  lane's timed row cost; the per-row learn (:3170's `row_ms`, unchanged) then nudges it from the
  prompt's own routed layers as before.
- The split's planning-cost comment (:3170-3172) names the new start. `SAGUARO_GLM_PREFILL_CPU_ROW_MS`
  pre-existed and still takes precedence (`row_env != nullptr ? atof(row_env) : S->row_ms`); only its
  comment changed.

`docs/SETTINGS.md` (:174): the `SAGUARO_GLM_PREFILL_CPU` row's `SAGUARO_GLM_PREFILL_CPU_ROW_MS`
clause now reads "default: timed once with the CPU lane and kept with its timing in
`SAGUARO_GLM_CPU_CAL`, learned from there".

## Fidelity (what was ported, what was adapted, what was not)

- The repeatable-answer machinery was not ported. Upstream's base carries `glmfast::repeatable` /
  `same_answers` / a `rep` flag: it rounds the timed row (`r_ms = round(r_ms * 1e4) / 1e4` under
  repeatable answers) and plans the split from `rep ? row0 : S->row_ms`. This tree
  (`saguaro/dev`, base `ee8f483c3`) has no repeatable mode, so the rounding line and the `rep`
  ternary have no counterpart here; the split keeps `S->row_ms` - upstream's non-repeatable path -
  started from the timed value via `row_set`. The port is upstream's behaviour with repeatable
  answers off. (bl45's open question 1 expected bl44 to carry a `glmpf::lane_first` / `rep` shape;
  it does not, so bl45's two `cpu_base` sites stay as they are.)
- The cal file's format and parse were extracted to `include/maya/core/glm_cal.hpp`. Upstream keeps
  `cal_put` / `cal_vals` as statics in `glm_fast_path.cu` (a CUDA translation unit), which a
  CPU-only test cannot include; the plan's test ("CPU unit test of the cal file read/write with and
  without the new field") therefore needed the seam. `cal_put` moved verbatim; `cal_vals` gained the
  `row` parameter; `cal_parse` is the inline `sscanf` + `" row "` reader factored out of the cal
  reader. A deliberate deviation from upstream's file layout, not a behaviour change.
- `SAGUARO_*` names throughout (`SAGUARO_GLM_CPU_CAL`, `SAGUARO_GLM_PREFILL_CPU_ROW_MS`), per this
  tree's convention (upstream's are `MAYA_*`).
- The merge's own resolution of `glm_prefill.cu` differs from the PR commit's by the `rep` wiring's
  shape at the merge base (`rep ? PrefillState::kRowMs0 :` -> `rep ? row0 :`); the change's logic -
  the timed `row0` as the start, `row_set` once, the split from `S->row_ms` - is the same in both,
  and is what was ported.
- Upstream's EXL3 K4 Xeon w7-3465X ~0.016 ms/row note is not carried into this tree's split comment
  (the comment keeps the 3090 / Xeon 6152 ~0.056 ms figure); a comment only.

## Tests run and their results (CPU-only; no GPU touched, no engine run)

The plan names the CPU unit test of the cal file and the build of saguaro-glm. Run on mangonel:

1. Configure + build of the touched targets, a NEW build dir, `nice -n 19`, CUDA 13.1, sm_75. The
   pinned llama.cpp (`third_party/ggml/VERSION.txt` = `3cf03257f219afbe7334045ff7c6a06ac68c627d`)
   was depth-1-fetched into `scratch/llamacpp` and passed as `MAYA_GGML_DIR` (no full FetchContent
   clone):

   ```
   git -C scratch/llamacpp init && git -C scratch/llamacpp remote add origin \
       https://github.com/ggml-org/llama.cpp.git
   git -C scratch/llamacpp fetch --depth 1 origin 3cf03257f219afbe7334045ff7c6a06ac68c627d
   git -C scratch/llamacpp checkout FETCH_HEAD
   nice -n 19 cmake -S . -B scratch/build-bl44 -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
       -DMAYA_GGML_DIR=scratch/llamacpp
   nice -n 19 ninja -C scratch/build-bl44 -j 32 maya glm_cal_test
   ```

   (`MAYA_BUILD_TESTS` defaults OFF in this tree - there is no `tests/CMakeLists.txt` for the
   default's existence check - so it is passed; `glm_cal_test`'s own block is gated only on the
   file's existence, like `file_expert_source_test`, and registers either way.) Result: 130/130
   steps, `scratch/build-bl44/saguaro-glm` linked (97,875,072 bytes), 0 errors; a rerun answers
   "ninja: no work to do". 48 warning lines, all pre-existing (`exl3.cu` 14, `weights.cpp` 9,
   `glm_fast.cu` 8, `glm_fast_path.cu` 3 - its `w_rq` at :5662 and `g` at :10685, neither in the
   changed regions :85-88 / :4256-4514, `generate.cpp` 3, `shared_expert.cu` 1, `s2_gemv_quads.cu`
   1, `glm_ffn.cu` 1); none from the touched code. The cache confirms `CMAKE_BUILD_TYPE=Release`,
   `CMAKE_CUDA_ARCHITECTURES=75`, the CUDA 13.1 nvcc; ggml at the pinned `3cf0325`
   (`GGML_SYSTEM_ARCH: x86`, `ggml-cpu -march=native`).
2. The cal file test, run one at a time. Standalone first (the header is header-only):
   `g++ -std=c++20 -Iinclude -Wall -Wextra tests/core/glm_cal_test.cpp` compiles warning-free; then
   from the build dir, with the CWD under `scratch/` so its temp file stays in the worktree:

   ```
   nice -n 19 ./scratch/build-bl44/glm_cal_test          # from scratch/
   -> "glm_cal_test: all passed", rc 0, no glm_cal_test.tmp left
   nice -n 19 ctest -R glm_cal_test --output-on-failure  # from scratch/build-bl44
   -> Test #61: glm_cal_test ... Passed 0.01 sec; 100% tests passed, 0 failed out of 1
   ```

3. The committed diff read line by line against upstream `f3090dca4` / `88d13ab7b` (`git show`),
   and the cal line's four cases walked through: no file (full time + row), an old file (lane kept,
   only the row timed - the `else-if`), a new file (everything kept incl. the row), redo (full
   re-time, `cal_keep`, the row going with the kept timing).

Not run, and why: the plan names no GPU test and no HIP build for this task (the row timer is host
code over the CPU kernels; no CUDA/HIP API call is added, and this ROCm-less host cannot run a HIP
syntax check - as bl45 / bl47 noted). The card batch below is the manager's; no GPU was run here.

## The manager's card batch (the plan's; mangonel, est 1-1.5 h)

mangonel's GLM on its card with the CPU lane active, 32K and 65K reads, the row cost timed (the
default) vs fixed at 0.05, interleaved x3, clock-locked; a short KL. No GPU was run here; the config
path and the model are the manager's (the run's `exe` must name the new build - `SAGUARO_TEST_EXE`
per tools/card_tests/cardrun.py, which gives the test copy its own log / sessions and drops the
api_key):

```
# mangonel: the branch's engine (a NEW build dir; the report's build above is exactly this)
nice -n 19 ninja -C scratch/build-bl44 -j 32 maya

# clock lock (the house's; mangonel's GLM card) - lock before each arm, as the practice is
sudo nvidia-smi -lgc <mangonel GLM card's clock>,<same>

# arm T - the row cost TIMED with the lane (the default): a test copy of mangonel's GLM config
SAGUARO_TEST_EXE=$PWD/scratch/build-bl44/saguaro-glm \
  python -m serve.server --config <mangonel GLM config> --port 8091
# arm F - the row cost FIXED at 0.05 ms: the same config and engine, the row cost fixed
SAGUARO_TEST_EXE=$PWD/scratch/build-bl44/saguaro-glm \
  SAGUARO_GLM_PREFILL_CPU_ROW_MS=0.05 \
  python -m serve.server --config <mangonel GLM config> --port 8092
```

Per arm and prompt size (32K, then 65K), interleaved T F T F T F (x3):

- The read's tokens/s from the engine's own `glm prefill: <n> tokens in <ms> ms (... <tok/s>), <c>
  chunk(s) of <n>` line (glm_prefill.cu:5238). The claim is a faster 32K / 65K read where the fixed
  0.05 over-shared the CPU on this AVX1 lane - the plan's reason for the port (mangonel's E5-2660 v2
  is far from upstream's 0.056 ms reference).
- Arm T's engine log must show `glm fast: CUDA<n> CPU lane: a prompt row <r> ms beyond an expert's
  2 x <c> ...` (glm_fast_path.cu:4513), and the cal file (`SAGUARO_GLM_CPU_CAL`; mangonel's is
  /opt/llm/var/<model>/cpu-lane-cal.txt) must carry the line's `" row <r>"` field. Arm F plans at
  0.05 until its per-row learn moves it.
- Greedy 256 identical between the arms. Tokens may differ at the margins (the placement-only
  rounding the SETTINGS row and this report name); if they do, a short KL against the fixed arm's
  output must show the distribution unmoved (the manager's KL harness).
- Backward compatibility, once: seed a pre-bl44 cal line (the three timings, no `" row"` field),
  start arm T - the engine must time only the row and append the field, keeping the lane's other
  timings (the `else-if` at glm_fast_path.cu:4501), not re-time the whole lane.

## Open questions

1. Whether the timed row cost actually beats fixed 0.05 on mangonel's 32K / 65K reads is the card
   batch's number - the port's claim, unmeasured here (no GPU run). The plan's premise (the AVX1 lane
   is far from 0.056 ms) says it should; the batch says by how much.
2. `time_rows` adds ~100 ms of warm-up plus 8 row timings to `fast_cpu_lane_setup`, once per start
   (and once per old cal file, via the `else-if`). On this lane's ~0.25 ms/row class that is well
   under a second; the card batch can confirm from the log's timestamps that the start-up cost is
   acceptable.
3. `kRowCal = 32` / best-of-8 / the 0.005 floor are upstream's constants, unmeasured on this lane;
   whether a larger `kRowCal` steadies the AVX1 timing is the batch's, if the first timing looks noisy.
4. The AVX-512 skip (`kq_avx512_ok()` with a `kq` gu/down type) leaves `cpu_row_ms = 0`, so the
   split falls back to `kRowMs0` there - as upstream. mangonel is AVX1, so the timed path is the one
   it takes; a packed-rows box would not exercise it.
5. CHANGELOG: the plan names only the SETTINGS row, so no CHANGELOG line was added - the 1.4 release
   notes can carry it at merge (as with bl42 / bl45).

## House notes

- Committed per the plan (`c6ca56c5c` step 1, `053fab878` step 2), `git add` naming the files only;
  no attribution lines (no Co-Authored-By / Claude-Session / Assisted-by).
- This report force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way for
  the task's report, per the run's instructions, which win over the plan's "never commit REPORT/PLAN"
  rule); the PLAN file stays uncommitted per the plan's rule.
- `scratch/` holds the build (`scratch/build-bl44`), the depth-1-fetched llama.cpp
  (`scratch/llamacpp`), the configure / build logs and the test's temp file - all gitignored, none
  committed. No GPU run, no engine run, nothing outside the worktree.