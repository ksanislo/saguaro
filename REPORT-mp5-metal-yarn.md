# MP5 (1.2.6, Mac) - YaRN for the QFN Metal engine, so the Mac menu reaches 1M (the parity rule)

**Verdict: done as the plan's two-step route (g13's open question 1, first half).** The Metal window now builds
its rotation table from the process's resolved rope scaling - the CUDA engine's YaRN math exactly, shared as one
header so the two cannot drift - and `saguaro.py`'s Mac menu offers 512K and 1M, writing the YaRN triple into a
past-262K Mac config. The table's values are gated on any CPU (`qfn_metal_yarn_table_test`, 15 checks); the menu,
the writer and the `--context` guard are gated in `tools/test_setup_qfn.py` (`MacContextMP5`, 6 tests). g13's
item 3 went with the table (the eager 64 -> 256 MiB table is gone; the 1M ceiling costs what 262K costs at load).
Item 2 - the elastic per-conversation switch - is NOT here: the Mac rotates one level per process, statically
(no K re-rotation; `stubs_saguaro.cpp`'s `yarn_step` entry points stay `missing()` stubs, exit 86), and both the
engine and METAL.md say so. No Metal engine was built or run here (impossible in this worktree, as in every MP
round); no GPU was touched.

## What CUDA does, read line by line (the contract MP5 mirrors)

- **The table IS the scaling.** `rope.hpp:14` - the rotation kernels read cos/sin and cannot tell a scaled table
  from an unscaled one. CUDA builds it in `src/kernels/cuda/rope.cu:78-103` (`build_rope_table_range`): float64
  `inv = base^(-2i/n)`, `extrap = p * inv`, `interp = freq_scale * extrap`, the correction `ang = interp *
  (1 - ramp) + extrap * ramp` with `ramp = rope_yarn_ramp(cd0, cd1, i) * ext_factor`, and the mscale folded into
  the single float32 cast (`cos(ang) * ms`). `None` takes `rope_rows` (`rope.cu:56-67`), the pre-scaling loop
  verbatim. The host-side re-statement the Metal link already carried is `setup_host.cpp:126-150`.
- **The config**: `include/strata/kernels/rope_scaling.hpp` - `freq_scale()` (79-82), `mscale() = attn_factor *
  (1 + 0.1 * ln(1/freq_scale))` when correcting (87-90), `corr_dims` in pair indices (95-100), the ramp with
  ggml's 0.001 denominator floor (136-140), the one validity rule (169-184), the one-writer-before-capture rule
  (186-191). Resolved once from CLI + GGUF in `generate.cpp:4231-4314` and set at 4314, before any session.
- **The elastic switch (CUDA-only, g13 item 2 - not mirrored)**: `SAGUARO_YARN_ELASTIC=1` puts the process at
  plain RoPE and remembers the YaRN config (`generate.cpp:4315-4350`, the Metal refuse arm now at 4316-4325); a
  conversation picks its level at admission (`17828`, `17925`, `18174`) and moves ONCE, before a read past
  `yarn_thr = --yarn-orig-ctx` (default 262144) or before the reply window that would write past it
  (`23006-23032`, `23610`, `24348`, slots `15390-15415`). `yarn_move` (`15344-15379`) re-rotates its stored K
  with `qsa_rope_move` -> `kv_q8_rerotate` / `kv_f16_rerotate` / `idx_pooled_rerotate` / `rope_plain_rows`
  (`include/strata/kernels/yarn_step.hpp:16-31`, `src/kernels/cuda/yarn_step.cu`, `layer.cpp:2449+`) and rescales
  its checkpoints' spare. **Yes, CUDA re-rotates the cached K** - and that is exactly the piece a Mac cannot do
  without new MSL kernels, so MP5 is static: one level for the whole process, decided at load. The gate at
  `generate.cpp:4327-4329` (native rope + native indexer + int8/k8v4/f16 K) was only accidentally unsatisfiable
  on a Mac (`--native` sets both booleans, `3835`; the default `--kv fp16` is not the `"f16"` the gate asks for);
  it is now unsatisfiable on principle: a `SAGUARO_GPU_METAL` arm refuses the variable outright.

## What changed

1. **`engines/qfn/include/strata/kernels/rope_table_rows.hpp` (new)** - `RopeTableRows::resolve(RopeScaling)` +
   `pair(pos, i)` : the row arithmetic of `rope.cu:78-103`, one definition, float64 with a single cast, for
   every builder that fills a table in its own layout (rope_neox_pair's rule, `rope.hpp:27`). Unscaled is
   `rope_rows` bit for bit: `freq_scale`/`mscale` are exact `1.0` multiplies.
2. **`engines/qfn/metal/src/engine/window.cpp`** - `Window::init` resolves `strata::kernels::rope_scaling()`
   (set once by `generate.cpp:4314` before any session; the CUDA table answers to the same struct), keeps the
   file's own `qwen4exp.rope.freq_base` for `none` (`generate.cpp:4253` resolves the same GGUF key, so the two
   agree - only scaled types take the resolved base), prints one load line naming the level, and fills `cs_`
   through the new header instead of the old plain loop. `cs_` and `mrope_` (g13's item 3) take
   `cx_->alloc_lazy` (`mtl_rt.mm:194`, the K/V's own backing) and the rows fill in `kCsRowStep = 32768` steps
   from `mrope_sync`, the call every entry point already makes before launching over cells `[c0, c0 + n)`
   (`run` 1398, `mtp_prefill` 2291, `mtp_draft` 2340, `prompt_chunk` 2561, `pc_chunk` in
   `prompt_chain.inc:114`) - interleaved MRoPE keeps `t, h, w` within the cell range, so the same call covers
   the picture path. The four kernel bindings (`window.cpp` `Arg::B(cs_)` x3, `prompt_chain.inc:236`) and the
   `.metal` kernels are untouched: they read the table's values, not its recipe.
3. **`engines/qfn/src/program/generate.cpp`** - the elastic block grows a `SAGUARO_GPU_METAL` arm: one printed
   refusal ("one table for the whole process ... the configured scaling stays in force"), the CUDA/HIP arm's
   text byte-identical in the `#else`.
4. **`saguaro.py`** - `QFN_METAL_CONTEXTS` gains 524288 and 1048576; `set_up_qfn_metal` writes
   `--rope-scaling yarn / --rope-scale ctx/262144 / --yarn-orig-ctx 262144` past 262144 and NOTHING at or below
   it (no elastic on a Mac: a 32K config carrying "factor 4" would rotate its whole run at the 1M factor), says
   the same in its ok-line, and grows the CUDA path's C18 guard to the Mac (g13's item 4): a past-262144
   `--context` must be a whole 64K step up to `QF.CONTEXT_MAX`, refused before any line prints. The recommendation
   (32K at 32 GB, 64K at 96 GB+) and the env are unchanged; `SAGUARO_YARN_ELASTIC` is not written, ever.
5. **`engines/qfn/tests/program/qfn_metal_yarn_table_test.cpp` (new, registered in `engines/qfn/CMakeLists.txt`
   beside `batch_gate_test`)** and **`tools/test_setup_qfn.py` (`MacContextMP5`)** - see Tests.
6. **`docs/METAL.md`** - the QFN context line rewritten for the engine that reads the config, the static-vs-elastic
   and memory paragraphs, and Ken's card step.

## Tests (one module at a time, CPU only; no GPU, no engine, no Metal)

- `scratch/qfn_metal_yarn_table_test` (the new C++ test, `g++ -std=c++20 -O1 -Wall -Wextra -Werror
  -Iengines/qfn/include`): **15 checks OK, 0 failures** - none == `rope_rows` bit for bit through the Metal's
  interleaved store; yarn 4 / 1.5 / 8 == `build_rope_table_range` planes pair for pair; `freq_scale` 1/4 and
  mscale `1 + 0.1 ln 4`; `cos[pos 0][pair 0] == mscale, sin == 0`; at 1M pair 0 extrapolates, pair 31
  interpolates; the observability check; linear's `p == none @ p/4`; `262144 x 4 == 1048576`; corr dims ordered.
  (It transcribes CUDA's lines as its reference - spec against spec, the `rope_parity.cpp` check-4 discipline -
  and compiles the SAME header the window fills from.)
- `tools/test_setup_qfn.py`: **163 OK (skipped=1)** - 157 at HEAD plus the 6 new `MacContextMP5`: the menu IS
  `QFN_METAL_CONTEXTS = [16K..262144, 524288, 1048576]` with the CUDA menu's top; a 1M Mac config carries the
  triple (`--rope-scale 4`) and never `SAGUARO_YARN_ELASTIC`; 512K writes 2, 384K writes 1.5; at or below
  262144 the config says nothing about scaling; 999999 / 262208 / 1114112 are refused before any context line;
  the 32K/64K recommendation still stands.
- `tools/test_maya_metal.py`: **26 OK** (the Mac setup module, unchanged by MP5).
- `generate.cpp`: `-fsyntax-only` through `metal_compat` with `-DSAGUARO_GPU_METAL=1 -Wall -Wextra` - same two
  pre-existing warnings as at HEAD (`w` at 16645, the shim's 704 case), none new; no unused-`yarn_rows` warning.
  The CUDA/HIP arm is character-identical (diff-verified); no CUDA compile here (this worktree cannot build the
  engine - no toolchain pin, as every MP round reported).
- `py_compile saguaro.py tools/test_setup_qfn.py`: clean. The new test compiles with `-Werror`.

## Every Metal-side line that could NOT be compiled here

No Metal-C++ headers exist in this worktree (MP4's standing caveat), so all of the `window.cpp` diff is
uncompiled: the two `#include`s; the `mrope_` comment; `kCsRowStep`, `cs_filled_`, `cs_par_`, and the whole
`cs_fill()` body (`cap`, the clamp, the step rounding, the `cs_.as<float>()` write loop); the `cs_fill(...)`
line inside `mrope_sync`; `cs_ = cx_->alloc_lazy(...)` and `mrope_ = cx_->alloc_lazy(...)`; and the init block -
`RopeScaling& sc = strata::kernels::rope_scaling()`, `RopeTableRows::resolve`, the `none` base override, the
`fprintf`, `cs_filled_ = 0`, `cs_fill(1)`. The header those lines use IS compiled here (the CPU test), and
`generate.cpp`'s new arm passed the Metal-view syntax check. Nothing else on the Metal side changed:
no `.metal` kernel, no MSL, no `setup_host.cpp`, no `stubs_saguaro.cpp`.

## GPU / Mac tests for the manager (nothing here ran any of them)

1. The Metal build: `cmake --build build-metal` + `ctest --test-dir build-metal` (first compile of the
   `window.cpp` diff above), plus a CUDA/HIP build's `ctest` (the new `qfn_metal_yarn_table_test` ctest entry).
2. Ken's g13 check, as METAL.md's block: a 262144 start, note the load's memory line; `--setup --context
   1048576` (and `--context 999999` refused); the start's line stands unchanged with the new
   `strata metal: the rotation table follows the config's rope scaling: yarn, factor 4 ...` line; then a
   300K-token read with a needle near its end (`tools/needle_bench.py --lengths 300k --depths 90`) - needle
   found, answer coherent past 262144, decode streaming.
3. The negative controls: a 32768 config logs NO rotation-table line and answers as before (plain table);
   a hand-set `SAGUARO_YARN_ELASTIC=1` in a Mac config prints the refuse line and answers anyway.
4. The lazy tables under real use: a long decode that crosses a 32768-row fill boundary (no wrong token, no
   stall beyond one step's fill); a picture conversation (the lazily-backed `mrope_` read through the vision
   path); a checkpoint/park restore whose next window lands far above the filled rows; `--parallel 2` with the
   two chats at very different positions (one table, absolute positions - correctness, not slots).
5. `--bench` beside a 1M config (the tables' first-fill cost is ~10-60 ms a step, host-side; expect it at the
   crossing, not per token).

## Open questions

1. **Full elastic parity** (g13 item 2): MSL re-rotation kernels over the window's int8 K + per-conversation
   levels + a Mac-reportable native gate + `generate.cpp`'s real elastic arm. MP5 is the two-step route's first
   step; the docs carry "YaRN from the first token" until it lands.
2. **CHANGELOG**: the 1.2.6 section should say the Mac menu reaches 1M with static YaRN (the merge-time job -
   no CHANGELOG line was invented here).
3. **The dashboard on a Mac config**: `qfn_engine.set_context` already follows the factor for any config
   carrying the triple (`serve/qfn_engine.py:1206-1213`, backend-agnostic), so a slider move 256K -> 1M writes
   the right factor - but the Mac's static level means a slider to 512K changes the rotation of SHORT chats too.
   Worth a UI word? (No serve change made.)
4. **Park/restore across backends past 262K** - g13's open question 3, unchanged: a CUDA-saved YaRN session and
   a Mac's static YaRN agree on the level but CUDA's per-conversation history was plain below 262K; the
   conversation-park story still wants its sentence.
5. **The fill step** (32768 rows, aligned): sized from CUDA's elastic start, never measured on a Mac - if the
   first crossing shows on `--bench`, the step is the knob.
6. **Table parity beyond the values**: the Mac fills rows on demand; CUDA builds the whole table at
   `session_init`. Same values, different memory behaviour by design - if a future gate compares engines by
   resident bytes rather than by answer, the Mac wins at 1M and loses nothing to say.

## Files

- changed: `engines/qfn/metal/src/engine/window.cpp`, `engines/qfn/src/program/generate.cpp`, `saguaro.py`,
  `engines/qfn/CMakeLists.txt`, `tools/test_setup_qfn.py`, `docs/METAL.md`
- added: `engines/qfn/include/strata/kernels/rope_table_rows.hpp`,
  `engines/qfn/tests/program/qfn_metal_yarn_table_test.cpp`, this report
- commits: part 1 engine `85d991c14`, part 2 setup `11b71fb3c`, part 3 tests `1e535fa43`, part 4 docs `af4474007`
