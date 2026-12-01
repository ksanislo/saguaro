# Code review - MP5 (1.2.6, Mac): YaRN for the QFN Metal engine (PLAN-mp5-metal-yarn.md / REPORT-mp5-metal-yarn.md)

**Verdict: MERGE-WITH-NITS.** The shared table math is verified bit-exact against CUDA's spec on this CPU,
the OFF path is byte-identical and silent, the CUDA/HIP arm of generate.cpp is textually untouched, the setup
writer/guard is tested where it runs, and every number the report claims reproduced here exactly. Nothing in
the diff needs a code change before merge; the nits below are doc/comment-level, and the standing risk is the
one every MP round carried: the whole `window.cpp` diff has never seen a compiler and is gated on Ken's first
Metal build.

## What I checked and what reproduced

- Diff read in full: `git diff d088540b..HEAD` = 9 files (the 7 the report's Files section lists, plus the two
  report/review artifacts); no file outside that list touched.
- **The math is CUDA's, line for line.** `rope_table_rows.hpp:62-72` (`pair`) vs `rope.cu:88-100`
  (`build_rope_table_range`): same `inv = pow(base, -2i/n)`, same `extrap`/`interp`, same ramp mix
  (`rope_yarn_ramp((float)lo,(float)hi,i) * ext_factor`), same single float32 cast with the mscale folded in.
  `resolve()` (rope_table_rows.hpp:44-58) matches the builder's gate (`correct = ext_factor != 0`,
  rope.cu:83) and `rope_scaling.hpp`'s `freq_scale()`/`mscale()`/`corr_dims()` (rope_scaling.hpp:79-100);
  `None` short-circuits before the knobs exactly as rope.cu:79-82 does. The setup_host.cpp:126-150 restatement
  agrees with both. Report citations spot-checked and correct (rope.cu:78-103 / 56-67; generate.cpp:4231-4314
  resolve, :4315 env gate, :4327-4329 CUDA gate; serve/qfn_engine.py:1206-1213 backend-agnostic factor;
  mtl_rt.mm:194 alloc_lazy; stubs_saguaro.cpp:67-77 yarn_step `missing()` stubs, exit 86 via missing.cpp:22).
- **OFF is unchanged, byte for byte.** For `None`: `freq_scale`/`mscale` are exact `1.0` multiplies
  (rope_table_rows.hpp:46-47 keep 1.0/1.0; `1.0*x` and `cos*1.0` are exact in IEEE double/float), and
  window.cpp:662 keeps the file's `qwen4exp.rope.freq_base`, so the filled rows are the table the old loop
  (deleted window.cpp:617-623 old-side) built. The load line (window.cpp:664-669) prints only when
  `type != None`, so a plain Mac config gains no output; generate.cpp's refuse arm lives inside
  `#if defined(SAGUARO_GPU_METAL)` (generate.cpp:4316-4325) and the CUDA/HIP text is diff-verified identical
  in the `#else`; `yarn_rows` (generate.cpp:3887,4341) simply stays false on Metal, so every elastic reader
  (15382, 17828, 23029, ...) stays inert there. saguaro.py writes no `--rope-*` and no `SAGUARO_YARN_ELASTIC`
  at or below 262144 (saguaro.py:8931-8937), keeping those configs byte-identical.
- **Lazy-fill coverage (the part I audited hardest).** Every kernel that reads `cs_`/`mrope_` is
  `qsa_prep`/`qsa_attn` (window.cpp:1112, 2171, 2688, prompt_chain.inc:236), built only by paths that call
  `mrope_sync` first with a range covering the rows read: `run` 1398 (pos0, Tn; the cache-hit patch at 1405
  pads n_tok to MAXT for kind==1 = the **merge** only, per the kind table at window.cpp:352 - and
  `qsa_merge`/`qsa_attn` never read `cs_`/`mtab`), `mtp_prefill` 2291, `mtp_draft` 2340 (p, a+max_steps+1),
  `prompt_chunk` 2561, `pc_chunk` prompt_chain.inc:114. `qsa_prep` reads `cs` at `absp` and at
  `mtab[absp*3+p%3]` (qsa.metal:71-77) for `absp` in [pos0, pos0+n) only; `cs_fill(std::max(0, c0+n))`
  (window.cpp:502) fills rows up to round-up(c0+n) and the mtab memcpy covers [c0&~3, min(max_cells_, c0+n))
  (window.cpp:504-505) - both supersets of the read range. M-RoPE row indices stay covered because
  mrope.hpp's values are `t=p, h=p+y, w=p+x` with `y, x <= o` for the cell's image offset `o`
  (mrope.hpp:6-16), so every value is <= its cell index; text-after-an-image continues at
  `p + max(nx, ny)` <= cell. So every GPU read of `cs_`/`mrope_` lands on rows the host wrote earlier in the
  same call - no read of an untouched `alloc_lazy` page (the mtl_rt.h:96-98 "nothing reads before writing"
  contract holds). `cap = max_cells_ + 16` equals the buffer's row count because `max_cells_ = MAXC` is set
  once at window.cpp:607, before the allocs at 617/625, and never rewritten.
- **Locks/threads/stdout.** No new lock, so no nested acquire; `cs_fill`'s unguarded `cs_filled_` shares the
  exact serialization that already guarded `mrope_sync`'s memcpy before MP5, and it only ever writes rows
  above `cs_filled_` (never rewrites a row a launched window could be reading). The two `std::thread` pools
  in window.cpp (703, 1956) are weight-conversion workers; they do not touch `cs_`/`mrope_`. Both new prints
  go to `stderr` (`strata metal: ...` window.cpp:664, `saguaro generate: ...` generate.cpp:4322), matching
  every neighbour line; the refuse-before-print ordering in saguaro.py is the guard at 8850 before the
  `ok("context: ...")` at 8855.
- **Generated file / paths / secrets.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` have empty
  diffs (no generator question arises). No absolute paths outside the repo, no secrets: diff-wide grep clean.
- **Runs (one module at a time, CPU only, no GPU, output under scratch/):**
  - `g++ -std=c++20 -O1 -Wall -Wextra -Werror -Iengines/qfn/include
     engines/qfn/tests/program/qfn_metal_yarn_table_test.cpp` -> `scratch/qfn_metal_yarn_table_test`:
    **15 checks OK, 0 failures** - reproduces the report. The test compiles the same header the window fills
    from, transcribes rope.cu:78-103 independently as its reference (spec-vs-spec, rope_parity's discipline),
    and its "none == rope_rows bit for bit" check is a real gate on the OFF path.
  - `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_qfn`: **Ran 163, OK (skipped=1)** -
    reproduces (157 + the 6 new `MacContextMP5`, which drive the real `set_up_qfn_metal`).
  - `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_maya_metal`: **Ran 26, OK** - reproduces.
  - I did not re-run the report's `-fsyntax-only` Metal-view pass on generate.cpp (not a test module the plan
    names; the diff there is 11 lines and textually reviewed instead).

## Findings

1. **(Medium, standing) Every line of the window.cpp diff is uncompiled here.** As disclosed in the report's
   own section: the includes, `kCsRowStep`/`cs_filled_`/`cs_par_`/`cs_fill`, the `mrope_sync` call, both
   `alloc_lazy` swaps and the init block have never been through a compiler (no Metal-C++ headers in this
   worktree). The math they use IS compiled (the CPU test), `fprintf` argument counts and `%.6g` types check
   by hand, and `<algorithm>/<cmath>/<cstdio>` are all already included (window.cpp:31,33,34) - so the risk is
   a compile error, not a wrong number, and only Ken's Metal build closes it. (Report already lists every
   such line accurately; the list matches `git diff` line for line.)
2. **(Low, comment) The lazy-fill safety rests on one invariant that no test guards:** `qsa_prep`'s `n_tok` is
   never patched past the real `Tn` (only `qsa_merge` is, window.cpp:352 kind table + 1405). If a future
   change padded `qsa_prep`'s rows, the kernel would read `cs_`/`mtab` past `mrope_sync`'s range - zeros
   today, unbacked pages for `mtab` since MP5. The window.cpp:499-502 comment should name this ("cached
   windows pad the merge only; prep's rows stay inside [c0, c0+n)").
3. **(Low, nit) Load-line format drift:** the Metal line prints mscale `%.6g` (window.cpp:665) where
   generate.cpp:4352 prints it `%.6f`; METAL.md:187 quotes the Metal wording, so pick one shape when the line
   next changes. Cosmetic.
4. **(Low, informational - pre-existing, unchanged by MP5)** `--rope-freq-base` with no scaling is honoured by
   the CUDA `None` table (the resolved `rope_cfg.freq_base` reaches layer.cpp:2975) but ignored by the Metal
   window, which keeps the file's base (window.cpp:615, 662). MP5 preserves this deliberately for the
   byte-identical-OFF rule, and generate.cpp's own `none` note (4300-4304) already warns the knob is inert -
   accurate on a Mac; just know the two engines differ on this knob for `none`, as before MP5.
5. **(Nit) generate.cpp's Metal refuse line fires for `SAGUARO_YARN_ELASTIC=1` even under `none`** (the env
   check at 4315 precedes any type test). Matches "the configured scaling stays in force" and the docs, and
   is the behaviour the manager's negative control tests - noted so the wording ("the configured scaling")
   isn't mistaken for a YaRN-only promise.
6. **(Report accuracy)** Every claim I could check on a CPU held: the 15/163/26 test numbers, the file lists,
   the "byte-identical CUDA/HIP arm" (diff-verified), the stub/exit-86 story, the CUDA citation line ranges,
   and the honest non-claims (no elastic, no re-rotation, no Metal compile). No overclaim found. The report's
   open questions (dashboard static-YaRN note, CHANGELOG at merge, the 32768 fill step, cross-backend park
   past 262K) are rightly left open, not papered over.

## GPU / Mac tests left to the manager (none of these were run here)

1. `cmake --build build-metal && ctest --test-dir build-metal` (the first compile of finding 1's lines), plus
   a CUDA/HIP build's `ctest` for the new `qfn_metal_yarn_table_test` entry (engines/qfn/CMakeLists.txt:363-368).
2. Ken's g13 card (docs/METAL.md:192-204): 262144 load, note the memory line; `--setup --context 1048576`
   (`999999` must be refused before any context line); same memory line plus the new
   `strata metal: the rotation table follows the config's rope scaling: yarn, factor 4 ...` line; then
   `tools/needle_bench.py --lengths 300k --depths 90` - needle found, coherent past 262144, decode streaming.
3. Negative controls: a 32768 config logs NO rotation-table line and answers as before; a hand-set
   `SAGUARO_YARN_ELASTIC=1` on a Mac prints only the refuse line and answers anyway.
4. Lazy-table behaviour under real use (all of these exercise the `cs_fill`/mtab coverage audited above on
   hardware): a long decode crossing a 32768-row fill boundary; a PICTURE conversation (interleaved M-RoPE
   rotates `cs_` rows at `mtab` values, so this is the test that proves the "t,h,w below the cell count"
   claim, window.cpp:499-502); a checkpoint/park restore whose next window lands far above the filled rows;
   `--parallel 2` with the chats at very different depths; `--bench` beside a 1M config (expect a one-step
   fill cost at each crossing, not per token).

## Bottom line

Correct shared math, a byte-identical OFF path, disciplined docs and an honest report. Merge; do not let the
Metal build (finding 1) and the manager list above slip before 1.2.6 ships the Mac menu at 1M.
