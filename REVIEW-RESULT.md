# REVIEW-RESULT - MP5 (Mac YaRN) + Mac-card fix round, reviewed at 55897d605

**Verdict: MERGE-WITH-NITS.** No correctness bug found; every CPU-side claim of
PLAN-mp5-metal-yarn.md / REPORT-mp5-metal-yarn.md (and of the card FIX-REPORT.md)
reproduced here; the OFF path is byte-identical; the gates that could still bite are
the standing uncompiled Metal diff and the manager's Mac/GPU list, both already owned.

## Scope

`git diff d088540b0..HEAD` (483 commits) = the dev/u85 merges (covered by their own
review chain: the u85 REVIEW-RESULT/FIX-REPORT line and the S7 rounds) plus this
branch's own 13 first-parent commits - MP5 parts 1-4 (85d991c14, 11b71fb3c, 1e535fa43,
af4474007), the prior MP5 review (c5642ed0a), Ken's Mac card (8bfc37841, 54d62399a),
the fix round (3269fb89e, 07dede253, bd24998bf, bb8b7fa5a, ee3ad1edd, 55897d605) and
two dev merges (11013ddb3, ddc359508). This review re-reads every branch-own diff and
re-runs the plan's CPU gates; the merge resolutions were checked for the MP5-relevant
files (saguaro.py's menu keeps MP5's, METAL.md keeps both sides' facts, the shim keeps
MP4's cudaGetErrorName - the --cc diffs say so and hold).

## The shared math - correct line for line

`rope_table_rows.hpp:62-72` vs `rope.cu:89-101` (`build_rope_table_range`): same
`inv = pow(base, -2i/n)`, `extrap`, `ang = freq_scale*extrap`, the ramp mix
`interp*(1-ramp) + extrap*ramp` with `ramp = rope_yarn_ramp(cd0, cd1, i) * ext_factor`
(`rope_scaling.hpp:136-140`, ggml's 0.001 floor kept), the mscale folded into the ONE
float32 cast (`rope_table_rows.hpp:70-71` == `rope.cu:99-100`), the
`correct = ext_factor != 0` rule (`:50` == `rope.cu:88`), and `resolve`'s early return
for `None` (`:46`) which makes the unscaled table `rope_rows` (`rope.cu:56-67`) bit for
bit: `1.0 *` is exact in float64, and the exponent `-2.0*i/64.0` is the same double the
old window loop computed (`window.cpp:655` keeps the file's base for `none`, which
`generate.cpp:4254` resolves from the same GGUF key).

## Findings, by severity

None blocking. Nits and standing risks:

1. (LOW) "one header so the two cannot drift" (`rope_table_rows.hpp:4`,
   REPORT-mp5-metal-yarn.md:4) oversells: `rope.cu:78-103` keeps its own transcription
   and the CPU test a third (`qfn_metal_yarn_table_test.cpp:31-63`); the gates are
   spec-vs-spec, exactly as the test's header comment says (`:7-11`), and
   `rope_parity.cpp` holds only rope.cu to ggml. An edit to rope.cu's YaRN math would
   pass both. Accepted discipline - worth the header comment saying "the CUDA builder is
   a second transcription held by rope_parity", one sentence.
2. (LOW) `saguaro.py:5190-5200` `apply_start_parallel`: sets `changed = True` even when
   the key already carries the wanted value (every `--parallel 2` start rewrites the
   file with identical bytes), and the `args[:-1]` scan leaves a trailing
   valueless `--parallel` (odd tail) in place. Cosmetic.
3. (LOW, carried) `window.cpp:660-662`: under `none` the CLI's `--rope-freq-base` moves
   CUDA's table (it reads `sc.freq_base`, `rope.cu:80`) but not the Metal window's
   (file key only) - a PRE-MP5 divergence MP5 preserved deliberately; said in
   FIX-REPORT.md's nit section.
4. (LOW, carried) `generate.cpp:4323-4325`: a hand-set `SAGUARO_YARN_ELASTIC=1` prints
   the refusal "the configured scaling stays in force" even under `none` (where there
   is no scaling) - true but oddly worded; accepted last round, said in FIX-REPORT.md.
5. (INFO) lazy fill vs first far read: `cs_fill` (`window.cpp:477-485`) fills EVERY
   intervening 32768-row step at once - a restore or park landing near 1M pays up to
   ~31 host steps (~10-60 ms each, REPORT open question 5) before the window starts.
   Known, listed for the manager, and kCsRowStep is the named knob.
6. (INFO) the memory model is calibrated, not unit-pure: `qfn_metal_context_fits`
   (`saguaro.py:8889`) uses `ram*1.073741824*0.75` on a GiB figure (`mem_gb` returns
   GiB, `saguaro.py:969-975`) - the same house expression the arena sizing uses
   (`saguaro.py:8902`), and it matches the card's measured ~26 GiB share on the 32 GB
   Mac. Consistent by design; the "GiB" in the printed line is the card's own wording.
7. (INFO) CHANGELOG: no 1.2.6 line yet for the Mac menu/static-YaRN (REPORT open 2 -
   the merge-time job).
8. (INFO) dashboard: `serve/qfn_engine.py:1204-1213` follows the factor for any config
   with the triple, Mac included - a slider move re-scales even short chats on a
   STATIC Mac until restart; docs say static, a UI word is open (REPORT open 3). No
   serve change owed.

## Checked clean

- **Feature OFF / behaviour unchanged.** No scaling resolved: no new load line
  (`window.cpp:663` prints only when type != None), table bit-identical (test 1 passes
  here), `cs_`/`mrope_` values identical, only their memory backing changed
  (`alloc_lazy` = anon mmap read-as-zero, `mtl_rt.mm:194-207`; `mrope_` rows outside
  each copy were zero in the old eager table too). The elastic block's CUDA/HIP text is
  byte-identical inside the `#else` (git diff: only `#if`/`#else`/`#endif` added); the
  slot clamp is fully inside `#if defined(SAGUARO_GPU_METAL)` (off-Metal diff = one
  include, `generate.cpp:108`); the setup writes nothing scaling-related at or below
  262144 and never writes `SAGUARO_YARN_ELASTIC` on a Mac (tests hold it).
- **Lazy fill vs every reader.** pos_base is 0 at every Metal QsaArgs
  (`window.cpp:1106,1408,2163,2683,2707`, `prompt_chain.inc:231`); `qsa.metal:71-77`
  reads `cs[absp*32+p]`, `absp = cell <= c0+n-1`, and the pooled row `4*b <= cell`
  (`:117`); every dispatch is preceded by an `mrope_sync` covering its range (run 1398,
  mtp_prefill 2291, mtp_draft 2340 with `a+max_steps+1`, prompt_chunk 2561, pc_chunk
  `prompt_chain.inc:114`); `cs_filled_` is monotone and rounds UP past the request, so
  the fill frontier is always above the read range of a window already launched - no
  rewrite of a row in flight, no GPU read of an untouched page. M-RoPE `pp` values stay
  <= their cell index (`mrope.hpp:6-8`: t=p, h=p+y<=q, w=p+x<=q; text after a picture
  at p+max(nx,ny) < cell), so the picture path cannot outrun the fill either. The +16
  pad rows are never read (they were never copied into `mrope_` either).
- **Locks, threads, stdout.** No new lock, so no nested acquire; `cs_fill` touches
  host members on the same thread that encodes the dispatches (the engine's window
  calls are serialized, batch rows run through `run_slot_rows` -> `run` one at a time);
  the two new lines are single `fprintf(stderr, ...)` each, one at load, one at startup.
- **Card fixes.** `adapt()`'s `host_res.empty()` guard (`generate.cpp:12655`) only
  changes the path that used to read past nothing; the slot clamp mirrors the #496
  sizing figures exactly (`generate.cpp:6136-6154` vs `7279-7281`) and its 300 MiB
  floor is pinned by the test; finding 1's start path keeps `"parallel": N`, pops at 1,
  drops the stale flag, and rewrites only on change (`saguaro.py:5183-5200`).
- **Generated file.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` have
  empty diffs over the whole range; `tools/saguaro/extract_qfn_engine.py` re-extracted
  byte-identically here (working tree clean afterwards).
- **Tests exercise the change.** the table test compiles the very header the window
  fills from; `MacContextMP5` drives the real `set_up_qfn_metal` (menu, triple,
  plain-below-262K, refusal-before-any-line, the 32 GB top); `StartParallel` drives the
  real `server_command`; `qfn_slot_fit_test` runs the clamp's header on the card's
  numbers.
- **No paths outside the repo, no secrets**: grep of all branch-own added lines is
  clean (MAC-FIXES.patch is a reference copy of code, no paths).

## Runs here (CPU only, one module at a time, no GPU/engine/Metal)

- `g++ -std=c++20 -O1 -Wall -Wextra -Werror -Iengines/qfn/include` + run
  `scratch/qfn_metal_yarn_table_test`: 15 checks OK, 0 failures.
- same build + run `scratch/qfn_slot_fit_test`: 13 checks OK, 0 failures.
- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_qfn`: 172 OK
  (skipped=1) - the 163 the MP5 report claims plus the card round's 10.
- `... -m unittest tools.test_maya_metal`: 26 OK.
- `generate.cpp -fsyntax-only` through metal_compat with `-DSAGUARO_GPU_METAL=1
  -Wall -Wextra`: only the two pre-existing warnings (shim 704 case, unused 'w'); no
  new ones; the Metal arms parse.
- `py_compile saguaro.py tools/test_setup_qfn.py tools/test_maya_metal.py` and
  `import saguaro`: clean.

## GPU / Mac tests for the manager (nothing here ran any)

1. The Metal build + `ctest` (FIRST compile of the whole `window.cpp` diff and
   generate.cpp's Metal arm), and a CUDA/HIP build's `ctest` (the two new entries in
   `engines/qfn/CMakeLists.txt:363-372`).
2. Ken's METAL.md step at the merged tip: 262144 start (note the memory line);
   `--context 1048576` refused with the carve line on the 32 GB Mac, `999999` refused;
   `524288` writes `--rope-scale 2`, starts, prints the yarn-table load line, and the
   300K needle (`tools/needle_bench.py --lengths 300k --depths 90`) is found with the
   answer coherent past 262144 (his box already passed this on the pre-fix tree -
   re-run on the tip).
3. Negative controls: a 32768 config logs NO rotation-table line and answers as before;
   a hand-set `SAGUARO_YARN_ELASTIC=1` prints the refuse line and answers anyway.
4. Card-finding regressions live: `./saguaro.sh --parallel 2` on a QFN config starts
   (config carries `"parallel": 2`, no `--parallel` in args, a stale flag cleaned - on
   CUDA/HIP too) and the two-curl batch at 262144 no longer faults (the clamp turns
   --batch off with its line where the card can't keep a working cache).
5. Lazy tables under real use: a decode crossing a 32768-row fill boundary; a picture
   conversation over the lazy `mrope_`/`cs_`; a checkpoint/park restore landing far
   above the filled rows (the first-read fill cost, nit 5); `--parallel 2` with the two
   chats at very different depths.
6. `--bench` beside a 512K/1M config: the first-fill cost shows at crossings
   (~10-60 ms a step), not per token.
