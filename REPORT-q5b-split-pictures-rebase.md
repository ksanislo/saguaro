# Q5b - q5 (pictures in a split's drafting pass) onto dev 1.2.16-dev - REPORT

Branch saguaro/q1-q5b-split-pictures-rebase: q5's branch (base aef295ff3, reviewed MERGE-WITH-NITS) merged with
saguaro/dev (67 commits, 1.2.14-dev -> 1.2.16-dev: the Qwen4 read pipeline - ReadPipe / rp_part / rp_chunk,
read_quiesce(), the per-chunk event ring - and the restore work). Per the plan and the run's rules: nothing here
touched a GPU (no engine run, no card test, no nvidia-smi); the build compiled the CUDA sources with nvcc 13.1 for
sm_75, every test ran on the host with CUDA_VISIBLE_DEVICES='' where a binary was involved, and the card tests are
listed for the manager at the end. Nothing outside the worktree was read, listed or written (the nvcc binary
/usr/local/cuda-13.1/bin/nvcc was executed, as the plan's build check requires); temp files and logs are under
scratch/.

## Step 1 - the merge (commit 86de30a5c)

`git merge saguaro/dev` conflicted in exactly one place: engines/qfn/src/qwen35/q36_engine.cu, the q4 MTP prompt
pass in `process()` - the two sides had edited the same three lines for different reasons:

- **dev** changed `mtp_prompt` from `(const int32_t* toks, int T, int64_t p)` (tokens H2D from the caller's host
  array through the pinned `hpin[1]` word, with a `cudaStreamSynchronize` to reuse it) to `(int T, int64_t p)`:
  the chunk's tokens D2D from the engine's own device `tok` buffer (the split hands them to the last GPU with the
  residual) and `pos0_m` is set by the `k_set_i32` kernel - no host pin, no stream sync, the pipelined read's
  no-host-wait rule. The call site became `M.mtp_prompt(T, pos)`.
- **q5** (bedb7e90d, fa2f5af0b) wrapped that call: hand this engine's `map_on` to the block engine before the pass
  (`M.map_on = map_on` - the block's embedding pass takes the chunk's picture rows from the block engine's own
  `d_img`/`d_map`, which `set_images` gave it), and end the block engine's `map_on` / `mtab_now` with the pass (a
  later draft's positions are cell + delta, as on one card).

Resolution: **both** - q5's hand-off and the clearing around dev's 2-arg call. The merged file diffed against
saguaro/dev is exactly q5's diff, adapted to the new call (scratch/merge_vs_dev.diff, 9 hunks: the `d_map` [ctx]
member and the `h_map` removal, `init`'s `d_map` sizing, the four `k_put_rows` call sites at `d_map + p0`,
`set_images`' picture-map table + the block engine's rows, `clear_images`' `map_on`, `chunk_pictures` without the
per-chunk staging, and the MTP branch above).

Why the two features coexist without further change (the plan's rp_part rule): dev's threaded condition is
`piped && !mtab_now && !map_on && !prof.on && T > kVerify && bslot >= 0` - a picture request's chunks always carry
`mtab_now` (every prompt cell of one is below `img_prompt_cells`) and/or `map_on`, so **picture chunks never enter
rp_part**; they run through the eager `forward()` path, where q5's per-GPU picture work (the embed's `k_put_rows`
at `d_map + p0`, the parts' `mtab_now`, the block engine's rows and map) happens in forward()'s own order. The
threaded (text) path needs none of it: rp_part's k == 0 embed has no picture cells to put, `part_begin` clears
`map_on`/`mtab_now` on every later engine, and the last GPU's `mtp_prompt(T, p0)` runs with the block engine's
flags cleared. The eager path's `read_quiesce()` before `forward()` keeps a pipelined read's threads from racing
the host-side flag hand-off. Checked on the merged file: no `h_map` reference left, `mtp_prompt` has no other
callers, q4_ref.hpp and qwen4_runtime_test.cpp are untouched by dev (q5's versions stand), q36_session_test.cpp
came in as dev's (+164 lines, clean auto-merge).

## Step 2 - the build and the CPU tests

**The ggml dir.** The plan names `QFN_GGML_DIR=/data/llm/maya/third_party/llama.cpp`; that path is outside the
worktree, which this run may not touch, and the run's premise is that everything needed is in the worktree's git
history - which it is: the saguaro/q1-v1-vendor-ggml branch vendored llama.cpp **3cf03257f** (the pin this tree's
CMake expects - the mmq.cuh tab fingerprint 36e4dc71... and the trellis overlay's anchors) into `third_party/ggml`
(391 files, the machine-checkable Files: list), and that branch proved `saguaro-qfn` builds from exactly this
folder (its V1 6/6 report: b-cuda sm_75, no network). Extracted with `git archive` into `scratch/llamacpp`
(worktree-only) and used as the ggml dir. (The q1-v2 branch re-vendors at a newer pin with a full MMQ re-port -
not this tree's pin; not used.)

**The build** (compile only, no GPU):

    QFN_GGML_DIR=$PWD/scratch/llamacpp \
    QFN_TARGETS="strata strata_kq strata_kq_tab qwen4_runtime_test q36_session_test" \
    bash tools/qfn/build.sh scratch/build-q5b

-> **QFN BUILD OK 86de30a5c -> scratch/build-q5b** (nvcc 13.1 V13.1.115 at the default toolkit,
CMAKE_CUDA_ARCHITECTURES=75, cmake 3.31.6 + Ninja, g++ 14.2 - `saguaro.cuda_gcc_max` defines no cap for CUDA 13.1,
so the default g++ per build.sh). Configure: ggml 0.24.0 from the vendored pin, trellis MMQ overlay ON the pinned
ggml-cuda, SAGUARO_MMQ_TAB ON (the engine, and strata_kq_tab for q4_k;q5_k;q5_1;q8_0). 184/184 edges;
`saguaro-qfn`, `libstrata_kq.so`, `libstrata_kq_tab.so` and both test binaries produced. The only warnings in
q36_engine.cu are the five pre-existing ones the q5 report named (unused `k_add` / `k_gate_rows` /
`HostKv::cells`, a set-but-unused `v`, an unreferenced `D` - now at lines 338, 374, 2259, 3473, 3931 after the
merge shifted them); none in the merged regions. Logs: scratch/build-q5b.cmake.log, scratch/build-q5b.build.log.

**Tests, one at a time** (the plan's list; logs under scratch/):

- **qwen4_runtime_test** (the module q5 extended - the `picture_map` checks): `CUDA_VISIBLE_DEVICES=''
  scratch/build-q5b/qwen4_runtime_test` - **ALL PASSED**, exit 0 (scratch/qwen4_runtime_test.log).
- **q36_session_test** (dev extended it - park/restore, the session-dir cap): **all 77 checks passed**, exit 0
  (scratch/q36_session_test.log).
- **tools/test_settings_doc.py**: **Ran 6 tests, OK**, exit 0 (scratch/test_settings_doc.log) - covers every
  SAGUARO_Q36_* literal in the merged q36_engine.cu (including dev's new SAGUARO_Q36_READ_PIPE /
  SAGUARO_Q36_PIPE_MIN_ROWS / SAGUARO_Q36_PIPE_TRACE) against docs/SETTINGS.md.
- **tools/check_hip_compat.py .**: **exit 0** - "every CUDA name and header the HIP build compiles has a mapping,
  no inline PTX, and no void* arithmetic" (scratch/hip_compat.log; the SyntaxWarning line is the pre-existing
  `_eval_if`-on-`__has_include` noise).
- **tools/check_pre75.py .**: **exit 0** - 168 CUDA sources of the Pascal-tier engines, every sm_70+ intrinsic
  guarded (scratch/pre75.log).
- **serve tests touched by q5: none** - q5's commits touch no serve file (its report: "No serve-side file
  changed: serve/qfn_engine.py ... untouched"). The merge brings dev's serve-side changes (server.py, settings.js,
  the new test_q36_read_beats.py / test_switch_who.py, test_savings.py) whole, with the tests dev ran on dev; this
  plan names no serve module, so none was re-run here.

No step-2 file changed the tree (the build dir and the logs are gitignored scratch/), so the merge commit is the
only commit before this report.

## The manager's card tests (GPU - not run here)

Build first on the card box (`tools/qfn/build.sh <new dir>`, or reuse scratch/build-q5b's binary if the box matches
the sm_75 build). Then, per the plan:

1. **tools/qwen4/vision_smoke.py on the 4-GPU split with --mtp 3**: the setup's shape for a runtime-path Qwen4 with
   pictures (`saguaro-qfn --native GGUF --vision`, a resident vision-qfn with the mmproj) whose engine args carry
   `--split-gpus 4` and `--mtp 3` (plus the `--mtp` folder or `--mtp-gguf`), then
   `tools/qwen4/vision_smoke.py --config <cfg>`: every item PASS (digits, shape, describe, followup, text). The
   q5 fix's real proof on the merged base: **the same answers as one card** (near-tie aware, as split_check.py's
   rule) and **drafts accepted N of M with N > 0** on the picture request (the engine's per-request DONE line; the
   server's log carries it) - before the fix the picture prompt's MTP state was wrong and the accepts collapsed.
2. **tools/qwen4/readpipe_check.py --only exact --exact-tokens 65536 --chunks 4096** (with `--model
   .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --exe scratch/build-q5b/saguaro-qfn`, and per the tool's
   usage `--extra "--split-gpus 4 --mtp 3 --kv-resident 32768"`): the old serial read (SAGUARO_Q36_READ_PIPE=0)
   vs the new pipelined defaults at the same chunk must stay **BITWISE identical** - every row's logits and the
   greedy text with it. This is the merge's own risk row: the merged file must not move the read's numerics.
3. **tools/qwen4/served_smoke.py --split-gpus 4** (`--gpu 0,1,2,3 --split-gpus 4 --mtp 3 --gguf <shard1>`, plus
   `--vision`-shaped config if the picture items are wanted here too): the server end to end on the split, every
   PASS/FAIL line - answer, stream, thinking, tool, parallel, drafting (with --mtp 3: the "drafts accepted" line,
   O > 0).

## Files

- engines/qfn/src/qwen35/q36_engine.cu - the merge resolution (the one conflict; the rest of the file is dev's
  with q5's picture changes on top, verified as exactly q5's diff against saguaro/dev).
- Nothing else: q4_ref.hpp and qwen4_runtime_test.cpp stand as q5 left them; q36_session_test.cpp and every other
  file came from dev wholesale; serve/qfn_engine.py untouched (server.py unmodified by this work, no
  re-extraction needed).
- REPORT-q5b-split-pictures-rebase.md - this report (force-added past the shared REPORT-*.md exclude, the house way).

## Open questions

1. **The plan's ggml dir was not used.** /data/llm/maya/third_party/llama.cpp is outside the worktree; the build
   ran against the vendored 3cf03257f ggml from git history instead (same pin, same fingerprint/overlay gates
   green). If the manager builds against the maya checkout, the command is the same with QFN_GGML_DIR set there -
   the vendored folder is that pin's ggml subset and nothing in this merge depends on the choice.
2. **Picture reads are not pipelined** (pre-existing dev behaviour, unchanged by the merge): dev's threaded
   condition keeps every picture chunk on the serial forward() path, so a picture prompt's read walks the cards one
   chunk at a time. Pipelining picture reads would be a follow-up - and then q5's per-GPU picture work (the
   k_put_rows at d_map + p0, the block engine's rows/map, the MTP pass's flag hand-off) must move into rp_part on
   each GPU's thread in forward()'s order, per the plan's rule - not onto the main thread.
3. **Dev's serve-side tests were not re-run here** (the plan names none - q5 touched no serve file); they ride in
   from dev with dev's own runs and the release check covers them on the manager's box.
4. **q5's open questions stand** (REPORT-q5-split-pictures.md): llama.cpp's own MTP + mtmd embeddings not
   cross-checked; SAGUARO_Q36_MTP_NO_PROMPT=1 still leaves the block engine's table set after a picture prompt
   (debug mode, degrades drafts by design); the block engine's d_img VRAM is not counted in vram().take(...); the
   n == 1 single-cell path runs no MTP prompt pass at all (pre-existing; a one-token prompt cannot carry a
   picture).
5. **The card tests are the real proof** - the merge is verified here by construction (the merged file against dev
   is exactly q5's diff, the read's numerics untouched by reading, the CPU tests and checks green) and not on a
   card.

## Scratch (gitignored)

scratch/llamacpp (the vendored ggml extraction), scratch/build-q5b (+ its .cmake.log / .build.log),
scratch/qwen4_runtime_test.log, scratch/q36_session_test.log, scratch/test_settings_doc.log, scratch/hip_compat.log,
scratch/pre75.log, and the merge-analysis artifacts (scratch/dev_q36_engine.cu, scratch/merge_vs_dev.diff,
scratch/dev_files.txt, scratch/q5_files.txt).