# REPORT-gl-deep-read-143: why Glimmer reads slow down deep in a long prompt

Numbers first. Then what changed, the files, the tests, the card test for the
manager, and the open questions. Steps 1-3 were analysis only (no file
changes); step 4 built the best answer-preserving change; step 5 added the
per-chunk timing line. Everything built is behind a switch that is OFF.

## The cost model (step 1)

Measured run in `ref/read-speed-at-depth.txt`: a 378,780-token prompt in
chats beside 7 short ones, 2 x 15 GiB T4, GLM_READ_WIDE=256 (default),
chunk 4096. Marginal speed falls ~595 tok/s at 20K to ~200 tok/s at 360K.
Fit to the marginal intervals (excluding three 134-136 tok/s dips):

```
time/token = 1.64 ms + 10.3 ns x depth
```

Predicts 374 tok/s at 100K (measured ~400), 270 at 200K (~268), 180 at
380K (~201). The slope is the story; the intercept is the dense GEMMs.

- Intercept: 27.8 GFLOP/token/card (half the 27.8B text params) in 1.64 ms
  = 16.9 TFLOPS/card, 52% of the T4's ~32.5 TFLOPS dense FP16 tensor peak.
  Plausible for power-capped, Q8_1-quantised GEMMs at m=256; the shallow
  speed is not the problem.
- Slope: the 13 global NoPE layers attend over every previous token.
  53.2 MFLOP/token/depth/card at 16.9 TFLOPS would cost 3.1 ns/depth.
  The fit pays 10.3 ns/depth: global attention runs at ~5.2 TFLOPS/card,
  ~1/3 of the dense rate. That is the depth cost. At 100K attention is 28%
  of the marginal time, at 200K 56%, at 380K 70%.
- KV bytes are NOT the bottleneck. Global K/V is 4160 B/token total
  (2080 B/card), but the read kernel stages each 32-key tile once per
  8-row block (`kernels/glm_read.cu`, `kBlockPos = 8`), so DRAM traffic is
  ~260 B/card/token/depth: 5% of the pass time at 380K. The slope is
  dequant + tile staging + softmax + per-tile synchronisation, not PCIe
  and not DRAM. The 39 SWA layers are constant (window 2048, 654 MFLOP/token
  total), so they do not bend the curve.
- The second run in the file (221K) has a depressed shallow speed
  (~275 tok/s), i.e. beside-load changed the intercept, not the slope.
- Host-tier KV reads probably did not fire in the measured run: with a
  2-chat x 393K context the per-cell VRAM need is ~1.6 GiB/card, far under
  the 15 GiB card, so `resolve_window` keeps window 0 (all VRAM).
  `app/model_host/host_main.cpp:537` (kAutoWindow = 32768) only applies
  when the full plan does not fit. Not proven: the run's log line is not in
  the file.

## The two host-side costs found in the walk

- `read_sum` (`glm_model.cpp`, after every o_proj and FFN-down) hand-rolls
  D2H to pinned host + H2D + sum kernel, even inside a P2P pair: 104 sums
  per pass move 1.42 GB through the host per 256-token pass (6.8 MB per
  sum). The decode path's `GlmTpComm` (`kernels/glm_tp_comm.hpp`) already
  has a PeerComm path, but peer access is never enabled for Glimmer
  (`cudaDeviceEnablePeerAccess` appears only in `src/`, `engines/qfn`,
  nemochonk), so this is not a switch flip today.
- A local layer quantises the same f32 K/V twice per pass: once into the
  side buffer for attention, once into the ring after it. The second
  append is 10.2 MB of writes plus a 20.4 MB f32 re-read per pass, plus
  39 re-quantisations. The side records are already in the ring's format
  (same stride, same deterministic quantiser), so the second append can
  be a device-to-device copy. This is the change built below.

## What QFN does differently (step 2)

QFN (`engines/qfn`) is sparse: an indexer keeps `idx_top_k = 2048` keys
(`include/saguaro_qfn/kernels/qsa.hpp:98-137`, `idx_block = 4`), so its
attention cost is flat in depth, and its prefill chunks cap at 6144
(`src/program/generate.cpp:2152-2176`) on WMMA tensor cores. Glimmer has
no indexer: global attention is dense over the whole prefix, which is
exactly the measured slope. QFN stages the whole KV prefix from RAM per
chunk and is slower than Glimmer at depth for that reason; its lesson is
not "copy the chunker" but "the attention work itself is the cost" - a
sparse/indexed global attention would change the model, and Glimmer's
INT4-g32 trained KV is not a drop-in target for QFN's sparse kernels.

## The best three changes (step 3), ranked

1. **Side-to-ring copy (built, step 4).** Removes the second quantisation
   of 39 local layers per pass. Bit-identical: same deterministic
   quantiser, same bytes. Expected gain: small, ~1-3% of pass time (the
   re-quantisation traffic is ~5% of a pass's DRAM traffic, mostly
   overlapped); its real value is removing a whole conversion from the
   critical path and making the cost model measurable. Low risk.
2. **P2P `read_sum` inside pairs.** Could remove up to 1.42 GB/pass of
   host traffic. Not built: peer access is never enabled for Glimmer and
   the fallback must be proven on card; a wrong enable breaks the pair.
   Needs a card test before any switch is trusted.
3. **Both pairs reading the long prompt.** LEDGER-glimmer-reads suggests
   ~667 -> ~950 tok/s at 200K by halving the depth each pair reads.
   Architectural (KV hand-back at 4160 B/token = 915 MB at 220K, plus
   both pairs' rings); not buildable or testable here. Next real lever,
   after the card test below.
   Deferred: larger passes at depth (m=512+ quadruples read buffers,
   ~1-4% expected); grow the KV window to max (defeats elastic memory);
   GLM_READ_WIDE above 256 with GLM_READ_LANES/SLOTS untouched risks the
   ring-side staging, and the plan's own default is 256.

## What changed (steps 4-5)

- `models/glimmer/kernels/glm_read.hpp`: pure
  `glm_ring_copy_segments()` (one or two contiguous runs, wrap handled,
  refusals for bad inputs / m past capacity), `glm_read_timing_on()`,
  `glm_read_chunk_timing_line()`.
- `models/glimmer/glm_model.cpp`: `GLM_READ_RING_COPY=1` (OFF) makes
  `read_attention` copy the side records into the ring with
  `d2d_async` per segment instead of a second `glm_read_append`, with a
  fallback append if the chunk cannot be copied; one load log line.
  `GLM_READ_TIMING=1` (OFF) prints one line per read chunk from
  `read_end` (positions, n, passes, wall ms, tok/s). There was no timing
  switch for the read before this.
- `models/glimmer/tests/glm_read_host_test.cpp` (new, CPU-only):
  segment math (no wrap / exact fill / one past / last slot / whole
  capacity / refusals), a byte-level side-to-ring copy simulation held
  slot-for-slot against the direct layout, the ring view over copied
  records, and the timing predicate/line.
- `models/glimmer/CMakeLists.txt`: registers `glm_read_host_test`
  (links `glimmer_ref maya_warnings`, no kernel sources).

## Tests run

- CPU configure `scratch/build-cpu` (`-DMAYA_ENABLE_CUDA=OFF
  -DMAYA_BUILD_TESTS=ON`): `glm_read_host_test` 257 checks passed;
  `glimmer_model` builds clean (CPU backend, including the new
  `d2d_async` path).
- CUDA configure `scratch/build-cuda` (`-DCMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`):
  `glimmer_model` and `glm_read_host_test` build; test passes.
- HIP syntax-only via `tools/hip_syntax_check.py` configure
  (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, one
  configure), then `-fsyntax-only` from `compile_commands.json` for the
  only changed files with a HIP part: `glm_model.cpp` and
  `kernels/glm_read.cu` - both pass. The test file has no HIP part.
  (The prescribed `--rocm` has `llvm/bin/clang++` but no `hipcc`; the
  check uses clang directly, so that is not a blocker.)
- No GPU runs, per the plan: no test binary that loads a card, no
  engine, no `nvidia-smi`.

## Card test for the manager (step 5, not run here)

On a 2x T4 pair, Glimmer, 1 chat, `GLM_READ_TIMING=1`, `GLM_READ_WIDE`
unset (256):

1. `GLM_READ_RING_COPY` unset: read 100K, 200K, 380K prompts; record the
   timing lines and the served tok/s at each depth.
2. `GLM_READ_RING_COPY=1`: same three depths. Pass criteria: identical
   first tokens / logits vs step 1 (bit-identical, so a KL check is a
   formality), timing lines present, no slowdown at any depth.
3. `GLM_READ_TIMING=1` alone must not change the answers.
4. Then try `GLM_READ_WIDE=512` with the copy on, at 200K only, to size
   the deferred larger-pass lever before any buffer growth.

## Open questions

- Is peer access enabled anywhere in the Glimmer runtime path? If not,
  who enables it for `GlmTpComm`'s PeerComm, and what does the fallback
  cost? (Blocks candidate 2.)
- Did the measured run use window 0 (all VRAM)? The log line that says
  so is not in `ref/`; if the host tier fired, a PCIe term belongs in
  the cost model.
- Can the global attention's dequant/stage be amortised further
  (wider `kBlockPos` above 8) without breaking the ring-side staging?
  That is where the remaining slope lives, not in KV bytes.
- Both-pairs reading: is the 915 MB KV hand-back at 220K acceptable
  against the ~950 tok/s LEDGER figure, and who owns the hand-back
  ordering?
