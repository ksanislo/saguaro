# Qwen3.8-27B (qwen35 dense) - survey notes for ROADMAP-q38-27b.md

Compiled 12-02 for the N2 plan, from the worktree only: the git history (including the
remote-tracking branch `origin/pr/775`), `ref/`, `engines/qfn/`, `serve/`, `src/`, `tools/`,
`docs/`.  Every claim below is checkable with the quoted command.  Facts the plan mentions
that are NOT in the worktree (AGENTS.md's llama.cpp profile, the Basalt tree, the
`dflash-blocked-tensor-split` memory) are listed at the bottom as known-only-from-the-plan.

## 1. strata-dense - a complete Qwen3.8-27B dense engine already in our git

`origin/pr/775` (unmerged upstream PR, base Maya v1.1.48 = 465a98157, two commits:
b1ec14561 + 9ed577bf1, Benjamin Larsson, 11-01).  Check: `git log origin/pr/775 --oneline -2`,
`git show b1ec14561 --stat` (33 files, +11253 lines).

b1ec14561 "strata-dense: dense models on the serve protocol - Qwen3.8-27B (Gated DeltaNet +
gated attention, MTP / DFlash2)" - quoted in full from `git show b1ec14561`:

- "A dense-model engine beside `maya`: src/core/dense_model.cpp ... and src/program/dense_main.cpp,
  the same `--serve` protocol (GEN / READY / T / DONE, STOP) ... Qwen3.8-27B (qwen35 GGUF:
  48 Gated DeltaNet + 16 gated attention layers, the MTP block); Gemma 4 (E4B / 31B with its
  assistant) on the same engine."
- "Weights: GGUF (Q4_K / Q5_K / Q6_K / Q8_0 repacked for coalesced GEMVs, q35_mmt.cu:
  tensor-core GEMV for 4-8 rows, dp4a for 1-3, evict-first weight loads), EXL3 checkpoint
  directories (--native <dir> ...)."
- "KV cache: K8V8 (INT8 K / V, a scale per 32) by default, FP16 / K8V4 selectable; 256K context
  fits on 32 GB."
- "Speculation: MTP (4 drafts, a prompt-chosen draft vocabulary), DFlash2 block drafter
  (--dflash / STRATA_DENSE_DFLASH), context-lookup drafts, prefix checkpoints of the recurrent
  state at the last message header."
- "Prefill: 4096-token chunks, 8-warp tensor-core prompt attention ... MTP cache-only prompt fill."
- Numbers: "1x V100-SXM2 32 GB, Q4_K_M, 512 greedy tokens, context 262144: 34-token prompt MTP
  83.8 tok/s (plain 35.9); 34687 tokens MTP 70.2 TG / 1063 PP; 68340 tokens MTP 46.5 TG / 829 PP.
  DFlash2 (context up to 232K beside it): ~120 tok/s at 2K, ~86 at 35K. Developed and measured
  on Volta (sm_70)."

What it is NOT: one conversation at a time (no BGEN slots - `git show b1ec14561:src/program/
dense_main.cpp` has only GEN/GENI/STOP, a comment at line 21: "a batched prefill is the next
optimisation, not a prerequisite"); one GPU (no --gpus/--tp/cudaSetDevice in dense_model.cpp);
no saved conversations, no pause, no elastic context, no park; base tree v1.1.48, six Maya
versions behind today's merge train (HEAD carries u85..u88).  Gemma 4 and "muse-glimmer" ride
the same engine (load_gemma4 / load_muse in dense_model.cpp).

Chunk sizing comment (dense_model.cpp, load()): "Qwen3.8-27B, 35K prompt: PP 755 tok/s at 512,
888 at 2048, 903 at 4096" (V100).

9ed577bf1 "strata-dense: images (GENI)": "STRATA_DENSE_VISION=1 at load: a device table of every
cell's (t, h, w) rotary position ... (llama.cpp IMROPE, sections 11/11/10) ... GENI ... reads the
server's maya-vision records (SVE1) ... A 640x400 picture through serve/server.py (config "vision"
with maya-vision on the CPU, 16 threads; Qwen3.8-27B mmproj f16), DFlash2, context 229376 ...
291-token prompt in 0.5 s ... on a V100."

tests (git show b1ec14561:tests/q35/): q38check.py ("greedy tokens of an engine binary ... against
llama.cpp's server on the same token ids", GGUF `Qwen3.8-27B-Q4_K_M.gguf` - so a plain Q4_K_M
file of the model exists), q38ckpt.py (prefix checkpoint demo), q38needle.py, attn_bench.cu,
mmt_bench.cu, tokcheck.py, g4check.py.

## 2. The q36 engine path - our own qwen35-family second family in engines/qfn

`engines/qfn` was vendored whole from Strata 81cdd6a1 (commit 4f780fe71, 11-18) and pruned
(f5ec61040).  It already runs TWO GGUF families:

- `engines/qfn/include/strata/artifact/model_family.hpp`: qwen4exp (Qwen3.8-Flash-Next) and
  qwen35moe (Qwen3.6-35B-A3B); "The ENGINE runs only the families `model_family_runs` names;
  a recognised family it does not run yet is refused".
- `engines/qfn/src/qwen35/q36_engine.cu` (3966 lines) + q36_kernels.cuh + q36_main.cpp, built as
  `strata_qwen35` / `strata-q36`; `strata` switches to it at the top of main() for a qwen35moe
  file and `strata --families` lists what a build runs (commits 1176eb3c5, 14817168b, all
  ancestors of HEAD).
- The q36 engine speaks QFN's batch protocol: "GEN / READY / T / DONE / STOP / PP ... with
  --batch N BGEN / BGENI <slot> ... BSTOP <slot>" (q36_engine.cu:3161-3164); the batch window is
  capped at 8 slots (serve/test_q36_config.py expects the engine's "at most 8" note).
- Sessions = per-slot device state (q36_engine.cu:1195-1197), caches are fp32 VRAM per session at
  the full context (q36_engine.cu:1453-1462 refuses a start that cannot fit them - commit
  c2947a923 "a hybrid start that cannot fit its buffers says so with the numbers").  No disk
  conversations, no elastic growth, no host K/V spill, no park in this path; single GPU (no
  device split, no --tp).
- GDN + gated attention + qkvz/norm_gated + MTP are ALREADY implemented here for qwen35moe:
  `--mtp 2` drafts, `--batch-mtp` (741903725), `--vision` with M-RoPE (b4ef48e94), prompt chunks,
  captured decode graphs.  The MoE FFN (256 experts / top-8, q36_engine.cu:12) is the part that
  differs from the dense 27B - the dense FFN is a single swiglu MLP, a subset.
- Build gates (engines/qfn/CMakeLists.txt:896-915): `strata_qwen35` is NOT built on gfx906
  ("it calls cuBLAS entry points the wave64 compat layer does not map (cublasSgemm,
  cublasGemmStridedBatchedEx) and its kernels assume 32-lane warps"; #3172, #3271);
  `SAGUARO_HAVE_QWEN35` guards the family switch, `SAGUARO_Q36_CPU_POOL` adds the CPU expert
  pool.  Metal: `engines/qfn/metal/kernels` has gdn.metal / dense_mm.metal / gemv.metal for the
  Flash-Next path; nothing in the Metal tree names the q35/q36 family yet.
- Qwen3.6-35B-A3B geometry datapoint (commit fb51ae6f): "n_embd 2048, n_ff 512, Q4_K/Q5_K
  gate+up, Q5_K down" per expert; logits dump width 248320 (tools/qwen35/q36_lgcmp.py, 6612542e1).
- The serve side knows the family: `engines/qfn/serve/server.py` FAMILY_MODEL_NAMES
  {qwen4exp, qwen35moe} + per-family sampling defaults (:9240-9267); `engines/qfn/serve/
  test_q36_config.py` pins "vision" -> --vision and "parallel": N -> --batch N through
  engine_args().  SAGUARO's `serve/server.py` picks the driver by exe name:
  `engine_kind()` returns "batch" iff the config's exe ends in "qfn" (serve/server.py:27-37),
  and the batch driver is `serve/qfn_engine.py`, GENERATED from engines/qfn/serve/server.py by
  `tools/saguaro/extract_qfn_engine.py`.
- The f-145 speed chain for q36 (decode/prompt kernels, bigger prompt chunk: 0408f092) and the
  pictures/parallel gates (cfc7686c0: q36_harness.py, q36_batch_gate.py, q36_cmp_gate.py,
  llama.cpp picture comparison) are ancestors of HEAD; the `tools/qwen35/` scripts and
  `docs/QWEN36.md` were dropped when engines/qfn was vendored/pruned - they read back out of
  history (`git show 6612542e1:tools/qwen35/q36_lgcmp.py`, `git log --all -- "*QWEN36*"`).

## 3. Multi-GPU precedent in this repo

- `saguaro-ik2` has `--tp N` tensor parallel: member models at src/ik2/ik2_main.cu:262/344/365,
  row cuts at :862, column cuts of blocked rows at :898; the measured row: Inkling 2 Mini
  UD-Q4_K_XL on 2x T4 tensor parallel 72.3 / 1456 tok/s (docs/SPEEDS.md:9).
- The qfn tree's DS4 path has `--tp N` too (src/dsv41/ds4_main.cpp:1231); its hand-offs and TP
  run "through host-mapped memory (these cards copy peer to peer only through the driver's
  staging)" and "A tensor-parallel group's all-reduce: host-mapped rows data[member][slot]"
  (src/dsv41/ds4_kernels.cuh:271-272, 290-292) - the T4 PCIe boxes have no device P2P.
- Flash-Next's own multi-card mode is a LAYER SPLIT, not TP: "--split-device ... the later
  stages run layers [K_i, K_i+1) on their own GPUs" (engines/qfn/src/program/generate.cpp:3550);
  docs/MODELS.md:41 "up to four equal ones taking the 48 layers in turn".  A layer split buys
  capacity, not per-token bandwidth - dense 27B decode is bandwidth-bound, so the split mode's
  speed shape does not carry over.

## 4. Speed / machine context (docs/SPEEDS.md, docs/MODELS.md)

- 4x T4 (clocks locked): QFN UD-Q4_K_XL 45.4 / 953, Q8_0 26.4 / 632; GLM Maya-L IQ3_S 17.3 / 364;
  DS4 IQ2_XS 21.1 / 382; MiniMax 7.7 / 191; Hy4 ~32 / ~590; Ling 32.0 (drafting on: 25.2 off).
- 2x T4: QFN 25.6 / 721; Inkling tp2 72.3 / 1456.  1x T4: QFN 20.6 / 725; Inkling ~40 / ~840.
- RX 9070 XT: QFN ~40 / 524 (IQ3-class sizes fit 16 GB); P40 24 GB: QFN IQ3_S 17.8 / 411;
  M2 Max 32 GB: QFN IQ3_S 10.5 / 169 (262K context on a Mac, Metal streams experts from SSD).
- T4 = ~320 GB/s (spec); 27B in Q4_K_M is ~4.85 bpw ~ 16.4 GB of weights, so one token streams a
  larger share of the card's bandwidth per step than the A10B-active Flash-Next - the
  bandwidth-bound note in the plan.  (Weights sizes here are bpw x 27e9 estimates; P0 replaces
  them with the real file listing.)

## 5. llama.cpp ground truth (ref/upstream-llama.cpp, vendored 272aad8b9)

- `llama-arch.cpp`: LLM_ARCH_QWEN35 / QWEN35MOE recognized (:41-42); qwen35 is a hybrid
  (:1100) and supports rs_rollback (:1126); QWEN35 is NOT in the `llm_arch_supports_sm_tensor`
  refusal list (:1142-1178) - so llama.cpp CAN -sm tensor it (how mangonel runs it today:
  "/opt/llm/llama-q27p, -sm tensor over 4x T4, MTP draft, vision" per the plan).
- `models.h`:2342-2385 `llama_model_qwen35`: load_arch_hparams/tensors + graph with
  build_layer_attn / build_layer_attn_linear (GDN via llm_build_delta_net_base) /
  build_layer_ffn (dense swiglu) / build_norm_gated / build_qkvz, and a separate `graph_mtp`.
- `llama-vocab.cpp`: tokenizer_pre "qwen35" (:2266).
- MTP/nextn tensors live per-block `blk.%d.nextn.*` (llama-arch.cpp:979 comment); strata-dense
  reads `nextn.eh_proj / enorm / hnorm / shared_head_norm` + `mtp_num_hidden_layers` /
  `nextn_predict_layers` metadata (dense_model.cpp load(): block_count includes the nextn
  layer, subtracted for the main pass).

## 6. Card tests and CPU checks the phases will use

`tools/card_tests/`: cardrun.py (shared test-copy helper: SAGUARO_TEST_EXE, own session dirs,
context_guard/raise_context), pause.py (modes answer|read), save_restore.py, end_marker.py,
elastic_start.py, park.sh / park_beside.sh, health.sh, layer_pause.sh; the CPU checker module
`tools/card_tests/test_card_checks.py` (44 OK, CPU only, 12-02 - HEAD commits b60298605 /
164799b8e).  `tools/check_markdown_links.py` walks docs (commit 2f127b758).  engines/qfn CPU
tests run headless (ctest sets CUDA_VISIBLE_DEVICES="" for e.g. batch_reads_test);
`model_family_test`, `serve/test_q36_config.py`, `serve/test_family_name.py` are CPU.

## 7. What is NOT in this worktree (from the plan text alone)

- AGENTS.md: mangonel's llama.cpp profile for Qwen3.8-27B (the 4x T4 speed bar).  Not in this
  repo's tree or history - the phases say "beat the llama.cpp profile" and leave the numbers for
  the manager to drop into the table from AGENTS.md at run time.
- Basalt (`/data/llm/ref/basalt`, MIT, "Blackwell sm_120 + NVFP4 only - a reference for model
  logic, never for kernels"; dense core src/dense/, qwen35 adapter, DFlash 2 drafter, video with
  CPU frame decode for the 27B).  The N2 brief says outside paths are off-limits here, so its
  code was NOT read; a later run with access should copy the quotes it uses into ref/ first.
- The llama.cpp issue behind memory `dflash-blocked-tensor-split`: per the plan, DFlash for the
  27B is blocked under llama.cpp by the tensor split (the drafter does not fit the -sm tensor
  layout).  A native engine owns both sides and is not bound by it.
