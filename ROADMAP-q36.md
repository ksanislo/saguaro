# ROADMAP - Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B in Saguaro (1.3)

N1, 12-02. Companion evidence file: `ref/q36-notes.md` (every number and quote below
cites a file in this tree; llama.cpp ground truth vendored at the pinned SHA in
`ref/upstream-llama.cpp/`). Planning only - no engine code was written for this roadmap.

## Decision: path B now - finish the q36 engine beside Flash-Next's; keep path A as the later convergence

Path A (run qwen35moe on the Flash-Next core the way Basalt's `adapter.cpp` registers it
on its qwen4exp core) is what we would do if the diff were metadata-only. It is not.
The two arches share the *family* - same tokenizer (248320), the same 3:1 GDN /
gated-attention layer pattern, the same 256-wide heads, the same GDN tensor set, the same
sigmoid-gated shared expert, the same 4-section IMRoPE - but Qwen3.6's shape and residual
recipe miss the Flash-Next core in every direction a kernel pins:

| | qwen4exp (compiled shape) | qwen35moe (file shape) |
| --- | --- | --- |
| embedding / trunk | 2560 / 48 | **2048 / 40 (+1 in-file NextN MTP)** |
| attention | QSA sparse: DSA indexer 4x128, top-k 2048, pooled 1:4 | **dense KV, 16 q / 2 kv heads** |
| GDN V-heads / inner / conv ch | 48 / 6144 / 10240 | **32 / 4096 / 8192** |
| expert FF (routed/shared) | 640 / 640, 512 experts top-10 | **512 / 512**, 256 experts top-8 |
| residual | hyper-connections (hc 4, low-rank 320), no `output_norm` | **plain pre-norm** (`attn_norm` + `post_attention_norm`), `output_norm` |
| PLE n-gram embeddings | optional | none |
| MTP | drafter from its own folder; in-file NextN block ignored | the draft head *is* the in-file NextN block |

That is a real blocker for A, for three reasons:

1. The compiled shape is a build contract. `compiled_geometry_mismatch()`
   (`engines/qfn/include/strata/core/family_layout.hpp:104-142`) refuses a file of another shape at
   load, one checked field at a time, by design ("a model file of another shape is
   refused at load ... instead of mis-running", `engines/qfn/include/strata/core/geometry.hpp:5-9`)
   - that is the *bolded geometry fields* of the table above; expert count and top-k are
   deliberately run-time sizes (`family_layout.hpp:103`, and q36's own caps accept 256
   experts / top-8 anyway, `src/qwen35/q36_engine.cu:972`), and PLE presence is not one
   of the checked fields (`:113-133`). 12 of the 54 CUDA kernel files pin the same shape
   with a `static_assert` against `kCompiledGeometry`
   (`geometry.hpp`; e.g. `fused_gr.cu:39`, `native_qsa_indexer.cu:37`,
   `qsa_decode_attn.cu:25`; likewise the CPU expert header
   `engines/qfn/include/strata/kernels/cpu/expert.hpp:39`, while `src/core/native_dense.cpp:159`
   compares against it at run time). The Metal kernels never include that header (0 of
   23 reference it; the tree's one `static_assert`, `moe_mm.metal:135`, is about quant
   format units), and HIP compiles the same CUDA sources rather than carrying its own
   kernel tree (`engines/qfn/CMakeLists.txt:74-79`) - the contract is the load-time
   refusal, not the asserts. Running qwen35moe on this core means generalizing every
   pinned dimension - QSA, HC, GDN, MoE tiles, graph capture, conversation snapshots -
   through the CUDA kernels, the Metal kernels and the driver while holding Qwen3.8's
   bits exactly where they are (the identity gate the CONTRIBUTING intake rule
   protects).
2. The Flash-Next driver (26,913 lines of `generate.cpp` plus session/mtp/verify/
   native_head/native_dense) is written against HC streams + QSA pools + PLE + a folder
   drafter. qwen35moe has none of those tensors; a "no-HC, no-QSA, no-PLE, MTP-in-file"
   mode is a second driver in all but name. Upstream already walked this road and chose
   beside, not inside: q36's header says "A driver of its own beside Flash-Next's
   (generate/verify/prefill stay untouched, so the Flash-Next identity gate cannot move)"
   (`src/qwen35/q36_engine.cu:1-3`).
3. The ground truths do not help A either: llama.cpp's own qwen4exp graph is marked
   "[TAG_QWEN4_REIMPLEMENT] ... pending complete reimplementation - do not use it as a
   reference" (`ref/upstream-llama.cpp/qwen4exp.cpp:9-10`), and Basalt is Blackwell
   sm_120 + NVFP4 only (plan) - one card, one quant type, a runtime-shaped core. Its
   cheap adapter is not evidence about our pinned-shape tree.

Path B is not a detour - the q36 engine already exists in our tree and is already the
better-engineered half: it reads its geometry from the GGUF (only head 256 / state 128 /
conv 4 / <=512 experts / top-k <=15 pinned), shares the fused GDN (SiLU variant) and the
256/8 router with Flash-Next's kernel library, has a llama.cpp-checked reference path
(`q36ref.cu`), the full reader/layout work for the family is merged (`model_family.hpp`,
`family_layout.hpp`, `check_architecture_qwen35moe`, CPU tests), and the shipped binary
**already routes a qwen35moe file to it** ("THE FAMILY SWITCH", `generate.cpp:2962-2978`).
What it lacks is Saguaro's parity set and any Saguaro-side wiring - a bounded,
feature-by-feature job with an existing card test per feature, not a kernel-tree rewrite.
Each gap below is one merge-sized phase; A's equivalent is a multi-release kernel
generalization with regression risk to the flagship model's bits.

### The plan's "ALSO": PolyStrata's strata-poly engine, checked as third port-from source

The plan's ALSO paragraph (Ken 12-02) names PolyStrata's `engine/src/poly` as a third
source to port from. `/data/llm/ref/polystrata` sits outside this worktree and was not
read; a copy of it does sit inside it at `ref/polystrata/` (untracked - `ref/` is
ignore-only), so every phase below was checked against that. "strata-poly" is an engine
of 113 files / 63,931 code lines that runs the same `qwen35moe` files through its own
`Qwen35` class (`engine/src/poly/qwen35.cpp`, 1,589 lines) on its own `Engine` base,
kernel library and serve stack (`ref/polystrata/docs/BACKENDS.md:228,266`) - a second
complete *beside* engine, not a qwen35moe inside a Flash-Next-shaped core. Its docs even
run the Strata q36 engine beside it (`--family qwen36-strata` vs `--family qwen36`) and
measure the pair on an RTX 5090: strata-q36 wins the reads, 8,958 vs 5,666 tok/s
(`docs/BACKENDS.md:2318-2340`). So it moves the A-vs-B decision not at all; per phase it
is a reference (full cites in `ref/q36-notes.md`, "PolyStrata"):

- **P2 (save/restore, park/unpark)** - its strongest offer: a proven conversation cache
  - checkpoints + attention rows as blobs, parked in host RAM, spilled to a file cache
  between requests, restored bit for bit (`engine/src/poly/conversations.hpp:1-14,258,293`).
  The port itself still follows Flash-Next's disk-session shape (same tree, same
  protocol); read this first for the park/evict policy.
- **P3 (pause on READY)** - nothing: its READY line is the plain `READY %d stop` too
  (`engine/src/poly/main.cpp:1341`); mid-request STOP on a stdin thread and BYIELD
  between prompt pieces (`main.cpp:85,363,446-457`) is what q36 already has. Source
  stays Flash-Next's READY gate.
- **P4 (YaRN / elastic)** - nothing for this arch: `qwen35.cpp` holds no YaRN at all;
  the `rope.scaling.*` reader there is deepseek4's (`engine/src/poly/deepseek4.cpp:120-127`).
  Source stays the shared `rope_scaling.hpp`.
- **P5 (pictures) / P6 (drafting)** - same features in a different tree: images +
  M-RoPE axes (`qwen35.cpp:785,805-817`), the in-file draft block (`qwen35.cpp:66`);
  q36 already has both, and P6's real gap (sampled MTP) is q36-internal.
- **P7 / P8 (card matrix, 2x T4)** - its most useful half: measured, tuned paths for
  exactly our unmeasured silicon - T4's sm_75 on the ready-made engine, Tesla P40 sm_61
  measured with its own switches, Pascal sm_60 experimental, AMD from RDNA1 builds to
  opt-in gfx906 (`docs/OLDER_GPUS.md:24-27,43`), and a layer split that covers the
  strata-poly models on two cards (`docs/MULTI_GPU.md:361`). It is MIT, so a kernel
  intake is possible later; 1.3 reads the notes, not the kernels.
- **P1 (catalog) and quants** - its docs record that strata-q36 refuses files with Q3_K
  experts while strata-poly runs them through native mmvq (`docs/BACKENDS.md:17,2323-2324`,
  `qwen35.cpp:11`) - a P0 check-list item for what 0.2.24's q36 still refuses; and
  Ornith 1.5 35B ships as APEX quants of 14.4-23.7 GB, with an Ornith 1.5 **122B**
  sibling on the same arch (48 trunk layers) (`docs/ORNITH.md:4,11-13`,
  `docs/BACKENDS.md:18-19`) - P1's catalog rows take the published file list, not our
  guess.

Later convergence (out of 1.3): when upstream's qwen4exp reimplementation lands with
runtime shapes, the two drivers can share a graph layer again; nothing in path B blocks
that.

## Phases

Each is one topic branch (fork-branch-layout rule, docs/UPSTREAM.md), each names its
card test from `tools/card_tests/`; GPU runs belong to the manager. Engine edits go into
`engines/qfn/` per the intake rules (switch-gated additions in our own files, DIVERGENCE
line, SAGUARO_* names); serve changes go into `engines/qfn/serve/server.py` and get
re-extracted with `tools/saguaro/extract_qfn_engine.py` - never edit
`serve/qfn_engine.py` by hand.

- **P0 - intake the current q36.** Our qfn copy is from Strata 81cdd6a1 (project 0.1.49.2,
  engine 3,966 lines); git history already holds a newer one (6e38f588a, 0.1.64, 4,188
  lines: `engines/hy4` @ 7bc1bbb3e - fused-Q36 prefill, context/hybrid/expert fit headers
  + CPU tests, Q3_K..Q6_K/IQ4_XS 1-D widening); Strata main is 0.2.24, newer still. Land
  0.2.24's `engine/src/qwen35` through the normal intake (rename layer, `--families` +
  gfx906 guard kept), restore upstream's `tools/qwen35/` comparison tools from history
  (q36_lgcmp.py KL/top-1, q36_vision_cmp, q36_llama_dump).
  Card test: manager runs `saguaro-qfn --families` on a T4 build and one q36ref vs
  llama.cpp KL check (q36_lgcmp.py) before/after - text and KL identical to the 0.1.49
  engine within its own noise.
- **P1 - text-only run through Saguaro.** Saguaro-side family `q36`: model ids
  `qwen3.6-35b-a3b` (unsloth UD quants) in the catalog (`tools/maya_quants.py`,
  `tools/qfn/download.json`, `saguaro.py`), a fit/sizing path like `qfn_fit` (the hybrid
  mode's slot table is the 16 GB-card answer), config `arch: qwen35moe`, serve driver
  branch (exe args per `engines/qfn/serve/test_q36_config.py`: `parallel` -> `--batch N`,
  `vision` -> `--vision`, `--mtp`), model-card sampling defaults (server.py already holds
  them for the family), README + MODELS + SPEEDS rows. No engine changes beyond refusing
  cleanly what 1.3 does not yet do (park/pause/elastic - each says "this engine does not
  run it yet" rather than pretending).
  Card test: `end_marker.py` + `health.sh` on the RX 9070 XT (hybrid, the measured
  upstream card) and a first KL/top-1 gate vs llama.cpp on a T4.
- **P2 - saved conversations + restore, then park/unpark.** Engine: `SAVE <path>` /
  `RESTORE <path>` between requests - snapshot = KV cells (10 attention layers + the MTP
  block), the GDN conv+state rows, positions, held-token accounting; driver's disk
  sessions come from the Flash-Next path's shape. Park/unpark rides on it (+ the
  VRAM-lending story P5 completes).
  Card tests: `save_restore.py`, `park.sh` (both must gain a q36 config row).
- **P3 - pause / priority mid-answer.** The server already schedules it for other
  engines; the engine must say `pause` on READY (`tools/card_tests/pause.py:19` names
  that gate) and cut inside its window loop (it already yields between windows -
  `BYIELD`).
  Card test: `pause.py --mode answer` and `--mode read`.
- **P4 - elastic context to 1M (YaRN past the trained length).** Add
  `--rope-scaling/--rope-scale/--yarn-*` reading the shared YaRN math (the one
  `rope_scaling()` contract Flash-Next and the Metal engine already share:
  `engines/qfn/include/strata/kernels/rope_scaling.hpp`, included by the Metal engine at
  `engines/qfn/metal/src/engine/setup_host.cpp:17`), the elastic grow of the KV + a GDN-state grow policy, and
  the trained-length read from the file. q36 today is plain sincos with the GGUF base.
  Card test: `elastic_start.py`.
- **P5 - pictures on by default.** The mtmd reader (`vision-qfn`) is model-agnostic and
  q36 already consumes `GENI` rows + M-RoPE; P5 is family rules (reader picks the mmproj
  like the Flash-Next family's "one reader rule"), the elastic encoder lending
  (`VLEND`/`VRECLAIM`) or a written exception, and the picture rows through the same
  pause/save machinery.
  Card test: `q36_vision_cmp` vs llama.cpp (manager) + `health.sh` with `--vision`.
- **P6 - drafting parity.** MTP drafts for sampling requests (today: greedy only,
  `q36_engine.cu:1193`), `--batch-mtp` tuning; the held-token accounting is exact
  upstream-side already (commit 1e13cbc8a); DFlash2/ngram draft sources stay
  Flash-Next-only unless measured.
  Card test: the draft/stop accounting as a new `tools/card_tests` check (grow upstream's
  protocol-edges harness, commit cfc7686c0) + a `tools/qfn/speed.py` A/B.
- **P7 - the card matrix.** Validate + document T4 sm_75 and P40 sm_61 (supported CUDA
  tiers; q36 never measured there - Pascal via the cuBLAS entry points it does use, and
  CUDA graphs), RDNA3/4 smoke on the RX 9070 XT family, the 2x T4 answer said honestly
  (one card runs it + the CPU pool; q36 has no multi-GPU path yet), Windows/SYCL refusal
  lines, and `docs/MODELS.md` / `docs/SPEEDS.md` rows with measured numbers only.
  Card tests: `p40_sweep.sh`, `health.sh` per card, `gpu_map` notes.
- **Later, not 1.3:** multi-GPU (layer split) for q36, Metal port (Mac), SYCL port, and
  the path-A convergence above.

## Ornith-1.5-35B-A3B beyond Qwen3.6: catalog and types only

Same `qwen35moe` arch, same geometry - the guard, geometry reader and layout tables are
per-arch, not per-checkpoint, so P1 from above covers it end to end. Ornith adds:
a catalog entry + shown names (plain `Q4_K_M`..`Q8_0`, no UD mix - so no iq-kernel
questions and no MTP/UD assumptions), its download lines, a license entry to check,
MODELS/SPEEDS rows, and "pictures where the model has them" = none claimed, none needed
(MTP is optional in the engine too: `nextn_predict_layers` may be 0). Its plain quants
make the newer copy's 1-D-tensor widening (Q3_K..Q6_K/IQ4_XS `ssm_alpha/beta`, which the
0.1.49 copy lacks) a P0 reason, not a nicety. Verify from the GGUF metadata at download
time: `nextn_predict_layers`, chat template, `rope` keys - not from the repo.

## Memory fit (estimates, weights + per-conversation run-time; validate per card in P1/P7)

35.47B params (~93.5% experts; file sizes from llama.cpp's published bpw ratios
calibrated on a same-shape 30B-A3B). Per conversation: KV ~0.74 GB at 32K (22.5 KB/cell
over 11 kv layers), GDN state ~67 MB, engine buffers ~1.1 GiB; mmproj ~1-1.5 GB.

| quant | file | 1x T4 16 GB | 2x T4 | RX 9070 XT 16 GB | P40 24 GB | M2 Max 32 GB |
| --- | --- | --- | --- | --- | --- | --- |
| IQ3/UD-Q3 class | ~16 GB | hybrid (CPU pool) | one card + pool; no 2-GPU path | hybrid | fits plain | Metal port first |
| UD-Q4_K_XL, Q4_K_S/M | 20.5-22 GB | hybrid, ~48-96 GB RAM | same, one card | hybrid (upstream's measured card) | tight at 32K, plain at 16K; hybrid safe | Metal port first |
| Q5_K_M | ~25.5 GB | hybrid | hybrid | hybrid | hybrid | fits |
| Q6_K | ~29 GB | hybrid | hybrid | hybrid | hybrid | fits (n/a without Metal) |
| Q8_0 | ~38 GB | hybrid | hybrid | hybrid | hybrid | no |

The 16 GB-card story is exactly the Flash-Next row MODELS.md already tells ("one 16 GB
card with ~96 GB of RAM"): q36's hybrid mode (VRAM expert slots + CPU pool, streamed
prompt layers) is its built-in equivalent and upstream measured it on RDNA4.

## Risks

1. **Upstream drift.** Three q36 snapshots now exist (0.1.49 ours / 0.1.64 in history /
   0.2.24 main, +222 lines between the first two). Building Saguaro-side features on
   0.1.49 before P0 lands invites conflicts on every intake; P0 first, and keep our
   engine additions switch-gated in our own files per docs/UPSTREAM.md §4.
2. **Hybrid bit-stability.** The CPU-pool path promises "hybrid text identical" upstream;
   re-verify per card and per quant (the q36_lgcmp gate exists; wire it into P1/P7).
3. **No multi-GPU** means the 2x T4 tier answers "one card runs it, the other idles" -
   weaker than Flash-Next's four-card story; decide in P7 whether that is acceptable text
   or a P8 (layer split).
4. **Unmeasured silicon**: T4/P40 have never run q36 (cuBLAS-compat behaviour on sm_61
   under a Saguaro build); RDNA3 (gfx1100) is compiled, RDNA4 measured; gfx906 is a
   written refusal; Mac/SYCL/Windows are refusals in 1.3.
5. **Parity-port cost is per feature**: P2-P5 each touch engine + driver + card test;
   the queue is long precisely because A's "free parity" is bought here one feature at a
   time - that is the accepted price of not risking Flash-Next's bits.
6. **Unknowns of the model files themselves**: Qwen3.6's trained context / YaRN keys,
   Ornith's MTP presence and license, UD quant mix coverage of the native expert kernels
   (the V2K geometry commit fb51ae6fb covers Q4_K/Q5_K gate+up and Q5_K down; IQ forms
   need a check at P0).

## Open questions

1. What does Strata main 0.2.24's `engine/src/qwen35` hold beyond the 0.1.64 snapshot
   here (the newest copy inside this worktree is `engines/hy4` @ 7bc1bbb3e; the
   `/data/llm/ref/strata-main` tree is outside this worktree and was not read)?
2. Basalt's adapter (plan lines 5-8) was likewise unreadable from here - the A/B call
   rests on *our* blocker evidence, which stands independently.
3. Do the published Qwen3.6 UD GGUFs carry `nextn_predict_layers` + a usable YaRN block,
   and does Ornith ship MTP/mmproj at all? (Read metadata at download time; no model
   downloads were run for this roadmap.)
4. Is the 2x T4 tier worth a q36 layer-split (P8), or does the CPU pool cover the tier?
5. PolyStrata was checked per phase from its in-tree copy (`ref/polystrata/`, "ALSO"
   section above): P3/P4 gain nothing from it; its P2 park design and P7 older-card
   notes are the references at those phases. Open there: whether any strata-poly kernel
   (its measured sm_61 path, its two-card split) earns a later MIT intake - out of 1.3
   by this roadmap's choice.
