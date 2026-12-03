# Qwen3.8-27B (qwen35 dense) in Saguaro - roadmap (N2, Saguaro 1.3)

Decides how Saguaro runs **Qwen3.8-27B**: the Qwen3.5 **dense** hybrid - GGUF architecture
`qwen35`, 48 Gated DeltaNet + 16 gated attention layers, a dense swiglu FFN, an MTP (nextn) block
(`origin/pr/775`, b1ec14561) - with the parity every Saguaro engine has: several conversations at
once, saved conversations + restore, mid-answer pause / priority, elastic context to 1M (YaRN past
the trained length), park/unpark, pictures, drafting, T4 sm_75 + AMD RDNA3/4 HIP + Pascal sm_61 +
Metal where viable, the setup family + README row + MODELS/SPEEDS, and the card tests
(`tools/card_tests/`). Every fact cited here is surveyed with checkable pointers in
[ref/q38-dense-notes.md](ref/q38-dense-notes.md).

**Today**: mangonel serves it with llama.cpp (`/opt/llm/llama-q27p`, `-sm tensor` over 4x T4, MTP
draft, vision; its AGENTS.md profile is the speed bar a Saguaro engine must beat, and a Saguaro
engine must also serve 1-card users). Basalt runs it on a dense core (its `src/dense/`, the qwen35
adapter) with a DFlash 2 drafter and CPU-decoded video; its own kernels are Blackwell sm_120 +
NVFP4 only, so it is a reference for model logic, never for kernels. Our git already holds a
working dense engine for this exact model: **strata-dense** (`origin/pr/775`, ~11k lines, Volta:
1x V100 Q4_K_M ctx 262144 MTP 83.8 tok/s on a short prompt, 70.2/1063 at 35K, DFlash2 ~120 at 2K,
256K context fits 32 GB) - single conversation, single GPU, no parity features, and a base tree
six Maya versions behind ours.

## The decision

**Recommended: (A) a dense family in the QFN engine** - grow the q36 path
(`engines/qfn/src/qwen35/`, already Saguaro's second GGUF family `qwen35moe`) with a dense-FFN
branch, taking kernels and numerics from strata-dense and multi-GPU from this repo's own tensor
parallel precedent (`src/ik2/ik2_main.cu` `--tp`, the DS4 host-mapped all-reduce).
(B) a new dense engine, and (C) wrapping llama.cpp, lose the weighing below.

| | **A: dense path in the QFN engine** | **B: new engine modelled on a dense core** | **C: keep llama.cpp, wrap it** |
| :-- | :-- | :-- | :-- |
| Parity | Batch protocol already driven: `serve/server.py` picks the batch driver by exe name (`engine_kind`), `serve/qfn_engine.py` (generated from `engines/qfn/serve/server.py`) admits slots, spills and pauses per priority; the family plumbing (model names, sampling, `--vision`, `--batch`) exists for q36 (`engines/qfn/serve/test_q36_config.py`). Still owed per engine: elastic context, disk sessions, park - and the q36 path is the precedent for paying that debt inside this tree. | strata-dense today: one conversation at a time (GEN/GENI/STOP only), one GPU, fp32 VRAM caches at full context, no sessions/pause/elastic/park. Every parity feature would be built once per dense engine instead of once in a tree that already hosts two families; the dense 27B and Qwen3.6 would become two stacks that share ~90% of their kernels. | Only what llama.cpp offers through the existing line driver: one request at a time at best, no mid-answer pause, no park, no elastic context, no GDN-state-aware save/restore. Parity is a non-starter. |
| T4 speed | Dense 27B decode is bandwidth-bound: one token reads ~all resident weight bytes, so single-card decode ≈ card bandwidth ÷ weight bytes. Tensor parallel (the ik2/ds4 recipe: members split rows/columns, all-reduce through host-mapped memory - the T4s copy peer-to-peer only through the driver's staging) scales bandwidth with card count; `--tp 2/4` on 4x T4 is the only way to beat llama.cpp's `-sm tensor` and match the Inkling `--tp 2` precedent (72.3 tok/s on 2x T4). A layer split (Flash-Next's `--split-device`, "the 48 layers in turn") buys capacity, not bandwidth - wrong tool here. | Same physics, but strata-dense has no multi-GPU path at all; building TP into a second engine duplicates the ik2/ds4 lesson-learning. | It IS the bar; a wrapper cannot beat it. Its DFlash story stays broken (below). |
| Drafting | MTP first: the GGUF carries the nextn block and the q36 path already runs `--mtp` + `--batch-mtp`; llama.cpp's `graph_mtp` and the vendored spec (`ref/upstream-llama.cpp/models.h`) confirm the keys. DFlash 2 later: our TP owns both sides, so the llama.cpp issue that blocked DFlash for us under `-sm tensor` (memory `dflash-blocked-tensor-split`) does not bind; `engines/qfn` already carries a block drafter implementation (`dflash2.cpp`'s ring + graph recipe) to model it on, and strata-dense carries q35's DFlash2 (`q35_dflash.cu`). | MTP + DFlash2 exist in strata-dense - on v1.1.48, single session. | llama.cpp MTP works (mangonel runs it); DFlash stays blocked by the tensor split. |
| Pictures / video | The 27B has vision (mangonel serves it; `Qwen3.8-27B mmproj f16`). strata-dense shows the whole shape: an M-RoPE (t,h,w) table read by the attention prep + the server's `maya-vision` records over the image tokens (its 640x400 run through `serve/server.py`). The q36 path already has `--vision` + M-RoPE for qwen35moe; video rides the server's existing CPU frame decode (`serve/server.py` `VIDEO_FPS`, llama.cpp's mtmd default 4 fps) - the same CPU-decodes-frames-for-the-27B shape Basalt chose. | Basalt's CPU frame decode would have to be rebuilt beside the new engine. | mtmd vision works today; video is whatever the wrapper's client sends. |

(B-first rejected for a concrete reason: the "new engine modelled on Basalt's dense core" already
exists in our own history as strata-dense, from the same author - the honest choice is not
"write a third dense core" but "port strata-dense up to dev and pay its parity debt" (B) versus
"grow the family in the tree that is already integrated" (A). A reuses the serve integration, the
q36 kernels and the parity machinery's home; B re-pays all three. C stays exactly what it is on
mangonel: the status quo and fallback until P4 passes the bar - and a good ground-truth partner:
`tests/q35/q38check.py` checks engine tokens against llama.cpp on the same ids.)

## Phases

Merge-sized; each names its CPU checks (run one module at a time, headless) and its card tests +
speed check - the card work is the manager's, on the card boxes, via `tools/card_tests/`
(the `cardrun.py` test-copy helper: `SAGUARO_TEST_EXE` names the candidate engine). "The bar" is
mangonel's llama.cpp `-sm tensor` profile from AGENTS.md; P0 pins its numbers into the
`docs/SPEEDS.md` draft table so every speed phase compares against the same run.

**P0 - Facts, files, the bar (no engine code).** Pin the artifact: the HF file listing for the
27B GGUF family (unsloth's naming pattern is proven: Qwen3.6-35B-A3B-MTP-GGUF UD-Q4_K_XL/Q6_K_XL/
Q8_0 + mmproj, commit 14ba7a627; b1ec14561 already ran a plain `Qwen3.8-27B-Q4_K_M.gguf`), sizes +
SHA256, whether an MTP-GGUF variant or a plain file carries the nextn block, the mmproj file.
Record the exact geometry from GGUF metadata (block_count, nextn_predict_layers, hidden/heads/
GDN dims) into ref/ notes - the memory table below is a bpw estimate until then. Restore the
parity harness from history (`git show 6612542e1:tools/qwen35/...`, cfc7686c0's gates,
origin/pr/775's tests/q35/q38check.py). The manager re-measures the llama.cpp profile on 4x T4
(clock-locked, as served) and drops the row in. CPU checks: `py_compile` on the restored tools;
links in the new docs by hand (upstream's `tools/check_markdown_links.py` - commit 2f127b758 - is
not in our tree, so it either comes along in this phase or links stay hand-checked). Card test:
the llama.cpp profile run itself. Speed check: the bar lands in the table.

**P1 - Family recognized (engines/qfn artifact layer).** `qwen35` in `model_family.hpp` (the
house pattern from 14ba7a627: recognised, refused with `model_family_not_supported`, not
mis-run); `geometry.hpp` / `family_layout.hpp` tables for the dense FFN (plain pre-norm, no
indexer, nextn MTP layer counted out of the main pass as llama.cpp's does); `strata --families`
says "recognised, not run yet" (the inspect script came in with the engines/qfn import and was
pruned in f5ec61040 - restore it the way P0 restores the q36 gates); setup/serve refuse it in one
plain line. CPU: `model_family_test`, the layout tests,
`engines/qfn/serve/test_family_name.py`. Card: none (nothing loads yet).

**P2 - Dense engine path, one card, one conversation.** The dense-FFN branch in
`engines/qfn/src/qwen35`: q36's GDN + gated attention + qkvz/norm_gated + decode graphs stay;
the router/expert path is replaced by the single swiglu FFN; weights go through strata-dense's
repacked coalesced GEMVs (`q35_mmt.cu`: tensor-core GEMV 4-8 rows, dp4a 1-3, evict-first loads)
and its K8V8 cache; MTP drafts from the GGUF's nextn block; prompt chunks sized by the measured
auto rule (4096→1024 by what fits, dense_model.cpp's comment: "PP 755 at 512, 888 at 2048, 903 at
4096"); a start that cannot fit its buffers says so with the numbers (the c2947a923 pattern).
`SAGUARO_HAVE_Q38`-style guard + `--families` row flip here. CPU: kernel parity harness
(`SAGUARO_Q36_VERIFY`'s "compare on real activations" pattern, q36_kernels.cuh),
`batch_reads_test`-style headless runs. Card (RX 9070 XT + P40, IQ3_S and Q4_K_M): loads, answers, `end_marker.py` for the family's
turn marker, `--bench` on 1 card **vs llama.cpp same card same quant**. Speed check: single-card
figure beats llama.cpp single-card; the strata-dense Volta numbers say the kernel family is fast
enough.

**P3 - Parallel requests (parity: several conversations at once).** The dense branch takes q36's
slot machinery whole (`--batch N`, BGEN/BDONE/BSTOP windows ≤ 8, per-session GDN state pointers,
batch MTP verify). CPU: q36's batch gates (cfc7686c0's harness, solo/batch identity). Card:
`pause.py` both modes (mid-answer and mid-read cut by a normal-priority request) on 16 GB +
throughput A/B (1 vs 4 conversations, like the README's 4x-agent number). Speed check: N
conversations together lose less than the family's batch tax.

**P4 - Tensor parallel (the speed phase).** `--tp N` in the dense path by the ik2/ds4 recipe:
member models, row/column cuts of the FFN and projections, K/V heads split, all-reduces through
host-mapped memory with seq/flags (no P2P on these T4s); `--tp 2` for the 2x T4 layout, `--tp 4`
for mangonel. CPU: layout maths tests (the "experts' N-value blocks split n_ff no other way"
refusal pattern from ds4). Card: 4x T4 `--bench` **vs the bar** - this phase's pass condition is
beating llama.cpp's `-sm tensor` profile (bandwidth, not cleverness: ~4x the card bandwidth at a
few percent all-reduce tax, the Inkling `--tp 2` row as the existence proof); 2x T4 row;
`health.sh` + `pause.py` under TP. 1-card users stay served by P2's path in the quants that fit.

**P5 - Save, park, grow (parity: sessions + elastic + park).** Disk sessions with the recurrent
state (KV + GDN state + MTP state; a restart reads a parked conversation back and the next turn
pays only what is new - `save_restore.py`'s contract); park/unpark beside a decoding chat;
elastic context: host-backed K/V growth + YaRN past the trained length (the family's rope keys
are in the file; the trained reach from P0's metadata - strata-dense's measured anchor is 256K on
32 GB with K8V8), GDN prefix checkpoints at the message header (dense_model's checkpoint idea) so
a deep conversation resumes without re-reading. CPU: session/checkpoint tests in the engine's CPU
lane. Card: `save_restore.py`, `park.sh` / `park_beside.sh`, `elastic_start.py`, the l10/l11-style
long-context rows, `end_marker.py` past the trained length. Speed check: reuse numbers (a
restored turn reuses >95% like the sibling engines' rows).

**P6 - Pictures, then video.** The M-RoPE (t,h,w) table in the attention prep (strata-dense's
images commit: llama.cpp IMROPE sections 11/11/10, image at p gets (p, p+y, p+x), text resumes at
p + max(nx,ny)) + GENI with the server's encoder records (the CPU `maya-vision` start, GPU tower
later), prefix reuse keyed by the picture hash. Video = the server's existing CPU frame decode
(`VIDEO_FPS`), the Basalt shape. Card: picture read/answer on 9070 XT + 4x T4, `end_marker.py`
with images, the marker-no-leak rows. Speed check: picture latency against the strata-dense note
(291-token picture prompt in 0.5 s on a V100 is the order-of-magnitude reference, not the bar).

**P7 - DFlash 2 drafter (optional phase, gated on weights).** The block drafter for the 27B:
Basalt's design for the target, q35_dflash.cu (origin/pr/775) for the wiring, `dflash2.cpp` for
the committed-ring / one-graph-per-window mechanics. Needs a 27B DFlash2 pack (the
incoai/Qwen3.8-Flash-Next-DFlash2 pattern; the pack tool lived at `engines/qfn/tools/` and was
pruned in f5ec61040 - it reads back from history, `git show 7f97c35ac:tools/dflash2_pack.py`) - if
no 27B pack exists, this phase stays parked with MTP carrying the drafting parity. Card: drafting
on/off `--bench` A/B on 4x T4
and 1x (the Ling row's shape: 25.2 → 32.0).

**P8 - Platforms and packaging.** HIP RDNA3/4: the q36 path already builds there (only gfx906
refuses); flip a real RX 9070 XT run + an `AMD_SAGUARO.md` row. Pascal sm_61 second class: the
pre-Turing GEMV path (no dp4a, no tensor cores - a SIMT/FP32 lane like the other engines' Pascal
kernels), P40 row. Metal last: `engines/qfn/metal` already holds gdn/dense_mm/gemv kernels for
the Flash-Next path, nothing names the q35 family yet - its own porting chain for the M2 Max row.
Setup family (`--model qwen3.8-27b` + quants), README "Runs here on" row, MODELS + SPEEDS rows,
RELEASE-CHECKS entry, CHANGELOG. Card: the four parity tools re-run per new platform row.

## Memory fit per quant

Weights are estimates (bpw x 27e9 params + ~2% nextn block; P0 replaces them with the pinned file
sizes). Context figures assume strata-dense's default K8V8 and its measured anchor - **Q4_K +
256K context + recurrent state fits 32 GB** - split pro-rata; the engine's own
refuses-with-numbers start (P2) gives the real numbers per card. Y = fits with room, ~ = fits
tight (context cut), - = does not fit.

| Quant | Weights (est) | 1x T4 16 GB | 2x T4 (tp2) | 4x T4 (tp4) | RX 9070 XT 16 GB | P40 24 GB | M2 Max 32 GB |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| IQ2 class (if ever) | ~8 GB | Y ~100K | Y | Y | Y ~100K | Y | Y |
| **IQ3_S (default for 16 GB cards)** | ~12.9 GB | Y ~30-40K | Y | Y | Y ~30-40K | Y ~150K+ | Y |
| **Q4_K_M / UD-Q4_K_XL** | ~16.7 GB | - | Y ~150-200K | Y 256K→1M elastic | - | ~ Q60-80K | ~ ~150K (P8) |
| Q5_K_M | ~18.8 GB | - | ~ ~80-100K | Y | - | ~ tight | - |
| Q6_K / UD-Q6_K_XL | ~22.1 GB | - | - | Y | - | - | ~ |
| Q8_0 | ~28.7 GB | - | - | Y (context ~100K before elastic) | - | - | - |

Reads: the 1-card user (T4/9070 XT, 16 GB) gets IQ3_S - the quant the P40 and M2 Max QFN rows
already treat as the small-card size; Q4_K_M needs the second card (P4's tp2), which is exactly
the layout llama.cpp serves with `-sm tensor` today; P40's 24 GB holds Q4_K_M alone; Q8_0 is a
4-card file. The mmproj f16 encoder rides the CPU-encoder start (like Ling's borrowed tower), not
the card budget.

## The speed bar

| Machine | llama.cpp `-sm tensor` (AGENTS.md, P0 pins) | Saguaro target |
| :-- | :-- | :-- |
| 4x T4, Q4_K_M, clocks locked | writing / reading: *(from AGENTS.md at run time)* | beat it: P4 `--tp 4` `--bench` row |
| 1x card (9070 XT / P40), IQ3_S | manager runs llama-server single-card in P0 | beat it: P2 row |

Bandwidth arithmetic for the expectations: decode tok/s ≈ aggregate weight bandwidth ÷ weight
bytes per token (all resident weights stream once per token in a dense model; drafting divides
this by the acceptance length instead of adding cards). On a ~320 GB/s T4, Q4_K_M's ~16.7 GB
caps single-card decode near ~19 tok/s before MTP; 4-way TP multiplies the bandwidth, and the
T4s' no-P2P all-reduce is the tax the ik2/ds4 host-mapped recipe already prices (Inkling tp2 at
72.3 tok/s on the same sockets). MTP is the bigger single-card lever: strata-dense measured 35.9
→ 83.8 tok/s on the same V100 with it.

## Risks

1. **Geometry and file names are estimates until P0** - hidden/FFN/GDN dims, the MTP-GGUF naming,
   the mmproj file, the trained context: all read from the actual GGUF metadata before any size or
   fit claim ships.
2. **TP on T4 is the one part with no same-model precedent** - ik2 tp2 exists, 4-way tp4 on these
   sockets with host-mapped all-reduces per layer x 64 layers is new: if the all-reduce tax
   exceeds ~10%, `--tp 2` stays the T4 layout and 4x T4 runs two tp2 halves (two conversations,
   like the README's multi-conversation number) instead of one -4-way model. P4 decides by
   measurement, and its card row is what passes or fails the merge.
3. **strata-dense is a v1.1.48-era tree** - its code lands as ported commits with today's gates
   (SAGUARO_* names, the rename/ISA gates, the parity-test house style), never as a subtree dump;
   its single-session assumptions (fp32 caches, one state set) must not leak past P2.
4. **gfx906 / Pascal / Metal**: the q36 kernels assume 32-lane warps and cuBLAS - RDNA3/4 are
   fine (Saguaro's AMD targets), gfx906 keeps its clean refusal; sm_61 needs a real SIMT GEMV lane
   or P40 ships "second class" with a stated figure; Metal is a separate porting chain and the
   M2 Max row waits for it.
5. **Elastic context past the trained length on a hybrid model** - YaRN scales the rope branch
   only; the GDN recurrent state and any near-trained degradation must be measured by
   `elastic_start.py` + needle checks (q38needle.py exists) before a 1M claim, Ling-style.
6. **DFlash 2 needs a 27B pack** that may not exist; MTP (in-file, already proven in llama.cpp
   serving and the q36 path) carries the drafting parity meanwhile - P7 is explicitly parkable.
7. **The bar's exact numbers, the Basalt tree, and the `dflash-blocked-tensor-split` memory are
   outside this worktree** - AGENTS.md numbers arrive with P0; before any P2/P7 code copies Basalt
   logic, whoever has the ref/ checkout copies the exact quotes into `ref/` the way the llama.cpp
   sources already are.
8. **Scope drift toward a third family rush** - keep `model_family_runs` honest: q36 stays as it
   is; the dense branch rides its engine files, not a fork of them; the CMake guards keep a
   family that does not build on a platform saying so in one line.
