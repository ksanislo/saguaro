# ROADMAP-polystrata.md — PolyStrata's other models: which to bring into Saguaro, and how (Saguaro 1.3)

Plan: `PLAN-n4-polystrata-models.md` (Ken 12-02, pointing at https://github.com/simplexai-labs/PolyStrata,
MIT). Planning only: no engine code, no GPU, no model downloads. Base: `saguaro/dev` @ 63c8b66cc (1.2.9-dev).

## 0. Method and provenance

- The plan's clone (`/data/llm/ref/polystrata`) is off-limits from this worktree; the roadmap reads the
  copy of it seeded into this worktree and committed at `ref/polystrata/` (step 0, 451e5f39a): the whole
  `engine/src/poly/` minus tests, and the docs it cites (`docs/BACKENDS.md`, `DETAILS.md`, `Q8_KV.md`,
  `AMD_HIP.md`, `MODELS.md`, `docs/models/*.md`). Snapshot anchor: release notes through 0.2.7, engine
  packages 0.1.52, bench-results through 2026-11-28.
- Our own history also carries the older Strata engine whole (`saguaro/hy4` branch, `engines/hy4/`,
  upstream 6e38f588a = Strata 0.1.64) with its frozen llama.cpp (`third_party/strata-llama`, pin
  3cf03257f) — the architecture files (`lfm2moe.cpp`, `laguna.cpp`, `qwen35moe.cpp`, `deepseek4.cpp`,
  `glm-dsa.cpp`, `gemma4.cpp`) that PolyStrata's poly classes say they take their math from
  (each poly file's header: "the reference for the math is llama.cpp's … graph").
- n1-n3 (the sibling Q1 plans): `saguaro/q1-n1-qwen36-35b`, `q1-n2-qwen38-27b`, `q1-n3-gemma4` — all
  still at the dev tip (n3 has only its step 0, 97b9526ae). But the n1 engine path is already on dev:
  `engines/qfn/src/qwen35/q36_engine.cu` (Qwen3.6-35B-A3B, GGUF arch `qwen35moe`), switched to at the
  top of `main()` (`engines/qfn/src/program/generate.cpp:2963-2977`, `SAGUARO_HAVE_QWEN35`) and listed
  by `strata --families` (generate.cpp:2906-2913). What n1 still owes is the catalog/setup side.
- Parity = the a1 audit (c2545e56b, `REPORT-a1-engine-parity.md`) re-checked on 1.2.7-dev (ea56ad97d,
  `REPORT-a2-parity-127.md`): the 13-column house-rules table every engine row must satisfy.
- PolyStrata is the Strata lineage our `engines/qfn` is a port of (docs/UPSTREAM.md §5: "QFN … our own
  port of Strata … a sweep of upstream Strata about every two weeks"); the ik2 peer-direct ring
  (2c06c51a2) is already named after PolyStrata's `STRATA_PEER_DIRECT_SIGNAL`. So "upstream gains"
  here flow through the same two-week sweep, with the rename layer.

## 1. How PolyStrata's engine is structured — and the shape question

`strata-poly` (docs/BACKENDS.md "How a backend works", "How a model is recognized"):

- One engine binary. `Engine::open()` reads `general.architecture` from the GGUF and instantiates the
  class for it; an unknown architecture is refused by name. Nine architectures in the snapshot:
  `glm5-next`→Glm5Next, `qwen35moe`→Qwen35, `gemma4`→Gemma4, `deepseek4`→DeepSeek4, `lfm2moe`→Lfm2Moe,
  `kolibri1`→Kolibri1, `clover_moe`→Qwen35 (again), `flint`→Flint, `inkling2_loop`→Inkling2
  (`ref/polystrata/engine/src/poly/engine.cpp:2494` and the class map in BACKENDS.md).
- The shared `Engine` (engine.cpp, 11,121 lines) owns everything that is not the model: GGUF read in
  place, dense weights in VRAM, the routed-expert VRAM cache with CPU experts beside the card, the
  prompt batch through a staging buffer, draft windows + draft block + repeat guesses, conversation
  checkpoints and parked conversations, CUDA graphs, the serve protocol (GEN/T/DONE — the same wire
  our serve/server.py speaks), sampling, statistics.
- An architecture is a derived class supplying hooks (`load_geometry`, `load_layer`, `route`,
  `moe_shared`, `block_attend`, `row_bytes`/`save_rows`, …). The per-model files are small:
  lfm2moe 489, flint 509, kolibri1 562, deepseek4 605, glm5next 613, laguna 618, gemma4 963,
  qwen35 1,589, inkling2 3,755 + inkling2.cu 6,355 lines.
- Setup installs each model as a run config (`strata-<name>.json`) beside `setup.py`; the engine is
  compiled once for all of them; pictures go through a second child, `strata-vision` (llama.cpp's mtmd).

Saguaro today is one binary per family (`saguaro.py:838` FAMILIES = glm, deepseek, minimax, qfn, hy4,
ling, ik2, ernie — ERNIE already shows the other pattern: a new model as quant rows + a `write_config`
on an existing engine). Our vendor engines are 16K-26K lines each (ik2_main.cu 16.6K, ds4_model.cu
26.4K); a poly architecture is ~500-600 lines on a shared engine.

**Recommendation (shape): yes — adopt the poly shape for the small MoE models, inside `engines/qfn`,
not as new per-family binaries.** The pieces already exist there: the family switch at the top of
`main()`, `model_family.hpp` (recognize / refuse by name), `family_layout.hpp`, `strata --families`
for the setup, the q36 path as the working example, and `src/dsv41` (CMakeLists.txt:917-920: maya-ds4
carried into the Strata tree as `strata-dsv41`, OFF, "a family switch in `strata` comes after first
light"). One binary then carries serve, elastic K/V, sessions, the sm_75/sm_61 tiers, HIP and the AVX1
CPU rows once, instead of each new family re-earning the a1/a2 13 columns from scratch. Keep the
vendor binaries for the big flagships (GLM, DS4, MM3, HY4, IK2, Ling) where the deep per-model kernels
are the product. Do NOT fork a second Strata: poly files arrive through the two-week sweep with
`tools/saguaro/rename_upstream.py`, exactly like Maya intakes.

## 2. Per model

Fit machine = ours: 4x/2x/1x Tesla T4 16 GB (251 GB RAM), RX 9070 XT 16 GB (96 GB RAM), Tesla P40
24 GB (32 GB RAM), Apple M2 Max 32 GB. "Whole" = weights fit one card's VRAM; otherwise the house
expert tiers (VRAM → pinned RAM → NVMe) carry the rest, as they already do for Qwen3.8-Flash-Next
(125 B at 20.6 tok/s on one T4).

### 2.1 The qwen35moe family — n1's ride (Tiel Coder, Clover, MiniCPM-V 4.7, Groot, + Ornith)

- **Architecture.** `qwen35moe`: gated-delta-net linear attention 3 layers : 1 gated full attention,
  MoE (256 experts / top-8 + shared expert), MTP nextn block in the file — the same family n1 lands
  (model_family.hpp:3-5 calls Qwen3.6 "a close cousin" of Flash-Next). Clover-35B-A3B-Preview carries
  `clover_moe` (Qwen3.6 trained to also write a block of tokens at once) and poly maps it to the same
  Qwen35 class; Groot 19B-A3B's Bartowski GGUFs declare plain `qwen35moe` — the plan's guess is right:
  Groot is **setup integration only** (docs/models/groot.md: "tensor headers match that backend",
  experimental, one measured 8 GB laptop run).
- **Engine coverage.** n1's q36 path, already on dev; n1 itself is the catalog entry. These four are
  then catalog rows, not ports — exactly what the plan hoped ("may be catalog entries once n1 lands").
  Ornith 1.5 35B-A3B / 122B (qwen35moe too; Tiel is peculiar-ragdoll's imatrix quant of Ornith) come
  along for free.
- **Licenses.** Clover: Apache 2.0 (clover.md:48). Tiel: peculiar-ragdoll's quant of Ornith 1.5 —
  Ornith's model license + the imatrix, confirm both. MiniCPM-V 4.7: OpenBMB — confirm (their MiniCPM
  family has its own license text). Groot: GrootTeam — confirm. None of these is a Saguaro-made quant;
  they arrive as download-by-reference rows like the GSQ-RCO / CYBER-FROST rows.
- **Sizes and fit** (PolyStrata's file sizes): qwen36 12.6-22.7 GB, Tiel 13.6-22.7, Clover 12.6-21.2,
  MiniCPM-V 15.5-28.5, Groot 12.5-20.2 (+0.9 GB projector), Ornith 35B 14.4-23.7 / 122B 44.5-132.6.
  - 1x T4 16 GB: Q4-class (~21-23 GB) does not fit whole; with the expert tier it runs (A3B active;
    poly's own estimate is ~21-27 GB RAM beside an 8 GB card — our tier does the same with more control).
  - 2x/4x T4: layer split, comfortable.
  - P40 24 GB: UD-Q4_K_XL (22.7) / Q4_K_M (21.2) fit whole — the P40 becomes a real 35B-A3B box.
  - RX 9070 XT 16 GB: tier; poly measured Tiel UD-Q3_K_XL on a Windows 9070 XT: 8,031/10,496 experts
    in VRAM, 2,750 tok/s read, 55-75 tok/s write (AMD_HIP.md) — our HIP q36 build is the same shape
    (gfx906 excepted, engines/qfn/CMakeLists.txt:900).
  - M2 Max 32 GB: Q4 fits unified memory — but our q36 is CUDA+HIP only (model_family.hpp:60-62);
    poly runs qwen35moe on Metal. A Metal q36 is a separate gap (open question).
- **PolyStrata's measured speeds** (RTX 4070 Laptop 8 GB / RTX 5090 32 GB, write / read):
  Tiel 74-97 / 316-352 write, 1.6-1.7K / 7.5-8.1K read; MiniCPM-V 40-64 / 277-311, ~1.1K / 7.3-8.0K;
  Clover Q3_K_M 68-73 write, 1.56-1.7K read; Groot (RTX 5060 Laptop 8 GB) 95-97 decode with MTP kept
  80-84%, 1.3-1.9K prefill.
- **Port effort.** S: MODELS rows + fit rules + docs after n1 (the ERNIE pattern). MiniCPM-V 4.7: +M —
  it is made to read pictures; needs a vision tower through our tools/vision mtmd pattern (poly uses
  its strata-vision child; our Qwen/Hy4/GLM towers each went through their own patch).
- **Parity work.** Rides n1's owed parity, which is real: q36 today has no YaRN/elastic past the
  trained length (no rope scaling in q36_engine.cu; `--max-context` is int, default 32768), no
  session-dir persistence (in-RAM `--batch` sessions only), no `pause`/`keepread` READY words, no
  fatal-trace install seen, sm_61 unmeasured; the AVX1 CPU expert pool exists (`SAGUARO_Q36_CPU_POOL`).
  Every catalog row added before that audit inherits it — so land these with n1's parity pass, not
  before it.

### 2.2 LFM2.5-24B-A2B (lfm2moe — Liquid AI, mostly attention-free)

- **Architecture** (poly lfm2moe.cpp 489 lines; llama.cpp arch file in our history copy): layers with
  `n_head_kv == 0` are shortconv layers (in_proj 3×, depthwise conv with a rolling cache, out_proj);
  the rest are QK-norm attention; MoE (sigmoid gate, per-layer expert FF sizes) from
  `leading_dense_block_count` on; 40 layers = 24B-A2B, 24 = 8B-A1B; hybrid standard-SWA memory.
  The payoff is in the docs: "a 128K context takes 2 GB more than 32K" (lfm25.md:5).
- **Engine coverage.** None of ours; n1-n3 do not cover it. Poly's Lfm2Moe is the map.
- **License.** LFM Open License v1.0: commercial use only for companies under $10 M yearly revenue
  (lfm25.md:56-57). Download-by-reference is fine; a Saguaro-made quant and any bundling need a
  license read first.
- **Sizes and fit.** 10.9-25.5 GB (Unsloth UD-Q3/Q4/Q6_K_XL, Q8_0, Liquid's QAD-Q4_0). Q4 ≈ 13-14 GB:
  whole on a P40, near-whole on a 16 GB card; 4x T4 trivial; M2 Max fits (Metal gap again).
- **PolyStrata speeds.** 4070 Laptop: 70-88 write / 3.5-3.8K read; 5090: 480-498 / 23K. Against
  llama.cpp b11540 on the same laptop (53 write / 530 read) — the poly path is ~7x the read.
- **Port effort.** M on engines/qfn: the shortconv op (depthwise conv + cache) is the one genuinely
  new kernel family; the MoE, router, QK-norm attention and SWA rings already exist there.
- **Parity work.** The full a1/a2 13 columns for a new path; the hybrid cache (few full rows a token)
  makes the elastic-KV work smaller than for a full-attention model.
- **Value.** The attention-free point is exactly our fleet's weakness (PCIe Gen3 T4s, small cards,
  long context): tiny KV, cheap decode. The license ceiling is the brake.

### 2.3 Flint 40B-A2.5B (flint — Recursive, for coding agents)

- **Architecture** (poly flint.cpp 509 lines): MoE + shared expert; most layers look back only 513
  tokens (per-layer `sliding_window_pattern`) with attention sinks; 14 layers attend the whole
  context; `--kv q8_0` halves the caches (15,232 vs 28,672 B a token; 128K-vs-32K step 1.4 GB,
  flint.md:5). Laguna is Flint's structure plus sinks (laguna.cpp header) — one port feeds two.
- **Engine coverage.** None of ours.
- **License.** Apache 2.0 (flint.md:56).
- **Sizes and fit.** 18.5-42.3 GB (Unsloth UD-Q3/Q4/Q6_K_XL, Q8_0). Q4 ≈ 22 GB: whole on the P40,
  tier on 16 GB cards, easy on 2x/4x T4.
- **PolyStrata speeds.** 4070 Laptop: 20-63 write / 1.3-2.0K read (Q6/Q8 do not fit there); 5090:
  251-264 / 12.9-13.2K.
- **Port effort.** M: SWA rings + sinks + MoE — all pieces exist in qfn; flint.cpp is the map.
- **Value.** A 40B-A2.5B coding-agent model is the right weight class for our boxes (vs. pushing
  125 B flagships through the tier for agents); pairs with the Coder IQ1_M row.

### 2.4 Kolibri 1 (kolibri1 — Aleph Alpha, German + English)

- **Architecture** (poly kolibri1.cpp 562 lines): every layer MoE with a shared expert, gated by
  `sigmoid_logit_add`; 19,200 routed experts; four layers in five are 513-token windows; `--kv q8_0`
  at 544 B a row.
- **Engine coverage.** None of ours.
- **License.** Apache 2.0 (kolibri.md:53).
- **Sizes and fit.** 28.6-47.5 GB (Hob-forge Q2_K/Q3_K_M/Q4_K_M). A 32 GB card holds ~2/3; two cards
  with layer split hold it whole; on our 16 GB cards the Q2_K (28.6) runs from the tier; 4x T4 (64 GB
  VRAM) holds it split.
- **PolyStrata speeds.** 4070 Laptop Q2_K: 52-56 write / 735-746 read; 5090: 189-192 / 4.98-5.07K.
  V100s (closest to our T4s): one 32 GB V100 read a 32K prompt at 1,017 tok/s and wrote 91; two read
  at 2,179 and wrote 93 (BACKENDS.md).
- **Port effort.** M-L: the arch is simple, but 19,200 tiny experts is a different shape for the
  expert cache / slot tables than our thousands-of-big-experts models — budget a cache-sizing pass.
- **Value.** German coverage is new for Saguaro; niche but cheap to carry once Flint's SWA+MoE lands
  (same pieces, plus the expert-count work).

### 2.5 Laguna (laguna — poolside; engine-registered, not in PolyStrata's catalog)

- **Architecture** (poly laguna.cpp 618 lines; llama.cpp arch in our history copy): sigmoid-routed
  MoE with a score-correction bias, one shared expert of its own size, softplus attention output
  gate, QK-norm, hybrid full/SWA (full at il%4) with per-layer-type RoPE (YaRN θ=500000 over 64 dims
  on full layers, plain θ=10000 over 128 on SWA). Sizes: XS.2 40L = 30B-A3B, S.2 48L = 118B-A8B,
  M.1 70L = 230B-A10B. What poly registers is **Laguna S 2.1** (Q8_KV.md:9) — the 118B-A8B class —
  with no model page, no setup family, and no Metal kernels for the YaRN turn / softplus gate yet
  (engine.cpp:15).
- **License.** Not stated in the snapshot — confirm (poolside's models have carried non-standard
  terms).
- **Sizes and fit.** S 2.1 at Q4 ≈ 65-70 GB: flagship-class, needs the full tier stack like GLM/DS4;
  XS.2 (30B-A3B, ~17 GB) would fit our fleet directly if such GGUFs exist.
- **PolyStrata speeds.** None published in the snapshot.
- **Port effort.** M for the arch (Flint-derived), but the model they actually run is flagship-size —
  that is a new big-model row with the whole parity table, on an experimental upstream path.
- **Value.** Low today. Revisit if a Laguna XS.2 GGUF appears or upstream promotes it into setup.

### 2.6 Groot 19B-A3B — covered under 2.1 (setup integration only)

Bartowski's GGUFs declare `qwen35moe`; 12.5-20.2 GB + optional 0.9 GB BF16 projector; one measured
8 GB laptop run (95-97 decode, MTP kept); Q6/Q8, images, Linux unvalidated upstream. A catalog row
after n1, flagged experimental like poly flags it.

## 3. Upstream gains: their inkling2 / deepseek4 / glm5next against our src/ik2, src/ds4, src/glm

The three big models are ones we already serve with vendor engines; poly runs them through its shared
general path. The engines are not interchangeable — ours are deeper (TP, elastic 1M, Pascal, AVX1,
vision, per-card tuning; see the a2 table) — so the gains are features and kernels, not a swap:

- **Inkling 2 Mini** (`inkling2_loop`, poly inkling2.cpp 3,755 + inkling2.cu 6,355 lines — their
  biggest architecture file, and still "experimental": AMD/Mac/layer-split/parallel refused or
  unrun). Ours (src/ik2) is production on T4/Pascal/9070 XT with vision and TP. Worth taking, after a
  line-by-line diff: (a) their **DFlash2 drafter read from SafeTensors** (mixed I8/NVFP4 or BF16)
  beside DSpark GGUFs — we dropped our Q8 drafter for upstream's (a2), and a smaller NVFP4 drafter
  head matters on 16 GB cards (inkling.md:325-338); (b) **KV Q4/Q8** for the looped core
  (inkling2_kvq4/kvq8 tests; our Q8_32 KV stayed PR-#1208-LATER); (c) their Metal path — ik2 has no
  Mac row, poly's inkling runs on Apple Silicon. Their published numbers are 5090-class (219-255
  tok/s write with DFlash2, IQ3_S read 4.2K) — not comparable to our T4 rows, but the drafter/KV
  ideas are.
- **DeepSeek V4 Flash** (`deepseek4`, poly 605 lines; 56 tok/s write / 1,040 read on a 5090 with
  UD-IQ2_XXS, draft model not run). Our src/ds4 already implements the whole architecture (indexer,
  mHC/Sinkhorn, hash/Engram layers, compressed caches — the llama.cpp arch file in our history copy
  matches what ds4 does). The real one-engine ride for DS4.1 is already in our tree:
  `engines/qfn/src/dsv41` (maya-ds4 carried into the Strata tree, `strata-dsv41`, OFF by default,
  "a family switch in `strata` comes after first light", CMakeLists.txt:917-930). Finish that
  (first light + switch) rather than porting poly's deepseek4.
- **GLM 5.3 Flash** (`glm5-next`, poly glm5next.cpp 613 lines; 59-66 tok/s write on a 5090 with
  GSQ-RCO 3.0bit / REAP50-Q3_K_M). Our saguaro-glm is the vendor engine (Maya quants, 1M elastic,
  AVX1, RDNA4, 17.3 tok/s on 4x T4). Gains: **REAP50** — patrickbdevaney's half-experts-pruned
  Q3_K_M (79 GB file, ~60 GB RAM, GLM.md:76) — as a catalog row option for RAM-tight GLM boxes
  (the Coder-IQ1_M precedent: pruned experts are already a shape we ship); and a look at their
  sparse-attention row batching (kAttnRows=32) against our DSA window kernels — compare, no obvious
  win.
- **Shared-path gains to take through the Strata sweep** (these speed up every q36-family model we
  add above; DETAILS.md): the **chunked GDN prefill on tensor cores** (`gdn_mma`, on by default where
  shape/device allow; sm_86/89/120/121 + a Volta m8n8k4 arm under the experimental sm_60 build —
  **sm_75 is not enabled**, so for our T4 fleet the win is a port onto our `tc_sm75` FP16 m16n8k8
  series; KL vs stock median 0.00014, top token different on 1/20 prompts → answer-changing: opt-in
  + KL gate per docs/UPSTREAM.md §6); **`--kv q8_0`** for qwen35moe/kolibri1/flint/lfm2moe/laguna
  (Q8_KV.md — halves long-context K/V on 16 GB cards); **`STRATA_POLY_STAGED_TILES`** size-class MMQ
  launches for staged experts (the RX 5700 XT evidence: 43% of computed columns useful → per-class
  launches); **`STRATA_ROUTE_PRIOR`** (0.2.7: router prefers on-card experts, +15%/+37% answers on a
  12 GB card, answer wording changes → gate); `STRATA_POLY_STREAM_STAGE` SSE2 staging copies.
  Take them as sweep items with the rename layer, KL-checked, never by hand.

## 4. Recommended order (value per effort)

1. **qwen35moe catalog entries — Tiel Coder, Clover, Groot (then MiniCPM-V 4.7 with its vision
   tower), Ornith 35B/122B as extras.** Effort S (+M vision). Rides n1's engine; the highest value
   per effort on the list. Land with n1's parity pass (q36's elastic-context/READY-words/fatal-trace
   debt), not before.
2. **Take the poly shared-path gains into engines/qfn** (GDN MMA ported to sm_75, `--kv q8_0`,
   staged-tile MMQ, route-prior). Effort S-M, sweep-driven; it makes everything in step 1 (and q36
   itself) read faster on our cards.
3. **Flint 40B-A2.5B** — M. Apache 2.0, coding-agent fit for our fleet, flint.cpp is the map, and
   its SWA+sinks+MoE pieces are what Laguna/Kolibri need too.
4. **LFM2.5-24B-A2B** — M. The attention-free long-context win is real on T4-class boxes; the LFM
   Open License revenue ceiling decides how far we advertise it.
5. **Kolibri 1** — M-L after Flint. German coverage; budget the 19,200-expert cache pass.
6. **Laguna** — wait. Flagship-size upstream, experimental, license unconfirmed.
7. **`src/dsv41` first light + family switch** — not a PolyStrata model, but the keystone of the
   shape decision: it turns "port onto our shared pieces" into "flip the switch" for the next big
   family, and proves the one-engine shape with a Maya engine inside the Strata port.
8. **inkling2 / deepseek4 / glm5next poly code** — diff-and-take during the two-week sweeps
   (drafter formats, KV Q4/Q8, Metal, REAP50 row); no wholesale port.

## 5. Parity work every new path owes (the a1/a2 checklist)

For each family path added to engines/qfn, the a2 table's 13 columns, at minimum: elastic context
toward 1M (VMM reservations + host elastic; YaRN past trained where the model allows), conversations
saved/restored (session-dir), READY words (`stop` / `pause` / `keepread` / `multi=n`) matching what
the engine really does, refused read fails only the request, fatal-trace install, sm_75 tensor-core
series (opt-in until a T4 confirms), sm_61 tier, HIP first-class (gfx906 rules as in qfn), AVX1 CPU
expert rows, and the docs trio (MODELS.md row, SPEEDS.md row, fit tool like tools/qfn_fit.py).
q36 already carries: serve protocol, batch sessions, MTP block, CPU pool. q36 still owes (n1's list):
elastic/YaRN context, session-dir persistence, the READY words audit, fatal trace, sm_61/P40 and
T4 sm_75 measurements.

## 6. Open questions

1. **Metal / Mac for q36-family models.** model_family.hpp refuses qwen35moe outside CUDA/HIP builds,
   but poly runs it on Apple Silicon; a 35B-A3B Q4 fits the M2 Max. Is a Metal q36 path wanted for
   1.3, or a plain "not on the Mac yet" row?
2. **Licenses to confirm before any catalog row:** Tiel (Ornith 1.5's license + peculiar-ragdoll's
   imatrix), MiniCPM-V 4.7 (OpenBMB), Groot (GrootTeam), Laguna (poolside), and how the LFM Open
   License $10 M clause interacts with our download-by-reference rows and any Saguaro-made quant.
3. **Clover's block-guessing (`clover_moe`)**: poly ships it with "its own block guesses are off"
   (guesses left off). Does our MTP/draft machinery have anything to offer it, or does it ship
   guesses-off like poly?
4. **Groot correctness**: "matching tensor headers alone are not a correctness or speed measurement"
   (groot.md) — if we ship a Groot row, a KL/answer check against the vendor's HF reference is owed.
5. **Kolibri's 19,200 experts** against our pool/slot sizing (ik2/ds4 pools assume thousands of big
   experts): does the expert cache need a size-class pass (the poly staged-tiles idea) first?
6. **The seeded snapshot is partial** (no setup.py, no serve/, no .git): the exact upstream commit is
   unknown; the next Strata sweep should pin a real commit and re-diff inkling2/deepseek4/glm5next
   against our engines with the full tree.
7. **Ornith 1.5 122B** (qwen35moe, 44.5-132.6 GB): a second flagship on the q36 shape — worth a
   measurement row, or does it belong to the vendor-engine tier by size?
