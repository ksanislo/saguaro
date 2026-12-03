# REVIEW - N2b Qwen3.8-27B roadmap (diff c13dfb561..HEAD)

MERGE-WITH-NITS

Scope: the diff adds exactly two files - `ROADMAP-qwen38-27b.md` (450 lines) and
`REPORT-n2b-qwen38-27b-refs.md` - across six commits (five roadmap steps + report).
Planning-only task; the review below verified the diff's hygiene and re-checked the
roadmap's cites at the line.

## Medium

1. **The in-history dense engine for this exact model is dropped from the roadmap.**
   The first pass (kept for comparison at `ref/ROADMAP-qwen38-27b.md:5,17,26,32-35,38`)
   built decision (A) around the **strata-dense** PR - `origin/pr/775`, commit
   `b1ec14561` (verified present and an ancestor of `origin/pr/775`): a working
   Qwen3.8-27B engine ("48 GDN + 16 gated attention, MTP / DFlash2") with
   `q35_mmt.cu` tensor-core GEMV for 4-8 rows + dp4a for 1-3 (hot path 4's shapes),
   K8V8 int8 KV **by default** with "256K context fits on 32 GB" (hot path 3's int8-KV
   row), `q35_dflash.cu` (hot path 6), GDN state stored FP16 / F32 arithmetic
   (hot path 1), plus a Volta speed precedent and a v1.1.48-donor-tree risk.
   The new `ROADMAP-qwen38-27b.md` never mentions it: the hot-path sections
   (ROADMAP-qwen38-27b.md:96-234) name Basalt (Blackwell-only, :10-12) and
   PolyStrata (kernel body not vendored, :15-17) as the reference sources, and
   `origin/pr/775` appears only as the source of `tests/q35/q38check.py`
   (ROADMAP-qwen38-27b.md:303). The coder's own report verified the pin exists
   (REPORT-n2b-qwen38-27b-refs.md:46, listing `b1ec14561`) yet the rewrite carries
   nothing from it. Since the plan's core ask is "which source's kernel on
   sm_75 / sm_61 / HIP / Metal" per hot path, omitting the only prior same-model
   implementation while citing two sources whose kernels cannot ship is the doc's
   one substantive gap. Fix in the next roadmap edit: either cite strata-dense as
   a kernel/numerics donor (or model-logic precedent) per hot path, or say in one
   line why it is not one (e.g. v1.1.48-era tree, superseded by this tree's own
   native_mmvq/q8-packed/q36 lanes).

## Low (cite precision; all other sampled cites verified exact - see Clean)

2. `ROADMAP-qwen38-27b.md:75,78,150` cite `qwen38-27b.md:33` for the per-position
   cache sizes (fp16 64 KiB over the 16 attention layers, int8 33, k8v5 29,
   nvfp4 18). The text is at `ref/basalt/qwen38-27b.md:34-36` (off by one line).
3. `ROADMAP-qwen38-27b.md:126-127` - "its parity harness `prefill/gdn_rec_parity.cu`
   + `kernels/gdn_chunk_parity.cpp` already runs this very code": the kernel's own
   header (`engines/qfn/src/prefill/gdn_chunk_sm75.cuh:3-4`) lists only
   `kernels.cu` and `gdn_rec_parity.cu` as including it. `gdn_chunk_parity.cpp:4`
   tests the FP32 `gdn_chunk.cu` path; the sm_75 code runs through it only when
   `SAGUARO_GDN_CHUNKED_SM75=1` routes the real dispatch there
   (`engines/qfn/src/prefill/kernels.cu:2771-2772`). Overstated for the second file.
4. `ROADMAP-qwen38-27b.md:58-62` - "one in-file MTP block
   (`basalt/qwen38-27b.md:25-27`)": that range is the 64-layers / 3:1 mix / SwiGLU /
   M-RoPE sentence; the MTP layer is described at `ref/basalt/qwen38-27b.md:14,74,143`.
5. `ROADMAP-qwen38-27b.md:284` cites `docs/SPEEDS.md:31` for the 37.3 -> 95.0
   four-chat curve; 95.0 is on `:32` (the sentence spans 31-32).
6. `REPORT-n2b-qwen38-27b-refs.md:18` says the roadmap file has "449 lines"; it has
   450 at both `23dc8ba25` and HEAD.
7. FYI: `ROADMAP-qwen38-27b.md:64` cites `q36_engine.cu:1094-1096` for the nextn
   tensor set - those three lines load `enorm/hnorm/shared_head_norm`;
   `nextn.eh_proj` loads one line earlier at `:1093` (used at `:2145`). The claim
   still holds across the two cited ranges.

## Clean (brief's checklist)

- **Behaviour OFF / code risk**: the diff touches no code - `git diff` name-status
  shows the two markdown adds only; each of the six commits touches exactly one of
  them. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` have no diff
  base..HEAD, so the generator (`tools/saguaro/extract_qfn_engine.py`) owes nothing,
  as the report claims (REPORT-n2b-qwen38-27b-refs.md:18-20).
- **Locks / threads / stdout interleaving**: no code path involved; the roadmap's
  par-launch facts were checked at the diff line (`q27-par-launch.diff:219210-219221`:
  one host thread per device + per-rank NCCL, EAGER-required deadlock warn at
  `:219354`, 2000 us spin no faster at `:219219-219220` - the roadmap's
  paraphrase at :249-258 is accurate).
- **Generated file discipline**: untouched generator pair, nothing to check further.
- **Tests**: the plan names no test module (planning task, markdown-only diff);
  none run, none owed - consistent with REPORT-n2b-qwen38-27b-refs.md:48-52.
- **Paths / secrets**: no absolute paths outside the repo and no secret material in
  the diff (only hostnames like "mangonel"). `ref/` is in the shared worktree
  exclude (`ref/` at the excludes-file line 39) exactly as disclosed
  (REPORT-n2b-qwen38-27b-refs.md:83-86); `REPORT-*.md` exclude (line 28) confirms
  the disclosed force-add; the roadmap itself is a normal add.
- **Commit hygiene**: six commits, one per plan step + report; no
  Co-Authored-By / Claude-Session / Assisted-by trailers in any message.
- **Cites spot-checked and exact** (all present in this worktree):
  `q36_engine.cu` :1-3, :302/:342/:429/:440/:546, :673, :973, :976, :1094-1096,
  :1202, :1375-1397 ("prompt experts on MMQ (int8)"), :1455-1457 (per-slot K/V fp32
  + recurrent state), :1597-1620 (<2048 rows, "the same bits"), :1699 (k_sh_gu T<=4),
  :1907-1924, :2143-2147, :2369, :3161-3164, :3754-3764/:3762;
  `engines/qfn/CMakeLists.txt:74-79` (gfx906 wave64 compat, `SAGUARO_HIP_GFX906`)
  and :104-115 (`SAGUARO_MMQ_DIRECT`/`SAGUARO_MMQ_TAB`);
  `core/sm75_series.hpp:1-16`; `prefill/gdn_chunk_sm75.cuh:1-22` (prep 1.8 + scan
  8.5 vs 17-18 ms at T=8192, GCH=32, S=128, 3 v-heads per key block, 64 resident
  blocks on a 40-SM T4); `kernels/cuda/q8_sm60.cuh:1-9` (~137 -> 220-270 GB/s
  PH402, `SAGUARO_Q8_SM60=1`); `model_family.hpp:51-58`; `docs/DIVERGENCE.md:485`
  (Q4 ~4x / Q8 ~3.7x); `docs/SPEEDS.md:9` (72.3 Inkling tp2);
  `src/ds4/ds4_kernels.cu:2834` (host-mapped slots + seq flags) and `ik2 --tp`;
  every named file exists (kv_q8/kv_q4, gdn_chunk.cu, gemm.cu, hipblaslt_tuning.hpp,
  both parity harnesses, iq_kernels.cu, q36ref.cu, dflash2.cpp lineage, metal lanes,
  tools/card_tests scripts incl. save_restore/park/pause/end_marker,
  serve/test_family_name.py, docs/UPSTREAM.md/MODELS.md, VIDEO_FPS at
  serve/server.py:3053).
- **ref/ cites verified at the line**: Basalt `meta.hpp:15-28,32-38 (123-line file),
  96-102,108-118`; `qwen38-27b.md:9,12,31,41-59 (45.4->3.1 table rows, 28.8 GB/s),
  66,77,136-137,156-159,165`; `internal.hpp:107+ (FP4 products),157-165 (SplitHand),
  212-216 (side-stream commits),281 (mtp_wg),327-341 (kBatch batch window),
  390-409 (mtp_step/mtp_batch)`; PolyStrata `qwen35.cpp:758-761,414-422,1046` (1,589
  lines), `gdn_mma.hpp:1` + un-vendored `strata/kernels/gdn_mma.hpp` confirmed
  absent, `gdn_mma_control.hpp:1-25`, `STRATA_FATTN` at :434; llama.cpp
  `qwen35.cpp:25-30 (case 64 -> 27B),97-120,495-663,566-569`.
- **Branch-diff cites verified exact**: `q27-mmvq-turing.diff:244040-244043`
  (T4-tuned Q8_0 MMVQ, ~176->246 / ~239->269 GB/s), :517005/:517012-517016
  (q27b shapes; the roadmap's geometry arithmetic is consistent with the {M,K}
  pairs: 4x4352=17408, 4x2560=10240, ssm_out K 1536x4=6144=48x128,
  4x62080=248320, K=5120 on four of five), :515341-515347 (4/16 rows per block,
  shifted last block), :231547-231583 fattn hunk; the GDN-MMA gates at
  `q27-par-launch.diff:233525` (new file), :233982 (`amd_mfma_available`),
  :233999 (`ampere_mma_available`) - correctly read as unusable on sm_75/sm_61.
  "Both branch diffs carry" the fattn path holds (67 fattn-mma hunks in each);
  the mutual diff is 334 content lines (119+215) and the par-launch-side-only
  lines are shifted @@ headers, so "the latter contains the former" holds.
- **History pins**: `14ba7a627` (unsloth MTP-GGUF naming), `6612542e1` (tools),
  `cfc7686c0` (gates), `7f97c35ac` (tools/dflash2_pack.py), `b1ec14561` all exist;
  `tests/q35/q38check.py` confirmed at `origin/pr/775`.

## GPU / test runs

None run and none owed: the plan names no test module and the diff is markdown.
No GPU command was executed. The card rows for P0-P8 stay the manager's, per the
list in REPORT-n2b-qwen38-27b-refs.md:65-79.

## Verdict rationale

Docs-only, hygiene clean, and the cite work holds up at the line except the small
number issues 2-7. Finding 1 (the strata-dense omission) is a roadmap-content gap
worth a follow-up edit before P0/P2 lean on the hot-path tables, but it adds no
code risk and the first pass stays readable at `ref/ROADMAP-qwen38-27b.md`:
**MERGE-WITH-NITS**.
