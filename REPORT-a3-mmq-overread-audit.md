# REPORT - A3: audit every engine for the MMQ row-table over-read fixed in 1.2.12

Branch: `saguaro/q1-a3-mmq-overread-audit` (base dev @ c8e183ca0). No GPU touched (no CUDA/HIP test binaries, no
engine, no nvidia-smi); the card tests are listed below for the manager. CPU-only build checks: nvcc
(/usr/local/cuda-13.1/bin/nvcc, fresh objects under scratch/build-a3), tools/check_hip_compat.py,
tools/check_pre75.py - all pass (results below).

## The over-read (reference)

llama.cpp's mul_mat_q (mmq.cuh) loads the expert row table a whole tile before it checks the count:
`ids_dst_shared[j] = ids_dst[col_low + jt*J + j]` for every j < J (J = mmq_x, up to 128), and its stream-k fixup
reads further still (issue #645: mul_mat_q read up to 80 ids and the fixup ~190 past a table's end; documented
bound: up to about two tiles). llama.cpp's own ids come from a memory pool, so the excess lands in pool memory;
our engines' tables were cudaMalloc'd/arena'd to the exact count, so the read can cross into an unmapped page
("illegal memory access", which allocation ends a page follows the layout).

Two precedents already fixed in the trees:

- **q36 (1.2.12)**: e707df3ed, engines/qfn/src/qwen35/q36_engine.cu - the ident/rinv row tables get 4096 spare
  entries, behind SAGUARO_Q36_MMQ_PAD (bit mask, default 4 = the tables; the crash: a 10,12,11,7 expert split at a
  1024-row chunk).
- **GLM/Maya (main tree, issue #645)**: include/maya/prefill/moe_mmq.hpp carries `IDS_PAD = 512` ("the readable
  entries an ids table needs after its last row") and src/core/glm_prefill.cu sizes S->iota with it and iota's
  across it (glm_prefill.cu:1608, 1717, 1785, 4913).

The fix applied here follows both: pad the `Product::ids` row table past the chunk's rows, behind the engine's own
switch style (read-once env, default = the safe size, the old exact size = the crash repro), and exact in the sense
that matters - the pad's values are never used (write_back is guarded by the tile extents), so answers are unchanged.
512 entries (the main tree's IDS_PAD, 2x the documented bound) is used where a switch exists; q36's 4096 stays as is.

## Audit table (every MMQ / mul_mat_id caller found, engine | file:line | allocation | at risk? | fix commit)

| Engine / target | file:line | ids-table allocation | at risk? | fix |
|---|---|---|---|---|
| qfn q36 (Qwen4 runtime) | engines/qfn/src/qwen35/q36_engine.cu:3011-3012 (gu.ids/dn.ids = ident) | ident/rinv cudaMalloc'd to exactly `ne` | WAS (the 1.2.12 crash) | e707df3ed (already in dev, pre-branch) |
| qfn prompt MoE (strata_prefill, the libstrata_kq-era path): main chunk | engines/qfn/src/prefill/prefill.cpp:1805 (m.ids_identity, used at 5307/5336) | arena `o.take<int32_t>(T * K)` - exact | YES (the arena can end at a page end; gu.total_rows = T * K, so every chunk's last tile reads past the table) | ea9414aad |
| qfn prompt MoE: MTP draft pass | prefill.cpp:2095 (carve), used at 2117 | scratch-region `carve(B * g.hc * 4)` - exact | YES | ea9414aad |
| qfn prompt MoE: local helper | prefill.cpp:2311/2342 (P.ident = h.ids_identity) | shares the table above | YES (covered by the same pad) | ea9414aad |
| qfn prompt MoE: peer card (PeerPrefill) | prefill.cpp:2464/2471 (pp->ident, used at 4965/4977/5044/5055) | peer arena `take(Rt * 4)` - exact | YES | ea9414aad |
| qfn arena accounting | prefill.cpp:2692 (bytes_needed_impl) | counted T * K | YES (must count the pad or loans size short) | ea9414aad |
| qfn dense MMQ (HIP, SAGUARO_DENSE_MMQ=1, Gemm::native_mmq) | engines/qfn/src/prefill/gemm.cu:1270-1279 | ident region `up(kRows*4)` inside one cudaMalloc of `bounds_off + 256` - exact | YES (rows == kRows = 1024 reads ~2 tiles past the ident region, past the 256-byte bounds tail, off the allocation) | ea9414aad |
| qfn dev tools | engines/qfn/src/prefill/mmq_nvfp4_parity.cpp:85,191; mmq_expert_bench.cpp:77 | `cudaMalloc(T * 4)` - exact | YES (dev tools, same class; fixed with the engine) | ea9414aad |
| maya (GLM/Maya, CUDA + HIP) | src/core/glm_prefill.cu:1608/1717 (S->iota, used at 3551/3572) | `T * n_exp_used + mmq::IDS_PAD` (512) | NO - already fixed (issue #645) | - |
| maya-ds4 (HIP build, opt-in SAGUARO_DS4_EXPERT_MMQ=1) | src/ds4/ds4_iq.cu:2215 (MmqScratch::ids, p.ids at 2313/2368; mmq_ids_pad at 2108) | grow-only cudaMalloc of `(nrows + 256) * 4`, iota of `sc.rows + 256` | YES - the +256 tail covered the ~190 measured but not the documented bound (up to ~2 tiles = 256, off-by-one prone), and the scratch is an exact cudaMalloc, not a pool | 39fabf4ed (256 -> 512, SAGUARO_DS4_MMQ_IDS_PAD) |
| maya-hy4 | src/hy4/ds4/ds4_iq.cu:2569 (same copy, p.ids at 2651/2706; mmq_ids_pad at 2463) | same +256 | LATENT - maya-hy4 defines MAYA_DS4_IQ_ONLY, which excludes the whole MMQ section from its build today; fixed with the copy so enabling it does not inherit the class | 5d4e62ef2 (same change, same switch name) |
| maya-mm3 | src/ds4/ds4_iq.cu via _mm3_gguf_sources (CMakeLists.txt:1047, 1061) | - | NO - MAYA_DS4_IQ_ONLY drops the MMQ section ("its AMD prompt experts' MMQ ... left out", CMakeLists.txt:1059) | - |
| saguaro-ling | src/ds4/ds4_iq.cu (CMakeLists.txt:1497) | - | NO - MAYA_DS4_IQ_ONLY + the MMQ section is HIP-only (ling is sm_61+ CUDA-tier) | - |
| ernie rx (libmaya_ds4_ernie_rx.so) | src/ds4/ds4_iq.cu via tools/ds4/build_ernie_rx.sh:15 | - | NO - the script passes -DMAYA_DS4_IQ_ONLY (line 10) | - |
| maya-ik2 | CMakeLists.txt:189-196 | no ds4_iq.cu, no MMQ at all | NO | - |
| src/metal (GLM on Metal) | src/metal/glm_metal.cpp:103-112 (ggml_mul_mat_id) | ggml-metal's own mm_id kernel, not mmq.cuh; ids are ggml tensors it owns | NO - different kernel family, no MMQ tile read | - |
| q36ref tool | engines/qfn/src/qwen35/q36ref.cu:571 (s.ids) | router expert ids for per-expert gemv launches, not an MMQ row table | NO (guarded per-id reads) | - |
| prefill KV streaming | engines/qfn/src/prefill/prefill.cpp:1686-1692 (m.ident_table) | page-table identity for the KV staging pool, not passed to any Product | NO | - |

Not MMQ callers checked and cleared: src/core/glm_fast_path.cu (no ids tables - only mmq_scratch_reserve for the
ggml pool's lazy allocations), engines/qfn/src/dsv41 (no MMQ), strata decode kernels (native grouped kernels with
per-row guarded ids, not mmq.cuh), engines/qfn/src/prefill/moe_mmq_tab.cuh (the pointer-table launch reads the same
ids table as the main path - covered by the caller-side pads), mmq_kq_lib / mmq_nvfp4_w4a4 / mmq_nvfp4_w4a8 /
moe_mmq.cu (library TUs; they receive, never allocate, the tables).

## What changed (files, one commit per engine)

- **ea9414aad** qfn: `mmq::ids_pad()` added to engines/qfn/include/strata/prefill/moe_mmq.hpp (SAGUARO_MMQ_IDS_PAD,
  default 512, negative clamps to 512, 0 = the old exact tables); the pad applied to m.ids_identity (alloc 1805,
  per-prompt iota 3119), the draft pass's carved ident (2095/2108), the helper's rewrite (2342), the peer's pp->ident
  (2464/2471), Gemm::native_mmq's ident region (gemm.cu 1270-1279), the arena accounting (prefill.cpp:2692, keeps
  loans/prices honest - +2 KiB per chunk), and the two parity/bench tools' exact cudaMallocs.
- **39fabf4ed** ds4: `mmq_ids_pad()` next to mmq_on() in src/ds4/ds4_iq.cu (SAGUARO_DS4_MMQ_IDS_PAD, default 512,
  256 = the old tail); MmqScratch's ids alloc and the two mmq_iota fills use it (+1 KiB of scratch).
- **5d4e62ef2** hy4: the identical change in the copy src/hy4/ds4/ds4_iq.cu (latent - not compiled into maya-hy4
  today; kept byte-parity with the src/ds4 copy, which it already mostly is).

Answers unchanged: the pad entries are read but never used (write_back guards on the tile extents; the bounds table
- ids_src - is read per expert index, guarded, and was left exact-size as in the two existing fixes).

## Tests run and results (all CPU-only, no GPU touched)

- `python tools/check_hip_compat.py .` - PASS (exit 0; every CUDA name the HIP build compiles has a mapping).
- `python tools/check_pre75.py .` - PASS (exit 0; 168 Pascal-tier sources incl. engines/qfn, every sm_70+ intrinsic
  behind its guard).
- nvcc build checks (scratch/build-a3/run.sh, new objects):
  - src/ds4/ds4_iq.cu (CUDA world) - compiles, exit 0 (374 s).
  - src/hy4/ds4/ds4_iq.cu (CUDA world) - compiles, exit 0 (471 s).
  - engines/qfn/src/prefill/prefill.cpp - compiles, exit 0 (this TU calls mmq::ids_pad() at the five edited sites).
  - engines/qfn/src/prefill/gemm.cu - compiles, exit 0 (the edited lines are in the SAGUARO_PREFILL_MMQ+__HIPCC__
    block nvcc does not compile; see open question 1).
  - ids_pad() smoke TU (scratch/build-a3/ids_pad_smoke.cpp): default 512, SAGUARO_MMQ_IDS_PAD=0 -> 0 (the old exact
    tables, the repro), SAGUARO_MMQ_IDS_PAD=-3 -> clamps to 512.
- NOT buildable in this worktree (limits, not failures): the ds4/hy4 MMQ sections are HIP-only - `nvcc
  -DMAYA_USE_HIP=1` emulation stops at the pre-existing `prop.gcnArchName` (a HIP-only cudaDeviceProp member in
  fused_on, src/ds4/ds4_iq.cu:2432), and tools/hip_syntax_check.py needs a ROCm install, which this box does not
  have. mmq_nvfp4_parity.cpp / mmq_expert_bench.cpp need ggml.h from the pinned llama.cpp checkout (third_party/ggml
  here carries only ggml-common.h); their edits are the same two-line pad as the tools' siblings.

## Card tests for the manager (left undone here - no GPU allowed)

1. qfn engine: build saguaro-qfn; run a prompt that forces a >= 1024-row chunk (T * K rows) with expert splits like
   the q36 crash (10,12,11,7 at a 1024-row chunk); repeat with SAGUARO_MMQ_DIRECT=1 and with the peer-card path.
   Repro check: SAGUARO_MMQ_IDS_PAD=0 must reproduce the old exact-table behaviour (crash under the right layout),
   default must not.
2. qfn tools (after the engine build): mmq_nvfp4_parity, mmq_expert_bench; and compute-sanitizer --tool memcheck on
   mmq_expert_bench at a T whose rows end near a page end (the issue #645 method: ids pad 0 vs default).
3. ds4: HIP build of maya-ds4; SAGUARO_DS4_EXPERT_MMQ=1 (+ SAGUARO_DS4_EXPERT_MMQ_MIN=1 to force small sets onto
   MMQ); compare SAGUARO_DS4_MMQ_IDS_PAD=512 vs 256 vs 0 for both answers (must be bit-identical) and stability.
4. qfn HIP dense path: SAGUARO_DENSE_MMQ=1 on the AMD build (Gemm::native_mmq's ident region).
5. hy4: nothing to run today (the MMQ section is not compiled); only after MAYA_DS4_IQ_ONLY is dropped for it.

## Open questions

1. The ds4/hy4 HIP-guarded regions could not be compile-checked here (no ROCm; nvcc emulation blocked by the
   pre-existing gcnArchName). check_hip_compat.py passes and the edits mirror mmq_on()'s read-once idiom, but the
   manager's HIP build of maya-ds4 is the real check.
2. Pad size: 512 entries (the main tree's IDS_PAD, 2x the documented "up to about two tiles" bound) was used for
   the new pads; q36 uses 4096. If the manager prefers q36's margin everywhere it is a one-value change per engine
   (the env switches allow an A/B without rebuilding).
3. prefill.cpp's arena accounting (bytes_needed_impl) now counts the pad: +2 KiB per chunk - borderline loan layouts
   may pick a chunk one step smaller (the safe direction; the comment there already says over-counting is safe).
4. The hy4 copy's fix is latent (MAYA_DS4_IQ_ONLY excludes it). If hy4 is ever meant to carry the prompt-expert MMQ,
   its own enablement must also drop that define - the pad is already there when it does.
5. Whether the two dev tools (mmq_nvfp4_parity, mmq_expert_bench) should get the pad by default or only when they
   prove the crash: they are fixed with the engine here, on the same reasoning as the main tree's pool-vs-cudaMalloc
   note (their exact cudaMallocs are the same class q36 crashed in).