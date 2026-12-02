# U90-PREVIEW (read-only, 1.2.7 input): upstream Project Maya v1.1.89 + v1.1.90 against dev (2026-12-01)

Scope (per PLAN-u90-preview): (1) per upstream commit of v1.1.89/v1.1.90 what it changes for users, which engine,
on-by-default or opt-in, exact or answer-changing; (2) a trial merge of v1.1.90 into a scratch branch of dev
(`git merge --no-commit`, analysed, aborted) with per-hunk resolutions; (3) the rename layer: names upstream added
that `tools/saguaro/rename_upstream.py` must map; (4) upstream PR refs newer than pr-eval-3's (#1441) whose content
v1.1.90 does not carry: take-now / later. **No code changed, no GPU touched, no tests run (the plan names no test
module).** git plus a scratch hunk-printer (`scratch/u90-preview/hunks.py`) were the only programs beyond the
filesystem.

State: dev = `saguaro/qfn-first` @ `3cc532d49` (HEAD here), VERSION `1.2.6-dev`; v1.1.88 (`3ab51d48c`, merged by
u88) is an ancestor; `git merge-base HEAD v1.1.90` = v1.1.88 exactly, so the trial merge brought exactly the 20
commits of `ref/upstream-v1190-commits.txt` (9 in v1.1.89 @ `4967f88ca`, 11 in v1.1.90 @ `aad6b12c5`).

## 1. The 20 commits, one row each

Engine names are upstream's (`maya-ik2` = our `saguaro-ik2`, `maya.py` = our `saguaro.py`). "Exact" = the rows and
sums, and so the answers, are unchanged by the commit itself; where the commit message says "the same answers", it
is marked exact. Upstream's own claims are its claims - the cards to re-verify them are the manager's (section 5).

### v1.1.89 (v1.1.88..v1.1.89, oldest first)

| Commit | Engine | What changes for users | Default | Exact? |
|---|---|---|---|---|
| `e1a67ab18` | ik2 | `IK2_RECENT`: a staging area inside the VRAM tier keeps the last tokens' fetched experts, so a token finds what earlier tokens fetched (offload path, bus-fetch decode mode); the slots come out of the tier, so prompts read slower as N grows | opt-in (`IK2_RECENT=1`; off by default) | exact (an expert's bytes are the same wherever they sit) |
| `a54b4bf61` | ik2 | `IK2_RECENT=1` grown: kept slots read in place by prompts (no extra copies), a size rule (`IK2_RECENT_PCT`, 25% of the tier), per-prompt keeps of hot-layer misses; 1-2% slower 2K/8K prompts vs +25-45% decode on 8/10 GB cards | still opt-in | exact |
| `392dd473b` | ik2 | VRAM savings on every card (merged K/V allocation ~80 MiB on Inkling 2 Mini, planar Q8_0 scales in one block, FP16 copies of FP8 rows only where cuBLAS attention reads them); `IK2_VRAM_TRACE=1/2` (debug); **`IK2_RECENT` now on by itself where the engine picks the bus-fetch decode mode (one NVIDIA GPU, Linux, looped model with its profile, from the second start on)** - `=0` off, `=1` on wherever it can run | VRAM rework: always; recent: auto-on on Linux+NVIDIA one-GPU bus-fetch | exact (layout only; recent exact per the row above) |
| `9f83b529e` | ik2 CPU lane | faster NVFP4 lane rows (AVX-512: one permute per sub-block, no per-sub-block conversion/multiply; AVX2 variant); the lane's NUMA placement extended to every model whose experts the lane has rows for (was Inkling 2 Small's), skipped for taskset-ed processes and predicted bus-fetch; the calibration's lane timings measured on their own thread (a PC's first start decoded ~0.6x before this); `IK2_LANE_ROWS=avx2/scalar` (tests) | always (NUMA off below 2 nodes / restricted CPU sets) | exact (same bits as `ik2_exact.h`'s `row_dot`) |
| `95f7398b1` | ik2 | `IK2_WLEND`: between prompts the prompt work buffers' rows past the first 128 hold more experts and give them back before a chunk runs (pins/allocates nothing); `IK2_WLEND_CHECK=1` (tests); `IK2_HEADROOM_MB` (experimental, off: a request-taken extra expert block from the card's free memory above N); the bus-fetch decode estimate counts the kept experts; `IK2_HOT_POOL` (tests) | WLEND: on in the bus-fetch decode mode (one NVIDIA GPU, one conversation, no KV streaming, no drafting on that path); HEADROOM_MB: off | exact |
| `b7e4747cf` | serve/web | the chat page's three.js starter idea becomes a full Neptune scene spec (both idea lists share one text) | n/a | n/a (UI text) |
| `dba65b425` | docs/ik2 | SETTINGS wording (MAYA_GLM_PRESTAGE, IK2_RECENT say their effect; IK2_HEADROOM_MB marked experimental); the lending's platform guard names only the platforms it has | n/a | no behaviour |
| `c9f556014` | ik2 (Windows) | IK2_RECENT and IK2_WLEND on by default on Windows with one NVIDIA GPU too, gated: they turn on by themselves only where the experts left pinned in RAM fit Windows' pinning budget and the free RAM (1.5 GiB beside), else one "recent experts: off for this run" line and the release's load; a refused staging allocation ends the feature, not the start | Windows-only defaults (Linux: same code as before) | exact |
| `4967f88ca` | release | v1.1.89 VERSION/CHANGELOG; the portability check takes `__builtin_LINE` (nvcc + MSVC compile it); SETTINGS `IK2_WLEND` row | n/a | n/a |

### v1.1.90 (v1.1.89..v1.1.90, oldest first)

| Commit | Engine | What changes for users | Default | Exact? |
|---|---|---|---|---|
| `ca6337556` | ik2 + setup + serve + build | **Intel Arc support (preview)**: `maya-ik2` builds on oneAPI/SYCL (Windows and Linux/WSL2), `--backend intel`, setup auto-picks Intel on a PC whose only usable GPU is a discrete Arc card >= 8 GB (integrated Intel GPUs refused); Inkling 2 Mini only, one GPU, text only, no drafting/pictures/multi-GPU; oneMKL's SYCL BLAS used when installed, else own kernels; `--bench` and the Monitor name the Arc card; new: `include/maya/sycl_compat/*`, `src/platform/sycl_onemkl_shim.cpp`, `tests/sycl_compat_test.cpp`, `tools/test_setup_intel.py`, `docs/INTEL_ARC.md` rewritten; maya.py +284 (check_intel_pc, INTEL_MODELS_ONLY, build-sycl), setup.py +142 (compiler/oneMKL checks); this is also where maya-ik2 starts reading Q2_0/MXFP4 experts on Intel | preview, opt-in (`--backend intel`; auto-pick only where no NVIDIA/AMD card exists) | n/a for a new backend; NVIDIA/AMD builds take the same paths as before |
| `d4b8712b5` | glm (HIP) | opt-in MFMA wave64 twin of the wmma2 MLA prompt attention for CDNA3/4 (gfx942/gfx950): `MAYA_GLM_PREFILL_ATTN=mfma` (a contributor measured ~+28% prompts at 25K on an MI350P, untested on gfx942); `tests/hip/glm_prefill_attention` extended | opt-in, default unchanged (F32 kernel on CDNA; ignored off CDNA) | not bit-exact vs the F32 kernel (FP16 products, F32 sums) - answer-changing when enabled |
| `86f7cbeba` | docs | the MFMA value's wording: its contributor's measurement | n/a | n/a |
| `902475c9e` | setup | `--bench` on Intel: the drafting part says "no drafting" where the config asks `--drafting auto` (plain decoding on Intel); the same lines on other backends | n/a | n/a (output wording) |
| `6e78dc064` | glm (kernels) | **the DSA indexer's HM 3 histogram compiles for Pascal (sm_60/61) again** (upstream #1431): `__match_any_sync` needs sm_70; below sm_70 the branch counts one atomic a lane (the same histogram; the indexer never runs below CC 8, it only has to compile). Restores sm_60/61 builds of the GLM engine that v1.1.86 broke - **relevant to our P40 (sm_61)** | automatic (compile fix) | exact (sm_70+ compiles the same code) |
| `070e0d2c4` | hy4 (kernels) | **the vision tower's BF16 packing compiles on Windows with an AMD card** (upstream #1368): `std::memcpy` in device code -> `__builtin_memcpy` in `hy4_vision.cu`'s `pack_act16`; the Hy4 engine did not build on Windows HIP (gfx1201/gfx1151) from v1.1.84 to v1.1.89. Our gfx1201 matters for Windows builds only (we run Linux) | automatic (compile fix) | exact (NVIDIA compiles the same line) |
| `fc8b16766` | ik2 (Windows) | upstream #1378: on Windows with one NVIDIA card the load reads Windows' per-process pinning budget *before* planning the VRAM tier; where the experts left in RAM pass what is left of it, the pools are planned with the cache path's least from the start (one NOTE says so) - fixes Inkling 2 Small starts ending "the VRAM tier is too small for the cache path" when Windows refused part of the pin; `IK2_TIER_CACHE_MIN=0` keeps the old plan | automatic on Windows (nothing changes on Linux, AMD, or where the experts fit); Windows compile-only upstream | exact (it plans the same paths earlier) |
| `618240fa6` | docs | README: four user speed reports (#1170, #1356, #1383, #1429) | n/a | n/a |
| `714c47067` | ik2 (kernels) | the Q2_0/MXFP4 readers move into kernels of their own: the row-dot/grouped/window/matrix/FP16-decode kernels are built with and without the two types and a launch takes the with-them kernel only for a Q2_0 or MXFP4 matrix - undoes v1.1.89's register/speed tax on the other types ("instruction for instruction v1.1.89's again", compared on an sm_70 build); Intel keeps one kernel for every type | automatic (speed/regression fix on NVIDIA + AMD) | exact |
| `b8182120a` | ik2 (Intel) | Intel Arc (Windows) offload path: a token's missing experts are host-copied on a queue of their own while the experts already in VRAM run (IK2_HFETCH, on by default on Windows-Intel, off on Linux-Intel unless `=1`; not a setting on NVIDIA/AMD - it sits inside the Intel build guard); `IK2_AHEAD=4` look-ahead copies behind the visit's own on Intel | on by default on Windows+Intel only | exact (same rows and sums) |
| `aad6b12c5` | release | v1.1.90 VERSION/CHANGELOG; README + docs/INTEL_ARC Intel Arc lines and the Arc B580 speed row; SETTINGS `IK2_HFETCH` row; the three fixes (#1431, #1368, #1378) and README speed reports in the CHANGELOG | n/a | n/a |

Answer-risk for the intake as a whole: nothing in these 20 commits changes answers by default on our fleet. The
default flips (`IK2_RECENT`, `IK2_WLEND`, `IK2_KEEP_EST` on Linux+NVIDIA one-GPU bus-fetch mode; Windows-only ones)
change decode speed and tier layout, not the rows; the only answer-changing knob is
`MAYA_GLM_PREFILL_ATTN=mfma`, opt-in and CDNA-only (inert on our gfx1201). The two compile fixes (Pascal, Windows-
HIP-hy4) restore builds we care about. The biggest regression risk is `714c47067`'s kernel rebuild (claims
instruction identity on sm_70 for the non-Q2_0/MXFP4 kernels - our T4/P40/V100/gfx1201 ik2 builds should be
compared and benched).
