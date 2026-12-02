# A2 - engine feature parity re-audit (Saguaro 1.2.7-dev, tree @ 737d44876, base ae090f7e9)

Read-only re-audit of the 1.2.5 audit (`ref/REPORT-a1-engine-parity.md`, copied in here - re-extracted
from this repo's git history at c2545e56b, since `/data/llm/saguaro-q1-a1-engine-parity/` is off-limits
from this worktree). Every cell was re-checked on THIS tree and marked **[=] unchanged** or **[C] changed**
against that audit; all `file:line` cites below are this tree's lines (the a1 lines had shifted).
No code changed, nothing built, no server started, no GPU touched, no tests run - the plan forbids it.

Engines: QFN = engines/qfn (saguaro-qfn, driver in serve/qfn_engine.py). GLM = src/ (saguaro-glm).
DS4 = src/ds4 (saguaro-ds4). ERNIE-5.5-Flash = the same engine on its own quant rows (new since a1, 1.2.6).
MM3 = src/mm3, HY4 = src/hy4, IK2 = src/ik2, LING = src/ling (saguaro-ling - now in this tree, no longer
upstream-only; the a1 "Ling is on the merge line" caveat is gone).

The shared server (serve/server.py) runs the queue and priorities (PRIORITY_* at :382-390, FairLock
:428, idle grace `SAGUARO_PRIORITY_IDLE_S` :425) for every engine; what differs is each engine's READY
words, which the server now reads at :1662-1802 (`can_pause` from `pause`, `keeps_stopped_read` from
`keepread`, the solo-ik2 no-word rule :1783-1794, the old-binary name fallbacks :1741/:1801).

## The table

| Engine | max context (ceiling + limit) | 1M possible | K/V VRAM elastic | host/pinned RAM elastic | other per-context buffers by --max-context | conversations saved/restored | request priority (pause, keepread) | refused read fails only the request | fatal-signal stack print | sm_75 tensor-core paths | sm_61 path | HIP path | AVX1-only CPU rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **QFN** (engines/qfn) | [=] no engine clamp: int64 `--max-context` default 4096 (generate.cpp:999,3004; refused >= 2^31 :3874); launcher caps 1,048,576 = trained 262,144 x YaRN 4 (tools/qfn_fit.py:68,194-206; saguaro.py:749); memory + YaRN limit it | [=] **yes** - 4x T4 measured (docs/SPEEDS.md:8); elastic YaRN past the trained length (qfn_fit.py:62-68) | [=] **yes, default**: solo pools/keys grow with the context (`SAGUARO_KV_VRAM_ELASTIC` on unless =0, generate.cpp:228-231); batch slots growable pages opt-in (`SAGUARO_ELASTIC_SLOTS` :224-227,237) | [=] **yes**: host K/V pins 32768 cells ahead of the conversation only (`kSoloPinAhead` :3891; `SAGUARO_KV_HOST_ELASTIC` on with --serve :5845; kv_host_growth.hpp) | [=] batch-slot sessions still carve their whole --max-context at load without `SAGUARO_ELASTIC_SLOTS` (:224-228,6070-6084); conversation cache | [=] **yes**: `--session-dir` files + LRU by files/GiB/days (generate.cpp:3228-3232, help :1033-1044, append-save :16795-16796); the setup writes it into every QFN config (saguaro.py:8878,9320) | [=] no `pause` word (READY prints `stop` only, generate.cpp:13669): the engine admits and yields its slots itself; a solo STOP keeps the request at the token reached (#1620, :11852; server.py:10903). **[C] the batch leg changed:** a stopped batch read keeps its part - `slot_keepread=1` / `layer_pause=1` INFO words (:13485-13502), `BRA 0 cancel kept=<n>` + `keep_stopped_read` (:17617,17696; qfn_engine.py:928-931) | [=] **yes**: refused reads drain and fail only the request (read_backing.hpp, include :63; solo refusal gate `SAGUARO_TEST_REFUSE_AT` :23405) | [=] **yes**: own handler, SIGSEGV/BUS/ABRT/FPE/ILL (generate.cpp:2835-2863) + SIGUSR1 host-K/V ring (:2871) | [=] Turing series still **opt-in** `SAGUARO_SM75_PERF` - "we have no sm_75 card to confirm them" (sm75_series.hpp:1-8; verify.cpp:324-337); FP16 mma m16n8k8 (tc_sm75.hpp:5) | **[C] no build flag needed**: sm_60/61/70 are "a supported Saguaro tier: asking for them in CMAKE_CUDA_ARCHITECTURES builds them, flag-free" (engines/qfn/CMakeLists.txt:9-10,241-242; an old `-DSTRATA_EXPERIMENTAL_SM60` fails naming its replacement, engines/qfn/cmake/saguaro_old_names.cmake:24); MIN_CC 61 (qfn_fit.py:36); sm_61 defaults table empty pending a P40 sweep (`SAGUARO_SM61_DEFAULTS=0` off-switch, nv_defaults_test.cpp:2,36-42); P40 measured (docs/MODELS.md:40, docs/SPEEDS.md P40 row) | [=] **first-class**: own backend (engines/qfn/CMakeLists.txt:128 `include(cmake/hip_backend.cmake)` = engines/qfn/cmake/hip_backend.cmake); gfx12 prompt defaults ON on Linux (gfx12_platform_defaults.hpp:10); RX 9070 XT measured (MODELS.md:40) | [=] **yes**: kq_avx1 / q2_avx1 / iq_avx1 compiled /arch:AVX (engines/qfn/CMakeLists.txt:1918,1930-1935; saguaro.py:1462-1470) |
| **GLM-5.3** (src/) | [=] no engine clamp: int64 `--max-context` default 4096 (generate.cpp:85,395,5546); memory limits it | [=] **yes** - elastic on by default since 1.2.5: "a 20K read at 1M ran 0.99x the 32K time with 0 MiB pinned" (CHANGELOG:212-216); the setup menu reaches 1048576 (saguaro.py:139) **[C]** (the a1 "menu tops at 128K" gap is closed) | **[C] yes, default**: `SAGUARO_GLM_ELASTIC` unset means ON (glm_model.cu:1843 `glm_env_default_on`, :3875-3881); the state is reserved and backed as it fills (load_pack elastic layout :1838; per-sequence reservations :707); CUDA only (HIP keeps the static carve :1838) | **[C] yes, default**: the pinned latent cache is a granule arena registered as positions are written (glm_model.cu:960-1003; `SAGUARO_GLM_KV_PIN_GRANULE_MB` :944-946) - streaming no longer needed to get it | **[C] elastic now**: the DSA/KDA state caches ride the elastic reservation (:1838; knobs `SAGUARO_GLM_ELASTIC_KV_GB` / `_POOL` :1848-1849,3905-3906); `kv_resident_cells` window (:882-891,1813) | [=] **yes, default**: `SAGUARO_GLM_SLOTS` (4) files + `SAGUARO_GLM_SLOT_RAM_GB` (generate.cpp:1390-1424); PAUSE keep holds a paused conversation (:1320) | [=] **yes**: READY `stop pause [multi=n]` (generate.cpp:5039-5040; multi gate :2720); server takes can_pause/keeps_stopped_read from the word (server.py:1724-1727) | [=] **yes**: per-request ERR lines (generate.cpp:2119,2273,2337,2434-2440) | **[C] yes**: shared fatal trace (generate.cpp:19,5446; include/maya/platform/fatal_trace.hpp:34-35) - was "no" in a1 | [=] int8 MMQ prefill on the int8 tensor cores (src/core/glm_prefill.cu:11,36,123; the FP16 grouped-wmma variant is Volta-only, :192-193,224-227); wmma 16x16 prefill attention (kernels/cuda/glm_batch.cu:875-918); EXL3 wmma (kernels/cuda/exl3.cu) | [=] **yes**: MIN_CC 60 (saguaro.py:123); DP4A with the vmad fallback (kernels/cuda/glm_fast.cu:21,52); the 4-KB Pascal kernel-param guard (exl3.cu:2086-2096) | [=] builds and runs, self-tests pass on an RX 9070 XT (docs/MODELS.md:35); RDNA4 fused MoE prefill (src/prefill/moe_fused_rdna4.cu) | [=] **yes**: native expert rows use the AVX1 rows (src/kernels/cpu/native_expert.cpp + iq_avx1.cpp; the family map saguaro.py:1462-1470) |
| **DeepSeek-V4.1** (src/ds4) | [=] no engine clamp: int64 `--max-context` (ds4_main.cpp:4656); the setup menu tops at 1,048,576 (saguaro.py:643) | [=] **yes**; with elastic caches the ceiling costs nothing at the load (1.2.5 CHANGELOG:253-257) | **[C] yes, default**: `DS4_ELASTIC_CONV` unset = on where it works (ds4_model.cu:1841-1854); condition: one-GPU GGUF MXFP4 layers, no TP (`el_layers_ok` :1858-1865, `el_open` :1866-1885); each conversation's ckv/ik are reservations backed as they grow (:10786-10791,10823-10826) - a1 had it opt-in | [=] partial: expert RAM tier + huge pages + `--ssd-cache`; no per-context host KV - the caches live on the GPU | [=] whole-context ckv/ik now address-space reservations (ds4_model.cu:10786); prompt-path buffers; **[C] restore points default ON** (server default 4: serve/server.py:1415-1433; engine side ds4_main.cpp:1761) | **[C] yes, default**: `SAGUARO_DS4_SLOT_KEEP` was opt-in in a1; now every serve run keeps displaced conversations (ds4_main.cpp:19-20,865-883; dir :1322; the setup names `<model>/var/slots`) | [=] no `pause` word: READY `stop [multi=n] [keepread]` (ds4_main.cpp:795-800); `keepread` (default on) keeps a STOPped read at its deepest keep point; mid-answer cuts are STOP | [=] **yes**: per-request ERR lines (ds4_main.cpp:1549,1649) | **[C] yes**: fatal trace (ds4_main.cpp:38,4575; fatal_trace.hpp:34-35) | [=] int8 m16n8k32 split as four m8n8k16 on sm_75 (ds4_kernels.cu:1329-1336; `DS4_INDEX_TC_SM75` :4335-4385); FP16-only TC prompt chunks on sm_70/75 (:4516); `DS4_ATTN_V7_T4` fits sm_75's 64 KB (:4762-4767) | [=] **no**: `DS4_MIN_CC` 70 (saguaro.py:583,639) - Pascal not offered (DP4A IQ kernels exist; the same kernels' lane now builds for sm_61 in saguaro-ling) | **[C] runs**: measured on an RX 9070 XT with the GGUF quants, 14.6 tok/s writing (docs/MODELS.md:36; 1.2.5 CHANGELOG:261-264; `--ssd-cache auto` on AMD) - a1: "compiles, never run" | [=] GGUF lanes have AVX1 (ds4_iq_cpu.cpp:781 includes iq_avx1_kern.inc; :71-74); EXL3 lane: AVX2/AVX-512 tiers + scalar, no AVX1 (src/kernels/cpu/exl3_cpu.cpp:4-8); saguaro.py:1462-1470 |
| **ERNIE-5.5-Flash** (on src/ds4) - row new since a1 (1.2.6) | no engine clamp (ds4_main.cpp:4656); `ERNIE_CONTEXTS` 32768-1048576 (saguaro.py:634) | **yes** - "contexts to 1M on elastic caches, the house rule like every engine"; past the trained reach the answer is extrapolation: the compressed layers run the pack's YaRN, the MLA layers plain RoPE (CHANGELOG:69-74; docs/ERNIE55.md; docs/MODELS.md:41) | **yes, default**: same `DS4_ELASTIC_CONV` - the six MLA layers' latent rows + indexer keys are conversation 0's pool reservations (ds4_model.cu:4697-4699; :1856-1865 met: one GPU, GGUF MXFP4) | same as DS4: expert RAM tier + SSD reads, no per-context host KV (docs/MODELS.md:41) | same as DS4 (reservations of the pool, ds4_model.cu:4697); one request at a time | **yes**: kept conversations by the default DS4 slot keep (ds4_main.cpp:865-883; CHANGELOG:68) | same as DS4: `stop` + `keepread`, no `pause` (ds4_main.cpp:795-800) | **yes**: same engine ERR paths (ds4_main.cpp:1549,1649) | **yes**: same install (ds4_main.cpp:4575) | same kernels as DS4 (ds4_kernels.cu:1329-1336,4516,4762-4767) | **no**: V100 and newer (docs/MODELS.md:41; saguaro.py:583) | **not run as host**: engine compiles for HIP (gfx1201 checked), "the ERNIE path itself has not run on an AMD GPU yet"; an AMD card beside the NVIDIA one reads the most-routed experts (opt-in `DS4_ERNIE_RX`, measured RX 6700) - docs/MODELS.md:41, docs/ERNIE55.md:62-67 | GGUF IQ quants run on the maya-ds4 GGUF lane with its AVX1 rows (ds4_iq_cpu.cpp:781; saguaro.py:1462-1470) |
| **MiniMax-M3.1** (src/mm3) | [=] int32 max_ctx default 32768 (mm3_model.hpp:28); menu to 1,048,576 (saguaro.py:682); the recommendation caps at the measured `MM3_TESTED_CONTEXT` 262144 (:684) | [=] **yes** in code; end-to-end runs past 262144 not done (saguaro.py:684) | **[C] yes, default**: index keys start at 32768 positions and grow (mm3_model.cu:669-675,2263-2276; `SAGUARO_MM3_ELASTIC=0` = old carve; needs VMM, no `SAGUARO_MM3_IC_STREAM`, no --tp :2276) - a1: opt-in | **[C] yes, default**: the streamed host K/V pins in one 32768-position step, doubling, whole steps back (mm3_model.cu:574,2148,2557; `SAGUARO_MM3_KV_HOST_ELASTIC=0` = old whole-cache pin) - a1: "no, pinned whole" | [=] suffix-draft Lookup `max_ctx + 4096` (mm3_main.cpp:801); each conversation's ic/index range | [=] **opt-in, narrow**: `SAGUARO_MM3_SLOT_DIR` saves a conversation only with KV streaming and one at a time (mm3_main.cpp:392,794,1269) | **[C] `keepread` now said**: READY `stop keepread` solo (:813), `stop multi=n keepread` (:1275) - a1's shared/server gap closed; still no `pause` word | [=] **yes**: malformed/oversize GEN ERRs that request only (mm3_main.cpp:836-852) | **[C] yes**: fatal trace (mm3_main.cpp:67,2238) | [=] Turing mma m16n8k16 FP16 over int8 K/V (mm3_kernels.cu:2515); EXL3 wmma sm_70/75 (mm3_exl3.cu:28,306) | [=] **no**: `MM3_MIN_CC` 70/80 (saguaro.py:675-677; GGUF lane 70 :730) - Pascal not offered | **[C] runs**: RX 9070 XT, Maya GGUF at 16K, 5.0 tok/s writing (docs/MODELS.md:37; 1.2.5 CHANGELOG:293-296) - a1: "compiles, never run" | [=] GGUF lane AVX1 (shared ds4 rows); EXL3 lane scalar, no AVX1 (exl3_cpu.cpp:4-8; saguaro.py:1462-1470) |
| **Hy4-Flash** (src/hy4) | **[C] clamped to the pack's trained `context_length` - but that pack value is the model's native 1M** (hy4_model.cu:5086; hy4_fit.py:31-32 "1M: the model's own trained context - the GGUF's context_length"); menu to 1048576 (hy4_fit.py:31) | **[C] yes**: the native 1M is offered; a 1M start charges one elastic 32K step, "131072 and 1M need the same bytes at the load" (1.2.5 CHANGELOG:232-235; docs/MODELS.md:235-236) - a1: "no, blocked by trained length" | **[C] yes, default**: VRAM rows live in a reservation that doubles as cells are written (`HY4_KV_VRAM_ELASTIC` on by default, :2071-2074,4355; HIP too since 1.2.6's 2 MiB-step fix :4609) - a1: no | **[C] yes, default**: streamed host rows pin granule by granule in 32K steps (`HY4_KV_HOST_ELASTIC` on; the promise+proof gate :4181-4200) - a1: "host rows for every position sized up front" | [=→C] the elastic rows/pools aside, still ctx-sized: snap points `max_ctx/snap_every` (hy4_model.cu:1178), hidx :1878-1881, pslot :4178, indexer pool rows `max_ctx/ix_kpool` :2316 | [=] **yes**: `HY4_SLOT_DIR` conv-<hash> files (hy4_main.cpp:762,981); still not with KV streaming or a drafter (:983) | **[C] yes**: READY `stop pause keepread` (hy4_main.cpp:988-996); PAUSE / PAUSE keep parsed (:448); an answer pauses at its next decode check, a read at the next chunk gate, state kept (1.2.5 CHANGELOG:137-139) - a1: only `stop` | [=] **yes**: per-request ERR lines (hy4_main.cpp:1030-1048) | **[C] yes**: fatal trace (hy4_main.cpp:118,1929) | [=] runs on T4 via the FP16 path (docs/MODELS.md:38 "measured on 4x T4 (FP16 path)"); the vision tower needs `HY4_VISION_F16` since sm_75 has no BF16 TC (tools/hy4_fit.py:9); no sm_75-specific op set | [=] **no**: MIN_CC 70 (tools/hy4_fit.py:17) | **[C] offered and run on AMD**: the setup offers it (no HIP refusal left: NO_ENGINE hip emptied, saguaro.py:831-833,11337), RX 9070 XT measured 17.3 w / 445 r (1.2.5 CHANGELOG:240-246; MODELS.md:38); elastic K/V defaults restored on AMD by 1.2.6's 2 MiB-step fix (CHANGELOG:47-53) - a1: "not offered on AMD" | [=] **yes**: reuses the maya-ds4 IQ rows incl. AVX1 (src/hy4/ds4/ds4_iq_cpu.cpp:956; saguaro.py:1462-1470) |
| **Inkling 2 Mini** (src/ik2) | [=] no engine clamp: int `--ctx/--max-context` (ik2_main.cu:10574); menu to the trained 1,048,576 (tools/ik2_fit.py:29) | [=] **yes in code**; measured rows top at the 131K-class on 16 GB cards (docs/SPEEDS.md 2x T4 row) | **[C] yes, default**: the load commits a start step (`SAGUARO_IK2_KV_START`, default `kKvStartDefault` :10609-10610, :553-565) and the cache GROWS toward the ceiling in whole VMM chunks as a conversation writes, the expert tier giving way first (P125o :558-562; :11190-11214; 1.2.5 CHANGELOG:299-307) - a1: "the cache itself never grows" | [=] no per-context host growth; kept conversations capped by `SAGUARO_IK2_KEEP_GB` (:13384-13386); host scratch `W.T_host` sized to ctx (:12285) | [=] full-visit K/V rows x ceiling (committed start until grown); `W.T_host` = ctx (:12285); `W.kv_tmp_cap = min(ctx, 32768)` (:12239) | [=] **yes**: `SAGUARO_IK2_KEEP` (4) / `_KEEP_GB` (8) / `SAGUARO_IK2_SLOT_DIR` (ik2_main.cu:13348-13386) | **[C] yes**: solo READY `stop pause` + `keepread` only where the keep really stands (`keep_n > 0 && (!drafter || draft_snap)` :13976-13978, :14798); PAUSE solo (:14006) and per-request `PAUSE <rid>` multi (:14283); the 1.2.6 fix made the words and the server's promise agree (CHANGELOG:54-63) - a1: no pause at all | [=] **yes**: ERR + DONE per request (ik2_main.cu:7336-7347) | **[C] yes**: fatal trace (ik2_main.cu:44,10543) | [=] kernels picked by arch class (ik2_kernels.cu:7650; class 60 = Pascal scalar :6); decode attention mma gated >= 70 (ik2_main.cu:11002); T4 measured (docs/SPEEDS.md) | [=] **yes, second-class**: engine gate sm_60 (ik2_main.cu:9988-9990; ik2_fit.py:39); own Pascal token-path kernels (ik2_pascal.cuh via ik2_kernels.cu:6; pascal:: experts :8684,8769) | [=] builds and runs, measured on an RX 9070 XT (docs/MODELS.md:39) | [=] **yes**: own AVX tier (ik2_cpu.cpp:12 "Sandy / Ivy Bridge: no AVX2, no FMA") + the shared rows (saguaro.py:1462-1470) |
| **Ling-3.2-air** (src/ling) | **[C] int `--ctx/--max-context` default 8192 (ling_model.hpp:82; ling_main.cu:1650); trained `ctx_train` 262144 (ling_model.cu:202); no clamp** - past it rides elastic YaRN (:1221-1222); the setup menu stops at 262144 (tools/ling_fit.py:27) | **[C] yes in code**: elastic YaRN is default-on for `--ctx` past the trained length (ling_model.cu:1221-1222; the crossing re-rotates stored k_pe rows once :595-613; snapshot level :6336-6341) - a1: "no - trained 262144, no YaRN path". The menu still stops at 262144 and nothing past it is measured | **[C] yes, default**: whole-context VMM reservations per card (`SAGUARO_LING_ELASTIC_KV` default on; gate ling_model.cu:1197-1220; `kv_reserve_gpu` :332-339 lays out one span with `elastic::reserve_span` ling_elastic.hpp:51-71 and registers every region, backing as positions are written :847; the MTP drafter's pair rides the same span :1322,1749) - a1: static ctx-sized caches | [=→C] no per-context host KV (experts from RAM / SSD); the VRAM give-way expert pool is part of the elastic state (ling_model.cu:316) | **[C]** per-MLA caches are address space only until written (ling_model.cu:332-339,847); the scratch windows are the constant `Wcap = kMaxWin`, not ctx-sized (:1453-1454) | **[C] yes, default**: a serve run keeps validated `.lingrp` restore points in the folder beside the model when the config names none (ling_main.cu:1769-1774; the setup writes it too, saguaro.py:10559-10580) - a1: opt-in `restore_dir` | **[C] yes - the broken pause is real**: READY `stop pause [keepread]`, keepread said only where restore points exist (ling_main.cu:968-976); `PAUSE` / `PAUSE keep` classify through `classify_control_line` (ling_serve_wire.hpp:5-24; arms the kept cut ling_main.cu:635-636); a cut read stands at its restore point (:1295-1308), a cut answer at its written token (:1585-1586) - a1: "ERR unsupported command, the pause never happens" | [=] **yes**: ERR + DONE-cancel per request (ling_main.cu:1055-1067) | **[C] yes**: fatal trace (ling_main.cu:21,1612; fatal_trace.hpp:34-35) | [=→C] FP16 wmma MLA decode, portable fragments "exact on sm_70..sm_120" (ling_kernels.cu:1420); V100/T4 take the tensor-core decode (docs/LING.md:22); no Ling column in docs/SPEEDS.md yet | **[C] yes, second-class**: sm_61 builds - MIN_CC 61 (tools/ling_fit.py:61-64: FP32/DP4A + portable decode attention; 6.0 stays refused), "needs sm_61 or newer" (CMakeLists.txt:1255); the last Volta-only sites guarded for a Pascal pass (src/hy4/hy4_kernels.cu:1396,1555 trap; the TP wait spins without __nanosleep :3968-3973); check_pre75 covers saguaro-ling (tools/check_pre75.py:9); **the P40 runtime check is owed before 1.2.7 ships** (the L5 merge note, commit 1387956a0) | **[C] builds and runs on AMD since 1.2.7 (L6)**: the setup offers Ling on RDNA 3/3.5/4 Linux, RX 9070 XT 2K read ~1800 tok/s, decode 37.5 (CHANGELOG:32-34; saguaro.py:842; docs/LING.md:24); the wmma MLA body stays CUDA-only, AMD decode takes the portable split kernel, RDNA matrix cores opt-in `SAGUARO_GLMD_MLA_DEC_RDNA` (ling_kernels.cu:1987-1992) - a1: "no measured AMD path" | **[C] yes**: the lane IS the maya-ds4 GGUF lane with its AVX1 rows (ling_model.hpp:3; saguaro.py:1464-1466; src/hy4/ds4/ds4_iq_cpu.cpp:956; ling_parity.hpp:34 "AVX2 / AVX1, whichever this CPU runs") - a1: AVX2-only |

## Ranked gaps - what is STILL open (plus what a1 missed)

a1's ranked list is closed in full except the items repeated below: Ling's pause, YaRN/1M-in-code,
elastic K/V, AVX1 lane, HIP and sm_61 all landed (1.2.5/1.2.6 + upstream + L5/L6), fatal traces are in
every engine (fatal_trace.hpp, six install sites + QFN's own), MiniMax's host K/V and Inkling's K/V grew,
the `keepread` words are said by every engine that keeps, QFN's stopped batch read is kept, GLM's elastic
state and the 1M menu are on, Hy4 is elastic and on AMD, and DS4 keeps slots by default.

### 1. DeepSeek-V4.1 / ERNIE-5.5-Flash (furthest now)
- **M** no mid-answer `pause` word - DS4 and MiniMax are the last engines a fair slice must cut with a
  plain STOP (ds4_main.cpp:795-800): wire PAUSE/PAUSE keep like Hy4's :448 and say the word.
  Files: src/ds4/ds4_main.cpp, serve/server.py.
- **M** sm_61/Pascal not offered (`DS4_MIN_CC`/`DS4_GGUF_MIN_CC` 70, saguaro.py:583,639) while its own
  IQ/DP4A kernels exist and the shared lane builds sm_61 for ling: lift the gate with the kernel audit.
  Files: saguaro.py, CMakeLists.txt, src/ds4 kernels.
- **M** ERNIE has never run on an AMD host (docs/MODELS.md:41): a card run + the AMD_SAGUARO.md row, or a
  plain "NVIDIA host only" line in the setup. Files: docs, saguaro.py check.
- **S** ERNIE is text-only while the engine has a vision path (ds4_vision.cu; MODELS.md:41 "no"):
  fine by the model, but the Models-page row should say the engine COULD if a vision pack appears. Files: docs.

### 2. MiniMax-M3.1
- **M** no mid-answer pause (READY `stop keepread` only, mm3_main.cpp:813,1275). Files: src/mm3/mm3_main.cpp.
- **M** no sm_61 (`MM3_MIN_CC` 70/80, saguaro.py:675-677,730). Files: saguaro.py, CMakeLists.txt, src/mm3 kernels.
- **M** saved conversations still only with KV streaming and one conversation at a time
  (mm3_main.cpp:392,794,1269) - every other engine saves beside streaming or in RAM keeps. Files: src/mm3/mm3_main.cpp, mm3_model.cu.
- **S** no elastic index keys under --tp or `SAGUARO_MM3_IC_STREAM` (mm3_model.cu:2276) - say so in the INFO line there too. Files: src/mm3/mm3_model.cu.
- **S** EXL3 lane has no AVX1 rows - scalar fallback on an E5 v2 (exl3_cpu.cpp:4-8; saguaro.py:1466-1470). Files: src/kernels/cpu/exl3_cpu.cpp.

### 3. Hy4-Flash
- **M** slot saves refused with KV streaming or a drafter (hy4_main.cpp:983): cover the streamed layout like
  the 1.2.5 elastic rows allow now. Files: src/hy4/hy4_main.cpp, hy4_model.cu.
- **S** no `new_read=` / `read_ms=` on its PP lines - the server infers its read progress (1.2.5
  CHANGELOG:375-379; only QFN/GLM/DS4/MM3 print them). Files: src/hy4/hy4_main.cpp, serve/server.py.
- **S** AMD stays "a choice, not the recommendation" until `HY4_AMD_RECOMMENDED` flips (MODELS.md:38) -
  measurement task, then the flag + docs. Files: saguaro.py, docs.

### 4. Inkling 2 Mini
- **M** a multi read still keeps nothing of its prompt - the multi READY says `pause` with no `keepread`
  on purpose (ik2_main.cu:13972-13976): give multi a keep like DS4's. Files: src/ik2/ik2_main.cu.
- **S** no `new_read=` / `read_ms=` fields (same as Hy4). Files: src/ik2/ik2_main.cu.
- **S** 1M never measured end-to-end (menu allows it, ik2_fit.py:29; measured rows stop at the 131K class,
  docs/SPEEDS.md): bench + docs. Files: docs, bench.

### 5. Ling-3.2-air
- **M** the context menu stops at 262,144 (tools/ling_fit.py:27; MODELS.md:255) while the engine carries a
  past-trained conversation on elastic YaRN (ling_model.cu:1221-1222): offer 524288/1048576 with the
  ERNIE-style "past the trained reach is extrapolation" note, and measure one card run past 262144.
  Files: tools/ling_fit.py, saguaro.py, docs/LING.md, docs/MODELS.md.
- **M** one conversation at a time - no `multi=` in READY (ling_main.cu:976): the last NVIDIA engine without
  --parallel beside its server queue. Files: src/ling/ling_main.cu, ling_model.cu, serve/server.py.
- **S** docs drift after L5/L6: docs/MODELS.md:23,245-249,260 still say the AMD build is owed/refused and
  "HIP compile has never been run" (saguaro.py:842 and LING.md:24 say it runs); the Models-page glance
  table has no Ling row (MODELS.md:35-41); README.md:40-46 has no Ling row; CMakeLists.txt:1225-1227 keeps
  the same stale note (the L6 review told it to go "with step 5" - it did not); docs/SPEEDS.md has no Ling column.
  Files: docs/MODELS.md, README.md, docs/SPEEDS.md, CMakeLists.txt.
- **S** no `new_read=` / `read_ms=` fields. Files: src/ling/ling_main.cu.
- **S** AMD decode attention: the portable glmd::mla_dec is the default there, the matrix-core path is
  opt-in and unmeasured (`SAGUARO_GLMD_MLA_DEC_RDNA`, ling_kernels.cu:1987-1992): measure, then default it.
  Files: src/ling/ling_kernels.cu, docs/SETTINGS.md.

### 6. GLM-5.3
- **M** the elastic state and the granule-pinned cache are CUDA-only (glm_model.cu:1838; the AMD configs
  write `SAGUARO_GLM_ELASTIC=0`): the AMD 1M carve breaks the house rule there. Files: src/core/glm_model.cu,
  src/core/glm_multi.cu, saguaro.py config writers.
- **S** the Metal menu caps at 131072 (saguaro.py:140 GLM_METAL_CONTEXTS) - measured reach; fine to note. Files: docs/METAL.md.

### 7. QFN (closest)
- **S** the Turing series is still opt-in - "we have no sm_75 card to confirm them"
  (sm75_series.hpp:1-8; verify.cpp:337): the fleet's T4s ARE sm_75; a bitwise + speed run with
  `SAGUARO_SM75_PERF=1` on T4 can flip it. Files: engines/qfn/src/core.
- **S** Metal stays 262144 (QFN_METAL_CONTEXTS, saguaro.py:9175) and takes no pictures ("not on the Mac
  yet", MODELS.md:40): the Metal window has no YaRN (METAL.md). Files: engines/qfn/metal, docs/METAL.md.
- **S** not built on Windows (saguaro.py:9409-9411) - second-class by choice; keep saying so.

### Shared / server (the a1 misses)
- **M** `layer_pause=1` (a read that steps aside at the next LAYER, keeping the chunk's rows) is a QFN-only
  word (serve/server.py:10916-10920; 1.2.5 CHANGELOG:123-127; `SAGUARO_LAYER_PAUSE`): IK2/HY4 reads still
  cut only between chunks. Files: src/ik2/ik2_main.cu, src/hy4/hy4_main.cpp, serve/server.py.
- **S** the exe-name keepread fallbacks for old MM3/IK2/HY4 binaries still live (serve/server.py:1741,
  1783-1794,1801-1802): one release after the word engines ship, delete them. Files: serve/server.py.
- **S** restore-point mechanisms differ: DS4 marks (default 4, server.py:1415-1433), Ling .lingrp, GLM
  slots, QFN session files, MM3/HY4/IK2 conv files - every engine keeps now; only DS4 + Ling keep mid-prompt
  marks. Consider the mark idea for the long-read engines. Files: per-engine serve loops.
- **S** drafting kinds differ per engine (QFN/Ling MTP, GLM DFlash2, DS4 DSpark+suffix, MM3 suffix, Hy4
  mtp/dfly2, IK2 draft+lookup): parity of HAVING a drafter holds; ERNIE's pack carries no draft block - say
  so in docs/ERNIE55.md. Files: docs.
- **S** pictures: every engine takes GENI (GLM --vision generate.cpp:408, QFN :3197, DS4 ds4_vision.cu,
  MM3 mm3_vision.cu, HY4 hy4_vision.cu, IK2 ik2_main.cu:2019, Ling ling_vision.cu); ERNIE is text-only by
  model, Mac QFN takes none yet, and no AMD picture run is measured for QFN (MODELS.md:40) - card items.
- **S** `--batch` (slot batching with pipeline groups) stays QFN's own (generate.cpp:224-228,791-794;
  serve/qfn_engine.py); the others offer `--parallel n`. By design - record it in SETTINGS.md.

## What ran / how it was verified

- Nothing was built, started, or measured, and no tests ran: the plan allows grep/read and git only, and
  names no test modules. No GPU was touched; nothing outside the worktree was read or written.
- Method: every a1 cell re-grepped on this tree (READY words, elastic gates and their defaults, session/
  slot writers, ERR paths, fatal-trace installs, arch gates in saguaro.py/tools/*_fit.py/CMakeLists, the
  AVX1 family map, the server's capability parser), plus the CHANGELOG 1.2.5/1.2.6/1.2.7 sections and the
  L5/L6/LF1 commit notes.

### Left to the manager (GPU, per the standing rule)
- Ling on a Tesla P40: sm_61 build + setup + smoke (the L5 merge note, commit 1387956a0, owes it before 1.2.7 ships).
- Ling on the RX 9070 XT after LF1: drafter-on load + MTP speed (gate drop, per the L6 list).
- Ling past 262144 with elastic YaRN (one card run before the menu grows).
- QFN `SAGUARO_SM75_PERF=1` bitwise + speed on a T4 (could flip sm75_series.hpp's opt-in).
- DS4 + MM3: 1M end-to-end runs (both "yes in code", MM3's recommendation still caps at 262144).
- ERNIE: an AMD-host run (or confirm NVIDIA-host-only) and the DS4_ERNIE_RX pairing kept current.
- Hy4: deeper AMD runs to flip `HY4_AMD_RECOMMENDED`.
- IK2: a 1M-class measured row; MM3: measured runs past 262144.
- GLM: an AMD elastic-context run once the CUDA-only gate (glm_model.cu:1838) has a HIP form.

## Open questions

1. Ling's menu ceiling: MODELS.md:255 says "the elastic K/V carries a conversation past" the 262144 menu
   cap - intended as "hand the engine a bigger --ctx" (the engine accepts it and arms elastic YaRN), or a
   menu step the fit tool still owes? The gap list assumes the latter.
2. Hy4's pack `context_length` = 1M is taken from tools/hy4_fit.py:31-32's comment; a1's question stands -
   confirm from a real pack that the clamp at hy4_model.cu:5086 can never sit below 1M.
3. DS4/MM3: is the 1M within the models' trained context natively (no YaRN needed)? a1 asked; the tree
   still does not say - only ERNIE's extrapolation note (CHANGELOG:73-74) is explicit.
4. ERNIE: does its Maya GGUF carry an MTP draft block (drafting available) or not? The docs do not say.
5. QFN sm_75: sm75_series.hpp says "no sm_75 card" although the fleet runs T4s - was that Strata-upstream
   wording kept deliberately (no bitwise confirmation done ON OUR T4s specifically)?
