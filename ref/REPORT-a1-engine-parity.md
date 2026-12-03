# A1 - engine feature parity audit (Saguaro 1.2.5, dev @ a065bb515)

Read-only audit. No code changed, nothing built, no servers started, no GPU touched.
Every cell cites `file:line` in this worktree, except Ling, whose files exist only on the upstream
merge line (`origin/main` v1.1.84 / the `saguaro/q1-u84a-merge` branch; the merge is still moving -
its src/ling snapshot is identical to origin/main's beside brand strings). Cites there are marked (ling).

Engines: QFN = engines/qfn (saguaro-qfn, Strata's tree, main() = engines/qfn/src/program/generate.cpp).
GLM = src/ (saguaro-glm, target `maya` = src/program/generate.cpp, CMakeLists.txt:639-642).
DS4 = src/ds4 (saguaro-ds4), MM3 = src/mm3 (saguaro-mm3), HY4 = src/hy4 (saguaro-hy4),
IK2 = src/ik2 (saguaro-ik2), LING = src/ling (maya-ling, upstream).

The shared server (serve/server.py) gives every engine its request queue and priorities
(PRIORITY_LOW/HIGH, FairLock: serve/server.py:417-660); what differs is what the engine can be
cut at - the READY-line words `stop` / `pause` / `multi=n` / `keepread`
(serve/server.py:1593-1600) - parsed below per engine.

## The table

| Engine | max context (code ceiling + what limits it) | 1M possible | K/V VRAM elastic | host/pinned RAM elastic | other per-context buffers sized by --max-context | conversations saved/restored | request priority (pause mid-answer, keeps a stopped prompt read) | refused read fails only the request | fatal-signal stack print | sm_75 tensor-core paths (which ops) | sm_61 path (builds? DP4A/FP32) | HIP path | AVX1-only CPU rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **QFN** (engines/qfn) | no engine clamp: int64 `--max-context`, default 4096 (generate.cpp:539,2981); the launcher caps 1,048,576 = trained 262,144 x YaRN 4 (tools/qfn_fit.py:67-68; saguaro.py:720-722); memory + YaRN limit it | **yes** - measured 1M on 4x T4 (README.md:277); elastic YaRN past the trained 262,144 (qfn_fit.py:62-68) | **yes, default**: solo pools/pooled keys grow with the context (`SAGUARO_KV_VRAM_ELASTIC` on, generate.cpp:221-224; VMM reserve/map vmm.hpp, vmm_grow.hpp); batch slots as growable pages opt-in (`SAGUARO_ELASTIC_SLOTS`, generate.cpp:217-220) | **yes**: streamed host K/V reserves VA for the whole context, holds RAM only for grown steps (`SAGUARO_KV_HOST_ELASTIC` default on with --serve; kv_host_growth.hpp:5-11, src/core/layer.cpp:648,715; solo on at generate.cpp:5822) | batch-slot sessions carve their whole --max-context at load unless `SAGUARO_ELASTIC_SLOTS` (generate.cpp:217-219); conversation cache (conversation_cache.hpp) | **yes**: `--session-dir` parks conversations on disk, one file each, LRU by files/GiB/days (generate.cpp:849-855,1026-1042,3205-3211; session_dir.hpp, session_save_reclaim.hpp); the setup writes it into every QFN config (saguaro.py:8418) | no `pause` word (READY prints only `stop`, generate.cpp:13496): the engine admits and yields its batch slots itself (serve/server.py:10189-10191; a pause arms at the next window boundary, generate.cpp:14673); a STOP cuts SOLO and the request - kept live at the token it reached, answer or half-read prompt (#1620, generate.cpp:11701,23837-23879; serve/server.py:10192-10198) | **yes**: refused batch prompt reads drain GPU work and fail only the request (P124q, merge a8c68125c; read_backing.hpp); the solo read's refusal too, on a healthy device (generate.cpp:22577-22585, gate `SAGUARO_TEST_REFUSE_AT`, commit 962de83cc); a hung verify batch ends the request, not the engine (P124s, merge 7038652a2) | **yes**: SIGSEGV/BUS/ABRT/FPE/ILL print the stack before the default action (generate.cpp:2823-2848) | dedicated Turing series, opt-in `SAGUARO_SM75_PERF` (tc_sm75.hpp:1-15, sm75_series.hpp:1-14): FP16 MMA m16n8k8 prompt path (no tf32/cp.async below sm_80), int8 MMQ kq tables (CMakeLists.txt:1856-1857) | **yes, experimental**: `STRATA_EXPERIMENTAL_SM60` build for sm_6x/sm_70 (CMakeLists.txt:1824-1841); P40 measured (README.md:29,333) | **first-class**: own HIP backend, Strata wave32 RDNA path (engines/qfn/cmake/hip_backend.cmake; CMakeLists.txt:1876-1883); gfx12 prompt defaults ON on Linux (gfx12_platform_defaults.hpp:1-10); runs on RX 9070 XT (README.md:334) | **yes**: kq_avx1.cpp + iq_avx1.cpp (engines/qfn/src/kernels/cpu/); the live build's ISA floor is plain avx/Ivy Bridge (CMakeLists.txt:1828) |
| **GLM-5.3** (src/) | no engine clamp: int64 `--max-context`, default 4096 (generate.cpp:84,5523); the setup menu stops at 131072 (saguaro.py:131) although configs/benchmarks run 1M; memory limits it (pinned KV, state reservation) | **yes** - "up to 1M with GLM-5.3-Flash" (README.md:35), 1M benchmark rows (README.md:113-220); blocks: RAM/VRAM only; the setup menu tops at 128K | opt-in: `SAGUARO_GLM_ELASTIC=1` reserves the whole context and backs the context caches as they fill (glm_model.cu:1741,3678-3712; elastic VM calls glm_multi.cu:28); default = static state carved whole (glm_model.cu:3711) | **yes when KV streams**: the pinned latent cache grows with use (glm_model.cu:1014-1022,1047-1065); streaming on via --kv-streaming/--kv-resident (generate.cpp:363-369,5713-5723) | the DSA/KDA state caches (lat/ik/ig/pool, kda) sized for the whole context (glm_model.cu:3655-3678); `kv_resident_cells` window (glm_model.cu:879-888) | **yes, default**: conversation slots saved aside - `SAGUARO_GLM_SLOTS` files, default 4, dir `<pack>/slots` (generate.cpp:1386-1395); RAM-only variant `SAGUARO_GLM_SLOT_RAM_GB`; PAUSE-keep holds a paused conversation's state (generate.cpp:1248-1403) | **yes**: READY says `stop pause` (solo and multi, generate.cpp:5017-5018); PAUSE/PAUSE keep per request (generate.cpp:1248-1320); server: can_pause + keeps a stopped solo read (serve/server.py:1593-1596, #573) | **yes**: per-request ERR lines (generate.cpp:2106,2566-2621); a cancelled prompt read keeps what it read (#573, serve/server.py:1595); a failed read re-reads from 0 and ERRs, engine runs on (generate.cpp:1922) | **no**: only SIG_IGN of TERM/INT/PIPE (generate.cpp:1105-1114); the watchdog prints a stall report + Windows minidump at a stall, not at a signal (generate.cpp:574-589,593-624) | int8 MMQ on Turing+ (glm_prefill.cu:215,3543); prefill-attention tensor-core variants that assume the sm_75 fragment layout (kernels/cuda/glm_batch.cu:1306-1317,2500-2506); EXL3 wmma for sm_70-75 (kernels/cuda/exl3.cu:2116,3369) | **yes**: MIN_CC 60 (saguaro.py:119); DP4A with the vmad fallback (kernels/cuda/glm_fast.cu:21,52; maya/kernels/dp4a.hpp); Pascal 4-KB kernel-param fix (exl3.cu:2044-2054, #479); FP32 attention below sm_70 (glm_batch.cu:820,948,2326); measured on P40/P100 (README.md:333) | **builds and runs** on RDNA3/4, self-tests pass on an RX 9070 XT gfx1201 (README.md:64,334); RDNA4 fused prefill (src/prefill/moe_fused_rdna4.cu; gfx12 refs in glm_prefill.cu, glm_fast_path.cu) | **yes**: native expert rows use the AVX1 128-bit rows on Sandy/Ivy Bridge (kernels/cpu/native_expert.cpp:9,117-127,172-173; kernels/cpu/iq_avx1.cpp; saguaro.py:1405-1411) |
| **DeepSeek-V4.1** (src/ds4) | no engine clamp: int64 `--max-context` (ds4_main.cpp:4540), no ceiling test; the setup menu tops at 1,048,576 (saguaro.py:614); memory limits it | **yes** - "up to 1M context" (README.md:65), 1M benchmark rows (README.md:113-204); no code block found; memory limits it | opt-in: `DS4_ELASTIC_CONV=1` backs each conversation's ckv/ik as it grows from a pool (ds4_model.cu:1732,10381-10382; ds4_elastic.hpp) - default null, allocated whole (ds4_model.cu:10344) | partial: expert RAM tier + huge pages (docs/SETTINGS.md:1681) and an opt-in RAM store for SSD-read experts (docs/SETTINGS.md:1013); no per-context host KV - the caches live on the GPU | each conversation's compressed KV + index keys for the whole context (ds4_model.cu:10344); prompt-path buffers (ds4_prompt_mem.hpp); restore-point marks (serve/server.py:1331-1335, SAGUARO_DS4_RESTORE_POINTS opt-in) | **opt-in**: `SAGUARO_DS4_SLOT_KEEP=1` keeps slots across runs in `SAGUARO_DS4_SLOT_DIR` (ds4_main.cpp:15,835,1282; slot_save ds4_main.cpp:1072) | no `pause` word (READY: `stop multi=n [keepread]`, ds4_main.cpp:768-770): mid-answer cuts are STOP; `keepread` (default on, `SAGUARO_DS4_KEEP_READ`) keeps a STOPped read's conversation at the deepest keep point - the same prompt re-reads only the rest (ds4_main.cpp:750-757,1476,1668,1856; serve/server.py:1599) | **yes**: per-request ERR lines (ds4_main.cpp:1950-1957,2472-2477); the engine exits only when a request leaves a GPU's state unknowable (ds4_main.cpp:780-783) | **no**: SIG_IGN only (ds4_main.cpp:1354-1361); watchdog exits with a stall report (ds4_watchdog.hpp; CHANGELOG P124s) | int8 MMAs: the m16n8k32 tile split into four m8n8k16 on sm_75 (ds4_kernels.cu:1105,1326; T4 register notes :1375); FP16-only tensor cores on sm_70/75 prompt chunks (:4503); `DS4_ATTN_V7_T4` fits the 64 KB (ds4_kernels.cu:4749) | **no**: `DS4_MIN_CC` 70 (saguaro.py:574,610) - Pascal not offered (DP4A IQ kernels exist, ds4_iq.cu:489-495, but builds gate at sm_70) | **compiles, never run**: "compiles for HIP (gfx1201 checked); it has not run on an AMD GPU yet" (README.md:65); hip compat shim (ds4_peer_cuda_compat.cuh); gfx12 kernel tuning present (ds4_kernels.cu) | GGUF quants only: the maya-ds4 GGUF rows have AVX1 (saguaro.py:1405-1411; src/ds4/ds4_iq_cpu.cpp:73,780 include iq_avx1_kern.inc; rows tested CMakeLists.txt:715-724); Maya/EXL3 lane: none - EXL3 starts at scalar (kernels/cpu/exl3_cpu.cpp:116) |
| **MiniMax-M3.1** (src/mm3) | no engine clamp: int32 max_ctx, default 32768 (mm3_model.hpp:28; mm3_main.cpp:2057); the setup menu tops at 1,048,576 (saguaro.py:653); memory limits it | **yes** - "up to 1M context" (README.md:66); no code block found; memory limits it | opt-in: `SAGUARO_MM3_ELASTIC=<positions>` maps each conversation's index keys as address ranges fed from the coldest expert VRAM (mm3_model.cu:112,124,492-539) | no: KV streaming keeps every layer's whole K/V cache pinned (mm3_model.cu:107,484) - sized by ctx at load, no grow path | the suffix-draft Lookup, `max_ctx + 4096` (mm3_main.cpp:593); each conversation's ic/index range (mm3_model.cu:112); KV streaming host cache | **opt-in, narrow**: `SAGUARO_MM3_SLOT_DIR` saved conversations (conv-<hash>.bin/.meta, mm3_main.cpp:389-394) - with KV streaming and one conversation at a time only (:586,1044) | no `pause`/`keepread` words (READY: `stop`, `stop multi=n`, mm3_main.cpp:601,1047); STOP ends the answer; a cancelled read keeps and resumes (P124j, serve/server.py:1597-1598) | **yes**: a malformed/oversize GEN is refused with ERR for that request only (mm3_main.cpp:1331-1346) | **no**: SIGPIPE only (mm3_main.cpp:605,1052) | Turing tensor cores: mma.m16n8k16 FP16 for a prompt's queries over int8 K/V (mm3_kernels.cu:2515); EXL3 wmma tiles on sm_70/75 (mm3_exl3.cu:28,306) | **no**: `MM3_MIN_CC` 70/80 (saguaro.py:646-648,701) - Pascal not offered | **compiles, never run**: README.md:66 (gfx1201 checked, no card yet) | GGUF quants only (saguaro.py:1405-1411: deepseek/minimax from a GGUF quant - shared iq_avx1 rows); Maya/EXL3 lane: none (EXL3 scalar, kernels/cpu/exl3_cpu.cpp:116) |
| **Hy4-Flash** (src/hy4) | hard clamp to the model's trained context: `--max-context` > pack's `context_length` is silently set to it (hy4_model.cu:3832; hy4_pack.hpp:36,148); trained length 131072 (tools/hy4_fit.py:9 "context 131072"); menu tops at 131072 (tools/hy4_fit.py:21) | **no** - the clamp above: the model's trained `context_length` blocks it (hy4_model.cu:3832); no YaRN/extension path in the engine | no: the plan carves the KV ring + VRAM cache statically (--kv-streaming auto picks a ring, hy4_model.hpp:48-65; hy4_plan.hpp) - no grow-back | no: when streaming, host rows for every position of every indexed layer are sized by `o.max_ctx` up front (kv_host_bytes, hy4_model.cu:1593-1597; kv_host :1322, spill :376-378) | host K/V rows = indexed-layers x max_ctx (hy4_model.cu:1593-1597); non-expert VRAM grows ~16.6 KB a position (tools/hy4_fit.py:29; docs/HY4-FLASH.md:29 "about 10 GB at 32K, 11.5 GB at 131K") | **yes**: `HY4_SLOT_DIR` saved conversations conv-<hash>.bin (hy4_main.cpp:736-741,951-953) - not with KV streaming or a drafter (:953); ring-after-rewind tests (tests/hy4_ring_test.cpp) | READY says only `stop` (hy4_main.cpp:958): no mid-answer PAUSE; a STOP between a solo prompt's chunk passes keeps the conversation live at the chunk reached (serve/server.py:1647, citing hy4_main.cpp:1086,1106-1110) | **yes**: per-request ERR lines (hy4_main.cpp:996-1017,1058,1099) | **no**: SIGPIPE only (hy4_main.cpp:963) | runs on T4 via the FP16 path (README.md:67 "measured on 4x T4 (FP16 path)"); the vision tower needs `HY4_VISION_F16` because sm_75 has no BF16 tensor cores (tools/hy4_fit.py:9); no sm_75-specific op set named | **no**: `MIN_CC` 70 (tools/hy4_fit.py:15) | **not offered on AMD**: "its engine has not run on an AMD GPU; the setup does not offer it there" (README.md:67) | **yes**: reuses the maya-ds4 IQ CPU rows incl. the AVX1 ones (src/hy4/ds4/ds4_iq_cpu.cpp:76,956 include iq_avx1_kern.inc; README.md:442 "built here for Turing cards and AVX1 CPUs") |
| **Inkling 2 Mini** (src/ik2) | no engine clamp: int `--ctx/--max-context` (ik2_main.cu:7432); the menu runs to the trained 1,048,576 (tools/ik2_fit.py:29 "up to the trained 1,048,576"); KV for the whole context limits it (ik2_main.cu:7866-7924) | **yes in code** - trained 1,048,576 (tools/ik2_fit.py:29), menu to 1M; blocks: the full-cache K/V for 1M positions (ik2_main.cu:7866,7924); measured only to 125K-of-131K on 16 GB cards (docs/INKLING2-MINI.md:176) | no: K/V caps fixed at load (kv_cap = ctx or window+chunk, ik2_main.cu:7866,8411); KV *lending* hands experts VRAM inside the fixed cache and takes it back as the context grows (ik2_main.cu:3575-3600,3847) - the cache itself never grows | no: kept conversations capped by `SAGUARO_IK2_KEEP_GB` (ik2_main.cu:9678-9679); host scratch W.T_host sized to ctx up front (:8930) | full-visit layers' K/V rows x ctx (ik2_main.cu:7866-7924); W.T_host = ctx (ik2_main.cu:8930); W.kv_tmp_cap = min(ctx, 32768) (:8884) | **yes**: `SAGUARO_IK2_KEEP` (4) conversations in host RAM, `SAGUARO_IK2_KEEP_GB` (8), saved to `SAGUARO_IK2_SLOT_DIR` (ik2_main.cu:9678-9679,9716,9741-9861) | READY says `stop`, `stop multi=n` - no `pause` (ik2_main.cu:10172-10173): SOLO honours a STOP only between a prompt's chunk passes and keeps the read + conversation at the chunk (serve/server.py:1641-1645, citing ik2_main.cu:10815-10841,10494-10499); a multi read runs to its end; no mid-answer pause | **yes**: oversize/malformed prompts ERR per request (ik2_main.cu:10652-10656) | **no**: SIGUSR1 prints diagnostics (ik2_main.cu:10038); no fatal-signal handler | tensor-core kernels picked by arch class 80/75/70 (ik2_kernels.cu:7361): decode attention mma (ik2_main.cu:7935 attn_decode_mma), expert kernels gated >= 70 (ik2_kernels.cu:8088); measured on T4 (~40-76 tok/s, README.md:258-283) | **yes, second-class**: engine gate sm_60 (ik2_main.cu:7365), Pascal noted "no tensor cores" (:7366-7367); its own token-path kernels ik2_pascal.cuh (ik2_kernels.cu:6) + scalar fallbacks (ik2_main.cu:7842; README.md:333) | **builds and runs** on RDNA3/4, measured on one RX 9070 XT gfx1201 (README.md:68,334); AMD Linux only (ik2_main.cu:7312) | **yes**: own lane with an "AVX (Sandy / Ivy Bridge: no AVX2, no FMA)" tier, 128-bit rows (src/ik2/ik2_cpu.cpp:12-25,107-120) + the shared maya_kernels_cpu rows linked in (CMakeLists.txt:1027; saguaro.py:1405-1411) |
| **Ling-3.2-air** (src/ling) (ling) | int `--ctx/--max-context`, default 8192 (ling_model.hpp:80; ling_main.cu:1543); trained `ctx_train` = 262,144 from GGUF (ling_model.cu:200; ling_model.hpp:58); menu tops at 262,144 (tools/ling_fit.py:27); no clamp - memory limits anything | **no** - trained 262,144 and no rope-extension/YaRN path in the engine (no rope scaling in src/ling); the menu stops at 262,144 (tools/ling_fit.py:27) | no: static allocations - `kvall` Wcap x rows (ling_model.cu:852), per-MLA-cache `ctx x (lat_row + R)` (ling_model.cu:985); no VMM/grow in src/ling | no per-context host KV; pinned host staging for experts/inputs only (ling_model.hpp:3 CPU/PCIe fetch design) | per-MLA-layer KV bytes = ctx x row bytes (ling_model.cu:985); `kvall` sized for the planned cap (ling_model.cu:852) | **opt-in**: validated disk restore points `.lingrp` v2 in `restore_dir`, model-keyed and size-capped (ling_restore.hpp:1-3,17-18; ling_main.cu:950-982) | **broken**: READY announces `stop pause` (ling_main.cu:924) so the server treats it as pausable and keeps a stopped read (serve/server.py:1593-1596), but ServeLines parses only STOP/WRAP - a PAUSE line lands as an unknown command -> "ERR unsupported command" (ling_main.cu:615-625,1012): the pause never happens | **yes**: bad command, oversize prompt, bad ids each print ERR + a DONE-cancel line and the run continues (ling_main.cu:1012,1023-1182) | **no**: a watchdog stall prints stage names then aborts (ling_main.cu:867); no signal handler | FP16 wmma MLA kernels, CUDA only (ling_kernels.cu:6,1333-1459); usable on sm_70+ hardware but nothing sm_75-specific and no T4 measurement anywhere | **no**: `MIN_CC` 70 (tools/ling_fit.py:61) | compiles with MAYA_USE_HIP (hip_compat headers in the u84a merge; ling_kernels.cu:30-33,1955-1956) but the wmma tensor-core MLA body compiles to nothing on AMD and is never launched (ling_kernels.cu:6,1955-1956): no measured AMD path | **no**: the CPU lane is "AVX2 CPU lane" (ling_model.hpp:3); no AVX1 rows; the parity check only falls back per-type to ggml on AVX2 (ling_parity.hpp:34) |

## Ranked gaps (per engine; S/M/L; files each touches)

Rank = distance from the house rules (1M elastic context everywhere, same server features,
sm_75/sm_61 tuned, HIP first-class, AVX1 CPU rows).

### 1. Ling-3.2-air (furthest from parity; brand-new upstream engine)
- **L** make the announced `pause` real - parse PAUSE/PAUSE keep in ServeLines and cut the read/answer
  keeping state, like GLM: src/ling/ling_main.cu (ServeLines, the GEN loop), src/ling/ling_model.cu.
- **L** 1M context: trained 262,144, no YaRN/rope-extension anywhere; add elastic scaling +
  menu steps: src/ling/ling_model.cu, src/ling/ling_kernels.cu; tools/ling_fit.py, saguaro.py.
- **L** elastic K/V: replace the static ctx-sized caches (kvall, kv_per_mla) with growable
  reservations: src/ling/ling_model.cu (alloc sites :852,:985).
- **M** HIP runtime path: the tensor-core MLA kernel is CUDA-only (AMD body compiled out) -
  give AMD an equivalent or route it: src/ling/ling_kernels.cu:6,1955-1956.
- **M** AVX1 CPU rows (Xeon E5 v2): lane is AVX2-only; reuse iq_avx1 like the other engines:
  src/ling/ling_dense.hpp + src/kernels/cpu/iq_avx1.cpp.
- **M** sm_75 tuning/measurement on T4 (only generic FP16 wmma today): src/ling/ling_kernels.cu.
- **M** sm_61/Pascal target (MIN_CC 70 today): src/ling/*, tools/ling_fit.py:61.
- **M** fatal-signal stack print - copy QFN's saguaro_fatal_trace: src/ling/ling_main.cu.
- **S** conversations kept: make restore_dir a default folder (setup writes it):
  src/ling/ling_restore.hpp, src/ling/ling_main.cu:950-982; saguaro.py config writer.

### 2. Hy4-Flash
- **L** 1M context is clamped away at the pack's trained `context_length`
  (src/hy4/hy4_model.cu:3832) and no rope extension exists: an extension/YaRN path
  (src/hy4/hy4_model.cu, src/hy4/hy4_kernels.cu) or an explicit "blocked by trained length" note.
- **M** HIP: not offered on AMD at all (README.md:67): src/hy4/*, CMakeLists.txt, saguaro.py gating.
- **M** elastic K/V host+VRAM: host rows for every position are pinned up front for the whole
  ctx (src/hy4/hy4_model.cu:1322,1593-1597); grow-back like QFN/GLM: same files.
- **S** fatal-signal stack print: src/hy4/hy4_main.cpp.
- **S** priority: no mid-answer pause (READY only `stop`, hy4_main.cpp:958); PAUSE wire
  for solo: src/hy4/hy4_main.cpp (+ its READY word).

### 3. GLM-5.3 (src/)
- **M** elastic contexts/K-V are opt-in `SAGUARO_GLM_ELASTIC` (src/core/glm_model.cu:3678-3712)
  while QFN defaults them on - flip the default and the configs:
  src/core/glm_model.cu, src/core/glm_multi.cu, saguaro.py config writers.
- **S** the setup's context menu tops at 131072 (saguaro.py:131 CONTEXTS) though the engine
  and its benchmarks run 1M: saguaro.py.
- **S** fatal-signal stack print (nothing today; only the stall report,
  generate.cpp:593-624): src/program/generate.cpp.

### 4. MiniMax-M3.1
- **M** elastic index keys are opt-in `SAGUARO_MM3_ELASTIC` (src/mm3/mm3_model.cu:492-539):
  make it the default where it fits: src/mm3/mm3_model.cu, saguaro.py env.
- **M** host KV pinned whole-cache (src/mm3/mm3_model.cu:107,484) vs QFN's step-grown host K/V:
  src/mm3/mm3_model.cu (KvHost wiring).
- **M** HIP: compiles, never run on a card (README.md:66): src/mm3/*.cu kernels.
- **S** say `keepread`/`pause` in READY instead of the server's name-based hard-code
  (serve/server.py:1597-1598): src/mm3/mm3_main.cpp, serve/server.py.
- **S** fatal-signal stack print: src/mm3/mm3_main.cpp.

### 5. Inkling 2 Mini
- **M** no mid-answer pause, and a multi path whose reads never pause
  (serve/server.py:1641-1645): src/ik2/ik2_main.cu (serve loop ~10172-10841).
- **M** K/V caps fixed at load (ik2_main.cu:7866-7924) - lending reclaims expert VRAM but the
  cache itself cannot grow past --max-context: src/ik2/ik2_main.cu.
- **S** fatal-signal stack print: src/ik2/ik2_main.cu.
- **S** 1M never measured (menu allows it; only 131K measured, docs/INKLING2-MINI.md:176):
  bench + docs, no code expected.

### 6. DeepSeek-V4.1
- **M** `DS4_ELASTIC_CONV` opt-in (src/ds4/ds4_model.cu:1732,10381-10382): default it on like
  QFN's KV elasticity: src/ds4/ds4_model.cu, src/ds4/ds4_main.cpp, saguaro.py env.
- **M** HIP: compiles, never run on a card (README.md:65): src/ds4 kernels.
- **S** slot keep across runs opt-in (ds4_main.cpp:835): default on + config writer:
  src/ds4/ds4_main.cpp, saguaro.py write_config_ds4.
- **S** fatal-signal stack print: src/ds4/ds4_main.cpp.

### 7. QFN (closest to the rules)
- **S** a stopped batch-slot read is dropped, not kept - "a read that failed keeps none"
  (serve/server.py:10197-10200): engines/qfn/src/program/generate.cpp (BRA/BSTOP paths).
- **S** the Metal setup caps context at 262144 (saguaro.py:8715 QFN_METAL_CONTEXTS):
  saguaro.py, engines/qfn/metal.
- **S** the sm_75 series stays opt-in because no sm_75 card confirmed it (sm75_series.hpp:5-8):
  measurement on T4 then default-on: engines/qfn (SAGUARO_SM75_PERF paths).

### Shared / server
- **S** `keeps_stopped_read` is derived from the exe name for MM3 and from solo-mode for IK2/HY4
  (serve/server.py:1595-1600,1641-1647) instead of an engine word like DS4's `keepread`
  (ds4_main.cpp:766): give every engine the word - src/mm3/mm3_main.cpp, src/ik2/ik2_main.cu,
  src/hy4/hy4_main.cpp, serve/server.py.

## What ran / how it was verified

- No tests were run, nothing was built, no server started, no GPU touched - the plan forbids it.
- Method: greps + targeted reads of each engine's main/serve loop, its KV/state allocation sites,
  its READY wire words, serve/server.py's capability parsing (serve/server.py:1554-1647),
  the build gates (CMakeLists.txt, tools/*_fit.py, saguaro.py), and the CHANGELOG/P124 series.
- Ling was audited from `git archive origin/main src/ling` (v1.1.84, commit 0962546bb) and the
  live `saguaro/q1-u84a-merge` snapshot; the two differ only in brand strings (checked with diff),
  so its cites are upstream-file cites, not dev-worktree lines. dev has no src/ling yet.

## Open questions

1. The `saguaro/q1-u84a-merge` branch moved during the audit (tip 788ef1d17 -> ab28e4d4a while
   working; it is checked out in another live worktree). The Ling audit is pinned to
   origin/main v1.1.84 + the snapshot's diff, but a re-audit is wanted once the merge lands on dev.
2. DS4 and MM3: no rope-extension code found, yet both claim 1M - is 1M within their trained
   context (native, no YaRN needed)? The tree does not say.
3. Hy4's pack `context_length` value comes from the GGUF at pack time; 131072 is what the
   docs/menu imply (tools/hy4_fit.py:9,21) - confirm from a real pack.
4. Ling on AMD: with the wmma MLA compiled out, what (if anything) serves MLA on HIP today -
   cublas/hipblasLt fallback or nothing? Needs a run.
5. GLM's `--kv-streaming` pinned host KV at 1M vs Ken's "~32K pinned at start" rule: the GLM
   cache grows with use (glm_model.cu:1022) but the start figure is config-dependent -
   what does a 1M GLM config pin at start, exactly?
