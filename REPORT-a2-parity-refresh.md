# A2 - engine feature parity audit, refreshed (Saguaro 1.2.5-dev @ bbf26a1ed, 12-01)

Read-only audit, the sibling of ref/REPORT-a1-engine-parity.md (11-29, dev @ a065bb515). No code
changed, nothing built, no server started, no test module run (the plan names none; a GPU is not
touched), no GPU touched. Every cell cites `file:line` in this worktree at HEAD. **Δ** marks a cell
that changed since A1.

Ling is now IN dev (upstream PR #1224 through the Maya v1.1.79-88 intake; src/ling/ cites are live
worktree lines now, no more "(ling)" upstream marks) - but its build/setup integration is not:
CMakeLists.txt has no maya-ling target and the Saguaro setup does not offer it (branches
`saguaro/q1-l0-ling-build` .. `q1-l3-ling-cpu-pascal-hip` pending). ERNIE is NOT merged: only the
branches `saguaro/q1-e1-ernie55` / `q1-e2-ernie-1m-elastic` (merge-base fba6d7e02) carry it - no
ernie files or engine in the tree, so it gets no table row (status + brief at the end).

Many of A1's ranked gaps have landed since the first audit and show up as Δ cells: the fatal-signal
stack print on every maya engine (g1, merge 363ffd72d: include/maya/platform/fatal_trace.hpp, Linux
only; QFN keeps its own copy), the `keepread` READY word on mm3/hy4/ik2 (g2, merge: the server reads
words, names are now the older-binary fallback), Hy4 elastic K/V (g3+g12), Hy4's own 1M (g4), Hy4
PAUSE (g5), GLM elastic by default (g6, merge b7c1cd03b..), MM3 elastic defaults (g7), DS4 defaults
(g8), IK2 PAUSE (g9, merge f02617f2d), QFN's stopped batch-slot read kept (g10, merge 2b1a62977),
Hy4 on AMD (g11+g12), the setup context menus to 1M (C18), DS4+MM3 running on AMD (the a2 landing,
review f5e351cf9), Mac QFN sessions (p125t) and the Mac context guard (g13).

## The table

Columns are the plan's set; A1's "refused read fails only the request" and "fatal-signal stack
print" share one column here. A1's separate sm_75 column: nothing sm_75-specific changed except
GLM's new sm_80-gated glm-dsa indexer kernels (u85) and QFN's sm_75 series still being opt-in
(engines/qfn/include/strata/core/sm75_series.hpp:1-15, unchanged); the A1 sm_75 cell text still
holds cell for cell.

| Engine | max context (ceiling + what limits it) | 1M possible | K/V VRAM elastic | host/pinned RAM elastic | other per-context buffers sized by --max-context | conversations saved/restored | request priority: pause mid-answer, keepread | refused read = one request / fatal stack | AMD parity | Pascal parity | Mac |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **QFN** (engines/qfn) | no engine clamp: int64 `--max-context`, default 4096 (generate.cpp:546,3002); elastic YaRN to CONTEXT_MAX 1,048,576 = trained 262,144 x 4 (tools/qfn_fit.py:66-68); setup menu to 1M, the YaRN factor follows the chosen max (saguaro.py:728,8509 - **Δ** C18) | **yes** - 1M runs live on the 4x T4 box (serve/models.py:67; README.md:40-41); elastic YaRN past 262,144 (qfn_fit.py:62-68); `CONTEXT_TESTED qfn=1048576` (models.py:66) | **yes, default**: solo pools/pooled keys grow with the context (`SAGUARO_KV_VRAM_ELASTIC`, generate.cpp:228-231,5844); batch slots growable pages opt-in (`SAGUARO_ELASTIC_SLOTS`, :224-227; budget :6118) | **yes**: streamed host K/V reserves VA, holds RAM per grown step (kv_host_growth.hpp:1-11; layer.cpp:718; solo on at generate.cpp:5843; the solo reply pins 32768 cells ahead, :3889); expert RAM give-back floor = min(16 GiB, RAM/8) (park_policy.hpp:154-160; usage :1029) - **Δ** | batch-slot sessions carve their whole context unless elastic slots (generate.cpp:6068-6118); conversation cache unchanged | **yes**: `--session-dir`, one file each, LRU by files/GiB/days (generate.cpp:856-862,1033-1036); every QFN setup writes it (saguaro.py:8494); P125t: a RAM-refused restore keeps the entry idle, the file stays (session_dir.cpp:697-710) | no READY `pause` word (`READY ... stop`, generate.cpp:13661) but **Δ** G10: the INFO batch line now says `slot_keepread=1` with slot admit and `layer_pause=1` (P125j/m) - a STOPped batch-slot read is kept at its read point and the next BGEN continues (:13477-13492; serve/server.py:6518,10780-10784) | **yes**: refused reads fail only the request (unchanged); **yes**: own fatal trace SIGSEGV/BUS/ABRT/FPE/ILL (generate.cpp:2843,2861) | **first-class**: own HIP backend (cmake/hip_backend.cmake via CMakeLists.txt:66); gfx12 prompt defaults ON on Linux (gfx12_platform_defaults.hpp:1-10); runs on RX 9070 XT (README.md:40-41); P125z sticky-fault and host-K/V race closed (CHANGELOG 1.2.5) | **Δ supported tier, measured**: sm_6x/sm_70 archs since 1.2.5 (CMakeLists.txt:1965,1992 - no longer `STRATA_EXPERIMENTAL_SM60`); P40 measured, ~4-20 tok/s by quant (README.md:40-41; saguaro.py:1892-1896) | **yes, second reach**: Metal engine (engines/qfn/metal, METAL.md:13-20) - menu to the trained 262,144 only (saguaro.py:8791; the why + test gate at :8792-8798, G13), K/V lazy-backed, no YaRN on Metal yet; M2 Max measured (README.md:40-41) |
| **GLM-5.3** (src/) | no engine clamp: int64 `--max-context`, default 4096 (generate.cpp:85,5546); the setup menu now runs to 1,048,576 - **Δ** C18 (saguaro.py:138, comment :136-137: elastic contexts cost no VRAM, the menu stops at memory alone); Mac menu stays 131072 (:139) | **yes** - "up to 1M" (README), 1M benchmark rows; menu to 1M now; memory limits it | **Δ default on**: `SAGUARO_GLM_ELASTIC` off only if asked (glm_model.cu:3875,1843; merge b7c1cd03b) - CUDA only, HIP keeps static state (:3879) | **Δ on HIP too now**: the pinned latent cache grows with use on CUDA (glm_model.cu:1006,1059-1064) and since P125w on HIP too - a granule arena opened by a registered-host-pointer probe (commit 390fc2eee; maya/core/granule_arena.hpp lazy_wanted) | **Δ** the pooled indexer keys follow the conversation, not --max-context (merge 4862eea97); the DSA/KDA state caches ride the elastic reservation (glm_model.cu:3875+) | **yes, default**: slot files, `SAGUARO_GLM_SLOTS` default 4, dir `<pack>/slots` (generate.cpp:1390,1416; docs/SETTINGS.md:117); PAUSE keep sets state aside (:1251,1304,1320) | **yes**: READY says `stop pause` solo and multi (generate.cpp:5039-5040); server can_pause + stopped solo read from the words (serve/server.py:1689-1691) | **yes**: per-request ERR lines; a failed read re-reads and the engine runs on; **Δ yes**: fatal trace installed like every engine now (generate.cpp:5446 + fatal_trace.hpp) | **builds and runs**, self-tests pass on an RX 9070 XT (README.md:44; docs/MODELS.md row); RDNA4 fused prefill (src/prefill/moe_fused_rdna4.cu) unchanged; GLM's elastic stays CUDA-only (glm_model.cu:3879) | **second class, still unmeasured**: MIN_CC 60 (saguaro.py:122), its own kernels (A1 cites hold); saguaro.py:1895 names GLM among the engines not measured on a Pascal card yet | **yes, measured to 128K**: Metal engine src/metal (GGUF quants), menu to 131072 (saguaro.py:139; METAL.md:9); maya-metal does NOT keep a stopped read (server.py:1690-1691) |
| **DeepSeek-V4.1** (src/ds4) | no engine clamp: int64 `--max-context` (ds4_main.cpp:4656); setup menu to 1,048,576 (saguaro.py:622); memory limits it | **Δ yes, measured**: `CONTEXT_TESTED ds4=1048576` (serve/models.py:66); no code block; trained native length still not stated in the tree (A1 Q2 half open) | **Δ default on**: elastic conversation ckv/ik from a pool, `DS4_ELASTIC_CONV` only forces either way (ds4_model.cu:1737,1746,10548; whole-cache fallback :10511-10516) | unchanged: expert RAM tier + huge pages, opt-in RAM store for SSD-read experts; no per-context host KV - the caches ride the elastic pool on the GPU | **Δ** per-conversation compressed KV + index keys are reserved for the context and backed as used (:10511); prompt-path buffers and restore-point marks unchanged | **Δ default on**: `SAGUARO_DS4_SLOT_KEEP` on since 1.2.5 (ds4_main.cpp:20,865,883; docs/SETTINGS.md:1851; CHANGELOG.md:195); the setup names `<model>/var/slots` (saguaro.py:7085-7089) | no `pause` word (READY `stop multi=n [keepread]`, ds4_main.cpp:798-800); `keepread` keep points unchanged (A1 cites hold, drifted ~+30) | **yes**: per-request ERR lines; **Δ yes**: fatal trace (ds4_main.cpp:4575) | **Δ runs on AMD**: RX 9070 XT with the GGUF quants, 14.6 tok/s writing (docs/MODELS.md AMD column; docs/AMD_SAGUARO.md; the landing + review f5e351cf9) | **no**: `DS4_MIN_CC` 70 (saguaro.py:582) unchanged | no |
| **MiniMax-M3.1** (src/mm3) | no engine clamp: int32 max_ctx, default 32768 (mm3_model.hpp:28; parse mm3_main.cpp:2294); menu to 1,048,576 (saguaro.py:661); `MM3_TESTED_CONTEXT 262144` "past it: not run end to end yet" (:663) | **claimed, still unmeasured**: no code block; memory limits it; elastic defaults make the load cheap now (below) | **Δ default on**: index keys are a VMM range, 32768 positions mapped at the load and more taken from the coldest experts (`SAGUARO_MM3_ELASTIC` on from 32768; mm3_model.cu:2262-2285; docs/SETTINGS.md:2053) | **Δ default on**: the KV-streaming host cache is one address range, pages pinned per conversation as it grows (`SAGUARO_MM3_KV_HOST_ELASTIC`, mm3_model.cu:574-608,952-1013; SETTINGS.md:2054; Linux only) | **Δ** the per-conversation index rows ride the elastic range; the suffix-draft Lookup is still `max_ctx + 4096` (mm3_main.cpp:801) | unchanged: `SAGUARO_MM3_SLOT_DIR` opt-in, KV-streaming + one conversation at a time only (mm3_main.cpp:392,789,794); parking now off-thread (s7) | no `pause` word; **Δ** READY now says its own keepread: `stop keepread` solo, `stop multi=n keepread` (mm3_main.cpp:813,1275; G2) - the server's name rule is the fallback (serve/server.py:1703-1707) | **yes**: malformed/oversize GEN ERRs one request; **Δ yes**: fatal trace (mm3_main.cpp:2238) | **Δ runs on AMD**: RX 9070 XT with the Maya GGUFs at 16K context, 5.0 tok/s (docs/MODELS.md AMD column; AMD_SAGUARO.md) - deeper AMD contexts not measured | **no**: `MM3_MIN_CC` 70 / `MM3_MIN_CC_NOW` 80 (saguaro.py:654-655) unchanged | no |
| **Hy4-Flash** (src/hy4) | **Δ** clamp stays (`--max-context` > the pack's `context_length` is set to it, hy4_model.cu:4999; hy4_pack.hpp:148) but the pack's trained length is the model's own 1,048,576: menu and fit offer it, charging one elastic step (hy4_fit.py:31-35; serve/models.py:64-67) | **Δ yes, offered**: the GGUF `context_length` is the model's own 1M (hy4_fit.py:31, models.py:65-66) - the elastic K/V loads a 1M ceiling like a 32K one (G4, merge 549edd0ea); "untested past 131K so far" (models.py:67) | **Δ default on NVIDIA, off-on-AMD for 1.2.5**: rows reserve and grow (`HY4_KV_VRAM_ELASTIC`, hy4_model.cu:2063-2066,4351,4533); on AMD it is off unless =1 - the 12-01 sweep refused an 8K prompt at position 6144 with it on (commit 9bb29554a; known issue CHANGELOG.md:448-455; g15 branch pending) | **Δ default on**: the streamed host rows are a granule arena - reserve the whole context, register a step when written (hy4_model.cu:1748-1755,299; CHANGELOG.md:168,183-185) | **Δ** the indexer's pooled keys joined the elastic K/V as a second VMM reservation (`kv_reserve_pool`/`kv_grow_pool`, G4 bfc923d58); the plan charges one step, not the context (hy4_fit.py:43-45) | unchanged: `HY4_SLOT_DIR` opt-in, not with KV streaming or a drafter (hy4_main.cpp:981-983) | **Δ yes**: READY `stop pause keepread` (hy4_main.cpp:996); PAUSE / PAUSE keep parsed, the read stops at its chunk gate and the answer at its decode check with state kept (:425-449; G5) | **yes**: per-request ERR lines; **Δ yes**: fatal trace (hy4_main.cpp:1929) | **Δ offered and running**: the setup offers Hy4 for HIP like DS4/MM3, measured on the RX 9070 XT (Maya-S IQ2_S: 19.3 tok/s write, 377 read an 8K prompt; docs/MODELS.md AMD column; CHANGELOG.md:177-182); still a choice, not the recommendation (`HY4_AMD_RECOMMENDED` False, saguaro.py:8979) | **no**: `MIN_CC` 70 (hy4_fit.py:17) unchanged | no |
| **Inkling 2 Mini** (src/ik2) | no engine clamp: int `--ctx/--max-context` (ik2_main.cu:10574); setup menu to the trained 1,048,576 (tools/ik2_fit.py:29); the dashboard page stops at 262144 - the measured T4 layouts (serve/models.py:64); `CONTEXT_TESTED ik2=131072` (:66) | **yes in code, still unmeasured**: trained 1,048,576 (ik2_fit.py:29); memory limits it | **Δ default on**: the global layers' K/V is laid out for the committed start step (default 32768, ik2_plan.hpp:19) on growable VMM chunks up to the ceiling (`SAGUARO_IK2_KV_START`; ik2_main.cu:553-570,11190-11223; P125e-a1 + P125o a2/a3 chain via merge f02617f2d); without the VMM API the plain-start fallback lowers the run (11208-11210) | unchanged: kept conversations capped by `SAGUARO_IK2_KEEP_GB`; host scratch `W.T_host` sized to ctx (ik2_main.cu:12285) | **Δ** the full-visit K/V rows: ceiling's address range, VRAM behind committed positions (11199-11208); W.T_host and kv_tmp unchanged (12285) | unchanged: `SAGUARO_IK2_KEEP` (4) / `KEEP_GB` (8) / `SLOT_DIR` (ik2_main.cu:13384) | **Δ yes**: READY `stop pause [keepread]` solo - keepread only where the keep is real (keep_n > 0, drafter snap), `stop pause multi=n` multi (ik2_main.cu:13971-13973); PAUSE keeps an answer at its token and a read at its chunk/snapshot, multi PAUSE <rid> too (:1840-,13960-13970; G9). The server's solo-name rule is now the older-binary fallback (serve/server.py:1745-1752) | **yes**: oversize/malformed prompts ERR per request; **Δ yes**: fatal trace (ik2_main.cu:10543) | unchanged: **builds and runs** on RDNA3/4, measured on one RX 9070 XT (README.md:40,42; MODELS.md); AMD Linux only | **second class, Δ now measured on P40**: engine gate sm_60, its Pascal token-path kernels (CMakeLists.txt:1083-1105, SAGUARO_IK2_PASCAL); P40: 8K prompts at ~384-458 tok/s (saguaro.py:1894; README.md:40,42) | no |
| **Ling-3.2-air** (src/ling, now in dev; **not built by CMake / not offered by the setup yet** - q1-l0-ling-build pending) | int `--ctx/--max-context`, default 8192 (ling_model.hpp:80; parse ling_main.cu:1543); trained `ctx_train` 262,144 from the GGUF (ling_model.cu:200); menu to 262,144 (tools/ling_fit.py:27); memory limits anything | **no**: trained 262,144, no rope-extension/YaRN anywhere (no rope scaling in src/ling); unchanged | no: static ctx-sized caches - per-MLA-layer `lat`/`k_pe` at ctx (ling_model.cu:417-418), `kv_per_mla` = ctx x (lat row + R) (:985); unchanged | no per-context host KV; pinned host staging for experts/inputs only (ling_model.hpp:3); unchanged | unchanged: MLA KV rows ctx x row bytes (:985), `d_iota` ctx ints (:908) | **opt-in**: `.lingrp` v2 validated disk restore points, model-keyed, size-capped (ling_restore.hpp:1,263,349); no setup writes a default dir (no setup entry at all) | **still broken**: READY announces `stop pause` (ling_main.cu:924) so the server treats it as pausable (server.py:1689-1691), but ServeLines parses only STOP/WRAP (:615-619) and a PAUSE line lands as `ERR unsupported command` (:1012) - unchanged; q1-l2-ling-server-parity pending | **yes**: bad command/oversize/bad ids ERR and the run continues; **no fatal trace**: SIGPIPE ignored, SIGINT/TERM handled only (ling_main.cu:849-852) - unchanged | **Δ runs on AMD (Linux)**: RDNA3/3.5/4 offered in docs/LING.md:22-30 (gfx1151 run by Maya's team; RX 7000/9000 built but not run in-tree yet); the wmma MLA body is still compiled out (ling_kernels.cu:1955-1959) and decode falls back to glmd::mla_dec on every device it fits (#1342, d0969995a; ling_model.cu:2132-2138) | **no**: `MIN_CC` 70 (ling_fit.py:61) unchanged | no - "AMD on Windows, Mac; several AMD GPUs; older AMD GPUs: not yet" (docs/LING.md:26) |
| **Shared / server** | - | - | - | - | - | - | **Δ closed (g2)**: the READY words are the truth - `pause` -> can_pause, `keepread` -> keeps_stopped_read (serve/server.py:1689-1701); the engine_kind name rules (mm3 :1703-1707, ik2 :1745-1752, hy4 :1753-1754) are the fallback for binaries predating the words | - | - | - | maya-metal excluded from keeps_stopped_read (:1690-1691) |

## A1 gaps: closed, moved, or still open

Closed by merges on dev (verified in the cells above): QFN #7.1 stopped batch read (g10),
GLM #3.1 elastic default + #3.2 menu (g6, C18), MM3 #4.1 elastic index + #4.2 host KV +
#4.4 keepread word (g7, g2), Hy4 #2.1 1M offer + #2.2 HIP + #2.3 elastic + #2.4 fatal +
#2.5 PAUSE (g4, g11/g12, g3, g1, g5), IK2 #5.1 pause (g9), DS4 #6.1 elastic default +
#6.3 slot keep default + #6.4 fatal (g8, g1), all #6.2/#4.3 "compiles, never run" AMD rows
(a2 landing + g11/g12), shared #7 keepread-word gap (g2), and every engine's fatal-signal
row except Ling (g1). Still open from A1: QFN #7.2/#7.3 (Metal 1M, sm_75 opt-in - G13 only
documented why + shipped the menu guard), MM3 #4.5 1M never end-to-end, IK2 #5.4 1M never
measured, GLM Metal 128K, DS4/MM3/HY4 Pascal, and everything Ling except its now-partial
AMD row.

## Remaining gaps as briefs

1. **Ling: build and setup integration (q1-l0-ling-build pending).** The engine code is in dev
(src/ling, docs/LING.md, tools/ling_fit.py + tools/ling/download.json) but CMakeLists.txt builds no
maya-ling target and saguaro.py never offers it, so no shipped config can run it. Land the CMake
target (the other maya engines' pattern), the setup/Models-page entry and the rename gate. Prove
without a GPU: `cmake -B` configure + a compile-only sm_75 build of the target, `test_docs_new_engines`,
and tools/test_direct_read.py's existing src/ling cite. Card: one Maya-S load on a V100-or-newer and a
bench row.
2. **Ling: the announced `pause` is not real.** READY says `stop pause` (src/ling/ling_main.cu:924)
while ServeLines parses only STOP/WRAP (:615-619), so the server's fair slices/preemptions land as
`ERR unsupported command` (:1012) - the one engine whose declared word lies. Implement PAUSE /
PAUSE keep as GLM's wire (src/program/generate.cpp:1304,1320 is the model), at the read chunk gate and
decode check. Prove CPU-only: a ServeLines unit test (host test, no GPU) feeding `PAUSE`, `PAUSE keep`
and a bad word, asserting the parse and the DONE-cancel shape; plus serve/test_priority's shape pins.
Card: pause a mid-answer and a prompt read by priority, check the continuation resumes at the kept point.
3. **Ling: elastic K/V and reach past 262,144 (q1-l1 pending).** The MLA caches are plain
ctx-sized allocations (src/ling/ling_model.cu:417-418,985) with no VMM/grow path, and the model's
trained 262,144 (ling_model.cu:200) caps the menu (tools/ling_fit.py:27) with no rope extension in
the tree. Replace the allocations with reserve-then-back ranges (the QFN GLM granule pattern) and,
for 1M, a YaRN path like QFN's (qfn_fit.py:62-68). Prove CPU-only: pure-arithmetic growth helpers
with unit tests (engines/qfn/include/strata/core/kv_host_growth.hpp is the template), and grep
gates (no cudaMalloc of ctx-sized KV at the load). Card: mem_vs_ctx 32K-vs-262K start lines, then
the 262,144 needle.
4. **Ling: AMD detail, Pascal, AVX1 (q1-l3 pending).** On AMD the tensor-core MLA decode body is
compiled out (src/ling/ling_kernels.cu:1955-1959) and decode rides glmd::mla_dec with any_device
(:2132-2138, #1342) - correct but untuned; RX 7000/9000 "build the same engine but have not been
run here yet" (docs/LING.md:29-30); the CPU lane is AVX2-only (ling_model.hpp:3) and MIN_CC 70
(tools/ling_fit.py:61) excludes Pascal. Prove CPU-only: tools/hip_syntax_check.py on the ling TUs,
iq_avx1 row reuse tests on the dense lane host-side. Card: maya-ling on an RX 7900 XTX or 9070 XT
(decode + 8K prompt figures for docs/LING.md), a gfx1151 APU re-run, and the AVX2-vs-AVX1 lane parity.
5. **Ling: fatal-signal stack print.** No fatal handler (src/ling/ling_main.cu:849-852); the shared
header every other engine installs is one call: `maya::platform::install_fatal_trace()` at the top
of main (the pattern at src/ds4/ds4_main.cpp:4575; include/maya/platform/fatal_trace.hpp:1-10, Linux
only). Prove CPU-only: compile-only smoke + `kill -SIGSEGV` against a host test binary. Card: none
beyond the build.
6. **Hy4 on AMD: the elastic K/V is off by default for 1.2.5 (g15 pending).** The 12-01 sweep made
the RX 9070 XT refuse an 8K prompt at position 6144 with the growth on, so `HY4_KV_VRAM_ELASTIC`
defaults off on HIP (src/hy4/hy4_model.cu:2063-2066; CHANGELOG.md:448-455) - the AMD row loads its
K/V whole at the load while NVIDIA grows. The fix branch is saguaro/q1-g15-hy4-hip-elastic-grow.
Prove CPU-only: hy4_elastic_test / hy4_plan_test arithmetic already covers the grow rule; grep the
HIP-only reserve paths compile in a hipcc-free syntax check (tools/hip_syntax_check.py). Card on the
9070 XT: the 8K read at position 6144 passes with elastic ON, the 1M-vs-131K start differs by the
~73 MiB the CHANGELOG promises (CHANGELOG.md:183-185), then flip the default and `HY4_AMD_RECOMMENDED`
(saguaro.py:8979) once the SPEEDS rows are re-measured.
7. **IK2: the keep-off solo pause word vs the server's continued-read promise (G9 review's MEDIUM,
card row owed).** Solo READY says `pause` always but `keepread` only where the keep is real
(src/ik2/ik2_main.cu:13971-13973), yet the server gives keeps_stopped_read from `pause` alone
(serve/server.py:1690-1691), so with SAGUARO_IK2_KEEP=0 / KV-streaming / KV-Q4 a STOPped solo read is
promised continued but the engine rewinds to its snapshot (:11496-11518 per the g9 review). Prove
CPU-only: extend serve/test_priority.py's word matrix (solo x keep-on/off x STOP/PAUSE) asserting what
the driver may promise per word combination; decide whether the fix is engine-side (say `pause` only
where a cut read survives) or server-side (keepread gates keeps_stopped_read for ik2). Card: priority-cut
a keep-off ik2 solo read mid-prompt and watch what the next request re-reads.
8. **QFN sm_75 series still opt-in (A1 #7.3 unchanged).** SAGUARO_SM75_PERF gates the Turing kernels
because nobody here has an sm_75 card (engines/qfn/include/strata/core/sm75_series.hpp:1-15). Nothing
new to prove on CPU - the kernels ship with parity tests. Card: bitwise KL vs the default kernels on a
T4/2080-Ti plus timing, then flip the default.
9. **QFN on Metal: 1M and the guard aftermath (g13 documented, work owed).** The Mac menu stops at
the trained 262,144 with the why recorded and test-gated (saguaro.py:8791-8798; METAL.md:15-20): the
window rotates its own plain cos/sin table and SAGUARO_YARN_ELASTIC's entry points are exit-86 stubs
on Metal (REPORT-g13-metal-qfn-1m.md). First a YaRN-level table host-side, then MSL re-rotation
kernels for the lazy int8 K/V. Prove CPU-only: test_setup_qfn's MacContextG13 (shipped) keeps the
menu honest; the YaRN math is host code and testable. Card on an M-series: a 1M start whose load line
matches the 262K one and a 300K+ needle.
10. **GLM on Metal: measured to 128K only.** The Mac menu stops at 131072 (saguaro.py:139;
METAL.md:9) while CUDA/HIP reach 1M. Prove: the Metal engine's K/V is resident - sizing arithmetic +
metal_model_test on a Mac runner. Card: an M-series 262K conversation and the load's memory line.
11. **MM3 / IK2 / HY4 deep-context measurement rows.** MM3 runs 1M only untested end to end
(saguaro.py:663), IK2 measured to 131072 (serve/models.py:66), HY4 untested past 131K
(models.py:67). No code expected; the elastic paths are in place. Card: the 1M (or 262K) bench rows +
the 1M needle per engine; IK2 also owes its dashboard page's 262144-vs-setup-1M menu split
(models.py:64 vs tools/ik2_fit.py:29) either explained in the page or unified.
12. **ERNIE 5.5 on the DS4 engine (unmerged branches).** saguaro/q1-e1-ernie55 (the model pack,
frontend, slot MLA section) and q1-e2-ernie-1m-elastic (elastic MLA reservations, 1M offer;
ds4_model.cu m_cache 1152 B + m_ik 256 B a token x 6 layers, 8.9 GB at 1M) sit unmerged off
fba6d7e02; nothing ships in the tree. Merge, then the card runs the E2 review lists: mem_vs_ctx
32768-vs-1048576 with the score slabs, the grow-and-take conversation, the 1M needle, ds4_gguf_test,
the ROCm passes.

## What ran / how it was verified

- Nothing was built, no test module was run, no server was started, no GPU was touched: the plan
  names no test modules and the audit is read-only. Verification = greps + targeted reads of every
  cited line in this worktree (all cites above were opened at HEAD), the merge list since a065bb515
  (1286 commits), and the merged branches' own REPORT/REVIEW-RESULT bodies for card results.
- Card checks the manager owes are in each brief above; consolidated GPU list: (1) Ling V100+ load +
  bench, RX 7000/9000 run, gfx1151 APU (after l0-l3 merge); (2) Hy4 AMD elastic-on 8K@6144 rerun +
  1M-vs-131K start line (g15); (3) IK2 keep-off solo pause-read row (brief 7); (4) QFN sm_75 series
  KL + timing on T4/2080Ti; (5) Metal 1M on M-series (QFN YaRN, GLM 262K); (6) MM3/IK2/HY4 1M-or-262K
  bench rows incl. AMD deep contexts; (7) ERNIE's E2 card list after merge.

## Open questions

1. Hy4's pack `context_length`: the docs now assert the model's own trained length is 1,048,576
   (hy4_fit.py:31; serve/models.py:65-66) - that answers A1's Q3 in the tree's own words, but a
   real pack read of the GGUF key should still confirm it before the 1M bench rows are promised.
2. A1's Q2 half remains for MM3: DS4 now carries `CONTEXT_TESTED 1048576` (models.py:66) so its 1M
   ran; MM3's trained native length is still nowhere stated, and its menu runs to 1M unmeasured
   (:663). What are DS4's and MM3's trained lengths, natively, per their cards?
3. GLM's `CONTEXT_TESTED` is the default 262144 (models.py:66-68) while README keeps 1M GLM bench
   rows - is GLM's 1M measured on the current elastic-default configs, or are those rows from
   pre-elastic static loads?
4. Ling on AMD: does its tiled prefill attention run at sane speed on RX 7000/9000 (the kernels are
   plain CUDA-portable, no wmma guard), and is glmd::mla_dec really its only decode attention there
   (ling_model.cu:2132-2138)? Needs the brief-4 card run.
5. IK2's menu split (setup to trained 1M via tools/ik2_fit.py:29, the page to 262144 "measured T4
   layouts" per serve/models.py:64): intentional until measured, or a page bug? Decide and record.
