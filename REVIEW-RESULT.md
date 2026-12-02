# REVIEW-RESULT - a2 engine parity re-audit (base ae090f7e9..HEAD ea56ad97d)

MERGE-WITH-NITS

Read-only re-audit of the plan (PLAN-a2-parity-127.md) against its deliverable
(REPORT-a2-parity-127.md) and the copied baseline (ref/REPORT-a1-engine-parity.md).
The diff is exactly two new documents - REPORT-a2-parity-127.md (+155) and
ref/REPORT-a1-engine-parity.md (+136) - no code, no config, no build files.
No correctness bugs found: ~150 file:line cites sampled across every engine row, every
column, the ranked gaps, and the shared/server section all landed on this tree's real
lines and said what the report says they say (details in "verified" below).

## Findings by severity

1. MINOR (evidence quality, docs only) - REPORT-a2-parity-127.md:23, QFN row,
   "1M possible" cell: "yes - 4x T4 measured (docs/SPEEDS.md:8)". docs/SPEEDS.md:8 is
   the 4x Tesla T4 row, but SPEEDS.md:4 says "Context size is not listed" - the cited
   line does not by itself evidence the 1M measurement. The claim is true and the tree
   says so plainly at docs/BENCHMARKS.md:21 ("Qwen3.8-Flash-Next UD-Q4_K_XL, 1M
   context, MTP" on 4x Tesla T4 16 GB); the cell should cite that line (a1 cited
   README.md:277, which no longer exists on this tree - 147 lines now).

2. NIT (path precision, docs only) - REPORT-a2-parity-127.md:99-101 (gap 7, QFN):
   "Files: engines/qfn/src/core" for the SAGUARO_SM75_PERF flip - verify.cpp IS there
   (engines/qfn/src/core/verify.cpp:324-337), but sm75_series.hpp and tc_sm75.hpp, the
   two files the item names, live under engines/qfn/include/strata/core/. The
   main-table cell (line 23) cites bare filenames, which is this report's stated
   convention, so only the Files: line is imprecise.

3. NIT (citation tail) - REPORT-a2-parity-127.md:27 (MM3 AVX1 cell): "EXL3 lane
   scalar, no AVX1 (exl3_cpu.cpp:4-8...)" - the cited lines describe the AVX-512/AVX2
   tiers; the "tiers start at scalar" statement is the docstring the report cites two
   lines later (saguaro.py:1467-1468). True, slightly off anchor.

4. INFO (outside the diff, manager note) - scratch/card-test-lost-read.sh (untracked,
   scratch/ is .gitignore:21, so not reviewable in the diff) is an unrelated P124b
   card-test script whose mtime (07:19) is the minute the worktree's branch was
   created (reflog 07:19:23), before the coder's first write (07:22, the a1-row*.txt
   extracts). Nothing under scratch/lost-read/ exists, so it shows no sign of having
   run, and nothing in the commits or report references it. Most likely a
   worktree-setup leftover; worth confirming provenance since the report certifies
   "no server started, no GPU touched" and ignored scratch is invisible to the diff.

## Checklist (per the brief)

- Correctness bugs: none found in the documents' claims (see verified list). Plan
  compliance: one table, 8 rows (the 7 a1 engines + the ERNIE row new in 1.2.6), the
  plan's 13 columns verbatim in order (REPORT:21), [=]/[C] marks on every re-checked
  cell with the new ERNIE row unmarked by design, ranked gaps with S/M sizes and Files:
  lines (REPORT:32-122), "what a1 missed" covered (REPORT:106-122), and the plan's
  "still open except..." framing matches a1's list (scratch comparison below).
- Behaviour with the feature OFF / byte-identical paths: N/A - no code changed.
- Locks, threads, stdout line interleaving: N/A - no code changed.
- Generated file: serve/qfn_engine.py is NOT in the diff (diff --stat: two .md files
  only). Its cited lines (serve/qfn_engine.py:928-931) exist and mirror
  engines/qfn/serve/server.py (slot_keepread appears in both) - the generator chain was
  not touched.
- Tests exercising the change: the plan names no test modules (it forbids builds,
  servers and GPUs; REPORT:126-127 says so); none ran here either, and nothing to run
  exists for a docs-only diff. GPU items are left to the manager as the brief requires,
  listed at REPORT:133-142.
- No paths outside the repo: the diff adds only ref/REPORT-a1-engine-parity.md; the
  report mentions /data/llm/saguaro-q1-a1-engine-parity/ only to say it was NOT read -
  the copy was re-extracted from git history and is byte-identical to
  c2545e56b:REPORT-a1-engine-parity.md (diff-verified, scratch/a1-from-history.md).
- No secrets: the documents contain only env-var names, file paths and card names.
- Commits: two, one per step (737d44876 ref copy, ea56ad97d report), each adding only
  its own file, no Co-Authored-By / Claude-Session / Assisted-by trailers, the
  "added with -f, house way for REPORT-*.md" claim is true (.gitignore:28 ignores
  REPORT-*.md). Working tree clean.

## Verified (sample - all landed as cited)

Shared: serve/server.py:382-390,425,428 (PRIORITY_*, SAGUARO_PRIORITY_IDLE_S,
FairLock), :1662-1802 READY parsing incl. can_pause :1724, solo-ik2 no-word rule
:1783-1794, mm3/hy4 name fallbacks :1741/:1801-1802, layer_pause QFN-only :10916-10920,
restore points default 4 :1415-1433.
QFN: generate.cpp:999,3004,3874,224-231,237,5845,3891,6070-6084,13669,13485-13502,
17617/17696,11852,2835-2871,23405,63,3228-3232,1033-1044,16795-16796,791-794;
qfn_engine.py:928-931; qfn_fit.py:36,62-68,194-206; sm75_series.hpp:1-8; tc_sm75.hpp:5;
verify.cpp:324-337; CMakeLists.txt:9-10,128,241-242,1918,1930-1935;
saguaro_old_names.cmake:24; gfx12_platform_defaults.hpp:10; saguaro.py:749,8878,9320,
9175,9409-9411; MODELS.md:40; new_read= printed (generate.cpp:12122 a.m.).
GLM: generate.cpp:85,395,5546,5039-5040,2720,1390-1424,1320,2119/2273/2337/2434-2440,
19+5446,408; glm_model.cu:1838,1843,3875-3881,707,944-946,960-962,882-891,1813,
1848-1849,3905-3906; glm_prefill.cu:11,36,123,192-193,224-227; fatal_trace.hpp:34-35;
saguaro.py:123,139,140; CHANGELOG:212-216 (quote exact); MODELS.md:35.
DS4/ERNIE: ds4_main.cpp:4656,795-800,19-20+865-883,1549/1649,38+4575,1761;
ds4_model.cu:1841-1854,1856-1885,10786-10791,10823-10826,4691-4699;
ds4_kernels.cu:1329-1336,4335-4385,4516,4762-4767; ds4_iq_cpu.cpp:71-74,781;
ds4_elastic.hpp exists; saguaro.py:583,634,639,643; CHANGELOG:69-74,253-257,261-264;
MODELS.md:36,41 (V100+ / ERNIE-never-on-AMD / DS4_ERNIE_RX RX 6700, all verbatim);
ERNIE55.md:62-67; SPEEDS.md:11 (DS4 14.6 w, MM3 5.0 w on RX 9070 XT).
MM3: mm3_model.hpp:28; mm3_main.cpp:813,1275,392/794/1269,836-852,67+2238,801;
mm3_model.cu:669-675,2263-2276 (VMM/IC_STREAM/--tp gate as cited),574,2148,2557;
saguaro.py:675-677,682,684; mm3_kernels.cu:2515; mm3_exl3.cu:28,306; CHANGELOG:293-296.
HY4: hy4_model.cu:5086,2071-2074,4355,4609,4181-4200,1178,1878-1881,2316,4178;
hy4_main.cpp:762,981,983,988-996 (READY stop pause keepread),448,1030-1048,118+1929;
hy4_fit.py:9,31-32,17; saguaro.py:831-833; CHANGELOG:232-235,240-246,137-139,47-53,
375-379; MODELS.md:38 (17.3/445 = the CHANGELOG numbers, not SPEEDS' 19.3/377 - the
report cites the right place).
IK2: ik2_main.cu:10574,10609-10610+558-562 (kKvStartDefault),11190-11214,13348-13386,
12285,12239,13972-13980 (multi pause-no-keepread, solo keep gate as cited),14006,14283,
7336-7347,44+10543,11002,9988-9990,2019; ik2_kernels.cu:7650,+6; ik2_cpu.cpp:12;
ik2_fit.py:29,39; CHANGELOG:299-307,54-63; SPEEDS.md:9; MODELS.md:39.
LING: ling_model.hpp:82+3; ling_main.cu:1650,1769-1774,968-976 (READY stop
pause[keepread]),635-636,1295-1308,1585-1586,1055-1067,21+1612; ling_serve_wire.hpp:5-24;
ling_model.cu:202,316,332-339,595-599,847,1197-1230 (elastic+YaRN default-on gate),
1453-1454; ling_elastic.hpp:51-71; ling_fit.py:27,61-64; CMakeLists.txt:1255 and the
stale HIP note at :1225-1227 (still false after L6 - the report's drift gap is real);
check_pre75.py:9; ling_kernels.cu:1420,1987-1992; ling_parity.hpp:34; saguaro.py:842,
1462-1470,10559-10580; CHANGELOG:32-34; LING.md:22,24; MODELS.md:23,245-249,255,260
(stale AMD-owed wording confirmed); README.md:40-46 (no Ling row confirmed); commit
1387956a0 exists with the P40 note.

## Left to the manager

All GPU rows (REPORT:133-142). Nothing in this review ran a GPU, a server, or any
test binary; no test module named by the plan exists, so none was run. CPU-only
reads, greps and git queries under the worktree (scratch/) were all that was used.
