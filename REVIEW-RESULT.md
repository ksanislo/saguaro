# R4 review - docs/TROUBLESHOOTING.md audit (base b48fcafa2..HEAD)

MERGE-WITH-NITS

Diff: two commits, two files, +182 lines total - f5e4c46b5 docs/TROUBLESHOOTING.md (+64) and de607f589
REPORT-r4-troubleshooting-audit.md (+118, force-added past the shared REPORT-*.md exclude, the house way for
these worktrees; the R2 review commit 468940246 did the same). No code, no serve/qfn_engine.py (not in
`git diff --name-only`), no build files, no tools/ change - and none was owed: tools/test_docs_new_engines.py's
PAGES (line 18-20) does not list this page, so the report's "not widened" is right. Docs-only, so the
feature-OFF/byte-identical, nested-lock, thread and stdout-interleaving checks are vacuous for this diff;
serve/qfn_engine.py untouched means no generator question arises. No secrets, no outside paths in the diff;
the new commits carry no Co-Authored-By / Claude-Session / Assisted-by trailers.

## What was verified (all re-checked against this tree, not the report)

Step 1 - every quote already on the page still lives: saguaro.py:1919 (nvcc cannot build), :2447 (unsupported
GNU version), :2449/:2647 (--host-compiler g++-N is a real flag), src/core/glm_fast_path.cu:33/:36 and
src/mm3/mm3_main.cpp:51, src/ds4/ds4_main.cpp:43 (the two includes), saguaro.py:10285/:5656 (--report ->
saguaro-report.txt), START-SAGUARO.bat:35 (`%*` -> saguaro.py), saguaro.py:4244 (`saguaro-<model>.log`),
:4251 (--vram-reserve-mib kept) + docs/SETUP.md:276 + anchor SETTINGS.md:424, saguaro.py:1553/:1986 (page
file, docs/AMD_SAGUARO.md:410), saguaro.py:3297 (CURL_RESUME) / :3411 (download resume), serve/server.py:11088
(port in use), :4253/:8881 (Settings > Port). None stale -> the report's "no entry dropped" holds.

Step 2 - the nine new entries, quoted text vs the code as printed:
1. allow (docs:29-36): serve/server.py:9668-9669 verbatim (example IP/net are placeholders), :11371, :8031;
   closed-before-a-byte + loopback-always + empty-list-all: client_allowed serve/server.py:8035-8048 confirms
   all three; "Settings > Network validated/saved/followed at once" matches CHANGELOG.md:218-219.
2. max_priority cap (docs:37-41): serve/server.py:3763 verbatim; cap logic :3709-3711; once-per-key and
   name-or-short-hash (logctx.key_print, never the key) serve/server.py:9233 and :3757-3762.
3. ulimit -l (docs:42-51): saguaro.sh:13-26 verbatim (raise_memlock run at :26); saguaro.py:8396-8400 verbatim
   (callers :8620 and :8680, plus --check at :10488); engine forms engines/qfn/src/platform/memory.cpp:189-190
   ("all ... stay pageable") and :204-208 ("... of ... stay pageable"); SETUP.md:230 LimitMEMLOCK + anchor :211.
4. VRAM follows use (docs:52-59): generate.cpp OFF :7393, FELL BACK :7356, does-not-fit :7373, ENGAGED :7381;
   the bracket reasons are :7350-7354.
5. small card (docs:60-69): tools/ik2_fit.py:184-185; src/ik2/ik2_main.cu:11210 (NOTE), :14578 (OOM);
   src/mm3/mm3_model.cu:2163-2165 (present already in v1.2.4 at :1634, wording unchanged);
   engines/qfn/serve/server.py:469-470 (VRAM_SHORT).
6. Mac --batch (docs:70-75): generate.cpp:6027-6028 with batch_gate.hpp:19; saguaro.py:5216 verbatim.
7. stale build folder (docs:13-19): saguaro.py:2401 verbatim (fresh_qfn_build :2395-2402, QFN_OLD_CACHE :2392,
   callers :2484/:2766/:2832/:8146); engines/qfn/cmake/saguaro_old_names.cmake:22/:28 verbatim.
8. ROCm visible (docs:76-80): ik2_main.cu:9942-9943 and :9970 ("1 GPU" singular handled at :9970), :9947;
   hy4_model.cu:2470; --check does print the GPU indices (saguaro.py:1451/:1866 gpu_label "GPU N", and
   hip_gpu_report saguaro.py:5509/5526 KFD "HIP GPU indices"); prefer-UUID matches docs/ROCM-DEVICE-ALLOWLIST.md:36.
9. GDN_CHUNK notice (docs:81-85): see M1.
All links/anchors on the page resolve (SETTINGS.md:424 and :2101 headings, SETUP.md:321 and :211, METAL.md,
AMD_SAGUARO.md, ROCM-DEVICE-ALLOWLIST.md, ../README.md).

Tests I ran (CPU only, one module at a time): `python -m unittest tools.test_docs_new_engines -v` -> 7 tests,
OK; scratch/check_links.py -> OK. GPU: a docs diff owes none and none was run - nothing for the manager to
re-run beyond the 1.2.5 card gates that already stand.

## Findings

M1 (the only one that must be settled before release) - docs:81-85 quotes
`SAGUARO_GDN_CHUNK is not available on sm_61: ignored`, which exists only at
engines/qfn/src/prefill/kernels.cu:2718 on branch saguaro/q1-g14-gdn-chunk-sm61 (776675dfd);
`git merge-base --is-ancestor 776675dfd HEAD` fails and HEAD's kernels.cu:2704-2712 still has the ungated
force (the env var only exists at all under SAGUARO_PRE75_BUILD, read at :2705). So a 1.2.5 user on this tree
who forces the chunked read on an sm_61 card meets the death the entry promises will not happen: the bullet
is only true once G14 lands. The report flags this itself (open Q1) and the plan mandated the entry, so the
coder was compliant; drop or reword the bullet (per its own Q1) if G14 is not in the release.

Lows (docs nits, none blocking):
- L1 engine-log prefix elided: the page quotes `WARNING: --batch 4 is off: ...` (docs:70) and `NOTE context:
  ...` (docs:62) without the `saguaro generate: ` / `saguaro ik2: ` prefixes the engine actually prints
  (generate.cpp:6027, ik2_main.cu:11210) - searchable by substring, but "the line as printed" is not exact.
  Same shape at docs:61: `the cache is laid out for 32K ...` is a tail of the Models-page string, which leads
  "every expert in VRAM; " (ik2_fit.py:184).
- L2 docs:62-63 quotes only the VMM variant of the ik2 NOTE (ik2_main.cu:11210); the no-VMM twin at :11217
  words the tail differently ("conversations run to ... until the cache can grow into the ceiling") and its
  users find nothing.
- L3 docs:54-55 lists three of the five bracket reasons the code can print (generate.cpp:7350-7354 also has
  `--prefill-head-alias is on` and `there is no expert source to read evicted experts from`); the
  "does not fit in VRAM" line's trailing free-memory note (generate.cpp:7373-7374, vram_free_note()) is not
  mentioned, though "..." is the page's established convention (docs:12, :46, :48).
- L4 docs:32 "only this line once per address" is true only while fewer than 256 distinct addresses have been
  refused (serve/server.py:9666 `len(seen) < 256`); the 257th is silent.
- L5 the report's file:line citations sit one to two lines low in a consistent pattern: parse_allow at
  serve/server.py:8014 not :8015; the memlock caller at saguaro.py:8620 not :8614; batch_gate reason at
  batch_gate.hpp:19 not :21; cap print at server.py:3763 (given as :3762-3763); mm3 v1.2.4 twin at
  mm3_model.cu:1634 not :1635; fresh_qfn_build given as :2396-2401 (actual :2395-2402). Every string they
  point at is real, so this is citation noise only - the same off-by-one family the R2 review (L5) flagged.
- L6 the report's open Q3 is right on both counts, confirmed here: the "(fewer experts close, slow answers)"
  parenthetical is verbatim code wording (saguaro.py:8399) and the VRAM-follow lines do end "as before P124e"
  (generate.cpp:7357, :7395) - a P124e tail elided from the quotes; the page itself carries no internal task
  names (grep of docs/TROUBLESHOOTING.md for P124/P125/S11/u87/MP2: none).

Housekeeping note (not this diff's fault): the shared exclude carries REVIEW-RESULT.md
(.git/info/exclude:42), so it is force-added like the report - done the same way as 468940246.
