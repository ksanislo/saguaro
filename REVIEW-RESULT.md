# REVIEW-RESULT-port-poly-hip-gdn-scan

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (2 commits: ce37fc365 card script,
d3c483ae7 REPORT) against PLAN-port-poly-hip-gdn-scan.md and REPORT-port-poly-hip-gdn-scan.md. The
diff touches exactly two files and no code: `scratch/port-poly-hip-gdn-scan/run.sh` (+650) and
`REPORT-port-poly-hip-gdn-scan.md` (+268). The task's outcome is NO CODE CHANGED / ALREADY-HAVE: the
audit's central claim - that PR 558's two-columns-a-wave GDN prompt scan already exists here as
`gdn_rec_quad2c_kernel` (SAGUARO_GDN_PP=2), on by default on both AMD classes, covered by the repo's
own bitwise test - **holds in every checkable particular** (verified list below). The card script is
functionally correct as exercised off-card (I re-ran its PASS/FAIL/probe/REPEATS/warning paths and the
CPU test myself). The findings are wording/evidence inaccuracies in the REPORT and script comments plus
one robustness nit in the script; nothing blocks the merge.

## Findings by severity

### HIGH / MEDIUM

None. No correctness bug found in run.sh; no engine code changed, so the feature-OFF-unchanged
(byte-identical path) requirement is trivially met; `serve/qfn_engine.py` and all of `serve/`,
`engines/` are untouched (git diff --name-only over the range), the generated-file rule is not engaged.

### NITS

- **N1 (overclaimed safety premise, run.sh:60-61, run.sh:341-342; REPORT-port-poly-hip-gdn-scan.md:135).**
  The defaults-probe comments and the report say the arch-defaults line prints "at arg-parse time,
  generate.cpp:3599, before any device query or model load". The line does print at arg-parse time and
  before any model load, but NOT before any device query: `cudaGetDeviceProperties(&ad, 0)`
  (engines/qfn/src/program/generate.cpp:3585) and, on an all-iGPU box, the device-count/properties loop
  (generate.cpp:3591-3597) run before `apply_arch_defaults` (generate.cpp:3599). The probe's actual
  behavior stays safe - the queries are read-only, nothing is loaded, and SIGTERM targets the probe's
  own child - so this is wording only.
- **N2 (stdout vs stderr, REPORT-port-poly-hip-gdn-scan.md:157-158).** "The run's own stdout shows the
  gfx1151 startup line" - the line goes to **stderr** (engines/qfn/src/core/arch_defaults.cpp:126,
  `std::fprintf(stderr, ...)`). In my re-run it appeared on stderr. Cosmetic.
- **N3 (self-contradictory precedence sentence, REPORT-port-poly-hip-gdn-scan.md:265-267).** "the run
  brief's 'commit it' yields to the plan's 'never commit REPORT/PLAN files' line per that precedence -
  the report is the only non-script file committed". If the plan's line yielded, the REPORT would not be
  committed; commit d3c483ae7 does commit it, and the commit message states the opposite precedence
  (operator instruction wins - matching the recorded precedents 591e41cda batchmtp-prefix, 17c1e1251
  basalt-memhold, be9925c2a maya-630, ff2e8b2b7 defect-audit, fc0dcca19 looped-sidecar, 10ce254c9
  win-setup-clangcl, all force-added past the shared exclude). The sentence's conclusion is correct,
  its middle clause inverts the reasoning. The PLAN stays uncommitted, as the plan requires.
- **N4 (PR stat mismatch, REPORT-port-poly-hip-gdn-scan.md:29).** The report describes kernels.cu as
  "+93/-2"; the fetched evidence file scratch/port-poly-hip-gdn-scan/pr558.diff counts the kernels.cu
  portion as +100/-1 (98 non-blank added lines + 2 blank; the one deletion is the
  `case 4: gdn_state_reg_kernel<4>` launch line) and docs/models/qwen4.md as +8/-0 (the report's "+8"
  for docs matches). The substance the report draws from the PR (gdn_state_multi_kernel<PER, NC>,
  `gdn_state_multi_kernel<4, 2><<<n_head * (dim / 16), 8 * WARP, ...>>>` = 256 threads, the
  gdn_step_impl() STRATA_GDN_PAIR branch, the two files) matches the diff exactly; only the insertion/
  deletion counts are off. Likely read from a different gh stat than the saved diff; no conclusion rests
  on the counts.
- **N5 (stale-OUT hazard in the ab verdict, run.sh:592-599).** The verdict globs
  `os.path.join(out, "ab_*_*.json")` and never cleans OUT. Re-running `ab` into the same OUT with a
  larger REPEATS folds the previous run's surplus rep files into the verdict (same-named files are
  overwritten, but e.g. a prior REPEATS=3's `ab_on_3.json` survives a REPEATS=2 run and is graded -
  it could even fabricate a spurious DIFFER/exit 2 against a fresh ref). A fresh OUT per run (or one
  `rm -f "$OUT"/ab_*.json` before the loop) closes it. The manager's card discipline already favors new
  dirs; this is a belt-and-braces nit.

### OBSERVATIONS (not owed by this diff)

- **O1 (probe cost on a silent engine, run.sh:331-338, REPORT-port-poly-hip-gdn-scan.md:222-226).**
  When the engine never prints the needle line, the probe burns the full PROBE_TIMEOUT (default 120 s)
  before continuing - the report's open question 3 discloses this and PROBE_TIMEOUT=1 is the knob.
  Relatedly, a CUDA build with a named table prints the SAME needle string from
  engines/qfn/src/core/nv_defaults.cpp:102 (via apply_nv_defaults, generate.cpp:3637), so the probe's
  "no line => a CUDA build" fallback message (run.sh:356-357) is incomplete for those builds; the
  per-switch YES/no output stays correct either way (the nv table carries no _GDN_HEAD/_GDN_PP).
- **O2 (env-dependent variant 1 in the pre-existing test, engines/qfn/tests/hip/gdn_rec_head.cpp).**
  Variant 1 reads SAGUARO_GDN_PP at run time (engines/qfn/src/prefill/kernels.cu:2693-2699); the test
  unsets only SAGUARO_GDN_CHUNKED (gdn_rec_head.cpp:37-41). If a card shell exports SAGUARO_GDN_PP=2,
  the test's variant-1 line and its "variant 0 vs 1" timing line would measure quad2c, not quad. The
  script does not set PP for ctest, and this test behavior predates the task; noted so the manager reads
  the timing lines with the shell env in mind.
- **O3 (arch_defaults_test.cpp:171 passes for a reason worth knowing).**
  `CHECK(apply_arch_defaults("gfx1201", false).empty())` passes not because the gfx12 table is empty -
  it is not (arch_defaults.cpp:14-31 applies to gfx1200/gfx1201 regardless of the integrated flag) - but
  because the earlier `apply_arch_defaults("gfx1151")` at line 66 already setenv'd the same five switch
  names in the test process, and apply_arch_defaults skips names already in the env
  (arch_defaults.cpp:119-121, "the user's setting wins"). Pre-existing test design, not touched here;
  the gfx12 table membership is pinned directly by arch_defaults_test.cpp:50-58 (size == 5, no
  HCD_EXACT, no decode/bit-changing switches) and read at arch_defaults.cpp:25-26.

## Verified claims (the audit's substance)

Every load-bearing claim in the REPORT was checked against the tree at HEAD:

1. **No landing site for their kernel.** `gdn_state_reg_kernel` / `gdn_state_reg_body` /
   `gdn_state_multi_kernel` appear nowhere in the code (grep hits only in the REPORT text itself).
2. **Our prompt path.** prefill.cpp:4322 (`gdn_recurrence` call) -> kernels.cu:2803
   (`gdn_recurrence`) -> kernels.cu:2657 (`gdn_recurrence_variant`) -> the Aurora quad family under
   `#if defined(__HIPCC__)` (kernels.cu:1238 guard, :1979 `#endif`): quad :1254, quad_pp :1362,
   quad2c :1494 (comment :1482-1487 as quoted); launch sites :2674-2699. State layout
   `(row, head, col)` col-fastest at kernels.cu:1266. CUDA builds ignore the variant entirely
   (kernels.cu:2712-2713 "(void) variant; // the quad recurrence kernels are AMD-only") and fall
   through to gdn_rec_cols_pipe_kernel (:593, launched :2756) - the T4/P40 N/A rationale.
3. **The optimization is here.** `gdn_rec_quad2c_kernel` (kernels.cu:1494) is the two-columns-per-lane
   move, gated by SAGUARO_GDN_PP=2 (dispatch kernels.cu:2695-2696, 2682, 2695); added by a4c30dc5c
   (2026-10-04, "prefill: STRATA_GDN_PP=2 - the GDN recurrence with two columns per lane, bitwise") -
   two months before the PR's 2026-12-07 commit, as claimed.
4. **On by default.** arch_defaults.cpp's gfx12 table (gfx1200/gfx1201, lines 23-29: SAGUARO_GDN_HEAD=1,
   SAGUARO_GDN_PP=2, CONVL2, NOY, CVEC_FUSE; dd106e7de + 7609cc18a, 2026-10-09) and the gfx1151 table
   (9708b549a, 2026-10-05: same two plus 16 more, 18 total in my run) both carry the pair; opt-outs
   SAGUARO_GFX12_DEFAULTS=0 / SAGUARO_GFX1151_DEFAULTS=0; user settings win (arch_defaults.cpp:119-121).
   The table applies regardless of the integrated flag (the flag gates only the separate iGPU set,
   arch_defaults.cpp:89-108), so the RX 9070 XT (discrete gfx1201) does get it. The startup line the
   probe reads is emitted by apply_arch_defaults (arch_defaults.cpp:126) via generate.cpp:3599, HIP-only
   block (generate.cpp:3583 `#if defined(SAGUARO_USE_HIP)`).
5. **The repo's bitwise test.** engines/qfn/tests/hip/gdn_rec_head.cpp: variants {0, 3, 1, 4, 5} (line
   72) - 5 = quad2c, 4 = quad_pp, 3 = quad + old norm, 1 = the PP-env-gated quad family - vs 0, y16 +
   final state bitwise, T in {1, 7, 8, 9, 17, 100, 2048, 2051} (line 47) from a nonzero state,
   synthetic inputs in the model's ranges (header lines 1-4); timing lines variant 0 vs 1 at T >= 2048
   (lines 99-117). Registered hip_gdn_rec_head at engines/qfn/CMakeLists.txt:1045-1048 and
   gfx906_gdn_rec_head at :1297-1301. Extended by e58d7fc84 (2026-10-04). gdn_chunked.cpp runs with
   SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=2 (setenv at gdn_chunked.cpp:193; CMakeLists.txt:1049-1054).
6. **Engine protocol the script depends on.** READY (generate.cpp:14365), `GEN <max_new> temperature=0
   <ids,...>` parsing with optional sampling keys (generate.cpp:21952-21966; "temperature" documented
   key), `T <id>` per token (:25357, :25853), `RESUME <n>` (:23205), `PP ...` per chunk (:12752),
   `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> ...` (:26241 - the driver's field
   indices f[1..5] match exactly), `ERR` on a request that cannot run (:21954), `QUIT` (:21549).
   `--prompt-cache 0` is valid (generate.cpp:3395) and disables checkpointing so every run reads the
   whole prompt (:3742-3744 warning text, :12305, :12509); `--session-dir` takes a value (:3426). The
   config filter in run.sh drops exactly --ids/--tokens/--tokens-file/--session-dir/--prompt-cache*/
   --serve/--greedy and adds --gpus/--prompt-cache 0 (verified in the dry output and the fake engine's
   argv log).
7. **Report pointers are the decode kernels.** layer.cpp:393-407 is the single-token/decode dispatch
   (gdn_step / native_gdn_step / fused_gdn_step_norm / gdn_out_norm) - engines/qfn/src/core/layer.cpp -
   which PR 558 does not touch. docs/SETTINGS.md:2546 names SAGUARO_GDN_PP=2 among the AMD arch
   defaults. engines/qfn/metal/kernels/gdn_prompt.metal exists (separate Metal source, untouched).
8. **The survey item.** scratch/port-poly-hip-gdn-scan/REPORT-up-poly-1207.md (recovered from git
   history e197463d2, in-tree): item 5 at line 120 - not marked evaluate/conditional - quoted verbatim
   in the REPORT (what/evidence/why/risk all match lines 120-128); the P5 card list "bitwise-same MD5
   vs current scan on gfx1201 + scan timing" at line 378. pr558.diff matches the report's description
   of the PR's content (subject to N4's counts).

## What I ran here (all CPU-only, nice -n 19, one at a time; no GPU, no engine, no nvidia-smi, no HIP/CUDA build)

The plan names no test module; I re-ran the audit's core verification and the script's off-card paths:

1. **arch_defaults_test** rebuilt standalone into a NEW dir
   (scratch/review/, g++ -std=c++20 -O2 -Wall -Wextra over arch_defaults_test.cpp + arch_defaults.cpp):
   **zero warnings, rc 0; "arch_defaults_test: OK"**. The gfx1151 startup line (on stderr) shows 18
   switches armed including `_GDN_HEAD _GDN_PP`; the gfx12 table's size/exclusions are pinned by the
   test (see O3 for one line's subtlety).
2. **Card script off-card:** `bash -n` clean; no-args prints usage (rc 1); `dry build` / `dry test` /
   `dry ab` print the expected cmake/ctest/engine lines and write nothing (config filter verified:
   --serve/--tokens/--session-dir/--prompt-cache*/--greedy dropped, --model/--batch/--slots/--mtp kept,
   --gpus 0 --prompt-cache 0 added); error paths rc 1 with their messages (no PROMPT_TOK, MAXNEW=0,
   REPEATS=x, missing BUILD_DIR); **ab PASS path** end-to-end against the fake engine
   (scratch/port-poly-hip-gdn-scan/fake_engine.py, scratch/review/out-fake/): rc 0, probe needle read +
   `SAGUARO_GDN_HEAD YES` / `SAGUARO_GDN_PP YES` + the probe's own env carrying no arm switches (envlog
   head/pp null), arm envs head=1/pp=2 and head=1/pp=0 reaching the engine, exactly one fresh
   --session-dir per run under OUT, EXACTNESS "identical" both arms, SPEED "1000.0 vs 500.0 tok/s -
   +100.00%" (arithmetic checked); **ab FAIL path** (control file differs the off arm): **rc 2**,
   "first difference vs arm on rep 1 at token 0: 100 != 101" named; **REPEATS=2**: arms alternate
   on/off/on/off with 4 fresh session dirs, rc 0; the SAGUARO_GDN_CHUNKED warning fires from ENVS.
   (One invocation slip of mine, not the script's: a relative FAKE_ENVLOG resolves against the engine's
   INSTALL cwd - the fake's knob, not run.sh's contract.)

## The manager's GPU list (endorsed; unchanged from REPORT §5)

- **RX 9070 XT gfx1201 (HIP): APPLIES** - the only AMD class, feature on by default there. `build`
  (compile gate into a NEW dir), `test` (ctest -R ^hip_gdn_rec_head$ - the repo's bitwise gate, variant
  5 vs 0; EXACTNESS), `ab` (defaults probe + PP=2 vs PP=0: token identity, exit 2 on any difference;
  prompt tok/s on vs off). Grade against upstream scan 2x / +1.8% prompt (RX 5700 XT) and this tree's
  16K chunk-layer 25.4 -> 16.9 ms, 64K +2.9% (gfx1151), +0.8/+1.6/+1.8% at 4K/16K/32K (R9700). Use a
  long PROMPT_TOK (4K+; the script notes under 1024) and mind O1's PROBE_TIMEOUT.
- **T4 sm_75 / P40 sm_61 (CUDA): NOT APPLICABLE** - verified: the quad family is HIP-only
  (kernels.cu:1238-1979) and a CUDA build ignores the variant (kernels.cu:2712-2713). No row owed.
- **Mac Metal: NOT APPLICABLE** - PR 558 is HIP-only; gdn_prompt.metal is separate source.

## Boundary checks

- Diff scope: `git diff --name-only ec20e99..HEAD` = the REPORT + run.sh only. No engine code, no
  CHANGELOG/NOTICE/VERSION edit (nothing moved; the gfx12 armament predates 1.3.6's window and carried
  its own record), no serve/ change - the qfn_engine.py extractor is not owed.
- Generated-file rule: not engaged (serve/qfn_engine.py untouched).
- Locks/threads/interleaving: no engine code changed; the script runs engines strictly sequentially,
  the driver's single daemon reader thread feeds a queue.Queue (no nested lock acquisition), and stdout
  is written by one process at a time. No interleaving hazard.
- No paths outside the repo in the committed files (run.sh derives HERE/ROOT from its own location; the
  PYTHON default /opt/llm/saguaro/.venv/bin/python is the documented interpreter path with a python3
  fallback). No secrets: the committed files carry none (the synth fixture's placeholder "api_key"
  lives in an untracked scratch file outside the diff). The plan's off-worktree citations were not
  opened, as disclosed (REPORT §8).
- Commits: named-path only (ce37fc365 run.sh mode 644; d3c483ae7 REPORT force-added past the shared
  info/exclude that names REPORT-*.md - the house way, 6 sibling precedents verified); no
  Co-Authored-By/Claude-Session/Assisted-by lines; PLAN left uncommitted.
- This review: wrote REVIEW-RESULT.md only (plus untracked scratch/review/ artifacts); no code edited;
  no GPU use of any kind; relative paths only; one accidental in-worktree `cd` during the error-path
  sweep (no boundary crossed, corrected immediately).