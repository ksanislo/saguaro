# REVIEW-RESULT.md - p9-branch-decode-measure

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 44f97cb4954dfb861b45b3327f7fd1c4ab5464ca..HEAD` (4 files, 957 insertions: the REPORT, 7 lines
in engines/qfn/src/program/generate.cpp, tools/qfn/decode_branches.py, tools/test_decode_branches.py) against
PLAN-p9-branch-decode-measure.md and REPORT-p9-branch-decode-measure.md, per REVIEW-BRIEF.md.

## Checks I ran myself (CPU only; no GPU anything started)

- **HIP syntax check, the mandated command** (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" - the same clean baseline the report
  records. Ran it, did not defer it.
- **generate.cpp single-file syntax check** (scratch/check_generate_cpp.py, kept by the coder, re-run by me):
  the check tool's own qfn_command flags plus the strata target's two crossing include dirs
  (engines/qfn/CMakeLists.txt:1456 `../../src`, :1468 `../../runtime/conv/include` - both line refs verified):
  rc 0, no errors, with the 7-line change in.
- **CUDA build**: the plan names no CUDA build, so none was required of this review; nvcc is present here
  (/usr/local/cuda-13.1/bin/nvcc) but a full engine rebuild is not a plan item and the report's rebuild belongs
  to the manager's T4-pair / P40 boxes (the manager's GPU work, listed correctly in the report's last section).
  The diff is 7 lines of plain C++ (std::string + fprintf) and the single-file check above covers it.
- **The tool itself, end to end**: `python3 tools/qfn/decode_branches.py scratch/smoke.log scratch/smoke.trace
  --rows 1,2,4` prints the full merged table and reproduces every figure the report's smoke claim states:
  per-width walls 38.20 / 39.10 / 41.00 ms from the trace, MTP 11.26 % of the step, 1 park / 18.4 ms and
  1 restore / 210.5 ms against 9168 ms of decode, the stderr/stdout park twins (smoke.log lines 8 and 10)
  counted once. scratch/smoke.log carries the new engine header verbatim
  ("saguaro decode GPU stages per window width (ms):", line 4), so the real new line format parses.
- **Test module not run**: the plan names no test module, and my run rules allow running only test modules the
  plan names - so I did not execute tools/test_decode_branches.py. I read all 19 test methods instead: they
  really exercise the tool (stage mapping, by-T pooling and the ms/window fallback, draft share, park twins,
  PP/elastic, batch lines, trace recognition/parse/wall, merged run, empty log, main() + --json), and the
  report's "one assertion corrected during the first run" is a strengthening, not a weakening (the committed
  test pins both the pooled and the per-window values, tools/test_decode_branches.py:73-80). Running the tool
  itself (above) covers the execution gap.
- **Report claims spot-verified**: engines/qfn/src/sched/ is 839 lines with no chrono (wc -l + grep); the only
  nvtx3 user in the tree is src/core/glm_fast_path.cu (grep); SAGUARO_SIDE_MIXER defaults to 2 on sm_75 via
  SAGUARO_SM75_STACK and on P40 via the sm_61 table (docs/SETTINGS.md:2516, :2552) - so the report's ceiling
  arm naming SAGUARO_SIDE_MIXER=0 explicitly is right; the engine line refs the report and the tool rely on all
  check out (generate.cpp:20001-20002, 28801-28805, 30260, 30709-30712, 30756-30758; verify.cpp:1212, 3041-3071,
  3483-3486).

## Findings by severity

### Nits (none blocks the merge)

1. **Dead dmtp/dflash2 alternatives** - tools/qfn/decode_branches.py:59: RE_MTP matches
   `drafting \((\d+) rounds\)`, but the engine's dmtp/dflash2 lines print "(%lld rounds, GPU %.3f)"
   (generate.cpp:30842, :30845), so those two alternatives can never match - the lines are silently unparsed
   and the table notes "no MTP head figure". The serve-path ceiling runs take the draft figure from the
   decode-timing line, and the generate path's plain "mtp" line (generate.cpp:30850) does match, so the impact
   is confined to dmtp/dflash2 bench logs.
2. **Interleaved merged captures can drop a by-T block** - tools/qfn/decode_branches.py:140-159: a
   2>&1 capture taken while another thread writes stdout can interleave a line between a multi-line
   "per window width" header and its T lines; the pending_by_t flag then resets (line 159) and the block is
   skipped - gracefully, with the "no per-window-width windows in this log" note. Each block is one fprintf to
   stderr (generate.cpp:20002, 28803-28804), so a per-stream capture - the report's step-4 recommendation - or
   a quiet merged capture is safe; the report's "a merged 2>&1 capture works" holds only for the quiet case.
3. **Observation, pre-existing engine formatting, not this diff** - the by-rows values go through
   `.substr(0, 5)` (generate.cpp:19966), so a >= 1000 ms/window figure prints "1234." and fails the tool's
   RE_BY_ROWS_ITEM (decode_branches.py:54), silently dropping that item. Pathological for decode windows;
   degrades gracefully.

### Checked and correct (the brief's list)

- **Correctness of the C++ change**: the 7 insertions are two by-T prints, each immediately after the
  profile_report() it belongs to (generate.cpp:20001-20002 pipelined idle block; 28801-28805 serve
  decode-timing block). Both call sites hold `strata::core::Verifier&` (generate.cpp:18767, :11697), so
  profile_by_t_report()'s destructive clear (verify.cpp:3068-3069) acts on the live verifier - the same
  read-once semantics the adjacent profile_report() already has (verify.cpp:3122-3123). The by-T accumulators
  are separate from prof_sum_, so the two reports do not steal from each other; blocks pool exactly across a
  run (each window is counted by exactly one reader, and the tool's slots carry sum-of-ms*n plus window counts,
  decode_branches.py:149-153, 239-244, 317-324). Accumulation is bounded T 1..8 (verify.cpp:3483) matching the
  report loop (verify.cpp:3050) and the array size (verify.hpp:750).
- **Feature OFF byte-identical**: SAGUARO_VERIFY_PROFILE off (the default, verify.cpp:1212),
  profile_by_t_report() returns the empty string at verify.cpp:3042 before touching any state, both new sites
  print nothing, and the only addition is one no-op call per stage where a profile_report() call already ran.
  Zero cost off, as the plan requires. Site 2 additionally rides the existing SAGUARO_DECODE_TIMING gate
  (generate.cpp:28780).
- **Locks / threads / stdout**: no locks in the new path (profile_by_t_report takes none), the new calls run on
  the same threads as the profile_report() calls they follow (no nested acquire of any non-reentrant lock), and
  each new block is a single fprintf to stderr - one glibc FILE-lock acquisition, atomic against other stderr
  writers.
- **Generated file**: serve/qfn_engine.py is untouched by the diff (only the 4 files above changed), so the
  source-plus-generator rule is not engaged.
- **Tool vs engine formats**: every regex was checked against the engine's actual printf - decode timing
  (generate.cpp:28783), stage ms/window (verify.cpp:3116-3120), by-T (verify.cpp:3053-3065), by-rows
  (generate.cpp:19966-19967), batch summary (:19955-19957), batch MTP (:19972-19977), batch ms/window
  (:19985-19992), mtp (:30850), speculation (:30732-30735), window cost (:30752-30755), park (:13378-13381),
  sess_event=parked (:13364, :13367), elastic park/giveback (:24316, :24326), PP stage_ms (:13878-13882), and
  the SAGUARO_SPEC_TRACE line (:30710-30712 - "T accepted from_sfx round_ms probs...", matching
  RE_TRACE_LINE). The branch stage names match the profiler's tables in both name sets
  (verify.cpp:3043-3047 and :3103-3107): gates = ab+z+gate, indexer = q8+kv-idx + q+q-idx + scores+topk +
  kv-resolve, and the mixed "kv+idx append" is printed but never summed (decode_branches.py:43-45, 385-386).
- **Park twins counted once**: the conversation-cache stderr line wins over the sess_event stdout line, which
  wins over the elastic-idle line (decode_branches.py:410-415); verified on smoke.log, which carries both
  twins of one event.
- **No paths outside the repo, no secrets**: the tool reads only the files named on its command line and writes
  only the --json path (decode_branches.py:531-548); no hardcoded absolute paths, no credentials anywhere in
  the diff; the tests use tempfile only.
- **Plan deliverable quality**: the report's "what the manager must run" section is exact - per-box steps, the
  env (SAGUARO_VERIFY_PROFILE=1 SAGUARO_DECODE_TIMING=1 SAGUARO_SIDE_MIXER=0), the rows 1/2/4 arms, the
  pipelined T4 arm, the capture files and the decode_branches.py command, and the log lines per arm - and every
  figure source it names exists in the engine at the line it cites.

## Plan conformance

The plan is one paragraph with no numbered items; its seven requirements, each verified:

| # | Plan requirement | Status |
| --- | --- | --- |
| 1 | Write tools/qfn/decode_branches.py | done (5e4eaf701, 9a1347900; 553 lines; runs clean on the smoke inputs, reproduced above) |
| 2 | A short REPORT | done (f180ba77a; REPORT-p9-branch-decode-measure.md, claims spot-verified above) |
| 3 | Work from the engine's existing per-op timing - the by rows / window profile lines and any NVTX / step trace, found in generate.cpp and the P4 units | done (the tool parses by-rows, the ms/window and per-window-width profile lines and the SAGUARO_SPEC_TRACE step trace; the report documents that the P4 units in engines/qfn/src/sched/ carry no timing of their own - 839 lines, no chrono, verified - and that the QFN engine has no NVTX, the tree's only nvtx3 user being src/core/glm_fast_path.cu, verified) |
| 4 | Per decode window, which ops are independent (gate projections, attention indexer / block scores, the MTP head, the conversation-cache copies) and their share of the step, for 1 / 2 / 4 rows | done (the four branches mapped to the profiler's stages and the park / PP / draft lines; --rows defaults to 1,2,4; shares of GPU ms and of the step wall, per width - reproduced on the smoke inputs above) |
| 5 | Add the logging only where no such line exists yet, switch-gated, off by default, zero cost off | done (e9351f9d7; the per-window-width split was indeed absent from both serve paths - only the generate path's SAGUARO_SPEC_T_CYCLE block printed it; two new sites gated by SAGUARO_VERIFY_PROFILE, off by default, early return before any state change - byte-identical off, verified above) |
| 6 | Say exactly what the manager must run on a T4 pair and a P40 to fill the table (commands + which log lines) | done (the report's "What the manager must run" section: per-box steps, env, arms, captures, the tool command, the log lines per arm; the SAGUARO_SIDE_MIXER=0 requirement verified against docs/SETTINGS.md:2516/2552) |
| 7 | Commits on the local branch (the manager pushes) | done (e9351f9d7, 5e4eaf701, 9a1347900, f180ba77a on saguaro/q1-p9-branch-decode-measure; the push is the manager's job per REVIEW-BRIEF - not a finding) |

No required item is absent, and no test was weakened (the report's mid-development assertion correction is a
strengthening - tools/test_decode_branches.py:73-80 pins both pooled and per-window values).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; the diff is a new offline
tool plus one switch-gated log line - no product behaviour, kernel or numerics rule is engaged).

## GPU work left to the manager (confirmed correctly assigned by the report)

The report's last section is right that all of it needs the manager's cards: the engine rebuild on the T4 pair
and the P40 (CUDA: -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc), the six ceiling runs
(T4 pair rows 1/2/4 plus the pipelined arm; P40 rows 1/2/4) with SAGUARO_VERIFY_PROFILE=1
SAGUARO_DECODE_TIMING=1 SAGUARO_SIDE_MIXER=0, the optional production-state arms, and the decode_branches.py
passes over the captures. Nothing in this branch needs a GPU to review or to land.