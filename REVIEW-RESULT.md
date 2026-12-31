# REVIEW-RESULT: first-word-rank-145

MERGE-WITH-NITS

The diff (`22c62c1410c18a05c8870fc9107b3c5944ec1595..HEAD`, the five step commits 1b250067e6 / ef998d1ddf /
66181e853b / 2857d529f4 / 6d4e4b117e plus the report 5facdc541e, 5 files +435/-12) read against
PLAN-first-word-rank-145.md and REPORT-first-word-rank-145.md and re-run here CPU-only with no GPU of any kind:
no correctness bug found. The switch `SAGUARO_HOST_RANK_READS` (app/model_host/host_main.cpp:1413,
`HostConfig::rank_reads`, host_loop.hpp:118) is off by default with one load-time log line (host_main.cpp:1415-1418),
per RULES.md's "every change behind its own switch, OFF until measured".

Feature-OFF byte-identical: every new path is gated on `cfg_.rank_reads` - the pause log (note_rank_pauses,
host_loop.cpp:827), the rank key (host_loop.cpp:504-505, both new tuple fields 0 when `ranked` is false, and
`ranks_differ` itself returns false off, :775), the lone-path bypass (:518) and its top-rank pick (:527-528),
the group gate (:546), the per-row and group pause skips (:556, :1357), the second piece (:573), the by-time
piece (read_chunk :613). With the switch off the sort key reduces term for term to the base's (the two leading
0-fields compare equal) and no other statement runs. `ranked` is additionally false while all ranks are equal,
so the rank rules fire only when ranks differ; the equal-rank test pins reads and tokens identical on vs off.

Correctness trace: aging is one place (`aged_rank` host_loop.cpp:758-763, `effective_rank` now calls it, :753),
lift capped at 3 so an aged 2 reaches 5 and never overtakes an 8 (D-018: rank 0 never ages, kept). The pause
(rank_paused :805-811) stops a lower read only when a strictly higher rank waits or reads (:792-802, a decoding
answer is not a read, an opening row has no read), never while the row is starved - the starvation guard is
`starved()` (:584, one piece at least every read_starve_s from t_read), so never two pauses in a row without
progress (plan step 2). State is kept: the skip is a `continue` before the read call, nothing is re-read; the
test checks each slot's read positions strictly grow and both answers equal the unpaused toy expectation.
The second piece (:573-582) is guarded to the sole top reader (no queued request and no other reading row at
its rank or above, :814-824), at most one extra, and only when no piece is under way (`reading_.empty()`) -
a lower answer slows by at most a by-time piece beside a decode, never stops (the report's ~2 s bound, REPORT:22-25).
The by-time piece reuses read_wait_chunk's existing rule (:632-640) and needs a strictly higher rank, so it
cannot fire with all ranks equal (plan step 3's exactness). Step 5's group (:546) and lone-aside (:518) take the
four high reads in shared calls; the test pins 5 calls of 4 parts vs 20 single calls with every answer right.
Locks: no lock is taken or nested by any new code (the loop is single-threaded, one owner); threads and stdout:
the new pause line goes to stderr through the same fprintf pattern as the existing host lines, one per pause
begin/end pair (note_rank_pauses :826-841, marked when the next piece is skipped, logged at the end - chat slot,
seconds, token position). Generated files: serve/qfn_engine.py untouched. Tests: additive only - the one changed
existing line is Rig::submit's new `rank` parameter defaulting to 5, which equals Submit's own default
(host_loop.hpp:202), so no existing test's behaviour changes; no assertion weakened, no test turned from
answered to refused. No paths outside the repo, no secrets. D-069 clean: no decision anywhere in the diff reads
a card's product name (the P40/T4 mentions are measurement references in comments and the report). QFN reference
quoted per RULES.md (SAGUARO_READ_YIELD_STARVE_S and the starved-first feed, generate.cpp:9512/9524/12362;
br_feed's shared feed, :12265) - the port is disclosed, not invented.

## Findings

No HIGH or MEDIUM findings. Four nits, none blocking:

- N1 (report wording vs the equal-rank claim): REPORT:7-8 says "Every rule is on only while ranks differ; with
  all ranks equal the reads and the order of tokens are exactly as today". The step-5 group path (host_loop.cpp:546)
  and the lone-path bypass (:518) are gated on `cfg_.rank_reads` alone, not on ranks differing - with the switch
  on and all ranks equal, a reads_together>1 family gets shared read calls (the step-5 test itself demonstrates
  it: four equal rank-8 reads, 20 single calls off vs 5 shared on). Tokens are identical in both runs (the test
  pins every answer against the toy expectation in both passes) and only the read-call structure changes, and
  the gating must be switch-only or the feature's own main case (four same-rank voice questions, where
  ranks_differ is false) would never group - so the design is right, but the report's sentence overstates and
  the equal-rank pin test (default toy family, reads_together 1, host_loop_test.cpp:5152-5175) does not cover
  the group path for reads_together>1 families.
- N2: the pause-end log (host_loop.cpp:836-839) says "it goes on" also when the pause ended because the row was
  cancelled or finished rather than resumed; the plan asks for "which chat, how long", both present.
- N3: the second piece's time is added to model_ms only (:578), while decode_due_ms_ (:565) keeps the first
  piece's share - a small decode-credit undercount when the two-in-a-row rule fires, no behaviour effect.
- N4: the plan's "a log line per pause" is implemented and visible in the test output (scratch/review-test-run.log
  23397+), but no test asserts the line itself.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Rank orders the reads: highest effective rank first, then today's order; aging's lift <= 3, an aged 2 never overtakes an 8 | done - 1b250067e6 (host_loop.cpp:496-505 key, aged_rank :758-763, test :5081-5110) |
| 2 | Lower reads pause at the next piece while a higher waits/runs, state kept, on after its first token; one piece at least every read_starve_s, never two pauses without progress | done - ef998d1ddf (rank_paused :805-811, skip :556/:1357, starvation via starved() :584, tests :5111-5149) |
| 3 | By-time piece while a higher waits, also with nobody decoding; on only while ranks differ; equal ranks exactly as today, tested | done - 66181e853b (read_chunk :613, test pins 768-not-1024 :5176-5211, equal-rank pin :5152-5175) |
| 4 | Report the decode-step cost between the higher read's pieces (16 rows a step); up to 2 pieces in a row while the only high one; lower answers never stop > ~2 s | done - 2857d529f4 (sole_top_reader :814-824, second piece :573-582, cost REPORT:39-41, test :5212-5243) |
| 5 | Four high reads at once read together where the family can (reads_together), not one after the other | done - 6d4e4b117e (:518 lone aside, :546 group gate, test pins 5 shared calls of 4 parts :5244-5272) |
| 6 | Investigate and write down with the lines what the loop does with a stopped request's state when its row is given away (must not land in RAM with room on the card) | done - REPORT:43-50; lines verified here: finish host_loop.cpp:2657 (settle, idle, dirty :2664-2667, row released :2672), idle_give_s=0 default host_loop.hpp:129, rest_idle guard :2571/:2574 and call site :429, pause_newest :1156 with park only where there is RAM :1175, resume :1190, give_idle :2618/:2625 |
| - | Tests in host_loop_test.cpp: order, pause, starvation, equal ranks unchanged, tokens identical to the unpaused run | done - rank_read_cases (host_loop_test.cpp:5081), both seats, run green here (below) |
| - | A log line per pause (which chat, how long) | done - note_rank_pauses :826-841 (N2, N4 above) |
| - | Settings only if really needed | done - one env switch, off by default, load-time line (host_main.cpp:1413-1418); check_env_ban rc 0 (the C++ lint covers src/ and engines/ only, so the host_main.cpp read is out of its scope - the same pattern as the existing SAGUARO_HOST_READ_COMPANY switch, which is likewise not in the allowlist) |
| - | REPORT max 60 lines with the longest possible wait for a high request, by case | done - REPORT 55 lines, :30-41 |

Nothing missing or deferred; no test changed from answered to refused; no assertion weakened.

## CUDA / HIP / CPU builds

No CUDA or HIP file in the diff (5 files: app/model_host/host_main.cpp, runtime/sched/src/host_loop.cpp,
runtime/sched/include/saguaro/sched/host_loop.hpp, app/model_host/tests/host_loop_test.cpp, the report). The
changed files carry no HIP part - plain C++ compiled as CXX even in a GPU build - so no HIP syntax check is
owed, stated not deferred. The changed targets are CPU: host_loop.cpp and host_main.cpp belong to saguaro_host,
a CPU static library (CMakeLists.txt:4032-4038), and host_loop_test links maya_gpu_fake (CMakeLists.txt:4138-4141);
the only CUDA source in the neighbourhood (engines/qfn/src/kernels/cuda/sampler.cu, the HIP-language override at
CMakeLists.txt:4053) is untouched, and no .cu target includes the changed files. The CPU build of the touched
targets (saguaro_host, host_loop_test) is up to date in scratch/build (binary newer than every changed source)
and was re-confirmed with `cmake --build scratch/build --target host_loop_test -j 6` (all targets built, rc 0).

## Test re-run (the plan's modules, one at a time, CPU only)

- host_loop_test (app/model_host/tests/host_loop_test.cpp): rc 0, zero CHECK failures, log scratch/review-test-run.log.
  Both seats (host and device seat over gpu::fake). The rank-read pins all hold in the output: order - the
  rank-8 read's first call at 0, the lower's at 8 (on) vs 0/1 (off) (:23399); pause - the lower read's pieces
  all after the higher one's first token, nothing read twice (:23405); equal ranks - reads and tokens exactly
  as today (:23418); by-time guard piece - 1024 1792 2047 2048 vs the whole 1024 2047 2048 (:23426); two in a
  row - first word in 9 steps vs 12 (:23435); four together - 5 shared calls of 4 parts vs 20 single calls
  (:23444). The pause log lines appear (:23397, :23408-23411). The report's one-seen flake
  (read_join_fault_cases, host_loop_test.cpp:4480) is untouched code (the test diff adds the rank parameter and
  the new cases only) and this full run was clean.

## GPU tests owed to the manager (none run here - no GPU of any kind touched)

The plan names no card test (the manager measures). For the record, the measurements the plan's goal owes:
1. 4 x T4 with Qwen4, `SAGUARO_HOST_RANK_READS=1`: the goal scenario - 16 agents at rank 2 writing long answers
   plus one long prompt reading, then a short question at rank 8: first word under 2 s.
2. The same scenario with the switch off (the 1.4.4 baseline: one voice question alone 1.5-2.2 s, four at once
   ~10 s) for the comparison.
3. Four voice questions at once at rank 8: the together-read path's first-word time on a card.
4. The standing integration runs (full builds, the 668-file HIP sweep, full ctest) as always.

No BLOCKED.md: every step this review owes was doable here and was done.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified; ref/SPEC-saguaro.md absent);
ref/RULES.md 1.4.1 + the 12-28 addition and the brief's D-069 checked instead; ARCH 7 / D-018 (the aging rule
the code cites, host_loop.cpp:751) checked in the diff. review_lint OK on this file.

REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared git-dir exclude,
the standing pattern per RULES.md's paper rule and the branch's precedent, the manager's merge drops it); no
code edited; scratch/ for the test log; relative paths only; no cd out, no git stash, no pkill -f or pgrep -f;
no sub-agents; the plan's test module run one at a time; no GPU test binary, no engine, no nvidia-smi/rocm-smi
load; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A; nothing pushed (the manager's job).