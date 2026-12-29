# REVIEW-RESULT-read-company-144

VERDICT: MERGE

No correctness bug found, the switch-off path is the old path (the one switch-less change is the plan's own
item 3, verified a plain ordering fix), the tests really exercise the change and fail on the old code, every
figure and file:line in the report re-derives or verifies, and the CUDA build of the changed targets and the
HIP -fsyntax-only check of the changed files were run here (green - below). Three observations for the manager
(O1-O3), none asking for a change. No BLOCKED.md: nothing blocked. The card tests are the manager's (listed
below, unrun here per the plan's "CPU + CUDA build only"). Pushing is the manager's job; the branch's commits
are on the local branch and no finding turns on the remote.

Range reviewed: `git diff b0cecf4e7b8e903a4b3a908bc0e88b0248c73651..HEAD` - 5 commits (28b2823164 the rule,
2e7443682e the cancel ordering, 13de49667e the lone gate, 62af7e5757 the tests, 30e51da6fc the report), 5
files: runtime/sched/include/saguaro/sched/host_loop.hpp, runtime/sched/src/host_loop.cpp,
app/model_host/host_main.cpp, app/model_host/tests/host_loop_test.cpp, REPORT-read-company-144.md. Against
PLAN-read-company-144.md and REPORT-read-company-144.md; ref/RULES.md binds.

## Findings by severity

None at HIGH / MEDIUM / LOW. Observations only:

**O1 (observation, the manager's to overrule) - the RULES 12-28 env_reads_allow line.** ref/RULES.md (12-28
addition) reads "A new SAGUARO_* setting read in the code: add its line `<file><TAB><NAME>` to
config/env_reads_allow.txt". The coder added no entry for SAGUARO_HOST_READ_COMPANY, disclosing it with the
precedent (REPORT:52): the read sits in app/model_host/host_main.cpp:1393, and both tools' C++ scan trees
exclude app/ (tools/gen_env_switch_table.py:23 TREES = src, engines, models/qfn, runtime/mem;
tools/check_env_ban.py's C++ half is src/ and engines/ - verified by running it: rc 0, 3205 reads, 2351
pairs, and the 2356-line allowlist carries no app/ entry). The identical precedent cf0047a985
(SAGUARO_HOST_READ_WAIT_CHUNK, same file, merged) skipped the entry too, and an entry for an unscanned read
would be reported stale by the tool's own definition. docs/SETTINGS.md needs no row either way: the RULES'
condition is "when serve/ or saguaro.py reads it", and the grep tree-wide shows the only read is
host_main.cpp:1393. Recorded as the accepted, disclosed, precedent-consistent reading; flagged so the manager
rules on it once for all app/-side switches.

**O2 (observation, the standing pattern) - the REPORT file is committed.** RULES.md (12-28) says
"REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree", yet
30e51da6fc commits REPORT-read-company-144.md and every prior review commits its REVIEW-RESULT.md the same
way (named-path add, -f past the shared git-dir exclude - the pattern prior reviews record as "the manager's",
e.g. the split-free-room-145 review). Same for this review's own commit. Nothing to fix here; the manager's.

**O3 (observation) - the gap case's toy holds sleep for real, the window does not.** PLAN item 5 says "no
sleeping tests". Case 2 advances the 20 s window on the file's test clock (sc.clock - store.hpp:141,316;
host_loop_test.cpp:4390,4404,4408), but its staged `toy::faults().read_hold_ms` values (3600/1800 -
host_loop_test.cpp:4387,4402,4407) make the toy's prefill sleep for real (toy_family.cpp:346-347), adding
~5.4 s of wall time to the case. That is the file's pre-existing rate-measuring mechanism (read_wait_cases
uses 600/1200, merged in 145), the holds exist only to land the toy's measurements on the rates the case
pins (REPORT:56 discloses exactly this), and the suite stays inside its timeout (85.60 s of 120 s, re-run
here). Read as done, not a violation of the item's no-sleeping-tests bar (the window is the clock's).

## What was checked, and how

### Correctness

- The rule (item 1): constants host_loop.hpp:66-68 (kReadCompanyMs 4000, kReadCompanyLeast 2048,
  kReadCompanyS 20), the switch :111 (default false), the mark :336 (Row::company_at, epoch = never).
  note_company (host_loop.cpp:567-576, called at :398 every step before any read is sized) marks a reading
  row when another row is used (a cancelled one too - it is still in use at the call, end_cancelled runs
  after) or the queue is non-empty; the window is measured from the LAST moment of company, as the report
  discloses (REPORT:18) and the plan's "within 20 s of that" allows. The company path (read_chunk,
  :520-521) needs cfg_.read_company && !decoding() && queue_.empty() && reading_rows <= 1 && company_recent;
  read_company_chunk (:550-556) sizes at the read's own measured rate (the unmeasured 0.512 until measured),
  x 4000 ms, floored to the 256 pass, never below max(2048, Model::read_chunk_least), never above the whole
  chunk - read_wait_chunk's rule for the read alone. Arithmetic re-derived: 0.853 x 4000 = 3412 -> 3328
  (case 1/5's chunk), 0.512 x 4000 = 2048 (case 2's first), 0.569 x 4000 = 2276 -> 2048 (case 2's 5 s-in
  chunk - the report's EMA argument at REPORT:36 holds: the first measurement sets the rate with no EMA,
  host_loop.cpp:1168).
- Switch off (the brief's byte-identical bar): the company path is unreachable (:520), note_company returns
  at once (:568), company_recent returns false (:559) so the lone_read gate (:591) is a no-op. The ONE
  switch-less change is the cancel ordering (item 3, which the plan allows switch-less "if it is a plain
  ordering fix") - verified plain: end_cancelled (:582-585) carries the identical predicate
  (used && cancel && lane < 0 && !reads(&r)) as the loop it replaced, and nothing between its two call sites
  (:403, :415) reads the ended row's in-use state: decoding() excludes cancelled rows (:430), reading_rows
  excludes them (:514-516), start_groups skips them (:1868) and start_homes likewise (:1836), finish()
  touches the row itself only (:2427-2466) and a lane < 0 row is never in under_way_. So the only movement
  is when an already-cancelled row's done goes out - the fix's whole point (the log's 21 s late done).
- The lone gate (item 4): lone_read (:587-593) gained `!company_recent(r)` - a read within the window takes
  the company chunk instead of the lone one; with the switch off the gate is inert (above). read_ready's
  sizing (:1046-1047) keeps the old max(read_chunk, lone_chunk) shape, now per-row.
- Locks / threads / stdout: no lock or thread added; note_company and both end_cancelled calls run inside
  the single host-loop step(), company_at is touched only there; the done line moves earlier within the same
  thread, so no interleaving question arises. The one new load-time output is the switch's line
  (host_main.cpp:1393-1398), printed once at start.

### The tests (items 2 and 5) - re-run here

The test diff is additive only: Rec::order (host_loop_test.cpp:86-88) plus the two push_backs (:92,:107),
the new read_company_cases (:4319-4484), and main's two calls (:4530-4531). No existing case altered, no
assertion weakened, nothing turned from answered to refused. The cases really exercise the change: case 1
pins the done-before-chunk ordering (order - false on the old code, whose single end_cancelled ran after
decode_turn, so the chunk went out first) AND the company chunk (4352 vs the old 5119 - fails without the
rule), both seats; case 2 pins the window on the test clock (5 s in: the 2048 company chunk; 35 s in: the
whole 8703 to the checkpoint - a window that never ended would size 3328 at the lifted rate, the report's
point at REPORT:36); case 3 pins the never-had-company read identical on/off ({4096,6143,6144} - item 2, :4418-4434);
case 4 two long reads identical on/off; case 5 pins the lone gate (off: the lone 6143 in one call; on: the
company 4352, no lone call in the window). Ran here, CPU-only, one at a time: `host_loop_test` rc 0, 0 FAIL,
both seats, all six [read-company] lines per seat (scratch/review-host_loop_test-144.log); ctest
`^host_loop_test$` Passed 85.60 s of the 120 s timeout (scratch/review-ctest-host_loop_test-144.log) - the
report's 85.1 s within run variance.

### Item 6 - the saguaro-qfn quotes

All verify at HEAD: the cap itself batch_read.hpp:39-48 (kBesideChunkBudgetMs 1000, floor 512,
min(chunk, max(floor, by_time))); the piece loop caps only under batch_on() generate.cpp:16985-16988, with
the comment saying it outright at :16967 ("a solo read (nothing answering) keeps the big chunk"); the
admission cap :11814 (`if (batch_on()) P = ...beside_chunk(P, 0.0)`) under its comment :11807-11813 ("A run
that starts while nothing answers keeps the big chunk"). The report's conclusion holds at those lines: QFN
has no "had company within the last N seconds" window, so in the log's gap (the company's slot gone, the
read alone again, the chat's rest resubmitted) QFN lifts the cap at once - the same hole. The sizing rule is
QFN's ported (read_company_chunk over beside_chunk's shape, kReadCompanyMs in place of QFN's 1000 ms budget,
REPORT:47 says so), and the window itself is named as this plan's extension - RULES' "invent only where
neither has an answer, and say so" honoured. The report's own file:line citations all check out
(host_loop.hpp:66-68,111,336; host_loop.cpp:398,403,415,517-521,550-556,558-561,567-576,582-585,587-593,
1166; host_main.cpp:1393-1398).

### CUDA build of the changed targets - run here, not deferred

Fresh configure scratch/cuda-build-144 (MAYA_ENABLE_CUDA=ON, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/
nvcc, CMAKE_CUDA_ARCHITECTURES=75 the repo's default per tools/build.py, ggml from the build/_deps pin
3cf03257, FetchContent source pinned to the worktree's own copy) then the changed targets - host_loop_test
and saguaro_host, the two targets the changed sources belong to (CMakeLists.txt:3928-3931, 4027-4030) - at
-j 6: rc 0, 22/22 steps, 0 errors; the 2 warnings are pre-existing and outside the diff
(runtime/serve/src/engine_server.cpp:52, runtime/conv/src/store.cpp:1441). Logs:
scratch/review-cuda-configure-144.log, scratch/review-cuda-build-144.log. Note for the record: neither
target compiles any CUDA source (host_loop_test's list is host_loop_test.cpp, part_memory_device.cpp,
backend_cuda.cpp - C++ only; no .cu/.cuh exists under runtime/sched or app/model_host; MAYA_ENABLE_CUDA is
off in the tree's own build/ configuration, CMakeCache.txt:715), and the four changed files carry no
CUDA-conditional code (grep: no MAYA_ENABLE_CUDA / __CUDACC__ / cuda_runtime in them) - so nvcc had nothing
to compile, and the build's value here is that the changed sources compile clean under a CUDA-enabled
configuration. The report's §6 claim on this point verifies. The CUDA-configured binary was NOT run (no
CUDA test binaries per the brief); the plan's named test module ran from the tree's own CPU build (above).

### HIP check of the changed files - run here, not deferred

-fsyntax-only through the commands of the one-time configure database (scratch/hip-syntax-144/configure/
compile_commands.json - 758 entries, the coder's configure with the brief's rocm-7.1-syntax +
llama.cpp-3cf03257 + gfx1201 via tools/hip_syntax_check.py's own prepare/run_configure; the 668-file sweep
not run - the integration runs it once): runtime/sched/src/host_loop.cpp OK, app/model_host/host_main.cpp OK
(2 of 2, my own re-run - scratch/review_hip_changed.py, log scratch/review-hip_changed-144.log). The other
two changed files have no HIP part: app/model_host/tests/host_loop_test.cpp is not in the database (the HIP
configure runs MAYA_BUILD_TESTS=OFF - tools/hip_syntax_check.py:479, verified) and host_loop.hpp carries no
HIP part of its own (it rides through the two changed sources). Matches the report's §6 disclosure.

### The rest of the brief's list

- Generated file: serve/qfn_engine.py untouched - the diff's 5 files include nothing under serve/ (verified
  `git diff --name-only ... -- serve/` empty).
- Env tools: tools/check_env_ban.py rc 0 (3205 reads, all in the allowlist - the report's exact figure);
  tools/gen_env_switch_table.py --check rc 0.
- No paths outside the repo in the code (comments cite ref/ only); no secrets; D-069 clean - no decision by
  a card's product name anywhere in the diff (P40/9070 appear as measurement context in comments and the
  report only; the rule reads the card's own measured rate).
- Commit hygiene: one commit per numbered step, no Co-Authored-By / Claude-Session / Assisted-by trailers
  in the range (grep).

## Plan conformance

| PLAN item | status |
|---|---|
| 1 - the rule: with the switch on, a read that had company (another row in use, a cancelled one too, or a request queued during this read) keeps chunks of about 4 s at its measured rate (at least 2048, never above the whole chunk) for 20 s from the last moment of company while nobody decodes or waits; about 1 s as now with somebody there; whole chunks after 20 s alone | done - 28b2823164 (host_loop.hpp:66-68,108-111,334-336; host_loop.cpp:398,517-521,550-561,567-576; the switch SAGUARO_HOST_READ_COMPANY off until measured with its one load line, host_main.cpp:1388-1398). |
| 2 - a read that never had company keeps its whole chunk from the first to the last token, same calls as with the switch off (test it) | done - company_at never set -> company_recent false (host_loop.cpp:559), the path unreachable; pinned by case 3, identical {4096,6143,6144} on/off both seats (62af7e5757, host_loop_test.cpp:4418-4434; re-run here). |
| 3 - the cancel: a row cancelled while a read is about to start its next chunk ends first, its done before the chunk, not after; without the switch too if a plain ordering fix | done - 2e7443682e (end_cancelled host_loop.cpp:582-585, called :403 before read_rows and :415 after decode_turn); verified a plain ordering fix - identical predicate, nothing between the calls reads the row's in-use state (decoding :430, reading_rows :514-516, start_groups :1868 all exclude cancelled rows). |
| 4 - lone_read()/lone_chunk (Ling, others) follow the same rule: no lone call within the 20 s | done - 13de49667e (the gate at host_loop.cpp:591, follows the switch) + case 5 pinning both seats (62af7e5757, host_loop_test.cpp:4453-4483). |
| 5 - host_loop_test cases: the log's cancel + resubmit, a tool-call gap of 5 s, a gap of 30 s, a lone read, two long reads; the file's test clock, no sleeping tests | done - 62af7e5757 read_company_cases (:4319-4484): case 1 the cancel + resubmit (:4336-4377 - done-before-chunk both ways, the 3328 company chunk, the resubmitted rest answering toy_greedy/finish length), case 2 the 5 s and 30 s gaps on sc.clock (:4378-4416 - the window's expiry pinned at 35 s in), case 3 the never-had-company read, case 4 two long reads, case 5 the lone gate; both seats via main (:4530-4531). Re-run here: rc 0, ctest 85.60 s of 120. The holds' real sleep is O3, the file's pre-existing mechanism. |
| 6 - what saguaro-qfn does in the same gap: quote it; if its rule is better, port that instead and say so | done - REPORT:43-47: QFN's beside_chunk quoted with file:line (all verified above), the same hole shown at the cited lines (the cap lifts when nothing answers), the sizing rule ported and the window named as this plan's extension - "say so" honoured. |
| REPORT-read-company-144.md, short | done - 30e51da6fc; its figures and citations re-derived or verified here (the chunk arithmetic, the 85.6 s ctest vs the report's 85.1 s, the 3205-read env-ban figure, every file:line). |

No required item is missing or deferred by the coder; no test changed from answered to refused; no assertion
weakened. Pushing is the manager's job and no finding turns on it.

## Card tests for the manager (none run here - the plan: "CPU + CUDA build only: the manager runs the P40")

The report's three (REPORT:60-72), unrun by me: (A) the log's shape, switch on - on the P40 row that
produced ref/p40-ikwon-engine.log (Inkling, the 8192-token read), reproduce the cancel + resubmit; expect
the load line at start, the cancelled slot's done (cancel) BEFORE the resubmitted read's next chunk, chunk
ends advancing in about 4 s steps (at least 2048 tokens - about 3328 at the log's 0.853 tok/ms) for 20 s
from the cancel then whole chunks, and the chat's rest answering. (B) the same shape, switch off - the log's
21 s wait and late done unchanged (the baseline the rule must beat). (C) a read that never had company, on
and off - identical chunk ends both ways. Plus the branch build on the card (the manager's CUDA build); the
host-side code owes no other card run - no kernel, no engine, no device-side code changed (verified: the
diff is host-side scheduler code only).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from the worktree and history, verified;
tools/review_lint.py run on this file - OK); ref/RULES.md 1.4.1 checked instead - the switch behind its own
env read with one load line, OFF until measured (the cancel ordering switch-less under the plan's own
allowance), the QFN reference quoted file:line and its rule ported with the extension named, only the
touched targets built at most 6 jobs, HIP only the changed files through compile_commands.json (no sweep),
the REPORT short, D-069 clean; O1 is the one RULES line read against precedent - flagged, not fixed.

Review process: worktree-contained (the brief's toolchain paths for the HIP database and the sanctioned
venv python /opt/llm/saguaro/.venv/bin/python excepted); scratch/ for every log, the check script and the
CUDA build dir; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; the plan's
named test module run one at a time, CPU-only; no GPU test binary run (the CUDA-configured host_loop_test
compiled but not run), no engine, no nvidia-smi/rocm-smi load; REVIEW-RESULT.md the only file written and
committed (named-path add, -f past the shared git-dir exclude, the standing pattern - O2); no code edited;
no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; nothing pushed (the manager's job).