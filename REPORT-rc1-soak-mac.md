# REPORT-rc1-soak-mac - the rc1 soak over mac's production log: the tool, its mac-format fix, and the run left to the manager

Task: PLAN-rc1-soak-mac.md - run tools/soak_report.py (from saguaro/q1-rc1-soak-tool) over mac's production Qwen4 log
(the IQ3_XXS config's .log of ~/llm/saguaro/, rc1 deployed 2026-12-10 ~11:34 PST Mac clock) with --baseline-hours 24,
and report anything worse than 1.3.5 (exits, stalls, faults, error-ended answers, slower decode/reads). Base: this
worktree at 015264caea; branch saguaro/q1-rc1-soak-mac.

## 1. What changed, and the files

Two commits, three files touched, nothing else (serve/qfn_engine.py untouched - the generated-file rule was never
engaged; no engine, no GPU, nothing outside the worktree read, listed or written):

- **d9ca92cb21** - tools/soak_report.py and tools/test_soak_report.py brought in byte-for-byte from
  saguaro/q1-rc1-soak-tool (the tool task's branch; `git diff` against it is empty), the way the sibling
  saguaro/q1-rc1-soak-mortar branch took them. The 22-test module re-run green here.
- **a518133783** - tools/soak_report.py + tools/test_soak_report.py: the tool reads the **serial (single-GPU) batch
  shape** too - mac's log format the tool could not read (section 3). 5 new tests; 27 OK.

The PLAN file is left uncommitted, per the plan's rule.

## 2. The log, and why the live run is the manager's

The plan names the log at ~/llm/saguaro/ - outside this worktree. The run rules refuse any path outside the worktree
(no /tmp, no /opt/llm, no other /data/llm folders; opencode.json's `external_directory` denies every path but this
worktree and the shared .git), and the worktree and its git history carry no copy of mac's log (searched: the tree,
every branch, every file added since 11-20 - the only production logs in git are mangonel's fixtures,
serve/fixtures/mangonel-p124q-refusals.txt and serve/fixtures/qwen4-batch-reads-20261205.txt). This is the same wall
the tool task hit and the same way out it set (REPORT-rc1-soak-tool.md: "this worktree never reads a path outside
itself and the live log is such a path"): the worktree prepares the tool, verifies its format handling against
mac's log shape reconstructed from the code that writes it, and the live run is the manager's. Production was
touched not at all - nothing restarted, no request sent, no GPU - as the plan requires.

**The exact command for the live run** (from a checkout of this branch, anywhere the log is readable; stdlib only,
read-only over the log - opened, never written):

    python3 tools/soak_report.py "<~/llm/saguaro/'s IQ3_XXS config .log>" --since "2026-12-10 11:34" --baseline-hours 24

- The deploy window runs from 11:34 Mac clock to the log's last stamp; the baseline is the 24 h before it. The
  stamps and --since are both the install's local time and the tool parses and renders them in the machine's local
  zone, so the windows read correctly wherever the tool runs (the stamp strings round-trip unchanged); December has
  no mac DST transition to worry about.
- If a knob moved inside the baseline window (mangonel's 12-10 run moved SAGUARO_PIPED_MTP_MAX 4->8 mid-baseline and
  needed --baseline-split "2026-12-10 09:10"), add --baseline-split "<time>" per change and it reads as its own
  window. Nothing in this worktree says mac moved a knob in its baseline.
- The deploy window is short (hours so far) against the 24 h baseline: read the per-hour rates beside the counts,
  which is what the report prints.

## 3. The format check, and the fix the plan asked for

"Read-only on production ... If the tool fails on this log's format, fix the tool (with tests) and say so." The
tool failed on mac's format - established from the code, not from the log:

- Mac runs Qwen4-35B-A3B UD-IQ3_XXS on QFN's Metal engine - the same engines/qfn program: the Metal build compiles
  the same generate.cpp (engines/qfn/metal/CMakeLists.txt:131, `add_executable(strata ${S}/program/generate.cpp)`,
  output name saguaro-qfn), behind the same serve/server.py and the same StampedLog stamps (serve/logctx.py). So
  mac's log lines are the emitters in this tree's code.
- **The batch shape differs on mac.** The engine's batch has two paths: the pipelined groups (the layer-split
  installs) and the serial windows. The pipelined path needs `o.batch > 0 && o.batch_groups > 1 && n_pipe > 1`
  (generate.cpp:17464-17465), and `n_pipe = stages.size() + 1` - stages exist only for a multi-GPU layer split
  (generate.cpp:5344-5345, `multi_gpu && split_devs`). A Mac has one Metal GPU: n_pipe is 1, `piped` is false
  whatever --batch-groups says, and the main loop drives `batch_step()` (generate.cpp:22611,
  `piped ? pump(true) : batch_step()`). On drain batch_step() writes the **serial** pair:
  - "saguaro batch: N windows, avg R rows, ... X rows/s over T ms of wall time (admissions included)"
    (generate.cpp:17438), and
  - "saguaro batch: MTP proposals accepted A of P (X%)" - no "(pipelined)" tag (generate.cpp:17455, with
    --batch-mtp on; batch-slot MTP is opt-in, docs/SETTINGS.md's SAGUARO_BATCH_MTP row).
- The tool's BATCH_RE/MTP_RE matched only the pipelined pair ("saguaro batch (pipelined, G groups of S): ..." /
  "saguaro batch (pipelined): MTP proposals accepted ...", generate.cpp:18419/:18424 - what mangonel's 4x T4
  layer split writes). Over mac's log the report would have read "batch summaries: none" and "MTP drafts accepted:
  n/a" on an install whose batch slots decode every day - a false negative in exactly the figures the soak reading
  wants (is the batch still running, is MTP still being accepted after rc1).

**The fix** (a518133783): BATCH_SERIAL_RE + MTP_SERIAL_RE beside the pipelined pair, wired into parse() as else-ifs
(the two shapes are mutually exclusive - "saguaro batch (" vs "saguaro batch:" - and pinned both ways by tests).
The serial line's steps are its windows, its rows its windows x its average, its ms the wall time; the MTP line's
accepted/proposed are taken as they are. The docstring's batch bullet names both shapes. The report's "group-steps"
label now also covers the serial windows (the figure is right, the word is the pipelined path's - disclosed, open
question 6).

The shapes the tool already reads were each re-checked against their emitter and match mac's log: the start
("session is up", generate.cpp:8913), the answer summaries ("[saguaro] done: ...", serve/server.py:8295), the death
lines ("the engine had stopped (exit code N) ...", serve/server.py:4472; "killed by signal N (...)", engine_exit_words,
serve/server.py:1722 - on mac, signal 9 is the memory-pressure killer), the watchdog stall ("no progress for N s ...",
generate.cpp:14919), the batch stall ("batch: stall N ms: <step>", generate.cpp:544, and its start-up line correctly
not counted), the solo prompt read (generate.cpp:28044), the batch admission (generate.cpp:15413, only with
SAGUARO_SLOT_ADMIT), the conversation reuse (generate.cpp:12574), the expert cache (generate.cpp:28076), and the
fault scan (the plan's own words: error|fatal|illegal|abort|out of memory|non-finite|refus).

## 4. Tests run, and their results

One module, run one at a time, CPU only - no server, no GPU, no engine build, no nvidia-smi (TMPDIR=scratch/tmp):

    TMPDIR=scratch/tmp python3 -m unittest tools.test_soak_report

- **27 tests OK** (the tool task's 22, re-run green on the brought-in files, plus SerialBatchTest's 5: the serial
  parse figures - 123 windows x 2.00 avg = 246 rows over 2700 ms; the stall detector's start-up line and a slot
  admission not counted as batch summaries; both regex pairs refusing the other's shape; the figures reaching the
  report's lines).
- The tool was also smoke-run end to end over a **synthetic** mac-shape fixture (scratch/mac-soak-fixture.log -
  machine-local, gitignored, NOT mac's production log: every line shape section 3 names, in mac's published numbers
  from docs/METAL.md), with the plan's flags:

      python3 tools/soak_report.py scratch/mac-soak-fixture.log --since "2026-12-10 11:34" --baseline-hours 24

  which prints (the fixture's own figures - not findings about mac):

      soak report
        log span: 2026-12-09 11:50:00 -> 2026-12-10 14:10:00 (26.3 h)
        deploy:   since 2026-12-10 11:34:00
        baseline: 24 h before it

      === deploy (since the build under test): 2026-12-10 11:34:00 -> 2026-12-10 14:10:00 (2.6 h) ===
        engine starts                     1  (0.4/h)
        engine exits                      0  (0.0/h)
        stalls (no progress)              0  (0.0/h)
        batch stalls                      0  (0.0/h)
        fault lines                       0  (0.0/h)
        answers                           3  (1.2/h)
          by end reason: stop 1, length 1, cancel 1
        decode tok/s p10/p50/p90    20.1 / 32.0 / 50.7
        prompt-read tok/s p10/50/90 210.7 / 330.4 / 450.1
        expert cache hit            92.9%  (1672 hits / 1800 lookups)
        saved-conv reuse lines            1  (15000 tokens reused)
        batch summaries             1 reports, 180 group-steps, 351 rows, 216.1 rows/s avg
        MTP drafts accepted         78.7%  (155 of 197)

      === baseline: 2026-12-09 11:34:00 -> 2026-12-10 11:34:00 (24.0 h) ===
        engine starts                     2  (0.1/h)
        engine exits                      1  (0.0/h)  [exit code 1 x1]
        stalls (no progress)              1  (0.0/h)
        batch stalls                      1  (0.0/h)
        fault lines                       2  (0.1/h)
        answers                           3  (0.1/h)
          by end reason: stop 2, error 1
        decode tok/s p10/p50/p90    52.0 / 55.0 / 58.1
        prompt-read tok/s p10/50/90 211.7 / 333.3 / 454.8
        expert cache hit            92.5%  (1850 hits / 2000 lookups)
        saved-conv reuse lines            1  (18000 tokens reused)
        batch summaries             1 reports, 210 group-steps, 399 rows, 209.3 rows/s avg
        MTP drafts accepted         78.3%  (180 of 230)

  The serial batch lines are the fix's proof in an end-to-end run: before it these two windows would have read
  "batch summaries: none" / "MTP drafts accepted: n/a" (the fixture's batch lines are the serial shape). The deploy
  window's low decode p50 is the fixture's own 3-answer sample (a 17.1 tok/s length answer and a 32.0 cancel), not
  a signal - with a handful of answers the triple says nothing; read it over the real window's volume.

## 5. The reading - what "worse than 1.3.5" looks like in the live output

The live run is the manager's (section 2). When it prints, the plan's five things read off it like this:

- **Exits**: "engine exits" per hour, deploy vs baseline. The bracketed exit codes and signals say how: on mac a
  `signal 9` is the system's memory-pressure killer (engine_exit_words says so in the line), `exit code 1` the
  engine's own stop. One restart a day in the baseline and none in the deploy is the healthy shape; any deploy-side
  exit the baseline never had is a regression, and the deploy window lists its recent exits with their lines.
- **Stalls**: "stalls (no progress)" (the watchdog stopped the engine mid-request) and "batch stalls" (the detector's
  gap line) per hour. 1.3.5's own changelog carries the stall detector and the elastic-idle park fixes - a deploy
  window with stalls the baseline lacked is exactly what those fixes were supposed to prevent.
- **Faults**: the keyword screen (error|fatal|illegal|abort|out of memory|non-finite|refus). On mac watch two:
  "out of memory" under memory pressure, and a prompt-refusal line ("refus") - a prompt that does not fit is
  refused with a message by design, so a refusal spike is a context-budget signal, not necessarily a crash. The
  deploy window lists its recent fault lines; the baseline's are counted only.
- **Error-ended answers**: "by end reason" - the deploy's `error N` against the baseline's error-per-hour. A 0-token
  error answer states 0.0 tok/s and stays out of the decode percentiles (the tool's 0-rate filter), so a burst of
  them shows here and not in the decode figures.
- **Slower decode/reads**: decode tok/s p10/p50/p90 and prompt-read p10/50/90, deploy vs baseline. Mac's 1.3.5
  reference points (docs/METAL.md, M2 Max 32 GB, UD-IQ3_XXS): 54.5-62.4 tok/s on prose/code/thinking drafted,
  ~54.6 undrafted, ~64.5 for two conversations together, every expert resident; the streamed UD-Q4_K_XL read ~476
  tok/s on a 240K document. The deploy's p50 below the baseline's p50 by more than noise is the slower-decode
  signal; the same for prompt-read. Expert-cache hit % and MTP acceptance dropping with the speed would point at
  the cache/drafter rather than the kernels.
- **The code's own expectation**: rc1 should read as 1.3.5 on mac. This tree's 1.3.6 carries one change - the small
  desktop-card (12 GB or less) --vram-reserve-mib fix, a setup change for NVIDIA desktop cards, not Metal. The rc1
  tip's lineage (saguaro/q1-int-136b's "1.3.6 (release candidate rc1, 2026-12-10)") adds over 1.3.5 the --update
  robustness fixes (one of them the 1.3.5 rc4 Mac-gate blocker: a failed engine compile during --update left no
  engine), the UTF-8 GPU-name survival, --bench's idle-process refusal, and the GLM/DS4/P40/HIP items - none of
  which is on mac's Qwen4 Metal decode/read path or default-on. So anything worse than 1.3.5 in the deploy window
  (the five things above) is a signal about rc1, not an expected difference - with the caveat that which exact
  build mac runs cannot be said from this worktree (open question 1).

## 6. GPU / production tests left to the manager

- The live soak run over mac's production log with the command of section 2, and the reading of section 5 over its
  real output (this worktree never reads a path outside itself; the log is such a path).
- Nothing else is owed: no engine build, no card test, no nvidia-smi - the tool is read-only log analysis, and the
  task ran CPU-only throughout.

## 7. Open questions

1. Which rc1 build mac runs (this worktree is at 015264caea, an ancestor of the q1-int-136b rc1 tip; the deploy's
   "session is up" engine version and the setup's update history say, the log will show).
2. Whether mac's config carries --batch-mtp / SAGUARO_BATCH_MTP (the serial MTP line is opt-in - docs/SETTINGS.md's
   row: "the server never adds it itself"). Without it "MTP drafts accepted" reads n/a even though solo MTP drafts:
   the per-request "drafts accepted A of B" figure (generate.cpp:28044) is one the tool does not count (it reads
   that line's prompt-read rate only) - a candidate follow-up if the manager wants solo acceptance in the report.
3. Whether mac has SAGUARO_SLOT_ADMIT on (the "admitted beside the decoding slots" line, generate.cpp:15413): the
   fixture carries one; the real log may not, and the prompt-read figures then come from the solo line alone.
4. The fault scan is a keyword screen over the plan's words - a legitimate "refused" prompt-fit message counts as a
   fault; read the deploy window's listed lines, not just the count.
5. The whole log is read into memory (a day or two of production log is fine; a multi-GB log would need the tool's
   read made incremental - not done, not needed for this window).
6. The report's "group-steps" label now also covers the serial path's windows (the figure is right, the word is the
   pipelined path's); renaming it is a one-word follow-up if the manager prefers.
7. The smoke fixture (section 4) is synthetic and machine-local (scratch/, gitignored): the sample output is the
   tool's shape over mac-shaped lines, not mac's production figures - the unit module's SERIAL_LOG pins the new
   shapes from the repo alone.