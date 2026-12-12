# REPORT-resume-first-1212 - a returning turn's small read goes on its own (the admission queue's head-of-line blocking)

Role: coder. Plan: PLAN-resume-first-1212.md. Worktree branch saguaro/q1-resume-first-1212, base saguaro/q1-rel-136
(5e3df4a14f, v1.3.6). No GPU work of any kind was done here: no CUDA/HIP test binary was built or run, no engine was
started, no card was touched (no nvidia-smi); this box has no nvcc and no hipcc (open question 3). No sub-agents, no
questions asked. Scratch only under ./scratch (gitignored), relative paths only, named-path commits, no attribution
lines.

## 0. The shape of it

Four commits on top of v1.3.6, then this report, force-added past the shared info/exclude that names
REPORT-resume-first-1212.md (the house way, cf. 3ed8498dad / 88dce3a444; the plan's "REPORT ... uncommitted" line and
the run brief's commit-it instruction conflict - the brief wins, disclosed as open question 1; the PLAN stays
uncommitted per both). tools.test_repo_tidy was green before this force-add (it goes red on this file alone until the
next merge drops it, as int-136d/e/f disclosed). The tree is clean apart from the untracked PLAN.

1. **0c6a86a0f8** - step 1: the queue's rule as a pure header. `engines/qfn/include/strata/program/admit_first.hpp`
   (`small_read(n, held, lane_max)`, `out_of_line(head_blocking, small)`), its CPU test
   `engines/qfn/tests/program/admit_first_test.cpp`, and the CMake entry after batch_read_test's.
2. **d3a63044e3** - step 2: the wiring in `engines/qfn/src/program/generate.cpp` (the include, the `adm_held` held
   search beside `adm_deepest_slot`, the out-of-line scan in adm_multi_run's fresh section, one log line).
3. **bad7c2a059** - step 3: `CHANGELOG.md`'s "### Saguaro 1.3.7 (unreleased)" section's one line in user words, and
   `VERSION` 1.3.6 -> 1.3.7-dev with it (the gate named the bump; open question 2).
4. **78d8b4a75f** - step 2 follow-up: the scan's yield gate (one word, `!yielding`; open question 5's sibling -
   found while preparing this report, committed before it).

No server change: serve/qfn_engine.py is the source in this tree (the engines/qfn/serve/server.py +
tools/saguaro/extract_qfn_engine.py generator pair does not exist here, docs/DIVERGENCE.md) and the fix is entirely
engine-side - the server already marks its lines (\x01 direct, \x02 old-way) and needs to know nothing of the rule.
The other engines were not examined: the plan is QFN-scoped ("QFN is the reference"), and mangonel runs QFN.

## 1. The bug: a small admission behind a line the run cannot take waits for the whole round

mangonel 1.3.6 (Qwen4, --batch 16), /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log 2026-12-11 21:06-21:08:

```
21:06:39 slot 11: fast-lane decision: 382743 rows ... the queued way; 21:08:09 slot 11 admitted: 382744 prompt tokens (0 reused) read in 85421 ms
21:08:09 batch: 2 admissions read beside the slots in 89855 ms (queued)
21:08:09 slot 7 admitted: 96802 prompt tokens (96757 reused) read in 345 ms after 24628 ms queued   <- 45 new tokens waited 24.6 s
```

Slot 7 is a returning turn - 96757 of its 96802 tokens already held, 45 new - and its read took 345 ms. It waited
24.6 s anyway, because of where its line stood in the admission run's queue. adm_multi_run's fresh section takes
lines only from the head of in_lines, and only \x01-marked (direct) ones: a line the run cannot take - an old-way
request, a \x02-marked BGEN or a GEN, which the main loop serves after the run - standing at the head stops the take
loop dead, and every \x01 line behind it waits for the round however small its read is. A line at the head is taken
promptly even mid-round and read on its own today (the fast lane when the slot holds the start; otherwise
adm_prepare's read_end at j.at leaves no prompt-path pieces - finish, then the lane-tail decode; a longer small read
gets queue_pieces' front rule), so the 24.6 s is head-of-line blocking, not the fast lane refusing: SAGUARO_READ_YIELD
and SAGUARO_BATCH_READS are off by default (only the multi-GPU split env turns them on), so neither the yield nor the
batch-read path is in the log's story.

## 2. The fix: the small read goes out of line, through the one shared path

The plan's rule - "an admission whose new tokens are small ... never queues behind or joins a long full read: it is
read on its own (fast lane / its own admission round) and starts answering at once; the long read keeps going" - as
the pure header of step 1, wired in the fresh section of generate.cpp:

- **The rule** (admit_first.hpp): an admission of an n-token prompt whose deepest held start is `held` reads
  `n - 1 - held` new tokens; at most `lane_max` (SAGUARO_FAST_LANE_MAX - the fast lane's own size) of them, the read
  is small and goes on its own. `held` is the deepest start the engine holds of the prompt - the slot's own cache and
  checkpoints, the deepest idle slot's (P125v's copy-in), a saved copy's (the RAM cache, then the folder's index).
- **The held search** (`adm_held`, generate.cpp beside adm_deepest_slot): the cheap form of adm_prepare's own resume
  lookup - the slot's cache and checkpoints, adm_deepest_slot, conversations.best, sdir->best_tokens (the folder's
  index without reading it). It never restores, copies or reads: it only measures. A held past the last token or
  negative is no start (the test pins both edges).
- **The out-of-line take** (the fresh section, under in_mu): when the head is a line the run cannot take (not \x01)
  and the queue has changed since the last scan, each \x01 BGEN line behind it whose read is small goes out of line,
  in arrival order, and is read on its own below through the one shared path - fl_take's fast lane when the slot holds
  the start, else take()'s own admission round's lane tail. The head waits for the run either way; the long read keeps
  its pieces; nothing of the round changes. One log line per take: "saguaro batch: slot N: its X new tokens (Y held of
  Z) go ahead of the line the run cannot take" - the line the card test and the CHANGELOG bullet name.
- **The gates**: the scan is gated on the queue having changed (a line arrived or went - out_scan_at), not every
  spin: the held search runs once per candidate line, not once per spin per candidate. And on `!yielding`, like the
  head loop's own take (78d8b4a75f): a SAGUARO_READ_YIELD run has stopped its reads at a piece boundary for a waiting
  step, and the withdraw / re-lend for a read reaching past the loan's K/V staging fires only while the run is not
  already yielding - a new read set up inside that window would run past the staging without the yield's stop. A
  yielding run scans nothing; when the yield ends the run breaks (its reads held at the boundary), the main loop
  serves the blocking head, and the candidate is the head of the next context, taken as today. No cost in the default
  configuration: yielding is only ever set under cy_on (off by default; the 24.6 s case ran with it off).
- **No new switch, no special solo code** (Ken 12-10): the rule is the fast lane's own size at the queue's own head,
  and the read goes through the paths every admission already goes through.

The failure modes are asymmetric on purpose. A wrong "small" verdict (the held search over-reports - it cannot: it
only measures what the engine holds, and adm_prepare re-measures for real) costs queue position only: the taken line
still goes through fl_take/take, and take()'s adm_prepare runs the full resume lookup, so the read is exactly what it
would have been. A wrong "large" verdict (the held search under-reports - a checkpoint mid-restore, a park landing)
waits in the queue as today. The scan can also miss a candidate whose held grows after the scan (the queue unchanged
- no rescan): it waits for the next queue change or for the head to clear, as today.

## 3. Files

- `engines/qfn/include/strata/program/admit_first.hpp` (new, 35 lines) - the rule, pure (no GPU, no environment).
- `engines/qfn/tests/program/admit_first_test.cpp` (new, 39 lines) - the cap's edges, the no-start helds, the
  lane-off case (lane_max <= 0: nothing is small, nothing goes out of line), the out-of-line condition.
- `engines/qfn/CMakeLists.txt` - admit_first_test after batch_read_test's entry (header-only, CPU, no link).
- `engines/qfn/src/program/generate.cpp` (+65, then +5/-2) - the include, adm_held, the out-of-line scan and its
  gates, the log line.
- `CHANGELOG.md` - the 1.3.7 (unreleased) section's one line in user words.
- `VERSION` - 1.3.7-dev (open question 2).

## 4. Tests run and their results (all CPU-only, one at a time)

- **admit_first_test** standalone: `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include
  engines/qfn/tests/program/admit_first_test.cpp` - "admit_first_test: ok", rc 0, no warnings.
- **ctest on a CPU-only configure** (`cmake -S engines/qfn -B scratch/build-cpu -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_TESTS=ON`; the build directory is scratch/, gitignored): admit_first_test and batch_read_test (the
  control - the same shape of test, unchanged) 2/2 passed. The CMake entry is exercised, not only the standalone build.
- **generate.cpp full-file syntax check**: `g++ -fsyntax-only -std=c++20 -DSAGUARO_GPU_METAL=1
  -DSAGUARO_NATIVE_EXPERTS=1 ... -I metal/include/metal_compat ... src/program/generate.cpp` - rc 0, no diagnostics,
  after the wiring (d3a63044e3), after the const-fix, and after the yield gate (78d8b4a75f). 16 s a run.
- **tools/check_hip_compat.py** - rc 0: every CUDA name the HIP build compiles has a mapping; the change adds none
  (pure host code - no device code, no CUDA calls, no new names that could collide).
- **tools/check_non_linux.py** - 30 of 31 checked, rc 0. The one skip is mtp.cpp ("includes ggml.h and no llama.cpp
  checkout was found"): this worktree has no third_party/llama.cpp (the sibling worktrees do - int-136f's 31/31 ran
  with one); the plan conditions this gate on touching the shared core, and this branch touches no shared-core source
  (mtp.cpp is untouched here). Open question 4.
- **serve/test_update.py** - 31 tests OK, including test_version_file_is_the_changelog_s_release, which pins the
  CHANGELOG's top "### Saguaro X.Y.Z" heading to VERSION's release: the 1.3.7 section and the 1.3.7-dev bump stand or
  fall together (open question 2).
- **tools/test_repo_tidy.py** - green (1 test OK) before this report's force-add; it goes red on this file alone
  until the next merge drops it (the TASK regex names REPORT-*.md among tracked files; int-136d/e/f disclosed the
  same state).

Not run, by the plan's own scope ("run only the test modules the plan names"): the qfn C++ suite and the serve suite
beyond test_update - this branch adds no switch (gen_env_switch_table's table is untouched: no new SAGUARO_* name),
touches no settings doc, and changes no output bit (the rule moves a line's position in a queue; every read it moves
is read through the paths it already would have been read through, just sooner).

## 5. What this box could not do

No nvcc, no hipcc, no ROCm (g++ 14.2.0, cmake, python3 only): the plan's "CUDA + HIP syntax checks" cannot run here.
What stands in them: the full-file g++ syntax check of generate.cpp through the Metal compat stubs (the edit is host
code - the CUDA and HIP builds compile the same host translation unit; the only CUDA-specific risk would be a name
colliding with a CUDA header, and check_hip_compat plus the stub compile cover that), and the source-reading HIP
gate (check_hip_compat rc 0). The real CUDA and HIP syntax checks are owed on a box with the toolchains - or they
ride the manager's build (open question 3).

## 6. The manager's card test (the plan's)

A 300K full read running, and a cached resume arriving 5 s later: the resume's first token under 2 s (it was 24.6 s
queued + 345 ms read on mangonel 12-11), and the long read's time unchanged (its pieces, its round, its log lines all
as before). What to look for in the log: the new line - "saguaro batch: slot N: its X new tokens (Y held of Z) go
ahead of the line the run cannot take" - at the resume's arrival, and the resume's own admitted line with a small
"after N ms queued". The negative control is in the same log: a full read arriving behind a blocking head still waits
for the run (its line is not small; the head still waits; the round still reads it) - the long read's time is the
plan's other bar.

## 7. Open questions

1. **The report's commit vs the plan's not-committed line - the brief wins.** The plan says "REPORT-resume-first-
   1212.md uncommitted"; int-136f faced the same conflict and resolved it the same way (88dce3a444: "the report's
   commit vs the plan's not-committed line - the brief wins ... Force-added past the shared info/exclude that names
   REPORT-*.md, the house way cf. 3ed8498dad; the PLAN stays uncommitted per both"). This report is force-added for
   that reason; the PLAN stays uncommitted. test_repo_tidy goes red on this file alone until the next merge drops it.
2. **The VERSION bump the plan did not name.** The plan says "One CHANGELOG line (1.3.7, user words)" and nothing
   about VERSION; but serve/test_update.py's test_version_file_is_the_changelog_s_release pins the CHANGELOG's top
   heading to VERSION's release, so a "### Saguaro 1.3.7 (unreleased)" section with VERSION at 1.3.6 is a red gate.
   The house pattern (39e2655b4f, "dev: 1.3.6-dev - VERSION and the CHANGELOG's unreleased section") moves both
   together, so VERSION moved to 1.3.7-dev in the same commit as the line. The release itself - the rc, the tag, the
   date on the heading - stays the manager's.
3. **The CUDA + HIP syntax checks are owed elsewhere.** No nvcc / hipcc / ROCm on this box (section 5). The stub
   compile and the source gates are the most this box can say; a toolchain box (or the manager's build) owes the two
   real syntax checks before the rc.
4. **check_non_linux's mtp.cpp skip.** 30/31, not 31/31: this worktree has no third_party/llama.cpp checkout (the
   sibling worktrees do). The skip is environmental - mtp.cpp is untouched on this branch and the plan conditions
   the gate on touching the shared core, which this branch does not.
5. **The scan's cost bound is a judgment call.** The held search runs once per candidate line and the scan rescans
   when the queue changes (out_scan_at): in the rare window of a blocked head with many \x01 lines piling up behind
   it, every arrival re-evaluates the candidates - a few ms each under in_mu (conversations.best walks the parked
   entries; adm_deepest_slot the idle slots), which delays the stdin reader's next line by that much. No time guard
   or per-slot memo was added: the window is rare (it needs an old-way line at the head mid-round), the cost is
   bounded by the candidate count, and a wrong verdict only costs queue position (section 2). If the card test shows
   line-delivery stalls in a blocked window, the per-slot memo (held per slot, re-run when the slot's state changes)
   is the next move.
6. **The 24.6 s case's exact queue shape is inferred, not logged.** The log lines in section 1 are the plan's; the
   blocking head's own line (which \x02 BGEN or GEN stood there, and when it arrived) is not in them. The mechanism
   is the only one the code allows for a 24.6 s wait on a 345 ms read (a taken line is admitted or queued the same
   spin - section 1), and the fix covers both shapes the plan names ("queues behind or joins"): a small line at the
   head is taken and read on its own today, and a small line behind a blocking head now goes out of line. The card
   test (section 6) is what confirms it on a real queue.