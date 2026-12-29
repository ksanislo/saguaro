# REVIEW-RESULT-read-beside-chunk-145

VERDICT: FIX-FIRST

`git diff 50c222fd6d..HEAD` (3 commits: 67cb070ea5 step 1, cf0047a985 step 2, 723fd1fbe3 step 3) against
PLAN-read-beside-chunk-145.md (incl. the manager's 12-28 23:18 addendum, marked MUST for 1.4.4) and
REPORT-read-beside-chunk-145.md. The code is sound and the switch is off-by-default with one load line; the
FIX-FIRST is the binding addendum's "find out why" item, which the report does not do - and its step-3 model is
graded against a misquoted Inkling baseline (5.9 s presented as the 4096-chunk measurement; the addendum measures
16.8 s, and 8.2 tok/s, not ~15). Everything the coder must do is in this worktree (the code mechanism, the toy).

## Findings

### F1 - FIX-FIRST (report; binding addendum item missing, model graded against the wrong baseline)

- PLAN-read-beside-chunk-145.md:17-19 (the manager's addendum, MUST): "a short chat sent 2 s into that read waits
  **16.8 s** for its first word (was 5.9 with 2048) and writes at **8.2 tok/s** (was 14.7) ... the waiting prompt
  goes in at the next chunk's end, not the one after (16.8 s is more than one chunk of about 10 s: **find out
  why**)."
- REPORT-read-beside-chunk-145.md:8 ("The same shape on Inkling (4096 at ~350 tok/s) waited 5.9 s (PLAN header)"),
  :256 ("Inkling (ik2): 4096-token chunks at ~350 tok/s, the same chat waited **5.9 s**") and the step-3 table at
  :267 ("Inkling, switch off ... 5.9 / 11.7 s (measured 5.9)") present 5.9 s as the measured 4096-chunk wait. It
  is the 2048-era number ("was 5.9 with 2048", PLAN:18). The report never mentions 16.8 s or 8.2 tok/s (grep).
- The step-3 model's worst case for Inkling switch-off is a whole chunk, 11.7 s (REPORT:260-267: "the worst a whole
  one"). The measured 16.8 s exceeds it - the model as written cannot explain the manager's measurement. That is
  exactly the anomaly the addendum says to find out why: the waiting prompt evidently goes in at the chunk AFTER
  next, or its admission is a chunk late. The mechanism is traceable in the code (admit at host_loop.cpp:394 runs
  before read_rows at :399; the read_order_ sort at :441-457; the mid-step-arrival note at :507-508 - a request
  that arrives mid-step is seen at the NEXT step's drain), and the toy can reproduce it (submit the chat after the
  read has started and watch the chunk ends, ev.s[slot].read, as read_wait_cases does). The coder must find out
  why and say it - the item is a required part of the binding addendum, and it is missing.
- The throughput baseline is misgraded too: REPORT:300-304 ("the measured 15.1 tok/s beside the read should stay
  ~15") is Ling's figure; the addendum's Inkling figure is 8.2 tok/s (was 14.7 with 2048). The card commands
  (REPORT:313-325) grade Arm B against "~15 tok/s" and "~1.5 s against 5.9 s" on the Inkling arm - Arm A must
  first reproduce 16.8 s / 8.2 tok/s on that arm, and the keep/drop (REPORT:324-325, "the wait drops by at least
  half") is relative to the corrected baseline.
- The addendum's 9070 XT case (PLAN:19: 2.9 s and 16 tok/s beside a ~950 tok/s read) is not modelled at all; the
  host's switch is card-independent, so the same rule applies on gfx1201 - say so, and list the arm.
- Fix: correct REPORT:8/:256/:267/:300-304 to the addendum's figures; find out why 16.8 s > one 11.7 s chunk (code
  mechanism or a toy reproduction) and state it; re-grade the step-3 model and the card commands (Arm A reproduces
  16.8 s / 8.2 tok/s on Inkling; Arm B's expected wait and keep/drop against it); add the 9070 XT arm. Optionally
  pin "the waiter arrives after the read has already begun" with a toy case (F3). No code change is owed by this
  finding: the switch behaves as the plan's items 1-2 require; what is missing is the addendum's investigation and
  a correct baseline in the report.

### F2 - nits (report citations)

- REPORT:15 cites the batch_read.hpp gate comment at ":44-56"; it is at
  engines/qfn/include/saguaro_qfn/program/batch_read.hpp:31-38 (the named constants at :39-41). The quoted text is
  verbatim-accurate; only the line citation drifts.
- REPORT:164/:174 - qfn's `read_turn_least` override (models/qfn/qfn_host_engine.cpp:263-266) is Metal-only
  (`#if defined(SAGUARO_GPU_METAL)`); on CUDA qfn takes Model's default 1024. No behaviour impact on this branch
  (qfn's `beside_least` stays 512 - the host_main.cpp:1298 wiring is turn families && !reads_beside only) - the
  table should say the override is Metal's.

### F3 - nit (test coverage nuance)

The addendum's "also when the read has already begun" (PLAN:18-19) is satisfied structurally - `read_chunk()` is
consulted at every chunk start (runtime/sched/src/host_loop.cpp:511), so a chunk of a read already under way is
sized from the moment somebody waits or answers - but no toy case has the waiter arrive AFTER the read started:
`read_wait_cases` (app/model_host/tests/host_loop_test.cpp:4176-4256) submits everything before `run()`; the
"running answer" case starts the answer first, then the read. The plan's four named shapes are all covered and
pass (I ran the module). A toy case submitting the short prompt mid-read would pin the addendum's exact shape.

### F4 - observation (recorded, not a defect)

With the switch on, two concurrent reads each take time-sized chunks (`reading_rows > 1` counts as "somebody",
host_loop.cpp:509-511; pinned by the two-reads test: s0 512 1023 1024, s1 768 1023 1024), and the lone-first
ordering path (host_loop.cpp:459-471) sizes the first read's chunk the same way. The plan's "a lone read must not
lose a token of speed" holds for a truly lone read (one used row: `!decoding() && queue empty && reading_rows == 1`
-> `cfg_.chunk`, host_loop.cpp:512), pinned by the "both gone" case (1023 1024 both ways, and `read_ready`'s lone
max with `lone_chunk` at :992 on top). Consistent with the plan's own test shapes; recorded so the card run reads
the two-reads arm's boundaries as intended, not a regression.

## Verified clean (my own runs, no GPU)

- Switch OFF is the old path byte for byte: the hoisted `reading_rows` count (host_loop.cpp:509-510) has the same
  predicate as the old inline count in the `reads_beside` branch (:513-514), and the off path falls through to the
  untouched code (:512-517). The whole `host_loop_test` suite passes - I ran it (scratch/build-145, CPU, both
  seats): exit 0, 0 failures; the four `[read-wait]` lines confirm the shapes (log scratch/review-host_loop_test-145.log).
- No test changed from answered to refused/fails; no weakened assertion - the diff is additive (`read_wait_cases`,
  `Faults::read_hold_ms` default 0, the new `Model::read_chunk_least()` default 0; no existing case touched).
- Locks/threads: no locks added; `read_chunk()`/`read_wait_chunk()` are const, lock-free, loop-thread only
  (`queue_` is this thread's after `drain()`, host_loop.cpp:507-508; the `idle()` cross-thread read at :299 is a
  pre-existing pattern, unchanged). One load line at startup (app/model_host/host_main.cpp:1334-1343), before the
  loop starts - no interleaving; off by default (runtime/sched/include/saguaro/sched/host_loop.hpp:94); the env
  read shape (`v[0] == '1'`) matches the `SAGUARO_HOST_READ_JOIN` precedent (host_main.cpp:1329-1333).
- Generated files: serve/qfn_engine.py and the whole serve/ tree untouched (diff stat: 8 files, none generated).
- No paths outside the repo, no secrets in the diff. D-069: no decision by a card's product name anywhere in the
  code - P40/9070 appear only as measurement context in comments/report; no card-name branch.
- models/ik2/ik2_spec.hpp untouched (the plan's constraint); the report says what ik2 needs (REPORT:201-203: only
  a `read_chunk_least()` number if its smallest good chunk is above the host's floors - today it takes the 1024
  its `read_turn_ms() = 1000` wires).
- ref/RULES.md (12-28) env items: `python3 tools/check_env_ban.py` - 3204 reads, all in the allowlist (the C++
  scan is src/ and engines/ plus .py files; app/ needs no row - the SAGUARO_HOST_READ_JOIN precedent carries no
  row either); `python3 tools/gen_env_switch_table.py --check` - exit 0. serve//saguaro.py read it? No (app/), so
  no docs/SETTINGS.md row - consistent with the precedent.
- Report citations spot-checked against the code: batch_read.hpp's beside_chunk + constants (content verbatim,
  line drift F2), read_turns.hpp's constants and `small_chunk`, generate.cpp:16963-16990's cap at the read's own
  measured rate, qfn_read.cpp:106-119's turn_chunk/lone_read, qfn_host_engine.cpp:261-265/:285, host_main.cpp:1297-1299
  (base), the family declarations (ling_host.cu:450-460, ling_spec.hpp:60-68, ik2_model.hpp:50-60), and the
  ref/p40-ling-parallel2.txt figures (29565/91.68 s, 29 first 3.94 s at 15.1 tok/s, 95.45 s/23.2 tok/s).

## Builds and checks I ran (the plan's obligations, done here, no GPU)

- CUDA (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 75, `-j 6`, in scratch/build-cuda-145):
  rebuilt the changed targets `host_loop_test` (saguaro_host: host_loop.cpp, host_main.cpp) and `ling_model`
  (ling_host.cu over the new vtable) after touching the four changed sources/headers - 12/12 clean, only the two
  pre-existing warnings (engine_server.cpp:52, store.cpp:1441); log scratch/review-cuda-build-145.log.
- HIP syntax (gfx1201): the tool's one-time configure is in place (scratch/hip-145, tools/hip_syntax_check.py with
  --rocm rocm-7.1-syntax --ggml llama.cpp-3cf03257); I ran `-fsyntax-only` through that database's
  compile_commands.json on exactly the branch-changed sources - host_loop.cpp and host_main.cpp, 2 of 2 clean.
  The changed headers (model.hpp, host_loop.hpp) ride through them; the test sources have no entry (the tool's
  configure runs MAYA_BUILD_TESTS=OFF); no model target's HIP part was touched, so no further HIP check is owed.
  The full 668-file sweep was not run (the integration runs it once).
- CPU: `host_loop_test` (the plan's toy module) rebuilt (up to date) and run in full, both seats - exit 0.
- tools/check_env_ban.py, tools/gen_env_switch_table.py --check, tools/review_lint.py (this file): all pass.

## GPU tests left to the manager (none run here - the cards serve other work)

1. P40 (sm_61, CUDA 12.x line: `python3 tools/build.py --backend cuda --arch 61 <build dir>`), Ling pack over the
   ref/p40-ling-parallel2.txt schedule: Arm A (switch off) must reproduce the log - read first word ~91.7 s, chat
   first word ~3.9 s, ~15 tok/s beside; Arm B (`SAGUARO_HOST_READ_WAIT_CHUNK=1`) per REPORT:313-325 - but re-grade
   after F1.
2. Inkling (ik2) arm, P40: with F1 corrected, Arm A must reproduce the addendum's 16.8 s first word and 8.2 tok/s
   (not 5.9 / ~15); Arm B's expected ~1.5 s and the keep/drop are relative to that.
3. RX 9070 XT (gfx1201) arm (PLAN:19): 2.9 s and 16 tok/s beside a ~950 tok/s read, switch off vs on.
4. In every arm, a lone-read run first: the read's first word must not move at all (the plan's lone-read
   guarantee; the CPU test pins it, the card confirms the per-chunk fixed cost `c`).

## Plan conformance

| item | status |
|---|---|
| PLAN 1 - the saguaro-qfn reference quoted (chunk beside answers, slices, time target) + what the host has, family by family | done (67cb070ea5) - citations verified (F2 nits: two line drifts) |
| PLAN 2 - the host sizes a read's next chunk by TIME when somebody waits or answers: ~1 s named constant, never below the family's smallest good chunk, whole chunk when nobody, shared code, family declares sizes, lone read keeps its speed | done (cf0047a985) - code verified (host_loop.cpp:500-533, model.hpp:583-588, host_loop.hpp:48-57/:86-94), switch off = old path byte for byte |
| PLAN 3 - the answers beside it in a small model with the P40's figures + the card commands; behind a switch, off until measured | done (723fd1fbe3) - but the model is graded against a misquoted Inkling baseline: see F1 |
| CPU tests with the toy: a waiting prompt, a running answer, both gone, two long reads at once | done - `read_wait_cases` (host_loop_test.cpp:4176-4256), both seats; I ran the whole module: exit 0 |
| REPORT-read-beside-chunk-145.md + card commands | done (REPORT committed) - the card commands need F1's correction before the manager runs them |
| Addendum (12-28, MUST): the full chunk while nobody else is there | done - host_loop.cpp:512 + the "both gone" test |
| Addendum: the short one from the moment somebody waits or answers, also when the read has already begun | done - per-chunk consult (host_loop.cpp:511); "already begun" not pinned by a toy case (F3) |
| Addendum: the waiting prompt goes in at the next chunk's end, not the one after (16.8 s > one ~10 s chunk: find out why) | MISSING (F1) - the report never mentions 16.8 s and misquotes 5.9 s as the 4096 measurement; the "find out why" investigation is not done |
| ik2_spec.hpp not touched; the report says what ik2 needs | done (REPORT:201-203) |
| ref/RULES.md: own switch, OFF until measured, one load line; env tooling; commit per piece; no push | done - off by default, one line (host_main.cpp:1334-1343), check_env_ban + gen_env_switch_table pass, 3 commits, nothing pushed |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from the worktree and its git history -
verified; ref/RULES.md's own items checked above). review_lint: OK.

No BLOCKED.md: the FIX-FIRST ground is one the coder can fix here (the report's numbers, the code-mechanism
investigation, the toy - all in the worktree); nothing needs a manager action, a missing tool or file, or a scope
decision. Pushing remains the manager's job; the three commits on the local branch satisfy the plan's steps.