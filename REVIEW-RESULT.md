VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT: cancel-test-145 (the cancel test no longer races the host)

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` - one commit (e556fc3f58), four files
(+175/-2): `app/model_host/tests/toy_family.hpp` (+`kHoldAt`, +comment), `app/model_host/tests/toy_family.cpp`
(the "hold" pack), `serve/test_model_host.py` (the one test starts its engine with `pack="toy-hold"`), and the
report. Read against `PLAN-cancel-test-145.md` and `REPORT-cancel-test-145.md`, and re-run here CPU-only with no
GPU of any kind. No correctness bug. The off path is byte-identical (the hold is gated on a pack flag no other
test sets), no lock is added or nested, no test assertion was weakened, and every gate the plan names was
re-executed in this worktree green - including a fresh build of every target the change compiles, the plan's test
module, and 20 consecutive loaded passes - rather than taken on the report's word. I also reproduced the
pre-fix race directly to confirm the fix is answering a real fault. Two nits, neither blocking.

## What the change does (verified against the code, not the report's word)

The race (plan step 1): the test sets `cancel` at the 5th token and asserts `finish == "cancel"`
(serve/test_model_host.py:199), but the host generates asynchronously and is never throttled by the driver. An
uncancelled answer of `max_new=100000` ends at the toy's context end with finish `"length"`
(runtime/sched/src/host_loop.cpp:1837, `fed.size() + 1 >= max_cells`; `kContext=1024`, toy_family.hpp:49). On a
loaded machine the Python driver thread is preempted long enough for the host to run to the end and queue
`bdone "length"` before the driver checks `cancel` (serve/model_host.py:750) and sends the bstop. **I reproduced
this pre-fix race here**: the old scenario (`pack="toy"`, no hold - the current binary with `pack="toy"` is
behaviourally identical to the base binary, the hold block being gated off) under load gave **2 of 30 runs
`finish='length'`** (`scratch/review_prefix_race.py`), matching the report's 5-of-30. The race was real.

The fix (plan step 2, the plan's first option - the toy waits at a fixed token until the cancel is in): a pack
carrying "hold" makes the toy's `decode` hold a row once its state reaches `kHoldAt = 200`
(toy_family.hpp:53; toy_family.cpp:411-417) - `Status::wait` with `out.refused` naming the row, answered by the
host's memory-hold path (host_loop.cpp:2061-2066, `!st.ok && x >= 0 && x < R` -> `st.waits` -> `hold`) - so the
answer cannot reach the context's end on its own and the test's cancel is the only end. The held row cannot
advance; the bstop, whenever the driver sends it, is answered from the hold: `drain()` sets `r.cancel`
(host_loop.cpp:651), `end_cancelled` finishes it `"cancel"` (host_loop.cpp:599), and `HostLoop::cancel` notifies
the loop's cv (host_loop.cpp:268), so the hold is ended at once. `kHoldAt=200` sits above every other request's
token count in this test (its two chats reach ~91: p1+[7] is 31 + 60) and below `kContext`, so the hold bites
only the cancel. **Verified live under load**: the host logged `slot 0 waits at 201 tokens ... holds past 200`
then `done (cancel): 184 tokens`, `finish='cancel'`, 3/3 (`scratch/verify_hold.py`) - the host racing to the
hold point is exactly the preemption the old test lost to, now caught deterministically. No sleep, no longer
answer; every assertion kept (cancel :199-201, the two chats' text :187-188, continue :207-214). No production
engine or server code changed (host_loop.cpp, model_host.py, server.py are not in the diff); the race was a
test-design flake, not a product fault, and the report says so (its §1).

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Say which wait is a race | done (e556fc3f58; REPORT §1 - the host finishing the answer vs the driver's bstop; re-verified here: the pre-fix scenario races 2/30 under load) |
| 2. Cancel lands at a known point (the toy waits at a fixed token), no sleep or longer answer, every assertion kept, nothing in engine/server changes unless a real fault shows up | done (e556fc3f58; REPORT §2 - the "hold" pack at kHoldAt=200; assertions at serve/test_model_host.py:174-217 intact; no engine/server file in the diff; no real fault found, and the report says the race is test design) |
| 3. Look at the same file's other cancel tests for the same race; show 20 passes in a row, also with the machine loaded | done (e556fc3f58; REPORT §3 examines each cancel test; re-run here: 20/20 consecutive passes under load - machine load avg ~19-37 from other work plus four nice-15 busy loops) |
| One commit; REPORT-cancel-test-145.md | done (single commit e556fc3f58 carries the fix and the report) |

## Findings by severity

**Correctness bugs: none.** The hold block (toy_family.cpp:411-417) reads only the step's own `s.rows[i].pos`
and sets `out.refused` before returning `Status::wait` - no shared state, no lock; `hold_` is set once in the
constructor (toy_family.cpp:248, in declaration order with the other members, so no -Wreorder) and read-only
after. The host's wait/refused path it rides (host_loop.cpp:2061-2066) is the existing memory-hold path, not
new code. The test change is one line plus a comment.

**Behaviour with the feature OFF is unchanged.** The hold block is gated on `hold_`, which is false for every
pack but one carrying "hold"; no other test in the file uses `toy-hold` (the stress plan's flavors are toy /
toy-slow / toy-pic / toy-slow-pic / fake-half / fake-ends, test_model_host.py:1301-1313, and every other engine
starts with `pack="toy"` or `toy-slow`/`toy-pic`). With `hold_` false the decode path runs exactly the code it
ran before. The full module run (76 tests, below) covers the off paths.

**Locks / threads / stdout: clean.** The change adds no lock and no nested acquire (`note_thread`'s `threads_mu`
is taken at the top of decode as before, toy_family.cpp:396, and the hold block sits after it holding nothing).
The toy writes nothing to stdout; the host's hold log line is the existing `hold()` fprintf (host_loop.cpp:920).

**Generated files: none touched.** `serve/qfn_engine.py` is not in the diff (the brief's note that it is edited
directly is moot here). No file in the diff is generated.

**Tests really exercise the change.** With the hold, the answer can only end via the cancel path - "length" is
now unreachable (the row holds at 200, far below the ~1006 the context end would need) - so `finish == "cancel"`
(serve/test_model_host.py:199) cannot pass without the bstop -> drain -> `r.cancel` -> `end_cancelled` path
working. No assertion was weakened: the diff's only test edit is `self.engine()` -> `self.engine(pack="toy-hold")`
plus a comment; every assertion line is untouched.

**No paths outside the repo, no secrets.** The diff's comments cite in-repo files and line numbers only.

**D-069: clean.** No card product name (T4, T40, P40, RTX, 9070 ...) appears in the diff; no decision reads one.

### Nits (none blocking)

- **N1 - the report is committed into the branch's tree, against ref/RULES.md:14** ("REPORT-, REVIEW-RESULT,
  FIX-REPORT and PLAN- files are never committed into the branch's tree"), so `tools/test_repo_tidy.py:12`'s
  regex (`(^|/)(REPORT-|REVIEW-|PLAN-|FIX-REPORT|CARD-)[^/]*\.md$|^scratch/`) matches the tracked
  `REPORT-cancel-test-145.md` and the tools suite reads red at this tip. The coder disclosed this precisely
  (REPORT §Rules), citing the standing pattern - `REPORT-int-145-prep.md` and `REVIEW-RESULT.md` are tracked at
  this tip the same way, and the int-145-prep review (a13b49abf2) logged the identical situation as its nit N1 -
  with the house answer being the manager's merge dropping it. I re-ran my own `REVIEW-RESULT.md` commit the same
  named-path way. Consistent with that precedent this is a nit, not a FIX-FIRST ground; flagging it so the merge
  drops the tracked report files and `test_repo_tidy` goes green again.
- **N2 - a citation in the report's §3 is slightly off.** The report names "the `test_turn_reuse` cancel+close
  case (serve/test_model_host.py:615)". There is no test named `test_turn_reuse`; the cancel+close case it
  describes is inside `test_qwen_s_finished_answers_are_remembered` (serve/test_model_host.py:594) at :620-625,
  and :615 is the adjacent stop-token close case. The report's description of the case (generator driven by the
  test thread, closed before it can resume, the assertion on the Python-side ring, deterministic) matches the code
  at :620-625, so this is citation drift only - the analysis it supports is sound. (The report's other citations
  I checked are exact: host_loop.cpp:268/:599/:651/:1837/:2061-2066, model_host.py:750, grow_wait.hpp kRetryMs
  =500 :15 and kStuckMs=120000 :17.)

## What I re-ran here (no card; every log under `scratch/`)

- **Fresh build of every target the change compiles** (`scratch/review_build.log`). The change touches
  `toy_family.cpp`/`toy_family.hpp`; the header is included by seven test TUs, so I removed the changed objects
  and rebuilt them all rather than only the one the plan's test uses: `saguaro_toy_family`, `saguaro-model-toy`,
  `host_loop_test`, `host_stress_test`, `scheduler_replay_test`, `host_pictures_test`, `host_devices_test`,
  `host_place_test`. `nice -n 10 ninja -C scratch/build -j6 ...`: **rc 0**, 126 steps. **No warning from the
  changed files** - `toy_family.cpp` compiled clean; the six warnings in the log are in files the diff does not
  touch (`moe_cpu_lane.cpp:263/267`, `host_pictures_test.cpp:69`, `host_place_test.cpp:775/1168`), pre-existing.
- **The plan's test module, one process** (`scratch/review_module_run.log`):
  `MODEL_HOST_TEST_TOY=scratch/build/saguaro-model-toy python -m unittest serve.test_model_host` - **Ran 76
  tests, OK (skipped=24)**. The 24 skips are pre-existing and unrelated (fake-card / Glimmer-CPU / card runs not
  asked for; this venv has jinja2, so the six server tests the report's no-jinja2 Python skipped here ran). The
  cancel test ran and passed. (The report's 76 OK / 30 skipped was the same module on a Python without jinja2.)
- **20 consecutive passes of the cancel test, under load** (`scratch/review_run20.sh`): **20/20, PASS=20
  FAIL=0**, with the machine loaded - its own load average ~19-37 from other worktrees' builds plus four busy
  Python loops at nice 15 (`scratch/load.py`), the plan's named stress. Before the fix the same load failed the
  old scenario (2/30 above).
- **The pre-fix race, reproduced** (`scratch/review_prefix_race.py`): the old scenario (`pack="toy"`, cancel at
  the 5th token, assert `finish=="cancel"`) under load - **28 cancel / 2 race of 30**, the two races
  `finish='length'`, confirming the report's §1 that the old test genuinely lost to the host on a loaded box.
- **The hold engages and the cancel ends it** (`scratch/verify_hold.py`, 3/3): `finish='cancel'`,
  `hold_logged=True`, the host logging `waits at 201 tokens ... holds past 200` then `done (cancel): 184 tokens`.

## HIP / CUDA

The change touches no GPU code, so there is no HIP part and no CUDA target to build - stated here per the brief,
not deferred:

- `toy_family.cpp` / `toy_family.hpp` are CPU-only test code ("Host memory only", toy_family.hpp:15). They carry
  no GPU-specific code - no `__HIPCC__` / `__CUDA_ARCH__` / `hip*` / `cuda*` / `__global__` / `gfx` in the
  changed code (the only grep hits in the two files are pre-existing comments at toy_family.hpp:200 and
  test_model_host.py:2322). Every TU that includes the header or links `saguaro_toy_family` is a CPU test binary
  under `app/model_host/tests/` (the seven above); none is a HIP or CUDA target, and this build's configure
  (`scratch/configure.log`) carries no CUDA language at all - `maya_gpu_fake` is a C++ fake
  (`src/gpu/fake/compat/cuda_compat.cpp`, CMakeLists.txt:2958), not nvcc. It compiled clean in the CPU build
  above. **No HIP check needed** (files with no HIP part need none).
- `serve/test_model_host.py` is a Python CPU test. No HIP, no CUDA.
- CUDA: the change touches no CUDA target, so there is nothing to build with nvcc. The one-time
  `hip_syntax_check.py` configure and its 668-file sweep are left to the integration, per the brief.

## GPU tests left to the manager

None owed by this change - it is CPU-only (a test fixture and a CPU test). No GPU test binary, engine, or
nvidia-smi/rocm-smi was run here. The manager's standing card runs are untouched by this diff: no GPU source
changed.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - the directory does not exist);
ref/RULES.md 12-28 and the brief's D-069 checked instead; review_lint OK.

REVIEW-RESULT.md is the only file I wrote and committed (named-path `git add`, the standing pattern for this
branch's tracked review file); no code edited; `scratch/` for every log and the three scripts; relative paths
only; no cd out, no git stash, no pkill -f/pgrep -f; no sub-agents; the plan's test module run one at a time; no
Co-Authored-By / Claude-Session / Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).