FIX-FIRST

# REVIEW-RESULT - caught-up-tests2-144 (diff d09c93f8..HEAD)

The diff adds one file: REPORT-caught-up-tests2-144.md (172 lines, commit 8c3c4bccb9). No code, test,
generated or build file changed, so no HIP syntax check and no CUDA build is needed (nothing GPU-bearing
touched); no GPU test was run by this review either.

## Findings

### FIX-FIRST

- F1 - the "GPU tests left to the manager" list is incomplete: five card-side modules are missing from
  REPORT-caught-up-tests2-144.md:155-163. The coder's task instruction is to leave GPU tests to the manager
  and list them in the REPORT; the manager runs its card work off that list, so an omission means a card test
  nobody is told to run. Missing:
  - glm_decode_bench - models/glimmer/CMakeLists.txt:295-299 (add_test, LABELS glimmer-device)
  - nemochonk_moe_read_device_test - models/nemochonk/CMakeLists.txt:176-177 (on-card, moe_read_device_test.cpp:1)
  - nemochonk_mm_native_route_device_test - models/nemochonk/CMakeLists.txt:660-662 (LABELS nemochonk-device)
  - nemochonk_model_seams - models/nemochonk/tests/model_seams.cpp:1 ("G1's bisection on a card"),
    models/nemochonk/CMakeLists.txt:484-485
  - nemochonk_speed_ab - models/nemochonk/tests/speed_ab_main.cpp:1, models/nemochonk/CMakeLists.txt:171-173
  Three of the five are registered GPU ctest targets; the report's own convention puts benches (glm_read_bench
  et al.) in this list. Fix: add the five names to the section and commit - a report-only change, no code.

### Nits

- N1 - REPORT-caught-up-tests2-144.md:161-162 says "tests/device/ep_merge_device_test,
  tests/device/mm_gemv_parity_device_test"; the sources are models/nemochonk/tests/ep_merge_device_test.cpp and
  models/nemochonk/tests/mm_gemv_parity_device_test.cpp - models/nemochonk/tests/device/ holds only
  dsa_device_test.cpp, mqa_device_test.cpp, mm_device_test.cpp. Worth correcting while F1 is fixed.

- N2 (observation, disclosed - not a defect) - no per-fault run logs are retained in scratch/; only
  scratch/baseline-cpp-real.log (83 rc=0 lines: 82 + the appended glm_draft_loop_test) and the build/configure
  logs remain, and the report discloses that the serve ten and eleven glimmer/qfn rows were re-run with fresh
  faults whose lines were not recoverable. The reviewer's own spot checks below found the record consistent.

## Verification the review did (all CPU-only, inside the worktree)

- Diff scope: `git diff d09c93f8..HEAD` = REPORT-caught-up-tests2-144.md only; `git status` clean; the fault
  tree scratch/fault diffs clean against the worktree for models, src, include, runtime, serve, engines apart
  from __pycache__ bytecode - no planted fault stays.
- Coverage: the serve ten are exactly the ten biggest serve/test_*.py by size with test_model_host.py (4th)
  set aside (ls -S); qfn 5/5 test files; glimmer cardless 37/37 (the *_metal_ref.cpp files are helper
  libraries, cmake/metal_kernels.cmake:43-73, not tests; fake_vision_reader.cpp is a helper target,
  models/glimmer/CMakeLists.txt:410); nemochonk cardless 43/43 (dsa_index_test.cpp is covered under its target
  name nemochonk_dsa_test, models/nemochonk/CMakeLists.txt:385). 95 table rows, matching the claim.
- Guarded-line spot checks (all match the report): serve/server.py:7302 `elif max_new > room:`;
  serve/admin.py:44 range check; serve/server.py:677 FairLock grant order; serve/loop_guard.py:179
  `r >= need[p]`; serve/savings.py:472 `6 <= g.tm_hour < 10`; serve/server.py:4371 `self.rate = 0.0`;
  serve/server.py:6047 `read_wall_s += now - self.read_wall_since`.
- Evidence present: scratch/baseline-cpp-real.log all rc=0; standalone qfn_lookup_test / qfn_faults_test
  binaries plus their _fault variants in scratch/ (the report's g++ -std=c++20 standalone builds);
  scratch/build/saguaro-model-toy exists (the MODEL_HOST_TEST_TOY=../build/saguaro-model-toy path).
- Spot run: `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_read_rate` -> Ran 31 tests, OK - the
  clean baseline passes and the count matches the report's 1/31 fault line.
- No paths outside the repo (scratch/ only; the venv python is the sanctioned interpreter), no secrets, no
  generated file touched (serve/qfn_engine.py unchanged), no locks/threads/stdout changes (no code changed).
  D-069: the report makes no decision by a card's product name.

## Plan conformance

| item | requirement (PLAN-caught-up-tests2-144.md / task instructions) | status |
|---|---|---|
| P1 | Scope: cardless tests of models/{qfn,glimmer,nemochonk}/tests + the ten biggest serve/test_*.py | done (8c3c4bccb9) - verified: 95 modules, all cardless ones covered, serve ten = ten biggest minus test_model_host.py |
| P2 | Method: name the guarded product line per test, plant a fault in a scratch copy, the test must fail | done (8c3c4bccb9) - table carries guarded line + fault + catch for all 95; scratch/fault, build logs and baseline log present; reviewer spot checks consistent |
| P3 | Repair anything that passes with a fault in, one commit a file | done (vacuous) - no module passed, so no repair commits, correctly |
| P4 | No planted fault stays | done - worktree clean; scratch/fault diffs clean vs the worktree (source-wise) |
| P5 | REPORT with the same table as part one | done (8c3c4bccb9) |
| P6 | Task instruction: GPU tests left to the manager are listed in the REPORT | missing - the list omits five card-side modules (F1 above) |

Rules checked: none touched (the diff adds only the report; plans/arch-next/SPEC-saguaro.md is not present in this worktree).