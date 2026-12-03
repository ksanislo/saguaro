# REVIEW-RESULT — u92 merge (1.2.9): upstream Project Maya v1.1.91 + v1.1.92

Verdict: **MERGE-WITH-NITS**

Reviewed `git diff 23ce82cdf..HEAD` (27 files, +2364/-38, incl. this report's own file) against
`PLAN-u92-merge.md` / `REPORT-u92-merge.md`. The merge itself (`cea918aa3`) has `merge-base` = v1.1.90
(`aad6b12c5`), so it carries exactly the 41 commits of `v1.1.90..v1.1.92`. The taken fixes are correct,
every held/kept file is byte-identical to dev, and the Linux build of every changed `.cu`/`.cpp` is
unchanged by construction (the new code is Windows-, HIP- or note-prefill-gated). No correctness bug, no
secret, no path outside the repo, no generated-file debt. What is left is one live change mislabelled as
dead, and report/test-accuracy nits. None blocks the merge to dev.

## CPU runs I made (one module at a time, `CUDA_VISIBLE_DEVICES=""`, TMPDIR under scratch/, no GPU)

| What | Result |
|---|---|
| `g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/win_pin_plan_test.cpp` | pass ("Windows pinning margin and step-down checks passed") — also proves `win_pin_plan.hpp` compiles clean on Linux |
| `g++ -std=c++20 -Wall -Wextra -Werror tests/glm_dsa/glm_verify_commit_test.cpp` | all 5 cases pass |
| `tools/saguaro/rename_upstream.py --check` | exit 0 ("the rename layer is applied") |
| `tools/check_hip_compat.py` | exit 0 (its one pre-existing SyntaxWarning) |
| `tools/check_pre75.py` | exit 0, 167 sources |
| tools suite `-m unittest discover -s tools -p test_*.py` | 1695 tests: **2 failed** (see F2) — metal env artifact + `test_repo_tidy` |
| `serve.test_inkling2_nothink` | 19 OK |
| `serve.test_inkling2_frontend` | 45 OK (1 skipped) |

Not run here: the full `-m unittest discover -s serve` (CI's 1402-test sweep) — it timed out at 600 s on
its timing-based mock-engine tests. It is not a module the plan names (the plan scopes me to "the serve
suites you touch", which is `test_inkling2_nothink`, run green, plus its sibling `test_inkling2_frontend`).
The CI/manager serve sweep stands. No CUDA/HIP binary, engine or card was touched; nothing GPU was built or run.

## Findings by severity

### Medium

**M1 — the ik2 CPU-lane down-piece copy is a LIVE change, not dead code; the report calls the engine "unchanged".**
`src/ik2/ik2_lane.cpp:807-841`: `Server::compute()` now reads every down piece's input through
`local(hk, F_, k)` unconditionally (line 841), where dev read `own ? local(hk, F_) : hk` — i.e. when
`parts_ == 1` (single node) the down input was read in place and now is copied into a per-thread buffer
keyed by a new `static std::atomic jobs` counter (line 808). `compute()` is reached from `Server::run()`
(`ik2_lane.cpp:864`), the lane job runner the held `src/ik2/ik2_main.cu` drives whenever the CPU lane runs
(`SAGUARO_IK2_CPU`), so this is a shipped path, not the dead `set_active`/`cpus`/`cpu_times_own` helpers
the report/CHANGELOG actually describe. It came in with `e3161035d`/`180ebe40c`, which the report classifies
("split: the lane helpers land (dead — callers are the held main.cu)" / "split, same as above").
*Impact:* answers are bit-identical — the copy holds exactly the same `hk[0..F_]` the old in-place read did
(cache key `(job,k)` always re-copies on a size resize and on any `k` change, and `v` is stable within a
job), so there is no correctness exposure. The defect is the classification: `REPORT-u92-merge.md` §"Card
smokes the manager owes" #4 ("saguaro-ik2 … the engine is unchanged by the merge … a no-op confirmation like
u90's #1") will not catch a CPU-lane throughput/latency regression, which is the only thing this change
moves. Fix: drop it out of the "dead" bucket in the report, and make card smoke #4 a real Inkling-2
experts-in-RAM CPU-lane load+answer (ideally an old/new timing line), not a no-op. Not blocking — bits are
identical and the change is the upstream parity work taken on purpose.

### Low

**L1 — the tools suite is red at HEAD, and the report says one failure (it is two).**
`tools/test_repo_tidy.py:12,16-22` flags any tracked `REPORT-/REVIEW-/PLAN-/FIX-REPORT/CARD-*.md` or
`scratch/`; `git ls-files` at HEAD returns `REPORT-u92-merge.md` (added in `57d8c4bbe`), so
`test_repo_tidy.test_no_task_files_tracked` fails at HEAD. At base `23ce82cdf` nothing matches, so dev is
clean and the failure is introduced by this branch. The report's "Tests run" table says the tools suite is
"1694 ok, 1 failed (test_maya_metal)" — at HEAD it is 2 failed. The second failure is benign for the product
tree (task reports are dropped at the dev merge), but `REPORT-u92-merge.md` is not on the shared
`.git/info/exclude` that already lists `PLAN-u92-merge.md` / `REVIEW-BRIEF.md` / `REVIEW-RESULT.md` — it
should be added there, or the report dropped, before merging to dev, so `test_repo_tidy` is honest. Also
correct the report's "1 failed" to "2 failed (metal env artifact + task-file tidy)".

**L2 — the metal env test fails for the documented reason only.**
`tools/test_maya_metal.py:304` `assertNotIn("CUDA_VISIBLE_DEVICES", env)` fails here because this no-GPU run
exports `CUDA_VISIBLE_DEVICES=""` into the copied env (confirmed in the traceback). `serve/server.py` (its
subject) is byte-identical to dev (`git diff` empty), so it is an artifact of the run's no-GPU rule, not a
regression — the report's open question 5 stands, CI (which does not export the var) stays green.

### Nits

**N1 — `glm_verify_commit_test` models the loop instead of exercising it.**
`tests/glm_dsa/glm_verify_commit_test.cpp:29-61` re-implements the post-fix commit loop (`run_verify_commit`)
and asserts the invariants (keep = 1+k on a stop, `y2 = -1`, `last_tok` updated); it does not call
`decode_dflash` / `decode_spec_pipe`, so a divergence between the model and the real loop (e.g. someone
re-adding `++kept` on `!more`) is not caught by this test. The production rule is otherwise correct (see
"Verified" below) and its real coverage is the manager's GPU card smoke #1. Acceptable as a rule-pin, worth a
comment that it is a model.

**N2 — `cmake/glm_dsa.d/80-verify-commit.cmake` is inert, so that test is not auto-run by CMake.**
The `glm_dsa.d` chain is referenced nowhere (`grep glm_dsa.d` → no hits), matching the report ("the .d
registration chain is off here since M1"). `win_pin_plan_test` is registered for CTest
(`CMakeLists.txt:1769-1773`), but `glm_verify_commit_test` only via the dead `.d` file, so here it runs only
through the manual `g++` line. Confirm CI's `tests.yml` runs both new c++ lines, as it does the other
hand-run c++ tests.

**N3 — taken changes with no CPU coverage here (expected).** The GLM commit (`glm_dflash.cu:2027-2037`,
`glm_mtp.cu:964-977`), the ling `stage_for` clamp (`ling_model.cu:3158-3162`, sites 3278/3311/5645/5676), and
the hy4 AMD shuffle (`hy4_kernels.cu:3069-3073`) have no CPU unit test here — they are GPU/ROCm paths covered
by the report's card smokes #1/#2/#3 and the compile gate. Flagging so the manager is sure none is skipped.

## Verified correct (the parts the brief calls out)

- **GLM verify-window commit (`c30fa1da3`).** On termination the old loop did `if (!more || force_tok_>=0)
  { ++kept; break; }`, so on `max_new`/stop mid-window it committed `keep = 1+(i+1)` rows while only
  `out[0..i]` were emitted — advancing the KDA/DSA/NextN state one token past the conversation, which is the
  next-request divergence. The fix (`glm_dflash.cu:2030` / `glm_mtp.cu:967`) breaks on `!more` **without**
  `++kept` (`keep = 1+i` = tokens emitted), keeps the `++kept` only for the forced-token path (which then
  emits `y2` and stays at `1+(i+1)` — still equal to emitted), sets `last_tok_` to each emitted token, and
  computes `y2 = -1` when `!more` (`glm_dflash.cu:2037`, `glm_mtp.cu:974`). `window_commit(keep)`,
  `D.inject(N, N+keep)` and `mtp_hx_pos_ = N+keep-1` now all track the emitted count. Correct.
- **ling `stage_for` (#1398).** `fit = gp.stage_bytes / l.blob` clamps `fs.n_stage`
  (`ling_model.cu:3158`); the kernel honours `fs.n_stage` (`hy4_kernels.cu:3552`) and reads past-slot misses
  in place via `eptr[m] = hptr[m]` (line 3560). All four `fetch_resolve_fast` sites are clamped; passing
  `stage_for(gp,l)` by value is safe because `src/dst/nf/eptr/who` are shared device pointers the kernel
  writes through, and `fetch_copy(gp.fxs, l.blob, …)` consumes the populated shared ring with `n_used*blob ≤
  stage_bytes`. No overrun, bits identical.
- **hy4 #1384 AMD scan.** The fix only changes the `if (tid < 8)` scan: CUDA keeps `__shfl_up_sync(0xffu,…)`
  (the 8 active lanes match the mask), AMD switches to `__shfl_up(wa, o, 8)` (full-wave width, the partial
  mask is what traps) — `hy4_kernels.cu:3069-3073`. The CUDA line is unchanged, so NVIDIA is byte-identical.
- **Inkling 2 no-think (`f2667d08f`).** `ik2_may_be_note` (`frontend.py:1251-1255`) only relaxes the hold:
  the release condition becomes `"\n" in s || len>=IK2_NOTE_MAX || !ik2_may_be_note(note)`
  (`frontend.py:1339`), a strict superset of dev's, so it never holds something the old code released; a
  note-opening answer is held exactly as before. The branch runs only when `self.note is not None`, which
  requires the note prefill, so the feature-off path never calls it. `test_inkling2_nothink` (19) covers
  both the new early-stream and the still-held note case.
- **Windows pinning block.** `win_pin_plan.hpp` is included and the glm_fast_path block + `win_steps` are
  all inside `#if defined(_WIN32) && !defined(MAYA_USE_HIP)` (`glm_fast_path.cu:70,2335-2337,2347-2395,
  2397-2465`); on Linux the `if (win_steps){…} else` region is removed whole, leaving the original
  `for (tries…)` — byte-identical on our fleet. `win_steps` is set/read only inside the same guard; the
  adaptation drops the `maya::core::hlink` ask (the tree carries no such helper; documented at
  `glm_fast_path.cu:2403`).
- **Held / kept files byte-identical to dev** (`git diff 23ce82cdf..HEAD` empty for): `src/ik2/
  {ik2_main.cu,ik2_kernels.cu,ik2_kernels.cuh,ik2_draft.cu,ik2_draft.hpp,ik2_rdna.inc}`, `serve/server.py`,
  `VERSION`, `README*.md`, `docs/{SETTINGS,INKLING2}.md`, `hf_badges.py`, `generate.cpp`.
- **Generated file: nothing owed.** `serve/qfn_engine.py`, `engines/qfn/`, `third_party/` have an empty diff,
  so `tools/saguaro/extract_qfn_engine.py` was correctly not re-run.
- **The four `src/ik2/ik2_rdna_{pf,iq,rg,at}.inc` are truly dead:** nothing includes them, no CMake GLOB
  matches `src/ik2/*.inc` (`hip_backend.cmake:137` and `CMakeLists.txt:1108` glob `.cu`/specific `.inc` only),
  `check_hip_compat.py:22` reads `*.cu/*.cuh/*.cpp/*.hpp/*.h` not `.inc`, `check_pre75` counts only `.cu`.
  They keep upstream's bare `IK2_RDNA_*` comment spellings; `docs/DIVERGENCE.md:776+` records the rule that
  the u92b port renames them with their readers.
- **Rename layer:** `MAYA_SYCL_MAX_ALLOC_MB → SAGUARO_SYCL_MAX_ALLOC_MB` (`cuda_runtime.h:99-104`),
  `SAGUARO_GLM_RAM_GB` / `SAGUARO_IK2_PIN_ROOM_MB` / `saguaro-ik2` hand-applied; `MAYA_USE_HIP`/`MAYA_LAUNCH`
  /CMake-option spellings kept. `--check` exit 0.
- **No new threads / locks / stdout interleaving** from the taken code: the new lane lock is in
  `Lane::set_active → set_limit` (`hy4_lane.cpp:166-170,428-431`, a single non-nested `std::mutex`), but
  `set_active` is uncalled; the new stderr lines are Windows-gated. No secrets, no absolute paths outside the
  repo, no merge-conflict markers (`grep '<<<<<<<|>>>>>>>'` clean).

## GPU work that stays the manager's (not run, not built here — no nvcc/hipcc on this box)

Compile gate + card smokes per `REPORT-u92-merge.md` "Card smokes the manager owes": saguaro-glm load+answer
plus the mid-verify-window stop→next-request check (F: the commit fix's real test); saguaro-ling
`--drafting auto` experts-in-RAM past ~1,600 tokens on a card below the weights (#1398) + trunk regression;
saguaro-hy4 AMD first DFly2 draft (`tests/hy4_kernels_test` model-sized case) + HIP build of `hy4_kernels.cu`;
saguaro-ik2 load+answer **on the CPU lane** (revised M1 — not a no-op); Inkling 2 thinking-off first-token
stream; saguaro-ds4 / saguaro-mm3 load+answer; saguaro-qfn sm_75 build+load+answer (unchanged); the
`ik2_rdna_*_test` GPU targets are intentionally absent; the Windows `glm_fast_path` block and
`win_pin_plan` are compile-only on Linux and a real Windows+NVIDIA PC item.
