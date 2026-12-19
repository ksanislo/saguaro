# REVIEW-RESULT.md - batch-primary-device

VERDICT: MERGE

Read-only review of `git diff 7dba610841c1a30349baf8c5732c5ce4e9098f46..HEAD` against PLAN-batch-primary-device.md
and REPORT-batch-primary-device.md. The work under review is the three commits on top of int-14j (683ae63b7):
b91203f3e (the fix), 75f661116 (the CPU source test), 6f2454e3e (the report). The 92-commit range from 7dba6108
carries the already-reviewed int-14j history; the delta this task adds is four files - generate.cpp +28/-18,
CMakeLists.txt +8 (purely additive), batch_primary_device_test.cpp +335 (new), REPORT +106. Authorship Ken Sanislo,
no Co-Authored-By / Claude-Session / Assisted-by trailers, no upstream. Tree clean at HEAD 6f2454e3e.

## What the change does

`eslot_dev` is defined once beside bslot_ss's declaration (engines/qfn/src/program/generate.cpp:6931):
`auto eslot_dev = [&](size_t k) { return k == 0 ? primary_device : stages[k - 1]->dev; };`. Its stage-0 return
changed from the literal 0 to `primary_device`, moving all 88 call sites at once - the 72 that already asked it and
the 16 that were spelled inline (slot_drop :7015, the carve :7064, the host-fit loop :7537, init_slots :12681, the
state_print/state_note debug paths :13471/:13500/:13514, direct_slot_copy's sync_all :17015 and copy loop :17031,
the batch-slot restore :19340, the device_sync loop :20868, kv_fingerprint :25515, PFMULTI's `OnDevice on0` :29185,
and the three `dev_of(k)` sites :29213/:29233/:29265). The two old inline definitions - the literal-0 `eslot_dev`
(base :17053) and the `dev_of` lambda (base :29200) - are removed, replaced by pointer comments.

`primary_device` is declared at :3836 (reads SAGUARO_PRIMARY_DEVICE, `n > 0 ? n : 0`), before the helper at :6931,
so it is in scope. A layer split requires primary 0 and is refused otherwise (:3907), so the layer-split path keeps
primary 0.

## Findings by severity

### Correctness - none

- The helper is correct. `primary_device` (>= 0) is made current for stage 0's slot scope via OnDevice; OnDevice
  (engines/qfn/include/strata/core/on_device.hpp:12-16) switches only when `device >= 0` and restores the caller's
  device, so a stage-0 slot now carves/syncs/copies on the primary, matching the main session's carve
  (`OnDevice on0(primary_device)` at :6703) and the engine's `cudaSetDevice(primary_device)` at :4467.
- No literal-0 slot path remains. Verified by grep on the fixed tree: zero `k == 0 ? 0 : stages[k - 1]->dev`, zero
  `OnDevice <n>(0)`, zero `dev_of`. The only two `k == 0 ? 0 :` left are layer bounds (`->lb`, :7065 and :17156),
  not devices - correct to leave.
- The other `stages[k - 1]->dev` sites the fix did not touch are all legitimate and disclosed by the report:
  - :8738 `back_whole(*u, dev)` already selects `primary_device` for stage 0 (the back_whole caller the report names
    at :7846); back_whole takes its card as a parameter (:7840), so no helper needed.
  - :14280 `main_writers` and :21988 `slot_writers` use `ver.device()` / `stage_verifier(0).device()` - the verifier
    carries its own card.
  - :14320 and :22440 use `OnDevice(k == 0 ? -1 : ...)`; OnDevice's `device >= 0` guard (on_device.hpp:14) makes -1
    the "no switch" sentinel, not card 0.
  - :23030/:23253/:23265/:23345/:23373/:23398/:23496/:24091 are the admission subsystem's `adm_main_dev`, a dynamic
    `cudaGetDevice(&adm_main_dev)` capture at adm_run's entry (:24785), not a literal 0 - the report's Open 2,
    correctly out of scope for this plan and flagged for the on-card tester.

### Feature OFF - unchanged (byte-identical paths)

With SAGUARO_PRIMARY_DEVICE unset, `primary_device` is 0 (:3836-3840), so `eslot_dev(0)` returns 0 - exactly the old
literal. A layer split requires primary 0 and is refused otherwise (:3907). Both configurations are therefore
byte-identical to before the fix. The diff touches no other code path.

### Locks / threads / stdout

The diff adds one value-capturing lambda and replaces device expressions at call sites. No new lock, no nested
acquire of a non-reentrant lock, no thread change, no new stdout write - no interleaving surface added.

### Generated file

serve/qfn_engine.py is untouched (`git diff --stat 683ae63b7..HEAD -- serve/` and `-- serve/qfn_engine.py` are
empty). The diff changes no generated source, so no generator run is owed.

### Tests really exercise the change

batch_primary_device_test (engines/qfn/src/program/batch_primary_device_test.cpp, +335) is a CPU source test in the
park_stage0_device_test @rule style; it reads generate.cpp (via SAGUARO_GENERATE_CPP, CMakeLists.txt:2614-2615) and
pins the helper's shape, the absence of the bug's shape, and that the plan's named sites (init_slots, persist_slot's
sync, direct_slot_copy, copy_from_slot) select the helper. Re-ran first-hand, CPU only:
- On the fixed tree: 31 checks OK (scratch/build-qfn/batch_primary_device_test, `ninja: no work to do` - current).
- Against the base (scratch/review-base-generate.cpp, byte-identical to 683ae63b7's generate.cpp): FAIL at the
  helper-shape check ("eslot_dev selects the primary for stage 0..."), rc 1 - the test has teeth.
- All four mutants (scratch/m1..m4.cpp) each fail their own pin: m1 (carve reverted) and m3 (persist_slot sync
  reverted) -> "no literal-0 stage device expression remains"; m2 (helper reverted to 0) -> the helper-shape check;
  m4 (init_slots' OnDevice removed) -> "generate.cpp:12681 init_slots is under an OnDevice selecting eslot_dev".
No assertion was weakened or inverted; the test file is a pure addition.

### Paths / secrets

No absolute paths outside the repo and no secrets in the diff (grep for /data, /tmp, /opt, /home and
password/secret/token/api_key over the changed files is clean; the only /opt path is the documented venv python in
the report's prose, not code).

## Plan conformance

| # | PLAN requirement | Status |
|---|------------------|--------|
| 1 | Find the 1.3.12 literal-0 stage-0 sites in 1.4 (carve, eslot_dev, persist_slot's sync, copy_to_slot, init_slots) | done - b91203f3e; the report's "Cause"/"Paths audited" maps each to its 1.4 seat (carve :7064, init_slots :12681, direct_slot_copy :17015/:17031, persist_slot's sync; copy_to_slot went with p3-delete-solo-session, its successors covered) |
| 2 | Make stage 0 = the primary everywhere, one helper | done - b91203f3e; one `eslot_dev` at :6931, stage-0 return `primary_device`, all 88 call sites routed through it, the two old inline definitions removed |
| 3 | A CPU test like park_stage0_device_test | done - 75f661116; batch_primary_device_test.cpp (+335), @rule style, CMake-registered (CMakeLists.txt:2609-2616, purely additive), 31 checks OK, fails on base, four mutants each fail their own pin |
| 4 | Check: qfn ctest | done - REPORT:59-65; scratch/qfn-ctest.log shows 316 tests, 73% passed, 85 failed, every failure environmental (80 GPU-device "no CUDA-capable device" + the known ggml_tq_overlay CONFIGURE_DEPENDS, platform_memory mlock, ple_reader timing, the host-NUMA pool_cores/pool_tasks pair). No GPU/engine run. generate.cpp compiles only into the `strata` target (CMakeLists.txt:1392); the failing tests link strata_core/strata_kernels, so none can come from this diff |
| 5 | Check: serve suite | done - REPORT:69-76; scratch/serve-suite.log and serve-suite-2.log both "Ran 2460 tests ... FAILED (errors=2, skipped=24)". The two errors are test_load_crash.RealCrash (:348) and test_starting.RealStart (:458), both subprocess.TimeoutExpired on the wrapper's SIGINT in the full-suite context. Re-ran each standalone on this host: both pass (1.7 s and 2.3 s). The diff touches no Python and drives no C++ binary, so this is a suite-level load/timing interaction, not this change - the report's Open 1, correctly flagged for the manager |
| 6 | Check: CUDA sm_75 build | done - REPORT:80-83; scratch/sm75-build.log: 894/895 actions, saguaro-qfn linked, 0 `error:`, 34 `warning:` (the pre-existing YaRN -Waddress at generate.cpp:19530 among them). The strata object is newer than the source, so the build reflects the current HEAD. Built, never run (no GPU here) |
| 7 | Check: HIP syntax check | done - REPORT:84-87; the report's rocm-7.1-syntax + ggml run (97/97 clean for gfx1201) plus ROCm clang -fsyntax-only on generate.cpp (0 errors, with a negative control) and g++ -fsyntax-only. tools/check_hip_compat.py re-run here: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline PTX..."). GPU code built/syntax-checked only, no GPU run |
| 8 | REPORT-batch-primary-device.md | done - 6f2454e3e; the report names the cause, the one-helper fix, the audited paths, the tests with their numbers, and three honest Open items (the two serve timeouts, the admission `adm_main_dev` dynamic capture, the on-card exercise owed to the manager) |

All eight rows done. No required item is missing or deferred, so the verdict is not forced to FIX-FIRST.

## Open items (disclosed by the report, not held against the coder)

1. The two serve shutdown timeouts (test_load_crash, test_starting) reproduce only in the full-suite context and pass
   standalone (re-verified here); the diff touches no Python. Whether that is a host/suite interaction or an int-14j
   regression is the manager's call - independent of this task.
2. The admission subsystem's `adm_main_dev` is a dynamic `cudaGetDevice` capture (:24785), not a literal 0, so it is
   not this plan's bug; the on-card run should confirm the admission thread's current device at adm_run's entry is the
   primary. Low risk - flagged for the on-card tester.
3. On-card exercise of the fix is owed to the manager (nothing here touched a GPU): --batch with
   SAGUARO_PRIMARY_DEVICE != 0 on a real card, and the 80 GPU-device ctest tests.

## GPU work owed to the manager (none run here)

- The 80 GPU-device ctest tests (no GPU on this host).
- On-card run of --batch with SAGUARO_PRIMARY_DEVICE != 0: stage 0's slots carve on the primary, and the
  conversation save/restore/slot-copy paths run cross-card-free.
- Confirmation that the admission thread's current device at adm_run's entry is the primary (Open 2).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the job adds no
runtime/engine/spec surface - it changes which CUDA device a slot scope selects, verified directly by grep and by
the source test).

## Review hygiene

REVIEW-RESULT.md is the only file written; no code edited, nothing committed but this file. No GPU/engine/
nvidia-smi run; CPU-only verification throughout (the new test module re-run, the two serve tests re-run standalone,
check_hip_compat re-run, mutants and base re-checked). Relative paths only; no cd, no git stash, no pkill -f/pgrep -f;
no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines. tools/review_lint.py OK.