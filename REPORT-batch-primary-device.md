# REPORT-batch-primary-device - --batch's stage-0 slots carve on the primary card, not on the literal 0

saguaro/q1-batch-primary-device on saguaro/q1-int-14j (683ae63b7); two commits: b91203f3e (the fix),
75f661116 (the test). Plan PLAN-batch-primary-device.md. This closes the Open item REPORT-park-stage0-device.md
left: "--batch with SAGUARO_PRIMARY_DEVICE != 0 creates stage 0's slots on card 0 (:7223, eslot_dev,
copy_to_slot, init_slots :12828)."

## Cause

One card, no layer split, a primary that is not 0 (SAGUARO_PRIMARY_DEVICE): the main session is carved on the
primary card - the engine's cudaSetDevice(primary_device) at :4467 and the session's OnDevice on0(primary_device)
at the carve, :6703 - but every --batch slot path for stage 0 selected the literal card 0. Stage 0's slots back
the main session's conversation (the serve answers live in the slots, PLAN-solo-loop-removal), so with a primary
that is not 0 the slots' carve, the per-card budgets, the syncs, the slot copies and init_slots all went to card 0
while the session was on the primary: a cross-card carve/sync, or a carve on the wrong card. The device was spelled
inline at each site (`k == 0 ? 0 : stages[k - 1]->dev`, or a local `dev_of` lambda doing the same, or a bare
`OnDevice(0)`), and the one helper that did exist - `eslot_dev` - returned the literal 0 too, so there was no
single place the stage-0 card came from.

## Changes

- b91203f3e - the fix, one helper. `eslot_dev` is now defined once beside bslot_ss's declaration, :6931:
  `auto eslot_dev = [&](size_t k) { return k == 0 ? primary_device : stages[k - 1]->dev; };`. Stage 0 returns
  primary_device (the engine's own device - :3836's read of SAGUARO_PRIMARY_DEVICE, set current at :3841/:4467);
  later stages keep their stage's card. The helper's stage-0 return changed from the literal 0 to primary_device,
  which moves every one of its 88 call sites at once - the 72 that already asked it (the per-card
  qsa_slot_budget / vmm_granularity / vloan / broker / elastic machinery) and the 16 that did not, spelled inline
  and now routed through it: slot_drop :7015, the carve :7064, the host-fit loop :7537, init_slots :12681, the
  state_print/state_note debug paths :13471 :13500 :13514, direct_slot_copy's sync_all :17015 and its copy loop
  :17031, the batch-slot restore :19340, the device_sync loop :20868, kv_fingerprint :25515, PFMULTI's
  `OnDevice on0` :29185, and the three `dev_of(k)` sites (zero_slot, the mix visit, the memcpy :29213 :29233
  :29265). The two old inline definitions - the literal-0 `eslot_dev` (:17062) and the `dev_of` lambda (:29210) -
  are removed, replaced by pointer comments to the one helper. A layer split requires primary 0 (refused at :3907)
  and every run without SAGUARO_PRIMARY_DEVICE keeps 0, so both are byte-identical to before; later stages' slots
  stay on their stage's card. generate.cpp +28/-18.
- 75f661116 - the CPU source test, batch_primary_device_test (engines/qfn/src/program/batch_primary_device_test.cpp,
  +335), in park_stage0_device_test's @rule style (strip/analyze/lambda_region/calls/decl_lines/depth_at/encloses/
  under, the enclosure followed character by character), CMake-registered after conv_identity_test
  (engines/qfn/CMakeLists.txt +8, purely additive, SAGUARO_GENERATE_CPP). 31 checks OK on the fixed tree; it fails
  against the base at the helper-shape check (scratch/base-generate.cpp), and four mutants (scratch/m1..m4.cpp)
  each fail their own pin - the carve reverted, the helper reverted to 0, persist_slot's sync reverted, init_slots'
  OnDevice removed.

## Paths audited

Fixed: the 16 sites above, plus the 72 pre-existing eslot_dev call sites the helper-body change covers. grep
confirms zero `k == 0 ? 0 : stages[...]->dev`, zero `dev_of`, zero `OnDevice <n>(0)` left, and exactly one
eslot_dev lambda (:6931).
No change needed: back_whole :7840 (takes its card as a parameter; the caller passes primary_device, :7846); the
admission subsystem's `adm_main_dev` (:22350, the eight `k == 0 ? adm_main_dev : stages[k-1]->dev` sites :23030
:23253 :23265 :23345 :23373 :23398 :23496 :24091) - a dynamic capture, `cudaGetDevice(&adm_main_dev)` at adm_run's
entry :24785, not a literal 0 (see Open 2); ver.device()/stage_verifier(0).device() (the verifier carries its own
card); slot_mtp (mtp.device()); the two `k == 0 ? 0 : stages[k-1]->lb` matches (:7065 :17156) are layer bounds,
not devices.

## Tests

- batch_primary_device_test: 31 checks OK (ctest #260 in the qfn run).
- engines/qfn ctest (CUDA arch 120 build, scratch/build-qfn, GPUs hidden with CUDA_VISIBLE_DEVICES=, TMPDIR under
  scratch/): 316 tests - 201 passed, 30 skipped (the four known no-AVX-512 skips among them), 85 failed, every one
  environmental: 80 GPU-device tests ("no CUDA-capable device is detected" - no GPU on this host), ggml_tq_overlay
  (CMake 3.31 rejects script-mode CONFIGURE_DEPENDS at strata_ggml_tq_overlay.cmake:73), platform_memory_test
  (mlock failed - raise ulimit -l), ple_reader_selftest (a read not held back, reproduces alone), and the known
  host-NUMA pair pool_tasks_test (Timeout) / pool_cores_test (Failed) that int-14i recorded one for one. No GPU or
  engine run.
- No-regression: git diff base..HEAD is three files - generate.cpp +28/-18, CMakeLists.txt +8 (purely additive),
  batch_primary_device_test.cpp +335 (new). generate.cpp compiles only into the strata executable; the failing
  tests link strata_core/strata_kernels, so none of the 85 can come from this diff.
- serve suite (python -m unittest discover -s serve -t ., the house venv /opt/llm/saguaro/.venv/bin/python): 2460
  tests - 2458 passed, 2 errors: test_load_crash.RealCrash.test_a_direct_start_stands_with_the_crash_page (:348)
  and test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config (:458), both
  subprocess.TimeoutExpired on the wrapper's SIGINT shutdown (p.wait(15)). Both reproduce across two full-suite
  runs (one under build load, one idle) and both pass standalone (3.5 s) - a suite-level load/timing interaction,
  not this change: the diff touches no Python, the two tests drive a fake Python engine (dying_engine.py) through
  the real StrataEngine (no C++ binary), and server.py/qfn_engine.py's generate.cpp references are comments.
  Flagged for the manager (Open 1).
- Meta-checks all green: check_env_ban rc 0 (3127 reads / 2273 pairs, unchanged), gen_region_map --check rc 0,
  gen_env_switch_table --check rc 0, test_repeatable_switches 5 OK, check_non_linux rc 0 (33/33, the tool's two
  documented SKIPs), check_hip_compat rc 0 and test_hip_compat 10 OK.
- CUDA sm_75 build (nvcc 13.1, -DCMAKE_CUDA_ARCHITECTURES=75, scratch/build-sm75, -j 16): rc 0, all 894 actions,
  saguaro-qfn linked (117 MB); 0 errors and 34 warnings - the same pre-existing set the arch-120 build carries
  (the YaRN -Waddress at generate.cpp:19530 among them, present in both builds), so none is from this diff. A
  ninja re-run says "no work to do". The binary is built, never run (no GPU here).
- HIP syntax check (the plan's command, rocm-7.1-syntax + ggml 3cf03257, -j 16): 97 of 97 clean for gfx1201, rc 0.
  ROCm clang -fsyntax-only on generate.cpp itself (gfx1201, -nogpulib, the hip_compat layer, SAGUARO_USE_HIP=1):
  0 errors, rc 0 - with a negative control (a planted `return ;` gives rc 1), so the check has teeth. g++
  -std=c++20 -fsyntax-only on generate.cpp: rc 0.
No GPU or engine run; GPU code was built and syntax-checked only.

## Open

1. The two serve shutdown tests (above) time out only in the full-suite context on this host and pass standalone;
   the diff touches no Python and drives no C++ binary. Whether that is a host/suite interaction or an int-14j
   regression is the manager's call - it is independent of this task either way.
2. The admission subsystem's `adm_main_dev` (:24785's cudaGetDevice at adm_run's entry) is a dynamic capture, not
   a literal 0, so it is not the bug this plan fixes; it resolves to the admission thread's current device, which
   is the primary while the serve/admission loop runs with the session's card current (the engine sets it at
   :4467). The runtime thread/device state is not verifiable on CPU: if the on-card run shows the admission
   thread's current device at adm_run's entry is not the primary, those eight sites would need the helper too.
   Low risk - the admission serves the main session, on the primary - flagged for the on-card tester.
3. On-card exercise of the fix owed to the manager (nothing here touched a GPU): --batch with
   SAGUARO_PRIMARY_DEVICE != 0 on a real card - stage 0's slots carve on the primary, and the conversation
   save/restore/slot-copy paths run cross-card-free. The 80 GPU-device ctest tests and the batch slot paths'
   on-card run are the card job.

No card time, no tags, no VERSION change. Base + two commits only; the tree is clean.