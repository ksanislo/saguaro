# Issue #1 — two Tesla P40s on Ivy Bridge: what this branch changed (PLAN-i1-issue1-pascal)

The reporter runs Qwen3.8-Flash-Next (Q8_0, 256K, 24/24 layer split) on two P40s (capped at 125 W) in a
container, on a pair of Xeon E5-2697 v2 (AVX1 only), building the engine by hand. Everything they hit is
addressed below; each numbered item is its own commit, and the code review's two blockers got their own fix
commits (see "Review fix pass"). **Nothing in this branch ran on a GPU** — every test module run here is
CPU-only; the GPU tests the branch needs are listed for the manager at the end.

## The items, one commit each

1. **Build on Pascal (e080bdd19).** Checked what `./saguaro.sh --setup` actually does on an all-sm_61 box: it
   already finds a CUDA 12.x toolkit (`nvcc_range` puts the ceiling at 13.0 for pre-75 archs, `pick_nvcc`
   refuses a CUDA 13 it found, `toolkit_hint` names NVIDIA's `cuda-toolkit-12-8` and Ubuntu's
   `nvidia-cuda-toolkit`), passes the cards' `sm_61` (the top CMakeLists' all-below-sm_75 branch), picks
   `g++-12` for CUDA 12.0, and `compile_vision_qfn` builds the picture reader native
   (`-DSAGUARO_PORTABLE=OFF`). The gap it had: it never named the **CPU ISA floor** on that branch (native =
   whatever builds the host; the reporter's hand line used `-DSAGUARO_ISA_FLOOR=avx`). New `qfn_isa_floor`:
   `avx` on a CPU without AVX2, `none` below AVX, nothing with AVX2 — rides into the top project as
   `-DSAGUARO_QFN_ISA_FLOOR`, which the all-below-sm_75 branch passes to engines/qfn; `setup.py` grows
   `cpu_avx1()`. `tools/qfn/build.sh` — the internal T4 script the reporter still reached for — takes
   `--cuda <toolkit folder or nvcc>` and `--arch <list>` (both wired through the engine AND the vision
   configure) and refuses sm_6x/sm_70 on a CUDA 13 toolkit before anything runs, with the reason and where
   12.x lives.
2. **Planner and Pascal (b39a3dfc0).** `qfn_fit._cc` now reads every written form of a card's compute
   capability: the setup's compact `"61"`, hand-written `"6.1"`, float `6.1`, `"sm_61"` (the old split on
   `.` turned `"6.1"` into 6 and silently dropped `PASCAL_ENV` — exactly the reporter's hand-called `plan()`
   case); dotted `"12.0"` → 120; gfx/empty still 0. Their open question — does the *setup's* detection fill
   `arch` for a P40 — is now answered end to end in a test: `S.gpus()` over a mocked nvidia-smi P40 pair
   gives `arch "61"`, and `QF.plan` over exactly those cards carries the Pascal env (a P100's 6.0 too).
3. **--report with a hand-built engine (3b0c4d770).** "Engine build: not compiled yet" and "model ? (?)"
   became: with no build stamp here, each config's `exe` is named — path, size, date, its own `--version`
   line (strata answers before touching a GPU), and its build folder where a CMakeCache sits beside it; the
   model word comes from the config's `model_name` or from `general.name` of the GGUF the args point at
   (`--native`, then `*.gguf` in or beside `--pack`), quant split off by `maya_quants`' own suffix rule,
   marked "named by its GGUF".
4. **The ~10 GB of hidden `.*.tmp` files (1691601cc).** The writers rename on success
   (`.<name>.<hex>.tmp` in `conversation_file.cpp`, `<name>.<hex>.tmp` in `session_log.cpp`) and the
   session-dir scan reads `.session` / `.session.log` only, so a killed server's half-written tmp files sat
   there forever. `clean_stale_session_tmp` now runs at every (non-lazy) engine start, before the spawn:
   removes `*.tmp` older than this server process started that no process holds open (a `/proc` fd scan;
   measured 0.16 s over 1245 pids), and prints the one line "sessions: cleaned N old .tmp files a killed
   server left (X GB freed) in …". `serve/qfn_engine.py` re-extracted via `tools/saguaro/extract_qfn_engine.py`
   (never edited by hand), so both the standalone QFN server and the shared dashboard server sweep.
5. **The weight arena right after another CUDA process exited (36876f923).** `arena_malloc_wait` in
   generate.cpp: only after a first `cudaMalloc` fails with out-of-memory, retry every 500 ms up to ~20 s,
   stop early once `cudaMemGetInfo`'s free figure stops rising (room that stopped arriving is held by a live
   program — the caller's usual line then names it with fresh figures), and log every step ("waiting up to
   20 s for the driver to finish freeing a just-exited process's memory …", "free VRAM rising: X → Y MiB",
   "the memory arrived after N s"). Wired at both sites that produced their stop: the one-layout weight
   arena and each layer-split stage's (`layer split, CUDA1 weights: …` was their exact line). The whole
   `generate.cpp` compiles with CUDA 13.1 / C++20 here (a CPU-side compile of device code — no card touched).
6. **--bench "not quiet" names the process (c0805674e).** Inside a container nvidia-smi's compute apps are
   `[Not Found]`, so "GPU 1 is in use (pid 255188 [Not Found])" left them guessing at their own idle 148 MiB
   ComfyUI. `proc_said`: a pid visible here takes its own `/proc/<pid>/comm`; one that is not says
   "a process outside this container, pid 255188, 148 MiB in use".
7. **The stall guard aborting during 8K reads — nothing built (the plan's rule).** Investigated only. The
   engine's stall report (`stall_report`, issue #31/#1425/#1629) already prints the stalled stage, layers
   served since the last step, the VRAM free when the request began (with the #2065 LOW warning for sysmem
   paged down to a few tok/s), the pool/verify/pipeline diagnostics, disk-wait threads and major page
   faults. Their cold-page-cache 8K reads on the PCIe-adapter NVMe fit the known slow class (the help even
   says one prompt chunk's rows can exceed the 60 s watchdog; `--ple-io direct` can stall minutes, #605) —
   no single clear code cause to fix on a guess. The b1 branch's stall instrumentation names the waiting
   primitive next time it happens; whatever it prints is worth an issue line.
   Two points the re-review asked to have on the record.  First, the guard does count the PLE row reads as
   progress: `file_tier_activity` (generate.cpp:1773-1800) sums major page faults plus /proc/self/io's
   read_bytes every second, and while the file tier advances the watchdog grants up to
   `SAGUARO_WATCHDOG_IO_S` (default 10x the 60 s limit, #1407) - a cold-cache 8K read that keeps faulting
   or reading is slow, not stuck, and cannot trip the guard; a true hang still does.  Second, the lead's
   other half - the setup's --calibrate / first start measuring --ple-io direct vs mmap vs ram and picking
   the fastest that fits RAM - is deliberately not built here, and this is where that is said: the engine's
   own history is the reason (#1984/#1971/#2040 - the "on no platform is the switch made on its own"
   comment at generate.cpp:4737: mapped reads stalled Windows prompts and measured 7x slower on a SATA
   SSD), today's warn-and-keep-direct is exactly the plan's "today it only warns and keeps direct", and a
   measure-and-pick on the actual machine at calibrate time is the safe design but needs its own
   implementation - a follow-up, outside this issue.
8. **Pascal is not "second class" anywhere users read it (887fce653).** saguaro.py's setup text (intro,
   card list, refusal, the pre-75 warning — which now quotes their own row: "the issue #1 box of two Tesla
   P40s answers Qwen3.8-Flash-Next at 30.8 tokens/s (Q4_K_M, 256K, layer split, the cards capped at 125 W)"),
   the ik2/ling refusals, docs/SETUP.md, docs/MODELS.md, docs/LING.md. CHANGELOG.md and the 1.2.8 release
   notes stay as history. Honest caveats kept: "Volta and newer are the validated tier", and the engines
   never measured on a Pascal card still say so.
9. **The manual-build trail leads back to the setup (723ef61a3).** `tools/qfn/build.sh`'s header opens with
   "OUR internal build script … USERS build with the setup"; docs/SETUP.md gains table rows for `--nvcc
   PATH` (it had none), `--cuda-arch N,M` and `--isa-floor auto|avx|none` — the last two are new setup
   switches (name the architectures for a cross-build — toolkit rules follow the named list; say the ISA
   floor directly) — plus a "Building without the setup" note in the common-stops list.

## Review fix pass (REVIEW-RESULT.md: verdict FIX-FIRST → both blockers fixed)

The review of f670c18..bb324e9 found two real bugs on top of the nine items; both are fixed, each committed
with a test that provably fails on the old code. CPU-only again — no GPU in this pass either.

- **Blocker 1 (44d891f6e): `--isa-floor`'s default `auto` reached the engine configure.** `qfn_isa_floor`
  returned its `given` argument verbatim and the argparse default is `"auto"` — on the all-sm_61 path (the
  reporter's box) that became `-DSAGUARO_QFN_ISA_FLOOR=auto`, and engines/qfn's guard
  (engines/qfn/CMakeLists.txt:45-46) FATAL_ERRORs anything but empty / `avx` / `none`: the hand-off
  command below (#4) would have died at the engine configure, and the `cpu_avx1` probe — item 1's whole
  fix — never ran on the setup path. `"auto"` now means the probe. The new test drives `build_step` with
  the argparse default over a mocked P40 pair (the gap the 168 green had: none called `build_step`): the
  configure line carries `-DSAGUARO_QFN_ISA_FLOOR=avx`, never `=auto`; reverting the fix makes the test
  print the exact bad flag.
- **Blocker 2 (de27c5da1): the arena wait never armed its own early stop.** `arena_malloc_wait` declared
  its `told` flag and never set it — the "room stopped rising" break could never fire (the full 20 s even
  against a live holder, the reporter's idle ComfyUI), the first OOM line printed every 500 ms, and the
  "free VRAM rising" line was unreachable; the old test's regexes passed regardless. The first print's
  block now raises the flag; the same pass times the "the memory arrived after N s" line at the print
  (it printed a reading up to one sleep stale). The grown test catches the whole shape.
- **Nits (c6abb2305):** a `--cuda-arch` typo refuses in one line (build.sh's wording is the model; no
  ValueError traceback); the bench's container phrasing stays off Windows boxes (`proc_said` gained
  `container=False`); the last "Pascal second class" comment outside the kept history files (the Windows
  saguaro-ling one at CMakeLists.txt:1413) is reworded. Left as the review left them: the two-token
  `--session-dir` engine-arg convention and the extractor's comment-join artifact.

## CPU tests run on this branch (one module at a time; no GPU)

- `tools/test_qfn_build_sh.py` (new) — 9 OK: fake nvcc 13.1 / 12.8 drive the `--cuda` / `--arch` pairs
  (refusal text and the 12.x pointer, the 12.8 pair passing the gate, mixed lists, folder-or-binary
  `--cuda`, bad arch, `--help`, the header note).
- `tools/test_setup_qfn.py` — 169 OK (grew PascalBuild's floor checks, PascalDetection for the detection
  question, ReportHandMadeEngine for item 3, the `--cuda-arch` / `--isa-floor` wiring, the item 8
  wording assertions, and the review pass: the build_step default-floor case and the `--cuda-arch`
  typo refusal).
- `tools/test_qfn_fit.py` 48, `tools/test_unified_memory.py` 7, `tools/test_maya_pascal.py` 4,
  `tools/test_qfn_cmake.py` 1, `tools/test_setup_buildlog.py` 6, `tools/test_setup_ds4.py`,
  `tools/test_ling_fit.py`, `tools/test_check_pre75.py`, `tools/test_ik2_kv_start.py`, `tools/test_maya_hip.py`
  64 — OK.
- `tools/test_qfn_arena_retry.py` (new) — 4 OK: source checks that the wait exists with its 20 s bound /
  500 ms period / rising-free condition, that both arena sites go through it only on an OOM answer, and
  (review pass) that the `told` flag is actually raised — the early stop, the once-said first line and the
  arrival line's fresh timing all hang on it; it fails on the pre-fix source.
- `tools/run_qfn_serve_tests.py test_session_tmp_clean` (new) — 8 OK: both tmp families, newer stays,
  `.session` stays, the freed-bytes line, a live shell holding a file (real /proc scan) not swept, the
  start path calling the sweep only with `--session-dir`, lazy deferred; `test_fatal_recovery` 13 OK.
- `tools/test_bench.py` — 63 OK (the container naming pair, the exact quiet line, a visible pid taking its
  comm, and the Windows pair from the review pass: the same unnamed row there says bare pid + MiB, no
  container words).
- Compiles / configures done as checks: `nvcc 13.1 -std=c++20 -c` of `generate.cpp` (0 errors, re-run after
  the blocker 2 edit), `cmake -S . -B scratch/… -DSAGUARO_QFN=ON` configure with the floor var set (arch
  75; the sm_61 + CUDA-13 configure is refused earlier, by check_pc, as it must be), and (review pass) a
  `cmake -S engines/qfn` configure with `SAGUARO_ISA_FLOOR=avx` — done, where the reviewer's `=auto` died
  at line 46; `bash -n` on build.sh, `saguaro.py --help`.

## GPU tests this branch needs (for the manager — deliberately not run here)

1. On a P40 box with CUDA 12.8 installed: `./saguaro.sh --setup --model qwen3.8-flash-next-q8_0 --gpus 0,1`
   end to end — expect: toolkit 12.x chosen, the CMake line carrying `-DCMAKE_CUDA_ARCHITECTURES=61` and
   `-DSAGUARO_QFN_ISA_FLOOR=avx` (their Ivy Bridge CPU), `g++-12`, the vision reader built, and the engine
   starting and answering.
2. Manual build parity (their old path): `VISION=1 bash tools/qfn/build.sh build-qfn-hand --cuda
   /usr/local/cuda-12.8 --arch 61`, then run engines/qfn's C++ test binaries (`SAGUARO_BUILD_TESTS=ON` is
   already in the script) on the cards — kernels, conversation-cache and session tests on sm_61.
3. The arena wait (item 5): start the server, `kill -9` the engine, start again immediately → the log shows
   "waiting up to 20 s …" then "the memory arrived after N s"; with a live holder (ComfyUI idle at 148 MiB)
   → the wait stops early and the usual "the weight arena does not fit" line carries fresh figures.
4. The session sweep (item 4): plant an old `.deadbeef.1234.tmp` in the model's `var/sessions` (old mtime),
   start once → one "cleaned … GB freed" line, file gone; a tmp an engine is writing is not touched.
5. `--bench` on the container box with a GPU job outside the container → "GPU N is in use (a process
   outside this container, pid N, M MiB in use)".
6. `--report` on their hand-written config (their build folder, no stamp) → exe path + version line + its
   build folder + "model … named by its GGUF".
7. `--cuda-arch 61` cross-build on a newer machine, copy `build/qfn/saguaro-qfn*` to the P40 box and run
   (also with `--isa-floor avx` / `none` on that build).

## Hand-off checklist — the 2x P40 / Ivy Bridge owner

```bash
# 1. take the fixes
git pull

# 2. the toolchain CUDA 13 cannot offer Pascal with: a CUDA 12.x toolkit (Ubuntu 24.04 shown;
#    CUDA 12.0 from the distro is enough - CUDA 13 stays out of the way)
sudo apt install g++-12 nvidia-cuda-toolkit          # or NVIDIA's cuda-toolkit-12-8 deb
# (nvcc 12.0 + CUDA_PATH aside, nothing else to point at: the setup finds it)

# 3. the 125 W cap their sweep measured at
sudo nvidia-smi -pl 125                              # per card; the box keeps it across boots

# 4. the setup now does the whole hand recipe by itself - toolkit 12.x, sm_61, the Ivy Bridge
#    ISA floor (-DSAGUARO_ISA_FLOOR=avx automatically), g++-12, the picture reader:
./saguaro.sh --setup --model qwen3.8-flash-next-q8_0 --gpus 0,1 --download-model
#    (their 256K / 24-24 split is the plan's own layout for the pair; --gpus 0,1 keeps their card order)

# 5. building the engine by hand, as before, is now first class too - the script speaks Pascal:
VISION=1 bash tools/qfn/build.sh build-qfn-$(date +%m%d) --cuda /usr/local/cuda-12.0 --arch 61
#    (a CUDA 13 toolkit with --arch 61 is refused with the reason instead of dying in nvcc)

# 6. the first server start reclaims the ~10 GB of leftover .*.tmp in var/sessions; see the one log line:
grep "old .tmp files a killed server left" models/Qwen3.8-Flash-Next-Q8_0/*.log

# 7. the quick-start script can drop the pre-start sleep: the engine now waits (up to 20 s, logged)
#    for a just-exited process's VRAM itself.

# 8. the report they attach to issues now names their hand-built engine and the model from the GGUF:
./saguaro.sh --report

# 9. --bench with something holding GPU 1 says what it is (pid + MiB), even from inside the container:
./saguaro.sh --bench

# 10. if a stall guard abort follows another cold 8K read, keep the whole "stall report" block - the
#     b1 stall instrumentation names the waiting primitive; open an issue with it (item 7).
```
