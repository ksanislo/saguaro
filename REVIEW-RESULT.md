Verdict: MERGE-WITH-NITS

# REVIEW-RESULT: hip-chat-ram-145 (re-review of the NB/NC/ND fix round)

`git diff a92f4194e794d8e3d26ba35692babc6e78ed9b9d..HEAD` (12 files, +1555/-254; HEAD `283b4d04cc`) read
against `PLAN-hip-chat-ram-145.md` - including its "MEASURED ON MORTAR 12-30 ~04:12 PST (manager)" section
(`PLAN-hip-chat-ram-145.md:15-25`, binding on this review) - plus `REPORT-hip-chat-ram-145.md` and
`FIX-REPORT.md`. Every gate re-executed here, CPU-only, no card of any kind; logs under
`scratch/review-145d/`.

The previous review's one FIX-FIRST finding and both nits are all delivered and verified below: NB
(`08b5fc89a1`), NC (`45c3a29e51`), ND (`e82b4440c5`). The verdict is MERGE-WITH-NITS on one nit (NE below:
the report's probe run-time claim is stale against NC's own correction) and one environmental note (the
`host_loop_test` ctest timeout under this machine's load - not a branch finding, evidence given).

## The previous round's findings, verified at source

- **NB - `pages_resident()` now samples the piece's own pages, ends included - FIXED (`08b5fc89a1`), exactly
  the review's named shape.** `runtime/mem/src/part_memory_device.cpp:426`: the mincore call carries the
  offset the review named, `::mincore((char*) p + at * pagesz, pagesz, &v)` - the piece's own `at`-th page,
  not the first page 16 times. `:424`: the last sample is pinned to `npages - 1`
  (`const size_t at = (i + step >= npages) ? (npages - 1) : i;`), so the span's ends are really included:
  for npages=512 (a 2 MiB piece at 4 KiB pages), step=34 the samples are 0, 34, ..., 476, 511 - the review's
  own example, matched. The comment (`:401-410`) is aligned with the loop and says the sampling is sparse by
  design - 16 of up to npages pages - so a partly-held piece whose retention is a sparse subset can still
  slip the check, and the shape it is for is the plan's named (b), the registration lives on and the driver
  holds the piece's pages. The index walk was re-verified by my own simulation
  (`scratch/review-145d/walk.py`, npages 1/2/15/16/17/100/225/226/511/512/513/1024/4096): the span's ends
  included, no duplicate samples, at most 16 samples for every npages >= 226 - the reachable range, `bytes`
  a whole multiple of gran >= 2 MiB (`:417`) on every page size the RULES target set runs (x86-64, 4 KiB
  pages: npages >= 512). For a hypothetical larger page size the count can exceed 16 (17 at npages=100) -
  still correct (ends included, no duplicates, still cheap), and the FIX-REPORT scopes the bound the same
  way (`FIX-REPORT.md:43-45`). Call sites unchanged (`:352` after unback's success, `:460` in
  retry_refused after the retry's madvise); a mincore that cannot read still proves nothing (`:426` returns
  false - an unreadable check cannot inflate the figure). The test's outcome is unchanged by design, as the
  round says: on the fake the memory is real and the seat's madvise a real `MADV_DONTNEED`, so no page is
  resident after the discard at page 0 or at any page (the test's comment says the limit,
  `runtime/conv/tests/store_hip_ram_test.cpp:255-260`) - `store_hip_ram_test` Passed here with phases
  A/B/C green.
- **NC - the probe's header is honest about the run time and about the GPU-use step's absence - the cheap
  half FIXED, the step deliberately not added with the reason recorded (`45c3a29e51`, comment-only).**
  `tools/card_tests/hip_chat_ram_probe.cpp:21-24`: "~1-2 minutes" for the default 20 x 2 GiB, naming the
  collision between the plan's step-4 "< 1 minute" and the Wanted line's 0 s / 2 s sampling, the Wanted line
  wins. `:36-44`: the GPU-use step's absence is said in the header the manager reads, with why it is left out
  deliberately - the review's own binding reading (previous round) is that (a) vs (b) is nameable without a
  device step ((b): resident at t=0 through the elevated refcount the madvise cannot discard; (a): the pages
  fault back on the driver's own timing, which the 2 s sample covers), the three required outputs (both
  calls' answers, mincore at 0 s / 2 s, the post-register baseline) are all there (MB, verified the previous
  round), and a device copy over the range is driver-shaped and unverifiable off a card - one placed before
  the t=0 sample would fault (a)'s pages in at once and make (a) and (b) read alike, collapsing the residency
  signature the two samples exist to tell apart. The previous round scoped this conditionally ("if the
  manager wants the probe in the engine's full shape"); the coder decided and recorded the decision, and the
  header tells the manager the full shape is a few lines if wanted. Accepted - and the residual of this nit
  is NE below (the report's own stale claim, not the probe's).
- **ND - ANALYSIS.md's line references dated at `5e009394bb` - FIXED (`e82b4440c5`), dating verified exact.**
  The preamble (`scratch/hip-chat-ram-145/ANALYSIS.md:9-21`) now says every reference is at step 1's tip and
  the tip moved under the document, and points at `REPORT-hip-chat-ram-145.md` / `FIX-REPORT.md` for the
  current state. Re-verified here against `5e009394bb`'s file: alloc :39, alloc_pinned :59, release_pinned
  :65, range_open :68, its mmap :90, the zero stream :236-246, back() :263-275, unback :276-288 (the dropped
  results :284-286), pin() :289-293, same_address :295-307, the probe's unregister :302 - every reference
  the previous review lists matches that commit. The unchanged-files claim verified: `git diff
  5e009394bb..HEAD` over store.cpp, quiet_memory.hpp, backend_cuda.cpp, cuda_runtime.h, main.cpp,
  host_loop.cpp/hpp, session_io.cpp/hpp is empty. Dating over refreshing is the sound choice: D1-D4 describe
  pre-fix code (unback dropping both results, the probe's unregister dropped, no retry, the ledger unable to
  name), and refreshing the numbers alone would point those defect descriptions at code that no longer has
  them.

## Nit (fix in the same round; not the verdict's ground)

- **NE - `REPORT-hip-chat-ram-145.md`'s probe run-time claim is stale against NC's own correction.**
  `REPORT-hip-chat-ram-145.md:75-76`: the probe "runs in < 1 minute at the default 20 x 2 GiB"; `:127` (the
  card-runs instruction the manager follows): "(20 x 2 GiB, < 1 minute)". Both are false since MB's 20 x 2 s
  sampling landed: the probe's own header now says ~1-2 minutes (`hip_chat_ram_probe.cpp:21-24`, NC's honest
  correction), and `FIX-REPORT.md:158-159` says the same. A manager following `:127` who watches a 1-2
  minute run past the 1-minute mark reads it as hung. Same class as ND - the tip moved under the document -
  and the report was last touched at `f824b9c81a`, before NC. Fix shape (coder, documentation-only): update
  the two claims to ~1-2 minutes (or point at the probe header / `FIX-REPORT.md`, which already say so); the
  report's warning-line numbers (`:109-110`, ":92 and :257", now `:93`/`:258` after NB's comment line) may
  ride along or be left as the round's history.

## Environmental note (not a finding; for the manager)

`host_loop_test` exceeded its pre-existing ctest `TIMEOUT 120` twice in my full-ctest run - once at `-j 6`,
once alone (`scratch/review-145d/ctest.log`, `host_loop_test_ctest.log`) - but the binary alone passes
(rc 0, ~125 s wall; user 8.3 s + sys 7.1 s, so the run is sleep-dominated, waiting not working). Evidence
this is the machine, not the branch: the test file and its timeout are untouched by the branch (the
CMakeLists diff only adds `store_hip_ram_test`, `CMakeLists.txt:1138-1157`); the same code ran it at 96.00 s
(`scratch/review-145c/ctest.log`), 116.26 s (`scratch/review-145/`), 116.84 s (`scratch/fix-145/`), 119.22 s
(`scratch/fix-145c/`) - all under 120, all close; the machine is at load 40 on 20 cores right now
(`uptime`); and the branch's seat overhead on the healthy path is an empty-list iteration
(`retry_refused`/`drop_refused_in`) plus at most 16 mincore syscalls per give-back - NB's fix changed WHICH
pages are sampled, not how many calls, microseconds either way. If integration sees this timeout, check the
machine load first; on an idle machine it has run 96-119 s.

## What I re-ran here (no card of any kind; logs under `scratch/review-145d/`)

- CPU build (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`): rc 0, current at the fixed tip (ninja "no
  work to do"; the changed TU's objects newer than the source) - the coder's fix-round build covered it
  (`scratch/fix-145d/cpu_build.log`, 14 targets, zero warnings).
- `store_hip_ram_test`, one at a time: Passed (rc 0, phases A/B/C green with the fixed sampling).
- Full ctest (`-j 6`): 280 passed, ZERO red beyond the 12 pre-existing "Not Run" (`EXCLUDE_FROM_ALL` set,
  the same list as the previous rounds: `ds4_*` x5, `hipblaslt_table_list`, `env_report`, `env_switch`,
  `idle_gate`, `glm_live_pf`, `granule_arena*` x2) and the one environmental `host_loop_test` timeout above.
  `host_e2e_py` passed (53.62 s - the first round's flake did not recur); `store_stress_test` Passed
  (22.32 s); `host_place_test` Passed (17.10 s). Disclosure: my first ctest run set `TMPDIR` to a relative
  path and 22 tests aborted on `temp_directory_path` - my harness error, not the code's; re-run with an
  absolute in-worktree `TMPDIR`, the result above stands.
- HIP syntax of the changed file's database entries, through the one-time configure's
  `scratch/hip-syntax/configure/compile_commands.json` (754 entries; the configure NOT re-run, the full
  668-file sweep NOT run - the integration runs it once): `part_memory_device.cpp` x2 (entries 324/426),
  `-fsyntax-only` per entry with the recorded flags through `tools/hip_syntax_check.py`'s own
  `entry_command` (`scratch/review-145d/hip_syntax_changed.py`): rc 0 x2, only the two pre-existing
  `-Wunused-result` warnings at `:93` (the bare `cudaSetDevice(dev);` in `release()`) and `:258` (the bare
  `cudaGetLastError();` in `compute_capability()`) - verified pre-existing against the base in the previous
  rounds, and both outside this round's hunk (`:400-428` only). `host_main.cpp`'s entry: no check owed this
  round - `host_ram.hpp` is untouched since the previous round's rc 0
  (`scratch/review-145c/hip_0_app_model_host_host_main.cpp.log`), and its object in the CUDA tree is
  current. The probe's HIP branch (no database entry): ROCm `clang++ -fsyntax-only -x hip -nogpulib
  -std=c++20` - rc 0 (`probe_hip.log`). No HIP part, no check owed: `ANALYSIS.md`, `FIX-REPORT.md`
  (documentation), the scratch runner.
- CUDA build of the touched target (`scratch/build-cuda`, nvcc 13.1 via `-DCMAKE_CUDA_COMPILER`,
  `MAYA_BUILD_TESTS=OFF`): the touched object removed first
  (`CMakeFiles/saguaro-model.dir/runtime/mem/src/part_memory_device.cpp.o` - the only CUDA-tree object
  carrying a changed file; `saguaro_host`'s `host_main.cpp.o` verified current), `nice -n 10 ninja -C
  scratch/build-cuda saguaro-model -j 6` - rc 0, the changed TU recompiled, `saguaro-model` linked, zero
  warnings (`cuda_build.log`); the compile line verified to carry `/usr/local/cuda-13.1/targets/x86_64-linux/
  include` and `-DNEMOCHONK_BACKEND_CUDA=1` (`ninja -t commands`). A dry run of the rest of the CUDA tree
  shows no pending rebuild of any changed file (its 319 pending actions are GPU targets never built here -
  the manager's integration builds). The probe's CUDA branch: `nvcc -O2 -x cu -c` - rc 0, object only, never
  run (`probe_cuda.o`, `probe_cuda.log`).
- No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; the probe was compiled, never run.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Find the holder: park->leave trace, unback()'s results checked, the HIP differences stated | done (`5e009394bb`; corrected to the measurement in `ee2bfd4f32`/MC; dated in `e82b4440c5`/ND, verified exact here) |
| 2 | Every refused give-back said once in words with its size, rate-limited; the ledger names the holder | done (`17f0832b91`; N2's errno fix `e2f2b71556`; the ledger column re-verified in prior rounds) |
| 3 | Fix what the code shows + fake-card test (no growth in place, unregister refused once): park, grow, leave, 200 chats, bytes return | done (`5682572844`; F1 `039afe52be`, F2 `2c862e67b4`, N4 `655dde821a`, MA `2443c7158f`, NB `08b5fc89a1`, NA `e73369416d`; the test Passed here, phases A/B/C) |
| 4 | Card probe (take, grow, register, free 20 x 2 GiB, RssAnon after each step), not run | done (`bd65080152`; MB's sampling `8df4fd35e6`; NC's honest header `45c3a29e51`); nit NE (the report's stale run-time claim) |
| M | MEASURED: ANALYSIS.md's "the in-place range path is dead" corrected | done (`ee2bfd4f32`/MC; dated `e82b4440c5`/ND, verified here) |
| M | MEASURED: the fix covers (a) - a retried unregister followed by the discard | done (`039afe52be`/F1; pinned by phase B, red log `scratch/fix-145/store_hip_ram_test_nof1.log`) |
| M | MEASURED: the fix covers (b) - mincore check after unback(), "still resident" refused | done (`2443c7158f`/MA; the sampling fixed in `08b5fc89a1`/NB, index walk re-verified by simulation here) |
| M | MEASURED: check (c) - every leaving path calls range_fit(.., 0) | answered (`FIX-REPORT.md:124-147`, ME; re-verified at source in the previous round - `store.cpp:549-555`, `:1288-1296`, `~Store :237-241`; store.cpp untouched since) |
| M | MEASURED: the fake gets the "refused or did nothing" shape | done (refusal `655dde821a` + phase B; "did nothing" `389eabcafa`/MD + phase C; the negative half's fake limit disclosed, `store_hip_ram_test.cpp:255-260`) |
| M | MEASURED: the probe prints answers + mincore after 0 and 2 s | done (`8df4fd35e6`/MB, verified the previous round); NC's header `45c3a29e51` |
| - | CPU build + ctest | done (re-run green here, above - the one timeout environmental, the test passes alone) |
| - | HIP syntax of the changed files | done (rc 0 x2 on the changed file's database entries + the probe's HIP branch here; `host_main.cpp`'s entry current, no check owed this round; the sweep is the integration's) |
| - | CUDA build | done (rc 0 here: `saguaro-model` recompiled and linked, zero warnings; the probe's CUDA branch rc 0, object only) |
| - | One commit per step | done (25 commits on the branch, one per step/finding/review round; no Co-Authored-By/Claude-Session/Assisted-by trailers - checked) |
| - | REPORT-hip-chat-ram-145.md | done (`75c8e54aef`; the fix rounds `aa408a4162`, `f824b9c81a`, `283b4d04cc`; `FIX-REPORT.md` for the findings) - nit NE (the stale run-time claim) |

## D-069, locks, threads, generated files, paths, secrets

- D-069: clean - NB's fix keys on page addresses (`at * pagesz`), not on a card product; no product-name
  decision anywhere in the round; the RX 9070 XT / gfx1201 names remain comments and documentation.
- Behaviour with the changes inert: unchanged from the previous round's verification - the fake's knobs
  default off (`configure()` resets them), `retry_refused()`/`drop_refused_in()` on an empty list are no-ops,
  and on a healthy card `pages_resident` reads false and give-backs land exactly as before; NB's fix changes
  WHICH pages are sampled, not when the check withholds landing. No new `SAGUARO_*` read in the diff.
- Locks/threads: no new lock anywhere in the round. `pages_resident` runs on the seat's owner thread under
  the standing single-owner rule (`part_memory_device.cpp:385-387`); the fake's knobs are untouched. No
  nested acquire of a non-reentrant lock.
- Stdout/stderr interleaving: the round touched no print site; each refusal line remains one glibc-locked
  `fprintf(stderr, ...)` and the probe's prints one `printf` + `fflush` each. No torn line.
- Generated files: `serve/qfn_engine.py` untouched (the diff has no `serve/` file).
- Paths/secrets: none - the probe reads its own `/proc/self/status` only; the only out-of-worktree paths in
  my commands are the sanctioned toolchains (the ROCm syntax tree's clang++/headers, `/usr/local/cuda-13.1/
  bin/nvcc` - compilers and headers, never a card); my logs and `TMPDIR` under `scratch/review-145d/`.
- No test changed from answered to refused, no weakened assertion: the round touched no test file; the only
  red in the suite is the environmental timeout above on a test the branch does not touch.

Rules checked: ref/RULES.md (plans/arch-next/SPEC-saguaro.md is not in this worktree - verified, the
rounds' precedent) - builds at <= 6 jobs under `nice -n 10`; HIP: only the changed files' database entries,
the full sweep not run here (the integration runs it once); CUDA: only the touched target, never deferred;
no card of any kind, no GPU test binary, no engine; the probe compiled, never run; no secrets; nothing
pushed (the manager's job); REVIEW-RESULT.md the only file written and committed, named path, no code
edited.

## Card runs the manager still owes

1. The probe on mortar - run it as it stands (NC's GPU-use step NOT added; the header says why and that the
   full shape is a few lines if wanted): `hipcc -O2 -o hip_chat_ram_probe
   tools/card_tests/hip_chat_ram_probe.cpp`, then `./hip_chat_ram_probe` (default 20 x 2 GiB, ~1-2 minutes -
   the header says so; fewer rounds or a smaller size on a slower machine). Read per the header
   (`hip_chat_ram_probe.cpp:26-34`): resident at both samples with rc=0 from both calls -> (b), the
   registration lives on after a "successful" unregister; gone at t=0 and back at t=2 s -> (a), the driver
   faults the discarded pages in again; gone at both -> the give-back lands.
2. The engine's ledger on mortar with the branch: after "the least recently used leaves it", `other` no
   longer climbs by the chat's share; watch the `[mem] a give-back was refused` line (said at three sites -
   the unregister, the discard, and the residency check) and the ledger's "the give-backs refused" column
   (0.00 normally). NB has landed, so the check now samples the span's ends, not the first page alone - a
   quiet column is stronger evidence than before - but the sampling is sparse by design (16 of up to 512
   pages), so a partly-held piece whose retention is a sparse subset can still slip it: do not read a quiet
   column as proof of full coverage.
3. The device card tests (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real
   card - the device seat this branch changed; `MAYA_BUILD_TESTS=OFF` here ran no GPU target.
4. The 668-file HIP sweep and the full GPU builds at integration (RULES: the integration runs them once).
5. (Note) `host_loop_test`'s 120 s TIMEOUT on a loaded machine - see the environmental note; on an idle
   machine it has run 96-119 s.

The re-run owed after NE's fix: none beyond NE itself (documentation-only; no gate it touches). REVIEW-RESULT.md
the only file written (and committed, named path - the standing pattern); no code edited; logs under
`scratch/review-145d/`; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no
sub-agents; test modules one at a time; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`;
nothing pushed; review_lint OK.