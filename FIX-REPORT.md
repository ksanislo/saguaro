# FIX-REPORT: hip-chat-ram-145 - the re-review's one FIX-FIRST finding and its two nits

The re-review (`REVIEW-RESULT.md`, tip `728c49f893`) is FIX-FIRST on one ground: NB - MA's new
`pages_resident()` samples the piece's FIRST page 16 times, not the "at most 16 pages evenly spaced, the
span's ends included" its own comment, commit `2443c7158f`'s message and the previous FIX-REPORT all claimed -
so the plan's "mincore on the range, a few pages, cheap" (`PLAN-hip-chat-ram-145.md:22-23`) is met with one
page and a partly-held piece reads gone. Plus two nits: NC (the probe has no GPU-use step the plan's Wanted
line names; the default run is now ~1-2 minutes) and ND (ANALYSIS.md's step-1 line references left at their
pre-fix positions). All three are addressed here - NB and ND fixed, NC's cheap half fixed and its GPU-use
step deliberately not added with the reason - each in its own commit. (This round's report supersedes the
previous fix round's - that one, for MA-ME/NA, is at `f824b9c81a` in the history; the previous round's report
is also where ME's check-(c) answer lives, re-verified by this review and holding.)

No card of any kind was used: no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; builds at <= 6
jobs under `nice -n 10`; logs under `scratch/fix-145d/`; relative paths only in commands (the only
out-of-worktree paths touched are the sanctioned toolchains - the ROCm syntax tree's clang++ and headers, and
`nvcc` 13.1 - compilers and headers, never a card); no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no
sub-agents; the owed test module, one at a time. Nothing pushed.

## FIX-FIRST finding

### NB - `pages_resident()` samples the same first page 16 times; the documented evenly-spaced sampling does not exist - FIXED (`08b5fc89a1`)

The loop computed the offset and stepped through the piece, but the body asked `::mincore(p, pagesz, &v)` -
always the piece's first page: `i` was dead. What the code says instead was false three ways over: the
function's own comment, `2443c7158f`'s commit message, and the previous FIX-REPORT (`f824b9c81a`)':25-26'. Why it
matters: a piece whose pages are PARTLY held - some resident, the first gone - reads "gone", the give-back
lands, `refused_giveback_bytes()` drops while the bytes stay held: this branch's own silent-retention
signature, the narrower case of the F1 class on the same path, in the mechanism added to close it.

Changed (`runtime/mem/src/part_memory_device.cpp`, `pages_resident()` :411-435, call sites `:352` and `:460`):

- The mincore call carries the offset the review named: `::mincore((char*) p + at * pagesz, pagesz, &v)`
  (:426) - the piece's own `at`-th page, not the first page 16 times.
- The last sample is pinned to `npages - 1` (:424: `const size_t at = (i + step >= npages) ? (npages - 1) :
  i;`), so the span's ends are really included as the comment claims. For npages=512 (a 2 MiB piece), step=34
  the samples were 0, 34, ..., 510 - the last page never sampled; now 0, 34, ..., 476, 511.
- The comment is aligned with the loop and says the sampling is sparse by design - 16 of up to npages pages,
  512 for a 2 MiB piece at sysconf's page size - so the next reader does not over-trust it: a piece whose
  held pages are a sparse subset can still slip the check, and the shape the check is for is the plan's named
  (b) - the registration lives on and the driver holds the piece's pages (all-or-nothing per piece, THP
  making a 2 MiB piece one huge page). The loop carries the same note at the fix (:421-423).
- The index walk was verified by simulation (npages 1/16/17/100/511/512/513/1024): the span's ends included,
  no duplicate samples, at most 16 samples for every npages >= 226 - the reachable range, `bytes` a whole
  multiple of gran >= 2 MiB (`:417`).

The test's outcome is unchanged by design, and no new fake shape is owed: the fake's memory is real and the
seat's `madvise` a real `MADV_DONTNEED`, so after the discard NO page is resident - page 0 or page 511, the
check answers the same (the test's own comment says the limit, `runtime/conv/tests/store_hip_ram_test.cpp:255-260`);
the forced always-resident redness of the previous round proves the wiring, not the addresses. Reachability,
said plainly so the round is scoped honestly: the plan's named (b) shape was already caught by the first-page
check (first page resident -> refused); NB bites on partial retention, which the plan does not name and the
fake cannot build - the fix is nonetheless the one line the code's own comment asks for, and merging a check
that sampled 1/16 of its documented span with three documents claiming otherwise was not the standard.

## Nits

### NC - the probe has no GPU-use step the plan's Wanted line names; the default run is ~1-2 minutes - CHEAP HALF FIXED, GPU-USE STEP DELIBERATELY NOT ADDED (`45c3a29e51`)

Changed (`tools/card_tests/hip_chat_ram_probe.cpp`, comment-only):

- The run-time honesty: the header said "~1 minute there"; with MB's 20 x 2 s samples the default 20 x 2 GiB
  run is ~1-2 minutes (40 s of it sampling plus the per-round memory work), at or slightly past the plan's
  step-4 "< 1 minute" - the two plan asks (the 0 s / 2 s sampling, the < 1 minute) collide, the Wanted line
  wins. The header now says ~1-2 minutes and names the collision, so the manager expects a minute or two (or
  takes fewer rounds; `[rounds]` tunable).
- The GPU-use step's absence is now said in the header the manager reads, with why it is left out,
  deliberately.

Not added - the GPU-use device copy - and why not:

- The review scopes it as conditional: "if the manager wants the probe in the engine's full shape". The
  manager is not reachable in this run, so the decision was made here and is recorded.
- The review's own binding reading is that the cause is nameable without a device step: (b)'s signature - the
  driver holds the pages - shows resident at t=0 through the elevated refcount the `madvise` cannot discard,
  and (a)'s - KFD's userptr restore - faults the pages back "some ms later" on the driver's own timing, which
  the 2 s sample covers (`scratch/hip-chat-ram-145/ANALYSIS.md:110-113` at the current tip - ND's dating note
  shifted the review's :101-104). The three outputs the Wanted line requires - both calls'
  answers, resident pages by mincore at t=0 and t=2 s, plus the post-register baseline - are all there and
  were verified by the review (MB).
- A device copy over the range is driver-shaped and unverifiable off a card: a copy from an unregistered range
  invites the very fault-in under test, and one placed before the t=0 sample would fault (a)'s pages in at
  once and make (a) and (b) read alike - both resident at both samples - collapsing the residency signature
  the two samples exist to tell apart. Adding it would risk breaking the manager's run with a change no one
  but a card can grade; the review's card-run bookkeeping already covers both cases ("If NC's GPU-use step is
  added first, run it with the device copies; without it, the two explanations are still told apart by the
  residency pattern").
- If the manager wants the full engine shape, the header says it is a few lines (an H2D copy after "register"
  and one after "freed").

### ND - ANALYSIS.md's step-1 line references left at their pre-fix positions - FIXED, by dating (`e82b4440c5`)

Changed (`scratch/hip-chat-ram-145/ANALYSIS.md`, the preamble): every line reference is now dated at
`5e009394bb` (step 1's tip) - the review's other sanctioned option ("the coder may refresh the references or
date them at `5e009394bb`") - and the note says the tip moved under the document: steps 2-3 and the fix
rounds changed `part_memory_device.cpp` (results checked, said with size, kept, retried; the give-back proven
landed by the pages) and `host_ram.hpp` (the ledger names the give-backs refused), so the 3.1 defects D1-D4
read against the pre-fix code and are fixed at the current tip; the corrections that cite commits (the 12-30
measurement, MA, MB) describe the current tip; `REPORT-hip-chat-ram-145.md` and this file are the current
state.

Dating over refreshing, and why: the review's refreshed positions (alloc :74, mmap :131, pin :359-363, unback
:320-358, the probe's unregister :375, D1 :334-344, D2 :375) point D1/D2's defect descriptions - "unback()
drops both results", "the probe's unregister dropped" - at code that no longer drops them; refreshing the
numbers alone would make the document internally false, and refreshing the text too is a rewrite of the step-1
analysis, not a nit fix. The dating was verified exact: at `5e009394bb` alloc :39, alloc_pinned :59,
release_pinned :65, range_open :68, its mmap :90, back() :263-275, pin() :289-293, unback :276-288, the
dropped results :284-286, same_address :295-307, the probe's unregister :302, the zero stream :236-246 -
every reference the review lists matches that commit. The files the references do not cover moved no further
(verified against `5e009394bb..HEAD`: store.cpp, quiet_memory.hpp, backend_cuda.cpp, cuda_runtime.h, main.cpp,
host_loop, session_io, host_main.cpp unchanged), so their references stay valid.

## The owed gates, re-run at the fixed tip (no card of any kind; logs under `scratch/fix-145d/`)

The review's owed set after NB's fix ("the CPU build, `store_hip_ram_test` (one at a time), the HIP syntax of
the changed file's database entries, and the `saguaro-model` CUDA rebuild - the set this review ran above"):

- **CPU build** (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`): rc 0, the 14 targets carrying the
  changed source recompiled, zero warnings in any file (`cpu_build.log`).
- **`store_hip_ram_test`**, one at a time: Passed, rc 0 - phases A/B/C all green with the fixed sampling
  (`store_hip_ram_test.log`).
- **HIP syntax of the changed file's database entries**: `part_memory_device.cpp` x2 (entries 324 and 426 of
  the one-time configure's `scratch/hip-syntax/configure/compile_commands.json`, 754 entries - the configure
  NOT re-run and the full 668-file sweep NOT run; the integration runs it once), `-fsyntax-only` per entry
  with the recorded flags through the sanctioned tool's own `entry_command` (`hip_syntax_changed.py`,
  `hip_0_...log`/`hip_1_...log`): rc 0 x2, only the two pre-existing `-Wunused-result` warnings at `:93` (the
  bare `cudaSetDevice(dev);` in `release()`) and `:258` (the bare `cudaGetLastError();` in
  `compute_capability()`) - the same pair the review verified against the base, both outside this round's
  hunk. The probe's HIP branch (no database entry): ROCm `clang++ -fsyntax-only -x hip -nogpulib -std=c++20`
  - rc 0 (`probe_hip.log`).
- **No HIP part, no check owed**: `scratch/hip-chat-ram-145/ANALYSIS.md` (documentation), this report
  (documentation), `scratch/fix-145d/hip_syntax_changed.py` (scratch runner, in no build target). The files
  the previous round named as having no HIP part (`gpu_fake.cpp`/`hpp`, `store_hip_ram_test.cpp`,
  `CMakeLists.txt`) are untouched this round.
- **CUDA build of the touched target**: `scratch/build-cuda` (nvcc 13.1 via `-DCMAKE_CUDA_COMPILER`,
  `MAYA_BUILD_TESTS=OFF`); the touched object removed first
  (`CMakeFiles/saguaro-model.dir/runtime/mem/src/part_memory_device.cpp.o`), `nice -n 10 ninja -C
  scratch/build-cuda saguaro-model -j 6` - rc 0, the changed TU recompiled, `libsaguaro_host.a` and
  `saguaro-model` linked, zero warnings (`cuda_build.log`); the compile line verified to carry
  `/usr/local/cuda-13.1/targets/x86_64-linux/include` and `-DNEMOCHONK_BACKEND_CUDA=1` (`ninja -t commands`).
  The probe's CUDA branch: `nvcc -O2 -x cu -c` - rc 0, object only, never run (`probe_cuda.o`,
  `probe_cuda.log`). The touched target set is `saguaro-model` alone with tests off (the device card tests
  that also compile `part_memory_device.cpp` are `MAYA_BUILD_TESTS` + GPU targets - the manager's card runs,
  listed below).
- **Not re-run, and why**: the full ctest, `store_stress_test` and `host_place_test` - all green in this
  review at the pre-NB tip (`REVIEW-RESULT.md:172-178`), and NB's fix cannot change their outcome: it changes
  WHICH pages the check samples, and on the fake the memory is real and the seat's `madvise` a real
  `MADV_DONTNEED`, so no page is resident after the discard and `pages_resident` answers false at page 0 or at
  any page - the observable behaviour is identical. The review's owed list for this round is the four items
  above, and that is what was run.
- **No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load**; the probe was compiled, never run.

## Card runs the manager still owes (GPU work - listed, never run here)

Unchanged by this round except as noted; none waits on NB (the probe's own sampling is correct, MB verified):

1. **The probe on mortar** - unblocked (MB landed): `hipcc -O2 -o hip_chat_ram_probe
   tools/card_tests/hip_chat_ram_probe.cpp`, then `./hip_chat_ram_probe` (default 20 x 2 GiB, ~1-2 minutes -
   the header now says so; fewer rounds or a smaller size on a slower machine, the shape is what matters). Run
   it as it stands - NC's GPU-use step was NOT added, so no device copies; the two explanations are told
   apart by the residency pattern per the header and this review's reading. Read per the header
   (`hip_chat_ram_probe.cpp:26-34`, after NC's header edit): resident at both samples with rc=0 from both
   calls -> (b), the
   registration lives on after a "successful" unregister; gone at t=0 and back at t=2 s -> (a), the driver
   faults the discarded pages in again; gone at both -> the give-back lands.
2. **The engine's ledger on mortar with the branch**: after "the least recently used leaves it", `other` no
   longer climbs by the chat's share; watch the `[mem] a give-back was refused` line (said at three sites -
   the unregister, the discard, and the residency check) and the ledger's "the give-backs refused" column
   (0.00 normally; under (b), a "successful but still resident" unregister shows up there instead of
   vanishing). NB has landed, so the check now samples the span's ends, not the first page alone - a quiet
   column is stronger evidence than before - but the sampling is sparse by design (16 of up to 512 pages), so
   a partly-held piece whose retention is a sparse subset can still slip it: do not read a quiet column as
   proof of full coverage.
3. **The device card tests** (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real
   card - the device seat this branch changed; `MAYA_BUILD_TESTS=OFF` here ran no GPU target.
4. **The 668-file HIP sweep and the full GPU builds** at integration (RULES: the integration runs them once).

## Rules checked

- `ref/RULES.md`: `plans/arch-next/SPEC-saguaro.md` is not in this worktree (verified in the previous rounds'
  precedent). Builds at <= 6 jobs under `nice -n 10`.
- HIP: only the changed file's database entries (x2), through the one-time configure's
  `compile_commands.json`; the configure NOT re-run; the full sweep NOT run (the integration runs it once).
- CUDA: nvcc 13.1 via the existing `-DCMAKE_CUDA_COMPILER` configure, only the touched target
  (`saguaro-model`, tests off), at most 6 jobs. Never deferred - run here, rc 0.
- No card of any kind: no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; the probe compiled,
  never run. The GPU work above is listed for the manager.
- D-069: no product-name decision anywhere in this round - NB's fix keys on the pages, not on a card product;
  the RX 9070 XT / gfx1201 names remain comments and documentation.
- No new lock, no new `SAGUARO_*` read, `serve/qfn_engine.py` untouched, no secrets, no weakened assertion, no
  test turned from answered to refused.
- Paths: relative paths in every command; the only out-of-worktree paths touched are the sanctioned toolchains
  (the ROCm syntax tree's clang++ and headers under `rocm-7.1-syntax`, and `/usr/local/cuda-13.1/bin/nvcc` -
  compilers and headers, never a card). No `/tmp`, no other worktree, no listing or writing outside the
  worktree beyond those. Logs and temp files under `scratch/fix-145d/` (TMPDIR for the syntax runs set there).
- Process: one commit per fix (`08b5fc89a1` NB, `45c3a29e51` NC, `e82b4440c5` ND, this report next), `git add` the named files
  (ANALYSIS.md force-added past the gitignored `scratch/`, the house way), never `git add -A`; no
  Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed (the manager's job).