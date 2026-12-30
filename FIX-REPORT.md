# FIX-REPORT: hip-chat-ram-145 - the re-review's findings fixed

The re-review (`REVIEW-RESULT.md`, tip `ae6b0b3f04`) is FIX-FIRST on one ground: the plan's MEASURED ON MORTAR
section (`PLAN-hip-chat-ram-145.md:15-25` - the manager's correction of step 1's analysis, binding on the
review) is addressed by no commit in the diff: four of its "Wanted" items missing or partial (MA, MB, MC, MD)
and one required check ((c), ME) skipped by the coder, plus one nit (NA). All six are fixed here, each in its
own commit, named-path. (This round's report supersedes the previous fix round's - that one, for the earlier
review's F1/F2/N1-N4, is at `aa408a4162` in the history.)

No card of any kind was used: no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; builds at <= 6
jobs under `nice -n 10`; logs under `scratch/fix-145c/`; relative paths only; no `cd` out, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; the plan's test modules, one at a time. Nothing pushed.

## FIX-FIRST findings

### MA - explanation (b) is not covered: after `unback()` nothing checks that the pages are really gone - FIXED (`2443c7158f`)

`unback()` trusted `hipHostUnregister`'s and `madvise`'s rc and nothing else: a "successful" unregister whose
registration lives on (deferred, or a neighbour piece's) left the pages resident - the driver holds them -
while the figure dropped: mortar's silent retention through the other explanation (the measurement: ~40 GiB
resident against 26.6 GiB of live chats, `ref/mortar-mappings.txt`, VmLck 0, VmPin 0).

Changed (`runtime/mem/src/part_memory_device.cpp`):

- `pages_resident(p, bytes)` (:408-427): the plan's "mincore on the range, a few pages, cheap" - at most 16
  pages sampled evenly across the piece's span (`sysconf(_SC_PAGESIZE)`), read while the pointer is still
  mapped. A page still resident means the registration lives on and the bytes are held. A range mincore
  cannot read proves nothing: false (an unreadable check must not inflate the figure for the process's life).
  The sample is the piece's own span, not the whole range: a neighbour piece's still-held pages must not
  refuse (and strand) this piece's give-back - a give-back is proved by its own pages.
- `unback()` (:345-356): after the unregister and the discard both answer success, `pages_resident` on the
  piece - still resident -> refused too: said in words with its size at its own rate-limited site
  (`kSiteResident`, :40), and kept with both flags (`refuse(at, bytes, true, true)`) so the retry re-attempts
  both the unregister and the discard - the entry's shape the refused unregister's already carries (F1). The
  madvise-refused branch now returns before the check (one entry per give-back, as before).
- `retry_refused()` (:453-459): the same proof on the retry - after the retry's madvise, a piece whose pages
  are still resident keeps its entry: the seat keeps counting the bytes as refused until the pages actually
  go, by the pages and not by the calls' answers alone (the review's MD test-shape wording, in the seat).

Behaviour with the fix inert: on a healthy card the pages went (madvise took them), `pages_resident` reads
false, and the give-back lands exactly as before - the check only withholds landing from give-backs whose
pages are verifiably still held. The device-range path (`vmm_unmap`/`vmm_release`) and the non-Linux build
are unchanged (the check is Linux-only, where the pages can be resident-but-held).

### MB - the probe cannot name (a) vs (b) in one card run - FIXED (`8df4fd35e6`)

Changed (`tools/card_tests/hip_chat_ram_probe.cpp`): each round's give-back now prints, alongside the
unregister's and the madvise's answers (`say_rc`), the resident-page count by `mincore` (`say_resident`,
:109-126) at t=0 and again after a 2 s sleep (:179-181) - the plan's MEASURED wanted line. A residency
baseline after "register" (:166) shows the pages the give-back must take away. Both samples are read while
the range is still mapped (the munmap moved after them - after it there is nothing to read). One run on the
card names the cause (the header says it, :23-31):

- rc=0 from both calls, resident at t=0 AND t=2 s: the registration lives on after a "successful"
  unregister - explanation (b), the shape the seat's new mincore check (MA) refuses and retries;
- gone at t=0, back at t=2 s: the driver faulted the discarded pages in again - explanation (a), KFD's
  userptr restore (QFN's `address_range.hpp:23-28`);
- gone at both: the give-back landed.

The 2 s samples make the default 20 x 2 GiB run ~1 minute (40 s of it sampling); rounds and size still
tunable - the header says the same. Both branches recompiled here, never run, no card: `nvcc` 13.1
`-x cu -c` rc 0 (object only, `scratch/fix-145c/probe_cuda.o`) and the ROCm `clang++ -fsyntax-only -x hip
-nogpulib` rc 0 (`scratch/fix-145c/probe_hip.log`). The probe has no database entry (the syntax configure
builds no `tools/`), so its HIP branch is checked the way the previous rounds checked it.

### MC - ANALYSIS.md's wrong claim is not corrected - FIXED (`ee2bfd4f32`)

Changed in place (`scratch/hip-chat-ram-145/ANALYSIS.md`, `REPORT-hip-chat-ram-145.md`): the measurement
(`ref/mortar-mappings.txt`, the live engine's `/proc/PID/pagemap` sampled Wed Dec 30 04:13:17 PST 2026) says
`same_address()` is TRUE on mortar - 14 anonymous rw mappings of 11,272 / 11,596 MiB, fused multiples holding
~40 GiB resident against 26.6 GiB of live chats, the held ranges still showing the regular K/V layout of
whole chats (a run of resident pages every 512 MiB, untouched gaps), VmLck 0, VmPin 0.

- ANALYSIS.md section 1: the "the in-place range path is dead" block replaced by the measured fact, dated and
  attributed to the measurement - the in-place ranges are ALIVE on mortar; a chat's host RAM is mostly the
  seat's in-place ranges (`range_open` -> `mmap` + per-piece `cudaHostRegister`), not mostly `hipHostMalloc`
  buffers; the consequence restated: the seat's `range_fit`/`unback` give-back paths DO run on mortar, so
  (a) and (b) are the live questions there.
- ANALYSIS.md :59-60 (section 2's `unback` bullet): "on mortar these run only for the one probe piece" ->
  they are the LIVE give-back path on the card - every chat piece a leaving chat gives back runs through
  `unback()` there.
- ANALYSIS.md :94-96 (section 3.2's QFN "ROCm keeps the registration" note): "on mortar this path is dead
  anyway, so it cannot be mortar's holder today" -> it is not a dead path on mortar: QFN's warning is exactly
  mortar's situation - a fix must not assume "unregister returned success => the pages are the process's"
  (explanation (b); the seat now proves the pages gone by mincore - MA - and the probe samples at 0 s / 2 s -
  MB).
- REPORT-hip-chat-ram-145.md's restatement (the "What the code shows" bullet): corrected the same way, with
  the correction attributed to the manager's measurement and the first round's error said plainly.

The fake's `disjoint_device_pointer` knob keeps its shape: the plan's step 3 names it ("no growth in place"),
and the review notes phase A models the disjoint shape while phase B models the mortar-matching one.

### MD - the fake has no "unregister did nothing" shape - FIXED (`389eabcafa`), with one half the fake cannot show - said plainly

Changed:

- `src/gpu/fake/gpu_fake.hpp:192-197`, `gpu_fake.cpp:68, 512-521, 657-660`: `unreg_did_nothing_next(n)` - the
  next `n` `host_unregister` calls answer success while the registration lives on: the fake keeps the
  `host_allocs` entry, its pinned figure keeps counting the bytes (the plan's "did nothing" shape; a real
  driver's (b): the unregister deferred, or a neighbour piece's - the call's answer says nothing true).
  `configure()` resets it with the rest of the state; default off, every existing path byte-identical.
- `runtime/conv/tests/store_hip_ram_test.cpp` phase C (:248-287): on the seat's own range paths - a dirtied
  piece given back through `range_fit(base, 0)` with the knob armed: the fake still holds the piece's 2 MiB
  after the "successful" unregister (the shape is observable), the test's own `mincore` reads the piece's
  pages gone, and the seat's figure drops to 0: the new residency check (MA) runs and does not false-positive.
  The CMake comment beside the test says the same.
- Redness verified both ways (`scratch/fix-145c/store_hip_ram_test_noknob.log`,
  `store_hip_ram_test_falsepos.log`): the knob ignored -> the fake's pinned-bytes check red (0 vs 2 MiB);
  the residency check forced always-resident -> the figure checks red in phase B and phase C (2097152 held).
  Both reverted, green (`store_hip_ram_test_restored.log`).

The honest limit, in the test's comment and here: the negative half - pages still resident at the check ->
refused - cannot be built on the fake. The fake's memory is real and the seat's `madvise` a real
`MADV_DONTNEED`, so nothing between the seat's madvise and the seat's check can re-dirty the pages (the
fake's code runs at unregister time, before the discard; re-dirtying there is zapped moments later). On a
card under (b) the driver holds the pages (the registration alive, pinned), the check reads resident, and the
give-back is refused and retried - that half is the manager's card run's ground (MB's probe names it at 0 s /
2 s). What phase C pins is everything the fake can show: the shape exists and is observable, the seat's
criterion is the pages and not the calls' answers, and the check does not false-positive. The review's literal
test shape ("the seat keeps counting the bytes as refused until the pages actually go") is the seat's behaviour
under (b) - MA implements it in `retry_refused()`; its fake-side assertion is unreachable for the reason above,
and is left to the card.

### ME - the required check (c) was skipped by the coder - ANSWERED (this report; verified at source here)

The plan's (c): "check (c) that every leaving path calls `range_fit(.., 0)` at all for these parts"
(`PLAN-hip-chat-ram-145.md:23`). The answer, the reviewer's result adopted and re-verified at source in this
tree: **it holds.**

- `Store::release_region` (`runtime/conv/src/store.cpp:549-555`): `if (reg.base && reg.run_cells > 0)
  (void) mem_.range_fit(reg.base, 0);` - the give-back gate (:550).
- `Store::release_kept` (`store.cpp:1288-1296`): the same gate on each kept part (:1291).
- Both are the funnel of every leaving path - verified here: `~Store` (:237 -> free_views :240, release_kept
  :241), `forget` (:2568 -> :2572-2573), `to_file` (:2694 -> :2695-2696), `drop` (:2577), `drop_unsafe`
  (:2682), `lose` (:2730), `free_views` (:504 -> release_region :507), the park path (:1746, :1789), the
  growth/shrink paths (:487, :1034, :1039).
- `QuietMemory::range_fit`'s busy() deferral (`r.gone = true`,
  `runtime/mem/include/saguaro/mem/quiet_memory.hpp:42`) does not lose the give-back: `give()` (:149),
  `let_go()` (:83) and `~QuietMemory` (:20) resolve every `gone` range with the deferred `range_fit(p, 0)`.
- The seat's own `range_close` runs `range_fit(p, 0)` before the munmap
  (`runtime/mem/src/part_memory_device.cpp:180`), so a closing range gives its parts back before the pages go.
- The writer thread never releases ranges (it only reaches `copy()`); the file-write copies are malloc'd
  blocks, not range parts.
- The plan's two higher line references (`store.cpp:2797, 2920`) are not release paths in this worktree:
  store.cpp is 2830 lines, `:2797` is the exit-save wait loop, `:2920` is past the end - the plan was written
  against the manager's tree; the reviewer verified the actual leaving paths instead, and this report adopts
  that.

### NA (nit) - `retry_refused()` does not clear `q.unreg` once the unregister lands - FIXED (`e73369416d`)

Changed (`part_memory_device.cpp:437-448`): once the retry's `unregister_host` lands, `q.unreg = false` - the
entry carries the discard alone from there, so a refused `madvise` retries on its own instead of every later
retry unregistering a pointer that is no longer registered (which errors on a real driver and on the fake -
`gpu_fake.cpp:511-513`, `kErrorInvalidValue` for a pointer not in `host_allocs` - stranding the entry until
the range's munmap: a transient madvise failure on a valid range became permanent retention, the exact
failure class this branch fights). With MA's check the entry's later retries are madvise + residency proof
alone; when the pages go, it lands.

## The re-run owed after the fix round, discharged (no card; logs under `scratch/fix-145c/`)

- **CPU build** (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`), after all five code commits: rc 0,
  zero warnings in the whole log (`cpu_build.log`).
- **Full ctest** (the plan's gate, `-j 6`): 280/293 - the 12 "Not Run" are the pre-existing `EXCLUDE_FROM_ALL`
  set (`ds4_*` x5, `hipblaslt_table_list`, `env_report`, `env_switch`, `idle_gate`, `glm_live_pf`,
  `granule_arena*` x2), none linking a changed file; the one red is `host_e2e_py` - the pre-existing
  stderr-capture flake at `serve/test_model_host.py:1214` the review itself assigns to the manager as a
  separate issue (`test_a_host_that_ends_before_its_hello_says_why`: expected `['Segmentation fault']`, got
  `[]` - the uncaptured line), and it passed on re-run here (47.03 s, `host_e2e_rerun.log`), as the review's
  re-run and the previous fix round's did. No red attributable to this branch.
- **The plan's test modules, one at a time**: `store_hip_ram_test` Passed (0.16 s, with phase C),
  `store_stress_test` Passed (18.48 s), `host_place_test` Passed (7.92 s; the `-R` regex also matches the two
  fixture tests beside it, as in the review's re-run - all 3 Passed).
- **HIP syntax of the changed files**: through the one-time configure's
  `scratch/hip-syntax/configure/compile_commands.json` (754 entries; the configure is not re-run - it was run
  once, the integration runs the full sweep once), the 2 database entries carrying this round's changed file -
  `part_memory_device.cpp` (2) - `-fsyntax-only` per entry with the recorded flags: **rc 0 x2**, with the two
  pre-existing `-Wunused-result` warnings (the bare `cudaSetDevice(dev);` in `release()`, the bare
  `cudaGetLastError();` in `compute_capability()`), both on lines this branch did not touch, now at `:93` and
  `:258` (the `<unistd.h>` include shifted them one line from the previous round's `:92`/`:257`). The full
  sweep of 668 files was **not** run here.
  - **No HIP part, no check owed**: `gpu_fake.cpp`/`gpu_fake.hpp` (the fake is the CPU-only test backend - it
    is in no HIP target and no database entry; the syntax configure builds no tests) and
    `store_hip_ram_test.cpp` (a pure CPU test - the fake's memory is host memory underneath). `CMakeLists.txt`
    is a build description; `ANALYSIS.md`/`REPORT-hip-chat-ram-145.md` are documentation.
  - The probe (MB's change) has no database entry but its own HIP branch: `clang++ -fsyntax-only -x hip
    -nogpulib -std=c++20 -I<rocm>/include` - rc 0 (`probe_hip.log`).
- **CUDA build**: `scratch/build-cuda` (nvcc 13.1 via `-DCMAKE_CUDA_COMPILER`, `MAYA_BUILD_TESTS=OFF`), the
  targets the change touches - `saguaro-model` (which compiles `part_memory_device.cpp`, the changed file) -
  `nice -n 10 ninja -C scratch/build-cuda saguaro-model -j 6`: rc 0, the changed TU recompiled and the library
  and executable linked, zero compile warnings (the log's single warning line is CMake's pre-existing
  FetchContent developer note; `host_main.cpp` rebuilt in the same run because the CMakeLists comment edit
  re-ran the configure - it is unchanged by this round). The probe's CUDA branch:
  `/usr/local/cuda-13.1/bin/nvcc -O2 -x cu -c` - rc 0, object only, never run (`probe_cuda.log`,
  `probe_cuda.o`).
- **No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load**; the probe was compiled, never run.

## Plan conformance (the MEASURED ON MORTAR section, now closed)

| # | Plan item (PLAN:15-25) | Status |
|---|------------------------|--------|
| M | the fix covers (a) - a retried unregister followed by the discard | done (previous round, `039afe52be`; re-verified here by phase B green) |
| M | the fix covers (b) - mincore check after unback(), "still resident" treated as refused | done (`2443c7158f`, MA: `unback()` + `retry_refused()`) |
| M | check (c) - every leaving path calls `range_fit(.., 0)` | answered (ME above: holds, verified at source) |
| M | the fake's "refused or did nothing" shape | done (`389eabcafa`, MD: refusal pinned since the previous round; "did nothing" now - with the negative half's fake limit said plainly) |
| M | the probe prints answers + mincore after 0 and 2 s | done (`8df4fd35e6`, MB) |
| M | ANALYSIS.md's "the in-place range path is dead" corrected | done (`ee2bfd4f32`, MC: ANALYSIS.md + the report's restatement) |
| - | CPU build + ctest | done (above) |
| - | HIP syntax of the changed files | done (above: rc 0 x2 + the probe's HIP branch; the no-HIP-part files named) |
| - | CUDA build | done (above) |
| - | One commit per finding | done (`e73369416d` NA, `2443c7158f` MA, `8df4fd35e6` MB, `ee2bfd4f32` MC, `389eabcafa` MD, this report ME) |

## Card runs the manager still owes

1. **The probe on mortar** - no longer waiting on MB: one run now names (a) vs (b).
   `hipcc -O2 -o hip_chat_ram_probe tools/card_tests/hip_chat_ram_probe.cpp`, then `./hip_chat_ram_probe`
   (20 x 2 GiB, ~1 minute - the 2 s samples are 40 s of it). Read it per the header: resident at both
   samples with rc=0 -> (b), the registration lives on; gone at t=0 and back at t=2 s -> (a), the driver
   faults the pages in; gone at both -> the give-back lands.
2. **The engine's ledger on mortar with the branch**: `other` no longer climbs by a chat's share after "the
   least recently used leaves it"; watch the `[mem] a give-back was refused` line - under MA, a "successful
   but still resident" unregister now shows up in that line and the ledger's "the give-backs refused" column
   (at its own rate-limited site) instead of vanishing - and at rest the column should read 0.00.
3. **The device card tests** (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real
   card.

## Rules, locks, disclosures

- No GPU of any kind at any point; every card run above is the manager's. No new `SAGUARO_*` read (nothing to
  allowlist, no switch-table change owed); D-069 clean - no decision by card product name anywhere in the
  diff (the fake's shapes key on behaviour; the measurement names are documentation); no secrets; no path
  outside the repo but the sanctioned toolchains (the ROCm syntax tree and `nvcc` - compilers and headers,
  never a card).
- Locks/threads: no new lock. `pages_resident` is a pure syscall reader on the seat's single-owner rule (the
  seat's `refused_`/`ranges_` stand on the same one; the writer thread still only reaches `copy()`);
  `retry_refused()` still runs holding no seat lock. The fake's knob stands under the fake's one mutex like
  every other knob, and `configure()` resets it with the rest of the state.
- Behaviour with the changes inert: the fake's knob defaults off (every existing path byte-identical); on a
  healthy card `pages_resident` reads false and give-backs land exactly as before - the check only withholds
  landing from give-backs whose pages are verifiably still held, which is the point; `retry_refused()`'s NA
  change only stops re-unregistering a pointer that is no longer registered.
- Commits: one per finding - `e73369416d` (NA), `2443c7158f` (MA), `8df4fd35e6` (MB), `ee2bfd4f32` (MC),
  `389eabcafa` (MD) - then this report (ME, named-path); no `git add -A`; no Co-Authored-By/Claude-Session/
  Assisted-by lines; nothing pushed (the manager's job).
- `serve/qfn_engine.py` untouched (the diff has no `serve/` file). The test removes the file it creates
  (`HIP_RAM_TEST_LOG` under the build tree, `store_hip_ram_test.cpp:102`).