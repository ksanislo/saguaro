Verdict: FIX-FIRST

# REVIEW-RESULT: hip-chat-ram-145 (re-review of the MA-ME/NA fix round)

`git diff a92f4194e794d8e3d26ba35692babc6e78ed9b9d..HEAD` (12 files, +1537/-268; HEAD `f824b9c81a`) read
against `PLAN-hip-chat-ram-145.md` - including its "MEASURED ON MORTAR 12-30 ~04:12 PST (manager)" section
(`PLAN-hip-chat-ram-145.md:15-25`, binding on this review) - plus `REPORT-hip-chat-ram-145.md` and
`FIX-REPORT.md`. Every gate re-executed here, CPU-only, no card of any kind; logs under
`scratch/review-145c/`.

The previous review's five FIX-FIRST findings and its nit are all delivered and verified below: MA
(`2443c7158f`), MB (`8df4fd35e6`), MC (`ee2bfd4f32`), MD (`389eabcafa`), ME (answered, `FIX-REPORT.md:124-147`),
NA (`e73369416d`). The verdict is FIX-FIRST again on one ground: MA's new residency check - the mechanism this
whole round added to cover the plan's explanation (b) - does not do what its comment, its commit message and
the FIX-REPORT say it does (`NB` below): it samples the piece's FIRST page 16 times, not "at most 16 pages
evenly spaced" (`runtime/mem/src/part_memory_device.cpp:417-421`). The plan's own words are "mincore on the
range, a few pages, cheap" (`PLAN-hip-chat-ram-145.md:22-23`); the code checks one page. One line fixes it,
everything needed is in the worktree, so no `./BLOCKED.md`.

## FIX-FIRST finding

**NB - `pages_resident()` samples the same first page 16 times; the evenly-spaced sampling the fix round
documents does not exist** (`runtime/mem/src/part_memory_device.cpp:409-428`, call sites `:352` and `:453`).
The loop computes the offset and steps through the piece:

```cpp
const size_t step = npages > kProbePages ? (npages - 1) / (kProbePages - 1) : 1;
for (size_t i = 0; i < npages; i += step) {
    unsigned char v = 0;
    if (::mincore(p, pagesz, &v) != 0) return false;   // :419 - no i*pagesz offset: always the piece's first page
    if (v & 1) return true;
}
```

`i` is dead in the body: every one of the ~16 iterations asks mincore about `p` - the piece's first page.
What the code says instead: the function's own comment (`:403-404`: "at most kProbePages, evenly spaced, the
span's ends included"), commit `2443c7158f` ("a few pages of the piece are sampled with mincore"), and
`FIX-REPORT.md:25-26` ("at most 16 pages sampled evenly across the piece's span"). None of the three is true
of the code. Note also that even with the offset added, "the span's ends included" would still be false: for
a 2 MiB piece (npages = 512, step = 34) the samples are pages 0, 34, ..., 510 - the last page (511) is never
sampled; the fix should pin the last sample to `npages - 1`.

Why it matters - this is the plan's (b) proof and it reads one page:

- The plan: "after unback() check that the pages are really gone (mincore on the range, a few pages, cheap)
  and treat 'still resident' as refused too" (`PLAN-hip-chat-ram-145.md:22-23`). A one-page check is not "a
  few pages"; it is the plan's ask with the sampling removed.
- The failure it admits is this branch's own signature: a piece whose pages are PARTLY held - some resident,
  the first gone (a driver that re-faulted or pinned a subset, a split THP range, a partially restored
  userptr) - reads "gone": the give-back lands, `refused_giveback_bytes()` drops, the ledger reports it landed
  while bytes stay held (MA's whole reason to exist: "the seat lands a give-back by the pages and not by the
  calls' answers alone", `2443c7158f`). The previous round's F1 was FIX-FIRST for exactly this class on this
  same path; NB is the narrower case of it, in the mechanism added to close F1's class for (b).
- Reachability, said plainly so the round is scoped honestly: the plan's named (b) shape (the registration
  lives on -> the driver holds the piece's pages) is all-or-nothing per piece - the registration pins the
  whole piece, and under mortar's always-on THP a 2 MiB piece is one huge page - so the first-page check does
  still catch THAT shape (first page resident -> refused). NB bites on partial retention, which the plan does
  not name and the fake cannot build. The fix is nonetheless the one line the code's own comment asks for;
  merging a check that samples 1/16 of its documented span, with three documents claiming otherwise, is not
  this process's standard.
- The test cannot catch it, and the round's redness runs do not exercise the addresses: on the fake the
  memory is real and the seat's madvise a real `MADV_DONTNEED`, so after the discard NO page is resident -
  page 0 or page 511, the check answers the same (the test's own comment says the limit,
  `runtime/conv/tests/store_hip_ram_test.cpp:255-260`); the forced always-resident redness
  (`scratch/fix-145c/store_hip_ram_test_falsepos.log`) proves the wiring, not the sample addresses. No new
  fake shape is owed for the fix - the limit is the same one MD disclosed - but the comment beside the fix
  should say the sampling is sparse by design (16 of up to 512 pages) so the next reader does not over-trust
  it.

Fix shape (coder, one line + comment): `::mincore((char*) p + i * pagesz, pagesz, &v)`; pin the last sampled
index to `npages - 1` (or compute the indices as `i * (npages - 1) / (kProbePages - 1)`) so the span's ends
are really included, as the comment claims; align the comment with what the loop does. Then re-run the owed
gates at the fixed tip: CPU build, `store_hip_ram_test` (one at a time), HIP syntax of the changed file's
database entries, the `saguaro-model` CUDA rebuild - the same set this review ran (below), no card.

## Nits (fix in the same round; not the verdict's ground)

- NC `tools/card_tests/hip_chat_ram_probe.cpp` - the plan's Wanted line names the operations "register /
  GPU use / unregister / madvise" (`PLAN-hip-chat-ram-145.md:24-25`); the probe performs no GPU-use step -
  nothing ever touches the registered range from the device. The three outputs the line requires are all
  there (both calls' answers, resident pages by mincore, at t=0 and t=2 s, plus the post-register baseline),
  and this review's reading is that (a) vs (b) is nameable without a device step: (b)'s signature - the
  driver holds the pages - shows resident at t=0 through the elevated refcount `madvise` cannot discard, and
  (a)'s - KFD's userptr restore - faults the pages back in "some ms later" on its own timing (QFN's comment,
  `ANALYSIS.md:101-104`), which the 2 s sample covers; the previous round's binding MB framing scoped exactly
  what landed. But the literal plan line names GPU use, so it is said here: if the manager wants the probe in
  the engine's full shape, one device copy over the range (a `cudaMemcpy`/`hipMemcpy` H2D after "register",
  and one after "freed" to invite a fault-in) is a few lines and makes the card run airtight. Related timing
  note: with MB's 20 x 2 s samples the default run is now ~1-2 minutes (40 s of it sampling plus the per-round
  2 GiB memory work), at or slightly past the plan's step-4 "< 1 minute" - the two plan asks (the 0 s / 2 s
  sampling, the < 1 minute) collide; the Wanted line wins and the header says "~1 minute", but the manager
  should expect a minute or two, or take fewer rounds (`[rounds]` tunable).
- ND `scratch/hip-chat-ram-145/ANALYSIS.md` - the MC fix corrected the claims but left the step-1 line
  references at their pre-fix positions: the table (`:23-27`) cites `DevicePartMemory::alloc` at
  `part_memory_device.cpp:39` (now `:74`), `range_open`'s mmap at `:90` (now `:131`), `pin()` at
  `:263-275, :289-293` (now `:359-363`); section 2's `unback` bullet cites `:276-288` (now `:320-358`) and
  the probe's unregister at `:302` (now `:375`); D1/D2 cite `:284-286`/`:302` (now `:334-344`/`:375`). The
  document says it describes "the code at this branch's tip" - the tip moved under it. Documentation-only,
  in scratch/; the coder may refresh the references or date them at `5e009394bb`.

## What the fix round got right (verified here, against the previous review)

- MA (`2443c7158f`): the residency check exists and is wired at both points - after `unback()`'s unregister
  and discard both answer success (`part_memory_device.cpp:352-356`, refused with both flags at its own
  rate-limited site `kSiteResident`), and after the retry's madvise (`:453-459`, the entry stands while the
  pages are still resident). A mincore that cannot read proves nothing (returns false, `:419`) - an
  unreadable check cannot inflate the figure for the process's life. The device-range path
  (`vmm_unmap`/`vmm_release`, `:323-326`) and the non-Linux build are untouched. The mechanism is right; NB is
  its sampling.
- MB (`8df4fd35e6`): `say_resident` (`hip_chat_ram_probe.cpp:109-125`) mincores the whole range (a vector,
  not one page - the probe's own sampling is correct, unlike NB), prints at t=0 and after the 2 s sleep
  (`:179-181`), with the post-register baseline (`:166`) and both calls' answers beside them; both samples
  are read while the range is still mapped (the munmap moved after them, `:182`). The header's read-the-output
  guidance (`:23-31`) names (a) vs (b) by the residency pattern. Both branches compile here, never run.
- MC (`ee2bfd4f32`): `ANALYSIS.md:29-46` now carries the measured fact (the in-place ranges are ALIVE on
  mortar, `same_address()` true, the pagemap figures, VmLck/VmPin 0), dated and attributed to
  `ref/mortar-mappings.txt`; section 2 (`:69-72`) and 3.2 (`:106-110`) restate the consequence - `unback()`
  is the LIVE give-back path on mortar, so (a)/(b) are the live questions and QFN's "ROCm keeps the
  registration after a successful unregister" warning is exactly mortar's situation. The report's restatement
  (`REPORT-hip-chat-ram-145.md:29-41`) matches, with the first round's error said plainly. (ND: the stale line
  references.)
- MD (`389eabcafa`): `unreg_did_nothing_next(n)` (`gpu_fake.cpp:516-519`) answers `kSuccess` while keeping
  the `host_allocs` entry - the fake's pinned figure keeps counting the bytes, the plan's "did nothing"
  shape; `configure()` resets it with the rest of the state (`gpu_fake.cpp:209-214`, `s = State{}`); default
  off, every existing path byte-identical. Test phase C (`store_hip_ram_test.cpp:248-287`) pins the shape and
  the seat's check not false-positive; the negative half's fake limit is stated in the test's comment
  (`:255-260`) and in `FIX-REPORT.md:112-122` - honest. The redness logs check out: knob ignored -> the
  pinned-bytes check red (0 vs 2 MiB, `scratch/fix-145c/store_hip_ram_test_noknob.log`); residency forced
  always-resident -> the figure checks red in phases B and C (2097152 held, `..._falsepos.log`).
- ME (answered, `FIX-REPORT.md:124-147`): the (c) check - verified again at source this round:
  `Store::release_region` (`runtime/conv/src/store.cpp:549-555`) gates on `reg.run_cells > 0` before
  `range_fit(reg.base, 0)`; `release_kept` (`:1288-1296`) the same per kept part; `~Store` (`:237-241`) runs
  `free_views` + `release_kept` per record; store.cpp is 2830 lines, the plan's `:2797`/`:2920` not release
  paths in this tree, as the report says. It holds.
- NA (`e73369416d`): `retry_refused()` clears `q.unreg` once the unregister lands (`:441-447`), so a refused
  madvise retries on its own instead of re-unregistering a dead pointer every later retry; with MA's check
  the entry's later retries are madvise + residency proof alone, and the figure stays honest until the pages
  go or the range's munmap reconciles (`drop_refused_in`, `:479-492`).
- The earlier rounds' fixes re-verified at source: F1 (the refused unregister's entry carries the discard,
  `:334-337`; the retry orders the discard after the unregister, `:437-463`), F2 (`drop_refused_in` at both
  munmaps, `:135` and `:183`, before the unmap; the destructor's close-all, `:69`), N1 (the EOF newline),
  N2 (`refusal_said`'s errno resets with the window, `:60-62`), N4 (the test's phases B and C).

## What I re-ran here (no card of any kind; logs under `scratch/review-145c/`)

- HIP syntax of the changed files, through the one-time configure's
  `scratch/hip-syntax/configure/compile_commands.json` (754 entries; the configure NOT re-run, the full sweep
  NOT run - the integration runs it once): the 3 entries carrying a changed file or a changed header -
  `part_memory_device.cpp` x2, `host_main.cpp` x1 (the only database TU carrying the changed
  `app/model_host/host_ram.hpp`, which carries `giveback_refusals.hpp`) - `-fsyntax-only` per entry with the
  recorded flags: rc 0 x3 (`hip_0_...log`-`hip_2_...log`), only the two pre-existing `-Wunused-result`
  warnings at `part_memory_device.cpp:93` (the bare `cudaSetDevice(dev);` in `release()`) and `:258` (the
  bare `cudaGetLastError();` in `compute_capability()`) - both verified against the base (`a92f4194e7`'s
  `:56` and `:214`) and against the diff hunks (neither line is in a changed hunk; the branch's added lines
  shifted them). The probe's HIP branch (no database entry): ROCm `clang++ -fsyntax-only -x hip -nogpulib
  -std=c++20` - rc 0 (`probe_hip.log`). No HIP part, no check owed: `gpu_fake.cpp`/`gpu_fake.hpp` (the
  CPU-only fake, in no HIP target and no database entry), `store_hip_ram_test.cpp` (pure CPU test),
  `CMakeLists.txt` (build description), `ANALYSIS.md`/`REPORT-*.md`/`FIX-REPORT.md` (documentation).
- CUDA build of the touched targets: `scratch/build-cuda` (nvcc 13.1 via `-DCMAKE_CUDA_COMPILER`,
  `MAYA_BUILD_TESTS=OFF`); removed the two touched objects (`part_memory_device.cpp.o` in saguaro-model,
  `host_main.cpp.o` in saguaro_host), `nice -n 10 ninja -C scratch/build-cuda saguaro-model -j 6` - rc 0,
  both changed TUs recompiled, the library and the executable linked, zero warnings (`cuda_build.log`); the
  compile line verified to carry `/usr/local/cuda-13.1/targets/x86_64-linux/include` and
  `-DNEMOCHONK_BACKEND_CUDA=1` (`ninja -t commands`). The touched target set is `saguaro-model` alone with
  tests off (the device card tests that also compile `part_memory_device.cpp` are `MAYA_BUILD_TESTS` + GPU
  targets - the manager's card runs, listed below). The probe's CUDA branch: `nvcc -O2 -x cu -c` - rc 0,
  object only, never run (`probe_cuda.log`, `probe_cuda.o`).
- CPU build (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`) after touching the five changed sources/
  headers: rc 0, 58 targets, zero warnings in any file this branch changed (the log's two warning lines are
  pre-existing ones in unchanged `app/model_host/tests/host_place_test.cpp:775`, `:1168`, recompiled because
  it includes the changed `host_ram.hpp`) (`cpu_build.log`).
- Full ctest (the plan's gate, `-j 6`): 281/293 ran, ZERO red - the 12 "Not Run" are the pre-existing
  `EXCLUDE_FROM_ALL` set (`ds4_*` x5, `hipblaslt_table_list`, `env_report`, `env_switch`, `idle_gate`,
  `glm_live_pf`, `granule_arena*` x2), none linking a changed file (`ctest.log`). The `host_e2e_py` flake
  passed this run (no re-run owed).
- The branch's test modules one at a time: `store_hip_ram_test` Passed (0.13 s, with phases A/B/C);
  `store_stress_test` Passed (22.32 s); `host_place_test` Passed (6.92 s, with the two fixture tests the
  regex picks up beside it, as in the previous rounds - all 3 Passed).
- No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; the probe was compiled, never run.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Find the holder: park->leave trace, unback()'s results checked, the HIP differences stated | done (`5e009394bb`; the analysis corrected to the measurement in `ee2bfd4f32`, MC) |
| 2 | Every refused give-back said once in words with its size, rate-limited; the ledger names the holder | done (`17f0832b91`; N2's errno fix `e2f2b71556`; the ledger column re-verified at `host_ram.hpp:84-100`) |
| 3 | Fix what the code shows + fake-card test (no growth in place, unregister refused once): park, grow, leave, 200 chats, bytes return | done (`5682572844`; F1 `039afe52be`, F2 `2c862e67b4`, N4 `655dde821a`, MA `2443c7158f`, NA `e73369416d`; the test's phases A/B/C pass here) - but MA's residency check carries NB below |
| 4 | Card probe (take, grow, register, free 20 x 2 GiB, RssAnon after each step), not run | done (`bd65080152`; MB's sampling `8df4fd35e6`); nit NC (no GPU-use step; the run now ~1-2 minutes) |
| M | MEASURED: ANALYSIS.md's "the in-place range path is dead" corrected | done (`ee2bfd4f32`, MC); nit ND (stale line references) |
| M | MEASURED: the fix covers (a) - a retried unregister followed by the discard | done (`039afe52be`; pinned by phase B, red log `scratch/fix-145/store_hip_ram_test_nof1.log`) |
| M | MEASURED: the fix covers (b) - mincore check after unback(), "still resident" refused | done (`2443c7158f`) but the check's sampling is NB below - the one ground of this verdict |
| M | MEASURED: check (c) - every leaving path calls range_fit(.., 0) | answered (`FIX-REPORT.md:124-147`, ME); re-verified at source here, it holds |
| M | MEASURED: the fake's "refused or did nothing" shape | done (refusal `655dde821a` + pinned phase B; "did nothing" `389eabcafa` + phase C; the negative half's fake limit disclosed) |
| M | MEASURED: the probe prints answers + mincore after 0 and 2 s | done (`8df4fd35e6`, MB); nit NC |
| - | CPU build + ctest | done, re-run green here (above) |
| - | HIP syntax of the changed files | done, rc 0 x3 + the probe's HIP branch here (above) |
| - | CUDA build | done, rc 0 here (above) |
| - | One commit per step | done (22 commits on the branch, no forbidden trailers - checked; the fix round's one commit per finding) |
| - | REPORT-hip-chat-ram-145.md | done (`75c8e54aef`; the fix rounds `aa408a4162`, `f824b9c81a`; `FIX-REPORT.md` for the findings) |

Phase A of the test still models `same_address() == 0` (the disjoint fake) while the measurement says mortar
is the other shape; phase B is the mortar-matching one and phase C the (b) shape - the plan names both
shapes (step 3's "no growth in place" and the MEASURED correction), so this stands as noted in the previous
rounds, not a finding.

## D-069, locks, threads, generated files, paths, secrets

- D-069: no decision by card product name in the fix round - the fake's shapes key on behaviour
  (`disjoint_device_pointer`, `unreg_did_nothing_next`, `fail_next_unregistrations`), the seat keys on the
  probe's answer and the pages; the RX 9070 XT / gfx1201 names are comments and documentation. Clean.
- Behaviour with the changes inert: the fake's knobs default off (`gpu_fake.hpp:93`, `gpu_fake.cpp:67-68`;
  `configure()` resets them), `retry_refused()`/`drop_refused_in()` on an empty list are no-ops, and on a
  healthy card `pages_resident` reads false and give-backs land exactly as before - the check only withholds
  landing from give-backs whose pages are verifiably still held (NB: today it withholds from far fewer than
  documented). The ledger's unconditional change is the column the plan requires (step 2), `0.00` normally.
  No new `SAGUARO_*` read in the diff (nothing to allowlist).
- Locks/threads: no new lock anywhere in the fix round. `refused_`/`ranges_`/`same_` stand on the seat's
  single-owner rule (`part_memory_device.cpp:385-387`); `retry_refused`/`drop_refused_in`/`pages_resident`
  run on the owner thread, holding no seat lock; the writer thread only reaches `copy()`; the fake's knobs
  stand under the fake's one mutex like every other knob, taken alone inside `host_unregister` (no nested
  acquire - the setters are called from the test's main thread). The figure stays one process-wide relaxed
  atomic (`giveback_refusals.hpp:16-19`).
- Stdout/stderr interleaving: each refusal line is one glibc-locked `fprintf(stderr, ...)`
  (`part_memory_device.cpp:57-59`); the probe's prints are one `printf` + `fflush` each. No torn line.
- Generated files: `serve/qfn_engine.py` untouched (the diff has no `serve/` file).
- Paths/secrets: the probe reads its own `/proc/self/status` only (`hip_chat_ram_probe.cpp:76`); no secret,
  no path outside the repo but the sanctioned toolchains (the ROCm syntax tree and `nvcc` - compilers and
  headers, never a card). The test's log file is under the build tree and removed (`store_hip_ram_test.cpp:105`).

Rules checked: ref/RULES.md (plans/arch-next/SPEC-saguaro.md is not in this worktree - verified, the reports'
precedent) - builds at <= 6 jobs under `nice -n 10`; HIP: only the changed files' database entries, the full
sweep not run here (the integration runs it once); no card of any kind, no GPU test binary, no engine; the
probe compiled, never run; no secrets; nothing pushed (the manager's job); REVIEW-RESULT.md the only file
written and committed, named path, no code edited.

## Card runs the manager still owes

1. The probe on mortar - unblocked (MB landed): `hipcc -O2 -o hip_chat_ram_probe
   tools/card_tests/hip_chat_ram_probe.cpp`, then `./hip_chat_ram_probe` (default 20 x 2 GiB, ~1-2 minutes -
   the 2 s samples are 40 s of it; fewer rounds or a smaller size on a slower machine, the shape is what
   matters). Read per the header (`hip_chat_ram_probe.cpp:23-31`): resident at both samples with rc=0 from
   both calls -> (b), the registration lives on after a "successful" unregister; gone at t=0 and back at
   t=2 s -> (a), the driver faults the discarded pages in again; gone at both -> the give-back lands. If
   NC's GPU-use step is added first, run it with the device copies; without it, the two explanations are
   still told apart by the residency pattern (this review's reading, NC).
2. The engine's ledger on mortar with the branch: after "the least recently used leaves it", `other` no
   longer climbs by the chat's share; watch the `[mem] a give-back was refused` line (now said at three
   sites - the unregister, the discard, and MA's residency check) and the ledger's "the give-backs refused"
   column (0.00 normally; under (b), a "successful but still resident" unregister shows up there instead of
   vanishing - NB's sampling note: a partly-held piece can still slip the first-page check, so do not read a
   quiet column as proof of full coverage until NB lands).
3. The device card tests (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real
   card - the device seat this branch changed; `MAYA_BUILD_TESTS=OFF` here ran no GPU target.
4. The 668-file HIP sweep and the full GPU builds at integration (RULES: the integration runs them once).

The re-run owed after NB's fix: the CPU build, `store_hip_ram_test` (one at a time), the HIP syntax of the
changed file's database entries, and the `saguaro-model` CUDA rebuild - the set this review ran above; no
card work waits on NB (the probe's own sampling is correct, MB verified).

REVIEW-RESULT.md the only file written (and committed, named path - the standing pattern past the shared
git-dir exclude); no code edited; logs under `scratch/review-145c/`; relative paths only; no `cd` out, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; no Co-Authored-By/
Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed; review_lint OK.