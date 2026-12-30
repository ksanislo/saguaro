# REVIEW-RESULT: hip-chat-ram-145 (on AMD a chat that leaves RAM gives its memory back)

FIX-FIRST

`git diff a92f4194e794d8e3d26ba35692babc6e78ed9b9d..HEAD` (10 files, +780/-10: the analysis, the refusal
check + ledger naming, the seat's retry + the fake's AMD shape, the 200-chat test, the card probe, the report)
read against `PLAN-hip-chat-ram-145.md` and `REPORT-hip-chat-ram-145.md`, and re-run here CPU-only with no GPU
of any kind. Every plan item is delivered and every gate re-executed green in this worktree - but the fix itself
has two correctness holes on the very refusal path the branch exists to handle, so the verdict is FIX-FIRST, not
a formality about a missing item.

## FIX-FIRST findings (correctness, in the delivered fix)

**F1 - a refused unregister, once it lands on retry, never completes its discard**
(`runtime/mem/src/part_memory_device.cpp:326-330` vs `:383-402`). `unback()`'s refused-unregister entry is kept
with `discard=false` (`:328` - the comment at `:323-325` says "the discard waits for the unregister"), but
`retry_refused()` only madvises when `q.discard` is set (`:388`), and nothing ever sets it for these entries.
So when the retry's `unregister_host` lands, the entry is dropped and the figure decremented (`:399-400`) while
the piece's `MADV_DONTNEED` never runs: on the keep-open range paths - `range_fit(p, 0)` from
`Store::release_region` (`runtime/conv/src/store.cpp:550`) and `Store::release_kept`
(`runtime/conv/src/store.cpp:1291`), where the addresses stay for the record's next owner - the pages stay
resident while the ledger reports the give-back landed. That is this branch's own silent-retention signature
re-introduced in a corner: bytes held, figure says 0, `other` climbs again unnamed. The discard-refused entry
(`unreg=false, discard=true`, `:334`) retries correctly; the gap is exactly the unreg-refused one. Fix shape:
keep `discard=true` for unback's entries and madvise after the unregister lands - the probe's entry (`:356`)
must then be resolved when its range's munmap happens (F2), or it would madvise a dead address forever.

**F2 - refused entries hold raw pointers across the range's munmap; on a real card they can never land, and a
landed retry could unregister a later occupant** (`runtime/mem/src/part_memory_device.cpp:354-357`,
`:131-134`, `:174-184`, `:383-402`). Two shapes dangle: the probe's piece - `range_open` munmaps the whole
range right after the refusal (`:131-134`), yet the entry is kept (`:356`); and any unback-refused piece whose
range is later closed - `range_close` munmaps after `range_fit(p, 0)` (`:174-184`). On a real driver the
kernel already dropped the registration at munmap, so the retry's `unregister_host` on the dead pointer fails
every time: the entry never lands, `refused_giveback_bytes()` stays inflated for the process's life (the
ledger's new "the give-backs refused" column counts bytes that are not held, `other` under-counts by the same
amount forever), and every seat call retries a doomed unregister. Worse, if a later `mmap` reuses the address
and the piece is re-registered, the retry unregisters the NEW occupant's registration while the engine believes
it is registered. The fake cannot show any of it: `gpu_fake`'s `host_allocs` map survives munmap
(`src/gpu/fake/gpu_fake.cpp:501-516`), so the retry "lands" there - which is why the test is green. Fix shape:
reconcile `refused_` against the range's `[va, va + va_bytes)` span at `range_close` (and the probe's munmap
path) - the pages go with the unmap, so drop the entry and the figure there instead of retrying a dead pointer.

Both holes need a driver refusal to appear (rare by design), and both live in the fix's core promise - "a
refused give-back lands" - so they are FIX-FIRST rather than nits: the ledger can report a landed give-back
while the bytes are still held (F1) or count bytes that are not (F2), which is the exact failure mode this
branch was opened for.

## What I re-ran here (no card of any kind; every log under `scratch/review-145/`)

- **CPU build**: `ninja -C scratch/build-cpu -j 6` after touching the four changed sources/headers - rc 0,
  125 targets relinked, 15 warning lines, none in any changed file (`cpu_build.log`).
- **ctest** (`ctest -j 6`, as the plan names): 280/293 passed, 12 Not Run - the same pre-existing
  `EXCLUDE_FROM_ALL` set the report lists (`ds4_*` x5, `hipblaslt_table_list`, `env_report`, `env_switch`,
  `idle_gate`, `glm_live_pf`, `granule_arena*` x2), none linking a changed file - and one failure:
  `host_e2e_py`'s `test_a_host_that_ends_before_its_hello_says_why`
  (`serve/test_model_host.py:1200-1214`), a stderr-capture race in the Python harness. Re-run alone: passed
  (`ctest -R "^host_e2e_py$"`, 44 s). The branch touches no Python (diff has no `serve/` file) and the test
  drives a fake shell-script host, so it is a pre-existing flake, not the branch's - said so because the
  report's "281/293" did not survive a second run on this box.
- **`store_hip_ram_test`**: rc 0, "200 chats grown, parked and left; the bytes held returned to the start"
  (`store_hip_ram_test.log`) - the test passes and is registered in ctest (`CMakeLists.txt:1138-1151`).
- **HIP syntax of the changed files** (rocm-7.1-syntax, gfx1201, through the one-time configure's
  `scratch/hip-syntax/configure/compile_commands.json`, `-fsyntax-only` per entry, full sweep NOT run - the
  integration runs it once): all 3 database entries carrying a changed file - `app/model_host/host_main.cpp`
  (1) and `runtime/mem/src/part_memory_device.cpp` (2) - rc 0. Two `-Wunused-result` warnings
  (`part_memory_device.cpp:90`, `:253`), both on lines the branch did not touch (verified against the base:
  the bare `cudaSetDevice(dev);` is at `a92f4194e7`'s `:56`) - pre-existing, but the report's "clean"
  overstates by those two lines (nit N3).
- **The probe's HIP branch** (not in the database - it is a standalone tool, not a build target):
  `clang++ -fsyntax-only -x hip -nogpulib` through rocm-7.1-syntax - rc 0 (`probe_hip_syntax.log`).
- **CUDA build of the changed targets**: `scratch/build-cuda` (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=80`,
  `MAYA_BUILD_TESTS=OFF` - `saguaro-model` is the one target the change touches in that configure): the two
  touched TUs (`part_memory_device.cpp`, `host_main.cpp` carrying the changed `host_ram.hpp` /
  `giveback_refusals.hpp`) recompiled against the real CUDA 13.1 runtime, `saguaro-model` linked, rc 0, zero
  warnings (`cuda_build.log`). The probe's CUDA branch: `nvcc -O2 -x cu -c` - rc 0, object only, never run
  (`probe_cuda.o`).
- No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load; the probe was compiled, never run.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Find the holder: park->leave trace at file:line, `unback()`'s unregister + madvise checked, the HIP differences stated as shown vs only-possible | done (`5e009394bb`, `scratch/hip-chat-ram-145/ANALYSIS.md` - D1-D4 real at the lines given; glibc arenas / kept pieces / the write's copy / ROCm's pools / THP set aside with evidence) |
| 2 | Every refused give-back said once in words with its size, rate-limited; the ledger names the holder instead of `other` | done (`17f0832b91`; `part_memory_device.cpp:41-60`, `host_ram.hpp:84-97` - the rate limiter and the naming match the plan's words) |
| 3 | Fix what the code shows + a fake-card-HIP test (no growth in place, unregister refused once): park, grow, leave, 200 chats, the bytes return | done but the fix carries F1/F2 above (`5682572844`; the test is exactly the plan's shape, green here, and red-without-retry by its `refused_giveback_bytes()` checks at `store_hip_ram_test.cpp:135,163`) |
| 4 | A card probe (take, grow, register, free 20 x 2 GiB, `RssAnon` after each step, < 1 min), not run | done (`bd65080152`, `tools/card_tests/hip_chat_ram_probe.cpp` - both branches compile here, not run; the manager runs it on mortar) |
| - | CPU build + ctest | done, re-run here green (above; the one red is a pre-existing Python flake, passes on re-run) |
| - | HIP syntax of the changed files | done, re-run here rc 0 (above; 2 pre-existing warnings on untouched lines) |
| - | CUDA build | done, re-run here rc 0 (above) |
| - | One commit per step | done (5 commits, `5e009394bb` / `17f0832b91` / `5682572844` / `bd65080152` / `75c8e54aef`, no forbidden trailers) |
| - | `REPORT-hip-chat-ram-145.md` | done (`75c8e54aef`) |

Nothing deferred by the coder; no test changed from answered to refused, no assertion weakened (the diff only
adds a test). Pushing is the manager's job - the local branch's commits satisfy the plan.

## Nits

- N1 `runtime/mem/include/saguaro/mem/giveback_refusals.hpp:21` - no newline at EOF.
- N2 `runtime/mem/src/part_memory_device.cpp:50` - `refusal_said`'s `s.err` is sticky: once set, every later
  line of that site shows the first refusal's errno. Only the discard site ever passes one (the unregister
  sites pass `0`), so the impact is a stale errno in a rate-limited line - misleading, not wrong.
- N3 the report's "HIP syntax ... clean" (`REPORT-hip-chat-ram-145.md:93-98`) - rc 0, but two pre-existing
  `-Wunused-result` warnings print for `part_memory_device.cpp` (see above); "clean" should say "rc 0, two
  pre-existing warnings on untouched lines".
- N4 the test refuses only the probe's unregister (`fail_next_unregistrations(1)` is consumed by the first
  unregister call, `store_hip_ram_test.cpp:110`); `unback()`'s refusal path (`part_memory_device.cpp:326-336`)
  - where F1 lives - is never refused in any test. A second refusal aimed at a chat piece's unregister (the
  fake's counter is n per call) would pin F1's fix the way the current test pins the retry.
- The `host_e2e_py` flake (`serve/test_model_host.py:1200-1214`) is worth a separate issue for the manager:
  a stderr line the harness fails to capture within its window makes the module red at random.

## D-069, locks, threads, interleaving, generated files, paths, secrets

- D-069: no decision by card product name - the fake's AMD shape keys on behaviour (`disjoint_device_pointer`,
  `src/gpu/fake/gpu_fake.hpp:94`), off by default; the seat keys on the `same_address()` probe's answer, not
  a card name. Comments naming the RX 9070 XT are documentation. Clean.
- Behaviour with the change inert: `gpu_fake`'s two new knobs default off (`gpu_fake.hpp:94`,
  `gpu_fake.cpp:67`), so every existing fake path is byte-identical; the seat's `retry_refused()` on an empty
  list is a no-op; the ledger line's only unconditional change is the new column the plan itself requires
  (step 2). No `SAGUARO_*` switch owed: the diff adds no new setting read (the one `SAGUARO_` string in the
  added lines is ANALYSIS.md's prose).
- Locks/threads: `refused_`, `ranges_`, `same_` and `refusal_said`'s statics stand on the seat's single-owner
  rule (`part_memory_device.cpp:364-366`, `part_memory.hpp:13-14`) - verified: the writer thread only ever
  reaches `copy()` (`runtime/conv/src/store.cpp:234`), which touches none of them; the transient threads
  (`store.cpp:90-145`) only read files into vectors; the ledger reads the one atomic
  (`host_ram.hpp:88`). No nested acquire: `retry_refused` runs at the top of each seat method holding no lock,
  and the fake's `mtx()` is taken alone inside `host_unregister`. Each refusal is one `fprintf(stderr, ...)`
  call - glibc-locked, no torn line.
- Generated files: `serve/qfn_engine.py` untouched (diff has no `serve/` file).
- Paths/secrets: the probe reads its own `/proc/self/status` only; the seat's `/sys` NUMA read is pre-existing;
  no secret, no path outside the repo but the sanctioned toolchains.

Rules checked: ref/RULES.md (plans/arch-next/SPEC-saguaro.md is not in this worktree; the report's precedent) -
no new `SAGUARO_*` read (no allowlist row, no switch-table change owed); builds at <= 6 jobs under
`nice -n 10`; no card of any kind; the full HIP sweep not run here (the integration runs it once); nothing
pushed (the manager's job); no secrets; the test removes the file it creates (`store_hip_ram_test.cpp:94`).

## Card runs the manager still owes (none added by this review)

1. The probe on mortar (`hipcc -O2 -o hip_chat_ram_probe tools/card_tests/hip_chat_ram_probe.cpp`, then run;
   20 x 2 GiB, < 1 minute) - F1/F2 are host-side and do not change what the probe grades, but the probe's own
   verdict on the held pages is still owed.
2. The engine's ledger on mortar with the branch: `other` no longer climbs by a chat's share after
   "the least recently used leaves it"; watch the `[mem] a give-back was refused` line and the new
   "the give-backs refused" column.
3. The device card tests (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real card.

If F1/F2 are fixed, the re-run owed is: `store_hip_ram_test` plus a refusal aimed at a chat piece's unregister
(N4), the three gates above, and the probe unchanged.

REVIEW-RESULT.md the only file written (and committed, named-path `-f` past the shared git-dir exclude, the
standing pattern); no code edited; logs and the entry list under `scratch/review-145/`; relative paths only;
no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; test modules one at a time; no
Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed; review_lint OK.