# FIX-REPORT: hip-chat-ram-145 - the review's findings fixed

The review (`REVIEW-RESULT.md`, tip `6e88d0fe86`) is FIX-FIRST on two correctness holes in the delivered fix,
both on the refusal path the branch exists for. Both are fixed here, plus every cheap nit; each fix is its own
commit, named-path. No card of any kind was used: no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi`
load; builds at <= 6 jobs under `nice -n 10`; logs under `scratch/fix-145/`; relative paths only; no `cd` out,
no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the plan's test modules, one at a time. Nothing pushed.

## FIX-FIRST findings

### F1 - a refused unregister, once it lands on retry, never completes its discard - FIXED (`039afe52be`)

`unback()`'s refused-unregister entry was kept with `discard=false` ("the discard waits for the unregister"),
but `retry_refused()` only madvises when `q.discard` is set - so when the retry's `unregister_host` landed,
the entry was dropped and the figure decremented while the piece's `MADV_DONTNEED` never ran: on the keep-open
range paths (`Store::release_region`'s `range_fit(p, 0)`, `Store::release_kept`, where the addresses stay for
the record's next owner) the pages stayed resident while the ledger reported the give-back landed - this
branch's own silent-retention signature re-introduced in a corner.

Changed: the entry keeps `discard=true` (`part_memory_device.cpp:335`), exactly the review's fix shape.
`retry_refused()` already orders the discard after the unregister (`if (q.unreg && ...) landed = false;` then
`if (landed && q.discard)`), so the retry madvises once the piece is unpinned - the same order the success
path in `unback()` runs. The comment at the site says why the entry carries both. The probe's entry keeps its
shape (unregister only - its piece's pages are moot: the range munmaps right after the refusal when
`same_ == 0`, and F2 resolves it there; when `same_ == 1` the range stays open and the entry retries like any
other). Pinned by N4's phase B: red without the fix (verified below - the figure drops while the dirtied page
stays resident, the exact signature), green with it.

### F2 - refused entries hold raw pointers across the range's munmap - FIXED (`2c862e67b4`)

Two shapes dangled: the probe's piece (`range_open` munmaps the whole range right after the refusal, yet the
entry was kept) and any unback-refused piece whose range later closes (`range_close` munmaps after
`range_fit(p, 0)`). On a real driver the kernel drops the registration at munmap, so the retry's
`unregister_host` on the dead pointer fails forever: the entry never lands, `refused_giveback_bytes()` stays
inflated for the process's life (the ledger's "the give-backs refused" column counts bytes that are not held,
`other` under-counts by the same amount), every seat call retries a doomed unregister - and a landed retry at
a reused address would unregister a later occupant's registration while the engine believes it is registered.

Changed: `drop_refused_in(va, va_bytes)` (`part_memory_device.cpp:417-429`) reconciles `refused_` against the
range's span and is called at both munmap paths - `range_open`'s probe refusal (`:134`) and `range_close`
(`:182`, which also covers the destructor's close-all) - before the unmap: one last `unregister_host` while
the pointer is still alive, then the entry and the figure go, because the pages go with the unmap. The last
unregister is deliberate, not a retry of a dead pointer: it runs before the munmap, gives the refusal of the
moment one more chance to land (a driver may accept it now - that is the whole premise of the retry), and on
the fake it is what keeps the fake's `host_allocs` bookkeeping honest with the seat's - without it the fake
would still count a piece whose range is gone, and phase A's pinned-bytes check would fail on a fix that is
correct on a card (the kernel drops the registration either way). The destructor and every close path are
covered; a refused entry can only ever lie inside its own live range's span, so the reconcile cannot touch
another range's entries.

Pinned by N4's phase B's second round, with a caveat said plainly: the review is right that the fake cannot
show the dead-pointer retry itself (`gpu_fake`'s `host_allocs` survives munmap, so a single refusal's retry
"lands" there - which is why the old test was green). But a single refusal cannot show F2's figure either;
arming two refusals - the piece's own unregister and the retry inside the close's give-back - makes the entry
stand until the munmap, and the figure's drop at the unmap becomes observable: red without the fix (verified
below - the figure stays at 2 MiB past the close and the fake keeps the piece pinned), green with it. The
real-driver half (the doomed retry failing forever, the reused-address unregister) cannot be shown on the
fake at all; that half is fixed by construction and is the manager's card runs' ground.

## Nits

- **N1 - FIXED (`f2d8479198`)**: `giveback_refusals.hpp` has its newline at EOF.
- **N2 - FIXED (`e2f2b71556`)**: `refusal_said`'s `s.err` was sticky - once set, every later line of that
  site could carry a past window's errno. The line sums the refusals since the last one, so the window's
  bytes and errno now reset together after it is said (`part_memory_device.cpp:60`).
- **N3 - FIXED (`365a6b35d4`)**: the report's HIP-syntax gate no longer says "clean": rc 0 for all three
  database entries, with the two pre-existing `-Wunused-result` warnings for `part_memory_device.cpp` named -
  the bare `cudaSetDevice(dev);` in `release()` and the bare `cudaGetLastError();` in `compute_capability()` -
  both on lines the branch did not touch (verified against the base: `a92f4194e7`'s `:56` and `:214`; this
  fix run's own added lines moved them to `:92` and `:257`). Re-verified here against a fresh run of the
  three entries (`scratch/fix-145/hip_*.log`).
- **N4 - FIXED (`655dde821a`)**: the test now refuses a chat piece's unregister - the path F1 lives in, which
  no test had ever refused. Why phase B drives the seat directly and not the store: phase A's AMD shape kills
  the seat's host range (that is the point of it - `same_address() = 0` refuses every `range_open(dev < 0)`),
  so a chat's give-back never reaches `unback()` there; phase B runs the seat's own range paths on the default
  fake - a card that grows in place, where the in-place range lives - and gives a dirty piece back through
  `range_fit(base, 0)`, exactly as `Store::release_region` / `release_kept` give it back, the range kept open
  for the next owner. What it pins: the refusal is said in words with its size; the figure is held until it
  lands; the retry's madvise lands once the unregister does - `mincore` says the piece's pages went (without
  F1 the figure drops while the dirtied page stays resident: red, verified); and F2's shape above (red without
  the fix, verified). The CMake comment beside the test says the same.
- **The `host_e2e_py` flake - NOT changed, deliberately**: the review itself assigns it to the manager as a
  separate issue; this branch touches no Python (the diff has no `serve/` file), the failure is a
  stderr-capture race in the harness (`serve/test_model_host.py:1200-1214`), and it passed on this run
  (47.95 s) - consistent with the intermittent race the review describes.

## The review's owed re-run, discharged (no card)

The review: "If F1/F2 are fixed, the re-run owed is: `store_hip_ram_test` plus a refusal aimed at a chat
piece's unregister (N4), the three gates above, and the probe unchanged." All done here:

- **CPU build**: `nice -n 10 ninja -C scratch/build-cpu -j 6` - rc 0, 23 targets relinked; zero warnings in
  any changed file (the log's 2 warning lines are pre-existing, in unchanged
  `app/model_host/tests/host_place_test.cpp`).
- **ctest** (the plan's module, `ctest -j 6`): **281/293 passed, no red** - the 12 "Not Run" are the
  pre-existing `EXCLUDE_FROM_ALL` set (`ds4_*` x5, `hipblaslt_table_list`, `env_report`, `env_switch`,
  `idle_gate`, `glm_live_pf`, `granule_arena*` x2), none linking a changed file. The review's one failure was
  the `host_e2e_py` flake; it passed here, as the review's re-run did. `store_hip_ram_test` passed (0.17 s)
  and the two regression modules it sits beside - `store_stress_test` (21.5 s), `host_place_test` (10.2 s) -
  passed.
- **`store_hip_ram_test` alone**: rc 0 (`scratch/fix-145/store_hip_ram_test.log`), with the new phase B.
  Red-ness verified both ways: F1 reverted -> 1 check red (the residency one - `test_rc=1`,
  `store_hip_ram_test_nof1.log`); F2's two call sites removed -> 2 checks red (the figure at 2097152 held
  past the close, and the fake's pinned bytes - `store_hip_ram_test_nof2.log`). Both reverted states were
  restored; the tree is clean at the commits above.
- **HIP syntax of the changed files**: through the one-time configure's
  `scratch/hip-syntax/configure/compile_commands.json` (rocm-7.1-syntax, gfx1201), the 3 database entries
  carrying a changed file - `part_memory_device.cpp` (2) and `host_main.cpp` (1) - `-fsyntax-only` per entry
  with the recorded flags (the check's own `entry_command` shape): **rc 0 x3**, the two pre-existing warnings
  above (N3). The full sweep of 668 files was **not** run here - the integration runs it once.
  `store_hip_ram_test.cpp` has **no HIP part** and is no database entry (the syntax configure builds no
  tests): it is a pure CPU test - the fake's memory is host memory underneath, no HIP code of its own - so
  no HIP check is owed for it; the CPU build and ctest cover it. The card probe is **unchanged** by these
  fixes (it includes no branch file - only system and CUDA/HIP runtime headers), so its review-time compile
  stands; it is still not run - no card.
- **CUDA build**: `scratch/build-cuda` (nvcc 13.1 via `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `MAYA_BUILD_TESTS=OFF`), the one target the change touches - `saguaro-model`: rc 0, the two touched TUs
  (`part_memory_device.cpp`, `host_main.cpp` carrying the changed `giveback_refusals.hpp`) recompiled against
  the real CUDA 13.1 runtime, `libsaguaro_host.a` and the executable linked, **zero compile warnings** (the
  log's single "warning" line is CMake's pre-existing FetchContent developer note).

## Rules, locks, disclosures

- No GPU of any kind at any point; every card run below is the manager's. No new `SAGUARO_*` read (nothing to
  allowlist, no switch-table change owed); no secrets; no path outside the repo but the sanctioned toolchains.
- Locks/threads: `drop_refused_in` stands on the seat's single-owner rule like `refused_` and `ranges_`
  (`range_open`/`range_close` are seat methods; the destructor closes ranges on the owner thread; the writer
  thread still only reaches `copy()`); `refusal_said`'s statics unchanged in threading. Behaviour with the
  fix inert: the fake's AMD knobs still default off, an empty `refused_` makes `retry_refused()` and
  `drop_refused_in()` no-ops, and every existing fake path is byte-identical.
- Commits: one per fix - `039afe52be` (F1), `f2d8479198` (N1), `2c862e67b4` (F2), `e2f2b71556` (N2),
  `655dde821a` (N4), `365a6b35d4` (N3) - then this report, named-path `-f` past the shared git-dir exclude
  (the standing pattern); no `git add -A`; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed
  (the manager's job).

## Card runs the manager still owes (none added by these fixes; none changed)

1. **The probe on mortar** - `hipcc -O2 -o hip_chat_ram_probe tools/card_tests/hip_chat_ram_probe.cpp`, then
   run (20 x 2 GiB, < 1 minute). F1/F2 are host-side and do not change what the probe grades; its verdict on
   the held pages is still owed.
2. **The engine's ledger on mortar with the branch** - `other` no longer climbs by a chat's share after "the
   least recently used leaves it"; watch the `[mem] a give-back was refused` line and the ledger's "the
   give-backs refused" column. F1/F2 change what that column counts: a discard that rode a refused unregister
   now lands with it, and a closed range's refused give-back no longer stands past its unmap - at rest the
   column should read 0.00.
3. **The device card tests** (`device_picker_test`, `glm_read_device_test`, `glm_read_beside_test`) on a real
   card.