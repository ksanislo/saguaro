# REPORT-hip-chat-ram-145: on AMD a chat that leaves RAM gives its memory back

Branch `saguaro/q1-hip-chat-ram-145`, base `a92f4194e7` (the plan's `int-145-prep`). No card of any kind was
used: no GPU test binary, no engine start, no `nvidia-smi`/`rocm-smi` load. Every build, test and log is under
`./scratch/`; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; nothing
pushed. The only paths outside the worktree are the sanctioned toolchains - the ROCm syntax compiler
(`/data/llm/toolchains/rocm-7.1-syntax`), the pinned ggml (`/data/llm/toolchains/llama.cpp-3cf03257`) and
`/usr/local/cuda-13.1/bin/nvcc` - compilers and headers, never a card.

Verdict: DONE - all four plan steps delivered, one commit each; the fix is pinned by a test that is red without
it; all three gates green (CPU build + ctest, HIP syntax of the changed files, a CUDA build of `saguaro-model`).
The card runs - the new probe and the device card tests - are the manager's; nothing here is deferred.

## The bug (ref/mortar-ledger.txt)

On mortar (RX 9070 XT, HIP, Qwen4 on the model host), 1.4.3 and 1.4.4-rc1 alike: each time "the least recently
used leaves it", `the conversations` falls by the chat's size but the process keeps most of it - `other` rises by
about as much (12-30 02:37: conversations 47.02 -> 42.03, other 2.58 -> 6.41 GiB). Over a day `other` reached
31 GiB and the room for chats fell from ~50 to ~27 GB; it shrinks only slowly by itself, an engine restart
clears it. On NVIDIA it does not happen (mangonel 137 drops, other stays 2-3.7 GiB; the P40 PC 5 drops,
1.0-1.2 GiB).

## What the code shows (step 1, `5e009394bb`)

`scratch/hip-chat-ram-145/ANALYSIS.md` (force-added past the gitignored `scratch/`, the house way) traces one
chat's RAM parts from park to leave - who allocates, who frees, on which thread - and states what is shown by
code against what is only possible:

- (Corrected by the manager's measurement of 12-30 ~04:12 PST, `ref/mortar-mappings.txt` - the plan's
  MEASURED ON MORTAR section; this report's first round had it backwards, and so did step 1's analysis until
  the correction - `ANALYSIS.md` is corrected in place.) On mortar `same_address()` is TRUE: the seat's
  in-place host range IS alive there - the engine's pagemap shows 14 anonymous rw mappings of 11,272 /
  11,596 MiB, fused multiples holding ~40 GiB resident against 26.6 GiB of live chats, the held ranges
  still showing the regular K/V layout of whole chats (a run of resident pages every 512 MiB, untouched
  gaps), VmLck 0, VmPin 0. A chat's host RAM on mortar is therefore mostly the seat's in-place ranges
  (`range_open` -> `mmap` + per-piece `cudaHostRegister`), not `hipHostMalloc` buffers (`alloc_pinned` ->
  `cudaHostAlloc`, `backend_cuda.cpp:437`) plus malloc'd parked vectors - those remain the rest. The
  consequence: the seat's `range_fit`/`unback` give-back paths DO run on mortar, so the plan's explanations
  (a) and (b) are the live questions on the card - the fix's refusal/retry and the mincore proof that the
  pages really went (review MA) are live code there, and the probe samples the residency at 0 s and 2 s to
  name which explanation it is (review MB).
- `unback()` and the `same_address()` probe both dropped the results of `unregister_host` and
  `madvise(MADV_DONTNEED)`: a give-back the driver or the OS refused was silent, its bytes held until a restart,
  and nothing retried it.
- The ledger's `other` bucket could not name the holder.
- Checked and set aside with evidence: glibc arenas (the ledger's `freed heap`), pieces kept for reuse, the file
  write's copy, ROCm's own pinned pools, THP (always on mortar).

## The fix (steps 2-3)

- Step 2, `17f0832b91`: every refused give-back is now said once in words with its size, rate-limited per site
  (the seat's unregister and `MADV_DONTNEED`), kept in a refused list, and counted in the process's figure
  (`runtime/mem/include/saguaro/mem/giveback_refusals.hpp`, `refused_giveback_bytes()`). The host's RAM ledger
  (`app/model_host/host_ram.hpp`) names "the give-backs refused" instead of letting them fall into `other`.
- Step 3, `5682572844`: a refused give-back lands. `retry_refused()` (`part_memory_device.cpp`) retries every
  kept refusal at the top of each seat call - `alloc`, `release`, `alloc_pinned`, `release_pinned`, `range_open`,
  `range_fit` - so the driver's refusal of the moment no longer holds a chat's bytes until a restart. The fake
  card gained the AMD shape (`gpu_fake`'s `disjoint_device_pointer`: a registered page's device pointer is a
  different address, the RX 9070 XT's answer the `same_address()` probe reads as "cannot grow in place") and a
  one-shot driver refusal (`fail_next_unregistrations`).

The test (`runtime/conv/tests/store_hip_ram_test.cpp`, step 3): the store over the real device seat on a fake
card that behaves like HIP - no growth in place, the driver refusing one unregister. 200 chats grown, parked and
left; the bytes the fake holds return to the start (the pinned figure, the card's, `host_bytes` and the refused
figure all back to 0). It is red without the fix: with `retry_refused()` stubbed out, 3 checks fail and the
probe's 2 MiB stays held - so it pins the fix, not just the happy path.

## The card probe (step 4, `bd65080152`)

`tools/card_tests/hip_chat_ram_probe.cpp` - for the cause that can only be shown on the card: whether the pages
actually come back after a `hipHostFree` / a `hipHostUnregister` + `MADV_DONTNEED`. 20 rounds of 2 GiB, in the
engine's own shapes - taken (`hipHostMalloc`), grown (the move-as-it-grows: a second buffer, the copy into it,
the first freed), registered (one mmap'd range `hipHostRegister`'d Portable|Mapped), freed (the give-back) - with
this process's `RssAnon` printed after each step. It reads its own `/proc/self/status` only, never a running
engine's smaps. It builds from the one source with `hipcc` (AMD) or `nvcc` (CUDA) and runs in < 1 minute at the
default 20 x 2 GiB (rounds and size tunable). Both branches compile here (`nvcc` 13.1 and the ROCm
`clang++ -fsyntax-only`); it is not run - no card. The manager runs it on mortar.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Find the holder: park->leave trace, `unback()`'s unregister + madvise checked, the HIP differences | done (`5e009394bb`, `scratch/hip-chat-ram-145/ANALYSIS.md`) |
| 2 | Every refused give-back said once with its size (rate-limited); the ledger names the holder | done (`17f0832b91`) |
| 3 | Fix + a fake-card-HIP test (no growth in place, unregister refused once): park, grow, leave, 200 chats, the bytes return | done (`5682572844`) |
| 4 | A card probe (take, grow, register, free 20 x 2 GiB, `RssAnon` after each step, < 1 min), not run | done (`bd65080152`) |
| - | CPU build + ctest | done (below) |
| - | HIP syntax of the changed files | done (below) |
| - | CUDA build | done (below) |
| - | One commit per step | done (the four commits above) |
| - | `REPORT-hip-chat-ram-145.md` | done (this report) |

## Gates (no card)

- Full CPU build (`scratch/build-cpu`, Release, `MAYA_BUILD_TESTS=ON`): 723/723, rc 0. Zero warnings in any file
  this branch changed; the 30 warning lines are all in unchanged files.
- `ctest -j 6`: **281/293**. The 12 "Not Run" are pre-existing `EXCLUDE_FROM_ALL` test targets (`ds4_*`,
  `hipblaslt_table_list`, `env_report`, `env_switch`, `idle_gate`, `glm_live_pf`, `granule_arena*`) registered
  with `add_test` but excluded from the default build - unrelated to this branch, and none links any file it
  changed. Every test that ran passed, including the new `store_hip_ram_test` (0.10 s) and the two regression
  modules it sits beside, `store_stress_test` (19.2 s) and `host_place_test` (9.1 s).
- HIP syntax of the changed files (`scratch/hip-syntax`, rocm-7.1-syntax, gfx1201, through the one-time
  configure's `compile_commands.json`; the full sweep deliberately **not** run - the manager runs it once):
  `part_memory_device.cpp` (the changed device seat, 2 database entries, which carries `giveback_refusals.hpp`)
  and `host_main.cpp` (1 entry - the only database TU carrying the changed `app/model_host/host_ram.hpp`, which
  carries `giveback_refusals.hpp`): rc 0 for all three entries - with two pre-existing `-Wunused-result`
  warnings for `part_memory_device.cpp` (the bare `cudaSetDevice(dev);` in `release()` and the bare
  `cudaGetLastError();` in `compute_capability()`), both on lines this branch did not touch (the first is at
  `a92f4194e7`'s :56, the second at its :214; the review fix run's own added lines moved them to :92 and
  :257) - this report's earlier "clean" hid those two lines (review N3). `host_loop.cpp`'s "host_ram" is a
  different header (`saguaro/platform/host_ram.hpp`), not this branch's. The probe's HIP branch: clean.
- CUDA build (`scratch/build-cuda`, nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=80` - no GPU here for `native`
  detection, and the touched files are host `.cpp`, arch-independent; ggml from the pinned `llama.cpp-3cf03257`):
  the full `saguaro-model` GPU-program build - which compiles the touched `part_memory_device.cpp` (the device
  seat) and `host_main.cpp` (carrying the changed `host_ram.hpp` / `giveback_refusals.hpp`) against the real
  CUDA 13.1 runtime - rc 0, the executable linked, **zero warnings in any touched file**. The 42 warning lines
  are all in unchanged files (`moe_*`, `store.cpp`, `engine_server.cpp`, `weights.cpp`, `exl3.cu`, `glm_fast.cu`,
  `glm_ffn.cu`).

Rules checked: `ref/RULES.md` - no new `SAGUARO_*` read (nothing to allowlist, no switch-table change owed);
builds at <= 6 jobs under `nice -n 10`; no card of any kind; no path outside the repo but the sanctioned
toolchains; no secrets; no `git add -A`; nothing pushed; one commit per step, each named-path.

## Card runs the manager still owes

1. **The probe on mortar** - `hipcc -O2 -o hip_chat_ram_probe tools/card_tests/hip_chat_ram_probe.cpp`, then
   `./hip_chat_ram_probe` (20 x 2 GiB, < 1 minute). Read it as: after each round's "freed", `RssAnon` should fall
   back to ~the start. If it does, the give-back returns the pages and whatever the ledger still shows is the
   engine's own keeping. If "freed" climbs round over round, the driver holds the pages after the free/unregister
   - the rc/errno lines say whether a call refused, and (rc=0 but `RssAnon` flat) the pages are still pinned or
   locked by the driver after all. A slower machine can take fewer rounds or a smaller size; the shape is what
   matters.
2. **The engine's own ledger on mortar** - with this branch, after "the least recently used leaves it", the
   ledger should no longer show `other` climbing by the chat's share; a chat that left gives its memory back.
   Watch for the `[mem] a give-back was refused` line (said once per site, rate-limited) and the ledger's new
   "the give-backs refused" column (0.00 normally - the retry lands them).
3. **The device card tests** (a CUDA/HIP build with a card; the CPU configure runs `MAYA_BUILD_TESTS=OFF` and no
   GPU was here): `device_picker_test`, `glm_read_device_test`, `glm_read_beside_test` - the device seat this
   branch changed, on a real card.

## Disclosures

- Job counts: the full CPU build and `ctest` at `-j 6`; the CUDA and HIP work at `-j 6`, `nice -n 10`, per RULES.
- The HIP one-time configure was run under `setsid` and its process group killed once `compile_commands.json`
  was written (the full sweep stopped; the manager runs it once); no orphans left. The `saguaro-model` CUDA build
  was run in the background under `setsid`.
- No GPU of any kind was used at any point; every card run above is the manager's.
- This report is committed named-path `-f` past the shared git-dir exclude, the standing pattern.