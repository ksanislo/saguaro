# ANALYSIS - hip-chat-ram-145 step 1: who holds the RAM a chat that left gave up

The symptom (ref/mortar-ledger.txt, PLAN line 3-5): on mortar (RX 9070 XT, HIP, Qwen4 on the model host) each
time "the least recently used leaves it", `the conversations` falls by the chat's size but the process keeps
most of it - `other` rises by about as much (12-30 02:37: conversations 47.02 -> 42.03, other 2.58 -> 6.41
GiB). Over a day `other` reached 31 GiB; it shrinks only slowly by itself and an engine restart clears it.
On NVIDIA it does not happen (mangonel 137 drops: other stays 2-3.7 GiB; the P40 PC 5 drops: 1.0-1.2 GiB).

Everything below is from the code at 5e009394bb (step 1's tip), one source for CUDA and HIP (the same file is
the HIP backend: include/saguaro/hip_compat/cuda_runtime.h:97-126 - `cudaFreeHost` is `hipFreeHost`,
`cudaHostAlloc` is `hipHostMalloc`). What is **shown by code** is marked so; what is **only possible** is
marked so and left to the step-4 card probe.

(review ND: every line reference below is at that commit - the tip moved under the document. Steps 2-3 and
the review's fix rounds changed part_memory_device.cpp (the give-back results are now checked, said with
their size, kept and retried, and a give-back is proven landed by the pages - mincore - not by the calls'
answers alone) and host_ram.hpp (the ledger names the give-backs refused), so the sites 3.1 names are fixed
at the current tip and D1-D4 read against the pre-fix code; the corrections below that cite commits (the
12-30 measurement, reviews MA/MB) describe the current tip. For the current state: REPORT-hip-chat-ram-145.md
and FIX-REPORT.md. The files the references do not cover moved no further: store.cpp, quiet_memory.hpp,
backend_cuda.cpp, cuda_runtime.h, main.cpp, host_loop, session_io are unchanged since 5e009394bb.)

## 1. The chat's RAM: who allocates what

The store's memory is a `mem::QuietMemory` over the seat (`mem::make_device_part_memory()` -
app/model_host/main.cpp:82; runtime/conv/include/saguaro/conv/store.hpp:514), and the seat is
`DevicePartMemory` (runtime/mem/src/part_memory_device.cpp) over `mem::Backend`
(runtime/mem/src/backend_cuda.cpp - the one file that holds the raw calls).

| What | Allocated by | Underlying call | Thread |
|---|---|---|---|
| A card part's region (per-cell KV on the card, fixed parts when placed) | `Store::dev_alloc` (store.cpp:433) -> `QuietMemory::alloc` (quiet_memory.hpp:25) -> `DevicePartMemory::alloc` (part_memory_device.cpp:39) | `cudaMalloc` (backend_cuda.cpp:416) | sched thread |
| A windowed part's host region, a pinned host part | `Store::host_alloc` / `host_reserve` (store.cpp:543, 646) -> `QuietMemory::alloc_pinned` (quiet_memory.hpp:29) -> `DevicePartMemory::alloc_pinned` (part_memory_device.cpp:59) | `cudaHostAlloc` = **`hipHostMalloc`** (backend_cuda.cpp:437; tracked in the backend's `pinned_` set, :439-442) | sched thread |
| A fixed part that grows in place (`StatePart::in_place`, not windowed - store.hpp:446): on a card, a VMM reservation; in the host's RAM, an mmap whose pieces are registered | `Store::place_part` (store.cpp:575) -> `range_open` (part_memory_device.cpp:68): card -> `vmm_reserve`; host -> `mmap(MAP_NORESERVE)` (:90) + per-2 MiB `cudaHostRegister` in `back()`->`pin()` (:263-275, :289-293) | `cuMem*` / `hipMem*`, `mmap`, `cudaHostRegister` | sched thread |
| A parked chat's bytes | `Store::park` -> `part_to_host` -> `std::vector<uint8_t>` resize (store.cpp:1728-1747, 1053-1078) | `malloc` (glibc) | sched thread (park) or the fetch's up-to-8 transient threads (`read_spans`/`on_threads`, store.cpp:90-145) |
| The file write's copies of a card part's bytes | `SessionIo::feed` (session_io.cpp:130-172): card bytes copied into <= 16 MiB blocks (kBlock), at most kAhead = 128 MiB held | `malloc` + the seat's copy | SessionIo's writer thread |

**(Corrected 12-30 by the manager's measurement of the live engine, ref/mortar-mappings.txt - the plan's
MEASURED ON MORTAR section; this section's first answer had it backwards.)** **On mortar the in-place range
path is ALIVE**: `same_address()` (part_memory_device.cpp:295-307) pins one piece, asks
`cudaHostGetDevicePointer` and compares - on the RX 9070 XT the answer is 1 (the measurement: the engine's
`/proc/PID/pagemap` shows 14 anonymous rw mappings of 11,272 / 11,596 MiB - the seat's in-place ranges,
fused multiples holding ~40 GiB resident against 26.6 GiB of live chats - and the held ranges still show
the regular K/V layout of whole chats: a run of resident pages every 512 MiB, untouched gaps; VmLck 0,
VmPin 0). So `range_open` for dev < 0 keeps its range, `place_part` places the fixed parts in place, and a
chat's host RAM on mortar is **mostly the seat's in-place ranges** (`range_open` -> `mmap(MAP_NORESERVE)` +
per-2 MiB `cudaHostRegister` in `back()`->`pin()`, table above) - not mostly `hipHostMalloc` buffers
(windowed/pinned host tiers - `host_reserve` store.cpp:646-665 doubling, `ensure_cells` :1029-1042 - and
`malloc`'d parked vectors, which remain the rest). The consequence for the fix: the seat's
`range_fit`/`unback` give-back paths **do run on mortar** - a chat leaving RAM gives its pieces back through
`unback()`'s unregister + `MADV_DONTNEED` there - so the two explanations the plan names are the live
questions on the card: (a) the unregister is refused (or answered success) and the driver still owns the
userptr and faults the discarded pages in again (KFD's userptr restore - QFN's address_range.hpp:23-28),
and (b) the unregister answers success while the registration lives on (deferred, or a neighbour piece's),
so the seat must prove the pages gone by `mincore`, not by the calls' answers (the fix does: review MA).

## 2. Park -> leave: who frees, on which thread

- `Store::park` (store.cpp:1721-1757): copies the card parts into fresh vectors; a pinned or windowed-with-
  split part's host region is **kept in place** (`r.kept`, :1734-1740) and the views are freed
  (`free_views` :504-514: card regions -> `QuietMemory::release`, windowed host regions ->
  `release_pinned`). Runs on the sched thread (settle, store.cpp:2593-2615).
- `Store::leave` (store.cpp:2746-2756) -> `begin_save` -> the writer -> `saved()` -> `Store::to_file`
  (store.cpp:2694-2702): `free_views` + `release_kept` + `r.parked.clear()` - every vector's destructor
  `free`s it, on the sched thread (saved() is called from `service()`).
- `QuietMemory::release`/`release_pinned` (quiet_memory.hpp:28-30, 133-141): while a step or a read is under
  way (`under_way`, wired at host_loop.cpp:185-186) the region is **kept, not freed** (`kept_`), bounded at
  `keep_freed` = 1 GiB (host_loop.hpp:112) and let go at the top of every loop turn when nothing is under
  way (host_loop.cpp:396-397). That figure is the ledger's "what they let go beside a step"
  (`store.memory().freed(-1)`, host_main.cpp:1415) - it reads 0.00 throughout ref/mortar-ledger.txt, so on
  mortar nothing is held there at the ledger's moments.
- `CudaBackend::free_host` (backend_cuda.cpp:446-460): `cudaFreeHost` for pointers the backend allocated
  (the `pinned_` set), `std::free` otherwise; a failed free keeps the pointer tracked (review F2) - but the
  seat's `release_pinned` (part_memory_device.cpp:65-67) drops the backend's answer on the floor.
- The give-back of a registered piece - `DevicePartMemory::unback` (part_memory_device.cpp:276-288):
  `(void) be_->unregister_host(at); (void) madvise(at, bytes, MADV_DONTNEED);` - **both results dropped**
  (the plan's "check both": checked - see 3.1). Same for the probe's own unregister in `same_address()`
  (:302). On mortar these are the LIVE give-back path, not a corner: the in-place ranges are alive there
  (section 1, as corrected by the measurement), so every chat piece a leaving chat gives back runs through
  `unback()` on the card - which is why the fix's refusal/retry and the plan's mincore proof matter there
  and not only in the step-3 test.

## 3. What the ledger sees, and what the code shows

The line (app/model_host/host_ram.hpp:84-96): `other` = RssAnon+VmSwap - (chats + let_go + experts +
drive_cache + freed heap), where `chats` = `store.host_bytes()` (store.cpp:1838-1842) = the records'
`host_held` (parked vectors + kept host regions + host views + checkpoints + points + undo, store.cpp:1263-
1277). When a chat leaves, `to_file` clears all of it: `the conversations` falls by the chat's size - and if
the process still holds the pages, they land in `other` unnamed. That is the mortar signature exactly.

### 3.1 Shown by code (defects, to fix)

- **D1 - unback() drops both results** (part_memory_device.cpp:284-286): a refused `unregister_host` leaves
  the piece registered - its pages pinned, RssAnon held - and a refused `madvise(MADV_DONTNEED)` leaves the
  pages populated; neither is said, counted, or retried. QFN's answer, quoted: `discard_range` returns the
  errno because "the pages then STAY populated, so the caller must count them as still held, not given back"
  (engines/qfn/include/saguaro_qfn/platform/address_range.hpp:65-68), and the refusals "are summed across
  the arrays and said in ONE line below (the errno + the bytes really still held)" - amd-host-trim-keeps-ram
  (engines/qfn/src/core/layer.cpp:1100-1143).
- **D2 - same_address()'s probe unregister dropped** (:302): one 2 MiB piece per process, but on a card that
  refuses in-place growth it is the only unregister the range path ever makes, and its result is dropped
  like D1's.
- **D3 - no retry anywhere**: a refused give-back never comes back within the process's life; the bytes are
  held until an engine restart (which is what clears mortar's `other`, PLAN line 4).
- **D4 - the ledger cannot name them**: `other` is "what none of them explains" (host_ram.hpp:87-93); the
  refused give-back bytes are a holder the program would know, and today they fall into `other`.

### 3.2 Shown by code but card-shaped (QFN knows it; the probe grades it)

- **ROCm keeps the registration after a successful unregister**: "AMD on Linux: ROCm keeps a range's
  registration in the driver after hipHostUnregister returned success, and the driver faults the discarded
  pages in again some ms later (RX 9070 XT, ROCm 7.1; tools/card_tests/host_lock_probe.cpp). So a range
  given back is also locked, and commit_range opens it again before the next registration."
  (address_range.hpp:23-28, SAGUARO_RANGE_LOCK). QFN locks the range (mprotect PROT_NONE) on discard and
  reopens it before registering. The model host's seat has no such lock. This is not a dead path on mortar
  (section 1, as corrected): the in-place ranges are the card's live host RAM, so QFN's warning is exactly
  mortar's situation - a fix here must not assume "unregister returned success => the pages are the
  process's" (the plan's explanation (b); the seat now proves the pages gone by mincore after the
  give-back, review MA, and the probe samples the residency at 0 s and 2 s, review MB).
- **The driver's pinned pool**: `hipHostMalloc`/`hipFreeHost` churn is what a chat's host tier runs through
  (every growth step moves the region; every park/leave cycle frees and re-takes). Whether `hipFreeHost`
  returns the pages to the OS or keeps them in ROCm's own pool is **only possible to show on the card** -
  that is step 4's probe (20 x 2 GiB take/grow/register/free, RssAnon after each step). The ledger's
  signature fits it: `freed heap` stays ~0.0-0.25 GiB and `let_go` 0.00 while `other` grows - the memory is
  not glibc's and not QuietMemory's; it is mapped and resident, held by the driver.

### 3.3 Checked and set aside (with evidence)

- **glibc arenas (the ledger's `freed heap`)**: three probes (scratch/mallinfo_probe{,2,3}.c, run here):
  64 MiB blocks - mmap'd over the threshold, `free` munmaps, RssAnon falls at once, fordblks ~0; 200 x 1 MiB
  on four worker threads freed from the main thread - same; 2000 x 64 KiB arena chunks on workers - RssAnon
  falls to 0.7 MiB because the workers' threads (and with them their arenas) end at join. The store's shapes
  are these: big vectors (mmap), transient threads (read_spans, at most 8 per call, store.cpp:100-106),
  `malloc_trim(0)` at every done (host_ram.hpp:49-67, host_main.cpp:1414). And the ledger's own `freed heap`
  column stays ~0 while `other` grows - if glibc held it, the column (or the trim) would show it. **Set
  aside as mortar's holder** - not provable beyond these shapes here, said so.
- **THP always on mortar**: `madvise(MADV_DONTNEED)` zaps the huge pages; `cudaHostRegister` of a large
  region pins 2 MiB pages. The interaction is card-shaped - the probe's register/free steps carry it.
- **Pieces kept for reuse**: QuietMemory's `kept_` (take(), quiet_memory.hpp:118-132) - bounded 1 GiB, let
  go every quiet turn, named in the ledger as `let_go` (0.00 throughout). Not the holder.
- **The file write's copy**: SessionIo holds at most kAhead = 128 MiB and gives it back when idle ("no
  memory held while nothing is written", session_io.cpp:222). Bounded; not the holder.
- **Staging**: the RAM-tier host arena (runtime/mem/include/saguaro/mem/host_arena.hpp,
  SAGUARO_KV_HOST_ARENA) is the QFN engine's KV streaming only - no model-host user (grep: engines/qfn
  only). The seat's own zero stream (part_memory_device.cpp:236-246) holds no memory. Not the holder.

## 4. What the steps must show

- Step 2: every refused give-back (D1, D2) said once in words with its size, rate-limited; the ledger line
  names the holder (the refused bytes still held) instead of letting them fall into `other` (D4).
- Step 3: the fix the code shows - a refused give-back is kept and retried at the next seat call (D3), so
  the bytes come back; a test on a fake card that behaves like HIP (no growth in place: the device pointer
  differs from the host's; one unregister refused): park, grow, leave, 200 chats - the bytes held return to
  the start.
- Step 4: the card probe for what only the card can show (3.2): which of the four shapes - pinned take,
  grow-and-free, register, free - keeps mortar's pages.