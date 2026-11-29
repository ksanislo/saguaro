# P125u merge review round 5 (local agent, no GPU) - diff 37c7523ca..HEAD against PLAN-p125u-ik2-elastic-3.md and the coder's report. Verdict: FIX-FIRST.

Inputs: the brief's `REPORT-p125u-ik2-elastic-3.md` again does not exist; the report is `FIX-REPORT.md`, whose last
section (458-575) is this fix round. The work since round 4 is `b64c96b10` (round-4 FIX-FIRST 1), `e9225cc7e`
(card batch 8's SIGSEGV), `b918f74b8` (round-4 NIT 1), `700f9c053` (round-4 NIT 2) and `fbe7ebe94` (the report) -
it touches `src/ik2/ik2_vmm.hpp`, `src/ik2/ik2_main.cu`, `src/ik2/ik2_kernels.cu/.cuh`, `CARD-RESULT-batch8.md`
and `FIX-REPORT.md`; tests, the card script and CMake are untouched since round 4, so what the last four rounds
verified stands. All four fixes are exactly as ordered and correct (checked below). One finding: the batch-8 rule
- no runtime copy over a range's VA - is enforced in `kv_take` but one same-class copy is still live.

## FIX-FIRST 1 (HIGH, AMD only) - the park path still reads the elastic K / V OUT through the runtime: batch 8's crash class, one function later

Batch 8's rule, as `e9225cc7e` states it: a `cudaMemcpy*` whose device-side operand is a VMM range's VA is taken
for a host-memory copy by this ROCm's runtime - a `libc memmove` over a device-only VA, signal 11 (the card's
stack). The fix moved `kv_take`'s two copies to the GPU (`ik2_main.cu:2199, :2216`) and the report closes with the
bar "nothing should reach the runtime's copy path over a range VA at all". That bar does not hold: `full_rows`
(ik2_main.cu:10648) saves a kept conversation's rows with

    cudaMemcpyAsync(cv.fk[l].data(), dk, b, cudaMemcpyDeviceToHost, g_s)   (:10668-10670)

and on an elastic start `dk/dv = Ly.kc/Ly.vc` - the full visits' K / V bases are `r.k.ptr()` / `r.v.ptr()`, the
reserved ranges (:9099, :9132-9133). This is a runtime DtoH READ from a range's VA, the exact operand shape the
mortar card died on. The directions differ in exactly the way the card's own evidence splits: writes INTO a range
have landed on this ROCm since the load (the pool's 3072 HtoD copies; unpark's restore at :10669 `save=false` is
that same shape and stays fine), and reads of a range by KERNEL are the resident path; a runtime copy OUT of one
is precisely the one shape that has only ever SIGSEGV'd.

Reachable without any test trickery: this is the Maya keep-conversation feature, default on (`conv_ok` at
:10467 gates only on `--parallel`/streaming/q4 - no elastic clause - and `keep_n` defaults to 4, :10468). On an
elastic start of 262144, the first moment the server serves a *different* conversation than the one in the cache,
the request's start parks the active one: `park_active()` (:10733, called at :11551/:11557) takes the rows at
:10748; the same for the later-turn rewind (:11595) and for the folder park when the engine ends (:11997). The
engine dies between requests, before the next request's kernels run. The card row cannot see this: the batch-8
test sends one growing conversation per server, the grow request matched the cache's `hist` and no park fired -
which is also why batch 8's crash surfaced in `kv_take` and not here, and why the next card rerun will PASS over
this finding unless its asks switch conversations.

Severity: on NVIDIA this is benign (cuMemMap'd VA is copyable by documentation - the CUDA path needs nothing). On
the shipping card (mortar's ROCm, the manager's "do not repeat it" class) it is a SIGSEGV in the product's core
multi-conversation flow.

The fix is `kv_take`'s own rule, with one real difference to design around: `copy_span`'s destination there is
`cudaHostAllocMapped` pinned RAM (:2185 - the kernel-writes-host-RAM shape both stacks prove); `cv.fk[l].data()`
is a pageable `std::vector`, which a kernel may NOT write. So either park through a pinned staging run (copy_span
range -> pinned on `g_s`, then a plain host->host memcpy into the vector), or park the rows into pinned buffers
for real. Do not aim `copy_span` at the pageable vector. Either shape also keeps the give-back's ordering for
free: `park_active`'s reads complete before its `reset()` and the request-end `kv_give_back` (:11992) unmaps, and
`full_rows` already waits every `D.s` at :10672 - keep that wait before returning and no unmap can follow an
unfinished read.

## INFO 1 - the runtime MEMSET over a range's VA is equally unproven on this ROCm

`kv_grow` zeroes every freshly committed span with `cudaMemsetAsync(r.k.ptr() + z0, ...)` (ik2_main.cu:673-674)
and the load's `SAGUARO_IK2_DEPTH` memset runs over the range when set (:9159-9160; CLI-only env, never set on a
card row). No mortar row has ever run either one over a range: c6-c8 answered inside the committed start (no
grow), c8 died in `kv_take` before its first grow commit. A fill is dispatched differently from a copy and
probably lands as a device-side kernel, but after batch 8 the burden is on the card, not on the assumption. The
next row is the first that must grow successfully, so it exercises :673-674 for the first time: if the 60K read
now fails AFTER `pool N gave ...`, that is this line, and the `CU()` there will say so.

## INFO 2 - a refused unmap inside the CUDA commit's rollback permanently disarms that range's growth

Recorded so it is owned, not re-litigated: when the rollback at :276-288 hits a refused unmap it leaves that
call's lower granules mapped *above* `mapped` (which the round-4 spec ordered to jump to `from` anyway). The next
`commit` then re-maps from `from` and its `cuMemMap` meets already-mapped VA - so every later commit on that
range fails, cleanly, with its line printed, until the process ends; and `close()`'s `shrink(0)` never reaches
the stranded unit, so the `addr_free` (:341) faces a range still holding mappings and its VA plus one unit's
physical leak with it. Everything is in the safe direction (`mapped` never claims more than the truth, no counted
chunk over unmapped VA, every event printed) and it is driver-refusal-only - it is the direct consequence of the
shape the round-4 review prescribed. If a card row ever shows a `commit rollback unmap refused` line, the tidy
follow-up is to remember the dirty unit line (or tolerate an already-mapped granule) rather than fail the range;
today nothing arms it.

## The four fixes - verified

1. `b64c96b10` (round-4 FIX-FIRST 1, CUDA unit line): `commit` maps a unit's granules under `next` (:234, :257)
   and moves `mapped` only when a whole unit lands (:264); any failure unmaps back to `from` and sets
   `mapped = from` even through a refused unmap, whose code prints (:276-288). `shrink` floors first
   (`top = mapped / unit * unit`, `mapped = top`, :308-309) and its refusal lands `mapped = top = u0` (:328).
   The invariant rides `commit`'s doc (:214-221) and the pin at `shrink`'s walk (:302-307). Re-checked from the
   index side: `mapped` is unit-aligned on every path (initial 0, commit entry `from`, unit step, rollback,
   belt floor, both `shrink` exits), so `top / unit - 1` can neither underflow nor point one unit under the
   line; `mapped` only ever understates the mapping, never overstates, so `commit`'s `mapped >= bytes`
   early-return (:226) never counts a chunk nothing backs, and a zero-size `SetAccess` is impossible (`mapped <
   bytes` on unit lines guarantees the walk runs and `next > from` at :267). HIP untouched, immune as before.
2. `b918f74b8` (NIT 1): `if (unit % gran) unit = std::lcm(unit, gran)` at both opens (:197, :420), `<numeric>`
   in (:23). `gran == 0` returns before the pin on both branches; an lcm of a multiple of `align` is still a
   multiple of `align`, so the reservation's alignment, the unit lines and the granule steps hold together.
3. `700f9c053` (NIT 2): `<algorithm>` (:18); `round()` gone with the comment where it stood (:158-159) and
   `grep '\.round('` over `src/` is empty but for that comment; the HIP branch's write-only `h` vector is gone
   end to end - open's tail is the plain `reserve_span` return (:422), `map_units`/`shrink`/`close` carry no
   remnant. No behaviour change anywhere.
4. `e9225cc7e` (batch 8): `k::copy_span` (ik2_kernels.cu:7375-7393, .cuh:27) - grid-stride `uint4` loop, the
   15-byte tail run only by the last block, a byte-loop belt for an unaligned end (:7376-7377), `n == 0` guard,
   blocks capped at 4096 on `kBlk` 256. Step 1 (:2199) reads victims into the pinned run allocated at :2185 -
   the kernel-writes-mapped-host-RAM shape; step 3 (:2216) compacts on the same stream, so stream order keeps
   every step-1 read ahead of every step-3 write over the same slots, and destinations stay below `n1` while
   sources stand at or above it. The wait at :2237 precedes the pool's `shrink` (:2245) - the RAM copy exists
   before the VRAM goes back, the card's second check; a `cudaHostAlloc` failure (:2185) breaks before any copy
   is launched, so the `hterr` path never returns with copies in flight, and the final wait (:2283) closes the
   call. Step 6's tables' HtoD (:2279) correctly stays a runtime copy: host vector to plain `cudaMalloc`
   `tab_blob`, the load's proven shape. `hr` sizing against the unit layout holds as the report says.
5. Round-4 INFOs 1-4 - not changed, each with a reason in the report (477-502): all four read true as priced
   (cost/wording notes awaiting the mortar row's evidence; INFO 4's greps stay the next row's bar). Accepted;
   nothing here re-raises them.

## Verified - manager's checks and the standing items (re-run on this increment)

1. No unmap while a kernel can read: no unmap site changed; `kv_give_back` still waits every `D.s`, `D.cs`,
   `g_kv_cs` before its walk (:2048-2052), `kv_take` still waits all streams up front (:2147-2151) and its own
   queued `copy_span` launches per pool (:2237) before each `shrink` (:2245) - the new kernel launches sit INSIDE
   that covered window. Nothing on a token's path: `copy_span` is called only from `kv_take`, which only
   `kv_grow` runs, host-side between passes. FIX-FIRST 1 is not a missing wait - it is the copy ENGINE, the same
   rule from the classification side.
2. HIP equivalents for every VMM call: no new VMM call this round; both HIP branches still compile against the
   stub with the unit shape instantiated; `copy_span` is plain CUDA/HIP common code (the file's own `uint4` and
   `<<<>>>` idioms, nothing hipify needs to rewrite).
3. Locks / threads / stdout: none taken anywhere in the new code; the only new prints are single-`fprintf`
   stderr lines (the rollback refusal at :282, in the same style as the existing ones); zero new stdout.
4. Feature OFF: unchanged - `copy_span` is unreachable except via `kv_take` (`!g_kv_vmm` returns at :2134), the
   `ik2_vmm.hpp` changes sit in the header's gated branches, and no OFF-path print or allocation moved.
5. Generated file: `git log --oneline 37c7523..HEAD -- engines serve/qfn_engine.py tools/saguaro` is empty - no
   Python changed, nothing for `extract_qfn_engine.py` to regenerate.
6. Tests really exercise it: `tests/` and `tools/card_tests/` are byte-identical since round 4
   (`git diff --stat` over them, this range, is empty), so the round-4 ruling stands - the unit arithmetic, the
   high-water and the free list are pinned by the 101 checks; the driver shape and the copy engine have no host
   test and are covered by the CUDA build and the stub branches.
7. Paths and secrets: nothing new in code names a path outside the repo; the only absolute strings this round
   are the card-host log name in `CARD-RESULT-batch8.md:15` and the build recipe quoted in `FIX-REPORT.md`, the
   same class as the earlier `ref/card-*` notes; no key, token or host string in the diff.

## Ran (the plan's modules, one at a time; no GPU, no server)
- `g++ -std=c++17 -Wall -Wextra -O1 -o scratch/ik2_plan_test_rv5 tests/ik2_plan_test.cpp` -> `ik2_plan_test: ok`,
  exit 0 (the 101 checks, incl. the 64 MiB-unit figures and the `!parallel` case).
- Fresh `scratch/build-ik2-elastic-3m` (CUDA 13.1.115, `sm_75`, Release, `-DMAYA_ENABLE_CUDA=ON`,
  `CMAKE_CUDA_COMPILER` pinned - nvcc not on PATH here), `cmake --build ... --target saguaro-ik2 -j 8` -> exit
  0, linked, only the three standing warnings (`kFaRawQ4`, `Shards::num`, `g_apu`); no warning touches
  `copy_span`. Logs `scratch/build3m-configure.log`, `scratch/build3m.log`.
- CUDA header: `g++ -std=c++20 -Wall -Wextra -fsyntax-only -I. -I/usr/local/cuda-13.1/include
  scratch/tx/vmm_tx.cpp` -> clean. HIP branches: `g++ -std=c++20 -Wall -Wextra -fsyntax-only -I.
  -Iscratch/tx/stub` on `scratch/review_hip_vmm5.cpp` (the `SAGUARO_IK2_HIP_VMM` unit shape, the 4-arg
  `open(d, bytes, unit, err)` step 4 made the round-4-era `scratch/tx/vmm_hip*.cpp` checkers obsolete) and
  `scratch/review_hip_novmm5.cpp` (the no-API branch) -> both clean.

## For the next card row
The batch-8 bar unchanged (the 60K read answers `alpha`, `experts_demoted > 0`, free rises, the per-pool
`free X -> Y` line prints) - plus two things this round names: (a) after the grow answers, send ONE prompt that
does NOT continue the current conversation: on the fix, the park's `set aside` note completes; unfixed, the row
SIGSEGVs in `full_rows` exactly as batch 8 did in `kv_take` - the row cannot see FIX-FIRST 1 without the switch;
(b) watch the grow's own zeroing: it is the first line of evidence that a runtime memset over a range lands
(INFO 1). And a CUDA give-back that partly fails must still show `still > bytes` plus its refusal line, never a
wrong unit unmapped.
