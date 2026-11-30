**FIX-FIRST** (manager, card batch 12): see CARD-RESULT-batch12.md - GPU illegal access in kv_take on the grow.

# P125u merge review round 6 (local agent, no GPU) - diff 37c7523ca..HEAD against PLAN-p125u-ik2-elastic-3.md and the coder's report. Verdict: MERGE.

Inputs: the brief's `REPORT-p125u-ik2-elastic-3.md` again does not exist; the report is `FIX-REPORT.md`, whose last
section (576-670) is this fix round. The work since round 5 is `213888146` (round-5 FIX-FIRST 1, the park's staging
through pinned RAM), `af5829e6a` (the review's next-row items (a)/(b) taken in `tools/card_tests/ik2_kv_start.sh`)
and `94fe359b6` (the report) - it touches `src/ik2/ik2_main.cu` (+34/-8, one function), that script and the report.
`ik2_vmm.hpp`, the kernels, `tests/` and `CMakeLists.txt` are untouched since round 4/5 (`git diff --stat
c501a1972..HEAD` names only those three files; `git log --oneline -- src/ik2/ik2_vmm.hpp` ends at `700f9c053`), so
what the last five rounds verified of them stands verbatim.

## Verdict: MERGE

Round-5 FIX-FIRST 1 is fixed exactly as prescribed - park through a pinned staging run, the pageable vector never a
kernel's target - and every other copy and every other layout keeps its runtime line byte for byte. The manager's
rule holds: no unmap can follow a park read. No new finding in code; two owned INFOs below, one of them the report's
own wording. Nothing here blocks the merge.

## INFO 1 - the report's die-rationale sentence has its order backwards (documentation only)

`FIX-REPORT.md:606-609` justifies the staging-allocation `die` with "the park has already committed 2*b*nlayers of
pageable RAM by then (the resizes)". It has not: the die site (`ik2_main.cu:10673-10677`) runs BEFORE the loop, and
the per-visit resizes are at :10684; at the die the vectors hold nothing (`:10649` assigned empty vectors). The
sentence's conclusion is nonetheless right on its real ground - falling back to the runtime copy re-arms the exact
fault this commit removes on the exact stack that faults, and the die prints its remedy (`SAGUARO_IK2_KEEP=0`) -
so this is a report-wording slip, not a code defect. Fix it whenever the report is next touched; no code change.

## INFO 2 - on NVIDIA, a pinned-allocation failure now ends the server where the old path worked (owned, safe direction)

On CUDA a runtime DtoH over a mapped range is documented-good, so before this commit an exhausted pinned-RAM limit
still parked conversations on an elastic CUDA start; now the same failure dies at :10675-10677. On the shipping
ROCm a die is the only safe answer (the fallback faults), and the round-5 prescription left the shape choice open;
a `MAYA_USE_HIP` split (stage there, runtime copy here) would keep CUDA's old behaviour at the cost of two park
paths. Refusal-only, printed, remedy named - recorded as owned, not re-litigated; the named repair belongs to a
row that prints the line. (Noted in passing: `kv_take` clears the sticky error at :2186 because it continues; the
park `die`s, so it need not.)

## FIX-FIRST 1 (round 5) - verified, point by point

1. The gate: `staged_out = save && g_kv_vmm` (:10671) and the per-visit predicate `staged_out && !Ly.sliding`
   (:10688) is exactly the load's predicate that put that visit's K / V on a range (`g_kv_vmm && !Ly.sliding`,
   :9099) - and it covers fp8 too, whose range bases are `Vi.kc8 = r.k.ptr()` (:9132). Sliding visits hold plain
   dalloc'd VRAM even on an elastic start (:9135-9141), so their runtime copies and the whole unpark direction (a
   write INTO a range, landed since the load) keep the old two lines verbatim inside the else (:10694-10696).
   `ringed` visits stay skipped (:10681; :10372).
2. The sizing: `sb = 2*n*row_b` (:10674) is exactly `2*b` of the loop's `b = n*row_b` (:10683) - one visit's K and
   V, written `[0,b)` and `[b,2b)` (:10689-10690). `row_b` can only be `KD*kv_elem_b` (:10366): q4 never meets
   elastic (`elastic_start` takes `!g_kv_q4`, :8594-8595; `ik2_plan.hpp:40-42`) and never meets the keep feature
   (`conv_ok`, :10467), and the serve-side figure matches the load's (:9109). `n > 0` always (park at :10762 needs
   `hist.size() >= 16`; unpark rows come from parked conversations), so no zero-byte `cudaHostAlloc` is possible.
3. The engine: `k::copy_span` (ik2_kernels.cu:7375-7393, .cuh:27) reads the range by kernel and writes
   `cudaHostAllocPortable|Mapped` RAM - the same call shape `kv_take` ships (:2185, :2199); the destination
   `cv.fk[l]/cv.fv[l]` are filled by plain `std::memcpy` after the stream sync (:10691-10692), never by the kernel.
   HIP parity: the compat header maps every name this diff uses (`cudaFreeHost`/`cudaHostAlloc`/
   `cudaHostAllocMapped`/`cudaHostAllocPortable`, include/maya/hip_compat/cuda_runtime.h:62,78,94,95); no new VMM
   call; `ik2_vmm.hpp` untouched.
4. The ordering - the manager's rule, and the 1.2.4-pre trim's class: per visit the two launches close under
   `cudaStreamSynchronize(g_s)` (:10691) before the host reads the staging; `cudaFreeHost` (:10699) comes after
   the loop, and the kept all-`D.s` wait (:10700) closes the runtime copies of the else-branch visits. So when
   `full_rows` returns every park read is done - and it returns before `park_active` continues into `reset()` (the
   comma at :11579 runs it after) and long before the request-end `kv_give_back` (:11607, :11798, :12020), which
   waits its own streams before any unmap (:2038 ff). No unmap while a kernel can still read the chunk, at every
   park site (:11579, :11585, :11623, :12025). Nothing on a token's path: `full_rows` is host-side between
   requests, `copy_span` is called from nothing else new.
5. "full_rows was the last copy OUT of a range" - re-checked independently: across all 225 `cudaMemcpy` sites the
   only other one naming `Ly.kc/kc8` as a source is the streaming staging read (:2625), which needs `Ly.kv_host`
   (:2621, streaming = `host_n > 0`, :8577) and is therefore unreachable on an elastic start (`elastic_start`
   takes `!streaming_taken`, :8594; `ik2_plan.hpp:42`). `snap_copy`'s runtime copies touch `ringed` visits only
   (:10391) - plain VRAM on elastic - plus the `h_*` buffers, and its restore writes. The only runtime MEMSETs over
   a range stay `kv_grow`'s zeroing (:673-674) and the CLI-only DEPTH memset (:9143, :9159-9160): round-5 INFO 1,
   owned, now with the card row reading it right (below).
6. Feature OFF is unchanged to the line: `staged_out` is false without `g_kv_vmm`, so no allocation, no kernel, no
   free, and the loop body is the two original `cudaMemcpyAsync` lines verbatim (:10694-10696) under the original
   waits (:10700); no new print, no new allocation on any OFF path.

## The card row (af5829e6a) - verified

The switch ask follows the growth read on exactly the contexts where the growth read ran (same `if` block,
:181-196), so the verdict reads `SWITCHRES`/`PARKED` only when they exist (:244 gates both). The one-line prompt
carries no system block while the reference conversation leads with one, so it reaches 0 and the new-conversation
park fires (:11578-11579) - and a silent non-park still FAILs the row (the `set aside` witness, :267-270), while an
engine that dies prints its `HTTP down` line (:115-118) and FAILs naming the class (:263-266). Stale witnesses
cannot pass a rerun: the script removes and recreates `--out` before any start (:69) and the log path is per-CTX -
the append-mode engine log (engines/qfn/serve/server.py:1138) is why that `rm -rf` matters and why it is right.
The grow-fail note now names the post-`pool N gave` death as `kv_grow`'s zeroing memset (INFO 1 of round 5, :254-
255) - item (b) folded in as the review priced it. Ran `bash -n` (clean) and the extracted verdict
(`scratch/rv6/verdict.py`) over every branch: 200+witness PASSes; `HTTP down`, missing witness, unset switch, wrong
first word, the 2 % expert rule and the cache-cost rule each FAIL with exit 1.

## Verified - manager's checks and the standing items

1. Locks / threads / stdout: no lock exists in any touched path; the diff adds none. No new stdout anywhere; the
   only new terminal output is the `die` line, single `fprintf(stderr,:) like its neighbours (:133-136).
2. Generated file: `git log --oneline 37c7523..HEAD -- engines serve/qfn_engine.py tools/saguaro` is empty (the
   script lives under `tools/card_tests`) - nothing for `extract_qfn_engine.py` to regenerate.
3. Tests: `tests/ik2_plan_test.cpp` is byte-identical since round 4 and the increment touches none of the arithmetic
   it pins; the park fix itself has no host-testable surface (no test drives CUDA) - the same class as the batch-8
   copy fix: covered by the CUDA build here and by the next card row, which now ASSERTS the park path.
4. Paths and secrets: nothing new in code names a path outside the repo; `grep` of the increment's added lines
   finds no key, token or host string; the only absolute strings are the documentation quotes in `FIX-REPORT.md`
   (the standing class).

## Ran (the plan's module, one at a time; no GPU, no server)
- `g++ -std=c++17 -Wall -Wextra -O1 -o scratch/ik2_plan_test_rv6 tests/ik2_plan_test.cpp` -> `ik2_plan_test: ok`,
  exit 0.
- Fresh `scratch/build-ik2-elastic-3o` (CUDA 13.1, `sm_75`, Release, `-DMAYA_ENABLE_CUDA=ON`,
  `CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`), `cmake --build ... --target saguaro-ik2 -j 8` -> exit 0,
  linked, exactly the three standing warnings (`Shards::num` ik2_main.cu:200, `g_apu` :1769, `kFaRawQ4`
  ik2_kernels.cu:9262); none near `full_rows` or `copy_span`. Logs `scratch/build3o-configure.log`,
  `scratch/build3o.log`.
- `ik2_vmm.hpp` is untouched, but its three branches were re-checked anyway with a fresh checker (round 5's are
  gone from `scratch/`): `scratch/rv6/vmm_all.cpp` calls `open(dev, bytes, unit, err)` / `commit` / `shrink` (both
  arities) / `close` / `granule` / `granule_rounding` / `units_returned` - `g++ -std=c++20 -Wall -Wextra
  -fsyntax-only` clean on the CUDA branch (`-I/usr/local/cuda-13.1/include`), the HIP VMM branch
  (`-DMAYA_USE_HIP -DSAGUARO_IK2_HIP_VMM -Iscratch/tx/stub`) and the HIP fallback branch (`-DMAYA_USE_HIP`).

## For the next card row
The row's own bar is now self-contained: the batch-8 bar (the 60K read answers `alpha`, `experts_demoted > 0`,
free rises) plus the switch - `HTTP 200` and the `set aside` witness - and a grow death after `pool N gave` reads
as the memset, not the copy class. The CUDA give-back watch (a partly failed unmap shows `still > bytes` plus its
refusal line, never a wrong unit unmapped - `ik2_main.cu:2080, :2089`) stays an operator read of the row's log.
And if a row ever prints the pinned-RAM die line or `commit rollback unmap refused`, those are INFO 2 and round-5
INFO 2 arriving, with their repairs written down.
