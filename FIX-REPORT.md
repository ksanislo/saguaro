# FIX-REPORT - G14 round 2 (the manager's P40 re-check): FIX-FIRST - sm_6x has no >48 KB dynamic-smem opt-in

Branch `saguaro/q1-g14-gdn-chunk-sm61`, on top of a514282a3. Fixes REVIEW-RESULT.md (CARD RESULT, 12-01
04:29) plus the four nits of the previous review (35d4c8494, MERGE-WITH-NITS - its REVIEW-RESULT.md was
overwritten by the manager's card result, so its findings are read from that commit's message).
Fix commits: 8195aa33f (the gate), c7e75df67 (the test), 13e04ba38 (the REPORT nits), plus this report.
No GPU touched: every run here is nvcc/g++/cmake compiling or the host-only gate test; nothing called the
CUDA runtime and nothing loaded a card. GPU items are listed at the bottom for the manager.

## FIX-FIRST: "the kkt kernel still fails to launch on sm_61" - FIXED (refuse, not re-block)

The finding, verified in the source: round 1 put sm_6x on the FMA path with a "packed" 65536 B kkt tile
under a believed 64 KB Pascal opt-in ceiling. Compute capability 6.x has NO `cudaFuncAttribute-
MaxDynamicSharedMemorySize` opt-in above the 48 KB per-block limit (it arrived with Volta, sm_70), a real
P40's `cudaDevAttrMaxSharedMemoryPerBlockOptin` is 49152, so `cudaFuncSetAttribute(kkt, 65536)` was refused
again, the launch said `invalid argument`, `check()` exited (engines/qfn/src/prefill/gdn_chunk.cu:39-45)
and the request died at 0 tokens - the same death as night 2, now from a fix whose premise was a cc table.

**Which fix was chosen and why (the review asked to say so): REFUSE, not re-block.** Re-blocking the kkt
tile to 48 KB (half the feature dim per pass, the partial dots accumulated through the global A/P) would
sum every 128-term Gram product in a different order than the current FMA kernels do - and `=2` (the FP32
FMA path) is the defined oracle of `gdn_chunk_parity`. Giving the Pascal variant its own summation order
changes the chunked path's numbers by more than "what SAGUARO_GDN_CHUNK already changes": the switch would
then mean two different float-sums depending on the card, and it would ship a kernel restructure that is
untestable here (no CUDA 12.x toolkit, no Pascal card) for a Pascal speed-up that has never been measured
(round 1's own open question). The refuse branch is exact, kills no request, and the recurrence answers;
if a night bench ever shows the chunked form is worth a re-blocked tile, that is a new, measured change.

What changed (8195aa33f):

- `gdn_chunk_path_of_cc(cc)` is now **`gdn_chunk_path_of(cc, optin)`** (engines/qfn/include/strata/
  prefill/gdn_chunk.hpp): the cc gate keeps the tier Volta (wmma is sm_70+; 6.x / 72 / 75+ keep the
  recurrence exactly as the previous round tested), and **the shared-memory question is decided by the
  card's own ceiling** - the launch bytes are tested against `optin`: >= 86016 path 1 (wmma), >= 66048
  path 2 (FMA; 1 implies 2, so the `=2` oracle runs wherever `=1` does), anything else - a smaller
  ceiling or a failed query (0) - is the 0 = refuse branch. So "can this card opt in" is never a table
  answer: a Pascal is refused by its reported 49152 (and by the tier), and a Volta whose attribute query
  fails is refused too rather than reaching a launch. The rule's two gates both point the same way;
  nothing cc < 7.0 can now reach is a launch, which is what the review mandated.
- `engines/qfn/src/prefill/gdn_chunk.cu`: a per-device `cudaDevAttrMaxSharedMemoryPerBlockOptin` cache
  (`gdn_chunk_optin_of`, the same idiom as the pre-existing `gdn_chunk_cc_of`) feeds both gate users -
  `gdn_chunk_path()` (the dispatch) and the second lock in `gdn_chunk_recurrence`. `gdn_chunk_kkt_kernel`
  loses round 1's SP template (back to `SP = S + 1`, the bank pad; the instantiation it added for a
  "Pascal 64 KB" that does not exist is gone - `nm` shows one kkt symbol), the `kkt_sp` table goes, and
  **opt-in bytes == launch bytes == the bytes the rule tests are one header constant**
  (`kGdnChunkKktSmem` 66048 / `kGdnChunkWmmaSmem` 86016, with S/CH/NS now in the header so the tile, the
  opt-in, the launch and the gate cannot drift).
- `engines/qfn/src/prefill/kernels.cu`: the forced `SAGUARO_GDN_CHUNK=1/2` meeting path 0 still prints the
  ONE line `SAGUARO_GDN_CHUNK is not available on sm_61: ignored` and runs the default recurrence -
  unchanged behavior, now reached by the attribute-read rule.

Expected behavior after this fix: **P40 (=1 and =2 alike): one refusal line, a normal answered request,
no `gdn_chunk kkt: invalid argument`, no EngineDied.** V100 cc 70: untouched - `=1` wmma, `=2` FMA with
SP = S + 1 / 66048 B, the same kernels, byte counts and summation orders as pre-G14.

## The review's checklist

- "on cc < 7.0 the chunked GDN path must REFUSE ... ONE start-up line ... run the default recurrence" -
  done: path 0 for (cc 6x, 49152), the one line, the recurrence; the dispatch gate and the second lock in
  `gdn_chunk_recurrence` both read (cc, optin).
- "unless the kkt tile can be re-blocked ... say which you chose and why" - chose refuse; why above.
- "check the gate by reading the device's cudaDevAttrMaxSharedMemoryPerBlockOptin ... rather than a
  hard-coded cc table" - done for everything the ceiling decides (see the hpp doc block for how the two
  gates divide the work); the smem rule is `launch bytes <= the card's reported ceiling`.
- "Keep the CPU arch-gate test, add the 6.x case = refuse" - kept and extended (c7e75df67): (60/61/62,
  49152) -> 0; plus the edges: (70, 98304/86016) -> 1, (70, 86015..66048) -> 2, (70, <66048 or 0) -> 0,
  every non-70 cc -> 0 whatever it reports, failed cc query -> 0. Green fresh both ways: `g++ -Wall
  -Wextra` direct ("gdn_chunk_arch_gate_test: ok", rc 0) and `ctest -R gdn_chunk_arch_gate_test` (#33,
  Passed) against the full-build tree scratch/b-qfn2.
- "No GPU here; the manager reruns the P40 check" - nothing GPU was run; the list is below.

## The previous round's nits (35d4c8494)

- **L1 - "three citation slips in the REPORT"**: ONE real, applied (13e04ba38): the CUDA-12.x comment is
  `engines/qfn/CMakeLists.txt:244-245`, not :246-247 - fixed. The other two were checked before applying
  and are NOT applied because the nit has them backwards: the pre-fix kkt launch IS at
  `git show 776675dfd~1:...gdn_chunk.cu` line **606** (the nit's :605 is the `} else {` above it), and
  round 1's second-lock return IS at gdn_chunk.cu:570 in the tree it cited (the nit's :571 is the
  `#if !defined(__HIPCC__)`). "Fixing" them would have introduced the slips. Also added a SUPERSEDED
  banner over the REPORT's §2 (its Pascal half is now dead; cc-70 half stands).
- **L2 - "the refusal line prints sm_00 if the cc query itself fails"**: fixed (8195aa33f,
  kernels.cu:2719-2723) - `cc < 10` prints `SAGUARO_GDN_CHUNK is not available on this device: ignored`
  instead of claiming `sm_00`. Still one line, still refuses safely.
- **L3 - "one line per process is as-designed"**: no change; kept - it is a `std::atomic` exchange guard,
  deliberately not per-call; sweep logs will see it once at the switch.
- **L4 - "the test re-declares S/CH so geometry drift keeps it green"**: fixed at the root (c7e75df67):
  the gate sizes are header constants (`kGdnChunkKktSmem == 2*64*129*4 == 66048`, `kGdnChunkWmmaSmem ==
  86016`, `static_assert`-ed past the 49152 pre-Volta ceiling) that the kernels, the opt-in, the launches
  and the test all read - a tile resize can no longer drift past the test. The parity/bench nights remain
  the kernel guard as the review says.
- The review's informational lines (pre-existing unsynchronized `cc[64]` cache, the first-call `volta`
  static, "a P40 log's =1/=2 are both the FMA variant"): untouched; the new `optin[64]` cache follows the
  exact `cc[64]` idiom (benign double-query race, house-accepted last round). With this fix's refuse,
  `=1` and `=2` on a P40 are now both the RECURRENCE.

## What ran here (all CPU)

- `gdn_chunk_arch_gate_test`: g++ direct and ctest #33 - both green (outputs under scratch/).
- nvcc single-TU checks (objects/logs in scratch/): `gdn_chunk.cu` and `kernels.cu` at sm_75 with and
  without `-DSAGUARO_PRE75_BUILD=1`, and `gdn_chunk.cu` at sm_90 with it - all rc 0, warning-free (one
  unused-function warning found and fixed in-review: `gdn_chunk_optin` is now pre75-only); `nm` on the
  sm_75 pre75 object shows the single `gdn_chunk_kkt_kernel` symbol (both round-1 instantiations gone).
- Full CUDA QFN build per the plan: `tools/qfn/build.sh scratch/b-qfn2` -> `QFN BUILD OK 13e04ba38`
  (180/180 targets; build.sh refuses an existing dir, hence b-qfn2 next to last night's b-qfn).
- **sm_61: still not compile-able on this box** - CUDA 13.1 is the only toolkit and rejects the arch
  ("Unsupported gpu architecture 'sm_61'", scratch/r2-sm61-attempt.log); Pascal needs a CUDA 12.x host
  (engines/qfn/CMakeLists.txt:244-245). Goes to the manager, item 1 below.
- No Python was changed: `grep SAGUARO_GDN_CHUNK --include=*.py` is empty, `serve/qfn_engine.py` is
  untouched and no `tools/saguaro/extract_qfn_engine.py` run was owed.

## Left to the manager (GPU)

1. Build the P40 tier on a CUDA 12.x host (`-DCMAKE_CUDA_ARCHITECTURES=61`, turns on
   `SAGUARO_PRE75_BUILD`): `gdn_chunk.cu` must compile (one kkt kernel, no templates now; the fwd
   kernel's 43520 B of static smem stays under the 48 KB static limit - the kkt tile was the only
   past-ceiling thing, and it is now never launched there).
2. Paul's P40 rerun of the check that started this: one 2K prompt, `SAGUARO_GDN_CHUNK=1` and `=2` -
   expect exactly one `SAGUARO_GDN_CHUNK is not available on sm_61: ignored` in the engine log, a
   normally answered request, and NO `gdn_chunk kkt: invalid argument` / EngineDied. The answers are the
   default recurrence, so the sweep's KL row vs the default run (tools/card_tests/p40_sweep.sh:145-146,
   :835) is now an identity check.
3. V100: `ctest -R gdn_chunk_parity` (the cc-70 paths must be bit-identical to pre-G14: same wmma
   default, same FMA SP = S + 1 / 66048 B launch) and `gdn_chunk_bench` A/B - the only runtime proof the
   untouched Volta path is untouched.
4. Optional, if such a card appears: any cc 72 (or other pre-sm_75-build non-Volta) - forced switch
   should print the one refusal line naming its own arch; and the V100 log should show NO refusal line
   with `=1/=2` set.
5. `tools/card_tests/p40_sweep.sh` full rerun (both switch rows now carry the refusal + normal answer).

## Notes / open questions

- The chunked path on Pascal is closed as "refused" until someone re-blocks the kkt tile knowingly - the
  hpp doc block says why (parity-oracle order, unmeasured gain); a re-block would want its own plan and
  a V100 oracle comparison of the two-pass sums.
- The refusal line is per-process (L3), so a sweep that runs several engines reads one line per process.
- No CHANGELOG line written (house way: no invented wording) - if the switch's arch behavior deserves
  one, the manager's call, same as round 1's open question.
- `gdn_chunk_available()` (the cc == 70 default/warp-recurrence gate) is untouched, as is the pre75
  build's whole-OFF behavior: `SAGUARO_GDN_CHUNK` unset keeps the recurrence everywhere, byte-identical.
