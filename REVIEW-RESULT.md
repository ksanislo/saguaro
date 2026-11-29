# P125u merge review (local agent) - a4 give-back: MERGE-WITH-NITS

Reviewed `git diff d210adc76e47b9883484a6b20b32372ff98a0ce1..HEAD` (the P125e/o/u elastic series, 13 files)
against PLAN-p125u-ik2-elastic-3.md and FIX-REPORT.md. No code was edited; scratch files only under scratch/.

The a4 give-back itself holds: every unmap waits for every GPU stream first (src/ik2/ik2_main.cu:1892-1893,
the loop covers all `g_dev` streams plus the streaming copy stream) - no unmap can race a kernel still reading
a chunk, which is the 1.2.4-pre trim-crash rule; the grow-failure rollback unmaps only the span this call just
mapped, which no kernel could have reached (src/ik2/ik2_main.cu:1669-1671, Range::commit's unwind at
src/ik2/ik2_vmm.hpp:188-191,308-311). Host-side only, between requests: the four call sites are the drafting
trials' end (:10495), the unpark-grow failure (:11150), the cancelled read's end (:11341) and the request's
END line (:11563), each after the state's final rewind, none on a token's path. The free-list / mapped-bytes
invariant (`Range::mapped == g_kvc.used * g_kv_chunk_b` across all ranges) survives commit, grow, give-back
and every failure path. The high-water keeps whole chunks covering `hist` and the live snapshots
(:10264, ik2_plan.hpp:86-91); parked conversations hold their rows in host RAM and re-commit on unpark.
CUDA and HIP carry equivalents of every VMM call (reserve/attr/gran/create/release/map/unmap/set-access/
address-free, ik2_vmm.hpp:31-331); the grant-list peer difference is the documented single-GPU layout.
lend never meets the elastic start (lend_init returns without `g_off`, ik2_main.cu:3900, and the elastic start
requires the resident layout). The round-1 MEDIUM and nits (c380b5afb) are verifiably fixed: the try-skip is
gated on the elastic start and a local drafter (:9408), the load-mem and per-try lines print only on a
VMM-backed start (:1631,9417,9451), the create errors carry their codes (:169,294), the KVVRAM wording says
what READY can show after the trials' give-back (:10552-10556).

## Findings

1. MEDIUM - a failed give-back is silent and the stats then lie. Range::shrink discards the unmap result
   (src/ik2/ik2_vmm.hpp:196-204 CUDA per-granule loop, :315-325 HIP single call - also the failure rollbacks
   at :189,309), yet `kv_give_back` advances `g_kvc.used` and prints its counts (:1888,1901-1912) and the
   KVVRAM line (:10557) from the bookkeeping alone. On the driver this step now distrusts most, the whole-
   allocation-map + partial-range-unmap premise (d443fd23f, "hipMemUnmap takes a granule-aligned range, not a
   whole mapping") is documented-not-proven: if hipMemUnmap refuses the partial unmap, VRAM never returns
   while every line says it did, and the next kv_grow's `mapped >= bytes` short-circuit (:275) re-commits
   without mapping (harmless for data - the memset at ik2_main.cu:1676-1680 covers a still-mapped span - but
   the feature becomes a no-op invisible to the card row, whose PASS needs no give-back witness). Return the
   unmap status from shrink(), keep `mapped` honest (or die loudly), print the driver's code - and make the
   next card row show the give-back landing (free VRAM up in the `free` field of the "load mem"/VRAM lines
   across a NOTE kv:, not just the chunk counts).
2. NIT - tools/card_tests/ik2_kv_start.sh:187 kills `$SRV_PID` bare under `set -eu`, and `ask` (:99-108)
   catches only HTTPError: if the engine dies by itself mid-row - exactly the failure mode under test - the
   script exits without any RESULT line. The P125o re-review's nit (fe9580df5), still open.
3. NIT - src/ik2/ik2_main.cu:11141 prints the maya protocol's ERR+DONE for the unpark-grow failure with no
   `serve_maya` gate, while the request-top grow failure right above (:11061-11072) branches to `@END error
   out_of_memory` for --serve-ik2: an @-reader on the unpark path would get no @END and wait for the watchdog.
   Currently unreachable (the request-top commit already covers n <= ids.size(), so full_rows' grow cannot
   fail there), which is why it is a nit - but match the sibling's branch.
4. NIT - the CLI die text changed with the feature OFF: "prompt + gen past --ctx" -> "prompt + gen past the
   context" (src/ik2/ik2_main.cu:11579 vs d210adc's :11118). Same condition, different bytes on the OFF
   path; the P125e review raised it and it rode back in.
5. INFO - with the feature OFF the drafter loop now also runs S.info("output.weight") + draft_room +
   mem_info per try (src/ik2/ik2_main.cu:9393-9404) - invisible, but it is added load-path work the OFF
   path did not do (the printed lines are all gated; only this I/O is not).
6. INFO - the HIP reservation aligns to the RECOMMENDED granularity (src/ik2/ik2_vmm.hpp:250-257) while
   `cap` and the chunk bytes round to the MINIMUM one (:241, ik2_plan.hpp:54-62). Where recommended >
   minimum (none on the tested ROCm, both 2 MiB), a cap that is not a multiple of the alignment could
   refuse the reserve, or a whole-allocation map could land on a VA the backing pages disagree with - the
   very failure d443fd23f is about. Align cap/chunk bytes to the same granularity the reservation uses.
7. INFO - no test or card probe watches the give-back lines: ik2_plan_test holds the arithmetic
   (tests/ik2_plan_test.cpp:110-174 - high-water, free list, the 262144 walk, ok 80 checks) but the script
   greps neither "NOTE kv:" nor "KVVRAM" (tools/card_tests/ik2_kv_start.sh:154,165). See finding 1's card ask.

## Checks (all pass unless noted)

- OFF-path unchanged: g_kv_run = g_kv_commit = ctx defaults; INFO/READY/GEN-guard/STAT/CLI carry the same
  values; Vi.kv_cap, the epilogs (write_kv_cap/wcap, :2196,3516,4636) and the drafter's ctx fall back to
  today's exact expressions; load_mem/try lines/NOTE all gated on g_kv_vmm. Exceptions: findings 4, 5.
- Locks / threads / stdout: no mutex touched by the new paths; stdin thread (:10575) and watchdog (:4971)
  print nothing new; every new stdout line is written by the request thread in sequence; the stderr lines
  (load mem, drafter tries, give-back) stay off the protocol stream; NOTE goes to stdout only where the
  Monitor reads it. The server tolerates the new lines (startup head bucket serve/server.py:1500-1505,
  in-request NOTE branch :2113).
- Generated file: serve/qfn_engine.py, engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py
  appear in no commit of the range - nothing to regenerate, nothing hand-edited.
- Tests exercise the change: the plan's module is ik2_plan_test and it covers the a4 arithmetic; finding 7
  notes the engine-side gap.
- No paths outside the repo, no secrets: nothing absolute in the diff; the card test strips api_key from its
  config copy (tools/card_tests/ik2_kv_start.sh:135) and writes only under its --out folder.

## Run

- tests/ik2_plan_test.cpp: fresh `g++ -std=c++17 -Wall` (no warnings) -> ok, 80 checks (run alone).
- saguaro-ik2: recompiled ik2_main.cu + linked in scratch/build-ik2-elastic-3c (Release, sm_75, CUDA 13.1)
  -> clean, only the pre-existing warnings (g_apu, Shards::num in this file).
- The HIP branch of src/ik2/ik2_vmm.hpp (the d443fd23f code - the least-tested in the range) re-syntax-checked
  against the stub, open/commit/shrink/close instantiated (scratch/review-tx/vmm_hip_review.cpp,
  MAYA_USE_HIP + SAGUARO_IK2_HIP_VMM) -> clean. A real ROCm compile still waits for the card box.
- No GPU, no server, no weights here; only the plan's named module run.
