# P125u merge review (local agent, no GPU) - diff d210adc7..HEAD (HEAD 10d7cdebd) against PLAN-p125u-ik2-elastic-3.md and the coder's report. FIX-FIRST.
Note: the brief named REPORT-p125u-ik2-elastic-3.md; that file does not exist in this tree. The report reviewed is
FIX-REPORT.md (card round 3, committed 10d7cdebd) - the P125u reports all live there. Its verification claims match
what was re-run here (below). New since the last merge review (6c5f6e691): 2a46b59ef, 076260270, 4ab4bb71a, cb0647fc3.

## CRITICAL 1 - kv_take unmaps the pool tail while its own compaction copies are still queued to read it
ik2_main.cu:2080-2088 queues the survivor moves `cudaMemcpyAsync(..., P.data + s*slot_bytes ..., g_s)` - sources are the
slots at or above the keep line n1, the pool's tail - and the same iteration then calls `P.resv.shrink(n1*slot_bytes)`
(ik2_main.cu:2101-2106), unmapping exactly [round(n1*slot_bytes), mapped), i.e. most of those pending copies' sources.
The g_s wait is only at ik2_main.cu:2127, after every pool and after the table rewrites. The opening all-streams sync
(2035-2036) waits only for work that existed before kv_take; it does not wait for the copies kv_take itself queued.
A queued D2D copy executed after hipMemUnmap/cuMemUnmap reads unmapped VA: engine fault or corrupted survivor experts.
This is the manager's rule verbatim - "no unmap while a kernel can still read the chunk" - the 1.2.4-pre trim crash's
class, and the plan's own safety line ("a give-back never races a kernel still reading the chunk (sync / event before
unmap)"). It fires on the card row's own bar: victims are picked coldest-first (freq/used/slot, ik2_plan.hpp:158-174),
so survivors routinely sit above n1 and get moved. The cited proven shape proves the fix: mm3's ctx_take does
`CK(cudaStreamSynchronize(d.s));` (src/mm3/mm3_model.cu:630) before its shrink loop (mm3_model.cu:631-633); ik2 copied
everything but that sync. Fix: wait g_s after the step-3 loop, before the shrink - per pool, inside the loop.

## MEDIUM 2 - the keep floor is recomputed from the shrinking pool, so one kv_take call can demote past it; on a refused unmap it demotes the tier and returns nothing
`keep_floor = std::max(P.n_slots / 4, 1)` is read per pass of the outer while (ik2_main.cu:2044-2051) while `P.n_slots`
is reset to n1 at ik2_main.cu:2095. When a pool's give-back unmap is refused, `freed += before - mapped` (2106) adds 0
but `progress = true` (2108) still holds, so the loop re-enters and takes another 3/4 of what is left, floor shrinking
geometrically: experts are demoted - one-way, there is no reload path (2089-2091) - while zero VRAM returns, until the
final error claims "every pool is at its keep floor" (2130), which is not what happened. The same slide (past the
documented quarter) also occurs on the normal path for any need past ~3/4 of a pool: each pass is inside its floor, the
call as a whole is not. Fix: keep the floor from the pool's load-time slot count, and stop the walk when a shrink was
refused (progress must mean VRAM actually returned).

## NITs
- g_kv_taken_experts (ik2_main.cu:564, incremented 2135) is never printed anywhere - the commit message's "for the
  stats" is unmet; g_kv_given does print (2005-2012). Print it beside the KVVRAM line (ik2_main.cu:10797-10799) or drop it.
- kv_take's NOTE (ik2_main.cu:2139-2142) prints to stdout unconditionally - serve and CLI/measure alike - while
  kv_give_back gates its NOTE on the caller's flag (ik2_main.cu:1963, 2008). Protocol-safe (the @-reader gets @-lines
  only) but inconsistent; gate it as give_back is.
- granule_rounding's CUDA branch (ik2_vmm.hpp:123-132) lacks the HIP branch's `rec >= g && power-of-two` sanity check
  (ik2_vmm.hpp:270-271), and the CUDA reservation is still unaligned (open(), ik2_vmm.hpp:151) - the recommended-
  alignment pairing 076260270 made is HIP-only. Harmless on NVIDIA drivers (recommended is a multiple of minimum); parity note.

## INFOs
- init_packed pools (S.sv packs: one slot each) can never give way - take_plan's floor_n >= 1 blocks a 1-slot pool
  (ik2_plan.hpp:163-167) - kv_take then says the tier has nothing; graceful, worth one line of awareness.
- kv_give_back's refusal bookkeeping takes the max mapped across all buffers (ik2_main.cu:1988-1993): one refused
  buffer keeps the shared used count up although siblings returned their chunks - conservative, self-heals on the next
  grow (commit remaps from what is still mapped); fine as stated.
- kv_grow's rollback unmaps stay fire-and-forget (ik2_main.cu:591-595) - as the review round accepted ("that path is
  already dying"); a refused rollback leaves bytes mapped but counted uncommitted - the next commit's
  `mapped >= bytes` short-circuit absorbs it.

## The last round's open items - all seven verified fixed
- MEDIUM (shrink status): returns bool + code on both branches, walks honestly (ik2_vmm.hpp:214-230 CUDA, 361-377 HIP,
  405 stub); kv_give_back reads it, keeps the count honest, prints the code and the measured free GiB on log and NOTE
  (ik2_main.cu:1977-2013). The free witness stands in the kv_take line too (2136-2141).
- NIT (bare kill under set -eu): cleanup and stop kills are `|| true` (tools/card_tests/ik2_kv_start.sh:67-70, 193-194);
  ask() catches URLError and prints "HTTP down" instead of a traceback (script:108-109).
- NIT (unpark OOM gate): serve_maya-gated ERR+DONE with the @END sibling (ik2_main.cu:11380-11391), field order equal
  to the request-top line's (11314).
- INFO (OFF-path die text): restored to "prompt + gen past --ctx" (ik2_main.cu:11824).
- INFO (drafter-loop I/O): head lookup, draft_room, fr_pre measurement and the per-try lines all gated on g_kv_vmm
  (ik2_main.cu:9624-9656); est/fr_pre are read nowhere off the gate; the measurement that decides (fr_now) is unchanged.
- INFO (granularity split): granule_rounding on both branches and the no-API stub (ik2_vmm.hpp:123, 265, 391); the HIP
  reservation's cap rounds to the same alignment the reservation is aligned to (296-301); g_kv_rpc rounds through it.
- INFO (no witness): the engine's free fields above, plus the script's per-context grep of "kv: gave back" / "expert
  tier gave way" (tail -3) and the b4 yes/no summary line (script:188-191, 202-206).

## Manager checks
- Unmap-vs-reading: kv_give_back and the kv_grow commit/rollback paths are clean (syncs at ik2_main.cu:1969-1970,
  commit maps only after the request-top sync); kv_take is not - CRITICAL 1 above.
- HIP parity: every VMM call has its counterpart - reserve / create / map / setAccess / unmap / release / addressFree /
  granularity - in all three ik2_vmm.hpp branches; both HIP branches compile against the stub with the new methods
  instantiated (shrink(bytes,&code), default-arg rollback calls, granule_rounding).
- OFF path: kv_grow / kv_give_back / kv_take all return at their tops on !g_kv_vmm (577, 1964, 2029); pools_vmm is set
  only on the elastic single-GPU non-offload start (9738) and init / init_packed fall back to the identical dalloc
  (1301-1307, 1465-1471); load_mem lines, drafter-try lines and the CLI text all quiet as before. Byte-identical.
- Locks / threads / stdout: kv_grow / kv_give_back / kv_take take no mutex (nothing nested), run between requests on the
  request thread; printf blocks are followed by fflush; stderr lines atomic; the lazy-copy (sseq / g_seq_done) guard in
  take_plan (ik2_plan.hpp:157) is belt-and-braces on this start - every slot is owned at the load and nothing refills.
- Generated file: serve/qfn_engine.py and engines/qfn/ appear nowhere in the diff; no Python changed, nothing to extract.
- Tests exercise the change: ik2_plan_test.cpp holds the b4 arithmetic - coldest-first order, free-slot and in-flight
  lazy-copy skips, the floor walk, the granule-rounded 400/401-slot figures for the card pool (2a46b59ef) - and the
  a4 high-water / free-list cases. The engine-side driver dance is untestable without a GPU; the card probe (above)
  is its witness.
- Paths / secrets: no paths outside the repo, no key material in the diff.

## What was run (plan's named modules, one at a time)
- `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_review tests/ik2_plan_test.cpp && ./scratch/ik2_plan_test_review`
  -> `ik2_plan_test: ok` (the 45 + 35 + b4 cases, exit 0).
- Fresh `scratch/build-ik2-elastic-3f` (CUDA 13.1, sm_75, Release), `cmake --build ... --target saguaro-ik2` -> clean,
  exit 0, only the three pre-existing warnings (kFaRawQ4, Shards::num, g_apu).
- HIP branch syntax checks against scratch/tx/stub: `SAGUARO_IK2_HIP_VMM` branch and the no-API stub branch, with the
  new shrink(code)/granule_rounding instantiated -> both clean.
- `bash -n tools/card_tests/ik2_kv_start.sh` -> clean. No GPU, no server, no generated file touched.

Verdict: FIX-FIRST - CRITICAL 1 is one sync line away (copy mm3_model.cu:630's `cudaStreamSynchronize` into kv_take
before each pool's shrink, ik2_main.cu:2101); take MEDIUM 2 with it (floor from load-time n_slots, progress means
bytes actually returned). Everything else rides along cheaply.
