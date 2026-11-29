# P125u merge review (local agent, no GPU) - diff 37c7523ca..HEAD against PLAN-p125u-ik2-elastic-3.md and the coder's report. Verdict: MERGE-WITH-NITS.

Note: the brief's REPORT-p125u-ik2-elastic-3.md again does not exist in this tree; the report reviewed is
FIX-REPORT.md (three sections: card round 3, merge review 11-29, merge review 11-29 round 2 at 216-314). The
round-2 MEDIUM and its sub-case and the three INFOs are all verified fixed below (each to its commit:
`b3ca7f58c`, `644a75a24`, `7b5f189dd`, `98175082e`); `5c4c1b646..HEAD` touches only `src/ik2/ik2_main.cu` and
FIX-REPORT.md, so the last round's other verified items stand. One new NIT and one INFO, both small.

## NIT 1 - the give-way gate's `--parallel` test case vanished, unreplaced
`de8a5d9bb` (in this range, P125o step 1) deleted `expect(!elastic_start(... false, false, true, false),
"not --parallel")` from tests/ik2_plan_test.cpp - the neighbouring two-GPU / q4 / --tp cases (now 63-65) stayed.
Nothing else in that commit or the range justifies it: `elastic_start`'s `!parallel` clause is unchanged
(ik2_plan.hpp:40-44) and the engine still passes `g_par > 1` (ik2_main.cu:8527-8528), so behaviour is right -
but the test suite now pins the parallel gate nowhere, silently and mid-a-commit-with-an-unrelated message.
Re-add the one line.

## INFO 1 - a successful give-back repair recounts its re-mapped span unzeroed
On a partially refused give-back whose repair lands, `kv_give_back` re-commits the landed ranges up to `still`
(ik2_main.cu:2042-2048) and then counts the span through `still` (2051-2055) - but those pages are fresh
physical pages and nothing zeroes [bytes, still): a later request with `need <= used` early-returns
(584-585) with no memset, so that counted prefix stands mapped-but-unzeroed. Unreachable in practice: the
unwritten-row-reads-as-zero semantics are the DEPTH test's, and DEPTH dies on serve (11945) while the give-back
only runs on serve (10836, 11501, 11692, 11914); attention reads [0, pos0+T) of rows the current conversation
already wrote (2544-2548), and tile over-reads have always seen unzeroed pages on the plain-cudaMalloc layouts.
But it is the one asymmetry with the sub-case fix's own rule (a fresh remap is zeroed - 651-667); one memset
pair over the repair span in the give-back, or a comment saying why it is not needed, closes it.

## Round 2's findings - verified fixed
1. MEDIUM 1 (`b3ca7f58c`, ik2_main.cu:2016-2067): the repair. When any range still maps above the target
   (`still > bytes`), every range `commit(still)` (2042-2048) - idempotent from its own `mapped`
   (ik2_vmm.hpp:185 CUDA, 337 HIP), so the refused ranges no-op - and the count becomes the floored min of what
   EVERY range fully backs (2051-2055), never the ceil of the max. The invariant "counted => mapped everywhere"
   then holds in all three shapes: all unmaps landed (count = keep, mapped = bytes everywhere); repair landed
   (lockstep at `still`, count = still/chunk_b); repair refused (Range::commit is all-or-nothing - it rolls
   `mapped` back to `from` at ik2_vmm.hpp:221-224 CUDA / 370-373 HIP - so `least` is at worst the landed
   ranges' `bytes`, count <= keep). kv_grow's count-only early return (584-585) is sound on that invariant, and
   its `roll_back` shrinks only to `old` = used*chunk_b (603-606), never below the count, so a failed grow
   cannot re-break it either. The repair maps (no unmap, GPU idle after 2010-2014) and a repair failure gets
   its `remap_fail` witness (2064-2067) beside the refusal line; `gave = gave0 - (used - keep)` (2056) is the
   honest net. On a driver that refuses nothing, `still == bytes` and neither block runs - byte-identical to
   the accepted round-1 shape. `least` is granule-aligned by construction (every `mapped` move is a granule,
   ik2_vmm.hpp:206-214/237-245) so the floor cannot split a mapped chunk out of a counted one.
2. Sub-case (`644a75a24`, 588-595, 658-667): `was` snapshots each range's `k.mapped` / `v.mapped` before any
   commit of the call; each memset starts at `min(was, old)` (664-666) - a lagging range's fresh remap
   [its `mapped`, old) is zeroed, a SAGUARO_IK2_DEPTH read past a high count sees zeros; for every range in
   lockstep `was == old` and the zeroing is byte-identical to the old `[old, zero_hi)`. `zero_hi = min(bytes,
   n_total*chunk_b)` sits inside every post-commit `mapped`.
3. INFO (`7b5f189dd`, 2010-2014, 2102-2106): both give and take now sync `D.s` AND `D.cs` per device; `cs` is
   created for every device at load (8195), so no NULL-stream sync, and the comment's stated rule is true.
4. INFOs 2/3 (`98175082e`): `asked` / `gave` tracked at both take sites (614-636); on failure the true clause
   rides the err (645-648) - gave-once-still-short / asked-and-nothing-left / no tier clause when never asked -
   and every caller carries it: the request-top NOTE+ERR (11411-11421), the kept-conversation note (10580), the
   drafting-measure NOTE (10792-10795), the CLI die (11936), the warm-up die (12053). Wording only; same asks,
   same one retry.

## Verified - manager's checks and the standing items
1. No unmap while a kernel can still read: give-back waits every `D.s` / `D.cs` / `g_kv_cs` (2010-2014) before
   its shrink walk (2034-2041), runs only between requests with `busy` still held, and its repair only maps;
   kv_take waits every stream up front (2102-2106), waits its own queued compaction copies on `g_s` (2156-2164,
   wait 2180) before that pool's `resv.shrink` (2185) - mm3's ctx_take shape, the 1.2.4-pre trim's rule - and
   the final `g_s` wait stands (2218). No new unmap site in the range; the commit-rollback unmaps stay
   fire-and-forget on the dying path, as accepted. A pool refusal breaks the walk (2199) and `progress = got > 0`
   (2198) still holds from last round.
2. HIP equivalents for every VMM call: `cuMem`/`hipMem` appear in ik2_main.cu only in comments; the calls live
   in ik2_vmm.hpp's paired branches (CUDA 138-256, HIP 294-403, no-API stub 405-426) - attribute/granularity
   x2, AddressReserve/Free, Create/Release, Map/Unmap, SetAccess; the configure gate `SAGUARO_IK2_HIP_VMM`
   (CMakeLists.txt, check_cxx_source_compiles) unchanged since last round.
3. Locks / threads / stdout: the kv code takes no lock (none exists in it), runs on the request thread only,
   between requests (`busy` / `g_wd_busy` set/cleared around every give-back site); `printf` NOTEs are
   fflushed from that one thread, gated on `serve_maya` like last round; witnesses are stderr. No nested
   acquire - there is no acquire.
4. OFF path byte-identical: kv_grow (581), kv_give_back (2001) and kv_take (2095) return at their tops unless
   `g_kv_vmm`; elastic_start still excludes two GPUs / q4 / --parallel / --tp (ik2_plan.hpp:40-44, engine
   8527-8529); `pools_vmm` (9839) keeps the plain pools off the elastic start; the round-2 hunks are all
   inside those guarded bodies - the OFF path never reaches the new repair, `was`, or cs waits.
5. Generated file: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and
   `tools/saguaro/extract_qfn_engine.py` are in no diff of the range - nothing to regenerate.
6. The tests really exercise the plan's a4 arithmetic: tests/ik2_plan_test.cpp's high-water / free-list walk
   (the 262144 row, the early-stop slack, reset gives all) and take_plan blocks; `ik2_plan_test` at HEAD: ok.
   (The pairing of give-back and grow - the MEDIUM's actual seam - still cannot be pinned without a driver
   that refuses, as FIX-REPORT.md:283-291 says; the next card row is the witness, per its section 307-314.)
7. Paths / secrets: every changed file in the range is in-repo; the card test strips `api_key` from its config
   copy and writes only under its --out folder; no secret, no /data//tmp//opt path in any added line.
8. The plan's shape: give-back on session end / reset / rewind / the trials' end only, never on the token path
   (give sites 10836, 11501, 11692, 11914; grow sites stay host-side between passes); stats beside the
   "VRAM dev=..." map (load 9140-9152, KVVRAM 10890-10905); CUDA and HIP first-class; the build ran in a new
   scratch dir per the plan.

## Ran (the plan's named modules only, one at a time; no GPU)
- `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_review4 tests/ik2_plan_test.cpp &&
   ./scratch/ik2_plan_test_review4` -> `ik2_plan_test: ok`, exit 0.
- `cmake --build scratch/build-ik2-elastic-3i --target saguaro-ik2 -j 8` (CUDA, arch 75, Release) -> exit 0,
  every target current (log scratch/build3i-rereview.log): its fresh build at the fixes was recorded in
  FIX-REPORT.md:293-301 and only FIX-REPORT.md changed since, so HEAD's sources are the built ones.
