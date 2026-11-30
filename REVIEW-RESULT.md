**FIX-FIRST** (manager, card batch 14): see CARD-RESULT-batch14.md - the give-way works; then 'expert cache: no slot free' ends the read.

**MERGE** - round 7 (11-29, local agent, no GPU). The round-6 MERGE holds and the one code change since it
(`483e59c63`, the card batch-12 fix in `kv_take`) is correct as filed: the victim slot goes fully free before the
compaction, the survivor/destination arithmetic closes, no unmap can queue behind a reader, and the straddle input
is pinned in the plan test. Three INFOs, none blocking; nothing new found in code.

# P125u merge review round 7 - diff `37c7523ca..HEAD` against PLAN-p125u-ik2-elastic-3.md and the coder's report

Inputs: the brief's `REPORT-p125u-ik2-elastic-3.md` again does not exist; the coder's report is the committed
`FIX-REPORT.md` (its top section, added by `8bd67ffa2`, is this fix round; the brief's pointer is a NIT, below).
Since the round-6 MERGE (`f57cdca66`) the range adds `a74009418`/`f6c447467` (the card's batch-12 result),
`483e59c63` (the fix: `src/ik2/ik2_main.cu` +28 and the `SAGUARO_DEBUG_VA` per-op print), `1d6d522ec` (the straddle
test pin), `f6659932e` (round-6 INFO 1's report wording) and `8bd67ffa2` (the report). `src/ik2/ik2_vmm.hpp`,
`src/ik2/ik2_kernels.*`, `CMakeLists.txt` and the card script are untouched since round 5/6, so what the last six
rounds verified of them stands verbatim; this round re-ran the header and branch checks anyway (below).

## Verdict: MERGE

The manager's rule - no unmap while a kernel can still read the chunk; tonight's 1.2.4-pre crash was a trim
unmapping state still in use - holds at every unmap site re-checked here:

1. `kv_give_back` (`ik2_main.cu:2038-2119`): `gave0 <= 0` returns before touching the driver (:2042); every GPU's
   `D.s`/`D.cs` and `g_kv_cs` are waited for (:2048-2052) before any `Range::shrink` (:2072-2079); the refusal
   repair remaps (:2080-2086) and the count only ever drops to the least-mapped floor (:2089-2093), so a counted
   chunk never stands over unmapped VA (the 1.2.4-pre class). Call sites are host-side between requests only:
   the grow-failure end (:11631), the cancelled read's end (:11822), the answer's end (:12044) and the drafting
   trials' end before READY (:10962) - none on a token's path, and each runs after the DONE/@END line the Monitor
   needs, with `busy` cleared after it.
2. `kv_take` (:2132-2336): all streams waited at the top (:2147-2151); the step-1/step-3 `copy_span` launches are
   queued on `g_s` after that wait, and a per-pool `cudaStreamSynchronize(g_s)` (:2261) closes them before that
   pool's `shrink` (:2269) - a refusal stops the walk (:2271-2275, :2288) instead of demoting further; the step-6
   table rewrites are plain runtime HtoD onto `cudaMalloc` blobs after the pool loop's waits (:2294-2307). The
   give-back `NOTE`/stderr lines print once each, single-line, stdout only under the caller's `note` flag with the
   `fflush`.
3. `full_rows`' park (:10695-10724): staging through pinned RAM with the per-visit wait (:10715) and the closing
   all-`D.s` wait (:10724) - unchanged since round 5/6, re-confirmed against `snap_copy` (:10397-10449: its runtime
   DtoH copies are gated on `ringed(Ly)`, sliding rings that hold plain VRAM even on an elastic start) and against
   the grep of every other runtime op on a range VA: only `kv_grow`'s zeroing `cudaMemsetAsync` (:673-674) remains,
   the owned round-5 INFO 1 with its watch folded into the card row's FAIL note.
4. HIP parity: every VMM call has both branches (`ik2_vmm.hpp` - reserve/create/map/setaccess/unmap/release/
   addr_free at `:199/:239/:250/:267/:279/:259/:341` CUDA, `:488/:509/:516/:527/:461/:517/:481` HIP); no new VMM
   call landed in the batch-12 fix; `k::copy_span` (ik2_kernels.cu:7375-7393) is plain CUDA-syntax launched like
   every other kernel in the file.

## The batch-12 fix (`483e59c63`) - verified point by point

1. Step 2 (:2223-2225) now frees the victim `lend()`-style (`:1636-1639`): `unlink`, `EC.loc[idx] = -1`,
   `P.owner[s] = -1`, `used/sseq/freq = 0`. So step 3's `above` (:2232-2233, `owner >= 0` at or above
   `n1 = n0 - k`) holds true survivors only, `below` (:2229-2231) is the destinations under the line, and
   `below.size() - above.size()` = the pool's survivor count >= 0, so `below[i]` (:2235) can no longer read past
   its end and `d` is a real slot every time - the write fault (a queued `copy_span` to a garbage slot index past
   the mapped units) cannot form again. The disjointness argument (destinations `< n1`, sources `>= n1`) holds, and
   after step 3 every slot in `[n1, n0)` is `owner = -1`, matching the `resize(n1)` (:2253).
2. The follow-on class is closed too: `EC.loc` stays -1 for a demoted expert, so step 6's `EC.where(idx)` returns
   null and the table falls to `EC.host_at[idx]` (:2299-2300) - a demoted expert can never point at an
   about-to-unmap slot. The per-layer `tab[e]` layout matches the load's (`:10318-10324`) and the offload rebuild's
   (`:4180-4193`): one row of E entries per layer; the uniform table is safe because the elastic start is exactly
   the all-resident start (everything in VRAM at the load, `g_fast` at :10329) and `g_offs.tab` (the one layout
   whose tables are per-layer-uneven, :9300) belongs to the offload path the elastic start never takes
   (`EC.pools_vmm` gate :9937; `lend_init` returns without `g_off`, :4319, so `lend` never touches these pools).
3. The free slots below the line rejoin `rebuild_free` (:2255, `owner < 0 && qid == 0` at :1626-1627) - no orphaned
   slots; the queues reset (:2249-2251) with `n_slots = n_active = n1`.
4. The debug print (:2184-2191) is stderr-only, gated on `SAGUARO_DEBUG_VA`, prints dst/src spans against
   base/cap/mapped per queued copy, and adds nothing to the OFF path (`kv_take` returns at :2134 unless
   `g_kv_vmm`).

## Checks run this round (one at a time, per the plan)

- `tests/ik2_plan_test.cpp` built fresh (`g++ -std=c++17 -Wall`, scratch/ik2_plan_test_r7review) and run: **ok**,
  101 checks, no warnings - includes the round's new straddle pin (:358-371) and the high-water / free-list /
  262144-row walks the plan names.
- Fresh build dir `scratch/build-ik2-elastic-3q` (CUDA 13.1, `CMAKE_CUDA_COMPILER` pinned, sm_75, Release):
  configure exit 0, `--target saguaro-ik2` exit 0 with exactly the three standing warnings (`kFaRawQ4`,
  `Shards::num`, `g_apu`), none near `kv_take` (scratch/build3q-configure.log, scratch/build3q.log).
- `ik2_vmm.hpp` re-syntax-checked with the methods instantiated (scratch/rv7r/vmm_all.cpp): CUDA branch against the
  real toolkit headers, both HIP branches against the stub - all three clean with `-Wall -Wextra`.
- `bash -n tools/card_tests/ik2_kv_start.sh` clean.
- Generated file: `git log 37c7523ca..HEAD -- engines serve/qfn_engine.py tools/saguaro` is empty; the only `tools/`
  change in the range is the card test script. No Python touched, so the extract-generator rule is not engaged.
- Paths/secrets: the whole-range diff adds no out-of-repo absolute path and no secret; the card script drops the
  api_key from its config copy, as its header states.
- No GPU, no server, no model run (the plan says no GPU runs).

## NIT 1 - the brief's report filename still names a file that does not exist

The brief points at `REPORT-p125u-ik2-elastic-3.md`; the coder's report is the committed `FIX-REPORT.md` (with
`REPORT-p125o-ik2-elastic-2.md` as the step-2 report). Every round's content is in the worktree and committed, and
the chain is discoverable from `FIX-REPORT.md`'s sections, so nothing is lost - but a future brief (or a fresh
reader) aiming at the named file finds nothing. Rename or repoint the brief at the next touch; no code change.

## INFO 1 - `kv_take` demotes even when it hands back nothing (documented, honest log)

When a pool's unmaps are refused (:2271-2275) or pinned staging fails, the victims were already copied to host RAM,
unlinked and their slots freed before the failure is known, and `n_taken > 0` still rebuilds the tables (:2294):
experts are permanently demoted while `freed == 0` makes the call return false (:2309-2316). This is one-way by
design (the b4 note at :2246-2248), the refusal is said in both the stderr line and `err`, and the tables stay
consistent either way - recorded, no change asked. (The batch-6 progress rule at :2283-2288 keeps the walk from
demoting further on a refusal, which is the important half.)

## INFO 2 - a CUDA refusal inside a unit strands that unit's granules out of the bookkeeping (safe direction)

CUDA `Range::shrink` on a mid-unit refusal sets `mapped` to the unit line below (:324-331) while the unit's bottom
granules stay mapped: the count then under-states reality and no later `shrink` ever reaches those granules (its
walk starts at `mapped`'s floor, :308-310), so those bytes return to the driver only at process exit - and a later
`commit` over that unit would fail (mapping an already-mapped VA), permanently disarming the range's growth. All of
this is printed (:318-319), all of it is the safe direction - the count can never exceed what is mapped, so no
kernel can be pointed at an unmapped VA - and round 5 already recorded the disarming as owned. Repeated partial
refusals would silently shrink the reclaimable pool; a card row whose `units_returned` moves but whose free VRAM
does not is the witness. No change asked.

## INFO 3 - `kv_grow`'s `err` can carry a stale refusal into a successful return

`commit_all` writes the caller's `err` on every attempt (:600-604); after a failed attempt + `kv_take` retry that
commits, `kv_grow` returns true at :687 with `err` still holding the refused commit's text. Every caller reads
`err` only on the false return (:11535, :10677, :7682, :12065), so behaviour is correct; it is a trap for a future
caller that logs `err` unconditionally. One `err.clear()` before the success return would close it at the next
touch; no change asked.

## OFF path, locks, threads, stdout

No lock is introduced anywhere in the range (no mutex/atomic acquire nests; `units_returned` is one atomic counter,
:1533 in the header's inline). Every new engine path early-returns or is gated on `g_kv_vmm` / `g_kv_elastic`
(:583, :2039, :2134, :10695, :9851/:9885, :9236/:9245, :11024), and the one new always-on print is the
`SAGUARO_DEBUG_VA` env check; a non-VMM start keeps P125o's quiet log byte for byte. All gives/takes run on the
request thread between requests; stdout lines are single `printf`s with `fflush`, the witnesses ride stderr, and the
`NOTE kv:` lines carry the Monitor's `note` flag - no interleaving surface. The card script's kill/cleanup nits are
fixed (`|| true` at :83-86 of the script, :277-278 of the range diff) and its verdict gates (answer == 200,
first word `alpha`, switch 200, `set aside` witness) re-read clean.
