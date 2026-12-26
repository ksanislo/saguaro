# relief-fence-fix-142 - the seven async latch sites the reader fence did not cover

PLAN-relief-fence-fix-142, base `8a4b163a5e` (branch `saguaro/q1-relief-reader-fence-142` after its re-review).
CPU only: no card run, no engine run, no `nvidia-smi`. ref/RULES.md binds. Four commits: `8b2fd6f79c` (step 1, the
fence), `0e3138b34d` (step 2, the tests), `c709ef672b` (step 3, the report correction), `353380257c` (a new
`-Wmissing-field-initializers` the sm_75 build surfaced).

The fault (ref/SECOND-LOOKS-142G.md F1, = REVIEW-RESULT.md Nit 1): seven places latch an expert blob's address for
a copy that runs LATER and are fenced by serialisation alone. The argument as written only excludes a
*serve-thread* relief, but `host_relief` runs on whatever thread grows (engines/qfn/src/core/layer.cpp:1361,
:1739, :1878), so the exclusion does not close. F1's own remedy - "fence them with `AsyncHold` (the
`generate.cpp:9467` pattern)" - is what this branch does.

## Step 1 - can a relief on another thread meet each site? (commit 8b2fd6f79c)

Yes for all seven, so all seven are fenced. The threads, shown:

- **The relief side.** `layer.cpp:1361` (`host_make_room`), `:1739` and `:1878` (`qsa_host_grow_step`) call
  `host_relief` - which is `FileExpertSource::relieve_ram_floor` through `set_host_relief` (layer.cpp:2348-2356).
  `qsa_host_grow` is reached from session admission (core/session.cpp:347,350,366,369), the verify window
  (core/verify.cpp:3688,3720), MTP (core/mtp.cpp:2429) and the serve loop (program/generate.cpp:6011,16690). So a
  relief runs on the admission thread, the verify thread, the MTP thread or the serve thread - four threads, none
  of them the one that issued the copy.
- **The latch side.** The two `adapt` sites run on a thread this program spawns itself - `"saguaro-adapt"`
  (generate.cpp:28480, :30492) - which is a fifth thread and by construction is never the thread a grow's
  give-way runs on. The three `fill_slot_queued` sites and the take-back run on the serve / eviction thread.
- **Why serialisation does not close it.** `expert_cache.cpp:813-828`'s `fill_slot_queued` issues a bare
  `cudaMemcpyAsync` on stream 0 with no internal fence, and the `note_async_read` the sites also call returns
  early for a complement pointer ("not a stage buffer: the mapping or the resident arena",
  core/expert_source.cpp:2102) - so it fences nothing here. A relief on the admission thread can flip the
  source's offsets between a site's latch and its issue, wait for no one (an unmarked latch is invisible to
  `wait_quiet`), discard, and the DMA then reads the pages it discarded: fault 1 through the async lane.

Each site now takes an `AsyncHold` (epoch-tagged, `ExpertSource::mark_reads_async()`) **before** the latch and
drops it only after the copy has **landed** - the relief is phase-1 flip then phase-2 discard, so a hold that
drops at issue time would still be racing the discard:

| site | now | hold taken | hold dropped |
|---|---|---|---|
| serve-path blocking `adapt` (`cp_src` stored, issued later by `copy_blobs` on `adapt_stream`) | generate.cpp:13174, :13524 | before `blob_stable` | `apply_pending`, after the `adapt_ev` / stage-event syncs (:13311) |
| `vram_command` refill (`fill_slot_queued`) | generate.cpp:14919, :14941 | before `blob_stable` | after `xcache.sync_queued` (:14965) |
| prompt refill (`fill_slot_queued`, per `PfPart`) | generate.cpp:10037, :19552 | before `blob_stable` in `refill_issue` | after that part's `sync_queued` in `refill_wait` (:19566); also cleared on the per-request reset (:10325) |
| generate-tool lent-slot refill | generate.cpp:29454, :29456 | before `blob_stable` | after `xcache.sync_queued` (:29471) |
| generate-tool `adapt` | generate.cpp:29926, :30028 | before `blob_stable` | its `apply_pending`, after the landed log (:29943) |
| expert take-back refill (`cudaMemcpyAsync`) | evict_experts.cpp:266, :276 | before `blob_stable` | after `plumbing_.synced` succeeded (:291) |
| `RemoteExpertOpt::adapt` (`fill_slot` + stream sync) | remote_expert_opt.cu:203, :205 | before `source.blob` | after `cudaStreamSynchronize(r.stream_)` (:212) |

Three things worth naming:

- **The prompt refill's holds live on the loan, not in a side vector.** `PfPart` (generate.cpp:10022) gained a
  `refill_holds` member because the #340 path issues *every* part's copies first and waits per part; a single
  side vector would let part B's wait drop part A's hold while A's copy is still in flight.
- **The take-back needed a new plumbing hook.** `evict_experts.cpp` is off-card code (it is compiled against
  `gpu::fake` by `evict_experts_test`) and must not reach into `ExpertSource` directly, so
  `VramPlumbing` gained `std::function<reader_fence::AsyncHold ()> mark_reads` (evict_experts.hpp), wired in
  `make_vram_evictable` to `srcp->mark_reads_async()` (generate.cpp:15797). The header stays std-only and
  compiles off-card. A null hook (the tests that do not care) takes no hold, as before.
- **Both `adapt` sites also clear defensively** on the path where `apply_pending` is not reached
  (generate.cpp:13437, :29977), so a hold can never outlive its round if a future edit adds an early return.

Not touched, and why: `generate.cpp:15937/15959` are the `SAGUARO_VERIFY_COMPLEMENT` read-only `memcmp`
diagnostic (it reads, it does not copy out, and it is opt-in); `:7949/7964/8165/8174` are startup blocking fills
before any relief can run; `:13473` and the `pin_blobs` latches near `:29970` are `mlock` spans, not byte reads.

## Step 2 - a test per kind of place (commit 0e3138b34d)

There are two kinds of place, and the second is the one this branch adds.

**Kind A - a latch whose copy runs in-call on the calling thread** (`copy_blob`, the pool dispatches, the
prefill stagers). Already fenced and already pinned by `relief_fence_test`'s cases 1-4.

**Kind B - a latch whose copy runs LATER, on a stream, landed by an event or a stream sync.** This is the kind
all seven sites are, and it cannot use a `Mark`: the mark would have to outlive the issuing call, and the bytes
are touched by the device, not by the thread. It takes an `AsyncHold`. `relief_fence_test` gains:

- **case 5, `test_async_hold_latch_to_copy`** - the held shape: hold before the latch, the relief runs through
  the window, the copy (a `memcpy` standing in for the stream's H2D read of the same bytes - the fake's streams
  are immediate) still finds its bytes, and the give-way gives the RAM back once the hold drops.
- **case 6, `test_unheld_latch_reads_zeroed`** - the SAME window with no hold, as the negative control. The
  relief gives the RAM back at once (an unheld latch waits for nothing) and the copy issued after the flip reads
  the pages it discarded. This is the fault, reproduced in-test: it is what makes the hold load-bearing rather
  than a formality, and it is the only case that asserts a *failure* mode.
- **case 7, `test_async_hold_parked_past_the_cap`** - a hold parked past the relief's 250 ms cap: the relief
  waits out its cap and gives nothing back (trims ran, phase 1; the give-up is phase 2's), the trimmed expert
  reads from the files, and once the hold drops a later relief gives the RAM back. The `AsyncHold` counterpart
  of case 3, and the shape re-review F3 is about: a hold nothing releases until later stalls every relief that
  runs meanwhile - a stall, not a wrong result.

**The new plumbing hook is pinned where it lives.** `evict_experts_test` gains case 3b, which wires
`VramPlumbing::mark_reads` to the process-wide fence's own hold and asserts, through the fence itself, that a
hold is taken per refilled slot, that one is still up when `plumbing_.synced` runs (the copies queued, not
landed), and that they are gone once the sync has returned. Without the hook being called,
`held_epochs.size() == 2` fails, so the case cannot pass vacuously.

## Step 3 - the report contradiction (commit c709ef672b)

`REPORT-relief-reader-fence-142.md` (step 1, card lane) said: "The remaining async H2D fills (expert_hit_run,
the evict fills) still rely on the handler's sync; that residual is listed for the manager's card run."
`FIX-REPORT.md` finding 1 says both are fenced, and the code confirms it - so the report was wrong:

- `expert_hit_run` (core/expert_source.cpp:6121, commit `983a8b4bea`) takes an `AsyncHold` before
  `d.src->blob()` / `fill_slot` and parks the (epoch, event) pair in `ExpertDispatch::hit_fill_holds`;
  `release_landed_hit_fills()` (expert_source.cpp:6100) releases a hold only once its recorded event queries
  `cudaSuccess`.
- the K/V evict/refill fills (`kvg_trim`, generate.cpp:9444-9482, commit `88882b25d7`) take one `AsyncHold` per
  refill before `srcp->blob_stable()` and drop them only after the `device_sync()` that lands the copies.

The paragraph is corrected in place, marked as corrected by this plan, and now points at the set that *was*
left unfenced - these seven - instead of at a residual that does not exist. Nothing about `expert_hit_run` or
the evict fills was left for a card run.

## Step 4 - builds (no commit of its own; the one fix it forced is 353380257c)

- **CUDA, sm_75 (T4).** Configured `scratch/cuda_build` with
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_QFN=ON`, and built only the three objects this branch touches:
  `qfn/CMakeFiles/strata_engine.dir/src/core/remote_expert_opt.cu.o` (nvcc,
  `--generate-code=arch=compute_75,code=[compute_75,sm_75]`), `qfn/CMakeFiles/strata.dir/src/program/generate.cpp.o`
  and `.../evict_experts.cpp.o`. All three rc 0. The only warnings are pre-existing
  (`expert_source.hpp`'s #611-D partially-overridden `prefetch`, twice). It did surface one NEW warning from this
  branch - `-Wmissing-field-initializers` at generate.cpp:10067/10069, because adding `refill_holds` to `PfPart`
  made the two brace initialisers one member short (the values were still right; the new member took its
  empty-vector default) - fixed in `353380257c` by naming it. Rebuilt clean.
- **HIP, gfx1201.** `tools/hip_syntax_check.py` configured once (reusing
  `scratch/hip-syntax/configure/compile_commands.json`), then `-fsyntax-only` on the branch-changed translation
  units only - no 668-file sweep: `remote_expert_opt.cu`, `generate.cpp`, `evict_experts.cpp` - **3 of 3 clean**.
- **Files with no HIP part:** `engines/qfn/src/program/evict_experts.hpp` (header only; its only consumer
  `evict_experts.cpp` is in the list above), and the two test files
  (`engines/qfn/tests/core/relief_fence_test.cpp`, `engines/qfn/tests/core/evict_experts_test.cpp`) - CPU-only
  test units, not in the HIP build. `REPORT-relief-reader-fence-142.md` is prose.

## Verification (CPU only, one module at a time)

- `relief_fence_test`: 34 checks pass (23 at this branch's head `8a4b163a5e`; +11 from cases 5-7). Case 6 is
  the negative control and passes by asserting the fault.
- `evict_experts_test`: 39 checks pass (34 at `8a4b163a5e`; +5 from case 3b). Both "before" numbers were
  measured by rebuilding this branch's head versions of the two test files, not taken from an older report.
- ThreadSanitizer (`scratch/tsan_build`, RelWithDebInfo, `-fsanitize=thread`): `relief_fence_test` 3 runs, 0
  races, 34 checks each; `evict_experts_test` 1 run, 0 races. This matters more here than last round: cases 5-7
  are new cross-thread traffic on the fence's own epoch/hold bookkeeping.
- Not run, per the constraints: no GPU or engine binary, no `nvidia-smi`.

## What a card run must show

The fence is a correctness fix of the same class as the one already on the branch, so ref/RULES.md's
"every change behind a switch OFF until measured" does not apply to it - but it does apply to the *cost*, and
the cost is what a card run has to confirm:

- **The give-way still gives.** With the expert RAM tier active and conversations growing, `relieve_ram` returns
  bytes when RAM is short. The seven holds are short-lived (latch to landing), so none should stall a relief
  past its 250 ms cap; if the log shows "waited 250 ms ... and gave nothing back" from one of these paths, the
  hold's release point is wrong, not the relief.
- **No silent wrong weights through the async lane.** Under decode + prefill + card reads, no reader reads a
  zeroed or wrong blob page - specifically not through the adaptive tier's `copy_blobs`, the three
  `fill_slot_queued` refills, the take-back, or `RemoteExpertOpt::adapt`.
- **The prompt path's holds do not leak across requests.** `PfPart::refill_holds` is cleared per request
  (generate.cpp:10325); a stale hold would show as a relief that never gives back after the first prompt.
- **The fence costs next to nothing.** One epoch load and two stores per latch, on seven paths that are not the
  decode hot path.

## GPU tests left for the manager

None of these can run here (no card, no engine). They are the ones that would actually exercise the seven holds
under real DMA:

- the expert RAM tier's give-way under a growing conversation with the adaptive tier active - watch for the
  250 ms give-up log line appearing from an `adapt` / refill path;
- a prompt long enough to exercise the #340 multi-part loan (`PfPart`), then a second prompt on the same
  session (the per-request reset);
- an expert-cache eviction followed by a take-back refill (`evict_experts.cpp`'s path), with the RAM tier
  pressed at the same time;
- `RemoteExpertOpt` against a peer that is mid-relief;
- the 4 x T4 (sm_75) and RX 9070 XT (gfx1201) targets both compile the changed units - the sm_75 object and the
  gfx1201 syntax check are done here, the *link and run* are not.

## Open questions

- **The two `adapt` sites hold across a whole round.** `adapt_holds` is cleared in `apply_pending`, so a round
  whose copies are slow keeps its holds up for the round's duration - longer than any single `fill_slot_queued`.
  That is correct (the copies really are in flight) but it is the widest window on the branch, and if a card run
  shows relief stalls it should be looked at first. The alternative - one hold per blob, dropped as each blob's
  copy lands - needs per-blob events the adaptive tier does not have today.
- **`blob_stable` may hand back a file mapping, not the RAM complement.** `resident_blob` /
  `expert_source.cpp:5189` can return either. A file mapping is not something `relieve_ram_floor` discards, so
  holding for it is conservative rather than necessary. Holding unconditionally is the cheap and safe choice;
  narrowing it would mean `blob_stable` reporting which kind it returned.
- **`evict_experts.cpp`'s hook is `std::function`, called per refill.** It is on the eviction path, not the
  decode path, so the indirect call is not on anything that is measured; if it ever shows up, the hook could
  become a raw function pointer plus a `void*`.