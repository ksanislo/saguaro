# FIX-REPORT — review #12 -> changes (P125z2 host K/V gate + bound + ring)

This maps each finding of REVIEW-RESULT.md (review #12, FIX-FIRST) to the commit that fixes it, what
changed, and the test. It replaces the review #11 report; the review #11 fixes stay as they were
reviewed in #12 ("Verified good").

How it was tested (CPU only, no GPU used). The plan's no-GPU modules were built in `scratch/b-p125z2` at
the final tree and run one at a time: `host_gate_test` all checks passed, `host_ring_test` all checks
passed, `device_error_test` ok. The engine (`strata` -> `saguaro-qfn`, `strata_kq`, `strata_kq_tab`)
was built with `tools/qfn/build.sh scratch/b-qfn-opus` (sm_75, CUDA 13.1, `QFN_GGML_DIR=scratch/llama-cpp`),
then rebuilt incrementally at the final tree: it compiles and links. No card test was run.

| Finding | Commit | Test |
|---|---|---|
| F1 (High) a routine bump ends the process | `7526509e1` | `host_gate_test` prepare_order_test, gated_launch_test |
| F2 (Medium) bound read outside the gate | `cdb0737a1` | `host_gate_test` bound_inside_gate_test |
| F3 (Medium) a suppressed write stays baked in the graphs | `1af925d23` | `host_gate_test` latch_rearm_test |
| nit 7 the latch has no test | `1af925d23` | latch_rearm_test (one entry over 50 failing checks, re-armed by the bump) |
| nits 8 + 6 the sentinel at 11 sites, three fold copies | `9a50e8678` | epoch_test (fold stamps, fresh pool, first bump), fold-agreement check |
| nit 9 dump ignores write(2)'s return | `958440e43` | host_ring_test (whole lines through a pipe) |
| nits 4 + 5 unwritten invariants | `42f6c077b` | comments only |
| nit 10 CPU snapshot readers | — | not changed (see below) |
| nit 11 whitespace re-indent | — | not changed (see below) |

## High

**F1. An ordinary epoch bump no longer ends the process** (`7526509e1`).
Every graph-replaying entry now follows one shape, written once in `host_gate.hpp`:

1. `host_graphs_prepare` grows first, because a prefix grow can move an alias and bump the epoch.
2. Then it drops whatever is stale, and the site captures.
3. `host_gated_launch` then enters the gates, checks the epoch there, and launches.
4. If a give-back lands between the capture and the gate entry, it leaves the gates, drops and
   recaptures outside them (both synchronise), and tries again, up to 3 times.

A stale graph is never launched.

- **`MtpDrafter::chain_launch`** gets stage_round's shape: grow -> drop -> `capture_set(T, n_out)` ->
  gated launch. Before this, its own grow could bump and then trip its own gated check, and the chain
  graphs were captured only once (`pl_prepared`). The "chain graphs not prepared" refusals are gone,
  because it now captures on demand. If the copy cannot be grown, or a race is lost on every try,
  `chain_refused()` is set: nothing is launched, and it is not an error.
- **generate.cpp, the pipelined loop** (both `chain_launch` callers): a refused chain is served
  through, not died on.
  - On the on-path verdict, B (now A) runs on and no window is made behind it.
  - On a fresh chain, the next window is the bonus token alone (`T = 1`, ready).
  - A real launch error still dies.
- **`stage_round`** (`draft` / `draft_launch`): it also grows before the stale check (the same
  self-inflicted bump). A race lost on every try now gives a draftless round: zero drafts, which is
  the path callers already take near the end of the context. Before, this was an `ERR` exit.
- **`Verifier::prelaunch`**: has `run()`'s shape instead of refusing. It grows, drops if stale,
  captures, then does the gated launch with recapture. The capture runs on the chained helper thread,
  but only in the rare stale case.
- **`Verifier::run`**: grow -> drop -> capture for this stage AND for `next_`. Before, `next_->capture`
  returned early while a stale graph existed (verify.cpp ~2571 is unchanged; the drop before it is
  what is new). The gated launch now retries a race instead of refusing.
- **`Verifier::pl_launch`**: this site was missing from the review's list. It had **no gate and no
  epoch check**, and `pl_commit_async`'s drop frees every window graph, which pl_launch then refused
  as "not prepared" (the caller dies). It now drops if stale, captures what is missing, and launches
  gated with recapture. It does not grow there, on purpose: a prefix grow runs `cudaDeviceSynchronize`,
  and this thread serves the doorbells of the windows still in flight.

The window callers (generate.cpp ~22142 / ~24471 / ~26292 via `run()`, and the pipelined loop) can now
exit only on a real error, or when the verifier loses the recapture race 3 times in a row, which needs
a fresh give-back landing in the capture-to-gate gap each time.

The new helpers are templates, so no `std::function` and no allocation per launch. With the feature OFF
the path is unchanged: there are no gates, the stamps are the constant seed, and nothing is stale.

Tests (`host_gate_test`):
- `prepare_order_test`: a self-inflicted alias-moving bump is dropped before the capture, and the gated
  launch goes through. A refused grow stops the prepare.
- `gated_launch_test`:
  - one race: recaptured once and launched once;
  - a race on every try: kRefused, nothing launched, and no stale graph is ever launched;
  - the recapture runs with the gate left (checked through the reader count);
  - a recapture failure and a launch failure both come back as kFailed;
  - no reader count or hold is left behind.

## Medium

**F2. The Part-2 bound is now read inside the gate** (`cdb0737a1`). These three sites now enter the
gate first and check second, the order `qsa_layer` already used:
- `prefill.cpp` chunk append (guard `:3978`, check `:3980`);
- the drafter's prompt rows (guard `:2177`, check `:2178`);
- `qsa_rope_move` (`layer.cpp:2613`/`:2615`; the covers check AND the `hlim` clamp's `backed` load).

While there, the HIP DMA unstage (`SAGUARO_KV_HOST_DMA`) was found writing the same host rows without
the bound. It now honours `host_covers`.

Test: `bound_inside_gate_test` reads the bound inside the gate while another thread flips `backed`
under the exclusive hold, and checks the answer still holds at the "enqueue".

**F3. A widen after a latched bound-fail now bumps** (`1af925d23`). The review's preferred option.
`host_backed_publish` (host_gate.hpp) publishes `backed` and reports when the extent WIDENED while
`bound_fail_epoch` is latched at the current epoch. `qsa_host_grow` then bumps:
- prefix mode: folded into the existing exclusive release (`alias_moved || rearm`);
- pieces mode: a short exclusive hold with no device sync, since no base moved.

It also records one `rearm` ring event (new op 5). The bump makes the graphs that baked the suppressed
write recapture with it, and moving the epoch past the latch re-arms the latch. A shrink, a publish
that does not widen, or a widen with nothing latched asks for nothing, so there is no new churn.

Test: `latch_rearm_test`.

## Low / nits

- **7** (`1af925d23`, in latch_rearm_test): 50 failing checks give exactly ONE `kBoundFail` ring entry
  for the pool. After the re-arm bump, the next failure records again.
- **8 + 6** (`9a50e8678`).
  - `host_graph_stale` now owns the `kHostEpochNone` (0) sentinel; the 11 hand-written `!= 0 &&`
    tests are gone. generate.cpp's `graphs_stale` keeps its explicit test, because there 0 means
    "not current".
  - This found a **real bug**. `MtpDrafter` stamped the RAW pool epoch, and a fresh pool's raw epoch
    is 0, the sentinel. So drafter graphs captured before a pool's first bump were never found stale
    after it: a replay onto a dead base. The drafter now stamps a one-state fold, which is never 0
    and also moves when a pool appears under a captured set.
  - One seed (`kHostEpochFoldSeed`) and one step (`host_epoch_fold_step`) serve every fold.
    `SessionHostReadGuards::epoch` now calls `session_host_epoch(s)`, so the guard's stamp and
    generate.cpp's recomputation are literally one function. The agreement the review wanted tested
    now holds by construction.
  - The test checks that the state fold and the raw fold agree.
- **9** (`958440e43`): the dump's `write(2)` loops on a short write and on EINTR, and stops on any
  other error. Still no FILE, no lock and no allocation.
- **4 + 5** (`42f6c077b`, comments):
  - host_gate.hpp now states the reader-side rule: no `g_host_mu` call (grow / trim / backed queries
    / slot fit) while any reader gate is held, since that would be a deadlock, not a stall.
  - verify.hpp states the `host_sts_` thread rule: the chained helper uses `next_`'s scratch, and the
    owner touches `next_`'s epoch path only before the spawn and after the join.
  - `session_loop`'s hold span itself was not narrowed (see below).

## Not changed, with reasons

- **nit 4, the span of session_loop's hold.** It was documented, not narrowed. Releasing and
  re-entering around the doorbell spin and the pool step would put gate traffic on every layer of
  every token. The give-back's wait is one token's host work, and the deadlock half is now written
  down as a rule.
- **nit 10, CPU snapshot readers.** Fencing CPU `transfer` / `host_copy_threaded` against a trim's
  `madvise` is a different mechanism: a CPU-side hold across the whole copy. That is outside this
  card's GPU-enqueue scope, and the review records it as "unchanged by this diff". The ring now shows
  the unpin next to the bad output.
- **nit 11, whitespace re-indent.** Left in place; reverting it would be churn of its own.
- **Residuals, stated in REPORT open question 2.**
  - The two batch launches (`run_slot_rows`, `batch_launch_rows`) still refuse the capture-to-gate
    race without the recapture retry. Their `stage_batch` already does grow -> drop -> capture, so a
    routine bump is handled; only a concurrent give-back in that gap is refused.
  - The verify/MTP recaptures are not themselves gated.
- REPORT-p125z2's writer table line numbers and open questions 2-4 were updated to the new code.
