# REVIEW-RESULT - kvp-ling

Verdict: **MERGE**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (commits `2d6d2601a`, `b74813f11`, `3b87eb082`,
`81b20fac8`) against `PLAN-kvp-ling.md`, `REPORT-kvp-ling.md` and `FIX-REPORT.md`. The change is the kv-priority
relief walk in the Ling engine: `kv_back_gpu`'s refused-granule path now drops parked conversations' K/V spans
(`kv_drop_conv`) before the expert VRAM pool gives back. The fix (`3b87eb082`) makes the drop visible to the
admission path and keeps the MTP drafter pair.

Compile re-verified here at HEAD: `nvcc -std=c++20 --compile -gencode arch=compute_75,code=sm_75` over
`src/ling/ling_model.cu` and `src/ling/ling_main.cu` with the build's own flags - **exit 0, no warnings**.

---

## The first review's findings, and how the fix resolves them

The first review (verdict FIX-FIRST) raised a HIGH (the relief walk dropped a parked conversation's K/V, but the
serve loop's reuse path then trusted the dropped rows and answered from garbage), a MEDIUM (the dropped drafter pair
had no restore point), and LOW report/plan mismatches. The fix (`3b87eb082`) resolves all of them:

- **HIGH - fixed.** `kv_drop_conv` records the eviction in `Gpu::kv_evicted` (`src/ling/ling_model.cu:556`);
  `Model::kv_conv_evicted` / `kv_conv_clear_evicted` (`src/ling/ling_model.cu:563-578`) expose it across every GPU a
  span can sit on; the serve loop's reuse path now also requires `!model.kv_conv_evicted(pick)`
  (`src/ling/ling_main.cu:1882`), so an evicted conversation falls to the snapshot-restore / reset fallback, which
  re-backs and re-writes the rows before the read starts (`restore_kda_snapshot` re-backs via `kv_back_gpu`,
  `src/ling/ling_model.cu:6751-6762`; the reset path re-backs through the next prefill). The eviction is cleared
  after the fallback (`src/ling/ling_main.cu:1918`). The reuse path can no longer run against a conversation whose
  device rows were unmapped.
- **MEDIUM - fixed.** `kv_drop_conv` now keeps the MTP drafter pair (`src/ling/ling_model.cu:537-542`), which
  `save_kda_snapshot` / `restore_kda_snapshot` never touch, so a restored conversation never drafts from unmapped
  VRAM. The skip range `[kv_drafter_reg + conv*kv_rpc, +2)` matches `reserve_span_multi`'s layout (the pair is laid
  last per conversation, `src/ling/ling_elastic.hpp:127-132`; `kv_drafter_reg` is conversation 0's pair at
  `kv_rpc - 2`, `src/ling/ling_model.cu:373-375`).
- **LOW - addressed.** The FIX-REPORT corrects the report/plan mismatches (the relief walk's slot-order eviction,
  and the unit-test coverage note).

## Verification of the fix

- **Feature OFF unchanged.** `kv_evicted` is sized only in `kv_reserve_gpu`, which runs only under `elastic_kv_`
  (`src/ling/ling_model.cu:1477,382`). With the switch off `kv_evicted` is empty, so `kv_conv_evicted` returns
  false and `kv_conv_clear_evicted` is a no-op; the relief walk is unreachable (`kv_back_gpu` returns at
  `src/ling/ling_model.cu:391`). The reuse-path condition reduces to the old one.
- **Solo path unaffected.** The relief walk is a no-op when there is one conversation: `bound_conv_` defaults to 0
  (`src/ling/ling_model.hpp:637`) and `conv_bind` returns early for `convs_.size() < 2`
  (`src/ling/ling_model.cu:2688`), so the walk's `s < kv_backed.size()` (=1) loop skips `s == bound_conv_` and drops
  nothing; `kv_evicted` is never set, so the solo `can_reuse_live` path (`src/ling/ling_main.cu:2217`) needs no
  eviction guard. The parallel admission path (`nconv > 1`, `src/ling/ling_main.cu:1358`) is the only one that can
  evict, and it is guarded.
- **No nested lock / thread risk.** The walk runs on the serve thread inside the existing grow; `kv_drop_conv`
  acquires no lock (the serve loop is single-threaded over model state; the only other thread is the watchdog, which
  reads atomics only). The new log line is a single `fprintf(stderr, ...)`, not the stdout `PP`/`DONE` wire.
- **Bound conversation never dropped.** The relief walk skips `s == bound_conv_` (`src/ling/ling_model.cu:473`).
- **Multi-GPU eviction is visible.** `kv_conv_evicted` scans every `gpus_` entry, so a drop on any card refuses the
  reuse path; `kv_conv_clear_evicted` clears every card.
- **Generated file untouched.** `serve/qfn_engine.py` is not in the diff.
- **Paths/secrets.** No paths outside the repo, no secrets; scratch artifacts are gitignored.
- **Commit hygiene.** Named-path commits, no attribution lines.

One non-blocking observation: in the restore's `std::exception` catch (`src/ling/ling_main.cu:1896-1905`) the code
returns before `kv_conv_clear_evicted` (`:1918`), so the eviction flag can stay set across a reset. It is harmless -
the reset clears `cv.tokens`, so the reuse path is not taken on the next turn regardless, and the flag is cleared on
the next successful fallback - but clearing it in the catch would be tidier.

## GPU tests left to the manager (not run here)

- `scratch/kvp-ling/run.sh` (drives `scratch/kvp-ling/kvp_check.py`): N conversations at large context, checks the
  relief-walk log line and absence of refusals/truncations. Per the HIGH finding's history, a passing run does not
  by itself prove correctness - the manager should additionally verify answer content after an eviction has fired (a
  continuation that must match the prefix, on a conversation whose next turn lands back on its own slot after the
  relief walk dropped it).
- The relief-walk log line is the evidence the rule fired; its absence is not a failure on its own (the K/V may have
  fit without it).