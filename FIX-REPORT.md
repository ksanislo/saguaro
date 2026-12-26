# Fix report — graphs-ds4-static-142 (response to REVIEW-RESULT.md)

Every FIX-FIRST finding fixed in REPORT-graphs-ds4-static-142.md, one commit each; no production code changed, so no code fix was needed or made.

| Finding | What changed |
|---|---|
| High — h/h2 row proof wrong (bad `ds4_model.cu:4439` citation; "flips on odd nl") | Rewrote the row: `embed` is `src/ds4/ds4_kernels.cu:4438`, called with the current `d.h` at `src/ds4/ds4_model.cu:25913`, `:26958`; `layer()` swaps twice per layer (`:28420`, `:28651`; host-routed `:28781`) and `layer_ernie` twice (`:28253`, `:28262`), so the pair returns to its entry state for any `nl` — no net drift, fill/capture/replay all start from the same `d.h`. Commit `d65472f65a`. |
| High — plan-named mover absent: prompt buffers lent out | Added a row: `borrow_begin`/`lend_tail` (`:24100`, `:13451`) only set `pv_n` over the fixed tail VA; `lend_hold` (`:24270`) sets `l.slot = -1` and zeroes via `tab_entry` (`:24242-24249`); `rd_hold` (`:24385`) sets `l.slot = -1` and zeroes via `tab_set` (`:24418-24436`); async decode routes through `l.vram_tab` (`route_publish` `:28539`), read by the kernel at replay, so no raw `sat()` address is baked; `borrow_end` restores `pv_n` (`:24509`) and marked table entries (`:24716`, `:24736`). Commit `a4afca10b6`. |
| Medium — non-kernel row overclaims T-keying | Rewrote the row: captured copies use fixed bases (Engram `:28296-28300`) and the fill runs copies live (`:26635-26636`), so a replayed copy is idempotent; ring/snapshot copies (`:22102`, `:22111-22122`, `:22475`) are in `chunk_hca`/`layer_chunk`, the Run/prompt path, not `forward_serial`/`run_dev`, so never captured; `graphs_match` skipping non-kernel nodes (`:26302`) kept. Commit `05109d7a67`. |
| Low — test pins only the pool level | Clarified in the "Changed" line: the test pins pool VAs only; table-indirection, bucket-keying and h/h2 rows are code-reading proofs, not test-pinned. Commit `4c273ce3b2`. |
| Cheap nit (found while fixing) — QFN row still said "self-consistent h/h2 drift" | Dropped that wording; the h/h2 pair needs no epoch. Commit `ea2049435f`. |

Verification (CPU only, no GPU used): `cmake --build scratch/build --target ds4_elastic_pool_test -j 6` (no work to do — test unchanged), `./scratch/build/ds4_elastic_pool_test` → `ds4_elastic_pool_test: 124 checks OK`. No HIP/CUDA build: the only files changed are the two `.md` reports, and the named test is CPU-only (`gpu::fake`); `serve/qfn_engine.py` untouched.

GPU tests left to the manager (not run): `SAGUARO_DS4_GRAPHS=1` decode vs `DS4_GRAPHS_MAX_WIN` same-state check, `DS4_GRAPHS_DEBUG=1` + `DS4_ELASTIC_TAKE=1` long decode, `DS4_GRAPHS_FUSE` disarm check.
