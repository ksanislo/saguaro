# Review — graphs-ds4-static-142 (re-review after fix)

MERGE-WITH-NITS

## Findings

### Nits

- REPORT-graphs-ds4-static-142.md is 18 lines (17 newline-terminated), not the 20 the plan asks for. Verdict is first and the content is complete; cosmetic only.
- The new test pins the elastic-pool VAs only (`tests/ds4_elastic_pool_test.cpp:378-407`): KV VA across `grow`/`release`/`regrow` and tail VA across `tail_give`/`tail_take_back`. The table-indirection, bucket-keying and h/h2 rows are code-reading proofs, not test-pinned. The report now says so (`REPORT-graphs-ds4-static-142.md:15`, `FIX-REPORT.md`); acceptable under plan item 2's "if one can be written without a card".
- Residual risk admitted in the report stands: an un-`Dyn`'d by-value struct embedding a future moving pointer would pass `graphs_refill` silently (`src/ds4/ds4_model.cu:26244-26253`, debug-only probe `:26254-26280`) and `graphs_audit`'s `Dyn`-only byte check (`:26466`). No such site was found; the manager's GPU debug check below is the guard.

No correctness bugs found. The three FIX-FIRST findings from the first review were re-verified against source, not taken on trust:

- h/h2: `embed` is `src/ds4/ds4_kernels.cu:4438`, called with the current `d.h` at `src/ds4/ds4_model.cu:25913` and `:26958`; `layer()` swaps twice per layer (`:28420`, `:28651`, host-routed `:28781`) and `layer_ernie` twice (`:28253`, `:28262`), so the pair returns to its entry state for any `nl`.
- Prompt/reader lending: `hold_lent` zeroes via `tab_entry` (`:24311`, `slot = -1` at `:24308`); `rd_hold` zeroes via `tab_set` (`:24436`, `slot = -1` at `:24415`); `lend_tail` (`:13451-13478`) only sets `pv_n` over the fixed `d.tail` VA and is taken between prompts; `borrow_end` restores `pv_n` (`:24509`) and marked table entries (`:24716`, `:24736`). Async decode reads `l.vram_tab` (`:28539`).
- Non-kernel row: captured copies use fixed bases (Engram `src/ds4/ds4_model.cu:28294-28300`), the fill runs copies live (`:26635-26636`), ring/snapshot copies are in the prompt path, and `graphs_match` skips non-kernel nodes (`:26302`).
- Elastic: `grow`/`release` map and unmap granules into the fixed `b.va` (`src/ds4/ds4_elastic.hpp:162-224`); `tail_give`/`tail_take_back` remap the same `t.va` (`:323-344`); `el_take`/`el_give_back` go through `tab_entry` with `slot = -1` (`src/ds4/ds4_model.cu:11813-11833`, `:12056-12067`). `el_cover` runs before `graphs_want` (`:25831` vs `:25865`); buckets are keyed on `sq_bound` (`:26606-26609`). QFN reference quoted correctly (`engines/qfn/include/saguaro_qfn/core/host_gate.hpp:24-26`, `:294-296`).

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Prove or refute F2: every pointer a recorded ds4 graph holds, its movers, whether the path drops the recording (file:line table) | done (73f72cab0a, corrected d65472f65a, a4afca10b6, 05109d7a67) — all pointer classes tabulated with file:line; re-verified above |
| 2 | If a path is open: smallest fix + CPU test failing without it. If all closed: no code, comment-free test pinning closed paths | done (44f2c2dd2c) — all paths closed, no production code; two comment-free blocks pinning pool/tail VAs, 124 checks OK |
| 3 | No speed cost in the normal step; REPORT, verdict first | done (73f72cab0a) — no production code changed; verdict first (18 lines, see nit) |

Rules checked: D-069, VER-6 (SPEC-saguaro.md absent from this worktree; checked via REVIEW-BRIEF.md and tools/review_lint.py)

## Verification run by reviewer

- `cmake --build scratch/build --target ds4_elastic_pool_test -j 6` — "no work to do" (binary already built from HEAD; test file unchanged since 44f2c2dd2c, later commits are reports only); `./scratch/build/ds4_elastic_pool_test` → `ds4_elastic_pool_test: 124 checks OK`.
- No CUDA/HIP build or HIP syntax check applies: the only code changed is `tests/ds4_elastic_pool_test.cpp`, a CPU-only `gpu::fake` test with no HIP part and no production CUDA/HIP file touched; `serve/qfn_engine.py` untouched. Feature-OFF paths unchanged (no production code). No paths outside the repo, no secrets, no card-product-name decisions (D-069).
- GPU tests left to the manager (not run, no GPU used): `SAGUARO_DS4_GRAPHS=1` decode vs `DS4_GRAPHS_MAX_WIN` same-state check, `DS4_GRAPHS_DEBUG=1` + `DS4_ELASTIC_TAKE=1` long decode, `DS4_GRAPHS_FUSE` disarm check — confirm bit-identical logits.
