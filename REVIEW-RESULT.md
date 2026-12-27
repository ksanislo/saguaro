# Review — hunt-qfn-143

MERGE-WITH-NITS

Rules checked: D-069, VER-6

Reviewed `git diff f637beddfdba68c354ccfa777e99926f0eb241b4..HEAD` (2 commits:
`c5e479b300` fix + regression test, `64017a11e0` report). No code was edited.
No GPU was used: no CUDA/HIP test binaries, no engine, no `nvidia-smi`.

## Verdict summary

The one proved finding is real and the fix is correct. `Store::fill_views`
(`runtime/conv/src/store.cpp:806`) assumed a parked windowed part's parked
bytes fit the current VRAM region. After a shrink, the fix keeps the last
`tail = min(n, reg.cells)` cells in VRAM and slides the oldest `n - tail`
cells into the kept host tier, advancing `split` (`runtime/conv/src/store.cpp:840-859`),
then `recount`s (`runtime/conv/src/store.cpp:877`). When `tail == n` the copies
are the old ones; the non-kept path is untouched, so feature-off / no-shrink
behaviour is unchanged. `host_reserve` (`runtime/conv/src/store.cpp:357`)
preserves the old `split` cells when it grows, and its `max_cells` cap cannot
truncate here because `split + n` is bounded by the fed count. No lock, thread,
stdout, generated-file (`serve/qfn_engine.py` untouched), secret, or
card-product-name (D-069) change.

## Findings

### Nit 1 — new regression test segfaults instead of failing cleanly on a regression

`runtime/conv/tests/store_test.cpp:426-430`: after a failed `make_resident`,
the test unconditionally calls `bad_cells(*r, 1000)` and reads
`r->views[0]`, but the failure path in `Store::make_resident`
(`runtime/conv/src/store.cpp:1083-1090`) frees the views. Verified: building
the HEAD test against the pre-fix `store.cpp` fails at
`store_test.cpp:426` (`conv: part kv is larger than its region`) and then
segfaults (exit 139). Guard the two checks on `make_resident` succeeding so a
regression reports a clean FAIL.

### Nit 2 — report precision / scope wording

`REPORT-hunt-qfn-143.md:20-35` gives `Store::fill_views` by name but no
`store.cpp` line, and unproven items 1-3 (`REPORT-hunt-qfn-143.md:39-57`)
give files/functions without line numbers or a new-in-1.4.3 / older call.
`REPORT-hunt-qfn-143.md:88-96` lists CUDA objects (`remote_expert_opt.cu`,
etc.) and a HIP deferral for files that are not in the reviewed diff
`f637bed..HEAD` — they belong to the wider `v1.4.2..HEAD` hunt diff. For the
reviewed diff this is harmless, but the report should say so. The reviewed
diff touches only host code (`runtime/conv/src/store.cpp`,
`runtime/conv/tests/store_test.cpp`), so no CUDA build and no HIP
`-fsyntax-only` check applies to it; neither was run.

### Info — unproven items remain open, GPU owed

Per plan, reading-only candidates are a second list, not proved findings:
fence holds dropped on early-return paths (`REPORT-hunt-qfn-143.md:39-47`),
`ReaderFence` thread-exit hazard (`REPORT-hunt-qfn-143.md:48-52`), and
`move_record_window`'s `windowed(i)` (`REPORT-hunt-qfn-143.md:54-57`).
Owed on a card / other hosts, listed not run here: `host_place_test`
`window_cases` (glimmer fixture), full `saguaro-qfn` CUDA/HIP link, Metal
`kv_grow_test`, real-DMA `evict_experts_test` refill behaviour, and proof or
dismissal of unproven items 1-2.

## Verification run by the reviewer (CPU only)

- `store_test` built from HEAD sources: `store_test: ok`.
- HEAD test against pre-fix `store.cpp` (extracted to `scratch/`): FAIL at
  `store_test.cpp:426`, then segfault — confirms the test catches the bug
  (see Nit 1).
- `scratch/probe_window_shrink.cpp` built against HEAD (window 64 -> 8):
  `kept_split=972`, restore ok, `split=992`, `bad=0`.
- CUDA/HIP: not applicable — reviewed diff contains no `.cu`/HIP part
  (host-only `.cpp` files only). No GPU test was run.

## Plan conformance

| Item | Status |
|------|--------|
| PLAN: read `git diff v1.4.2...HEAD` over `engines/qfn/` and `runtime/` and the code around each change | done (REPORT-hunt-qfn-143.md:3-7; reviewed diff `f637bed..HEAD` re-checked) |
| PLAN: look for the listed fault classes (use-after-return, wait without end, lock order, stale slot, early-return clean-up skip, K/V mixing, counter drift) under several chats / cancel / short memory | done (REPORT-hunt-qfn-143.md:9-72: one proved, three unproven, checked-and-sound list) |
| PLAN: a finding counts only with a failing test/script run by the coder; reading alone goes in a second, unproven list | done (proved finding has committed regression test in `c5e479b300`; three unproven items marked as such) |
| PLAN: fix proved findings when small and certain, one commit each with its test; larger ones only described | done (`c5e479b300`: fix + `store_test.cpp` regression test only) |
| PLAN: REPORT worst first, user-visible effect, file:line, how to show it, new in 1.4.3 or older, fixed or open | done, with nits (worst first, user-visible effect, reproduction, new-in-1.4.3 and fixed/open stated for the proved finding; line numbers and new/older calls thinner for the unproven items — Nit 2) |
| PLAN: CPU only, no engine with a real model, no server on a used port | done (REPORT-hunt-qfn-143.md:3-4, 79-87; no GPU run by coder or reviewer) |
| REVIEW-BRIEF: no generated-file change except via source + generator | done (no `serve/qfn_engine.py` change in diff) |
| REVIEW-BRIEF: no paths outside the repo, no secrets, no card-product-name decisions (D-069) | done (diff clean; only a build-env var path in report prose, `REPORT-hunt-qfn-143.md:88`) |
