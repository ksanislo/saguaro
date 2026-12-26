# Review: copies-figures-141

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff b79ab97ab7af1d6955b4faf93d4d09ba06f0af6e..HEAD` (4 commits, 7 files).
Rules checked: OBS-3, D-041, D-069 (SPEC file not present in this worktree; checked via the citations in the changed code and a diff grep for product names/secrets/absolute paths — none found).

## Plan conformance

| Item | Status | Evidence |
|---|---|---|
| 1. `saguaro_mem_bytes`, memory section and `over_allocated`: sum in totals, each copy by itself where a Copies card exists; Prometheus copy label, old series stays the total | done (2015ab271b) | `serve/host_copies.py:504-524` sums ledgers/flags/shortfalls in `HostCopies.info`; `serve/host_copies.py:839-847` per-copy `mem`/`over_allocated` in `copies_view`; `serve/mem_ledger.py:61-87` labelled `prom_rows` + `sum_tables`/`format_report`; `serve/server.py:6882-6920` labelled mem/over-allocation/shortfall series; `serve/web/monitor.js:1267-1280` Memory/Over-allocated columns. `/metrics` `mem` follows via `serve/metrics.py:618` and the spread at `serve/metrics.py:594`. |
| 2. `waiting` per copy on the Monitor Copies card and in Prometheus | done (cef92e452c) | `serve/server.py:6865` `saguaro_copy_waiting`; `serve/web/monitor.js:1267-1277` Waiting column using the pre-existing `copies_view["waiting"]` (`serve/host_copies.py:842`). |
| 5. Server without `copies` shows/exports exactly as before | done (a54c85d514) | `serve/test_mem_ledger.py` `MetricsSection.test_without_copies_it_shows_and_exports_exactly_as_before` and `CopiesPrometheus.test_one_copy_exports_no_copy_labelled_series`; single-copy `HostCopies.info` branch untouched (`serve/host_copies.py:510`). |
| 6. Report `REPORT-copies-figures-141.md` | done (83bdd3b) | Per-point cause/fix/test plus suites run with counts; card run explicitly left to the manager, as the plan requires ("Coder job, no card run"). |

Plan text numbers only items 1, 2, 5, 6; no items 3/4 exist to be missing. No required item is missing or deferred by the coder.

## Verification run by the reviewer (CPU only, one at a time)

- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_mem_ledger` — 30 tests, OK.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_host_copies` — 56 tests, OK (13 skipped: toy-engine builds absent).
- `node --check serve/web/monitor.js` — OK.
- No CUDA/HIP: the change is Python and JavaScript only (`serve/host_copies.py`, `serve/mem_ledger.py`, `serve/server.py`, `serve/web/monitor.js`, tests, report); `serve/qfn_engine.py` untouched (0 diff lines). No GPU tests run, per instructions.
- GPU/card tests left to the manager (as in the coder's report): two-copy server with ledger-reporting engines — confirm `/metrics` `mem` is the sum, the Copies card shows each copy's Memory/Over-allocated/Waiting, and Prometheus carries both the unlabelled totals and the copy-labelled series.

## Findings

### Nits

- `serve/server.py:6882-6886` — the copy-labelled `saguaro_mem_bytes` block is gated on the unlabelled `mem_rows` being non-empty. Correct for `HostCopies` (its summed `info` is non-empty whenever any copy reports), but a future engine exposing `copies_view` without a summed `info["mem"]` would silently lose the per-copy series. Not a bug in this change.
- `REPORT-copies-figures-141.md:20` — says `waiting` was on `/health` and `/metrics`; in fact it rode `copies_view` into `/metrics` (`serve/metrics.py:626`) and the API surface at `serve/server.py:10505`; `Service.health` (`serve/server.py:11819`) has no copies block. Report wording only; behaviour unchanged.
- `serve/test_host_copies.py` `FiguresTest.test_the_copies_card_*` assert on source text (header/`r.mem` needles) rather than rendered output. Adequate as a regression guard for this JS, but it cannot catch a broken `fmt(...)` expression at runtime; the `node --check` pass is the only syntax cover.
- `serve/host_copies.py:514-516` — `pin_failed` is now OR-ed across copies (unlabelled Prometheus series only). Sensible and consistent with `over_allocated`, but the plan named only `over_allocated`; there is no per-copy `pin_failed` series. No action required.

### Checked, no findings

- Correctness of the sums: `sum_tables`/`format_report` round-trip (tested), shortfall summation filters non-numeric/bool values, `over_allocated`/`pin_failed` set to `1` when any copy is truthy; copies with no engine (`{}`) and copies with no `mem` table contribute nothing rather than breaking the total.
- Feature OFF unchanged: single-copy and no-`copies` engines take the untouched branches; the new Prometheus series are all gated on `len(view) > 1` / `len(infos) > 1`.
- Locks/threads/stdout: no locks, threads, or print paths touched; `prometheus()` reads `copies_view()` twice (pre-existing pattern, second call at `serve/server.py:6883` overwrites the first binding harmlessly).
- Generated file: `serve/qfn_engine.py` not touched; no generator involved.
- D-069: no decision by card product name anywhere in the diff; device/owner sums are by ledger word only.
- No paths outside the repo and no secrets in the diff.

## Open question from the coder (not a plan item)

`serve/server.py:6569-6601` `_context_unbacked` still reads `context_ram`/`slot_memory` from the first copy via `HostCopies.info`. The plan named only `mem`, `saguaro_mem_bytes` and `over_allocated`, so leaving it is conforming; manager may want a follow-up if a per-copy unbacked figure is wanted.
