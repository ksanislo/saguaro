# copies-figures-141 - report

## 1. Memory and over_allocated: totals, each copy by itself

- Cause: `HostCopies.info` (`serve/host_copies.py`) returned the first running copy's engine facts
  untouched, so `/metrics`' `mem` section, Prometheus `saguaro_mem_bytes` and the
  `over_allocated`/`pin_failed`/shortfall facts (via `/health` and Prometheus) showed that copy only.
- Fix: `HostCopies.info` now sums the copies' ledger tables (`serve/mem_ledger.py` `sum_tables` +
  `format_report`, re-carried as one `mem=` value), takes `over_allocated`/`pin_failed` from any copy,
  and sums `overallocation_short_*_bytes` per line. `copies_view` rows carry each copy's own parsed
  `mem` and `over_allocated`. Prometheus keeps the unlabelled `saguaro_mem_bytes` and shortfall
  series as the totals (`serve/mem_ledger.py` `prom_rows(..., copy=)`) and adds copy-labelled series
  per copy when there is more than one; `saguaro_overallocated{copy=}` likewise. The Monitor Copies
  card (`serve/web/monitor.js`) shows Memory (MiB, all owners/devices) and Over-allocated per row.
- Test: `serve.test_mem_ledger` (`CopyTotals`, `CopiesPrometheus`), `serve.test_host_copies.FiguresTest`
  (aggregation, per-copy view, one-copy facts untouched, card source). Fails without the change:
  no `mem`/`over_allocated` in `copies_view`, no summed `info["mem"]`, no copy-labelled series.

## 2. Waiting per copy

- Cause: `copies_view` already carried `waiting` (so `/health` and `/metrics`), but the Monitor
  Copies card and Prometheus had no per-copy waiting.
- Fix: `saguaro_copy_waiting{copy}` gauge in `serve/server.py` `prometheus()` and a Waiting column
  (`r.waiting`) on the Monitor Copies card.
- Test: `CopiesPrometheus.test_prometheus_carries_waiting_per_copy`,
  `FiguresTest.test_the_copies_card_shows_waiting_per_copy`.

## 5. No `copies`: unchanged

- `MetricsSection.test_without_copies_it_shows_and_exports_exactly_as_before`: no `copies` key, no
  `saguaro_copy_*`, no copy-labelled mem/over-allocation series; `mem` and totals as reported.

## Suites run (CPU only, one at a time)

- `python -m unittest serve.test_mem_ledger` - 30 tests, OK.
- `python -m unittest serve.test_host_copies` - 56 tests, OK (13 skipped: toy-engine builds absent).
- `node --check serve/web/monitor.js` - OK.

No GPU/HIP/CUDA: the change is Python and JavaScript only, so no HIP syntax check or CUDA build applies.
Card run still needed (manager): a two-copy server with ledger-reporting engines - confirm `/metrics`
`mem` is the sum, the Copies card shows each copy's Memory/Over-allocated/Waiting, and Prometheus
carries both the unlabelled totals and the copy-labelled series.

## Open questions

- `_context_unbacked` (`serve/server.py`) still reads `context_ram`/`slot_memory` from the first copy's
  facts via `HostCopies.info`; the plan named `mem`, `saguaro_mem_bytes` and `over_allocated` only, so
  it was left as is - say the word and it sums the same way.
