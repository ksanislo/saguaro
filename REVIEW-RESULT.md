# Review: issue-52-tools-142

FIX-FIRST

Diff reviewed: `9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (e44c2eb, ef45bc6, b6591ec).

## Findings

### High

- `tools/qfn/kl.py:380` — the greedy `BGEN` loop reads the token as `int(l.split()[1])`
  from a `BT` line. The real format is `BT <slot> <token>`: `serve/qfn_engine.py:2511`
  reads `line.split()[2]`, and `serve/test_qfn_batch_stats.py:56,61` emit
  `BT {slot} {token}`. The old `GEN`/`T` format was `T <token>`, so `[1]` was right
  before and is wrong now: every greedy answer records the slot number (0) as every
  token, corrupting `meta.json`'s `greedy` entries. Fix: `l.split()[2]`.
  The new fake-engine test (`tools/test_speed_kl_fake_engine.py`) never exercises
  `kl.py run --greedy`, which is how this slipped through; add a fake-engine case
  for it (the fake already emits `BT 0 <token>`, so the bug would show).

### Low / nits

- `serve/qfn_engine.py:3501-3506` — the extracted `parse_bra_line` returns `None`
  for a `BRA` line with fewer than 3 fields or a flag other than `0`/`1`, so
  `_admission_wait` yields `None` and keeps waiting where the old code returned a
  refusal for any `f[2:3] != ["1"]`. The engine only emits `BRA <slot> 0|1 ...`,
  so this is unreachable in practice, but it is a behaviour change in the driver.
- `tools/qfn/speed.py:206` — `prompt_tok_s` is computed from `len(ids)` while
  `bra["prompt"]` is stored alongside it; they are equal in the fake and, per the
  driver's `prompt_tokens` booking (`serve/qfn_engine.py:3521`), presumably in the
  engine too, but the stored field is the one the parser actually measured.
- `tools/qfn/speed.py:190-193` — a malformed `BDONE` (`parse_bdone_line` returns
  `None`) still ends the ask with `done`/`te` set but no figures; the sweep then
  prints `None` and `--record` refuses with its no-figure message, which is
  acceptable degradation, but the malformed line is not surfaced in the run record.

## Checks done

- Feature-off behaviour: the `parse_done_line`/`parse_bdone_line`/`parse_bra_line`
  extraction is field-for-field identical to the inlined code for well-formed
  lines (`serve/test_qfn_batch_stats.py` passes, including the malformed-tail
  case). `_parse_done` now raises `ValueError` instead of `IndexError` on a short
  `DONE`; both callers (`serve/qfn_engine.py:2328,2437`) let either propagate.
  No locks, threads, or stdout interleaving are touched. `serve/qfn_engine.py` was
  edited directly, as instructed (its generator is gone).
- Audit of `tools/qfn/` confirmed: only `kl.py` and `speed.py` start the engine
  (`Popen` / `--serve`); `bf16_ref.py`, `decode_branches.py`, `make_kl_depths.py`,
  `quant_census.py` have neither fault.
- No CUDA/HIP check applies: the diff is Python and Markdown only, no `.cu`/`.hip`/`.cpp`
  changed. No GPU was used.
- No paths outside the repo, no secrets, no card-product-name decisions (D-069
  clean; the tests' `sm_61` is an architecture tag, not a product name).
- Tests run one at a time, CPU/fake-engine only, under
  `/opt/llm/saguaro/.venv/bin/python`: `tools.test_speed_kl_fake_engine` 4 OK,
  `tools.test_kl_compare` 6 OK, `tools.test_setting_measurements` 21 OK,
  `tools.test_kl_settings_file` 18 OK, `serve.test_qfn_batch_stats` 9 OK.
  (Under bare `python3`, `test_kl_settings_file` errors on missing `jinja2`/`regex`
  — pre-existing environment, not this branch.)

## Plan conformance

| # | Required item | Status |
|---|---|---|
| 1 | Fix `kl.py compare --record` and `speed.py`, following the engine's current protocol, shared parser not a second one | done (e44c2eb) — with the FIX-FIRST defect at `tools/qfn/kl.py:380` above |
| 2 | Look for the same faults in the other tools of `tools/qfn/` | done (e44c2eb) — verified by grep: none starts the engine |
| 3 | Tests with a fake engine: sweep gives figures, `--record` writes a row, no-figures run says why, `compare --record` writes a row with the folder's name | done (ef45bc6) — all four cases present and passing |
| 4 | Commit message ends with `Reported-by: Bg983HjPD992 (#52)` | done — all three commits carry it as the last line |
| — | Finish with `REPORT-issue-52-tools-142.md` | done (b6591ec) |

Real-engine (GPU) checking of `speed.py` / `kl.py --greedy` is left to the manager
as the plan requires CPU only; that deferral is not a missing plan item.

Rules checked: none touched (no `plans/arch-next/SPEC-saguaro.md` in this worktree; the diff touches no SPEC rule)
