# Fix report: issue-52-tools-142 (review FIX-FIRST)

Each fix was committed separately, each commit ending with
`Reported-by: Bg983HjPD992 (#52)`. No GPU was used: no CUDA/HIP test
binaries, no engine, no `nvidia-smi` load. The diff is Python only
(`tools/qfn/kl.py`, `tools/qfn/speed.py`, `serve/qfn_engine.py`, and
tests), so no CUDA or HIP check applies.

## Findings

### High — `tools/qfn/kl.py:380`: greedy `BT` read the slot, not the token

Fixed (`cd063ad`). `l.split()[1]` became `l.split()[2]` (`BT <slot>
<token>`, as `serve/qfn_engine.py:2511` and the fake already emit), so
`meta.json`'s `greedy` entries record tokens instead of `0` for every
entry. Added the missing fake-engine case: `KlGreedyRun` in
`tools/test_speed_kl_fake_engine.py` runs `kl.cmd_run --greedy 3
--greedy-only` against the fake and asserts `tokens == [100, 101, 102]`.
The fake now streams `BT` before `BDONE`, as the engine does (previously
`BDONE` came first, so a greedy loop would have stopped before any `BT`).

### Low — `serve/qfn_engine.py`: malformed `BRA` waited instead of refusing

Fixed (`ddd49da`). `parse_bra_line` still returns `None` for a short
`BRA` or a flag other than `0`/`1` (the shared parser's contract), but
`_admission_wait` now returns `{"start": False, "why": ...}` in exactly
those cases, as the inlined code did for any `f[2:3] != ["1"]`. A `BRA`
whose slot alone does not parse still yields a heartbeat and waits,
which is the new parser's stricter case and was not part of the
behaviour change. Pinned by `AdmissionMalformedBra` in
`serve/test_qfn_batch_stats.py` (short line, unknown flag, `0` flag,
unparsable slot).

### Low — `tools/qfn/speed.py:206`: `prompt_tok_s` from `len(ids)`, not `BRA`

Fixed (`c30a2a2`). `prompt_tok_s` now uses `bra["prompt"] - bra["reused"]`
(the parser-measured count stored as `prompt_tokens`), not
`len(ids) - bra["reused"]`. The fake engine now reports `prompt` two
over `len(ids)`, so the test pins the distinction (`prompt_tok_s` 40.0,
`prompt` 4, `prompt_tokens` 6).

### Low — `tools/qfn/speed.py:190-193`: malformed `BDONE` left no trace

Fixed (`c30a2a2`). A `BDONE` that `parse_bdone_line` rejects still ends
the ask with `done`/`te` set (unchanged degradation: no decode figures,
sweep prints `None`, `--record` refuses on a no-figure run), but the run
record now carries `bdone_malformed` with the offending line. Pinned by
`test_a_malformed_bdone_is_surfaced_in_the_run_record` (decode figures
absent, `BRA` prompt figures still land).

## Tests run (one at a time, CPU / fake-engine only)

`/opt/llm/saguaro/.venv/bin/python -m unittest <module>`:

- `tools.test_speed_kl_fake_engine` — 6 OK (was 4; +greedy, +malformed BDONE)
- `tools.test_kl_compare` — 6 OK
- `tools.test_setting_measurements` — 21 OK
- `tools.test_kl_settings_file` — 18 OK
- `serve.test_qfn_batch_stats` — 13 OK (was 9; +malformed BRA)

## Left to the manager (GPU, not run here)

- `tools/qfn/speed.py` sweep against the real engine (`--batch 1` /
  `BGEN` / `BRA` / `BDONE` figures and `--record`).
- `tools/qfn/kl.py run --greedy` against the real engine (`meta.json`
  `greedy` tokens from `BT` lines).
- Real-engine coverage of the `BRA` refusal paths restored in
  `_admission_wait` (malformed `BRA` is unreachable from the real
  engine, which only emits `BRA <slot> 0|1 ...`).
