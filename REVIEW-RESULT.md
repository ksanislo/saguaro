# Review: issue-52-tools-142 (re-review after FIX-FIRST)

MERGE-WITH-NITS

Diff reviewed: `9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (e44c2eb, ef45bc6, b6591ec, f7afacb, cd063ad, ddd49da, c30a2a2, b0ab59c). Previous FIX-FIRST findings all addressed; see below.

## Findings

### Low / nit

- `serve/qfn_engine.py:3505-3508` — the restored refusal for a short or unknown-flag `BRA` returns only `{"start": False, "why": ...}`; the pre-extraction code also scanned `f[4:]` for `kept=` / `more=1` / `*mib=` on any non-`"1"` flag. Unreachable from the real engine (it emits only `BRA <slot> 0|1 ...`, where flag `0` still goes through `parse_bra_line` at `serve/qfn_engine.py:3512-3520` and keeps those fields), so this is not a behaviour change in practice. No fix required.

No other findings. No HIGH/MEDIUM issues.

## Prior FIX-FIRST findings — verified fixed

- **Greedy `BT` token index** — `tools/qfn/kl.py:379-380` now reads `l.split()[2]` (`BT <slot> <token>`). New fake-engine case `KlGreedyRun` (`tools/test_speed_kl_fake_engine.py:132-153`) runs `kl.cmd_run --greedy 3 --greedy-only` and asserts `tokens == [100, 101, 102]`; the fake now streams `BT` before `BDONE` (`tools/test_speed_kl_fake_engine.py:53-58`). Passes.
- **Malformed `BRA` refusal** — `serve/qfn_engine.py:3505-3508` refuses short / unknown-flag `BRA` again instead of heartbeating; unparsable-slot `BRA` still heartbeats (`serve/qfn_engine.py:3509-3511`). Pinned by `AdmissionMalformedBra` (`serve/test_qfn_batch_stats.py:210-249`, 4 tests). Passes.
- **`prompt_tok_s` from BRA** — `tools/qfn/speed.py:210` now uses `bra["prompt"] - bra["reused"]`, not `len(ids)`; the fake reports `prompt = len(ids) + 2` (`tools/test_speed_kl_fake_engine.py:52`) and the test asserts `prompt_tokens == 6` and `prompt_tok_s == 40.0` (`tools/test_speed_kl_fake_engine.py:105-107`). Passes.
- **Malformed `BDONE` surfaced** — `tools/qfn/speed.py:192-194,204-205` records `bdone_malformed` in the run record while still ending the ask with no decode figures; pinned by `test_a_malformed_bdone_is_surfaced_in_the_run_record` (`tools/test_speed_kl_fake_engine.py:116-123`). Passes.

## Checks done

- **Correctness / feature-off**: the `parse_done_line` / `parse_bdone_line` / `parse_bra_line` extraction is field-for-field identical for well-formed lines; `_parse_done` (`serve/qfn_engine.py:1945-1949`) raises `ValueError` instead of `IndexError` on a short `DONE`; `_apply_bdone` (`serve/qfn_engine.py:2442-2455`) preserves the admission's `generated` when `BDONE`'s produced field is not a digit string. `kl.py`'s scored-prompt `GEN 1` + `DONE` path (`tools/qfn/kl.py:335-336`) is untouched; only the greedy loop switched to `BGEN` / `BRA` / `BT` / `BDONE` with `BRA <slot> 0` failing the prompt (`tools/qfn/kl.py:373-376`). `speed.py` drops the old `DONE` tier fields (`ram_blobs` / `file_blobs` / `file_mb`) that `BDONE` does not carry; the printout now uses the drive-read figure (`tools/qfn/speed.py:231-235`). No locks, threads, or stdout interleaving are touched (the existing reader threads are unchanged).
- **Generated file**: `serve/qfn_engine.py` edited directly, as instructed (its generator is gone since 12-05).
- **Other `tools/qfn/` tools**: grep confirms `bf16_ref.py`, `decode_branches.py`, `make_kl_depths.py`, `quant_census.py` have no `Popen`, `--serve`, or `GEN`/`DONE` handling — no change needed.
- **CUDA / HIP**: none apply — the diff is Python and Markdown only, no `.cu` / `.hip` / `.cpp` changed. No GPU was used (no engine, no CUDA/HIP test binaries, no `nvidia-smi` load; `speed.py`'s VRAM probe is mocked in tests).
- **D-069 / secrets / paths**: no decision by card product name (the tests' `sm_61` at `tools/test_speed_kl_fake_engine.py:88,176` is a `record-card` class tag, not a gating decision); no secrets; no paths outside the repo in the diff.
- **Tests run**, one module at a time, CPU / fake-engine only, under `/opt/llm/saguaro/.venv/bin/python`:
  - `tools.test_speed_kl_fake_engine` — 6 tests, OK
  - `tools.test_kl_compare` — 6 tests, OK
  - `tools.test_setting_measurements` — 21 tests, OK
  - `tools.test_kl_settings_file` — 18 tests, OK
  - `serve.test_qfn_batch_stats` — 13 tests, OK

## Plan conformance

| # | Required item | Status |
|---|---|---|
| 1 | Fix `kl.py compare --record` and `speed.py`, following the engine's current protocol, shared parser not a second one | done (e44c2eb) — `ref_res` rename + `a.ref` at `tools/qfn/kl.py:629`; `parse_done_line` / `parse_bra_line` / `parse_bdone_line` shared from `serve/qfn_engine.py:947-1041` |
| 2 | Look for the same faults in the other tools of `tools/qfn/` | done (e44c2eb) — re-verified by grep: none starts the engine |
| 3 | Tests with a fake engine: sweep gives figures, `--record` writes a row, a run without figures says why; `compare --record` writes a row with the folder's name | done (ef45bc6, cd063ad, c30a2a2) — 6 tests in `tools/test_speed_kl_fake_engine.py`, all passing, plus the greedy `BT` case added after the first review |
| 4 | Commit message ends with `Reported-by: Bg983HjPD992 (#52)` | done — all 8 commits in the range carry it as the last line |
| — | Finish with `REPORT-issue-52-tools-142.md` | done (b6591ec); fixes documented in `FIX-REPORT.md` (b0ab59c) |

No required item is missing or deferred. Real-engine (GPU) checking is deferred to the manager as the plan requires CPU only; that deferral is not a missing plan item.

## Left to the manager (GPU, not run here)

- `tools/qfn/speed.py` sweep against the real engine (`--batch 1` / `BGEN` / `BRA` / `BDONE` figures and `--record`).
- `tools/qfn/kl.py run --greedy` against the real engine (`meta.json` `greedy` tokens from `BT` lines).

Rules checked: none touched (no `plans/arch-next/SPEC-saguaro.md` in this worktree; the diff touches no SPEC rule)
