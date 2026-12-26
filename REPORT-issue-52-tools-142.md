# REPORT-issue-52-tools-142 - the measuring tools: kl.py compare --record, speed.py

Base: saguaro/q1-int-141l. CPU only: no card run, no engine build, no GPU test. ref/RULES.md followed.

## What was wrong and what changed

1. `tools/qfn/kl.py` `compare --record` (reported by Bg983HjPD992, #52):
   `cmd_compare` rebound `ref` from the folder name to the loaded results dict, so
   `record_measurement(a, ref, allres)` got a dict where it expects a path and
   `pathlib.Path(ref).name` raised TypeError. The loaded results are now `ref_res`;
   `--record` passes `a.ref` (the folder). The greedy answers also sent `GEN N`,
   which the engine refuses since the solo loop went: they now send `BGEN` and read
   `BRA` / `BT` / `BDONE` (a `BRA <slot> 0` admission refusal fails the prompt, as
   an `ERR` did). The scored prompts' `GEN 1` + `DONE` path is unchanged.

2. `tools/qfn/speed.py`:
   - `engine_cmd` now starts with `--batch 1` (a `--serve` without `--batch` is
     refused); a config's own `--batch` is dropped so the pin is the only one.
   - `ask` sends `BGEN`, not `GEN` (which with N > 1 is refused, so every depth
     reported `None` and `--record` found nothing). The prompt read comes from
     `BRA` (fresh tokens over `read_ms`; `wait_ms` is queueing, not reading) and
     the decode from `BDONE` (its `ms` is the decode from seating, after the read,
     so decode tok/s is `produced / ms`). `BDONE` carries no file-tier fields, so
     `ram_blobs` / `file_blobs` / `file_mb` are no longer read from it; the sweep
     printout shows the drive-read figure instead.
   - The line parsing is shared, not a second parser: `serve/qfn_engine.py` gained
     module-level `parse_done_line`, `parse_bdone_line` and `parse_bra_line`, and
     `_parse_done`, `_apply_bdone` and `_admission_wait`'s `BRA` branch now use
     them. `speed.py` imports the BRA/BDONE parsers from the driver.

3. Other tools of `tools/qfn/` (`bf16_ref.py`, `decode_branches.py`,
   `make_kl_depths.py`, `quant_census.py`): none starts the engine (no `Popen`,
   no `--serve`, no `GEN`/`DONE` handling), so none has either fault. No change.

## Tests (CPU, fake engine only)

New: `tools/test_speed_kl_fake_engine.py` (4 tests) - a fake engine that refuses
`GEN`, answers `BGEN` with `BPLACE`/`BQ`/`BRA`/`BT`/`BDONE`: the sweep gives
prompt/decode figures and `--record` writes a row; a sweep whose lines carry no
figures says why (`--record: ... holds no run with a tok/s figure`); `engine_cmd`
pins one `--batch 1`; `compare --record` writes a row whose source and note name
the reference folder.

Run, one module at a time, all passing:

- `python -m unittest tools.test_speed_kl_fake_engine` - 4 tests, OK
- `python -m unittest tools.test_kl_compare` - 6 tests, OK
- `python -m unittest tools.test_setting_measurements` - 21 tests, OK
- `python -m unittest tools.test_kl_settings_file` - 18 tests, OK
- `python -m unittest serve.test_qfn_batch_stats` - 9 tests, OK (pins the
  driver's `_parse_done` / `_apply_bdone` behaviour after the parser extraction)

No HIP part was touched (Python only), so no HIP syntax check applies.

## Open questions / left for the manager (GPU)

- No real-engine run was made (CPU only): a `speed.py` sweep and a `kl.py run`
  with `--greedy` against a real `saguaro-qfn` on a card still need checking,
  in particular that a real engine's `BRA`/`BDONE` lines carry the fields the
  parsers expect and that the `BGEN` greedy answers land in `meta.json` the way
  the `GEN` ones did.
- `speed.py` still probes `nvidia-smi` / `rocm-smi` for VRAM figures; on a box
  with no such tool it degrades to `nan` (pre-existing behaviour, unchanged).
