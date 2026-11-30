# S6 report: the terminal Monitor's command is `monitor` (alias `stats`); `top` goes

## What changed

The terminal view of the Monitor now answers to `monitor`, alias `stats`, everywhere a user
types it; `top` is refused with a one-line hint (it never shipped in a release, so there is no
alias for it). Behaviour is identical - same fetch, same frame, same options. The Python package
folder stays `tools/saguaro_top` (internal, as the plan allows): no imports, fixtures or test
paths move.

- `saguaro.py`: `top_view`/`--top` became `monitor_view` with `MONITOR_WORDS = ("monitor",
  "stats")`; positional `monitor`/`stats` and flags `--monitor`/`--stats` (at any position)
  dispatch to the view. A `top` positional or a `--top` flag now prints exactly one line to
  stderr ("saguaro.py: \`top\` is now \`monitor\` (alias \`stats\`): ./saguaro.sh monitor
  (docs/MONITOR.md)") and exits 2 - nothing is set up, nothing is started, no frame is printed.
  The module docstring (the `--help` text) lists `./saguaro.sh monitor` and the `stats` alias.
  No argparse collision: `--monitor`/`--stats` are not options of the main parser.
- `saguaro.sh`, `START-SAGUARO.bat`: the header comments say `monitor` (alias `stats`).
- `tools/saguaro_top` (folder name kept): `main.py` usage line and `prog="saguaro-monitor"`;
  `view.py` frame title `saguaro-monitor`; `fetch.py` User-Agent `saguaro-monitor` and its
  docstring; `__init__.py` docstring (it notes the command name vs the internal folder name).
- `docs/MONITOR.md`: title and every usage line say `./saguaro.sh monitor`; the alias is named;
  `monitor --help`; "`monitor` is only a viewer". The `tools/saguaro_top` module path stays.
- `README.md`: only the lines naming the command - the section heading and anchor
  (`saguaro-top` -> `saguaro-monitor`; no inbound links to the old anchor), the body sentence
  (with the alias), and the sample frame's title line, re-padded to the golden's 70-space gap at
  120 columns.
- `CHANGELOG.md` 1.2.5 draft, "Server, Monitor and tools": one new bullet naming
  `./saguaro.sh monitor` (alias `stats`, flags `--monitor`/`--stats`) and recording that the
  development name `top`, never released, goes with no alias and a one-line hint. No other
  CHANGELOG section mentions the command (it was never in a release).
- Tests (`tools/saguaro_top/test_main.py`): EntryPoints rewritten - `monitor` and `stats`
  positional, `--monitor` and `--stats` anywhere, all against the closed port 127.0.0.1:1 with
  `--once` (rc 1, "down", no escapes); `test_top_is_refused_with_a_one_line_hint` checks `top`,
  `top --once` and `--top` give rc 2, empty stdout, and a single stderr line naming both `top`
  and `monitor`; `monitor --help` lists the options; `--help` mentions `./saguaro.sh monitor`.
  The frame-title assertions (`test_main.py` plain loop, `test_view.py` Drops) look for
  `saguaro-monitor`.
- Goldens: all 36 `tools/saguaro_top/goldens/*.txt` re-pinned with
  `SAGUARO_TOP_GOLDENS_UPDATE=1` - the diff is exactly the title line of each frame.

## Files

saguaro.py; saguaro.sh; START-SAGUARO.bat; README.md; docs/MONITOR.md; CHANGELOG.md;
tools/saguaro_top/{main.py, view.py, fetch.py, __init__.py, test_main.py, test_view.py};
tools/saguaro_top/goldens/ (36 files).

## Tests run

- `SAGUARO_TOP_GOLDENS_UPDATE=1 python -m unittest tools.saguaro_top.test_view` (the re-pin,
  via the venv python at /opt/llm/saguaro/.venv/bin/python): 19 tests OK (1 skip: the
  compare-vs-golden test skips while updating).
- `python -m unittest discover -s tools/saguaro_top -t .` (the suite the plan names):
  **81 tests OK** (the `argument --port: invalid int value: 'x'` line on stderr is the
  bad-choices test's expected argparse output). The new dispatch/refusal tests are in that run.
- Manual end-to-end through `./saguaro.sh`: `monitor --once` and `stats --once` against
  127.0.0.1:1 exit 1 with the "down" frame; `top` exits 2 with exactly one stderr line
  (scratch/top_hint.txt); `python saguaro.py top`, `--top`, `monitor --help` behave the same
  directly. (saguaro.sh also prints its pre-existing memlock-limit notice on this box -
  unrelated to this change.)

## Commits (one per step)

1. saguaro.py dispatch + help docstring (e937a2528)
2. saguaro.sh + START-SAGUARO.bat comments (b5cfc3ef5)
3. tools/saguaro_top strings/usage (889c45cdb)
4. README.md + docs/MONITOR.md (dfb7e3419)
5. CHANGELOG 1.2.5 draft bullet (016305f47)
6. tests + re-pinned goldens (4c99c25af)
7. this report

## Open questions

- The README sample frame keeps the old pill/model text around the re-padded title (only the
  title line names the command, and the README is being redesigned on another branch); if the
  redesign refreshes the frame, it should copy the fresh 120x40 plain golden.
- The frame title and User-Agent became `saguaro-monitor`: the plan said the strings/usage
  "say ./saguaro.sh monitor", and a stale `saguaro-top` title would contradict that, so they
  changed and the goldens follow. Nothing parses the old title or User-Agent (grep found no
  consumer).
- `tools/saguaro_top` stays the internal folder name per the plan ("may stay"); a later commit
  can rename it to `tools/saguaro_monitor` if Ken wants the folder to match the command.
