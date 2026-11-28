# FIX-REPORT - P126a CLI monitor, against REVIEW-RESULT.md

Every FIX-FIRST finding fixed, every nit fixed (all were cheap). One fix per commit; the plan's only module,
`python -m unittest tools.test_monitor`, run after each and green throughout - 29 before, **34 OK** at the end,
no network. `serve/qfn_engine.py` untouched (nothing to re-extract); the diff still adds no behavior to any
existing path - saguaro.sh's new branch fires only when `$1` is exactly `monitor`.

## FIX-FIRST

**1. Entry point uncommitted; report missing.** COMMITTED the worktree's `saguaro.sh` monitor branch
(`3c7752dff`), and fixed its nit in the same commit: the bare `python` fallback is now taken only when it says
Python 3 (`sys.version_info[0] >= 3`), so a Python 2 cannot answer with a SyntaxError instead of the install
hint. `sh -n` clean; `./saguaro.sh monitor --help` runs. REPORT-p126a-cli-monitor.md IS written - but NOT
committed, deliberately: the repo's own `.git/info/exclude` lists `REPORT-*.md` (and this file and
REVIEW-RESULT.md) and the history drops task reports out of git on purpose (81a6d581c "drop task reports"), so
the report lives in the worktree for the manager/reviewer without fighting the hygiene. (FIX-REPORT.md itself is
force-added below because the instructions asked for its commit.)

**2. VRAM bar always empty: gpu_map entries have no `used`.** render_memory computes `used = total - free` when
the entry carries none - `gpu_map.view()` emits total + free and never used (serve/gpu_map.py:141-150), the web's
math too (serve/web/monitor.js) - while a present `used` is still honoured, so the gpu_mem_total/used fallback
card is unchanged. The sample lost the fabricated `"used"` and its `free` became `total - sum(parts)` (2099803776),
what the view itself writes; the test now reads "22.0 / 24.0 GB" from the real shape, and the no-gpu_map flat
fallback is pinned too. Commit `4169d3c38`.

**3. One-GPU box drew `use -%`, empty GPU0 beat "no GPU readings".** render_gpus now builds the card from the
FLAT keys (`gpu_util`/`gpu_power`/`gpu_temp`/`gpu_power_limit`/`gpu_pcie_*` - serve/telemetry.py:1030-1046) when
`gpus` is absent, and only when one of those readings exists, so cpu/ram alone falls to "no GPU readings". The
sample - `gpu_count: 1` with a fabricated `gpus` list, a shape the producer never emits - now carries the real
single-card flat keys (including the pcie ones, which telemetry's flat read does send). Tests: the flat shape,
a pinned no-readings box, and a synthesised 2-card list. Commit `31b944544`.

**4. The live view scrolled and left stale lines.** The redraw separates lines with `\n` but gives the LAST line
`ESC[K` + `ESC[J` and no newline: a frame of exactly the terminal's height no longer scrolls its header into
scrollback (the bottom `\n` was the scroller), and the clear-to-end-of-screen erases what a shorter frame used to
leave - the wrong comment is gone with it. Checked with a fake tty at 4 rows (scratch/check_screen.py): the frame
ends `ESC[K ESC[J` with no trailing newline. Commit `dd1df7713`.

**5. clip() hung on an ESC with no later `m`.** An ESC whose `m` is missing is now an ordinary character (the
`j + 1 = 0` restart is gone); `clip("a\x1b[1", 5)` returns (timeout 5 proves it) and the tests pin it plus the
normal cut. One malformed /metrics string cannot wedge the view. Commit `c337885fb`.

**6. endpoints() disagreed with cycle() with no gate.** endpoints() now asks what cycle() asks: with a probe and
no gate it lists `<root>running` AND the metrics - the web's "no gate: poll as today" (cycle() was right).
Pinned twice: a direct endpoints case and a cycle test that asserts the asked-URL list EQUALS endpoints(). Commit
`2e49cd62c`.

## Nits

- **NO_COLOR** counts only when non-empty (the empty one is ignored); +1 assertion. `73952186f`.
- **charset docstring** (and the module docstring) now say what detection really does: encoding answers
  dots-or-ASCII; blocks/half-block are --charset's rungs. `73952186f`.
- **--once** exits 1 when the server did not answer: cycle() returns a fourth field, why-not or None (the gate's
  "not loaded" counts as an answer), main maps it to the exit code; new Once tests, and `./saguaro.sh monitor
  --once` against a closed port now returns 1. `bbacf5133`.
- **Card title** longer than width - 3 is cut instead of stretching the border; pinned at 40/20/10 columns.
  `246f94cbe`.
- **elapsed_s None** no longer dangles a `" - "` at a chat row's end (pause tag or not); pinned. `246f94cbe`.
- **--url with a query string**: metrics_url() joins /metrics on the PATH and keeps the query
  (`/metrics?token=x`), used by endpoints() and cycle(); the rstrip nonsense `'.../?a=b/metrics'` is gone.
  `2e49cd62c`.
- **Fixture `queued` conversation state** -> `waiting` (RequestStat.view only says reading/waiting/thinking/
  tool/writing/idle; the chats card keeps its own legitimate `queued`); counting unchanged. `9fc6a54c6`.
- **Home path in the fixture** -> `/models/glm-5.3-flash`. `9fc6a54c6`.
- **CHANGELOG/README**: a 1.2.4 (pre) CHANGELOG entry and a README bullet for `./saguaro.sh monitor`.
  `8b43e59d9`.

## Not done, and why

Nothing from the review is left. The one deliberate deviation is finding 1's report commit: REPORT-*.md (and
this file, per `.git/info/exclude`) are repo policy-excluded worktree artifacts - REPORT-p126a-cli-monitor.md
exists and is complete, only uncommitted by design.
