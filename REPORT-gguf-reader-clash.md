# REPORT - gguf-reader-clash

Date: 2026-12-06 · Branch: `saguaro/q1-gguf-reader-clash` (base `0c4602e87`) · Role: coder, unattended, CPU only

## What was wrong

Two Python modules shared the name `gguf_reader`:

- `tools/gguf_reader.py` - the setup's reader; `GGUFFile._parse` sets `self.header_end` (tools/gguf_reader.py:109).
- `engines/qfn/tools/gguf_reader.py` - QFN's reader (added trellis types 143-146); no `header_end`.

In a full `python -m unittest discover -s tools -p "test_*.py"` run, `tools/qwen4/test_restore_check.py` imports
`restore_check`, which imports `detok` (tools/qwen4/restore_check.py:59); `tools/qwen4/detok.py` puts
`engines/qfn/tools` first on `sys.path` and imports `gguf_reader`, so the QFN module became the cached
`sys.modules["gguf_reader"]` for the rest of the process. `saguaro.incomplete()`'s deferred
`from gguf_reader import GGUFFile` then got the QFN class, and the two `test_maya_models.WholeShards` tests died
with `AttributeError: 'GGUFFile' object has no attribute 'header_end'` - while the class passed alone. Production
was never affected (setup runs QFN's pack tools as subprocesses).

Baseline confirmed it (scratch/baseline-tools.log): `Ran 2332 tests in 601.1s - FAILED (failures=1, errors=2,
skipped=32)`; the 2 errors were exactly those WholeShards tests. (The 1 failure,
`test_setup_dash.IdleScreen.test_ready_and_quiet_slows_the_timers_and_lays_out_rarely`, `0.05 != 0.25`, is a
load-timing flake unrelated to this - it did not recur in any later run.)

## What changed (commit `e0d4240e6`)

QFN's module renamed with `git mv` (100% similarity, history kept) and every importer updated:

| File | Change |
|---|---|
| `engines/qfn/tools/gguf_reader.py` → `engines/qfn/tools/qfn_gguf_reader.py` | rename, content untouched |
| `engines/qfn/tools/iq_pack.py` | `import qfn_gguf_reader as G` |
| `engines/qfn/tools/strata_tokenizer.py` | two `from qfn_gguf_reader import GGUFFile` (from_gguf, the chat-template export) |
| `engines/qfn/tools/gguf_writer.py` | the import, plus the three docstring/comment references to the reader's name |
| `tools/qwen4/detok.py` | `from qfn_gguf_reader import GGUFFile` (its `sys.path` insert stays - it is how the module is found) |
| `tools/qfn/quant_census.py` | `import qfn_gguf_reader as G` |
| `tools/qwen4/test_qwen4_tools.py` | the by-file-location loader now targets `qfn_gguf_reader.py`; it still loads by location (not via `sys.path`) so `engines/qfn/tools` never joins the suite's path - its other modules (`iq_pack.py`, `strata_tokenizer.py`) would shadow the tools' ones |
| `saguaro.py` | `QFN_PACK_TOOLS` entry → `engines/qfn/tools/qfn_gguf_reader.py` |

Deliberately untouched (they resolve the tools' reader, correctly): `setup.py:758` and `saguaro.py`'s own
`import gguf_reader as GR` + deferred imports (both put `tools/` on the path), `serve/models.py:296`,
`tools/iq_pack.py`, `tools/gguf_writer.py`, `tools/strata_tokenizer.py`, `tools/canonical_xcheck.py`,
`tools/strata_pack.py`, `tools/pack_layer.py`, `tools/ds4/*`, `tools/glm_synth_gguf.py`, `tools/ik2*`,
`tools/ik2/quant_finish.py`. The C++ `gguf_reader.cpp/.hpp` (`src/artifact`, `engines/qfn/src/artifact`, the
`gguf_reader_test` ctest targets) are a different thing entirely - untouched. No workflow, script, config or doc
referenced the QFN module's path (the only hits were the C++ CMake targets and this plan's own text).

Knock-on effect, by design: `QFN_PACK_TOOLS`'s source hash changes with the rename, so existing QFN packs are
invalidated and the next setup run repacks them (`saguaro.py:13888` compares `S.source_hash(QFN_PACK_TOOLS)`).
That is the hash's intended behaviour when pack tools change.

No CHANGELOG entry: the change is test-suite infrastructure with no production or user-visible effect.

## Tests run and results

Every run: `/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=` (empty), CPU only; logs under `scratch/`
(gitignored). No GPU code was built or run.

1. **Baseline full tools suite** (pre-fix, `discover -s tools`): `Ran 2332 tests in 601.1s - FAILED
   (failures=1, errors=2, skipped=32)`. Errors: `test_maya_models.WholeShards.test_a_cut_header_or_data_is_short`
   and `test_a_metadata_shard_without_padding_is_whole`, both `'GGUFFile' object has no attribute 'header_end'` -
   the clash. Log: `scratch/baseline-tools.log`.
2. **Smoke** `scratch/smoke_reader_rename.py`: SMOKE PASS - the renamed reader imports with trellis types
   143-146 intact; a Q2_0 write→read round trip through it; the tools' reader still has `header_end`; and with
   `engines/qfn/tools` first on `sys.path` both modules coexist under distinct names (the clash scenario).
3. **Full tools suite** (post-fix): `Ran 2332 tests in 491.7s - OK (skipped=32)` - **zero errors, zero
   failures**. The skip count is unchanged from the baseline, so the two WholeShards tests ran and passed rather
   than skipping; the `test_setup_dash` flake did not recur. Log: `scratch/postfix-tools.log`.
4. **Full serve suite** (post-fix, `discover -s serve -t .`), run twice: `Ran 1701 tests in 609.3s - FAILED
   (errors=2, skipped=19)` and `Ran 1701 tests in 595.0s - FAILED (errors=2, skipped=19)`. The same two tests
   both times: `serve.test_load_crash.RealCrash.test_a_direct_start_stands_with_the_crash_page` and
   `serve.test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config`, both
   `subprocess.TimeoutExpired` on the final `p.wait(15)` after SIGINT - the mock-engine server did not exit
   within 15 s. Logs: `scratch/postfix-serve.log`, `scratch/postfix-serve2.log`.
5. **Attribution of those two errors** (they are NOT from this commit):
   - The failing path imports nothing this commit touched: the wrapper runs `serve/server.py --engine mock` with
     `MockEngine` monkeypatched; server.py's top-level imports (`serve.*`, `config_names`, `maya_quants`,
     `saguaro_version`) include none of the eight changed files, and no GGUF is ever read on the mock path.
   - Alone on the **base** tree (`scratch/base`, `git archive 0c4602e87`): `serve.test_load_crash` - `Ran 18
     tests - OK` (4.2 s) (`scratch/base-load_crash.log`).
   - Alone on the **fixed** tree: `serve.test_load_crash` - `Ran 18 tests - OK` (4.1 s)
     (`scratch/fixed-load_crash.log`); `serve.test_starting` - `Ran 24 tests - OK` (25.7 s)
     (`scratch/fixed-starting.log`).
   - Full serve suite on the **base** tree: `Ran 1701 tests in 577.8s - FAILED (errors=2, skipped=19)` - the
     **same two tests, same `p.wait(15)` TimeoutExpired traceback** (`scratch/base-serve.log`).
6. **Verdict: the two serve errors are pre-existing on this host, not from this commit.** They reproduce on the
   base tree (`0c4602e87`, before the rename) in full-suite mode, and both modules pass alone on both trees.
   The failure needs the whole serve suite in one process - cross-test interference (the Real* tests share the
   `NOTE`/`SWITCH` state files under ROOT and spawn real server children), aggravated by this host's load (the
   machine was moved/reloaded twice during this session). Nothing in the commit is on the failing code path.

## Open questions

1. **Full-suite-only serve errors - pre-existing, proven.** The base tree (`0c4602e87`) fails the full serve
   suite with the same two `RealCrash`/`RealStart` SIGINT-shutdown timeouts; both modules pass alone on both
   trees. Worth a separate ticket: the SIGINT shutdown path of `serve/server.py` under suite load, and the
   Real* tests' isolation (shared `NOTE`/`SWITCH` state files under ROOT, real server children, a hard 15 s
   `p.wait`). This host was moved/reloaded twice during this session, so load likely aggravates it.
2. **Pre-existing `gguf_writer` self-check bug (out of scope, present at HEAD in both copies).**
   `engines/qfn/tools/gguf_writer.py` (and the byte-identical `tools/gguf_writer.py`) `_selfcheck` calls
   `add_q2_0(name, A, 64)` - an int where the signature wants `shape: list[int]` - so
   `python engines/qfn/tools/gguf_writer.py` dies with `TypeError: 'int' object is not subscriptable`. Verified
   pre-existing (`git show` of the parent commit, `scratch/gguf_writer_orig.py`); the rename is not implicated
   (the smoke test round-trips the writer through the renamed reader with the correct shape). Worth a separate
   one-line fix.
3. **The two `gguf_writer.py` copies diverged.** They were byte-identical before this change; now they differ in
   the import line and three comment references. No test enforces their sync - a future edit to one may need to
   mirror the other.
4. **`test_setup_dash.IdleScreen` timing flake** (`drain_every 0.05 != 0.25`): seen in the baseline, absent in
   every post-fix run - load-dependent; keep an eye on it in CI.

## GPU tests left to the manager

Nothing here touched a GPU: every run above had `CUDA_VISIBLE_DEVICES=` empty, and no engine or CUDA/HIP binary
was built or run. GPU-dependent checks inside the two suites self-skip (tools: 32 skips, same as baseline;
serve: 19). Left to the manager:

- **End-to-end QFN pack path on a GPU box**: pack a real QFN GGUF with `engines/qfn/tools/iq_pack.py` (post-
  rename) and serve it with the `saguaro-qfn` engine - this exercises the renamed reader through setup's
  subprocess path, and the `QFN_PACK_TOOLS` hash change forces a repack anyway.
- **HIP GPU checks on real AMD cards**: `tools/test_maya_hip.py`, `tools/test_hip_compat.py` (they self-skip
  here).
- **C++ artifact tests** (`gguf_reader_test`, `strata-gguf` via ctest at both CMake roots): untouched by this
  Python-only rename; not built or run here.