# REVIEW-RESULT - p40-sweep-batch

VERDICT: **MERGE**

Read-only review of `git diff aaf9e5805a68cb598fca0620db7a5a79ad56b708..HEAD` (three commits: 5881b2c774 the
patch, b1e37985c1 the test, 70b83bd135 the report; 3 files, +289/-3) against PLAN-p40-sweep-batch.md and
REPORT-p40-sweep-batch.md. No correctness bug, no feature-OFF regression, no generated-file or secret issue.
The findings below are all INFO; nothing blocks the merge.

## What the change is

`tools/card_tests/p40_sweep.sh`'s `wait_summary()` waited only for the engine's `saguaro serve: prompt ...`
summary line. On a `--batch` (parallel > 1) config 1.3.9 serves every request in a batch slot, which never
writes that line, so each request waited out the 1800 s limit (issue #4, comment 1215). The change adds
`match_summary()` next to the `SUMMARY` regex: it tries the `serve:` line first and, when that misses, waits
for the slot's `saguaro batch: slot S's answer done (...)` line and takes that slot's latest
`slot S admitted beside the decoding slots: N prompt tokens (R reused) read in X ms` line before it, returning
the same 8 groups the `serve:` line gave (read tok/s = (N - R) / X). `wait_summary`'s loop now calls
`match_summary` instead of `SUMMARY.search`.

## Verification against the brief's checklist (file:line for each)

1. **Correctness - no bug found.**
   - The port is faithful: the committed region (`tools/card_tests/p40_sweep.sh:1250-1271`) is **byte-identical**
     to the reporter's tested patch (`ref/issue-4-comment-1215.md:62-83`), diffed clean; the `wait_summary` edit
     (`tools/card_tests/p40_sweep.sh:1293,1296`) matches the reporter's hunk exactly.
   - The two batch regexes match the engine's current log shapes: admitted at
     `engines/qfn/src/program/generate.cpp:16483` (`adm_first`), answer-done at
     `engines/qfn/src/program/generate.cpp:16523` (`bdone_say`), serve: summary at
     `engines/qfn/src/program/generate.cpp:29154`. The done-line's `(fin)` group is matched by `\([^)]*\)`;
     every `fin` value (`stop`/`length`/`ram`/`vram`/`nonfinite`/`cancel`, set at generate.cpp:18823 and the
     `slot_end` callers at :18268-19190) contains no `)`, so the match is safe.
   - The read-token accounting is consistent with the serve: path: the batch admitted line's `adm_tokens = n`
     and `adm_reused = j.resume` (generate.cpp:22124-22125, also :22312-22313), so `(tok - reused)` is the fresh
     read count exactly as the serve: path's `read_n = fresh = n - resume` (generate.cpp:28723-28724); the decode
     rate (group 8) is the engine's own figure from the done line, as on the serve: path.
   - The 8 returned groups line up with the downstream reads: `fig["dec_"+c] = float(g[7])` and
     `fig["read_"+read_ctx] = float(g[4])` (`tools/card_tests/p40_sweep.sh:1328,1330`) - g[4] is the read tok/s
     (computed) and g[7] the decode tok/s, in both shapes.
   - The "latest admitted before the done wins" and the `finditer(text, 0, d.start())` bound correctly reject an
     admission after the done and another slot's admission; the sweep's requests are strictly sequential
     (`ask()` blocks, then `wait_summary(off, ...)` with `off = size(elog)` captured before each request -
     `tools/card_tests/p40_sweep.sh:1325-1327,1337-1339`), so each slice carries one request's two lines.
   - The reporter's figures reproduce: 6,595 read in 6,931 ms -> 951.5, and the 29-token warm-up -> 79.7
     (checked by hand and by the unit test).

2. **Feature-OFF behaviour unchanged (byte-identical path).** `match_summary` tries `SUMMARY.search` first and
   returns `m.groups()` on a hit (`tools/card_tests/p40_sweep.sh:1259-1261`), so any config that writes the
   `serve:` line reads exactly as before - including when both shapes are present (the `serve:` line wins in
   either order; `tools/test_p40_sweep_summary.py:125-127`). The batch path is reached only when no `serve:`
   line is present, i.e. only the previously-broken (1800 s timeout) case changes. `wait_summary`'s 0.5 s
   settle, offset handling and stop message are untouched (`tools/card_tests/p40_sweep.sh:1294-1299`).

3. **Locks / threads / stdout interleaving - not applicable, nothing introduced.** `match_summary` is a pure
   function (text in, tuple-or-None out); the diff adds no lock, no thread, no global state. It only reads the
   engine's stderr log (`elog`, the per-run engine stderr - `tools/card_tests/p40_sweep.sh:1187,1402`), the same
   stream the batch lines are written to (`fprintf(stderr, ...)`); no write-side interleaving is added.

4. **Generated file untouched.** `git diff --name-only <base>..HEAD -- serve/` is empty; `serve/qfn_engine.py`
   and `serve/env_switches.py` are not in the diff, so no generator re-run is owed and nothing can be stale.

5. **Tests really exercise the change.** `tools/test_p40_sweep_summary.py` extracts the shipped
   `SUMMARY`/`BATCH_READ`/`BATCH_DONE`/`match_summary` region out of `tools/card_tests/p40_sweep.sh` itself
   (between `SUMMARY = re.compile` and `MODEL = json.load`, both unique anchors - `:30-37`) and execs it, so a
   break in the shipped matcher fails the test rather than passing on a copy. Coverage: the `serve:` shape's 8
   groups (plain, reused, the cancelled "N of M" variant, found among other lines), the batch shape's 8 groups
   (the reporter's production + warm-up figures, a reused read counted once), latest-admitted-before-done,
   admitted-after-done / no-admitted / other-slot's-admitted all -> None, `serve:`-wins precedence, empty/
   non-matching -> None. `EngineFormatTest` (`:135-153`) pins the three line shapes verbatim in
   `engines/qfn/src/program/generate.cpp`, so an engine reword fails here instead of as an on-card 1800 s stall.
   Ran it: **15 tests, OK** (the plan's named module, run once). The extract-and-run approach is the house way -
   `tools/test_p40_sweep_disk.py:35-48` takes the shell functions the same way - and the new test's file mode
   (100644, invoked via `python3 <file>`) matches its siblings.

6. **No paths outside the repo, no secrets.** The test resolves its inputs from `Path(__file__).resolve().parent
   .parent` (`tools/test_p40_sweep_summary.py:25-27`) - repo-relative only. The diff adds no absolute path, no
   credential, no token. `git diff --check` is clean (no whitespace errors).

## Step 3 (the check the plan asked for) - findings accurate, no code change owed

Verified the report's claims against the tree:
- `bench/card-1310/arms.py:379` `REUSED_LINE` matches only the `saguaro serve: prompt ... reused` line - the same
  serve:-only assumption. Not fatal and guarded: the bench measures from the API `timings`
  (`serve/server.py:8612` -> `request_timings` at `:8665`, built from the engine's DONE **or** BDONE -
  `serve/server.py:8471`), and the engine-log reuse assertion degrades to `arms.reused_note()`'s "the '0 reused'
  line was not found - the assertion checked nothing" note with the run kept (`bench/card-1310/run_batch.py:750-757`,
  `bench/card-1310/arms.py:402-411`). On a batch config every rep would carry that note; widening `REUSED_LINE`
  is a reasonable follow-up, and the plan asked to check, not to fix.
- `bench/card-1310/run_batch.py:146` (and card-138's twin at `bench/card-138/run_batch.py:131`) `REQUEST_LINE`
  matches `[saguaro] done:` OR `saguaro serve: prompt ` - safe, because the server prints `[saguaro] done:` for
  every completed request including batch-slot answers (`serve/server.py:8625`).
- `bench/card-138/arms.py` measures from `timings` only (its `:31,:195-210`) - no engine-log summary assumption.
- The same assumption noted out of scope is real: `tools/card_tests/park_beside_stream.py:300` `PROMPT_RX` reads
  the serve: line for the restore check.

## Findings by severity

**Blocking (FIX-FIRST): none.**

**NITs (should fix, non-blocking): none.** The patch is a faithful port of a field-tested change, the serve:
path is kept first, the test runs the shipped code and guards the engine's log shapes, and the report's
citations check out.

**INFO (for the record / the manager):**
1. *Zero-token batch answer has no done line.* `bdone_say` returns early when `sl.produced <= 0`
   (`engines/qfn/src/program/generate.cpp:16522`), so such a request never gets a BATCH_DONE line and
   `wait_summary` stops the run after its 1800 s with its message. This is deliberate and better than reading
   another request's figures; the report documents it and lists it as GPU-owed item 3. No action needed beyond
   the manager's confirmation.
2. *What a "parallel-1" re-run actually logs on 1.3.9.* `engines/qfn/src/program/generate.cpp:6934-6940` says the
   solo decode loop is gone, `--serve` needs `--batch 1` or more (the server passes `--batch 1` by default) and
   "every request decodes in a batch slot". If a `--batch 1` config therefore also logs the batch lines rather
   than the `serve:` summary on 1.3.9, GPU-owed item 2 ("a parallel-1 config re-run ... to confirm the serve:
   path still reads as before") would exercise the batch matcher with a single slot rather than the `serve:`
   path. This does **not** affect the patch's correctness - the `serve:` path is kept first for any engine or
   config that does write the line, and the batch path is what 1.3.9 serve mode produces - but the manager may
   want to note which shape a parallel-1 re-run logs, so the regression check is read against the right path.
3. *Test anchor fragility (minor, fails loudly).* `matcher()` keys on the two anchor strings; if either is
   renamed the test raises `ValueError` rather than passing on stale code, which is the safe direction. The same
   pattern is used by `tools/test_p40_sweep_disk.py`, so it is the house convention, not a new risk.

## GPU owed to the manager (none run in this review)

Confirmed against the report; all are card/engine work and were left untouched here (no CUDA/HIP binary, no
engine, no nvidia-smi load):
1. The end-to-end batch sweep the patch is for (`--only SAGUARO_DENSE_F32=1 --pairs 2` on a parallel-8
   production config, then the 15-pair SIDE_MIXER=2 / FUSE_DECODE=1 / ARGMAX_ROWS_SM61=1 sweep).
2. A parallel-1 config re-run of any arm (see INFO 2 for what it exercises on 1.3.9).
3. A batch-slot answer that ends with zero tokens - confirm the run stops with the `wait_summary` message rather
   than hanging elsewhere.

## Process notes

- Ran only the plan's named test module, once: `python3 tools/test_p40_sweep_summary.py` - 15 tests OK (CPU-only,
  stdlib, no card, no model). `bash -n tools/card_tests/p40_sweep.sh` was already clean per the report; the
  script was not executed (it would start a server on a card).
- No GPU, no engine run, no nvidia-smi load. No sub-agents. Stayed inside the worktree (relative paths only; no
  `cd`, no `git stash`, no path outside it). `scratch/review/` holds only the two throwaway diff-comparison files
  used to confirm the port is byte-identical; nothing under `scratch/` is committed.
- `REVIEW-RESULT.md` is the only file written. It is named by the shared `info/exclude`, so it is committed
  force-added past that ignore - the house way the precedent review (`07d95577e3`) used. No code edited, no other
  file staged or committed (`git add` named-path, never `-A`), no attribution lines.