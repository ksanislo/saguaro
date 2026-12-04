# REVIEW-RESULT - X14b: DS4 read grouping - prove when it runs

Reviewed `git diff 7a115676f76195874678b4617d622873d169137c..HEAD` against `PLAN-x14b-ds4-readgroup-info.md`
and `REPORT-x14b-ds4-readgroup-info.md`. Read-only: no code edited, nothing committed (per brief).

## Verdict: MERGE-WITH-NITS

The round is exactly what the plan asked: one plain first-read INFO line (on / off + first reason), a docs
answer to "which path/card layout can engage / can the 4-card pipeline use it", and `FUTURE-IMPROVEMENTS.md`
with the 12-03 numbers. It adds **no execution-logic change** - the diff to `ds4_model.cu` is two hunks
(the stale `Chunk` layout comment ~`src/ds4/ds4_model.cu:909`, and `rg_note` + the first-reason notes inside
`lm_begin` `src/ds4/ds4_model.cu:21861-22006`); the grouping engine itself (`run_dev_layers`, `read_group_next`,
`it_lc`) is untouched, so the read/compute path is unchanged. No correctness bugs found. Findings are nits.

## Correctness bugs
None. `lm_begin`'s decisions are preserved predicate-for-predicate and in order:
- The original combined guard `devs.size()!=1 || run.T.size()<2 || (env && atoi==0)` is split into three
  returns at `src/ds4/ds4_model.cu:21885`, `:21892`, `:21898` (same priority, all `return false`).
- `!c.flow` still first after the device/chunk/env checks: `:21904-21905`.
- `need == 0 || (nk - lm_passes)*file_b <= moved` split into `:21937` and `:21943` - identical predicate,
  identical order, and the gate test still reads `(double)(nk - (int)lm_passes) * file_b <= moved`.
- The two allocation-failure exits (`:21969`, `:21976-21984`) free `st_p` in the same order, then note then
  return - no new/removed allocation, no leak introduced.
- Format specifiers all match types (`%zu`↔`devs.size()` `:21888`; `%d`↔`nk/rg_g/(int)lm_passes/live_chunks`
  - `live_chunks` is `int` `:21930`; `%.1f`↔doubles). `<atomic>`/`<cstdio>` included (`:69`,`:74`); `snprintf`
  / `%zu` are established patterns in the file.

## Feature OFF = unchanged path (byte-identical)
The data path is byte-identical: `lm_begin` returns the same value and sets the same `Chunk` fields under the
same conditions; the grouped execution is not touched. The ONLY new observable when OFF is one stderr INFO
line, which is the plan's requested feature ("on / off and the first reason"), not an unintended change. The
verbose group line stays gated on `rg && o.verbose` (`src/ds4/ds4_model.cu:22004-22006`), unchanged.

## Locks / threads / stdout interleaving
- `rg_note` (`src/ds4/ds4_model.cu:21868-21872`) acquires **no** lock - no nested acquire of any non-reentrant
  lock, so no deadlock risk regardless of what lock the read (`:23080`) holds.
- Once-per-process gate is `static std::atomic<bool>` with `exchange` - exactly one thread prints (the
  exchange is atomic irrespective of memory order; no data is published, so `relaxed` is sufficient). It is a
  function-local static → one line per **process**, not per `Impl`.
- Writes go to **stderr** (`"saguaro ds4: %s\n"`), never stdout, so the token/answer stream on stdout is not
  corrupted; the single-line form matches the 322-line house pattern in this file (e.g. `:3450`, `:4602`).

## Generated file (`serve/qfn_engine.py`)
Correctly untouched. It is generated only from `engines/qfn/serve/server.py` (`tools/saguaro/extract_qfn_engine.py:9,44`),
not from any `.cu`; the diff is DS4-only, so no regeneration is owed and none was faked. Confirmed `serve/qfn_engine.py`
is not in `git diff --name-only`.

## Tests
Ran the plan's CPU modules, one at a time, both fresh:
- `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror tests/ds4_read_group_test.cpp` + run → **PASS**. It covers
  `read_group_parse/active/count/passes` (`tests/ds4_read_group_test.cpp:41-63,139-142`) - i.e. the exact pure
  functions that produce every number in the new messages (group counts, layer passes, the on/off branch).
- `/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py` → **5 OK**.

## Findings (all low / nits)
1. **Low - no committed test exercises the new `.cu` reporting code.** `rg_note`, the once-gate, and the message
   formatting live only in `ds4_model.cu` (needs a CUDA/HIP toolchain; none present - `nvcc`/`hipcc` absent), so
   they are covered only by `scratch/probe_rg_note.cpp`, which is (correctly) scratch-only and not committed. The
   seam test underpins the *values*, not the printing. Acceptable under the "no GPUs / CPU tests" constraint, but
   the once-per-process gate and the wording are verified only by the probe + the manager's GPU re-trial.
2. **Low - one line per process can hide the eligible case.** If a process's first read is multi-card or one-chunk,
   every later single-card eligible read is silent (`once.exchange` at `src/ds4/ds4_model.cu:21870`). This matches
   the plan's literal "at the first read," and the report already lists it as an open question, but a mixed-process
   re-trial could still miss the case it is meant to prove. Manager's call (per-read or per-reason would fix it).
3. **Low - `msg[280]` truncation on an absurd env value.** `sw` prints the raw `SAGUARO_DS4_READ_GROUP` string via
   `%s` (`src/ds4/ds4_model.cu:21883-21884`); an unexpectedly long value consumes the buffer and drops the reason
   text. `snprintf` bounds it (no overflow, null-terminated), so this is cosmetic; a numeric switch makes it
   practically unreachable.
4. **Info - dangling doc reference (pre-existing, not introduced here).** The CHANGELOG 1.2.9 bullet cites
   `ref/DESIGN-ds4-read-group-20261203.md` (`CHANGELOG.md:50`), which does not exist in the tree; it was already
   dangling at the base commit and this round only appended sentences after it. The report flags it as a manager's
   call (force-add or repoint). `FUTURE-IMPROVEMENTS.md` is correctly present and its numbers match the plan/CHANGELOG.

## Scope / hygiene checks
- No secrets; no out-of-repo file paths in code. The only `/opt/...` string is the sanctioned venv interpreter in
  `REPORT-...md:148` (a documented command), not a path the code reads.
- No GPU touched: only the two named CPU modules were run; the `.cu` was not compiled (no CUDA/HIP toolchain).

## Hand to the manager (GPU / build - never run here)
- Build `saguaro-ds4` for sm_75 / sm_61 / gfx1201 (the edited `ds4_model.cu` was never compiled here).
- Re-run the 12-03 32K trials with the new line in view: 4x T4 must print `off: this read runs the multi-card
  pipeline (4 devices) ...`; the RX 9070 XT must print its actual case.
- Single-GPU, hold host RAM back so the all-chunks pass fails; `SAGUARO_DS4_READ_GROUP=2/4` + `DS4_FLOW_STATS=1` +
  `--dump-logits`: grouped logits bit-identical to the OFF layer-major run; `lm_state` held ~`g/nk`.
- KL/quality vs the all-FP16 reference: expect zero drift (the ON order is a permutation).
