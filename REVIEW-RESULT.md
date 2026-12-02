# REVIEW-RESULT - I3: Inkling 2 Mini multi read keep (Saguaro 1.2.7)

**MERGE-WITH-NITS**

Reviewed `git diff 1c2f0fed6d551df419d155dff0fe841f80e4a78b..HEAD` (6 commits, 9 files) against
`PLAN-i3-ik2-multi-keep.md` and `REPORT-i3-ik2-multi-keep.md`. No correctness bugs found; the four
items below are nits/observations. All tests named by the plan were re-run here on CPU and are green.

## Findings (by severity)

### LOW - `SAGUARO_IK2_KEEP_READ=0` does not restore the pre-change wire byte-for-byte
The PP lines print `new_read=` / `read_ms=` **unconditionally** on all three serve printfs
(`src/ik2/ik2_main.cu:14456` multi, `:14867` solo layer-major, `:14891` solo chunk), so with the
switch off the keep and the READY word go away (correct) but the PP tail fields stay. This is
intended - the plan demands the fields as a separate item ("S"), and the DS4 siblings print them
ungated too (`src/ds4/ds4_main.cpp:1792,1904`); an old server reads the positional fields exactly as
before because the pair rides after them. Strictly, though, the switch gates only the §4-"M" feature,
not the §4-"S" one. REPORT open question 2 covers the solo/multi split of the gate but not this.
No change requested.

### LOW - the new multi READY line is not driven through the parser with ik2's own exe name
`serve/test_priority.py:1554-1555` pins the new format strings in source text, and
`serve/test_priority.py:1575` drives `stop multi=4 keepread` (ds4 name) through the parser - but no
test feeds the exact new ik2 shape `stop pause multi=N keepread` to `StrataEngine`; the ik2 multi
start at `serve/test_priority.py:1603` still uses the no-word line (pinning the pause-rule fallback,
which is good). Parsing is word-based and identical (`serve/server.py:1739-1740`), so behavior is
equivalent; the gap is one line of test, not a bug.

### LOW - cancelled multi DONE reports the admission reuse, not the kept position (already known)
`done_line` prints `r.cached` - the reuse the request got at admission (`src/ik2/ik2_main.cu:14215-14222`) -
so a STOPped read that kept `p0` says `0` reused in its cancel DONE where DS4 says the keep. This is
REPORT open question 1, deliberately left at IK2's solo-consistent shape; the driver's continuation
line reads the **resumed** read's reuse field (present in both PP shapes: solo `f[5]`
`serve/server.py:2412-2414`, multi `f[6]` `serve/server.py:2665-2667`), which the keep makes correct.
Consistent, documented; parity would want DS4's figure someday.

### LOW - the STOP keep rides the shared `snaps` ring (pre-existing G9 exposure, unchanged shape)
The keep's `snap_copy` at `src/ik2/ik2_main.cu:14415-14419` writes the same ring as finished reads, so
a busy engine can recycle a kept cut's snapshot; a resumed read then continues from the slot's kept
rows and re-reads from the deepest surviving snapshot at or before the cut (`admit()`
`src/ik2/ik2_main.cu:14255-14275`). Exactly the PAUSE keep's exposure since G9; the STOP merely joins
it. REPORT open question 4 says so. Acceptable.

## What I verified (file:line where useful)

- **Keep mechanism (the core change)** - `src/ik2/ik2_main.cu:14410` `it->p0 > 0 && (it->pause ||
  keep_read)` arms the PAUSE's untouched keep body for a plain STOP: hist/sig truncated to `p0`
  (`:14411-14413`), `S.last.clear()` for the unfinished read (`:14414`), snapshot at `p0`
  (`:14415-14419`). `done_line` releases the slot (`busy=false`, `:14220`) so the kept slot is
  admitted-to again; `admit()` (`:14237-14251`) matches the re-sent prompt against the kept
  hist/sig and **cannot match past `p0`** (sig is resized to `p0`, so the `0 == rq.sig[p0]` test
  stops the walk there) and, with `L == S.hist.size()` and a partial read, correctly skips the
  snapshot-rewind branch (`:14255`). A *different* prompt landing on the kept slot gets `L <
  hist.size()` and the normal snapshot/slot_reset handling (`:14255-14275`). `p0 >= cached` always
  (`r.cached = r.p0 = L` at `:14276`), so `new_read` (`%zu`) never underflows; solo `p0`/`L` are
  `size_t` and the read starts at `L` (`:14782,14849,14875`).
- **Feature OFF** - switch off: READY renders `multi=%d` + `""` = byte-identical to the old line; the
  keep branch degrades exactly to the pre-change code (STOP -> `slot_reset`, `:14427`; PAUSE keeps,
  keep-line text still says "paused", `:14423-14426`). Solo paths untouched by the switch (only call
  sites: `:13992` READY-multi, `:14165` loop). PP-field caveat is nit 1.
- **READY word / driver** - generic word parse (`serve/server.py:1723-1740`): `keepread` in `f[2:]`
  sets `keeps_stopped_read` (`:1740-1741`); the post-loop ik2 rule gates on `not self.multi`
  (`serve/server.py:1784`) so only solo takes the wordless rule; multi keeps the pause-rule flag
  (`:1727`) as before - and since the pre-change multi line already said `pause`, the pre-change flag
  was already True there: the engine change makes the flag true for user-cancel STOPs too, it does
  not change the driver. `serve/server.py` diff is **comments only** (both hunks `#` lines), and it
  still parses.
- **PP fields / interleaving** - field layout matches both driver paths: solo `_pp_read_fields(f[5:])`
  (`serve/server.py:2421`), rid-tagged multi `f[7:]` (`serve/server.py:2673`); `PP <rid>` lines still
  pass the `isdigit` gates. Engine keeps/PP lines are single `printf`/`fprintf` calls with `\n`,
  flushed by the loop's existing `fflush(stdout)` (`src/ik2/ik2_main.cu:14523,14526`); the watchdog's
  one-line stdout writer and the stdin reader thread are untouched. **No locks added anywhere**; the
  function-local `static const` of `keep_read_on()` (`:10547-10551`) initializes on the main serve
  loop; the reader thread's `cancel`/`pause` flag pattern is pre-existing and unchanged.
- **Generated file** - `serve/qfn_engine.py` is not in the diff, its source `engines/qfn/serve/server.py`
  is not in the diff, and a generator re-run redirected into `scratch/` reproduces it byte-identically
  (153 definitions) - in sync.
- **ref report** - `ref/REPORT-a2-parity-127.md` is byte-identical to `ea56ad97d:REPORT-a2-parity-127.md`
  (re-extraction claim true; the file lived at the repo root there).
- **Docs** - `docs/INKLING2.md:164-168` now matches the engine's actual words
  (`READY <ctx> stop pause multi=N keepread`, switch semantics as coded). CHANGELOG's two 1.2.7-draft
  entries match the diff.
- **Tests really exercise it** - the format strings are pinned as source text (`serve/test_priority.py`
  new block incl. the gate string `keep_read_on() ? " keepread" : ""`), the word path is driven
  (`serve/test_priority.py:1565-1584`), and both PP field paths are driven end-to-end through the real
  `StrataEngine` parser in `serve/test_server.py` `MayaOwnReadFields` (canned lines carry the exact
  field layout; fallback without fields still pinned). Runtime figures are inherently card-only.
- **Paths/secrets** - no absolute repo-external paths or secrets in added code. The only external-path
  mentions are prose in the reports (where the historical a1/a2 worktrees live - documentation, never
  touched). The card test writes only under `scratch/ik2-multi-keep/`; `bash -n` clean.

## Tests I ran (CPU only, one module at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest`)

`serve.test_priority` 101 OK - `serve.test_server` 216 OK - `serve.test_new_engines_ui` OK -
`serve.test_lost_read` 3 OK - `serve.test_multi` OK - `serve.test_fair` 14 OK - `tools.test_changed`
11 OK - `tools.test_setup_ik2` 58 OK - `tools.test_docs_new_engines` 7 OK - `tests/ik2_cpu_test.cpp`
built g++: all passed - `tests/ik2_tier_test.cpp` ok - `tests/ik2_plan_test.cpp` ok. Matches the
REPORT's table exactly. Nothing GPU was built or run here (no nvcc/hipcc in this container; the `.cu`
is not compiled anywhere yet).

## Left to the manager (GPU - not runnable here)

1. Compile `saguaro-ik2` (CUDA and HIP) - first compile of this change.
2. `scratch/card-test-ik2-multi-keep.sh` (BIN=, MODEL=, resident-path card, `--parallel`): READY
   `keepread`, STOP-mid-read keep line, resumed reused >= cut-chunk, `new_read=`/`read_ms=` figures,
   and the `SAGUARO_IK2_KEEP_READ=0` phase.
3. Serve-level check: low multi-ik2 read cut -> "the low prompt read continued: N of M" with N the
   resumed PP reuse (not 0); Monitor read-rate row takes the engine's field pair.
4. `scratch/card-test-lost-read.sh` if the P124b shape is wanted here too; a T1 (`tools/ci/check.sh`)
   run on the ik2 multi config; the untouched §4 1M-class bench row.
