# Fix report - P40a sm_61 twins + P40 sweep (answers `REVIEW-RESULT.md`, plan `PLAN-p40a-switch-twins.md`)

Branch `saguaro/q1-p40a-switch-twins`, fixes on top of the reviewed `7c3175e4f`. Every FIX-FIRST and Medium finding
and every cheap nit is fixed in its own commit (hashes below); what is *not* changed is said so with a reason. All
verification was card-free: `bash -n` and a compile of each embedded python block after every edit, the summary
regex run against the script's own compiled pattern with the plain and the cancelled `N of M read` line shapes, the
llama-swap gate and the resume check run against fake data over http / files, and the plan's one test module -
`ctest --test-dir scratch/build-p40a-sm75 -R '^nv_defaults_test$'` - Passed after the kernel edits, whose changed
translation units rebuilt clean in the sm_75 build (the marker strings are in both `.o` files).
`tools/saguaro/extract_qfn_engine.py` re-run at the end: `serve/qfn_engine.py` unchanged, tree clean - nothing was
hand-edited there, and `engines/qfn/serve/server.py` was not touched.

## FIX-FIRST

**1. `measure()` indexes the summary regex one group too far - the sweep could not finish one run. FIXED
(`37aebb106`).** `tools/card_tests/p40_sweep.sh` now takes `g[7]` for decode tok/s and `g[4]` for the read
(the regex's 8 groups are prompt / reused / read-tokens / read-ms / **read tok/s** / generated / decode-ms /
**decode tok/s**), with a comment naming the shape. Checked against the format string the review cites
(`engines/qfn/src/program/generate.cpp:24842-24847`) and the script's *own compiled regex*: both real line shapes
match and yield 199.8/160.0 read and 16.0/15.2 decode, and a truncated line still refuses. `REPORT-p40a-switch-twins.md`
§3's regex bullet now records that the *indices* were checked against the format string - the original check only ever
verified that the pattern matched, which is exactly what hid this.

## Medium

**2. The production gate is a key-name heuristic in both wrong directions. FIXED (`cff0365f3`).** `busy_check` now
scans **exact** lowercase field names (`ACTIVE` set: `active`, `inflight`/`in_flight`, `processing`, `pending`,
`waiting`, `queued`/`queue`, `current`, the `num_*` spellings, ...) recursively, so a config limit whose key merely
*contains* the word - `max_queue_size`, `max_requests` - no longer reads as work, and a count nested in the row's
`model` descriptor counts (the descriptor is scanned too, and its name still resolves). A row whose shape the script
does not recognise has no recognised count, so it falls to the *loaded* arm, which refuses too: the gate stays
fail-closed whichever way llama-swap's schema turns out, and the header plus the report tell the operator to run
`--check-only` against the live box once before the first window to pin the real `/running` shape (the review's
suggestion - the option already existed). Checked through the script's real `--check-only` path against a fake
`/running` over http, 10 cases: 3 in flight refuses, loaded-idle refuses, loaded-idle + `IDLE_OK=1` passes, empty
passes, nested `model.processing` list refuses, limits-only row is *loaded* (not busy) and `IDLE_OK=1` lets it
through (the case that used to refuse forever), non-JSON refuses, unreachable refuses, `SWAP_URL=` skips loudly.

**3. A twin that took no effect is invisible. FIXED (`0dce4a14b`).** The two silent gates now name themselves once
per process in exactly the `saguaro attn-v3:` / `saguaro q8 sm60:` idiom: `verify_kernels.cu` prints
`saguaro argmax-rows-sm61: greedy row argmax over several blocks (SAGUARO_ARGMAX_ROWS_SM61=1)` when the opt-in fires,
and `native_mmvq.cu`'s `sm61_q8rows1_env()` prints `saguaro q8rows1 sm61: dense Q8_0 GEMVs one row per block
(SAGUARO_SM61_Q8ROWS1=1)` (unchanged `v[0] == '1'` condition; both are function-local `static const bool` + one
whole-line `fprintf`, the thread-safe house pattern). The sweep's `measure()` greps the run's engine log after the
warm-up: an on arm of `SAGUARO_ATTN_V3` / `SAGUARO_ARGMAX_ROWS_SM61` / `SAGUARO_SM61_Q8ROWS1` whose line is missing
**fails the run** with a message naming the causes - a typo'd switch name, or (for Q8ROWS1) an on arm whose Q8_0
matrices all went to the packed `q8_sm60` kernel, which is precisely the no-op the review says must not pose as a
result. `docs/SETTINGS.md` says which line each switch prints; the sweep header and the report §1 steps 2/3 say the
on arm is failed without it. Changed kernels rebuilt in `scratch/build-p40a-sm75` (marker strings present in
`verify_kernels.cu.o` and `native_mmvq.cu.o`), `nv_defaults_test` still Passed.

**4. The sm_61 build did not happen and must stay an open item. KEPT OPEN - no code change to make (`report §3, OQ1`).**
The review verified the excuse (CUDA 13.1 only, `nvcc fatal : Unsupported gpu architecture 'compute_61'`) and asked
that it stay open, not be reworded into closure; the report already states exactly that - §3 "cannot be built on this
box ... the remaining risk is the code generator for `sm_61`, which only a CUDA 12.x box can settle" and OQ1 carries
the full CUDA 12.x command. Nothing was added that could read as "the twins compile for sm_61"; the branch remains
compile-checked for sm_75 (plus the `STRATA_EXPERIMENTAL_SM60` proxy) only, as both documents say.

## Low / nits

**5. `def size(path)` defined twice, name reused as a local. FIXED (`9b45f8688`).** One definition; `wait_summary`'s
local is `sz` and the function is no longer shadowed. Asserted `count == 1`.

**6. Wall estimate hardcoded on 30720. FIXED (`5d069cf3e`).** `RUN_SECONDS` sizes the reads on `MAXCTX`, the largest
context actually listed; `--dry-run` still prints 24.8 h for the default sweep and now prints 18.6 h (not 24.8) for
`CONTEXTS="0 1024"`.

**7. Resume check coupled to `json.dumps` separators. FIXED (`d573133df`).** `already_ran()` parses each
`runs.jsonl` line as JSON (unparseable lines skipped) instead of grepping `"switch": "...", "pair": N`. Checked: a
default-separator line and a compact-separators line both match their run; wrong arm, wrong pair and an absent
switch all say "not run".

**8. Failure text promises kept partials. FIXED (`8b520144a`).** The message now says the truth: the `runs.jsonl`
line is appended only on success, so a finished run is kept and the failed one is simply redone on the next start.

**9. `report()` silent without `$PYTHON`. FIXED (`e2fcce559`).** It probes the interpreter first and prints
"(cannot print the table: '<path>' does not run - the raw lines are in runs.jsonl)" and returns 0, so a FAIL is never
the last word with the table silently unreadable. Checked with `PYTHON=/nonexistent-python`.

**10. 10-minute session sweep could delete the live run's own session dir. FIXED (`dbeffcbf5`).** `run_one` now owns
the session name and passes it to `write_cfg`; the cleanup is `find ... -name 'sessions.*' ! -name <this run's dir>
-mmin +10`. Checked: a 30-minute-old `sessions.*` dir is removed, the live one survives.

**11. Audit item 4 was already env-honoured; twin 1's functional content is the one `fprintf`. NOTED, nothing to
change.** The review agrees the behaviour and the plan's "opt-in env only" are respected, and the report says this
itself (OQ2, step 1's honest note). No code or text change.

**12. The `SM61`-named switches fire for all `major == 6`. NOT CHANGED - manager decision, already asked.** This is
the house pattern (`SAGUARO_ARGMAX_ROWS_SM70` covers every 7.x), it is documented, and the report's OQ3 is exactly
the question ("Narrowing them to `minor == 1` is a two-line change if the manager prefers the name to be literal"),
with the same note in the sweep header. Deciding it unattended would be the wrong direction: the switch is measured
on the P40 and a P100 taking it is fail-safe (both arms of any P100 A/B see the same rule).

## Commits (oldest first)

`37aebb106` fix 1 · `cff0365f3` fix 2 · `0dce4a14b` fix 3 · `9b45f8688` nit 5 · `5d069cf3e` nit 6 ·
`d573133df` nit 7 · `8b520144a` nit 8 · `e2fcce559` nit 9 · `dbeffcbf5` nit 10 · this report.
