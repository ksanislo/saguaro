# Code review round 2 - P40a sm_61 twins + P40 sweep (`git diff 7ff578d52..HEAD` @ 7bc87dd63)

MERGE-WITH-NITS

Re-reviewed the whole diff (17 commits, 12 files) after the round-1 fixes, plus `FIX-REPORT.md`.
Run here, one at a time: `ninja -C scratch/build-p40a-sm75 nv_defaults_test` (no work to do - the build matches
HEAD) + `ctest --test-dir scratch/build-p40a-sm75 -R '^nv_defaults_test$'` (Passed), the plan's own
`bash -n tools/card_tests/p40_sweep.sh` (clean), its `--dry-run` (14 + NOISE, 150 runs, 24.8 h - as reported) and
`SWAP_URL= --check-only` (loud skip note), `tools/saguaro/extract_qfn_engine.py` re-run (`serve/qfn_engine.py`
byte-identical, tree stayed clean), the sweep's summary regex with its real indices against both
`generate.cpp:24841-24847` line shapes (8 groups; `g[4]`=read, `g[7]`=decode; truncated refused), busy_check's
embedded python against six `/running` bodies, and `strings` on the two rebuilt `.o` files (both marker lines
present). No servers, no GPU.

## Round-1 findings: all closed, each re-verified here

1 (blocker) `g[7]`/`g[4]` - correct now, checked against the format string and the compiled regex, both shapes and
the truncated one. 2 - the ACTIVE set really ignores `max_queue_size`-style limits and reads nested counters
(behaviour-checked here). 3 - both new prints exist (`verify_kernels.cu:1001`, `native_mmvq.cu:1284-1289`, marker
strings in both `.o`), and `measure()` fails an on arm whose log lacks the line (`p40_sweep.sh:475-483`).
4 kept open honestly. Nits 5-10: one `def size` (count 1), `MAXCTX` (dry-run prints 24.8 h, would print less for
smaller `CONTEXTS`), `already_ran` parses lines, failure text tells the truth, `report()` probes `$PYTHON`, the
live session dir is excluded from the 10-min cleanup (`p40_sweep.sh:551`). 11/12 stand as the report's open
questions.

## Medium

1. **The production gate passes a JSON answer that is not llama-swap's shape** - `tools/card_tests/p40_sweep.sh:236`
   (`rows = d.get("running") if isinstance(d, dict) else d`): a dict without a `running` list - `{}`,
   `{"success": false, "error": ...}`, anything answering 200 JSON at a wrong `SWAP_URL` - yields `rows = None`,
   the loop sees no rows and prints "llama-swap: nothing serving on the card"; reproduced here. Repaired
   (`FIX-REPORT.md:30-32`) fail-closed at the ROW level, but the document level now fail-OPENs in exactly the case
   the repo's own dashboard knows can happen - `serve/web/server.js:192` treats "no `running` array" as "not
   llama-swap's answer", and there the safe direction was poll-on; here the safe direction is refuse. The sweep's
   own header (`p40_sweep.sh:52-53`) and report (`REPORT-p40a-switch-twins.md:69-71`) promise refusal on an
   unreadable production state, and the header actively invites pointing `SWAP_URL` somewhere else. Fix is one
   line: refuse unless `rows` is a list (a top-level list must stay accepted - the script's own fake `/running`
   answers one).

## Nits

2. `report()` reads `runs.jsonl` with `json.loads(l)` and no guard (`p40_sweep.sh:165`), while `already_ran` skips
   unparseable lines (`:147-151`): a torn last line (killed mid-write) resumes fine but crashes the final table /
   `--report-only` with a traceback. Same tolerance in both readers.
3. `REPORT-p40a-switch-twins.md:52` still says the sweep is "new, 532 lines" - it is 580 since the fix commits.
4. `docs/SETTINGS.md:2173` "`0` keeps the default kernel": true for this table's Pascal readers, but on Turing with
   `SAGUARO_SM75_PERF=1` the default IS the v3 kernel and `SAGUARO_ATTN_V3=0` turns it off
   (`qsa_decode_attn.cu:449`) - behaviour unchanged, wording only.

## Checked and clean

* **OFF path byte-identical** (the plan's hard rule). Unset env: `attn_v3_on` falls to the untouched
  `sm75_default` test and the new `fprintf` sits inside `env == 1` only (`qsa_decode_attn.cu:442-460`);
  `argmax_rows_wanted`'s `major == 6` returns false exactly as the old `return major == 8` fallthrough
  (`verify_kernels.cu:995-1006`); `dev_class`'s condition is unchanged unless `SAGUARO_SM61_Q8ROWS1=1`, and
  `sm61_q8rows1_env()` prints only when set (`native_mmvq.cu:1283-1307`); `nv_default_env(6, 1)` returned empty
  before and does now, its branch sits AFTER `mj == 6 && mn == 0` so the P100 table cannot be shadowed, and the
  re-labelled start-up line (`nv_defaults.cpp:89-95`) is inside `!set.empty()` - unreachable for 6.1 while the
  table is empty, and prints the identical strings for 8.6 / 7.5 / 6.0.
* **ON claims hold structurally.** `arg_take`'s total order (value, lower index on ties - `verify_kernels.cu:803-805`)
  makes the multi-block pick equal the one-block scan, and `arg_scratch_` is carved unconditionally
  (`verify.cpp:975`, `mtp.cpp:485`); `attn_v3_on()` is consulted before the pre75 fork (`qsa_decode_attn.cu:1027`,
  `:1219`) and `attn_chunk_q8_v3_kernel` is compiled on every CUDA build (`#if !defined(__HIPCC__)`, symbol
  present in the sm_75 `.o`); the rows1 mapping keeps each row's own reduction and its `q8_sm60` overlap is
  recorded in code, docs and the sweep header.
* **No locks, threads or interleaving added**: no mutex anywhere in the diff; every new line is one whole-line
  `fprintf(stderr, ...)` behind a function-local `static const bool` (magic statics - initialised once, threads
  block), the existing `saguaro q8 sm60:` idiom (`native_mmvq.cu:1955-1961`).
* **Generated-file rule.** Neither `engines/qfn/serve/server.py` nor `serve/qfn_engine.py` is in the diff, and the
  generator re-run reproduced `serve/qfn_engine.py` byte for byte.
* **The named test exercises the change and passes**: `nv_defaults_test.cpp:34-49` asserts the 6.1 key is empty
  unset/`=0`/`=1`, that `SAGUARO_SM61_DEFAULTS=0` leaves sm_60's table alone, and that 6.0 keeps its members;
  rebuilt at HEAD, ctest Passed.
* **Sweep vs plan**: 5 rotated on/off pairs + noise arm, decode at 0/8K/30K and the 8K read from the engine's own
  summary line (offset-matched per request, per-run engine log), greedy identity gate with `parity`/`KL` labels,
  the table (switch, delta %, noise, identical), resume via parsed `runs.jsonl`, test copy of the config on port
  8091 with own session dirs and logs, `api_key` dropped (`:403`), `SAGUARO_SM61_DEFAULTS=0` forced unless
  `TABLE=1`, one-card-P40-only guard with the nvidia-smi index valid because the server pins
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` (`engines/qfn/serve/server.py:4408-4409`), the busy gate before the sweep and
  before every run, writes confined to gitignored `scratch/`, house style matching `lost_read.sh`/`health.sh`.
* No secrets, no paths outside the repo; one commit per plan step, no trailers in any of the 17.

## For the manager

Unchanged open items, all agreed already: the CUDA 12.x sm_61 build (OQ1 - the only compile-verification gap; the
twins are host-side gates over pre-existing SIMT kernels, but the code generator for `compute_61` stays unproven),
the `SM61_*` names covering all `major == 6` (OQ3), adding `SAGUARO_Q8_SM60=0` to the first window so the Q8ROWS1
row measures something (OQ5), the loaded-model refusal default (OQ6). None blocks merging an OFF-by-default branch;
finding 1 above is the one thing worth fixing before the sweep actually runs on Paul's box.
