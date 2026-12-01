# Review - u85 intake (upstream Maya v1.1.85+v1.1.86 + dev 6118d904e) at `ba853ebe5`

FIX-FIRST

One blocker: the merge changed Inkling 2's `INFO` line and left the test that pins it, so CI's very first
engine-facing step fails at HEAD (finding 1). Findings 2-4 are half-ported merges that should ride the same
round; the rest are nits. Everything else I checked holds - what I checked and how, in "Holds" at the end.

## Blocker

1. **CI red: the merged `INFO` line breaks a pin the run never touched** -
   `src/ik2/ik2_main.cu:13838-13839` took upstream's line ending `path=%s starts=1 think=1\n`
   (v1.1.86:11864); dev's ended `path=%s\n` (scratch/dev_ik2_main.cu:11094).
   `serve/test_new_engines_ui.py:492` - unchanged by this merge, in the class `Page` (only skipped without
   node, which the runner has) - asserts `'"drafting=%s experts=%d parallel=%d watchdog_s=%d path=%s\n"'`
   is in the file. It is not (`str.count` → 0), so `.github/workflows/tests.yml:59-70` ("Server tests",
   `unittest discover -s serve`) fails on this branch. Nothing else in the tree reads `starts=`/`think=`
   (`grep` over `serve/`), so either end the line as dev had it, or take upstream's line and update the pin -
   and say which in the report. The plan's five modules do not include `test_new_engines_ui`, which is why the
   green run in REPORT-u85-merge.md:168-181 / FIX-REPORT.md:246-253 could not see it. The same discovery also
   runs `serve/test_inkling2_{nothink,frontend}.py` (disclosed as unrun) and CI's tools step
   (`tests.yml:71-72`, `discover -s tools`) runs `tools/test_bench.py` and the new `tools/test_inkling2v_patch.py`
   - none of them run here or by the coder; `tools/test_inkling2v_patch.py` is safe to import here (stdlib-only
   imports at `:6-13`, the mtmd half `skipUnless` at `:70` and `third_party/llama.cpp` is absent in this
   worktree; and the llama.cpp pin is the same commit on both sides: `setup.py:28` = v1.1.86 `setup.py:29`).

## High

2. **The streaming half of the Inkling tool-call work did not come in, but its docstring, its fields, its
   report line and its absence from the tests all did** -
   upstream v1.1.86 streams an Inkling tool call as it is written: `_text`'s call mode returns `self._stream()`
   (scratch/up186_frontend.py:1487-1493), `_mark` arms it with `_reset_stream()` at `<|content_invoke_tool_json|>`
   (:1541), `finish` ends an announced call through `_end_call` (:1547-1565). Our merged
   `serve/frontend.py` has none of that: `_text`'s call mode still `return ""` (:1299-1301), `_mark` never
   re-arms (:1347-1349), `finish` emits the whole call through `_call()` (:1354-1375). Left behind: upstream's
   class docstring promising "the call streams as it is written (`_stream`) ... a client sees a long file being
   written instead of a reasoning that seems to have stalled" (:1235-1238) and the dead scan state it needs
   (`streamed_calls` :1259, `_reset_stream` :1271-1276 - called once, from `__init__` at :1263; inside this class
   `st`/`sp`/`streamed`/`akey`/`esc` are write-only - the `self.sp` reads from :1473 on belong to `OutputParser`, a
   different class). Upstream's five tests for it are not in our
   `serve/test_inkling2_frontend.py` (`test_streamed_call_ends_where_its_json_stops`,
   `test_unfinished_call_is_left_open`, `test_other_shapes_as_before`, `test_bodies_however_cut`,
   `test_a_long_write_streams`), and REPORT-u85-merge.md:42-45 counts "streaming tool-call fixes
   (`serve/frontend.py` ...)" among what came in. Behaviour is what our tree always did (whole call at its end),
   so no token changes - but the code now documents something it does not do, and the note half (`armed`/`note`/
   `release`, which works and is what #827-adjacent no-think needs) is the only part that arrived. Pick one:
   port `_stream`/`_end_call` + the five tests, or keep ours whole and restore the old docstring paragraph, and
   correct the report line.

## Medium

3. **`tools/maya_quants.py:79-81` is unreachable code inside `model_defaults`** - the function returns at :76, and
   :79-81 are the body of upstream's `model_key` (`:86-92` in the same file) copied in front of its `def`, with a
   second `IK2_MINI = "ik2-mini"` at :84 (already :62). Dead, so nothing moves - our :74 (installer `ik2_quant` →
   the `ik2-mini` row) is what runs - but it is a resolution artifact in a file the report lists as resolved,
   `py_compile` cannot see it, and `model_key` itself has no caller in this tree (`grep` across the repo). Same
   file's `is_ik2_mini` docstring points at `serve/server.py:11284` while the code it describes sits at :11287.
   Same class, unread: the new `SHOWN_KEY` at `tools/maya_quants.py:245` has no reader in this tree either
   (belongs with the deferred Small entry).

4. **The lane calibration's default folder moved from `~/.saguaro/` to upstream's `~/.maya/`** -
   `src/ik2/ik2_main.cu:6170-6178` (`lane_calib_path()`, upstream v1.1.86:5331-5339) took over dev's inline
   default, which was `~/.saguaro/ik2-offload-calib.txt` (scratch/dev_ik2_main.cu:4607). Consequences on a
   running install: the calibration our 1.2.5-dev builds learned is no longer read, so every offload load
   re-measures the CPU lane (`:6271` reads it, `:6310+` measures when it is missing); a dot-dir with the
   upstream brand appears; and the comment two lines from the reader still says `~/.saguaro` (:6268), so the
   file now contradicts itself. `tools/maya_bench.py:44-45` (`~/.saguaro/locks`, `~/.saguaro/hot`) is the house
   convention. Default to `~/.saguaro/`, keeping `~/.maya/` as a read fallback if you want the old file's
   figures.

## Low / nits

5. Four new user-visible lines name the engine `maya-ik2` while the binary here is `saguaro-ik2`:
   `src/ik2/ik2_main.cu:10230`, `:10233` (`pin_ram_check`), `:12914` (pinned in pieces), `:13820` (`--parallel`) -
   dev's tree carried exactly one such leftover (`:12496`). `tools/saguaro/rename_rules.py:139` needs a quote
   directly before `maya-<name>`, so `rename_upstream.py --check` passes over these; `:9897` prints the right
   "saguaro ik2".
6. The half-wired Inkling-2-Small entry, mostly harmless today: `saguaro.py:9476-9485` `ik2_vision_model(small)`
   reads the manifest's **top-level** `vision` block for both sizes and never looks at `ready` - upstream reads
   `ik2_man(small).get("vision")` and `not man.get("ready", True)` (scratch/up186_maya.py:11981-11993, the "small"
   table exists in `tools/ik2/download.json` already) - so `small` only changes the label ("Inkling 2 Small",
   "F16"), and the "holds Small's vision tower back (`ready`: false)" line at :9583 can only fire in the wrong
   case. Today it cannot fire at all: `ik2_small()` CAN become true (`--model inkling-2-small` resolves to key
   `iq2_xxs-mix` at `tools/maya_quants.py:332-333` → `saguaro.py:9983`), but the setup dies earlier in
   `ik2_entry`, whose `strata`-only lookup fails with "names no Inkling 2 Small" (`:9360-9361`), because dev's
   `ik2_entry`/`ik2_published` (`:9351-9386`) never read the "small" table the way upstream's does
   (scratch/up186_maya.py:11819-11828). Fine while Small stays deferred (the report says 1.2.6) - but then the
   `small` arguments and the `ready` message added by this merge are dead promises that will silently fetch Mini's
   BF16 tower under a Small/F16 label the moment someone wires `ik2_entry` without fixing `ik2_vision_model`.
7. `serve/server.py:7021` is the one `parser.release()` not wrapped in `with_lp(...)` (the other two, at :7224 and
   :7278, are the shape to copy). Harmless today - the Inkling
   engine reports no `logprobs` in its INFO, so `n_top` is None and `with_lp` is a no-op - but the buffered
   `lp_wait` would attach late if that ever changes.
8. Coverage claims worth correcting in the report rather than the code: `serve/test_dashboard.py` imports
   `models.js` only at :1797 (the version-string test) and never calls `fieldsOf`/`ik2Fields`, so FIX-REPORT.md:43's
   "`serve/test_dashboard` renders models.js through node" is true only at module-load level - no test reads the
   Inkling rows. `serve/test_dashboard` does prove `models.js` loads, and `serve/web/models.js:547` `ik2Fields` is
   byte-identical to dev's (verified by extracting both and comparing; one `hy4Fields`, dispatch at :302).
9. `src/ling/ling_model.cu` came in with a `+7` change (passing the new `any_device` argument to `glmd::mla_dec`
   at `:2135-2137` and `:4123-4124`) but no CMake target builds Ling (`grep src/ling CMakeLists.txt` is empty),
   so it is never compiled here - it belongs in REPORT-u85-merge.md:112-120's "half-ported files no build
   names" list. `src/kernels/cuda/glmd_dec.cu:325`'s new comment names `MAYA_GLMD_MLA_DEC`; the code reads
   `SAGUARO_GLMD_MLA_DEC` (:315, and the header at include/maya/kernels/glmd_dec.hpp:16 says so too).
 10. Order note, not a defect: with dev's early split the room is planned at `ik2_main.cu:12636-12639`, *before*
    `pfx_reserve` at :13041, whereas upstream reserves the prompt scratch first and plans each peer's experts
    from what is left. On a peer with little room our order keeps the experts and drops that GPU's prompt share
    ("its share stays with GPU 0", :4415, :4424) where upstream would shrink the expert share.
    The answer risk rides with the `--gpus 3..8` bullet the report already carries; worth a line there.

## Holds (checked, no finding)

- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are absent from the diff against
  both `6118d904e` and `fba6d7e02` - nothing touched the source, so no extract was due and none was faked. The
  `engines/qfn` part of the diff is `nv_defaults.{hpp,cpp,_test.cpp}` (C++, outside the extract).
- **The two conflict hunks** read right against both parents: the nopin rule widened from `g_two.own` to
  `g_held` (`ik2_main.cu:12648`, every peer's own, guarded by `!g_held.empty()`; `g_held` assigned in
  `two_setup` :5335/:5523); `g_split_unpin = two_early_done ? 0 : split_unpin_plan(...)` (:12652) is equivalent
  to gating - `split_unpin_plan` (:5433-5481) returns 0 exactly where there is no peer share to predict, and the
  early `two_setup` returns before arming anything when `g_n_peer == 0` (:5380-5384). `two_early_done` is at
   main's scope (:12627, used :12638/:12652/:13045); the deferred `pfetch_setup` (:13046-13051) runs after
   `g_offs.host` exists (:12932-12939) and rebuilds the tables (`g_offs.tick = ~0ull; off_tables(M)`), which is
   what `tab_tok` needs (declared at :311, the `route_token` fallback to `tab_blob` at :5074, allocated at :5903
   inside `pfetch_setup`). The early `off_tables` (:5398) is harmless - the tables are allocated just before it
   (:12630-12635) and built again at :12991 after the pins.
- **Feature off is unchanged**: `ik2_hidden_think` is set only for a non-Mini inkling template
  (`serve/server.py:11287`, `tools/maya_quants.py:87-99`), and with it off `run()`/`_answer` reduce to the old
  generator (`:6717-6725`), `inkling_note=False` → `armed=False` → every `release()` returns `[]`
  (`serve/frontend.py:1461-1465`). The `MODEL_DEFAULTS["ik2"]` effort row moving `"auto"`→`"high"`
  (`tools/maya_quants.py:54`) renders the same prompt: the template's own default is 0.9 and `effort_map`'s
  `high` is 0.9 (`tools/ik2/chat_template.jinja:1,5`); with `auto` the server pops the kwarg
  (`serve/frontend.py:108-109`). `serve/models.py`, `serve/model_pull.py`, `tools/ik2_fit.py` are untouched, as
  the report says. The `watch_parent` fd change (`serve/server.py:10467-10510`) keeps the Windows
  `closed_polling` path and `serve/test_stop.py:175-191` (`test_a_real_pipe_is_read_by_its_descriptor`,
  CI-discovered) pins the buffered read not happening; POSIX now reads the descriptor with `os.read`.
- **Locks**: the hot-idle wait unlocks `in_m` before `hot_idle` and the predicate re-locks inside the callback
  (`ik2_main.cu:13940-13951`) - no nesting of a non-reentrant mutex; the DSA slot table's atomic flag is cleared
  before the indexer launches (`src/kernels/cuda/glm_fast.cu:6369`, cleared at :6395, launch at :6397); serve's
  `status_lock`/fifo nesting is what it was (`serve/server.py:7288-7306`), and #827's raise path books
  `finish="error"` (:7266, :7283) through the same `finally` (:7295-7305).
- **Threads / stdout**: the only new thread that prints is the watchdog (`ik2_main.cu:7331-7352`), which writes
  whole lines and flushes; the split's load-time reports are `printf`+`fflush` on the loading thread.
- **The hardware gates the plan asked about**: the one-pass DSA indexer is CUDA-only with HIP stubs returning
  false (guards at `glm_batch.cu:56` and `:2444-2450`, `glm_fast.cu:6339/6404-6407`, `glm_prompt_dsa.cuh:11`,
  `glm_dsa_indexer.cuh:12`) and gated per device on `major >= 8` plus the shared-memory
  fit (`glm_fast.cu:6353-6360`, `glm_prompt_dsa_engine.cuh:21-32`) - sm_75/sm_61/gfx1201 keep the score+select
  pair. The peer-direct mail ring is unreachable: `TwoGpu::mail = false` (`ik2_main.cu:3669`) is never assigned,
  and every call site is guarded (:5604, :5950, :7139, :7186, :13054); the kernels sit inside
  `#ifndef MAYA_USE_HIP` (`ik2_kernels.cu:8005`). `HY4_KV_GROW` is opt-in (`hy4_model.cu:8112-8113`) and reads
  the bare `HY4_*` name every other Hy4 setting in this file uses; the DS4 lane settings go through `ds4_env`
  (`ds4_main.cpp:375-376`), so `SAGUARO_DS4_*` works.
- **Rename gate scope**: no bare `IK2_*` settings left in `src/` (only C macros) or in the docs, and
  `SAGUARO_IK2_VRAM_GB<d>` is built as a string as finding 4 of the last round said
  (`ik2_main.cu:10677-10678`). No secrets and no absolute paths outside the repo are added anywhere in the diff;
  the only home-directory path is finding 4's.
- **Tests, this review** (one at a time, no GPU, no servers): `serve.test_server` **OK (213)**,
  `serve.test_priority` **OK (95)**, `serve.test_tools` **OK (29)** (the ds4-template case the merge report
  carried now passes), `serve.test_dashboard` **OK (99)**, `tools/run_qfn_serve_tests.py` **OK (13)**; logs
  `scratch/rv-*.log`. Builds re-checked in place: `saguaro-ik2` is up to date with HEAD's sources, and the two
  C++ tests the merge changed but round 2 never compiled - `ik2_off_test`, `ik2_kernels_test` - now build clean
  (`ninja -C scratch/u85dev-sm75-cuda`, 0 errors). HIP stays the CI gate (no ROCm in this worktree).
