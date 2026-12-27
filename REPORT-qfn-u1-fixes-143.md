# qfn-u1-fixes-143 - the three review faults (F1-F3) and the card-free Step 4 gaps

Base: `saguaro/q1-qfn-u1-review-143` (`6af7d28368`). CPU, CUDA compile and HIP syntax only; no GPU,
no engine started, no `nvidia-smi`. Four commits, one per step.

## Step 1 - F1: LoadState member order - comment corrected, members not reordered

Decision: **destruction order cannot matter, so the comment is corrected and the members stay grouped
by unit.** Verified against the moved text: the four inverted pairs are `ple_emb_host` (qfn_engine.cpp:3222)
before `stages` (:3559), `pipe_auto_layout` (:3767) before `split_search_state` (:3851),
`vram_reclaim` (:5181) before `metal_give_why` (:5185) and `host_relief_scope` (:6008) before `xcache`
(:6131) - the header has each pair the other way round. Every pair's destructors are independent: a
`std::vector` / `std::string` / `std::function` destructor never touches the other's storage, and
`GpuStage`'s teardown frees only its own device memory. The only pair that could ever be observed,
`host_relief_scope` / `xcache`, is so only through the host-relief hook, which is called from runtime
paths (`engines/qfn/src/core/layer.cpp:1361,1739,1878`), never from a destructor - so clearing the hook
before `xcache` goes (header order) or after it (main()'s old order) makes no difference. Reordering
would churn the header for no observable change; the top-of-file claim and the four per-unit section
comments now say the order is this header's, name the four pairs, and give this reason.

- `models/qfn/qfn_engine.hpp` (comment only, no code change).

## Step 2 - F2: the host-built load never ends the process

`load_args`'s two `std::exit(2)` sites (flag with no value; bad `--draft` value) now return 2 to the
caller when - and only when - built into the host. The mechanism is a compile-time marker, not an
environment read: `saguaro_qfn_host` gets `SAGUARO_QFN_HOST_ENGINE=1` (the same name `saguaro-model`
already uses for its own seat), the standalone `strata` build does not. The moved body became
`load_args_impl`; `load_args()` wraps it - in a host build it catches the `MissingValue` throw from
`next()` (the `%s needs a value` line is printed first, exactly as before) and returns 2; the `--draft`
site returns 2 directly under the same guard. The standalone path is unchanged: same line, `std::exit(2)`.
A host `load()` therefore reaches `qfn_host_engine.cpp`'s `rc != 0` handling and `bind()`'s
`Status::fail` instead of killing `saguaro-model`. The two hunks are recorded as seams in
`tools/qfn_host_move_proof.py`, which still reports every step equal.

- `models/qfn/qfn_engine.cpp`, `models/qfn/qfn_engine.hpp`, `engines/qfn/CMakeLists.txt`,
  `tools/qfn_host_move_proof.py`, `tools/test_qfn_host_load_no_exit.py` (new: pins the guarded shape,
  the wrapper and the macro's single definition site, and re-runs the move proof - GPU code, so the
  test is source-shaped; the CUDA build below compiles both macro branches).

Note: `load_args`'s other host-process side effects (signal handlers, `async_log_install()`,
`setvbuf`) were only noted in the review, not changed here - they are not one of the plan's three
faults. See open questions.

## Step 3 - F3: `tools/hip_syntax_check.py` works again on this branch

Tool-side only, as the plan directs - no line was added to the CMake file for the tool. The tool now
knows the CMake variable: `HIP_CONFIG` gains `"SAGUARO_QFN_HOST": False` and `configure_args` passes
`-DSAGUARO_QFN_HOST=OFF`, matching what the check's own configure actually builds. The scan therefore
decides `saguaro_qfn_host`'s guard false and does not over-scan a target whose runtime link is indirect
through `${_qfn_program_libs}` (unresolvable by the scan, and irrelevant once the target is out of the
configure). The real-tree scan now returns clean. This does not resolve `${_qfn_program_libs}` for a
host-on configure - the check still does not build the host library; a `SAGUARO_QFN_HOST=ON` HIP build
is still covered by hand (as in the review's Step 5), and the CUDA host build below covers the
host-macro branch of `qfn_engine.cpp`.

- `tools/hip_syntax_check.py`, `tools/test_hip_syntax_check.py` (a fixture with the exact
  `if(SAGUARO_QFN_HOST)` + indirect-link shape, an `_eval` case, and a configure-args case).

## Step 4 - bench/qfn_host_u1_check.py: the gaps that need no card

Closed:

- `step_cli` now runs on every set, not just the first: `--version` / `--help` / `--plan` are compared
  on the pair set's `--layer-split auto` config too; `--graph-only` stays first-set only (it loads, and
  the pair config need not be loaded twice for it). CLI rows are prefixed with the set name
  (`one cli --plan`, `pair cli --plan`) so the two sets cannot be confused.
- `Engine.chats()` no longer crashes with an uncaught `ValueError`/`IndexError` on a malformed
  protocol line: `_proto_int` / `_proto_text` raise `RuntimeError("the engine spoke out of protocol:
  ...")`, which `main()` reports as a clean FAIL and stops the children.
- Children start in their own session (`start_new_session=True` in all three `Popen` sites) and
  `stop_child` signals the whole process group, so an engine's helpers die with it instead of being
  orphaned on the card when the script is stopped.

Left, because they need a card (listed under GPU tests owed): the host step's 32K prompt, restart, stop
and too-long-prompt paths, and `--graph-only` on the pair config. Also left, as by design rather than
gaps: the host step's last-token tolerance, the load-log loose column, `child_env` stripping ambient
`SAGUARO_*` (reproducibility - the config's own `env` is what is tested), and the residual SIGKILL
case: with no pid file, a SIGKILLed script still leaves its session-leader children for someone to kill
by hand.

- `bench/qfn_host_u1_check.py`, `bench/test_qfn_host_u1_check.py` (fake-engine modes for the bad
  protocol line, a `stop_child` process-group test, and pair-set CLI assertions).

## Tests run and their results (CPU only, one module at a time)

- `python -m unittest tools.test_qfn_host_load_no_exit` - 5 tests, OK.
- `python -m unittest tools.test_hip_syntax_check` - 26 tests, OK (includes
  `test_the_real_tree_is_clean`, red at the base of this job).
- `python tools/qfn_host_move_proof.py` - OK (all five steps equal; load_args 1853 lines with 5 seams).
- `python -m unittest bench.test_qfn_host_u1_check` - 9 tests, OK (fake engine, no card; 49 s).
- HIP syntax check: `tools/hip_syntax_check.py`'s `prepare()` + `run_configure()` run once
  (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201`, 679-entry database); the full sweep was NOT run. `-fsyntax-only` with each entry's
  own command for the only HIP-bearing changed file, `models/qfn/qfn_engine.cpp` (1 entry, the
  `strata` build): rc 0. The other changed files (header comment, Python, CMake) have no HIP compile
  of their own; the header is covered through `qfn_engine.cpp`. The host-macro branch is not in this
  database (the configure sets `SAGUARO_QFN_HOST=OFF`) and is covered by the CUDA host build below.
  Static pre-check: `scan_missing_gpu_runtime_links` returns `[]`.
- CUDA build: `engines/qfn` standalone, `-DSAGUARO_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_GGML_DIR=<pin> -DSAGUARO_QFN_HOST=ON`, `ninja -j 6 strata saguaro_qfn_host` under
  `nice -n 10`: completed, 0 errors; `qfn_engine.cpp` compiled in both targets (standalone and host
  macro), `saguaro-qfn` linked, `libsaguaro_qfn_host.a` archived. No binary was run.

## GPU tests owed to the manager (need a card; not run here)

- `bench/qfn_host_u1_check.py` old-vs-new on one card and a pair (with `--host`): load log, greedy
  ids, restart, speed and the host step - the only test that exercises the moved load and the F2
  return path end to end, and the pair set's CLI modes added in Step 4.
- A host run with a too-long prompt, a 32K prompt, a stop and a restart: none of these is in the
  card test's short-prompt host step.
- A full top-level `saguaro-model` CUDA build with `-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON` (the
  host library it links was built above; its own link was not).
- A `SAGUARO_QFN_HOST=ON` HIP syntax check / build of `saguaro_qfn_host` (the tool's configure
  builds it OFF by design now).

## Open questions

1. Should `load_args`'s process-wide side effects in a host build (fatal-signal handlers,
   `async_log_install()`, `setvbuf(stdout, _IONBF)`) be listed under "what the host gets", or gated
   behind the host build like the parse exits now are? The review raised it; the plan's F2 only
   required the exits to return.
2. The review's other two open questions are still open and were out of this plan's scope: the
   unswitched `size_weights` in `describe_config()` (declared byte counts change on every build) and
   the host's silent pos-0 session takeover in `hold()`.
3. A pid file in `--work` for the SIGKILL case in `bench/qfn_host_u1_check.py` was not added; the
   process-group change covers every stop the script itself survives.
