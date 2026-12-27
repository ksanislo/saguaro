Verdict: MERGE-WITH-NITS

Reviewed `git diff 6af7d28368..HEAD` (5 commits: the four plan steps, then the report) against
PLAN-qfn-u1-fixes-143.md, REPORT-qfn-u1-fixes-143.md, ref/RULES.md and the review report the plan names
(ref/REPORT-qfn-u1-review-143.md, identical to the root copy). Every claim was checked against the tree at
HEAD and re-run myself, CPU only: the four test modules the report names, the move proof, the HIP tool's
static pre-check plus one configure plus `-fsyntax-only` on the changed file, and a fresh CUDA configure
and build of the two touched targets. No engine was started, no GPU test binary run, no `nvidia-smi` load.
The verdict is MERGE-WITH-NITS: all six plan items are done, no test was weakened, no binding trigger of
the brief fires, and the faults are the three nits and observations below - all cosmetic or disclosed
scoping, none touching correctness.

## Findings

### Minor (nits)

**N1 - the report's F1 line citations are base-time numbers, stale at HEAD.** REPORT-qfn-u1-fixes-143.md
Step 1 cites `qfn_engine.cpp:3222/3559/3767/3851/5181/5185/6008/6131` for the four inverted pairs - the
base/moved-text numbers, identical to the review report's table. The F2 commit inserted lines above them,
so at HEAD the declarations stand at `:3248` (`ple_emb_host`), `:3585` (`stages`), `:3793`
(`pipe_auto_layout`), `:3877` (`split_search_state`), `:5207` (`vram_reclaim`), `:5211` (`metal_give_why`),
`:6034` (`host_relief_scope`), `:6157` (`xcache`). The substance checks out at HEAD: each pair is in the
order the report names and the header has each the other way round (hpp:183/196/200/202/246/256/266/270).

**N2 - `--graph-only` stays first-set only; the pair set's config never sees that comparison (disclosed
scoping).** Step 4's plan item is "close those that need no card". The review's gap was that the pair set's
`--layer-split auto` config never saw the `--version/--help/--plan/--graph-only` comparison. The fix adds
the three modes that do not load to every set (bench/qfn_host_u1_check.py:358-385, called with
`graph_only=first` at :443; the pair config is genuinely exercised through `--plan --settings-file`), and
leaves `--graph-only` - the one mode that loads the model - on the first set, with the reason stated in the
script's own docstring (:13-14) and the report. Under the plan's wording that is a documented judgement
inside the "needs a card" boundary (running it is a model load), and the marginal coverage is small: the
pair set's load/greedy/speed steps already compare behaviour under that config. Recorded here so the
manager can still ask for it; it is the `graph_only=first` flag at :443.

**N3 - `stop_child`'s SIGKILL round can skip a stubborn group member (narrow residual).**
bench/qfn_host_u1_check.py:186-201: if the direct child dies on the first SIGTERM round while a member of
its group ignores it, the second round breaks on `p.poll()` (and `os.getpgid` on the reaped pid would raise
ProcessLookupError regardless), so the stubborn member survives. The review's suggested remedy
(`start_new_session=True` + `killpg`) is implemented exactly as suggested, all three `Popen` sites carry
`start_new_session` (:229, :370, :397), and the residual is disclosed in the report. An engine helper that
ignores SIGTERM while its leader dies is the only shape that reaches it.

### Observations

**O1 - the F2 test is source-shaped; the real branch coverage is the build.**
tools/test_qfn_host_load_no_exit.py pins the guarded shape, the wrapper and the macro's single definition
site in the engine tree, and re-runs the move proof. `qfn_engine.cpp` is GPU code, so no CPU test can call
`load_args`; the plan's "A test" is met as far as a CPU job allows - both macro branches are compiled by
the CUDA build (verified here: `strata` without the macro, `saguaro_qfn_host` with it, 0 errors), and the
end-to-end F2 path (host `Status::fail` instead of exit) is the card test the report lists as owed. The
chain itself is verified at source: `load()` returns the rc (qfn_engine.cpp:585), `Engine::load` turns a
non-zero rc into its error string (qfn_host_engine.cpp:36-39), `bind()` returns `Status::fail`
(qfn_model.cpp:110); `MissingValue` derives from nothing, so none of the span's six `catch
(const std::exception&)` blocks (qfn_engine.cpp:1312, 1344, 1372, 2032, 2057, 2196 - no `catch (...)`
anywhere in the span) can swallow the throw; the two `fopen` sites in the span (:1220, :1233) sit after the
parse loop and `fclose`, and the span holds no locks, so the throw unwinds clean.

**O2 - a ResourceWarning in the bench hang-mode test** (bench/test_qfn_host_u1_check.py:178,
`test_out_of_time`, unchanged by this diff): the killed child's pipe handles are never explicitly closed.
Cosmetic; the test asserts what it means to.

## What was verified (against the tree, not the report)

- **F2, both sites and both branches.** Exactly two `std::exit(2)` in `models/qfn/qfn_engine.cpp` (:729,
  :1052), both inside the moved span (:594-2479), both in the `#else` half of a
  `#if defined(SAGUARO_QFN_HOST_ENGINE)` guard; the host branch throws `MissingValue` (caught by the
  wrapper at :2482-2492, which returns 2 after the same stderr line was printed) or returns 2 directly
  (:1050). The macro is defined PRIVATE on `saguaro_qfn_host` only (engines/qfn/CMakeLists.txt:1550, under
  `if(SAGUARO_QFN_HOST)`); `strata` gets it nowhere; the top-level `saguaro-model` definition
  (CMakeLists.txt:4045) is the pre-existing `set_host_engine` seat for `app/model_host/main.cpp` and
  predates this change - `qfn_engine.cpp` is compiled only by the two engine targets
  (engines/qfn/cmake/qfn_host_sources.cmake:138), so the new guard cannot leak into any other build. The
  standalone path is byte-for-byte the base's behaviour: same line, `std::exit(2)`, and the wrapper passes
  through (`return load_args_impl(...)`).
- **F1, the decision and its reasons.** Comment-only change plus the `load_args_impl` declaration
  (models/qfn/qfn_engine.hpp:5-17, :325-326). All four inverted pairs verified at HEAD in both directions
  (see N1); `HostReliefScope::~HostReliefScope` only clears the hook (hpp:126-128);
  `ExpertCache::~ExpertCache` -> `close()` (engines/qfn/src/core/expert_cache.cpp:280, :682) never calls
  the hook; the hook's three call sites (engines/qfn/src/core/layer.cpp:1361, 1739, 1878) are runtime
  paths. "Correct the comment, do not reorder, and say which and why" is one of the plan's two allowed
  answers, and the report and the header both give the reason.
- **F3, tool-side only.** `HIP_CONFIG["SAGUARO_QFN_HOST"] = False` (tools/hip_syntax_check.py:60-65) and
  `-DSAGUARO_QFN_HOST=OFF` in `configure_args` (:477), matching what the check's configure builds; no line
  was added to any CMake file for the tool (the one CMake line in this diff is F2's macro). The static
  pre-check `scan_missing_gpu_runtime_links` returns `[]` on the real tree - the failure that was red at
  this job's base - and the new tests pin the guard shape, the `_eval` decision and the configure arg.
- **Step 4.** `step_cli` runs on every set with set-named rows (`{work.name} cli {name}`, :385; `work` is
  `a.work / "one"|"pair"`, :433); a malformed protocol line raises `RuntimeError` via `_proto_int` /
  `_proto_text` (:206-218) which `main()` reports as a clean FAIL and stops the children (:522-526);
  children start in their own session and `stop_child` signals the whole group (:183-203). `Report.add`
  prints every row (:344), so the tests' `assertIn("pair cli --version", out)` really pins that the pair
  set's CLI rows ran. No assertion was weakened: the one edit to an existing expectation
  (`"cli --plan"` -> `"one cli --plan"`, bench/test_qfn_host_u1_check.py:167) follows the new row prefix
  and still pins that the exit-mode fault is seen; the diff adds assertions (pair-set CLI, bad protocol,
  process-group kill) and removes none.
- **Brief's other checks.** No generated file touched (`serve/qfn_engine.py` is not in the diff); no
  secrets; no out-of-repo paths in any changed code line (the report's toolchain paths are the task's own);
  no new locks, so no nested acquire; the bench script's threads (pump, watchdog) are unchanged and its
  stdout rows are single-line flushed prints with every child's stdout piped, so no interleaving; commits
  are linear on the base with no Co-Authored-By / session / assisted-by trailers.
- **D-069** checked separately and clean: the change's only card identifiers are build-architecture flags
  (`gfx1201` for the HIP check, `75` for the CUDA build); no decision reads a product name.

## Plan conformance

| Plan item | Status | Commit / evidence |
| --- | --- | --- |
| F3: `tools/hip_syntax_check.py` works again - teach the tool the CMake variable, no CMake line written for the tool, a test with that form | done | 70c0a90289: tools/hip_syntax_check.py:60-65 and :477; tests in tools/test_hip_syntax_check.py (fixture, `_eval`, configure-args, `test_the_real_tree_is_clean`) - 26/26 OK here, static scan `[]` on the real tree |
| F2: built into the host, the moved load never ends the process - returns the error with the same text, standalone keeps the same exit code, a test | done | 502bf0b4ef: qfn_engine.cpp:723-733, :1045-1054, :2482-2492; engines/qfn/CMakeLists.txt:1550; tools/test_qfn_host_load_no_exit.py 5/5 OK; move proof re-run with the two new seams, all steps equal; end-to-end host path is a card test owed (listed below) |
| F1: LoadState order - reorder if destruction order can matter, else correct the comment; say which and why | done | f14743de6a: comment corrected at models/qfn/qfn_engine.hpp:5-17 plus the four section comments, members not reordered; which/why in the report's Step 1 and the header; all four pairs and the hook claims verified at HEAD (N1 is the citation numbering only) |
| Step 4: close the coverage gaps in bench/qfn_host_u1_check.py that need no card | done | fd36015ee5: CLI modes on every set (:358-385, :443), clean FAIL on a bad protocol line (:206-218, :522-523), process-group stop (:183-203, three `start_new_session` sites); bench tests 9/9 OK; the card-needing host scenarios and the by-design `child_env` choice are disclosed in the report; N2/N3 above are the two judgement calls, both documented in the script and the report |
| The standalone program must stay the same in behaviour | done | verified at source (both `#else` branches are the base's `std::exit(2)` at the same line; the wrapper passes through; no macro on `strata`) and by the CUDA build compiling the standalone branch clean |
| REPORT-qfn-u1-fixes-143.md | done | 15f31a6d7e; its test counts (5/26/9), the 679-entry HIP database, the move-proof result and the CUDA result were all reproduced by this review; N1 is its one citation defect |

## Rules checked

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent in this worktree (verified: no
`plans/` directory), so there are no SPEC rule ids to name. ref/RULES.md binds and was checked against the
work: build only the touched targets at most 6 jobs under `nice -n 10` (done here and by the coder), HIP
compile only the changed files and never the full sweep (done - one configure, one `-fsyntax-only` entry),
the report says what a card run must show (its "GPU tests owed" section), and the one behaviour change is
behind its own build switch, OFF in every build that exists today.

## Checks re-run by this review (CPU only; no engine started, no GPU test)

- `tools/qfn_host_move_proof.py` - OK: all five load steps, load_helpers.cpp and main() after the load
  line-equal; load_args 1853 lines with 5 seams (the two new F2 hunks included).
- `python -m unittest tools.test_qfn_host_load_no_exit` - 5 tests, OK.
- `python -m unittest tools.test_hip_syntax_check` - 26 tests, OK (includes the real-tree scan that was red
  at the base).
- `python -m unittest bench.test_qfn_host_u1_check` - 9 tests, OK (50.8 s, fake engine, no card; the
  ResourceWarning of O2 is the only noise).
- HIP: `scan_missing_gpu_runtime_links` -> `[]`; the tool's `prepare()` + `run_configure()` run once
  (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
  gfx1201`, scratch/review-hip, 679-entry database); `-fsyntax-only` with the entry's own command for the
  only HIP-bearing changed file, `models/qfn/qfn_engine.cpp` (1 entry, the `strata` build): rc 0
  (scratch/review-hip-changed.log). The full sweep was not run (the integration runs it once). The header
  has no HIP compile of its own and is covered through `qfn_engine.cpp`; the CMake and Python files have
  none; the host-macro branch is not in this database by design (the configure sets
  `SAGUARO_QFN_HOST=OFF`) and is covered by the CUDA host build below.
- CUDA: fresh configure of `engines/qfn` standalone (`-DSAGUARO_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257 -DSAGUARO_QFN_HOST=ON`, nvcc 13.1.115,
  scratch/review-cuda), then `ninja -j 6 strata saguaro_qfn_host` under `nice -n 10`: completed, 0 errors
  (scratch/review-cuda-build.log); `qfn_engine.cpp` compiled in both targets - standalone (:2166) and host
  macro (:2167) - `saguaro-qfn` linked, `libsaguaro_qfn_host.a` archived; a re-run reports "no work to
  do" (rc 0). 287 warnings, none in a changed file (all pre-existing in untouched kernel sources). No
  binary was run.

## GPU tests left to the manager (need a card; not run here)

The report's list, confirmed complete for this plan:

- `bench/qfn_host_u1_check.py` old-vs-new on one card and a pair (with `--host`): load log, greedy ids,
  restart, speed, the host step, and the pair set's CLI modes added in Step 4 - the only test that
  exercises the moved load and the F2 return path end to end.
- A host run with a too-long prompt, a 32K prompt, a stop and a restart (none is in the card test's
  short-prompt host step).
- A full top-level `saguaro-model` CUDA build with `-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON` (the host
  library it links built and archived clean here; the top-level link itself was not reproduced).
- A `SAGUARO_QFN_HOST=ON` HIP syntax check / build of `saguaro_qfn_host` (the tool's configure builds it
  OFF by design now).

## Blockers

None. No BLOCKED.md written: every plan item is done, and nothing this review needed was unreachable -
the toolchain paths, the test modules and the git history it used are all in or reachable from the
worktree.