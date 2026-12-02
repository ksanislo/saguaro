# REVIEW RESULT (local agent, 12-01) - H1 `--bench --compare` harness, `git diff 63ca2b293..3c327cd52`

MERGE

All three PLAN defects are answered as planned, the merge check's FIX-FIRST and the six nits are all closed, and
nothing in the diff blocks. Checks done here (CPU only - no engine, no test binary, no `nvidia-smi`): the plan's
test module re-run (`/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_maya_bench_compare` -> 17 OK), the
engines' real conversation behaviour read from the trees (below), the OFF-path diff read line by line, and
`ast` parse of all three changed Python files.

## The three defects, verified

1. **Kept conversations leak (defect 1)** - `MB.throwaway_conversations` (tools/maya_bench.py:1180) redirects every
   `*_SLOT_DIR` in the config's env (:1192), sets the folder for the two families that keep without a word said
   (:1195) and rewrites EVERY `--session-dir` in `args` AND `user_args` (:1197-1205). All three match the engines:
   DS4 keeps by default with `<pack>/slots` (src/ds4/ds4_main.cpp:884, :1322), GLM reads/wipes its folder at start
   whatever `SAGUARO_GLM_SLOT_KEEP` says (src/program/generate.cpp:1430, :1523-1536 - the redirect is what stops a
   bench wiping the user's pack slots), the QFN engine keeps the LAST `--session-dir` token (in
   engines/qfn/src/program/generate.cpp:3226 - the every-occurrence rewrite is exactly right, its parser knows
   only the space form, so token matching is complete). `side_start` (saguaro.py:5977) gives every session - priming starts included -
   its own fresh folder under the git-ignored `.bench-builds/conversations` (rmtree'd in the `finally`, saguaro.py:
   6012, after every session closed via `run_session`/`prime_session`'s `s.close()`). `ocfg` (the mapped other
   config) is the base for the other side; the original cfg is deep-copied and untouched.
2. **Whole cache to the other checkout (defect 2)** - `cmake_options` (tools/maya_bench.py:1132) carries every
   `KEY:TYPE=VALUE` line except CMake's own bookkeeping: INTERNAL/STATIC, the probed tools (`CMAKE_MAKE_PROGRAM`
   among them), the compiler-computed IDs/versions and binutils (`CMAKE_CXX_COMPILER_AR` is skipped by the
   `CMAKE_\w*_(?:AR|RANLIB)$` arm while `DS4_CUDA_PEER_AR` stays - confirmed), `-NOTFOUND`/bare `NOTFOUND`/
   `ADVANCED:`/empty values (:1147); `CMAKE_PREFIX_PATH:UNINITIALIZED` (the mortar loss) is carried. The rename
   twin logic matches the real trees: the top project accepts both spellings (cmake/maya_old_names.cmake - equal
   values coexist, MAYA_ wins), a post-S11 engines/qfn FATALs on any non-kept `STRATA_` (engines/qfn/cmake/
   saguaro_old_names.cmake) so it gets no twins, a pre-S11 one (checked out, file absent - flag at tools/maya_
   bench.py:1094) knows only STRATA_ names; the `SAGUARO_QFN` exclusion (tools/maya_bench.py:1152) loses nothing:
   the top has exactly `SAGUARO_QFN`+`SAGUARO_QFN_GGML_DIR` (CMakeLists.txt:1943-1944, present already at v1.2.4)
   and engines/qfn spells no `SAGUARO_QFN*` name at all. Standalone: `cmake_home` + `CMAKE_HOME_DIRECTORY` steer
   `-S` to `engines/qfn` with target `strata` (tools/maya_bench.py:1091-1092) - the target is `strata` with
   OUTPUT_NAME `saguaro-qfn` at v1.2.4 too (engines/qfn/CMakeLists.txt, and tools/qfn/build.sh puts the exe at
   `<build>/saguaro-qfn`, matching `map_cfg`'s/`other_build_paths`' `build/<name>`), and the top's custom target
   `saguaro-qfn` exists for the top-layout path. `bench_build_dir` (saguaro.py:5682) is standalone-aware.
3. **expert_slots tolerance (defect 3)** - `fingerprint_pair` (tools/maya_bench.py:246): every INFO number strict
   except `expert_slots` within 1 % or 32 slots; one-sided numbers stay refused (a silent side is another engine);
   the allowed difference is said on the console and as an `engine start:` line in saguaro-bench.txt
   (saguaro.py:6025, 6042) with the text interpolated from the constants themselves. batch/context/kv-changing
   settings stay strict; the plan's refused pairs (4417/4420, 4651/4654, 1949/1931) pass the tests, 4000/4041 and
   1000/1200 stay refused.

## Cross-cutting checks (all clean)

* **OFF path**: every new entry point (`throwaway_conversations`, `fingerprint_pair`, `cmake_home`, the new
  `cmake_options` signature, `bench_build_dir`) is reachable only through `--compare`. In plain `--bench` the only
  change is `cmd, env = bench_start_command(...)` moved into the `if not compare:` branch (saguaro.py:5867-5868) -
  the code between the old and new position (GPU list, `base`, `choices`) prints nothing, so console and
  saguaro-bench.txt bytes are unchanged.
* **Locks/threads/stdout**: no new locks (the GPU-lock logic untouched), no new threads; `say`/`slot_note` print
  between sessions, engines run one at a time and close before the next start - no interleaving surface.
* **Generated file**: `serve/qfn_engine.py` is not in the diff and its source `engines/qfn/serve/server.py` was
  not touched either - correctly no re-extract was needed.
* **Tests really exercise the change**: 17 tests map one-to-one to the defects - the redirect per family + the
  untouched original + the compare-loop shape; the carry/skip of a full cache, both rename directions, the
  standalone `-S/-B/--target` and the flag following the checked-out tree (subprocess and git mocked,
  test_maya_bench_compare.py:149-215); the tolerance pairs incl. the exactly-1 % boundary and one-sided numbers.
  `test_bench.py` was updated where behaviour legitimately changed (FOO carried, real temp-folder `bench_build_dir`,
  the builder-shape assert).
* **Rename layer (the FIX-FIRST)**: closed through the tool's own exception list - the two `EXC_TEXT` entries
  (tools/saguaro/rename_rules.py:249-250) are file-scoped (`mask_exceptions` matches `exc_rel == rel`) and follow
  the `test_setup_qfn.py` precedent; the list is what the mechanism's header documents for "engines/qfn's own
  names ... their docs and tests". Not re-run here (not a plan test module); FIX-REPORT says both `--check`s are
  green on a clean checkout, and the masking logic reads correct.
* **No paths outside the repo, no secrets**: the diff writes only under ROOT (`work = ROOT/".bench-builds"`,
  saguaro.py:5966) and reads only the caches of the build's own folders; absolute paths in the diff are test
  fixtures and comments; nothing secret.

## Findings (none blocking)

* **LOW - the qfn engine's DeepSeek41 arch is not in `KEEP_BY_DEFAULT`**: for a hand-made DS4.1-on-saguaro-qfn
  config (`"arch": "deepseek41"`), serve/qfn_engine.py:3926 injects `SAGUARO_DS4_SLOT_DIR` beside the config's log
  when the config names none - and that engine keeps conversations by default (serve/qfn_engine.py:3915,
  engines/qfn/src/dsv41/ds4_main.cpp:578) - so `throwaway_conversations` (tools/maya_bench.py:1175) would not
  redirect it. Not a regression and effectively unreachable: no setup path writes such a config (setup writes
  DS4 as `build/saguaro-ds4`, saguaro.py:7094 - family "deepseek", covered) and `--bench` on any saguaro-qfn
  config renders Qwen's chat format (saguaro.py:5736), so such a bench was already meaningless. A one-word
  follow-up (also set the DS4 dir when `cfg["arch"] == "deepseek41"`, or a docstring note) would close it.
* **INFO - changed option defaults ride along**: `cmake_options` cannot tell a set option from one at its old
  default (CMakeCache records neither), so a default that changed between refs is carried instead of the ref's new
  value - the REPORT's own open question, same property as the old whitelist, now with more names. Accept; the
  recorded fix (log the configure command line at build time) is the way if it ever bites.
* **INFO - a standalone ref builds only `strata`**: no `strata_kq`/`strata_kq_tab` overlay on that side
  (tools/qfn/build.sh builds all three) - recorded in the REPORT; the INFO shape check is the net. Manager's call.
* **INFO - the two `EXC_TEXT` entries mask every `STRATA_*` token in the two files**, so a future stray old-name
  mention there will be kept-and-reported rather than failed - by design (house precedent saguaro.py:242-247),
  worth knowing.
* **NITs 5-6 (previous round) left with reasons - reasons hold**: a per-side start cache cannot exist without
  re-pointing sessions at one folder (defect 1's exact leak), and the `inspect.getsource` asserts
  (test_maya_bench_compare.py:72-77, test_bench.py:831-832) are the only engine-free guard of the loop shape;
  both accepted as stated in FIX-REPORT.

## Left for the manager (GPU - not run here, per the plan's "no GPU")

The REPORT's three real-box checks, unchanged: (1) a two-round `--bench --compare` on DS4 and on GLM with
`SAGUARO_GLM_SLOT_KEEP=1` - round-2 prompt lines back at normal tok/s, the user's slot/session folders untouched;
(2) mortar (HIP): the other checkout configured WITH `CMAKE_PREFIX_PATH`/`MAYA_PREFILL_MMQ`; P40: a standalone
build-p40 `--compare` configuring `-S <wt>/engines/qfn --target strata`, plus a pre-S11 ref (both spellings) and a
v1.2.4-era ref; (3) an A/B whose sides differ by a few expert slots: runs with the tolerance line, while a real
batch mismatch still refuses.
