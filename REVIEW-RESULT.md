# REVIEW-RESULT — port-poly-indexer-tiled (review of `ec20e9978..HEAD`)

**VERDICT: MERGE-WITH-NITS**

The diff is one commit (49a23e56a) adding exactly one file — `scratch/port-poly-indexer-tiled/run.sh`
(+578, mode 644, named-path commit past the gitignored `scratch/`, no attribution lines; `git diff
--stat ec20e9978..HEAD` = the script alone, working tree clean). The task ported NO code: the
REPORT's ALREADY-HAVE verdict stands, and I re-verified every load-bearing claim independently
(below). The three nits are non-blocking: one inaccurate sentence in the REPORT, one compressed
comment in the script, one dry-mode display edge. No correctness bug found; nothing to fix before
merge.

## Findings by severity

### N1 (REPORT inaccuracy, non-blocking) — REPORT-port-poly-indexer-tiled.md:301-303

§7 says "`run.sh` and this REPORT are committed with `-f` past the shared `info/exclude` that names
`REPORT-*.md`". Reality: only `run.sh` is committed — `git ls-files` shows the single tracked file
`scratch/port-poly-indexer-tiled/run.sh`, `git diff ec20e9978..HEAD` touches only it, and
`REPORT-port-poly-indexer-tiled.md` is untracked on every branch (`git log --all` on it is empty;
the shared exclude names it at info/exclude:807). NOT committing the REPORT is what the plan
requires (PLAN-port-poly-indexer-tiled.md:3: "never commit REPORT/PLAN files"), so the repo state is
the correct one and only the sentence overstates — but a manager following §7 would look for the
report in git and not find it. The `run.sh` half of the claim is true and house-precedented
(9fdc3ead8, 523a0f47a, bb3baf5ac, ce37fc365 all added scratch card scripts the same way;
ce37fc365 is the same NO-code/ALREADY-HAVE shape).

### N2 (comment inaccuracy, non-blocking) — scratch/port-poly-indexer-tiled/run.sh:419

The comment says "a HIP root build configures the sub-build with MAYA_BUILD_TESTS=OFF (root
CMakeLists.txt:2649)". Root CMakeLists.txt:2649 actually passes `-DSAGUARO_BUILD_TESTS=${MAYA_BUILD_TESTS}`
to the sub-build; `MAYA_BUILD_TESTS=OFF` comes from tools/build.py's root configure
(saguaro.py:3468, and the default is OFF here because tests/CMakeLists.txt is absent,
CMakeLists.txt:209-213). The reconfigure the script runs (`-DSAGUARO_BUILD_TESTS=ON`,
run.sh:424-425) uses the correct sub-build option (engines/qfn/CMakeLists.txt:135), so the behaviour
is right and only the comment compresses two variable names into one. (The CUDA path needs no
reconfigure: the root passes `-DSAGUARO_BUILD_TESTS=ON` explicitly, CMakeLists.txt:2572/2615.)

### N3 (dry display only, non-blocking) — scratch/port-poly-indexer-tiled/run.sh:385

`engine_cmd` word-splits the JSON args (`for a in $(... json ...)`) and `%q`s each fragment, so the
dry print would mis-quote any config arg containing a space. Dry mode only — the real run path hands
the parsed list to `subprocess.Popen` untouched (run.sh:272), so execution is unaffected.

### Observations (no action owed)

- O1: `ENVS` is applied after the arm's own env (run.sh:371-376, driver run.sh:264-267), so an
  `ENVS` carrying `SAGUARO_SCORES_THREAD` would silently override the arm being graded and the A/B
  would compare the same kernel twice. Same exposure as every sibling card script; the header
  documents `ENVS` as the manager's knob. A one-line warn would be nice, not owed.
- O2: the HIP prompt-length warning's block estimate (run.sh:503, `ceil(PROMPT_LEN/4)` vs the
  engine's `active_blocks >= 16385`, qsa_select.cu:2005) is an estimate by construction; the script
  discloses it and the missing firing line is the proof (run.sh:526-529). The gate's other bound
  (`nq >= 64`) is always met by full batches at `sel_batch=256` (prefill.cpp:979).
- O3: `ab`'s tok/s is a true decode rate — the engine's BDONE `ms` measures from `sl.t0`, set at
  decode start (generate.cpp:16883, used at :16054/:16297/:16417), and the script's header says
  wall time is the honest end-to-end figure for a prompt-phase gain (run.sh:87-89).

## Verified correct (re-checked myself, file:line)

**The audit's ALREADY-HAVE claims** — every citation in REPORT §3-4 and AUDIT.md holds:

- No landing site: no `engine/src/poly/` (engines/ holds qfn only); greps for
  `STRATA_QSA_TILED`/`q4_qsa_score`/`q4_qsa_topk` empty. `scratch/.../pr563.diff` matches REPORT §2:
  4 files, exactly 317 added lines (counted), `q4_qsa_score_tiled_kernel` + `q4_qsa_topk_coal_kernel`,
  gate `idx_dim == 128 && rows >= 16` (pr563.diff:242), `STRATA_QSA_TILED` default ON (:233),
  `test_qsa_score_bits`/`test_qsa_topk_bits` (:287/:330).
- The bit-identical tiled scorer: `block_scores_thread_kernel` CUDA qsa_select.cu:1473-1539 / HIP
  :1368-1434 (end braces confirmed), `TS_Q=64/TS_KB=32/TS_BR=512` (:1465-1467),
  `QG[8]={0,16,8,24,4,20,12,28}` (:1380/:1485), "A key load now feeds four heads" (:1483-1484),
  bitwise comment (:1458-1464, :1922). T4 default ON via `scores_thread_on` → `sm75_default`
  (:1925-1938; sm75_series.hpp:27-39, :15-17 keeps the numerics-changing `SELECT_SIMT` out).
  HIP default ON for long prompts: gate `active_blocks >= 16385 && ... && nq >= 64` (:2005-2006),
  `scores_thread_arch()` gfx12=2 (:1440-1454), measured 3.6-4.4x / +8..15% (:1436-1438); the firing
  line "qsa exact thread" (:2008-2013) prints under TRACE — and the CUDA path (:2026-2037) logs
  nothing, exactly as the script's warn text says (run.sh:526-528). P40 OFF by default on the
  measured sub-bar gain (:1922-1924).
- The coalesced top-k: `block_topk_wide_kernel` :1074-1184, "thread t reads blocks t, t + 1024, ..."
  (:1063-1068), "identical ids" rule (:913-915); `block_topk_sample_kernel` :2636 with the
  `counted && reach > 28672` gate (:2891-2893); Turing wide band `reach > 22528` PR #743
  (:2880-2889); ref-radix crossovers RTX 3060 <4608 / gfx12 <7168 (:2859-2871).
- The tile-shape counterpart: `block_scores_simt_kernel<32,64,32,4>` (:734-815, instantiation :810)
  + `block_scores_simt2_kernel<32,128>` (:823, instantiation :2211), `SAGUARO_SELECT_SIMT=1/2`,
  documented NOT bitwise (:722-733).
- The plumbing: Qwen4-35B-A3B indexer 4 x 128 (geometry.hpp:86-97, `idx_q_heads=4`/`idx_key_dim=128`)
  → non-wide path (`wide_indexer`, qsa_select.cu:1776); prompt path prefill.cpp:4528-4544 with
  `sel_batch = 256` (:979); masking conventions differ as claimed (`steps`/`n_bid` + `dead` tail +
  `1e9`, :1902-1919 — the `1e9f` tail at :1916).
- The test surface: all 11 names in the script's RE (run.sh:414) match the registered tests —
  `qsa_scores_parity` engines/qfn/CMakeLists.txt:687-693 (ctest env `SAGUARO_SCORES_THREAD=1`,
  SKIP 77), `qsa_topk_active_parity` :661-666 (the test sets `SAGUARO_TOPK_ACTIVE_ANY=1` itself,
  qsa_topk_active_parity.cpp:82-84), `qsa_slots_parity`(+lanecell) :669-675,
  `qsa_merge_daily_parity_default/daily` :678-686, `qsa_select_bench`(+`_fp32_tiled`, `_sm75`)
  :705-728, `qsa_scores_gfx1100_parity` :630-641 (SKIP 77, TIMEOUT 180, env `SCORES_THREAD=1;TRACE=1`;
  runs on gfx1100 OR gfx12 — the test's own gate qsa_scores_gfx1100_parity.cpp:164),
  `qsa_pattn_parity` :649-658 (`_strata_pre75`, P40-class). The parity test's own wording matches
  the report's quote (qsa_scores_parity.cpp:2, :118). Switch surface classified in
  tools/test_repeatable_switches.py (re-run below).
- Provenance: `scratch/.../REPORT-up-poly-1207.md` is byte-identical to `24c790e68:REPORT-up-poly-1207.md`
  (diff -q clean); item 2's text at lines 82-90, the P2 row at :283, the P2 card check at :364-365
  all read as quoted. `.gitignore:22` is `scratch/`; NOTICE.md:3-7 credits the Strata tree as §0
  claims (no PolyStrata code crossed over → no NOTICE action owed).

**The script's behaviour** — re-run off-card, no GPU, nothing but scratch/ touched:

- `bash -n` clean. All five modes dry: build prints the `nice -n 19` tools/build.py line; check/ab
  print both arms' engine command lines with the right per-arm env (off `SCORES_THREAD=0`, on
  `=1 TRACE=1`); test prints the reconfigure/build/ctest lines when no qsa tests are registered and
  the listing/target lines when they are.
- Config filter verified on the fake config: `--batch 8 --slots 8 --batch-mtp --serve` dropped,
  `--model fake.gguf` kept, `--gpus 0 --batch 2` added (run.sh:219-232 vs the dry output).
- check/ab end to end against `scratch/.../fake/engine.py` (pure Python, off-card): PASS exit 0 with
  the FIRED line surfaced from the =1 arm's stderr log; `FAKE_DIVERGE=1` exit 2 with the first
  differing token reported per slot; `ab` prints per-slot tok/s ((n-1)/decode-ms arithmetic checked:
  4/0.0425 = 94.1) + wall + the EXACTNESS/SPEED verdict. The HIP 3-token-prompt warning fires under
  `BACKEND=hip` and not under cuda, as claimed.
- The driver's protocol assumptions match the engine source: `BGEN <slot> <max_new> temperature=0
  <ids>` → rewritten `GEN 1 ...` (generate.cpp:21528-21543), `temperature=0` key (:22017),
  comma/space ids (`parse_i64_list`, :1473-1488), slot-less `T <id>` first token (:25357) in
  admission order (control lines are taken one request at a time; the batch path reads the prompt
  and first token synchronously, :21469-21470/:823-827), `BT <slot> <id>` (:825),
  `BDONE <slot> <n> <finish> <ms>` with ms at field 4 (:16055/:16298/:16418), `READY` (:14365),
  `ERR`, `QUIT` (:21549). The T-line assignment logic is byte-identical to the proven template
  (template_run.sh:313-338), and the whole driver is the template's batch path with the prefix mode
  dropped — the "template's proven pattern" claim holds.
- test mode against a real cmake-generated CTestTestfile (my probe under review/fakebuild2): the
  listing keeps all 11 qsa names, filters `other_test`, and the target map dedups to the 7 real
  executables (`qsa_merge_daily_parity_default/daily` → `qsa_merge_daily_parity`,
  `qsa_slots_parity_lanecell` → `qsa_slots_parity`, `qsa_select_bench_fp32_tiled/_sm75` →
  `qsa_select_bench`). The listing pre-check is sound: `ctest -N` lists tests before their
  executables exist (probe: "Could not find executable ..." yet still listed), so the unbuilt-suite
  silent-pass the header warns about (ctest exits 0 finding no tests) is genuinely guarded.
- The verdict parser checked against REAL ctest 3.31.6 output, not fabrications: `Passed` → passed,
  `***Failed` → FAILED, exit-77 `***Skipped` → SKIPPED, and all-skipped exits FAIL ("the suite ran
  nothing here"); the `Test\s+#\d+:` regex and the `ctest -N` sed both match the real formats.
- The HIP reconfigure is sound: `enable_testing()` is guaranteed under `SAGUARO_BUILD_TESTS`
  (engines/qfn/CMakeLists.txt:2683-2684 — I confirmed a bare `add_test` without it produces no
  CTestTestfile and ctest finds 0 tests, so this call is what makes `ctest --test-dir` work), the
  sub-build option is `SAGUARO_BUILD_TESTS` (engines/qfn/CMakeLists.txt:135), and reconfiguring in
  place keeps the cache's compiler/arch/ggml settings.
- Bash semantics underpinning `run_driver` (run.sh:376-377): a `VAR=...` prefix on a shell-function
  call IS exported to the function's child processes (probed: the child python sees the var) — so
  `QFN_RUN_ARGS`/`QFN_RUN_ENVS`/`QFN_INSTALL` reach the driver, and from it the engine
  (run.sh:262-273). The fake run's FIRED line proves the arm env reaches the engine in practice.
- Error paths all exit 1 with their messages: no mode, bad mode, `BACKEND=metal`, `MAXNEW=0`,
  both prompt forms, missing config, `dry check` with one arg, `test` with two args.
- No paths outside the repo and no secrets: the script's only absolute path is the run-brief's
  allowed `/opt/llm/saguaro/.venv/bin/python` (with a `python3` fallback, run.sh:131-133); the fake
  config's `cwd` points inside the worktree; writes go only under `OUT` (default
  `scratch/port-poly-indexer-tiled/out`).

**The brief's standing checks:**

- Feature-OFF behaviour: vacuous — no code changed at all (the diff is the scratch script alone), so
  every byte-identical path is preserved by construction; `SAGUARO_SCORES_THREAD=0` remains the
  engine's own default reference arm the script compares against.
- Locks/threads/stdout: the driver has one daemon reader thread feeding one queue (no nested
  acquire of any lock), the two arms run sequentially (no stdout interleaving), and the engine's
  stderr goes straight to its per-arm log file — the unread-PIPE deadlock the header warns about
  (run.sh:269-271) is avoided; the driver's own stderr goes to a separate `.drv` (run.sh:377).
- Generated file: `serve/qfn_engine.py` untouched (not in the diff); the rule is moot — no engine
  source moved, nothing owed to any extractor.
- Tests that really exercise the change: the change IS a card script; its off-card half is what I
  re-ran above, and its on-card half (`test`/`check`/`ab` on a card) is by design the manager's
  gate — the repo's own bitwise parity tests (qsa_scores_parity / qsa_scores_gfx1100_parity /
  qsa_topk_active_parity) are the evidence the survey's P2 card check asks for. The plan-named CPU
  gate was re-run: `nice -n 19 /opt/llm/saguaro/.venv/bin/python -m unittest
  tools.test_repeatable_switches -v` → Ran 5 tests, OK (4.2 s), matching the REPORT's figure. No
  other module is plan-named; none ran.
- Commit hygiene: one named-path commit (49a23e56a), mode 644 like its siblings, zero
  Co-Authored-By/Claude-Session/Assisted-by lines (grep -c = 0), REPORT/PLAN left uncommitted per
  the plan.

## GPU tests left to the manager (none run here — no GPU, no engine, no nvidia-smi)

Per the REPORT §6 and the script's header, per class:

1. `run.sh build` — CUDA `ARCH=75` (T4), CUDA `ARCH=61` (single-P40 QFN build; needs a CUDA 12.x
   toolkit — build.py refuses CUDA 13 for Pascal), HIP `ARCH=gfx1201` (RX 9070 XT). No nvcc/hipcc
   compile was run in the task (none owed: no code changed), so the builds are the compile gate.
2. `run.sh test` — per class: CUDA registers qsa_scores_parity / qsa_topk_active_parity /
   qsa_slots_parity(+lanecell) / qsa_merge_daily_parity(default/daily) / qsa_select_bench
   (+_fp32_tiled, _sm75) and qsa_pattn_parity on a P40-class build; HIP (after the script's
   in-place reconfigure) runs qsa_scores_gfx1100_parity --full — the survey's P2 on-card bit-test —
   and qsa_select_bench(+_fp32_tiled).
3. `run.sh check` — per class: the exactness A/B (greedy tokens identical, exit 2 on any
   difference). On gfx1201 the prompt must be >= ~65.5K tokens or the =1 arm falls back to the warp
   kernel (the script warns; the missing firing line proves it). On T4/P40 the CUDA path logs no
   firing line by design — qsa_scores_parity is the bitwise evidence there.
4. `run.sh ab` — per class: the speed grade; on a P40 expect NEU (the measured +1..3% at 30-60K
   tokens is under the house bar, qsa_select.cu:1922-1924). Mac Metal: NOT APPLICABLE (qsa_select.cu
   is CUDA/HIP source; the Metal build carries its own qsa*.metal kernels PR 563 leaves alone).

## Reviewer run notes

Read-only review; the only file written or committed is this one (force-added past the shared
info/exclude that names REVIEW-RESULT.md, the house way — e15a6a4eb / 0af1ca3d0 / 3859576e7).
Relative paths only; no cd, no git stash, no pkill -f/pgrep -f, no sub-agents. No GPU, no engine,
no nvidia-smi, no CUDA/HIP binary built or run; the only executions were bash -n, the script's dry
modes, the fake-engine check/ab re-runs, my ctest probes under scratch/port-poly-indexer-tiled/review/,
and the one CPU unittest module above. Temp files and command output stayed under
scratch/port-poly-indexer-tiled/review/. No paths outside the worktree were read, listed or
written; no secrets. No attribution lines.