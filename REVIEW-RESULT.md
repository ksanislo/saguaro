# Review: PR1243 opt-in (15a262bc8..52225e9fe) - MERGE-WITH-NITS

MERGE-WITH-NITS. The port is faithful, off really is today's path, the guards and the pairing are right,
and the CPU-testable half is genuinely tested; every finding below is a nit or an information line. No
correctness bug found in the engine diff, and nothing here blocks the merge. The branch's own open risk is
unchanged: no compiler ever saw the new HIP code on any machine (see GPU list).

## What was verified (with the check, not the assertion)

- **The port is upstream's, minus the four intended deltas.** I regenerated the upstream diff from the
  local branch (`git diff 53885cef...pr-1243 -- src/ds4/ds4_gguf.cu`) and diffed its added lines against
  the branch's: identical except (1) `MAYA_DS4_MXFP4_WMMA_FP8` -> `SAGUARO_DS4_MXFP4_WMMA_FP8`
  (src/ds4/ds4_gguf.cu:1294), (2) the default flip `v == nullptr || strcmp(...)` -> `v != nullptr && ...`
  (:1295, unset is now mode 0), (3) the log prefix `saguaro ds4:` (:1308, matching :35/:40/:1377), (4) the
  four comment lines above `fp8_wmma_mode` (:1288-1291). Same for tests/ds4_gguf_test.cu: added lines
  identical up to the renames, the same opt-in flip in the mirror (:540-541) and two comment lines.
  No `MAYA_` spelling beyond build macros survives in the two C++ files or docs/SETTINGS.md (asserted by
  tools/test_ds4_w4a8_switch.py:430-440; independently grepped - clean).
- **Off means today's engine.** Unset / `0` / junk returns 0 at ds4_gguf.cu:1295-1296 and :1300 returns
  before `cudaGetDevice`, so an off run queries nothing and prints nothing; the off arm launches the exact
  kernel + argument list the PR replaced (`mx_set_wmma_kernel<true|false>, grid, kThreads, 0, s, k` at
  :2098/:2163), `tc_ok()` is still called once per site (:2089/:2154) with the F32 `else` kept (:2100-2102,
  :2165-2167). A CUDA build sees none of it: the kernel and the switch sit inside the `#if defined(MAYA_USE_HIP)`
  region opened at :1038 and closed at :1314, and the sites' `#if !defined(MAYA_USE_HIP)` branch launches
  `mx_set_tc_kernel` as before (:2090-2091, :2155-2156). This is asserted by a real preprocessor walk plus
  two host compiles of the *extracted real text* (tools/test_ds4_w4a8_switch.py), which I ran (20 tests, OK).
- **The mode-2 pairing is on the OTHER role, as it must be.** `mx_role(lay, gu)` = MXFP4 of role `gu ? 0 : 2`
  (:1650); each site returns early when its own role is low-bit (:2038, :2109), so `fp8 == 2 &&
  mx_role(sa.lay, false)` in set_gate_up (:2095) and `&& mx_role(sa.lay, true)` in set_down (:2160) each test
  the other role: BF16 H is written iff the paired reader will read BF16; mixed-format layers fall to F16
  (mode 2) or keep FP16 H (mode 1). Light/heavy rows split consistently: the FP8 kernel skips exactly the
  `skip_le` experts the light kernels took, both roles compute skip from the identical predicate
  (ds4_iq.cu:2046-2052), so no BF16 kernel ever reads an FP16-written light row.
- **Nothing else moves when off.** The only un-gated behaviour change is test-only (bench's prompt-set line
  now printed by `bench_mx_prompt` as `MXFP4 prompt 32 experts ...`, tests/ds4_gguf_test.cu:1928); grepped -
  nothing in tools/, serve/ or docs/ parses the old `bench prompt set:` line. serve/qfn_engine.py and
  serve/server.py are not in the diff at all (last touched pre-branch at ae3d682db), so no
  extract_qfn_engine.py run was owed. No config and no saguaro.py path pins the switch (tested at
  tools/test_ds4_w4a8_switch.py:455-460; re-grepped).
- **Threads / stdout.** No new locks; the switch's device cache (:1298-1311) is the same relaxed-atomic
  check-then-store the neighbouring `tc_ok()` (:1322-1340) already ships; the log line is one fprintf to
  stderr (:1308-1309), single-line, printed at most once per device per process in practice.
- **The KL run** (tools/card_tests/ds4_w4a8_kl.sh + .py) reuses the tree's proven shapes: the test-copy
  handling (own --session-dir, api_key dropped) mirrors park_beside.sh:129 and lost_read.sh:99; the switch
  really reaches the engine because serve/server.py:3224 forwards the config's `env` into the child; the
  read-line regex (ds4_w4a8_kl.py:51-52) matches the engine's actual print
  (engines/qfn/src/dsv41/ds4_main.cpp:922, `%.0f ms (tok/s)`); `temperature 0` and `TOP=20` match
  park_build.make_body and serve/server.py:970. The KL estimator is a coarsened-distribution KL (shared
  tokens + one shared rest bucket, ds4_w4a8_kl.py:76-104) - non-negative by the joint convexity of
  x log(x/y), and non-negative behaviour is pinned by tests.
- **Hygiene.** Six commits, one per plan step (plus one docs correction - see nit 1), no
  Co-Authored-By/Claude-Session/Assisted-by lines; REPORT-*.md tracked (force-added, as the siblings).
  No secrets, no paths outside the repo in any new file; everything the KL run writes lands under its
  --out folder. Commits touch only the eight files the diffstat lists.
- **CPU checks run here, one at a time** (no GPU touched): tools/test_ds4_w4a8_switch.py Ran 20 OK;
  tools/card_tests/test_ds4_w4a8_kl.py Ran 26 OK; tools/test_card_tools.py Ran 7 OK;
  tools/check_hip_compat.py clean; `bash -n tools/card_tests/ds4_w4a8_kl.sh` clean. Matches the coder's
  report.

## Findings, by severity

Low (nits, no code change demanded):

1. **REPORT table misses one commit.** REPORT-pr1243-ds4-amd-w4a8.md:9-15 promises "commit by commit" but
   omits `0903b59f5` (the SETTINGS-row correction between 3d29ab99c and the report). The row itself is now
   correct (docs/SETTINGS.md:2043 says mode 1 covers mixed-format layers, which matches ds4_gguf.cu:2097);
   the table just under-records the branch. Fix on the next touch of the report, not worth a commit of its own.
2. **A benign first-call race can print the log line twice.** In `fp8_wmma_mode` (src/ds4/ds4_gguf.cu:1301-1310)
   two threads launching the first set on one device can both see `k == 0`, both query properties and both
   fprintf. Same pattern as `tc_ok()` (:1325-1338) minus the print; worst case is a duplicated
   informational line, no wrong decision (both store the same k). Upstream's code as-is.
3. **`check_hip_compat.py` now emits a SyntaxWarning on every run** - `eval("__has_include( )")` inside its
   `_eval_if` (tools/check_hip_compat.py:155) triggered from a `#if __has_include(...)` line in
   src/ds4/ds4_main.cpp. Pre-existing (that file is untouched by this branch, and the checker still passes);
   noting it so it is not blamed on this PR. A `defined(...)`-style guard or an eval try-block would silence it.

Informational:

4. **E8M0 exponent edge on non-finite inputs** (ds4_gguf.cu:1232-1235): a `peak` of inf gives `exponent` 255
   and `(254u - exponent)` wraps, so `inv` is garbage; requires already-corrupt activations and is upstream's
   arithmetic verbatim - flag upstream if it ever matters, not ours to diverge over.
5. **The test's new boundary rows also feed the off-path digests** (tests/ds4_gguf_test.cu:565-569: zeroed,
   2^-15, 0.875 and 0.8759765625 blocks). Test-only, upstream's own design, and the digest lines are new
   output anyway - but the manager diffing `WMMA_DIGEST` values should expect ours to match the off arm of
   upstream's build only if upstream's base had the same xs fill (it does - it is in the same ported hunk).
6. **Which quant the KL run measures is still the coder's open question 1** (REPORT:171-175): on an IQ2_S
   placement mode 2 never engages and the on arm answers identically - the script cannot tell a quant from
   the exe name (ds4_w4a8_kl.sh:77-87). The manager must run it against a paired-MXFP4 placement or the
   PASS/CHECK means nothing for this switch.

## GPU / card-machine list (not runnable here - no nvcc, no ROCm clang, cards busy; already in the coder's report)

1. CMake build of `saguaro-ds4` for CUDA sm_75 (`-DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON
   -DCMAKE_CUDA_ARCHITECTURES=75`): proves the CUDA branch is textually and compilationally untouched.
2. `tools/hip_syntax_check.py` for **gfx1201** (the new FP8 builtins
   `__builtin_amdgcn_cvt_pk_fp8_f32`, `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` - never before
   compiled by this tree) and **gfx1100** (the kernel's `__builtin_trap()` non-gfx12 branch still compiles).
3. `ds4_gguf_test` on the card: default (off) run, then `SAGUARO_DS4_MXFP4_WMMA_FP8=1` and `=2` runs of
   `--mx-prompt` - the arithmetic check of the new kernels, incl. the `WMMA_DIGEST` / `LIGHT_DIGEST` /
   `BF16 FP8 code changes` lines and the light-eligibility mirror; `--bench-mx-prompt` for speed.
4. `tools/card_tests/ds4_w4a8_kl.sh` with `ARMS="off floor on"` on the 9070 XT, per the coder's how-to
   (REPORT:85-120): only a PASS licenses `SAGUARO_DS4_MXFP4_WMMA_FP8=2` in the AMD config; the tree ships
   the switch off regardless.
