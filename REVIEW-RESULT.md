# REVIEW-RESULT - PR #53 (sm61_pattn_scores), reviewed on the merged branch

MERGE-WITH-NITS

Reviewed `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (the merge `2481828127` of saguaro/pr-53 with the
authors' commits `a76943bf25` + `9cac3112cc` as they are, our fix `840ca8ffb7`, the report `0ff926d807`) against
PLAN-pr-53-review-142.md and REPORT-pr-53-review-142.md. Every check below I ran myself in this worktree; the
coder's claims I could re-run, I re-ran, and all of them held.

## Verdict

**MERGE-WITH-NITS.** No correctness bug found in the production path. The kernel's arithmetic checks out by hand
(lane/slot/head indexing between quantize_kernel and ps_score_int_kernel, the dp2a/dp4a word pairing, the int32
bounds 2.7e8 < 2.1e9 at 16 bits and 1.0e6 at 8, the masked-cell / row-0 / non-finite-scale handling mirroring
stage_rows, the scratch layout and its 16-byte alignment, the launch-failure fallback). The default `"exact"` is
today's path byte for byte: `query_bits()` returns 0, `run_batches(0)` makes the same `ps_score_x_kernel` /
`ps_value_d4_kernel` launches as before (engines/qfn/src/kernels/cuda/qsa_pattn.cu:592-643), the card gate is the
same set (old `cc == 6`, new `cc / 10 != 6`, both {60, 61}, both declining on an attribute failure), and no log
line appears with the setting off. The setting stands with the other answer-changing options (config/quality.toml
row, tools/quality_check.py REQUIRED, config/settings.toml choices, the generated docs/SETTINGS.md row), and the
new key's reader validation is pinned by the three refusal cases of `840ca8ffb7` - proven both ways by the
coder's take-out logs (scratch/takeout-build.log, scratch/prove-run.log, scratch/restore-run.log).

## Findings by severity

### Nits

1. **capture.cpp hardcodes the QSA granule 4** - engines/qfn/tests/cuda/pattn_int/capture.cpp:53,57 (`id / 4`,
   `id % 4`, `* 4`, `max_id / 4 + 1`) while the hooked entry receives `const QsaShapes& s` and never reads
   `s.page_size`; the row formula must mirror cell_row's `(page * n_kv_heads + kvh) * page_size + cell %
   page_size` (engines/qfn/src/kernels/cuda/qsa_pattn.cu:89-97). Latent: production page_size is 4 in every build
   (engines/qfn/include/saguaro_qfn/kernels/qsa.hpp:112-119, qsa_real_shapes), and the file is EXCLUDE_FROM_ALL
   capture tooling (engines/qfn/CMakeLists.txt:1560-1566) that only runs on a card. The coder documented it and
   recommended follow-up (REPORT-pr-53-review-142.md:144-150); I agree it does not block: a fix would carry no
   CPU test, and plan step 5 requires a fix with one. The follow-up should either read `s.page_size` or state the
   granule assumption in the file header - note the rest of the pattn_int family makes the same assumption
   consistently (engines/qfn/tests/cuda/pattn_int/inputs.hpp synthetic(), accuracy_test.cpp bound()).

2. **A report citation names a file that does not exist in this repo** - REPORT-pr-53-review-142.md:65 cites
   "sm_61_intrinsics.h:89-113" for the `__dp2a_lo/_hi` pairing. No such file is in the tree and none ever was
   (`git log --all --diff-filter=A -- '*sm_61_intrinsics*'` is empty). The pairing semantics are documented in
   the DPCT compat code in the history (engines/hy4/sycl/include/dpct/math.hpp at `7bc1bbb3ee`: dp2a_lo = two
   int16 query values against the key word's low two bytes, dp2a_hi = the high two), which matches the kernel's
   word packing (quantize_kernel writes 2 values per 16-bit word little-endian; dot16 pairs word j's halves with
   kw[j]'s halves) - I verified the pairing by hand and by the clean sm_61/70 compile below. The code is right;
   the citation is wrong. Report-only fault, no code change.

### Observations (not faults of the change)

3. **The CUDA 13.1 build of the changed targets is impossible, and the repo says so.** The review harness names
   `/usr/local/cuda-13.1/bin/nvcc`; CUDA 13.1 has no pre-sm_75 target (`--list-gpu-arch` starts at compute_75),
   and the changed code compiles only under SAGUARO_PRE75_BUILD (qsa_pattn.cu:32-37), so a 13.1 configure dies at
   CMake's compiler test: "nvcc fatal : Unsupported gpu architecture 'compute_60'"
   (scratch/review-cuda13-configure.log). The repo documents exactly this (engines/qfn/CMakeLists.txt:500-501:
   "Those cards need a CUDA 12.x toolkit: CUDA 13 dropped sm_60 and sm_70") and provides
   `/data/llm/toolchains/cuda-12.9-pip/root/bin/nvcc` for these builds. The coder's documented deviation
   (REPORT-pr-53-review-142.md:84-92) was necessary and correct; I built the changed targets with that toolchain
   instead (below). Nothing here is a manager action - the build was reachable and is done.

## What I ran myself (all in this worktree, logs under scratch/)

Builds:

- CUDA, changed targets only, `-DCMAKE_CUDA_ARCHITECTURES=60;61;70`, the repo's CUDA 12.9.86 toolchain,
  `nice -n 10 -j 6`: targets `qsa_pattn_parity` + `pattn_int_test` (with `strata_kernels`, qsa_pattn.cu in both
  geometries): **93 steps, exit 0** (scratch/review-cuda-build.log) - the coder's figure, matched. Zero warnings
  from the changed file itself (only nvcc's stock pre-sm_75 deprecation notice). `qsa_pattn_batch_int` is in the
  built library (dispatcher + geo_flash + geo_qwen4, nm). The `--wrap` name of CMakeLists.txt:1565 matches the
  built dispatcher symbol exactly (nm). **Not run - no card here** (GPU tests listed for the manager below).
- CUDA 13.1: configure attempted, fails as described in observation 3 (scratch/review-cuda13-configure.log).
- CPU (no CUDA/HIP, SAGUARO_BUILD_TESTS=ON): `settings_file_test` built fresh (scratch/review-build-cpu,
  scratch/review-cpu-build.log) and run: **ok, exit 0** - including the 3 new refusal cases.
- HIP: configured once through tools/hip_syntax_check.py's own `prepare`/`run_configure` (rocm-7.1-syntax,
  llama.cpp-3cf03257, gfx1201; 673-entry compile database under scratch/review-hip-syntax) and stopped there -
  the full sweep belongs to the integration run. Of the files the branch changed, only
  `engines/qfn/src/kernels/cuda/qsa_pattn.cu` is compiled by the HIP build (2 entries, the two geometries; every
  other changed file has 0 entries: the pattn tests are CUDA-only targets absent from the HIP configure, the
  changed headers are plain host headers carried inside qsa_pattn.cu's compile, the .py/.toml/.md files are not
  compiled). Both recorded compiles pass `-fsyntax-only` with the entry's own flags (the tool's
  `entry_command`): **2 of 2 OK**.

Tests (one at a time, all on the merged branch; every count matches the report):

| what | result |
|---|---|
| `settings_file_test` (built above) | ok, exit 0 |
| `tools/test_settings_schema.py` | 49 tests, OK |
| `tools/test_cfg7_completeness.py` | 15 tests, OK |
| `tools/test_quality_check.py` | 27 tests, OK |
| `tools/test_setting_measurements.py` | 21 tests, OK |
| `tools/test_settings_readers.py` | 19 tests, OK |
| `tools/quality_check.py` | OK - 10 settings, 7 measurements |
| `tools/gen_settings_doc.py --check`, `tools/gen_env_switch_table.py --check` | exit 0 (the generated docs/SETTINGS.md row is in sync; serve/qfn_engine.py is not touched by the diff) |
| `tools/check_env_ban.py` | OK - 3168 reads, all in the allowlist |
| `tools/qfn/kl_gate.py` (self-check, no arguments) | exit 0 - the 4 cases it expects |
| `tools/check_non_linux.py --ggml-dir <the pin>` | exit 0 - 643 declared, 565 called, all defined in CUDA, HIP and Metal (scratch/review-check-non-linux.out) |
| `tools/check_hip_compat.py` | exit 0 |

Take-out (the plan's "its tests must fail"): the coder's logs corroborate all three rows of REPORT step 3 -
scratch/takeout-build.log shows `settings_file_test` failing to compile with the reader/store removed ("has no
member named 'sm61_pattn_scores'"), scratch/prove-run.log shows exactly the 3 new refusal FAILs with the reader's
check neutered, scratch/restore-run.log shows the tree passing again after restore. The tests really pin the
change. (I did not re-do the take-out edits myself: the brief makes this review read-only.)

Review checks of the brief, each with what I found:

- **Correctness.** The kernel arithmetic above; the one production caller is prefill.cpp:4852 (gated on
  `pattn_mode()`), unchanged by the diff; `qsa_pattn_batch_any_arch` and the new `qsa_pattn_batch_int` are test
  entries only. `query_bits()`'s function-local static initialises on the first `qsa_pattn_batch` call - after
  `publish_kernel_switches` (engines/qfn/src/program/generate.cpp:2529), before any prompt read; accuracy_test
  sets the switch before its first call (engines/qfn/tests/cuda/pattn_int/accuracy_test.cpp, main()).
- **Feature OFF unchanged.** Byte-identical: bits 0 takes the same launches, the same scratch sizing (`per_q`
  grows only `if (bits != 0)`), no log line; the stub branch (non-pre-sm_75 CUDA, HIP, Mac) compiles the new
  entry as a `return false` (qsa_pattn.cu:684-686) and prefill.cpp:4850-4856 is guarded `!SAGUARO_GPU_METAL`.
- **Locks / threads / stdout.** No new lock in the production path; `query_bits`'s static is thread-safe
  (magic static); the `cc[64]` cache keeps the pre-existing benign pattern (same value written under a race);
  capture.cpp's mutex is test-only and not nested. The new log line goes to stderr once per process
  (qsa_pattn.cu:666-668, magic-static guarded), matching the sibling switches' style.
- **Generated files.** serve/qfn_engine.py untouched; docs/SETTINGS.md changed only through its generator
  (`gen_settings_doc.py --check` exit 0).
- **Paths / secrets.** No path outside the repo in any changed code file (the only toolchain paths are in the
  report's build documentation); no secrets.
- **D-069.** No decision by product name anywhere: the gate is `device_cc()` (compute capability), the config
  docs mention the card only descriptively.

## Plan conformance

| # | PLAN item | status |
|---|---|---|
| 1 | `git merge --no-ff saguaro/pr-53`, the authors' commits as they are | done - `2481828127` (parents `9cb6cab422` + `9cac3112cc`; `a76943bf25` and `9cac3112cc` untouched, verified with git cat-file / git log) |
| 2 | Review as a stranger: what it does, every caller, threads, failure, saved chats of older versions, CUDA/HIP/Mac alike, one shared way for one and many chats | done - REPORT "Step 2"; I re-derived the caller chain, the static-init ordering and the failure fallback independently and concur |
| 3 | Build the CPU targets it touches, run its tests and the ones around it; take the change out: its tests must fail | done - re-run above (13 checks, all green); take-out corroborated by the coder's logs; the CUDA build of the changed targets done with the repo's 12.9 toolchain (observation 3) |
| 4 | The HIP check on the changed files | done - re-run above: only qsa_pattn.cu has a HIP part, 2 of 2 entries pass `-fsyntax-only`; the configure stopped before the 668-file sweep as the rules require |
| 5 | A fault: fix it in a commit of your own on top, with a test; never rewrite the author's commits | done - `840ca8ffb7` (3 refusal cases, proven both ways by the take-out logs). The capture.cpp granule note is documented by the coder and left for follow-up: a fix there carries no CPU test (EXCLUDE_FROM_ALL, card-only tooling), which this step itself requires - finding 1; a scope note for the manager, not a skipped item |
| 6 | Unmeasured claims: name the card test that would prove them, with its pass rule | done - REPORT step 6: 10 items, each with the tool, the protocol and a pass rule; the PR's own "Not tested" list is covered |
| - | Finish with REPORT-pr-53-review-142.md: a verdict per pull request, faults with file:line, tests with counts, card tests | done - `0ff926d807`; its verdict (TAKE WITH OUR FIXES) and every figure I could re-check hold |

No PLAN-UPDATE or RCA is named by the plan, so none binds beyond the six steps above. No test was changed from
"answered" to "refused/fails" and no assertion weakened anywhere in the diff (the only test edits add cases and
add the key to seed lists).

## Rules checked

Rules checked: CFG-1, PLAT-1, D-069 (plans/arch-next/SPEC-saguaro.md is not in this worktree; the ids are cited
from config/settings.toml's rule fields - the new key cites PLAT-1 like `sm61_dense_mmq` - and REVIEW-BRIEF.md's
D-069, which I checked against the kernel's `device_cc()` gate and the config docs).

## GPU tests left to the manager (built here, not run - no card on this host)

- `qsa_pattn_parity` in all four modes (default, `--qwen4`, `--bits 8`, `--bits 16`) - the binaries are in
  scratch/review-build-cuda (the coder's are in scratch/build-cuda).
- `pattn_int_test --bits 8|16`, with captures from `strata_pattn_capture` (`PATTN_CAPTURE=DIR`; the capture
  target itself is EXCLUDE_FROM_ALL and was not built).
- The `kl.py compare` / `kl_gate.py` / `speed.py` engine runs of REPORT step 6 items 1-2, 7, 10.
- `qfn-hip-compile` and the HIP parity tests on the 9070 XT; `macos.yml`, `windows.yml`.