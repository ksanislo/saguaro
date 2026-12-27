# REPORT-pr-53-review-142 - PR #53 (P40 prompt attention with an integer query), reviewed on saguaro/q1-int-141l

CPU only: no card run. One pull request reviewed: #53 (two author commits, `a76943bf25` + `9cac3112cc`),
merged `--no-ff` as `2481828127` with the authors' commits as they are.

## Verdict

**PR #53: TAKE WITH OUR FIXES.** The code is sound: the kernel's arithmetic checks out by hand against the
sm_61 intrinsic semantics (below), the default `"exact"` is today's path bit for bit, the setting is opt-in
per RULES (OFF until measured), and it stands with the other answer-changing options in config/quality.toml.
One fault - the new key's reader validation had no test pinning it - fixed in our own commit `840ca8ffb7`
(test-only; no author commit rewritten). A second, latent fault (capture.cpp hardcodes the QSA granule) is
noted below, not fixed: it is in EXCLUDE_FROM_ALL test tooling, cannot occur with the production shape
(page_size is 4 in every build), and a fix would have no CPU test. The setting must stay `"exact"` by
default until the manager's card runs below measure it.

## The plan's three questions

1. **Is "exact" bit for bit today's path on every card and build?** Yes.
   - Default `"exact"` -> `query_bits()` returns 0 -> `run_batches(0)` -> the same `ps_score_x_kernel` /
     `ps_value_d4_kernel` launches as before (engines/qfn/src/kernels/cuda/qsa_pattn.cu:592-643, 658-673).
   - The card gate is equivalent: old `sm6x_device()` returned `cc == 6`; new `qsa_pattn_batch` tests
     `cc / 10 != 6` - the same set {60, 61}. `device_cc()` is strictly more conservative on an attribute
     query failure (returns 0 -> declined -> the caller's decode loop, as before).
  - Non-Qwen4 geometry (Qwen3.8-Flash-Next, G 12): `bits` is 0 by the compile-time `SAGUARO_KGEO_QWEN4`
    test, and `run_batches` declines `bits != 0` there anyway (qsa_pattn.cu:606-610).
  - HIP, Mac, sm_75+ builds: `qsa_pattn.cu` compiles the three stubs (including the new
    `qsa_pattn_batch_int`, qsa_pattn.cu:675-682); the Mac build does not compile the file and nothing it
    compiles calls the new entry (prefill.cpp:4850-4856 is guarded `!SAGUARO_GPU_METAL`). `tools/check_non_linux.py`
     passes here: 643 entry points declared, 565 called, all defined in CUDA, HIP and Metal - the PR's figures.
2. **Does the setting stand with the other answer-changing options (config/quality.toml), clearly named?**
   Yes. It has its `[[setting]]` row (kind `rounding`, default `"exact"`, config/quality.toml), its entry in
   `tools/quality_check.py`'s REQUIRED, a `config/settings.toml` entry (three choices, `env = false`, rule
   PLAT-1 like `sm61_dense_mmq`), the generated docs/SETTINGS.md row, and no measurement (the page shows it
   "not measured" until a card run records one). `tools/quality_check.py` passes: 10 settings, 7 measurements.
   The name follows `sm61_dense_mmq`'s pattern.
3. **Is kl_gate.py worth keeping beside kl.py, or confusing?** Keep it. It judges a different thing than
   `kl.py compare`: the distance to the BF16 model, setting-on minus setting-off, prompt by prompt, with an
   off2 repeat arm and a "the switch changed nothing" catcher - none of which `kl.py compare`'s against-a-base
   rule can express. It is labelled its own script in its docstring and in the PR body, and its no-argument
   self-check passes here (4 cases, exit 0). The confusion risk (two quality scripts in tools/qfn/) is real;
   whether it becomes a project rule is Ken's decision, not this PR's.

## Step 2 - the review, as a stranger

- **What it does / every caller.** The one production caller is prefill.cpp:4852 (`qsa_pattn_batch`, gated on
  `pattn_mode()`); `qsa_pattn_batch_any_arch` and the new `qsa_pattn_batch_int` are test entries only. The
  setting is read once through `query_bits()`'s function-local static (thread-safe initialization) after
  `publish_kernel_switches` (generate.cpp:2529) - before any prompt read.
- **Threads.** `run_batches` is stateless; the statics it touches (`cc[64]`, `warned`, `once`) are safe or
  benign. The layer-split stages that call prefill on their own threads are unaffected. One shared way for
  one and many chats: `run_batches` batches the chunk's `n_q` queries however the scratch holds them.
- **Failure.** Validation declines fall back to the exact kernel, then to the caller's decode loop; a launch
  failure mid-batch is reported once and the exact kernel re-runs the whole chunk (scratch is overwritten).
  A wrong setting value stops the engine at load (settings_file.hpp:421-426) and the server stops it first
  (the schema's choices, via `qfn_settings_args`).
- **Saved chats of older versions.** The setting is not persisted in sessions; a restored chat is re-read
  under the current setting. An old saved session's non-finite k_scale reads as 0 in the new kernel exactly
  as in the exact one (qsa_pattn.cu:524-526 mirrors stage_rows), and accuracy_test's synthetic case pins it.
- **CUDA.** Compiled only in a pre-sm_75 build. sm_60 (P100): `__dp2a` is excluded by
  `__CUDA_ARCH__ >= 610` (qsa_pattn.cu:477-479) and `qsa_pattn_batch_int` declines `device_cc() < 61`;
  `STRATA_DP4A` has the bit-exact vmad fallback for sm_60. sm_61/70 compile the full path. Verified by
  building for 60;61;70 (below).
- **The kernel's arithmetic, checked by hand.** `__dp2a_lo/_hi` pair two int16 query values with the two
  int8 key codes of the same word half (sm_61_intrinsics.h:89-113) - the word packing matches
  (quantize_kernel writes 2 values per 16-bit word, little-endian; dot16 pairs word j's halves with
  kw[j]'s halves). The QInt lane/slot/head layout is consistent between writer and reader: slot i of lane
  L holds head `4*(L>>4) + (i ^ (L&3))` on both sides, and the XOR identity `H(L^n, s+n) = H(L, s)` makes
  group_score's shfl tree sum one head's 64-value group exactly. The step[] write/read indexing agrees
  (step[i] = head `4*(i>>4)+(i&3)`, group `(i>>2)&3`). Integer sums cannot overflow int32 (64 x 32767 x 127
  = 2.7e8 < 2.1e9; 8-bit 1.0e6). The scratch layout (queries behind the blocks, `per_q` grown by
  `qint_floats`, 16-byte alignment static-asserted) is correct, and the empty-chunk / masked-cell / row-0
  reads match ps_score_x_kernel's behaviour. The author's card tests (parity --bits 364 cases x2 against a
  CPU reference, pattn_int_test on 30 captured batches) agree with this reading.
- **The --wrap capture tool.** The mangled name in CMakeLists.txt:1565 matches the dispatcher symbol in the
  built library (`nm libstrata_kernels.a`), so `PATTN_CAPTURE` would intercept the production call;
  capture.cpp itself syntax-checks clean with the strata target's flags.

## Step 3 - builds, tests, and the take-out

Builds (nice -n 10, -j 6):

- CPU (no CUDA/HIP, engines/qfn standalone, SAGUARO_BUILD_TESTS=ON): `settings_file_test` builds.
- CUDA: **deviation, with reason** - the plan named /usr/local/cuda-13.1/bin/nvcc, but CUDA 13 dropped
  Pascal (`--list-gpu-arch` starts at compute_75; engines/qfn/CMakeLists.txt:501 says CUDA 13 fails the
  compiler test for sm_60/70), so the changed code - which compiles only under SAGUARO_PRE75_BUILD - cannot
  be compiled with it at all. Built with the toolchain the repo provides for exactly this
  (`/data/llm/toolchains/cuda-12.9-pip/root/bin/nvcc`, "for sm_61 builds", CUDA 12.9.86),
  `-DCMAKE_CUDA_ARCHITECTURES=60;61;70`: targets `qsa_pattn_parity`, `pattn_int_test` (with
  `strata_kernels`): 93 build steps, exit 0. `qsa_pattn.cu` compiled in both geometries (Flash-Next and
  Qwen4) x 3 archs with no warning of its own (the log's 922 warnings are nvcc's stock pre-sm_75
  deprecation notice on every .cu and a pre-existing s2_gemv_quads.cu one). Not run - no card here.
- `engines/qfn/tests/cuda/pattn_int/capture.cpp`: `-fsyntax-only` with the strata compile line: clean.

Tests run (one at a time), all on the merged branch:

| what | result |
|---|---|
| `settings_file_test` (built above) | pass - includes our 3 new refusal cases (step 5) |
| `tools.test_settings_schema` | 49 tests, OK |
| `tools.test_cfg7_completeness` | 15 tests, OK |
| `tools.test_quality_check` | 27 tests, OK |
| `tools.test_setting_measurements` | 21 tests, OK |
| `tools.test_settings_readers` | 19 tests, OK |
| `tools/quality_check.py` | OK - 10 settings, 7 measurements |
| `tools/gen_settings_doc.py --check`, `tools/gen_env_switch_table.py --check` | exit 0 |
| `tools/check_env_ban.py` | OK - 3168 reads, all in the allowlist |
| `tools/qfn/kl_gate.py` (self-check, no arguments) | exit 0 - 4 cases as the script expects |
| `tools/check_non_linux.py --ggml-dir <the pin>` | exit 0 - 643 declared, 565 called, all defined in every backend (the PR's figures) |
| `tools/check_hip_compat.py` | exit 0 |

Take-out - the change removed, the tests must fail (each reverted file restored afterwards; tree clean):

| taken out | result |
|---|---|
| `settings_file.hpp` + `kernel_settings.hpp` (the reader and the store) | `settings_file_test` fails to compile: "no member named 'sm61_pattn_scores'" (2 errors) |
| `tools/settings_schema.py` (BLOCK_READERS) | `tools.test_settings_readers`: 3 of 19 fail |
| `config/settings.toml` | `tools/quality_check.py`: "FAIL: setting 'sm61_pattn_scores': the key is not in config/settings.toml" |

The tests pin the change, as the plan requires.

## Step 4 - the HIP check

Configured once through `tools/hip_syntax_check.py`'s own `prepare`/`run_configure` (rocm-7.1-syntax,
llama.cpp-3cf03257, gfx1201; 673-entry compile database under scratch/hip-syntax) and stopped there - the
full 668-file sweep belongs to the integration run. Of the files the branch changed, only
`engines/qfn/src/kernels/cuda/qsa_pattn.cu` is compiled by the HIP build (the stub branch plus the two new
includes); its two recorded compiles pass `-fsyntax-only`. The rest have no HIP part: `qsa_pattn_parity.cpp`
and the pattn_int tests are CUDA-only test targets absent from the HIP configure; the .py/.toml/.md files
are not compiled; the changed headers (`kernel_settings.hpp`, `settings_file.hpp`, `qsa_pattn.hpp`) are
plain host headers carried inside qsa_pattn.cu's compile, which passed.

## Step 5 - the fault, fixed in our own commit

**Fault (fixed, `840ca8ffb7`): the new key's reader validation had no test.** settings_file_test.cpp's
refusal suite carries a wrong-type or wrong-value case for every other typed key ("the schema's types and
ranges, per key"); PR #53 added `sm61_pattn_scores` with its validation (settings_file.hpp:421-426) and no
case. Without one the validation could regress with every test passing, and a standalone
`saguaro generate --settings-file` run would silently read a typo'd value as `"exact"` (query_bits maps an
unknown value to 0) instead of refusing the config as CFG-1 requires. The fix adds three cases (wrong
choice, number, bool). Proven both ways: with the reader's check temporarily neutered the test fails with
exactly the 3 new FAILs; with the real reader it passes.

**Fault (noted, not fixed): capture.cpp hardcodes the QSA granule.** engines/qfn/tests/cuda/pattn_int/
capture.cpp:53 and :57 write `id / 4`, `id % 4`, `* 4 + id % 4` and size the page-table read `max_id / 4 + 1`
- the granule 4 typed in, while the hooked entry receives `const QsaShapes& s` and never reads `s.page_size`.
The row formula must mirror cell_row's `(page * n_kv_heads + kvh) * page_size + cell % page_size` with the
pool's own page_size (qsa.hpp calls 1 "a legal unpaged configuration"). Latent today: every build's page_size
is 4 (qsa_real_shapes), and the file is EXCLUDE_FROM_ALL capture tooling no CPU test can exercise - so a fix
here would carry no test, and the plan's step 5 asks for one. Recommend a follow-up on the capture tool.

## Step 6 - the unmeasured claims, and the card test that would prove each

The PR's own "Not tested" list, each with the card test and its pass rule (RULES: a card run must show
exactly this):

1. **The speed claim** (+2.0/+2.3/+1.7 % dp2a, +3.1/+3.3/+2.7 % prompt reads, decode unchanged): the
   author's protocol through `tools/qfn/speed.py` on the P40s at the 125 W cap - 8K / 33.9K / 153.3K prompts,
   at least 3 fresh-engine runs per cell, `sm61_dense_mmq` on as in the PR. **Pass rule:** each choice's mean
   read speed at least +1.5 % over `exact` and within the author's 0.3 % run spread; decode step time within
   +/-1 % of `exact`; one `saguaro pattn: sm61_pattn_scores=...` line per engine, no `launch failed` line.
2. **The quality claim** (`kl.py compare` FAIL for both choices, KL 0.0607 / 0.0672; `kl_gate.py`: dp2a PASS,
   dp4a FAIL): `tools/qfn/kl.py compare` against `exact` on `kl-set-qwen4.json` + the depths set, then
   `tools/qfn/kl_gate.py` on the 9 prompts. **Pass rule (it proves the claim's honesty, not the setting's
   quality):** both choices FAIL kl.py's limits (KL < 0.01, same top-1 at 98 %); kl_gate exits 0 for dp2a and
   1 for dp4a with the 8K yaml prompt over +0.007.
3. **"`exact` is bit for bit" on the fleet's cards:** `qsa_pattn_parity` and `qsa_pattn_parity --qwen4` on
   each P40. (The T4s are sm_75: the kernels are not compiled there, the entries decline and the tests SKIP
   with 77 - that SKIP is the expected result, and the prompt path there is the tensor-core one, untouched.)
   **Pass rule:** exit 0, "0 differ", nonzero outputs present (468 cases each).
4. **P100 (sm_60) keeps the exact kernel:** no P100 is in the target fleet (RULES names T4, P40, 9070 XT),
   so this stays a code-level guarantee (`device_cc() < 61` declines; the dp2a guard). If a P100 ever appears:
   an engine with `sm61_pattn_scores = "dp4a"`. **Pass rule:** no `sm61_pattn_scores=` log line, answers
   identical to the default run.
5. **Qwen3.8-Flash-Next keeps the exact kernel:** an engine on a P40 with a Flash-Next model and the setting
   on. **Pass rule:** no integer-query log line (`run_batches` declines a non-Qwen4 shape), answers identical
   to the setting off; `qsa_pattn_parity --bits 8/16` on the Flash-Next build SKIPs (77).
6. **One card alone (and a mixed pair):** a 1 x P40 engine with the setting on. **Pass rule:** the engine
   loads, the log line appears once, the prompt reads complete, no `launch failed` line. A mixed pair is not
   in the fleet; by the code the per-chunk path is the same, and this test would show it.
7. **Other model files (only UD-Q6_K measured):** `kl.py compare` and `speed.py` on Q4_K_XL. **Pass rule:**
   the same verdict shape as Q6_K (both choices FAIL against `exact`; read speed at least +1.5 %).
8. **AMD:** the `qfn-hip-compile` job and the HIP parity tests on the 9070 XT (`tools/qfn/build_hip.sh`).
   **Pass rule:** the compile job passes; the setting changes no AMD answer (qsa_pattn is a stub there):
   chat answers identical with the setting on and off.
9. **Mac and Windows:** `macos.yml`, `windows.yml`. **Pass rule:** the builds pass.
10. **The "Speed and accuracy" page's measurement rows:** `kl.py compare --record` and `speed.py --record`
    after 1-2. **Pass rule:** `tools/quality_check.py` passes with the new rows, each keyed and sourced.

**GPU tests left to the manager** (built here, not run - no card on this host): `qsa_pattn_parity` (all four
modes), `pattn_int_test --bits 8/16` (with captures from `strata_pattn_capture`, `PATTN_CAPTURE=DIR`; the
capture target itself was not built - a full-engine EXCLUDE_FROM_ALL build), the `kl.py` / `kl_gate.py` /
`speed.py` engine runs, `qfn-hip-compile`, `macos.yml`, `windows.yml`.

## Changed files (ours, on top of the merge)

- `engines/qfn/tests/core/settings_file_test.cpp` - 3 refusal cases for `sm61_pattn_scores` (commit
  `840ca8ffb7`). Nothing else changed; the authors' commits are untouched. scratch/ holds the build trees
  and logs (git-ignored).

## Open questions

- Whether to fix capture.cpp's hardcoded granule as a follow-up (step 5's second fault).
- Whether `kl_gate.py` becomes a project rule or stays the PR's script (Ken's decision).
- The P100 and Flash-Next card tests (items 4-5) have no card in the fleet; the code guarantees stand until
  one appears.
- The PR's second commit (the quality.toml row) is droppable by its own account; it is correct and every
  check passes with it - keep it.