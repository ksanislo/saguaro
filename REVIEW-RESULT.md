# Review: MP2 - the QFN engine on Metal refuses --batch (git diff 50582ac95..81947a5a2)

MERGE-WITH-NITS

Reviewed 3b0df8469 (gate + header + test + CMake), 40ba25e5d (saguaro.py config-write check), 81947a5a2 (report).
No code edited here: read-only checks plus the plan-named test modules re-run on this box. Verdict: the fix is
correct, minimal and does what the plan and audit B8/P0 ask; the nits are one overstated report sentence and
inherent test-coverage edges, none blocking.

## What was re-checked, and holds

- **Feature OFF byte-identical**: off Metal `batch_gate::off_reason` (engines/qfn/include/strata/program/batch_gate.hpp:17-22)
  is the old ternary - same order, same words - and the added `batch == 0` short-circuit (batch_gate.hpp:17) cannot
  fire because the caller guards `o.batch != 0` (engines/qfn/src/program/generate.cpp:6000). saguaro.py's non-metal
  start keeps the old keep-and-write shape exactly (saguaro.py:5208-5210).
- **The Metal arm compiles where it matters**: `SAGUARO_GPU_METAL=1` is PUBLIC on strata_gpu_metal
  (engines/qfn/metal/CMakeLists.txt:62) and reaches the Metal `strata` target's compile of generate.cpp through
  strata_metal_host/strata_metal_kernels (engines/qfn/metal/CMakeLists.txt:122-135); no other build defines the
  macro, so CUDA/HIP/SYCL see the old chain.
- **The claimed driver chain is real**: `batch_slots=` is said only with slots
  (engines/qfn/src/program/generate.cpp:13404), a 0-slot engine makes the driver print "one at a time (its log
  says why)" (engines/qfn/serve/server.py:1350-1353, untouched), and --bench keeps its not-measured row
  (tools/maya_bench.py:754,780). The B8 shape (metal_compat carve -> claimed slots -> _Exit(86) stubs,
  engines/qfn/metal/src/engine/missing.cpp:3,22) cannot start: o.batch is 0 before the carve (generate.cpp:6047),
  init_slots and the INFO line, all of which key on `o.batch > 0`.
- **Generated file clean**: serve/qfn_engine.py is not in the diff; re-running tools/saguaro/extract_qfn_engine.py
  rewrote it byte-identical (cmp clean, git status clean) - no INFO word changed, no hand edit.
- **Tests exercise the change**: engines/qfn/tests/program/batch_gate_test.cpp rebuilt here standalone
  (`g++ -std=c++20 -Wall -Wextra`, 26 checks OK) and through its ninja target in the plan's CUDA configure
  (`ninja -C scratch/b-qfn batch_gate_test`, registered under SAGUARO_BUILD_TESTS at engines/qfn/CMakeLists.txt:360-362);
  it binds - against a header copy with the `if (metal)` line removed the test fails
  ("FAIL: Metal: --batch is off, said in the one honest reason", exit 1). `ninja -C scratch/b-qfn saguaro-qfn`:
  no work to do, binary linked - the generate.cpp hunk compiles clean through the full CUDA build. py_compile on
  saguaro.py OK.
- **Locks / threads / stdout**: the engine's refusal is one fprintf(stderr) in main() (generate.cpp:6011) before
  any slot or thread exists; saguaro.py's is one warn() line on the start thread (saguaro.py:5212). No lock is
  acquired or nested anywhere in the diff.
- **Config writers (step 2) verified**: no `parallel` string in engines/qfn/metal/setup_mac.py; set_up_qfn_metal
  (saguaro.py:8796, config written at :8913 with `"backend": "metal"`, so server_command's metal check sees it)
  writes none; write_config_qfn is unreachable on metal (diverted at saguaro.py:8622-8623); write_config already
  skipped --parallel on metal (saguaro.py:4253). server_command:5208-5212 is the only live writer and now refuses.
- **Housekeeping**: no Co-Authored-By / Claude-Session / Assisted-by trailers in the three commits; no secrets
  and no absolute paths outside the repo in any added code line (the only /opt reference is prose in the report);
  working tree clean.

## Findings by severity

**LOW 1 - the report's --batch-mtp inertness sentence is too broad.** REPORT-mp2-metal-batch-refusal.md:32-34 says
every later use of `batch_mtp` sits in a `for (b < o.batch)` / slot loop or an `o.batch > 0` term. The verifier's
row-cap argument does not: `ver.init(..., batch_mtp ? kVerifyMaxT : std::max(o.spec, std::min(o.batch, ...)))`
(engines/qfn/src/program/generate.cpp:10680-10681, stage twin at :10593-10594) reads bare `batch_mtp`. Reachable
only on Metal when the user also passes `--batch-mtp --mtp <file> --spec >= 2` with `--serve --batch N`: the
--batch-mtp gate (generate.cpp:5960-5981) runs before this one and stays satisfied, so batch_mtp survives while
o.batch goes to 0, and the serve verifier initializes with kVerifyMaxT rows instead of --spec. Consequence is a
row-buffer/graph sizing difference (or at worst a clean serve-init refusal with a message) - no crash loop, and
strictly better than the pre-change `_Exit(86)` path; the natural follow-up is the report's own open question 4:
refuse `--batch-mtp` under SAGUARO_GPU_METAL in its own gate, which makes the sentence true. Not blocking.

**NIT 2 - the Metal half of the wiring is compile-checked by eye only.** The `#if defined(SAGUARO_GPU_METAL)`
on_mac constant (generate.cpp:6003-6007) and the two adjacent bool arguments at generate.cpp:6008
(`off_reason(on_mac, o.serve, ...)`) could be swapped without a compile error; here they are in the header's
declared order (batch_gate.hpp:16). The header rule binds to its test (mutation above), the generate.cpp call
site has no GPU-free test - the report says so and B9 (no CI for this engine) is its open question 5; the audit's
macos.yml job would cover the call site for free. Accepted as-is given the plan's "if any" wording.

**NIT 3 - saguaro.py:5211-5212 warns for every metal backend, not only qfn.** A metal GLM config started with
--parallel now gets "not in the Mac build yet" and drops the flag instead of keeping it; consistent with
write_config's precedent ("Metal: one conversation", saguaro.py:4253) and arguably the same bug fixed, but it is
a behaviour change for that family too, and the report files the change only under the qfn story.

**INFO 4 - an old Mac config keeps its stale "parallel" / --parallel** (report open question 3): every start now
pays one engine WARNING + the driver's "one at a time" line, and maya_bench's cfg_places can still ask the 2/4
rounds (tools/maya_bench.py:760), which the driver serves queued rather than batched. Honest steady state, no
crash; left as the report's open question - fine.
