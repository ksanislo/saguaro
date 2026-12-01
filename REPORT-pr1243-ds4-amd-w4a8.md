# PR1243 (1.2.6) — upstream #1243's RDNA4 FP8 prefill, taken as an opt-in

Plan: `PLAN-pr1243-ds4-amd-w4a8.md`, against `ref/pr1243-eval.md`. Branch `saguaro/q1-pr1243-ds4-amd-w4a8`,
base `15a262bc8`. Nothing here was measured on a card: this PC has no CUDA toolkit and no ROCm clang, and the
KL run is written to be run by the manager, not here.

## What changed, commit by commit

| commit | step | files |
| --- | --- | --- |
| `bf6e269f8` | 1 - the port | `src/ds4/ds4_gguf.cu`, `tests/ds4_gguf_test.cu` |
| `0ac927bcb` | 2 - default off | the same two, plus the `docs/SETTINGS.md` row |
| `9f9a49834` | 4 - the KL run | `tools/card_tests/ds4_w4a8_kl.sh`, `.py`, `test_ds4_w4a8_kl.py` |
| `3d29ab99c` | 3 + the unit tests | `tools/test_ds4_w4a8_switch.py` |
| this file | report | `REPORT-pr1243-ds4-amd-w4a8.md` (force-added: `REPORT-*.md` rides in the common repo's `.git/info/exclude`, the way the sibling reports do) |

### Step 1 — the port

The PR was already in the common repo's objects as the local branch `pr-1243` (base `53885cef`, head
`031c024b`, the two commits `ref/pr1243-eval.md` names), so nothing was fetched across the worktree boundary.
The three-file diff (`git diff 53885cef...pr-1243`, kept at `scratch/pr1243.diff`) applied with `patch -p1 -F5`
at the offsets the eval predicted; `git apply` refused all three, and the docs hunk was written by hand (see
step 2). What landed:

* `src/ds4/ds4_gguf.cu:1165` — `mx_set_fp8_wmma_kernel<GATE_UP, E8M0, BF16>`, the FP8 matrix path, its body
  behind `#if defined(__gfx1200__) || defined(__gfx1201__)` with the `__builtin_trap()` stub otherwise;
* `src/ds4/ds4_gguf.cu:1292` — `fp8_wmma_mode()`, the switch and its per-device card check;
* the two dispatch sites (`:2089` gate / up, `:2154` down) restructured so the HIP branch chooses
  mode 2 → the paired-MXFP4 FP8 kernel, mode 1 → the amax/448 FP8 kernel, anything else → the F16 kernel the
  PR replaced, and the `else` of `tc_ok()` still takes the F32 kernel;
* `tests/ds4_gguf_test.cu` — the PR's half: the independent E4M3 / BF16 reference (`bf16_from_bits`,
  `bf16_reference`, `fp8_round`), the set test's light-eligibility mirror and its boundary rows (0, 2⁻¹⁵,
  0.875, 0.8759765625 per 32 values), the `WMMA_DIGEST` / `LIGHT_DIGEST` / `BF16 FP8 code changes` lines,
  `bench_mx_prompt()` pulled out of `bench()` (`:1893`) and the `--mx-prompt` (`:3234`) and
  `--bench-mx-prompt` (`:3240`) modes.

Renamed to our spelling, with no `MAYA_` alias anywhere (the plan's rule): `MAYA_DS4_MXFP4_WMMA_FP8` →
`SAGUARO_DS4_MXFP4_WMMA_FP8`, and in the test file `MAYA_DS4_NO_LIGHT` / `MAYA_DS4_NO_TC` likewise.
`MAYA_USE_HIP` stays — it is the build macro, in `tools/saguaro/rename_rules.py`'s ALLOW list. The engine's log
line reads `saguaro ds4: GPU%d MXFP4 prefill FP8 WMMA uses ...`, the way `rename_log_prefixes.py` rewrites a
`"ds4: "`. `mx_role(lay, gu)` means the same thing in our tree as at upstream's base (gu → role 0, else role
2), so the PR's paired guard needed no translation.

### Step 2 — the default, and the off-is-identical argument

Upstream's parse is `if (v == nullptr || strcmp(v, "2") == 0) return 2;`: the unset switch means mode 2, on the
card we ship configs for. Ours is `if (v != nullptr && std::strcmp(v, "2") == 0) return 2;` — the unset switch
is mode 0 — and the test file's mirror of the switch reads it the same way, so the card test's expectations
match the engine it tests. The decision and its bar are the ones `ref/pr1243-eval.md` and `docs/UPSTREAM.md` §6
already set: an upstream change that moves answers is opt-in until a KL run clears it, and #1243 moved 2.81% of
the gate / up FP8 codes and 1.73% of the SwiGLU ones upstream, on a screen its author says proves neither a
quality nor a throughput gain.

Why off means today's engine, point by point — and how each point is checked rather than asserted:

1. **the parse**: unset is 0, and mode 0 returns before `cudaGetDevice`, so an off run asks the driver nothing
   it did not ask before and prints nothing new;
2. **the dispatch**: mode 0 falls to `else pdl_launch(mx_set_wmma_kernel<true|false>, grid, kThreads, 0, s, k)`
   — the kernel *and* the argument list of the line the PR replaced, and `tc_ok()` is still called exactly once
   at the same point;
3. **a CUDA build sees none of it**: the new kernel and `fp8_wmma_mode()` sit inside the file's
   `#if defined(MAYA_USE_HIP)` region, so nvcc compiles the same dispatch text as before, only with the
   `#if !defined(MAYA_USE_HIP)` branch taken — a preprocessor walk (not an eyeball) asserts this;
4. **nothing else in the PR runs when off**: the FP8 kernels are HIP-only, mode 2 additionally needs the OTHER
   role to be MXFP4 (the shared BF16 SwiGLU buffer), the test file's changes are test-only, and the one
   behaviour change that is not switch-gated is `bench()`'s prompt-set line, now printed by `bench_mx_prompt()`
   as `MXFP4 prompt 32 experts x N rows ...` — nothing in `tools/`, `serve/` or `docs/` parses that line
   (grepped).

Points 1–3 are the compiled half of `tools/test_ds4_w4a8_switch.py`: it lifts the real `fp8_wmma_mode()` and the
two real dispatch tails out of `src/ds4/ds4_gguf.cu`, compiles them host-only against stubbed CUDA calls
(the way `tools/test_ds4_prompt_skip.py` compiles the engine's `yoco_layer`), and asserts the mode for
unset / `0` / `1` / `2` / `3` / empty on gfx1200 / gfx1201 / gfx1100 / gfx1151, the device-cache
behaviour (five calls, one properties query, one log line), that a device which cannot be asked or sits outside
the 64 cached ones is 0, that the off launch string equals the pre-PR line, that the mode-2 launch needs both
roles MXFP4 while mode 1 does not, and that the CUDA-branch text contains neither `mx_set_fp8_wmma_kernel` nor
`fp8_wmma_mode`. 20 tests, OK.

The `docs/SETTINGS.md` row (`:2043`, in the DeepSeek-on-AMD table, which has no `MAYA_DS4_EXPERT_MMQ_MIN` row
for upstream's hunk to hang on — hence hand-written) states the three modes, that only mode 2 needs the paired
roles while mode 1 keeps FP16 inputs and H, that the default here is off with upstream's default named, and
that the KL run is `tools/card_tests/ds4_w4a8_kl.sh`. No config and no `saguaro.py` path pins the switch: the
unset default is already the safe one, and pinning `0` would turn a later flip into a two-place change.

### Step 4 — the KL run, and how to run it (it was NOT run)

`tools/card_tests/ds4_w4a8_kl.sh` + `tools/card_tests/ds4_w4a8_kl.py` (park_beside.sh's arms and polite-refusal
shape, lost_read.sh's read measurement and cleanup, park_build.py for the prompt sizes):

```
CFG=saguaro-<quant>-hip.json ./tools/card_tests/ds4_w4a8_kl.sh                    # two arms -> CHECK
ARMS="off floor on" TOKENS=20000 --out scratch/kl-1                               # three arms -> PASS/FAIL
ON_MODE=1 ARMS="off floor on" ...                                                  # mode 1 against the floor
```

Each arm loads a TEST COPY of the config on `PORT` (8091 by default) with its own `--session-dir`, its own
engine log and its `api_key` dropped, under `--out` (default `scratch/ds4-w4a8-kl`); the arms differ by one key
written into the copy's env (`off` / `floor` → `SAGUARO_DS4_MXFP4_WMMA_FP8=0`, `on` → `ON_MODE`). A non-ds4
config is refused with a reason. Per arm: phase R reads one fresh `TOKENS`-token prompt once and takes the
engine's own `prompt N tokens = R reused + M read in X ms (Y tok/s)` line after a byte offset; phase K answers
the `PROMPTS` bodies (512 and 4096 by default, each its own conversation, temperature 0, `logprobs: true`,
`top_logprobs=TOP` default 20). Then it prints, per arm and as a verdict:

* `read:   off <ms> ms (<tok/s> tok/s, <n> tokens read, <r> reused)   on ...`, then
  `read speed on/off: <x>xxx - the FP8 path reads the prompt <+x.x>% faster` — the read speed, measured and
  printed, never a gate (the +13% prefill figure upstream quotes is a fork's mode-1 prototype);
* `top-1:  off-vs-on <pct>% agreement` (and `off-vs-floor` when the floor arm ran),
  `KL:  off-vs-on mean <m> (max <M>); off-vs-floor mean <m> (max <M>)`, the mean `|dlogprob|` over the tokens
  both rows show, and `the arms' first different token sits at position N of M compared, in X of Y prompts`;
* `PASS` / `CHECK` / `FAIL`, exit 0 / 2 / 1: PASS only when a `floor` arm was run too and the off-vs-on mean KL
  is within `BAR_RATIO` (1.5) times the off-vs-floor KL — `docs/DIVERGENCE.md`'s bar — because a KL with no
  floor is a number with no meaning, and a zero floor makes every nats a real answer change. Whatever the
  verdict, the tree ships the switch off; a PASS is what licenses putting `2` into the AMD config.

The KL is taken over the positions whose context still agrees (through the first divergent token) and over the
buckets both rows show, with the mass outside the top-20 as one shared bucket — so it is a *lower* bound on the
true KL and it cannot come out negative (summing a token that only one row shows against a renormalised shorter
row can). `tools/card_tests/test_ds4_w4a8_kl.py` (26 tests, OK) pins `rows()` parsing, the KL's identity /
non-negativity / one-sided-token behaviour, `compare()`'s stop, `merge()`, the `readms` offset, the verdict
words and their exit codes, and the body builder's `/tokenize` fallback — all against fake answers, no card.

## Build check — what ran here and what could not

Could not run on this PC, and still must before 1.2.6:

* **the sm_75 CUDA build of `saguaro-ds4`** (target `maya-ds4`, `OUTPUT_NAME saguaro-ds4`):
  `cmake -S . -B scratch/build-sm75 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75`
  stops at CMake's own probe, `No CMAKE_CUDA_COMPILER could be found` — there is no nvcc here, and pointing the
  build at a toolchain outside this worktree is what the run's rules forbid. The gate is `docs/UPSTREAM.md` §6's
  first line ("Build all engines (CUDA sm_75 + the HIP syntax check for gfx1201 / gfx1100)"); CI does not cover
  it either (`.github/workflows/tests.yml` has no CUDA or HIP compile step, only the scan below).
* **`tools/hip_syntax_check.py`**, the compiler-level AMD check: it stops at
  `FileNotFoundError: <rocm>/llvm/bin/clang++ not found` (no ROCm here, `SAGUARO_HIP_SYNTAX_ROCM` /
  `ROCM_PATH` unset), and it would also want `third_party/llama.cpp` (`--ggml`), which this checkout does not
  carry. Needs the AMD box, for both gfx1201 and gfx1100 — gfx1100 in particular proves the new kernel's
  non-gfx12 `__builtin_trap()` branch still compiles, and gfx1201 the FP8 builtins
  (`__builtin_amdgcn_cvt_pk_fp8_f32`, `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`), which this tree
  had never used before this port.
* **`ds4_gguf_test`** (needs a GPU): it is what exercises the new kernels' arithmetic, including the PR's own
  `--mx-prompt` mode and the `WMMA_DIGEST` / `LIGHT_DIGEST` lines.
* **the KL run itself**, per the plan.

Ran here, one module at a time:

| check | result |
| --- | --- |
| `tools/test_ds4_w4a8_switch.py` | Ran 20, OK |
| `tools/card_tests/test_ds4_w4a8_kl.py` | Ran 26, OK |
| `tools/test_card_tools.py` (the tree's `bash -n` gate for every `tools/card_tests` script) | Ran 7, OK |
| `tools/check_hip_compat.py` | "every CUDA name and header the HIP build compiles has a mapping, no inline PTX, and no void* arithmetic" |
| `bash -n tools/card_tests/ds4_w4a8_kl.sh` | clean |

So the compiler-level proof of this port is still open on both backends; what exists here is the extracted
host-half test above, the scan, and the reading of the diff.

## Files

| file | what |
| --- | --- |
| `src/ds4/ds4_gguf.cu` | the port: the FP8 kernel (`:1165`), the switch (`:1292`, opt-in), the two dispatch sites (`:2089`, `:2154`) |
| `tests/ds4_gguf_test.cu` | the PR's test half, renamed, reading the switch as the engine does |
| `docs/SETTINGS.md` | the `SAGUARO_DS4_MXFP4_WMMA_FP8` row (`:2043`) |
| `tools/test_ds4_w4a8_switch.py` | new: the compiled off-is-identical and parsing checks (20 tests) |
| `tools/card_tests/ds4_w4a8_kl.sh` | new: the KL run (arms, phases, verdict) |
| `tools/card_tests/ds4_w4a8_kl.py` | new: its measuring half (bodies, `readms`, KL, verdict words) |
| `tools/card_tests/test_ds4_w4a8_kl.py` | new: 26 tests on fake answers |
| `REPORT-pr1243-ds4-amd-w4a8.md` | this report |

## Open questions

1. **Which DeepSeek quant and placement the 9070 XT actually runs** (the eval's own q5) — paired MXFP4 gate / up
   and down, or IQ2_S. It decides what the KL run measures: on an IQ2_S placement mode 2 never engages (its
   guard wants both roles MXFP4), so the on arm would answer identically and the run would say nothing about
   the FP8 path. The script refuses a non-ds4 config but cannot tell a quant from the exe name.
2. **A stored KL baseline**: `ref/pr1243-eval.md` asks whether one exists. The script does not need one (its
   `floor` arm is the baseline it compares against), but a stored figure is what says whether this switch moves
   the live answers as much as the engine's ordinary run-to-run floor does.
3. **Mode 2 next to the other DS4 prompt switches.** `SAGUARO_DS4_PREFILL_FUSED=1` on RDNA4 takes covered sets
   through GLM's fused int8 experts, and `SAGUARO_DS4_NO_LIGHT=1` moves the ≤16-row experts off the light
   kernels; neither combination with mode 2 is upstream's or ours measured, and the light kernels write FP16 H
   while mode 2's tiles write BF16 H — consistent per expert only because both roles ask the same light
   eligibility (`skip_le` tells the tiles to leave those experts alone). Nothing here changes that; it is a
   thing to watch in the KL run, and the `LIGHT_DIGEST` line is the kernel-level check of it.
4. **The 1.2.6 CHANGELOG line.** Not written: this tree has no 1.2.6 section yet (the draft ends at 1.2.5).
   The row and this report are the record; the bullet should carry the card's measured KL and read speed.
5. **`docs/UPSTREAM.md` §7's triage row** (the eval's q7: newest PR checked #1371, fetched 2026-11-29, report
   path here) is a triage-log edit rather than part of this branch — left for that pass.
