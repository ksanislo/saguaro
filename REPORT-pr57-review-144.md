# pr57-review-144 — review of PR 57: `sm61_prompt_mmq`, the P40's own prompt int8 MMQ kernels

Base `saguaro/q1-pr57-base-144` (= merge-142e). The two PR commits are cherry-picked with author and dates kept
(`293c49ff0f` Q8_0, `dae4cc8c2d` Q6_K/Q5_K/Q4_K); the conflicts with the same author's `sm61_pattn_scores` are solved
keeping both settings. CPU, sm_75, HIP and the sm_61 compile are verified here; the bit-equality/speed proof is the P40
card check at the end. (The sm_61 compile was first deferred on a false premise: CUDA 13.1 dropped `compute_61`, but this
host also carries the CUDA 12.9 toolkit made for sm_61 builds, `/data/llm/toolchains/cuda-12.9-pip`. The fix commit
compiles the changed units with it — step 6 below and `FIX-REPORT.md`.)

## Verdict: TAKE

No correctness fault found. The setting is off by default and the off path is untouched; on a P40 the kernels reproduce
`mul_mat_q`'s sums in `mul_mat_q`'s order (the CPU exact test proves the arithmetic and the order of additions for every
scale and every reachable sum, with a control that proves the test is sensitive); every shape the kernels do not cover is
refused and falls back to `mul_mat_q`; a failed launch falls back with nothing half-written. The bit-for-bit claim against
the real `mul_mat_q` is made on the card by `sm61_prompt_mmq_test` — that and the speed are the card check below, which is
the required confirmation. Two non-blocking observations follow the verification.

## Faults

None. (Observations, not faults, are at the end of the verification.)

## Verification, by the plan's steps

### 1. The cherry-pick and the conflicts
`git cherry-pick 771b69f38f 88b5275c7b` → `293c49ff0f`, `dae4cc8c2d`, author `Bg983HjPD992`, dates kept. Conflicts with
`sm61_pattn_scores` resolved keeping both: `config/settings.toml` (new `[settings.sm61_prompt_mmq]` block, `env = false`,
`rule = "PLAT-1"`), `docs/SETTINGS.md` (merged row; the generated doc matches `config/settings.toml` verbatim —
`tools/gen_settings_doc.py --check` rc 0), `kernel_settings.hpp:61`, `settings_file.hpp`, and the set literals in
`tools/settings_schema.py`, `tools/test_settings_schema.py`, `tools/test_cfg7_completeness.py`,
`engines/qfn/tests/core/settings_file_test.cpp` rejoined. Tree clean; `python -m py_compile` clean on the three tools.

### 2. Off (the default): nothing changes
`config/settings.toml:943` `default = false`; `kernel_settings.hpp:61` `bool sm61_prompt_mmq = false`. `run_sm61`
(`moe_mmq.cu:602`) returns `false` at `:603` before the card query, before `pick`, before any launch or the one-line log
(`:621`), so `Context::run` (`:671`) falls straight through to `mul_mat_q` (`:673`+). No buffer, no line, no other kernel.
The card test asserts it: `sm61_prompt_mmq_test.cu:138` throws "a new kernel ran with the setting off" if any launch
counter moves while the setting is off. sm_75 objects and HIP are unchanged in behaviour: the device bodies sit behind
`#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700` (`sm61_prompt_mmq_q8_0.cu:33`, `sm61_prompt_mmq.cuh:158`) so an
sm_75 device loads none of them, and `run_sm61` itself is behind `#if !defined(GGML_USE_HIP)` (`moe_mmq.cu:638`) with a
HIP stub for the Q8_0 launcher (`sm61_prompt_mmq_q8_0.cu:9`). The sm_75 build of every touched target is clean (step 6).

### 3. On: the sum order, the `0x4B400000` conversion, the borders, the fallback
**Order.** `sm61_prompt_mmq_exact_test` runs the kernels' own helpers (`q8_0_add`, `q6_k_term`, `q45_k_term`, `q6_k_add`,
`q45_k_add` — the code in `sm61_prompt_mmq.hpp:104-126` that the kernels call) against `mul_mat_q_scalar.hpp`, and a
`SWAPPED` control (the halves of each 64 values the other way round) proves the test notices a changed order. Run here:
every type `ok`, the control noticed 850–2958 times per type, rc 0.

**The conversion.** `kBias = 0x4B400000` (`sm61_prompt_mmq.hpp:68`) is `12582912 = 1.5·2^23`; read as a float its ulp is 1
over `[2^23, 2^24)`, so `as_float(kBias + sum) - kBiasValue` is `sum` exactly while `|sum| < 2^22`. The exact test checks
every reachable sum for every type, and each type's largest sum is far inside that: Q8_0 `32·128·128 = 2^19`; Q6_K's two
16-value halves `16·32·128 = 2^16` each; Q5_K/Q4_K `32·31·128 = 126976`. `q8_0_exact` (1048577 cases), `q6_k_exact`
(268437504 cases, every scale −128..127 with every sum, first and second) and `q45_k_exact` (64 scales × every sum) are
all `0 wrong`. The dp4a chains start at `kBias` (`sm61_prompt_mmq_q8_0.cu:102`, `sm61_prompt_mmq.cuh:253,257`)
and integer addition is exact and order-free, so the biased int is `kBias + sum` whatever the dp4a order.

**Borders.** `pick` (`sm61_prompt_mmq.hpp:34`) refuses `n <= 0 || n > kGatherGroupMax(16)`, `max_rows <= 0`, `w_rows <= 0`,
`w_rows % 128`, `w_cols % 256`, `y_scale != nullptr`, and (K kernels) `total_rows * ld_dst >= INT32_MAX`; Q8_0 also refuses
a pointer table (`:44`, gathered only) while the K kernels take the in-place path. The gate test pins all of these,
including the int-output border (`gate_test.cpp:78-79`: `2^20·2047` taken, `2^20·2048` refused) and the 64-token tile
condition (`:66-74`). The card test sweeps every token count at which a tile ends (`sm61_prompt_mmq_test.cu:183`), 1–16
experts, permuted rows, gathered and in place. Partial token groups: unwritten shared-memory slots are read but their
results are discarded by the `j < live` guard at output (`sm61_prompt_mmq_q8_0.cu:119`, `sm61_prompt_mmq.cuh:277`), and the
wider Q8_0 tile stops its read at the last live token (`sm61_prompt_mmq_q8_0.cu:81`) — nothing half-written, no over-read
(the Q8_0 activation buffer carries 128 blocks of padding, `moe_mmq.cu:497`).

**The fallback.** `run_sm61` checks `cudaGetLastError()` after each launch (`moe_mmq.cu:612,617`); on an error it logs once
and returns `false` (`:630`), so `mul_mat_q` runs the product instead. A launch error means the kernel never started, so
nothing was written and `mul_mat_q` writes the whole output. (An asynchronous execution fault is a different thing — a
kernel bug, which the card test's memcmp would catch — not a launch failure the fallback covers.)

### 4. The choice of the card
`takes_card(cc, sms)` is `cc == 610 && sms == 30` (`sm61_prompt_mmq.hpp:31`) — compute capability and SM count, no product
name, so D-069 holds (the lint is `tools/lint/product_name.py`). `cc == 610 && sms == 30` is the P40, the TITAN Xp and the
Quadro P6000 (all GP102, 30 SMs); the setting's doc says exactly that (`config/settings.toml:948`). A 6.1 card with another
SM count — GTX 1080 Ti (28), GTX 1080 (20) — is refused (`gate_test.cpp:27-28` pin them) and runs `mul_mat_q`: **right, at
the baseline speed** (no regression, no speedup), not wrong. The kernels' arithmetic does not depend on the SM count; only
`pick`'s rounds heuristic (`sm61_prompt_mmq.hpp:47`, "rounds of 60" = 30 SMs × 2 blocks) is tuned for 30. *Proposal, not a
rewrite:* the property that matters for correctness is `cc == 6.1`; to cover the other 6.1 cards, gate on `cc == 610` and
feed `sms` into the rounds heuristic instead of the constant 60. Left as the author wrote it.

### 5. The copy of llama.cpp's arithmetic
**Which test notices a changed order without a P40:** `sm61_prompt_mmq_exact_test` (step 3) — it runs the kernels' helpers
against `mul_mat_q_scalar.hpp` with a control that fires, so any order change in the PR's own code is noticed on the CPU.
**The gap it does not cover:** `mul_mat_q_scalar.hpp` is a hand transcription of `vecdotq.cuh@3cf03257`; the transcription
is held to the real `mul_mat_q` only by the card test's `scalar_agrees` (`sm61_prompt_mmq_test.cu:170-180`). So the
bit-for-bit claim is proved on the card, not on the CPU. By inspection for this review the transcription is faithful: its
dots, scales, group order and the `d·sumf_d − dmin·sumf_m` fold match `vec_dot_q8_0_q8_1_impl`,
`vec_dot_q{4,5,6}_K_q8_1_impl_mmq` of the pinned `vecdotq.cuh` (checked value-for-value for Q8_0 and Q6_K; Q4_K/Q5_K are
the same shape), and the vendored file is not committed here (fetched at build time, pinned by
`third_party/ggml/VERSION.txt`). **No CPU test against the vendored source was added:** the vendored `_mmq` functions are
kernel fragments whose floating-point contraction depends on the surrounding `nvcc -use_fast_math` compilation, so a
faithful host comparison would amount to reimplementing the kernel — fragile, with no established pattern in the tree —
and the card check below is exactly the test that holds the arithmetic to the real `mul_mat_q` on the hardware. The plan's
"if none, add" condition is not met: a CPU test that notices a changed order does exist and was run.

### 6. Build and tests (this host)
- **sm_75** (CUDA 13.1, `-j6`, touched targets only): `strata_mmq`, `saguaro_kq`, `sm61_prompt_mmq_test`,
  `sm61_prompt_mmq_reads_bench`, `sm61_prompt_mmq_gate_test`, `sm61_prompt_mmq_exact_test`, `settings_file_test` — all
  build, rc 0 (`scratch/build-sm75`). The K kernels' shared-memory bound (`sm61_prompt_mmq.cuh:43` static_assert, at
  namespace scope) is checked by this build.
- **CPU tests:** `sm61_prompt_mmq_gate_test` ok; `sm61_prompt_mmq_exact_test` all ok (rc 0); `settings_file_test` ok.
- **Settings tests:** `tools/test_settings_schema.py` 49 OK; `tools/test_cfg7_completeness.py` 15 OK;
  `tools/gen_settings_doc.py --check` rc 0.
- **HIP:** of the changed files only `moe_mmq.cu` is in the HIP build (the `strata_mmq` HIP branch); `-fsyntax-only`
  through the configure's `compile_commands.json` (`--arch gfx1201`) is clean. `sm61_prompt_mmq_q8_0.cu` (CUDA-only, HIP
  compiles the stub), `mmq_kq_lib.cu` / `mmq_kq_loader.cpp` (the CUDA K-quant DSO) and the CPU tests have no HIP part.
- **sm_61 (fixed after the review; see `FIX-REPORT.md`):** compiled here, rc 0. The first pass of this report deferred
  the sm_61 compile claiming the host's only CUDA toolkit was 13.1; that premise was false — the host also carries
  `/data/llm/toolchains/cuda-12.9-pip` (nvcc V12.9.86, made for sm_61 builds). Reusing the sm_75 build's exact nvcc
  commands (include paths, defines, flags) with only the toolkit, its `-isystem` include dir and `--generate-code`
  swapped (`compute_75` → `compute_61,sm_61`), all 18 CUDA units of the touched targets compile rc 0
  (`scratch/fix_sm61_check.py`, log `scratch/fix_sm61_check.log`, objects `scratch/fix_sm61_*.o`): the changed device
  units `sm61_prompt_mmq_q8_0.cu` and `mmq_kq_lib.cu` (→ `sm61_prompt_mmq.cuh`) — the only units whose kernel bodies are
  behind `__CUDA_ARCH__ < 700`, so the sm_75 build excludes them — plus `moe_mmq.cu`, both card-test TUs and the rest of
  `strata_mmq`/`saguaro_kq`. The only warning is the expected pre-sm_75 deprecation notice. The device kernel bodies are
  thereby checked by nvcc; what remains for the card is the run (bit-equality, speed).

## Observations (non-blocking)
- **dp4a precedence.** `Context::run` tests `dp4a::active() && dp4a::supported()` (`moe_mmq.cu:639`) before `run_sm61`
  (`:671`). With `SAGUARO_MMQ_DP4A=1` (opt-in, off by default, and it changes bits) the dp4a tiles take the product and the
  `sm61_prompt_mmq` kernel does not run. Both are P40 int8 prompt paths; the setting's doc does not mention the
  interaction. A doc note would be nice; no code change is warranted (dp4a is explicitly opt-in and bit-changing).
- **The setting works out of the box.** The K-quant DSO loads by default (`mmq_kq_loader.cpp:158-164`: `SAGUARO_MMQ_KQ`
  unset or ≠ 0), and `SAGUARO_MMQ_KQUANTS` is ON (`engines/qfn/CMakeLists.txt:209`), so `sm61_prompt_mmq = true` on a P40
  speeds up Q8_0 and the K-quants with no other switch. The card test sets `SAGUARO_MMQ_KQ=1 SAGUARO_MMQ_DIRECT=1` only to
  also exercise the in-place pointer-table path.

## The P40 card check (the manager's, ~20 minutes, one card)
The card host needs a CUDA 12.x toolkit (Pascal). Placeholders: `<cuda12>` the 12.x toolkit, `<cfg>` the model config JSON
(the P40's Qwen4 config), `build-p40` the build folder.

```bash
# 1. Build for sm_61 on the card host so the tests below can run. (The sm_61 compile itself is already verified on
#    the review host with its CUDA 12.9 toolkit — step 6 above; this step is the card host's own build.)
#    (build.sh refuses a CUDA 13 toolkit for Pascal and prints where the 12.x one lives.)
tools/qfn/build.sh build-p40 --arch 61 --cuda <cuda12>

# 2. Bit-equality: the card test memcmp's whole outputs of the new kernels against llama.cpp's mul_mat_q, every type
#    (Q8_0/Q6_K/Q5_K/Q4_K), gathered and in place, random and extreme blocks, every tile-edge token count, 1-16 experts,
#    permuted rows; and it holds mul_mat_q_scalar.hpp to the real mul_mat_q (scalar_agrees). Exits 77 without a P40.
ctest --test-dir build-p40 -R sm61_prompt_mmq_test --output-on-failure
#    (ctest runs it with SAGUARO_MMQ_KQ=1 SAGUARO_MMQ_DIRECT=1; equivalently:)
#    SAGUARO_MMQ_KQ=1 SAGUARO_MMQ_DIRECT=1 ./build-p40/qfn/sm61_prompt_mmq_test

# 3. Speed at 8K / 34K / 150K, the setting off against on. The switch rides in the config's "settings" block
#    (CFG-1: the engine gets --settings-file <config>, reading only that block). Two configs differing only in the block:
#      p40-off.json  { ... , "settings": { "sm61_prompt_mmq": false } }
#      p40-on.json   { ... , "settings": { "sm61_prompt_mmq": true  } }
tools/qfn/speed.py --config p40-off.json --set tools/qfn/kl-set.json --out sweep-off.json --depths 8192,34000,150000
tools/qfn/speed.py --config p40-on.json  --set tools/qfn/kl-set.json --out sweep-on.json  --depths 8192,34000,150000
#    Compare the prompt-read tok/s at each depth in sweep-{off,on}.json: on must be >= off (the kernel is the faster
#    path), and the decode tok/s must be unchanged (decode is untouched). The prompt set must cover the 150K depth.

# 4. Ten equal replies, end to end: the setting is bit for bit, so the same ten greedy prompts must give byte-identical
#    transcripts off against on. Start the engine once per config over the same ten fixed prompts and diff:
#      <engine or server with p40-off.json> over prompts[0..9], greedy, fixed max_tokens  > replies-off.txt
#      <engine or server with p40-on.json>  over prompts[0..9], greedy, fixed max_tokens  > replies-on.txt
#      diff replies-off.txt replies-on.txt        # must be empty
#    (Step 2 already proves bit-equality at the kernel; this is the whole-engine confirmation that sampling, the KV
#    cache and the decode path are unchanged.)
```

Pass = step 1 builds, step 2 exits 0, step 3 shows `on >= off` prompt-read tok/s at all three depths with decode unchanged,
step 4's diff is empty. Any failure is a fault to bring back; none is expected from the code reviewed here.