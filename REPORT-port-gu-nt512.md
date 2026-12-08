# REPORT-port-gu-nt512 - STRATA_GU_NT512: the 16-warp (NT = 512) expert gate/up + down kernels for Qwen4's K-quant / Q8_0 experts, ported from Strata's c0120dde4 behind SAGUARO_GU_NT512 (default off on this tree's cards); the card A/B + identity gate is the manager's

## 1. The task and the source

PLAN-port-gu-nt512.md: port the cited upstream commit onto this tree, credit + license per
REPORT-up-strata-1207.md's check, behind a switch (default OFF if numerics change, else ON only
if bit-identical - proven with the repo's exact tests), build into a NEW dir under nice -n 19,
CPU/syntax tests only, a card script for the manager, no GPU runs.

Source: REPORT-up-strata-1207.md (commit 14085eb51 on saguaro/q1-up-strata-1207) top-10 item 5:
**STRATA_GU_NT512 - 16-warp gate/up and down expert kernels for Qwen4's K-quant / Q8_0 experts
(decode)** - upstream commit `c0120dde4` (Niko1221/Strata, engine/src/kernels/cuda/iq_kernels.cu).
The commit object is in this worktree's git store, so the port was made against the real diff, not
a description. Upstream's change, in one line: `native_gu_fused_kernel` and `native_down_lds_kernel`
gain a thread-count template parameter NT (default 256 = the existing code, unchanged); NT = 512
spreads the same 64 / 64 weight rows over 16 warps (r0 = p*32 + warp, r1 = r0 + 16 in 2 passes
instead of p*16 + warp, +8 in 4), the per-row arithmetic (lane-strided k loop, warp_sum) untouched,
so the results are bit-identical; launched only for n_embd 2048 and a Q8_0, Q4_K, Q5_K or Q6_K
gate/up or down; STRATA_GU_NT512: 1 on, 0 off, unset = on for compute capability 12.0 and 8.9, off
elsewhere (RTX 5090 +4.6 / +8.4 % decode, RTX 4090 +1.9 / +6.1 %, 5/5 pairs each; RTX 3090 sm_86 no
gain, stays off; "Not compiled on HIP or Windows here").

Base: saguaro/dev (ec20e9978). Two commits, named paths, no attribution lines:

- **9843e7b9d** - engines/qfn/src/kernels/cuda/iq_kernels.cu (+165 / -54): the port.
- **48037bdf6** - tools/test_repeatable_switches.py (+1): SAGUARO_GU_NT512 joins the NEUTRAL
  baseline (a numerics-neutral speed switch: --repeatable touches no expert-kernel setting, the mode
  neither forces nor pins it, and the choice moves no output - the same classification the
  port-hip-kv-graphs task gave SAGUARO_KV_GROW_KEEP).

This report is force-added past the shared info/exclude that names REPORT-*.md - the house way (cf.
6dd3c282a); PLAN-port-gu-nt512.md is left uncommitted per the plan's own rule.

## 2. What changed, and why not upstream's two kernels verbatim

The plan's title is the deliverable: "16-warp gate/up + down expert kernels for Qwen4's K-quant /
Q8_0 experts in decode (check our T4 sm_75 / P40 sm_61 / HIP paths)". Upstream's diff cannot be
applied verbatim here, for a structural reason this tree's own history states: the two kernels the
commit touches exist in this tree under the same names but an older generation - they are the mode
7/8 LDS kernels, instantiated for the IQ formats only (`GridOf` exists for the i-quants alone, so
`native_gu_fused_kernel<12, 512>` would not even compile), and this tree's `fused_gu` / `lds_down_ok`
gates route only the IQ types through them. A literal port would be dead code for every K-quant
expert on every card this tree runs.

The K-quant / Q8_0 experts of a decode step run other kernels of the same file here (all verified
by reading native_expert_grouped's paths and the per-card defaults - nv_defaults.cpp's sm_75 table
(SAGUARO_KQL unset = 3 on the Turing series, SAGUARO_EXPERT_V2K = 1), exp_mode()'s per-card modes,
kql_gu_fits / kql_down_fits / kql_bits, and the V2K gate):

- **T4 (sm_75)**: the KQL pair - `kql_gu_kernel` / `kql_down_kernel` (Q4_K / Q5_K / Q8_0 gate/up +
  Q5_1 / Q8_0 / Q5_K down; KQL's types are exactly the commit's gate minus Q6_K and plus Q5_1) -
  and, for the types KQL and V2K do not take (Q6_K gate/up and down, and any other left), the
  `native_gu_kernel` / `native_down_kernel` pair; the S27 pair (`s27_gu_kernel` /
  `s27_down_kernel`, the V2K path) when KQL is off.
- **P40 (sm_61)**: no KQL (kql_bits is Turing-only), no V2K (its static default is false on CUDA
  outside HIP gfx12) - every K-quant / Q8_0 expert runs `native_gu_kernel` / `native_down_kernel`.
- **HIP**: gfx12 (the R9700) takes gu 12/13 + down 7/8 on the S27 pair (SAGUARO_EXPERT_V2K's gfx12
  default); gfx1151 / gfx906 and everything else run `native_gu_kernel` / `native_down_kernel`.

So the port applies the commit's mechanism - the NT template parameter, the 16-warp row spread, the
untouched per-row arithmetic, the format gate, the static asserts, the switch - to the six kernels
this tree actually runs for those experts:

| kernel | NT = 512 row mapping | gate carried |
|---|---|---|
| `native_gu_kernel<TG, NT>` | `row = blockIdx.x * (NT/32) + warp` (16 rows a block, one warp each), ceil grid, the kernel's own per-row guard | launch_gu's new branch: `kGuNt512Type<TG>` + `L.n_embd == 2048` |
| `native_down_kernel<TD, NT>` | `r = blockIdx.x * (NT/32) + warp`, ceil grid, per-row guard | launch_down's new branch, same gate |
| `s27_gu_kernel<TG, LX, RPW, TS, NT>` | `row0 = blockIdx.x * RW * RPW + warp`, rows stride by `RW = NT/32`, exact grid | s27_launch per half + the q36geo site (its n_embd is 2048 by definition) |
| `s27_down_kernel<TD, LX, RPW, TS, NT>` | same stride for `r0` and the `RW * q` row offsets, exact grid | s27_launch's down half |
| `kql_gu_kernel<TG, K, P, NT>` | body unchanged (it already reads its warp count from `blockDim.x`); only the launch bounds are templated | kql_gu_p's new branch: `kGuNt512Type<TG>` + `L.n_embd == 2048`, exact grid, new static assert, dynamic smem 16*P*RB bytes |
| `kql_down_kernel<TD, K, P, NT>` | same | kql_down_p's new branch, same gate |

The commit's gates are carried verbatim, in this tree's numbering:

- **Formats** (`kGuNt512Type`, next to GU_ROWS): Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14) - the
  commit's gate. Its Q2_K / Q3_K (10 / 11 of its numbering) do not exist in this tree; its IQ
  formats and NVFP4 keep the 256-thread kernels, as here. A Q5_1 **down** (7) is not in the
  commit's down gate and keeps 256 threads - upstream's own choice, carried (the s27 down and the
  KQL down take it only for types in the gate; verified in the objects: no `<7, ..., 512>`
  instantiation anywhere).
- **Geometry**: the runtime `L.n_embd == 2048` at every site, as upstream. The Flash-Next geometry
  (n_embd 2560) therefore never takes a 512 branch - upstream's "not launched for another n_embd"
  - even though SAGUARO_Q6K_EXPERTS is on by default here, so type 14 is instantiated in both
  geometries (the Qwen4 build always has it).
- **Switch** (`gu_nt512()`, before the S27 section): SAGUARO_GU_NT512 - the tree's one-name rule for
  the STRATA_* spelling (docs/SETTINGS.md: "the earlier MAYA_* and STRATA_* spellings no longer
  count"; test_repeatable_switches only tracks SAGUARO_* reads). 1 on, 0 off, unset = upstream's
  card gate **verbatim** (per-device cache; on for cc 12.0 / 8.9, off elsewhere - kept so a 4090 /
  5090 would take it automatically), with this tree's HIP conservatism (gu_swiglu_on's shape):
  unset is off on HIP, which upstream never compiled or measured ("Not compiled on HIP or Windows
  here"); `=1` still forces it on anywhere, HIP included.
- **Static asserts**: "NT = 512 is for the K-quant and Q8_0 formats" in all six kernels, the
  commit's own wording.

**Bit-identity**: each row is still computed by one warp running the same lane-strided k loop and
the same warp_sum (or the s27 / kql row group's own sum - the kql bodies are byte-unchanged, their
warps are independent, `__syncwarp` only); only the row-to-block / row-to-warp assignment moves, and
no shared-memory reduction crosses a row. The NT = 256 paths are semantically identical to before
(constant folding: `NT/32` = 8 = GU_ROWS where GU_ROWS stood, `RW` = 8 where the s27 down's literal
8 stood, the kql bodies untouched, `__launch_bounds__(NT=256)` as before) - the default path's code
is the same code. Grid exactness: the s27 / kql 512 grids divide exactly for every reachable shape
(n_ff % 32 == 0 is checked at native_expert_grouped's entry, n_embd is 2048 at the gate; new static
asserts pin the kql ones), and the native pair's ceil grids are covered by the kernels' per-row
guards. The KQL 512 dynamic shared memory peaks at 36,864 bytes (Q4_K gate/up, P = 2) - under the
48 KB default.

**Default**: off on this tree's cards. The plan's rule - "behind a switch default OFF if numerics
change, else ON only if bit-identical (prove with the repo's exact tests)" - cannot be satisfied in
its ON branch here: the repo's exact tests for these kernels (iq_multi_parity, native_expert_parity,
s2_expert_grouped_parity) are GPU binaries, and no GPU run was allowed. The change is bit-identical
by construction (above), but the proof rides on the manager's card A/B - so unset leaves the T4 /
P40 / HIP off, which is also upstream's own rule for unmeasured cards (sm_86 stays off; "the other
cards are not measured"). The report itself flags exactly these cards as the open A/B ("our 40-SM T4
is unmeasured", "P40 ... 14 SM - the few-SM case ... worth a card A/B"). If the A/B lands green +
faster, the follow-up is a MODEL-UPDATE-style default flip on the measured cards (the
SAGUARO_EXPERT_V2K-on-gfx12 shape) plus a docs/SETTINGS.md row - not done here, it is the
manager's call on measured numbers.

## 3. Verification (CPU only - no GPU, no engine, no nvidia-smi)

- **Build** (the plan's "build into a NEW dir, nice -n 19"): `cmake -G Ninja -S engines/qfn -B
  scratch/build-port-gu-nt512 -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DSAGUARO_GGML_DIR=$PWD/third_party/llama.cpp
  -DSAGUARO_ENABLE_CUDA=ON`, then `nice -n 19 ninja -j 4` on both changed TUs
  (iq_kernels.cu - the Flash-Next geometry - and iq_kernels_qwen4.cu - the Qwen4 geometry):
  **exit 0, zero errors**. The 40 warnings are the pre-existing set (#128-D unreachable loops after
  the TS continue, #177-D, #20058-D, #20199-D - none in the edited ranges): the two sites that name
  the s27 kernels (lines 4097 / 4180) appear identically for the NT = 256 instantiations, and the
  TD = 7 down instantiates NT = 256 only - as gated. ggml at the pin (3cf03257) fetched by the
  setup's own getter (third_party/llama.cpp, gitignored).
- **The 512 instantiations exist, and only where the gate says** (nm -C on the Qwen4 object):
  `native_gu_kernel<8|12|13|14, 512>`, `native_down_kernel<8|12|13|14, 512>`,
  `s27_gu_kernel<12|13, true, 4, TS, 512>`, `s27_down_kernel<8, true, 4, TS, 512>`,
  `kql_gu_kernel<8|12|13, K, P, 512>`, `kql_down_kernel<8|13, K, P, 512>`, each with its device
  stub; **zero** `<7, ..., 512>` anywhere (the commit's down gate excludes Q5_1). The Flash-Next
  object carries the same families (kernels + device stubs, 44 512-thread symbols) - SAGUARO_Q6K_EXPERTS
  is on by default here, so type 14 is instantiated in both geometries, and the runtime n_embd gate
  means the Flash-Next geometry (2560) never launches any of them.
- **The switch's semantics, pinned by running it** (scratch/port-gu-nt512/switch_check.sh +
  nt512_switch_check.cpp - gu_nt512() extracted verbatim, cmp-equal to the source's function, the
  CUDA runtime calls stubbed, compiled -std=c++20 -Wall -Wextra with zero warnings, plain and
  -D__HIPCC__): **19 cases, ALL PASS** - unset off on cc 7.5 (T4) / 6.1 (P40) / 7.0 / 8.6, on on
  12.0 / 8.9 (upstream's gate verbatim); =1 / =2 / any non-"0" string on; =0 / "0x" off; empty
  string = unset; device-query failure off; HIP unset off (both cc 12.0 and 7.5), =1 on, =0 off.
- **tools.test_repeatable_switches**: 5 OK (the classification test is what a new SAGUARO_* read
  must pass; run one at a time, CPU only). The plan names no test modules - this is the one module
  the change obliges (house precedent: the KV_GROW_KEEP switch join ran it too).
- **scratch/port-gu-nt512/run.sh**: `bash -n` clean (the manager's card batch, section 4).
- Not done here, by the run rules: no engine build beyond the two TUs (the change is TU-local - no
  header, no new external symbol, gu_nt512 / kGuNt512Type are internal to the file), no GPU run, no
  sm_61 compile (CUDA 13.1 - the only toolkit here - dropped sm_60/61, as the burst-b2 task re-probed;
  the P40's engine build on a CUDA 12.x toolkit is the check), no HIP compile (no ROCm toolchain, as
  the previous port tasks found; the code is backend-neutral - the switch's HIP branch returns before
  any CUDA call, and the kernels use the file's existing HIP paths: warp_sum's RDNA branch, the dp4a
  dots; `__launch_bounds__(512)` is valid on every arch this tree builds for).

## 4. GPU tests left for the manager (none run here)

The card batch is **scratch/port-gu-nt512/run.sh** (uncommitted - scratch/ is excluded; the house
place for card scripts). It wraps the house sweep tool (tools/card_tests/p40_sweep.sh - interleaved
pairs, order rotated like upstream's ABBA, one fresh engine process per arm, the off arm
SAGUARO_GU_NT512=0 explicitly - never unset, a NOISE arm as the floor, per-run clock-state recording
and same-state pair gating, decode tok/s from the engine's own summary line, and the identity gate:
three fixed greedy prompts whose text is hashed, every pair's on-arm hash must equal its off-arm
hash):

1. **P40 (sm_61)**: `CFG=<the box's Qwen4-35B-A3B config> ./scratch/port-gu-nt512/run.sh p40` -
   every K-quant / Q8_0 expert on native_gu_kernel / native_down_kernel; the 14-SM few-SM case the
   report flags.
2. **T4 (sm_75)**: `CFG=<the box's Qwen4-35B-A3B config> ./scratch/port-gu-nt512/run.sh t4` (the
   sweep's P40-name check is bypassed inside the script with ALLOW_OTHER_GPU=1; its card-state
   sampler is nvidia-smi's) - the KQL / S27 / native pairs per the card's defaults.
   Run **UD-Q4_K_XL** (exercises the KQL gate/up + Q8_0 down; the Q5_1 down stays 256 by the
   commit's gate) and, if the box has it, **UD-Q6_K_XL** (exercises the Q6_K native pair - KQL and
   V2K do not take type 14).
3. **Identity first, speed second**: any DIFFERS hash = the port is not bit-identical on that card -
   stop, do not flip any default, report the pair and both hashes (then tools/qfn/kl.py is the
   diagnostic; unnecessary while the hashes are green). A delta that clears the NOISE floor with
   green hashes on both packs = the default-flip follow-up (section 2); flat like sm_86 = it stays
   opt-in and the report says so.
4. **Optional HIP (R9700, gfx1201)**: upstream never compiled or measured this on HIP and the port
   keeps it off there unset; =1 forces it on (the S27 pair takes gu 12/13 + down 8 - the V2K
   default - the native pair the rest). An A/B needs the manager's own HIP harness (p40_sweep.sh
   samples nvidia-smi); run it only after the CUDA cards are green. The HIP compile check rides any
   HIP engine build of this tree.
5. **sm_61 compile**: rides the P40 box's engine build (CUDA 12.x toolkit there).

## 5. Open questions

1. **The speed itself** - the T4's 40 SMs and the P40's 14 are unmeasured for this (upstream: no
   gain on sm_86, +4.6..+8.4 % on cc 12.0 / 8.9). The run.sh A/B decides; the report's mechanism
   argument (fewer blocks than SMs -> more warps per SM -> better latency hiding) is exactly the
   few-SM case, but only the cards know.
2. **The default flip** - if the A/B is green + faster: default it on the measured cards (the
   MODEL-UPDATE / SAGUARO_EXPERT_V2K-on-gfx12 shape: env =0 keeps it off) and add the
   docs/SETTINGS.md row. Not done here - it is a decision on measured numbers.
3. **The Q5_1 down (7)** keeps 256 threads - upstream's down gate excludes it (8, 12, 13, 14 only),
   carried verbatim. If the A/B shows the Q5_1 down is the remaining bottleneck on the T4 (UD-Q4_K_XL
   has Q5_1 downs), extending the gate is a separate, measured decision - not made blind.
4. **The KQL warps knob** - SAGUARO_KQL_WARPS (4 | 8) is unchanged; the 16-warp KQL launch rides
   SAGUARO_GU_NT512 like every other kernel here. Whether 16 should also be exposed through
   KQL_WARPS itself (the kernel body already takes any warp count) is a separate question the
   commit did not ask.
5. **The sm_61 and HIP compiles** are unverified in this environment (CUDA 13.1 dropped sm_60/61;
   no ROCm toolchain) - the manager's card builds are the check (section 4.4-4.5). The code carries
   no arch-specific construct beyond `__launch_bounds__(512)`, valid on every arch this tree builds
   for.
6. **The identity gate's shape** - the sweep's three-prompt greedy hash is this tree's standing
   identity gate; upstream's proof was a 36-probe logits dump sha256-identical off vs on. If the
   manager wants logits-level identity for the record, SAGUARO_DUMP_FIRST_LOGITS + tools/qfn/kl.py
   exist (only worth it if a hash ever DIFFERS - which would mean a port bug, not noise).

## 6. License / credit

Per the survey's check (REPORT-up-strata-1207.md: "License clean: Strata is MIT and NOTICE.md
already credits it, so every PORT is portable with the credit we carry"): Strata is MIT, NOTICE.md
already credits "Strata (Niko1221 and the Strata contributors) ... MIT License ... kept unchanged",
so the port carries the credit this tree already has; the code comment at gu_nt512() and both commit
messages name the source commit (c0120dde4). No attribution lines anywhere (the run rules).

## 7. House-rule compliance

Named-path commits (9843e7b9d: iq_kernels.cu; 48037bdf6: test_repeatable_switches.py; this report
force-added past the shared info/exclude - the house way); no Co-Authored-By / Claude-Session /
Assisted-by lines; serve/qfn_engine.py untouched (no generated-file regeneration owed - the switch
is read in the engine source, not the launcher); no GPU run, no engine run, no nvidia-smi; nothing
outside the worktree read, listed or written (the ggml fetch is the setup's own getter into
third_party/, gitignored; the build and the checks live under scratch/); PLAN-port-gu-nt512.md left
uncommitted per the plan's own rule; the card script is scratch/port-gu-nt512/run.sh for the manager.