# REPORT-port-qwen4-dflash2 — DFlash2 block drafting for Qwen4-35B-A3B on engines/qfn: Strata's Q4Dflash2 generalisation (`086fbb763c` + the series) behind `SAGUARO_DF2_QWEN4`, default OFF

Ken 12-10: plan `PLAN-port-qwen4-dflash2.md` — port DFlash2 block drafting for Qwen4-35B-A3B (Strata
`086fbb763c` + the Q4Dflash2 series, `REPORT-up-strata-1209.md` top #1) onto engines/qfn's DFlash2
drafter. DONE, behind `SAGUARO_DF2_QWEN4` (default OFF until the manager card A/B), compile-checked on
this host (no GPU here, no ROCm here); the card runs are the manager's (§6). **This is a code port**:
Strata's `Dflash2Drafter` + `dflash2.cu` were extracted into `scratch/` and generalised onto the Qwen4
pack (Q4_0 weights, causal block attention, the pack's own geometry); Flash-Next's fixed shape reduces
to today's code term for term. **MTP stays Qwen4's default drafter.** No GPU was run; nothing outside
the worktree was read, listed or written.

## 0. Source, license, base

- **Upstream**: Strata (MIT) — `086fbb763c` (Q4Dflash2 runs on sm_75+ without STRATA_NV_Q4, pack
  bounds, causal attention default), `261a0a034e` (measured window/confidence/tested cards) and the
  Q4Dflash2 series (`REPORT-up-strata-1209.md` top #1; PRs #8809 / #8806 / #8807 / #8777 / #8805 /
  #9076 / #9067 / #8854). Strata's `dflash2.cpp` / `dflash2.cu` / `dflash2_attention_mode.hpp` were
  extracted into `scratch/` as the port reference. MIT, credited tree-wide (`NOTICE.md`: LICENSE +
  engines/qfn/LICENSE) and in the commit bodies; no new license file is needed (DESIGN §1).
- **Checkpoint**: `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache License 2.0, revision
  `e2d573467f835d61d460885e34eb2b0fdd52f187`) — a 395M-parameter block drafter, 81 tensors, 405.4 MB
  as Q4_0 matrices with a bf16 selector, packed into the DF2P v1 file the Flash-Next drafter reads
  (Strata's `tools/dflash2_pack.py`). Apache-2.0, named in NOTICE.md's Qwen4 model credits (step 7).
- **Base**: `saguaro/release/1.3.5` (v1.3.5); the worktree branch `saguaro/q1-port-qwen4-dflash2`
  sits on the 1.3.6-dev line (merge-base `39e2655b4f` "dev: 1.3.6-dev").
- **What it gives**: `--draft dflash2` for Qwen4-35B-A3B — the DFlash2 block drafter (Strata's design)
  running the Qwen4 pack, behind a switch, MTP staying the default. Strata's figures for this
  checkpoint are theirs, on their engine — none measured here: +26-30 % decode after long prompts on
  gfx1201/gfx1100, 265 tok/s on a 3090 with the GSQ IQ3_S pack; §6 is how our cards get ours.

## 1. What changed (the port)

The plan's port question: does Strata's Q4Dflash2 generalisation fit engines/qfn's DFlash2 drafter -
which was Flash-Next-only - behind a switch, with Flash-Next reducing term for term? Answer: **yes,
cleanly.** The drafter already shared Strata's DF2P v1 pack format and kernel structure, so the
generalisation is to read the pack's geometry (heads, hidden, intermediate, block, conv_kernel, top_k)
and add the Q4_0 + causal-block paths; Flash-Next's fixed shape (32:8, 2560, 7680, Q8_0, non-causal)
falls through the same code unchanged.

One commit per part, named-path:

| step | commit | what |
| --- | --- | --- |
| 1 | `8f98e33ace` | `DESIGN-qwen4-dflash2.md` - the design the plan names (source + license, geometry, MTP coexistence, verify path, batch slots, exactness, HIP/Metal needs, tests, open questions) |
| 2 | `5124143dcc` | kernel layer - `dflash2.cu` / `dflash2.hpp`: the attention grid becomes q_heads/4 groups with a causal block mask; the Q4_0 pack's weights get `df2_q4_tile` + `gemm4_kernel` + the selector-codebook paths; `df2_select` gains `cb_q4` |
| 3 | `5d2c149677` | core layer - `dflash2.cpp` / `.hpp`: `load()` reads the pack's `block` / `conv_kernel` / `top_k` and checks every tensor's shape before any tiling or capture; the Q4_0 weight paths; the conv / attention / partials / planar buffers size off the pack; the block's attention mask keys on `geo::kQwen4` |
| 4 | `80be4e90df` | wiring - `generate.cpp`: the Qwen4 refusal lifts behind `SAGUARO_DF2_QWEN4=1` (guarded on `SAGUARO_HAVE_DFLASH2`, so a Metal/SYCL build keeps refusing); Qwen4 reads the pack's block-input taps with `set_taps_mix` (Flash-Next keeps `set_taps`); `df2_vram_note` gives the Qwen4 drafter its own smaller VRAM-failure figures |
| 5 | `8380f36998` | CPU test - the new pure header `df2_pack_gate.hpp` (the pack's constraint predicate, `conv_stride`, the attention group mapping) that the loader, the attention launch and a new `df2_pack_gate_test` all read |
| 6 | (no commit) | the compile / HIP source checks (§5) - verification only |
| 7 | `f90ebc8265` | `NOTICE.md` (the Apache-2.0 checkpoint credit) + `CHANGELOG.md` (one line under 1.3.6) |
| - | `6dbb0855a4` | classify the two new switches in `tools/test_repeatable_switches.py` (the CI gate steps 3-4's reads tripped) |

**Switch-OFF is byte-identical** (§4, §5): with `SAGUARO_DF2_QWEN4` off (the default), Qwen4 +
`--draft dflash2` is refused as before, and the generalised kernels / buffers / masks reduce to
today's arithmetic for Flash-Next's shape, so no output bit moves.

## 2. What the source does here, and what was not ported

- **Ported (the generalisation)**: Strata's Q4Dflash2 - the pack's geometry (q_heads/kv_heads groups,
  hidden, intermediate, block, conv_kernel, top_k), Q4_0 matrix weights (the tile + `gemm4_kernel` +
  selector codebooks, dp4a over unpacked nibbles with the `sum((q-8) x)` correction), causal block
  attention (the Qwen4 checkpoint is trained causal), and the load gate that refuses a malformed pack
  with a name. These are the new things vs our tree, which ran DFlash2 for Flash-Next only (Q8_0,
  non-causal, fixed 32:8).
- **NOT ported, and why**:
  - **HIP (gfx1201 / gfx1100)** - a later phase. DESIGN §9 says what it needs: a hipcc build against
    engines/qfn's `hip_compat` shim; `dflash2.cu`'s fp16 / dp4a names (`uint2`, `make_int4`,
    `__ushort_as_half`, `__half2float`, `STRATA_DP4A`) are the ones the shim already maps (the same
    names `fused_gr.cu` / `qsa_select.cu` / `iq_kernels.cu` use); no inline PTX; and the new
    `df2_pack_gate.hpp` is HIP-shape-agnostic (§5). The real hipcc build is the manager's (no ROCm here).
  - **Metal** - a later phase. Metal compiles `generate.cpp` but not the DFlash2 sources
    (`SAGUARO_HAVE_DFLASH2` is CUDA-or-HIP only), so the lifted refusal is itself guarded on
    `SAGUARO_HAVE_DFLASH2`: a build without the drafter keeps refusing `--draft dflash2` for Qwen4
    whatever the switch says. Strata's Metal drafter (PR #8807, `dflash2.metal`, 16:2 heads, causal
    block) is a separate MSL implementation; a Metal phase would port it against our `Dflash2Drafter`
    interface. Nothing in this CUDA work is Metal-visible.
  - **Batch slots / ring-log / deferred-context** (DESIGN §8) - the serve-side phase (open question 5);
    phase 1 is the CLI / single-card path.
  - **The Q4_0 GEMM's tuning + the tensor-core kernels** (Strata's per-arch variant table, their
    sm_120 / RDNA4 wins; the sm_80+ TC GEMM/attention) - performance work for after the A/B (open
    question 4). Phase 1 ships the portable dp4a form, bitwise the same arithmetic.
  - **A `--draft-tap output|block-input` flag** (open question 3) - the style follows the model shape
    for now (Qwen4 -> block-input, wired automatically; a flag users could set wrong would only cost acceptance).
  - **The RadixArk pack's fetch/pin in the setup** (open question 1) - the CLI takes `--draft-model`
    (a hand-packed file works); whether the setup should offer the pack (download + sha256, as Strata's
    Control does) is a product decision.
- **Comparison with the existing Flash-Next DFlash2**: engines/qfn already runs DFlash2 for
  Flash-Next / GLM. The new thing is the Qwen4 pack's geometry; the Flash-Next path is untouched - its
  shape reduces to today's code term for term (§6.6 is the on-card check of that).

## 3. Files

- `DESIGN-qwen4-dflash2.md` (+234, step 1) - the design.
- `engines/qfn/include/strata/kernels/dflash2.hpp` (step 2) - the generalised `df2_attention`
  (q_heads / kv_heads / causal), `df2_q4_tile`, `Df2Mat.q4`, `df2_select`'s `cb_q4`; `kDf2Kv` /
  `kDf2Gqa` removed.
- `engines/qfn/src/kernels/cuda/dflash2.cu` (steps 2, 5) - the generalised attention grid + causal
  mask, `q4_tile_kernel`, `gemm4_kernel`, `q4row_at`, `select_kernel<Q4>`, the q4 dispatch; step 5
  moved the `df2_attention` wrapper's GQA check / group count / groups_per_kv onto `df2_pack_gate.hpp`
  (the device kernels keep their arithmetic - the launch passes the header's formulas).
- `engines/qfn/src/core/dflash2_attn_bench.cpp`, `dflash2_small_bench.cpp` (step 2) - the bench call
  sites pass the new arguments.
- `engines/qfn/include/strata/core/dflash2.hpp` (steps 3, 5) - the `block_` / `conv_kernel_` /
  `top_k_` / `q4_` members and `conv_stride()` (delegating to `df2_conv_stride`).
- `engines/qfn/src/core/dflash2.cpp` (steps 3, 5; +130/-23 across both) - the cfg parse, the tensor
  validation, the Q4_0 load paths, the buffers sized off the pack, the mask keying on `geo::kQwen4`,
  the gate via `df2_pack_gate_ok`.
- `engines/qfn/src/program/generate.cpp` (step 4; +40/-14) - `df2_vram_note`, the refusal lifted
  behind `SAGUARO_DF2_QWEN4`, `set_taps_mix` for Qwen4, the help/usage and the VRAM messages.
- `engines/qfn/include/strata/core/df2_pack_gate.hpp` (+133, step 5, new) - the pure gate/geometry header.
- `engines/qfn/tests/core/df2_pack_gate_test.cpp` (+173, step 5, new) - the CPU test.
- `engines/qfn/CMakeLists.txt` (+5, step 5) - `df2_pack_gate_test` registered beside `tap_split_test`.
- `NOTICE.md` (+2, step 7), `CHANGELOG.md` (+2, step 7) - the credit and the one line.
- `tools/test_repeatable_switches.py` (+2, `6dbb0855a4`) - the two switches classified NEUTRAL.
- This report (force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way); the
  PLAN stays uncommitted per the plan's rule. `serve/qfn_engine.py` untouched (the generated-file rule
  is not engaged - the new switches are C++ `getenv` reads, not Python switches).

## 4. Switches and defaults (the plan's rule, applied)

| switch | what it selects | default | why |
| --- | --- | --- | --- |
| `SAGUARO_DF2_QWEN4` | lifts the Qwen4 `--draft dflash2` refusal; loads the Qwen4 pack under the generalised drafter (block-input taps via `set_taps_mix`, causal mask, Q4_0 paths) | **0** (off) | a new opt-in speculative path -> default OFF until the manager card A/B |
| `SAGUARO_DF2_ATTN_MODE` | overrides the block attention mask (`causal` / `noncausal`) for the A/B | unset -> keys on `geo::kQwen4` (Qwen4 causal, Flash-Next non-causal) | an A/B knob; the default follows the model's trained attention |

Both are C++ `getenv` reads (`generate.cpp:3657`, `core/dflash2.cpp:526`) and are classified NEUTRAL in
`tools/test_repeatable_switches.py`, where every other `SAGUARO_DF2_*` switch sits - NEUTRAL claims
only that `--repeatable` (level 1) does not touch them, and the mode forces or pins neither the Qwen4
drafter opt-in nor the mask override (`6dbb0855a4`). The plan's rule ("default OFF until the manager
card A/B") is applied: the switch stays off, and §6 is the A/B that decides whether it ever ships on.
The existing DFlash2 CLI (`--draft dflash2`, `--draft-model`, `--spec`, `--draft-cap`, `--draft-conf`)
is unchanged, and MTP stays Qwen4's default drafter.

## 5. Tests run, and their results

CPU only; no GPU binary is run. What ran on this host (no GPU, no ROCm):

- **`df2_pack_gate_test`** (new; `ctest` on a CUDA-off configure of engines/qfn) -> **pass**: the
  Flash-Next (32:8, 2560, 7680) and Qwen4-35B-A3B (16:2, 2048, 6144) packs pass; ~20 single-field
  violations each refuse with their own reason; `conv_stride` is 640 / 512; and the group mapping
  decodes every group to its (KV head, query head) for both shapes - in range, the right formula, every
  query head read exactly once and every KV head serving exactly `groups_per_kv` groups.
- **`tools/test_repeatable_switches.py`** (`python -m unittest`) -> **5/5 pass** after the two new
  switches were classified (`6dbb0855a4`); `test_every_switch_read_is_classified` had failed on
  `SAGUARO_DF2_ATTN_MODE` / `SAGUARO_DF2_QWEN4` before that.
- **sm_75 compile** -> `nvcc -std=c++20 -arch=sm_75 -c dflash2.cu`: **rc 0**, the three pre-existing
  warnings only (`variable "win" was set but never used` at :630; `loop is not reachable` x2 at :321,
  the `gemm8_kernel<*,false>` instantiations) - the same as the baseline, none new.
- **sm_61 (Pascal) compile**: **not possible here** - CUDA 13.1 dropped `compute_61`
  (`nvcc -arch=sm_61` -> "Unsupported gpu architecture"; `--list-gpu-arch` starts at compute_75;
  engines/qfn/CMakeLists.txt:296-300 notes Pascal needs a CUDA 12.x). The sanctioned gate instead:
  **`tools/check_pre75.py`** -> **rc 0**, 181 CUDA sources, "every sm_70+ intrinsic sits in a guard the
  sm_61 pass does not compile" (it follows the `df2_pack_gate.hpp` include). Disclosed as a deviation;
  the first real sm_61 build (CUDA 12.x, a P40) is the manager's (§6.1).
- **HIP syntax**: **no `hipcc` / ROCm here**, so no real HIP build. Source checks:
  **`tools/check_hip_compat.py`** -> **rc 0**; and `df2_pack_gate.hpp` compiled `-D__HIPCC__` with no
  CUDA include path -> **rc 0** (the new header is pure standard C++ - no CUDA names, no `__HIPCC__`
  branches - so it is HIP-shape-agnostic). `dflash2.cu`'s fp16 / dp4a names are the shim's
  already-mapped ones. The real gfx1201/gfx1100 hipcc build is the manager's (§6.1). Disclosed as a deviation.
- **Host syntax** (`g++ -fsyntax-only -Wall -Wextra`): `core/dflash2.cpp`, `program/generate.cpp`
  **with and without** `SAGUARO_HAVE_DFLASH2`, `core/dmtp.cpp`, `dflash2_gemm_bench.cpp`,
  `dflash2_small_bench.cpp`, `dflash2_attn_bench.cpp`, `dflash2_parity.cpp` - **all rc 0**. The two
  `.cu` benches (`dflash2_launch_bench`, `dflash2_bw_bench`) use none of the changed API.
- **No GPU runs** (no CUDA/HIP test binaries, no engine, no `nvidia-smi`).

## 6. The manager's card batch

On the T4 (sm_75) / P40 (sm_61) / AMD (gfx1201, gfx1100), inside this worktree:

1. **build** - the full engine builds: T4 sm_75, P40 sm_61 (CUDA 12.x - the only way to a real sm_61
   compile, §5), and gfx1201/gfx1100 HIP (the real hipcc gate; §5's source scans prove the names map,
   not that the build is green).
2. **the Qwen4 DFlash2 run** - the RadixArk pack (`--draft-model`), `SAGUARO_DF2_QWEN4=1`, `--mtp` +
   `--spec 6 --draft-cap 6` per upstream's defaults.
3. **greedy-output identity** - the DFlash2 arm vs the MTP-only arm: the exact verify means the same
   greedy tokens; the acceptance rate.
4. **acceptance + tok/s A/B** - with and without `SAGUARO_DF2_QWEN4=1` (the switch's value). Strata's
   figures to re-measure, not inherit: +26-30 % decode after long prompts (gfx1201/gfx1100), 265 tok/s
   on a 3090 (GSQ IQ3_S).
5. **`SAGUARO_DF2_ATTN_MODE` A/B** - causal vs non-causal mask (the override's effect on acceptance).
6. **the Flash-Next DFlash2 regression** - the OFF arm's bit-identity on a Flash-Next card (the
   generalised kernels reduce term for term on-card, not only in source).
7. **VRAM** - the Qwen4 drafter's pack + buffers + ring priced at load (`df2_vram_note`: pack ~0.4 GiB
   Q4_0 / ~0.22 GiB selq4, ring ~0.02 GiB; the Qwen4 drafter is smaller than Flash-Next's overall -
   pack 405 MiB vs 760, ring 21 vs 85 MiB) and whether it fits the card beside the expert tier.

## 7. Open questions

(DESIGN §11, for the manager / later phases)

1. **The Qwen4 pack's fetch/pin path**: this tree's setup does not fetch Drafter packs (the Flash-Next
   DFlash2 pack is pinned in strata_control/drafting.py for serve; the CLI takes `--draft-model`).
   Whether the setup should offer the RadixArk pack (download + sha256, as Strata's Control does) is a
   product decision; the CLI path works with a hand-packed file either way.
2. **The window/confidence defaults for Qwen4** (`--spec`, `--draft-conf`, `--draft-cap`): upstream
   measures 6 / 0.35 across sm_120, sm_89 and a 12 GB sm_86; this tree's `dflash2_auto_cap` was
   measured on the Flash-Next drafter. The A/B (§6.4) decides; no new default is written here.
3. **A `--draft-tap output|block-input` flag** (Strata's shape) if a future pack reads the other
   style; today the style follows the model shape (§2, DESIGN §4).
4. **The Q4_0 GEMM's tuning** (Strata's per-arch variant table, their sm_120 / RDNA4 wins) **and the
   tensor-core GEMM/attention kernels** (sm_80+, their TC path) are performance work for after the A/B;
   phase 1 ships the portable dp4a form, bitwise the same arithmetic.
5. **Strata's ring-log / deferred-context / batch-slot machinery** (DESIGN §8) - the serve-side phase.

## 8. Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` load - there is no GPU and no ROCm
on this host). Nothing outside the worktree read, listed or written (relative paths only; Strata's port
references were extracted into the gitignored `scratch/`). Temp files and the compile object under
`scratch/`. Named-path commits (never `-A`), one per part, no Co-Authored-By / Claude-Session /
Assisted-by lines. This report force-added past the shared `info/exclude` that names `REPORT-*.md` (the
house way); the PLAN left uncommitted per the plan's rule. `serve/qfn_engine.py` untouched. No `cd` /
`git stash` / `pkill -f`; no sub-agents; one request at a time. Exactness stated (§1, §4): with the
switch OFF no output bit changes (the refusal stands, Flash-Next reduces term for term); with it ON the
opt-in speculative path's committed tokens are the verify window's, and MTP stays the default.