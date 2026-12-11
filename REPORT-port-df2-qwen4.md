# REPORT-port-df2-qwen4 — DFlash2 block drafting for Qwen4-35B-A3B on engines/qfn, and its upstream acceleration

Ken, unattended run. Plan `PLAN-port-df2-qwen4.md` on base `saguaro/q1-rel-136-rc5` (v1.3.6-rc5), branch
`saguaro/q1-port-df2-qwen4`. DONE: the Qwen4 DFlash2 port (the plan's "our one refusal",
`engines/qfn/src/program/generate.cpp:3760`) re-applied behind `SAGUARO_DF2_QWEN4` (default OFF), plus the
upstream acceleration package from `REPORT-up-strata-1211.md` §0.3 #2 — 9240 (the device-0 drafter crash) and
9169 (the gfx12 RDNA4 window defaults) landed as code; 9165 / 9194 / 9276 / 9326 were assessed and are CHECK /
deferred with the findings below (§7). Compile- and CPU-checked on this host (no GPU here, no ROCm, no nvcc /
hipcc); every card run is the manager's (§8). MTP stays Qwen4's default drafter. Nothing outside the worktree was
read, listed or written.

## 0. Source, license, base

- **The port's code source**: the reviewed phase-1 branch `saguaro/q1-port-qwen4-dflash2` (tip `50dd397127`),
  which ported Strata's `Dflash2Drafter` + `dflash2.cu` (MIT; NOTICE.md credits Strata tree-wide) onto
  engines/qfn's DFlash2 drafter and generalised it from Flash-Next's fixed geometry to the Qwen4 pack. That
  branch sits on the 1.3.6-dev line (`39e2655b4f`), an ancestor of this base; it was never merged (the 12-11
  survey still records the refusal as "the 12-09 top 10 #1 gap, still unported"). This run re-applies it.
- **The checkpoint**: `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache License 2.0, revision
  `e2d573467f835d61d460885e34eb2b0fdd52f187`), a 395M-parameter block drafter packed into the DF2P v1 file the
  Flash-Next drafter reads. Credited in NOTICE.md (§ step 6). It is downloaded on mangonel at
  `/opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/DFlash2`; this run did not open it (outside the worktree).
- **The plan-named earlier branch** `saguaro/opus-qwen4-dflash` was read first, as the plan says. It does not
  hold: it is the 12-04 port into a `engines/qfn/src/qwen35/q36_*` "q36 runtime engine" whose directory no longer
  exists on this base (the current `engines/qfn/src` has `core/ kernels/ program/ ...`, no `qwen35/`). Nothing in
  it was reusable as code; the phase-1 branch is the applicable prior art and the one re-applied. (Recorded here
  because the plan pointed at it.)
- **Base**: `saguaro/q1-rel-136-rc5` (v1.3.6-rc5). The DFlash2 core / kernel files (`core/dflash2.cpp`,
  `kernels/cuda/dflash2.cu`, both `dflash2.hpp`, the two benches) are byte-identical between the phase-1 base and
  this base, so the port applies to them wholesale; `generate.cpp`, `CMakeLists.txt`, `CHANGELOG.md`, `NOTICE.md`
  and `test_repeatable_switches.py` diverged and were ported by hand onto their current content.

## 1. What changed

**The port (steps 1-5).** The drafter was Flash-Next-only (Q8_0, non-causal, fixed 32:8 heads, hidden 2560). It
now reads the pack's geometry and adds the Qwen4 pack's two new things, Flash-Next's shape reducing to today's
code term for term at every step:

1. **The load gate** (`core/dflash2.cpp` + the new pure header `include/strata/core/df2_pack_gate.hpp`): the
   Flash-Next shape pin becomes Strata's constraint set (HD 128, NH a multiple of 4, N in [512, 3072] a multiple
   of 512, conv group divides N, window in [1, kRing-16], rank 256, L in [1, 8], distinct taps, mask in range)
   plus the pack's own matrix/vector shape checks, so a malformed pack fails at load with a name. The pack's
   `cfg` `block` / `conv_kernel` / `top_k` (8 / 2 / 16) are parsed and checked.
2. **The attention kernels** (`kernels/cuda/dflash2.cu`): the grid becomes `q_heads/4` groups with a causal block
   mask keyed on `geo::kQwen4` (`SAGUARO_DF2_ATTN_MODE=causal|noncausal` overrides for the A/B); Flash-Next
   (NH=32, NKV=8) is 8 groups of 1 per KV head — the indexing it uses today.
3. **The Q4_0 path**: `df2_q4_tile`, `gemm4_kernel` (the `gemm8_kernel` structure with nibble unpacking and the
   `sum((q-8) x)` correction, same dp4a, bitwise the same arithmetic form) and the selector's Q4 codebook rows.
   `Df2Mat.q4` and `df2_select`'s `cb_q4` default false, so DMTP and the benches are untouched.
4. **The buffers** size off the pack (`conv_stride`, `q_heads/4` groups, context/block width) instead of the
   hardcoded Flash-Next widths.
5. **The wiring** (`generate.cpp`): the refusal lifts behind `SAGUARO_DF2_QWEN4=1`, guarded on
   `SAGUARO_HAVE_DFLASH2` so a Metal/SYCL build keeps refusing whatever the switch says; Qwen4 reads the
   pack's block-input taps with `set_taps_mix` (Flash-Next keeps `set_taps`), on prefill and verify; a
   `df2_vram_note` gives the Qwen4 drafter its own smaller VRAM-failure figures.

**The acceleration (two landed, four assessed).** See §7. 9240 and 9169 are code; 9165 / 9194 / 9276 / 9326 are
CHECK / deferred with findings.

**Exactness.** With `SAGUARO_DF2_QWEN4` off (the default) Qwen4 + `--draft dflash2` is refused exactly as before
and the Flash-Next drafter's kernels / buffers / masks reduce to today's arithmetic, so no output bit moves. With
it on, DFlash2 is speculative — the target's verify window decides every committed token — so the greedy output
must equal the `--draft`-off arm; §8 is the on-card check of that (it is not run here).

## 2. Commits (named-path, one per part, no attribution lines)

| commit | part |
| --- | --- |
| `5f564b6f84` | step 1: `DESIGN-qwen4-dflash2.md` — the design (source + license, geometry, gate, Q4_0 + causal paths, MTP coexistence, verify path, exactness, HIP/Metal needs, tests, open questions) |
| `c3fe5cd2e3` | step 2: kernels — `dflash2.cu` / `kernels/dflash2.hpp` generalised (q_heads/4 groups + causal mask, Q4_0 tile + `gemm4_kernel` + selector codebooks), the pure `df2_pack_gate.hpp`, `kDf2Kv`/`kDf2Gqa` removed, the two bench call sites |
| `06dc120f18` | step 3: core — `dflash2.cpp` / `.hpp`: the pack's `block`/`conv_kernel`/`top_k`, the tensor-shape gate, the Q4_0 load paths, the buffers off the pack, the mask on `geo::kQwen4` |
| `7de3602b69` | step 4: wiring — `generate.cpp`: the refusal behind `SAGUARO_DF2_QWEN4`, `set_taps_mix` for Qwen4, `df2_vram_note` |
| `2946850b43` | step 5: the CPU test — `df2_pack_gate_test` + its CMake registration + the two switches classified NEUTRAL in `test_repeatable_switches.py` |
| `cb59a35438` | acceleration 9240: the drafter loads on `SAGUARO_PRIMARY_DEVICE`, not device 0 |
| `a7541159a6` | acceleration 9169: gfx12 (RDNA4) defaults the window to 4 and the draft confidence to 0.10 |
| `d435c3fb25` | step 6: `NOTICE.md` credit + the `CHANGELOG.md` line under 1.3.6 |

The PLAN stays uncommitted (the plan's rule; it is untracked). This REPORT is committed per the run brief (which
overrides the plan's "never commit REPORT"); it is force-added past the shared `info/exclude` that names
`REPORT-*.md`, the house way.

## 3. Files (the diff over the base: 14 files, +947 / -87)

- `DESIGN-qwen4-dflash2.md` (+237, new) — the design.
- `engines/qfn/include/strata/core/df2_pack_gate.hpp` (+133, new) — the pure gate / geometry header (the pack's
  constraint predicate, `conv_stride`, the attention group mapping); no CUDA, so a CPU test pins it.
- `engines/qfn/tests/core/df2_pack_gate_test.cpp` (+173, new) — the CPU test.
- `engines/qfn/include/strata/kernels/dflash2.hpp` — the generalised `df2_attention` (q_heads / kv_heads /
  causal), `df2_q4_tile`, `Df2Mat.q4`, `df2_select`'s `cb_q4`; `kDf2Kv`/`kDf2Gqa` removed.
- `engines/qfn/src/kernels/cuda/dflash2.cu` — the generalised attention grid + causal mask, `q4_tile_kernel`,
  `gemm4_kernel`, `q4row_at`, `select_kernel<Q4>`, the q4 dispatch.
- `engines/qfn/include/strata/core/dflash2.hpp` — the `block_`/`conv_kernel_`/`top_k_`/`q4_` members and
  `conv_stride()`.
- `engines/qfn/src/core/dflash2.cpp` — the cfg parse, the tensor validation, the Q4_0 load paths, the buffers off
  the pack, the mask on `geo::kQwen4`, the gate via `df2_pack_gate_ok`.
- `engines/qfn/src/program/generate.cpp` (+78) — `df2_vram_note`, the refusal behind the switch, `set_taps_mix`,
  the VRAM messages, and the 9240 / 9169 changes.
- `engines/qfn/src/core/dflash2_attn_bench.cpp`, `dflash2_small_bench.cpp` — the bench call sites.
- `engines/qfn/CMakeLists.txt` (+5) — `df2_pack_gate_test` registered beside `tap_split_test`.
- `tools/test_repeatable_switches.py` (+2) — `SAGUARO_DF2_QWEN4` / `SAGUARO_DF2_ATTN_MODE` classified NEUTRAL.
- `NOTICE.md` (+2), `CHANGELOG.md` (+1) — the credit and the one line.
- `serve/qfn_engine.py` untouched (the generated-file rule is not engaged — the new switches are C++ `getenv`
  reads, not Python switches).

## 4. Switches and defaults (the plan's rule: SAGUARO_*, default OFF until the card A/B)

| switch | what it selects | default | why |
| --- | --- | --- | --- |
| `SAGUARO_DF2_QWEN4` | lifts the Qwen4 `--draft dflash2` refusal; loads the Qwen4 pack under the generalised drafter (block-input taps, causal mask, Q4_0 paths) | **0** (off) | a new opt-in speculative path → default OFF until the manager card A/B |
| `SAGUARO_DF2_ATTN_MODE` | overrides the block attention mask (`causal`/`noncausal`) for the A/B | unset → keys on `geo::kQwen4` (Qwen4 causal, Flash-Next non-causal) | an A/B knob; the default follows the pack's trained attention |
| `SAGUARO_GFX12_DEFAULTS` | the 9169 gfx12 window/confidence defaults (and the existing gfx12 arch-defaults table) | unset → on | the escape hatch the gfx12 table already honours; `=0` keeps the given policy |

Both new switches are C++ `getenv` reads and are NEUTRAL in `test_repeatable_switches.py`, where every other
`SAGUARO_DF2_*` switch sits. MTP stays Qwen4's default drafter on every backend; the existing DFlash2 CLI
(`--draft dflash2`, `--draft-model`, `--spec`, `--draft-cap`, `--draft-conf`) is unchanged.

## 5. Tests run, and their results (CPU only; no GPU binary is run)

This host has g++ 14.2 but no nvcc, no hipcc, no ROCm, so there is no real CUDA / HIP device compile here; the
tree's sanctioned no-toolkit gates are the source scans, and the host code is syntax-checked over the tree's own
Metal-stub host shim (`engines/qfn/metal/include/metal_compat`, the ROCm-free `cuda_runtime.h` the Metal build
uses — the same non-CUDA runtime shim the phase-2 HIP run used).

- **`df2_pack_gate_test`** (new; built with `g++ -std=c++17 -I engines/qfn/include`) → **OK**: the Flash-Next
  (32:8, 2560, 7680) and Qwen4-35B-A3B (16:2, 2048, 6144) packs pass; the single-field violations each refuse
  with their own reason; `conv_stride` is 640 / 512; the group mapping decodes every group to its (KV head, query
  head) for both shapes.
- **`tools/test_repeatable_switches.py`** (`python3`) → **5/5 OK** after the two switches were classified.
- **`tools/check_pre75.py`** → **rc 0**, 184 CUDA sources: every sm_70+ intrinsic in `dflash2.cu` sits in a guard
  the sm_61 pass does not compile, and the sm_60 pass calls no raw `__dp4a` (it goes through `STRATA_DP4A`).
  (A real sm_61 build needs CUDA 12.x — CUDA 13 dropped compute_61; that is the manager's, §8.)
- **`tools/check_hip_compat.py`** → **rc 0**: every CUDA runtime / cuBLAS name the HIP build compiles has a
  mapping, no inline PTX, no void* arithmetic. (The tool prints a pre-existing `SyntaxWarning` about its own
  parse; the exit code is 0.)
- **`tools/check_non_linux.py`** → **rc 0**, 30 of 31 Metal host sources (the one skip is the pre-existing
  `core/mtp.cpp`, which needs a llama.cpp checkout this host has not); the Linux and non-Linux worlds define the
  same `strata::` symbols. `dflash2.cpp` is not a Metal host source (Metal builds without DFlash2).
- **Host syntax** (`g++ -std=c++20 -O0 -fsyntax-only` over the Metal-stub shim, `-DSAGUARO_HAVE_DFLASH2=1` and
  without): `generate.cpp`, `core/dflash2.cpp`, `core/dmtp.cpp`, `dflash2_parity.cpp`, `dflash2_gemm_bench.cpp`,
  `dflash2_attn_bench.cpp`, `dflash2_small_bench.cpp` — **all rc 0**. The HIP-only 9169 block was confirmed to
  survive preprocessing under `-DSAGUARO_USE_HIP` and keys on the same `dp.gcnArchName` the gfx1151 defaults
  already read; a `-DSAGUARO_USE_HIP` compile over the Metal stub is not representative (the stub maps cudaX→Metal,
  not →hipX) and its errors are all stub noise away from the new block, so the real hipcc build is the manager's.
- **No GPU runs** (no CUDA/HIP test binaries, no engine, no `nvidia-smi`). The `.cu` benches and the DFlash2
  parity / gemm / attn tools are GPU-only `EXCLUDE_FROM_ALL` targets and were not built or run.

## 6. What differs from the source

- **vs the phase-1 branch**: the port's `dflash2.cpp` / `dflash2.cu` / both `dflash2.hpp` / `df2_pack_gate.hpp` /
  `df2_pack_gate_test.cpp` are the phase-1 files (their base is identical to this base, so they apply wholesale).
  `generate.cpp`'s wiring is phase-1's, re-anchored on this base's content (the base diverged ~2.9K lines). The
  9240 and 9169 changes are new here (phase-1 did not have them).
- **vs Strata**: the port is Strata's `Dflash2Drafter` + `dflash2.cu` generalised onto the Qwen4 pack;
  Flash-Next's fixed shape reduces to today's code term for term. Strata is MIT (credited tree-wide); the
  checkpoint is Apache-2.0 (credited in NOTICE.md).
- **vs the plan-named `saguaro/opus-qwen4-dflash`**: not reused — its `qwen35/q36_*` engine structure is gone from
  this base (§0). Recorded because the plan pointed at it.
- **The 9240 / 9169 fixes are written from the described fix classes**, not copied from Strata's diff (the Strata
  PR diffs are not in this worktree; the run brief says everything needed is in the worktree / git history, and the
  `REPORT-up-strata-1211.md` recovered from git history at `fb4fd6c113` describes each fix precisely).

## 7. The acceleration package — what landed and what is CHECK / deferred

`REPORT-up-strata-1211.md` §0.3 #2 names the package: 9326 (suffix skip + restricted vocab), 9169/9165 (gfx12
RDNA4 defaults), 9194 (gfx1200 GEMM row), 9276/9240 (split/device fixes). None lands for us before the #1 port,
and the port is this run's; the package rides it.

- **9240 — LANDED** (`cb59a35438`). The device-0 drafter crash: with `SAGUARO_PRIMARY_DEVICE` ≠ 0 and no layer
  split, `df2.load(o.draft_model, 0, err)` put the pack and the drafter's buffers on device 0 while the
  verifier's taps (`df2.prepare(ver.tap_dev())`) are on the primary, so the drafter read the taps across devices
  (Strata's `0xC0000005` class). The load now takes `primary_device`; unset primary = 0, so the default and the
  single-card path are unchanged. Our tree has no `df2.device()` embedding-in-VRAM check to align (Strata's second
  line has no counterpart — the drafter's device is set solely by `load()`). The window-cap block still reads
  `cudaGetDeviceProperties(&dp, 0)`, the tree's convention for arch properties (the gfx1151 defaults block does the
  same); noted, not changed. A multi-GPU start test is the manager's (§8).
- **9169 — LANDED** (`a7541159a6`). The gfx12 (RDNA4) window policy: `dflash2_auto_cap` gives gfx12 no cap
  (`cc_major` is 0 on HIP) and `draft_conf` stayed 0.0, so every round ran a full T=8 window, disproportionately
  costly on RDNA4 HIP. A new HIP-only block keys on `gfx_arch_is_gfx12(dp.gcnArchName)` and sets cap 4 (when
  `--draft-cap` did not) and draft-conf 0.10 (when `--draft-conf` did not) — Strata's measured +14.9% to +64.8%
  decode, 100% token-for-token bit-exact (window policy; the verify window decides the tokens). `SAGUARO_GFX12_
  DEFAULTS=0` or an explicit flag keeps the given policy; Windows and every other arch are untouched. The conf
  default reaches only the `use_df2`-gated window and PLE read-ahead (the `use_dm` DMTP branches cannot fire while
  DFlash2 drafts). The 9070 XT cap/conf A/B is the manager's (§8).
- **9165 — NOT APPLIED (CHECK finding).** It defaults `ROUTE_WIN` + `Q8_PACKED` + the 9-switch parallel batch-slot
  stack on gfx12. Two reasons it does not land here: (1) our `arch_defaults.cpp` gfx12 table already carries only
  the PROMPT half of the gfx1151 table because "the decode half measured slower on that card" (an R9700 = gfx1201,
  re-checked bitwise, `notes-142-amd.md`) — `Q8_PACKED` is in that decode half, so defaulting it would contradict
  our own measured note, and the report itself says "a gfx12 A/B is owed"; (2) the parallel batch-slot stack is for
  `--batch`/serve, which DFlash2 refuses (it is the one-conversation CLI path), and `ROUTE_WIN` is not in our tree
  (new work). The CHECK the report asks ("which of their 9 map 1:1 onto our existing switches") is answered by
  `arch_defaults.cpp`'s two tables; no code changed.
- **9194 — NOT APPLIED (CHECK finding).** It adds a gfx1200 row to the HIP DFlash2 Q4_0 GEMM's per-arch variant
  table. Our tree has no per-arch production selection table to extend: the variant mechanism is bench-only
  (`df2_gemm_variant` / `df2_attention_variant`, `kernels/dflash2.hpp:57-60`, "Bench only"), and the production
  `df2_gemm` runs the default variant (0) on every arch. Their new row is gfx1200 hardware (the 9060), not our
  gfx1201 (the 9070); their R9700/gfx1201 measurement is the sibling data point. A per-arch variant table is
  performance tuning for after the A/B (DESIGN §11 open question 4); no code changed.
- **9276 — NOT APPLIED (CHECK finding).** It sizes the layer-split hand-off for a wide DFlash2 batch window
  (`STRATA_BATCH_WIDE_DF2`, a 16-row build). Neither trigger is in our tree, and the scenario is not reachable for
  DFlash2: DFlash2 is refused on `--batch` and on a layer split (the `why` gate, `generate.cpp:7013`), and
  `primary ≠ 0` with a split is refused (`generate.cpp:4035`). Our burst-wide hand-off guard fails a too-wide window
  cleanly. No code changed.
- **9326 — DEFERRED (CHECK + follow-up).** (a) suffix DFlash2 skip: our `--suffix-draft` (`generate.cpp:1061`,
  `strata/spec/suffix_drafter.hpp`) is a prompt-lookup that drafts from an earlier repeat while the neural drafter
  still runs — a different mechanism from Strata's "copy straight from history on an exact copy-ahead match".
  Whether an exact copy-ahead match should bypass the drafter pass is a design decision the report classes as a
  CHECK, and it rides a port that is default-OFF pending the card A/B. (b) the dynamic 131K restricted vocab band:
  ours is a static `--draft-vocab` / `<mtp>/draft_vocab.bin`; the dynamic band with full-vocab fallback is
  substantial (~10-16 h) and needs the port validated on a card first. Both are recorded as follow-ups (§9), not
  landed.

## 8. The manager's card batch (the exact tests — nothing here was run; the cards serve other work)

On the mortar (RX 9070 XT, gfx1201, HIP) and the mangonel (CUDA), inside this worktree, with the RadixArk pack at
`/opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/DFlash2`:

1. **build** — the full engine builds: CUDA T4 (sm_75) and P40 (sm_61, on CUDA 12.x — the only way to a real sm_61
   compile; §5), and the HIP gfx1201 build via `tools/qfn/build_hip.sh` (the first real hipcc compile of the
   generalised `dflash2.cu`; §5's source scans prove the names map, not that the build is green).
2. **the Qwen4 DFlash2 run** — `SAGUARO_DF2_QWEN4=1`, `--mtp` + `--draft dflash2 --draft-model <pack>` +
   `--spec 6 --draft-cap 6` (upstream's defaults for this checkpoint).
3. **greedy-output identity — the plan's bar**: the DFlash2 arm's greedy output must equal the `--draft`-off arm
   (and the MTP-only arm) token for token — the verify window makes the speculation exact. Any difference is a
   defect, not a tuning question.
4. **acceptance + tok/s A/B** — with and without `SAGUARO_DF2_QWEN4=1`. Strata's figures to re-measure, not
   inherit: +26-30% decode after long prompts on gfx1201/gfx1100, 265 tok/s on a 3090 (GSQ IQ3_S).
5. **`SAGUARO_DF2_ATTN_MODE` A/B** — causal vs non-causal mask (the override's effect on acceptance).
6. **9169 cap/conf A/B** — on the 9070 XT: the gfx12 defaults (cap 4, conf 0.10) vs `SAGUARO_GFX12_DEFAULTS=0`
   (the given `--spec` / no pruning). Expect Strata's +14.9% to +64.8%, bit-exact.
7. **9240 multi-GPU start** — a host with `SAGUARO_PRIMARY_DEVICE` ≠ 0 and no layer split: the DFlash2 drafter
   starts and decodes (Strata's repro was a 2-card Windows HIP box; the fix is device placement, arch-independent).
8. **the Flash-Next DFlash2 regression** — the OFF arm's bit-identity on a Flash-Next card (the generalised kernels
   reduce term for term on-card, not only in source).
9. **VRAM** — the Qwen4 drafter's pack + buffers + ring priced at load (`df2_vram_note`: pack ~0.4 GiB Q4_0 /
   ~0.22 GiB selq4, ring ~0.02 GiB) and whether it fits the card beside the expert tier.

## 9. Open questions (for the manager / later phases)

1. **The Qwen4 pack's fetch/pin path**: the setup does not fetch Drafter packs (the CLI takes `--draft-model`; a
   hand-packed file works). Whether the setup should offer the RadixArk pack (download + sha256) is a product
   decision.
2. **The window/confidence defaults for Qwen4** (`--spec`, `--draft-conf`, `--draft-cap`): upstream measures 6 /
   0.35; this tree's `dflash2_auto_cap` was measured on Flash-Next. The A/B (§8.4) decides; no new default is
   written here beyond the 9169 gfx12 row.
3. **A `--draft-tap output|block-input` flag** if a future pack reads the other style; today the style follows the
   model shape (Qwen4 → block-input, wired automatically).
4. **The Q4_0 GEMM's tuning** (a per-arch variant table — 9194's ground) **and the tensor-core GEMM/attention
   kernels** are performance work for after the A/B; this run ships the portable dp4a form, bitwise the same.
5. **9326's suffix skip + dynamic vocab band** (§7): the CHECK on the copy-ahead bypass and the dynamic band, after
   the port is validated on a card.
6. **Strata's ring-log / deferred-context / batch-slot machinery** (DESIGN §8) — the serve-side phase.

## 10. Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` load — there is no GPU and no ROCm / nvcc /
hipcc on this host). Nothing outside the worktree read, listed or written (relative paths only; the
`REPORT-up-strata-1211.md` was recovered from this repo's git history at `fb4fd6c113` into the gitignored
`scratch/`, and the RadixArk pack under `/opt/llm/...` was not opened). Temp files, the recovered report and the
host-syntax objects are under `scratch/`. Named-path commits (never `-A`), one per part, no Co-Authored-By /
Claude-Session / Assisted-by lines. The PLAN left uncommitted; this REPORT force-added past the shared
`info/exclude` that names `REPORT-*.md` (the house way) per the run brief. `serve/qfn_engine.py` untouched. No
`cd` / `git stash` / `pkill -f` / `pgrep -f`; no sub-agents; one request at a time. Exactness stated (§1, §4):
with the switch OFF no output bit changes (the refusal stands, Flash-Next reduces term for term); with it ON the
opt-in speculative path's committed tokens are the verify window's, and MTP stays the default.