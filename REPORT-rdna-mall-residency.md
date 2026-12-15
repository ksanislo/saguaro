# REPORT-rdna-mall-residency - the MALL (Infinity Cache) residency policy on RDNA

Plan: `PLAN-rdna-mall-residency.md` (base int-1310d = aaf9e5805a). Idea from scoria (thievyzheng/scoria, MIT,
(c) 2026 WeiZheng Huang; `ref/scoria-LICENSE`, design log `ref/scoria-DESIGN.md`'s "mall_bench"). Commits:
`c69efec76d` (steps 1-2: the inventory + `SAGUARO_RDNA_MALL`), `a63406506f` (step 3: the bench port), this report's
commit (step 4). Coordination with rdna-followup: its files' KQL / GRID_PAD / WMMA code was not touched - the
iq_kernels.cu edits are the include line, the S27 family and the `native_expert_grouped` V2K branch only;
`kql_stage` (iq_kernels.cu:4446) and the grid_pad / WMMA machinery are byte-identical.

No GPU was run and no engine started: this box has no ROCm and no CUDA toolkit (no hipcc, no nvcc - only g++ and
cmake), so every HIP/CUDA compile and every card measurement is owed to the manager (section 6). The CPU-only checks
that my change touches were run, one at a time (section 5).

## 1. Step 1 - the inventory: which decode kernels already read non-temporal, which streams do not

Searched every load in `engines/qfn/src` for `__builtin_nontemporal_load`, `__ldcs`, `__ldcg` (line numbers after
the step-2 commit; the plan's pre-change lines were iq_kernels.cu:3653 and native_mmvq.cu:2042).

**Already non-temporal on HIP (gfx11 / gfx12):**

| what | where | note |
|---|---|---|
| KQL expert staging (`kql_stage`, the expert rows staged to LDS) | iq_kernels.cu:4446-4468, `__ldcs` int4/int | the compat layer maps `__ldcs` to `__builtin_nontemporal_load` on AMD (include/maya/hip_compat/intrinsics.hpp:199-206); off by default on RDNA (`kql_bits()`: 3 on Turing only) - opt-in via `SAGUARO_KQL`. rdna-followup's family: untouched |
| the packed Q8_0 decode kernel (`native_q8_0_packed_kernel`) | native_mmvq.cu:2048 `STRATA_Q8P_LOAD`, used at :2070/:2071/:2229/:2230 | `__builtin_nontemporal_load` under `__HIPCC__`; a gfx12 arch default (`SAGUARO_Q8_PACKED=1`, core/arch_defaults.cpp) - the eligible dense Q8_0 matrices already stream NT there |

**Exists but dead:** `STRATA_NT_LOAD` (iq_kernels.cu:3656) - the S26 family's `S26Split<TY, NT>` load twins take the
NT flag as a template parameter, but every call site passes `false` (iq_kernels.cu:3808/3900/3922), so the
`NT=true` instantiation - and with it the `__builtin_nontemporal_load` on `uint16_t*` / `uint8_t*` pointers inside
- has never been compiled by this tree's toolchain. The plan's "STRATA_NT_LOAD iq_kernels.cu:3653" is therefore an
inventory entry, not a live stream.

**Main weight streams that read with normal loads before this change (all of them, until step 2):** the BF16 dense
projections (`bf16_f32_mmvf{,_multi,_rows}_kernel`, native_bf16.cu - Qwen4's trunk dense rows run as native_type 30
BF16 through `bf16_gemv_fp32_mmvf`, core/layer.cpp:203), the S27 expert family (`S27<TY>::load`, iq_kernels.cu -
the `SAGUARO_EXPERT_V2K` path, the Qwen4 expert stream, a gfx12 default), native_mmvq's per-format and
multi-column kernels, the Split / per-entry expert family (`launch_gu` / `launch_down`), s2/s_gemv, and the Q4_K /
Q5_K / IQ4_XS / Q6_K / Q3_K / Q2_0 mmvq kernels. The router's BF16 split-K path is its own kernel
(`bf16_f32_mmvf_splitk_kernel`, splitk.cu:63) - hot set, and deliberately left alone (section 2).

## 2. Step 1 - the Qwen4 hot set sized against the 64 MB MALL

The RX 9070 XT / R9700 (gfx1201, mortar's card) has a 64 MB MALL; the RX 7900 XTX (gfx1100) 96 MB. The plan's hot
set for Qwen4-35B-A3B (n_embd 2048, the MTP block blk.40, draft head over the first 65536 token ids or
`data/draft_vocab_qwen4.bin`'s 106,299):

| component | estimate | basis |
|---|---|---|
| MTP layer dense (fc_embedding 2048x2048, fc_hidden 2048x2048, q/o_proj 2048x8192 each, k/v_proj 2048x512 each, the shared expert's gate/up/down at n_ff 512, the hyper-connection and norm weights) | ~55-60 MB at Q8_0 (~1.06 B/param), ~30 MB at Q4_0 (`--mtp-q4`) | the tensor list and the native_mmvq call shapes in core/mtp.cpp:500-501, :1229-1259, :1344; the engine's own `saguaro mtp:` VRAM lines (mtp.cpp:708 and the load's table) print the exact MiB at start |
| router (256 x 2048) + norms | < 1 MB | geometry |
| MTP K/V window (the drafter's ring: window cells x NKV 2 x HD 256 x K+V x int8) | ~2 MB at window 2048, ~8 MB at 8192 | mtp.cpp:536's ring shape; `--kv int8` |
| draft head | 65536 x 2048 = 134M params: ~142 MB Q8_0, ~71 MB Q4_0 (`--mtp-q4 head`), ~36 MB at 2 bits (`SAGUARO_MTP_HEAD2`) | the draft vocab's size; the head2 row in docs/SETTINGS.md |
| (the MTP drafter's experts, Q2_0, 256 of them - not in the plan's hot list) | ~127 MiB (Flash-Next's 512 are 254 MiB, mtp_reserve.hpp) | they never reach the wired kernels: V2K's gate is Q4_K / Q5_K gate-up only, so they run the default grouped family, which the policy does not touch - normal loads, resident as far as VRAM allows |

So on gfx1201: the drafter's dense + router + norms + K/V window (~58-69 MB at Q8_0, ~33-44 MB at Q4_0) is the part
that can live in the 64 MB MALL - at Q8_0 it just straddles it, which is exactly what scoria's 80 MB row measured
(the 58 vs 114 us pair). The draft head at Q8_0 (~142 MB) cannot fit at any quantization here except head2's 2-bit
(~36 MB, which brings the total to ~95-105 MB - still over 64). Scoria's drafter was <= ~75 MB whole; ours is
larger, so the honest statement is: the policy keeps the part that fits resident and the head's re-reads hit
whatever survives - the card test (section 6) measures how much, and `tools/hip/mall_bench.hip`'s 64/80 MB rows
bracket it. On gfx1100 (96 MB) the Q8_0 dense + window + head2-head set (~95-105 MB) is close enough that the
measurement decides; the Q4_0 drafter (~75-85 MB) fits.

## 3. Step 2 - what changed (commit c69efec76d)

**New: `engines/qfn/include/strata/kernels/rdna_mall.hpp`.** The policy: `SAGUARO_RDNA_MALL=1`, off by default,
resolved once at start (`rdna_mall::init(gcnArchName)` in generate.cpp's HIP arch block, next to
`apply_arch_defaults`) and only on the gfx11 / gfx12 arch lists (`gfx_arch_is_gfx11_wmma || gfx_arch_is_gfx12_wmma`
- the same lists the engine's runtime gates match, so a part outside them keeps portable kernels and no hint).
generate.cpp prints `saguaro rdna-mall: ACTIVE (...)` on stderr when it is on - the card test's marker - and a
one-line refusal when the switch is set on another card. The device helpers (`ld_i32`, `ld_b2pair`, `ld_u32`) take
the flag per call: `__ldcs` - the compat layer's nontemporal mapping (slc+dlc on gfx11/gfx12) - when asked for and
4-byte aligned, the plain load otherwise (the 34-byte / 110-byte block strides misalign half the addresses, and the
hint is worth nothing on an address that cannot take it); on CUDA and the gfx906 compat build the helpers are the
plain load (the policy never resolves on for them; the argument is unused). Every value is the plain load's, so
every output is bit-identical with the switch off and on - load hints only, as the plan requires. The hot set:
`mark_hot` / `nt_arg` - a pointer registry in the shape of native_mmvq's own `q8_packed_registry` (marked at load,
read-only at dispatch), so a launch whose weight pointer is hot-set passes `nt_w = 0`.

**Wired, as a runtime `nt_w` kernel argument on the weight loads only:**

- `native_bf16.cu`: `bf16_f32_mmvf_kernel`, `bf16_f32_mmvf_multi_kernel` (its `__ldg` read-only path kept verbatim
  on the off path, including the PDL prefetch words), `bf16_f32_mmvf_rows_kernel` (the `SAGUARO_MMVF_ROWS` and
  LFUSE-aux launches too) - the BF16 dense stream, Qwen4's trunk dense (native_type 30). The three host entries
  pass `rdna_mall::nt_arg(w)`.
- `iq_kernels.cu`: the S27 family - `S27<12/13/7/8/14>::load` gained a trailing `bool nt_w = false` (the code
  words only: Q4_K / Q5_K's `q4`/`ql`/`qh` int words, Q5_1's `qs`/`qh` ints, Q8_0's and Q6_K's `ql`/`qh`/`qs`
  16-bit pairs; the block's scales and `d` stay on the plain loads - a few bytes a block, and `k_scale_min` is
  shared), `s27_gu_kernel` / `s27_down_kernel` a trailing `int nt_w`, `s27_launch` / `s27_launch_ts` a trailing
  `int mall_nt = 0`, and `native_expert_grouped`'s V2K branch passes `rdna_mall::on()` (the expert blobs are
  per-group pointers, so no registry check is possible there - and none is needed: the drafter's Q2_0 experts never
  reach V2K, section 2). This is the Qwen4 expert stream on gfx12, where `SAGUARO_EXPERT_V2K` is a default; on
  gfx1100 the same wiring covers `SAGUARO_EXPERT_V2K=1` (the card plan's arm).
- `native_mmvq.cu`: `native_small_mmvq_kernel` + the four `small_q8_dot` overloads (Q4_0 / Q5_0 / Q8_0 / IQ4_NL,
  the `load_int_b2` pairs through `ld_b2pair`) + `small_mmvq`'s two launches, passing `nt_arg(weights)` - the
  ncols = 1 MMVQ: the main output head's ncols = 1 calls stream NT, and the drafter's / DMTP head's ncols = 1 calls
  stay normal through the registry.

**Hot set, normal loads:** `mtp.cpp` marks every `dense_ + t.off` and every `dense4_ + off` (the `--mtp-q4` copies)
at load, in both load branches; `dmtp.cpp` marks the DMTP draft head in `bind`. The router (splitk.cu's own
kernel), the norms (native_gr_norm.cu and the fused paths) and the MTP K/V window (the kv_* kernels) are kernels
the policy never touches - normal loads by construction. The DMTP head's verify-window calls take the multi-column
path (`kTail` columns), which is not wired - normal twice over.

**Not wired, with the reason (open questions section 7):** native_mmvq's per-format kernels
(`native_q4_k/q5_k/q6_k/q3_k/q2_0/iq4_xs_mmvq_kernel`) and the multi-column family (every format's `load` trait
would need an NT twin - the S26Split pattern per format); the Split / per-entry expert family (`launch_gu` /
`launch_down`, including Qwen4 q36geo's expert down); S26 (its `NT=true` instantiation has never been compiled -
flipping it to `true` would be the first compile of `__builtin_nontemporal_load` on `uint16_t*` / `uint8_t*` in
this toolchain); KQL (rdna-followup's, already NT via `kql_stage`).

**The switch's bookkeeping:** the env read lives in the header (include/), which
`tools/test_repeatable_switches.py`'s src-scoped scan does not cover (the SAGUARO_BURST_WIDE precedent - no
classification owed, verified: the module's 5 tests pass unchanged); `serve/env_switches.py` regenerated by
`tools/gen_env_switch_table.py` (1896 switches, `SAGUARO_RDNA_MALL` added, `--check` rc 0); docs/SETTINGS.md
carries the Qwen4-35B-A3B section's paragraph (the DS4 engine's own equivalent, `SAGUARO_DS4_EXL3_NT`, is the
precedent it cites). `serve/qfn_engine.py` and the rest of serve/ untouched (the plan's engine change needed no
Python; `engines/qfn/serve/` does not exist in this tree).

## 4. Step 3 - the bench port (commit a63406506f)

`tools/hip/mall_bench.hip`: scoria's `bench/mall_bench.hip`, ported - the body is byte-identical to
`ref/scoria-bench_mall_bench.hip` (diff-checked from the `#include` line down), only the header comment is new:
the credit, the two questions it answers, scoria's gfx1100 numbers, the note that on gfx1201's 64 MB MALL the 80 MB
row straddles the cache (the size the engine's hot set is measured against - section 2), and the build lines for
both archs. Standalone like the original (no CMake target; one hipcc line on the card host), ~3.8 GB of device
memory at run.

## 5. Tests run and their results (CPU-only, one at a time)

The plan names no test module; these are the checks a change to an env-read switch and the engine sources owes in
this repo's house pattern (the int-1310c / ds4-stock-config-parity runs did the same set):

- `python3 -m unittest tools.test_repeatable_switches` - 5 tests OK (the new switch is include-only, so the scan
  sees no new read; verified, not assumed).
- `python3 tools/test_settings_doc.py` - 5 tests OK (the SETTINGS.md row).
- `/opt/llm/saguaro/.venv/bin/python serve/test_legacy_env_warn.py` - 13 tests OK (the regenerated env_switches.py
  is current; the venv's python for the serve/ modules, system python3 lacks jinja2).
- `python3 tools/gen_env_switch_table.py --check` - rc 0.
- `python3 tools/check_hip_compat.py` - rc 0 (no new CUDA name without a mapping; `__ldcs` is the compat layer's
  own).
- The new header's host side compiled and exercised under g++ (`scratch/mall_hdr_check.cpp`, `scratch/mall_hdr_dbg.cpp`,
  scratch/ only): the arch gate (gfx1201 / gfx1100 ok, gfx906 refused), the env gate, the registry (`mark_hot` /
  `hot` / `nt_arg`) all behave as documented, with `SAGUARO_RDNA_MALL=1` and unset.
- Not run, owed: the HIP compile (no ROCm here) and the CUDA compile (no nvcc here) of the touched engines/qfn
  sources; every GPU test (section 6). The C++ edits were re-read line by line against the call sites instead
  (every `s27_gu_kernel` / `s27_down_kernel` / `native_small_mmvq_kernel` / mmvf launch site updated - grepped;
  the changed kernels have no callers outside their own .cu, and `splitk.cu`'s router kernel and `q8il_rows_test`'s
  comment mention were checked to be unaffected).

## 6. The card test plan (owed to the manager - nothing GPU ran here)

On mortar (gfx1201, RX 9070 XT / R9700), Qwen4-35B-A3B with the MTP drafter, solo and 2 chats:

1. **Builds first**: the engine's HIP build (the production cmake line, `-DSAGUARO_ENABLE_HIP=ON`,
   `CMAKE_HIP_ARCHITECTURES=gfx1201`) and a CUDA build of the same tree (the helpers' non-HIP paths); the touched
   files are native_bf16.cu, iq_kernels.cu, native_mmvq.cu, mtp.cpp, dmtp.cpp, generate.cpp, rdna_mall.hpp.
   `tools/hip/mall_bench.hip`: `hipcc -O3 --offload-arch=gfx1201 -o mall_bench tools/hip/mall_bench.hip`, run on
   an idle card - expect the bandwidth plateau inside 64 MB and the hot-set survival rows (the 80 MB row is the
   straddle, section 2). The gfx1100 build of the bench for the XTX box if one is free.
2. **The A/B**: decode solo and 2 chats with MTP (`--mtp`), `SAGUARO_RDNA_MALL` unset vs `=1`, same prompts, greedy:
   - the log's `saguaro rdna-mall: ACTIVE (gfx1201: ...)` line with the switch on, absent with it off (the marker);
   - **byte-identical answers** off vs on (load hints only - any difference is a bug, not a trade); the KL judge
     (`tools/qfn/kl.py --batch 1`) is the fallback if the harness compares logits, but greedy tokens must match
     exactly;
   - tok/s solo and the 2-chat decode rate, off vs on (the measurement the policy is for; scoria's expectation:
     the hot set's re-reads stop paying VRAM bandwidth once the main stream stops evicting it);
   - the start's `saguaro mtp:` MiB lines, to replace section 2's estimates with the file's own numbers.
3. **The expert-stream arm** (gfx1100 XTX, if the card is available): the same A/B with `SAGUARO_EXPERT_V2K=1`
   (the S27 wiring is the only expert path it covers there; KQL stays off - rdna-followup's) and, separately,
   `SAGUARO_KQL=3` (the already-NT expert staging) for comparison.
4. **The hot-set question** (optional, if 2 shows little): `SAGUARO_MTP_HEAD2=1` (the 2-bit head, ~36 MB) vs the
   Q8_0 head, on vs off - section 2's straddle is the hypothesis it tests.

## 7. Open questions

1. **The uncovered streams**: native_mmvq's per-format and multi-column kernels, the Split / per-entry expert
   family (including Qwen4 q36geo's expert down, `launch_down<13>`), and S26 each need per-format NT load twins
   (the S26Split pattern) or a toolchain proof for the scalar `__builtin_nontemporal_load` (S26). Until then the
   policy covers the BF16 dense stream, the V2K/S27 experts and the ncols = 1 MMVQ - on gfx1201 with the stock
   defaults that is the trunk's dense + the experts' gate/up; the experts' down (q36geo's `launch_down<13>`) and
   the verify-window multi-column shapes still read normal. Whether the measured gain justifies the twins is the
   card test's answer.
2. **The straddle**: at Q8_0 the drafter's dense alone (~55-60 MB) nearly fills the 64 MB MALL, and the head (~142
   MB) cannot fit - does the policy still win on gfx1201 (scoria's 80 MB row says a hot set larger than the MALL
   still benefits from a non-polluting stream), and does head2's 2-bit head tip it? Section 6's items 2 and 4.
3. **The MTP drafter's experts** (~127 MiB Q2_0) stay on normal loads (the policy never reaches them) - they are
   re-read every draft step and would evict the hot set if they were resident... they are not resident (127 MiB >
   64), so the question is whether scoria's "hot experts" tuning wants a slice of them marked hot; no mechanism
   for a per-blob slice exists yet (the registry is per-pointer, the blobs are per-group).
4. **The alignment guard's cost**: `ld_i32` / `ld_b2pair` branch on 4-byte alignment per load (the 34-byte Q8_0 and
   110-byte Q3_K strides misalign half the addresses). Uniform-per-warp in the common case, but unmeasured - the
   card A/B (section 6 item 2) is where it shows.
5. **gfx1151 / Strix Halo and the integrated parts**: the arch gate takes every gfx11 / gfx12 in the engine's
   compiled lists, including the APUs (gfx1150 / gfx1151) whose "MALL" is shared with the CPU's coherence
   fabric - the policy was measured on discrete cards only (scoria: gfx1100; the engine's RDNA history: gfx1201,
   gfx1151's tables are separate). Whether an APU wants it at all is unmeasured.
6. **The registry's lifetime**: `mark_hot` grows the set for the process (the drafter's tensors, the DMTP head);
   a `--mtp` reload or a second drafter only adds pointers (the set is never cleaned) - bounded by the model's
   tensor count, but noted for the record.