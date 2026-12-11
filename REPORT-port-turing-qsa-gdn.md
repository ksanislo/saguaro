# REPORT-port-turing-qsa-gdn

Three Strata Turing prompt/decode PRs per `PLAN-port-turing-qsa-gdn.md` (sources: `plans/q1/upstream-1211/diffs/strata-{9295,9282,9333}.{diff,md}`, regenerated from `gh pr diff` into the worktree, not committed). Base `cb90505ea7` (Saguaro 1.3.6-rc4). No GPU runs (the manager does the card test); no ROCm on this box, so the HIP syntax check was not possible here. Verdicts: **Part 1 (#9295) ported** - commit `aaf1cebbd3`; **Part 2 (#9282) not ported** - reasons below; **Part 3 (#9333) already ours** - reasons below.

## Part 1 - Strata #9295: ported (commit `aaf1cebbd3`)

Bitwise (output bits unchanged), two changes in `engines/qfn/src/kernels/cuda/`:

**The block scorer's range per call** (`qsa_select.cu`): `block_scores_thread_kernel` (the CUDA copy; the HIP copy and its launch are untouched, as upstream leaves them) takes `br`, the key blocks a CTA scores; `scores_thread_br(nq, reach)` (:2131) picks it per call - the smallest multiple of `TS_KB` that still gives about 4 CTAs per SM of work, clamped to 128..512 (a fixed 512 put 4-36 CTAs on a 72-SM card upstream; 32 on a 40-SM T4 at 16K); `SAGUARO_SCORES_THREAD_BR=n` pins it. Which CTA owns a block does not change how its score is computed: the same bits for every range. `qsa_scores_parity.cpp` gains `{16384, 256, 0, true}` and `{65536, 256, 0, true}` - small contexts where `br < TS_BR` on the fleet's cards (upstream ran fixed ranges 32/64/128/256/512 bitwise too).

**The prompt attention's Turing path, conflict-free** (`qsa_prompt_attn.cu`, the `#else` of `STRATA_PA_SM80` and `Smem2T` only; the SM80 path and the split kernel's `Smem2` are untouched): `Smem2T`'s `p[QR][CH2 + 1]` becomes `p2[QR][CH2/2 + 4]` float2 (even, odd) cell pairs (:571), so the softmax stores a thread's four cells as one float4 (16-byte aligned, rows 160 B; `sizeof(Smem2T)` 19728 -> 20176 B at QR=16, three blocks still fit a Turing SM) and p.v's loads are 64-bit and conflict-free. `PA2_PART` rotates row r's eight cells by the group (:614 - the softmax's reads of four groups at once hit 32 different banks); the partial writes rotate to match (`o0`/`o1`), so every partial is stored at and read back from the same slot. p.v reads the pairs: the kHL shape (Qwen4, G=8) through `pv_frags_hl2` (:115), the rest through inline float2 reads. The same expressions in the same order - the same bits by construction (the rotation moves values between smem slots, the softmax sums in the same order, and every probability is read back as the same float).

### The plan's reachability check (which kernels our reads really use on sm_75)

- **Scorer**: `scores_thread_on()` (:2158) defaults the thread kernel on Turing since K1 (`SAGUARO_SM75_PERF=0` puts it back off; the live `T4_ENV` sets `SAGUARO_SM75_PERF=1`). The prompt path tries `qsa_block_scores_tc` first (`prefill.cpp:4653`), which on Turing runs `block_scores_sm75_kernel` only under `SAGUARO_SELECT_SM75=1` (opt-in, value-changing - `qsa_select.cu:2383-2389`). Live configs (`tools/qfn_fit.py`): **Flash-Next** (Q8_0 box) carries no `SELECT_SM75` key -> the thread scorer runs, the port is live; **Qwen4-35B-A3B ud-q4_k_xl** carries `SAGUARO_SELECT_SM75=1` (`:134`) -> the TC scorer runs there, and the thread scorer is the fallback arm (`SELECT_SM75=0` / `SELECT_OLD=1`). The plan's worry ("SELECT_SM75 may already replace the scorer") is thus true for Qwen4's live quant only; the port is reached by Flash-Next's default, by Qwen4's fallback arm, and by any T4 run without the key. Ported per the plan ("port only what is reached" - it is reached).
- **Attention**: the `Smem2T` path is `prompt_attn_i8_kernel`'s sub-sm_80 branch, reached only with `SAGUARO_PA_V2T=1` (`qsa_prompt_attn.cu:2582-2583`, opt-in "until measured"; no live config sets it). Turing's default attention is the v1-prefetch FP16 kernel (`prompt_attn_kernel<1, true>`), untouched by this port. The plan names this path explicitly ("our SAGUARO_PA_V2T path, ~2528"), so it is ported; it is dormant until the switch is set.

### What differs from theirs

- `p2[QR][...]`, not their fixed `p2[16][...]`: our tree has the kHL shape (Qwen4, QR=8) beside Flash-Next (QR=16); `QR` is the right size for both.
- `pv_frags_hl2` is ours: their tree has no kHL split (one p.v path), ours splits `if constexpr (kHL)`. Its body is `pv_frags_hl`'s apart from the read (same row gid, same products, same pack/hi-lo split), and it is defined under `#if !STRATA_PA_SM80` so the SM80 build does not warn of an unused function.
- The `if constexpr (!kHL)` guard around the `gid + 8` partial writes is kept (our tree's; theirs has no kHL).
- Names and docs: `SAGUARO_SCORES_THREAD_BR` (not `STRATA_`); the comment credits #9295 and adds the T4 CTA count; the two parity cases are appended as their own row with a comment (theirs are spliced into an existing row); their `docs/SETTINGS.md` + settings-register rows map to our `tools/test_repeatable_switches.py` NEUTRAL entry (the range cannot change a score's bits) - `docs/SETTINGS.md` carries no engine-dev switch family (the parent `SAGUARO_SCORES_THREAD` is absent there too), so no doc row.
- CHANGELOG one line under 1.3.6 rc4; NOTICE.md credits Strata #9295.

### Tests run (CPU only)

- Compiles, rc 0, no new warnings: `qsa_prompt_attn.cu` (both shapes: the file and `qsa_prompt_attn_qwen4.cu`) and `qsa_select.cu` at `sm_75` and `sm_80` (CUDA 13.1). `qsa_select.cu`'s two pre-existing warnings shift lines (2667 -> 2698, 2710 -> 2741), nothing added.
- `python3 tools/test_repeatable_switches.py` OK (5 tests); `python3 tools/test_settings_doc.py` OK; `python3 tools/check_hip_compat.py` rc 0 (root scan; the new shared-region names `cudaGetDevice` / `cudaDeviceGetAttribute` / `cudaDevAttrMultiProcessorCount` are mapped in the qfn HIP shim, `strata_hip.h:71/:85/:97`); `python3 tools/check_pre75.py` rc 0.
- Not possible here: the HIP syntax check (no ROCm on this box) and every GPU run (no-GPU constraint).

### Upstream's numbers (theirs - Quadro RTX 6000 and Tesla T4, Qwen4-35B-A3B)

- Attention (`SAGUARO_PA_V2T=1`, ncu at 16K x 2048): shared-memory conflicts 101.5M -> 0.11M per call; the kernel 9.30 -> 7.94 ms.
- End to end, cold 16.5K read (Quadro RTX 6000, nsys kernel totals): `prompt_attn_i8_kernel` 557.6 -> 481.3 ms (10 calls), `block_scores_thread_kernel` 170.6 -> 70.3 ms (650 calls); the attributable ~177 ms is roughly 4% of the read.
- Thread-scorer time per call (512 -> adaptive): Quadro 16K 0.25 -> 0.14 ms, 64K 0.53 -> 0.54; **T4 16K 0.31 -> 0.33 ms (a slight regression), 64K 1.79 -> 1.44 ms**. The 1024- and 2048-query cases are unchanged (512 is chosen there).
- Their validation: `qsa_prompt_attn_parity 16384 2048 1` (checksums equal main's with `PA_V2T=1`; `PA_V2T=0` passes), `qsa_scores_parity` all 14 cases bitwise on both cards, fixed ranges 32/64/128/256/512 bitwise too.

## Part 2 - Strata #9282: NOT ported

The plan: "compare the designs first (scratch size, accuracy vs the FP64 reference, expected ms); port only if theirs is better, else say why not and stop there." It is not better for this fleet:

- **Structural**: their PR adds a Turing form to *their* tensor-core scan family - `gdn_rec_tc` / `gdn_tc.cuh` (`STRATA_GDN_TC`, on by default for Linux CUDA, refusing below sm_80), the `gdn_tc_one` admission, the single-buffer 62,480 B plan. None of that exists in our tree (grep-verified: no `gdn_tc.cuh`, no `gdn_rec_tc`). Porting it is an adaptation of a whole kernel family into our `gdn_rec` dispatch, not a drop-in.
- **We already have the recorded answer**: `engines/qfn/src/prefill/gdn_chunk_sm75.cuh` (`SAGUARO_GDN_CHUNKED_SM75=1`, off) is our own chunked WY-form Turing scan (prep + scan on mma.m16n8k8 hi/lo), measured on the live T4 box and recorded in DIVERGENCE item 11: the kernel 1.74-2.0x and its phase 13.8 -> 8.3 s per 77K read, one layer T=8192 prep 1.8 + scan 8.5 ms against `gdn_rec_kh_kernel`'s 17-18 ms (the .cuh's own header); the end-to-end read only +0.7% (2K +0.61%, 8K +1.2%) because long reads are power-capped at 70 W - parked by the cap, not by correctness. Answer-changing (FP16 hi/lo): KL 0.0061, top-1 96.78% against the ledger's 96.24% bar (it passes); the card test `gdn_rec_parity` holds 1e-4 against the scan, T = 1..32768.
- **Design comparison, as the plan asks**: scratch - ours 8.1 MB (`GSB_T = 1024`, gdn_chunk_sm75.cuh:33) against their 16.8 MB for Qwen4 (`GSB_T = 512`); accuracy - the same class (FP16 hi/lo, answer-changing), ours recorded against our bar and theirs through their quality gate (PASS, -0.18/-0.03 points); speed - ours 1.74-2.0x on the kernel and +0.7% end to end on our capped box, theirs 12.1 -> 7.7 ms one layer at 16K (Quadro) and T4 +4.6..5.4% end to end.
- **Their T4 numbers do not transfer**: +4.6..5.4% is measured against *their pipelined* baseline (not our default keyhead scan), on the UD-IQ3_XXS quant, with #9285's fused Turing prompt experts also on, on their box - and our own measurement of a 1.74-2.0x GDN kernel on our box was +0.7% because the 70 W cap absorbs the phase gain. Nothing here shows their kernel beating our recorded, parked one on our hardware and configs.

Verdict per the plan: **stop here**. If GDN speed on the T4s is wanted again, the recorded next step is re-measuring ours (`SAGUARO_GDN_CHUNKED_SM75=1`, DIVERGENCE 11) under current power conditions - not porting a family our tree does not have.

## Part 3 - Strata #9333: already ours - nothing to port

The plan: "we have HC_Q8 / HC_Q8_COALESCED / Q8ROWS defaults on sm_75 - say if it is already ours." It is:

- Our tree carries the same fast Q8 hyper-connection pair behind `SAGUARO_TSUM=1` (`engines/qfn/src/kernels/cuda/fused_gr.cu:2031-2034`, launched at :2261-2276): `gr_down_q8_fast_kernel<T, 4>` + `gr_up_q8_fast_kernel<T, false>` with each row's T per-token warp sums as one transposed butterfly (`s26_tsum.cuh`) - **bitwise the same values** (the S26 ws4 harness, every output equal), T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read. The same comment records that the PF variant (all rows' weights in registers before the part/lo phase) was *slower* here (0.92-1.03x) and is off.
- Their PR's default is a **different, newer variant**: `hc_q8_sm75_fast()` joining `hc_q8_sm80_fast()` in the `ts`/`pfs` defaults of `launch_q8_t` - the PFS-prefetch machinery (`launch_down_fast_pfs`), which does not exist in our tree (grep-verified). Their own PR disclaims it **not bitwise** ("the transposed butterfly sums in a different order, so decode text can differ at near-ties"), its end-to-end gain (~1% of decode) is "below run-to-run noise" and "can't be isolated by A/B because the text changes", and its quality gate passes on both cards.
- `SAGUARO_TSUM` is a member of the AMD (gfx1151) default set (docs/SETTINGS.md:2643-2650); on the T4s it is opt-in only and sits in no live config (`tools/qfn_fit.py`'s `T4_ENV`/`T4_ONLY_ENV` - grep-verified).

Verdict: the bitwise pair the plan asks about is already ours and measured; adopting their non-bitwise PFS default for a sub-noise ~1% is a separate values-changing decision this plan does not ask for. Nothing committed.

## GPU tests left to the manager (T4 box; build per the house setup)

1. **Scorer parity (bitwise gate)**: `qsa_scores_parity` - expect PASS on all 14 cases, including the new `{16384, 256}` and `{65536, 256}` (the thread kernel against the warp kernel, bitwise). Then repeat with `SAGUARO_SCORES_THREAD_BR` fixed at 32, 64, 128, 256 and 512 (upstream ran every fixed range bitwise too).
2. **Attention parity (bitwise gate)**: `qsa_prompt_attn_parity 16384 2048 1` with `SAGUARO_PA_V2T=1` and with `=0` - expect PASS both ways (the harness compares the kernel's checksums against the reference path; our tree's expected checksums are its own).
3. **Scorer timing A/B**: `qsa_select_bench` at 16K and 64K contexts x 256 queries, adaptive range (unset) against `SAGUARO_SCORES_THREAD_BR=512` (the old fixed range). Compare against upstream's T4 row: 16K 0.31 -> 0.33 ms, 64K 1.79 -> 1.44 ms per call. If our T4 shows the 16K regression too, the fallback is pinning `SAGUARO_SCORES_THREAD_BR=512` in `T4_ENV` - a config decision, not a code one.
4. **Attention timing**: the port is bitwise, so there is no on/off switch to A/B - time `prompt_attn_i8_kernel` with `SAGUARO_PA_V2T=1` on a base build (`cb90505ea7`) against the port build (`aaf1cebbd3`), e.g. nsys kernel totals over a cold 16K read like upstream (theirs: 9.30 -> 7.94 ms per call on the Quadro; conflicts to ~0).
5. **End to end (the decision)**: cold prompt reads on the live configs - **Flash-Next** first (the scorer change is live there by default), **Qwen4** with `SAGUARO_SELECT_SM75=0` to reach the thread scorer (with its live `=1` the TC scorer runs and this port does not touch the live path). Upstream's expectation is ~4% of a 16.5K read on their card; on our 70 W-capped box a read may come out flat the way DIVERGENCE 11's did - judge the scorer arm by the per-call timings (item 3), not the read alone.
6. **KL / top-1**: not required for either part (both bitwise by construction, gated by items 1-2); an optional engine-level confirmation run may still be recorded per house practice.

## Open questions

1. **T4 16K scorer range**: upstream measured a slight per-call regression on the T4 at 16K (0.31 -> 0.33 ms) - adaptive `br=128` gives 128 CTAs (3.2 waves on 40 SMs) where the fixed 512 gave 32 (one wave). The manager's A/B (item 3) decides whether the T4 box keeps the adaptive default or pins 512.
2. **Qwen4's live path is the TC scorer** (`SAGUARO_SELECT_SM75=1`, value-changing, adopted for that quant): the thread-scorer port does not touch Qwen4's live reads. Intended - noted so nobody "fixes" it by removing the key.
3. **`SAGUARO_PA_V2T` is opt-in "until measured"** (`qsa_prompt_attn.cu:2582`): this port makes the v2t path conflict-free, which answers the original measurement question's prerequisite (v2t vs the v1 default on the T4) - out of scope here, left for the manager.
4. **GDN on the T4s**: if the parked chunked scan (DIVERGENCE 11) is ever revisited, re-measure ours under current power conditions first; #9282's family is not in this tree (Part 2).
5. **`SAGUARO_TSUM` on the T4s**: opt-in, in no live config, bitwise (S26 record, 1.00-1.15x per read at T 1-4). Whether to enable it on the T4 box is a separate config decision; their PFS variant is not a candidate without its own values-changing review (Part 3).

## Notes

- `plans/q1/upstream-1211/diffs/` holds the regenerated PR diffs/bodies (untracked; the plan says do not commit them).
- This REPORT is committed per the task instruction, which overrides the plan's "never commit REPORT/PLAN"; the house precedent (`REPORT-up-basalt-1211.md`, commit `8ba0548833`) is likewise committed past the exclude via `git add -f`. The PLAN stays uncommitted.