# REPORT - X9: DeepSeek drafter - smaller drafter + streamed verify experts

Branch `saguaro/q1-x9-ds4-drafter` off `saguaro/dev` (base c13dfb561). No GPU was used anywhere: no CUDA/HIP test
binary, no engine, no nvidia-smi. This box has no CUDA or ROCm toolkit at all (no nvcc, no hipcc), so `maya-ds4`
could not be compiled here at all; every C++ gate used was CPU-only (`g++ 14.2`, a hand-run harness mirroring
CMakeLists' CPU flags, plus a real CPU-only CMake configure for the new test). GPU work is the manager's; the list is
below. Everything below the plan's own numbering.

## Step 1 - AVX1 MXFP4 CPU rows: ALREADY ON DEV, verified here (no code change)

The plan's "(1) AVX1 MXFP4 CPU rows ... 16-entry LUT -> int8 ... exact vs scalar" is commit **c647cb8d1** (2026-11-02,
"CPU lane: AVX1 MXFP4 int8 rows, bit-identical to the scalar tier"), an ancestor of this branch's base. What it
delivered, all still on HEAD:

* `src/ds4/ds4_mx_kern.inc`'s `MXK_128` tier (`mx_avx1`): a group of 8 blocks' codes through a **16-entry pshufb LUT
  -> int8** (`lut = {12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0}`, values as w+12, exactly the IQ4_NL / IQ1_S rows'
  decode), `pmaddubsw + pmaddwd` in 128 bits, the blocks' totals in the other tiers' lane order, and the missing FMA
  unit emulated exactly (product exact in double, TwoSum recovers the lost bit, a lost-or-NaN lane takes `std::fma`
  out of line). Same bits as the scalar tier by construction.
* `detect()` sets `avx1` before the FMA check (a CPU without FMA gets it); `pick_tier()` offers it as a measured
  candidate only without AVX2; `DS4_MX_TIER=avx1` picks it by hand.
* Engine side: the DS4 CPU lane (and the DSpark drafter layers' MXFP4 gate/up/down, which is what the plan cares
  about) goes through `gg::mx_rows`, which now runs `mx_avx1` there. The int8 tiers' "every tier the same bits" test
  is `tests/ds4_mx_rows_test.cpp`; `ds4_gguf_expert_bench` takes MXFP4 layers. The hy4/ik2 CPU lane (`src/hy4/ds4`)
  shares the same `ds4_mx_kern.inc` and got the tier with it.

Verified on this box, which - fittingly - **is** a 2x Xeon E5-2660 v2 (Ivy Bridge: AVX + SSSE3, no AVX2), the same
CPU the November commit measured on:

```
ds4_mx_rows_test:  total: 74392 values compared, 0 differ (18117 NaN = NaN)   -> OK
ds4_mx_rows_test --bench (64 rows x 5120, in L2, one thread, ns a row and token, best of 5):
  scalar      1 tok  26025.0  2 tok  27462.3  4 tok  24423.5  8 tok  23831.1
  avx1          1 tok    986.1  2 tok    945.2  4 tok    889.5  8 tok    876.3     (~26-27x)
```

Not done, on purpose: the float path `mx_cpu_rows` (used only by tests and the old bench, per its header comment)
still runs `rows_scalar` without AVX2. "Exact vs scalar" is only satisfiable by the int8 path (the float tiers' sums
are not even bit-identical between scalar and AVX2), and the float rows are not the engine's lane. If the plan's
line (1) actually meant the float rows, say so and I'll look again - the engine impact would be zero either way.
No commit: there was nothing to change.

## Step 2 - verify windows stream the experts their tokens share (`DS4_STREAM_SHARED`, off) - DONE

Commit **771013edc**. FUTURE-IMPROVEMENTS "stream shared experts to the GPU for DSpark draft verification", off-card
part (2). In `lane_take_win` (the service thread's window split, `src/ds4/ds4_model.cu`):

* **The rule:** with `SAGUARO_DS4_STREAM_SHARED=N` (`DS4_STREAM_SHARED` works too; `1` means N=2; capped at kWin=16;
  unset/0 = off), of a verify window's CPU-lane experts the ones **N or more of its tokens route to** go to the GPU -
  most-shared first, `DS4_STREAM_SLOTS` at most, the warm (in-RAM) ones like today - and the **single-use ones stay
  on the CPU lane**. A token routing through one expert with two of its picks counts once (the rule counts tokens,
  the old cost model counts picks).
* **The counter:** `WinSharedHist` - per window, candidates by token count (`tokens 1:.. 2:.. ..`), windows, experts,
  streamed, and "capped" (met the threshold past the slots). It logs on the **first window the rule chose in** and
  every 1024th:
  `saguaro ds4: PCIe lane: DS4_STREAM_SHARED=2, verify windows: windows=.. experts=.. streamed=.. capped=.. tokens 1:.. 2:..`
  - the INFO line that proves the feature ran and the card test's reading surface. A load line names the switch in
  `lane_alloc`.
* **Interactions (ON):** the split's own A/B verdict (`lane_ab`, which measured the *cost model's* split) no longer
  gates the window; the whole-step check's turn (`tok_ab.verdict < 0`) and `DS4_STREAM_FORCE`'s test mode still
  stream nothing, and an untimed class (`k.ok()`) takes the lane off either way. Slots, landings (`DS4_LAND`), the
  pull/publish path and the CPU lane's entry building are untouched; the rest of `serve_lane` is unchanged.
* **OFF = today, byte for byte:** the cost-model branch and its candidate list are exactly the old code behind
  `else`; nothing else in the file moved. Off-card that is the strongest statement possible; the on-card identity
  check is on the manager's list.
* Pure logic lives in **`src/ds4/ds4_win_shared.hpp`** (header-only, like `ds4_draft_placement.hpp`):
  `win_shared_experts` (picks -> (-tokens, expert), most-shared first), `win_shared_count` (threshold prefix, slot
  cap), `WinSharedHist`. Engine hooks are ~40 lines of host code in `ds4_model.cu` (no kernel, no CUDA symbol, no
  HIP mapping needed, Metal untouched). Registered CPU test: `ds4_win_shared_test` in the `MAYA_BUILD_TESTS` block.

## Step 3 - xs2 drafter config entries (setup side) - DONE

Commit **02e726cab**. The 4.3 GB `dspark-xs2` drafter (peasentsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF
`dspark/dspark-xs2.bin` + `.json`, IQ2_XXS experts, Q8_0 dense - the one Maya-XS ships with) is now selectable for
**any** maya quant so the manager can card-test its acceptance and speed against our 8 GB `dspark.bin`
(`SAGUARO_DS4_DRAFT_COST=1`):

* `tools/ds4/download_gguf.json`: a `maya / drafters` map pinning `xs2` at the maya revision (same sizes/sha256 as
  the Maya-XS entry, which is untouched).
* `saguaro.py`: new `ds4_alt_drafter()` reads `SAGUARO_DS4_DRAFTER=<name>`; set, `ds4_drafter_step` takes a complete
  local `dspark/` pair **as it is** (nothing downloads on its own; a missing one is offered like the other drafters)
  and the pack is built with its `.json` - it wins over a quant's own drafter and the shared 8 GB one; an unknown
  name stops the setup rather than quietly drafting with the wrong file. **Unset: every quant keeps what it ships
  with, path for path.** Nothing was downloaded in this run. No engine change: the drafter rides in the pack's
  `mtp.*` tensors exactly as before, so the xs2 card test is "fetch, set the name, repack, serve".

## Files

| File | Change |
|---|---|
| `src/ds4/ds4_win_shared.hpp` | new: the shared-expert window rule + tokens-per-expert counter (pure logic) |
| `tests/ds4_win_shared_test.cpp` | new: its CPU test (grouping, threshold prefix, cap, histogram) |
| `src/ds4/ds4_model.cu` | `DS4_STREAM_SHARED` members + load INFO; `lane_take_win`: rule branch, counter + INFO; OFF path untouched |
| `CMakeLists.txt` | `ds4_win_shared_test` (with the other pure-logic tests, no GPU needed) |
| `docs/SETTINGS.md` | rows: `SAGUARO_DS4_STREAM_SHARED` (engine), `SAGUARO_DS4_DRAFTER` (setup) |
| `CHANGELOG.md` | both features under 1.2.9-draft |
| `tools/ds4/download_gguf.json` | `maya / drafters / xs2` pinned entry |
| `saguaro.py` | `ds4_alt_drafter()`; `ds4_drafter_step` + pack selection honour it; unset changes nothing |
| `tools/test_setup_ds4.py` | `test_alt_drafter_xs2_for_the_card_test` |

## Tests run here (CPU only, one at a time)

| Module | Result |
|---|---|
| `ds4_mx_rows_test` (g++ harness, CMake's CPU flags; also `--bench`) | OK - 74392 values, 0 differ (avx1 = scalar bits, same CPU as the Nov commit) |
| `ds4_win_shared_test` (direct **and** via CPU-only `cmake -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF` + ctest) | OK |
| `tools/test_setup_ds4.py` | OK - 84 (was 83; new alt-drafter test) |
| `tools/test_settings_doc.py` | OK - 5 (new env names carry rows) |
| `tools/test_maya_own_quants.py` | OK - 36 (1 skip), after the manifest edit |
| `tools/test_setup_download.py` | OK - 2 |
| `tools/check_hip_compat.py` | OK - no unmapped CUDA name, no inline PTX, no void* arithmetic (change is host C++) |
| `python -m py_compile saguaro.py` | OK |

`tools/hip_syntax_check.py` needs a ROCm clang (`SAGUARO_HIP_SYNTAX_ROCM`): not on this box - manager. No `serve/`,
`engines/` or `qfn_engine.py` file was touched, so `extract_qfn_engine.py` owes nothing.

## For the manager - GPU tests I could not run

1. **Builds**: `maya-ds4` CUDA build (the sm_61/P40 one included - the diff is host C++, no kernel, no arch gate)
   and the HIP build; then `hip_syntax_check.py` on a ROCm box if wanted.
2. **Switch-off identity**: same fixed prompts + drafts through today's dev build and this branch with
   `DS4_STREAM_SHARED` unset - identical tokens expected (OFF path is the old code).
3. **Switch-on**: Maya-S pack on one discrete GPU with `SAGUARO_DS4_STREAM_SHARED=1` (and `=2`, `=3`): the INFO
   histogram lines appear and say something sensible, acceptance unchanged vs the same split-by-cost (a streamed
   expert computes on the device as a VRAM one; CPU-vs-device sums agree to their order exactly as today's stream
   decisions allow), tok/s per draft block; `DS4_STREAM=0` and `DS4_STREAM_WIN=0` baselines; the `lane-times.txt`
   A/B verdicts still behave for the token path.
4. **xs2 drafter card test**: fetch `dspark/dspark-xs2.bin/.json` (pinned sizes/sha above), `SAGUARO_DS4_DRAFTER=xs2`
   + repack, acceptance (`--spec-eval`) and speed vs the 8 GB drafter with `SAGUARO_DS4_DRAFT_COST=1`; the P40 where
   the model fits (P40 first class). An exact result that breaks even on our cards but should win elsewhere goes to
   `logs/strata/FUTURE-IMPROVEMENTS.md` "may win on other cards" - I can tell off-card only that xs2 carries 53%
   fewer drafter expert bytes, which helps the drafter's own CPU lane and its verify windows' streaming most.

## Open questions / notes

1. **Part (1) was already on dev** (c647cb8d1). If the plan's line meant the float `mx_cpu_rows` rows too, they are
   tests/bench-only and "exact vs scalar" cannot hold for vectorized float sums - flag if you want them anyway.
2. `docs/PERF-LEDGER.md` (and `logs/strata/`) are not in this worktree - nothing to read against; if the ledger
   lives elsewhere, X9's rows belong there once the cards speak.
3. ON-interaction as chosen: the rule ignores the *split's* `lane_ab` verdict (it measured the cost model's split)
   but respects `tok_ab`'s whole-step turn, `DS4_STREAM_FORCE` and the slot caps. Easy to change if you'd rather it
   respected both, or ignored both.
4. The server's AMD note (the one that tells `DS4_STREAM_WIN`/`DS4_LAND` not to apply to AMD's one-GPU path) was not
   extended to `DS4_STREAM_SHARED`: the switch is inert wherever windows do not stream, by construction.
5. xs2 stays strictly opt-in everywhere until (4) says which drafter wins; nothing defaults to it and nothing
   auto-downloads it.
