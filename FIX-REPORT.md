# S1 - P40 (sm_61) Q8_0 batched rows - fix report (review `eb50c1e75`, findings 1..4)

Plan: `PLAN-s1-p40-qfn-rows.md` (role: fix). Reviewed range `3191ad330..eb50c1e75`
(`REVIEW-RESULT.md`, verdict FIX-FIRST). Four findings, four commits, then this report; one cheap docs follow-up
inside the same range. Nothing else on the review's "checked and clean" list was touched, so nothing there was
re-verified beyond re-running the CPU gates at HEAD. No GPU touched (no CUDA/HIP binary run, no engine, no
nvidia-smi), no path outside this worktree; every run below is CPU-only and ran one at a time.

| # | finding | severity | commit | state |
|---|---|---|---|---|
| 1 | `q8il_dot` has no execution-space qualifier -> every CUDA device pass of `native_mmvq.cu` fails | blocker | `afbacc28f` | fixed |
| 2 | HIP device pass takes the same branch and names `__dp4a` before hip_compat declares it | high | `f59701e32` | fixed |
| 3 | the header's no-contraction comment overstates what the CPU test can prove | low | `306447a66` | fixed (comment) |
| 4 | `q8il_note()` prints `sm61` for a type-8 launch forced on another card | nit | `9ba927231` | fixed |
| - | the worktree REPORT's "guards its device branch like f16_bits'" claim, which the review says does not carry | docs | `26b5f2a40` | corrected in place |

## 1. Blocker - `q8il_dot` is `STRATA_HD` (`afbacc28f`)

`engines/qfn/include/strata/kernels/q8il.hpp`: `inline float q8il_dot(...)` -> `STRATA_HD inline float q8il_dot(...)`.

Adopted as the review proposed, with the house pattern it named: `f16_bits.hpp:29` defines `STRATA_HD`
(`__host__ __device__` under `__CUDACC__`/`__HIPCC__`, empty elsewhere) precisely for a header a kernel and a CPU
test share, and `q8il.hpp` already includes that header for `f32_from_f16` - so the macro was in scope and the fix
is one token. The alternative the review allowed (`__device__` + a host twin) was rejected: it duplicates the
arithmetic that `q8il_rows_test` pins, and the host half is what the test *is*.

Effect: `IlQ8_0::apply` (`native_mmvq.cu:1692-1700`, instantiated by `native_mmvq_il_kernel<IlQ8_0, N, R>` at
:1705) no longer calls a host function from `__device__` code, so the sm_61 feature build and the sm_75/sm_86/sm_120
regression builds reach the compiler instead of stopping there. Arithmetic and operation order untouched (the body
is byte-identical apart from the qualifier), so the exactness the review re-verified against `small_q8_dot`
(:756-768) / `SmallTraits<Q80Block,8>::apply` (:1117-1126) is unchanged.

## 2. High - the device branch is CUDA's pass alone (`f59701e32`)

Same header: `#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)` -> `#if defined(__CUDA_ARCH__)`, and
the byte-wise stand-in became `STRATA_HD inline` and was renamed `strata_q8il_dp4a_host` ->
`strata_q8il_dp4a_ref` (it now also serves a HIP device pass, so "host" would be the next reader's wrong cue).

Adopted as the review's first option ("qualify the branch `defined(__CUDA_ARCH__)` alone") rather than "make the
header self-sufficient under HIP": IL is CUDA-only by design (`native_mmvq.cu:3648` `#else // HIP: no interleaved
path`), so the HIP pass never executes this dot and needs only to *compile* it - which the `STRATA_HD` stand-in
gives it without pulling a `__dp4a` name into scope before `strata_hip.h:247` defines it. The `__CUDA_ARCH__`
branch is unchanged (`STRATA_DP4A` from dp4a.hpp, `native_mmvq.cu` includes dp4a.hpp at :27 before this header at
:28, and `#ifndef STRATA_DP4A` still covers a standalone include). The header's comment now says why this header
cannot copy f16_bits' guard, so the mistake does not come back with the next intrinsic.

Verified without a card or ROCm, and against the failure itself: `scratch/passes_check.cpp` + `scratch/passes.sh`
(CPU, g++ `-Wall -Wextra`, untracked scratch like the review's) compile the header plus a `PASSES_DEV`-qualified
call site in `IlQ8_0::apply`'s shape under four configs - nvcc's device pass (`-D__CUDACC__ -D__CUDA_ARCH__=610`,
`__dp4a` supplied by `scratch/shim_cuda_dp4a.h`), hipcc's device pass (`-D__HIPCC__ -D__HIP_DEVICE_COMPILE__`,
`__dp4a` deliberately NOT declared, the way :28 sees it), and the plain host pass c++17/c++20. All four PASS at
HEAD; the HIP config FAILed before this commit with exactly the review's `'__dp4a' was not declared in this scope`
(at dp4a.hpp:42 through `STRATA_Q8IL_DP4A`). What the stand-in does **not** prove: nvcc/hipcc's own host/device
rules (empty qualifiers) and codegen - those stay the manager's builds below.

## 3. Low - the comment no longer claims a standalone proof (`306447a66`)

The claim was split into what is true and where the proof is: inside the dot nothing can contract (the sum is
int32 - no f32 add at all - and the two multiplications have no add to fuse with, `-fmad` or `--use_fast_math`
alike); what a caller does is not the header's promise, and the two differ, with the review's sites named
(`native_mmvq.cu:1226` `tmp[j][i] += F::apply(...)` - a fuse-able mul+add pair - vs `:1737`
`acc[v][i][c] += o[c]` through a materialized `float o[NC]`), so the CPU pin (built `-ffp-contract=off`, its two
walks shape-identical) cannot see the card question and the bitwise claim is gated on the card by
`mmvq_il_parity`'s Q8_0 cases and the engine's identity gate. Comments only, no code. The sentence above it was
fixed in the same commit because fix 2 made it stale: the byte-wise form stands in wherever there is no `__dp4a`
to call (the host build *and* either HIP pass), not "the host build" alone.

## 4. Nit - the INFO line names the card that took it (`9ba927231`)

`native_mmvq.cu`'s `q8il_note()`: the card name now comes from `il_cc()` (cached per device, already on this launch
path through `il_rows`), defaulting to the documented `sm61` and printing `cc<N>` on any other card, with the
parenthetical switching from "(SAGUARO_SM61_Q8IL=0 turns it off)" to "(a test's SAGUARO_MMVQ_IL_ROWS /
native_mmvq_il_tune, not this card's table)" there. On the P40 both lines are byte-identical to before, which is
why `docs/SETTINGS.md:2330` and `CHANGELOG.md:33` ("The engine says `saguaro q8 rows sm61:` ...") were **not**
edited - they describe sm_61, where the text is exactly as quoted. The counter, the every-8192 period, the one
`fprintf(stderr)` per message and `native_mmvq_sm61_q8il_taken()`'s meaning are untouched. Checked by compiling and
running the function's very text off-card: `scratch/note_check.sh` seds `void q8il_note() {...}` out of the `.cu`
and builds it against stubs for `il_cc()`/the counter (no warnings), printing the sm61 pair and then
`saguaro q8 rows cc86: on - ... (a test's SAGUARO_MMVQ_IL_ROWS / native_mmvq_il_tune, not this card's table)` and
`saguaro q8 rows cc86: 8192 calls`.

## Docs follow-up (`26b5f2a40`)

`REPORT-s1-p40-qfn-rows.md` said the new header "guards its device branch like f16_bits'" - the review showed that
claim does not carry and it was also why `tools/check_hip_compat.py` was left unrun. The line now states what was
wrong, which commits fixed it, and that the tool was run after the fix (it reads sources; no ROCm needed): clean.
The manager's INFO-line entry gained the nit fix's truth. No other doc changed: the SETTINGS row and the CHANGELOG
bullet already match the code (default on sm_61, `=0` opt-out, counters, retune path, interlocks).

## Not changed, and why

* No re-extraction owed: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are still untouched in the range
  (`git log --name-only 3191ad330..HEAD -- serve engines/qfn/serve` is empty), so `tools/saguaro/extract_qfn_engine.py`
  was not run. No engine edit was needed for any of the four fixes.
* Tables, `IlQ8_0`, the exactness wiring, `kIl1Rows_61`, `native_mmvq_il_*` semantics, the OFF path: untouched - the
  review's clean list, and fix 4 changes only a message.
* `mmvq_il_parity.cpp` untouched: its Q8_0 cases and `check_tables` are right as written; the review's note there is
  addressed by fixes 1-2 (the build now succeeds, so the suite can be the discovery point).
* No new settings, no doc-row churn, no `tools/test_settings_doc` run: nothing SETTINGS-visible changed
  (it stays on the manager's list).
* The review's five REPORT open questions (engine row cap on P40, IL vs the packed kernel, shipped cells as design
  defaults, one-column IL, K-quant 5..8 cells) are card/policy questions, not fixes - left as they are.

## Tests run here (CPU only, one at a time, at HEAD `26b5f2a40`)

* `g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I engines/qfn/include engines/qfn/src/kernels/q8il_rows_test.cpp`
  -> `scratch/q8il_rows_test`: **OK**, 70 IL-vs-per-row walk cases + the 1e6-pair dot reference, all bitwise, no
  warnings, 0 `DIFFERS`.
* the same build with `-std=c++20` -> **OK**, output byte-identical to the c++17 run (`cmp`, 73 lines both).
* `sh scratch/passes.sh`: **PASS x4** (nvcc device pass with a `__dp4a` shim, hipcc device pass with no `__dp4a`
  declared, host c++17, host c++20).
* `sh scratch/note_check.sh`: compiles and runs `q8il_note()`'s extracted text, no warnings; prints today's sm61
  lines and the `cc86` lines above.
* `python tools/check_pre75.py` (the tool the plan names): **clean**, 167 Pascal-tier sources.
* `python tools/check_hip_compat.py`: **clean** (it reads sources - no ROCm box needed; the tool's own
  pre-existing `SyntaxWarning` is unrelated to this diff and printed identically before the fixes).
* Scratch (untracked, all under `./scratch/`): `passes_check.cpp`, `shim_cuda_dp4a.h`, `passes.sh`,
  `q8il_note_check.cpp`, `note_check.sh`, the two test binaries and their logs. Nothing was written outside the
  worktree; `/opt/llm/saguaro/.venv/bin/python` is the only outside path used, for the two tools.

## The manager's GPU list (builds first - they gated everything, now unblocked)

1. Builds, in order of the review's gate: engines/qfn CUDA **sm_61** (the feature), **sm_75**, **sm_86**, **sm_120**
   regression, and the **HIP** build. Fixes 1-2 are the ones these test; the HIP stand-in says name visibility is
   right, hipcc decides.
2. ctest per card: `q8il_rows_test` (host), `mmvq_il_parity` Q8_0 cases **bitwise** (r = 0 exercises the shipped
   sm_61 table; r 1/2/4 ride the tune arm), plus the folder's suite.
3. P40 card work, unchanged from the REPORT: `mmvq_il_parity --bench --emit-table` at the Q8_0 shapes and the
   retune into `kIlRows_61` / `kIlRows58_61`; the engine A/B with the token-identity gate
   (`SAGUARO_SM61_Q8IL=0` vs unset, `SAGUARO_Q8_SM60` kept on, solo / 2 chats / MTP) with
   `native_mmvq_sm61_q8il_taken() > 0` and the `saguaro q8 rows sm61:` line as proof; `tools/test_settings_doc`;
   `tools/check_hip_compat.py` on a ROCm box if a full HIP run is wanted (its static pass is already clean here).
