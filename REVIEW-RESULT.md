# REVIEW-RESULT - port-basalt-speed-1211 (read-only code review)

**VERDICT: MERGE-WITH-NITS**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` (5 commits: `83413304a5` #7,
`cfb4fa8820` #8, `e3d896fb9d` #9, `341362ba3b` CHANGELOG+NOTICE, `2a60904dc3` the coder's REPORT) against
`PLAN-port-basalt-speed-1211.md` and `REPORT-port-basalt-speed-1211.md`. No correctness bug found; the
feature-OFF path is byte-identical; the two new CPU proofs are genuine and pass. Two low-severity nits
below. No code was edited. GPU tests were NOT run (no GPU on this host) - they are listed for the manager
at the end.

## Scope (10 files)

`CHANGELOG.md`, `NOTICE.md`, `REPORT-port-basalt-speed-1211.md`, `engines/qfn/CMakeLists.txt`,
`engines/qfn/include/strata/kernels/native_router_pick.hpp` (new),
`engines/qfn/include/strata/kernels/q4_win.hpp` (new), `engines/qfn/src/kernels/cuda/native_router.cu`,
`engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`, `engines/qfn/src/kernels/q4_win_parity.cpp` (new),
`engines/qfn/src/kernels/router_pick_parity.cpp` (new). `serve/` (incl. the generated `serve/qfn_engine.py`)
is untouched - confirmed by `git diff --name-only`.

## What was verified (all green)

**#7 router pick (`native_router.cu:128-172`, `:49-64`; `native_router_pick.hpp:40-84`).** The sort-once +
head-pop + two-integer-reductions shape is bit-identical to the old rescan loop. Tie order matches: the old
loop's total order is value-desc then smallest expert id, and `expert = lane + 32*i` orders as (i asc, lane
asc) - exactly what `pack`'s `15-i` field and `warp_min_u32` over `(slot<<5)|lane` produce
(`native_router.cu:147-149`). Exhausted lanes use key 0, below every real key (`mono(-FLT_MAX)=0x00800000`),
so they never win (`native_router.cu:144`). `unmono(mono(v))` returns the winner's bits exactly. The
documented domain caveat (-0.0 / -INFINITY cannot arise from the normaliser) is sound: softmax outputs are
>= +0 and the NaN guard yields -FLT_MAX; an all-underflow row becomes +0 * +inf = NaN -> -FLT_MAX, never -0.
The all-`-INFINITY`-logit row passes through the normaliser to all -FLT_MAX, so the pick loop never sees
-INFINITY. `redux.sync` deliberately not used (sm_80+); both reductions are xor butterflies as the old loop's
was - portable to the T4 (sm_75) / P40 (sm_61) / HIP fleet.

**#8 scores-slab transpose (`qsa_prompt_attn.cu:153-163`, `:495-499`, `:517`, `:526`, `:567-573`,
`:118-129`).** Pure layout relabel - element (row, cell) moves from `s[row][cell]` to `st[cell][row]`; every
write, the softmax walk and the p.v reads name the same logical element, same arithmetic. Slab dimensions are
correct and alias-free: `kSST = kHL ? 9 : 25` (`:162`) is >= QR (8 for G=8, 16 for G=12) and odd, so
`st[cell][row] = cell*kSST + row` cannot collide for row < kSST. kHL rows stay < 8 (softmax gated `t < G*8`
at `:512`), !kHL rows < 16. sizeof deltas reproduce exactly: kHL 8*33*4=1056 -> 32*9*4=1152 (+96 B), !kHL
16*33*4=2112 -> 32*25*4=3200 (+1088 B), matching REPORT §1.2. The old `pv_frags_hl` reader is NOT dead - the
v2/decode kernels still use it (`:899`, `:1140`, over the untouched `Smem2::p` slab), correctly scoped per
REPORT §2.3; `pv_frags_hl_t` is `[[maybe_unused]]` for the !kHL instantiation.

**#9 q4_0 gather windows (`q4_win.hpp:48-82`; `qsa_prompt_attn.cu:234-269`, `:274-322`, `:346-377`,
`:2622-2625`).** Window coverage holds for every block: `18*B >= 16*B` and `18*B+18 <= 16*B+32` for B <= 7,
and `16*7+32 = 144` = the row size, so the B=7 window ends exactly at the row end - no over-read past the
pool. `block_q4_0` is `uint16_t d` + `uint8_t qs[16]`, 18 B packed (`kv_q4.hpp:24-30`); `q4_extract<B>` pulls
the scale's 2 bytes into `d16` and the 16 qs bytes into `o[0..3]` in the same little-endian order the old
nine 2-byte `__ldg`s produced (checked B=0/1/7 by hand; the even/odd-B pattern holds for 2-6, and
`q4_win_parity` checks all 8 against a byte-at-a-time reference). The item mapping is identical old vs new:
the old gather's `i = t + 128*j` over `2*CH*BLKS` and the new `i = 0..3` give the same four (K/V, cell, block)
items per thread in the same order for all 128 threads (`b = t % 8` fixed because `128 % 8 == 0`). The
nibble decode and smem stores downstream are the gather's own, unchanged.

**Feature OFF is byte-identical.** #7/#8 have no switch and are bit-identical by construction + proof. #9's
gate (`qsa_prompt_attn.cu:2622-2625`) mirrors mode 1's exactly (`:2645-2647`): `SAGUARO_PA_Q4_PREFETCH=1`
forces on, `=0` forces off, unset = Turing-by-default via `t75 && sm75_series()`. The non-prefetch
`launch<4>` path is unchanged: the mode-4 gather at `:346-377` is outside every diff hunk, the PREFETCH
branches (`:274`, `:323`, `:503`) compile out for PF=false, and the `fetch` lambda is never called for PF=false
(its only call sites `:270`, `:321`, `:509` are all PREFETCH-gated; the two-arg `fetch` at `:2369` is a
different kernel's function). sm_80+ with the env unset takes `launch<4>` (t75 false), as before.

**Locks / threads / stdout.** No locks introduced (device kernels + single-threaded host tests). The mode-4 PF
barriers are correct: `__syncthreads()` before the decode/store (`:275`) and after the fetch (`:322`); all 128
threads reach both (the `if constexpr` is compile-time, the `if (r >= 0)` branches do not skip a barrier), so
no deadlock; mode-1 PF's V-over-K ordering is preserved by the shared sync at `:502` before the V store
(`:503-509`). Mode-4 PF uses separate `Rows` buffers (`:150`, conditional is `KV_MODE == 1 && PF`), so storing
K and V together at the chunk head is safe. No stdout in any kernel; the harnesses print single-threaded.

**Generated file.** `serve/qfn_engine.py` and all of `serve/` are absent from the diff - the constraint
"changed only via source + generator" is moot here; nothing under `serve/` moved.

**No outside-repo paths / secrets.** `git diff` (excluding the REPORT) contains no `/data`, `/tmp`, `/opt`,
`/home` path and no password/secret/token/key string. The REPORT references
`/data/llm/saguaro-q1-up-basalt-1211/...` only to state it was NOT read; its provenance claim (the intake
survey recovered from this repo's git history) is genuine - `git cat-file -e
saguaro/q1-up-basalt-1211:REPORT-up-basalt-1211.md` resolves.

**Attribution / plan conformance.** NOTICE.md carries the Basalt credit (MIT License, Copyright (c) 2026
Jesus Gulfo) and each port commit's body names its upstream commits + "our own code" + the MIT license. The
CHANGELOG bullet (`CHANGELOG.md:33-35`) is one line, under the `### Saguaro 1.3.6 (rc5)` section, in user
words. Commits are per-part with named paths exactly as REPORT §3 lists. No Co-Authored-By / Claude-Session /
Assisted-by lines in any of the five commits.

## Findings (by severity)

### Low / nit 1 - false-positive `-Warray-bounds` at -O3; REPORT §5's "-O3 clean" claim is inaccurate

`router_pick_parity.cpp` built with the exact command REPORT §5 documents -
`g++ -std=c++20 -O3 -Wall -Wextra -I engines/qfn/include ...` - emits a `-Warray-bounds` warning at
`native_router_pick.hpp:77` and `:80` (`sort_desc<8>`: "array subscript 8 is outside array bounds of
'long unsigned int [8]'"), triggered from the test's `sort_ok<8>` (`router_pick_parity.cpp:401`) passing a
`std::vector<uint64_t>` of size 8. **This is a GCC 14.2.0 false positive, not a bug:** in `sort_desc`, `l = i
^ j` with `i < 8` and `j in {1,2,4}` is always `< 8`, so `sk[l]` is never out of bounds; the exhaustive V=8
check over all 40320 permutations passes (a real OOB read could not survive it), and the binary runs rc 0.
It does **not** affect the project build: the two parity targets (`engines/qfn/CMakeLists.txt:578-583`) get
only `target_include_directories`, they do not link `strata_warnings` (so no `-Wall/-Wextra`), and `-Werror`
is opt-in (`SAGUARO_WERROR` defaults OFF, `engines/qfn/CMakeLists.txt:160`). I confirmed the CMake build of
both targets is warning-free and `ctest` passes 2/2. -O2 is clean; only -O3 warns. The shipped kernel uses a
fixed-size `uint64_t sk[V]` and compiles under nvcc with zero warnings (REPORT §5), so the warning is purely
a host-test artifact. *Suggested (optional):* note the -O3 false positive in the REPORT, or have `sort_ok`
use a fixed-size array / add a bounds hint so the documented build command stays warning-free.

### Low / nit 2 - latent out-of-bounds write in dead code (mode-4 `fetch` lambda)

In `qsa_prompt_attn.cu`, the `fetch` lambda's `if constexpr (KV_MODE == 4)` branch (`:235-255`) is **not**
gated by `PREFETCH`. For the non-prefetch instantiation `launch<4>` (PF=false), `PPT = 1` (`:222`), so `pk`
and `pv` are `uint4[1]`, yet the branch writes `pk[0..3]` / `pv[0..3]` (`:253-254`) - out of bounds. This is
**dead code for `launch<4>`**: `fetch` is called only at `:270`, `:321`, `:509`, every one PREFETCH-gated, so
the lambda's `operator()` is never invoked for PF=false and the OOB never executes - the feature-OFF path
stays byte-identical, and the prefetch instantiation `launch<4,true>` has `PPT = 4` (in bounds). No shipped
behaviour is affected; it is a latent trap if the gating ever changes or `fetch` is called for mode-4
non-PF. *Suggested (optional):* gate the branch `if constexpr (KV_MODE == 4 && PREFETCH)`, which also makes
the intent explicit.

Neither nit blocks merge; both are optional clean-ups.

## CPU-only tests I ran (the ones the plan names) - all pass

- `router_pick_parity` - built and run at -O2 and at -O3 -DNDEBUG (g++ 14.2.0): rc 0. 1496 rows x 2 shapes
  (256/8, 512/10) bitwise identical (ids + weights + drop/skip counters + skip-usage); sort exhaustive at
  V=8 (40320 permutations) and random/duplicated/adversarial at V=16; `mono` roundtrip + order OK. (At -O3
  only, the false-positive warning of nit 1 appears; the run still passes.)
- `q4_win_parity` - built and run at -O2 and -O3 -DNDEBUG: rc 0, no warnings at either level. Window coverage
  B 0..7; extraction bitwise vs the byte-at-a-time reference over 20000 random + adversarial rows; whole
  gather (32 codes + scale bits) old vs new over 20000 rows; item mapping identical for all 128 threads x 4
  items.
- CMake (CPU-only configure, fresh `scratch/build-review`): `cmake -S engines/qfn -B ... -DSAGUARO_BUILD_TESTS=ON`
  rc 0; `--target router_pick_parity q4_win_parity` builds warning-free; `ctest -R
  'router_pick_parity|q4_win_parity'` passes 2/2 - independently confirming REPORT §5.
- Static checks named by the plan (house venv python, CPU-only, no GPU): `tools/check_hip_compat.py` rc 0
  (every CUDA name the HIP build compiles has a mapping); `tools/check_pre75.py` rc 0 (184 sources, no
  unguarded sm_70+ intrinsic); `tools/check_non_linux.py` rc 0 (30 of 31; the one skip is the pre-existing
  `mtp.cpp` ggml-checkout skip). All match REPORT §5.

## GPU tests left to the manager (NOT run here - no GPU on this host)

Per REPORT §6, on the T4 (sm_75) / RX 9070 XT (gfx1201) / P40 (sm_61), in a new build dir:

1. Full engine build with `-DSAGUARO_BUILD_TESTS=ON` (the sm_75 TU compiles are proven here; the whole-engine
   build on the pinned ggml is the manager's).
2. Router bitwise gate: `ctest -R 'router_top10_parity|native_multi_parity|turbo_skip_parity|route_resident_parity|route_window_parity'`
   (`router_top10_parity` runs with `--selftest`).
3. Prompt-attention correctness: `./qsa_prompt_attn_parity 4096 512 5` and the defaults - note its q4_0 fmt
   skips below sm_80, so on the T4 it covers #8's transpose in every mode but NOT #9.
4. #9's T4 bitwise A/B (engine-level, since the harness skips q4_0 on sm_75): `--kv q4_0` +
   `SAGUARO_PROMPT_ATTN_Q4_TC=1`, same deterministic prompt batch with `SAGUARO_PA_Q4_PREFETCH=0` and `=1`,
   compare outputs bitwise, then the speed arm; unset-env default on the T4 = PF on.
5. Speed A/B for all three ports: this branch vs `3e72339715` built in a second dir - same prompt suite,
   prompt-read tok/s, greedy-token-equal (bitwise-equal outputs) check.
6. HIP (RX 9070 XT): the ROCm host build of `engines/qfn` must be green (no `hipcc` on this host; the static
   checks passed and the new code uses only HIP-mapped names), then `hip_prompt_attn_wmma 32768 2048 3`
   (regression - the wmma kernel is untouched).
7. P40 (sm_61, optional): mode 4 is unreachable there; an engine smoke (prompt equality vs baseline) covers
   #7/#8's sm_61 compile if the fleet config runs a P40 prompt path.

## Run-rule compliance

Read-only review: no code edited, nothing committed except this `REVIEW-RESULT.md` (force-added past the
shared `info/exclude` that names it, the house way cf. the coder's REPORT). Relative paths only; no `cd ..`;
no `git stash`. No GPU run (no CUDA/HIP test binary, no engine, no `nvidia-smi`). Nothing outside the worktree
read, listed or written; temp files and build dirs under the gitignored `scratch/`. No sub-agents; no
questions asked.