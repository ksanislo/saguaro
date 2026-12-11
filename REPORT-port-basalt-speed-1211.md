# REPORT-port-basalt-speed-1211 — the three bit-identical kernel speed-ups from Basalt's Top 10 (#7 router pick, #8 transposed scores, #9 q4_0 gather windows): what changed, what differs from the source, the exact card tests

Ken 12-11: plan `PLAN-port-basalt-speed-1211.md` — port REPORT-up-basalt-1211.md's Top 10 #7 (the router's pick:
sort each lane's experts once, the argmax as two integer reductions), #8 (the prompt attention's smem scores
transposed) and #9 (the q4_0 prompt-attn gather's uint4 loads through a one-chunk pipeline) onto this tree. DONE in
four commits — `83413304a5` (#7), `cfb4fa8820` (#8), `e3d896fb9d` (#9), `341362ba3b` (the CHANGELOG line + the
NOTICE credit) — on branch `saguaro/q1-port-basalt-speed-1211` off `3e72339715` (saguaro/q1-rel-136-rc5, v1.3.6-rc5).
Compile-checked on this host for sm_75/80/86/90 in both shapes, proven bitwise on the CPU where a CPU proof is
possible (two new host-only harnesses, both registered in CMake and green under ctest), static HIP / pre-sm_75 /
non-Linux checks green; **no GPU run** — the card A/B is the manager's (§6). **This is an idea port, not a code
port**: the four upstream commits are not reachable from this tree and nothing outside the worktree was read, so no
upstream code was read or copied; the kernels are this project's own (§2).

## 0. Source, license, base

- **Upstream**: Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo — https://github.com/jesdga95/basalt), commits
  `c6dc00aa6` + `e93ed1a79` (#7), `63b10c087` (#8), `af804272d` (#9). **None of the four is in this repository**, and
  this run kept every operation inside the worktree (no clone, no fetch, no read of
  `/data/llm/saguaro-q1-up-basalt-1211` or any other path outside it) — so the ports re-implement the shapes from the
  intake survey's descriptions, the way `saguaro/q1-port-t4-int8-prompt` did for PolyStrata `097a4628a`. The credit
  holds per the plan: NOTICE.md's new Basalt paragraph + each commit's body name the commits and the license.
- **The intake survey**: recovered from this repo's git history — `git show
  saguaro/q1-up-basalt-1211:REPORT-up-basalt-1211.md` into `scratch/REPORT-up-basalt-1211.md` (gitignored, not
  committed) — and read: its Top 10 #7-#9 rows and table rows 26/27/28 carry the port instructions this run followed
  (the file:line mappings, the "port = extend the existing pipeline shape" scoping for #9, the bit-identical claims).
- **Base**: `3e72339715` "Saguaro 1.3.6-rc5 (prerelease)". Version stays on the 1.3.6 line (a port task owes no bump;
  the CHANGELOG bullet goes under the rc5 section, as `88dce3a444` moved the post-rc5 bullets up into it).
- **No GPU, no engine, no nvidia-smi; nothing outside the worktree.** `serve/qfn_engine.py` and `serve/` untouched.
  New build dirs only, all under the gitignored `scratch/`. This report is committed alone, force-added past the
  shared `info/exclude` that names `REPORT-*.md` — the plan says never commit REPORT/PLAN, the operator's instruction
  to commit the report wins, per `83413fc4c7` / `c170f264be` / `88dce3a444`; the PLAN stays uncommitted.

## 1. What changed (the three ports)

### 1.1 #7 — the router's pick loop: sort once, pop the head, two integer reductions (`83413304a5`)

`engines/qfn/src/kernels/cuda/native_router.cu` — `route`, `route_multi` and `route_topk`'s pick loop, all three
rewritten the same way; new `engines/qfn/include/strata/kernels/native_router_pick.hpp` (the key map + the bitonic
network, host+device so the CPU proof runs the kernel's own code); new `engines/qfn/src/kernels/router_pick_parity.cpp`
(the CPU proof).

The old loop, per pick: rescanned every lane's V experts (`values[i] > best`), cleared the winner with a dynamic
index (`values[expert / 32] = -INFINITY`), and reduced a (float, id) pair through the 5-step `__shfl_xor_sync`
butterfly. The new shape: each lane's V experts are packed once into monotone-integer keys
(`pack(value, i) = (mono(value) << 32) | (15 - i)` — value descending, in-lane index ascending, the tie rule) and
sorted once by a bitonic network (`sort_desc<V>`, V ∈ {8, 16}, classic unrolled loop form); each pick then reduces
the lanes' heads with two integer reductions — `warp_max_u32` over the head keys, then `warp_min_u32` over the
packed `(index, lane)` among the lanes holding the max (the smallest expert id, the old loop's total order) — and
the winner's lane pops its head (`++head`); an exhausted lane's key 0 never wins (a real key is ≥ mono(-FLT_MAX)
= 0x00800000). Everything around the pick is untouched: the TurboRoute drop/skip rule, the per-lane
`selected_sum` accumulated by winning expert lane in selection order, the 2^-14 clamp, the tail.

`redux.sync` (sm_80+) is deliberately **not** ported: the fleet's CUDA cards are T4 (sm_75) and P40 (sm_61) and the
AMD card runs HIP — both reductions are xor butterflies exactly as the loop they replace was.

Bit-identical by construction: `mono` is a bijection on the non-NaN floats, `unmono` returns the winner's bits
exactly, the keys order as the floats compare on the domain the normaliser can produce (the softmax outputs are
≥ +0 and the NaN guard's -FLT_MAX; -0.0 and -INFINITY cannot arise — and there the old shape's dynamic clear is a
no-op, so a row outside the domain would diverge by the old kernel's bug, not the new one's; the domain is
documented in the proof's header). The rank loop is rolled on purpose (`#pragma unroll 1`: the ranks are a serial
chain — ptxas unrolled it to 80 registers in `route_topk`, the old loop's whole body times K).

Cost (ptxas -v, sm_75, old → new registers): `route<256,8>` 60 → 44, `route_multi<256,8>` 57 → 41,
`route<512,10>` 77 → 55, `route_multi<512,10>` 72 → 60, `route_topk<256,8>` 55 → 41; stack 32/64 B → 64/128 B
(the sorted keys index dynamically where the values array did — one local access per rank replaces V), 0 spills.
Per pick the kernel's local-memory traffic drops from V scalar loads to 1.

Proof: `router_pick_parity` (host-only, g++) runs both shapes — the old loop simulated step by step (rescan, the
(float, id) butterfly, the clear) and the new one (sort once, heads, the two integer reductions, the pop) — over one
warp per row through the kernel's own normalisation and tail: 2992 rows (1496 per shape) across mass ties,
underflow to +0, NaN and ±inf logits, injected corner values and the Turbo tables, comparing ids, weights, the
drop/skip counters and the skip-usage table bitwise — all identical. The sort is checked exhaustively at V = 8 (all
40320 permutations) and at random / duplicated / adversarial inputs at V = 16, with the key map's roundtrip and
order. It caught one real bug on the way (the proof's first reduction clobbered the head keys the `== max` test
reads — the kernel passes by value); the fixed proof passes at -O2 and -O3.

### 1.2 #8 — the prompt attention's scores slab transposed (`cfb4fa8820`)

`engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu` — `prompt_attn_kernel` (v1, the kernel every CUDA card's prompt
path runs), `Smem`'s scores slab, and a new `pv_frags_hl_t` reader.

The old slab was `[row][cell]` with the CH + 1 stride. The p.v step reads, per lane, row `gid`'s cells cA, cA+1,
cB, cB+1 and the scores step writes cells cb + 2·tig of rows gid and gid+8: across a warp those addresses reduce
to `gid + 2·tig`, which spans 14 bank values for 32 lanes — four lanes deep at values 6 and 7, so the slab's hot
reads and writes ran up to 4-way to a bank. The slab is now transposed — element (row, cell) at `st[cell][row]`,
stride 9 for the G = 8 tile's 8 rows and 25 for the G = 12 tile's 16, both odd — and the same accesses reduce to
`18·tig + gid`: four blocks of eight consecutive banks with four doubled, at most 2-way. The online softmax's walk
over one row (8 threads × PER consecutive cells) was conflict-free before and stays so at either stride. Pure
layout: every value, write and read addresses the same element of the computation as before — the output is bit-
identical by construction.

Cost: registers identical per instantiation old vs new (ptxas -v, sm_75, over modes 0/1/1-PF/3/4: Flash-Next
128/140/128/128/96, Qwen4 126/128/128/128/70, no spills either side), and shared memory grows by the slab's
difference — measured on the host (a sizeof probe over the struct): **+96 B per mode for the Qwen4 shape**
(1056 → 1152 B), +1088 B per mode for Flash-Next by the same arithmetic (2112 → 3200 B; the method is pinned by
the Qwen4 measurement and by HEAD's m1PF1 landing on the 29.2 kB the struct's own comment records). The int8 +
prefetch case that fits two blocks per Turing SM still does (2 × 30.3 kB < 64 kB), and the largest mode (55.4 kB)
stays under the opt-in limit.

Scope, deliberately: the v2 / decode kernels' `p` slabs (`Smem2`, CH2 + 1) and the v70 kernel's `s` slab
(`Smem70`, CH + 4) keep the old shape — the survey's row scoped the port to `prompt_attn_kernel`'s slab (:390-394,
:462), and those kernels' reads go through the untouched `pv_frags_hl`; they are follow-up candidates (§7).
`qsa_pattn.cu` has no scores slab at all.

### 1.3 #9 — the q4_0 gather's uint4 windows through the register pipeline (`e3d896fb9d`)

`engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu` — mode 4's (`--kv q4_0`) gather of `prompt_attn_kernel`, the
prefetch machinery extended to it, and the dispatch gate; new `engines/qfn/include/strata/kernels/q4_win.hpp`
(the window reader, host+device) and `engines/qfn/src/kernels/q4_win_parity.cpp` (the CPU proof); `engines/qfn/CMakeLists.txt`
registers both CPU proofs (including `router_pick_parity`, which §1.1 left unbuilt by the build system).

The old gather loaded each 18-byte q4_0 block with nine 2-byte `__ldg`'s — the fp16 scale, then the code bytes as
eight 16-bit pairs. The block format is ggml's q4_0 and fixed by the pools (`kv_q4.hpp`), so the port keeps the
bytes and changes the loads: a block's 18 bytes sit at 18·B in its 144-byte row (nine aligned 16-byte pieces), so
the row's pieces B and B+1 always cover them, at the in-window offset 2·B — **two aligned uint4 loads instead of
nine 2-byte ones**, the scale riding along in the same window. A thread's four items (K and V, cells t/8 and
t/8+16) all carry block b = t % 8 — fixed because its item indices are i = t + 128·j and 128 % 8 == 0 — so one
switch on b extracts all four with constant-indexed shifts and ors (`q4_extract<B>`, eight cases), and the
gather's own nibble decode and shared-memory stores run unchanged on the extracted words. The lanes sharing a row
load the row's pieces once each (the neighbouring windows overlap, but hit the same sectors), so the row's bytes
are fetched once as before.

The loads go through the register pipeline #1821 (xrip) built for mode 1 ("Turing has no cp.async, and at 1 block
per SM the gather's latency was the kernel's largest stall"): `PREFETCH` now covers mode 4, the fetch loads the
next chunk's windows into `pk`/`pv` while this chunk computes, and the chunk head decodes and stores them, then
fetches the one after — in flight while the scores and p.v run. The dispatch follows mode 1's gate exactly: a
Turing card by default (`t75 && strata::sm75_series()`), the new `SAGUARO_PA_Q4_PREFETCH=0 / 1` forcing it off / on
anywhere. The non-prefetch instantiations are untouched (the V-over-K store stays mode 1's, the scalar gather
stays for everywhere else; sm_80+ keeps today's `launch<4>` unless the env asks otherwise). Turing's mode 4 still
needs its existing `SAGUARO_PROMPT_ATTN_Q4_TC=1` opt-in (the #1581 gate, unchanged).

Cost: the new instantiation costs no registers beyond mode 1 PF's (ptxas -v, sm_75: 128 Flash-Next / 126 Qwen4,
**0 bytes spill**, the 8-case switch table 28 bytes of cmem[2]; every pre-existing instantiation's count is
unchanged old vs new — 96/70 for mode 4 non-PF included), `sizeof(Smem<4, true>)` equals `sizeof(Smem<4, false>)`
(29520 B — the K/V union stays mode 1's), so the occupancy is the 2 blocks per SM mode 4 runs at today. The switch
is warp-divergent by construction (eight cases, one per block index): a few constant-index ops per case against
the nine 2-byte loads it replaces and the latency the pipeline hides — the card A/B decides (§6).

Proof: `q4_win_parity` (host-only) checks the window coverage (18·B ≥ 16·B and 18·B+18 ≤ 16·B+32 for B ≤ 7), the
eight extraction cases against a byte-at-a-time reference over 20000 random + adversarial rows (all-zero,
all-0xFF, walking bytes, nibble-alternating, 0x80-with-flipped-scale-bytes), the whole gather old-shape against
new over 20000 rows (the 32 codes and the scale's bits), and the item mapping — the same four (K or V, cell,
block) items per thread in the same order for all 128 threads. It passes at -O2 and -O3; the -O3 run caught a bug
in the proof's own reference (a 2-byte memcpy into the uint32 `d16` left its top half uninitialized — the kernel
is unaffected: every extraction case zero-extends, and the decode casts to uint16), fixed in the same commit. A
mutated extraction (one case's words swapped, and a mutated `d16`) fails the proof — the harness is not vacuous.

## 2. What differs from the source (the plan's question)

1. **Idea port, not code port.** The four upstream commits are unreachable from this tree (§0), so nothing upstream
   was read or copied: #7 re-implements "sort once + pop, argmax as two integer reductions", #8 the "scores in smem,
   transposed" layout, #9 the "uint4 loads through a one-chunk pipeline" — each on this tree's own kernel structure
   (our TurboRoute tables, our ggml-format q4_0 pools, our Smem/launch machinery), which differ from theirs kernel
   by kernel. The commit bodies and NOTICE.md say so per house rule.
2. **`redux.sync` not ported** (#7): upstream's argmax may use it on sm_80+; the fleet's CUDA cards are T4 (sm_75)
   and P40 (sm_61) and the AMD card runs HIP, so both reductions stay xor butterflies — portable everywhere the
   kernels run, and the loop they replace was a butterfly too.
3. **#8's scope is the v1 kernel** (the survey's cited lines). The v2 / decode kernels' `p` slabs and the v70
   kernel's `s` slab keep the old shape (§1.2) — follow-up candidates, not part of this port.
4. **#9's pipeline gating is ours.** Upstream's dispatch is unknown; ours follows mode 1's existing PF gate
   (`t75 && sm75_series()`, env-forced both ways) so the escape hatch and the default-on-Turing rule match the
   precedent the survey told us to extend. The extraction switch's divergence cost is a measured item (§6), not an
   inherited claim.
5. **Their numbers are theirs.** The survey's -8…-14% on the q4_0 prompt-attn read (and any router / transpose
   figures) were measured on their engine, their cards; none is inherited here — §6 is how our T4 gets ours.

## 3. Files (the four commits)

- `83413304a5` (#7): `engines/qfn/src/kernels/cuda/native_router.cu`, `engines/qfn/include/strata/kernels/native_router_pick.hpp` (new), `engines/qfn/src/kernels/router_pick_parity.cpp` (new).
- `cfb4fa8820` (#8): `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`.
- `e3d896fb9d` (#9): `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`, `engines/qfn/include/strata/kernels/q4_win.hpp` (new), `engines/qfn/src/kernels/q4_win_parity.cpp` (new), `engines/qfn/CMakeLists.txt` (the two CPU proofs registered; the `router_pick_parity` registration rides along).
- `341362ba3b`: `CHANGELOG.md` (the one line under 1.3.6), `NOTICE.md` (the Basalt credit paragraph).

## 4. Switches and defaults (the plan's rule, applied)

The plan: "Each behind no switch only if bit-identical: add/extend the parity harness to prove it on CPU reference
where possible."

- **#7 and #8: no switch** — bitwise by construction, with the CPU proof for #7 (§1.1) and the layout-only
  argument for #8 (§1.2). They are on for every card that runs the kernels.
- **#9: `SAGUARO_PA_Q4_PREFETCH`** (=0 / =1 forces off / on; unset: a Turing card by default since K1, as mode 1's
  `SAGUARO_PA_V1_PREFETCH` does; `SAGUARO_SM75_PERF=0` turns it off with the series, each kernel's own switch
  winning in both directions per sm75_series.hpp's rule). It is bitwise too (the CPU proof), but it rides mode 1's
  pipeline precedent, which kept a switch for the card A/B and the escape hatch — the divergence cost is a measured
  item, so the hatch stays. Turing's mode 4 keeps its existing `SAGUARO_PROMPT_ATTN_Q4_TC=1` opt-in (unchanged),
  and `SAGUARO_PROMPT_ATTN_Q4=0` still drops to the old kernel (unchanged).
- No settings-doc, env-table or arch-default changes: `SAGUARO_PA_Q4_PREFETCH` is a kernel-path knob read where
  mode 1's is read; the switch-table generator's inputs are untouched (the plan names no settings surface).

## 5. Tests run, and their results (all CPU-only, one at a time)

- **nvcc syntax checks** (after each port): `nvcc -c -arch=sm_75/sm_80/sm_86/sm_90 -std=c++20 --use_fast_math
  -DSTRATA_VERSION='"1.3.6"' [-DSAGUARO_KGEO_QWEN4=1] -Iengines/qfn/include` over `native_router.cu` and
  `qsa_prompt_attn.cu`: rc 0, zero warnings, all four arches × both shapes (Flash-Next G = 12 and Qwen4 G = 8).
  The three touched TUs need no ggml headers, so the pin question (`758aae5` vs `3cf03257f`-class noise) does not
  arise here; the full engine build on the pinned ggml is the manager's (§6).
- **ptxas profiles** (§1.1-§1.3's numbers), old vs new, both shapes.
- **Host sizeof probes** (`scratch/`, not committed): the Qwen4 shape's per-mode `sizeof(Smem)` old vs new
  (+96 B/mode), and `sizeof(Smem<4, true>) == sizeof(Smem<4, false>) == 29520`.
- **`router_pick_parity`**: g++ -std=c++20 -O2/-O3 -Wall -Wextra clean; 2992 rows × 2 shapes bitwise; the sort
  exhaustive at V = 8; the key map's roundtrip + order; §1.1's caught-and-fixed bug noted there.
- **`q4_win_parity`**: g++ -std=c++20 -O2/-O3 -Wall -Wextra clean; coverage + extraction + gather + mapping all
  green (§1.3); mutation-checked (a swapped case and a mutated d16 both fail it, rc 1).
- **CMake (CPU-only configure)**: `cmake -S engines/qfn -B scratch/build/cfg -DSAGUARO_BUILD_TESTS=ON` rc 0; both
  proof targets build with the project's own flags (-O3 -DNDEBUG) and `ctest -R 'router_pick_parity|q4_win_parity'`
  passes 2/2 — the -O3 ctest run is what caught the proof's uninitialized `d16` (§1.3).
- **`tools/check_hip_compat.py`** rc 0 (every CUDA name the HIP build compiles has a mapping; the new code uses
  only names the file already used for HIP: `__ldg`, `uint4`, `make_uint4`, `__vsub4`, `__ushort_as_half`).
  **`tools/check_pre75.py`** rc 0 (184 sources; no sm_70+ intrinsic outside an sm_61-safe guard).
  **`tools/check_non_linux.py`** rc 0 (30 of 31; the one skip is the pre-existing `mtp.cpp` ggml-checkout skip) —
  run for completeness though no shared core was touched (the two new headers live under `strata/kernels/` and
  carry host fallbacks, proven by the g++ builds).
- **Not run here**: any GPU test binary, the engine, nvidia-smi (no GPU on this host); the HIP host build (no
  `hipcc`, no ROCm — the first real HIP compile is the manager's, §6); the full engine build (the manager's).

## 6. The manager's card batch (the plan's "per-kernel A/B the manager runs")

On the T4 (sm_75), inside this worktree, in a new build dir:

1. **build** — the standard engine build with `-DSAGUARO_BUILD_TESTS=ON` (the sm_75 TU compiles are proven here,
   §5; the whole-engine build is the manager's), then the parity harnesses.
2. **the CPU proofs, anywhere** — `ctest -R 'router_pick_parity|q4_win_parity'` (2 tests; they need no GPU).
3. **the router's bitwise gate** — `ctest -R 'router_top10_parity|native_multi_parity|turbo_skip_parity|route_resident_parity|route_window_parity'`
   (all registered; `router_top10_parity` runs with `--selftest` via its add_test). These are the bitwise harnesses
   over `route` / `route_multi` / `route_topk` and the Turbo skip contract.
4. **the prompt attention's correctness gate** — `./qsa_prompt_attn_parity 4096 512 5` and
   `./qsa_prompt_attn_parity` (defaults 32768/2048/5): the error-bound harness (1e-4 vs the FP32 kernel it
   replaces, plus the FP64 ratio), over fp16 / int8 / q4_0 pools — note its q4_0 fmt **skips below sm_80** (its own
   gate), so on the T4 it covers #8's transpose in every mode and #9 not at all; #9's T4 gate is item 5.
5. **#9's T4 bitwise A/B (engine-level, since the harness skips q4_0 on sm_75)** — with `--kv q4_0` and
   `SAGUARO_PROMPT_ATTN_Q4_TC=1`: run the same deterministic prompt batch with `SAGUARO_PA_Q4_PREFETCH=0` and
   `=1` and compare the outputs bitwise (the greedy-token-equal A/B the fleet's config runs); then the speed arm
   (prompt-read tok/s, the two envs, same batch). Unset-env default on the T4 = PF on (the series rule).
6. **the speed A/B for all three ports** — this branch vs `3e72339715` (saguaro/q1-rel-136-rc5) built in a second
   new build dir: the same prompt suite (the 4 x T4 config's, plus a solo chat), prompt-read tok/s and the
   greedy-token-equal check (bitwise-equal outputs are the claim — the A/B confirms it on the card and times it).
   Per-kernel timing if wanted: the router kernels and `prompt_attn_kernel` are visible in any profiler trace of a
   prompt pass; the plan asks for the A/B, not a profiling session.
7. **HIP (RX 9070 XT, gfx1201)** — the ROCm host build of `engines/qfn` must be green (this host has no `hipcc`;
   the static checks passed, §5, and the new code uses only HIP-mapped names, but the first real HIP compile is
   the manager's); then `hip_prompt_attn_wmma 32768 2048 3` (registered; runs on gfx12, skips 77 elsewhere) — the
   wmma kernel is untouched by this port, it is the regression check that the TU still compiles and runs there.
8. **P40 (sm_61)** — mode 4 is unreachable there (the dispatcher's volta gate) and the pre-sm_75 build's checks
   passed statically (§5); if the fleet's config runs a P40 prompt path, the engine smoke (prompt equality vs the
   baseline build) covers #7/#8's sm_61 compile; otherwise nothing is owed.

## 7. Open questions

1. **The card numbers** — every speed figure here is unmeasured (§2.5); the manager's A/B (§6.6) decides what the
   CHANGELOG line's "faster" is worth on our cards, and whether the report should carry figures.
2. **#9's divergence cost** — the eight-case switch is warp-divergent by construction; if the T4 A/B shows the
   decode phase's ALU outweighing the hidden loads, `SAGUARO_PA_Q4_PREFETCH=0` is the escape hatch and a
   mapping that keeps b warp-uniform (two blocks per warp, the analysis in `q4_win.hpp`'s header) is the redesign.
3. **#8's follow-up slabs** — the v2 / decode kernels' `Smem2::p` (CH2 + 1) and the v70 kernel's `Smem70::s`
   (CH + 4) keep the old shape (§1.2); transposing them is the same move on the same argument, owed only if the
   v2 / v70 paths ever matter on a fleet card (v2 is the sm_80+ IMMA path — no CUDA sm_80+ card is in the fleet).
4. **The CHANGELOG's placement** — the bullet went under the rc5 section (the 1.3.6 section), as `88dce3a444` moved
   the post-rc5 bullets up into it; if the manager keeps post-rc5 work out of the released section's bullets, the
   line moves as-is.
5. **`router_top10.cu`** — the pinned llama.cpp-contract kernel is untouched (the plan scopes #7 to
   `native_router.cu`; the top10 kernel's contract is its own). If the router A/B shows the pick loop matters
   there too, it is a separate decision (its contract pins its output order, not its loads).

## 8. Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` — there is no GPU and no ROCm on this host).
Nothing outside the worktree read, listed or written (the intake survey came from this repo's git history via
`git show`; relative paths only, the one exception being the house venv python for the check tools). Temp files,
the compile objects and the CMake dir under the gitignored `scratch/`. New build dirs only. Named-path commits,
one per part, no Co-Authored-By / Claude-Session / Assisted-by lines. This report force-added past the shared
`info/exclude` that names `REPORT-*.md` (the house way, cf. `83413fc4c7`); the plan said never commit REPORT/PLAN,
the operator's instruction to commit the report wins; the PLAN stays uncommitted. No sub-agents; no questions asked
(unattended); test modules run one at a time, only the ones the plan and the ports name.