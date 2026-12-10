# REPORT-port-pcie-fast-link.md - the PcieAuto fast-link rule ported (Strata PR #8859 -> SAGUARO_PCIE_FAST_LINK)

Branch `saguaro/q1-port-pcie-fast-link` over 39e2655b4f (dev: 1.3.6-dev). The plan carried out step by step, a
commit per step: the rule as a pure header with a CPU test (246776f27d), the engine wiring behind the opt-in
switch (4118268d3c), the manager's per-host card A/B tool with its CPU test (a2ec764fcb), the CHANGELOG line and
the NOTICE.md credit (e05bc541a4), and this report. CPU tests and compile checks only - no GPU of any kind was
touched (no engine, no CUDA/HIP test binary, no nvidia-smi load; the cards serve other work): every card check
is listed for the manager at §6. The switch is **default OFF** until the manager's card A/B says otherwise (the
plan's rule).

## 1. What STRATA_PCIE_FAST_LINK changes, and where the win comes from

Read from the PR itself (`gh pr view/diff 8859 -R Niko1221/Strata`, the plan's own sanction; the diff is kept at
scratch/pr8859.diff) and the survey's top #3 (REPORT-up-strata-1209.md §2 #3, read out of git history -
saguaro/q1-up-strata-1209:REPORT-up-strata-1209.md, the worktree's history carrying it).

The plan asks whether the PR changes transfer sizes, pinned vs pageable memory, expert-streaming chunking or the
copy engines. **It changes none of them.** The expert arena's reads are already pinned host-memory copies (our
tree says so over its own probe: "copies from pinned host memory, as the expert arena's reads are",
engines/qfn/src/program/generate.cpp:2720), and the PR touches no copy path, no chunking, no engine selection.
Its three files are: a header with the rule's pure functions (`pcie_fast_link_on`, `pcie_start_frac_fast`,
`pcie_share_for_fast`, the constants 20.0 GB/s and 0.75), the wiring in generate.cpp (the start-up jump,
single-GPU only, and PcieAuto::window's refinement), and 12 unit assertions.

**The win is the elimination of CPU-pool wakeups.** With `pcie_frac < 1.0`, every layer that misses even 1-2
experts wakes the CPU expert pool and pays its per-layer dispatch/barrier stall - Strata measured 1.82 ms/round
on IQ3_S and 6.47 ms/round on UD-Q4_K_XL - even though a fast PCIe link plus the GPU handles 100% of the misses
cheaper (`pcie_frac = 1.0`, 0 CPU experts). Their measurement (RTX 5080 16 GB, 28.9 GB/s H2D, n=3 medians,
serve, DFlash2, seed 42): +36.4/+44.0/+47.4% on IQ3_S and +46.8/+18.4/+57.5% on UD-Q4_K_XL across three
workloads. The rule is gated on the MEASURED link, never the card's name: `>= 20 GB/s` (a PCIe 4.0/5.0 x16) and,
when PcieAuto refines, `>= 0.75 * pool_rate`; a slow link (their RTX 4060 Ti on a 3.2 GB/s chipset slot stays at
0.09), an integrated GPU/APU, their 026 defaults profile, an explicit `--pcie-frac` and the unset switch remain
100% unchanged. A dual 5080+4060 Ti split is guarded by the start-up jump being single-GPU only (an asymmetric
split must never apply GPU 0's 1.0 to a slow secondary).

## 2. Mapped onto engines/qfn's expert streaming / PCIe paths

We already have PcieAuto (the survey's finding holds): `pcie_frac` / `pcie_frac_auto` / `pcie_probe_gbps`
(generate.cpp:908-910), the start-up probe (four 256 MiB pinned bursts, the fastest reading - #485's
disturbance fix), the start-up rule `pcie_frac_for_gbps` (the base 0.55 for native packs from 20 GB/s up,
proportional below), and PcieAuto::window's balance refinement (link / (link + 1.85 * pool rate), rounded to
0.05, within [0.10, 0.60] - our ceiling is 0.60 where Strata's is 0.95). The share is applied as
`pcie_num = pcie_frac * 256` (generate.cpp:13504): per layer, the LAST `pcie_num/256` of the missed experts in
routing order go to the GPU over the PCIe copy path, the rest to the CPU pool (expert_source.cpp:5388,
:5439-5440; `PcieModel::pick` is the adaptive alternative under SAGUARO_PCIE_BALANCE, untouched).

The gap is exactly Strata's: our ceiling (0.55 start / 0.60 refinement) never reaches 1.0, so on a fast-link
card the pool is still woken for the 1-2 leftover misses per layer. The port adds the jump; nothing else moves.

Per host (the plan's list): **mangonel** (PCIe 3.0 x16, ~15.75 GB/s), **P40** (PCIe 3.0 x16) and the **T4** box
(PCIe 3.0 x16) all measure below the 20 GB/s gate - the rule never fires there, the A/B is the guard's exercise.
The **RX 9070 XT** (gfx1201, PCIe 5.0 x16, ~50+ GB/s measured) is the fast-link card where the rule fires. The
survey's caveat ("confirm PcieAuto engages on gfx1201, not just gfx1100") is answered in part by construction:
our PcieAuto's auto-refine is default-on on HIP gfx1200/gfx1201 (`decode_defaults_arch_ok`), and the new rule
is arch-independent (measured link + discrete + the switch), so it applies on the 9070 XT's HIP build too - the
on-card confirmation is the start-up line the A/B tool reads (§6). Strata's `v026` defaults-profile term has no
counterpart in this tree and drops out (disclosed, §7). The discrete gate reads the card the way the tree reads
it: `cudaDevAttrIntegrated` via `cudaDeviceGetAttribute` on CUDA (the ABI-stable #542 reading), the device
property on HIP (the igpu sites) - an APU (Strix Halo and kin) stays unchanged, as upstream's does.

## 3. The port - what changed, and the exactness statement

**SAGUARO_PCIE_FAST_LINK** (explicit 0/1: unset or 0 = off = today's behavior byte for byte; the "auto rule" is
the measured-link gate inside - the engine decides from the probe and the pool's speed, never from a device
name). Reading of the plan's "(auto rule + explicit 0/1)": the port consists of the automatic measured-link rule
behind an explicit 0/1 switch - Strata's own shape; a three-valued `auto` env was not built (the plan's "default
OFF until the manager card A/B" reads as the switch's off state). If the manager meant a three-valued switch, it
is a small change (§7).

Files (commits 246776f27d, 4118268d3c):

- `engines/qfn/include/strata/core/pcie_fast_link.hpp` (new) - the rule, stated once: `kPcieFastLinkMinGbps`
  20.0, `kPcieFastLinkRatio` 0.75, `kPciePoolFactor` 1.85 (now the one source - `PcieAuto::kPoolFactor` takes
  it from here), `pcie_fast_link_on(discrete, env)`, `pcie_start_frac_fast(gbps, base, fast_link)`,
  `pcie_share_for_fast(link, r, ceiling, fast_link)`. Pure, host-only, dependency-free - the image_arch.hpp
  house shape.
- `engines/qfn/src/core/pcie_fast_link_test.cpp` (new) + its registration in the engines/qfn arch/spec test
  block (CMakeLists.txt, ctest `pcie_fast_link_test`) - 18 checks, CPU only (the card is the (link, pool rate,
  ceiling) triple). `docs/design/arch14/gpuless-ci.md`'s ctest table row follows (the L-4 lesson: the block is
  now 11 registrations, :1709-1743).
- `engines/qfn/src/program/generate.cpp` - `pcie_fast_link_enabled()` (:2662, one-shot; on Metal it returns
  false before reading the switch - the house idiom at :13461's "the switch stays unread there, as if the
  feature did not exist"); the start-up probe's `bw > 0` arm (:4511-4532): one card +
  switch on + `bw >= 20` -> `pcie_frac 1.00` with its own line naming the switch and `--pcie-frac` as the way
  out, `pcie_frac_auto = false` (Strata's shape - a 1.00 start is never refined down); PcieAuto::window
  (:2940) goes through `pcie_share_for_fast` (the jump when the link carries 0.75 of the pool's rate, past the
  0.60 ceiling). The per-stage split refinement, the canonical pack's 0.2 start, `pcie_frac_for_gbps`'s other
  callers and the `SAGUARO_PCIE_BALANCE` / `SAGUARO_PCIE_AUTO_SPLIT` paths are untouched - as in Strata's PR.
- `tools/test_repeatable_switches.py` - the new read classified in REVIEW: inert under `--repeatable` (pcie_frac
  is pinned 0, so the default/auto block never runs; pcie_frac_auto pinned false, so PcieAuto never refines).

Feature-off identity: `pcie_start_frac_fast`'s non-fast arm IS `pcie_frac_for_gbps`' rule; `pcie_share_for_fast`'s
non-fast arm IS the old inline balance formula (same 1.85, same 0.05 rounding, same [0.10, 0.60] clamp); the
else-arm's log line, comment and assignment keep their order. With the switch unset, every path is today's.

**Exactness - do the output bits change? Yes, they can.** The share moves missed experts between the CPU pool's
kernels and the GPU's PCIe copy+compute path, which are not bit-identical - that is why `--repeatable` pins
`pcie_frac` 0 ("the CPU computing every missed expert", repeatable.hpp:66, :82). Strata treats the GPU expert
path as canonical and calls the switch "exact-pending-the-KL-gate"; the survey (#3) agrees. Our KL gate
(tools/qfn/kl.py) pins `--pcie-frac 0` for its own determinism, so it does not measure this switch as-is - the
manager's A/B reports the answer movement, and the KL gate with that pin lifted for the switch's two arms is the
house template if the default ever flips (§6.4). With the switch off - the shipped state - nothing changes.

No locks, no threads, no new stdout (the one new line is the house's stderr log idiom); serve/qfn_engine.py
untouched (the generated-file rule not engaged); no paths outside the worktree except the plan's own gh fetch
(§8).

## 4. Tests run (CPU only, one at a time, on the final tree)

The plan names no test module; these are the ones this branch's changes require (the house's shape for a new
rule: a pure header + a CPU test, the image_arch precedent):

- `pcie_fast_link_test` - 18 checks: g++ 14.2 `-std=c++20` and `-std=c++17`, `-Wall -Wextra -Werror`, clean and
  ok; cmake configure + build + `ctest -R ^pcie_fast_link_test$` 1/1 passed. (The step-1 commit body says "19
  checks" - a miscount, disclosed; the file carries 18.)
- `tools.test_repeatable_switches` - 5/5 OK (the new read is classified; no stale entries).
- `tools.card_tests.test_pcie_fast_link_ab` (new, 18 checks) - the A/B tool's pure halves: the tool's gate
  constant pinned to the header's `kPcieFastLinkMinGbps` (the two cannot drift), the log parsing on recorded
  snippets of generate.cpp's four line shapes (probe / fast probe / probe-failed / INFO / refinement / DONE),
  and the verdict matrix (fast-link engagement, the slow-link guard, drift, probe noise, the unreadable shapes,
  the split no-op, the median over pairs).
- `tools.card_tests.test_card_checks` - 60/60 OK (the tool added to the module's --help and py_compile lists,
  as the house did for dflash_vs_mtp).

## 5. Compile checks (sm_75, sm_61, HIP syntax; Metal untouched)

- generate.cpp, CUDA shape: `g++ -std=c++20 -fsyntax-only` (strata includes + the system CUDA 13.1 headers)
  rc 0; `nvcc 13.1 -arch=sm_75 -x cu -c` rc 0 - the two pre-existing expert_source.hpp virtual-override warnings
  only (a file this branch does not touch).
- sm_61: CUDA 13.1 refuses it ("Unsupported gpu architecture 'sm_61'" - and the tree's own build says the
  pre-sm_75 cards "need a CUDA 12.x toolkit: CUDA 13 dropped sm_60 and sm_70",
  engines/qfn/CMakeLists.txt:299-300). generate.cpp carries no device code (0 `__CUDA_ARCH__` uses), so the arch
  dimension does not touch this TU; the P40's sm_61 engine build runs on the manager's CUDA 12.x toolkit (§6.3).
- HIP syntax: no ROCm on this box (the house's standing situation). Every CUDA name the new code uses is mapped
  in the shared `include/maya/hip_compat/cuda_runtime.h` shim that engines/qfn's HIP build force-includes
  (engines/qfn/cmake/hip_backend.cmake:94-135): `cudaGetDevice`, `cudaGetDeviceProperties`, `cudaGetLastError`,
  `cudaDeviceProp` -> `hipDeviceProp_t`, `cudaSuccess`, `cudaError_t`, `cudaDeviceGetAttribute`,
  `cudaDevAttrIntegrated` -> `hipDeviceAttributeIntegrated` - and the same names and fields are already used
  under `SAGUARO_USE_HIP` in this very TU (`decode_defaults_arch_ok`, the igpu block's `ad.integrated` /
  `up.integrated`). The real HIP compile is the manager's (§6.3).
- Metal: untouched by construction - `pcie_fast_link_enabled()` returns false before reading the switch there
  (the house's "the switch stays unread there, as if the feature did not exist" idiom); no Metal compile run
  (the plan: Metal untouched unless stated).

## 6. The A/B the manager should run (per host) - and every GPU check left undone here

The tool: `tools/card_tests/pcie_fast_link_ab.py CONFIG --port P [--pairs N] [--max-tokens N]` (commit
a2ec764fcb). Per pair it starts a fresh cardrun test copy of the config - its own log and session folder, no
api_key, `SAGUARO_TEST_EXE`'s build when named - for each arm (the switch unset, then `=1` in the config's
"env", the arms' order alternating), asks one greedy prompt, and reads the engine's own facts out of the log:
the start-up PCIe probe line, PcieAuto's refinement lines, the INFO line's `pcie_frac=`, the DONE line's decode
ms. The hard FAILs are what noise cannot explain (the switch's line on a slow link; no jump on a fast
single-GPU link; an arm that never answered; a probe in neither arm or only one - a `--pcie-frac` config is the
wrong shape for this check); the tok/s delta and the answer movement are reported, never required.

1. **RX 9070 XT (gfx1201, HIP, Linux) - the fast-link card, where the rule fires.** A Qwen4-35B-A3B
   UD-Q4_K_XL (the quant we ship) partial-VRAM config, ONE card, no `--pcie-frac`, stock except the switch:
   `./tools/card_tests/pcie_fast_link_ab.py <config> --port <p> --pairs 2`. Expect: the ON arm's start line
   `pcie_frac 1.00 (SAGUARO_PCIE_FAST_LINK=1, link >= 20 GB/s; ...)`; the OFF arm at 0.55 refining down (its
   refinement lines also answer the survey's "PcieAuto engages on gfx1201" caveat); the decode delta in
   Strata's class; the answer movement reported (weigh it - §3).
2. **A PCIe 3.0 host (mangonel, or the P40, or the T4 box) - the guard's exercise.** The same tool, same shape:
   expect the guard to hold - the ON arm starts on the OFF arm's rule (~0.43 at a 15.8 GB/s reading, never the
   switch's line), the start shares within one 0.05 step (the probe's noise; a drift is reported, a failed probe
   fails the pair), answers identical modulo PcieAuto's refinement landing differently between any two runs
   (the tool says so in its own line).
3. **Builds after the generate.cpp change** (none run here): the engine's CUDA builds (sm_75 for the T4, sm_61
   for the P40 on the manager's toolkit) and the HIP build (`tools/qfn/build_hip.sh` / the qfn-hip-compile job -
   the §5 name-mapping is the off-card proxy); `ctest` with the new `pcie_fast_link_test` (CI runs it once
   SAGUARO_BUILD_TESTS is on for engines/qfn).
4. **If the A/B wins and the default is to flip on**: the golden/KL gate per the house template - tools/qfn/kl.py
   with its `--pcie-frac 0` pin lifted for the switch's two arms (the survey #3's "exact-pending-the-KL-gate"),
   on the 9070 XT and a T4/P40 reference.

Nothing else GPU is owed from this branch: no parity herds, no engine runs, no nvidia-smi/rocm-smi - the plan
ran CPU tests and compile checks only, and the cards served other work throughout.

## 7. Open questions

1. **The CHANGELOG's second, empty `### Saguaro 1.3.6 (unreleased)` header** (a merge artifact of 39e2655b4f,
   under the section this branch's line went into) - left as it is; the merges own the section's consolidation.
2. **The answer movement's acceptability** on the fast-link card: the switch is numerically non-neutral (§3);
   Strata treats the GPU expert path as canonical. The manager's call after the A/B / the lifted-pin KL.
3. **The canonical Q2_0 pack on a fast-link card**: its start stays 0.2 (untouched, as in Strata's PR) but
   PcieAuto's window fast path can refine it to 1.0 there - unmeasured; the A/B's UD-Q4_K_XL shape does not
   exercise it.
4. **The switch's value shape**: built as Strata's explicit 0/1 behind the automatic measured-link rule (§3's
   reading); a three-valued `auto` was not built.
5. **Strata's `v026` term** has no counterpart here (disclosed, §2); if a 026-like defaults profile ever lands,
   the gate should carry it.
6. **SAGUARO_PCIE_BALANCE / SAGUARO_PCIE_AUTO_SPLIT interactions**: untouched by this port (as in Strata's PR);
   the A/B runs stock configs except the switch, so the two never mix in the measurement.

## 8. Hygiene and disclosures

- Four step commits (one per numbered step, named-path `git add`, no `git add -A`) + this report, force-added
  past the shared `info/exclude` that names `REPORT-*.md` (the house way); no Co-Authored-By, Claude-Session or
  Assisted-by lines. PLAN-port-pcie-fast-link.md stays uncommitted (the exclude names `PLAN-*.md`).
- Credit: the plan's "credit the source in NOTICE.md + commit body (MIT/Apache only)" - Strata is MIT (NOTICE.md
  keeps their license and notices; engines/qfn/LICENSE likewise), so the port and the credit are license-clean:
  NOTICE.md carries the port's paragraph (the files, PR #8859, MIT, Copyright (c) 2026 Strata contributors, the
  URL, what is upstream's and what is this tree's), and every step's commit body names the source.
- Network: the plan's own sanction only - `gh pr view/diff 8859 -R Niko1221/Strata` (kept at scratch/pr8859.diff).
  No data path outside the worktree was read, listed or written: the compile checks ran the system toolchains
  (g++ 14.2, /usr/local/cuda's nvcc 13.1 - a toolkit, not data; its one header read was cudaDevAttrIntegrated's
  declaration, to confirm the attribute exists), and `/opt/rocm` does not exist here. scratch/ (gitignored) holds
  the PR diff, the survey report read out of git history, and the build outputs.
- The step-1 commit body's "19 checks" is a miscount (the file carries 18) - disclosed, §4.
- The survey report (REPORT-up-strata-1209.md) was read from git history (saguaro/q1-up-strata-1209 branch),
  not from the worktree's files - the plan names it as a source and the worktree's history carries it.
