# REVIEW-RESULT.md - review of `git diff 39e2655b4f..HEAD` (port-pcie-fast-link, 5 commits over the base)

**Verdict: MERGE-WITH-NITS.** The port is faithful to Strata PR #8859 (checked against the kept diff at
scratch/pr8859.diff), the feature-OFF behaviour is value- and byte-identical (both non-fast arms are the
tree's own formulas, constants and log order preserved), the switch is default-off, the CPU tests genuinely
exercise the rule and all pass on my re-run, the generated file is untouched, and the hygiene (NOTICE credit,
CHANGELOG line, no secrets, no out-of-repo paths, named-path commits, no trailer lines) checks out. One
medium disclosure gap (NVFP4 packs, below) and a few low/nit findings; none blocks the merge as shipped
(the switch stays off until the manager's card A/B), but the NVFP4 gap should be weighed before any default
flip and is worth a line in the report's open questions.

## What I verified myself (this review, CPU only, relative paths, outputs under scratch/)

- Re-ran the four CPU test modules the report names, one at a time:
  - `pcie_fast_link_test` compiled direct with g++ 14.x `-std=c++20` and `-std=c++17`, `-Wall -Wextra
    -Werror`: clean, `ok` both standards (the ctest registration at engines/qfn/CMakeLists.txt:1728-1730 is
    present; the docs row in docs/design/arch14/gpuless-ci.md matches - 11 registrations, `pcie_fast_link_test:1728`).
  - `tools.test_repeatable_switches` 5/5 OK; `tools.card_tests.test_pcie_fast_link_ab` 18/18 OK;
    `tools.card_tests.test_card_checks` 60/60 OK (the venv python).
- The test file carries 18 checks (the report's disclosed "19" miscount in the step-1 commit body is real;
  the file itself is right).
- `engines/qfn/src/program/generate.cpp` re-checked: `g++ -std=c++20 -fsyntax-only` with the strata includes
  and the system CUDA headers (plus `-DSTRATA_VERSION`, the build's define) rc 0 - the report's compile
  claim holds. I did not re-run nvcc/sm_75 or any HIP compile (no ROCm here; the manager's list stands).
- Feature-off identity, read line by line: `pcie_start_frac_fast`'s non-fast arm
  (engines/qfn/include/strata/core/pcie_fast_link.hpp:45) IS `pcie_frac_for_gbps`
  (engines/qfn/src/program/generate.cpp:2796-2798), same expression; `pcie_share_for_fast`'s non-fast arm
  (pcie_fast_link.hpp:54) IS the old inline balance formula - same 1.85 (`kPciePoolFactor` now the one
  source, `PcieAuto::kPoolFactor` takes it, generate.cpp:2914), same 0.05 rounding, same [0.10, 0.60] clamp
  (the 0.60 is passed explicitly at generate.cpp:2940); the else-arm's log line, comment and
  `pcie_frac_auto` assignment keep their order (generate.cpp:4523-4531 vs the base). With the switch unset
  every value and every stdout/stderr byte is today's.
- Locks/threads/stdout: no new locks; `pcie_fast_link_enabled()`'s one-shot is a function-local static
  (thread-safe init by the standard); the one new line is a single startup stderr fprintf in the fast arm
  only (generate.cpp:4519-4521) - no interleaving surface. Metal: `pcie_fast_link_enabled()` returns false
  before reading the switch (generate.cpp:2664-2665), the house idiom.
- HIP name mapping confirmed: `cudaDevAttrIntegrated` -> `hipDeviceAttributeIntegrated` and
  `cudaDeviceGetAttribute` -> `hipDeviceGetAttribute` at include/maya/hip_compat/cuda_runtime.h:32-33,
  `cudaDeviceProp` -> `hipDeviceProp_t` at :43, force-included by engines/qfn/cmake/hip_backend.cmake:94-135;
  the `.integrated` device-property reading is already used in this TU under `SAGUARO_USE_HIP`
  (generate.cpp:3686, :3691, :7828). The new HIP arm matches.
- Generated file: serve/qfn_engine.py not in the diff (the rule not engaged). No secrets (the A/B tool's
  `cardrun.test_config` pops `api_key`, cardrun.py:217); no paths outside the repo (the tool writes under
  `--out`, default `scratch/pcie_fast_link_ab`, pcie_fast_link_ab.py:237-240 + cardrun.py:566); the config's
  "env" really reaches the engine (serve/server.py:3581-3582), so the ON arm's mechanism works.
- Commit hygiene: 5 commits, one per step + the report; no Co-Authored-By/Claude-Session/Assisted-by lines
  (grepped); the tree is clean; the duplicate `### Saguaro 1.3.6 (unreleased)` header (CHANGELOG.md:22 and
  :27) predates the base (present in 39e2655b4f) - the report's disclosure and leave-it call are right.
- GPU: nothing run here and nothing owed by the plan - the manager's list is the report's §6 (9070 XT
  engagement + delta, a PCIe 3.0 host's guard exercise, the CUDA/HIP builds incl. the real HIP compile and
  sm_61 on the CUDA 12.x toolkit, ctest with the new test, the lifted-pin KL if the default flips). I
  confirm the branch touched no GPU path beyond what that list covers.

## Findings, by severity

### Medium

1. **NVFP4 packs jump to 1.0 against this tree's own measurement, and the report never mentions them.**
   The NVFP4 pack is a native pack with base 0.25 (generate.cpp:4484-4485) and goes through the changed
   start-up arm (generate.cpp:4511-4517), so with `SAGUARO_PCIE_FAST_LINK=1` on a fast link it starts at
   1.0 - but the comment right above (generate.cpp:4479-4481) records that on an RTX 5090 PCIe 5 x16 both
   0.10 and 0.40 were SLOWER than 0.25 for NVFP4's 2.76 MB experts (their copies cross the link twice as
   long, on the GPU's critical path). Strata's tree had no NVFP4, so the PR's shape has no such guard; this
   tree's does, and the port steps over it silently. The switch is off by default and the A/B covers
   UD-Q4_K_XL only, so this does not block the merge - but before any default flip the manager should weigh
   NVFP4 (and the report's §7.3 open question should name NVFP4 alongside the canonical Q2_0 pack; both are
   native/canonical packs whose measured optimum the 1.0 jump overrides). Not fixed here: review-only.

### Low

2. **The PcieAuto::window jump is not single-GPU-guarded, so the report's §7.6 "never mix" claim is
   inaccurate for SAGUARO_PCIE_AUTO_SPLIT.** The start-up jump is gated on `o.layer_split.empty()`
   (generate.cpp:4516), but `PcieAuto::window`'s call (generate.cpp:2940) has no such guard, and window IS
   reachable on a split: `pcie_frac_auto` is set for splits under `pcie_auto_split_ok()`
   (generate.cpp:4529) and `pcie_auto.on` allows `n_stages > 1` (generate.cpp:13558). With the switch on,
   a fast primary link and the pool-ratio condition met, a split config's stage-0 share can jump to 1.0
   while later stages keep the <= 0.60 per-stage formula (generate.cpp:13586-13592). The invariant the
   start-up comment states holds - a slow secondary never inherits 1.0 - and the direction is faithful to
   Strata (their window is unguarded too), so this is a disclosure gap, not a bug: §7.6 says the AUTO_SPLIT
   paths are "untouched" and "never mix in the measurement", but the formula they run through changed, and
   switch + AUTO_SPLIT + split is a reachable combination the A/B (stock single-GPU configs) will not see.

3. **The one-shot gate caches whatever card the first caller's thread points at.** `pcie_fast_link_enabled()`
   (generate.cpp:2662-2681) reads `cudaGetDevice()`'s current device once and caches it. On a stock
   single-GPU config the first caller is start-up main after context setup (generate.cpp:4516) - the right
   card. On a split config the start-up call short-circuits away (`layer_split.empty()` first), so the first
   caller can be the decode/pipeline loop's window() (generate.cpp:2940, called at :26886/:27394), whose
   current device may be a stage thread's - the gate would then read that card's integrated flag while the
   link figure is the primary's probe. Every failure direction is conservative (an iGPU read yields off;
   all-discrete readings are identical), so no unsafe path exists - but unlike Strata's
   `spill_discrete_gpu()` (card-independent global), this gate's one-shot value is thread-context-dependent.
   Worth a comment at :2662 or a note in §7; not worth restructuring for an opt-in switch.

### Nits

4. **Feature-off is not literally "no new API calls".** The `fast_link` expression (generate.cpp:4516)
   evaluates `pcie_fast_link_enabled()` before the `bw >= 20` test, so even with the switch unset every
   single-GPU start pays one one-shot `cudaGetDevice` + `cudaDeviceGetAttribute` (the HIP arm a full
   `cudaGetDeviceProperties`). Read-only and inert - values, logs and bytes are unchanged - but the report's
   "every path is today's" is true at the value level, not the call level.

5. **The A/B tool reads a canonical-pack config as "probe never ran".** `PROBE_RE`
   (tools/card_tests/pcie_fast_link_ab.py:66) matches only the native arm's `-> pcie_frac X` shape; the
   canonical pack's line (generate.cpp:4505-4506, "... starts at pcie_frac X and refines ...") does not
   match, so a canonical-pack config yields `probed=False` in both arms and the judge FAILs with the
   `--pcie-frac`-pinned message (pcie_fast_link_ab.py:149-151) - a misleading diagnosis for a config that is
   simply the wrong pack for this check (the fast-link start-up jump does not fire on the canonical arm
   anyway). In scope is UD-Q4_K_XL (native), so this only misfires if pointed at another pack.

6. **The `--repeatable` classification text is half the story.** tools/test_repeatable_switches.py:62 says
   the switch is inert because "pcie_frac is pinned 0"; the pin that also matters for the window path is
   `pcie_frac_auto = false` (engines/qfn/include/strata/program/repeatable.hpp:82-83). The classification
   (inert) is correct - I confirmed both pins - the wording could name the second.

## Verdict recap

MERGE-WITH-NITS: ship as-is (switch off, the shipped state is byte-identical), carry finding 1 (and 2's
disclosure) into the report's open questions before the manager's default-flip decision, and let §6's card
A/B + the lifted-pin KL gate be the go/no-go. No code was edited by this review; the only file written is
this one.