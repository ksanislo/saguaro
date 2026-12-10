# REPORT-port-fused-gr-fmaf

Task (PLAN-port-fused-gr-fmaf.md): port the fused_gr `fmaf` accumulation-order parity fix from
Strata PR 9069 (up-strata-1209 #7). Role: coder. CPU tests + compile checks only, no GPU runs.

## Bottom line

**Our tree does not carry the mismatch PR 9069 fixes, so there is nothing to port.** No source
file was edited; the tree is byte-identical to the base (`39e2655b4f`). **Our output bits do not
change** - by construction, since nothing changed. The fused_gr sum-of-squares order in our tree
already matches the order the upstream fix aligns to.

## The upstream fix (what we were asked to port)

Strata PR 9069 ("[Engine] CUDA Tier-1 0-ULP Decode Kernels: HC SoA128, fused_gr fmaf Parity Fix &
GDN Pipe T8", Niko1221/Strata) carries a one-line parity fix in `engine/src/kernels/cuda/fused_gr.cu`.
The kernel `gr_down_q8_q4_kernel` - an sm_120 `q4_lite` Q8/Q4 hyper-connection down fast path, opt-in
`STRATA_HC_Q8_Q4=1` / `STRATA_HC_Q8_FAST=1`, zero repack - accumulated its per-token sum of squares
in a **reverse-order nested fmaf chain** that did not match the released reference order, keeping the
fast path out of strict 0-ULP parity. The fix (read from the PR diff) is:

```diff
-  if (rg == 0) ssp[k] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, ssp[k]))));
+  if (rg == 0) ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;   // exact gr_down_q8_fast_kernel order (0-ULP)
```

It aligns `gr_down_q8_q4_kernel`'s `ssp[k]` accumulation to `gr_down_q8_fast_kernel`'s forward order
(the comment in upstream calls the target "the released order (0.1.75.1): the fmaf chain moved RMS by
an ulp"). The PR's other pieces (`STRATA_HC_SOA128`, `STRATA_GDN_PIPE_T8`) are sm_80+/sm_120 perf
kernels we do not carry and are out of scope for this plan.

## What our tree has (the audit)

Our copy is `engines/qfn/src/kernels/cuda/fused_gr.cu`, compiled twice: directly (default
`geo_flash` shape, N 2560) and through `engines/qfn/src/kernels/cuda/fused_gr_qwen4.cu`
(`#define SAGUARO_KGEO_QWEN4 1`, the Qwen4-35B-A3B shape, N 2048). Findings:

1. **We do not carry the fixed kernel or its switches.** `gr_down_q8_q4_kernel`,
   `SAGUARO_HC_Q8_Q4`, `SAGUARO_HC_Q8_FAST`, `SAGUARO_HC_SOA128`, `SAGUARO_GDN_PIPE_T8`: zero hits
   across `engines/` and `src/`. The kernel the fix targets is an upstream sm_120 addition absent
   here, so the one-line change has no site to land on.

2. **The reverse-order nested-fmaf sum-of-squares pattern appears nowhere in our tree.**
   `fmaf(r.w, r.w, fmaf(r.z, r.z, ...))` (and the `r.y`/`r.z` sub-chains): zero hits across
   `engines/`, `src/`, `include/`, `serve/`, `tools/`, `tests/`, `bench/`.

3. **Every sum-of-squares accumulation in our fused_gr.cu already uses the reference forward order**
   `r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w` - the exact order the upstream fix aligns to. The
   two Q8 down kernels that correspond to the upstream reference:
   - `gr_down_q8_kernel` - `fused_gr.cu:1704`
   - `gr_down_q8_fast_kernel` - `fused_gr.cu:2076`

   both read `ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;`. The plain / norm / v3 /
   split / split-fast / persistent-read kernels use the same forward order
   (`fused_gr.cu:143`, `:280`, `:670`, `:846`, `:905` (as `r[j]`), `:2830` (double) / `:2835`).

The only place this chain ever existed in the repository's history is `engine/src/kernels/cuda/rdna_gr.cu`
on the unrelated `release/poly9-rc` lineage (merge `bad7d784fb`, lines 161/295). That commit is **not**
an ancestor of HEAD (`git merge-base --is-ancestor` says no), and `rdna_gr.cu` does not exist in our
tree. It is not a site for this fix.

## What changed

**Nothing.** No source file was edited. `git status` is clean apart from this report (and the
gitignored `scratch/` compile artefacts). The tree is byte-identical to the base, so there is no
numbered-step code commit to make - this report is the only commit.

## Output bits

**Unchanged.** There is no code change, so no output bit can move. (For the record: had the mismatch
been present, the fix would have moved the last bits of the HC Q8/Q4 fast path's sum of squares -
which is precisely what the upstream PR did to reach 0-ULP - but we do not carry that path, and our
existing order already equals the reference.)

## Tests run and their results

Compile checks only. No GPU was run (the cards serve other work; the run rules forbid GPU
binaries/engine/`nvidia-smi`). The plan names no CPU test module, and with no code change there is
nothing to test, so no test module was run (per "run ONLY the test modules the plan names").

- **sm_75** (CUDA 13.1, `/usr/local/cuda/bin/nvcc`, `-std=c++17`, includes
  `engines/qfn/include` + `engines/qfn/src/kernels/cuda`):
  - `fused_gr.cu` (`geo_flash` shape): **compiles, exit 0.** Only pre-existing `#177-D`
    unused-variable/function warnings (`Q32_BLOCKS`, `TQ3`, `dot8v`, `qfuse_hc_local`) - none from
    this task, none introduced.
  - `fused_gr_qwen4.cu` (Qwen4 shape): **compiles, exit 0, zero warnings.**
- **sm_61**: not compilable on this box - CUDA 13.1 refuses it
  (`nvcc fatal : Unsupported gpu architecture 'sm_61'`). The repo history records that pre-sm_75
  needs a CUDA 12.x host. Left to the manager.
- **HIP**: no toolchain here (no `hipcc`, no `/opt/rocm`). Left to the manager.

## GPU / card tests left to the manager

**None owed by this task** - no code changed, so there is nothing to card-test. (Noted for a future
change that does land in `fused_gr.cu`: the bitwise witnesses are `fused_gr_bench`, `gr_parity` and
`hc_persist_parity`, which compare the fused reads against the unfused/reference path on a card.)

## CHANGELOG / NOTICE

- **No CHANGELOG line.** The plan's "one line under 1.3.6" is for a change that lands; nothing
  landed, so adding a line would describe a change that did not happen.
- **NOTICE.md unchanged.** It already credits Strata (Niko1221 and the Strata contributors, MIT) at
  `NOTICE.md:7-8`. No new credit is owed because no upstream code was copied - the audit concluded
  our order already matches, so there was nothing to re-implement. The idea/source is credited here
  and in the commit body per the plan.

## Open questions

1. None blocking. The audit is conclusive: the mismatch is upstream-only (an sm_120 `q4_lite` path we
   do not carry), and our fused_gr sum-of-squares order already equals the reference the fix targets.
2. Optional, not done (out of scope, would itself be a change): a bitwise parity regression test
   pinning the fused_gr sum-of-squares order so a future fast-path addition cannot silently
   reintroduce the mismatch. Upstream's `gr_parity` is the model; the plan did not ask for one.

## Provenance / method

- Upstream read via `gh pr view 9069 --repo Niko1221/Strata` and `gh pr diff` (the PR body and the
  `engine/src/kernels/cuda/fused_gr.cu` hunk above). The pre-fix `gr_down_q8_q4_kernel` chain and the
  `gr_down_q8_fast_kernel` reference order were also read from upstream `main` @ `3c18849d1e`, which
  is present in this worktree's object store (`engine/src/kernels/cuda/fused_gr.cu`).
- License: Strata is MIT and credited in NOTICE.md. This task copied **no** upstream code (idea only -
  the conclusion is that our order already matches), so the MIT/Apache-only rule is not engaged.
- Everything was done inside the worktree with relative paths; compile artefacts and fetched
  references live under gitignored `scratch/`. No path outside the worktree was read, listed or
  written (the shared `info/exclude` line numbers were disclosed by `git check-ignore`'s own output,
  not by reading that file).