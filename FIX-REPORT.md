# FIX-REPORT - kernel-names-143 review fixes

Fixes for `REVIEW-RESULT.md`. CPU only: no GPU was run (no CUDA/HIP test
binaries, no engine, no `nvidia-smi`). Each fix was committed separately.

## Findings

### Blocking: `glm_attn_metal_ref.cpp` - CPU_IMPL defeated by PUBLIC GPU_IMPL

Fixed, commit `2aeb514299`. Added `#undef MAYA_KERNELS_GPU_IMPL` before the
renamed includes in `models/glimmer/tests/glm_attn_metal_ref.cpp`, after
`#define MAYA_KERNELS_CPU_IMPL 1`. The headers now see CPU_IMPL without
GPU_IMPL for `glm_attn_cpu.cpp` and `glimmer_attn.cpp`, so the entry points
are declared in `maya_cpu::kernels::cpu` with forwarders. Deliberately not
restored after the includes: the rest of the file includes no kernel header.
The sibling `glm_dflash2_metal_ref` was left unchanged - it is an OBJECT
library with PRIVATE definitions and does not link `maya_kernels_metal`, so
no GPU_IMPL reaches it.

Verification (CPU-only, simulating the PUBLIC `-DMAYA_KERNELS_GPU_IMPL=1`):
before the fix, `g++ -fsyntax-only` failed on the `maya_cpu::kernels::cpu`
prefill stub; after, it passes both with and without the GPU define. A
compiled object defines the four `maya_cpu::kernels::cpu::*` entry points
(`glimmer_qk_rms_norm`, `glimmer_out_gate`, `glimmer_attn_decode_splitk`,
`glimmer_attn_prefill`), the non-`cpu` forwarders are weak, and no
`glimmer_*` entry point is left undefined. The macOS link itself is owed
below.

### Plan conformance, item 1: HIP and Metal symbol-table proof deferred

Not fixed here, and not fixable in this environment: a HIP library build
and a macOS/Metal build are both unavailable, and GPU runs are out of
scope. CUDA was proved in `REPORT-kernel-names-143.md`; HIP by
same-source construction and Metal by source inspection stand as before.
Owed to the manager (below).

### Plan conformance, item 3: HIP-build and QFN-CUDA `kernel_symbol_duplicates` runs deferred

Not fixed here for the same reason - the test registrations exist, but
there is no HIP or QFN-CUDA library build to run them against here.
Owed to the manager (below).

### Plan conformance, item 4: finish with `REPORT-kernel-names-143.md`

No change needed; already done (`520d56ee3e`).

### Other finding: no correctness issue in the rename itself

Accepted; no change. All 20 entry points, inline helpers, and CPU `.cpp`
namespace-only diffs were re-checked against the reviewer's account.

### Nit: `tools/kernel_symbol_dup.py` - two-field `nm` lines silently skipped

Fixed, commit `941129ed0f`. Changed `len(parts) >= 3` to `>= 2` (the type
is always the field before the symbol, with or without an address), with a
comment. Verified with a fake `nm` emitting a two-field strong line plus
three-field and weak/undefined lines - both strong symbols are now
collected - and by re-running the tool on the existing negative archive:
exit 1, 781 duplicates, as before.

### Other finding: coder's HIP claim incomplete (5 `.cu` files, not 9 entries)

No code change. The reviewer re-ran all 9 `compile_commands.json` entries
clean, superseding the original report's 5-file claim. Left
`REPORT-kernel-names-143.md` as the original record rather than rewriting
it; the corrected count is recorded here.

## HIP / CUDA checks for these fixes

None needed, and none run. The changed files have no HIP or CUDA part:
`glm_attn_metal_ref.cpp` is only in `glm_attn_metal_test` in
`cmake/metal_kernels.cmake` (macOS only, host `.cpp` includes only), and
`tools/kernel_symbol_dup.py` is a host Python tool. The HIP
`-fsyntax-only` sweep and the CUDA builds therefore do not touch either
file. The CPU-only syntax/object check above is the applicable check for
the C++ fix.

## Owed to the manager (card / macOS, after these fixes)

- Build `glm_attn_metal_test` / `glm_dflash2_metal_test` on macOS to
  confirm the Metal-reference fix.
- Run `kernel_symbol_duplicates` in a HIP build and in a QFN CUDA build
  (`strata_kernels` + `strata_kernels_cpu`).
- Re-run the glimmer goldens / device parity tests on a card to confirm
  the CPU-forwarder / GPU-name split changed no device bits.
- Symbol-table proof for HIP and Metal targets (plan item 1) if a HIP
  build producing libraries and a macOS build become available.
