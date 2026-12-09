# REPORT - ik3: Inkling 2 Mini at 64K on mortar's RX 9070 XT (16 GB, HIP) no longer OOMs after a K/V grow

## Status: the plan's work was already DONE and merged into this branch; this run verified it and re-ran the plan's one CPU test

The plan's own RESULT section (12-05) records the fix as complete on branch `saguaro/ik3-inkling-64k`, head
`1bef252e2`, pushed (the remote `saguaro/saguaro/ik3-inkling-64k` still points at the same commit), base
`saguaro/dev` `787351163`. This worktree's branch `saguaro/q1-ik3-inkling-64k-oom-hip` (HEAD `ec20e9978`,
"Merge Saguaro 1.3.4 back into dev") carries the fix in its history: `git merge-base --is-ancestor 1bef252e2 HEAD`
holds; the fix entered dev through `970e24439` ("Merge ik3: Inkling 64K on HIP no longer runs out of memory after a
K/V grow (BLAS workspace + AMD rows reserved)"). The working tree at start was clean and contains the fix. Nothing
in the code was changed by this run; the only file written is this report.

## What the fix was (already in HEAD, verified line by line)

Cause (the plan's RESULT): `kv_grow` kept a flat 64 MiB floor, so the first prompt pass after a 64K grow then
allocated hipBLASLt's handle + 64 MiB workspace, ~85 MiB of other first-use BLAS/attention memory, and the AMD
grouped-expert rows (`rdna_moe`, 126 MiB at chunk 1024) into the ~0.10 GiB left - OOM at `src/ik2/ik2_main.cu:526`
(the crash site in the original card runs).

The fix, in one place (`kv_grow`), across two commits (`0ff044f33`, then `1bef252e2`), touching exactly three
files:

- `src/ik2/ik2_plan.hpp:76-94` - the planning arithmetic: `kKvGrowRoom` (64 MiB room), `kBlasFallbackSlack`
  (128 MiB for the hipBLAS / rocBLAS / cuBLAS workspaces and the attention's first-use buffers - ~85 MiB measured
  on gfx1201), `kv_grow_floor(blas_pending, work_need, work_have)` = room + slack + not-yet-reserved workspace +
  rows not yet grown, and `rdna_moe_bytes(rows, E, C, F)` for the AMD grouped prompt experts' buffers (FP16 inputs
  + FP16 hidden + FP32 outputs + tiles + expert pointers).
- `src/ik2/ik2_main.cu:680-693` - under `MAYA_USE_HIP`, `kv_grow` calls `maya::ds4::lt::prepare()` (idempotent)
  BEFORE the free figure is read, so the hipBLASLt workspace is reserved first; `work_need` is the chunk's rows
  when any layer's experts sit on the grouped AMD path (`1bef252e2`: the check walks every layer, `M.L`, not just
  one - :686-687); the floor feeds `short_of()` (:705-709), so a tier that cannot give that much fails the request
  with the existing message (:739-752) instead of crashing - when the driver also refuses the commit: `kv_take`
  may give partially (its walk ends at the floor, :741-743) and if the commit then lands anyway (free still
  >= `need_b`) the grow returns true with free < `floor_b` and the request proceeds. That corner predates the
  fix (the old flat 64 MiB floor fed `short_of` the same way) and the fix widens the margin rather than changing
  the shape (review L2). `kv_lazy_work_have` (:3263-3265) reports the rows
  already grown so a re-grow costs nothing for them. On CUDA the `#ifdef MAYA_USE_HIP` block compiles out
  (`work_need = 0`), but the floor itself is computed unconditionally (:693): there `kv_grow_floor(0, 0, 0)` =
  `kKvGrowRoom` + `kBlasFallbackSlack` = 192 MiB (src/ik2/ik2_plan.hpp:82-87), where the pre-fix floor was a flat
  64 MiB - so a CUDA grow now keeps 128 MiB more free than before, tighter reach on a card that was already at
  the edge, where a grow that used to land can now fail the request with the message. That is conservative, not
  a bug, and within the plan's cuBLAS scope (`kBlasFallbackSlack`'s comment names cuBLAS at ik2_plan.hpp:83-84);
  the floor's rise is not a HIP-only effect (review L1).
- `tests/ik2_plan_test.cpp:260-275` - the ik3 section: the floor's terms (nothing pending = 192 MiB; a pending
  workspace is kept free; rows not yet grown are kept free; grown/larger rows cost nothing), `rdna_moe_bytes`'
  arithmetic at the mortar's shape (8192 rows, E=128, C=2304, F=1024), and the 64K card row's own floor above the
  ~0.1 GiB the crash run left free.

Also already in place: the CHANGELOG line (CHANGELOG.md:77, "Fixed: Inkling 2 Mini crashed at 64K context on a 16 GB
AMD card ... (IK3)", from `5bf42566a`).

`ref/` (glm.py, ling.py, load.py, upstream-llama.cpp/README.md) holds no reference material for this plan - no
ik2 / kv_grow / BLAS mentions; nothing in it was used.

## Tests run (CPU-only, one at a time, only the module the plan names)

The plan names one test: `ik2_plan_test` ("CPU unit test of the planning" / "CPU test: ik2_plan_test (ok)").

- Built `tests/ik2_plan_test.cpp` standalone: `g++ -std=c++17 -Wall -Wextra -O1 tests/ik2_plan_test.cpp -o
  scratch/ik2_plan_test` (the test is self-contained - it includes only `../src/ik2/ik2_plan.hpp`; no GPU).
- Ran it: `ik2_plan_test: ok`, exit 0. Zero failures, including the ik3 section above.

No other test modules were run (the run rule: only the plan's named modules). No GPU binary, no engine, no
nvidia-smi / rocm-smi was run; nothing on a card was touched.

## Builds

This host has no nvcc or hipcc (`which nvcc hipcc` empty), so no GPU build was possible or attempted here. The
plan's RESULT already records both builds green on their own machines: HIP gfx1201 on mortar (`~/scratch/ik3/build`)
and CUDA sm_75 on mangonel (`/data/llm/saguaro-ik3/build-ik3`), both rc 0 - at the same commits this worktree
carries.

## GPU tests left to the manager

None outstanding. The plan's card proof - the short mortar batch at `--ctx 66560`, `SAGUARO_IK2_RESERVE_MB=1024`,
chunk 1024 - was already run and passed per the plan's RESULT (12-05, mortar, gfx1201): `p64k` rc 0 (65024-token
read at 634 tok/s, 255 tokens generated) and the needle `n64k` rc 0 (the model quotes "The secret passphrase is
BLUE-HARVEST-741...", cut at `--gen 48`); after the grow 0.33 GiB free, 124 MiB left after the rows, the tier
giving 0.75 GiB where the crash run's gave 0.44. If the manager wants a regression witness anyway, the same mortar
batch (the two runs above, expecting rc 0, a correct 64K read, and no cudaMalloc death at ik2_main.cu:526) is the
check; the engine binary is unchanged since the card proof, so it is a re-run, not new coverage.

## Open questions

None from this run. The plan's RESULT carried none either; the fix, its CPU test, both backend builds and the card
proof are all recorded done, and this run re-confirms the tree state (fix present at HEAD, test green). The only
thing this report adds is the verification pass itself on this worktree's branch.

## Files

- Written and committed: `REPORT-ik3-inkling-64k-oom-hip.md` (this file; force-added past the shared
  info/exclude line that names it, the house way - the PLAN itself stays uncommitted, also as the house pattern).
- Changed by this run: nothing else. The fix's three files (`src/ik2/ik2_plan.hpp`, `src/ik2/ik2_main.cu`,
  `tests/ik2_plan_test.cpp`) are already at HEAD via `0ff044f33` + `1bef252e2`, merged in `970e24439`.
- Scratch: `scratch/ik2_plan_test` (the built test binary; scratch/ is gitignored working material).