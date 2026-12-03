# ref/polystrata - the PolyStrata (strata-poly) Gemma 4 port, as seeded for the n3b roadmap pass

Manager-seeded into this worktree 12-03 from the plan's reference clone (`/data/llm/ref/polystrata`,
off-limits from here). Unlike `ref/gemma4/` (re-extracted from our own history and cmp-verified), this
snapshot's provenance cannot be verified inside the worktree: no `.git` came with it, and the seeded
bytes were not compared against anything. Nothing kept here was edited.

Kept (exactly what PLAN-n3b-gemma4-refs.md names):

- `engine/src/poly/gemma4.hpp` / `gemma4.cpp` - the Gemma 4 architecture class of the strata-poly
  engine (the same engine family our ik2 came from: `Engine` + per-architecture classes, GGUF read in
  place, expert VRAM cache + CPU experts).
- `engine/src/poly/engine.hpp` / `runtime.hpp` - the shared engine base (options, KV formats, expert
  tier, sequences, VMM elastic caches, drafter loop, CUDA graphs) and its internal constants.
- `gemma4.md` - PolyStrata's user-facing Gemma 4 26B-A4B page (measured speeds, requirements, sizes).

Not seeded (present in the n4 branch's larger snapshot `ref/polystrata/` on `saguaro/q1-n4-polystrata-models`):
the other eight architecture files, the kernel sources (`strata/poly/kernels.hpp`, `native_mmvq.hpp`),
docs/BACKENDS.md, AMD_HIP.md, DETAILS.md, MODELS.md, release notes. The audit in ROADMAP-gemma4.md
cites only the five files above.

License: PolyStrata is MIT per the n3 plan's wording; no license text came with the seed. Check the
upstream tree's license before lifting any code (roadmap risk 8).
