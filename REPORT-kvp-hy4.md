# REPORT - kvp-hy4 (Ken 12-07 RULE: memory context-wins-over-caches)

Task: `./PLAN-kvp-hy4.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978`. Worktree: `saguaro-q1-kvp-hy4`,
branch `saguaro/q1-kvp-hy4`.

The rule: conversation K/V has priority over experts, the PLE table/row cache, parked conversations, the page cache
and anything else that can fall back to SSD reads with only a speed penalty. Saguaro must run 1M context AND several
conversations at once anywhere the bare minimum fits. A refused request, a failed admission or a truncated answer
because a cache would not give way is a BUG.

This task ports the QFN kv-priority design (`saguaro/q1-int-135d`'s engines/qfn - `set_host_relief`/`host_relief`,
`layer.cpp:1656-1680`; the relief callback `generate.cpp:7512`; the REPORT on `saguaro/q1-kv-priority`, whose
inventory this mirrors) to the Hy4-Flash engine (`src/hy4`). The plan's "as kvp-mm3" note: the `saguaro/q1-kvp-mm3`
branch carries no commits (it sits at the base), so there was nothing to reuse - hy4's relief is built here on the
siblings' pattern (kvp-glm's hook + walk, kvp-ling's in-seam walk, kvp-ds4's `el_kv_relief`). hy4 shares mm3's OS
helpers (`mm3_os.hpp`, `mm3_sample.hpp`), not its K/V machinery - hy4's elastic K/V is its own (G3/G4/G12), and hy4
is solo (one conversation, maya-mm3's protocol, `hy4_main.cpp:58`), which shapes the finding below.

---

## The finding: hy4's two K/V growth seams are NOT the same problem

hy4's elastic K/V refuses at two seams (`hy4_elastic.hpp:36-45`: "a machine that runs out says so per request"):

1. **the host pin** - `kv_host_grow` (`hy4_model.cu`): the streamed rows' granule arena
   (`maya::core::GranuleArena`, `cudaHostRegister` per HY4_KV_HOST_STEP step). Refusal: "KV streaming: no more
   pinned memory ...".
2. **the VRAM map** - `kv_grow_vmm` (CUDA + the HIP VMM branch, via `kv_grow_rows`/`kv_grow_pool`): the
   whole-context rows' elastic backing (`cuMemMap`/`hipMemMap`). Refusal: "elastic KV rows: GPU ... cannot back ...
   (the VRAM is full ...)".

Both ended the request (the serve loop's ERR + state clear, `hy4_main.cpp:1605-1611`) while nothing was asked.
The rule's fix differs per seam - which is the task's core result:

### The VRAM seam: the expert VRAM cache gives way (the relief - KEPT)

Here the failing allocation (the K/V reservation's map) and the evictable consumer (the experts' VRAM) are
**different memories**: the experts hold VRAM the map needs, and hy4 already had the exact give mechanism -
`give_way` (`hy4_model.cu:777`, "The expert cache gives way"): the coldest layer's whole resident-expert block
freed, `slot_of` all -1, the layer's experts run on the CPU lane; a route miss reads the pack file (page cache/SSD -
a speed penalty, never a refusal); floored at a `partial()` layer (the lane can take it over); pstream on: no give.
But the load owned it - "Asked from Gpu::alloc ... nowhere else" (`:772`). QFN's P40 bug in hy4's VRAM clothes: the
rule's first consumer (experts) was never asked for the context's sake.

**The fix (step 3, `374613e7a`)** - QFN's reactive shape (`layer.cpp:1309`: round 0 asks, the step retries - a retry
only when something was given): `kv_give_experts(dev, ask)` - the reservation's device's `give_way`, its freed
figure out of a new `freed_out` parameter (0 when none could) - then the map is asked once more with what the
experts handed back; the refusal that remains carries the numbers (wanted, given, backed of cap: the rule - only
when MUST + K/V alone does not fit may a request be refused, and then with the numbers). Both branches (the HIP
branch keeps its G15 driver-answer line after the numbers). `give_way`'s own per-block line ("the expert cache
gives way ... they run on the CPU lane now") says what each give held; the relief's line frames it for the K/V.
`hot`/`ps`/`fx` go off after a give as they always have. Lock order `r.mu` -> `give_mu`, no reverse path; the
device sync inside `give_way` waits for every copy still reading a freed block (the current chunk's routed experts
included). No new env read, no switch: the relief does nothing until a map is refused, so every default path is
byte-identical (QFN's framing, its merge `5deca5a62`; GLM's and ling's ports carry no switch either; ds4's switch
gates a serve-loop hook hy4 does not need).

### The host seam: no cache to ask - the refusal stands with the numbers (the give was BUILT, PROVEN DEAD, RETRACTED)

The reactive give the siblings' pattern suggests (give the evictable consumers back, retry the pin) **cannot fire in
hy4**, and the task proved it before shipping it:

- **The arena's pinned set is always a PREFIX [0, P).** `ensure(0, len)` pins the granules 0..len's end; a refusal
  leaves the prefix below it; the spill read's `ensure(off, len)` is the only non-prefix pinner and it is
  spill-mode-only (the relief's own gate). So a refused `ensure(0, bytes)` always fails at the frontier, with the
  whole prefix the **failing conversation's own rows** - its live write space, MUST.
- A displaced conversation's rows sit BELOW the frontier (within the prefix): the conversation that takes the model
  **reuses** them (they save it the pinning; they never cost it a refusal). Giving them back would only make it
  re-pin them - the cap counts the same bytes either way (the displacement-release idea was simulated and rejected:
  no net benefit, churn only).
- A refused `cudaHostRegister` is exhausted PINNED (lockable) RAM - the page cache, the q4x copies and the BgWriter's
  hold are not pinned RAM and answer nothing about it (the inventory's "considered and NOT walked" table).

**Proof, not argument:** `scratch/kvp-hy4/prefix_sim.cpp` - the serve loop's shapes (displace: A to the cap's edge,
B reading from 0; rewind: the range shrinks then grows past; shared prefix: B continues A part way) simulated over
the REAL `GranuleArena` with a capped fake pinner (the WSL cap's shape): **14 ensures, 6 refusals across the three
shapes, 0 relief gives** - the reactive give is dead code.

**The retraction (commits `819fb6433`, `ca9745b72`):** step 2's seam give and step 1's `GranuleArena::release_above`
(the primitive it needed, with its test checks) are retracted - a provably-dead primitive does not belong in a
header the GLM engine's kv_stream paths also compile. What stays at the seam is the rule's "and then with the
numbers" clause: the refusal now says what was wanted (the unpinned granules the range touches), what is pinned now
and what the arena reserves - and why no cache is asked (the `kv_host_grow` comment carries the analysis). A hy4
host-pin refusal is genuine exhaustion: MUST + K/V alone does not fit. (Contrast ds4, whose elastic take pins
per-granule pages from a pool other consumers also hold - there the walk is real; hy4's arena is the conversation's
alone.) The step-1 primitive's arithmetic was still swept before the retraction: `scratch/kvp-hy4/relief_check.cpp`,
593218 checks, all pass - the record of what was built and why it is not.

---

## What changed (committed)

| commit | what |
|--------|------|
| `9282b364c` | step 1: `GranuleArena::release_above` + its test checks (retracted by `ca9745b72`) |
| `3b13ecb01` | step 2: the host seam's reactive give (retracted by `819fb6433`) |
| `374613e7a` | step 3: **the VRAM seam's relief** - `kv_grow_vmm` (CUDA + HIP) asks `kv_give_experts` (`give_way` + the `freed_out` parameter), retries the map once, refuses with the numbers |
| `819fb6433` | the host seam's retraction: the numbers line + the analysis comment in `kv_host_grow` |
| `ca9745b72` | `release_above` + its test checks retracted (the shared header back to base) |
| `16ff4b0fd` | step 4: the card script `scratch/kvp-hy4/run.sh` (force-added past the gitignore's scratch/, mode 755 like its kvp-ds4 sibling) |

**Net diff vs the base:** `src/hy4/hy4_model.cu` (+89/-4: the `give_way` out-param, `kv_give_experts`, the two
`kv_grow_vmm` reliefs, the `kv_host_grow` numbers line + comment) and `scratch/kvp-hy4/run.sh` (+241).
`include/maya/core/granule_arena.hpp` and `tests/granule_arena_test.cpp` are net zero (built, then retracted).

## Inventory (MUST vs EVICTABLE)

`scratch/kvp-hy4/inventory.md` (the worktree's scratch, cited by the code comment) carries the full table with
file:line: MUST (dense weights; the live conversation's K/V - host rows, VRAM rows, the indexer's pools, the MTP
block's rows; the snapshots; the TP/lane/scratch buffers), the VRAM seam's evictable consumer (the expert VRAM
cache, `give_way`, floored at a `partial()` layer), and the considered-and-not-walked consumers with the reason
each (the page cache - QFN's framing, the ds4 sibling's hint-walk disclosed as a difference not followed; the q4x
copies and the BgWriter's hold - not pinned RAM; the snapshots - loaded state; the displaced conversation's rows -
reused, never the cause of a refusal; the expert RAM tier - hy4 has none). The five K/V growth paths' coverage:
the host pin (the numbers), the VRAM map (the relief - DONE), the saved conversation's load (the same functions -
covered), the spill read's ensure (spill-mode-only, bounded by design - genuine exhaustion), admission (hy4 is
solo; the setup needs no change - QFN's step 3 was design-only, ds4's and ling's setups took none either).

## Tests run and their results

**The plan names no test modules, so none was run** (the house way - the qfn-windows task's "test_setup_hy4 updated
but not run (not plan-named)"; kvp-ds4's report says the same). What was run, all CPU-only, no GPU:

- **Compile:** `hy4_model.cu` with nvcc sm_75 (the build's own flags - `-DMAYA_DS4_IQ_ONLY -DDS4_IQ_MIN_FORMS`,
  the toolkit's includes) at every step: rc 0 each time; the four pre-existing warnings (the base's 8773/8845)
  shift with the edits (8803/8875 -> 8860/8932 -> 8854/8926), none in the edited ranges at any point.
- **Full engine build:** `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` into
  `scratch/build-kvp-hy4`, `nice -n 19 cmake --build . --target maya-hy4`: **rc 0, saguaro-hy4 linked
  (24,984,664 bytes)** at the final tree; the 8 warnings are the pre-existing ones (mm3_os.hpp:168 x2,
  hy4_model.cu's shifted pair, hy4_kernels.cu, hy4_vision.cu), none in the edited ranges.
- **HIP static check:** `tools/check_hip_compat.py` rc 0 (every CUDA name the HIP build compiles has its mapping -
  the relief adds no new API). The HIP VMM branch itself compiles only under ROCm - this host has none (the
  qfn-windows task's "HIP BLOCKED on this host") - listed for the manager below.
- **The retraction's proof:** `scratch/kvp-hy4/prefix_sim.cpp` (above): 14 ensures, 6 refusals, 0 gives.
- **The retracted primitive's sweep:** `scratch/kvp-hy4/relief_check.cpp`: 593218 checks, all pass (kept in the
  worktree's scratch as the record).
- **The card script:** `bash -n` clean; the embedded driver `py_compile` clean and run end-to-end against a fake
  engine (`scratch/kvp-hy4/fake_engine.sh`: READY, two GENs in host mode, two DONEs, QUIT, rc 0); the verdict's
  greps exercised against a synthetic log carrying every relief and numbers line (each count exact).
- `tests/granule_arena_test.cpp` is back at the base version (`-fsyntax-only` clean); the step-1 checks that were
  added to it are retracted with the primitive.

## GPU tests left to the manager

1. **`scratch/kvp-hy4/run.sh PACK EXE [VRAM_GB] [RAM_GB] [HOG_GB] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID]`** - the
   three phases (header comment carries the full brief):
   - **vram:** the long prompt with a `lowmem_holder` taking the card's VRAM less VRAM_GB - the elastic rows' map
     refuses, `kv_give_experts` asks the expert cache, the map retries, the request answers. Verdict: every request
     answered, no "elastic KV rows" ERR; the relief's lines ("the expert cache gave" / "the expert cache gives
     way") counted - whether the relief FIRED is the rig's pressure, the manager's read.
   - **host:** the long prompt, then a displacing conversation, under a `MemoryMax` + `LimitMEMLOCK` scope and a
     RAM hog once the first conversation is answered. Verdict: every host refusal carries the numbers line (a
     refusal without it = the old shape = FAIL); a request that answers under the cap is fine too.
   - **plain:** no pressure - every request answered and NEITHER seam's lines appear (the relief does nothing
     until a refusal, every default path byte-identical).
2. **The HIP VMM branch's build + run** (ROCm: the relief mirrors the CUDA branch's; `kv_vmm_back` with its `why`,
   the G15 line kept after the numbers) - the manager's ROCm window.
3. **The runtime behaviour the off-card checks cannot carry:** the give succeeding where the map stopped (the
   expert cache's blocks freeing and the K/V growing onto them, the answer continuing on the CPU lane), and the
   numbers line's figures under a real pinned-RAM cap.

## Open questions

1. **The branch carries the build-then-retract history** (steps 1-2 committed, then retracted by proof). The
   retraction commits carry the analysis; a merge may squash or keep - the house drops task artefacts at merges
   anyway, and the honest history is how the finding was reached. Flagged for the manager's merge call.
2. **ds4 walks the page cache as a last-resort hint** (`24cdfa359`, "the OS decides"); hy4 does not (QFN's
   framing: a refused pin is exhausted lockable RAM, which dropping clean file pages does not create). The
   difference is disclosed in the inventory; if the manager wants the hint at hy4's seam too, it is a one-line
   addition to the host seam's refusal path - but it cannot change a lockable-RAM refusal's outcome.
3. **The CHANGELOG line** is deferred to the integration (the house pattern: `11b82fea2` added kv-priority's line
   for the branch that carried none; GLM's and ds4's ports carried none either). The plan names no docs.
4. **If a future engine shape makes hy4's pinned set non-prefix** (a multi-conversation host cache, as mm3's
   ctx-per-conversation is), the reactive give becomes real again: `release_above`'s design, its 593218-check
   sweep (`scratch/kvp-hy4/relief_check.cpp`) and the seam shape ride the worktree's scratch for that follow-up.
5. **The setup side** (QFN's step 3, design-only there too): hy4 is solo - there is no `--parallel N` admission to
   plan for; the context is the operator's `--max-context`, and the relief is the runtime enforcement. No setup
   code change (as ds4's and ling's reports concluded for their engines).

---

Commit hygiene: named-path commits (each commit touches only the paths above), no attribution lines, single house
author; the PLAN left uncommitted; this report force-added past the shared info/exclude that names it - the house
way. No GPU run anywhere in the task (no CUDA/HIP test binaries, no engine, no nvidia-smi load): the engine was
built (sm_75, compiled and linked), the CPU-only checks above ran, and the card work is the manager's list.