# REPORT - kvp-ling (Ken 12-07 RULE: memory context-wins-over-caches)

Task: `./PLAN-kvp-ling.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978`. Worktree: `saguaro-q1-kvp-ling`,
branch `saguaro/q1-kvp-ling`.

The rule: conversation K/V has priority over experts, the PLE table/row cache, parked conversations, the page cache
and anything else that can fall back to SSD reads with only a speed penalty. Saguaro must run 1M context AND several
conversations at once anywhere the bare minimum fits. A refused request, a failed admission or a truncated answer
because a cache would not give way is a BUG.

This task ports the QFN kv-priority design (`saguaro/q1-kv-priority` commit `4fa3018e2`, whose REPORT is the
inventory this mirrors) to the Ling engine (`src/ling`), per `./PLAN-kvp-ling.md`: conversation K/V growth must take
from every evictable cache, cheapest-to-refetch first, down to their floors, before a request is refused or
truncated.

---

## What changed (committed)

### Commit `2d6d2601a` - Ling's elastic K/V grow takes from the parked conversations' caches before the expert pool

**Files:** `src/ling/ling_model.cu` (the `Model::kv_back_gpu` failure path, ~line 461-481, and the new
`Model::kv_drop_conv`, ~line 520), `src/ling/ling_model.hpp` (the `kv_drop_conv` declaration, ~line 638).

**The gap:** Ling's elastic K/V path (`kv_back_gpu`) grew the bound conversation's span and, when the driver refused
a granule, gave the expert VRAM pool's coldest slots back (`pool_give_gpu`) and then refused - it never asked a
parked conversation's context cache, whose rows are on disk and re-back when it is bound again. That is the exact
shape of the QFN bug the rule fixes: a cache that could still give way was never asked.

**The fix:** the relief walk now lives inside the existing elastic K/V path, gated by `SAGUARO_LING_ELASTIC_KV` (the
same switch the elastic start uses; **no new switch**, matching QFN's unconditional relief and the `SAGUARO_LING_*`
naming pattern):

1. **`Model::kv_drop_conv(Gpu& gp, int conv)`** (new) - unmaps every granule of every `gp.kv_reg` region with
   `rg.conv == conv` (the drafter pair included), sets `gp.kv_backed[conv] = 0`, returns the bytes freed. Guards on
   `elastic_kv_`, an empty `kv_reg`, an out-of-range `conv`, and a conversation with no backing here.
2. **`kv_back_gpu`'s failure path** - on a refused granule, walk the parked conversations (every `s != bound_conv_`
   with backing), `kv_drop_conv` each until the shortfall is met, logging each give-back; then `pool_give_gpu` for
   the remainder; refuse only when every cache is at its floor and the driver still says no. The bound conversation
   is never dropped (it is the one growing).

**Why this is the right seam:** `kv_back_gpu` is the single site the elastic K/V grow pins a granule, and it is the
exact site the rule protects. Making its failure path walk the evictable consumers is the smallest change that turns
"the pool gave and we failed" into "the caches gave way in order and the K/V grew".

**The relief walk's order (cheapest to refetch first):**
1. **Parked conversations' context caches** - a parked conversation's rows are on disk; its restore point
   (`restore_kda_snapshot`'s `kv_back_gpu`, or the conversation's own next `kv_conv_advance`) re-backs them when it
   is bound again. Dropping a parked conversation's span is a speed penalty (a disk read on re-bind), never a
   refusal or a truncated answer. This is the cheapest consumer to refetch.
2. **Expert VRAM pool** (`pool_give_gpu`) - the coldest slots give the remainder, down to the floor (`n_used` + 2
   slots). Unchanged behaviour, now only reached after the parked conversations have given what they can.

**What is NOT walked, and why:**
- **The expert RAM tier (`host_blobs`) and the OS page cache** are host memory: they do not answer a device granule,
  so they are not asked here. The RAM tier's own give-back is `SAGUARO_LING_GIVE_BACK`'s (a background thread,
  default off), and the setup sizes both. This matches the QFN design's framing (the RAM tier is a separate
  consumer with its own give-back path).
- **The bound conversation's drafter KV** is not droppable mid-conversation (it is the one growing). A parked
  conversation's drafter pair IS dropped with its span (`kv_drop_conv` drops every region with `rg.conv == conv`,
  the drafter pair included).

---

## Step 1 - inventory (MUST vs EVICTABLE), with file:line

**MUST (never evicted):**
- Dense weights / minimum working set (VRAM) - the model's dense layers. No give-back.
- K/V of the BOUND conversation (VRAM) - `ling_model.cu kv_back_gpu`, `kv_conv_advance`. This is what the rule
  protects.

**EVICTABLE, ordered cheapest-to-refetch first:**

| # | consumer | file:line | give-back rule | floor |
|---|----------|-----------|----------------|-------|
| 1 | parked conversations' context caches | `ling_model.cu kv_drop_conv` (new), `kv_back_gpu` :461-481 | `kv_drop_conv(gp, s)` - unmap every granule of every region with `rg.conv == s`, `kv_backed[s] = 0` | 0 (rows re-back from disk on re-bind) |
| 2 | expert VRAM pool | `ling_model.cu pool_give_gpu` | `pool_give_gpu(gp, bytes)` - give the coldest slots back | `n_used` + 2 slots |
| 3 | expert RAM tier (`host_blobs`) | `ling_model.cu` :2018-2030, `SAGUARO_LING_GIVE_BACK` :2659-2801 | background thread (default off), NOT in the VRAM grow walk | host memory, does not answer a device granule |
| 4 | OS page cache | `ling_sys.hpp DirectGgufReader` :377, `drop_copied_pages` :71 | OS-managed, NOT in the VRAM grow walk | not forceable to 0 |

**The K/V growth path the rule must cover:**
- **elastic K/V grow** - `ling_model.cu kv_back_gpu` -> `kv_conv_advance` (every entry point that writes cache rows:
  prefill :4815, step :3667, step_window :6005, mtp :6240/:6347). **DONE (commit 2d6d2601a).** The relief walk is
  inside `kv_back_gpu`'s failure path.

**Today's give-back order (the bug the rule fixes):**
- `kv_back_gpu`'s failure path gave the expert VRAM pool back (`pool_give_gpu`) and then refused - it never asked a
  parked conversation's context cache. Commit 2d6d2601a makes the failure path walk the parked conversations
  cheapest-first, then the expert pool.

---

## Step 2 - make the K/V growth path take from the evictable consumers (status)

- **elastic K/V grow: DONE** (commit 2d6d2601a, compile-verified). The relief walk is inside `kv_back_gpu`'s failure
  path: parked conversations' context caches first, then the expert VRAM pool, then refuse only when every cache is
  at its floor.

The other K/V growth paths (the RAM tier's give-back, the setup's sizing) are separate consumers with their own
give-back paths and are not part of this task's engine change.

---

## Step 3 - setup plans for MUST + K/V (status: designed, not coded)

`tools/ling_fit.py` `max_parallel` (PARALLEL_CONV_SHARE = 1/3, PARALLEL_POOL_MIN_GIB = 0.5) is pinned by
`tools/test_ling_fit.py::test_parallel_room` (lines 216-241). The rule wants the setup to plan **MUST + K/V at the
configured context x conversations first**, then give the caches what is left, and allow `--parallel N` wherever
MUST + N conversations' working K/V fit.

**Decision: no setup code change.** The QFN precedent (`4fa3018e2`'s REPORT step 3) left the setup half "designed,
not coded" - the engine-side half is what makes the caches give way to K/V at runtime, and the setup's `max_parallel`
is a conservative menu (it bounds the conversations' full-context KV to 1/3 of the pool). The engine's relief walk
(commit 2d6d2601a) is the runtime enforcement of the rule: a conversation's K/V growth takes from every evictable
cache, down to their floors, before a request is refused. The setup's `max_parallel` is a load-time suggestion; the
engine honours any configured context x conversations that fits MUST + K/V by shrinking caches as needed.

The setup-side change (to stop recommending a tier size that starves the configured K/V) is a follow-up, as the QFN
design positioned it.

---

## Step 4 - low-memory proof plan (card scripts for the manager)

For the manager to run on real cards (this worktree has no GPU and runs none):
- **`scratch/kvp-ling/run.sh`** - the card script. It drives N conversations at a large context through the server's
  HTTP API (the `cardrun.py` infrastructure, the pattern `elastic_start.py` uses) and reads the engine's log for the
  relief walk's line and the absence of refusals/truncations. Usage:
  `scratch/kvp-ling/run.sh CONFIG --port PORT [--parallel N] [--ctx CTX] [--tokens TOKENS]`.
  Target: 1M context + 2-4 conversations where the minimum fits. Expect the parked conversations' context caches to
  give way (the new log line) before/instead of the expert pool giving 0; NO refusal, NO truncated answer.
- **The relief walk's log line** (the evidence the rule fired):
  `ling elastic: CUDA<N> a parked conversation's context cache gives <X> MiB back to a growing conversation's K/V
  (conversation <S>; its rows are on disk and re-back when it is bound again)`.

The relief-walk line is the evidence the rule fired; its ABSENCE is not a failure on its own (the K/V may have fit
without it) - the check reports whether it fired and leaves the verdict on the answers.

---

## Step 5 - what the other engines need (separate follow-ups)

`ref/` carries `glm.py`, `ling.py`, `load.py`, `upstream-llama.cpp`. Each engine needs the same rule applied to its
own K/V growth path. The GLM engine's port is `saguaro/q1-kvp-glm` (commits `65a4f92b1`, `ec81d69bf`, `8c867dfe8`,
`114f7108b`, `f92258c31`); the QFN engine's port is `saguaro/q1-kv-priority` (commit `4fa3018e2`). This task ports
the rule to the Ling engine.

---

## Tests run + results

**Compile-level verification (no GPU run, per the plan):**
- `nvcc -std=c++20 --compile -gencode arch=compute_75,code=sm_75` over `src/ling/ling_model.cu` and
  `src/ling/ling_main.cu` with the build's own flags (`-I/usr/local/cuda-13.1/include -Iinclude -Isrc/ling -Isrc/hy4
  -Isrc/ds4 -Isrc/mm3 -Isrc/kernels/cuda -Ithird_party/ggml -DMAYA_DS4_IQ_ONLY -DDS4_IQ_MIN_FORMS
  -DMAYA_LING_SWIGLU`) - **exit 0, no warnings in the changed region.** Objects in `scratch/kvp-ling/`.

**No CPU test module run.** The plan names none, and the change is engine code the GPU-free unit tests don't
exercise (the `tests/ling_unit_test.cpp` elastic reservation layout tests are unaffected by this change - they test
the pure reservation arithmetic in `ling_elastic.hpp`, not the relief walk). This matches the kv-priority REPORT
precedent (the QFN port's compile was the compile-level proof).

**GPU tests left to the manager:** `scratch/kvp-ling/run.sh` drives N conversations at a large context and reads the
relief walk's line. The manager should run it on a low-memory card (1M context + 2-4 conversations where the minimum
fits) and verify:
- The relief walk's line is present (the parked conversations' context caches give way).
- No refusal (the request is not refused).
- No truncated answer (the answer is complete).

---

## Open questions

1. **The setup's `max_parallel` MUST+K/V planning is left as designed-not-coded.** The rule wants the setup to plan
   MUST + K/V at the configured context x conversations first, then give the caches what is left. The current setup
   bounds the conversations' full-context KV to 1/3 of the pool (a conservative menu). The engine's relief walk
   (commit 2d6d2601a) is the runtime enforcement; the setup-side change is a follow-up, as the QFN design positioned
   it.

2. **"Pinned parks never above their pool" has no direct Ling analog.** The QFN design's inventory names a
   constraint that parked conversations' pins never exceed the expert pool's. Ling's elastic K/V path does not have
   a direct analog of this constraint (the parked conversations' context caches are the evictable consumer, and
   their give-back is the relief walk's first step). This is noted as a difference, not a gap.

3. **The expert RAM tier and the OS page cache are not in the VRAM grow walk.** They are host memory and do not
   answer a device granule. The RAM tier's own give-back is `SAGUARO_LING_GIVE_BACK`'s (a background thread, default
   off), and the setup sizes both. This matches the QFN design's framing (the RAM tier is a separate consumer with
   its own give-back path).

---

## Files changed

- `src/ling/ling_model.cu` - the `kv_back_gpu` failure path (the relief walk) and the new `kv_drop_conv`.
- `src/ling/ling_model.hpp` - the `kv_drop_conv` declaration.

## Files added (scratch, gitignored)

- `scratch/kvp-ling/run.sh` - the card script for the manager.
- `scratch/kvp-ling/kvp_check.py` - the Python check the card script drives.
- `scratch/kvp-ling/ling_model.o`, `scratch/kvp-ling/ling_main.o` - the compile-level verification objects.

---

## Commit hygiene

- Named-path commits (`git add <files>`, never `-A`).
- No attribution lines (no Co-Authored-By / Claude-Session / Assisted-by).
- The REPORT is force-added past the shared `info/exclude` that names `REPORT-*.md` - the house way.
- No GPU runs (no CUDA/HIP test binaries, no engine, no nvidia-smi); build GPU code + CPU-only tests only.
- No paths outside the worktree; relative paths only.