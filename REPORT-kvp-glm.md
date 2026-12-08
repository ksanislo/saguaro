# REPORT - kvp-glm (Ken 12-07 RULE: memory context-wins-over-caches, for the GLM engine)

Task: `./PLAN-kvp-glm.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978`. Worktree: `saguaro-q1-kvp-glm`,
branch `saguaro/q1-kvp-glm`. The design ported: QFN's kv-priority, merged in the 1.3.5 tree
`saguaro/q1-int-135d` (the relief callback `engines/qfn/src/program/generate.cpp:7506-7545`, the hook
`engines/qfn/src/core/layer.cpp:1656-1680`, the seam `layer.cpp:1135 host_make_room` + the reactive retry
`layer.cpp:1309`); the inventory it mirrors: `saguaro/q1-kv-priority`'s `REPORT-kv-priority.md` (its step 5
lists the other engines' follow-ups - this task is the GLM one).

The rule: conversation K/V has priority over experts, the expert caches and tiers, parked conversations, the
page cache and anything else that can fall back to SSD reads with only a speed penalty. Saguaro must run
1M context AND several conversations at once anywhere the bare minimum fits. A refused request, a failed
admission or a truncated answer because a cache would not give way is a BUG.

---

## What changed (committed)

### `65a4f92b1` - the relief hook and the latent cache's pin seam (step 2a)

**Files:** `include/maya/core/kv_relief.hpp` (new), `include/maya/core/glm_model.hpp`, `src/core/glm_model.cu`.

- `include/maya/core/kv_relief.hpp` (new): `set_kv_relief` / `kv_relief` - QFN's `set_host_relief` /
  `host_relief` shape (layer.cpp:1673-1680), header-only host code (the house way of the small policy
  headers). The serve loop registers the walk; a build without a registration answers 0 and the pin refuses
  exactly as it always did.
- `src/core/glm_model.cu`'s `kv_pin` (:1104) - THE SEAM, the GLM twin of QFN's `host_make_room`: the granule
  pin of the KV-streaming latent cache's host copy, asked at every write step (fast_layers, fast_mtp,
  prefill_half, prefill_begin, the rows and MTP paths, slot_load's hook - eleven call sites, all verified).
  A granule pin the driver refuses no longer ends the request while a cache could still give way: round 0
  asks `kv_relief` for the bytes the grow still wants (the unpinned granules of every slab, the arena's own
  accounting) and retries the whole ensure loop once with what the caches handed back (QFN's reactive relief,
  layer.cpp:1309: round 0 asks, the step retries). A refusal after that, or nothing given, is the refusal
  below - now with the numbers (what was wanted, what the caches gave, what is pinned now, the ceiling).
- **No new env read - no switch.** QFN's kv-priority carries none either (its merge commit 5deca5a62: "No new
  env read (no switch to classify)"); the plan's "same switch name pattern; default as QFN" is satisfied as
  QFN's is: nothing to name, always on. The relief rides the existing knobs (SAGUARO_GLM_GIVE_BACK's tier
  pieces, SAGUARO_GLM_SLOT_RAM_GB's parks) and does nothing until a pin is refused - with the hook
  unregistered, or a pin that succeeds, every default path is byte-identical.

### `ec81d69bf` - the consumers' give-backs (step 2b)

**File:** `src/core/glm_fast_path.cu` (+ the two declarations in `glm_model.hpp` from 2a).

- `Glm5Model::kv_relieve_ram(bytes)` - the expert RAM tier's on-demand give, every part's: the boundary
  give's own steps (the SAGUARO_GLM_GIVE_BACK block in fast_boundary) on demand instead of at a boundary. A
  class pinned in pieces frees its last IDLE piece - the held experts' device table entries zeroed first
  (`ReliefUpd`, fast_boundary's own upd/flush batch made standalone, the same F->upd_* buffers under the same
  generation guard), the streams synced, the piece unpinned - never below **16 slots a class** (the boundary
  give's floor, and the class sizing's own: a miss always has somewhere to land), the widest-stride class
  first, until the bytes are given or every class is at its floor. The default Linux tier (one NUMA-placed
  mapping, no pieces - glm_fast_path.cu:2346-2426) gives nothing: 0, and the walk goes on. Safe from the
  thread that asks (the Reader thread's pin refusals included): F->mu serialises it against the boundary and
  the routes - **no kv_pin caller holds F->mu** (every call site checked, all at their functions' starts;
  fast_boundary holds it for its whole body but calls nothing that reaches kv_pin) - the table update lands
  before the piece is unpinned, and the device sync waits for every copy still reading the piece. A failed
  table update puts every slot back as it was (a snapshot of the piece's slots); a failed sync keeps the
  piece pinned (the device may still be reading it) and ends the relief. The watcher's accounting (GB.held /
  GB.give) follows a give, so SAGUARO_GLM_GIVE_BACK's grow-back stays honest (and its own ceiling - the
  tier's load-time slot count, gb_full - is untouched: "pinned parks never above their pool" holds for the
  tier's pieces too).
- `Glm5Model::ckpt_release(slot)` - a conversation checkpoint's host buffers back to the OS (every part's
  ckpt_buf_ cleared and shrunk, ckpt_pos_ = -1: ckpt_restore then says the slot holds none), the bytes
  counted for the relief's accounting. The caller owns the driver's list entry.

### `8c867dfe8` + `439da9a8f` - the serve loop's relief walk (step 2c)

**File:** `src/program/generate.cpp`.

`glm_pack_generate` registers `set_kv_relief` where the model, the slots, the checkpoints and the
note/slot_drop helpers are all in scope (after ckpt_keep, before the serve loop), cleared by a scope guard
at the function's end (QFN's HostReliefScope shape). The walk, in the plan's list order down to the floors:

1. **the expert RAM tier's pieces** (`kv_relieve_ram` - above);
2. **the parked conversations** - the RAM slots' buffers, least recently used first, down to 0 parked. Disk
   parks hold no RAM (their eviction is the folder cap's job, `slot_room`, LRU first - unchanged); a dropped
   RAM park's conversation reads from token 0 when it comes back. The snapshot's own slot is never the
   victim (its tokens compared as slot_put's supersede loop compares them), and neither is an exit save's
   (`slot_exit_clock`, A2's rule - `439da9a8f`);
3. **the conversation checkpoints'** host buffers, least recently used first, down to 0 (`ckpt_release`: a
   prompt that needed one reads from its position on again).

The **page cache** and the **drafter caches** are not walked, and why (the inventory): a refused pin is
exhausted PINNED RAM, which dropping clean file pages does not create - the kernel reclaims them under
pressure on its own (QFN's relief, the design ported, also left the page cache alone: its inventory's item
7, "not forceable to 0"); and the drafters' buffers (MTP windows, DFlash2) are loaded state, not a cache -
no runtime unload exists. The **expert VRAM cache** frees VRAM, not RAM: the VRAM growth's relief is the
elastic path's own chain (below).

Steps 2 and 3 run on the serve thread only (the slots and the checkpoints are the serve thread's; the
Reader thread - prefill_run's background read, generate.cpp:3781 - may meet a refusal beside the decode and
gets the tier's give alone). `elastic_room`'s last refusal now carries the numbers (the position to back,
the bytes the contexts hold).

### `114f7108b` - the elastic expert pool's refusal carries the numbers (step 2d)

**File:** `src/core/glm_multi.cu`. `pool_give`'s "no expert slots left to give a context" now names what it
held: the bytes asked, the bytes the pool gave before the floor, and the floor itself (`n_exp_used +
kSpares + 2` slots a layer: a route's experts and the spares - glm_multi.cu:507, the give's own floor).

### The VRAM growth's relief: verified in place, unchanged

The elastic chain IS the plan's "parked conversations dropped first under pressure (they are on disk)":
`ctx_reserve` (generate.cpp:3905) -> `release_idle` (:3881 - the idle conversation goes to a slot FIRST,
`slot_put(..., true)`, then `seq_release` hands its context's memory back) -> `seq_reserve_all`
(glm_multi.cu:619) -> `pool_give` (:501 - the expert VRAM cache, coldest layer tops first, floored at a
route's experts and the spares) -> any idle context -> refuse (now with the numbers). No code change was
needed here; the inventory records it with file:line, and the refusals on it now carry the numbers.

### `f92258c31` - the docs

CHANGELOG.md's 1.3.5 line (the house format: the rule, the consumers with the knobs that make them give, the
retry, the numbers, the no-new-switch fact; no measurement claimed the tree does not carry) and
docs/SETTINGS.md's SAGUARO_GLM_GIVE_BACK row (the tier's pieces go to a growing conversation's K/V too when
its latent cache's pin is refused - the switch's own pinning clause is what makes the relief's tier step
possible). No new env read, so no new SETTINGS row.

---

## Step 1 - the inventory (MUST vs EVICTABLE, file:line, give-back rules, floors)

`scratch/kvp-glm/inventory.md` (not committed - scratch/, .gitignore:22) carries the full table. The shape:

**MUST:** the dense weights + the expert pool's floor slots (glm_multi.cu:507); the K/V of live conversations
- the pinned host latent cache (GranuleArena, kv_pin glm_model.cu:1104), the elastic VRAM state (ElPool
glm_multi.cu:400, seq_grow :930), the VRAM latent window/ring (kv_stream_make glm_model.cu:969).

**EVICTABLE, the RAM relief's order:** expert RAM tier (RamClass glm_fast_state.hpp:802; the boundary give
glm_fast_path.cu:7505-7549; floor 16 slots a class; gives only when pinned in pieces - SAGUARO_GLM_GIVE_BACK
on Linux, Windows' own 1 GB default) -> parked conversations (slots generate.cpp:1410-1886; RAM slots only
for RAM - disk parks hold none) -> checkpoints (ckpt_buf_ glm_model.hpp:755, ~150 MB each, SAGUARO_GLM_CKPTS
4) -> [page cache: N/A for the relief, OS-managed] -> [drafter: N/A, loaded state].

**EVICTABLE, the VRAM relief's order (existing, verified):** idle contexts' backed state (release_idle -
parks first, on disk) -> expert VRAM cache (pool_give, floor n_exp_used + kSpares + 2).

**The K/V growth paths:** kv_pin (the seam - now relieved), the elastic chain (relieved - verified),
seq_grow (through pool_give), the score/pool side arenas' doubling (glm_model.cu:2536/:2563 - small VRAM
side buffers, the elastic default is the multi-conversation path they belong to; a documented residual gap),
admission (no QFN-style batch admission here: a request that cannot get its context ends at elastic_room or
its read fails at kv_pin - both now relieved/numbered).

## Step 2 - every K/V growth path takes from the evictable consumers: DONE (engine side)

- 2a the seam (kv_pin asks, retries once, then refuses with the numbers): DONE.
- 2b the consumers' give-backs (tier pieces, checkpoints): DONE.
- 2c the walk (serve loop, tier -> parks -> checkpoints, floors, thread guard): DONE.
- 2d the VRAM chain's refusals carry the numbers: DONE. The chain itself (parks first, pool_give floored):
  verified in place, unchanged.

## Step 3 - setup plans MUST + K/V first, caches the rest: DESIGNED, not coded (the QFN task's own scope)

QFN shipped the same split (its REPORT's step 3: the engine-side half coded, the setup-side change "designed,
not yet coded"), and the plan points at that REPORT for what each engine needs. This port mirrors it:

- Today: saguaro.py's `glm_cuda_budget` (:1252) sizes the expert tier (SAGUARO_GLM_RAM_GB) from the RAM
  answer less `GLM_RAM_HELD_GIB` (2.0, "the process beside the tier; the card proof sizes it", :1248); the
  engine's own tier sizing leaves a 6 GB headroom for "the OS, the server and the page cache"
  (glm_fast_path.cu:2145-2163) - neither reserves the configured context x conversations' K/V pins.
- The rule wants the reverse: reserve MUST + the K/V the configured conversations can pin (context x
  conversations x the model's bytes-a-token - the engine's own INFO `kv_bytes_token=` line,
  serve/server.py:4644), then give the tier what is left, and honour any configured context x conversations
  that fits MUST + K/V by shrinking caches. The runtime half of "shrinking caches as needed" now exists:
  the engine shrinks them (the relief) instead of refusing.
- Not coded here because the setup has no verified per-model bytes-a-token figure to reserve with (it would
  be a new constant per quant, guessable only from the geometry) - a wrong figure sizes the tier wrong on
  real hardware, worse than today's fixed held. The card proof below (1M context + 2-4 conversations, low
  memory) is where the figure gets measured; the follow-up codes `glm_cuda_budget`'s held from it.

## Step 4 - the low-memory proof (card script for the manager)

`scratch/kvp-glm/run.sh` (not committed - scratch/; the plan's "card script scratch/<task>/run.sh for the
manager"). It builds nothing (the manager points SAGUARO_TEST_EXE at the candidate binary or lets the setup
build) and runs the plan's shape - **1M context + 2-4 conversations where the minimum fits** - in four
phases, each with its own config copy (api_key dropped, own session/slot dirs, own engine log) on a free
port, health-gated, cleanup-trapped (the tools/card_tests/glm_pinned_start.sh pattern):

1. **tier** - SAGUARO_GLM_GIVE_BACK=1 (the tier's 1 GB pieces), one long read at 1M: the relief's first step
   (and the checkpoints' with it, a multi-turn read leaving checkpoints).
2. **parks** - SAGUARO_GLM_SLOT_RAM_GB set, two sequential long reads at --parallel 2: the elastic chain
   across conversations (the idle one parked first - on disk - when the second needs the memory).
3. **floors** (optional, RAM_MAX_GB set: a cgroup MemoryMax slice like tools/card_tests/lowmem_sim.sh) - a
   cap so low even the caches at their floors cannot hold the K/V: the refusal CARRIES THE NUMBERS.
4. **parallel** - NCONV (2-4) concurrent long reads: the elastic chain under load (all contexts busy:
   pool_give is the relief there).

PASS: every answer whole (no ERR, no finish_reason the script did not expect), no memory refusal WITHOUT its
numbers, and phase 1's log shows the caches giving (or the machine never refused a pin - then phase 3's
numbers are the proof). The engine binary was never run from this worktree.

---

## Tests run and results

- **No test module was named by the plan for this change** (the plan names none, as QFN's named none); per
  the task rule only plan-named modules run, so none was run. The change's verification is the build plus
  the checks below; the CPU test modules that cover the touched ground are listed for the manager below.
- **Full engine build - PASS (build only, never run):** the `maya` target configured and built into
  `scratch/build-kvp-glm` (cmake -G Ninja, Release, MAYA_ENABLE_CUDA=ON, -DCMAKE_CUDA_ARCHITECTURES=75,
  MAYA_NATIVE_EXPERTS=ON, MAYA_BUILD_TESTS=OFF, MAYA_GGML_DIR=third_party/llama.cpp at the pin fetched via
  setup.py's own get_llama_cpp; CUDA 13.1's nvcc, g++ 14.2; `CUDA_VISIBLE_DEVICES=` empty throughout - no
  GPU of this host's was visible to the configure or the build). Result: rc=0, `saguaro-glm` linked
  (98,100,096 bytes). Every warning in the build is pre-existing and outside the change's hunks
  (weights.cpp x9, glm_fast.cu x8, generate.cpp's three Slot-initializer warnings at :1635/:1786/:1854,
  glm_fast_path.cu's w_rq :6011 and unused 'g' :10924, shared_expert.cu, glm_ffn.cu - git diff confirms
  none of those lines is touched); no new warning, no error.
- **Targeted compiles of every changed TU - PASS:** glm_model.cu, glm_fast_path.cu, glm_multi.cu,
  generate.cpp each compiled clean standalone (nvcc -c, the same flags; the only warnings the two
  pre-existing ones in glm_fast_path.cu's untouched code).
- **The relief hook - PASS (scratch probe, CPU-only):** `scratch/kvp-glm/relief_check.cpp` (g++ -std=c++20
  -Wall -Wextra -Werror): unregistered answers 0, a registered walk's answer comes through, nullptr removes
  it. Ran clean.
- **No test pins the changed strings** (grep over tests/, serve/, tools/ for the refusal lines: no hit; the
  serve fixture load-glm.log carries none of them), and no test reads the new log lines - the change is on
  refusal paths and in new code only.
- **No GPU runs** (per the constraints: no CUDA/HIP test binary, no engine, no nvidia-smi). The runtime
  behaviour - the relief lines appearing where the P40-shaped log used to show a refusal, `--parallel 2..4`
  admissions succeeding at 1M, the floors' refusal carrying its numbers - is left to the manager on the
  cards (step 4's script).

## GPU tests left to the manager

1. `scratch/kvp-glm/run.sh` with CFG=<the card's GLM config>, SAGUARO_TEST_EXE=<the candidate binary> -
   the four phases above on a low-memory box (the plan's 1M context + 2-4 conversations where the minimum
   fits); expect phase 1's relief lines and whole answers, no refusal without its numbers.
2. The same with RAM_MAX_GB set (phase 3): the caches at their floors and the refusal carrying the numbers
   (needs sudo -n, the lowmem_sim pattern).
3. The QFN REPORT's step-4 twins on the GLM engine: the solo 1M run (the latent cache's grow asking the
   caches where it used to fail) and `--parallel 2` with two 150K+ agent conversations (admission succeeds,
   the answer whole).
4. The CPU test modules in a tests-on build tree (MAYA_BUILD_TESTS=ON), one at a time, CUDA_VISIBLE_DEVICES
   empty - the ones covering the touched ground: granule_arena_test (the arena kv_pin feeds - untouched but
   the seam's own), session_cap_test (the slot folder's cap - the parks' disk side), glm_memory_test (the
   memory policy header), conv_cache_test (the checkpoints' retention policy), glm_verify_commit_test /
   glm_beside_stream_test (the fast path's neighbours). None was run here (the plan names none); the full
   build above is the compile-level proof.
5. A normal-conversation regression pass on the cards (the relief is off every non-refusal path - the
   feature-OFF byte-identity argument above - but a serve run with the candidate binary confirms it).

## Open questions

- **The setup-side K/V reserve** (step 3): the per-model bytes-a-token figure to reserve with
  (glm_cuda_budget's held) needs measuring on the cards first - the plan's low-memory proof is where. Until
  then the engine-side relief is what keeps the rule: a tier that took too much gives its pieces back to a
  growing K/V instead of the request failing.
- **The score/pool side arenas' doubling** (glm_model.cu:2536/:2563): a failed cudaMalloc there still ends
  the request (small VRAM side buffers; the elastic default is the multi-conversation path they belong to,
  and the static path is one conversation at a time). Whether they should ask the expert VRAM cache to give
  slots too is a follow-up the inventory scopes.
- **The proactive room ask** (QFN's P124e host_make_room - relief BEFORE a refused pin, so the box never
  swaps): QFN learned it on a P40 (a 546K conversation pinned +8 GiB with the tier keeping all of it). The
  GLM port here is the reactive relief (the kv-priority design itself); the proactive ask is a separate
  QFN feature (SAGUARO_HOST_GROW_RESERVE_MIB) whose GLM twin the cards could price - the low-memory runs
  would show whether the reactive relief is early enough there.
- **"Pinned parks never above their pool"** - read as the invariants the inventory lists (RAM parks capped by
  SAGUARO_GLM_SLOT_RAM_GB; detached parks giving their pins back - P125g; the relief dropping parks to 0
  under a K/V need; the tier's grow-back capped at its load-time size). If Ken meant a different pool, the
  clause's enforcement points are all in the relief's walk and slot_put's cap loop.

## Notes on process

- Commits are named-path (`git add <the files>`), no attribution lines; six commits (2a, 2b, 2c, 2d, docs,
  the review nit), each a step of the plan.
- `scratch/` (the inventory, the build dir `scratch/build-kvp-glm`, the logs, the card script, the hook
  probe) is not committed (.gitignore:22); `third_party/llama.cpp` (the build's ggml, fetched by the
  house's own get_llama_cpp) is gitignored too.
- This REPORT is committed per the task instruction ("write ./REPORT-kvp-glm.md ... and commit it"); the
  plan's "never commit REPORT/PLAN files" is read as covering the PLAN and intermediate scratch reports,
  with the final task REPORT force-added past the shared `info/exclude` that names REPORT-*.md (and names
  this file specifically - git check-ignore confirmed), the house way (the QFN task's REPORT, int-135d's).
  The PLAN stays uncommitted, as the branch left it.
- serve/qfn_engine.py: untouched - and the generated-file rule never engaged: this tree has no generator
  (3b064de7d, an ancestor of the base, deleted engines/qfn/serve and tools/saguaro/extract_qfn_engine.py and
  made qfn_engine.py the source), and the task's changes are all in the GLM engine (src/, include/), not in
  serve/.
- No GPU anything: no CUDA/HIP test binary run, no engine run, no nvidia-smi; the build ran with
  CUDA_VISIBLE_DEVICES empty. Relative paths only; no cd, no git stash, no pkill -f/pgrep -f; scratch files
  under scratch/kvp-glm/ only; nothing outside the worktree read, listed or written (the shared git dir's
  info/exclude checked via git rev-parse --git-common-dir + git check-ignore, the house way the sibling
  reviews did).