# REPORT-ik2-give-144 - Inkling 2's experts give way to chats (unit 3)

Branch `saguaro/q1-ik2-give-144`, base 213d969906. Switch `SAGUARO_IK2_HOST_GIVE`, OFF until measured
(ref/RULES.md), one line at the load says it is on (src/ik2/ik2_main.cu:12988). The old program (saguaro-ik2)
is unchanged and stays the default: every engine change is behind the switch or the `SAGUARO_IK2_HOSTED`
guard, and the standalone build never sets the switch (the env read is inside the HOSTED guard).

## Done (the plan's 7 steps, one commit each; steps 3-4 together)

1. **`Config.keep_now`** (src/ik2/ik2_host.hpp, ik2_model.cpp:32, ik2_main.cu:14373): the state at the load's
   cells beside the full context's. The fits choice ("all in VRAM" vs the offload path) still uses `keep`;
   only the offload path's cache budget is sized with `keep_now` - a load at 1M context starts with as many
   experts on the card as one at 32K. The family books it at `load_cells(ctx)` = min(ctx, 4096)
   (ik2_spec.hpp:125), the host's own default cells (host_main.cpp:683's `cells0` rule); the family does not
   see `--cells` and the design's step 6 says the plan needs no new field - a host run with another `--cells`
   books keep_now above or below the truth and the give-way covers the difference (it gives down to its floor
   and takes back to the load's size). Decided, not asked.
2. **The offload pools on `vmm::Range`** (ik2_main.cu:14511): under the switch the offload path's pools open
   through the same `pool_vmm_open` (ik2_main.cu:1477, 64 MiB units) the resident path's pools use - the
   shared part, not a new one; each pool remembers its load's size (`first_mapped`, `n_first`). One pool whose
   range does not open: the switch goes off for this load and the cache is planned again at `keep`, before any
   expert is copied (the pools are released and re-inited; ik2_main.cu:14519).
3. **`hosted_give(bytes)`** (ik2_main.cu:17996): a second kind of `HostedCall` (`Kind::kGive`), on the engine's
   thread, every stream idle and the look-ahead finished. Whole units off the pools' ends, the pool with the
   most slots over a layer's `E` first; new `n` = whole slots below the new end; the slots past it read
   `dc.owner` back, `dc.loc[key] = -1`, `owner = -1`, no copy back (an expert in VRAM is a copy of the RAM
   one; the next miss fetches it). Then `dc.n`, `dc.ghost_win`, `hand %= n`, `EC.pools[p].n_active`, `EC.loc`,
   `hosted_drop` of every slot's graphs (ik2_main.cu:17976), `off_tables`, `Range::shrink`. Returns what
   `mapped` really fell by. The stream-wait shape is kv_give_back's (ik2_main.cu:2457).
4. **`hosted_take(bytes)`** (ik2_main.cu:18098): `Range::commit` up to each pool's first size, the new slots
   free, the same refresh. They fill by misses. Take walks the pools in the give order (the design does not
   say; the round-trip test pins the sum either way).
5. **The arithmetic without CUDA** (src/ik2/ik2_plan.hpp:213-310, `tier_give_plan` / `tier_take_plan`),
   tested on the CPU (tests/ik2_plan_test.cpp): never under `cache_min_slots`, whole units, the sum of gives
   and takes back to the first size, two pools of different slot sizes, a want above zero gives one unit more.
6. **`Ik2Model::give_way` / `take_back`** (ik2_model.cpp:111-121) call 3 and 4 through `ik2::host::give` /
   `take` (ik2_main.cu:18391). The host rounds to slots (`CardBudget::make_room`, host_plan.hpp:536; the
   wiring at host_main.cpp:1148 is the existing one, as QFN's and NemoChonk's use it), the units are larger,
   and the answer is what was really given. The plan needs no new field.
7. **The re-recordings**: a give or take drops every conversation's graphs (they hold the cache's `n` and the
   slots' owners by value), so a chat's next token records once more - noted at `hosted_drop_all`
   (ik2_main.cu:17976); gives are few (64 MiB units). `ik2_card_test` gained `--give N --take M` for the card
   run (it prints the free VRAM at each as the witnesses).

**How the families do it (quoted, per the plan).** QFN: `qfn_model.cpp:221-222` forwards give_way/take_back to
the engine; `qfn_host_engine.cpp:415,420` give through the card's evictor and take back capped at `above_floor`;
`qfn_expert_host.cpp:219` gives whole VMM-range granules (`ev->give_chunks`) - ik2's give is the same shape over
the pool ranges. NemoChonk: `nc_model.cpp:2995` gives whole chunks coldest-first and invalidates the captured
graphs (`graph_cache_.invalidate()`, nc_model.cpp:3012) - ik2's `hosted_drop_all` is the equivalent, and
 `nc_model.cpp:3024` takes back. NemoChonk's RAM tier: `nc_experts.cpp:870` `give_ram` -> `tier_->give_way`.
 Glimmer: `glm_model.cpp:627` gives the card's held slots back newest-first (`dev_free` per held slot, the room
 given so far is the answer) and `glm_model.cpp:645` takes them back - ik2's give / take over the pool ranges is
 the same shape at the tier's level.

**Shared parts used instead of new ones:** the pools' `vmm::Range` and `pool_vmm_open` (step 2), the
give-back's all-streams wait (step 3), the host's `CardBudget` give-way wiring and `Model::give_way/take_back`
step 6. The store's give-way (`runtime/experts` `RamStore::give_way`, `ram_evictable.hpp`) is NOT used - see
known gaps 1. Residency (runtime/experts/residency) does not apply: ik2's host path has no residency table.

## Not done (honest)

- **PLAN item 8's RAM half - "the experts in RAM give RAM back too" - is not done.** The engine's GPU fetch
  reads the experts' RAM through driver-registered pointers (`g_offs.host[l]`, one stride a layer); the RAM
  store's `give_way` discards pages behind them (addresses stay reserved, reads come back zero) - silently
  wrong answers. The references can give RAM back because their expert access is host-coordinated and re-stages
  from the drive on a miss (NemoChonk `nc_experts.cpp:870` with its per-expert `ram_[li][e]`; QFN
  `qfn_expert_host.cpp:238`, "the drive serves them then"). ik2's host path has no drive re-stage - the family
  says so itself ("experts on the drive: a later unit", ik2_experts.cpp:64) - so `give_ram` stays the base 0
  (the host's give-way-table rank 5 is inert for ik2) until that unit lands. Item 8's other half - unused
  context costs nothing on the card - is done (step 1).
- **No card run** (no card here, by the rules). The give/take path, the re-recording cost, the free-VRAM
  return and the speed figures are unmeasured; the commands below are what a card run must show.
- The switch is inert with `SAGUARO_IK2_OFF_DYNAMIC=0` (the fixed tier has no dynamic cache to shrink) and on
  pairs/tp (the hosted offload path refuses those anyway); a NOTE line at the load says so.

## New card memory booked in the plan

None - no new buffer, no new plan field (the design's step 6). One figure to know: with the switch on, each
offload pool's range commits `align_up(n_slots * slot_bytes, 64 MiB)` - up to 63 MiB more mapped per pool than
the slots need (the unit rounding; 1-2 pools on the offload path). It rides inside the 1 GiB the engine leaves
free on this path (`offload_bytes`, ik2_spec.hpp:183, books it as the room); the plan books nothing new.

## Tests run and their results

CPU only (no GPU was touched - no CUDA/HIP binary ran, no engine, no nvidia-smi):

- `ik2_host_test` (the family's fake-card test over the synthetic GGUF; scratch/build-cpu): **118 checks, 0
  failed** - including the new ones: `cache_min_slots` is a layer's experts, `load_cells`, the 1M-context keep
  premise, and an unbound model gives and takes nothing.
- `ik2_plan_test` (the arithmetic; built with g++ -std=c++20, and from the CUDA build): **ok** - two pools of
  different slot sizes: give order, one unit more, the floor, whole units, the give+take round trip to the
  first size.
- `ik2_hosted_call_test` (sanity - the CallGate the new call kinds ride): **15 checks, 0 failed**.
- **Fail-before shown**: against the base `ik2_plan.hpp` (213d969906, in scratch/failbefore/) the new test does
  not compile - `ik2plan::GivePool does not name a type`; with the change every check passes.

**HIP** (scratch/hip-syntax, rocm-7.1-syntax + llama.cpp-3cf03257, gfx1201; the tool's configure wrote 737
database entries and its full sweep of 668 files was stopped as directed - only the changed files' entries ran,
with the entry's own flags as `-fsyntax-only`): `src/ik2/ik2_main.cu` **OK**; the same entry with
`-DSAGUARO_IK2_HOSTED=1` (ik2_engine's shape, which the database has no entry of its own) **OK** - that is what
covers `hosted_give` / `hosted_take`; `models/ik2/ik2_model.cpp` **OK** (through it: ik2_model.hpp,
ik2_host.hpp, ik2_spec.hpp); `tests/ik2_plan_test.cpp` **OK** (through it: ik2_plan.hpp). The changed headers
have no entries of their own and are checked through those TUs. **No HIP part**: `ik2_card_test.cpp` (the
CUDA-only card test), `ik2_host_test.cpp`, `ik2_hosted_call_test.cpp` (CPU tests, no database entries).

**CUDA** (scratch/build-cuda: the setup's own line - nvcc /usr/local/cuda-13.1/bin/nvcc, sm_75,
CUDAToolkit_ROOT=/usr/local/cuda-13.1, MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257 - plus
-DSAGUARO_HOST_IK2=ON -DMAYA_BUILD_TESTS=ON; only the touched targets, -j 6): `ik2_engine`, `ik2_model`,
`ik2_plan_test`, `saguaro-ik2`, `ik2_card_test` - **all built, no error** (scratch/build_cuda1.log,
scratch/build_cuda2.log). `ik2_engine` is the HOSTED library the family links, so the hosted code compiled.

## GPU tests left to the manager (I ran none - no card)

The design's card test, one T4 first (IQ3_XXS, `--parallel 2`; the host's plan must size the cache below all
experts for the give-way to be booked - `gives_way()`, host_main.cpp:535):

```
saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 --parallel 2 \
    --max-context 65536 --cells 2048 --serve          # the switch-off reference run
SAGUARO_IK2_HOST_GIVE=1 saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 \
    --parallel 2 --max-context 65536 --cells 2048 --serve
```

Grow one chat from 2K to 64K tokens beside a short one, end it, go idle, three times. Pass: the answers of the
switch-off run, free VRAM back at its first figure, no refusal. Watch for: the load line
("SAGUARO_IK2_HOST_GIVE is on: ..."), `[host] card 0: mem.give ...`, `saguaro ik2 give: the expert tier gave
... GiB back`, and the free VRAM returning at each take. Then speed: a short chat with the switch on against
off, decode and read, and the share of picks found in VRAM.

The family's own card check (greedy tokens, the answers printed for comparison):

```
SAGUARO_IK2_HOST_GIVE=1 ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @ids.txt --gen 64 \
    --max-context 8192 --slots <N below n_layer*E> --give 512
```

(`--slots` forces the offload path; `--give` gives 512 MiB once a token is in hand, the take 512 MiB back at
a quiet point. Pass: the `generated:` line equals the switch-off run's, and the printed "free now ... first
figure ..." stand at one figure.)

## Known gaps

1. The RAM give-back (item 8's first half) - see Not done; it needs the drive unit.
2. `keep_now` uses the family's default load cells (min(ctx, 4096)); a host `--cells` above it makes the cache
   start larger than the truth and give_way must return more (it can, down to the floor); below it, the cache
   starts smaller (less gain, still correct).
3. The take order is the give order (most slots over the floor first); the design does not say, the test pins
   the sum.
4. A refused unmap during a give leaves the units mapped and the slots given up anyway (the experts come back
   by misses; the VRAM stays with the process until a take) - said on stderr, as kv_take's refusal is.
5. Not measured on a card: everything under "GPU tests left to the manager".

## Open questions

- Whether the host's `--cells` should reach the family (a ModelConfig field) so keep_now is exact under a
  non-default cells - the design's "the plan needs no new field" says no for now; the give-way covers the gap.
- Whether the give-way should also cover the fixed tier (`SAGUARO_IK2_OFF_DYNAMIC=0`) - the design's steps are
  all written against the dynamic cache's `OffCache`; the fixed tier's kv_take already gives way for K/V growth
  on the resident path, and the hosted offload path defaults to the dynamic cache.

## Commits

5fd13ddcf9 step 1; a053617ca7 step 2; 06a103013f steps 3-4; 1f073d1511 step 5; 81437fe698 step 6;
a588b99954 step 7; a12c403743 the cache-path guard. Nothing pushed.