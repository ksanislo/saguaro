# FIX-REPORT-ik2-give-144 - review fixes (unit 3, experts give way to chats)

Base: 68235d0e80 (the manager's decision, on top of the reviewed 2999cf08bf). This responds to REVIEW-RESULT.md
(VERDICT: FIX-FIRST). Six commits: one per finding fixed (findings 2-5), one follow-up for finding 4 (its first
cut referenced a block-local variable and did not compile - said in that commit too), one for nit 6, plus this
report. The manager's decision at the base (68235d0e80) settles the FIX-FIRST ground: item 8's RAM give-back half
is OUT of this job (job ik2-drive-144 builds it with the drive re-read) - see below. CPU build and tests only;
nothing here touches a GPU, starts an engine, or leaves a process running.

## Finding -> what I changed (or why not)

### FIX-FIRST ground - PLAN item 8's RAM give-back half missing - NOT CHANGED (manager's decision, at the base)

The review's one FIX-FIRST ground: the RAM half needs the drive re-stage unit the codebase itself defers
("experts on the drive: a later unit", models/ik2/ik2_experts.cpp:64) - the engine's GPU fetch reads the experts'
RAM through driver-registered pointers (`g_offs.host[l]`), and `RamStore::give_way` discards the pages behind them
(zero reads, wrong answers), so a scope decision only the manager can make. The manager decided at 68235d0e80
(binding, in PLAN-ik2-give-144.md): the RAM half goes to job ik2-drive-144 with the drive re-read, and "it is not
a missing item here any more". Nothing in the reviewed diff needed rework for it (the review verified the deferral
end to end). No BLOCKED.md stands or is owed: the blocker was resolved by decision, not deferred in a report.

### Finding 2 - a new stderr line with the switch OFF - CHANGED (cde9a549bf)

`ik2::host::give` / `take` (src/ik2/ik2_main.cu, the two wrappers below `hosted_run`) now answer 0 with an empty
`err` before the gate when `g_host_give` is off. The host's give ask gets the base class's silent 0 as before this
branch; the engine's refusal line ("the offload tier does not give way on this start") is now only reachable where
the switch is on - a start that does not run the offload path's dynamic cache still says why, when the switch is
on. The return value and the VRAM are unchanged; `models/ik2/ik2_model.cpp`'s print needs no change (it prints on
a non-empty `err` only, and with the switch off the `err` now stays empty). The review's note for the manager that
the switch-off reference run "will show the line" is superseded: it will not.

### Finding 3 - `g_dc_gmult` never assigned - CHANGED (5525be1335)

The load stores its own `SAGUARO_IK2_GHOST_MULT` figure into `g_dc_gmult` where it reads it (the dynamic cache's
init, src/ik2/ik2_main.cu). The ghost-window refresh after a give / take (`hosted_give` / `hosted_take`, both
`dc.ghost_win = n1 * g_dc_gmult`) now uses the load's own multiplier, so an env above the default 2 carries
through instead of the refresh silently falling back to 2. Default behaviour (env unset) unchanged.

### Finding 4 - the forced-offload corner with no give-way wired - CHANGED (9a3a563556 + 95ed292ebb)

The sizing follows the wiring: where every expert fits beside the full context (the corner - `SAGUARO_IK2_OFF=1`
forces the offload path, the host's plan books the cache full, `gives_way()` false and ik2 sets no
`shares_context`, so no give-way is wired) the engine no longer sizes the cache with `keep_now` either. It keeps
the full context's size, as every start without a wired give-way did, and one NOTE at the load says the switch is
on but gives no way. Where the experts do not fit the sizing is unchanged (the plan books a shrinking cache, the
give-way is wired, `keep_now` applies as the plan's step 1 says).

The first cut (9a3a563556) referenced the load's block-local `fits` and did not compile - the sizing site sits
beyond the block that makes the fits decision (it closed at the old line 13116). The follow-up (95ed292ebb)
captures the decision once it is final into `g_experts_all_fit` (nothing below the capture reads or changes
`fits` again - checked) and the guard reads that; the CUDA build of the touched targets is clean with it.

### Finding 5 - the range fallback leaves `EC.pools_vmm` true - CHANGED (37a98306a7)

The fallback (one pool whose range would not open: the switch off for the load, the pools released and re-inited
on plain cudaMalloc) now resets `EC.pools_vmm` with the switch. The flag that says "this start put its pools on
ranges" goes false with the pools, so no later reader retries a range open on the pool that just refused one (and
re-prints its "not reclaimable" line). No behaviour changed before the reset either - `kv_take` is gated on
`g_kv_vmm`, which an offload start never sets, and `hosted_give` / `hosted_take` read each pool's `resv.base` -
but the load's `pools_vmm=0` diagnostic line now tells the truth.

### Nit 6 - Glimmer not among the quoted references - CHANGED (d7dc2294ea)

REPORT-ik2-give-144.md's "How the families do it" now quotes the plan's third reference family: Glimmer
`glm_model.cpp:627` `give_way` (the held slots off the card newest-first, `dev_free` per slot, the room given so
far the answer) and `:645` `take_back` - the give / take over the pool ranges is the same shape at the tier's
level. (The review: "noted, not owed" - it was a one-line quote, so it is done.)

## What I ran (CPU only - no GPU was touched: no CUDA/HIP test binary ran, no engine, no nvidia-smi)

Test modules: the plan's two, one at a time, re-run against the final tree.

- `ik2_host_test` (the family's fake-card test; scratch/build-cpu, up to date): **118 checks, 0 failed**. (It
  compiles `tests/ik2_host_test.cpp` only - no `ik2_main.cu` - so the engine fixes do not reach it; run as the
  regression check the plan names.)
- `ik2_plan_test` (the fail-before test; scratch/build-cuda, rebuilt): **ok**. (Same note: `ik2_plan.hpp` and the
  test are untouched by these fixes.)

CUDA (scratch/build-cuda; nvcc /usr/local/cuda-13.1/bin/nvcc, the configure the review recorded; only the targets
the change touches, -j 6): `ik2_engine` (the HOSTED shape - its `ik2_main.cu` object carries
`-DSAGUARO_IK2_HOSTED=1`), `saguaro-ik2` (the old program, no HOSTED define), `ik2_card_test` - **all rebuilt from
the committed source, no error**. The finding-4 first cut's compile failure was found here and fixed by the
follow-up commit; the clean build above is of the final tree.

HIP (tools/hip_syntax_check.py configured once - --rocm /data/llm/toolchains/rocm-7.1-syntax
--ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201; its full sweep of 668 files stopped as directed -
the integration runs that once; only the changed files' entries ran from the fresh database, with the entry's own
flags as -fsyntax-only): `src/ik2/ik2_main.cu` **OK**; the same entry with `-DSAGUARO_IK2_HOSTED=1` (the ik2_engine
shape, which the database has no entry of its own - the shape that covers the give / take wrappers and the sizing
guard) **OK**; `models/ik2/ik2_model.cpp` **OK**; `tests/ik2_plan_test.cpp` **OK** (unchanged by these fixes,
re-checked as a branch-changed file). **No HIP part**: `models/ik2/tests/ik2_card_test.cpp` (the CUDA-only card
test) and `models/ik2/tests/ik2_host_test.cpp` (CPU test) have no database entries - checked against the fresh
database, zero entries each. The changed headers (ik2_model.hpp, ik2_host.hpp, ik2_spec.hpp, ik2_plan.hpp) are
untouched by these fixes and were checked through their TUs by the review.

No process was left running: the HIP tool's sweep was stopped by PID once its configure had written the database
(its children with it - verified, none remain).

## GPU tests left to the manager (none run here - no card)

The review's list stands, with one update - the switch-off reference run will no longer show the finding-2 line
(it is fixed):

1. The design's card test, one T4 first (IQ3_XXS, `--parallel 2`; the host's plan must size the cache below all
   experts for the give-way to be booked - `gives_way()`, host_main.cpp:535): the switch-off reference run and
   the `SAGUARO_IK2_HOST_GIVE=1` run at `--max-context 65536 --cells 2048 --serve`; grow one chat from 2K to 64K
   tokens beside a short one, end it, go idle, three times. Pass: the switch-off run's answers, free VRAM back at
   its first figure, **no stderr line from the engine with the switch off** (finding 2's fix - the run that used
   to print "ik2: the expert cache gave no VRAM back: the offload tier does not give way on this start" per
   refused ask must be silent); watch the load line, `[host] card 0: mem.give ...` and `saguaro ik2 give: the
   expert tier gave ... GiB back`. Then speed: a short chat on against off, decode and read, and the share of
   picks found in VRAM.
2. The family's own card check: `SAGUARO_IK2_HOST_GIVE=1 ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @ids.txt
   --gen 64 --max-context 8192 --slots <N below n_layer*E> --give 512`. Pass: the `generated:` line equals the
   switch-off run's, and the printed free-VRAM figures stand at one.
3. New with finding 4's fix, only if the manager runs the forced-offload corner (`SAGUARO_IK2_OFF=1` where every
   expert fits): the load's NOTE ("SAGUARO_IK2_HOST_GIVE is on, but every expert fits beside the full context -
   the cache keeps the full context's size and gives no way") and the cache at the full context's size.

## Rules

- ref/RULES.md: the change stays behind its own switch (`SAGUARO_IK2_HOST_GIVE`, OFF until measured); the fixes
  only narrow what the switch-off path says and does (finding 2: silent 0; finding 4: the old sizing; finding 5:
  a flag's truth) - no new switch, no new card memory.
- The old program (saguaro-ik2) is rebuilt unchanged by these fixes (its `ik2_main.cu` object, no HOSTED define,
  builds clean); the feature-OFF paths stay byte-identical in behaviour, minus the one stderr line finding 2
  removes.
- D-069: no decision keyed to a card's product name in any of these changes.
- No push - the branch carries the commits locally; pushing is the manager's job.