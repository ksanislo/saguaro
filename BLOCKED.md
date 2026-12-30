BLOCKED - PLAN-ik2-lane-145.md step 3 (Inkling's CPU lane onto the model host's shared step) needs the M1 parity
decision, which ref/MAP-ik2.md open question 4 calls "a decision for the manager's merge", and whose step S2 the map
makes the lane's joining of the shared CPU set contingent on.

One sentence: step 3 cannot be done here because the map's own step S2 - which is this plan's step 3 - states its
precondition "M1's parity question settled first", and that question is reserved to the manager's merge.

## Why it is blocked, not deferred

ref/MAP-ik2.md:118 (step S2, "The CPU lane on the host (unit 4)") reads, verbatim: "hosted_par's join admits lane
rows (ik2_main.cu:19022's !g_lane); the lane's rows join the shared CPU set decision (M1's parity question settled
first)". The plan's step 3 is that S2. ref/MAP-ik2.md:150-153 (open question 4) then reserves the decision:
"M1's parity decision: ik2_cpu.cpp's rows are ref/inkling2.py's arithmetic in F32 (ik2_cpu.hpp:4), nemochonk's lane
is exact-int (moe_cpu_lane.hpp's rule). Recommendation: follow nemochonk's pattern - exact integers where the format
allows, a stated bound plus a KL check elsewhere - so the lane matches the old engine like for like (RULES 12-29).
A decision for the manager's merge."

The join is what makes the CPU-computed experts and the card-computed experts feed one answer per row, so its
correctness rests on which arithmetic the lane's rows use; the map will not let the rows join until that is chosen,
and the choice is the manager's. Making it here would be deciding the manager's open question, which the brief's
"no questions / manager-only decision -> BLOCKED.md" rule forbids.

## What I checked in the code (so the note is not taken on the map's word)

- The join's guard, src/ik2/ik2_main.cu:19021-19023:
  `one = g_host_join && g_off_dynamic && !g_lane && ik2plan::par_join_rows_per_round(...) > 0;`
  The `!g_lane` keeps the lane-parity mode out of the shared pass; admitting lane rows means dropping it.
- The lane is never initialised on the host's path: `g_lane` (a bool, ik2_main.cu:3517) is set in exactly one place,
  ik2_main.cu:15437, inside the guard `if (lw != "0" && !g_off_dynamic)` at :15436, while `g_off_dynamic` - the GPU's
  dynamic Clock-LFU expert cache (ik2_main.cu:1092, set at :13297/:13306) - is what the join requires. The two
  conditions are mutually exclusive today, so on the host g_lane is always false and the shared step runs without the
  lane. Admitting lane rows means initialising the lane under g_off_dynamic.
- That initialisation is not a one-line switch: the lane's rows are staged by off_lane_plan (fixed tiers) while the
  host's shared step runs off_cache_plan (the dynamic Clock-LFU cache), and ik2_exact.h's lane-parity sums are "other
  bits" on some backends (ik2_main.cu:15429-15430). So the cache-policy question and the arithmetic question are
  entangled, and both sit with the manager's merge.

## What unblocks it

The manager's M1 parity decision (F32 as ik2_cpu.cpp has it, vs nemochonk's exact-int rule, vs the map's
recommendation - exact where the format allows, a stated bound plus a KL check elsewhere). Once made, step 3 proceeds
as the plan words it: initialise the lane under g_off_dynamic, drop the `!g_lane` from the join, route the lane's
rows through the shared worker pool (runtime/experts worker_pool.hpp, present from ds4-tiers-145; add only what it
lacks - set_active, per-item node_of, busy-PC reserve - off for other families until measured), and retire
ik2::cpu::Pool in the same commit where nothing else needs it, with saguaro-ik2 building and running until the
switchover.

## State of the rest

Steps 1 and 2 are done and committed (2a2282eb71, 4a037c547a); serve.test_ik2_host is green (13 tests). Steps 4 and 5
depend on step 3 and are not attempted. Step 4 (the parity measurement - the lane's F32 rows against the card's rows
on the same expert, stated as numbers in a CPU test, no arithmetic changed) could be run on its own and would hand the
manager the numbers the decision rests on, if that is wanted before the decision; it is left unrun here because the
plan orders it after step 3 and this note stops the line. No GPU was used; nothing was pushed.