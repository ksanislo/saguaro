# REPORT-ik2-drive-144 - the experts read from the drive, and their RAM given back (unit after ik2-give-144)

Branch `saguaro/q1-ik2-drive-144`, base 93e6c5bedb. Switch `SAGUARO_IK2_HOST_DRIVE`, OFF until
measured (ref/RULES.md): with it OFF everything is as before this unit and no new log line; with it
ON one line at the load says so (src/ik2/ik2_main.cu:12998). The old program (saguaro-ik2) is
unchanged and stays the default - every engine change is behind the switch or the
`SAGUARO_IK2_HOSTED` guard, and the standalone build never sets the switch (the env read is inside
the HOSTED guard).

This unit does ik2-give-144's item 8 first half - the experts' RAM give-back - together with the
drive re-read that makes it safe (the manager's binding decision 68235d0e80). The ground problem
(REPORT-ik2-give-144.md, Not done): the engine's GPU fetch read the experts' RAM through
driver-registered pointers (`g_offs.host[l]`), so `RamStore::give_way`'s discard (addresses stay
reserved, reads come back zero) would have been silently wrong. With the switch ON the cache path
serves every expert through the host and **no page of the store is registered**, so no page a
give-way may return is ever read by the card nor by a copy in flight when it goes back.

## Done (the plan's 4 steps; the code in one self-verifying commit, the tests see Commits)

1. **A miss goes through the host.** `HostExperts::miss` (models/ik2/ik2_experts.cpp:148) answers a
   standing copy by its place (`table()`, ik2_experts.cpp:185 `build_table`) and a gone one by
   reading the pack file into a FileTier staging slot (`TieredSource::acquire`, source.cpp:80 - the
   same `begin`/`wait_some` NemoChonk's `put` uses, nc_experts.cpp:185). The engine's `copy_in`
   drive branch (ik2_main.cu:2057) copies a standing expert from the table and a gone one through
   `miss()` first - waiting the previous gone copy's event (`g_drive_ev`), so its staging slot has
   landed - then one `cudaMemcpyAsync`. The drive's load branch (ik2_main.cu:13790) takes the
   family's `DriveSource` (table, miss, give) and registers no page; the drive switch
   (ik2_main.cu:12997) forces the cache path (`g_off_want = false`) on the hosted single card.
2. **RAM given back and taken again.** `Ik2Model::give_ram` (ik2_model.cpp:165) ->
   `ik2::host::give_ram` -> a `HostedCall Kind::kGiveRam` on the engine's thread
   (`hosted_give_ram`, ik2_main.cu:18294, no step under way: a copy in flight has landed) ->
   `HostExperts::give_ram` (ik2_experts.cpp:163) -> `RamStore::give_way` (ram_store.cpp:248),
   coldest first; an expert a reader holds is never given - the fence waits, and
   `RamRefill::giving()` goes first as `NcExperts::give_ram` does (nc_experts.cpp:870). At a step's
   quiet point `run()` reads what went back in again (`experts_.quiet`, ik2_model.cpp:93 ->
   `RamRefill`, ik2_experts.cpp:178, as QFN's repin does, qfn_expert_host.cpp:191/:249). `table()`
   is rebuilt after every give and take-back, so a given expert's place reads null, never a
   discarded page - the one hazard the references avoid with a per-expert table.
3. **A load whose experts do not fit the RAM starts with the rest from the drive, and the plan books
   what is really held.** `ram_for_experts` refuses neither a short grant nor `fits` with the switch
   on (ik2_model.cpp:191); `HostExperts::open`'s drive branch takes what the RAM and the plan's
   grant hold (no refusal, no whole-store requirement, ik2_experts.cpp:83/:104). The plan books the
   staging beside the store: `expert_ram_must = !host_drive()` and `expert_file_bytes =
   drive_cache_bytes` (ik2_spec.hpp:305-306), as NemoChonk books its read cache (nc_spec.hpp:208).
   The host books what really stands through the existing `expert_ram_held` / `expert_cache_held`
   (ik2_model.cpp:181-182) and the give-way table's `expert_ram_tier` source (host_main.cpp:1166).
4. **A read error from the drive ends the answer with a clear error, never with wrong numbers.** A
   failed `miss()` is recorded (`g_drive_err`, ik2_main.cu:2070) and ends the call in `hosted_row` /
   `hosted_par` (ik2_main.cu:18383, :18388); a load's resident copy that fails is fatal
   (ik2_main.cu:15305). The copy is never issued for a failed read.

**How the families do it (quoted, per the plan).** QFN: the miss path and `give_ram`
(qfn_expert_host.cpp:219-240), `trim_ram` giving the card-held copies back (:177-195), the repin
thread reading what went back in again (:191) at the serve loop's quiet (:249). NemoChonk:
`NcExperts::put`'s `tier_->acquire` (nc_experts.cpp:185-193) and `give_ram`'s
`ram_refill_->giving()` + `tier_->give_way` (nc_experts.cpp:870-877). ik2's miss / give / refill are
the same shape over the shared parts.

**Shared parts used instead of new ones:** `RamStore::give_way` / `take_back` / the reader fence
(ram_store.cpp:248), `FileTier`'s staging, `TieredSource::acquire` (source.cpp:80), `RamRefill`
(ram_refill.hpp), and the host's give-way wiring (`Model::give_ram`, host_main.cpp:1106/:1166) and
booking (`family_holds`, host_main.cpp:1061; the report line, :1257). No new store, no new plan
field beyond the existing `expert_file_bytes`.

## Not done (honest)

- **No card run** (no card here, by the rules). The drive's miss path, the give / take-back cost,
  the refill pace and the throughput are unmeasured; the commands below are what a card run must
  show.
- **The cache path is the price.** Drive mode forces the cache path on the hosted single card (the
  offload path's GPU fetch reads registered memory and cannot serve a page that may be given away),
  and every expert copy - standing or gone - is then issued by the host (`cudaMemcpyAsync`), not
  fetched by the GPU. That is slower per token than the offload path (the T4 figures in
  ik2_main.cu:13018's comment: dynamic 43, cache 33) - the trade for safe RAM give-back and for a
  model larger than the RAM. Not measured on a card.
- **Refill is best-effort.** An expert a give-way took and `RamRefill` has not read back yet is
  served from the drive (`miss`) until the refill catches up - correct, but a drive read where a RAM
  hit would be. The quiet point starts the refill; the pace is `RamRefill`'s (QFN's).
- The switch is inert on a pair or `--tp` (the hosted single-card load only); a NOTE line at the
  load says so (ik2_main.cu:13004), as ik2-give's is there.
- `ik2_card_test --ram-grant` (66888bf802) was compiled, not run (no card).

## Memory booked in the plan

- **The drive's staging** (FileTier read cache): `drive_slots()` slots (8 by default,
  `SAGUARO_IK2_DRIVE_SLOTS`) x the largest expert in whole pages - `drive_cache_bytes`
  (ik2_spec.hpp:50), booked as `Placement::expert_file_bytes` (ik2_spec.hpp:306), which the planner
  takes from host capacity like an overhead (planner.hpp:390). For the synthetic model it is 8 x
  16384 B; for a real pack it is 8 x round_up(expert_max, 4096).
- **The RAM store**: what the RAM and the plan's grant hold (`Placement::expert_ram_bytes`, the
  existing figure; the grant bounds it, ik2_experts.cpp:104). The host books what really stands
  through `expert_ram_held` (family_holds, host_main.cpp:1061).
- **No new card memory**: the cache path uses the existing expert cache (the EC pools / VRAM tier);
  nothing new is mapped on the card.

## Tests run and their results

CPU only (no GPU was touched - no CUDA/HIP binary ran, no engine, no nvidia-smi):

- `ik2_host_test` (the family over the synthetic GGUF; scratch/build-cpu): **149 checks, 0 failed** -
  the 31 new ones are `check_drive`: the plan's booking with the switch on and off (a smaller grant
  is a plan, the staging is booked, and with it off the whole store is required and nothing is booked
  for the drive); give RAM away then use a given expert (the bytes that arrive are the file's, and
  the page that went back reads zero, so the answer came from the re-read); a give while a copy runs
  (the held expert is not given - the copy still reads the file's bytes - and goes with the next give
  once the reader is gone); a take-back; a partial store (a grant under everything: some stand, some
  stay on the drive, a gone one reads the file's bytes, the staging is booked); a failing drive read
  (the pack file ends under the store: the miss ends with the error).
- **Fail-before shown**: taking the drive re-read out of `HostExperts::miss` (answering from the
  store's `find` alone) fails **7** checks - among them "a given expert read again is the file's"
  and "a gone expert read from the drive is the file's"; with the re-read every check passes
  (scratch, reverted).
- `ik2_store_test` **25/0**, `ik2_hosted_call_test` **15/0** (the CallGate the new call kind rides),
  `ik2_plan_test` **ok** (the arithmetic; built from the CUDA build).
- `check_drive` drives the family's API directly (`HostExperts::open(..., drive, budget)`), so it is
  independent of the engine's switch. With the engine's switch OFF (the default) the engine path and
  its log lines are the base's - no new line - and `ik2::host::give_ram` / `Model::give_ram` answer
  the base's silent 0 (the guard reads are inside `SAGUARO_IK2_HOSTED`, and `drive_` is false).

**CUDA** (scratch/build-cuda: nvcc /usr/local/cuda-13.1/bin/nvcc, sm_75, CUDAToolkit_ROOT=
/usr/local/cuda-13.1, MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257, plus -DMAYA_ENABLE_CUDA=
ON -DSAGUARO_HOST_IK2=ON -DMAYA_BUILD_TESTS=ON; only the touched targets, -j 6): `ik2_engine`,
`ik2_model`, `saguaro-ik2`, `ik2_card_test`, `ik2_plan_test` - **all built, no error**
(scratch/build_cuda3.log). `ik2_engine` is the HOSTED library the family links, so the hosted code
compiled; `saguaro-ik2` is the standalone shape, so the switch-off path compiled too.

**HIP** (scratch/hip-syntax: tools/hip_syntax_check.py's own configure, rocm-7.1-syntax +
llama.cpp-3cf03257, gfx1201; the configure wrote 737 database entries and its 668-file sweep was
stopped as directed - scratch/hip_check.py configures once and runs -fsyntax-only over only this
unit's changed files' entries, with the entry's own flags): `src/ik2/ik2_main.cu` (standalone)
**OK**; the same entry with `-DSAGUARO_IK2_HOSTED=1` (ik2_engine's shape, which the database has no
entry of its own - that is what covers the drive's engine code) **OK**; `models/ik2/ik2_model.cpp`
**OK** (through it: ik2_model.hpp, ik2_host.hpp, ik2_spec.hpp); `models/ik2/ik2_experts.cpp` **OK**
(through it: ik2_experts.hpp, ram_refill.hpp, tiered_source.hpp). The changed headers have no
entries of their own and are checked through those TUs. **No HIP part**: `ik2_card_test.cpp`
(CUDA-only), `ik2_host_test.cpp`, `ik2_hosted_call_test.cpp` (CPU tests, no database entries).

## GPU tests left to the manager (I ran none - no card)

One T4 first. The drive's miss path needs experts the store's RAM does not hold: a grant under the
experts' total (`ik2_card_test --ram-grant`) or a pack larger than the granted RAM (the host run).

```
# the switch-off reference run
saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 --parallel 2 \
    --max-context 65536 --cells 2048 --serve
# the drive on: what the granted RAM does not hold is read from the pack file
SAGUARO_IK2_HOST_DRIVE=1 saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 \
    --parallel 2 --max-context 65536 --cells 2048 --serve
```

Pass: the answers of the switch-off run, no refusal. Watch for the load line ("SAGUARO_IK2_HOST_DRIVE
is on: ..."), the family's note ("N of M experts stay on the drive, read through the host"), and a
`[host] ... expert RAM tier` give under `SAGUARO_HOST_GIVEWAY_TABLE=1` when the host needs RAM.

The family's own card check (greedy tokens, the answers printed for comparison), the drive forced by
a grant under the total:

```
SAGUARO_IK2_HOST_DRIVE=1 ik2_card_test --pack <ik2-IQ3_XXS.gguf> --tokens @ids.txt --gen 64 \
    --max-context 8192 --slots <N below n_layer*E> --ram-grant <M MiB below the experts' total>
```

Pass: the `generated:` line equals the switch-off run's, and the load names how many experts stayed
on the drive. For the RAM give-back, add `SAGUARO_HOST_GIVEWAY_TABLE=1` to the host run and grow a
chat under RAM pressure: the `expert_ram_tier` source gives, the drive serves the given experts (the
answers hold), and the quiet points read them back in again.

## Known gaps

1. Not measured on a card: everything under "GPU tests left to the manager".
2. The cache path's per-token cost is the trade for the drive (Not done); a card run should weigh it
   against the offload path's speed on a model that fits the RAM (where the drive is not needed).
3. `RamRefill`'s pace is QFN's (a 4 GiB round every 10 s, never sooner after a give); a burst of
   gives is served from the drive until the refill catches up - correct, slower.
4. The staging is `drive_slots()` whole slots of the largest expert (8 by default); a layer whose
   gone experts are read faster than the staging turns over waits on `FileTier`'s cache - the slots
   are tunable (`SAGUARO_IK2_DRIVE_SLOTS`) and booked (expert_file_bytes).
5. `ik2_card_test --ram-grant` is compiled, not run (no card).

## Open questions

- Whether the drive should also serve the offload path's GPU fetch (so a model that fits the RAM
  keeps the offload path's speed) - that needs the fetch to re-stage a given expert through the host
  per visit, which the offload path's plan-then-copy pipeline does not have today; the cache path is
  the honest port for now.
- Whether the host's `--cells` should reach the family so the grant is exact under a non-default
  cells - the give-way covers the gap, as in ik2-give-144.

## Commits

3b94fd50d1 the drive port (steps 1-4: the family's miss / give / take-back / refill and table, the
engine's drive source and copy_in branch, the booking, the error propagation, and the family tests);
66888bf802 ik2_card_test --ram-grant (test only); 7ad3f6b85b the plan's booking test (step 3). The
four steps are one coherent port and are entangled across the same files - every code file spans
several steps - so the code lands as one self-verifying change (it compiles, and the whole suite
passes at it) rather than as commits that would not build alone; the two test-only follow-ups are
separate.