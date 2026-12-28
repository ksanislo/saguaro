# FIX-REPORT-ds4-give-144 — the review's fixes (DS4-ON-HOST Unit 2: experts give way)

Base: `1b44a0b826` (the reviewed HEAD). This responds to `REVIEW-RESULT.md` (VERDICT: FIX-FIRST): every FIX-FIRST
finding is fixed, the cheap nits are fixed, and the one medium finding is reported honestly with what was done in
its place. No GPU was touched: builds and tests are CPU-only (the fake driver), the GPU test is listed for the
manager below. Commits, in order:

| Commit | What |
|---|---|
| `751586136b` | finding 1's landmine: `tail_alloc`'s second call for one device releases the tail it replaces (+ the fail-before-proved test) |
| `b41fa6435d` | finding 1: Unit 2 step 4 — `keep_b` leaves out the take while it stands; `place_experts` clears it and places again |
| `d1cca006a5` | finding 2: Unit 2 step 6 — the post-`CacheFit` pinned-capacity re-check (`cache_take_fits`) books the take's pinned RAM |
| `4d717274c8` | nits 4/5/6 + state: the shared part said, the comments/citations corrected, `REPORT-ds4-give-144.md` and the design's State note catch up |

## Finding -> what I changed (or why not)

### FIX-FIRST 1 — Step 4 deferred (`keep_b` / `place_experts` retry) — CHANGED

The review's two grounds, both answered:

**The landmine first** (`751586136b`): `elastic::Pool::tail_alloc` (`src/ds4/ds4_elastic.hpp`) overwrote
`tails[di]` — `t.bytes`, `t.va`, `t.h.assign` — without unmapping/releasing the previous tail's granules or
freeing its reservation, so a second call for one device leaked. No live bug then (`tail_alloc` ran once per
device at load), exactly as the review and the old report said — but the retry re-places, and a second call is
its shape. `tail_alloc` now drops the standing tail first; `tests/ds4_elastic_pool_test.cpp` gains the
second-call books over the fake driver (the fake's live device bytes follow **down** to the new tail's 6 MiB,
not up to 10) and the refusal half (a create that fails half way leaves its granule for the next call to
release). **Fail-before proved**: with the release removed the test fails —
`FAIL: the replaced tail's granules were released, not leaked` (exit 1) — restored: 188 checks OK.

**The step itself** (`b41fa6435d`), as the design words it (`docs/design/DS4-ON-HOST.md:136-138`):

- `keep_b` (`src/ds4/ds4_model.cu:10529-10539`) leaves out `host_take_bytes` while the take stands
  (`host_take_on && o.host_state && host_take_bytes > 0`, floored at 0) — the placement gives the take's bytes
  to the experts; the tail's band below the prompt path's room is what gives.
- `place_experts` clears the take and places again where a card cannot stand it — the design's four conditions,
  all checked **before any tail is allocated**, in the single-device tail loop and the TP group loop each:
  1. the refusal is not empty (`el_take_refusal` non-empty — `:9362-9368`, group `:9459-9466`);
  2. the card does not lend (a pre-pass before the tail loops: no device with a `borrow` chunk, or no prompt
     path at all — `:9305-9319`);
  3. `cap < need + take_room` (the tail too small for the prompt path's room and the band together —
     `:9378-9384`, group `:9486-9493`);
  4. `tail_alloc` fails (single `:9405-9412`, group's all-or-none `:9529-9535`).
- `host_take_clear` (`:11577-11585`) says why on one load line, takes `host_take_on` down (`host_give` /
  `host_take` answer 0 — the review's own safe-degradation note), zeroes `el_rmax` / `elt`, and `keep_b` takes
  the bytes back. `take_redo_undo` (`:11591-11604`) drops every tail the attempt set up — the pool's granule
  tails through the new `elastic::Pool::tail_drop` (`src/ds4/ds4_elastic.hpp:333-343`, which `tail_alloc`'s
  second call also rides), the devices' expert figures following — so the re-placement runs against the free
  memory the attempt started from: nothing is allocated twice, and the borrow / vision / group-placement
  sections re-run against the same figures (the design's "nothing is allocated before that point but the
  engine's own rows, which are taken once" holds: the borrow rows and the tower's room stand across the
  re-placement, guarded by `borrow` / `vis_mode` as before). The load's call re-places at most twice
  (`take_redo` resets at `place_experts`'s top, `commit_kept` / `pagefile_hint` with it).
- The review's "a fake-driver test that forces each" condition: the four conditions live in `place_experts`,
  engine code — see finding 3 for why no CPU test can force them here. What the fake driver **can** reach, it
  now covers: the retry's foundation (`tail_alloc`'s second call, `tail_drop`, the books through both) is
  tested above, and `ds4_elastic_pool_test` stays the plan's fail-before test (its `give_out` books still fail
  without the branch's one line — re-run green here).

What step 4 removes is the review's operational limit: a card that will not lend no longer needs
`DS4_HOST_GIVE_WAY=0` — it clears the take at load, places its experts without it, and says so on one line.

### FIX-FIRST 2 — Step 6 a gap, and a `ref/RULES.md:8` breach — CHANGED

The take's pinned RAM (a granule's page plus a copy-tier slot per tail slot the band touches — the engine's load
line's "at most 2 x host_take_bytes", which the review verified) is now booked in the plan — by the third path
the review itself named and the coder's old report had flagged (`REPORT-ds4-give-144.md`'s step 6 section,
`d1cca006a5`):

- `cache_take_fits` (`app/model_host/host_plan.hpp:412-442`): the per-card take, `(slots - full) x slot_bytes`
  where the cache gives way, cut to the plan's pinned headroom — `host_pinned_capacity` past the whole K/V
  (`pinned_need`) and a pinned expert RAM store (the demand's flag; the grant itself keeps a pinned store
  within that capacity, `runtime/mem/include/saguaro/mem/planner.hpp:250`) — proportionally and in whole
  slots, the product exactly through `planner_detail::mul_div` (the tree's no-`__int128` exact `floor(a*b/m)`).
- `app/model_host/host_main.cpp:1046-1064`: the `cache_take_bytes` fill runs the take through it before the
  engine sees it, one line saying the cut when it binds. The take that reaches the engine therefore books the
  take's pinned RAM in the plan **by construction**; 0 where the headroom cannot hold any of it — the engine's
  take does not stand (`el_open`'s `host_take_bytes > 0` gate) and the give-way is the plan's cache alone, the
  same safe degradation step 4's retry lands on.
- `expert_ram_test` gains the step-6 checks over a made-up DS4 row whose cache gives way between the load and
  the full context: the take stands whole with the headroom; is cut to the headroom's half in whole slots when
  a TTM-style limit binds (2 x the cut fits); and is 0 with no headroom. 169 checks, 0 failed. **Fail-before
  proved**: with the re-check stubbed out (the take passing through uncut — the pre-fix behaviour) 4 checks
  fail; restored, green.
- Why the re-check and not the design's two wordings: booking `2 x host_take_bytes` in `host_bytes` is
  circular as the design words it — the review verified the chain (`card_demand` consumes `host_bytes` into
  `overhead_host_bytes`; `cache_fit` produces the slots `host_take_bytes` derives from) — and a fixed-point
  re-plan would move every plan figure for one buffer. The page-drop ("where the copy tier has the expert")
  the review found implementable would touch the engine's byte-restore (`el_give_back_solo` / `el_stash_at`)
  and `DS4_CHECK_ELASTIC`'s comparison for no booking the re-check does not give; the review endorsed either
  option, and the re-check is the one that leaves the engine's verified byte paths untouched.
- Switch: the re-check's only behavioural path is `cache_take_bytes`, which the review's feature-OFF check
  found "read only in `ds4_runtime.cpp:124-125` and inert without the switch" — so the cut rides
  `DS4_HOST_GIVE_WAY` transitively; with the switch off nothing a run does changes.

### MEDIUM 3 — no test exercises the engine-level host-mode paths — NOT CHANGED (reason; what was done instead)

The review is right that steps 2/3/4/5's engine wiring (`el_open`'s host mode, `el_fill`'s host branch,
`host_give` / `host_take`, the `rc_slot` / `rc_out` branches, the `give_way` / `take_back` wiring, and now the
step-4 retry) is reached by no test, and right that the family's suite runs with the switch off. It is not
closable in this pass, and the reason is a missing build path, not a missing decision:

- The instrument the review names — `gpu_fake`, `FlakyBackend`, the fake-card loads — reaches the **pool**
  (`ds4_elastic.hpp` over the fake's VMM surface) and the **header arithmetic** (`ds4_elastic_group.hpp`,
  `ds4_borrow.hpp`, `ds4_broker.hpp`, `host_plan.hpp`). It does not reach `src/ds4/ds4_model.cu`: the engine is
  built only by the CUDA/HIP targets (`CMakeLists.txt:1616-1624`, under `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP`),
  it carries kernel launches, per-arch PTX/WMMMA kernels and cuBLAS calls, and the fake's compat shim
  (`src/gpu/fake/compat`) forwards the runtime's memory names only — no cuBLAS, no kernel execution. A CPU
  build of the engine would be a new target stubbing the kernel library and cuBLAS over the fake: unit-scale
  work of its own, well outside a review-fix pass, and one the manager should shape (it would serve every
  future engine-level test, not just this one).
- What was done instead: the retry's foundation is fake-driver tested (finding 1 above — `tail_alloc`'s second
  call, `tail_drop`, the books); the four retry conditions and the re-placement mechanics are compile-verified
  (CUDA `maya-ds4` clean; HIP `-fsyntax-only` clean at gfx1201) and the feature-OFF property the review
  verified still holds (every new path stands behind `host_take_on`, set only in `el_open` under the switch —
  grep-confirmed here); the step-6 re-check **is** tested (finding 2). The known-gaps list in
  `REPORT-ds4-give-144.md` carries the gap for the manager.

### NIT 4 — the report does not say whether a shared part could do a step — CHANGED

`REPORT-ds4-give-144.md` gains the saying (its "Shared parts" section): none of the six steps applies — they
move the card's VMM granules through the driver (the QFN precedent's own expert-cache path,
`models/qfn/qfn_expert_host.cpp:219-225`), while `runtime/experts`' Residency / RamStore manage the expert RAM
tier and no step moves RAM-tier bytes; step 6's copy tier is the engine's own (`ElTake::ram`), not the host's
RamStore. The shared part the steps **do** ride is the host's `give_way` / `take_back` contract
(`include/saguaro/model/model.hpp:657-666`) — step 5 uses it, as the report said.

### NIT 5 — a comment describes code that is not there — CHANGED (by the implementation)

`src/ds4/ds4_model.cu:11564` and `:11570` say "place_experts clears it where a tail cannot give" — before this
pass nothing cleared `host_take_on`; now `place_experts` does (`host_take_clear`, from the four conditions).
The comment describes the branch as it stands; no edit needed, verified here.

### NIT 6 — two stale citations in the report — CHANGED

`REPORT-ds4-give-144.md`: the "starve the chats" warning citation `DS4-ON-HOST.md:113` -> `:123` (the State
note's own update moved it again), and the `tokens` loop `ds4_model.cu:2138` -> `:2137`. The fix pass's line
shifts in `ds4_model.cu` / `host_plan.hpp` / `DS4-ON-HOST.md` moved every other citation the report carries;
all were re-pointed in the same commit (the full list is in that commit's message).

## Verification (no GPU — builds and CPU tests only)

- **CUDA build** (`scratch/build-cuda`, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 75,
  `MAYA_NATIVE_EXPERTS=OFF`, `MAYA_BUILD_TESTS=OFF`, `nice -n 10 -j 6`): the changed targets `maya-ds4`
  (output `saguaro-ds4`; covers `src/ds4/ds4_model.cu`, `src/ds4/ds4_elastic.hpp`) and `saguaro_host` (covers
  `app/model_host/host_main.cpp`, `app/model_host/host_plan.hpp`) — clean, no new warnings.
- **HIP** (`-fsyntax-only` through the one-time configure's `scratch/hip-syntax/configure/compile_commands.json`,
  gfx1201, **not** the 668-file sweep — the integration runs that once; script `scratch/hip_fixpass_check.py`):
  the branch's changed translation units — `src/ds4/ds4_model.cu` OK, `models/ds4/ds4_runtime.cpp` OK (unchanged
  by the fix pass, checked again), `app/model_host/host_main.cpp` OK. No HIP part, stated:
  `tests/ds4_elastic_pool_test.cpp` and `app/model_host/tests/expert_ram_test.cpp` (CPU, fake driver; absent from
  the HIP configure); the changed headers (`ds4_elastic.hpp`, `host_plan.hpp`) ride along in the TUs above.
- **CPU tests** (`scratch/build-cpu`, `-DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF`), the family's set the
  report names, each run alone: `ds4_elastic_pool_test` 188 checks OK · `ds4_elastic_group_test` ok ·
  `ds4_broker_test` 47 OK · `ds4_pack_test` 1482 / 0 failed · `ds4_spec_test` ok · `ds4_mem_route_test` ok ·
  `expert_ram_test` 169 / 0 failed · `host_loop_test` OK.
- **Fail-before proofs** (the plan's requirement, for both new checks): the `tail_alloc` release removed ->
  `FAIL: the replaced tail's granules were released, not leaked` (exit 1); the step-6 re-check stubbed out ->
  4 FAILs in `expert_ram_test` (the cut checks). Both restored, trees clean, re-run green.

## The GPU runs for the manager (none was made here — no card, by the plan's and the harness's own rule)

The card test the design and the report name (`docs/design/DS4-ON-HOST.md:145-147`;
`REPORT-ds4-give-144.md`), unrun here — on a 16 GB card with the DS4 pack:

```
DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 \
  saguaro-model --pack <ds4-pack.gguf> --family ds4 --parallel 2 --serve
```

Grow one chat past the load's state (the experts give way), end it, let the host go idle (the experts come
back), repeat three times. Pass: "every byte as given" (no `DS4_CHECK_ELASTIC` mismatch), no "PAST THE PLAN"
(`app/model_host/host_plan.hpp:834`), free VRAM back at its first figure after each idle, answers like the
switch-off run's; then short chats with the switch on against off. The review noted the run is only meaningful
once findings 1-2 close — they are closed now: a card that will not lend clears the take at load (one line says
why) instead of needing `DS4_HOST_GIVE_WAY=0`, and the plan books the take's pinned RAM by construction.

Also for the manager, from finding 3: an engine-level host-mode test (load with `host_state` +
`host_take_bytes` + `DS4_HOST_GIVE_WAY=1` over a fake or a card, then `host_give` / `host_take` and the books,
and the step-4 retry's four conditions forced) needs a CPU build path for `src/ds4/ds4_model.cu` the tree does
not have — worth its own unit, serving every future engine-level test.