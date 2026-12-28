# REPORT-ds4-give-144 — DS4-ON-HOST Unit 2: experts give way

**Branch** `saguaro/q1-ds4-give-144` · **Plan** `PLAN-ds4-give-144.md` · **Design** `docs/design/DS4-ON-HOST.md` Unit 2

Unit 2 lets the DS4 engine hand the expert tail's VRAM back to the driver while the conversations are short, and take it
back when they grow. Switch `DS4_HOST_GIVE_WAY=1` (off by default); everything is inert without it **and** a non-zero
take, so no existing DS4 run changes and the old program `saguaro-ds4` stays the default, untouched. All six numbered
steps are in: the review (`REVIEW-RESULT.md`, VERDICT: FIX-FIRST) found step 4 deferred and step 6 a gap, and the fix
pass built both (`FIX-REPORT.md` — finding → what changed). No card was
available: everything is compiled and run on the CPU / fake driver, and the card test is handed to the manager with its
exact commands. Nobody was asked anything — each open question is decided here with the reason.

## Commits

| Step | Commit | What |
|---|---|---|
| 1 | `a779ba7935` | `elastic::Pool::give_out` / `refill` + `out[di]` in the books; `ds4_elastic_pool_test` |
| 2 | `f28c86a8be` | `el_take_solo` / `el_give_back_solo` take a GGUF layer's recent slots; refusal dropped under the take |
| 3 | `e93642ff18` | `Options::host_take_bytes`, host-mode `el_open` / `el_fill`, `ModelConfig::cache_take_bytes` plumbing |
| 4 | `b41fa6435d` | **fix pass** — `keep_b` leaves out the take while it stands; `place_experts` clears it and places again (the review's finding 1) |
| 5 | `74df90b309` | `Model::host_give` / `host_take`; `Ds4Model::give_way` / `take_back` wired |
| 6 | `d1cca006a5` | **fix pass** — the post-`CacheFit` pinned-capacity re-check (`cache_take_fits`) books the take's pinned RAM (the review's finding 2) |

The fix pass also carries `751586136b` (the `tail_alloc` second-call leak the retry must defuse, with its
fail-before proof) and the docs/state commit; `FIX-REPORT.md` maps every review finding to what changed.

## Done

### Step 1 — the pool gives granules to the driver and makes them again (`a779ba7935`)
`src/ds4/ds4_elastic.hpp`:
- `std::vector<size_t> out` (`:66`) counts the granules the driver holds, per device.
- `give_out(di, n)` (`:149-158`): releases up to `n` idle granules to the driver (`be->vmm_release`), `out[di] += k`.
- `refill(di, n)` (`:163-175`): makes the given ones again, at most `out[di]`; a failed `vmm_create` stops the rest (the
  handles made stand in the free list, as `fill`'s refusal leaves its own).
- `audit()` and `held_dev()` include `out[di]` (`:290`), so a granule is in one place only — the free list, a
  conversation's buffer, or the driver's hands. `refill` does **not** bump `made` (the audit identity
  `idle + held + out == made + taken_in` holds); `held_dev(di)` includes `out[di]`.

`tests/ds4_elastic_pool_test.cpp`: the give_out / refill books (`:363-391`), a create that fails half way through a
refill (`:393-409`, `fail_create = 7`), and the host's cycle through a tail (`:424-429`). 167 checks OK.

### Step 2 — a GGUF layer's recent slots take, and return empty (`f28c86a8be`)
`src/ds4/ds4_model.cu`:
- `el_take_refusal` drops the recent-slots refusal only while `host_take_on` stands (`:11668`).
- `el_take_solo`'s `rc_slot` (`:12000`): a recent slot's expert is the cache's copy of a CPU-lane expert, so the take
  clears `rc_exp` / `rc_fill` / `rc_land` as the EXL3 branch does — no RAM slot (`el_to_ram` skipped, `rs = -1`), no
  file readahead (`os::advise` skipped), and `l.host` left as it was.
- `el_give_back_solo`'s `rc_out` (`:12238`): the slot returns empty — its table entry stays out, `n_vram` follows the
  take's count, `el_slot_given` keeps fills out while it is gone.

### Step 3 — the pool stands under `host_state` for the host's take (`e93642ff18`)
`src/ds4/ds4_model.cu`:
- `el_open` makes the pool when the host asked for take room (`o.host_take_bytes > 0`) under `DS4_HOST_GIVE_WAY`
  (`:2101`), with **no** conversation buffers — every sequence's `tokens` set to the context (`:2137`), so `seq_backed`
  / `el_cover` / `seq_reserve` stay no-ops and the engine grows nothing of its own — and sets `host_take_on`.
- The load's own scratch K/V keeps its plain allocation: the `srcs` loop's `el_open()` check and the no-card-can-lend
  fallback (which would double-`dalloc` the plain `srcs`) both stand aside under `host_state`.
- `el_fill` makes no granules and sets `el_rmax` to the take room plus two granules (`:12506-12519`); one load line,
  said once (`el_take_line`, `:11605` — `el_fill` runs twice at load: `alloc_seqs`'s, then the re-settle's), states the
  bytes that can move and the pinned RAM the take can hold.
- `Options::host_take_bytes` (`src/ds4/ds4_model.hpp:97`); `ModelConfig::cache_take_bytes`
  (`include/saguaro/model/model.hpp:708`); `app/model_host/host_main.cpp:1041-1045` fills it
  `(cache.slots[i] - cache.full[i]) x cache.slot_bytes[i]`; `models/ds4/ds4_runtime.cpp:125` passes it to the engine.

### Step 5 — `Model::host_give` / `host_take`, wired into `give_way` / `take_back` (`74df90b309`)
`src/ds4/ds4_model.cu` (Impl, `:12450-12469`):
- `host_give(di, bytes)`: `el_take_n` takes the tail's granules into the pool (their bytes stashed, the experts fall to
  the CPU lane) and `give_out` hands the granules to the driver — the driver's memory stands for the host's own
  conversation regions; returns the bytes given (whole granules).
- `host_take(di, bytes)`: `refill` makes the given granules again, `el_give_back_n` gives bytes of them back to the
  tail (bytes restored from the stash, the experts back in VRAM), and `give_out` returns what was not used; returns the
  bytes taken.
- Both `cudaGetDevice` / `cudaSetDevice` (save and restore the current device) and answer 0 where the take does not
  stand (no pool, or the switch off).

`models/ds4/ds4_runtime.cpp:226-246`: `give_way` asks `CacheRoom` first — the room the plan left the conversations free
from the load, no expert moving — then `engine.host_give(0, ...)` for whatever that could not cover; `take_back` goes
the other way round. Both answer the first card only (`dev != engine_dev()` → 0); unit 5 covers several.

## Steps 4 and 6 — built in the fix pass (the review's findings 1 and 2)

The review (`REVIEW-RESULT.md`) held the branch FIX-FIRST on plan conformance: the plan binds the design's six
Unit-2 steps, and step 4 was deferred and step 6 a gap. Both are now built — `FIX-REPORT.md` maps every finding to
what changed; in short:

### Step 4 — `keep_b` / `place_experts` retry (`b41fa6435d`, after `751586136b`)
`keep_b` leaves out `host_take_bytes` while the take stands, and `place_experts` clears the take and places again
where a card cannot stand it — the design's four conditions, all checked before any tail is allocated: a non-empty
refusal, a card that lends no tail, `cap < need + take_room`, or a failed `tail_alloc` (the single-device loop and
the TP group loop each). `host_take_clear` says why on one line; `take_redo_undo` drops every tail the attempt set
up — through the pool's new `tail_drop`, which `tail_alloc`'s second call for one device also rides, after
`751586136b` fixed the second-call leak the review flagged as the retry's landmine (the design's own
warning — *"Experts placed into room that then can not be given back would starve the chats"*,
`docs/design/DS4-ON-HOST.md:123` — is exactly what the retry prevents: the re-placement runs with the take back in
the keep). The load's call re-places at most twice. The review's middle finding (no test exercises the engine-level
host-mode paths) is not closable here: the DS4 engine (`src/ds4/ds4_model.cu`, kernels and cuBLAS included) has no
CPU build path in the tree — the fake driver covers the pool and the header arithmetic, not the engine — so the
retry is verified by the CUDA + HIP builds and the pool-level books, and an engine-level harness is left to the
manager (see `FIX-REPORT.md`).

### Step 6 — the take's pinned RAM booked by a post-`CacheFit` re-check (`d1cca006a5`)
Booking `2 x host_take_bytes` in `host_bytes` is circular as the design words it (`host_take_bytes` derives from
`cache_fit`, which runs after `card_demand` consumes `host_bytes`), and dropping the granule page where the copy
tier has the expert would touch the engine's byte-restore and `DS4_CHECK_ELASTIC` paths. The review named a third
path — a post-`CacheFit` pinned-capacity re-check — and it is what landed: `cache_take_fits`
(`app/model_host/host_plan.hpp`) cuts the per-card take to the plan's pinned headroom (`host_pinned_capacity` past
the whole K/V and a pinned expert RAM store), proportionally and in whole slots, and `host_main.cpp` runs the take
through it before the engine sees it. The take that reaches the engine books the take's pinned RAM in the plan by
construction (`ref/RULES.md:8`); 0 where the headroom cannot hold any of it — the engine's take does not stand and
the give-way is the plan's cache alone, the same safe degradation step 4's retry lands on.

### Shared parts — could one do a step? (the review's nit 4, `PLAN:4`'s "use it and say so")
No — none of the six steps applies. They move the card's VMM granules through the driver (the QFN precedent's own
expert-cache path, `models/qfn/qfn_expert_host.cpp:219-225`), while `runtime/experts`' Residency / RamStore manage
the expert RAM tier and no step moves RAM-tier bytes; step 6's copy tier is the engine's own (`ElTake::ram`,
`src/ds4/ds4_model.cu`), not the host's RamStore. The host's `give_way` / `take_back` contract
(`include/saguaro/model/model.hpp:657-666`) is the shared part the steps ride, and they use it (step 5).

## Proof of failure

The plan requires a test that fails without the change. `ds4_elastic_pool_test`'s give_out books
(`tests/ds4_elastic_pool_test.cpp:371-372`):

```cpp
check(pool.give_out(0, 2) == 2, "give_out releases 2 to the driver");
check(pool.out[0] == 2 && pool.idle[0].size() == 2 && pool.made[0] == 4, "the books follow: 2 with the driver");
```

With `out[(size_t) di] += k;` commented out in `give_out` (`src/ds4/ds4_elastic.hpp:156`), `give_out` still returns 2
(the first check passes) but `out[0]` stays 0, so the second check fails:

```
FAIL: the books follow: 2 with the driver        (exit 1)
```

Restored: `167 checks OK`, tree clean. The books — and therefore `audit` / `held_dev` — follow the driver's count only
through that one line.

## Verification (no card)

- **CUDA build** (`scratch/build-cuda`, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `-DCMAKE_CUDA_ARCHITECTURES=75`, `-DMAYA_NATIVE_EXPERTS=OFF`, `-DMAYA_BUILD_TESTS=OFF`): `maya-ds4` and `saguaro-ds4`
  clean at every step; `saguaro_host` clean (only the pre-existing `engine_server.cpp:52` unused-function warning).
- **HIP syntax check** (`tools/hip_syntax_check.py`, `--rocm /data/llm/toolchains/rocm-7.1-syntax`,
  `--ggml /data/llm/toolchains/llama.cpp-3cf03257`, `--arch gfx1201`): configured once (737 entries), then
  `-fsyntax-only` on the branch's changed translation units only — **not** the full sweep:
  - `src/ds4/ds4_model.cu` — OK (it includes `ds4_elastic.hpp`, `ds4_model.hpp`, `saguaro/model/model.hpp`)
  - `models/ds4/ds4_runtime.cpp` — OK
  - `app/model_host/host_main.cpp` — OK
  - No HIP part, stated: `tests/ds4_elastic_pool_test.cpp` (CPU, fake driver; not in the HIP configure). The headers
    ride along in the TU that includes them.
- **CPU tests** (`scratch/build-cpu`, `-DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF`), each run alone:
  `ds4_elastic_pool_test` 167 OK · `ds4_elastic_group_test` ok · `ds4_broker_test` 47 OK · `ds4_pack_test` 1482 / 0
  failed · `ds4_spec_test` ok · `ds4_mem_route_test` ok · `expert_ram_test` 157 / 0 failed · `host_loop_test` ok.

**Fix pass** (the review's findings 1 and 2; `FIX-REPORT.md`), re-run against the fixes:

- **CUDA build**: `maya-ds4` (covers `ds4_model.cu`, `ds4_elastic.hpp`) and `saguaro_host` (covers `host_main.cpp`,
  `host_plan.hpp`) clean at the nvcc 13.1 configure, 6 jobs.
- **HIP syntax check**: `-fsyntax-only` on the fix pass's changed translation units — `src/ds4/ds4_model.cu` and
  `app/model_host/host_main.cpp` — through the one-time configure's `compile_commands.json`, at gfx1201. No HIP part,
  stated: `tests/ds4_elastic_pool_test.cpp` and `app/model_host/tests/expert_ram_test.cpp` (CPU; not in the HIP
  configure); the changed headers ride along in the two TUs above.
- **CPU tests**, each run alone: `ds4_elastic_pool_test` 188 OK (the `tail_alloc` second-call and `tail_drop` books) ·
  `expert_ram_test` 169 / 0 failed (the step-6 cut checks) · the family's rest green as above. Both new checks fail
  without their fix, proved by removing it and restoring (`FIX-REPORT.md`).

## Card memory booked in the plan

The take room is `(cache slots at the load − slots at the full context) x slot bytes`, per card, computed by `cache_fit`
and carried as `ModelConfig::cache_take_bytes` (`app/model_host/host_main.cpp:1041-1045`), then `Options::
host_take_bytes` (`models/ds4/ds4_runtime.cpp:125`). `el_open` makes the pool for it with no conversation buffers and
`el_fill` sets `el_rmax` to `host_take_bytes + 2 granules` (`src/ds4/ds4_model.cu:12506-12519`); the engine's load line
states the bytes that can move and the pinned RAM the take can hold. The plan-side `2 x host_take_bytes` booking is the
post-`CacheFit` re-check above: `cache_take_fits` (`app/model_host/host_plan.hpp`) cuts the take to the plan's pinned
headroom before the engine sees it, so the plan books the take's pinned RAM by construction.

## Card test (for the manager — none was run here)

On a 16 GB card, with the DS4 pack:

```
DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 \
  saguaro-model --pack <ds4-pack.gguf> --family ds4 --parallel 2 --serve
```

`--parallel 2` is the two chats (the host's default). `DS4_CHECK_ELASTIC=1` compares the bytes of every granule and RAM
copy as they are given and taken (`src/ds4/ds4_model.cu:11701`). Procedure (`docs/design/DS4-ON-HOST.md:145-147`): grow
one chat past the load's state (the experts give way), end it, let the host go idle (the experts come back), repeat
three times.

Pass:
- "every byte as given" — no `DS4_CHECK_ELASTIC` mismatch.
- No "PAST THE PLAN" (`app/model_host/host_plan.hpp:834`).
- Free VRAM back at its first figure after each idle.
- Answers like the switch-off run's.

Then speed: short chats with the switch on against off.

## Known gaps

- **No test exercises the engine-level host-mode paths** (the review's middle finding): the DS4 engine
  (`src/ds4/ds4_model.cu`, kernels and cuBLAS included) has no CPU build path in the tree — the fake driver covers
  the pool and the header arithmetic, not the engine — so steps 2/3/4/5's engine wiring stays dark under the
  switch-off suite and the retry is verified by the CUDA + HIP builds and the pool-level books. An engine-level
  host-mode harness (load with `host_state` + `host_take_bytes` + `DS4_HOST_GIVE_WAY=1` over the fake driver, then
  `host_give` / `host_take` and the books) needs a CPU build of the engine that the tree does not have; left to the
  manager (`FIX-REPORT.md`).
- **`mla_cache_alloc`** (`src/ds4/ds4_model.cu:28160`, called with `whole=false` from `load_layer_ernie:28177` at
  `:28216`, reached only under `g.ernie`) would make a conversation-0 reservation in host mode, where the pool carries
  no conversation buffers. Unreachable today: ERNIE-5.5 is refused by name on the host.
- **`el_layers_ok()`** (`src/ds4/ds4_model.cu:2071`)'s EXL3 CPU-reader refusal is skipped under `host_state` (it sits
  inside the `if (!o.host_state)` block).
- **Multi-card give-way**: `give_way` / `take_back` answer the first card only (`models/ds4/ds4_runtime.cpp:227,239`);
  unit 5 covers several.

## Reference implementations (what DS4 follows)

- **Contract** — `include/saguaro/model/model.hpp:657-666`: `give_way` / `take_back` "book as used"; a card short of
  room for a growth asks the family to give `bytes` of VRAM back (NemoChonk: its expert cache, coldest chunks first);
  `take_back` happens "at a quiet point". DS4's `host_give` / `host_take` are the family's answer, called between steps
  on the thread that runs them.
- **QFN** — `models/qfn/qfn_expert_host.cpp:219-236`: `give_way` saves the device (`const OnDevice on(c->dev)`), rounds
  up to the VMM granularity `G`, returns `given * G`; `take_back` guards `lo >= top`, rounds to `G`, returns `taken * G`.
  `models/qfn/qfn_host_engine.cpp:415,420`: `OnDevice on_main(main_)`, a `still()` guard, `take_back` bounded by
  `above_floor(dev)`. DS4 mirrors the device save / restore (`cudaGetDevice` / `cudaSetDevice`,
  `src/ds4/ds4_model.cu:12452-12457`) and the whole-granule rounding (`el->gran`, `:12454-12456`).
- **GLM** — `src/core/glm_host.cu:524-543`: `host_give` walks the split models, skips `dev_ != dev`, `pool_give`, then
  `cudaSetDevice(dev_)`. DS4's single-device `host_give` restores the device the same way.
- **LING** — `src/ling/ling_model.cu:2779-2787`: `host_give_way` / `host_take_back` pick the `Gpu` whose `dev` matches
  and call `pool_give_gpu` / `pool_take_gpu`.
- **Glimmer** — `models/glimmer/glm_model.cpp:627`: the placement's `give_way` returns 0 on `held.empty() ||
  dev != M(0).g.dev` — the single-card guard DS4's `dev != engine_dev()` mirrors; `GlimmerModel::give_way` (`:3038`)
  delegates to it.

## Build details

- CUDA arch `75` (the branch's chosen target), `-DMAYA_NATIVE_EXPERTS=OFF`, `-DMAYA_BUILD_TESTS=OFF` for the engine
  build; `-DMAYA_BUILD_TESTS=ON` for the CPU test build.
- HIP: `gfx1201` (the syntax toolchain's arch), configured once, changed files only.
- Switch: `DS4_HOST_GIVE_WAY=1` (off by default). The old program `saguaro-ds4` stays the default and is unchanged.