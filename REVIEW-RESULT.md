# REVIEW-RESULT-ds4-layer-split-145 - the DeepSeek layer split over several cards on the model host

FIX-FIRST

The diff `853c20868b..HEAD` (16 files, the four step commits `05114c84f9` / `ca838f514a` / `bc29d73e0a` /
`78a888d938` and the report `170173c4c2`) read against PLAN-ds4-layer-split-145.md and
REPORT-ds4-layer-split-145.md, and every gate the plan names re-executed here CPU-only with no GPU of any kind.
The split's machinery is sound where it is tested: exec's `split_by_costs` is a faithful cost-priced cousin of
`detail::split_layers` (the guarantees hold - rising cuts, `rooms.size()-1` of them, a layer a card, the
more-cards-than-layers border), the Comm `move` verb and both its implementations are right and pinned, the
family's per-layer costs match `state_layout`'s own per-layer arithmetic, and the single-card path is
byte-identical (checked figure by figure below). But the branch's headline feature - a conversation served over
a split - is broken one layer down, at the seat: `Impl::regions` consumes the single-card state shape while
`host_state_multi` emits a per-card one (F1, HIGH), and the trunk hand-off's PeerComm branch rides
`cudaMemcpyPeerAsync` without the peer access its own contract says the load must enable (F2, MEDIUM). Both
are fixable by the coder here; neither needs a manager action, a missing tool or a scope decision, so no
BLOCKED.md. Everything else below is nits and one accepted, disclosed limitation.

---

## Findings, by severity

### F1 - HIGH (FIX-FIRST): the seat hands a split's state to the engine with wrong pointers - `regions()` reads the single-card shape, `host_state_multi` emits a per-card one

`models/ds4/ds4_runtime.cpp:73` takes ONE part as the rings base - `auto* rings = (uint8_t*) parts[at++].vram.base;`
- and `:75` points every layer's window ring inside it (`h.win.push_back(rings + lay.win_at[i])`, likewise
`c_kv`/`c_score` at `:76-77`), then `:79` takes one part per KV source for `ckv`, then `ik`, `tail`, `drafter`
positionally. That is `host_state()`'s shape (one `rings` part, `models/ds4/ds4_pack.hpp:302`). But
`host_state_multi` emits **one `rings` part per card** (`models/ds4/ds4_pack.hpp:507-530`, the loop at `:518`):
for a 2-card split the parts are `[rings(card0), rings(card1), kv.l1, kv.l3, ik.l3, engram_tail, drafter_rings]`.
Tracing `regions()` over that shape (6-layer test pack, sources at layers 1 and 3, card 0 = layers 0-2):

- `h.win[i]` for the layers past the first card: `win_at[i] >= ` card 0's rings bytes (`state_layout` lays the
  layers' rings contiguously, `ds4_pack.hpp:256-276`, and a card's part is exactly its layers' contiguous share),
  so `rings + win_at[i]` is one past the END of card 0's rings allocation and further for each later layer -
  out-of-bounds device pointers. The engine takes the seat's pointers as they come
  (`src/ds4/ds4_model.cu:12935`, `q.win[k] = h.win[i]`; `seq_attach` checks non-null only, `:12920-12925`), so
  the first forward on such a layer reads/writes invalid memory.
- `h.ckv[j] = parts[1+j]`: for 2 cards that is `rings(card1)`'s base and then `kv.l1`'s - the compressed-K/V
  pointers are every part off by `ncards - 1`, and `ik`/`tail`/`drafter` with them (with the drafter on,
  `tail` lands on the `ik` part's empty `.host` and `dwin` on the engram part's null `.vram` - `seq_attach`'s
  `dwin` null check then refuses with "regions ... are not this model's state", a misleading error; with the
  drafter off, validation passes and the out-of-bounds rings are ridden).

This is the live path, not a corner: `attach` runs from `prefill` (`ds4_runtime.cpp:379`) and `decode`
(`:427`) and the drafter's `propose` (`:139`), and `bind` lets a split through to the engine
(`o.split` set, the refusal lifted at `src/ds4/ds4_model.cu:4647-4651`). No test wires a multi-card spec through
the seat: `ds4_pack_test` checks `describe_host`'s output (it pins the two `rings` parts, `ds4_pack_test.cpp`
step-4 block), `ds4_giveway_test` runs a fake engine, `host_place_test` is nemochonk/glimmer/toy. The plan's
step 2 ("the seat hands the engine a per-card placement") and step 3's "maya-ds4 still builds and runs" are
committed as items, but the feature's end-to-end path is broken as written - the manager's two-card run would
hit it at the first chat. **Fix (coder's, here):** `regions()` must map each layer to ITS card's rings part at
the offset within that part (the per-card parts are the contiguous per-layer shares, so layer `il`'s window sits
at `win_at[il] - (the card's first layer's win_at)`), and consume `kv`/`index_keys`/`engram_tail`/`drafter_rings`
as `host_state_multi` emits them - the parts must stay per-card (the Store allocates each on its `part_dev`,
`app/model_host/host_plan.hpp:84-89`, `runtime/conv/src/store.cpp:469,495`), so the seat is the right place.
Add a test that wires a 2-card spec through `regions()`/`attach()` (a fake engine suffices - the pointers and
the part order are what the bug turns on).

### F2 - MEDIUM: the trunk hand-off's PeerComm branch rides `cudaMemcpyPeerAsync` without the peer access its own contract makes the load's job

`src/ds4/ds4_model.cu:5359-5362` builds each crossing pair a `CommKind::Peer` Comm and probes it with a 0-byte
move; `make_comm` (`runtime/exec/include/saguaro/exec/comm_impl.hpp:326-329`) hands `PeerComm` wherever
`can_access_peer` says yes, and `PeerComm::move` is `cudaMemcpyPeerAsync` (`comm_impl.hpp:194`,
`device_api.hpp:81-82`). But nothing enables peer access for those pairs: the ds4 load never calls
`cudaDeviceEnablePeerAccess` on the split path (its only enable is the old EP path's `p2p_place`,
`ds4_model.cu:3654`, gated on `SAGUARO_DS4_AR_P2P`), and neither `app/` nor `runtime/` enables any (checked).
The tree's own contract says that is the engine's job: `comm_impl.hpp:7-9` ("the group's communicator ... is the
engine's load-time job, as enabling peer access is"), `device_api.hpp:16-19` ("Peer access is the probe's to
enable ... a Comm built from those facts finds the pair ready" - the ds4 Comm is built from no probe), and the
comm bench enables it itself (`tools/bench/comm_bench/bench_core.hpp:10-11`). The tree's established pattern is
enable-then-test: `engines/qfn/src/core/peer_experts.cpp:154-169` enables both ways and runs `p2p_copies_data`
(`:56-88`), because #2666 (`peer_experts.cpp:51-55`) found `cudaMemcpyPeerAsync` returning success having moved
nothing on a host-bridge pair once access WAS enabled. The 0-byte probe cannot see any of this - `bytes == 0`
answers `true` before any copy (`comm_impl.hpp:193`, `:267`). The tree's records disagree on the un-enabled
behaviour: `src/ik2/ik2_main.cu:14629-14633` records a raw `cudaMemcpyPeer` dying on a pair whose access was not
enabled, `peer_experts.cpp:54` records the same copies "right (the driver stages them)". On the target box the
Peer branch is the FIRST one taken - the 0-1 T4 pair has P2P (`ref/RULES.md:3`) - so the manager's two-card run
either fails loudly at the first hand-off ("the hand-off to the next card refused", `ds4_model.cu:26423`) or
rides untested driver staging; and where some other path has enabled access on a host-bridge pair, #2666's
silent corruption is unguarded (no `p2p_copies_data`-style test). **Fix (coder's, here):** at the load, enable
peer access per crossing pair in `peer_experts.cpp`'s shape (both directions, the data test, `HostBounceComm`
as the fallback where enabling refuses or the test copy arrives wrong - `make_comm`'s Peer kind then never sees
a pair it cannot ride), or take `HostBounceComm` for the trunk hand-off until the probe exists. The bounce
branch - the no-P2P pairs - is unaffected either way.

### F3 - NIT: `describe_host`'s per-card `cache_slots` read is not a plan item (a no-op today, consistent with glm/ling)

`models/ds4/ds4_pack.hpp:656-661` reads `cfg.cache_slots[i]` per card where the base booked `p.experts`
unconditionally. It cannot fire in the host flow: `host_main.cpp:954` describes before `:1135` assigns
`cfg.cache_slots`, and ds4 defines no `bound_layout`, so the re-describe at `:1185-1187` never runs for ds4
(checked: no `bound_layout` in `models/ds4`). It mirrors `glm_pack.hpp:410-411` and is harmless - but it is
beyond the plan's items and the report does not name it.

### F4 - NIT: the refusal path leaves `Placement::layout` empty where the base said "single"

`models/ds4/ds4_pack.hpp:585-590`: on `!ok` the new code returns with `pl.layout` at its default `""` (the base
set `"single"` before the ok check, base `:466`). Cosmetic only - the refusal is read through `notes` with
`devices` empty (`ds4_runtime.cpp:171-172`) - but a host line printing the layout would print an empty string
where it printed "single".

### F5 - NIT (disclosed): the pipe's per-slot bounce is dead for the trunk hand-off

`src/ds4/ds4_model.cu:29400-29413` still allocates and re-points a per-slot bounce per pipe slot, while the
trunk hand-off - which the pipe rides through `forward_serial` (`:29538`) - moved to the Comm at step 3. The
report discloses it ("left standing as the pipe is"); it costs pinned memory in the pipe path only.

### Accepted, disclosed limitation (not a violation)

The seat's give-way answers the first card only (`give_way`/`take_back` return 0 unless `dev == engine_dev()`,
`models/ds4/ds4_runtime.cpp:54`, `:519-520`, `:538-539` per the report). The report discloses it with its
reason (the engine's host-side use is explicitly first-GPU; a per-card seat give-way would have no per-card
engine book to answer against) and pins the plan's "give-way on one card" scenario where the mechanism lives -
`runtime/mem/tests/conv_arena_test.cpp`'s `give_out`/`refill` on card 1 with card 0's free list whole (re-run
here, 245 checks OK). The plan's step-4 item is a TEST item and the test exists; lifting the seat's give-way to
every card is engine work owed with the per-card host state. Noted for the record, not a finding.

---

## What was checked and found clean

- **Feature OFF (one card) is byte-identical**: `room_of(cfg, devices[0])` and `vram_of(cfg)` are the same
  expression over the same device (`ds4_pack.hpp:434-447`, `facts.hpp:42-44`); `work_of`'s arguments unchanged;
  `host_state` untouched for one card; `logits_dev = cards.back()` == `devices[0]`; `must`/`expert_ram_bytes`
  formulas equal (`max(1, nl)`/`max(0, nl)` guard a zero the base would have divided by); the engine: `o.split`
  empty leaves the layer assignment untouched, the split refusal only relaxes the `gpus != 1` case
  (`ds4_model.cu:4647-4651`), `forward_serial` never crosses on one card so no hand-off code runs and no Comm
  is built (`a == b` skip, `:5354`); the CMakeLists `SAGUARO_EXEC_CUDA=1` definition is compile-time only and
  the Comm paths are multi-GPU only; serve's dropped refusal was `> 1` devices only (`serve/families/ds4.py`).
- **The split rule** (`choose.hpp:232-277`): cuts rising, exactly `rooms.size()-1`, at least a layer a card
  (the `start`/`end` walk), the head priced into the total and riding the last card, the tail booked before
  layer 0, the even fallback when no figures, the more-cards-than-layers border - `choose_test.cpp`'s 1754
  checks pin each, re-run here.
- **`Comm::move`** (`comm.hpp:118-133`, `comm_impl.hpp:190-195,264-269`): the between-two-buffers verb, both
  links, either direction, not-this-pair, 0 bytes; `HostBounceComm`'s `ring_move` rename is cosmetic (the old
  private `move` already took two buffers); the single-stream ring is ordered within one move (both legs on the
  caller's stream, `comm_impl.hpp:285-286`); `comm_test.cpp`'s 218 checks pin it, re-run here. The H2D leg
  writing the receiver's memory on the sender's stream is the tree's established shape (`glm_handoff.hpp:120-125`,
  `nc_comm.hpp:91-93` do the same).
- **The family's costs** (`ds4_pack.hpp:460-487`): `host_layer_costs`'s per-layer ring arithmetic matches
  `state_layout`'s (`:256-276`) - `round256(win)` plus `2 x round256(comp)` on a source with ratio > 1 - and the
  per-card rings parts sum to `rings_bytes`; `host_state_multi`'s kv/ik parts sit on the source layer's card;
  the engram tail stays host (`Tier::host`, `kAnyDevice`); `part_devices` carries each part's `dev` to the
  Store (`host_plan.hpp:84-89`, `store.cpp:469,495`) and `card_demand` books the per-card parts
  (`host_plan.hpp:149-183`).
- **The engine's wiring**: `o.split` applied before `SAGUARO_DS4_SPLIT` so the env still wins
  (`ds4_model.cu:5289-5298`); the hand-off Comms built after every split assignment (env override included,
  `:5343-5371`), held in `handoff_comms` with the symmetric `handoff_at` lookup (`:1325-1326`), indexed by
  device indices consistently between build and use (`:5360` vs `:26418`, `L[].dev`/`groups[].mem` are dev
  indices, `:5328`); `forward_serial` keeps the event record / receiver wait (`:26426-26428`) and the four rows'
  sizes are the base's; the pipe rides `forward_serial` (`:29538`).
- **The report's DELETED/MOVED claims** all verify against the diff: the 12-line bounce dance gone from
  `forward_serial` (base `dm:26352-26371`), serve's refusal gone (base `ds4.py:145-146`), `describe_host`'s
  "one card" refusal gone (base `ds4_pack.hpp:465-468`), the engine's combined refusal split (base
  `dm:4633-4636`); the ring staging is replicated, not moved (the report says so); the old multi-card code
  (`ds4_host_ar.cpp`, `ds4_pcie.*`, `ds4_peer_vmm.hpp`, ...) kept per the plan's "first part only".
- **Tests**: nothing weakened - the removed `refuses(bad, {}, "one card", {0, 1})` is the plan's own behaviour
  change (step 4 lifts the refusal), replaced by `test_tensor_parallel_is_refused_but_several_cards_split`
  pinning both halves; the new tests are additions (`ds4_pack_test` 1/2/3/4 cards + borders + unequal + the
  7-over-6 border + the layout refusals, `conv_arena_test` grow-on-one-card + give-way-on-one-card,
  `choose_test`/`comm_test` the rule and the verb). No test turned from answered to refused/fails.
- **D-069**: no card-product-name decision added (the diff's card names are prose in the report/doc and one
  pre-existing comment; nothing branches on a name). **Env**: the one added `getenv` is the pre-existing
  `SAGUARO_DS4_SPLIT` (`ds4_model.cu:4650`); `check_env_ban.py` rc 0. **Generated files**: `serve/qfn_engine.py`
  and no other generated file is in the diff. **Paths/secrets**: the diff touches only repo files; the report
  names only the sanctioned toolchain pins; no secrets. **Locks/threads/stdout**: the diff adds no lock, no
  thread, no stdout write; the Comms are built at the single-threaded load; `forward_serial` stays one thread.
  **Test hygiene** (RULES.md 12-28's /tmp rule): `ds4_pack_test`'s new blocks `remove_all` their dirs and the
  run leaves nothing behind (checked under `TMPDIR=scratch/tmp`).

---

## Plan conformance

| item (PLAN-ds4-layer-split-145.md) | state |
|---|---|
| 1. the old split + the seat's 2+ cards written down with file:line (`:4`) | done - `05114c84f9`, `docs/design/DS4-LAYER-SPLIT.md` sections 1-5 (verified against the base's code) |
| 2. the placement from the shared parts: family's per-layer costs, exec's rule, `--layer-split` the same, any number of cards (`:5`) | done - `ca838f514a` (`choose.hpp` `LayerCosts`/`split_by_costs`, `ds4_pack.hpp` `host_layer_costs`/`host_state_multi`/`describe_host`, `Options::split`, the seat's wiring) - but see F1: the seat's consumption of the split's state is broken, a correctness bug in a committed item, not a missing item |
| 3. the hand-off through exec's Comm, what it lacks added once with a test, the replaced engine code deleted in the same commit, maya-ds4 still builds and runs (`:6`) | done - `bc29d73e0a` (`Comm::move` + `comm_test.cpp`, the 12-line bounce dance deleted, builds verified here) - but see F2: the PeerComm branch's peer-access assumption |
| 4. fake-card tests 1/2/3/4 cards, borders, unequal, grow-on-one-card, give-way-on-one-card; ctest, serve.test_ds4_host, CUDA build of saguaro-model + maya-ds4, HIP syntax, check_env_ban (`:7-8`) | done - `78a888d938`; every gate re-run here green (below); the seat give-way's first-card-only limit disclosed and pinned at the arena (accepted above) |
| one commit per step; nothing keyed on a card's name; no four-card lockstep planned (`:9-10`) | done - four step commits + the report; D-069 clean; the owed runs name a two-card split, no lockstep |
| REPORT: old lines before/after (DELETED vs MOVED), what of MAP step 4 is left, card runs owed (`:10`) | done - `170173c4c2`; every claim verified against the diff; the owed card runs listed below |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 (rules 1, 4,
5, 6 - build only the touched targets at most 6 jobs, the changed-files HIP check never the full sweep, the
report says what a card run must show) and the 12-28 additions (the env-read rule - `check_env_ban` rc 0, no new
env read; the test-/tmp-cleanup rule - verified) and the brief's D-069 checked instead; tools/review_lint.py OK.

---

## Gates re-run here (all CPU-only; no GPU of any kind - no CUDA/HIP test binary, no engine run, no card load)

Each C++ module run one at a time; the counts match the report's exactly.

| gate | result here |
|---|---|
| `serve.test_ds4_host` (venv python) | 23 tests OK, 2 skips (no built `saguaro-model-toy`) - as the report |
| `tools/check_env_ban.py` | rc 0 - 3194 reads, all in the allowlist - as the report |
| `exec_choose_test` | 1754 checks OK |
| `exec_comm_test` | 218 checks OK |
| `ds4_pack_test` | 3469 checks, 0 failed |
| `conv_arena_test` | 245 checks OK |
| `ds4_giveway_test` | ok |
| `ctest` (scratch/build-step2, -j 4) | 292/292 pass (100%), rc 0, 282 s - better than the report's run: `host_e2e_py` passed here (44.98 s; the report's failure was the `/usr/bin/python3` interpreter profile, environmental), and the 12 `EXCLUDE_FROM_ALL` binaries were present and all passed |
| CUDA build of the changed targets | the two changed TUs' objects deleted first (`ds4_model.cu.o`, `ds4_runtime.cpp.o`), then `maya-ds4` + `saguaro-model` under the existing `scratch/build-cuda` configure (nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-j 6`, `nice`, `SAGUARO_HOST_DS4=ON`): rc 0, both TUs compiled fresh, zero warnings in the log, both programs linked (`saguaro-ds4`, `saguaro-model`) |
| HIP syntax, the changed files | configured once with `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` (755-entry database, `scratch/hip-syntax/configure`), its full sweep stopped at the database's writing (its own process group killed by PID); then the branch-changed files with a HIP part - the two compiled TUs `src/ds4/ds4_model.cu` and `models/ds4/ds4_runtime.cpp` - through the database's own entries and the tool's own `-fsyntax-only` conversion: 2/2 rc 0. The changed headers (`ds4_pack.hpp`, `choose.hpp`, `comm.hpp`, `comm_impl.hpp`, `ds4_model.hpp`) are reached through those TUs (`comm_impl.hpp` a direct include of `ds4_model.cu:19`, the rest via `ds4_pack.hpp`/`ds4_model.hpp`). Files with no HIP part, stated plainly: the test modules `ds4_pack_test.cpp`, `choose_test.cpp`, `comm_test.cpp`, `conv_arena_test.cpp` (CPU-only; the HIP configure runs `MAYA_BUILD_TESTS=OFF`, no database entries), the serve files `serve/families/ds4.py`, `serve/test_ds4_host.py` (Python), `docs/design/DS4-LAYER-SPLIT.md` (prose), `CMakeLists.txt` (build config - its effect rides the compiled TUs, verified in both builds) |

## GPU tests left to the manager (none run here, by the brief)

1. **The two-card split run** (step 3's owed run, the report's "Card runs owed" 1): the hand-off under load and
   the ring's staging. It will surface F1 at the first conversation attach (crash / garbage / the misleading
   "not this model's state" refusal) and F2 at the first hand-off on the P2P-capable 0-1 T4 pair.
2. **The old program's `--tp 1` multi-card run** (the report's 2): `forward_serial`'s hand-off rides the Comm
   there too (no `host_state`, the load's own rule or `SAGUARO_DS4_SPLIT`).
3. The full HIP sweep (the database's 755 entries) and the full integration builds - the integration runs those
   once; not owed to this review.

## Disclosures

- REVIEW-RESULT.md is in the shared git-dir's exclude (`/data/llm/maya/.git/info/exclude`) per the standing
  pattern for this task's PLAN/REPORT/REVIEW-RESULT trio (RULES.md 12-28's rule 14); it is committed here by
  named path `-f` past the exclude, as the standing pattern and the previous review did, and the manager's merge
  drops it. No other file was written or committed; no code edited.
- Every log, the HIP database use and the build outputs are under `./scratch/` (`review-hip-tool.log`,
  `review-hip-watch.log`, `review-hip-changed.py`, `review-hip-changed.log`, `review-cuda-build.log`,
  `review-test-build.log`, `review-ctest.log`, `review-check-env-ban.log`); the CUDA build recompiled the two
  changed TUs in the coder's `scratch/build-cuda` (objects deleted first, the configure reused), the test
  modules ran from the coder's `scratch/build-step2` (make verified every binary current with HEAD - zero
  rebuilds), `TMPDIR` pointed at `scratch/tmp` so the tests' temp packs stayed in the worktree.
- Relative paths only; no `cd` out of the worktree (the one `cd scratch/build-step2` inside the detached ctest
  subshell stayed inside it); no `git stash`; no `pkill -f`/`pgrep -f` (the HIP tool was stopped by its own
  process-group PID); no sub-agents; test modules one at a time; `git add` by named path only; no
  Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed (the manager's job).