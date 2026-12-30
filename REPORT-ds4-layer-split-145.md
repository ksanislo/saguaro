# REPORT-ds4-layer-split-145 — DeepSeek over several cards on the model host: the layer split

Role: coder. Base: `saguaro/q1-int-145-prep` at `853c20868b`. Plan: `./PLAN-ds4-layer-split-145.md`
(map `ref/MAP-ds4.md` section 3 step 4, FIRST PART ONLY — the layer split; TP and EP pairs are later jobs).
Branch `saguaro/q1-ds4-layer-split-145`. One commit per step, four steps, then this report. Every gate below is
CPU-only: no CUDA/HIP test binary, no engine run, no card load, nothing outside the worktree touched.

The old engine's split, written down with file:line before anything moved, is `docs/design/DS4-LAYER-SPLIT.md`
(step 1, `05114c84f9`) — every line number re-found at the base because the map's ranges are stale against it.

---

## What the plan asked for, and what landed

DeepSeek on the model host ran on one card: serve refused `devices > 1` and `--layer-split` by name,
`describe_host` returned `layout "single"` with a "runs on one card so far" note, and the engine refused
`host_state` with more than one GPU. This branch makes several cards a **layer split** driven by the shared
parts — the family prices each layer, `runtime/exec`'s cost rule cuts it over the named cards' rooms, the seat
hands the engine a per-card placement, and the hand-off between cards rides `runtime/exec`'s `Comm`. Any number
of cards works (one layer a card when there are more cards than layers; the head on the last card's). Nothing is
keyed on a card's name. `--tp > 1` and ERNIE's MLA caches stay refused by name (later units); no four-card run in
lockstep is planned (reset risk on mangonel — `PLAN-ds4-layer-split-145.md:9`); normal layer split is what is
built and tested here.

| step | commit | what |
|---|---|---|
| 1 | `05114c84f9` | the old split written down (`docs/design/DS4-LAYER-SPLIT.md`); no code changed |
| 2 | `ca838f514a` | the split driven by the shared parts: exec's cost rule, the family's per-layer costs, the seat's per-card placement |
| 3 | `bc29d73e0a` | the hand-off between cards through exec's `Comm`; the engine's replaced code deleted in the same commit |
| 4 | `78a888d938` | the fake-card tests (1/2/3/4 cards, borders, unequal, grow-on-one-card, give-way-on-one-card); serve lifts its one-card refusal |

---

## Step by step

### Step 1 — `05114c84f9` (no code)

`docs/design/DS4-LAYER-SPLIT.md`: how the old engine splits layers over cards (groups are runs of `o.tp`
same-kind devices, `dm:4990-5014`; at `--tp 1` one card a group; contiguous layer ranges priced by each group's
free memory against the head + every layer's dense bytes + blob·n_exp, `dm:5199-5205`; the chunked-prompt DP
refinement, `dm:5228-5271`; the `SAGUARO_DS4_SPLIT` / `DS4_DSPARK_GROUP` overrides, `dm:5273-5300`), the
hand-off (`forward_serial`'s four rows through the sender's pinned bounce, `dm:26352-26371`; the threads path's
host-mapped hand-offs, `DS4_DECODE_TRIM 8`'s `xfer_put`/`xfer_get`, `dm:21401-21422`), piped decode
(`SAGUARO_DS4_PIPE=1`, `dm:29269-29424`), and what the speed rests on. And what the seat reports with 2+ cards
today, every path refusing by name. `dm` = `src/ds4` at the base. The doc's last section bridges to steps 2-4 as
the plan words them.

### Step 2 — `ca838f514a` (the split is driven by the shared parts)

- `runtime/exec/include/saguaro/exec/choose.hpp`: a public `LayerCosts {weights, kv_per_token, experts; head,
  tail; int64_t ctx}` (:217) and `split_by_costs(LayerCosts, rooms)` (:232). More cards than layers → one layer a
  card; no figures → an even cut; otherwise the proportional cut is walked by a prefix sum bounded by
  `start`/`end`, so it always yields exactly `rooms.size()-1` rising cuts and every named card at least one
  layer. `detail::split_layers` and `choose()` are untouched — the single-card path is byte-identical.
  `choose_test.cpp` pins the rule (1754 checks).
- `models/ds4/ds4_pack.hpp`: `room_of` (:443, the card's free room as `exec::plan_room_bytes`, 0 when the fact
  is absent); `host_layer_costs` (:460, the family's per-layer figures from the pack's own bytes — the dense
  share, the MoE layers' experts, a KV source's compressed rows + index keys per position, the head, the
  drafter's tail); `host_state_multi` (:491, every state part on the card that runs its layer); `describe_host`
  rewritten — it takes a layout (`""`/`"exec"`/`"single"`/`"layer-split"`, any other row refused by name), cuts
  the split by cost over the named cards' rooms, and emits a per-card `LayerRange` + `card_of_layer` + a
  layer-split `Placement` with `logits_dev` on the last card. **The old "one card" multi-device refusal is
  gone** (base `ds4_pack.hpp:465-468`, `layout "single"` + the note "DeepSeek-V4.1 runs on one card on the model
  host so far (N named)").
- `src/ds4/ds4_model.hpp`: `Options` gains `std::vector<int> split` (:104). `src/ds4/ds4_model.cu`: the combined
  `host_state` refusal is split (`split_given` = `o.split` non-empty or `SAGUARO_DS4_SPLIT` set, :4647-4651), so
  a plain split over several cards is allowed; ERNIE's state is still refused by name and `host_state` with no
  split still refuses "the caller's state: one GPU so far". `o.split` is wired into the layer assignment
  (:5289-5294) immediately before the `SAGUARO_DS4_SPLIT` block, so the env override still wins (:5298).
- `models/ds4/ds4_runtime.cpp`: when the placement names more than one card the seat sets `o.tp = 1` and
  `o.split` from the placement's per-card layer counts, so each card is its own group (:238-242).
- The serve refusals in `serve/families/ds4.py` are **deliberately not touched here**: `serve/test_ds4_host.py`
  pins the `--tp` and multi-device refusals by name, so they lift together with that test in step 4.

Gates (CPU-only): `exec_choose_test` 1754 checks OK; `ds4_pack_test` 3407 checks 0 failed; `ds4_giveway_test`
ok — each run one at a time. `tools/check_env_ban.py` rc 0. `src/ds4/ds4_model.cu` compiles clean under nvcc
13.1 arch 75.

### Step 3 — `bc29d73e0a` (the hand-off goes through exec's Comm)

- `runtime/exec/include/saguaro/exec/comm.hpp`: the one verb the family hand-offs lacked — `Comm::move(Stream,
  Buffer src, int src_dev, Buffer dst, int dst_dev, size_t bytes)` (:125), between two *different* buffers
  (`send`/`recv` move to "the same offset" on the peer, a symmetric allocation; `nc_comm.hpp:6-7` and
  `glm_tp_comm.hpp:36-39` say so for the other families). Default `false`; `NullComm` answers `true` (:145).
- `runtime/exec/include/saguaro/exec/comm_impl.hpp`: `PeerComm` (:171) carries it as the pair's peer copy,
  either direction (:190); `HostBounceComm` (:226) carries it as the chunked pinned ring — its private
  same-offset move renamed `ring_move` (:275), `send`/`recv` now call it, and `move` (:264) rides it.
- `comm_test.cpp` pins `move` on both links (two buffers, either direction, not-this-pair, 0 bytes; the bounce's
  chunk sequence 8 + 8 + 4 through the rotating ring, the tail the remainder) and the factory's refusals —
  **218 checks OK**.
- `src/ds4/ds4_model.cu`: the load builds one `Comm` per pair the split's trunk layers cross
  (`exec::make_comm`'s Peer kind — the peer copy where the pair has P2P, the host ring otherwise; chunk
  `bounce_bytes()`, ring depth 2; a 0-byte probe asks the Comm it stands, and a pair the layers cross without one
  refuses at the load, "the hand-off between CUDA<x> and CUDA<y> has no link"), held in `handoff_comms` (:1325)
  with a `handoff_at[a*n + b]` lookup (:1326, :5345-5369). `forward_serial`'s hand-off (:26392) moves the four
  rows (h, pre, topk, cand) through it on the sender's stream (:26418-26422), then records `a.ev_out` and the
  receiver's stream waits it (:26426-26428).
- `CMakeLists.txt`: `maya-ds4` carries `SAGUARO_EXEC_CUDA=1` on a non-HIP build so exec's `device_api()` returns
  the CUDA layer (a HIP build gets the HIP layer under `MAYA_USE_HIP`, which `maya_hip_runtime` already defines;
  a CPU build has neither and never compiles the engine).

Gates (CPU-only): `exec_comm_test` 218 checks OK; `maya-ds4` and `saguaro-model` build clean under nvcc 13.1
arch 75, `SAGUARO_HOST_DS4=ON` — both linked, no warning in any file this branch touches.

### Step 4 — `78a888d938` (the fake-card tests; serve lifts its one-card refusal)

- `models/ds4/tests/ds4_pack_test.cpp`: the split over 1, 2, 3 and 4 cards — the borders: contiguous layer
  ranges covering the whole model, a layer each card at least, the head on the last card's, the dense weights
  split whole (`wsum == p.dense_bytes`) — then unequal cards (8 GiB against 24 GiB: the bigger room's card runs
  strictly more layers than an even 3 / 3 cut, exec's cost rule at work) and the border of more cards than
  layers (7 cards over 6 layers: one layer a card for the first six, the seventh empty). **3469 checks, 0
  failed.**
- `runtime/mem/tests/conv_arena_test.cpp`: the split's two cards where the mechanism lives — a chat that grows
  on one card takes that card's free granules whole while the other's stand untouched (`idle[0]` empty,
  `idle[1]` whole, the ledger row on the growing card, the books agree), and the give-way on one card of the
  split (`give_out` / `refill` on card 1, card 0's free list whole). **245 checks OK.**
- `serve/families/ds4.py`: the several-cards refusal is dropped (a comment at :147 — `base()` now names the
  cards as the host's devices and the family's `describe_host` cuts the split over them through exec's cost
  rule); `--tp 1`'s way-note says the named cards run a layer split; `--tp > 1` stays refused by name (tensor
  parallel is a later unit).
- `serve/test_ds4_host.py`: the renamed test `test_tensor_parallel_is_refused_but_several_cards_split` pins both
  halves — several cards convert to `devices [0, 1]` and `--devices 0,1` on the host's line; `--tp 2` still
  refuses. **23 tests OK** (the 2 skips name no built `saguaro-model-toy`).

---

## Old lines before / after — which are DELETED and which only MOVED

`PLAN-ds4-layer-split-145.md:10` asks this plainly. (`dm` = `src/ds4` at the base; line numbers for deleted code
are the base's, for kept/new code the current tree's.)

### DELETED (replaced, gone)

1. **`forward_serial`'s inline bounce copies** — `src/ds4/ds4_model.cu`, the D2H / event / H2D copies that moved
   the trunk hand-off's rows through the pair's pinned bounce (base `dm:26352-26371`, 12 lines). Deleted in
   step 3; the four rows now move through `Comm::move` (`ds4_model.cu:26420-26422`). The event record / receiver
   wait ordering is **kept** (`:26426`, `:26428`) — only the engine's own copies went.
2. **serve's several-cards refusal** — `serve/families/ds4.py`, "the model host runs DeepSeek on one card yet;
   several cards are a later unit" (base `:145-146`). Deleted in step 4; a comment stands at `:147` and
   `base()` names the cards.
3. **`describe_host`'s "one card" refusal** — `models/ds4/ds4_pack.hpp`, `layout "single"` + the note "DeepSeek-
   V4.1 runs on one card on the model host so far (N named)" (base `:465-468`). Replaced in step 2 by the
   cost-driven split and the layer-split `Placement`.
4. **the engine's combined `host_state` multi-GPU refusal** — `src/ds4/ds4_model.cu`, "the caller's state: one
   GPU so far" against *any* multi-GPU caller state (base `dm:4633-4636`). Split in step 2 (`:4647-4651`): a
   plain split (`o.split` or `SAGUARO_DS4_SPLIT`) is now allowed; ERNIE's state and `host_state` with no split
   still refuse.

### MOVED (relocated, still present)

1. **The hand-off's per-row copies and their ordering** — from the engine's inline copies into exec's
   `Comm::move` implementations: `PeerComm::move` (`comm_impl.hpp:190`, the peer copy) and
   `HostBounceComm::move`/`ring_move` (`comm_impl.hpp:264`, `:275`, the chunked pinned ring). `forward_serial`
   keeps only the event record / wait.
2. **The ring staging** — replicated into exec's `HostBounceComm` (its private same-offset move renamed
   `ring_move`, `comm_impl.hpp:275`); the trunk hand-off without P2P rides it now.
3. **The layer-split arithmetic** — from the engine's manual group pricing (base `dm:5199-5271`) and
   `SAGUARO_DS4_SPLIT` (base `dm:5273-5300`) into exec's `split_by_costs` (`choose.hpp:232`) and the family's
   `host_layer_costs` (`ds4_pack.hpp:460`). The engine still accepts the `SAGUARO_DS4_SPLIT` env override and it
   still wins (`ds4_model.cu:5298`).

### KEPT deliberately (neither deleted nor moved)

- **`Dev::bounce` (`ds4_model.cu:765`) and `Dev::ev_out` (`:766`)** — the drafter's blocks (`draft_`,
  `:21485-21491`) and the pipelined decode still reach them; their jobs are later (step 3's commit says so).
  The pipe's per-slot bounce re-pointing is now dead for the trunk hand-off, left standing as the pipe is.
- **The old program's multi-card code** — `ds4_host_ar.cpp`, `ds4_pcie.*`, `ds4_peer_vmm.hpp`,
  `ds4_peer_calibrate.cu`, `ds4_ep.hpp`, and the engine's `dm` multi-card ranges (the map's `dm:18038-21228`,
  whose line range is stale against the base — step 1's doc re-finds by content). **Not deleted here**: this
  plan is the layer-split-first part; the map deletes these after TP and EP pairs land (a later job). Step 3
  deleted only `forward_serial`'s 12-line bounce dance.

---

## What of `ref/MAP-ds4.md` step 4 is left

`ref/MAP-ds4.md:121-124` (2.8, `DS4-ON-HOST.md:138-139` unit 5): "layer split first, then TP, then EP pairs;
delete `ds4_host_ar.cpp`, `ds4_pcie.*`, `ds4_peer_vmm.hpp`, `ds4_peer_calibrate.cu`, `ds4_ep.hpp` ... and
`dm:18038-21228`. Card run: yes — the pair on 2 and 4 cards (RULES.md:3's both ways), decode of one chat then
two."

This branch did **the first part only** — the layer split. Left of step 4:

- **TP (tensor parallel)** — still refused by name (`serve/families/ds4.py`; `bind()` refuses `tp > 1`). A
  later unit.
- **EP pairs** — not begun. A later unit.
- **The deletions** — `ds4_host_ar.cpp`, `ds4_pcie.*`, `ds4_peer_vmm.hpp`, `ds4_peer_calibrate.cu`,
  `ds4_ep.hpp`, and the old engine's multi-card code (the map's `dm:18038-21228`, re-found by content). All
  still present; the map deletes them once TP and EP pairs land.
- **The pair card runs** — the pair on 2 and 4 cards both ways (`RULES.md:3`), decode of one chat then two —
  owed to the later TP/EP pairs job (see "Card runs owed" below for what *this* plan owes).

---

## The seat's give-way answers the first card only — an owed limitation

The plan's step 4 names "give-way on one card". The seat's give-way does not answer a card but the first:
`Ds4Model::give_way` / `take_back` return 0 unless `dev == engine_dev()` (`models/ds4/ds4_runtime.cpp:519-520`,
`:538-539`; `engine_dev()` is `devices[0]`, `:54`). This was **deliberately not lifted here**: the engine's
host-side use is explicitly first-GPU (`HostUse`), and `host_cache_bytes` / `host_state_bytes` /
`host_take_bytes` are single per-card-identical figures, so a per-card give-way at the seat would have no
per-card engine book to answer against. The plan's two give-way / grow-on-one-card scenarios are therefore
pinned at the layer where the mechanism lives — the arena's per-card books (`conv_arena_test.cpp`'s `give_out` /
`refill` / `grow` per card, step 4). **Lifting the seat's give-way (and the engine's host-state figures) to
every card of the split is owed** and belongs with the work that makes the engine's host state per-card; it is
not part of the layer split. `ds4_runtime.cpp` was last touched in step 2; steps 3 and 4 left it alone.

---

## Tests run, and their results

All CPU-only; no GPU of any kind touched. Each C++ test module run one at a time.

| gate | result |
|---|---|
| `exec_choose_test` (step 2) | 1754 checks OK |
| `exec_comm_test` (step 3) | 218 checks OK |
| `ds4_pack_test` (step 4) | 3469 checks, 0 failed |
| `conv_arena_test` (step 4) | 245 checks OK |
| `ds4_giveway_test` (step 2) | ok (pins the seat's first-card-only give-way) |
| `serve.test_ds4_host` (step 4) | 23 tests OK (2 skip: no built `saguaro-model-toy`) |
| `serve.test_model_host` (host_e2e_py's module) | 79 tests OK under the project venv python |
| full `ctest` (`scratch/build-step2`, 292 tests) | 279 pass on the default run; the 12 "Not Run" are `EXCLUDE_FROM_ALL` targets the default build does not produce — **built by name, all 12 pass (rc 0)**: `ds4_engram_reader_test` (all checks passed), `ds4_multi_attn_plan_test`, `ds4_prompt_mem_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `hipblaslt_table_list_test`, `env_report_test`, `env_switch_test`, `idle_gate_test`, `glm_live_pf_test`, `granule_arena_test` (50 checks), `granule_arena_lock_test` (55 checks); 1 `host_e2e_py` failure (environmental — see below) |
| CUDA build `maya-ds4` + `saguaro-model` (nvcc 13.1 arch 75, `SAGUARO_HOST_DS4=ON`) | clean, 0 errors, no warning in any file this branch touches |
| HIP syntax (`-fsyntax-only`, branch-changed files) | `src/ds4/ds4_model.cu` OK, `models/ds4/ds4_runtime.cpp` OK |
| `tools/check_env_ban.py` | rc 0 — 3194 reads, all in the allowlist (2347 pairs) |

**The `host_e2e_py` failure is environmental, not from this branch.** ctest runs it with CMake's
`Python3_EXECUTABLE` = `/usr/bin/python3`; the failing test is
`HostPicturesTest.test_a_host_that_ends_before_its_hello_says_why` (`serve/test_model_host.py:1201`), a
host-crash-line-capture test (a shell-script fake host that echoes "Segmentation fault" and exits 139) in a file
this branch never touched. It passes under the project venv python (`serve.test_model_host`: 79 tests OK, 24
skipped); `/usr/bin/python3` also skips 8 more tests — a different interpreter profile. The 12 "Not Run" are
`EXCLUDE_FROM_ALL` targets the default build does not produce; built by name they all pass (rc 0, the table
above), so neither class of failure is in a file this branch changes, and no test the branch could affect is red.

**HIP syntax scope.** The branch-changed files with a HIP part are the two compiled translation units
`src/ds4/ds4_model.cu` and `models/ds4/ds4_runtime.cpp`; the headers they pull in (`ds4_pack.hpp`, `choose.hpp`,
`comm.hpp`, `comm_impl.hpp`, `ds4_model.hpp`) are covered transitively — both TUs compile clean. The files with
**no HIP part**, stated plainly: the test modules `ds4_pack_test.cpp`, `choose_test.cpp`, `comm_test.cpp`,
`conv_arena_test.cpp` (CPU-only; the HIP configure runs `MAYA_BUILD_TESTS=OFF`, so they are not even in its
database); the serve files `serve/families/ds4.py`, `serve/test_ds4_host.py` (Python); the doc
`docs/design/DS4-LAYER-SPLIT.md` (prose); and `CMakeLists.txt` (build config — its effect rides the compiled
TUs). The HIP configure was run once (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
--ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`) and its 668-file sweep stopped as soon as the
configure wrote `compile_commands.json`; only the two changed TUs were then run, with their recorded flags.

---

## Card runs owed

None was run here — no card in this worktree; every card run is a manager run.

**This plan's layer split owes:**
1. A **two-card split run** — the hand-off under load, and the ring's staging (`HostBounceComm`'s chunked pinned
   ring where the pair has no P2P). (step 3)
2. The **old program's `--tp 1` multi-card run** — now that its serial hand-off rides the `Comm` too. (step 3)

(A 3- and 4-card layer split can be run the same way; no four-card run in *lockstep* is to be planned — reset
risk on mangonel, `PLAN-ds4-layer-split-145.md:9`.)

**`ref/MAP-ds4.md` step 4 as a whole (the later TP + EP pairs part) owes:**
3. The **pair on 2 and 4 cards, both directions** (`RULES.md:3`), and the **decode of one chat then two**
   (`MAP-ds4.md:123-124`). These belong to the TP / EP pairs job, not to this layer-split branch.

---

## Constraints honoured

No GPU of any kind (no CUDA/HIP test binary, no engine run, no card load, no `nvidia-smi`); CPU-only tests, each
module run one at a time. Stayed inside the worktree — the only outside paths touched are the sanctioned
exceptions: the venv python (`/opt/llm/saguaro/.venv/bin/python`), nvcc (`/usr/local/cuda-13.1/bin/nvcc`), and
the HIP toolchains (`/data/llm/toolchains/rocm-7.1-syntax`, `/data/llm/toolchains/llama.cpp-3cf03257`). Relative
paths only; no `cd ..`; no `git stash`; no `pkill -f`/`pgrep -f` (the HIP sweep was stopped by killing its own
process group, by PID). Temp and output under `./scratch/`. `git add` named files only (never `-A`). No
`Co-Authored-By` / `Claude-Session` / `Assisted-by` lines. Nothing pushed. No env read added. No file outside the
worktree changed; no secret or key committed.