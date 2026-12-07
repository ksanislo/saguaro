# REPORT-kv-elastic-vram

PLAN-kv-elastic-vram — *fill unused VRAM with resident K/V, elastically* ("any use would be better than
leaving it empty"). This run carried out the plan's four steps: the read (step 1), the design (step 2), the
off-card implementation + unit tests (step 3), and the card A/B plan (step 4). **No GPU was run** — the cards
serve other work — so every GPU check is listed for the manager at the end, and the build was done CPU-side
plus one CUDA *compile* (no run) of the touched engine source.

The headline: the decision half of the feature is built and unit-tested off-card; the mechanism half (mapping
the window's VMM backing) is a `qsa_state_init` design change that cannot be written or checked without a
card, so it is specified below for the manager rather than guessed at. The switch `SAGUARO_KV_ELASTIC_VRAM`
defaults **off**, and with it off the resident window is exactly `--kv-resident` and nothing new runs.

---

## What changed

| File | Change |
|---|---|
| `engines/qfn/include/strata/core/kv_elastic_vram.hpp` | **NEW.** The pure policy: the resident K/V as the elastic pool's *lowest-priority* borrower — the grow/shrink bounds, the longest-active-first order and its greedy split, the rate-limit gate, and the `SAGUARO_KV_ELASTIC_VRAM` switch. Header-only, no CUDA/HIP, unit-testable beside `resident_policy.hpp`. |
| `engines/qfn/tests/program/kv_elastic_vram_test.cpp` | **NEW.** Unit tests for the policy (34 checks). |
| `engines/qfn/CMakeLists.txt` | Registers `kv_elastic_vram_test` (header-only, CPU) beside `resident_policy_test`. |
| `engines/qfn/src/program/generate.cpp` | The gated hook in `elastic_idle` (the quiet-card settle): computes the K/V's borrow decision from the policy and logs it, rate-limited. Default off — one branch test, then nothing. Plus the `#include`. |

Nothing else is touched. `serve/qfn_engine.py` / `engines/qfn/serve/server.py` are untouched (no engine
re-extraction needed). No file outside the worktree was read, listed or written.

---

## Step 1 — the read (written down first, as the plan requires)

**The plan's gate:** *"if decode never reads outside the window (selections only inside it), say so and
stop — the feature would not help."*

**It does not stop. Decode reads cells outside the resident window on every token, by staging them from the
host copy.** The machinery, quoted:

- **The resident window is a pure cache.** `include/strata/kernels/kv_stream.hpp`: a streamed QSA layer keeps
  its **authoritative** K/V in *pinned, device-mapped host memory*; VRAM holds a pool of `n_slots` pages and
  the page table becomes a **residency map** (`page_table[block]` = the slot holding that block, or `-1`).
  *"Writers (`kv_append_*`) write the host copy always, and the slot only if the block is resident, so the
  slots never go stale and nothing needs invalidating."* Because the host copy is complete, dropping a resident
  cell costs nothing — **no write-back** — which is exactly the plan's premise.

- **How a read outside the window is served** (`kv_stream_resolve`, called after the selection and before the
  attention, inside the captured graphs): *"a missing block is claimed once (`page_table -1 -> -2`) into a miss
  list; the same block picks one victim slot per miss with a CLOCK sweep (second chance) … re-points the page
  table; a copy kernel reads the missed blocks **from the host copy (zero-copy, over PCIe)** into their slots."*
  So a cell outside the window is **staged** (host → VRAM over PCIe) on demand, evicting a CLOCK victim. That
  staging is the cost the feature removes: a bigger resident window means fewer misses, fewer PCIe round-trips.

- **The window's size today** (`src/core/layer.cpp`, `kv_plan`): `r = (max(g_kv_resident,
  qsa_kv_resident_min()) + page_size - 1) / page_size` slots; if `r < pages` the state is `mode = 1` (streamed)
  with `slots = r`. `qsa_kv_resident()` returns `g_kv_resident` (set by `--kv-resident`);
  `qsa_kv_resident_min()` returns **20480** — the floor that keeps one verify window's selections
  (8 queries × 2,051 cells in whole blocks) resident at once. With `--kv-resident 32768` the window is 32768
  cells and **never changes** after `qsa_state_init`.

- **The host copy** (`src/core/layer.cpp`): `qsa_host_grow` / `host_prefix_reregister_locked`, logged as
  *"KV streaming: the host copy backs %lld cells now"*. It grows in steps (`SAGUARO_KV_HOST_ELASTIC`) and is
  the authority the window caches. (This is the RAM side; the feature is the VRAM side.)

- **The elastic pool the feature borrows from** (`src/program/generate.cpp`, the `give` / `take_back` lambdas
  and the slot budget): the slot budget (`qsa_slot_budget_*`) is a per-device pool of VMM chunks the expert
  cache feeds (`SAGUARO_ELASTIC_SLOTS_GIVE`; *"elastic slots: CUDA%d's expert cache gives %lld MiB to the slots
  or the context state"* / *"takes %lld MiB back"*). On a quiet card (`elastic_idle`) the budget is topped up
  to the decoding slots' low water (`give`) and the surplus above its keep is taken back into the cache
  (`take_back`). **That surplus is precisely what the resident K/V would borrow as the lowest-priority
  borrower**, and hand straight back when a borrower ahead of it needs the room.

**Conclusion:** the feature helps — decode reads outside the window constantly, and every cell moved into the
resident window is a PCIe staging read not done. Proceed.

---

## Step 2 — the design

Resident K/V as the **lowest-priority borrower** of the card's existing elastic pool. The borrowers ahead of
it, in order: **new slots / prompt buffers** (a conversation's own room, a read's loan), then **profile-hot
experts** (the cache's residents), then **the K/V**. The K/V takes only the budget's *spare* — what `take_back`
would hand back to the cache above its keep and the decoding slots' low water — and gives it back the moment a
borrower ahead asks.

- **grow** — on a settle over a quiet card, the window grows into that spare, in whole steps, never past the
  cap (what a full `--max-context` window would take).
- **shrink** — a borrower that needs room takes it from the window **first**: the cells are marked
  non-resident (`page_table -> -1`) and the chunks handed back. **No copy** — the host copy is the authority,
  so a dropped cell is a miss later, never a write-back now.
- **inside the K/V, the longest active conversation first** (grown first, trimmed last).
- **a request is never blocked on it** — the grow and the shrink both run on a settle, never on the token path.
- **switch** `SAGUARO_KV_ELASTIC_VRAM` (default off until the card A/B), plus a **rate-limited** log line when
  it grows/shrinks.

This is encoded as a pure, header-only policy (`kv_elastic_vram.hpp`, namespace `strata::core::kv_elastic`):

| function | what it decides |
|---|---|
| `on()` | the `SAGUARO_KV_ELASTIC_VRAM` switch (read once; unset/0 = off). |
| `step_cells()` | the growth step (`SAGUARO_KV_ELASTIC_VRAM_STEP`, default 8192 — the elastic K/V's own step). |
| `grow_target(in_use, surplus, cap, step)` | how far one window grows into the spare, in whole steps, clamped to `[in_use, cap]`. |
| `shrink_target(in_use, base, give)` | how far it shrinks when a borrower demands room, never below `base` (`--kv-resident`). |
| `order(convs)` | the conversations longest-**active**-first (then longest idle, `id` breaking a tie). |
| `distribute(convs, budget)` | the greedy split of a borrow: longest active first, each raised toward its context, budget spent front-to-back. |
| `log_interval_s()` / `log_due(now, last, iv)` | the rate-limited log's cadence and gate (pure, clock supplied by the caller). |

Units are **cells of one layer's window**; the serve loop converts a VRAM surplus (bytes / VMM chunks) with
`qsa_kv_bytes_per_cell(g)` × the QSA layer count before calling in, and converts a target back to chunks when
it maps.

---

## Step 3 — implementation + unit tests (off-card where reachable)

**Built and tested off-card:**

- `kv_elastic_vram.hpp` + `kv_elastic_vram_test.cpp` — the whole decision rule, unit-tested beside
  `resident_policy_test` (the house pattern for a pure policy header). **34 checks, all passing.**
- `CMakeLists.txt` — the test is registered and runs under `ctest` (CPU-only configure).
- `generate.cpp` — the gated hook in `elastic_idle`: when `SAGUARO_KV_ELASTIC_VRAM=1` it computes the card's
  spare (`fr - budget_keep - low`), orders the conversations longest-active-first via the policy, and logs one
  rate-limited line (*"KV elastic VRAM: CUDA%d's resident K/V could borrow %lld MiB of the budget's spare
  (lowest priority; longest active first: …)"*). **With the switch off (the default) it is one branch test and
  nothing else** — the resident window stays exactly `--kv-resident`.

**The mechanism half is NOT implemented here, and why.** Growing the window means more resident *slots*, and
`n_slots` is fixed at `qsa_state_init` (`st.n_slots = p.slots`, `layer.cpp:2724`; the only other write is the
mode-0 elastic pool at `:2791`). The mode-1 window's pool is carved whole (solo) or sized to `p.slots` inside
the slot pool (elastic slots) — there is no address slack to map more chunks into, and the captured graphs bake
the residency map's extent. So a real grow/shrink is a `qsa_state_init` design change (reserve the window's
VMM range for the cap, map the `--kv-resident` start, grow/shrink from the budget with the give-way guard), and
it cannot be written or checked without a card. Guessing at it off-card would be the worst outcome; it is
specified below instead. The hook is the integration point the mechanism plugs into.

### Mechanism spec (the card-side half, for the manager / a follow-up)

1. **`qsa_state_init` (mode 1, switch on):** put the window's K/V pool arrays in a `VmmRange` of their own
   (the `ElasticPool`/`SlotPool` shape already used for `--kv-grow` and the elastic slots): addresses for the
   **cap** window, physical memory mapped only for the `--kv-resident` start. The page table, residency-map
   arrays and pooled rows follow the `follow`-pool pattern (`qsa_set_vram_elastic`) so a fresh chunk arrives
   filled (`kSlotFillPending` = `-1`, not resident).
2. **grow:** on a quiet settle, take chunks from the card's slot budget (`qsa_slot_budget_take`, then the
   driver, then `vram_relief` — the `vmm_grow_room_pooled` order) and map them into the window's range; raise
   `n_slots` and the residency map's extent by the mapped cells. Never block a request: run it only where
   `elastic_idle` already runs (quiet card).
3. **shrink:** a borrower that needs room (the give path, a new admission) unmaps the window's top chunks back
   to the budget and marks their cells non-resident (`kv_stream_reset`'s `-1` fill over the freed span). No
   copy. Longest-active conversations are trimmed last (`distribute`'s reverse order).
4. **guards:** every give/take crosses `slot_give_guard` (`SAGUARO_DEBUG_SLOT_GUARD`) — the window becomes a
   third give-way on the cache and must not cross the active prompt loan or the other give-way's region.
5. **correctness:** the cells are identical copies of the host copy's, so the tokens are unchanged — the
  manager's "the same tokens with it on" check (below) is the gate.

---

## Step 4 — card A/B plan (for the manager; **NOT run here**)

Qwen4 on mangonel, 4× T4. The switch is `SAGUARO_KV_ELASTIC_VRAM` (off by default). **Prerequisite:** the
mechanism spec above must be implemented first — as it stands the hook only reports the borrow the K/V *could*
take, so an A/B today would show no difference.

1. **Correctness first (the plan's "exact"):** with the feature **on**, re-run a fixed prompt set and confirm
   **the same tokens** as off (the VRAM cells are identical copies of the host copy's). Any divergence is a
   bug, not a tuning result.
2. **Decode tok/s, off vs on**, at **30K / 100K / 200K** contexts, solo. Expect the win to grow with context
   (more cells outside the `--kv-resident` window to stage).
3. **One 100K read**, off vs on — the read's blocks are staged from the host copy; a grown window should cut
   the staging misses (watch the `kv_stream` counters, `kv_stream_counters`).
4. **Solo + 2 chats** (the `--batch` shape): the longest-active conversation should hold the most resident
   cells; confirm the order the hook logs matches.
5. **No slowdown at short contexts** (e.g. 2K): a short context fits in `--kv-resident`, so the window should
   not grow and the path should be byte-identical to off.
6. **A burst of new conversations is not delayed:** admissions (new slots / prompt buffers) are the borrowers
   *ahead* of the K/V — confirm a burst is admitted at the same rate as off, and that the K/V gives its borrow
   back without stalling the request path.
7. **Give-way safety:** run with `SAGUARO_DEBUG_SLOT_GUARD=1` and confirm no crossing line (the window is a
   new give-way on the cache; spec item 4).
8. **VRAM accounting:** the `KMEM`/`HMEM` lines and `VramLive` should show the window's growth; confirm the
   card's free VRAM (the plan's 4.3–5.3 GB/T4) is actually consumed and handed back.

---

## Tests run and their results

Run CPU-only, one at a time, in fresh dirs under `scratch/` (gitignored), at `nice -n 19`:

| check | result |
|---|---|
| `g++ -std=c++20 -Wall -Wextra` compile of `kv_elastic_vram_test.cpp` | clean (exit 0) |
| `kv_elastic_vram_test` (direct run) | **`kv_elastic_vram_test: 34 checks passed`** |
| CMake configure, CPU-only (`-DSAGUARO_ENABLE_CUDA=OFF -DSAGUARO_BUILD_TESTS=ON`), fresh dir | success |
| `cmake --build --target kv_elastic_vram_test` + `ctest -R kv_elastic_vram_test` | **1/1 passed** |
| CMake configure, CUDA (`-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`), fresh dir | success |
| `generate.cpp.o` compile under CUDA (the touched engine source; **compile only, no run**) | clean (exit 0); the single warning (`unused variable 'w'`, `generate.cpp:17068`) is pre-existing and far from the hook |

The plan names no test module by name, so the module run was the one this change adds
(`kv_elastic_vram_test`). No existing test was modified. No GPU binary was run.

**Not run here (no ROCm / no GPU):** `tools/hip_syntax_check.py` needs a ROCm install (`/opt/rocm` is absent
on this box). The touched sources are portable C++ (the policy header has no vendor code; the hook uses only
standard library + existing engine APIs) and `generate.cpp` was compile-checked under CUDA; the HIP syntax
check is left to a box with ROCm (listed for the manager below).

---

## Open questions

1. **The mechanism (the main one).** The window's VMM backing is the `qsa_state_init` design change in the
   spec above. Until it lands, the feature reports but does not grow. Should the follow-up implement it, or is
   a smaller first cut (grow only the solo session's window, leave `--batch` slots carved) preferable?
2. **The cap.** `grow_target` clamps to a cap; the plan does not say whether the cap is the full
   `--max-context` window or a fraction of the free VRAM. A full-context cap would let one long conversation
   crowd out the others' borrow; a free-VRAM fraction keeps the K/V a borrower, never an owner. The A/B (item
   2/4 above) should settle it.
3. **The step size.** `SAGUARO_KV_ELASTIC_VRAM_STEP` defaults to 8192 cells (the elastic K/V's step). On a T4
   at int8 (~1 KB/cell/layer) that is a small borrow per settle; the manager may want it larger to cut the
   number of map/unmap rounds.
4. **Interaction with `--kv-grow` (mode 0).** This feature is the mode-1 (streamed) window. `--kv-grow` is the
   mode-0 (whole-K/V-in-VRAM) pool. They should not meet (a state is one or the other), but the A/B should
   confirm a mode-0 run is unaffected.
5. **HIP.** The policy and hook are vendor-neutral, but the mechanism's VMM calls (`vmm_chunk_new`,
   `VmmRange::map_range`) have a HIP path that only a ROCm box can syntax-check.

---

## GPU / card checks for the manager

- The step-4 A/B batch (correctness "same tokens", decode tok/s at 30K/100K/200K, the 100K read, solo + 2
  chats, short-context no-slowdown, burst-not-delayed, `SAGUARO_DEBUG_SLOT_GUARD=1`, VRAM accounting).
- `tools/hip_syntax_check.py` on the touched sources, on a box with ROCm.
- A full CUDA build + `ctest` in a fresh dir (this run compiled `generate.cpp.o` and ran the CPU test only).