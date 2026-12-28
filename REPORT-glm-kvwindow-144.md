# REPORT-glm-kvwindow-144 — GLM-5.3-Flash on the model host: K/V window (unit 5), read-beside (unit 7)

Branch `q1-glm-kvwindow-144`, base `q1-glm-draft-144`. No card, no model start: CPU build and tests, CUDA
(nvcc 13.1, arch 90) and HIP (gfx1201) compile of every changed file. `ref/RULES.md` binds; the old program
(`src/program/generate.cpp`, `saguaro-glm`) is never called or wrapped and stays the default.

## Done

Nine commits: the original three steps (unit 5's declaration, the engine host path, the reads across the split)
plus their doc/report commit, then the fix round — the review's FF-1, FF-2, M-1, L-2 as four commits (labelled
steps 4-7) and this doc/report update (step 8) — each compiling and CPU-tested, feature-OFF byte-identical
everywhere. The review's two FIX-FIRST findings are both written: the prompt path crosses the split (step 4) and
unit 7 reads beside answers (step 5).

### Step 1 — the declaration (`5934d1d59b`)

`describe_placed()` (models/glm/glm_pack.hpp) no longer clears `caps.kv_host_tier`: the kv part is created
`Tier::both` (`part("kv", c, c.dsa * kv_row_bytes(g), 0, -1, Tier::both)`), the Store's windowed part, exactly as
`describe()` and glimmer / mm3 declare it. The indexer's pooled keys, the drafter's rows and the rings stay
`Tier::vram` whole-context — the indexer scores every completed pool a token (`glm_rows.cu`'s `dsa_score` reads
them all), and at 128 B a position a layer they are an eighth of the latent rows. `bind()` says the window on its
load line (RULES 1.4.1's one line). New `glm_kvwindow_test` (24 checks); `glm_host_pack_test` grew two
declaration assertions.

### Step 2 — the engine host path (`a06e4d213f`)

The conversation's window reaches the engine: `HostState` carries `lat_host` / `split` / `lat_cells` /
`host_cells` beside the indexer cells (include/saguaro/core/glm_model.hpp:544-545); `row_regions()`
(models/glm/glm_model.cpp) validates the windowed `PartView`; `host_open` (src/core/glm_host.cu) offsets each
DSA layer's latent run by `-split` — a position `p >= split` lands at `p - split` in the card's window — and
records the host-tier run's base per layer (`dsa_lat_host`, absolute position). `host_use` swaps them with the
rest of the binding. The graph fingerprint carries the window's shape (`lat_host`, `split`, `lat_cells`), so a
grown or slid window drops the captured graphs. `split 0` / `lat_cells == cells` is the offset before the
window: byte-identical.

### Step 3 — the reads across the split (`f3b257d290`)

The two-tier latent read: a cell's row comes from the host's pinned region when its position is below the
window's split, from the card's window otherwise — both bases indexed by absolute position, step 2 having
offset the card's run by `-split` so one base choice per cell serves both.

- `src/kernels/cuda/glm_fast.cu`: `lat_base(lat, lat_host, split, cell)` picks the base (`lat_host` only when
  `split > 0 && lat_host != nullptr && cell < split`, else `lat`); `lat_any` and the direct FP16 / INT8 / uint4
  reads go through it. The write path (`lat_put`) is untouched — a new token's row is always at or above the
  split. The window threads the five attention kernels (`mla_kernel`, `mla_attn_kernel`, `mla_split_kernel`,
  `mla_split2_kernel`, the tensor-core `mla_split_mma_kernel`, whose `MlaToks` now carries a per-token
  `lat_host` + `split` for `mla_attend_rows`'s different-sequence rows while `mla_attend_batch`'s one-sequence
  tokens use the launch-level pair). `mla_split_attend` refuses the window's v70 one-pass (glmb reads the card's
  cache only) and falls through to the split kernels that read the host tier in place.
- The entry points `mla` / `mla_attend` / `mla_attend_batch` / `mla_attend_rows`
  (include/saguaro/kernels/glm_fast.hpp) take the pair as trailing arguments defaulted to null / 0, so every
  pre-window caller — the old program's, `glm_kv_stream_parity`'s — compiles to the bits it did.
- `RowSeq` carries `dsa_lat_host` / `lat_split` (src/core/glm_rows_state.hpp); all four binds in
  src/core/glm_host.cu (`host_issue`, the window bind, the two draft binds) set them from the `HostConv`;
  `fast_dsa` / `rows_dsa` / `fast_dsa_window` pass them on — the model-member paths guarded by
  `host_split_ > 0` and a non-empty `dsa_lat_host_`, so the old program (`host_split_ 0`) reads `lat` alone.
  The null guard is what makes the NextN block safe: its `dsa_lat_host[mtp_il_]` is null (its latent run is not
  `-split`-offset), so it keeps reading its full cache.

### Step 4 — the prompt path (the fix round; review FF-1)

`prefill_begin` captured the windowed `V.dsa_lat` into the prompt path's View with no host tier beside it, so a
prompt position below the split read (and wrote) before the layer's window region. The View now carries the host
tier's per-layer run (`dsa_lat_host`) and the split; `glm_batch.cu`'s `lat_base` picks the base per cell exactly as
`glm_fast.cu`'s does, and every latent site goes through it: the ten prompt attention kernels (the F32 16-head, the
tiled F32, the tensor-core tc / tc2 / tc_reg / mma / v70 ones and the HIP wmma / wmma2 / mfma twins) read a cell's
row from either tier, and `dsa_prep` writes a position below the split to the host's pinned region
(`win_host` / `win_split` on `DsaPrepArgs`). The write below the split is a device write to the host tier — the
same device-reachability assumption as step 3's in-place read (card invariant 4, reads and writes alike).
`mla_attn` / `mla_attn_f16q` / `mla_attn_wmma2` take the pair as trailing arguments defaulted to null / 0, so
every pre-window caller compiles to the bits it did; the NextN block's caches are the drafter part's (VRAM whole,
never windowed) and stay untouched.

### Step 5 — unit 7, reads beside answers (the fix round; review FF-2)

`Model::reads_beside` / `read_begin` / `read_landed` / `read_finish` (models/glm/glm_model.cpp): the read runs
through `prefill_begin`'s background on a thread of its own while the steps go on — the View keeps the read's
layout apart and the plan lock the pool's staging, as the old program's Reader has always done. `read_finish`
joins the read, settles the steps under way (`host_quiet` — the lent tail goes back with nothing in flight),
finishes the prompt path (`prefill_finish`), and writes the row's position mark to the read's own regions — the
engine's new `host_read_end` (src/core/glm_host.cu): the read ran beside steps, so the bound row (`state_`) may be
another conversation's by the read's end, and the mark goes to the regions the read was bound with, at the position
`prefill_finish` left (a failed read's states stand anywhere, `-1`, as `host_unbind` does). The chunk's last token —
whose logits the prompt path leaves — then goes through the step with the row re-bound at the position the read left
it at. A chunk the prompt path takes not (a few tokens) is read here and now, as `prefill()` reads it, and ends no
answer.

### Step 6 — the window's layout under a CPU test (the fix round; review M-1)

The arithmetic the change turns on — `row_regions`' bounds, `host_open`'s `-split` offsets, the two-tier reads'
base choice — was exercised by nothing in-tree and compile-checked only. It now lives in one place,
`include/saguaro/core/glm_kv_window.hpp`: `window_why` (the bounds `row_regions` and `host_open` check, the reason
with the numbers), `window_card_run` / `window_host_run` (the per-layer offsets), `window_tier` / `window_cell`
(where a position's row lives), `window_base` (`lat_base`'s base choice — both `lat_base`s delegate to it).
`glm_kvwindow_test` checks all of it on the CPU (219 checks): a windowed view per validation branch, the `-split`
offsets re-derived per layer and per position, the base choice at the split's edges.

### Step 7 — the family's tests take their `/tmp` folders down on every way out (the fix round; review L-2)

`glm_host_pack_test` and `glm_draft_test` removed their made-up pack folder only on the normal path (`ref/RULES.md`
12-28 asks for every folder and file a test makes in `/tmp` to be removed, also when the test fails); a CHECK
failure does not abort, so the removal ran there, but an exception would skip it. Both now take the folder down on
every way out — an RAII guard whose destructor runs on a throw too — as `glm_kvwindow_test`'s does.

### Verification done here

- CUDA: every changed target compiles clean (nvcc 13.1, arch 90, `-j6`): `maya_kernels`, `maya_engine`,
  `maya_prefill`, `glm_model`, `glm_kv_stream_parity` (which calls `gf::mla` / `gb::mla_attn*` at the defaults);
  `saguaro-model` and the old program's `saguaro-glm` link clean on top (the link gap below closes for this
  configuration).
- HIP: `scratch/hip_check_changed.py` — one `tools/hip_syntax_check.py` configure (rocm-7.1-syntax +
  llama.cpp-3cf03257, gfx1201), then `-fsyntax-only` on exactly the changed files: **8 of 8 clean** (the seven
  `.cu` plus `glm_model.cpp`; the new header has no HIP part of its own and rides along in the `.cu` entries).
- CPU: the five modules pass one at a time: `glm_kvwindow_test 219/0` (the declaration's 24 plus the window's
  layout section), `glm_host_pack_test 78/0`, `glm_spec_test ok`, `glm_draft_test 38/0`, `glm_mem_route_test ok`.
- Fail-without-change proven for step 1: reverting `glm_pack.hpp` → `glm_kvwindow_test`'s declaration section
  fails (8 of its checks, exit 1); restored, pass. (The engine's reads and the kernels' two-tier bases are
  card-side; their fail-without-change is the card tests below — on CPU there is no kernel to run.)

## Not done (honest)

1. **The prompt path's two-tier reads and writes are compile- and CPU-checked only** — the kernels' arithmetic
   (`window_base`, `window_tier`, `window_cell`) is unit-tested on the CPU (step 6), but no card has run a prompt
   past the window size across the split. The card invariant below (item 2 extended) is the manager's.
2. **Unit 7's read-beside flow is compile-checked only** — the thread dance, `host_read_end`'s mark placement and
   the last-token step have no card run; the invariants (a read beside steps lands the same tokens alone, a
   cancelled read ends at its end) are the manager's.
3. **The Store's host tier is unproven device-reachable** — `alloc_pinned` uses `cudaHostAllocDefault`
   (unmapped); whether a kernel can read **and write** those rows device-side (zero-copy) is the manager's first
   check. If it cannot, step 3's and step 4's in-place reads become copies into VRAM.

## Card memory booked in the plan

`card_demand`'s `Tier::both` branch (app/model_host/host_plan.hpp:161-167) books the windowed part as:
`kv_resident_cells = window` (:139), the window's cells on the card (`device_window_bytes_per_token`, and the
same again in `device_pinned_bytes_per_token` — the window is pinned on the card), and the part's **whole**
per-cell bytes in the host tier's total (`kv_bytes_per_token += p.bytes_per_cell`, :166). For GLM the kv part
is 1024 B a cell a DSA layer (F16, `kv_lora = 512`), the indexer stays whole in VRAM
(`device_kv_bytes_per_token`). `glm_kvwindow_test` asserts the booking with and without a window
(models/glm/tests/glm_kvwindow_test.cpp:168-176). No new buffer is allocated here beyond what the Store's
windowed part already reserves — unit 5 reads it in place.

## Family references (file:line)

- **mm3 — the two-base windowed read this port follows**: `models/mm3/mm3_spec.hpp:281` `layer_caches(...)`
  (K's and V's positions below the split in host memory, `split > 0`), `:186` `s.caps.kv_host_tier = true;`,
  `src/mm3/mm3_model.hpp:95` `struct HostKv` ("positions below it are in host memory instead (h*: pinned,
  mapped ...)"), called at `models/mm3/mm3_runtime.cpp:134`.
- **glimmer — windowed parts in use + read-beside**: `models/glimmer/glm_spec.hpp:226` `c.kv_host_tier = true;`,
  `models/glimmer/glm_model.cpp:2703` `reads_beside()`, `:2840` `read_begin(row, chunk, rc)`.
- **qfn — the read API's shape**: `models/qfn/qfn_host_engine.cpp:233` `reads_beside()`, `:260` `read_landed()`,
  `:263` `read_finish()`; `models/qfn/qfn_model.cpp:160-168` the model wrappers; `models/qfn/qfn_host.hpp:65-77`
  the virtual read API; `models/qfn/qfn_spec.hpp:303` `c.kv_host_tier = true;`.
- **nemochonk — a second family with the host tier**: `models/nemochonk/model/nc_spec.hpp:263`
  `c.kv_host_tier = true;`.
- **the host's own window machinery**: `app/model_host/host_main.cpp:963-977` (`--kv-window` requires
  `caps.kv_host_tier`, span capped at window/2), `app/model_host/host_plan.hpp:135-173` (`card_demand`'s
  windowed booking), `app/model_host/tests/toy_family.cpp:254,502-504` (the fake-card family runs windowed).

## Exact card test commands (for the manager)

Build (CUDA, from a configured tree; HIP via `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
--ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`):

    ninja -C <cuda-build> maya_kernels maya_engine maya_prefill glm_model glm_kv_stream_parity saguaro-model saguaro-glm

CPU tests (no card):

    <cpu-build>/models/glm/glm_kvwindow_test && <cpu-build>/models/glm/glm_host_pack_test
    <cpu-build>/models/glm/glm_spec_test && <cpu-build>/models/glm/glm_draft_test && <cpu-build>/models/glm/glm_mem_route_test

Card invariants (all of them are the manager's — none can run here):

1. `glm_kv_stream_parity --selftest` passes with the window on (it calls `gf::mla` at the defaults).
2. **KL across the split**: greedy generation, one seed, window on (say `--kv-window 32768`, a prompt long
   enough to push positions below the split) vs `saguaro-glm` at the same seed — identical token streams, then
   the usual greedy-KL discipline.
3. **A slide / grow drops the captured graphs**: a chat parked mid-answer across a window slide resumes without
   a graph replay error (step 2 put `lat_host`/`split`/`lat_cells` in the fingerprint).
4. **Store's host tier is device-reachable for reads and writes**: `Store::pinned()` returns false for
   `Tier::both` and `runtime/conv/src/store.cpp` allocates the host tier with `alloc_pinned`
   (`cudaHostAllocDefault`, unmapped) — whether a kernel can read those rows device-side (zero-copy, as mm3
   does) **and write them** (step 4's `dsa_prep` writes a position below the split there) is unconfirmed without
   a card. If it cannot, the in-place reads and writes of steps 3-4 must become copies into VRAM; this is the
   first thing to check.
5. The prompt path within the window (a prompt ≤ window − span cells) with the window on, end to end.
6. **A prompt past the window size** (step 4): same greedy-KL discipline as item 2 but the prompt itself longer
   than the window, so positions below the split are read from the host tier and written there by `dsa_prep` —
   identical token streams against `saguaro-glm` at the same seed.
7. **A read beside answers** (step 5): a chunk read while steps go on lands the same tokens as the same read
   with no steps beside it, and a cancelled read ends at its end (`read_finish`'s join leaves nothing in flight,
   `host_quiet` settled).

## Known gaps

- The window-ON reads, writes and the read-beside flow are compile- and CPU-checked only; every runtime
  invariant above is the manager's.
- v70 one-pass (`mla_split_attend`) refuses `split > 0` and falls through to the split kernels — correct, but
  slower on Volta-class cards; the fast path can be threaded later if measured.
- The Store's host-tier device-reachability question (item 4 above) is the one design assumption of steps 3-4
  not yet proven on hardware.
- The MTP block's drafter part stays unwindowed (VRAM whole, as before): its latent caches are the drafter's,
  not the conversation's window, and `dsa_lat_host[mtp_il_]` is null by design — a future windowing of the
  drafter would need its own two-tier handling.