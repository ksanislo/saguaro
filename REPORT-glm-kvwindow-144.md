# REPORT-glm-kvwindow-144 — GLM-5.3-Flash on the model host: K/V window (unit 5), read-beside (unit 7)

Branch `q1-glm-kvwindow-144`, base `q1-glm-draft-144`. No card, no model start: CPU build and tests, CUDA
(nvcc 13.1, arch 90) and HIP (gfx1201) compile of every changed file. `ref/RULES.md` binds; the old program
(`src/program/generate.cpp`, `saguaro-glm`) is never called or wrapped and stays the default.

## Done

Three commits, each compiling and CPU-tested, feature-OFF byte-identical everywhere.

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

### Verification done here

- CUDA: the five changed objects compile clean (nvcc 13.1, arch 90, `-j6`); `glm_kv_stream_parity.cpp` (which
  calls `gf::mla` with the defaults) compiles clean.
- HIP: `scratch/hip_check_changed.py` — one `tools/hip_syntax_check.py` configure (rocm-7.1-syntax +
  llama.cpp-3cf03257, gfx1201), then `-fsyntax-only` on exactly the changed files: **5 of 5 clean**.
- CPU: `glm_model.cpp` recompiled against the `RowSeq` change; the five modules pass one at a time:
  `glm_kvwindow_test 24/0`, `glm_host_pack_test 78/0`, `glm_spec_test ok`, `glm_draft_test 38/0`,
  `glm_mem_route_test ok`.
- Fail-without-change proven for step 1: reverting `glm_pack.hpp` → `glm_kvwindow_test: 22 checks, 8 failed`,
  exit 1; restored, 24/0. (Steps 2-3 are engine reads; their fail-without-change is the card's KL test below —
  on CPU there is no kernel to run.)

## Not done (honest)

1. **The prompt path (step 4 of the original estimate).** `prefill_begin` sets `v.dsa_lat = m->dsa_lat_`
   (src/core/glm_prefill.cu:4686, the windowed run) and `v.kv = m->kv_` (:4683). With the window on,
   `refused_switch()` rejects `SAGUARO_GLM_KV_RESIDENT`, so `kv_ == nullptr` and the prompt path takes
   `lat = V.state + V.dsa_lat[il]` (glm_prefill.cu:2836) through `glm_batch.cu`'s kernels with no two-tier read.
   A prompt **within** the window (split stays 0 through prefill) works end-to-end; a prompt **past** the window
   size would read host-tier positions wrong with the window on. The fix is large (~280 lines: two-base reads at
   ~12 latent sites in `glm_batch.cu`, shared with the old program, or a two-region `kv_stage` copy) and can
   only be checked on a card; it was left out rather than half-done.
2. **Unit 7 — read-beside-decode.** `reads_beside()` / `read_begin()` over the prompt path's View: ~500 lines
   across `glm_model.cpp`, `glm_prefill.cu` and the host loop's driver, entangled with the kv_stream mechanism
   that unit 5 replaces. Not started.
3. **No full link.** Only the touched objects were built (a full `ninja glm_model` exceeds a 600 s budget);
   every known caller of the changed signatures was recompiled, so link failure is unlikely but unproven.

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

    ninja -C <cuda-build> maya_kernels maya_engine glm_kv_stream_parity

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
4. **Store's host tier is device-readable**: `Store::pinned()` returns false for `Tier::both` and
   `runtime/conv/src/store.cpp` allocates the host tier with `alloc_pinned` — whether a kernel can read those
   rows device-side (zero-copy, as mm3 does) is unconfirmed without a card. If it cannot, step 3's in-place
   read must become a copy into VRAM; this is the first thing to check.
5. The prompt path within the window (a prompt ≤ window − span cells) with the window on, end to end.

## Known gaps

- Prompt past the window size reads host-tier positions wrong with the window on (step 4 above); the fix is
  scoped but card-only.
- Unit 7 not started.
- Window-ON reads are compile-checked only; every runtime invariant above is the manager's.
- v70 one-pass (`mla_split_attend`) refuses `split > 0` and falls through to the split kernels — correct, but
  slower on Volta-class cards; the fast path can be threaded later if measured.
- The Store's host-tier device-readability question (item 4 above) is the one design assumption of step 3 not
  yet proven on hardware.