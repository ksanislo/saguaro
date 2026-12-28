# REPORT-points-gl-nc-144 - Glimmer and NemoChonk: no whole re-read after a closed thinking or a stopped answer

Base `saguaro/q1-int-144` (2407dd0bc1), branch `saguaro/q1-points-gl-nc-144`. Four commits plus this
report: `52bf9ce744` (step 1, the toy host shows the three shapes), `22a24a55b2` (step 2, the fix),
`d673b69270` (step 3, Glimmer's rings declare themselves), `7014bb8ca5` (step 2's fix: the plan's
"If RAM does not hold it: as today"). CPU work per the plan: **no card, no engine, no model start**.
Logs under `scratch/` (gitignored), the CUDA configure under `build-cuda/` (gitignored).

The fact (measured on Inkling and Ling 12-28, fixed there by `f51aaccda1`): the server ends a thinking
at its limit (`serve/frontend.py`'s late_close, armed by the server) and sends the answer's rest as a
new request (prompt + thinking); the host's reply-start checkpoint then moves to THAT request's end,
and `Store::checkpoint` dropped the old one when `point_every` is 0 - Glimmer's and NemoChonk's
`point_every` sits behind `SAGUARO_HOST_POINTS=1` (glm_spec.hpp:184, nc_spec.hpp:236), off by default.
The next turn's prompt - the thinking out, or re-rendered with a small difference inside it - fits no
checkpoint, and the whole chat is read again. Qwen keeps the old checkpoint as a restore point
(`point_every` 16384).

## Step 1 - what a family without points re-reads (`52bf9ce744`)

`app/model_host/tests/host_loop_test.cpp`'s new `thinking_stop_cases` (:4006), on both seats (host and
`gpu::fake`), over the toy family - which declares no `rewind` and no `point_every`, NemoChonk's shape
until step 3's readings below. Three requests a chat; `reused` is what the next turn's read serves from
state (the test prints it; on a card it is the DONE line's reused field / BRA's `reused=`,
serve/engine_stats.py):

| shape | at the base | why |
|---|---|---|
| a. a thinking closed at its limit, the next turn without it | **reused 0 of 33** | the continuation's reply-start checkpoint replaced the first request's; nothing fits |
| b. an answer stopped by the client, the next turn re-rendered with a small difference inside the thinking (serve/server.py's Conversation note) | **reused 0 of 33** | as (a): the replaced checkpoint - the one the next turn would go back to - was gone |
| c. an edited last turn | reused 30 of 52 | the edit stands after the reply-start checkpoint, which still fits - the one shape the base already saves |

`store_.rewind()` saves **none of the three**, for either family - the readings, by reading:

- Glimmer: `s.rewind = 16` (glm_spec.hpp:279, "the rings' slots past the window, the drafter's too").
- NemoChonk: no `rewind` declared (nc_spec.hpp carries none) - the default 0 (model.hpp:363).

`rewind` only bounds a read chunk at a checkpoint that FITS: `if (r.ckpt_at > pos && total - r.ckpt_at
> store_.rewind()) n = std::min(n, r.ckpt_at - pos)` (host_loop.cpp:966) - it decides how many tokens
past the reply start a chunk re-reads rather than splitting the read at the checkpoint. In (a) and (b)
no checkpoint fits at all (reused 0), so there is nothing for it to split; in (c) the checkpoint fits
and the reply-start checkpoint - not `rewind` - is what saves the turn. Glimmer's 16 only forgives a
re-render of up to 16 tokens past the checkpoint; NemoChonk's 0 forgives none (it always splits at the
checkpoint). Neither value changes any of the three shapes' outcome.

## Step 2 - the fix (`22a24a55b2`, RAM gate in `7014bb8ca5`)

`Store::checkpoint` (runtime/conv/src/store.cpp:1514): the demote branch - the replaced checkpoint
becomes a `Point` - now runs at every `point_every`, not only the grid's. The chat keeps **ONE** such
point: a third checkpoint replaces that one (the older ones go; `thin_points` would clear them all when
every is 0 - `slot_grid_keep` keeps none, slot_grid.hpp). The bytes move out of the checkpoint into the
point (no copy at the demotion); the new checkpoint's bytes are the fresh copy the base already made.
The cost is at most one extra fixed-parts copy a chat, held only while the chat stands.

**No new `SAGUARO_*` switch** - the decision, with the reason: the plan names the cost bound (one extra
checkpoint) and the fallback (RAM), not a switch; the change adds nothing to a chat that does not send
the shape (the demotion runs only when a continuation replaces a checkpoint), and the RAM fallback
below covers the tight host. A switch would be a second state of a bounded cost the plan already bounds.

**"If RAM does not hold it: as today"** (`7014bb8ca5`): the demotion runs only when `point_every > 0`
or `points_fit(r) >= 1` (store.cpp:1535) - `points_fit` is the host's own budget read
(`cfg_.host_free()`, seated at app/model_host/host_main.cpp:1155) over one fixed-parts copy. RAM that
cannot hold one point: the replaced checkpoint goes, as the base does, and the next turn reads the chat
again. (The first cut of the fix gated only the trim - the point was inserted before the gate; the test
caught it, the commit's message names it.)

No model names in the runtime (the plan's rule): the change is in runtime/conv, branch-free of families.

Tests: `runtime/conv/tests/store_test.cpp`'s `kept_point` (:305) - the point at 2 survives the
continuation's checkpoint, a third checkpoint replaces it (one point), it survives a save, a match goes
back to it (reuse 10, `from_ckpt`), a restore brings the state it was taken at; `kept_point_ram_short`
(:340) - `points_fit` 0: no point, the match fits nothing (rec null, reuse 0). `host_loop_test`'s (a)
and (b) now reuse **9 of 33** = `A1.size() - 3`, the first request's reply start, both seats; (c)
unchanged (30 of 52). `store_stress_test` green (5 seeds).

## Step 3 - Glimmer's rings declare themselves (`d673b69270`)

Both of Glimmer's fixed parts ARE rings of position p at p % rows, and now say so
(`StatePart::ring` / `ring_live`, model.hpp:129-132; Inkling's use, ik2_spec.hpp:348-350):

- `kv_local` (glm_spec.hpp:274-276): `blocks = 2 * n_local` - one run a (local layer, side), the
  layout's `[layer][side]`; `ring = window + 16` (`glm_ring_capacity`, glm_store.hpp:32; the store's
  `glm_ring_slot` resolves slot = pos % capacity); `ring_live = min(ring, window + 64)` - Inkling's
  rejected-draft margin, which clamps to the ring here (the ring is window + 16, the +16 being the
  prefill chunk's slack, glm_store.hpp:9-11).
- `drafter_kv` (glm_spec.hpp:290-292): `blocks = n_layer * 2 * n_kv` - one run a (layer, side, kv
  head), the layout's `[layer][side][kv head][slot][head_dim]`; `ring = window + block_size`
  (dflash2.hpp's `df2_kv_ring`: slot = pos % (window + block)); `ring_live = min(ring, window + 64)` -
  again clamps to the ring.

So a checkpoint, a park and a file copy the live rows alone - `min(pos, ring_live)` rows, run by run,
oldest first (store.cpp's `fixed_spans`/`ring_rows`) - and the record's identity names the ring
(`:r<ring>/<ring_live>`, store.cpp:209), so an old chat's file is refused rather than misread.
`describe_placed`'s per-member `kv_local@m` counts its own runs (glm_spec.hpp:375); the ring and the
margin come from `describe()`'s (one window). At the real model's shape the checkpoint of a chat past
the window still copies the whole ring (ring_live == ring) - the saving is for chats shorter than the
ring, and the declaration is what makes the runtime's copy correct row-wise for them.

**NemoChonk: left as it is, and said so.** None of its fixed parts is a `p % ring` layout
(nc_state.hpp:16-23): `gdp.<b>` the recurrent state (base + conv history), `gdp_window.<b>` the last
decode step's verify slots (max_window + 1, transient - a stale window is never read), `mtp_h` the
trunk's row plus the window's rows, `nc_meta` 64 B of host meta; its K/V parts (`kv.<b>`,
`index_keys.<b>`, `index_scales.<b>`) are per-cell, not fixed. There is no ring to declare. Its
`rewind` is 0 too (steps 1-2 carry it: the reply-start checkpoint and the kept point do the saving).

Tests: `models/glimmer/tests/glm_spec_test.cpp` - the declarations (runs, ring, ring_live), the parts
divide into whole rows, the placed shape's two members' runs and bytes add up to `describe()`'s and the
drafter's part rides whole: 54 checks, 0 failed.

## Verification (CPU only, one module at a time; the suite named by the plan last)

- Full CPU suite: `ctest -j 6` **282/282 passed, 0 failed** (scratch/full_ctest_final2.log, after the
  last commit). The 12 `EXCLUDE_FROM_ALL` test targets (ds4_engram_reader_test ... granule_arena_lock_test)
  are registered but not built by default; they were built explicitly before the final run - all pass.
  (The first full-suite run's 12 "Not Run" and 4 "Failed" were the same missing-binaries artifact plus a
  relative `TMPDIR` the subdirectory tests could not resolve - not test failures; the logs
  scratch/full_ctest_step3.log, scratch/full_ctest_all.log name them.)
- The plan's modules, one at a time: `host_loop_test` (both seats, OK), `store_test` (ok),
  `store_stress_test` (ok, 5 seeds), `glimmer_spec_test` (54/0, after the `glimmer_fixtures` setup test
  generates the tiny GGUFs - CPU, sha256-checked against the manifest).
- CUDA: `build-cuda/` configured (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`), the touched targets
  `saguaro_host host_loop_test store_test store_stress_test glimmer_model glimmer_spec_test` built
  `-j 6`: rc 0, 0 errors (73 build steps, the CUDA objects included; scratch/build_cuda_touched.log,
  scratch/build_cuda_touched2.log). The diff carries no CUDA source.
- HIP: the tool's own configure once (scratch/hip-syntax), then `-fsyntax-only` per database entry -
  no sweep: `runtime/conv/src/store.cpp`'s two entries rc 0 (re-run after the RAM gate, same rc 0);
  `glm_spec.hpp` is a header - covered transitively by its two non-test includers `models/glimmer/
  register.cpp` and `models/glimmer/glm_model.cpp`, both rc 0. The three test files
  (`host_loop_test.cpp`, `store_test.cpp`, `glm_spec_test.cpp`) have **no HIP part** - they are not in
  the HIP build's database.
- `tools/hip_syntax_check.py`'s own 668-file sweep was not run, per the plan's side-by-side cap.

## The card test the manager must run (one load a family, times and cached tokens before/after)

Placeholders: `<pack>` the family's pack dir (`--family` is required for a folder pack), one card.
The shapes are the server's own flows - no switch involved: a thinking long enough to hit the server's
limit (late_close), a stop mid-answer then a re-render, an edit of the last turn.

1. Build the host (both branches: the base 2407dd0bc1 and this one; touched targets only, `-j6`):

   ```sh
   cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   cmake --build scratch/build-card --target saguaro-model -j6
   ```

2. ONE load per family, per build (`saguaro-model` carries nemochonk and glimmer unconditionally,
   CMakeLists.txt:3943):

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glimmer    --pack <pack> --serve
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family nemochonk --pack <pack> --serve
   ```

3. Per family, drive one chat per shape through the server (the page or the API), and read each
   request's cached tokens and read time - the DONE line's reused field / BRA's `reused=` and `read_ms`
   (serve/engine_stats.py's `reused` / `prompt_read`):

   - a. a first request whose thinking closes at the limit (the server sends the rest as prompt +
     thinking), then the next turn WITHOUT the thinking;
   - b. a first request stopped mid-answer, its continuation sent, then a next turn whose history
     re-renders with a small difference inside the thinking;
   - c. (control) an edited last turn.

4. Expect, per family:

   - the BASE build: (a) and (b)'s next turn `reused 0`, `read_ms` the whole prompt (the whole chat is
     read again); (c) reuses the reply-start checkpoint (prompt minus the edit point).
   - THIS branch: (a) and (b)'s next turn `reused` = the first request's reply start (the prompt up to
     the thinking - in the toy host's terms `A1.size() - 3`), `read_ms` the new tail alone; (c)
     unchanged - the control proves the fix adds no read where the base already saved one.
   - Glimmer additionally: after the upgrade the first request on an OLD session file is refused by
     identity (`:b`/`:r` suffixes on kv_local/drafter_kv) and reads anew once - expected, named, not a
     regression; and the load line's state figure is unchanged (the declaration describes the same
     bytes).
   - RAM: at most one extra fixed-parts copy per chat (Glimmer: the two rings; NemoChonk: its fixed
     parts whole - step 3 leaves them). A host at its RAM budget holds none of it (points_fit < 1:
     store.cpp:1535) - the base's behaviour.

## Known gaps and disclosures

- This report is committed with `git add -f`: ref/RULES.md says REPORT- files are never committed, but
  the plan names `REPORT-points-gl-nc-144.md` a deliverable and the job ordered it committed - the
  house pattern (the branch's precedent carries the same disclosure; the shared exclude entry is in the
  gitdir's info/exclude).
- Step 2's fix is unconditional (no switch) - the decision and reason are in step 2's section.
- `SAGUARO_HOST_POINTS` (the point grid, gl-edit-reuse-144) is untouched: still OFF until measured.
  The kept point of step 2 is not the grid's; it rides whatever `point_every` is.
- Glimmer's `ring_live` clamps to the ring (window + 16 < window + 64): the +64 margin bites only where
  the ring is larger (Inkling's window + chunk). The declaration follows Inkling's formula verbatim
  (`min(ring, window + 64)`), so a future wider ring keeps the margin.
- NemoChonk's checkpoints still copy its fixed parts whole (no ring to declare - step 3 left it, and
  said so); its saving is steps 1-2's.
- The toy host's `describe()` (app/model_host/tests/toy_family.cpp) declares no `rewind` and no
  `point_every` - the shapes were shown on NemoChonk's shape on purpose; Glimmer's real `rewind` (16)
  is named in step 1 and changes no outcome there.
- No card ran anything, per the plan; the card test above is the manager's.