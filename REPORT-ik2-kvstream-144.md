# REPORT-ik2-kvstream-144 - Inkling 2 on the model host: long chats with K/V in RAM (unit 5)

Branch `saguaro/q1-ik2-kvstream-144`, base `saguaro/q1-int-144` (merge-base `b3bd9858e0`). A REAL port: the window's
plan half and the serve half are on the shared code (`models/ik2`, `runtime/conv`'s Store, `app/model_host`, `serve/`);
the engine's half is the hosted path of `src/ik2` under `SAGUARO_IK2_HOSTED`. The old program's loop is never called or
wrapped, its own `--kv-streaming` ring is unchanged and stays the default (`HOST_DEFAULT` off, serve/families/ik2.py;
the hosted load passes it "off", src/ik2/ik2_main.cu:18839). CPU build and tests, CUDA build of the touched targets,
HIP `-fsyntax-only` of the whole tree; NO card, no model start (ref/RULES.md binds).

Commits, one per plan step:

- `32db364a46` - step 1: the window's cells and the RAM part in the plan, booked once.
- `3238f8d7df` - step 2: the engine reads the host's window through its staging pair.
- `c79027ae9c` - step 2: the windowed round-trip in ik2_store_test (the test that fails without the change).
- `8f8f1d84d7` - step 3: the serve side translates `--kv-streaming`.
- `30050b53de` - the window's load globals are the hosted build's alone (the CLI build left them unreferenced, #177-D).
- `0318a26a74` - the state in docs/design/IK2-ON-HOST.md (unit 5).
- `ce200250c6` - the ik2_main.cu line citations refreshed: this branch's edits to that file shifted every line in it,
  and the citations that point into it (mine and the earlier units') now name the current lines, each verified by its
  anchor's own text. Comment-only; one of them (the sm_70-class refusal's) was stale before this branch.
- (this one) - the report.

## The three plan items, with file:line

### 1. The window's cells and RAM part in the plan, booked once; off: byte-identical plan as before

**Done.** `models/ik2/ik2_spec.hpp`:

- `window_cells(cfg, ctx)` (:157-159): the window when `cfg.kv_window > 0 && cfg.kv_window < ctx`, else 0 - at or past
  the context there is nothing to slide, every cell stays in VRAM.
- `describe` (:318, :340-342): with the window on and **one card**, `kv_global` is declared `Tier::both` - the host's
  Store keeps its newest cells on the card and the older ones in the pinned host tier (runtime/conv's store.hpp window
  rule, the shape QFN's `--kv-resident`, GLM's `glm-kvwindow` and mm3's K/V window run). Under a pair it stays
  `Tier::vram`: the window is one card's, and the old engine refuses `--tp` with `--kv-streaming` on
  (src/ik2/ik2_main.cu:12486).
- `caps.kv_host_tier = true` (:304): the host's own rule (app/model_host/host_main.cpp's `resolve_window`, :596-627)
  may take the window where the whole context does not fit beside the experts, as it does for QFN, GLM and mm3 - and
  the host's explicit `--kv-window` requires it (host_main.cpp:964-967: a family without the host tier is refused),
  with the Store's window set from it (:1096).
- **Booked once, at the load** (the plan's "booked once"):
  - VRAM - the engine's staging pair: `work_bytes(..., window)` (:234) adds `2 * ctx * KD * max(1, kv_value_bytes())`,
    the same figure the engine's own `--kv-streaming` books as the swing visit's VRAM (ik2_main.cu:12927's `vis_b`):
    one visit's K and V over the whole context. `ik2_model.cpp` (:43-51) passes the window to it and to `host_keep`.
  - The card - `host_keep` (:270-279) counts a `Tier::both` part at `min(ctx, window)` cells, not the context's, so the
    engine is left that much less to keep free.
  - The host's plan - `card_demand` (app/model_host/host_plan.hpp:109, :135-167) books the window's cells on the card
    (`device_window_bytes_per_token`) and the whole K/V in the pinned host tier (`device_pinned_bytes_per_token`);
    ik2_host_test.cpp:444-452 checks exactly this ("the window's cells and the RAM part are booked once").
  - The placement note (:377-380): "the newest N cells of kv_global on the card, the older ones in host RAM (the engine
    reads them through the split; the staging pair is booked in the work buffers)".
- **Off = byte-identical**: `window_cells` 0 → `kv_global` `Tier::vram`, `work_bytes` and `host_keep` as before,
  `card_demand`'s windowless figures (`device_kv_bytes_per_token`, `kv_resident_cells` 0) - ik2_host_test.cpp:453-455
  ("the window off: every cell in VRAM, as before this unit").

### 2. Steps, verify windows, reads, park / restore / checkpoint with cells in RAM

**Done.** The engine's streaming reads, ported onto the host's windowed parts - quoted from src/ik2 as the plan asks.

**What is ported** (the port's own note, src/ik2/ik2_main.cu:2928-2941): the engine's own `--kv-streaming` answers a
host visit with its staging pair for a prompt chunk - "a prompt chunk's attention over a host visit reads every row
many times - its rows so far, this chunk's included, go to the VRAM staging pair first, the kernels then read those"
(the copies at run_layer_attn, :3178-3197, the globals at :963) - and with its ring for a token (fast_token_launches:
"the streamed visits' rows this token reads, a slot of the ring ... the copies ahead of the kernels"). The window's
newest cells are already on the card, so the ring's pipelining has nothing to win here and **one staging pair serves
every read**: the host tier's rows [0, split) copied over the bus, the card's rows [split, n) copied from the window,
the kernels reading the pair. The engine's own ring and swing are NOT run on the host path (the hosted load passes
`--kv-streaming` "off", ik2_main.cu:18839); the window's reads go through the staging pair read through the split.

- **The contract** (src/ik2/ik2_host.hpp:70-89): `VisitState` carries `hk`/`hv` - the host tier's K/V rows at position
  0 - and `split`, the first position on the card. The card's pointer sits `split` rows before its run (the store's
  layout rule, runtime/conv/tests/store_test.cpp's `cell_at`), so `pointer + p * row` is position p for every p - the
  engine's ring convention. `cap` is then `split` + the window's cells. A call's span stays within the window (the
  host's rule: store.hpp's window), **so a write never falls below split** (:74-75) - the engine never writes a host
  tier's row through the card's pointer.
- **The placement** (models/ik2/ik2_state.cpp:25-75): `visit_states` places a windowed visit - the card pointer split
  rows before its run, `hk`/`hv` from the host region, the cap and the need check over `split` + the card's cells.
  Refusals by name: a window under a pair (:29, "the K/V window is one card's, and a pair runs tensor parallel"), a
  host tier smaller than declared (:37).
- **The engine** (src/ik2/ik2_main.cu):
  - `StagedRows` / `stage_visit` / `unstage_visit` / `stage_write_back` (:2942-2978): the copies above; the write-back
    returns the rows the preps wrote into the pair to the card's window (the block and token paths stage before their
    preps, so the window holds them for the next call). A visit without host rows (split 0 - the engine's own
    streaming, a sliding visit, a chat inside its window) is left alone.
  - Prompt chunks: `run_layer_attn` stages a host visit's rows before the preps (:3187-3190) - the preps write the
    chunk's rows into the pair, so the copies include them and no write-back is needed. The group-attn exclusion
    ("a short window reads the host rows once, in place", :3179-3180) does not hold for them: their host tier's rows
    are not behind the card's pointer (:3182-3185).
  - The token path: `fast_token_launches` stages before the preps (:5610, the rows [0, qpos + 1)) and writes the
    token's row back after the attention (:5662-5663).
  - The verify window path: `fast_block_launches` stages after `wp_lap(T, 0)` (:8422, the rows [0, pos0 + T)) and
    writes them back before `wp_lap(T, 1)` (:8561-8562).
  - Graphs: a conversation with host rows skips the token and window graphs (:7839, :8758) - the copies follow the
    position, launched as they go, never recorded (`g_hhost`, set by `hosted_bind` :18493).
  - The load: `--kv-window` (:12395, the hosted load passes it, :18842), the staging pair allocated at the first visit
    over the context's rows (:13544-13551, the line "ik2: K/V window: the staging pair %.0f MiB (the context's rows,
    both tiers)"), `hosted_bind` carries `hk`/`hv`/`split` over (:18463-18494), the pair refusal (:18824-18828).
  - `hosted_run` falls back to per-row steps when a row has host rows (:18789-18797): `par_step`'s slot caches are the
    engine's own and do not read through the split; `hosted_row` reads the window too - the answers are the same, the
    shared step's gain is not (a known gap, below).
- **Park / restore / checkpoint with cells in RAM**: the Store's own rule (runtime/conv/src/store.cpp, pre-existing):
  `slide` puts the oldest cells in the host tier, `park` keeps a windowed part's host tier in place, checkpoint and
  save carry both tiers. Tested end to end below - the conversation grows past the window, slides, and every value
  survives a checkpoint + restore, a park + make_resident and a save read back by a new store. The host's generic
  window rule rides with it: a family with a `Tier::both` part keeps a read's span within the window's half - the
  chunk is capped at `window / 2 - (1 + draft) - 1` (host_main.cpp:963, :976, :1104-1107) - which never bites at
  ik2's default chunk (2048) and any reasonable window.

### 3. The serve side translates --kv-streaming. NEVER a layout that streams on all four of mangonel's cards in lockstep

**Done.**

- `serve/families/ik2.py` (:42-47): `--kv-streaming` becomes a HOST_WAY note, as GLM's and mm3's are: "the model host
  slides its own K/V window - the family's kv_global is the host's windowed part ...; the engine's streaming ring is
  not run here, and the host's own rule sizes the window (app/model_host/host_main.cpp's resolve_window) - this flag
  does not". The host's own rule (`resolve_window`, host_main.cpp:596-627, `kAutoWindow` 32768) takes the window where
  the whole context does not fit beside the experts; the flag changes no figure, and no `kv_window` key or
  `--kv-window` flag is emitted for it.
- **The window is one card's - refusals by name**:
  - `--kv-streaming on` with a pair (tp2 or two cards): refused (serve/families/ik2.py:194-202) - the engine refuses
    `--tp` with `--kv-streaming` on (ik2_main.cu:12486) and the hosted load refuses a window with a pair
    (ik2_main.cu:18826), so a pair runs without it.
  - More than one socket pair (mangonel's four cards): the card-count refusal above it already stands ("--gpus N: the
    model host runs Inkling 2 on one or two cards", serve/families/ik2.py:189), and the family's own layout refuses a
    four-card host run by name ("layout single takes 1 card(s), 4 named", ik2_spec.hpp:200) - a four-card config never
    reaches the window, and no layout streams on all four cards in lockstep.
- `serve/test_ik2_host.py` (:147-168, new): on/auto/off on one card each translate to the note (no `kv_window` key,
  no `--kv-window` flag); a pair and four cards refuse `--kv-streaming on` by name. The kv-streaming line is out of
  the named-refusals list (it is translated now, not refused).

## Tests (no GPU, no card)

The plan's "one that fails without the change": `ik2_store_test`'s `round_trip_window`
(models/ik2/tests/ik2_store_test.cpp:117-160). On the base it fails twice over: it cannot build (`ModelConfig` has no
`kv_window`), and `visit_states` refused a split ("K/V rows in host memory are not read on the host path yet", the
base's ik2_state.cpp:23). The placement's own rule was found the hard way while writing it: writing every position
through the card's pointer underflows the heap below the split - the host tier's rows are not behind `k`/`v`. The
test's `touch()` (:50-56) now writes them through `hk`/`hv`, mirroring the engine's rule, and the engine itself never
writes below split through the card's pointer (ik2_host.hpp:74-75).

CPU, one module at a time (scratch/build-cpu, `-DMAYA_ENABLE_CUDA=OFF`):

- `ik2_host_test`: **414 checks, 0 failed** - the window's plan (:425-455: `kv_global` `Tier::both`, the same bytes a
  cell, every other part as before; the staging pair booked in the work buffers; `host_keep` at the window's cells;
  `card_demand`'s window cells and RAM part booked once; the windowless figures as before this unit), the windowed
  visit placement (:80-113: cap and split, the card pointer split rows before its run, the host tier's K/V runs, a
  sliding visit has no window), and the refusals (a window under a pair, a window at the context = no window, the
  pair's `kv_global` stays `Tier::vram`).
- `ik2_store_test`: **53 checks, 0 failed** - `round_trip_window` f16 and fp8 (:179-184): a conversation of 96
  positions over a 32-cell window slides (the split checked), the values written through `visit_states` - the host
  tier's rows through `hk`/`hv`, the card's through `k`/`v` - survive a checkpoint + restore, a park + make_resident
  and a save read back by a new store; the window's position (draft_meta) survives the park and the save.

serve/ (Python, `/opt/llm/saguaro/.venv/bin/python -m unittest`, one module at a time):

- `serve.test_ik2_host`: **12 tests, OK** (the new translation test above).
- Regressions, one at a time: `serve.test_model_host` + `serve.test_ik2_host` (80 tests OK, 59 skips - it needs its
  toy host binary, which ctest sets; unchanged), `serve.test_models` (72 tests OK).

CUDA (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_IK2=ON`, scratch/build-cuda): `ik2_engine`,
`ik2_model`, `saguaro-ik2` build, no new warnings (the pre-existing `#128-D`/`#177-D` only).

HIP: `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml <the pinned llama.cpp> --arch
gfx1100 --build-dir scratch/hip-syntax`: the sweep ran to completion and passed - app 2/2, engines/qfn 284/284, ggml
56/56, models/ 90/90, runtime/ 35/35, scratch 6/6, src/ 204/204, tests/ 76/76, tools/ 2/2, "HIP compiles clean for
gfx1100". (ref/RULES.md stops the sweep after the touched files; here it completed - strictly more than asked.)

## The card tests (exact commands, one T4 first)

None ran - no card in this worktree. The full ordered list is docs/design/IK2-ON-HOST.md's "The card tests, in order
(one T4 first)"; the window is its **step 3's run with `--kv-window` added** - step 3's host baseline is the reference
the window's answers are compared with:

    cmake -S . -B build-t4 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DSAGUARO_HOST_IK2=ON -DMAYA_BUILD_TESTS=ON
    cmake --build build-t4 -j6 --target saguaro-model saguaro-ik2 ik2_card_test

1. **The baseline, no window** (step 3):

       build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 --parallel 2 \
           --max-context 65536 --cells 2048 --serve

   Pass: the answers, whole; the load's placement figures against the plan's booked ones.
2. **The window** (this unit):

       build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0 --parallel 2 \
           --max-context 65536 --cells 2048 --kv-window 32768 --serve

   Pass: the host's line "[host] K/V window: 32768 of 65536 cells a chat on the cards, older ones in host RAM (...)"
   (host_main.cpp:979-980); the engine's line "ik2: K/V window: the staging pair <N> MiB (the context's rows, both
   tiers)"; the plan's window figures (the placement note: the newest 32768 cells on the card, the older ones in host
   RAM); a conversation grown past 32768 tokens slides - its oldest cells move to the host tier (store.cpp's slide,
   the split rising) - and its answer stays whole and equals the baseline's greedy answer token for token - the host
   verifies every token, so a flip is a finding, not noise; the staging pair's VRAM lands as booked (`work_bytes`'
   figure).
3. **The refusals**:

       build-t4/saguaro-model --pack <ik2-IQ3_XXS.gguf> --family ik2 --devices 0,1 \
           --max-context 65536 --cells 2048 --kv-window 32768 --serve

   refused by name ("the K/V window is one card's, and a pair runs tensor parallel: it cannot be shared there",
   ik2_main.cu:18826-18828); a four-card run refused by name ("layout single takes 1 card(s), 4 named",
   ik2_spec.hpp:200 - the family's layout stands above the window).
4. **The server path** (`SAGUARO_IK2_HOST=1`): a config with `"--kv-streaming": "on"` on one card starts on the host
   with the HOST_WAY note (no `--kv-window` flag - the host's rule sizes it); the same config on a pair refuses by
   name. The window itself is exercised on the server path through the host's own rule, where the whole context does
   not fit beside the experts: the load windows it and the answers hold.

## Known gaps (honest)

1. **No card ran; no model start.** Every card figure above is the plan's / the measurement's, not measured here. The
   card tests are listed above and in the design doc; `HOST_DEFAULT` stays off until they pass (the plan's rule).
2. **`hosted_par` (par_step) is not ported for windowed rows**: a row whose K/V stand in the host tier runs alone
   (ik2_main.cu:18789-18797) - several chats in a step lose the shared-step gain while windowed. The answers are the
   same; `par_step`'s slot caches are the engine's own and do not read through the split, and porting it is a later
   unit's work.
3. **The engine's streaming ring / swing / `--kv-resident` are not used on the host path**: one staging pair serves
   every read, with no pipelining - a prompt chunk's attention over a host visit reads every row many times and the
   copies are synchronous on the engine's stream. The engine's own ring overlaps the copies with the attention; the
   window does not (yet).
4. **The staging pair is allocated whenever the window is on** (the context's rows, both tiers, ik2_main.cu:13544-
   13551), even if no conversation ever slides past the window - a short-chat start books the pair's VRAM without
   needing it. The plan books it too (`work_bytes`), so the figures agree; the VRAM is simply reserved.
5. **`kv_global` stays `Tier::vram` under tp2**: the window is one card's; a pair runs without it, and
   `--kv-streaming on` with a pair is refused by name (serve side and load side).
6. **`SAGUARO_IK2_KV=q4` stays refused on the host path** (ik2_main.cu:13539) - the staging pair books f16 or fp8
   rows only.
7. **The host's own auto rule windows only where `ctx > 32768`** (`kAutoWindow`, host_main.cpp:596) **and the whole
   plan does not fit beside the experts**; `--kv-streaming` alone does not size the window (the note says so). A host
   run that wants the window explicitly passes `--kv-window` (the host binary's own flag, host_main.cpp:210).
8. **`caps.kv_host_tier = true` is declared for the family**: the host's own rule may window a tight ik2 config even
   without `--kv-streaming` (the QFN/GLM/mm3 shape). "Off = byte-identical plan" holds when no window is in effect
   (`window == 0`); with the auto rule's window the plan differs from the pre-unit one by design - that is the point
   of the rule.
9. **The full server-level window path** (server → host → engine → a slid conversation's answer) is not exercised
   offline - it needs the host binary and a card (card test 4 above).

## What is NOT done / not touched

- `saguaro-ik2` (the old program): untouched, stays the default. Its `--kv-streaming` ring and swing are the CLI's own
  and unchanged; the host path never runs them.
- The CPU lane (unit 4), expert pairs / four cards (unit 6), Metal (unit 8): not this job; the design doc's table says
  so.
- `par_step` over windowed rows (gap 2): a later unit.
- No new `SAGUARO_*` environment reads were added (`--kv-window` is a host/engine argument, the window a config
  field), so config/env_reads_allow.txt / docs/SETTINGS.md need no row.