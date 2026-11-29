# REPORT - G4: Hy4-Flash offers its native 1M context (Saguaro 1.2.5)

Plan: `PLAN-g4-hy4-1m.md`, on G3's branch (read `REPORT-g3-hy4-elastic.md` first: the host pin steps and the
VRAM doubling regions this plan builds on). The audit correction the plan opens with: Hy4-Flash's GGUF says
`hy_v4_flash.context_length = 1048576`, so the engine's clamp (`src/hy4/hy4_model.cu`, `o.max_ctx > g.context`
-> `g.context`) is already 1M and no RoPE extension is needed. What kept users at 131072 was the setup's menu
(`tools/hy4_fit.py`'s `CONTEXTS`), the page's slider (`serve/models.py`), and the rules that size memory for the
whole context: the fit's `need_gib` growth, the engine's plan estimates, and - biggest of all - the indexer's
pooled keys, one eager VRAM row per `ix_kpool` positions, which G3 left as it found it.

## What changed

### Step 1 - the menu and the fit read one elastic step, not the context

- `tools/hy4_fit.py`: `CONTEXTS = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]` (as DS4_CONTEXTS /
  MM3_CONTEXTS in `saguaro.py`, keeping Hy4's own 8K entry); a `START_STEP = 32768` constant naming G3's elastic
  start step; `need_gib()` now grows the cache only `up to` the step:
  `table[base] + max(0, min(ctx, START_STEP) - base) * 16640 / 2**30` - past 32K every context needs the same
  ~10 GB and the `fits` decision, the refusal line and the Models-page row stop moving with the ceiling.
  `layout()` is otherwise as measured: four equal small cards still get the 131K T4 layout, other cards 32K.
- `serve/models.py`: `HY4_CONTEXTS` follows the fit's list (the Context slider now reaches 1M);
  `CONTEXT_TESTED["hy4"]` stays 131072, so the dashboard marks the bigger picks "not tested yet" the way it does
  MiniMax past 256K - the card runs decide that number (manager).
- The engine's memory estimate, the same rule (`src/hy4/hy4_model.cu`):
  - `hy4_elastic.hpp` gained `el::charged_rows(max_ctx, elastic, step)` - one `host_step_cells` step of positions
    when the VRAM rows live as a reservation, the whole context when they are a real cudaMalloc (HIP,
    `HY4_KV_VRAM_ELASTIC=0`).
  - `Impl::kv_charge_cells()` / `vram_lazy()` read the switches; `ix_rows_bytes()`'s off-streaming branch charges
    `min(o.max_ctx, kv_charge_cells()) * rb`, so `dense_bytes`, `layer_bytes`, `tensor_split`'s `member_bytes`,
    the `--kv auto` INFO and every plan path see a context-independent cache.
  - `kv_reserve_rows` charges `gp.used` / `gp.vbytes` one step of rows instead of the whole reservation (the VA
    range is still the whole context, G3; only what the start claims for the layout is the step). The eager
    fallback's `gp.alloc` still charges what it really allocates.
  - the `--kv-streaming auto` RAM gate (`kv_ram_holds`) asks for **one step** of host rows
    (`kv_host_step_bytes()`, where G3's pin is elastic) instead of the whole context's - the figure that at
    262144 pinned ~5.5 GB at the load and reset a host (bench/hy4/RESULTS.md phase 3), and at 1M simply refused
    the context. The whole-context bytes still decide `--kv-spill` (the tier is how that RAM stays capped), and a
    NOTE now says plainly when a conversation at a deep context could out-pin the machine; the two
    `HY4_KV_MORE=1` gates ask for the step too.
- The promise the card test reads: 131072 and 1048576 charge the same bytes, so they place the same experts and
  load with the same memory. It is exact for rows, pools, the RAM gate and every estimate. (Note for reviewers:
  this does move 131K's own placement a little from pre-G4 - its pool charge drops from the context to a step,
  ~195 MB a GPU on the streaming T4 layout - G3 deliberately kept the whole-context charge to stay byte-equal;
  G4's rule replaces that choice, as the plan's step 1 says.)

### Step 2 - the last per-context buffer: the indexer's pooled keys are elastic too (`kv_reserve_pool`)

The audit (the plan's wording: every `--max-context` / `o.max_ctx` use in `src/hy4` is elastic or small). The
figures use the pack's shapes - `nix` indexed layers incl. the MTP block, `rb` bytes a row (G3: 672 B 8-bit,
1152 B F16), `ix_dim` a pooled row of `pool_b` bytes every `ix_kpool` positions; the byte counts below use the
Maya-S reading G3's worked example gives and the indexer geometry the pack contract carries (`ix_dim` 128,
`kpool` 4, 8-bit rows) - everything scales linearly with the pack's own `nix / ix_dim / kpool`:

| buffer | bytes a position | 131072 | 1048576 | after G4 |
| --- | --- | ---: | ---: | --- |
| `l.kv` rows, off streaming (a GPU, all indexed layers) | `nix x rb` = 20.8 KB (q8) | 2.73 GB | 21.84 GB | **elastic** (G3) and now charged one step: 0.68 GB at both; doubled regions back as written |
| `l.pooled` indexer keys (a GPU) | `nix x ix_dim x pb / kpool` = 2.0 KB | 260 MB | 2.08 GB | **elastic now** (was eager): `kv_reserve_pool` reserves `o.max_ctx / kpool + 1` rows of `ix_dim x pool_b` as the same VMM range, charges one step (65 MB at both), `kv_grow_pool` backs the groups a forward completes before `ix_pool` / `ix_score` name them (the shared `kv_grow_vmm` rule); HIP / `HY4_KV_VRAM_ELASTIC=0` keep the plain cudaMalloc and its whole-context memset |
| `gp.score` scratch (sub-batch x pools, one arena) | `kSub x 4 / kpool` = 64 B | 8.4 MB | 67.1 MB | eager - small (0.4 % of a 16 GB card); the score rows stride by `max_ctx / kpool + 1`, so it cannot prefix-grow |
| `gp.pslot` (a gather slot a position) | 4 B | 0.5 MB | 4.2 MB | eager - small |
| `pick_bytes` tail (union's slot list) | 4 B | 0.5 MB | 4.2 MB | eager - small |
| `l.hidx` (spill only: a slot number a position a layer) | `4 x nix` = 124 B | 16.3 MB | 130 MB | eager - small, and charged as allocated, so with `--kv-spill` on the placement still moves with the context (about a dozen experts a card between 131K and 1M) |
| host rows (`l.hrows`, streaming) | `nix x rb` | pin 0 at the load, ceiling 2.73 GB | pin 0 at the load, ceiling 21.84 GB | elastic (G3, unchanged): one granule per 32768 positions, given back by a warm-up |
| spill file (disk) | - | up to 2.73 GB | up to 21.84 GB | the file grows as the drive is written; the INFO's "up to" says so |
| `ring` / `l.tag` / `l.htag` / `l.ivg` | none | bounded by `n_swa + slack + chunk` | the same | no context scaling (`ring = min(o.max_ctx, n_swa + ...)`) |

Not buffers, but context-scaled behavior the audit turned up and left as is:

- `ix_split` (the tensor-parallel pick-sharing wire) needs `o.max_ctx / kpool < 65536` - a pool's number rides
  it in 16 bits. Past 262144 on a kpool-4 pack the members pick the old way: same picks, same answers, a little
  more per-chunk work. Said in `docs/HY4-FLASH.md`.
- `state_save` / `state_load`: the file's pooled section lands in the elastic rows - the load backs what it
  copies (`kv_grow_pool` for indexed layers), and a layer with no indexer never names its pools (its section is
  written as zeros and skipped on the way in, the bytes a zeroed eager alloc used to give). File format unchanged.
- `o.max_ctx` is still rounded up to a whole `ix_kpool`, clamped at `g.context` (1048576 == trained length: the
  menu's 1M is taken whole), and `n > max_ctx` stays a context-full error.
- The DFly2 drafter names its trunk's row reservation as in G3; it reads no pools. The MTP block's never-written
  pools are now a reserved-but-unbacked range instead of an eager alloc + memset - a few hundred MB of VRAM it
  used to spend for nothing at the load.
- The warm-up (`HY4_MEASURE`, ~57K tokens) backs rows and pools past the one-step charge on an off-streaming
  start (~1.2 GB + ~0.1 GB a card at the numbers above, never given back - G3's rule) - part of the run's free
  VRAM it spends, the same way a conversation would. The card test should watch it.

### Step 3 - docs

- `docs/MODELS.md` (Hy4 section): the Context menu offers the model's own 1M; the elastic rows/pools mean it
  starts with a 32K start's memory.
- `docs/HY4-FLASH.md`: "What it needs" reads one number (the ~10 GB no longer grows to 11.5 GB at 131K - the
  per-context counting is what G4 retired); the Install section says the menu reaches 1M, that 131K stays the
  measured recommendation, and what a deep conversation pays; the Limits section's Elastic K/V bullet is G3's +
  G4's (what charges one step, what backs/pins as written, the two grow-error lines a machine out of RAM/VRAM
  ends a request with, `--kv-spill` as the RAM ceiling, the 262144 `ix_split` note).

## Why the answers are the same

No kernel, layout, rounding or launch order moved. The pooled keys keep one row a group of `ix_kpool` positions
at the same addresses; backing (VMM `cuMemMap`) happens on the host strictly before the launch that names those
bytes (the `attn_core` grow, shared with G3's rows), and a reservation's fresh granules read zero with no memset
(GLM's `seq_grow` precedent; nothing unwritten is ever read - the score kernels walk at most the groups below the
token, `to_f16` reads `[0, last / kpool)`, the state file's sections match the grown prefix). `HY4_KV_VRAM_ELASTIC=0`
reproduces the old eager rows *and* pools, with the old whole-context charge, byte for byte.

## Memory at load, 131072 vs 1048576 (Maya-S, 8-bit rows, per the table above)

| what | before G4, 131072 | before G4, 1048576 | after G4, both |
| --- | --- | --- | --- |
| rows + pools charged to the plan, per GPU (off streaming) | 2.99 GB | 23.9 GB - the start refused: "does not fit ... a smaller --max-context" | **0.75 GB** - the same layout, the same experts |
| pinned host rows at the load (streaming) | 0 (G3) | refused: the RAM gate asked 21.84 GB, or spilled; a 262144 host RESET is in the bench | 0, gate asks one step (0.68 GB) |
| the setup's `need_gib` (fit, menu, page) | 11.5 GB at 131K | 25.7 GB | 9.97 GB at every context past the step |

## Build, checks and tests

- `cmake -S . -B scratch/build-g4-hy4 -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON` - configured (new dir).
- `ninja -C scratch/build-g4-hy4 saguaro-hy4 hy4_elastic_test hy4_plan_test hy4_populate_test hy4_ring_test
  hy4_kernels_test hy4_experts_test -j 16` - **built**; the only warnings are the two pre-existing ones
  (`ffe` unused in `hy4_model.cu`, `mm3_os.hpp` volatile compound assignment) - the same pair G3 recorded.
- HIP syntax check: `tools/hip_syntax_check.py --rocm ../saguaro-q1-g3-hy4-elastic/scratch/rocm --ggml
  ../saguaro-q1-g3-hy4-elastic/scratch/ggml src/hy4/hy4_model.cu src/hy4/hy4_kernels.cu src/hy4/hy4_vision.cu
  src/hy4/hy4_main.cpp src/hy4/ds4/ds4_iq.cu` - **5 of 5 HIP compiles clean for gfx1201** (the G3 worktree's
  ROCm toolchain; this checkout's `scratch/` was fresh). HIP builds take the eager rows *and* pools
  (`vram_lazy()` is false under `MAYA_USE_HIP`), the plan charges the whole context there, as it really costs.
- `tools/check_hip_compat.py` - every CUDA name mapped.
- `serve/qfn_engine.py` and `engines/qfn/` untouched (no serve/ driver code changed - nothing to extract).

Unit tests, one module at a time:

- `hy4_elastic_test: ok` (new `charged_rows` and pooled-scale checks: 131K and 1M charge the same; a start that
  writes nothing grows nothing; eager charges the whole context)
- `hy4_plan_test: ok`
- `hy4_populate_test: ok`
- `hy4_ring_test: ok (random: 5461 resumes refused, 6139 taken; ...)`
- `hy4_kernels_test` / `hy4_experts_test`: run GPU-less per the plan's "do not touch GPUs" (`CUDA_VISIBLE_DEVICES=`):
  `no GPU, skipped`, rc 0; both built from this tree, `hy4_kernels.cu` untouched.

Python, one module at a time (venv python):

- `python -m unittest tools.test_setup_hy4` - **Ran 34 tests ... OK** (`test_need_grows_with_the_context` now
  pins the step-capped growth and 131K == 1M; a new `test_the_contexts_reach_the_models_own_1m` checks the
  menu, the page's slider and the T4 layout's need)
- `python -m unittest tools.test_hy4_pack_gguf` - **Ran 24 tests ... OK**
- `python -m unittest serve.test_server` - **Ran 186 tests ... OK** (the same count as G3)

## What a card test must check (the manager's)

1. The plan's line: load the same config at `--max-context 131072` and `1048576` - the INFO's expert counts
   (`experts in VRAM`, the `CPU lane:` line) and `st.vram_gb` equal, the streaming INFO's "up to X GB" ceiling
   8x apart by design; a 200K-token read completes at the 1M load (pool + rows back ~400 MB + the pinned ~4.2 GB
   over the run: watch the grow errors - see 4).
2. The answers: the same greedy prompts at 131072 vs 1048576 (placement-identical -> md5-identical), and
   `HY4_KV_VRAM_ELASTIC=0` at 32768 reproducing the pre-G4 bits exactly (its plan there equals the old one).
3. Warm-up depth: at a big off-streaming context, does the ~57K-token `measure()` backing + experts overcommit
   the card? (The plan charges 0.75 GB; the warm-up can back ~1.3 GB.)
4. Out-of-memory mid-conversation at 1M: a conversation deeper than RAM (pin error) and than VRAM slack
   (pool/rows back error) ends the request with the named line and the engine lives (G3's parity column;
   `--kv-spill` should keep the RAM honest when on).
5. A saved conversation at 32768 read back at 1048576 and a 200K save/read round-trip (state grow; a pack with a
   non-indexed trunk layer would exercise the zeros/skip path - Maya-S has none).
6. 262144 vs the bench row ("75% experts, host RESET during the 60K read"): 75% -> 85% and no reset expected.

## Files

`src/hy4/hy4_elastic.hpp`, `src/hy4/hy4_model.cu`, `tests/hy4_elastic_test.cpp`, `tools/hy4_fit.py`,
`tools/test_setup_hy4.py`, `serve/models.py`, `docs/MODELS.md`, `docs/HY4-FLASH.md`, this report.

## Commits (one per step, plus the report)

1. `db428b491` - step 1: the menu, the fit and the engine's charge read one elastic step
2. `bfc923d58` - step 2: the pooled keys join the elastic K/V (`kv_reserve_pool` / `kv_grow_pool`, state, estimates)
3. `cd60c46de` - step 1's indentation nit (found before the report)
4. `5711268da` - step 3: docs, 1M offered

## Open questions

1. "The same expert placement" is exact for everything the plan charges; the eager-but-small residue
   (`gp.score` +64 B a position, `gp.pslot`/pick +8 B) is in the plan via `scratch_bytes()`, so a 1M load sits
   ~66 MB/GPU lighter on experts than a 131072 one - under 1 % of a T4. Capping the score region would mean
   re-striding `npool_ld` through five kernels; not done. The card test should say whether that reads as "the
   same".
2. The geometry in the audit table (nix, ix_dim, kpool) is the repo's best evidence (G3's example + the pack
   contract), not the live Maya-S pack's bytes - the card run can pin the exact numbers; everything is linear
   in them.
3. Deep-prompt speed at 1M: the pool's `to_f16` conversion re-rounds `[0, last / kpool)` a prompt chunk at a
   time when rows are F16 (`ix_gemm=32`), and `o.max_ctx / kpool < 65536` disables `ix_split` past 262144 -
   both correct, both O(context-per-chunk). 262144 read -22 % at the bench; 1M needs a measured number before
   anything past 131K leaves the "not tested" badge.
4. `need_gib`'s measured table stops at 32768 (`download.json` lists 4096/8192/32768); the step cap makes the
   table's top the start's figure. If a card run shows a 1M start's VRAM differing from 32768's beyond the
   residue in 1, add a `plan.need_gib` entry - no code change.
5. `CONTEXT_TESTED["hy4"]` stays 131072 until the card test passes; bumping it (to 262144, or 1048576 like ds4
   with its live 1M box) is that run's call.
6. The host-RAM gate relaxation changes a low-RAM PC's choice at a context above the step where *spill* also
   fails: it now takes elastic streaming (and can end a deep request with the pin error) where before it fell
   back to whole-context VRAM rows. Believed right under "context not in use costs nothing", but it is a
   behavior change below the plan's headline - flagged for review.
