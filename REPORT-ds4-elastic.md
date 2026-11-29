# REPORT-ds4-elastic — DS4: memory that does not depend on --max-context (Saguaro 1.2.5)

Branch `saguaro/q1-ds4-elastic`, on top of 1.2.4 (`ab28e4d4a`). Steps 2 and 3 committed
(`4d1fba6c1` engine + drafter, `c8701cf8b` tools/mem_vs_ctx). No server started, no GPU touched.
Line numbers below are the tree as committed.

## 1. Every allocation sized by --max-context (src/ds4 + its serve driver)

The geometry keys named below (`hd`, `ix_hd`, `ratio`, `cand_blk`, `ix_topk`, `g.win`) are the
model's own config numbers, read from the pack's `ds4.txt` at `ds4_model.cu:549-577` (the checkout
carries no model pack, so the per-model byte rows give the exact formula; the engine prints the
measured rate itself: the `INFO ... kv_bytes_token=N` line counts the compressed-KV bytes of one
position summed over the cards holding a copy, `ds4_model.cu:24294-24297`). Constants from the
engine: `kWin = 16` (window rows, `ds4_kernels.cuh:22`), float scratch rows, cache row bytes
`kv_row_bytes()` (`ds4_kernels.cuh:33-38`): ckv row = align16(hd/2 + hd/16), ik row =
align16(ix_hd/2 + ix_hd/32). Byte columns are 262144 vs 1048576, per the units stated.

### VRAM - the caches (per conversation; the ceiling's bulk)

| # | what | file:line | formula | 262144 | 1048576 |
|---|------|-----------|---------|--------|---------|
| 1 | compressed KV `s.ckv[di]` | `ds4_model.cu:4796` (alloc), rows `s.cap` from `:4386` | `(ceil(C/ratio)+1) x align16(hd/2+hd/16)` per source x card holding a copy x conversation | `C x kv_bytes_token`, linear: the two-card test load held `caches 4.20 GB` a card (`serve/testdata/load-ds4.log`) | 4x that (~16.8 GB a card on the same setup) |
| 2 | index keys `s.ik[di]` | `ds4_model.cu:4798`, same rows | `(ceil(C/ratio)+1) x align16(ix_hd/2+ix_hd/32)` per ix source x card x conversation | linear in C, same scaling | 4x |

Both were already elastic behind `DS4_ELASTIC_CONV=1` **and `--parallel` only, conversations 1..n-1**
(conversation 0 and every single-conversation run allocated whole).

### VRAM - indexer / candidate scratch (recomputed per chunk, not state)

| # | what | file:line | formula | 262144 | 1048576 |
|---|------|-----------|---------|--------|---------|
| 3 | decode-path indexer scores `d.scores` | `ds4_model.cu:4719`, `cap` at `:4713` | `kWin x (C+64) x 4 B` | 16.0 MiB | 64.0 MiB |
| 4 | chunk-path scores `c.scores` | `ds4_model.cu:5629` (AI from `:5746`) | `AI x (C+64) x 4 B`, `AI = clamp(64 MiB/((C+64)x4) floor32, 32, 128)` | 32 x 262208 x 4 = 32.0 MiB | 32 x 1048640 x 4 = 128.0 MiB (AI floors at 32) |
| 5 | candidate-block maxima `d.bm` | `ds4_model.cu:4723`, stride `:11964` | `kWin x ((C+64)/cand_blk + 64) x 4 B` | 260 KiB (cand_blk 64) | 1.03 MiB |
| 6 | chunk `c.bm` | `ds4_model.cu:5630` | `AI x ((C+64)/cand_blk + 64) x 4 B` | 512 KiB | 2.0 MiB |
| 7 | top-k segment scratch `d.tks` | `ds4_model.cu:4720-4723`, `tks_p()` `:20132`, caps `kTopkSeg=16384, kTopkSegMax=64` (`ds4_kernels.cuh:226`) | `8 x P x ix_topk x 4 B` (val+idx) + `8 x P x 8 B`, `P = min(64, ceil((C+64)/16384))` | P=17: ~2.1 MiB (ix_topk 2048) | P=64: ~8.0 MiB (capped) |

Not elastic (see §2 reasons); combined 262144 -> 1048576 growth ~55 MiB + ~96 MiB + ~4 MiB per card
against the GB-scale caches above, under mem_vs_ctx's max(2%, 256 MiB) rule.

### VRAM - made at load by the elastic machinery itself

| # | what | file:line | formula | at both ceilings |
|---|------|-----------|---------|------------------|
| 8 | pool granules + reservations | `el_fill` `ds4_model.cu:11002`, budget `:10490` | pool = `DS4_ELASTIC_BUDGET_MB` a card (256) + 2 granules slack per buffer; address space per buffer = its whole context (address space costs nothing unmapped) | 256 MiB a card, unchanged by C (default budget mode; `DS4_ELASTIC_CONV_TOKENS` / `_MB` size it differently, as before) |

### Host / pinned RAM and files

| # | what | file:line | formula | 262144 | 1048576 |
|---|------|-----------|---------|--------|---------|
| 9 | suffix-draft lookup table + history (`Lookup(m.verify_max(), max_context+4096)`) | `ds4_main.cpp:4748`, `src/spec/suffix_drafter.cpp:18-25` | table = pow2 >= 2(C+4096) slots x 32 B + hist 4 B/token | 32.0 MiB + 1.0 MB | 64.0 MiB + 4.0 MB |
| 10 | take stash: pinned copy of the tail bytes the pool took - **one granule page per granule given**, pinned as `el_take` gives it (`ds4_model.cu:10766`) and unpinned as `el_give_back` takes it back (`:10870`); the load pins none of it (the former `el_report` halloc of the whole `top - floor` room is gone) | `el_take`/`el_give_back`, `ds4_model.cu:10759-10772, 10852-10870` | bytes pinned = granules actually given (what a conversation took), not the room | 0 at load; grows with what the conversation takes | 0 at load, same (the room was `~ C x kv rate - budget` when it was pinned whole) |
| 11 | `DS4_LEND_SHADOW` tail shadows (opt-in) | `ds4_model.cu:1330-1355` | pinned `d.tail_bytes` = prompt room + take room (`:8462-8464`) | grows with take room (C) | 4x |
| 12 | restore points (checkpoints, marks) | `snap_into`/`check_bytes` `ds4_model.cu:11245-11267,11353-11357` | per point `sum_layers g.win x win_rb + (c_kv ? 2 x ratio x hd x 4)`; at most 3 + `DS4_RESTORE_POINTS` (4) | NOT context-sized: `g.win` is the sliding window | same |
| 13 | `toks`/`ctoks` per conversation | `ds4_model.cu` SeqState / `Impl::toks` | 8 B x pos | grows with use | grows with use |
| 14 | slot / session files | `src_rows()` `ds4_model.cu:11545`, writer `:11536-11671` | rows written = `pos/ratio` (what the conversation wrote), not `s.cap` | usage | usage |
| 15 | window-row hand-offs: `h_ckv`/`h_ik` (kWin rows), `x_stage` (chunk+2 rows), `rw_scr` (chunk rows) | `ds4_model.cu:4781, 4804, 11420` | kWin / chunk sized; the chunk is sized by VRAM, not C | independent | independent |
| 16 | session restore (`nt` check only, no allocation) | `ds4_main.cpp:935` | validates against max_context, allocates nothing | - | - |

The serve driver itself (`serve/server.py`) keeps `max_context` only for capacity/limits/reports
(`:3933-3967, 5190, 5688`); nothing in it allocates per context.

## 2. What was made grow (and what cannot yet, and why)

**1-2 (ckv + ik) - now elastic by default.** The existing granule pool (`ds4_elastic.hpp`, GLM
P125g's pattern on the device side) backs every conversation's compressed KV and index keys a
granule at a time out of a load-time pool (`DS4_ELASTIC_BUDGET_MB` a card, default 256 MiB),
whatever the ceiling. Commit `4d1fba6c1`:

* `el_open()` (`ds4_model.cu:1736-1774`): default ON when nothing is said (was: off unless
  `DS4_ELASTIC_CONV=1`, and only with `--parallel >= 2`); conversation 0 and a single-conversation
  run are backed like the others (the `--parallel` case is unchanged in behavior).
* Load ordering (`:5128-5164`): for one conversation the pool is now made right after the chunk
  path is known and **before** the experts' plan, so the plan charges the pool - not the ceiling -
  for the caches (this also fixes `--parallel`: `el_fill` there already ran before the plan, but
  the DS4_ELASTIC_TAKE room the tail reserves comes from the pool's `el_rmax`, which for a single
  conversation previously never existed).
* Default gating: elastic only where a conversation can still be backed past the pool - CUDA
  virtual memory, one-GPU GGUF MXFP4 layers (`el_layers_ok` `:1742-1752`), and a lending expert
  tail `el_take` can draw granules from (`:5132-5136`). Where the run took only the default and
  none does - **HIP** (no VMM: `Pool::init` refuses), a **Maya/EXL3-trellis pack** or **EXL3
  lend**, **tensor parallel**, **DS4_ELASTIC_TAKE=0**, or a device set that lends no tail - the
  caches are allocated whole, exactly as before, and the load says why
  ("elastic KV: no card's expert tail can give the pool granules ..."). That fallback is a
  correctness choice, not laziness: a conversation that outgrew a pool nothing could grow would
   fail its next write with nowhere to go. `DS4_ELASTIC_CONV=1` forces elastic everywhere, bounded
   pool included, `=0` forces whole. It is **not** exactly the old opt-in: the base code required
   `--parallel >= 2` (with one conversation `=1` did nothing), and on a rig where no card can lend
   the base still allocated whole - forced `=1` now keeps a bounded pool there silently (a longer
   prompt is refused instead of served off bigger caches; open question 1). `=0` is unchanged.
* Growth path, same results: identical FP4 rows, only *when* granules map changes. Backing happens
  before every write that needs it (`el_cover` on feed / step / multi step / slot load, unchanged)
  and, between turns, the serve loop reserves ahead and takes expert slots when the pool is short
  (`el_take`, `DS4_ELASTIC_TAKE`, on by default): the single-conversation loop now does the same
  admission back (`ds4_main.cpp:1946-1964, 1985-1991`), grows between decode rounds
  (`:2063-2069`, mirroring the `--parallel` loop's `pos+128` room), and returns the surplus past
  the budget to the experts when a request ends (`:2144`). Idle conversations giving their backing
  up remains a `--parallel` concept (there is only one conversation without it).
* The experts gain exactly what the caches no longer pin: the load prints the old/new expert
  counts (`el_report`, "experts in VRAM a card: N (~M without)").

**9 (suffix-draft lookup, host RAM) - now grows with the conversation.** The table starts at
65536 slots (2 MB) and doubles toward the same capacity-derived ceiling as the history fills it
(`src/spec/suffix_drafter.cpp:18-25, 57-90`); a rebuild replays the history in order, so each
trigram's slot holds exactly its WAYS most-recent end positions - the fixed table's contents, and
identical proposals. Load cost at any ceiling: 2 MB of table + ~0 history. A new unit-test case
covers the doubling path.

**3-7 (scores / bm / tks) - NOT made elastic, why:** they are scratch, not conversation state - the
indexer's per-query top-k pass needs `pos+1` score columns written and reduced within one chunk,
and the chunk slab holding `c.scores`/`c.bm` is laid out **once at load, at the largest chunk**,
before any conversation exists; every pointer in the slab (`lay_chunk`) is a fixed offset into it.
Backing them on demand would mean either re-laying the slab while device threads hold its
pointers, or a second grow-with-stride protocol for `d.scores`/`d.bm` (the kernels do take the
stride per call, so the decode path could grow it between requests; the chunk slab is the hard
half). The residual growth is bounded (~150 MiB a card at the 1M ceiling, `c.scores` included with
its AI floor of 32 already limiting it to 128 MiB), against the GBs the caches used to take - kept
under the mem_vs_ctx tolerance and named here as the follow-up item (grow the decode scratch and a
per-AI slab the same granule way).

**10 (take stash) - now granule-incremental; 11 (lend shadows): opt-in, said.** The pinned copy of
expert bytes the pool took is **a page per given granule**: `el_take` cudaHostAllocs one granule
page as it gives each granule (`ds4_model.cu:10759-10772`) and `el_give_back` unpins it as the
granule comes back (`:10852-10870`, `hdrop` `:3114`). Nothing pins it at load - the earlier claim
that the whole `top - floor` room "is allocated at the first take, not at load" was not what the
code did: `el_report`, called at load, cudaHostAlloc'd the whole room on every default lending
load, sizing pinned RAM by `--max-context` (the review's finding 1). Pinned RAM now costs what a
conversation actually took and returns with it, per Ken's rule. The `DS4_LEND_SHADOW` tail shadows
(11) are unchanged: off unless asked, and where set they pin `d.tail_bytes` (prompt room + take
room) as before.

**8:** the pool budget (256 MiB a card) is itself the only context-independent "start" - per Ken's
rule the unmapped reservations cost nothing at either ceiling.

## 3. tools/mem_vs_ctx.py, build, HIP, tests

* **tools/mem_vs_ctx.py** (`c8701cf8b`): the DS4 case now reads the engine's elastic line -
  "their whole contexts X GB -> a shared pool of Y MB" - as the placement figure **KV pool (MB)**
  (compared between the contexts like the expert-placement figures), and "elastic" is a budget-line
  mark so the line lands under the K/V budget section. Verified by parse against a real-format
  line. (Its own unit test `tools/test_mem_vs_ctx.py` was NOT run - not a module this plan names;
  the change is additive: a figure only compared when both contexts state it.)
* **Build (step 3):** fresh dir `scratch/build-sm75-ds4`,
  `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON -G Ninja`,
  `cmake --build ... --target maya-ds4` -> **`saguaro-ds4` built clean for sm_75** (CUDA 13.1; no
  warnings from `ds4_model.cu`/`ds4_main.cpp`; pre-existing sm_75 `#177-D` warnings in
  `ds4_kernels.cu` untouched). `saguaro-ds4 --version` runs.
* **HIP syntax check:** `tools/hip_syntax_check.py` needs ROCm's clang and this PC has none
  (`/opt/rocm` absent, `SAGUARO_HIP_SYNTAX_ROCM` unset) - not run here; named for the manager.
  What could be checked: `tools/check_hip_compat.py` -> **PASS** (no new unmapped CUDA name; the
  HIP `Pool` stub was not touched, the new code paths use host-side members it already mirrors,
  and the HIP load takes the documented whole-allocation route).
* **Tests run (each module separately, nothing else, no GPU):**
  * `python -m unittest serve.test_ds4_restore_points` - **OK** (9)
  * `python -m unittest serve.test_ds41_conformance` - **OK** (36)
  * `python -m unittest serve.test_ds4_vision` - **OK** (5, 2 skipped)
  * src/ds4 host unit tests, built from the sm_75 tree, run one at a time - **all exit 0**:
    `ds4_path_policy_test`, `ds4_draft_placement_test`, `ds4_prefill_stats_test`, `ds4_pcie_test`,
    `ds4_ram_slice_test`, `ds4_watchdog_test`, `ds4_marks_test`, `ds4_logprobs_test`,
    `ds4_ablate_test`, `ds4_engram_reader_test`, `ds4_multi_attn_plan_test`,
    `ds4_prompt_mem_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`
    (the `.cu` device tests were not run - no GPU per the plan).
  * `suffix_drafter_test` (covers step 2's host-RAM change, incl. the new growth case) - **OK**.

## 4. Card test after this (manager)

`tools/mem_vs_ctx.py <ds4 config> --contexts 262144,1048576` - expect: identical GPU-used and RSS
rows within tolerance; "KV pool (MB)" equal (256 a card x cards, the budget) where elastic is on;
experts-in-VRAM equal (the plan now charges the pool at both ceilings). Where the load prints the
whole-caches fallback line (Maya/EXL3 pack, --tp, HIP) the old ceiling-scaled numbers remain by
design until the follow-ups below.

## 5. Files changed

* `src/ds4/ds4_elastic.hpp` - header comment (default, conversation 0, single conversation).
* `src/ds4/ds4_model.cu` - `el_env`/`el_layers_ok`/`el_open` (`:1736-1774`), load-time pool-or-whole
  decision (`:5128-5164`), stale comments and the address-space error text.
* `src/ds4/ds4_main.cpp` - single-conversation `el_room` (`:1946`), admission back (`:1985`),
  decode-round room (`:2063`), surplus give-back (`:2144`).
* `src/ds4/ds4_model.hpp` - elastic API comment.
* `include/maya/spec/suffix_drafter.hpp`, `src/spec/suffix_drafter.cpp`,
  `src/spec/suffix_drafter_test.cpp` - the doubling table + growth test.
* `tools/mem_vs_ctx.py` - KV pool (MB) placement figure, "elastic" budget mark.

## 6. Open questions

1. **Maya/EXL3 and --tp packs:** the default cannot make their caches elastic because their VRAM
   experts have no take-able tail (`el_take_refusal`). Options for the follow-up: a VMM tail over
   their expert pool too (their cache moves differ), or a host-stash growth source. Which does Ken
   want before the card test matters for those packs? Note for forced runs on such rigs: with the
   default the fallback above allocates whole, but `DS4_ELASTIC_CONV=1` says "elastic by name" and
   takes the bounded pool anyway - where no card can lend it, a conversation that outgrows the
   pool is refused (`ERR the elastic KV cannot back a prompt...`) instead of served off the whole
   caches, as the base's `=1` effectively was (it needed `--parallel >= 2`); should forced `=1`
   without a lending tail warn or refuse to start instead?
2. **Lend-shadow pinned RAM** (§2, item 11): the take stash is now a page per given granule
   (finding 1 fixed). The opt-in `DS4_LEND_SHADOW` shadows still pin `d.tail_bytes` whole at load,
   take room included - keep them out of the default path's memory story as they are, or size
   them without the take room too?
3. **scores/bm slab** (§3-7 in §2): grow `d.scores`/`d.bm` between requests at least? (the decode
   kernels already take the stride per call; the chunk slab needs the re-layout discussion).
4. **Pool budget default** 256 MiB a card as the "~32K at start" figure: at the DS4 rates
   (`%.2f MB a 1K positions` on the load line) it backs roughly the first 32K positions on a
   multi-card rig - keep it as the default for the card test, or tune `DS4_ELASTIC_BUDGET_MB`
   per-card-count into the config first?
5. `tools/test_mem_vs_ctx.py` not run here (plan named only the ds4 modules) - worth a run with the
   next card-test pass since the figure list grew.
