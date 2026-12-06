# REPORT-bl20 — DS4: elastic K/V under --tp (step 1 of 3: the report and the decision)

Branch `saguaro/q1-bl20-ds4-elastic-tp`, base 22172e69d. Line numbers are this tree; the plan's
anchors at 787351163 moved: `el_env`/`el_layers_ok` 1847-1867 → 1865-1881, `el_open` → 1884-1897,
the pool-drop check 5438-5460 → 5521-5555, `el_take_refusal` 10884-10893 → 10969-10979, the
`el->add` reservations 10778-10796 → 10871-10879, `tp_borrow_on` ~5984 → 3081-3084, the
`c.tp_lend` split ~6205-6246 → 6264-6327, `el_take` ~11130-11210 → 11208-11300, give-back
~11290-11300 → 11302-11394, the loan guard ~11320-11331 → 11399-11420. The serve side
(`ds4_main.cpp`) is unchanged by this task, as the plan says.

Today under `--tp`: the default refuses the pool twice over — `el_layers_ok` fails `nm == 1`
(:1878) and the pool-drop check refuses `tp_lend` chunks (:5524, "only a tensor-parallel or EXL3
one"). `DS4_ELASTIC_CONV=1` keeps a fixed-budget pool with no take — option (a), the status quo.
The setup writes `--tp min(2, gpus)` on every multi-GPU DS4 config (saguaro.py `write_config_ds4`),
so every such box pays the whole context per conversation per card.

## 1. Where the caches live under --tp, and their bytes per token per card

The caches are per source per device: `Src::ckv[di]` / `Src::ik[di]` (`ds4_model.cu:1111-1131`).
The placement loop (:5062-5073) marks a source's cache on **every device that holds any member of
a layer reading it**. Under `--tp 2` every trunk layer is a 2-member group — the experts and the
FFN split, `sat()` (:3086-3089) giving each member its own part of the same slot indices — so every
KV-reading layer has members on both cards: **every source's compressed KV and index keys stand in
full on both cards**. The rows are not split across members; each card reads its own copy.

* compressed KV (`ckv`, `kKvFp4`): one row of `align16(hd/2 + hd/16)` bytes per source per
  `ratio` positions (`kv_row_bytes`, `ds4_kernels.cuh:33-38`; rows `s.cap = ceil(C/ratio)+1`,
  :4740) — `ckv_rb()/ratio` a token a source, counted on every card holding a copy (the
  `INFO ... kv_bytes_token` line does exactly this, :26741-26762; under `--tp 2` the count doubles:
  reps = 2).
* index keys (`ik`, `kKvFp4p`): `align16(ix_hd/2 + ix_hd/32)` a row, the same rows and ratio —
  `ik_rb()/ratio` a token a source, ×2 cards.
* the indexer's decode scratch (`d.scores`/`d.bm`/`d.tks`, :5085-5088) is per-device, sized by
  VRAM and not by the context (ds4-elastic REPORT §2 items 3-7): `--tp` does not change it and it
  is not conversation state — nothing to make elastic here.
* "compressed" is `ckv` itself; there is no separate compressed cache.

The checkout carries no model pack, so the per-model numbers are the formulas above; the engine
prints the measured rate. The measured shape: `serve/testdata/load-ds4.log` (a `--tp 2` two-card
load) holds `caches 4.20 GB` a card — the whole context carved at load, the thing this task removes.
At the 1M ceiling the two-card test load of the ds4-elastic report held ~16.8 GB a card.

The reservation machinery itself does not care about `--tp`: `el->add(s, di, ckv_rb()/ik_rb(),
ratio, cap)` is per device — conversation 0's at :5176-5178, the others' at :10871-10879 — and
`el_fill`'s `el_rmax[di]` (:11492-11497) comes from
the device's own whole-context bytes — the copies being identical on both cards, `el_rmax` is
identical under the same budget, so a group's members can give the same granule depth.

## 2. What the take would have to move

With `DS4_TP_BORROW=1` + `DS4_FLOW_TP=1` (`tp_borrow_on`, :3081-3084) every member's chunk is
`tp_lend` (:6326) and the group's tail is lent as ONE room (:8962-9031): each member gets a tail of
k slots of `step[i]` bytes, a slot past `n_main` holding that member's part of every group layer's
expert slot — the same slot indices on every member (mirrored), the experts' books (`l.slot`,
`l.host`, `el_mark`) global per head layer and `tab_entry(l, e)` writing `vram_tab[e]` on every
member. So one granule given by a group means: the same granule index on every member's tail, the
group's experts of those slots to the CPU lane marked once (globally), each member saving its own
granule's bytes into its own stash and `tail_give`ing them (`taken_in[di]` is per device,
`ds4_elastic.hpp:298-315`).

Give-back must be group-synchronised: the head's restore writes every member's `vram_tab`, so it
must run only after every member's given range is mapped again — a member's kernels must never read
a tab entry pointing into an unmapped granule. Members' granule loops run first, the head's restore
last, and the head's restore consults every member's bad-granule list (a member whose bytes did not
come back keeps its experts on the CPU lane — correct, just slower).

Four gates keep it safe, and two honest limits come with them:

1. **Even split only.** Identical member units (`align256(unit(member))` equal across the group)
   give identical `step[i]`, caps, tail layouts and granule coverage. Uneven groups
   (`DS4_TP_GGUF_UNEVEN`) refuse the take with a line saying why; their pool still works
   fixed-budget under `DS4_ELASTIC_CONV=1`, and the default drops it as today.
2. **Taken TP experts compute from the file.** `el_to_ram` (:11178-11205) copies `unit(l)` — the
   head member's part, 1/nm of the expert — into a slot the CPU lane reads as the whole expert. The
   RAM tier is skipped for `nm > 1`; `mx_mat`'s file mapping is the existing "they compute from the
   file" path (:11130, :11257). No new compute path is needed: `serve_lane` already works per layer
   and a TP group's CPU-lane answer goes to the lead member only (:26105-26106, :26157-26159), so
   the group's all-reduce sums it exactly once.
3. **The loan guard is group-aware.** A loan about to lay below `top` on any member gives the whole
   group back first: the per-device guard calls in `borrow_begin` (:22779) and the picture's room
   (:12619) resolve the member's group and guard every member's `[lo, top)`.
4. **The group take gives the same count on every member**, capped at the least any member can give
   (`el_rmax` identical in practice by §1; the cap is belt-and-braces).

What does not change: the flow path (each member streaming its part of the lent slots' experts)
while a prompt runs, the prompt path's own loan arithmetic (`tp_tail_k`/`tp_tail_fits`,
`ds4_borrow.hpp`), and the serve side (`ds4_main.cpp`), which already handles a pool that cannot
grow. EXL3 (`x3_lend`) stays out — bl21. HIP stays out — bl22.

## 3. Decision: (b) — pool + take extended to the group

No blocker: the mirrored slot layout makes a group-wide take of one granule count safe under the
four gates above. (a) — the fixed pool `DS4_ELASTIC_CONV=1` gives today — remains the fallback for
uneven groups and EXL3, and the load will say which of the two a run got.

Implementation, per the plan's steps 2-4:

* `el_layers_ok` (:1873-1881): accept `nm > 1` when every group layer's members are even-split,
  MXFP4, `n_cls == 1` (the mirror check the plan names; the chunk flags do not exist yet here —
  `el_open` runs before `place_experts`, as the comment at :1869-1872 says).
* `el_take_refusal` (:10969-10979): accept a `tp_lend` chunk whose group is take-eligible.
* `place_experts`' TP tail loop (:8962-9031): grow k by the group's take room, `el->tail_alloc`
  each member's tail, set `elt[di]` per member — mirroring the non-TP loop (:8897-8946).
* `el_take`/`el_give_back`: group-aware as §2 (same count on every member; head marks once; members'
  loops first on give-back; cross-member bad check); `el_take_for`/`el_give_back_surplus`
  (:11423-11452) drive the group through its head.
* the pool-drop check (:5521-5526): accept `tp_lend` chunks as granule sources once the above are in.
* new pure arithmetic (the even-split check, the group granule counts) in a header under `src/ds4/`
  beside `ds4_borrow.hpp`, with a host-only unit test under `tests/` (MAYA_BUILD_TESTS pattern).

Card step (later, manager): the plan's GSQ config with `--tp 2` and `DS4_CHECK_ELASTIC=1`, mem_vs_ctx
262144 vs 1048576, a 2-chat run, a 60K read, decode tok/s vs `--tp` without the pool.

## 4. Sources read for this report

`scratch/REPORT-ds4-elastic.md` (extracted from `saguaro/q1-ds4-elastic`),
`scratch/REPORT-a2-refresh.md` / `scratch/REPORT-a2.md` (extracted from the a2 commits). The plan's
`../ds4-elastic/PLAN.md` was never committed (only cited in c8701cf8b's message) and its source lies
outside this worktree — unavailable here; the plan's own gate map (lines 7-18) and the ds4-elastic
report stand in for it. The a2 report has no literal "DS4 section item 3, finding 4"; the plan's gate
map is the authoritative one and every gate it names was re-verified in this tree.