# REPORT-bl20-ds4-elastic-tp — DS4: elastic K/V under --tp (the implementation, steps 2-5)

Branch `saguaro/q1-bl20-ds4-elastic-tp`, base 22172e69d (the plan's 787351163 or newer). Step 1's
report and decision - where the caches live under `--tp`, their bytes per token per card, and
option (b), pool + take extended to the group - are in `REPORT-bl20.md` (f561af6df); this report
covers what was built on that decision. Line anchors are this tree at 76b6258c1 (the plan's anchors
at 787351163 moved; `REPORT-bl20.md`'s mapping table covers up to step 1). No GPU was run here, per
the plan's rules - the card step stands in §4.

## 1. What is committed

* **f561af6df** — step 1: `REPORT-bl20.md`, the placement study and the decision.
* **b3113c1d5** — step 2, the gates accept a group: `src/ds4/ds4_elastic_group.hpp` (new, pure:
  `tp_group_even_split` :19, `group_granule_count` :30); `el_group_even` :1874 and `el_layers_ok`
  :1896 accept `nm > 1` when every group layer's members split evenly (identical
  `align256(unit)` per-layer bytes, so the members' tails lay out identically and one granule index
  covers the same experts everywhere), still `n_cls == 1` + GGUF MXFP4; `el_group_take_refusal`
  :11045 checks the whole group; `el_take_refusal` :11070 delegates a `tp_lend` chunk to it.
  Host-only `tests/ds4_elastic_group_test.cpp`, CTest-registered (`CMakeLists.txt:373-374`).
* **501304fae** — step 3, the take and give-back run as one: `el_take_solo` :11313,
  `el_take_group_head` :11411, `el_take_group` :11428, `el_take` dispatcher :11451;
  `el_give_back_solo` :11457 (new `also_bad`), `el_give_back_group` :11556, `el_give_back`
  :11583; `el_loan_guard` :11592 redirects a loan on any member to the group's head (a member whose
  index precedes the head's would otherwise guard state it never sees); the TP tail loop
  :9002-9095 grows every member's tail by the group's take room and makes them all-or-nothing;
  `el_to_ram` :11281-11283 refuses `nm > 1`.
* **89c3847e0** — step 4, the pool survives: the pool-drop check :5554-5560 counts a `tp_lend`
  chunk as a granule source when `el_group_take_refusal(di, false)` is empty.
* **76b6258c1** — step 5, the docs: a CHANGELOG 1.3.3 DeepSeek line and the note in
  `docs/DIVERGENCE.md`'s elastic item 3 (§5 covers where these live and why not SETTINGS.md).

## 2. How it works under --tp

The pool-drop check at load (:5554) is **structural**: it asks whether a tail *can* give, not how
much. It has to be - `el_rmax` (the take room `el_fill` settles from the budget) is not consistent
at that point: `alloc_seqs` :10892 returns early for `seqs == 1`, so that run reaches `el_fill`
only after the check (:5588), while `seqs > 1` fills it before (:10974). The check therefore skips
the room clause (`require_room = false`, :11045/:11058 - the parameter defaults to true, so every
other caller is unchanged) exactly as the one-GPU check never consults `el_rmax`.

With the pool kept, the TP tail loop (:9002) reads the group's refusal once (through the head's
chunk), takes `take_room` as the **max** `el_rmax` over the members, sizes every member's tail with
`tp_tail_k` over `need + take_room`, and `el->tail_alloc`s all of them in granules before any is
used - a member whose tail cannot be made leaves the whole group without take room (one `el_no`
line, no half-group). Each member's `ElTake` mirrors the one-GPU one: `[floor, top)` of its own
tail below the prompt path's room, `on` when there is room.

`el_take`/`el_give_back` dispatch on the group: a member asked alone returns 0; the head drives.
The take gives `group_granule_count(n, avail)` - the least any member can give, so the counts stay
in sync even if the room parity is only empirical (they are in practice: identical budgets over
identical cache copies, `REPORT-bl20.md` §1) - head first with its own count, then each member that
count; the head marks the group's experts once and `tab_entry` republishes every member's tab.
Give-back is the reverse order: the members' granule loops first (collecting each `elt[m].bad`),
then the head's restore with `also_bad`, so an expert whose bytes a member could not bring back
stays on the CPU lane and no tab ever points at an unmapped granule. `el_take_for` :11619 and
`el_give_back_surplus` :11632 loop over every device and route through the dispatchers untouched,
and the loan guards (:12815 the picture's room, :22975 a prompt's chunks) see the group's state
whole through the redirect.

A taken tensor-parallel expert **computes from the file**: `el_to_ram` refuses `nm > 1` - the RAM
tier would hold member 0's part of the expert alone - and `mx_mat`'s existing file mapping is the
compute path, as the decision in `REPORT-bl20.md` §2 gate 2 said. One GPU is untouched everywhere:
no group, or a one-member group, falls through to the solo bodies.

## 3. Verification done here (no GPU, per the plan)

* **Build**: `scratch/build-bl20-sm75`, CUDA 13.1's nvcc, sm_75, `nice -n 19 cmake --build
  scratch/build-bl20-sm75 --target maya-ds4`: clean - the full post-step-4 rebuild log
  (`scratch/build-bl20-step4.log`) holds 0 warnings and 0 errors; the binary reports
  `maya-ds4 1.3.3-dev (build 89c3847e0dde)`, which is the code at 76b6258c1 (the docs commit
  touches no code). The machine sat at load average ~122 on other worktrees' builds throughout;
  everything ran at nice 19.
* **Host test**: `ds4_elastic_group_test: ok` (the even-split check and the group granule count).
* **Python, the plan's two, one at a time** (`pytest` is not installed in
  `/opt/llm/saguaro/.venv`; both files are unittests per their docstrings):
  `python -m unittest serve.test_ds4_restore_points` - Ran 9 tests, OK;
  `python -m unittest tools.test_mem_vs_ctx` - Ran 44 tests, OK (one environment skip: this
  container cannot read `/proc/self/status`, so the /proc-cycle test declines itself; the file's
  own rule, not a regression).
* The take/give-back dispatch is GPU code with no host test - it is verified by the build and by
  the card runs in §4, including `DS4_CHECK_ELASTIC=1`'s hash checks (ds4_model.cu:11093-11311).

## 4. Card runs standing for the manager (the plan's card step, lines 39-41)

On mangonel's 4x T4, clock-locked, DeepSeek GSQ config with `--tp 2` and `DS4_CHECK_ELASTIC=1`:

1. **Load at 262144 vs 1048576** (`tools/mem_vs_ctx.py`'s DS4 case): the same memory at load for
   both - with the pool the load no longer carves the whole context, so the two loads must match.
   The load log should show the pool kept on both cards (no "no card's expert tail can give the
   pool granules" line) and the take room in the group's `el_no`-free path.
2. **A 2-chat run**: caches grow with the conversations, give-back on idle, `DS4_CHECK_ELASTIC`
   hashes pass.
3. **A 60K read** beside the pool.
4. **Decode tok/s vs `--tp` without the pool** (same load; `DS4_ELASTIC_CONV=0` against the
   default). **Ship only if decode and read are within noise.**

Worth one look while the cards are out: an uneven-group config (`DS4_TP_GGUF_UNEVEN`) still drops
the pool cleanly - caches whole, no crash, the old line - and one GPU is byte-for-byte today.

## 5. Deviations, notes, honest limits

* `PLAN-ds4-elastic.md` was never committed and its source (`../ds4-elastic/PLAN.md`) lies outside
  this worktree - unavailable here, as `REPORT-bl20.md` §4 said; the plan's gate map (lines 7-18)
  and `scratch/REPORT-ds4-elastic.md` stood in, and every gate the plan named was re-verified.
* Step 5 named "SETTINGS.md DS4_ELASTIC_* rows": SETTINGS.md holds no `DS4_ELASTIC` row to amend
  (the rows `tools/test_settings_doc.py` checks are `SAGUARO_*`/`MAYA_*`/`STRATA_*` only) and
  `docs/MEASURED` does not exist. The DS4 elastic rows live in `docs/DIVERGENCE.md`'s item 3 (and
  ERNIE55.md for ERNIE's use of the same switches), so the `--tp` note went there, and the
  CHANGELOG line stands for `docs/MEASURED`. Recorded in 76b6258c1's message.
* **Even split only.** An uneven group refuses the take; the default then drops the pool and the
  caches stand whole, as today (`DS4_ELASTIC_CONV=1` still keeps a fixed-budget pool with no
  take). **EXL3** (`x3_lend`) stays out - bl21. **HIP** stays out - bl22.
* A taken TP expert computes from the file (§2) - slower than a RAM-tier hit, and only the card
  runs say whether the pool's growth pays for it on a `--tp 2` box. Nothing here is measured: the
  "a context not in use costs nothing" claim stands only if §4's runs are within noise.
* The serve side (`ds4_main.cpp`) is unchanged, as the plan says - it already handles a pool that
  cannot grow, and `el_take_for`/`el_give_back_surplus` needed no edit.
* Per the plan's rules this report and the plan file itself sit in the shared repo's
  `info/exclude` and are committed with `git add -f`, the house way (`REPORT-bl20.md` likewise);
  the `scratch/` reference copies stay untracked.