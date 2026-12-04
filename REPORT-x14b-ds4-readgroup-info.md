# REPORT - X14b: DS4 read grouping - prove when it runs (info fix round)

Plan: `PLAN-x14b-ds4-readgroup-info.md`. Base: the x14 branch (`saguaro/q1-x14-chunk-activations-ram`,
HEAD `7a115676f`). Done 12-03. **No GPU was run** (none used here); no GPU binary, engine or `nvidia-smi`
was invoked. Three commits, one per plan step (order: 1, 3, 2 - step 3's `FUTURE-IMPROVEMENTS.md` was
created before step 2's header so the cross-references are never dangling).

## What changed

### (1) A normal INFO line at the first read, on/off and the first reason why not

`src/ds4/ds4_model.cu`, `Impl::lm_begin`: new `rg_note` (static, once per process, the house single-line
`stderr` pattern) prints a plain INFO line at the **first read**, whatever the outcome:

* grouping on: `SAGUARO_DS4_READ_GROUP=g on: the read's nk chunks run layer-major in P groups of up to g
  (X GB of chunk states held at a time)`;
* layer-major on, grouping off (unset/0/1, or a size >= the run's chunks): `... off: ...one all-chunks pass`;
* layer-major off, the **first reason** named, with numbers where the plan asked:
  `this read runs the multi-card pipeline (4 devices), not the single-GPU layer-major path the grouping
  lives in` / one-chunk run / `DS4_LAYER_MAJOR=0` / no flow / `this model streams no experts from the files`
  / **the gate rule verbatim with its values** `the layer-major read is not worth it - (nk - lm_passes) *
  file_b <= moved: (8 - 4) * 41.2 GB <= 260.0 GB` / `the layer cache the host RAM leaves is A GB, under the
  largest layer's B GB` / host-RAM allocation refusals.

The existing `--verbose` group line and the `DS4_FLOW_STATS` tail are unchanged (they now follow a line that
proved the path ran). `lm_begin`'s decisions themselves are untouched: the `need == 0 ||` gate test split into
two `return false` sites keeps the identical predicate and order. Also rode in: the stale layer-major state
comment at the `Chunk` fields (review nit N3 - chunk k at `k * chunk_hand_bytes()`, `(k % read_group)` when
grouped). One INFO line per process (later reads of the same process are silent - the plan asked for the
first read); if the first read is a multi-card or one-chunk read, that is the reason printed, and the
`DS4_FLOW_STATS` lines remain the per-read evidence.

### (2) Which read path / card layout it can engage, and the 4-card question

Answered in the `src/ds4/ds4_read_group.hpp` header (docs-only commit):

* It engages **only** in the single-GPU layer-major read: `lm_begin` needs one device holding every layer
  (`devs.size() == 1`), a run of >= 2 chunks, the flow, `DS4_LAYER_MAJOR != 0`, the worth-it gate passed, and
  host RAM holding at least one layer's experts in the layer cache.
* The multi-card layout - the DS4 pipeline (layers split across 2-4+ cards, chunks flowing card to card in
  lockstep with hand-offs, each card running its layer slice **chunk-major** - all its layers for chunk k,
  then k + 1 - experts streamed once a chunk, with the read helper `DS4_READ_HELP` / `DS4_FLOW_HELPER`
  reading those experts ahead into a pool) - fails `lm_begin`'s very first check. The new INFO line says so
  on a 4-card box, which is what the 12-03 trial lacked.
* **Can the pipeline use the same grouping?** Not as the engine stands, but the idea transfers: the seam's
  policy is layout-agnostic (pure `(chunk, layer)` unit order + byte maths), and each card could run its own
  layer **slice** layer-major over one group of consecutive chunks (a pipeline micro-batch). Today nothing
  supports it: the layer cache (`Chunk::lc`, `it_lc`) exists only in the layer-major path, and the multi-card
  flow items and hand-offs (`flow_next1`'s chunk-major walk, the read-ahead Streamer, `chunk_put`/`chunk_rec`)
  are laid out chunk by chunk per device - grouping would reorder each card's units inside a group. That is a
  new engine path, not a switch on this one.

### (3) FUTURE-IMPROVEMENTS, with the numbers

New root file `FUTURE-IMPROVEMENTS.md` (the repo had none): `SAGUARO_DS4_READ_GROUP` may win on other cards.
12-03 trial, 32K reads, `=2` vs off: 4x T4 59.7 / 60.1 s vs 59.6-60.7 s; RX 9070 XT 26.4 / 25.3 s vs
25.0-26.6 s - no change either way. Why: the 4x T4 layout **cannot** run the switch at all (multi-card,
`devs.size() == 1` fails first - the INFO line proves it); on the single-card RX 9070 XT the new line will
name which case held (layer-major ran with RAM to spare - flat time is then expected, grouping only trades
unneeded RAM for more layer passes - or the gate / cache size kept it chunk-major anyway, the line prints the
rule with its numbers). When it can still pay, untested on cards: an all-chunks layer-major pass that does
**not** fit host RAM (grouping = layer-major vs the chunk-major fallback), or byte-bound reads. The CHANGELOG
1.2.9 bullet now carries the same numbers and points at the file.

## Files

* `src/ds4/ds4_model.cu` - `rg_note` + the first-reason notes at every `lm_begin` exit + the success note;
  stale Chunk-fields layout comment fixed. (Not hand-generating anything: `serve/qfn_engine.py` untouched, no
  qfn re-extraction owed - the diff is DS4-only.)
* `src/ds4/ds4_read_group.hpp` - header docs (paths / card layouts / 4-card answer). No code change in the seam.
* `FUTURE-IMPROVEMENTS.md` - new.
* `CHANGELOG.md` - the 1.2.9 X14 bullet extended (card numbers, INFO line, pointer).
* `scratch/probe_rg_note.cpp` (+ binary) - scratch only, never staged.

## Tests run and results (CPU only, one module at a time)

* `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror tests/ds4_read_group_test.cpp` then ran: **PASS**
  (seam unchanged this round; proves parse/order/keep/maths still agree).
* `/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py`: **5 OK** (no SETTINGS.md row added - the
  switch stays a default-off engine dev switch documented in source + `ref/DESIGN-*`; noted as an open
  question below).
* `scratch/probe_rg_note.cpp` - the exact new `.cu` snippets (all message sites, same variable types) compiled
  clean under `-Wall -Wextra -Werror` and run: wording of every case eyeballed; the probe caught one real bug
  before commit (the gate line printed raw bytes under a "GB" label - fixed to `/ 1e9`); the gated copy
  printed once only.

## GPU / build items for the manager (never run here - no CUDA/HIP toolchain, no GPU allowed)

1. Build `saguaro-ds4` for sm_75, sm_61, gfx1201: the edited `ds4_model.cu` was never compiled here (host-side
   control flow + `fprintf` only, nothing under `__CUDA_ARCH__`; snippets probe-compiled clean).
2. Re-run the 12-03 32K trials **with the new line in view**: 4x T4 must print
   `off: this read runs the multi-card pipeline (4 devices) ...`; RX 9070 XT must print its actual case.
3. The still-untested case where the grouping exists to help (REPORT-x14 GPU items 2-4): single GPU, hold host
   RAM back so the all-chunks pass fails, `SAGUARO_DS4_READ_GROUP=2/4` + `DS4_FLOW_STATS=1` + `--dump-logits`:
   grouped logits bit-identical to the OFF layer-major run; `lm_state` held ~`g / nk`.
4. KL / quality vs the all-FP16 reference: expect zero drift (the ON order is a permutation).

## Open questions

* INFO line once per **process** (plan: "at the first read"). If the first read is short or multi-card, later
  reads see only the `DS4_FLOW_STATS` tail. A per-read line, or one per reason-class, is easy but noisier -
  manager's call.
* `SAGUARO_DS4_READ_GROUP` still has no `docs/SETTINGS.md` row (review N6, manager's call; a row would help
  the re-trial discoverability, `ENGINE_CHECKED` untouched, suite green).
* The `ref/DESIGN-*` citation in the CHANGELOG stays as X14 left it (force-add or repoint: manager's call).
* Whether the pipeline micro-batch path (answer 2) is worth planning as its own round.
