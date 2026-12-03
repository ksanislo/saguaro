# REPORT - N2: Qwen3.8-27B roadmap (planning task, 12-02)

Branch `saguaro/q1-n2-qwen38-27b`, three commits, planning only: read code, write the roadmap, no
engine code, no GPU touched (nothing built, nothing run on a card, no nvidia-smi).

## What changed

- **`ROADMAP-q38-27b.md` (new)** - the deliverable. Decides option **(A): a dense family in the
  QFN engine**, not (B) a Basalt-modelled new engine and not (C) a llama.cpp wrap. The route:
  grow the q36 path (`engines/qfn/src/qwen35/`, Saguaro's existing second qwen35-family GGUF)
  with a dense-FFN branch; port kernels/numerics from **strata-dense, which our own git already
  holds as `origin/pr/775`** (b1ec14561 + 9ed577bf1: exactly Qwen3.8-27B - 48 Gated DeltaNet + 16
  gated attention + dense FFN + MTP/DFlash2, Volta MTP 83.8 tok/s, 256K context on 32 GB);
  multi-GPU by this repo's own tensor-parallel recipe (`src/ik2` `--tp`, the DS4 host-mapped
  all-reduce - the T4s have no P2P and dense-27B decode is bandwidth-bound, so TP, not
  Flash-Next's layer split, is what beats llama.cpp's `-sm tensor` on 4x T4). Phases P0..P8, each
  merge-sized with its CPU checks, its `tools/card_tests` rows and its speed check vs the
  llama.cpp profile; memory fit per quant (IQ3_S default on the 16 GB single cards, Q4_K from a
  second card or on the P40, Q8_0 a 4-card file) on 1x/2x/4x T4, RX 9070 XT, P40, M2 Max; eight
  named risks.
- **`ref/q38-dense-notes.md` (new, `git add -f` past the shared `ref/` exclude - the house way,
  as ref/glm.py et al. were added)** - the survey the roadmap cites: strata-dense's quoted numbers
  and limits, the q36 engine's state (batch protocol, --batch 8, MTP/vision present, no TP/elastic/
  disk-sessions, gfx906 gate), the TP precedents, the vendored llama.cpp qwen35 spec pointers, the
  card-test toolbox, the speed table, and an explicit list of what is NOT in this worktree.
- **`REPORT-n2-qwen38-27b.md` (this file, `-f` past the per-name exclude, the house way).**
- `serve/qfn_engine.py` untouched (nothing changed in `engines/qfn/serve/server.py`, so no
  re-extraction owed). No source, docs, CMake or config file touched.

## Commits

1. `N2 step 1 (planning survey)`: ref/q38-dense-notes.md
2. `N2 step 2 (planning)`: ROADMAP-q38-27b.md (with the path fixes found by re-checking every
   cited file/test against HEAD: engines/qfn/serve tests, pruned tools restored from history,
   `SAGUARO_Q36_VERIFY`'s current name)
3. this report

## Tests run and results

- The plan names no test module for this planning task, so none was run ("only the modules the
  plan names"). CPU work was read-only git/tree inspection.
- Attempted `tools/check_markdown_links.py` for the new docs: **not in HEAD** (upstream-only,
  2f127b758 not an ancestor) - noted in the roadmap's P0; links checked by hand instead: the
  roadmap's single relative link (`ref/q38-dense-notes.md`) resolves.
- Every `git show <sha>:<path>` readback quoted in the roadmap was executed and printed the
  quoted content (strata-dense commit/file list, tools/qwen35/q36_lgcmp.py,
  tools/dflash2_pack.py at both historical paths); every file:line pointer quoted in the ref note
  was opened and re-read.

## GPU tests owed by the manager (none run here - none can be run here)

From the roadmap's phases, all via `tools/card_tests/` with `SAGUARO_TEST_EXE`:

- P0: re-measure the llama.cpp `-sm tensor` profile for Qwen3.8-27B on mangonel 4x T4
  (clock-locked) + single-card llama.cpp runs (9070 XT, P40) - the bar table.
- P2: 1-card load/answer + `--bench` vs llama.cpp + `end_marker.py` (9070 XT + P40, IQ3_S, Q4_K_M).
- P3/P4: `pause.py` both modes (also under `--tp`), throughput A/B, `health.sh`; **P4's pass row:
  4x T4 `--bench` vs the bar** (plus the 2x T4 row).
- P5: `save_restore.py`, `park.sh` / `park_beside.sh`, `elastic_start.py`, l10/l11-style rows,
  `end_marker.py` past the trained length.
- P6: picture read/answer + marker rows (9070 XT + 4x T4).
- P7: drafting on/off `--bench` A/B (4x T4 + 1x).
- P8: the parity four re-run per platform row (RX 9070 XT HIP, P40 Pascal, M2 Max Metal later).
- `tools/card_tests/test_card_checks.py` stays green as the CPU gate for the checker tools
  (44 OK as of HEAD; unchanged here).

## Open questions

1. **The bar's numbers**: AGENTS.md (mangonel's llama.cpp profile) is outside this worktree - the
   roadmap keeps the table with the cell open; P0 pins it.
2. **Basalt**: not readable here (outside-path rule) - described from the plan text only. Before
   P2/P7 copy any dense-core/DFlash logic, someone with `/data/llm/ref/basalt` should copy the
   exact quotes into `ref/` the way the llama.cpp sources already are. Same for the
   `dflash-blocked-tensor-split` issue text (only its meaning per the plan is quoted).
3. **The artifact**: does a Qwen3.8-27B MTP-GGUF (nextn block) exist as a file variant, what are
   the exact quant names/sizes/SHAs (unsloth UD-*? the survey only proves a plain
   `Qwen3.8-27B-Q4_K_M.gguf` and a Qwen3.8-27B mmproj f16 ran), the trained context, the real
   geometry? All P0 (the memory table is a bpw estimate until then).
4. **A DFlash2 pack for the 27B** may not exist - P7 is written parkable, MTP carries drafting.
5. **tp4 vs two tp2 halves** on 4x T4 is a measurement call for P4 (all-reduce tax over these
   no-P2P sockets); the roadmap pre-commits only the bar-beating condition.
6. **Q36's own parity debt** (elastic/disk-sessions/park, missing there too): the roadmap's P5/P6
   land in the shared dense/q36 engine files - the manager may choose to fold q36's parity into
   the same phases once the dense family drags them in.
7. Whether the vendored `ref/upstream-llama.cpp` should gain the qwen35 `models.cpp` graph (the
   current copy has only the `models.h` declarations) - would help P1/P2; re-fetchable from the
   pinned sha per that directory's README.
