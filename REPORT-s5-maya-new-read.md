# REPORT - S5: GLM, DeepSeek and MiniMax print the request's own read progress (new_read= / read_ms=) like QFN

ref/AUDIT-engine-parity.md item 1 closed for the three maya engines. Commits (this branch, on top of 7feb95cf6):

| commit | what |
|---|---|
| 07367ef69 | GLM: the PP lines carry `new_read=<n> read_ms=<ms>` |
| 4e1014576 | DS4: the PP lines carry `new_read=<n> read_ms=<ms>` |
| fc002158f | MiniMax: the PP lines carry `new_read=<n> read_ms=<ms>` |
| e50fd6d64 | serve/server.py: the maya drivers prefer the engine's own fields, keep the pos - reuse fallback |
| af31850fa | serve/test_server.py: MayaOwnReadFields - per engine kind: fields taken, fallback intact |

## What changed

**Meaning** (QFN's, `engines/qfn/src/program/generate.cpp`'s PP protocol note): `new_read=<n>` = THIS request's
tokens read so far, counted from where this read started - the reused / restored / parked base never counts -
and `read_ms=<ms>` = the time this request's read has actually been running (not the waits between pieces, not
the restore, not any queue time). All fields are appended `key=value` AFTER the last positional field, so every
existing field and its order stay as they were and a server that does not know the fields parses the old
positional ones exactly as before. None of the three engines needed a new clock: each PP line already carried
its read's own running time as the 3rd field - the appended `read_ms=` repeats that same figure, and
`new_read=` is the position minus the line's own reuse base, the figure the read's code already computes for
its tok/s. Hy4 and Inkling were not touched (their tasks are elsewhere); they print no fields, so the server's
behaviour for them is unchanged.

**GLM `src/program/generate.cpp`** - four PP prints, all with `ms = read_ms_since(t0)` (wall minus the decode
gaps taken inside the read, t0 after the restore):
* `prep_tail` (token-path chunks, solo and the multi tail): `new_read = i - reuse`;
* the batched path's `pp_line`: `new_read = done` (its position is `reuse + done`);
* the `--parallel` Reader's progress line: `new_read = rfrom + done - rreuse` (captured as `reread`);
* `reader_finish`'s final line before the tail: `new_read = g.sa - g.reuse`.

**DS4 `src/ds4/ds4_main.cpp`** - both PP prints (the in-run progress beat and the per-64-token line):
`new_read = pos - from`, `read_ms = ms` = `P.read_ms` (+ the run in flight on the beat) - parity 2's
accumulator, which counts only the prompt runs; the waits between pieces and the other conversations' pieces
do not enter it.

**MiniMax `src/mm3/mm3_main.cpp`** - solo `pp_line`: `new_read = done - from`, `read_ms = ms` from the parity-2
t0 taken after the slot save / read-back; `--parallel`: `new_read = a - bfrom2`, `read_ms = ms` with the other
requests' decode steps (`g.gap_ms`) out.

**`serve/server.py` (StrataEngine, the maya drivers)** - new `_pp_read_fields(f)` static helper (the parse of
the appended fields, `(None, None)` for an engine before them) and both PP paths:
* solo `generate()`: when the line carries `new_read=`, `_tls.own_pp` gets the line's position with the rate
  `new_read / read_ms` (falling back to the line's tok/s mean when `read_ms` is 0/absent) and the read callback
  is called `cb(new_read, own, False, False, read_ms)` - so `Service._note_read` books the request's OWN count
  and pairs it with the engine's own clock (the Monitor row's rate, the read window, the peak); without the
  fields the old `cb(pos - reuse, tok_s)` runs untouched, `progress` / `progress_reuse` / the stream's
  `prompt_progress` unchanged in both cases;
* `_generate_multi()`: the same on the rid-tagged line (fields scanned after the reuse field `f[7:]`).

The QFN driver keeps its existing handling (its own lines had the fields first); `serve/qfn_engine.py` was not
edited (no change to `engines/qfn/serve/server.py` was needed, so the extractor had nothing to re-run).

## Tests

* `serve.test_server` (the plan's module) - **203 tests, OK** (197 before + 6 new), run twice at the final
  state, `scratch/test_server_final.log`. New class `MayaOwnReadFields`, copies of the QFN cases in
  `serve/test_read_rate.py` driven through the real `StrataEngine` driver:
  - GLM solo: fields taken, rate = new_read / read_ms (not the line's wall mean), `own_pp` carries the live pair;
  - DS4 solo: a restored read whose reuse field says nothing - 100 / 3,154 taken, not pos - 0;
  - DS4 solo, engine before the fields: `pos - reuse` fallback, no engine clock - as before;
  - MiniMax multi (rid-tagged): fields taken; and its fallback case;
  - the Service level: `read_pos` / `_read_counted` = 3154, the engine pair `read_eng_n/read_eng_ms` =
    (3154, 7900), `_own_read_rate` = 3154 / 7.9 s.
* `tools/check_hip_compat.py` - OK ("every CUDA name and header the HIP build compiles has a mapping").

## Build

* CUDA sm_75, CUDA 13.1, NEW dir `scratch/b-sm75` (`cmake -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75`, ninja `maya maya-ds4 maya-mm3`): 161/161 steps, no errors - `saguaro-glm`,
  `saguaro-ds4`, `saguaro-mm3` linked; build.ninja confirms every CUDA compile used compute_75/sm_75.
  Log: `scratch/build-sm75.log` (only pre-existing warnings, none in the touched files).
* HIP syntax check: NOT run - `tools/hip_syntax_check.py` needs a ROCm clang (`--rocm`) and this box has none
  (checked: no /opt/rocm anywhere; `SAGUARO_HIP_SYNTAX_ROCM` unset). It scans only `*.cu` files and this task
  changed none - the three touched engine files are host `.cpp`, and they compiled clean for sm_75 with the
  same arguments the AMD build compiles them with; `check_hip_compat.py` (the CI's no-GPU AMD check) passes.

## Open questions

1. **HIP side unverified by a compiler here** (no ROCm on this box, see Build). The AMD build compiles these
   `.cpp` files with the host compiler and the change adds no CUDA names - the risk looks nil, but only a
   ROCm box's `tools/hip_syntax_check.py` (or a real AMD build) can close it.
2. **No read-end line for the maya engines**: with no RDONE/BRA equivalent, the request's FINAL figures still
   come from the last PP step (the Service's end-of-request `read_engine` path stays the prompt-minus-reused
   fallback for them - unchanged behaviour, parity item 3 was already "yes" via RESUME + PP + DONE). A future
   item could give them an RDONE-style close; this plan asked only for the PP fields.
3. GLM's fourth PP print (`reader_finish`'s final line, not listed in the plan's line list - the plan numbered
   it before a 23-line drift) also got the fields, so every PP line of these engines carries them and a read
   never mixes lines with and without them.
