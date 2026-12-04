# D5 report - docs for Qwen4 reads beside decoding (1.2.16)

Branch `saguaro/q1-d5-fair-decode-docs`, base saguaro/dev (cbaae1a9f). Read commit 162cbce39 (branch
`saguaro/mac-q36-fair-decode`, the decode-twins code) for what it does; that commit is not merged into dev yet.
Docs-only run: no code built, no GPU touched.

## What changed (one commit per file)

1. **CHANGELOG.md** (248e82838) - a new **Qwen4-35B-A3B (several GPUs)** section in `### Saguaro 1.2.16
   (unreleased)`: the bullet "Other conversations keep writing while a long prompt is read" - each GPU runs a small
   decode copy (a decode twin, ~116-156 MiB a card) on high-priority streams beside the pipelined read; 4 T4s, a
   64K-token read while 3 chats write: the read 49.7 s, the chats keep 51 % of their speed; the 1.2.14 contrast (the
   pipeline drained after every chunk whenever another chat was writing, so reads went one card at a time under
   load); `SAGUARO_Q36_READ_BESIDE=0` is 1.2.14's behaviour. Because the bullet mentions the 1.2.14 limitation, the
   1.2.14 "Known:" line's promise - "(a fairer split comes in the next release)" - is removed; the line itself stays
   as 1.2.14 history.
2. **docs/TUNING.md** (68f58f7dd) - a "Reads beside decoding" bullet in the Qwen4-35B-A3B on several GPUs section
   (was not there from d4, which covered 1.2.11-1.2.13 only): the 1.2.14 pipeline, the 1.2.16 decode twins with the
   measured numbers, and the switches `SAGUARO_Q36_READ_BESIDE` (0 = 1.2.14's behaviour), `SAGUARO_Q36_BESIDE_LANES`
   (the twins' windows in flight; 1 or 0 = one at a time) and `SAGUARO_Q36_BESIDE_GRAPHS` (the twins' windows as
   CUDA graphs), plus the twin's off-by-itself below 1 GiB of VRAM free beside the K/V room (as the code branch's
   SETTINGS.md row words it).
3. **docs/NEW-MODEL-CHECKLIST.md** (ae18ab334) - section 2: "A read uses every card of a layer split at once" and
   "Decode keeps running during a read" now name the reference implementation - Qwen4 (1.2.14 pipeline + 1.2.16
   decode twins).

## Tests run (CPU-only, as the plan names them)

- `tools/test_settings_doc.py` (`/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py`): **6 tests, OK**
  (1.6 s). Output: `scratch/test_settings_doc.out`.
- `tools/test_readme_models.py` (`python -m unittest tools.test_readme_models -v`): **1 test, OK**. Output:
  `scratch/test_readme_models.out`.

## GPU tests left to the manager

None run here (docs only, and the decode-twins code is not on this branch). When `saguaro/mac-q36-fair-decode`
(162cbce39) merges, the checks that back the documented numbers are:

- `tools/qwen4/readpipe_check.py` on 4x Tesla T4 with the split-read args (`--split-gpus 4 --mtp 3 --kv-resident
  32768`): the `exact` arm (old vs new bitwise), `speed`, and `beside` (three slots decoding while a fourth reads;
  the code branch's version adds the arms old / between / beside / beside-eager and the steady-speed baseline). This
  is where the "~116-156 MiB a card", "49.7 s" and "51 %" figures should be re-confirmed.
- docs/NEW-MODEL-CHECKLIST.md section 1's load-based parity gate (a 64K+ read while 3 conversations decode, running
  conversations keep >= 50 % of their solo speed).

## Open questions

1. docs/SETTINGS.md on this branch still has no `SAGUARO_Q36_READ_BESIDE` / `_BESIDE_LANES` / `_BESIDE_GRAPHS`
   rows; they arrive with the code merge (162cbce39 carries them on its branch). Until then TUNING.md and the
   CHANGELOG name switches SETTINGS.md does not list - `tools/test_settings_doc.py` passes because this branch's
   engine does not read them yet. Worth a look after the merge that no SETTINGS.md row was lost in the conflict.
2. The 1.2.14 "Known:" line: I removed only the promise clause, keeping "Known: other conversations still write
   slowly while a long prompt is read beside them." as 1.2.14 history. If the whole line should go instead (the
   limitation is fixed in 1.2.16), that is a one-line follow-up.
3. The measured numbers (116-156 MiB a card, 49.7 s, 51 %) come from the plan / the fair-decode branch's
   measurements; they are not re-measured here. docs/MODELS.md and docs/SPEEDS.md get no 1.2.16 row (the plan does
   not ask for one; SPEEDS.md takes measured rows only).