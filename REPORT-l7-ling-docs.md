# L7 (1.2.7) - Ling-3.2-air docs after L5/L6: the section-5 drift fixed (report)

Branch `saguaro/q1-l7-ling-docs` off dev at `ae090f7e9` (after the L5+L6 merges). Docs only - no code
beyond the one CMake comment the plan names; no engine, no server, no GPU, nothing outside the worktree.

## Step 0 - the starting map

`ref/REPORT-a2-parity-127.md` copied in as its section 5 "S docs drift" item says: the source worktree
is off-limits from here, so it was re-extracted from this repo's own history (commit `ea56ad97d`),
the same way the a1 report was carried in. `ref/` is in the shared exclude, so it rides with `-f`,
the house way. Commit `3e1c64609`.

## Step 1 - docs/MODELS.md (`501f49495`)

* TOC line: "(its engine builds for NVIDIA; its AMD build is still owed)" -> "builds for NVIDIA and -
  under Linux - for AMD, measured on an RX 9070 XT".
* The glance table (## All models at a glance) gains its Ling row, between Hy4-Flash and Inkling 2
  Mini: engine `saguaro-ling`, the three Maya sizes and ids, sizes 36.9 / 46.0 / 59.2 GB, ~48-68 GB of
  VRAM + RAM at 262K, NVIDIA sm_61+ with Pascal second class and "its first P40 run still owed", AMD
  RDNA 3 / 3.5 / 4 under Linux measured on an RX 9070 XT (2K read ~1800, 37.5 writing), pictures yes.
  Table verified at nine pipes per row (header + separator + 7 model rows -> 9 after the insert).
* The section's `>` note: "On AMD its engine's HIP compile has never been run, so ... stops in step 1"
  is gone; it now says the HIP build is in, `--setup --backend hip --model ling-3.2-air-maya-s` is
  offered on one RDNA 3 / 3.5 / 4 GPU under Linux, and an RX 9070 XT ran that setup end to end.
* The Maya-S "Runs on" cell: "... under Linux once its HIP build is checked (the note above)" ->
  "... under Linux - the HIP build, run end to end on an RX 9070 XT (the note above)".
  The sentence test_models_doc reads once per family ("Its context menu: 8192 to 262144 tokens") was
  left exactly as it is.

## Step 2 - README.md (`a2d29f8f1`)

The "Runs here on" table gains `| Ling-3.2-air | ✓ | ✓ | | |`: ✓ on the 4x Tesla T4 (Maya-S, 131072
context, drafting on by default again) and the RX 9070 XT; blank on the Tesla P40 (the sm_61 build is
in since L5 - the run is owed, tonight per the plan) and on the Mac (no Metal engine for it).

## Step 3 - CMakeLists.txt (`31c451091`)

The ling block's stale note (now 1224-1227; the reports cite 1221-1223/1222-1224 depending on the
round) is replaced: "the HIP path of src/ling has never been compiled in this tree ... and saguaro.py
still refuses a Ling setup on hip until it is done" -> the HIP path is compiled and run since L6, the
check covers the build's configs (gfx1100 / gfx1201), the RX 9070 XT built it in build-hip and ran the
setup, and the setup offers it on one AMD GPU under Linux (AMD Windows still refused). Comment-only -
the L6 review held this edit for exactly this step; per cmake's rules it re-hashes the ling target's
sources, so PCs rebuild saguaro-ling once (the manager's note).

## Step 4 - docs/SPEEDS.md (`0f1bffc91`)

The table gains a Ling-3.2-air column between Hy4-Flash and Inkling 2 Mini, with the two rows
measured here and nothing else:

* **4x Tesla T4**: **32.0** writing, Maya-S at 131072 ctx, drafting on; the cell says 25.2 with
  drafting off (the CHANGELOG's +27% run). No read figure is measured for that run, so the cell names
  only writing.
* **RX 9070 XT**: **37.5** / 1806 - Maya-S at the 32K context the setup offered; the read is a 2K
  prompt, and the footnote now says so (every other cell reads 8K). 37.5 and ~1800 are the
  CHANGELOG's figures; 1806 is the L6 card note's exact one.
* Tesla P40 / 2x T4 / 1x T4 / M2 Max cells stay empty - the "empty means not measured yet" line covers
  the P40: the build is in, the run is owed.

Numbers: every figure quoted is one this repo measured (CHANGELOG 1.2.7 + the L6 card runs); the P40
is nowhere claimed as run.

## Tests run (CPU only, one module at a time, /opt/llm/saguaro/.venv/bin/python)

* `tools.test_models_doc` - 6 OK (once mid-way, once after every edit).
* `tools.test_docs_new_engines` - 7 OK (after the README row and again after the SPEEDS column; it
  pins the SPEEDS Hy4/IK2 cells and the README links).
* `tools.test_settings_doc` - 5 OK.
* `tools.test_rename_upstream` - 37 OK (it owns the CMakeLists macro-quote rules the comment sits in).
* Not run: anything GPU or ROCm (hip_syntax_check, engine builds, ctests, servers).

## Left to the manager (GPU)

1. Ling on the Tesla P40: sm_61 setup + smoke - owed since L5, "tonight" per this plan; then drop the
   "its first P40 run still owed" clause from the glance row and can fill the P40 cells.
2. Ling on the RX 9070 XT with drafting on (MTP speed after LF1, from the L6 manager list) - the docs
   today quote the AMD run's 37.5 without naming drafting state.
3. The saguaro-ling rebuild for every PC once this branch merges (the CMake comment re-hashes its
   sources; expected, said in the commit).
4. Ling past 262144 with elastic YaRN (a1/a2 item, still unmeasured - the menu still stops at 262144,
   untouched here).

## Open questions

1. Residual drift that a2's list (and so this plan) did not name, left untouched for the record:
   docs/AMD_SAGUARO.md:16 and 312-323 still say Ling's "HIP compile has never been run: the setup does
   not offer it on AMD" (L6 step 5 listed this page; the merge did not touch it); README.md:17's hero
   model list has no Ling (and no ERNIE) row of names; docs/MODELS.md:3 "runs six models" predates
   Ling and ERNIE; docs/LING.md:29 "Radeon RX 7000 / 9000 cards ... have not been run here yet" now
   sits against the RX 9070 XT run. None is test-pinned; say the word and they can go the same way.
2. The glance row's "no fixed default" for the Ling sizes follows ling_fit (DEFAULT_QUANT is the
   local-GGUF entry) and LING.md's "largest size that fits without SSD reads" - confirm that matches
   the setup's question.
3. The RX 9070 XT read cell: 1806 (the card note's number) or ~1800 (the CHANGELOG's)? The table's
   other cells avoid "~" for own measurements, so 1806 it is - flag if the rounded figure is wanted.
