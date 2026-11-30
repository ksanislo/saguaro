# U84b FIX-REPORT - round 2 (review of the Ling-3.2-air wiring, bccf5698f..ae5f3124b)

Finding -> what was done, which commit, how it was checked. `REVIEW-RESULT.md` round 2's verdict was FIX-FIRST.
The records this one replaces stay where they are: round 1's coder record is `FIX-REPORT-u84b.md` (untracked until
this round committed it, with its item 4 and its test counts corrected), and the U84a manager report - with the
manager's "Round 1 review" section appended to it in `d1a0c9cd4`, whose item 4 named the three gaps and whose last
line counted `tools.test_maya_quants` at 32 - is `d1a0c9cd4:FIX-REPORT.md` (rounds before it: `30fe793b0`,
`ab7203c8b`); both are superseded here and in `REPORT-u84b-ling.md` step 3, which carry the corrected list and
counts. Every step below was committed on its own; the test modules were run one at a time and the builds only through
CMake; nothing outside this worktree was touched (scratch logs: `scratch/r2-objcheck.log`,
`scratch/r2-ling-target.log`, `scratch/r2-ling-target2.log`, `scratch/r2-recfg.log`, `scratch/r2-catalog.py`,
`scratch/r2-gguf-probe.py`).

## 1. "The gate record and the port tracker are outside the repo" - fixed (`b433bd0e6`, `95732e893`, `11952d0c8`)

- `REPORT-u84b-ling.md` step 3 is written instead of "(see below)": the default build (338 targets, no ling among
  them), `saguaro-hy4` compiling and linking at sm_75, `saguaro-ling` not building with its two real port items, the
  HIP syntax check owed (no ROCm here, now doubly), `--setup --dry-run` not existing in `saguaro.py` (so
  `tools/test_setup_ling` stands in, and the refusal in `check_pc` is the dry run users actually get), and the six
  modules with the counts this HEAD prints.
- `FIX-REPORT-u84b.md` - the file `CMakeLists.txt` sends its reader to - is committed, with its item 4 rewritten into
  the list a port engineer can follow: (i) `ling_model.cu` wants `maya::ds4::gguf::iq::mv_heads` at :2127, :2142,
  :4108, :4130 while the flat `src/ds4/ds4_iq.cuh` its `#include "ds4_iq.cuh"` resolves to declares `mv` alone
  (this tree carries `mv_heads` only in the nested `src/hy4/ds4/ds4_iq.cuh:168`, where upstream's flat header has it
  at `v1.1.84:src/ds4/ds4_iq.cuh:168`); (ii) `ling_parity.cpp` reads both copies of `ds4_gguf_cpu.hpp` in one TU
  (its own include the flat `src/ds4` one, `ling_parity.hpp:5` -> `src/hy4/hy4_lane.hpp:15` the nested one) and the
  two define `maya::ds4::gguf`'s `kMxCpuMaxN`, `IqCpu`, `MxTier`, `mx_act_bytes`, `mx_quant` twice, plus
  `mx_rows_tier`'s default argument.
- The two claims that were wrong are named as wrong, not quietly dropped: `ds4_iq::mma_run` is called nowhere in
  `src/ling` (`grep -rn "mma_run\|dsmm_run" src/ling` empty), and `ds4_iq.cuh` is on this target's include path
  (`src/ds4` in `target_include_directories`, `CMakeLists.txt:1155`, the same list `v1.1.84:CMakeLists.txt:1248`
  gives). The third round-1 item (what `ling_parity.cpp` wants is the nested copy's `iq_cpu_q4x_*` lane, declared at
  `src/hy4/ds4/ds4_gguf_cpu.hpp:86` and not called from `src/ling` at all) is restated as the header-collision item.
- `scratch/ling-final.rc` is `RC=124`: recorded in both files, so the round-1 "final" pass is not read as a clean run.
- `CMakeLists.txt`'s EXCLUDE_FROM_ALL note now states what the tree shows (and the count: fourteen objects, twelve
  compile, two fail - the `9254cdda0` message's "13" was my miscount). Re-configured over the edited file: rc=0, and
  `ninja -n` still plans no `saguaro-ling` target.

## 2. "`glm_env.hpp:16` includes `maya/platform/env_alias.hpp`, which this tree does not have" - fixed (`9254cdda0`)

`include/maya/platform/env_alias.hpp` is taken from the renamed intake (`ed251f755`, v1.1.84 + the Saguaro rename
layer), byte-identical to it - the same provenance its six siblings have, so the next intake merges here without a
conflict and nothing is hand-renamed in the tree (`docs/UPSTREAM.md` section 2: a missed name is a tool bug, never a
hand edit). The intake's header comment reads oddly where the rename tool rewrote the prefix words in prose
("Maya's settings are SAGUARO_X; the older SAGUARO_X still works as a fallback") while its code still aliases
`STRATA_*` to `MAYA_*`, which nothing here reads: left exactly as the tool wrote it and flagged here rather than
fixed by hand - the tool's rule table (`tools/saguaro/rename_rules.py`) is where that belongs, and the alias itself
is inert for Saguaro.
Checked with the target's own flags: `glmd_dec.cu.o` and `glmd_batch.cu.o` compile (RC=0), and `ninja saguaro-ling`
now gets through 12 of its 14 objects - the fatal include is gone and what is left is the port. Nothing else in the
tree includes the header (only `src/kernels/cuda/glmd_dec.cu` / `glmd_batch.cu`, which build only into
`saguaro-ling`), so no other engine's environment handling moves.

## 3. "The branch offers a setup that cannot complete anywhere today" - fixed (`eea53eb7b`)

The sizes stay pinned and the wiring stays; the promise is taken back, through the mechanism the review named:

- `saguaro.py`: `LING_PORT_PENDING` (one plain line beside `NO_ENGINE`) is what `family_unavailable("ling", ...)`
  returns for CUDA and HIP (Metal keeps its `NO_ENGINE` line, checked first) - so the picker row is marked
  "not on this PC's GPU yet" with the reason, picking it stops the setup with `NOT_HERE` before anything is built or
  downloaded, and an earlier Ling config no longer becomes the default; `check_pc` says the same for
  `--setup --model ling*` in step 1, beside the `hy4` / `ik2` arms, so the command line cannot reach the failing
  build either; `--model`'s help says its engine does not build with this version yet.
- `serve/model_pull.py`: the Models-page catalog lists no ling sizes while the port is owed, so neither the page nor
  `/api/pull` offers a download whose setup would refuse it. `ling_published` keeps its table meaning.
- `README.md`'s table row, `docs/MODELS.md` (TOC line plus a note above the section) and `docs/AMD_SAGUARO.md` (the
  what-runs-on-AMD table, whose own header asks it to track `NO_ENGINE`, and a note under its section) say it plainly.
- `tools/test_setup_ling.py`: the picker test asserts the mark and the reason and the demoted default, and a new test
  asserts a pick of the row fails with `LING_PORT_PENDING` / `NOT_HERE`. 33 OK (1 Windows-only skip).
- Feature-off check: `family_unavailable` gains a `family == "ling"` arm after the `NO_ENGINE` lookup, `check_pc` a
  `family == "ling"` arm, `catalog()` one `fam == "ling"` line - every other family's path is the same code as before.

## 4. "The 2c Models-page/server changes have no test at all" - fixed (`73fe7b188`, with nit 1's `7a348bf9c`)

`tools/test_ling_fit.py`'s set-aside line is gone and its `serve/models.py` parity class is here. Upstream's
(`v1.1.84:tools/test_ling_fit.py:96`) rides along in shape - the shown settings, the one-at-a-time refusal, a `--kv`
rewrite - and the rest covers what this tree's 2c actually wrote: the config `write_config_ling` writes read back
(context `--max-context` and `--ctx`, `--kv fp16` -> f16, `--drafting auto` shown as on, pictures from `--mmproj`,
parallel 1); `choices` are the engine's own (draft on/none, kv f16/q8, images only with the mmproj); `apply` writes
only flags `saguaro-ling` parses (`--kv`, `--drafting`, `--vision`, `--gpus 0,1`, `--prefill-chunk`, `--cpu-threads`,
asserted against the engine's flag set), leaves a config alone when nothing changed, and refuses a KV it has not
got, `dspark` as its drafter and a key that is not a ling setting; `ONE_AT_A_TIME` refuses `parallel: 2` and takes
`parallel: 1` without a flag; and `describe` gives the card family `ling`, `ok` with its files, `LING_CONTEXTS` and a
Context range of the `ling` engine kind with the GGUF's trained 262,144 top. 12 OK.
Checked that it bites: passing the `--gguf` file where the folder is asked for and writing `--kv` under an unknown
flag both fail here (4 failures), with `serve/models.py` unchanged afterwards.
What is *not* covered: `serve/server.py`'s ling hunks. They are the same three lines of plumbing the review listed
(`REPORT_LINES`, `NO_LIVE_TURBO`, `--ctx`/`--layer-split` at the two start sites, `INFO spec=`), and this branch's
serve tests exercise no ling path in the server; the Models-page half - the part U84a deferred a test for - is the
one that now has one. Adding server-level ling starts would mean new fixtures rather than restoring a deferred test,
which is a different piece of work.

## 5. Nit 1 (`trained_context_of` passed the file to a directory glob) - fixed (`7a348bf9c`)

`serve/models.py` passes `gp.parent` in both cases, as the GLM arm above it does; a shard set has its
`-00001-of-NNNNN` there anyway. Before: `trained_context("<file>")` is None (`serve/models.py:280` globs a
directory), so every ling config's slider showed `CONTEXT_FALLBACK_MAX` by coincidence and no `trained` top;
`scratch/r2-gguf-probe.py` shows the two sides (dir -> 262144, file -> None). Covered by the parity class's
trained-context test.

## 6. Nit 2 (the record's test counts) - fixed (`b433bd0e6`)

`tools.test_maya_quants` runs 26 (1 env skip), not the 32 the round-1 record's module list said. The counts now in
`FIX-REPORT-u84b.md` and `REPORT-u84b-ling.md` step 3 are the ones this HEAD prints: 26 / 33 / 3 / 197 / 7 / 12.

## 7. Nit 3 (`catalog()` re-imported `saguaro` inside the per-row loop) - fixed (`62e2a305b`)

Read once for the loop, and only when the table has a ling row at all, matching the file's other three lazy
imports. Checked both ways: no ling ids today; with `LING_PORT_PENDING` patched empty the three sizes come back at
their `download.json` sizes (36.9 / 46.0 / 59.2).

## Observations - no code change, noted where they belong

- `--setup --dry-run`: no such flag; recorded in step 3 rather than invented.
- The HIP syntax check stays owed (no ROCm on this box) and step 3 now says it is doubly owed; whoever lands the
  port runs CUDA sm_75 and `gfx1100` / `gfx1201` together.
- `serve/web/lib.js`'s `NAME_WORDS` without "ling" is upstream v1.1.84's behavior too - cosmetic, left alone.
- `saguaro.py`'s `FAMILIES` order (`ling` between `hy4` and `ik2`) vs `tools/maya_quants.py:19` (ling last): nothing
  pairs the two lists, as the review verified; left as the picker's order.

## Verification (one module at a time, as the plan names them)

- `python -m unittest serve.test_server` - Ran 197, OK.
- `python -m unittest tools.test_maya_quants` - Ran 26, OK (1 env skip).
- `python -m unittest tools.test_setup_ling` - Ran 33, OK (1 Windows-only skip).
- `python -m unittest tools.test_maya_refresh_targets` - Ran 3, OK.
- `python -m unittest tools.test_docs_new_engines` - Ran 7, OK.
- `python -m unittest tools.test_ling_fit` - Ran 12, OK (planner + the restored `serve/models.py` parity).
- `python tools/saguaro/extract_qfn_engine.py` reproduces `serve/qfn_engine.py` byte-identical; the tree stayed
  clean afterwards (it was not hand-edited).
- CMake: re-configuring `scratch/u84b-review-cfg` over the edited `CMakeLists.txt` - rc=0, default plan still free of
  ling; `ninja -k 0 saguaro-ling` - 12 of 14 objects, the two port failures as recorded.
