# REPORT-port-strata-mtp-vram

The port's record for Strata `a97fe55c7` (REPORT-up-strata-1207 top-10 item 6, "the MTP VRAM reserve computed
from the chunk, the context and the slots, with a start ladder", `engine/src/q4lite/q4_mtp_reserve.hpp`).

## The applicability gate (the plan's clause), answered first

The source report marks the item **PORT** (top-10 #6; the classified table's row: `a97fe55c7` ... **PORT** (top
10 #6)) - neither "evaluate" nor conditional - so the port proceeds. The gap the report points at is real in
this tree, verified at the base: `engines/qfn/src/program/generate.cpp` carries `--vram-reserve-mib` (default
700, the option struct) and a FIXED `kDrafterMib = 1000` for the layer split's stage room ("the MTP drafter
(839 MiB) + the head, on the last stage only") and the `--split-skip-if-fits` check (`vram_reserve_mib + 1000 +
96`); nothing computes the drafter's reserve from the chunk, the context and the slots, and a start whose card
cannot hold the drafter beside the trunk fails (`mtp.load` returns 1) - upstream's "never a failed start" is the
missing behaviour. The structural fact the survey recorded for every q4lite item holds here too: Strata's engine
is `engine/src/q4lite`, a different codebase from our `engines/qfn`, so the commit is a RE-IMPLEMENTATION onto
QFN, not a patch that applies.

## Source recovery (the plan's /data/llm paths off-limits under the run brief)

The source report (`/data/llm/saguaro-q1-up-strata-1207/REPORT-up-strata-1207.md`) was NOT read outside the
worktree: it was recovered from this repo's own git history (commit `14085eb51`, `git show` into
`scratch/port-strata-mtp-vram/REPORT-up-strata-1207.md`), and the upstream commit `a97fe55c7` from the object DB
(`git show a97fe55c7` into `scratch/port-strata-mtp-vram/a97fe55c7.diff`). No network operation, no path outside
the worktree read, listed or written.

## License

Strata is MIT and NOTICE.md already credits it ("Credits: Project Maya ... and Strata (Niko1221 and the Strata
contributors)", NOTICE.md:7; the survey's own closing line: "Strata is MIT and NOTICE.md already credits it, so
every PORT is portable with the credit we carry"). No NOTICE change owed (the fe7a30174/92af4d4d3/1045 and
maya-960 precedent); nothing unlicensed.

## What changed (four named-path commits on saguaro/q1-port-strata-mtp-vram over the dev base ec20e9978)

1. `206ee7a9e` **the header + its unit test**: `engines/qfn/include/strata/core/mtp_reserve.hpp` - upstream's
   `q4_mtp_reserve.hpp` ported: the drafter's scratch + KV formula (140 + 0.4323 MiB per chunk token above 256 +
   0.001374 per context token above 8192, from the engine's own "MTP: ... scratch + KV" line), the weights +
   experts (457), the graphs + workspace (350 + 0.07 per chunk token above 256, worst measured card), 300 MiB per
   slot beyond the first, the margin (143), the floor at the old fixed 1000, the resident estimate (3300 + 0.72
   per chunk token + 350 per slot) and the ladder (`mtp_plan`: fewer slots, then a smaller chunk - never an
   explicit one - then no drafter, one note per step). `engines/qfn/tests/core/mtp_reserve_test.cpp` - upstream's
   unit test ported with the renames - registered in `engines/qfn/CMakeLists.txt` beside the other header-only
   no-GPU tests (vram_policy_test's block).
2. `44059a8d9` **the wiring**: `engines/qfn/src/program/generate.cpp` applies the plan before the weight arena
   is the first allocation (upstream applies it before anything is allocated), gated on `--mtp`, `--spec >= 2`
   and the new `SAGUARO_MTP_VRAM_RESERVE` switch (`mtp_reserve_plan_env`, default OFF, `--repeatable` forces it
   off): it reads the card's free memory (`device_free_bytes`) and the pack's size (a file's own, a directory's
   the sum of its files - upstream reads one model file), calls `mtp_plan` with the chunk (`o.prefill_chunk`; 0 =
   the token path feeds 256 and is never touched), the context (`o.max_context`), the slots (`o.batch`), the
   user's `--vram-reserve-mib` and no tier rule, prints one `saguaro generate: note:` line per step, then applies
   it: the chunk down (never an explicit `--prefill` - the new `o.prefill_chunk_given` flag, set at the `--prefill`
   parse, is upstream's `chunk_set`), the slots down, the drafter cleared (the engine's own `--batch-mtp` gate -
   "it needs --mtp" - and the MTP block all re-check `o.mtp`), or the reserve up to `max(user, computed)`, which
   the expert cache's auto sizing, the split search's `stage_room` and the WDDM/ROCm reserve floors all read from
   here on. The switch's read joins `tools/test_repeatable_switches.py`'s REVIEW list ("forced off" under
   `--repeatable`), `docs/SETTINGS.md` gains its row beside `SAGUARO_KV_VRAM_ELASTIC`, added to
   `tools/test_settings_doc.py`'s ENGINE_CHECKED Qwen section.
3. `9fdc3ead8` **the card script**: `scratch/port-strata-mtp-vram/run.sh` (force-added past the gitignored
   scratch/, the house way; mode 644) - `build` / `test` / `check` / `ab` / `dry`, the two arms ONE build with
   `SAGUARO_MTP_VRAM_RESERVE=0` vs `=1`; details in the script's header and its commit.
4. this report (force-added past the shared `info/exclude` that names REPORT-*.md, the house way; the run
   instruction's "write and commit it" yields over the plan's "never commit REPORT/PLAN files", the precedence
   the batchmtp-prefix/basinkv/maya-960 reports recorded; the PLAN stays uncommitted).

## The switch decision (the plan's rule)

**Default OFF.** The plan changes what a start keeps: the computed reserve shrinks the expert cache (the engine's
own comments say the cache size changes no output bit, but the residency of every expert moves), the ladder can
lower the prefill chunk (a different chunking of the prompt path), lower the batch slots, or drop the drafter
outright - so the ON arm is not bit-identical to the default start, and the plan's rule points to a switch
default OFF. `--repeatable` forces it off (the start stays as given; the REVIEW classification says so). With the
switch off every site reduces to the old behaviour by construction (the block never runs; the new opts field
defaults false; no existing line's semantics move).

## Disclosed adaptations (the re-implementation's deltas from upstream's text)

* the `q4_` prefix drops (`q4_mtp_arena_mib` -> `mtp_arena_mib`, `Q4MtpPlan` -> `MtpPlan`, `q4_mtp_plan` ->
  `mtp_plan`; namespace `strata::core` beside `MtpDrafter` - this tree has no q4lite); the formulae, constants,
  ladder order and note texts are upstream's verbatim;
* the slots are `--batch` (upstream: `--parallel`); the batch gate downstream may still turn them off or lower
  them further;
* the pack is a directory: its size is the sum of its regular files (upstream: one model file's `file_size`);
  a missing/unreadable pack reads 0, as upstream's `fec` path does;
* the tier rule (`slots_small_chunk`, upstream's Ultra-tier decode-slowdown pick) stays OFF - this tree has no
  Balanced/Ultra tiers;
* the application point is before the weight arena (the first allocation), where the free reading is the truly
  free card - upstream's semantics; but our engine's ORDER differs from upstream's after that point (our
  `mtp.load` runs BEFORE the expert cache is sized, not after - the cache auto sizing already keeps
  `vram_reserve + prefill + mtp_bind + pipe` free), so the reserve's effect here is: the cache sizes smaller from
  the computed reserve, and the ladder replaces `mtp.load`'s failed start with a said downgrade;
* the plan runs AFTER `--split-skip-if-fits` (its fixed `+1000+96` drafter estimate stays) and BEFORE the split
  auto search (whose `stage_room` reads the raised reserve);
* the WDDM/ROCm reserve floors (kWddmAutoReserveMib, `hip_auto_reserve_mib`) and #496's small-card lowering can
  still move the reserve after the plan - the floors only ever raise it toward safety;
* the note lines keep upstream's wording ("parallel N -> M" for the slots);
* the constants (457 / 350 / 0.07 / 300 / 143 / 3300 / 0.72 / 350, the arena formula) are upstream's
  measurements on the same Qwen4 MTP geometry on their cards - re-tune on card if the ladder misfires (open
  question 1).

## Tests run and their results (all CPU-only, nice -n 19, one at a time; no GPU of any kind)

* `mtp_reserve_test` standalone (`g++ -std=c++20 -O2 -Wall -Wextra`, zero warnings): **ok rc 0** -
  "(1024/128K 1645 MiB, 512/128K 1388, 256/128K 1259, 256/8K 1090)";
* the same test via a fresh cmake configure of engines/qfn (`-DSAGUARO_BUILD_TESTS=ON`, no toolkit needed for the
  header-only block) + the target build + `ctest -R ^mtp_reserve_test$`: **1/1 Passed**;
* the wiring's plan block verbatim against stubbed opts + `device_free_bytes`
  (`scratch/port-strata-mtp-vram/build/plan_block_check.cpp`, `g++ -std=c++20 -Wall -Wextra`): **seven cases
  pass** - roomy card raises the reserve and moves nothing (token path stays 0), explicit chunk 1024 + 4 slots
  kept with the (1024, 131072, 4) reserve, tight card 6000 MiB lowers batch 8 -> 2 with the drafter kept, 4000
  MiB with an explicit chunk drops the drafter and never touches the chunk, a larger user reserve of 3000 wins,
  `--spec` < 2 stays out, a missing pack reads size 0 and the plan still runs;
* `tools.test_repeatable_switches`: **5 OK** (the new read classified in REVIEW, neither list stale, no overlap);
* `tools.test_settings_doc`: **5 OK** (the new name on the page and in ENGINE_CHECKED);
* `tools/saguaro/rename_upstream.py --check`: whole tree **CHECK OK**, `engines/qfn` (830 files) **CHECK OK**.
  One scoped single-file run flags a PRE-EXISTING line (`engines/qfn/CMakeLists.txt`'s
  `message(STATUS "strata: pack/full/experts.bin absent ...")`, present at the base HEAD:561, untouched by this
  port; the tree and directory gates do not flag it) - left as it is, noted here;
* the card script off-card: `bash -n` clean; the dry runs print the expected build.py/engine/cmake/ctest commands
  for every mode with a synthetic config (the config filter verified: `--serve/--batch/--slots/--batch-mtp/
  --batch-groups/--ids/--tokens/--tokens-file/--session-dir` dropped, `--mtp/--spec/--max-context/--prefill/
  --vram-reserve-mib` kept, `--gpus 0 --batch 2` added); the error paths (no mode, bad mode, MAXNEW=0, both
  prompt forms, a missing config, BACKEND=metal, test with too many args) fail with their messages; check/ab
  exercised end to end against a fake engine speaking the READY/BGEN/T/BT/BDONE/QUIT protocol - check PASS (exit
  0, the on arm's note line surfaced, both arms' cache lines shown, tokens identical), check FAIL (exit 2, first
  differing token named, the ladder-context lines printed), ab (tok/s + wall + the grading note); the arm envs
  verified reaching the engine (=0/=1 logged per arm) and ENVS reaching both arms; the no-`--mtp` config's WARN
  fires; the test mode verified end to end against the real step-1 cmake build through a fake root layout
  (listing pre-check, target build, ctest 1/1, the verdict parser's "1 passed").

## The manager's GPU list per host class (the plan's 12-07 rule)

The card script `scratch/port-strata-mtp-vram/run.sh` (build -> test -> check -> ab; `dry` prints first). Per
class, print exactness (bit-identical / KL) and speed on vs off, and grade POS/NEU/NEG into
plans/q1/PORT-RESULTS.md:

* **T4 sm_75 (CUDA): APPLIES** - the served class with the MTP drafter. `BACKEND=cuda ARCH=75` build; `test`
  (mtp_reserve_test); `check` + `ab` on one T4 with the production MTP config (`--gpus 0`). Exactness: the two
  arms' greedy tokens identical (exit 2 otherwise). Speed: expect NEU on a config with room; the POS evidence is
  a production config that used to fail with "MTP init: ... out of memory" now starting (read the note lines).
* **RX 9070 XT gfx1201 (HIP): APPLIES** - `BACKEND=hip ARCH=gfx1201` build (the compile gate for the block under
  ROCm); `test` (the script reconfigures a tests-OFF sub-build with `-DSAGUARO_BUILD_TESTS=ON`); `check` + `ab`.
* **P40 sm_61 (CUDA): APPLIES** to a single-P40 QFN build - `BACKEND=cuda ARCH=61` (needs a CUDA 12.x toolkit);
  `test` + `check` + `ab`. The tight-card ladder is the P40's everyday shape - expect the note lines to fire.
* **Mac Metal: NOT APPLICABLE for grading** - the Metal project (engines/qfn/metal/CMakeLists.txt:131) builds the
  same generate.cpp, so the block compiles there, but the fleet's Macs run the Metal window engine's own MTP draft
  layer (metal/src/engine/window.cpp), not this CUDA/HIP start path; the plan fires only with `--mtp` + the
  switch on a QFN start. (A Mac compile gate is available through the Metal project's own build if wanted.)

Plus, owed by any class's first build: the real nvcc/hipcc compile of `engines/qfn/src/program/generate.cpp`
(no toolkit on this box - the block's verbatim host compile and the unit test are the gates here).

## Open questions

1. The constants are upstream's measurements on their cards and engine (the report itself calls the
   drafter-reserve computation "the gap to verify"). If the ladder misfires on our fleet (drops the drafter on a
   card that could hold it, or keeps it on one that cannot), the margins (457/350/300/143, the 3300 + 0.72
   resident) are the knobs - the card script's note + cache lines are the evidence to re-tune with.
2. The switch's default: OFF now per the plan's rule. After the card grading (T4/9070 XT/P40) shows the ON arm
   exact and useful, turning it ON by default (or per-class, like the arch defaults) is a decision for the
   manager - the survey's own framing ("MTP robustness on every card we run") points that way.
3. The interaction with #496's small-card reserve lowering and the WDDM/ROCm reserve floors is unproven on a
   card (the floors can raise the plan's reserve; #496 can lower the reserve below it on a 6 GB card - its own
   line says so). The card script's cache lines show what each arm ended with.
4. The ladder note's "parallel N -> M" wording is upstream's; our user-facing name for the slots is `--batch`/
   `--slots` - a reword is a one-line change if the manager prefers.
5. The CHANGELOG line for the 1.3.6 merge is owed at the merge (the version stays at the base 1.3.5-dev; the
   release process owns it).
6. `engines/qfn/CMakeLists.txt`'s pre-existing `"strata: pack/full..."` STATUS line: the rename layer would
   rewrite it ("saguaro: ..."); it predates this port and the tree gate does not flag it - left to the rename
   tool's owner.

## Boundary disclosures

Nothing outside the worktree read, listed or written (the source report and the upstream commit both from this
repo's own git objects; the one metadata print is git's own); relative paths only (plus the allowed venv
python); temp files and command output under `scratch/port-strata-mtp-vram/` (the recovered report, the diff,
the build dirs, the plan-block check, the fake engine, the run.sh exercise outputs - untracked, the house way);
`serve/qfn_engine.py` untouched (no engines/qfn/serve change; the generated-file rule not engaged -
`tools/saguaro/extract_qfn_engine.py` does not exist in this tree); `saguaro.py`/`VERSION`/`CHANGELOG` untouched;
no GPU run of any kind (no test binary on a card, no engine, no nvidia-smi; the fake engine is a python script,
off-card); no sub-agents; named-path commits (`git add` of the named files only, never `git add -A`); no
Co-Authored-By / Claude-Session / Assisted-by lines; no `git stash`, no `pkill -f`/`pgrep -f`; the PLAN stays
uncommitted.