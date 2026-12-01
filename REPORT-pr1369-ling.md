# PR1369-ling (U84c) - upstream Project Maya PRs #1369 and #1370 onto the Ling branch

Plan: `PLAN-pr1369-ling.md`. Base: the u84b branch at `8ef6252c1` (round-3 review, MERGE-WITH-NITS).
Upstream refs used: the shared repo's branches `pr-1369` (single commit `572b04c92`) and `pr-1370`
(four commits `2c0f0a2a8`, `5aad26c0b`, `1f114f3b8`, `d908b67f4`, all by cobra91, based on upstream
`fc4a64c6b` = the v1.1.85 line). `de96dcbf6` (v1.1.84, the intake point) is the merge base; upstream
touched `src/ling`, `src/hy4` and `src/kernels/cuda` nowhere between `de96dcbf6` and `fc4a64c6b`, so
both PRs meet this tree's intake files directly. No card. Commits, oldest first:

| commit | what |
|---|---|
| `1409cc87e` | pre-flight: one kept text into `rename_rules.py` EXC_TEXT so `rename_upstream.py --check` passes at HEAD |
| `4f670cdd4` | PR #1369 `572b04c92`, cherry-picked, author kept |
| `3703cd069` | #1369's three new engine strings through the rename layer (its own tool run) |
| `6e29814af` | PR #1370 commit 1 `2c0f0a2a8` (--tp + disjoint VRAM experts), author kept, CMake hunk hand-adapted, #1369 conflicts resolved |
| `d89f550cf` | PR #1370 commit 2 `5aad26c0b` (--mtp under --tp), author kept, clean |
| `b20cfa216` | PR #1370 commit 3 `1f114f3b8` (mapped-PCIe direct signaling), author kept, clean |
| `fefa546e3` | PR #1370 commit 4 `d908b67f4` (glmd_dec hpw=1 fallback), author kept, clean |
| `cf39e06eb` | #1370's three new --tp validation strings through the rename layer |

## 0. Pre-flight: the rename gate was already red at `8ef6252c1`

`tools/saguaro/rename_upstream.py --check` exited 1 before anything was applied: one renameable
hit, `serve/test_read_rate_true.py:666`, a docstring quoting the QFN engine's real header path
`engines/qfn/include/strata/program/read_progress.hpp` - a true path (engines/qfn keeps
`include/strata`), so the text must stay. It joins `EXC_TEXT` (`rename_rules.py`), the table's
own mechanism for deliberate old-name quotes: kept and reported, and `--check` exits 0. This is
the whole content of `1409cc87e`; nothing else in the tree was touched by it.

## 1. PR #1369 - `--layer-split N0,N1[,...]` (what it changes for users, and exactness)

For a `maya-ling`/`saguaro-ling` run on 2+ GPUs, instead of the even dense-then-MoE layer split the
user can now pin the per-GPU layer counts by hand: `--gpus 0,1 --layer-split 30,34`. The counts must
be one per GPU, each >= 1, summing to the model's layer count, or the engine refuses with a named
error; startup prints `ling layer-split: GPU0:0-29 GPU1:30-63`. The option lands in the usage line
and the parser next to `--gpus`. Pure engine CLI: no setup, Models page or server change.

Exact: YES. The cherry-pick applied CLEAN (as pr-eval-2 recorded); my commit's
`+`/`-` lines are byte-identical to `572b04c92`'s (`scratch/pr1369-upstream.diff` vs
`scratch/pr1369-mine.diff`: identical). No MAYA_ setting is added (the new knob is a CLI flag). Its
three new `throw std::runtime_error("maya-ling: ...")` strings then took the tree's logprefix rename
(`saguaro ling: ...`) - applied BY `rename_upstream.py` itself, not by hand - exactly as the v1.1.84
intake renamed ling_model.cu's eight originals (`3703cd069`); that commit is the only deviation from
byte-exact upstream text.

## 2. PR #1370 - opt-in `--tp` multi-GPU tensor parallel (what it changes for users, and exactness)

For users running Ling on two or more GPUs, `--tp` (optionally `--tp auto` or `--tp H0,H1`) switches
the multi-GPU layout from layer-split to tensor parallel: attention/KDA heads and the shared
projections split across the GPUs, every GPU holding all layers, and the VRAM expert caches made
disjoint across GPUs (no expert duplicated in two cards' VRAM). `--tp H0,H1` sizes the split
asymmetrically (even counts, summing to n_head). Speculative decoding now works under --tp
(commit 2 removes the old "disable --mtp under --tp" block and drops the kernels' --tp opt-outs).
Commit 3 adds zero-CPU-sync mapped-PCIe direct signaling for the cross-GPU reductions on CUDA
(off with `LING_TP_DIRECT_OFF`, tracing with `LING_TP_TRACE`, and a `HY4_CREW_SPIN_MS` tuning knob
for the hy4::Summer crew used by the TP allreduce), and commit 4 lets the GLM decode kernel run
with `H % 8 == 0` through an `hpw=1` fallback, which asymmetric `--tp` head splits need. Startup
prints `ling gpus: ... tp=on` and `ling tp: heads=[...]`. Also pure engine CLI: no setup, Models
page or server change.

Exact: YES for sources, adapted in exactly one place. All four commits kept cobra91's authorship;
commits 2-4 applied clean, and their `+`/`-` lines match upstream byte for byte (commit 4 diffed
directly: identical). Comparing the whole four-commit span to `git diff fc4a64c6b pr-1370 -- src/`,
the only content differences are (a) the three `maya-ling: --tp ...` throw strings, renamed to
`saguaro ling:` by the tool in `cf39e06eb`, and (b) the merge with #1369 at three spots the two
PRs both edit (they are siblings off `fc4a64c6b`, so #1370 conflicts with #1369, not with u84b):

- the usage line now lists both `[--layer-split N0,N1[,...]] [--tp [auto|H0,H1]]` and the parser
  chains both options after `--gpus`;
- the l0/l1 block: `if (o_.tp && ngpu > 1)` first (every GPU holds all layers),
  `else if (!o_.layer_split.empty())` (the #1369 block, validation intact), else the even split -
  i.e. --tp wins over --layer-split when both are given, matching #1370's "tp first" order;
- the startup diagnostics print the layer-split line and the tp heads line side by side.

The CMake hunk is the hand-adapted one pr-eval-2 predicted: upstream adds `src/hy4/hy4_tp.cpp` to
`maya-ling`'s sources; here the line is the u84b `add_executable(saguaro-ling EXCLUDE_FROM_ALL ...)`
block (`CMakeLists.txt:1145`), so the adaptation is exactly that one filename added to the hy4 row
of OUR target, name and `EXCLUDE_FROM_ALL` untouched as the plan requires (the glmd gap -
`glmd_dec.cu`/`glmd_batch.cu` in the source list - was already closed by u84b, and
`src/hy4/hy4_tp.cpp` was already in the `saguaro-hy4` line, `:833`). No new MAYA_ setting: the new
knobs are `LING_TP_DIRECT_OFF`, `LING_TP_TRACE` and `HY4_CREW_SPIN_MS`, and the rename layer only
rewrites MAYA_/STRATA_ names - the tree already carries `LING_PROFILE`/`LING_KV_REUSE` and
`HY4_GEMV_OLD`-style names, so they stay as upstream wrote them.

## 3. What deliberately did NOT change

- `EXCLUDE_FROM_ALL` on the five `saguaro-ling` targets and u84b's gap comment: kept as is (the plan:
  L0 makes them build). `saguaro.py` `LING_PORT_PENDING` and every gated-offer surface (picker,
  check_pc, catalog, docs) untouched: the offer stays refused until the engine port lands.
- `serve/qfn_engine.py`: untouched; re-extracting it from `engines/qfn/serve/server.py`
  (`tools/saguaro/extract_qfn_engine.py`) reproduces it byte-identically and `git status` stays clean.
- `docs/LING.md`, `tests/`, setup/server wiring: no upstream change in either PR, none here.

## 4. Verification (one module at a time, as the plan names them)

- `python3 tools/saguaro/rename_upstream.py --check` - CHECK OK (rc 0) at the final HEAD; the kept
  hits are reported (incl. the new EXC entry), no renameable name left. Run before the PRs (found
  the pre-existing failure), after #1369, and after #1370 + its rename pass.
- Ling unit test, the CI compile line (`tests.yml:50`):
  `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp -o scratch/ling_unit_test`
  - compiles clean at HEAD, run: `ALL ling_unit_test PASSED` (slot-order, restore points, NUMA,
  direct-read; scratch/ling_unit_test.log).
- `python -m unittest tools.test_maya_quants` - Ran 26, OK (1 env skip) - same as u84b.
- `python -m unittest tools.test_setup_ling` - Ran 33, OK (1 Windows skip) - same as u84b.
- `python -m unittest tools.test_maya_refresh_targets` - Ran 3, OK - same.
- `python -m serve.test_server` and `python -m unittest serve.test_server` - Ran 197 OK each - same.
- `python -m unittest tools.test_docs_new_engines` - Ran 7, OK - same.
- `python -m unittest tools.test_ling_fit` - Ran 12, OK - same.
- CMake configure, `scratch/p1369-cfg-cuda` (defaults) and `scratch/p1369-cfg`
  (CUDA/HIP forced off): rc 0 both. This box has no CUDA toolchain on PATH (nvcc absent), so the
  defaults settle at `MAYA_ENABLE_CUDA=OFF` - exactly the round-3 reviewer's gate condition: the
  default build plan holds ZERO saguaro-ling targets (`ninja -n | grep -c` = 0), the file parses
  with the hy4_tp.cpp line added. The `saguaro-ling` on-demand compile gate itself could not run
  here (no nvcc; u84b's box had it) - see open question 1.

## 5. Open questions

1. The engine compile gate for `saguaro-ling` with the PRs in is still owed, twice over: u84b's two
   port gaps (flat `src/ds4` lacking `iq::mv_heads`, the flat-vs-nested `ds4_gguf_cpu.hpp` pair) are
   untouched by this landing - with #1370 the calls now sit at `ling_model.cu:2427, 2442, 4805, 4821`
   (u84b's `CMakeLists.txt` comment still cites `:2127, 2142, 4108, 4130`; the comment was left as
   its record, drift noted here) - and #1370's code (hy4_tp.cpp in the ling target, the TP kernels)
   has never seen a compiler on this fork's tree at all. No CUDA toolchain on this box to try. L0
   makes the targets build; until then the offer stays gated.
2. `--layer-split` and `--tp` have no `docs/LING.md` section - upstream shipped the same usage-line
   reference without docs text, and the landing kept that exact state; whether Saguaro documents the
   two flags before L0 un-gates the engine is a docs call.
3. The new env knobs `LING_TP_DIRECT_OFF`, `LING_TP_TRACE`, `HY4_CREW_SPIN_MS` are upstream-named and
   undocumented, like the tree's existing `LING_*`/`HY4_*` knobs; `docs/SETTINGS.md` does not list
   them. Kept as upstream (the rename rule only covers MAYA_/STRATA_ names).
4. Neither PR reaches the setup/Models/server layer, and u84b's gated offer stays - so these two
   features are currently reachable only by running the (still not-buildable-here) engine binary by
   hand. Nothing in `saguaro.py` can pass `--tp`/`--layer-split` to a setup; that follows whenever
   L0 lands and the offer is re-opened.
