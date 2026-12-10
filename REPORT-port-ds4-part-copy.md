# REPORT-port-ds4-part-copy

DeepSeek `--mmap-experts auto` part-copy - Project Maya PR 1649 (router0mail), up-maya-1209's rank-1 PORT
candidate, ported into `src/ds4` behind `SAGUARO_DS4_COPY_PART=1`, default OFF until the manager's card A/B.
Base: `39e2655b4f` (dev, 1.3.6-dev). Four code/doc commits plus this report; no GPU, no engine, no nvidia-smi.

## 1. What the port is

Upstream (PR 1649, +48 lines, main-tree MIT): `--mmap-experts auto` is all-or-none - every CPU-lane expert
copied into RAM when they all fit with the spare, none when they do not (#339: a small part copied cost decode
on 32 / 64 GB of RAM). The PR adds the middle: when the RAM the process can get holds at least `part_min`
(0.80) of the CPU lane's expert bytes but not all with the spare, the most-routed part is copied (sized as
`--mmap-experts off` sizes it) and the rest read in place, and the prompt path DMAs the copies. Upstream's
numbers (R9700 gfx1201, UD-IQ1_M, the shape we run): first token +100 tok 3.90 -> 1.96 s, prompt 2K
227 -> 359 tok/s, decode essays 26.3 -> 31.5 tok/s; #1075: 128 GB, 111.3 of 116.9 GB copied, first tokens
7-20 % sooner, decode the same.

The source was taken with `gh pr diff 1649 -R mw00/project-maya` into `scratch/pr1649.diff` (gitignored), the
house way; the plan's `/data/llm/saguaro-dev-merge` path was not read (outside the worktree).

## 2. What changed (per commit)

1. `200d9277c2` - `src/ds4/ds4_prompt_mem.hpp`: `kAutoPartMin` (0.80) and `copy_part_auto(all, can, spare,
   part_min, integrated, force)` beside `copy_all_auto` - the PR's rule verbatim: `force == 0` (DS4_COPY_ALL=0)
   never, an integrated GPU never unless forced, `all <= 0` never, `part_min` above 1 never; else
   `all + spare > can && can >= part_min * all`. The comment names the port and our default-off gate.
2. `c491f2bb1a` - `tests/ds4_prompt_mem_test.cpp`: the PR's own eleven-check block (the #1075 shape, the
   spare boundary, all-fit, 64 / 32 GB, integrated + forced, COPY_ALL=0, part_min above 1, part_min 0.4,
   the empty lane).
3. `e32bcacc62` - `src/ds4/ds4_model.cu`, the engine half, in `copy_experts`:
   - `SAGUARO_DS4_COPY_PART` (tri_of, default OFF - the plan's gate; upstream's is ON with auto) x
     `o.mmap_experts < 0` x `!auto_all` x `copy_part_auto(...)` -> `auto_part`; the budget becomes
     `min(all, can)` when `auto_part` - sized exactly as `--mmap-experts off` sizes it - and the existing
     hottest-first loop then copies the most-routed part, the rest read in place.
   - `SAGUARO_DS4_COPY_PART_MIN` (default `kAutoPartMin`): the share bar.
   - A start line for the part copy (the share, the bytes, the switches), as upstream's, prefixed
     "saguaro ds4:" per this tree's convention.
   - The flow's DMA of the copies: `flow_push`'s `SAGUARO_DS4_FLOW_DIRECT` read (a function-local `static`
     getenv) becomes the new member `flow_copy_dma`, set in `copy_experts` as upstream sets its
     `flow_copy_dma`: `=0/1` decides when set; unset, on for auto's part copy (#1075's configuration), off
     otherwise as before.
   - The two stale "auto never copies a part" comments updated to name the opt-in.
4. `ae3bd8a0d3` - the docs: `docs/SETTINGS.md` two rows beside `SAGUARO_DS4_COPY_ALL` (the shape upstream's
   SETTINGS.md hunk gives), the CHANGELOG bullet under 1.3.6, the NOTICE.md paragraph (what was carried and
   where, MIT / Copyright (c) the Project Maya contributors, router0mail, and the one deviation: opt-in,
   default off, where upstream's is on with auto). The commit bodies of steps 1 and 3 carry the credit too.

Files: `src/ds4/ds4_prompt_mem.hpp`, `src/ds4/ds4_model.cu`, `tests/ds4_prompt_mem_test.cpp`,
`docs/SETTINGS.md`, `CHANGELOG.md`, `NOTICE.md`. Nothing else; `serve/qfn_engine.py` and `engines/` untouched
(the generated-file rule not engaged).

## 3. Exactness - do the output bits change?

- Switch OFF (the default): no. `auto_part` is false at every input, the budget expression reduces to the
  pre-port one term for term, and `flow_copy_dma` reduces to the old static's value for every
  `SAGUARO_DS4_FLOW_DIRECT` setting - verified by the replica check below, not only by reading. No start line
  changes, no output bit moves.
- Switch ON: the same expert bytes are read either way (a RAM copy of the expert vs the file's) - the PR is
  answer-preserving by construction, and upstream measured the same tokens. The part decision moves which
  experts are read from RAM and which from the file, never what the math computes on them.
- One disclosed narrowing: upstream's `DS4_FLOW_COPY_DMA` DMAs a pinned copy "any format"; this tree's
  `SAGUARO_DS4_FLOW_DIRECT` branch in `flow_push` fires only for a GGUF MXFP4 expert with one member
  (`stream_direct`). With the switch on and `SAGUARO_DS4_FLOW_DIRECT` unset, other formats still pass through
  the pinned staging (the copies are pinned by default, `SAGUARO_DS4_COPY_PIN`) - the same bytes DMA'd, with
  the readers' memcpy first, as today. Widening the branch to any format would be a new change, not the port.
- Safety of the member move: `copy_mode` (and `l.ram`) are only set inside `copy_experts`, after
  `flow_copy_dma` is assigned; the two paths that fill `l.ram` without `copy_experts` (the RAM tier - not
  `copy_mode`, so the direct branch cannot fire; the store - its experts are not in `l.ram`) are unaffected.
  An explicit `SAGUARO_DS4_FLOW_DIRECT=1` keeps working on every shape it worked on.

## 4. Tests run (CPU only, one at a time) and their results

The plan names the PR's unit test (via its diff and up-maya-1209 §8's "copy_part_auto unit test"); that is
the only module run. No GPU of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi.

- `tests/ds4_prompt_mem_test.cpp` (the plan's module): built with g++ 14.2 `-std=c++17` and `-std=c++20`,
  `-Wall -Wextra -Werror` - zero warnings - and run: "ds4 prompt / memory rules: ok" on both (the whole
  module, the new eleven checks among them). The CMake target `ds4_prompt_mem_test` (CMakeLists.txt:613-616)
  builds the same file; the standalone build is the CPU-only shape this box can run.
- `scratch/part_copy_logic_check.cpp` (gitignored replica): the decision block replicated verbatim against
  the real header - proves the feature-OFF reduction over the whole switch x mmap x integrated x all/can
  matrix (`budget == budget_orig`, `flow_copy_dma` as before, `auto_part` never) and the feature-ON truth
  table (part / all-fit / too-small / PART_MIN bar 0.95 vs 0.99 / explicit FLOW_DIRECT override both ways /
  forced integrated / COPY_ALL=0 / mmap on). "part-copy decision logic: ok" at c++17 and c++20,
  `-Wall -Wextra -Werror`, zero warnings.
- `scratch/hdr_check.cpp`: the header alone through a one-call TU, c++17 and c++20, `-Werror`, exit 0.
- Balance on the edited `ds4_model.cu`: braces 0, parens 0, `#if*`/`#endif` 57/57.
- Not run (the plan names no other module): `tools/test_engine_env_names` (the change removes a bare getenv
  read and adds only `saguaro_env("DS4_*")` reads - the sanctioned shape; the BAD patterns cannot match),
  `tools/test_settings_doc` (checks that ENGINE_CHECKED names survive in the docs; the two new rows are
  additive and no list was touched), `tools/test_repeatable_switches` (scans `engines/qfn/src` only), and
  the full suite. Left for the manager / CI.

## 5. Compile checks left to the manager (no toolkit in this worktree, no GPU rule)

- `maya-ds4` real builds: nvcc sm_75 (4x T4) and sm_61 (P40), and the HIP build on gfx1201 (RX 9070 XT) -
  the edited region is host C++ (getenv / arithmetic / fprintf) outside any `#if`, so no arch-specific risk
  is expected; confirm no new warnings.
- ctest: `ds4_prompt_mem_test` is registered (CMakeLists.txt:616) and CI's cpu-ctest lane picks it up.
- Mac: nothing owed - the Metal build compiles `src/metal/*` only (cmake/metal_backend.cmake); `src/ds4` is
  not in it, and the header change is pure C++17 that compiles clean here.

## 6. GPU batches for the manager (nothing was run here)

- RX 9070 XT (gfx1201, HIP) - the PR's own class, re-measure on ours: DS4 UD-IQ1_M with the experts in RAM,
  `SAGUARO_DS4_COPY_PART=0` vs `1` (and `=1 SAGUARO_DS4_COPY_PART_MIN=1.01` as the all-or-none control):
  first token +100 tok (3.90 -> 1.96 s upstream), prompt 2K (227 -> 359 tok/s upstream), decode essays
  (26.3 -> 31.5 upstream); the start line's share figure; greedy answers identical across the arms.
- 4x T4 (sm_75): the same A/B on the T4 shape (the low-RAM class the port targets).
- P40 (sm_61): build only, unless a DS4 run is scheduled anyway.
- A RAM-tier / store interaction smoke if those paths are in use: `SAGUARO_DS4_RAM_TIER=1` and `--ssd-cache`
  starts with `SAGUARO_DS4_COPY_PART=1` must behave exactly as today (the switch is read only in
  `copy_experts`, which those paths bypass or precede).

## 7. Open questions

1. The default: the port is OFF until the manager's A/B (the plan's gate). Upstream ships it ON with auto;
   if the A/B is clean, flipping the default is a one-line change (`tri_of(...) == 1` -> `!= 0`) plus the
   CHANGELOG/SETTINGS wording.
2. The PR is still OPEN upstream (state at the 12-09 survey) and its main-tree MIT claim is the survey's;
   confirm at merge, per the house nit on port-ds4-ar-f32. The credit (NOTICE.md + commit bodies) is landed
   either way.
3. The flow-DMA narrowing (§3): whether the MXFP4-only `stream_direct` gate covers our DS4 packs' formats in
   practice (the UD GGUF quants' expert format decides) - the A/B's prompt-speed arm answers it; if the
   win does not show on a non-MXFP4 pack, widening the branch is the follow-up.
4. `CHANGELOG.md` carries two "### Saguaro 1.3.6 (unreleased)" headings (the second empty, pre-existing from
   `39e2655b4f`, disclosed by earlier reports); the new bullet went under the first, with the content.
5. `SAGUARO_DS4_COPY_PART_MIN` is read with `std::atof` unvalidated (upstream's shape): a garbage value
   yields 0.0 - which makes `can >= 0 * all` true and the part copy fire at any share. The `> 1: never a
   part` guard covers the documented off-switch; a validated read would be a deviation from the PR - left as
   upstream's, flagged here.

## 8. Housekeeping

Named-path commits (no `git add -A`), one per step, no Co-Authored-By / Claude-Session / Assisted-by lines;
the PR diff and the check scripts live in gitignored `scratch/`; this report is force-added past the shared
info/exclude's `REPORT-*.md` (line 28), the house way; the PLAN stays uncommitted (exclude names `PLAN-*.md`);
relative paths only, nothing outside the worktree read, listed or written (the one sanctioned exception,
`gh pr diff`, is a network fetch of the plan's own source); no sub-agents; no GPU.