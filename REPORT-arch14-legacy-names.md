# REPORT-arch14-legacy-names

Task: `PLAN-arch14-legacy-names.md` - inventory every legacy Strata/Maya name in the tree (libstrata_kq*,
strata::/maya:: namespaces, include/strata|maya, MAYA_*/STRATA_* env aliases still read, log prefixes, binary
names, pack-format/on-disk names) with counts per file, for the 1.4 architecture rework. Inventory only: no
code changes, no builds, no GPU runs (the plan's own rule). Base: ec20e9978 (saguaro/dev).

## What changed

One new file, committed at its named path (commit 5c3e80be3, no attribution lines):

- `docs/design/arch14/legacy-names.md` (573 lines) - the inventory. Eight families, each with a
  file:line / what / which-engine / suggested-1.4-handling table plus per-file counts (by area, with the top
  files; the scan script regenerates the full per-file lists):
  1. `libstrata_kq*` - 10 hits / 6 files (+ the SYCL-side `libmaya-onemkl.so`, same category). Internal ABI,
     no migration; rename atomically with the shared core.
  2. `strata::` / `maya::` namespaces - 11,415 / 1,186 files. Purely internal; one shared namespace, mechanical.
  3. `include/strata` / `include/maya` - 2,772 / 977 files. One shared include tree; git mv + rule-driven fix.
  4. `MAYA_*` / `STRATA_*` env aliases still read - **none**. The only getenv-shaped hits in the tree are the
     rename tool's own test fixtures (tools/test_rename_upstream.py, 5); `saguaro_env.hpp` reads SAGUARO_* and
     only that; `rename_env.py --check` passes; configs/ holds no old key. Nothing to migrate.
  5. log / usage / version prefixes - 912 / 150 files, split five ways: 70 renameable prefixes left in
     engines/qfn/metal (53) and engines/qfn/include (17) - trees `rename_log_prefixes.py`'s LOG_SRC_PATHS never
     covered (verified with a read-only `--check` run); usage/version lines still saying maya-ds4 / maya-mm3 /
     maya-ling / "strata generate" / "strata %s" (hand fixes, the sweep deliberately skips them); thread names
     and User-Agent strings; the `maya:*` metrics namespace (keep - wire name); test/tool fixtures.
  6. binary names - 168 / 10 files: the maya*/strata* CMake targets and projects behind the saguaro-*
     OUTPUT_NAMEs (full tables), `maya-metal` the one target whose name IS its binary, and the launcher's
     OLD_NAMES/PROG_NAMES maps.
  7. pack-format / on-disk names - 342 / 130 files, the only family with real migrations, itemised nine ways:
     the `.strata` pack format (magic STRATA\x00\x01 - keep reading, published format), GGUF keys
     (`strata.ple.*`, `strata.mtp.*`, arch values `strata-ple`/`strata-embd` - dual-read), session/slot id
     strings (`maya-session-2/3`, `maya-ds4-session-2/3`, `maya-hy4-session-1` - dual-read), cache/version
     strings (`strata-shared-expert-arena-pack-v1`, the three tuning-table magics), home/config dot-names
     (`~/.maya/`, `.maya-switch/.maya-delete/.maya-verified.json` - the note_paths dual-read is the working
     model), crash-dump names, the server's wire surface (`strata_mcp`/`strata_resume`/`strata_conv`/
     `strata_tune`/`strata_checkpoint`/`strata_img_keys`/`strata_prefix`, routes `/v1/strata/stream` +
     `/v1/strata/cancel`), the browser's storage (`maya.*`/`strata.*` localStorage, indexedDB "maya",
     `window.maya`, download names), and the Python module names (`strata_tokenizer` x2, `strata_control`
     package, `maya_quants`, the tools/maya_*.py files).
  8. build-time names (extra family the scan turned up, 2,436 / 260 files) - project(maya)/project(strata)/
     project(strata_metal)/project(strata_vision)/project(maya_vision), the MAYA_* top-level options (qfn's are
     already SAGUARO_* with no aliases), the two old-names alias shims (cmake/maya_old_names.cmake,
     engines/qfn/cmake/saguaro_old_names.cmake), and the compile definitions kept on purpose
     (STRATA_VERSION - printed AND keyed into saved conversations - plus five STRATA_ tuning macros; the
     MAYA_* macros test_ds4_w4a8_switch.py / check_pre75.py pin). This is the family 1.4's "nothing
     machine-specific at build time" restructures.
  Plus: the complete file/directory-name list (41 paths, each with a verdict), the stays-by-design list (Maya
  quant names Maya-S/M/L/XS/S24, history files, the rename layer itself, upstream credits), and seven open
  questions for the rework.

Key cross-check that shapes the whole document: all four rename tools (`rename_env.py`,
`rename_internal_maya.py`, `rename_log_prefixes.py`, `rename_upstream.py`) pass `--check` at this base, so the
inventory is exactly the remainder their scopes and exception lists leave - not un-swept residue.

## Files

- Committed: `docs/design/arch14/legacy-names.md` (the only change; the PLAN file is left uncommitted per the
  house rule, scratch/ is gitignored).
- Working files, under `scratch/` (gitignored, not committed): `inventory.py` (the scan), `inventory.json`
  (per-file counts for all eight families), `cat_1..cat_8*.txt` (the hit lists), `tables.md` (the generated
  area/top-file tables). Re-running `python3 scratch/inventory.py` regenerates them at any base.

## Tests run and results

The plan names no test modules and changes no code, so no test module was run (the run's rule: only the
modules the plan names, one at a time). What was run instead, all read-only, all CPU-only:

- the four rename tools' `--check` modes: rename_env.py OK ("no renameable setting name left"),
  rename_internal_maya.py rc 0, rename_upstream.py OK ("the rename layer is applied"),
  rename_log_prefixes.py OK on its default paths and 70 prefixes reported on
  `engines/qfn/metal engines/qfn/include` (the §5a finding - check mode, writes nothing);
- the inventory scan itself (`scratch/inventory.py`, 2,151 files) and targeted greps verifying every
  file:line citation in the document against the worktree (several citations were corrected during review:
  the dlopen site is mmq_kq_loader.cpp:74,111 not moe_mmq.cu; strata_kq_tab is engines/qfn/CMakeLists.txt:2244;
  the qfn engine's session identity is structured, not a "-session-N" string; serve/qfn_engine.py is the source
  per its own header and git 3b064de7d, not an extracted copy - rename_rules.py:329's comment is stale;
  tools/maya_nightly.py:22's "~/.maya/locks" docstring is stale - the bench locks in ~/.saguaro/locks at
  tools/maya_bench.py:45; two area-table row sums were recomputed to the exact totals).

No build, no engine run, no GPU command of any kind (no CUDA/HIP test binary, no nvidia-smi), nothing outside
the worktree read, listed or written.

## GPU tests left to the manager

None. This is a documentation-only diff: no code path, build or runtime behaviour changed, so there is no
GPU (or CPU) test the rename could affect. The inventory's §5a/§6/§7 items become GPU-relevant only when the
1.4 rework implements them - the natural on-card batch then is the engines' own suites after a namespace/
include/target sweep (build + SAGUARO_BUILD_TESTS=ON on the CUDA and HIP cards, the metal engine on its Mac,
and the server's engine-protocol smokes, e.g. the win2-ci load-smoke lines the usage fixes touch).

## Open questions

The document's seven (rework decisions, not task blockers): the shared namespace/include-tree name; maya-metal
(the one user-visible binary name); the wire dual-read window length; the indexedDB "maya" database
(migrate-vs-fresh); the three tuning magics (one migration if the table format changes anyway); `strata_tune`
in users' config files (migrate_configs.py's family); converging the two strata_tokenizer copies and the
strata_control split. Plus three stale texts found while verifying, noted for whoever sweeps next:
rename_rules.py:329's "serve/qfn_engine.py is the extracted copy" comment (the file is the source since
3b064de7d), engines/qfn/CMakeLists.txt:2210's "moe_mmq.cu opens it" comment (the loader is mmq_kq_loader.cpp),
and tools/maya_nightly.py:22's "~/.maya/locks" docstring (the bench uses ~/.saguaro/locks).