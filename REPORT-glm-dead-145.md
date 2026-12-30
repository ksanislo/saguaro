# REPORT-glm-dead-145

Branch `saguaro/q1-glm-dead-145`, base `a13b49abf2` (int-145-prep review tip). One commit per plan step:

1. `109aee33f2` — A1: the compiled-dead and the inert go.
2. `3d56a65629` — A4: the layout search moves beside the host's place().
3. this commit — step 3's gates, the settings-doc regeneration, the allowlist sync, and this report.

No GPU of any kind was used: no engine run, no card test, no nvidia-smi/rocm-smi load. Building GPU code is fine and was done; running it was not.

## Lines before/after (`ninja -C scratch/build-cuda -t inputs saguaro-model`, source files only)

| | files | lines |
|---|---|---|
| before (base `a13b49abf2`) | 191 | 176,987 |
| after (this branch) | 187 | 175,066 |
| delta | −4 | −1,921 |

The −1,921 breaks down as:

- **A1, −1,340** — four files deleted from the build: `src/prefill/kernels.cu` (750), `src/kernels/cuda/kv_q4.cu` (231), `src/kernels/cuda/router_top10.cu` (226), `src/kernels/cuda/kv_q8.cu` (133). These are the only lines that left the compiled program.
- **A4, −581 net** — `src/core/glm_model.cu` 4,427 → 3,846: 585 lines cut (not copied) into the new `models/glm/glm_layout.hpp` and 4 lines of comment + `#include "glm/glm_layout.hpp"` put back at the old site. The moved lines are **still compiled** — the fragment is included by `glm_model.cu` where the functions used to live, same translation unit, same static linkage, byte-identical code (the extraction diffs clean against the header) — so this is a line-count shift, not a deletion from the build. The new header's 598 lines are not enumerated by `ninja -t inputs` (headers are not build-graph inputs), which is why the move shows up only as `glm_model.cu` shrinking.

Composition of the 191/187 (so the numbers reconcile): 149 → 145 tracked repo sources (the four above), 18 build-generated `scratch/build-cuda/strata-ggml-cuda` files (1,482 lines, identical before and after — generated from the same toolchain pin), and 24 external toolchain files under the llama.cpp pin (61,722 lines, identical). 113,783 + 1,482 + 61,722 = 176,987 before; 111,862 + 1,482 + 61,722 = 175,066 after; 113,783 − 111,862 = 1,921 = 1,340 + 581. Per-file diff of every common tracked source shows exactly one line-count change: `glm_model.cu`, −581.

`src/program/generate.cpp` is **not** in `saguaro-model`'s inputs (it belongs to the `maya`/`saguaro-glm` target), so A1's flag removals do not show in the table above; measured separately: 6,261 → 6,184, −77 lines (the 11 inert `--native-*` fields/help/parse and the `--cvec` plumbing).

## The two steps

**A1 (`109aee33f2`)** deleted exactly what map A1 names, after re-checking every consumer on CUDA, HIP, Metal and Windows: `src/prefill/kernels.cu` + `include/saguaro/prefill/kernels.hpp`, `kv_q4.cu` + `kv_q4_parity.cpp`, `kv_q8.cu` + `kv_q8_parity.cpp`, `router_top10.cu` + `router_top10_parity.cpp`; the 15 kernels the P7 merge had already taken off `maya_kernels` (2,998 lines) and their 8 parity harnesses (2,168 lines); `cmake/glm_kernel_merge.cmake` with its include and FILTER loop; 18 entries from `_maya_kernel_sources`, the 10 harness targets, and from `src/program/generate.cpp` the 11 inert `--native-*` flags and the `--cvec` plumbing (every field parsed, never read; serve never passes them to `saguaro-glm`). The one warning in a changed file (`generate.cpp:1623` `Slot::data` missing-field-initializer) is pre-existing outside the diff.

**A4 (`3d56a65629`)** cut `glm_auto_bounds` + `host_read_bps` + `glm_search_bounds` (`glm_model.cu:1660-2244`, 585 lines) into `models/glm/glm_layout.hpp` — a fragment included by `glm_model.cu` at the exact site the functions used to live (`#include` at :1663; its call sites in `load_pack_env` at :1745/:1750 below it, so both the old program's and the host's load go through the moved copy). A fragment because the search prices a miss with that file's own pack helpers (`Exl3Table`, `exl3_table`, `pack_row_vram`, `kMtpRaw/kMtpB16/kMtpF32`, `mtp_dense_vram`, :76-250 — also used by the load machinery that stays until D3) and with the TU's includes; the functions keep their static linkage, one TU one copy. `maya_engine` takes `models/` as a **PRIVATE** include directory so `"glm/glm_layout.hpp"` resolves in its own TUs only — no shadowing: the sole `"glm/..."` include in `src/` is this one, and hy4's `ds4/` includes are another target's. Same results: CUDA build rc 0 with all of `maya_engine` recompiled, no new warning (the `glm_fast_path.cu` ones byte-identical to the pre-move build). No CPU test covers the search — it is static and GPU-only; the map's A4 owes no card because card test 1 (the load) covers it on the manager's side.

## Step 3's gates

1. **CPU build + ctest** — `cmake -S . -B scratch/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON`: build rc 0 (683 edges, then the 12 `EXCLUDE_FROM_ALL` test targets explicitly, 25 more, 0 errors; `tests/CMakeLists.txt` is absent from the source distribution so the suite defaults OFF — the review's 291-test run built them the same way). `ctest -j 6`: **291/291** (`scratch/ctest-cpu2.log`; the first run's 12 "Not Run" were exactly those unbuilt `EXCLUDE_FROM_ALL` targets, nothing else).
2. **CUDA build** — `scratch/build-cuda` (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`, `-DSAGUARO_HOST_GLM=ON`, `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests off): `maya` (`saguaro-glm`) + `saguaro-model` **rc 0** (`scratch/build-a4.log`, the post-A4 build; a no-op re-check after every remaining edit says "no work to do").
3. **HIP syntax of every changed file** — `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`: the one-time configure's 754-entry database, and the sweep ran to completion rather than being stopped as the brief anticipated — **app 2/2, engines/qfn 286/286, ggml 56/56, models/ 92/92, runtime/ 35/35, scratch 6/6, src/ 198/198, tests/ 77/77, tools/ 2/2, 0 FAIL, "HIP compiles clean for gfx1201"** (`scratch/hip-syntax-tool.log`). Changed-file coverage: `src/core/glm_model.cu` and `src/program/generate.cpp` each have their own database entry and compiled clean; `models/glm/glm_layout.hpp` is a header with no entry of its own, reached through `glm_model.cu` — the sole TU that includes it (grep over the whole tree) — so it is checked through that compile. `CMakeLists.txt` is not C-family; the 31 deleted files are not in the database (the configure ran on this tree); `serve/env_switches.py` and `config/env_reads_allow.txt` are Python/config with no HIP part. No file of this branch went unchecked.
4. **`tools/check_env_ban.py`** — rc 1 on exactly one site, `tools/gate/small_ram.py:677` `SAGUARO_IK2_SLOT_DIR`, **pre-existing at base**: the file is unchanged `a13b49abf2..HEAD` (`git diff` empty), the read is present at base (`a13b49abf2:tools/gate/small_ram.py:677`), the pair is absent from the base allowlist (grep: 0), and the int-145-prep review disclosed the same red with the same evidence (`REPORT-int-145-prep.md:14`, `:60`). Not this branch's to close: the tool's own rule routes a new setting to `config/settings.toml`, an IK2 migration outside this branch, and `--write`'s insertion of that pair was reverted — the allowlist diff is this branch's six deletions and nothing else:
   - `src/core/glm_model.cu` × `SAGUARO_GLM_SPLIT_LAYER_MS` / `SAGUARO_GLM_SPLIT_LOG` / `SAGUARO_SPLIT_COVER_B` — the reads moved byte-identically into `models/glm/glm_layout.hpp` (:303, :489, :349), a tree the scanner's `TREES` does not cover, so the pairs cannot be re-added under the new file;
   - `src/kernels/cuda/shared_expert.cu` × `SAGUARO_DEC_BATCH`, `src/prefill/kernels.cu` × `SAGUARO_GDN_CONV_SERIAL` / `SAGUARO_GDN_REC_HEADS` — the files A1 deleted.
5. **Settings docs regenerated** — `python3 tools/gen_env_switch_table.py`: `serve/env_switches.py`, 1,909 switches, diff exactly **−2 lines** (`SAGUARO_GLM_SPLIT_LAYER_MS`, `SAGUARO_GLM_SPLIT_LOG` — the same two reads that moved to the unscanned tree), `--check` rc 0. `docs/SETTINGS.md`: `gen_settings_doc.py --check` rc 0, unchanged. Impact of the −2, stated plainly: the legacy-name warning path (`serve/server.py:4044` matches non-`SAGUARO_`-prefixed config keys against `ENGINE_ENV_SWITCHES`) no longer warns for those two names; the reads themselves still execute at runtime (the moved code is byte-identical), and `serve/test_legacy_env_warn.py`'s consistency assertion (SWITCHES == scan) passes against the regenerated table. The coverage gap is the scanner's tree list, not this branch's reads — the same root cause as item 4's three dropped pairs.

## What stayed, and why

- `src/kernels/cuda/kv_stream.cu` + the qsa chain's headers (`include/saguaro/kernels/` `kv_q4.hpp`, `kv_q8.hpp`, `glm_kv_stream.hpp`, `kv_stream.hpp`, `qsa_decode_attn.hpp`): the map's A1 note keeps `kv_stream.cu` until B3, and A1's list does not name the headers; `kv_stream.cu` uses only the headers' inline helpers (`kv_q4_bytes_per_head`), which is why deleting the `.cu` implementations did not touch it.
- `src/kernels/cuda/cvec.cu` + `cvec.hpp`: stays until B1, when its consumers land.
- `include/saguaro/kernels/router_top10.hpp` and the 15 merge-excluded kernels' headers: orphaned (no compiled includer left) but not named by A1 — left for the step that names them.
- Flags `--native`, `--native-head-gguf`, `--native-dense-gguf`, `--gr-native-mmvf`, `--cpu-oracle-q8-0` (`src/program/generate.cpp`): outside A1's removal ranges. The `--native` preset's help keeps its enumeration minus the now-false "Individual --native-* flags stay for A/B." sentence.
- `engines/qfn` + `models/qfn`: each engine's own copies of the deleted kernels and flags (`models/qfn/qfn_engine.cpp`'s consumed `--native-*`/`--control-vector` parsing, `engines/qfn/src/kernels/cuda/kernels.cu`) — untouched; A1's grep showed no consumer of maya's copies from there, and the ds4 `maya::prefill::` hits are `maya::prefill::mmq` (`moe_mmq.cu`), a different symbol.
- `glm_model.cu`'s file-local pack helpers (:76-250): stayed — A4 moved the search around them, and the load machinery that also uses them stays until D3.
- `CMakeLists.txt`'s `MAYA_ORACLE_SOURCE_DIR` foreach: dead (no oracle sources in the tree) but not named by A1 — left untouched.
- `set_source_files_properties` reduced to `native_mmvq.cu` + `mmvq_tc.cu` (the two the CUDA `--use_fast_math` list keeps); `maya_prefill` is `gemm.cu` alone.

## Not run here — the manager's

- The GPU tests and the card runs: no GPU on this box. The map's A4 owes no card (card test 1, the load, covers the search); the GPU binaries' behavior on cards is the manager's.
- The full 668-file HIP sweep was run to completion here rather than left to integration (754-entry database, 0 FAIL) — one less thing owed.
- `tools/test_repo_tidy.py` is red at the tip — the standing pattern (the review's N1): the plan's paper rule (commit the REPORT/PLAN files) meets repo_tidy's TASK regex (`tools/test_repo_tidy.py:12`), and the house answer is the manager's merge dropping the report. `PLAN-glm-dead-145.md` and `REPORT-int-145-prep.md` were already tracked at base; this branch adds `REPORT-glm-dead-145.md` to the matches.

## Rules checked

`ref/RULES.md`, `ref/PORTS.md`, `ref/MAP-glm.md` §3 (A1's note read: `kv_stream.cu` stays) and the plan followed. No GPU use; relative paths only, the three sanctioned toolchain pins (`/data/llm/toolchains/rocm-7.1-syntax`, `/data/llm/toolchains/llama.cpp-3cf03257`, `/usr/local/cuda-13.1/bin/nvcc`) absolute; no `cd` out of the worktree, no `git stash`, no `pkill -f`/`pgrep -f`; every log and scratch file under `scratch/`; one commit per step with named-path `git add` (never `-A`); no Co-Authored-By/Claude-Session/Assisted-by lines; no sub-agents; nothing pushed.