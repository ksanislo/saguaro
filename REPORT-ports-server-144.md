# REPORT-ports-server-144 - GLM, DeepSeek, Hy4, MiniMax on the shared model host (serve side)

The plan (`PLAN-ports-server-144.md`): move GLM-5.3-Flash, DeepSeek-V4.1-Flash, Hy4-Flash and MiniMax-M3.1-Flash's
*serving* onto the shared model host (`saguaro-model`, `app/model_host`) as a REAL port - the part on the shared code,
the old program's loop never called or wrapped - each behind `SAGUARO_<NAME>_HOST=1`, with `saguaro-glm` / `-ds4` /
`-hy4` / `-mm3` kept working unchanged and staying the default until the new path is measured on cards. The reference
for how a family does it is `serve/qfn_host.py` and `serve/families/ling.py` (Ling, on this same base), and for the
C++ half `models/nemochonk`, `models/glimmer`, `models/qfn`. The 12-28 binding additions (one `HOST_FAMILY_TARGETS`
table, the ik2/ling server blocks made ONE loop, a two-engine carry test, and a `carries the <Name> family` line per
family in `app/model_host/main.cpp`) are part of this unit.

What ran here: CPU build and tests, the CUDA compile of the model host over the four families, and the HIP
`-fsyntax-only` of the one changed C++ file. **No card, no model start** - the plan's hold for this unit. All four
old programs are still the default: the one constant that flips each, `DEFAULT_HOST = False`
(`serve/families/{glm,ds4,hy4,mm3}.py`), is untouched.

## What changed, per step (each committed alone)

| Step | Commit | What |
|---|---|---|
| 1 | `80b8c8249a` | `HOST_FAMILY_TARGETS` gains GLM (`"maya"`), DeepSeek (`"maya-ds4"`), Hy4 (`"maya-hy4"`), MiniMax (`"maya-mm3"`), one line each; `host_family_flags()` carries the installed engines' families so a second engine's build does not drop the first one's option (the 12-28 carry); `TwoEngineCarryTests` in `tools/test_maya_refresh_targets.py` |
| 2 | `dda0ca81db` | `serve/families/host_port.py` (the ONE shared file), `serve/families/{glm,ds4,hy4,mm3}.py` (the four ports), `serve/server.py`'s ONE family loop + `HOST_DEFAULTS_KEY`'s four rows, `app/model_host/main.cpp`'s four carries markers, `serve/test_{glm,ds4,hy4,mm3}_host.py` |
| 3 | (verification, no source change) | CPU build of `saguaro-model` + the toy over the four families, the family fake-card tests, the server wiring tests, the CUDA compile, the HIP syntax check - all recorded below |
| 4 | `101ba9988d` | the four `docs/design/*-ON-HOST.md` state notes |
| 5 | (this file) | the report |

## The port is real (the reference, with file:line)

A family on the host is `models/<family>` registering an engine that calls the model's own code through a seam, plus a
`serve/families/<name>.py` that translates the old config. All four follow it exactly; the C++ half was merged with
`saguaro/q1-int-144`, the serve half is this branch.

- **The families.** `models/glm/register.cpp:9` (`register_family("glm", ...)`), `models/ds4/register.cpp:39`
  (`"ds4"`), `models/hy4/hy4_family.cpp:41` (`"hy4"`), `models/mm3/register.cpp:8` (`"mm3"`) - each registered the way
  `models/qfn/register.cpp:15` and `models/glimmer/register.cpp` register theirs. The engine keeps the model and its
  experts; the host keeps the conversations, the queue, the sampler and the protocol (`docs/design/*-ON-HOST.md`,
  "Who does what").
- **The seam.** Each family's `Options::host_state` / `host_mode()` / `host_kv` (GLM: `docs/design/GLM-ON-HOST.md:33`;
  DS4: `docs/design/DS4-ON-HOST.md:31`; Hy4: `docs/design/HY4-ON-HOST.md:36`; MM3: `docs/design/MM3-ON-HOST.md:21`),
  off for
  the old program and set by the host only. The old program's loop is never called or wrapped by the port.
- **The translation.** `serve/families/host_port.py` is the ONE shared file the plan asked for - the switch
  (`switch`, `:29`), the carries scan (`carries`, `:35`), `host_exe`, the options parse, the wanted/served skeleton
  (`Port`, `:92`; `served`, `:167`), `to_host`'s refuse-by-name tail (`:217`) and the pack/context/cards/parallel
  reading every port shares. `serve/families/{glm,ds4,hy4,mm3}.py` are each family's tables and its own reading of
  them - the pattern is `serve/qfn_host.py` and `serve/families/ling.py`, not copied. Every old setting is translated
  to the host's own way (a host key, the engine's own environment, or the host's own way with one note at the load) or
  refused BY NAME - never dropped in silence. A layout the host does not run yet falls back to the old program with one
  log line (`served()`); with `=1` the refusal stands.
- **The server wiring is ONE loop.** `serve/server.py:13398`: the ik2 and ling blocks were the same but for names - now
  `for host_fam in (ik2_host, ling_host, glm_host, ds4_host, hy4_host, mm3_host)`, each naming its program and model on
  the load's and fallback's lines (`PROGRAM` / `SHOWN` added to `ik2.py` and `ling.py`). `HOST_DEFAULTS_KEY`
  (`serve/server.py:12375`) gains the four rows (`glm`/`deepseek`/`hy4`/`minimax`).
- **The build pairs each engine with the host.** `saguaro.py:3344` (`HOST_FAMILY_TARGETS`) is the one table
  `engine_targets`, `compile_engine`, `compile_engine_hip` and `engine_stamp_verdict` read; step 1 added the four
  families one line each. `host_family_flags()` (`saguaro.py:3348`) names the installed engines' families too, so a
  machine with two of them gets a `saguaro-model` carrying BOTH (the 12-28 carry).
- **The carries marker, per family.** `app/model_host/main.cpp:52,55,58,61` print `saguaro-model: carries the
  GLM/DeepSeek/Hy4/MiniMax family` under `SAGUARO_HOST_<NAME>=ON`, from `families.hpp` (not by hand), beside QFN's and
  Ling's; every `serve/families` module reads its own through the one shared `carries` (`host_port.py:35`).

## The 12-28 additions, each proven

- **Two-engine carry.** A machine with two of these engines installed gets a `saguaro-model` carrying both families -
  the second engine's build does not drop the first one's option. `TwoEngineCarryTests`
  (`tools/test_maya_refresh_targets.py`): GLM-then-Ling and Ling-then-GLM, each configure line carrying both
  `-DSAGUARO_HOST_<family>=ON`. **Shown to fail with the carry out:** with `host_family_flags`'s carry loop removed,
  both tests fail (`'-DSAGUARO_HOST_GLM=ON' not found in ['-DSAGUARO_HOST_LING=ON']`); restored, all five pass.
- **The carries marker.** `serve/test_{glm,ds4,hy4,mm3}_host.py`'s marker-contract test reads the built file's
  `--engines` output. **Shown to fail with the change out:** with `app/model_host/main.cpp` reverted to HEAD, the four
  marker-contract tests fail (the module's `carries_<family>` finds no marker); the CPU and CUDA builds below print all
  four lines, and the Python `carries` readers return `True` for the four and `False` for the two families not built.
- **The server loop's names.** `serve/test_*_host.py` checks `serve/server.py`'s `main` references all six family
  modules. **Shown to fail with the change out:** with `serve/server.py` reverted to HEAD, the parity tests fail
  (`'glm_host' not found in ...`).

## Done / not done (honest)

**Done.**
- Steps 1-4, each committed (`80b8c8249a`, `dda0ca81db`, `101ba9988d`; step 3 is verification, no source change).
- The four translations, the four switches, the four carries markers, the ONE server loop, the four build pairings, the
  two-engine carry, the four design-doc state notes.
- CPU tests, all green on the committed state: `serve.test_glm_host` 19, `serve.test_ds4_host` 18, `serve.test_hy4_host`
  18, `serve.test_mm3_host` 18 (73 with 4 skips; the 4 skips are the toy-host wiring tests, which run and pass with
  `MODEL_HOST_TEST_TOY` - see below). Regressions: `serve.test_model_host` 68 (24 skipped, toy host), `serve.test_ling_host`
  25 (with toy), `serve.test_ik2_host` 9, `serve.test_qfn_host` 18, `tools.test_build_stamp` 42,
  `tools.test_maya_refresh_targets` 5, `serve.test_legacy_env_warn` 18, `tools.test_settings_doc` 5. The tree's lints
  clean (`tools/check_env_ban.py`: 3199 reads, all in the allow-list; `tools/lint/product_name.py`; the stdout/err lints).
- The family fake-card tests (CPU): `glm_spec_test` ok, `glm_host_pack_test` 78/0, `glm_mem_route_test` ok,
  `ds4_spec_test` ok, `ds4_mem_route_test` ok, `hy4_spec_test` 87/0, `mm3_spec_test` 159/0 - each run one at a time.
- The server wiring on the toy host: with `MODEL_HOST_TEST_TOY=build/saguaro-model-toy`, the four
  `*HostWiring` tests run (they skip without it) and pass - the server translates each family's config and starts the
  model host with it.
- The CUDA compile of the model host over the four families: `saguaro-model` configured and built with
  `-DSAGUARO_HOST_GLM=ON -DSAGUARO_HOST_DS4=ON -DSAGUARO_HOST_HY4=ON -DSAGUARO_HOST_MM3=ON` (nvcc 13.1, sm_75),
  186 objects, **no errors**; the built binary's `--engines` prints all four `carries the <Name> family` lines.
- The HIP `-fsyntax-only` of the one changed C++ file: `app/model_host/main.cpp` under the HIP build's own compile
  database (`tools/hip_syntax_check.py`'s configure, gfx1201) plus the four family definitions - clean. (The Python
  files have no HIP part; `main.cpp` is the only C++ file the branch changes, and its new lines are backend-agnostic
  `std::puts` under the family guards.)
- Each step's change shown to fail without it (above).

**Not done (and why).**
- **No card ran any of this, and no model was started** - the plan's hold for this unit. Everything above is CPU,
  fake-card, or compile-only.
- **The families' open units are not on the host** - they are refused BY NAME and fall back to the old program: GLM's
  drafts / expert profile / `--kv-resident` / the refused engine switches and EXL3 packs (`docs/design/GLM-ON-HOST.md`
  units 4-9); DS4's tensor parallel, several cards, drafters, pictures, the RAM/SSD expert store and ERNIE
  (`docs/design/DS4-ON-HOST.md`); Hy4's several cards, drafters, pictures, K/V streaming
  (`docs/design/HY4-ON-HOST.md` units 5-7); MiniMax's tensor parallel, drafters, BF16 K/V, the bench flags
  (`docs/design/MM3-ON-HOST.md`). This report books them as the host path's known gaps, not as done.
- **`DEFAULT_HOST` is still `False` for all four** - the old programs serve by default. The plan flips each one
  constant only after the card tests pass; that is the manager's, below.
- **The card memory is not measured** - no card here; the figures are the designs', and the card test books them.
- **The answers are not compared** - the parity checks below are properties of a real generation; nothing here measured
  an answer.

## New card memory booked in the plan

The serve-side port runs the **same engine** the old program runs (through the family's host seam), so the weights and
the expert pool book exactly as each old program's do; the port adds **no new card memory of its own**. What the host
path changes is how the plan books it, per family (the figures are the designs'; the card test below books the measured
VRAM beside each old program's own figure for the same pack and quant):

- **GLM** (`docs/design/GLM-ON-HOST.md:49`): state parts, one set a card (`rings`, `mla`, `kda`, the indexer rings);
  the expert pool capped by the host's slots (`Glm5Model::host_mode()`, `:33`).
- **DS4** (`docs/design/DS4-ON-HOST.md:47`): `Options::host_state_bytes` keeps the card room the host allocates after
  the load (rings x rows, K/V at the context); the expert RAM is granted by the shared planner.
- **Hy4** (`docs/design/HY4-ON-HOST.md:51`): one header says the layout for both sides (`src/hy4/hy4_state.hpp`); the
  host owns the conversation state, `hring` only after unit 6.
- **MiniMax** (`docs/design/MM3-ON-HOST.md:32`): five parts a card (`k`, `k_scale`, `v`, `v_scale`, `index`), one run
  a layer, INT8 K/V with rotated rows and BF16 index.
- **The host's own reserves** - `--reserve-gb` and the prompt chunk - are the host's, translated by each port.

**Not measured.** The exact VRAM on a Tesla T4 (16 GB) - weights plus pool plus the guaranteed chats' state - is a card
measurement per family; the card test below books it beside the old program's figure for the same pack and quant.
Nothing here claims a number a card has not confirmed.

## Exact card test commands (one T4 first)

Run on a Tesla T4 (sm_75, the measured card) first, then any other NVIDIA card of compute capability 6.1 or newer. The
procedure is the same for all four families; substitute `<NAME>` (`glm` / `ds4` / `hy4` / `mm3`), `<PROGRAM>`
(`saguaro-glm` / `-ds4` / `-hy4` / `-mm3`) and the switch `SAGUARO_<NAME>_HOST`. Each command exists; the setup
installs nothing system-wide.

1. **Build for the card, both programs.** `./saguaro.sh --setup`, choose the family. Step 1's wiring makes the build
   pair `<PROGRAM>` with the model host: `engine_targets` returns both on a CUDA 6.1+ build, and `compile_engine`
   passes `-DSAGUARO_HOST_<NAME>=ON`, so `build/saguaro-model` carries the family and `build/<PROGRAM>` is unchanged.
2. **Confirm the host carries it.** `./build/saguaro-model --engines` prints `saguaro-model: carries the <Name>
   family`. (This is the line `serve/families/<name>.py`'s `carries_<name>` reads; a host without it is refused by
   name at the start, never started against.)
3. **Serve the new path.** `SAGUARO_<NAME>_HOST=1 ./saguaro.sh` - the switch is read from the environment or the
   config's `env`, and `serve/server.py`'s `main` moves the `<PROGRAM>` config onto the host at the start when
   `wanted()`. Send one fixed greedy request (temperature 0, a fixed seed); record the answer, the usage figures, and
   `nvidia-smi`'s VRAM.
4. **Serve the old path.** `./saguaro.sh` with `SAGUARO_<NAME>_HOST` unset (or `=0`) - `<PROGRAM>`, the default. Send
   the same request; record the same.
5. **The parity checks.** (a) The greedy answers from 3 and 4 are byte-identical - sampling, template, tool calls and
   thinking all the same. (b) The VRAM from 3 is within `<PROGRAM>`'s from 4 for the same pack and quant - book the
   figure in the plan. (c) A layout the host does not run yet (a refused option from "Known gaps") falls back to
   `<PROGRAM>` with one log line, and with `=1` it refuses by name.
6. **The engine's own card tests** (the engine is unchanged, so these confirm the seam did not move it): build with
   `-DMAYA_BUILD_TESTS=ON` and run `ctest --test-dir <build> -R <name>` on the card - e.g. `-R glm`
   (`glm_attn_ref_test`, `glm_prefill_decode_test`, `glm_tp_*`, ...), `-R ds4` (`ds4_elastic_test`, `ds4_mem_route_test`,
   ...), `-R hy4` (`hy4_elastic_test`, `hy4_ring_test`, ...), `-R mm3` (`mm3_state_gate_test`, `mm3_serve_wire_test`,
   ...), with each family's `*_spec_test` the CPU fake-card stand-in already green here.
7. **Flip the default** - only after 3-6 pass: set `DEFAULT_HOST = True` in `serve/families/<name>.py` (the one
   constant), re-run 3 and 4 without the environment variable, and `<PROGRAM>` yields to the host.

## Known gaps

- **GLM**: drafts (`--dflash`), the expert profile (`--expert-profile*`), `--kv-resident`, the refused engine switches
  (`SAGUARO_GLM_SLOW`/`_DFLASH`/`_EXPERT_HELPER`/`_KV_RESIDENT`/`_SEQS`), EXL3 packs and pictures - refused by name;
  `docs/design/GLM-ON-HOST.md` units 4-9.
- **DS4**: tensor parallel, several cards, drafters (`--dspark-conf`), pictures, the RAM/SSD expert store
  (`--mmap-experts`/`--ssd-cache`/`--ssd-policy`), a hand layer split, and ERNIE-5.5 - refused by name;
  `docs/design/DS4-ON-HOST.md`.
- **Hy4**: several cards / `--tp`, drafters (`--drafting`/`--draft`), pictures (`--vision`), the K/V streaming path
  (`--kv*`), the expert profile and the engine's restore points - refused by name; `docs/design/HY4-ON-HOST.md`
  units 5-7.
- **MiniMax**: tensor parallel (`--tp*`), drafters (`--dspark-*`/`--suffix-draft`), BF16 K/V (the host keeps INT8),
  the bench flags (`--dump-logits`/`--score`/`--write-ref`) - refused by name; `docs/design/MM3-ON-HOST.md`.
- **The stop set and the sampling answer-identity** are expected the same but are properties of a real generation - the
  card test (step 5a) is what confirms them; nothing here measured an answer.
- **The card memory** is the design's figure, not a measurement - the card test (step 5b) books it.
- **A host built without a family keeps a "current" stamp.** The build stamp hashes the family's `models/<name>` into
  `saguaro-model`'s inputs, so a change in the family moves the host's stamp; but a `saguaro-model` compiled before the
  family was registered, or by a build that did not pass `-DSAGUARO_HOST_<NAME>=ON`, can hold a stamp the verdict calls
  current. The runtime guard is each module's `carries_<name>`, which reads the binary's `--engines` marker and refuses
  by name - the same division of labour QFN's and Ling's host paths use.
- **The shared expert tiers** (`runtime/experts`, `EXPERTS-ON-HOST.md`) are not merged here; the families fill their
  RAM stores as their own designs say.

## The hold point and the constraints

- **No setup MENU text changed** - the plan's hold point. Steps 1-2 touched `HOST_FAMILY_TARGETS`, the compile lines,
  the server loop, the family modules and `main.cpp`'s markers; no menu, no prompt, no setup screen.
- **No card, no model start.** CPU build and tests, the CUDA compile of the model host over the four families, the
  fake-card tests, the HIP syntax check of the one changed C++ file.
- **All four old programs unchanged and still the default** - `DEFAULT_HOST = False` in each family module; the old
  program's loop is never called or wrapped.
- **One commit per step**, this report last; nothing pushed.
- **The one shared file** is `serve/families/host_port.py` (the plan's "put what is the same for all in ONE shared
  file; do not copy ling's"); the four family modules are each family's tables and reading of them, following
  `serve/qfn_host.py` and `serve/families/ling.py` as the pattern.