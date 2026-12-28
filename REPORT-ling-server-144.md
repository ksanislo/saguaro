# REPORT-ling-server-144 - Ling-3.2-air on the shared model host (unit 7: server, setup and the pictures' gate)

The plan (`PLAN-ling-server-144.md`): move Ling-3.2-air's serving onto the shared model host (`saguaro-model`,
`app/model_host`) behind `SAGUARO_LING_HOST=1`, as a REAL port - the part on the shared code, the old program's loop
never called or wrapped - with `saguaro-ling` kept working unchanged and staying the default until the new path is
measured on cards. `serve/qfn_host.py` and `models/nemochonk` / `models/glimmer` / `models/qfn` are the reference for
how a family does it. Five steps, one commit each (step 4 shipped inside step 1), then this report.

What ran here: CPU build and tests, and the CUDA compile of the model host over the family (the one C++ file the
branch changes, `app/model_host/main.cpp`, plus `src/ling`'s `ling_engine` under nvcc). **No card, no model start** -
the plan's hold for this unit. `saguaro-ling` is still the default: the one constant that flips it,
`DEFAULT_HOST = False` (`serve/families/ling.py`), is untouched.

## What changed, per step (each committed alone)

| Step | Commit | What |
|---|---|---|
| 1 | `84f0bd11a4` | `serve/families/ling.py` (the translation), `SAGUARO_LING_HOST` the switch, `DEFAULT_HOST` the one constant, the carries marker in `app/model_host/main.cpp`, and `serve/server.py`'s wiring; `serve/test_ling_host.py` |
| 2 | `1949a792df` | the six surfaces made the same as `saguaro-ling`'s; one real gap found and closed (`penalty_last_n=0`); `LingHostSamplingParity` in `serve/test_ling_host.py` |
| 3 | `be94889053` | setup / `--update` build the family into `saguaro-model`: `engine_targets` pairs `saguaro-ling` with the host, `compile_engine` / `compile_engine_hip` pass `-DSAGUARO_HOST_LING=ON`, the engine check's mate covers Ling |
| 4 | (in step 1) | the old saved conversations dropped with one plain log line - `serve/families/ling.py:284-307`, the `host_notes` line `serve/server.py:13386` prints, pinned by `serve/test_ling_host.py:89` |
| 5 | `b4a1bc4967` | `docs/design/LING-ON-HOST.md`'s user-facing table (feature / `saguaro-ling` / host / job), and the drafter's stale unit cross-reference set to the unit table's unit 4 |

## The port is real (the reference, with file:line)

A family on the host is `models/<family>` registering an engine that calls the model's own code through a seam, plus a
`serve/families/<name>.py` that translates the old config. Ling follows it exactly:

- **The seam.** `Options::host_state` (`src/ling/ling_model.hpp`), off for `saguaro-ling` and never set by it. With
  it `ling::Model` allocates no K/V and no KDA state, binds each layer to the host's regions before a call
  (`host_bind`), takes the prompt chunk and layer split as the plan gave them, sizes each card's expert pool by the
  host's slots (`host_pool_bytes`), gives room back and takes it again (`host_give_way` / `host_take_back`), and ends
  each call with every card idle (`host_sync`) - `docs/design/LING-ON-HOST.md` section 2.
- **The family.** `models/ling/ling_host.cu` binds that state and calls `ling::Model`; `models/ling/register.cpp`
  registers the family; `models/ling/ling_spec.hpp` reads the same geometry code `ling_gguf.hpp` does. No second copy
  of a kernel (`docs/design/LING-ON-HOST.md` section 1's table: `ling_model.cu` -> "the family, by calling `ling::Model`").
- **The translation.** `serve/families/ling.py` is self-contained and follows `serve/qfn_host.py`: every old setting
  is translated to the host's own way with one line at the load, or refused BY NAME - never dropped in silence. The
  engine's own environment goes along (`LING_CAL_FILE`, `LING_PROFILE`), the old serve loop's keys are named as
  without effect (`SAGUARO_LING_RESTORE_BG`, `_READ_PIECE`), and the host gets its own conversation store beside the
  model (`--session-dir <model>/saguaro-ling/host`).
- **The old program is untouched.** `saguaro-ling` (`src/ling`, `ling_main.cu`) keeps working and stays the default;
  nothing here calls or wraps its loop.

## Step 2 - the six surfaces are the same as `saguaro-ling`'s (old line, new line)

The first four are the server's shared front: the same code runs whether the engine behind it is `saguaro-ling` or the
host, which is why they cannot drift. The last two are the engine's own, and the stop set is the one thing a card must
confirm.

| surface | `saguaro-ling` (old line) | the host (new line) | same? |
|---|---|---|---|
| chat template | the GGUF's Bailing template, applied by `ling_main.cu`'s prompt build | `chat_template_path` -> the tokenizer's `chat_template.jinja` (`serve/server.py:13646`); Ling's template names no `bos_token`/`eos_token`, so the host branch's `set_special_tokens` is a no-op for it | yes - one template, one renderer |
| tool calls, thinking | `ling_main.cu`'s `<tool_call>` XML parse and think-tag handling | `OutputParser` built from the template and the token stream (`serve/frontend.py:2068`); Ling takes the generic `<tool_call>` XML path, engine-agnostic | yes - shared parser |
| client stop strings | the `--stop` strings, ended in `ling_main.cu` | `StrataService.run` ends them server-side before the engine (`serve/server.py:8090`; `client_stop_strings` / `request_stops` at `:1541`) | yes - server-side, on every engine |
| usage figures | the token counts `ling_main.cu` reports | the `Service` reads the same token counts off the stream | yes - only the engine's own timings differ, as they must between two engines |
| sampling | `ling_main.cu`'s temp / top-k / top-p / seed / penalties | `serve/model_host.py`'s `_sampling_kv` mirrors the line driver's `StrataEngine.sampling_keys`: same key names, same top_k cap of 64, same penalty window (`-1` -> `PENALTY_WINDOW_MAX`, none -> 64), same greedy gating | yes - **after step 2's fix** (below) |
| the engine's stop set | the GGUF's eos/eot alone (`src/ling/ling_gguf.hpp:194`) | the GGUF's eos/eot (the tokenizer export copies them, `tools/strata_tokenizer.py:415`) plus `<|im_end|>` / `<|endoftext|>` where those are one token of the vocabulary (`serve/server.py:13593`) | expected yes - **the card check** |

**The one real gap, found and closed (step 2).** `penalty_last_n=0` is llama.cpp's and `docs/SETTINGS.md:670`'s "no
penalties at all". The line driver sends no penalty key for it (`StrataEngine.penalty_keys`' early return), but the
host's `_sampling_kv` sent the penalty over its 64 default - the same request, penalties on the host and off on
`saguaro-ling`. `_sampling_kv` now sends none for a 0 window. This is the host's contract, not Ling's alone: every
family on the host answers a `penalty_last_n=0` request as the docs promise. Pinned by `LingHostSamplingParity`
(`serve/test_ling_host.py`), shown to fail without the fix.

**The stop set is the card check.** Ling's template uses neither `<|im_end|>` nor `<|endoftext|>`, so the host's extra
stop tokens should never fire on a Ling answer and the two paths should end identically - but that is a property of a
real generation, so the card test below ends one and confirms it.

## Done / not done (honest)

**Done.**
- Steps 1-5, each committed (`84f0bd11a4`, `1949a792df`, `be94889053`, `b4a1bc4967`; step 4 inside step 1).
- The translation, the switch, the carries marker, the server wiring, the sampling parity (and its one gap), the build
  wiring, the saved-conversations line, the design table.
- CPU tests, all green on the committed state: `serve.test_ling_host` 25, `serve.test_model_host` 68 (24 skipped, toy
  host), `serve.test_qfn_host` 18, `tools.test_build_stamp` 42, `tools.test_maya_refresh_targets` 3,
  `tools.test_setup_ling` 39, `tools.test_build_py` 19, `tools.test_maya_hip` 68, `tools.test_start_stamp` 15,
  `tools.test_update_cli` 90, `tools.test_shared_build_clean` 15. The family's fake-card test `ling_spec_test`:
  92 checks, 0 failed (CPU).
- The CUDA compile of the model host over the family: `saguaro-model` configured and built with `-DSAGUARO_HOST_LING=ON`
  (nvcc 13.1, sm_80), 141 objects, no errors; `libling_model.a` and 15 `ling_engine` objects (all of `src/ling` plus
  the shared `src/hy4` / `src/ds4` kernels) compiled and linked; the built binary's `--engines` prints
  `saguaro-model: carries the Ling family`. This is the compile the plan asked for and step 1 deferred to step 3.
- Each step's change shown to fail without it (step 1: the three server-side tests; step 2: the penalty test; step 3:
  `test_maya_refresh_targets`' both-targets assertion, with `saguaro.py` reverted).

**Not done (and why).**
- **No card ran any of this, and no model was started** - the plan's hold for this unit. Everything above is CPU,
  fake-card, or compile-only.
- **Pictures and drafts are not on the host** - they are units 5 and 4 (`docs/design/LING-ON-HOST.md`), refused by
  name today (`serve/families/ling.py`'s `REFUSED` and the value-dependent drafts refusals). This report books them
  as the host path's known gaps, not as done.
- **`DEFAULT_HOST` is still `False`** - `saguaro-ling` serves by default. The plan flips that one constant only after
  the card tests pass; that is the manager's, below.
- **The card memory is not measured** - no card here; the figures below are the design's, and the card test books them.

## New card memory booked in the plan

The host path runs the same engine (`ling::Model` through `models/ling/ling_host.cu`), so the weights and the expert
pool book as `saguaro-ling`'s do; what the host adds is how the plan books it:

- **State parts** (`docs/design/LING-ON-HOST.md` section 2): a chat of the published file takes 8,064 B a position in
  `f16`, 4,704 B in `q8`, and 74.9 MiB fixed; the parts are `mla_lat.<block>` (1,024 B FP16 / 544 B INT8 a cell),
  `mla_kpe.<card>` (128 B a block a run), `kda.<card>`, `rope.<context>` (1 B), `meta`. The plan books half of the
  largest part beside the rows (3.5 GiB at 1M for one part a card, 0.5 GiB for one a block).
- **The expert pool** is sized by the host's slots (`host_pool_bytes`), and the experts' RAM is granted by the shared
  planner (`planner.hpp`'s `grant_expert_ram` -> `ModelConfig::expert_ram_bytes`), not booked where every card keeps
  all of its experts at the full context.
- **Reserve and chunk**: the host's `--reserve-gb` and the prompt chunk (256-2,048 by the room beside the dense
  weights) are the host's, translated by `serve/families/ling.py`.

**Not measured.** The exact VRAM on a Tesla T4 (16 GB) - weights plus pool plus the guaranteed chats' state - is a
card measurement; the card test below books it beside `saguaro-ling`'s own figure for the same pack and quant. Nothing
here claims a number a card has not confirmed.

## Exact card test commands (one T4 first)

Run on a Tesla T4 (sm_75, the measured card) first, then any other NVIDIA card of compute capability 6.1 or newer
(`saguaro-ling` takes 6.1 cards: a P40 / GTX 10, not a P100 - `docs/SETUP.md`). Each command exists; the setup installs
nothing system-wide.

1. **Build for the card, both programs.** `./saguaro.sh --setup`, choose **Ling-3.2-air**. Step 3's wiring makes the
   build pair `saguaro-ling` with the model host: `engine_targets` (`saguaro.py:3343`) returns both on a CUDA 6.1+
   build, and `compile_engine` passes `-DSAGUARO_HOST_LING=ON` (`saguaro.py:3418`), so `build/saguaro-model` carries
   the family and `build/saguaro-ling` is unchanged.
2. **Confirm the host carries it.** `./build/saguaro-model --engines` prints `saguaro-model: carries the Ling family`.
   (This is the line `serve/families/ling.py`'s `carries_ling` reads; a host without it is refused by name at the
   start, never started against.)
3. **Serve the new path.** `SAGUARO_LING_HOST=1 ./saguaro.sh` - the switch is read from the environment or the
   config's `env` (`serve/families/ling.py`'s `switch`), and `serve/server.py`'s `main` moves the Ling config onto the
   host at the start when `wanted()`. Send one fixed greedy request (temperature 0, a fixed seed) and a second that
   the model would end on `<|im_end|>` or `<|endoftext|>`; record both answers, the usage figures, and
   `nvidia-smi`'s VRAM.
4. **Serve the old path.** `./saguaro.sh` with `SAGUARO_LING_HOST` unset (or `=0`) - `saguaro-ling`, the default.
   Send the same two requests; record the same.
5. **The parity checks.** (a) The greedy answers from 3 and 4 are byte-identical - sampling, template, tool calls and
   thinking all the same. (b) The stop-set request ends where `saguaro-ling`'s does (Ling's template uses neither
   `<|im_end|>` nor `<|endoftext|>`, so the host's extra stop tokens must not fire). (c) The VRAM from 3 is within
   `saguaro-ling`'s from 4 for the same pack and quant - book the figure in the plan.
6. **The engine's own card tests** (the engine is unchanged, so these confirm the seam did not move it): build with
   `-DMAYA_BUILD_TESTS=ON` and run `ctest --test-dir <build> -R ling` on the card - `ling_kernels_test`,
   `ling_mv_heads_parity_test` (which compares the calls on one card), with `ling_spec_test` the CPU fake-card stand-in
   already green here.
7. **Flip the default** - only after 3-6 pass: set `DEFAULT_HOST = True` in `serve/families/ling.py` (the one
   constant), re-run 3 and 4 without the environment variable, and `saguaro-ling` yields to the host.

## Known gaps

- **Pictures** (`--mmproj` and the vision flags) - refused by name; unit 5 (`docs/design/LING-ON-HOST.md`).
- **Drafts** (MTP: `--drafting mtp`, `--mtp`, `--spec-k` over 0) - refused by name; `--drafting off` / `auto` is taken
  but resolves to none; unit 4.
- **The stop set and the sampling answer-identity** are expected the same but are properties of a real generation -
  the card test (steps 5a/5b) is what confirms them; nothing here measured an answer.
- **The card memory** is the design's figure, not a measurement - the card test (step 5c) books it.
- **A host built without the family keeps a "current" stamp.** The build stamp hashes `models/ling` into
  `saguaro-model`'s inputs (`tools/build_stamp.py`'s `HOST_FAMILIES`), so a change in the family moves the host's
  stamp; but a `saguaro-model` compiled before the family was registered, or by a build that did not pass
  `-DSAGUARO_HOST_LING=ON`, can hold a stamp the verdict calls current. The runtime guard is `carries_ling`
  (`serve/families/ling.py`), which reads the binary's `--engines` marker and refuses by name - the same division of
  labour QFN's host path already uses. Step 3's mate check rebuilds a missing or stale host; it does not re-compile a
  host whose stamp is current but which lacks the family, and `carries_ling` is what stops that start.
- **The shared expert tiers** (`runtime/experts`, `EXPERTS-ON-HOST.md`) are not merged here; Ling still fills its RAM
  store by whole blocks (`docs/design/LING-ON-HOST.md` section 2's "Moving to the shared expert tiers", not merged).

## The hold point and the constraints

- **No setup MENU text changed** - the plan's hold point. Step 3 touched `engine_targets`, the two compile lines and
  the verdict's mate; no menu, no prompt, no setup screen.
- **No card, no model start.** CPU build and tests, the CUDA compile of the changed files, the fake-card test.
- **`saguaro-ling` unchanged and still the default** - `DEFAULT_HOST = False`; the old program's loop is never called
  or wrapped.
- **One commit per step**, this report last; nothing pushed.
- The HIP syntax check has no part: the one C++ file the branch changes is `app/model_host/main.cpp`, host C++ under
  `SAGUARO_HOST_LING` and `SAGUARO_QFN_HOST_ENGINE`, compiled by the host compiler on every backend - the CUDA build
  above compiled it, and there is no HIP source in the diff to check.