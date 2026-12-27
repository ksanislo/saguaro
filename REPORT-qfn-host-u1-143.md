# QFN on the model host, unit 1 - the load moved, and one greedy chat behind a switch

main()'s load half, generate.cpp :1869-:9132 at 5b06db11f4 (7,264 lines), is now `QfnEngine::load()` in
`models/qfn/qfn_engine.{hpp,cpp}`. generate.cpp went from 30,814 to 22,930 lines. With
`-DSAGUARO_QFN_HOST=ON` and `SAGUARO_QFN_HOST=1` (both off by default) `saguaro-model` uses the same load. Nothing here has
run on a card.

| Step | Old lines | What |
|---|---|---|
| `load_args` (1a) | :1869-3721 | arguments, settings, environment |
| `load_weights` (1b) | :3722-5178 | geometry, weights, PLE, stage weights, split search |
| `load_sessions` (1c) | :5179-6477 | sessions, batch slots, drafters, head |
| `load_tiers` (1d) | :6478-7911 | expert sources, CPU pool, expert cache |
| `load_graphs` (1e-1) | :7912-9132 | expert fill, hit path, graphs, token path |

## How it was moved
- A local that outlives its step is a named member of `LoadState`; the old name is a reference to it, made where the
  declaration stood (engine classes by `emplace()` there, so a default that reads the environment reads it when it did).
  Members are in declaration order, so they are destroyed in the old order.
- The twelve lambdas both sides use stand in main() word for word; the four the load calls too are also in the load.
  Nothing on the slot paths is a `std::function` that was not one before.
- 80 scalars and pointers the load hands over are local copies in main(), as the compiler had them.
- The helpers the load calls are in `load_helpers.cpp` (711 lines, word for word), so a library can hold the load.
- The scope guards (host relief, the token path's scratch and graph) are state members, or they would have fired at the end
  of the load. `TokenGraphFree` gained a null check.
- `pcie_balance` stays in main().
- `load()` returns 0 without `loaded` for a CLI mode (`--help`, `--plan`, `--graph-only` ...); main() then exits. The
  uncommitted 1a taken over here went on into the engine after those modes; fixed before its commit.

## Proof
`python3 tools/qfn_host_move_proof.py`: every moved line and the helpers against `git show 5b06db11f4:generate.cpp`, the 21 seams
spelled out in the tool, and the 21,682 lines of main() after the load. OK. It does not cover lifetimes: those were checked by a
script listing the locals left in each step, and by reading.

## Tests
- CUDA (nvcc 13.1): `saguaro-qfn` and, with `-DSAGUARO_QFN_HOST=ON`, `saguaro-model` with the load in it compile and link. Neither
  was run here, not even `--version`.
- `qfn_spec_test`, `qfn_store_test`, `qfn_engine_test` (new: sizes from a fixture GGUF, every refusal by name, the engine's
  arguments, a prompt and steps over a fake engine): pass.
- HIP: a syntax check of qfn_engine.cpp, load_helpers.cpp, generate.cpp, qfn_host_engine.cpp and step_cuda.cpp passes (gfx1201).
- `tools/check_non_linux.py`: rc 0. It skips ggml and the Mac SDK.
- Mac, run by the coordinator at 94c63ec2ee: builds for Metal, `--version`, `--help`, a wrong flag and `--plan` as before, 6/6
  engine tests. The commits after that one have no Metal build.
- The env lists, region map, layering and names tests pass. Tools that read QFN's sources look in `models/qfn` too:

| Test (clean checkouts) | base 5b06db11f4 | this branch |
|---|---|---|
| tools/test_settings_readers | 19 run, 0 failed | 19 run, 0 failed |
| tools/test_repeatable_switches | 5 run, 0 failed | 5 run, 0 failed |
| tools/qwen4/test_qwen4_tools | 9 run, 0 failed | 9 run, 0 failed |
| tools/test_rename_upstream | 37 run, 0 failed | 37 run, 0 failed |

  The rename list gained four files where `strata::` is QFN's own namespace: qfn_engine.cpp (also its version macro and two old
  names in comments), qfn_engine.hpp, qfn_host_engine.cpp and the proof tool, which quotes those lines.

## What is left of the speed risk
- `main_vram_fit`, `ram_reclaim`, `vram_reclaim` are `std::function`s, as before the move.
- Class objects (sessions, geometry, vectors, caches) are read through references to one object on main()'s stack. Their
  addresses were known to other functions before too, so nothing should be read more often. Reasoned, not measured: the card
  test's speed step decides.

## One greedy chat on the host (1e-2)
- Weights sized from the GGUF header. Qwen4-35B-A3B UD-Q4_K_XL: dense 1.88 GiB, head 0.66, drafter 0.55, experts 19.92.
- `bind()` loads the engine, `decode()` runs one token through `CudaStep`; one log line says the switch is on.
- `prefill()` reads prompts through the decode windows, 4 tokens each: the host cannot serve without it. The unit's text said
  it stays refused. Short prompts only.
- The process needs `SAGUARO_QFN_HOST_CONFIG=<model config>` and that config's `env`. Two new environment switches, added to
  the reviewed lists: the host has no field for the first one yet.
- Not usable beyond the first test: the engine's state is not the host's state parts, so save, restore and a second turn from a
  checkpoint are refused by name (G4 open). The list is in docs/design/qfn-host-units/unit-1-one-card-greedy.md.

## Not proven
- Same answers, same load lines, same speed, clean exit: no engine was started, not even `--version`.
- The host path on a card. Its CPU test runs over a fake engine.
- Metal after 94c63ec2ee.

## Card test owed (before merging)
Old = 5b06db11f4, new = this branch, both built with the same options; free the cards first (the script checks, and holds them):

    python3 bench/qfn_host_u1_check.py --old OLD/saguaro-qfn --new NEW/saguaro-qfn --host NEW/saguaro-model \
        --config /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.json --one 0 --pair 0,1

It starts each build twice on one card and twice on the pair, and stops each of the two at 10 minutes (`--minutes`). It talks
to the engines on their pipes and opens no port. Exit 0 all PASS, 1 a FAIL, 2 undecided (LOOK). Its logic is tested over a fake
engine (`bench/test_qfn_host_u1_check.py`); that a set fits in 10 minutes is an estimate.
