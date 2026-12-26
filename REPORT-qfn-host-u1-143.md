# QFN on the model host, unit 1 - the load half moved (1a-1d and the moved half of 1e)

main()'s load half, generate.cpp :1869-:9132 at 5b06db11f4 (7,264 lines), is now `QfnEngine::load()` in
`models/qfn/qfn_engine.{hpp,cpp}`. generate.cpp went from 30,814 to 23,579 lines. `saguaro-qfn` is still the only user:
nothing new is reachable, and `QfnModel::bind()`/`decode()` still refuse.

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
- A lambda that outlives its step is a `std::function` member; everything it captures is state too.
- The scope guards (host relief, the token path's scratch and graph) are state members, or they would have fired at the end
  of the load. `TokenGraphFree` gained a null check.
- `pcie_balance` stays in main().
- `load()` returns 0 without `loaded` for a CLI mode (`--help`, `--plan`, `--graph-only` ...); main() then exits. The
  uncommitted 1a taken over here went on into the engine after those modes; fixed before its commit.

## Proof
`python3 tools/qfn_host_move_proof.py`: every moved line against `git show 5b06db11f4:generate.cpp`, the 13 seams spelled out
in the tool, the 21,682 lines of main() after the load byte for byte. OK. It does not cover the helpers moved whole (`Drive`,
`GpuStage`, `usage()`, the probes) or lifetimes: those were checked by a script listing the locals left in each step, and by reading.

## Tests
- CUDA: `saguaro-qfn` compiles and links (nvcc 13.1). The binary was not run, not even `--version`.
- HIP: qfn_engine.cpp and generate.cpp pass a syntax check with their compile_commands.json entries (gfx1201 configure).
- `ctest -R 'qfn_(spec|store)_test'`: 2/2.
- `tools/check_non_linux.py`: rc 0 on the 1e-1 code (comments changed after it); it now compiles the load half too. Its usual
  skips (ggml, Mac SDK) stand, so there is no Metal build proof.
- Source tests that read generate.cpp (tools, serve): 8 failed after the move, now follow the code and pass. The others give the
  same result as at the base. `tools/test_rename_upstream.py` hit a 100 s limit here and in the comparison: not proven.
- The env-read list scans `models/qfn` as well, or the moved reads would have left the lint.

## Not done, not proven
- 1e-2 (behaviour): weights sized from the table, `window_init`, `bind()`, `decode()`, the switch, `qfn_engine_test.cpp`.
- Nothing ran on a card: same answers, same load lines and same speed are expected from the text, not measured.
- Locals are now references, and twelve lambdas are `std::function`s; `eslot_dev` is called on the slot paths. Measure decode.

## Next step (1e-2)
1. `qfn_engine.cpp` calls helpers that live in generate.cpp (`strata::program::load`: `usage`, the probes, `plan_demand`,
   `mem_mark`, `drive_pool` ...). `saguaro-model` cannot link it until they are in a library file: move them first.
2. `load()` takes argv and prints errors. `bind()` can build the argv from the host's config; errors have to reach `Status`.
3. Then the spec's weights, `CudaStep::Bind` from `LoadState`, greedy `decode()` behind `SAGUARO_QFN_HOST=1` (off).

## Card test owed (the move, before merging)
Old = 5b06db11f4, new = this branch, same config, one card and then a layer split with `--batch 2`:
1. `--version`, `--help`, `--plan --settings-file ...`, `--graph-only`: print and exit with the old exit codes.
2. The load log without times and addresses: the same lines in the same order.
3. Greedy, a short prompt and a 32K prompt: identical tokens.
4. Save, stop, start, continue; then QUIT: exit code 0, no crash trace (the teardown order).
5. Decode of one chat and of two: within 1 % of old.
