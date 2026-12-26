# host-honest-141 — report

Base `saguaro/q1-int-141j`. Two commits, one per plan point. No GPU was used
(no CUDA/HIP test binaries, no engine, no `nvidia-smi`); GPU/card runs are
listed at the end for the manager.

## 1. `logprobs: true` on an engine that has none — 400, not silence

- Cause: `Service.check_request` (`serve/server.py:4990`) silently popped
  `logprobs`/`top_logprobs` when the engine's `info` had no `logprobs=<n>`
  (or fewer alternatives than asked), answered 200 without entries, and only
  printed a log line — contrary to the comment at `serve/server.py:1347-1351`
  ("is refused with a 400"). The model-host driver had the same hole:
  `_sampling_kv` in `serve/model_host.py` dropped the field, so
  `ModelHostEngine.generate()` answered without them.
- Fix: `check_request` now raises `ValueError` — the server's 400 shape,
  `{"error": {"message": ...}}` — naming the field: `logprobs: this engine
  does not report logprobs`, or `top_logprobs: this engine reports at most N
  alternatives, not M`. Engines reporting enough alternatives return them as
  before. `ModelHostEngine.generate()` refuses the same way, naming
  `logprobs`, before any `bgen` is sent. This reverses the deliberate
  silent-drop decision documented in `docs/DIVERGENCE.md:684` (clients that
  always ask now get a 400; `/health` capabilities still say `logprobs: 0`).
- Tests: `serve/test_logprobs.py` `Api.test_refused` rewritten (400 naming
  `logprobs` / `top_logprobs`, capped engine at its cap still 200); un-skipped
  the two `serve/test_hy4_frontend.py` logprobs tests; updated
  `serve/test_inkling2_frontend.py` `test_bias_and_logprobs_are_refused`;
  new `serve/test_model_host.py::HostArgsTest.test_logprobs_asked_is_refused_before_the_wire`.
  Verified `Api.test_refused` fails (200, not 400) with the old block restored.

## 2. CPU-only build with `--devices` — stop at start

- Cause: `app/model_host/host_main.cpp` defaulted `devices` to `{0}` with no
  record of whether `--devices` was named, and served on the host seat
  regardless: a CPU-only build said `ready` and then read a 30B prompt on one
  CPU core.
- Fix: `Args::devices_given` (set by `--devices` and by a `devices` key in
  `--settings-file`). In the serve path, after `describe()`, a new exported
  helper `cpu_only_devices_refusal()` (`app/model_host/host_main.hpp`,
  `app/model_host/host_main.cpp`) returns a `fatal` when `--devices` was
  named, the seat is not device-backed, and the spec's declared weights
  (must + experts) exceed a 256 MiB test-pack allowance. The message names
  the devices asked for, says the build has no CUDA, HIP or Metal support,
  and gives the rebuild: `cmake -S . -B build -DMAYA_ENABLE_CUDA=ON`
  (NVIDIA), `-DMAYA_ENABLE_HIP=ON` (AMD) or `-DMAYA_KERNELS_METAL=ON` (Mac).
  The toy family (0 bytes) and tiny test packs stay exempt; `--plan` /
  `--describe` are unchanged. No new switch, no behaviour change on GPU
  builds.
- Tests: new `app/model_host/tests/host_devices_test.cpp` (9 checks: big
  model refused with the right words, toy/tiny/default/device-seat allowed,
  plus a `--describe` run of the toy family on the host seat with
  `--devices 0`), registered in `CMakeLists.txt`. Verified it fails (4
  checks) with the helper neutered, passes restored.

## Suites run (CPU only, one at a time)

- `host_devices_test` — 9 checks ok.
- `serve.test_logprobs` — 19 tests, OK.
- `serve.test_hy4_frontend` — 34 tests, OK (1 skipped).
- `serve.test_inkling2_frontend` — 46 tests, OK (1 skipped).
- `serve.test_model_host.HostArgsTest` + `OlderHostTest` — 4 tests, OK.
- `serve.test_model_host` (full, with the CPU-built `saguaro-model-toy`) —
  43 tests: 19 passed, 23 skipped (fake-card / server-binary gated),
  1 error: `HostServerTest.setUpClass` — the server refuses to start because
  a card hold is in force ("cards held for testing by manager"), an
  environmental blocker unrelated to these changes; re-run when the hold is
  lifted.
- CPU build: `cmake -S . -B scratch/build-cpu -DMAYA_BUILD_TESTS=ON`,
  targets `host_devices_test`, `saguaro-model-toy` — built clean.
- HIP syntax check: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` —
  clean for gfx1201 (`app 2/2, engines/qfn 270/270, ggml 56/56, models/
  44/44, runtime/ 20/20, src/ 193/193, tests/ 75/75`, rc=0). No CUDA build
  was run (no GPU toolkit load allowed here); the change touches no CUDA
  source.

## For the manager (GPU / card runs — not done here)

- Build `saguaro-model` with `-DMAYA_ENABLE_CUDA=ON` and with
  `-DMAYA_ENABLE_HIP=ON`; start a real (30B) model with `--devices 0` and
  confirm it loads and serves; on a CPU-only build confirm the same start
  ends with the fatal above and never prints `ready`.
- `serve.test_model_host` `HostServerTest` (full module) once the card hold
  is lifted; `host_fake_cards_py` / `host_e2e_py` via ctest.
- A client that always sends `logprobs: true` against a QFN / model-host
  engine now sees a 400 instead of a silent answer — check the web app's
  behaviour if it always asks.
- Open question: the 256 MiB test-pack allowance in `cpu_only_devices_refusal`
  is a size heuristic (toy = 0, tiny fixtures ≪ it, real packs are GiB);
  if a real small pack ever needs CPU `--devices` serving, name it by family
  instead of by size.
