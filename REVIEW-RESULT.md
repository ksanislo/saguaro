# Review: host-honest-141 (diff 057406de07a7ef09f4601e0b441f429724892943..HEAD)

Verdict: MERGE-WITH-NITS

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree; no SPEC rule ids are named by the plan or the diff)

## Plan conformance

1. **logprobs** (commit f4ea9e3f4e) — done. `Service.check_request` now raises `ValueError`
   (the server's 400 shape) naming `logprobs` when the engine reports no `logprobs=<n>`
   (`serve/server.py:4997-4998`), and naming `top_logprobs` when it reports fewer alternatives
   than asked (`serve/server.py:4999-5000`). `ModelHostEngine.generate()` refuses the same way
   before any `bgen` is sent (`serve/model_host.py:415-418`). No-logprobs requests are untouched
   (both guards key on `logprobs_of(req) is not None`).
2. **CPU-only build with `--devices`** (commit a58e6d5808) — done for the plan's stated cases.
   `Args::devices_given` (CLI `--devices` and `--settings-file` `devices` key,
   `app/model_host/host_main.cpp:308-312, 141-145`); in the serve path only, after `describe()`
   and before `es.ready()` (`app/model_host/host_main.cpp:753-761`), `cpu_only_devices_refusal()`
   (`app/model_host/host_main.cpp:48-62`) fatals when a card was named, the seat is not
   device-backed, and declared weights exceed 256 MiB, naming the devices, the missing
   CUDA/HIP/Metal backends and the rebuild flags. Toy/test packs and `--describe`/`--plan`
   are unchanged. No behaviour change on GPU builds (device-backed seats return `{}`).
3. Report (commit 9757c1ff81) — done; per-point cause/fix/test, suites with counts, and
   GPU/card runs listed for the manager (conformant: the plan says "Coder job, no card run").

## Findings

### Nits

- `docs/DIVERGENCE.md:684` still says "Engines without logprobs answer instead of failing" —
  the behaviour it describes was reversed by point 1. Update the entry or mark it superseded.
- The 256 MiB test-pack allowance (`app/model_host/host_main.cpp:47, 53`) is a size heuristic:
  a real model at or under 256 MiB with `--devices` on a CPU-only build would still be served.
  The report discloses this as an open question; the plan's stated cases (30B stops, toy/test
  run) are met. Decide by family name if a small real pack ever needs CPU `--devices` serving.
- `--plan` and `--describe` are exempt from the point-2 refusal (serve path only,
  `app/model_host/host_main.cpp:701-733`). Defensible — they are diagnostics, not serving
  starts — but the plan's "stop at start" wording does not spell this out.
- `host_devices_test` exercises the refusal helper and a `--describe` toy run, but not a
  serve-mode refusal end to end (no pack available CPU-only). The decision logic is covered;
  the serve-path glue is not.
- Settings file with `"devices": []` sets `devices_given` with an empty list
  (`app/model_host/host_main.cpp:310-312`); the refusal message would then name no device.
  Cosmetic only.

### Checked, no finding

- Feature-off paths unchanged: no `logprobs` ask → `logprobs_of` returns `None`, both guards
  skipped; `--devices` unnamed → `devices_given` false; device-backed seats unaffected.
- No locks/threads added; `check_request` raising `ValueError` matches the server's existing
  400 pattern. `serve/qfn_engine.py` untouched. No paths outside the repo, no secrets.
- D-069: no card product names in the refusal or build flags; backend detection is
  `device_backed()` (seat kind), not a product name.
- Test changes are the plan-required reversal (answered → 400), not weakenings: the
  `test_logprobs` cap case still asserts 200 at the engine's cap, and the two previously
  skipped `test_hy4_frontend` logprobs tests now run and pass.

## Verification run by the reviewer (CPU only, one at a time)

- `serve.test_logprobs` — 19 tests, OK.
- `serve.test_hy4_frontend` — 34 tests, OK (1 skipped).
- `serve.test_inkling2_frontend` — 46 tests, OK (1 skipped).
- `serve.test_model_host.HostArgsTest` + `OlderHostTest` — 4 tests, OK.
- `serve.test_model_host` (full, `MODEL_HOST_TEST_TOY` = fresh CPU build) — 43 tests:
  19 passed, 23 skipped, 1 error (`HostServerTest.setUpClass`: cards held by manager —
  environmental, identical to the coder's run, unrelated to this diff).
- CPU build (`-DMAYA_BUILD_TESTS=ON`): `host_devices_test` 9 checks OK, `saguaro-model-toy` built.
- HIP syntax check (`gfx1201`, `-j 16`): clean, rc=0 (app 2/2, engines/qfn 270/270,
  ggml 56/56, models/ 44/44, runtime/ 20/20, src/ 193/193, tests/ 75/75).
- CUDA build (sm_75, nvcc 13.1): `saguaro-model`, `saguaro-model-toy`, `host_devices_test`
  built clean, rc=0 (compile only; no CUDA/HIP test binary or engine was run).

## Left for the manager (GPU/card runs — not done here)

- Start a real 30B model with `--devices 0` on a CUDA build and on a HIP build: confirm it
  loads and serves; on a CPU-only build confirm the same start fatals and never prints `ready`.
- `serve.test_model_host` `HostServerTest` once the card hold lifts; `host_fake_cards_py` /
  `host_e2e_py` via ctest.
- A client that always sends `logprobs: true` against a QFN / model-host engine now gets a 400
  instead of a silent answer — check the web app's behaviour if it always asks.
