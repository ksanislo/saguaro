# MP3 (1.2.5) - CI builds the QFN engine's Metal backend on macOS

Plan: `PLAN-mp3-metal-qfn-ci.md`. Closes blocker **B9** of `ref/REPORT-mp1-metal-parallel-audit.md:209-213`
("no CI touches this engine": `macos.yml` built **maya-metal** only, and the QFN Metal engine broke silently
more than once in 1.2.5 - `7aee4a31d`, `d2ac2bcae`, `f7f654685`).

## What changed

One file: `.github/workflows/macos.yml`. A second job, **`qfn-metal`**, alongside the untouched `metal`
(maya-metal) job; the workflow's header comment now describes both. The job runs on every push / PR / dispatch
(same triggers as the whole workflow) on `macos-latest`, 60 min timeout like its sibling:

1. **checkout + llama.cpp** at the installer's pinned commit `3cf03257f…` - the same ref the maya job
   already checks out (`macos.yml` step 2; `setup.py:28` `LLAMA_CPP_COMMIT`).
2. **metal-cpp**: `third_party/metal-cpp` cached with `actions/cache@v4` keyed by the pin's SHA-256; on a
   miss the step downloads `metal-cpp_26.zip` from developer.apple.com, verifies the pinned SHA-256 with
   `shasum -a 256 -c`, unpacks and moves it to `third_party/metal-cpp` - the same URL/pin and the same final
   location the real Mac install uses (`engines/qfn/metal/setup_mac.py:44-45,83-98`;
   `saguaro.py:2790-2791,2795-2812`), so `METAL_CPP_DIR/Metal/Metal.hpp` exists exactly as
   `engines/qfn/metal/CMakeLists.txt:53` requires.
3. **Configure** with the real build's options (`setup_mac.py:153-154`, `saguaro.py:2826-2827`, documented at
   `engines/qfn/metal/CMakeLists.txt:11`):
   `cmake -S engines/qfn/metal -B build-qfn-metal -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=… -DSAGUARO_GGML_DIR=<llama.cpp checkout>`.
   No `-G Ninja`: `saguaro.py:2823-2824` itself only adds Ninja *when it finds one*, and `cmake --build` drives
   whichever generator the runner picks; the `-D` options are identical. (No `fresh_build` step: that only
   protects an existing local cache of before the `SAGUARO_*` rename, `setup_mac.py:130-138`; CI checks out clean.)
4. **Build everything** the project defines: `cmake --build build-qfn-metal` - the `strata` engine
   (output name `saguaro-qfn`, `engines/qfn/metal/CMakeLists.txt:127-129`), `runtime_hello` (67-70) and every
   `tests/*.cpp` the glob builds (43-49). Compiling the parity/bench programs is deliberate: a test that no
   longer *compiles* is the exact silent breakage this job exists for. (The installer builds only `strata` for
   speed, `setup_mac.py:155`; a fresh CI checkout has the time.)
5. **The engine starts**: `./build-qfn-metal/saguaro-qfn --help` - `--help` prints usage and exits inside the
   argument parser (`engines/qfn/src/program/generate.cpp:2963`), long before any device init, so this is a
   link-and-launch smoke test with no GPU work.
6. **CPU test**: `./build-qfn-metal/arena_budget_test` - the folder's only no-GPU unit test ("No GPU: plain
   arithmetic. Exit 0 = every check passed", `engines/qfn/metal/tests/arena_budget_test.cpp:1-2`; the audit's
   §6, `ref/REPORT-mp1-metal-parallel-audit.md:348,365`). Exit code is the result.

**No Metal kernel runs anywhere in the job**, per the plan: the hosted runner's GPU is not ours to rely on.
`ctest` is not used - the project's only `add_test` entry is `runtime_hello`
(`engines/qfn/metal/CMakeLists.txt:69-70`), which needs a GPU; the rest of the tests are plain executables.
The `*_parity.cpp` / `token_chain` / `prompt_chain` programs run MSL through `mtl_rt` and stay
contributor-Mac territory (audit §6, `ref/REPORT-mp1-metal-parallel-audit.md:360-367`).

Caching note: the maya job caches nothing today, so there was nothing to mirror; the new job caches exactly
one thing, the pinned metal-cpp folder (the only network artifact besides the pinned llama.cpp checkout, which
`actions/checkout` fetches). `engines/qfn`'s own CMake was not touched (no code change; the job only runs
what `engines/qfn/metal/CMakeLists.txt` already defines), and `serve/qfn_engine.py` is untouched - nothing in
`engines/qfn/serve/server.py` changed, so no re-extract.

## Files

- Changed: `.github/workflows/macos.yml` (+67/-3; maya job byte-identical).
- Read for the options/paths (cited above): `engines/qfn/metal/{CMakeLists.txt,setup_mac.py,tests/*}`,
  `saguaro.py` (metal steps), `setup.py:28`, `engines/qfn/src/program/generate.cpp`, `docs/METAL.md`
  (confirmed: its gates are maya-metal's - it never documents the QFN engine's build, which is why the
  citations above come from the setup code), `engines/qfn/cmake/saguaro_old_names.cmake` (present; only the
  fresh-checkout case applies in CI), `ref/REPORT-mp1-metal-parallel-audit.md`.

## Tests run (this Linux box cannot build or run any of it)

- **YAML parse**: `yaml.safe_load` of the new workflow - both jobs present, `qfn-metal` has 8 steps,
  `runs-on: macos-latest`, `timeout-minutes: 60`; the configure command string round-trips correctly. OK.
- **Shell syntax**: every `run:` script of the new job through `bash -n` - all OK.
- **Citations checked against source**, not memory: the llama.cpp ref matches `setup.py:28`; the metal-cpp URL
  and SHA-256 match `setup_mac.py:44-45` / `saguaro.py:2790-2791`; `CMakeLists.txt` really refuses non-Apple
  (18-20), really needs `<SAGUARO_GGML_DIR>/ggml/CMakeLists.txt` (79-81) - which the checkout provides - and
  really names its engine binary `saguaro-qfn` (129); `--help` really exits before device init
  (`generate.cpp:2963`); `arena_budget_test` really includes no Metal runtime header.
- The plan names no test module to run; none was run.

## Commits

- `3bf67ea3b` - the workflow job (this report follows as the plan's step-2 commit, force-added: `REPORT-*.md`
  rides in the common repo's `info/exclude`, the house way).

## What only a real macOS run will prove

1. **The build actually succeeds on `macos-latest`**: whether Apple clang at the runner's Xcode/CLT compiles
   the engine's host sources, `src/engine/*` and all ~27 `tests/*.cpp` against this tree and ggml at the
   pinned commit. That is the whole point of the job and cannot be checked without a Mac.
2. **Time**: ggml + host + kernels + every test program on a 4-core VM, inside 60 min. If the full-target
   build is too slow, the fallback is `--target strata arena_budget_test` (one-token change in the build step).
3. **Egress**: GitHub's runners fetching `metal-cpp_26.zip` from developer.apple.com (the same URL the
   installer uses from user Macs; the 1 MB zip is only fetched on a cache miss).
4. `shasum -a 256` / `unzip` / `sysctl -n hw.ncpu` behave as assumed (they ship with macOS; unproven here).
5. `arena_budget_test` passes on the runner (pure arithmetic - expected, unproven).
6. A cache hit really yields a usable `third_party/metal-cpp` (the key carries the SHA, so a hit is only
   reused while the pin is unchanged).
7. That `qfn-metal` fails when the engine breaks - i.e. it would have caught `7aee4a31d` - only the next
   such breakage (or a deliberate PR) will show.

## Open questions

- Should `CHANGELOG.md` (1.2.5 draft) mention the CI addition? Left out here: the draft is curated at merge
  time by others (cf. `15a262bc8`).
- Whether to also build the engine *variants* the setup code may pass (none exist today -
  `setup_mac.py:153-154` and `saguaro.py:2826-2827` agree on one option set).
- If hosted runners keep the 60-minute job warm at the limit, consider ccache (the maya job has no precedent
  to copy - neither job has it yet).
