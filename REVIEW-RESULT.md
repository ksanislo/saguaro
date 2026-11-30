# MP3 review (local agent, read-only) - `git diff 50582ac95..HEAD` vs PLAN-mp3-metal-qfn-ci.md / REPORT-mp3-metal-qfn-ci.md

MERGE-WITH-NITS

The diff is exactly two files: `.github/workflows/macos.yml` (+67/-3, commits `3bf67ea3b`, `0b0b6dbc8`) and
`REPORT-mp3-metal-qfn-ci.md`. No code changed, so the plan's checks that bind code pass vacuously (each stated
with its proof below); the checks that bind the workflow itself pass on re-reading every cited source, and the
two findings worth acting on are cost and one missing cache fallback.

## Findings

**MEDIUM 1 - cost surface: a second unbounded macOS 60-min job that builds everything, on every push.**
`on: push:` with no filter (macos.yml:9-11) now starts *two* `macos-latest` jobs (macos.yml:19-20, 128-129) for
every push to every branch, and the new one compiles all ~27 `tests/*.cpp` targets (the glob at
engines/qfn/metal/CMakeLists.txt:43-49; `cmake --build build-qfn-metal` with no `--target`, macos.yml:170) where
the real installer builds only `strata` (saguaro.py:2830, setup_mac.py:155). macOS minutes are the repo's scarcest
CI currency (maya-metal is deliberately kept to 4 core targets, macos.yml:81). The choice is documented and argued
(REPORT:27-31: "a test that no longer *compiles* is the exact silent breakage this job exists for") and the report
names the fallback itself - `--target strata arena_budget_test`, REPORT:82-83. Fine to merge as is; a billing
decision for the maintainer, not a bug.

**MEDIUM 2 - no `restore-keys`, so a cache miss against a dead URL reddens every push.**
The cache (macos.yml:141-146) keys on the pin and restores nothing on a key miss; the download then needs
developer.apple.com, which the report itself lists as unproven from GitHub runners (REPORT:84-85). If Apple's URL
ever stops answering, *every* push - including PRs that never touch `engines/qfn` - fails at macos.yml:153 with no
fallback. One line, `restore-keys: metal-cpp_`, makes a pin bump (or a dead URL after a hit) reuse the last known
good headers instead of failing the whole workflow.

**LOW 3 - `curl -sSL` without `--fail`/`--retry` (macos.yml:153).** On a 404 or a redirect page the error body is
written to the zip and the step only fails at the `shasum -c` (macos.yml:154) with a checksum message that hides
the real cause. Add `-f --retry 3`.

**LOW 4 - citation drift in the report and in `0b0b6dbc8`'s message.** "saguaro.py:2823-2824 itself only adds
Ninja when it finds one" (REPORT:24-25) - the conditional is saguaro.py:2825; 2822 is the discovery, 2823-2824 are
`mcpp =` and `out =`. "URL/SHA match `saguaro.py:2790-2791`" (REPORT:18-19 and 65-66, commit message of
`0b0b6dbc8`) - they are saguaro.py:2791-2792. Every other citation checked is correct: setup_mac.py:44-45 (the
two pins) and 83-98 (`metal_cpp()`: download, verify, `tmp/metal-cpp` -> `third_party/metal-cpp`, matching the
`mv` at macos.yml:157 - the zip's top folder is really `metal-cpp`, saguaro.py:2810), setup_mac.py:130-138
(fresh_build protects only an *existing* old cache - right to omit in CI) and 153-154/155, saguaro.py:2795-2812
and 2826-2827 (the workflow's three `-D` options are saguaro.py's minus the generator), CMakeLists.txt:11 (the
documented invocation), 18-20 (non-Apple refusal), 52-56 (`Metal.hpp` gate), 67-70 (`runtime_hello` is the only
`add_test` - so "no ctest" is sound), 79-81/90 (the `SAGUARO_GGML_DIR` requirement the checkout satisfies),
127-129 (`OUTPUT_NAME saguaro-qfn`), setup.py:28 (`LLAMA_CPP_COMMIT` = the ref both jobs check out,
macos.yml:27/137), generate.cpp:2963 (`--help` prints usage and `return 0` in the parser - before it only
`setvbuf`/signal handlers (generate.cpp:2846-2853) and a pre-scan that opens a file *only* if `--native`/`--model`
was given (generate.cpp:2937-2948), so the smoke step truly touches no device and exits 0), arena_budget_test.cpp
:1-2 (no GPU, exit 0 = pass; includes only `arena_budget.h`), audit refs :209-213/:348/:360-367.

**LOW 5 - the cache step has no timeout (macos.yml:141-146).** A stuck restore/idle connection holds the job to
the 60-minute job timeout (macos.yml:129); the CPU step guards itself with 5 (macos.yml:179). Same pattern,
missing there.

**INFO - `actions/cache@v4` (macos.yml:143) is this repo's first use of it and is missing from README.md:49-51's
"what CI uses" inventory**; the inventory already drifted (it lists checkout@v6 / setup-python@v6, the workflow
uses checkout@v4 / setup-python@v5, macos.yml:22/29). Pre-existing style; the new step follows the file, not the
doc.

**INFO - cache hygiene that is correct but worth knowing:** the bare key carries the SHA-256 (macos.yml:146), so a
hit cannot hand a build headers that no longer match the pin (REPORT:88-89) - and equally, after a pin bump every
run re-downloads until the new key is first saved (same family as finding 2). `actions/cache` needs no workflow
`cache: write` - the `contents: read` block (macos.yml:14-15) is sufficient.

## The brief's checklist, item by item

- **Correctness bugs:** none beyond the nits above. Verified: URL and SHA byte-equal in macos.yml:150-151 vs
  setup_mac.py:44-45 vs saguaro.py:2791-2792; `mv` target equals `metal_cpp()`'s (saguaro.py:2810,
  setup_mac.py:96); binaries really land at the build folder's top level under the runner's default generator -
  CMakeLists.txt sets no `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, and saguaro.py:819 expects exactly
  `<build>/qfn/saguaro-qfn` on real installs, so `./build-qfn-metal/saguaro-qfn` (macos.yml:174) and
  `./build-qfn-metal/arena_budget_test` (macos.yml:180) are the right paths; GitHub's default `bash -eo pipefail`
  makes the `shasum -c` and the test's exit code fail the step; a missing/bad `METAL_CPP_DIR` does not silently
  skip - CMakeLists.txt:53-56 then never defines `strata` and the `--help` step fails loudly on the missing binary.
- **Feature OFF byte-identical:** vacuous in the best way - the maya `metal` job is byte-identical (old lines
  14-116 vs new 17-119 diff empty); no runtime code is in the diff at all.
- **Locks / threads / stdout interleaving:** nothing in the diff takes a lock or starts a thread; the two jobs run
  as separate VMs and steps run one after another; the engine's own unbuffered stdout (generate.cpp:2850) is a
  single-process concern unchanged here.
- **Generated file:** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are both absent from the diff stat,
  so no re-extract was owed - REPORT:47-49 is accurate.
- **Tests really exercise the change:** the plan names no test module (its verification is "check the YAML with a
  parser", PLAN:9), so none was run; the parser check was re-run here (scratch/review_yaml_check.py): yaml.safe_load
  OK, both jobs present, `qfn-metal` = 8 steps on `macos-latest` with 60 min, `bash -n` clean on all six `run:`
  scripts, the folded configure command round-trips with the two `-D` paths, the llama ref equals setup.py:28, the
  metal-cpp pins equal saguaro.py:2791-2792, no `ctest` anywhere. The job itself is the test of the engine: it
  compiles the three commits' class of breakage (missing rename, C++20, missing header) and the `--help` +
  `arena_budget_test` steps are exactly the audit's B9 prescription (ref/REPORT-mp1-metal-parallel-audit.md:360-367).
  `wrap_split_test` is compile-only in CI - it needs `mtl_rt` (tests/wrap_split_test.cpp:6), so REPORT:35-37's
  "the folder's only no-GPU unit test" holds.
- **No paths outside the repo, no secrets:** checkout, cache and build paths are all inside `$GITHUB_WORKSPACE`;
  the zip and temp folder live in `$RUNNER_TEMP` (macos.yml:153-157); the only URL is Apple's public one; no token,
  no secret, `permissions: contents: read` unchanged (macos.yml:14-15).
- **Commits:** exactly three over the base (the job, the report, this review); no `Co-Authored-By`,
  `Claude-Session` or `Assisted-by` trailers in either content commit.

## What only the first real run can show (the report says so honestly, REPORT:77-91)

That the tree compiles at all on the runner's clang (the point of the job), the full-target build time inside
60 min (finding 1's fallback if not), egress to developer.apple.com (finding 2's risk), and that the job really
turns red on the next `7aee4a31d`-style break.

## Verdict

MERGE-WITH-NITS - findings 1 and 2 are the two lines worth taking (a `--target` decision and `restore-keys`);
3-5 are one-word/one-line follow-ups; nothing here blocks the merge or the engine's new gate.
