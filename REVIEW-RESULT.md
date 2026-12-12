# REVIEW-RESULT - port-expert-cache-cap (read-only code review)

**VERDICT: MERGE-WITH-NITS**

Reviewed `git diff 5e3df4a14f8b8631b72e6be5b3d7d430d3127e5f..HEAD` (three commits: `0da021b4ca` the cap + the
CPU test + the NOTICE credit, `3a568d673d` the CHANGELOG 1.3.7 line + the VERSION bump, `327538c5ae` the
coder's REPORT) against `PLAN-port-expert-cache-cap.md` and `REPORT-port-expert-cache-cap.md`.  No correctness
bug found; the new cap is byte-identical to the old behaviour wherever it does not bind (verified algebraically
below), the new CPU test genuinely pins the change and passes, and no generated file, secret or outside-repo path
is involved.  Three low-severity notes follow, none blocking.  No code was edited.  GPU tests were NOT run (no
GPU on this host) - they are listed for the manager at the end.

## Scope (8 files)

`CHANGELOG.md`, `NOTICE.md`, `REPORT-port-expert-cache-cap.md` (the coder's report, prose), `VERSION`,
`engines/qfn/CMakeLists.txt`, `engines/qfn/include/strata/core/expert_cache.hpp`,
`engines/qfn/src/program/generate.cpp`, `engines/qfn/tests/core/expert_cache_cap_test.cpp` (new).  `serve/`
(incl. `serve/qfn_engine.py`) is untouched - confirmed by `git diff --name-only`.

## What was verified (all green)

**The cap itself (`expert_cache.hpp:91-95`).**  `cap_auto_cache_slots(slots, profile_pairs, n_layers, n_expert)`
returns `min(slots, cap)` where `cap = n_layers * n_expert`, folded with `(int64_t) profile_pairs` when a profile
loaded (`:92-94`).  Both operands are `int64_t` (`n_layers`/`n_expert` are `int64_t` in `ModelGeometry`,
`geometry.hpp:26`/`:54`, and the parameters are `int64_t`), so the product and both `std::min`s are 64-bit - no
signed/unsigned mismatch (the `-Wall -Wextra` build is clean, below) and no realistic overflow (model dimensions
are tens-to-thousands).  It is `inline` in the header's `namespace strata::core` (`:34`, `:91`, closed `:291`),
so multiple TUs including it (generate.cpp includes it at `:45`) cannot violate ODR.  `#include <algorithm>`
(`:25`) was added for `std::min` - correct.  A negative grant passes through (`min(negative, cap)` = negative) and
the caller clamps with `max(slots, 0)` (`generate.cpp:8411`); the test pins this.

**The call site (`generate.cpp:8397`).**  The one changed line replaces the profile-only cap
(`if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());`) with
`slots = strata::core::cap_auto_cache_slots(slots, profile.size(), g.n_layers, g.n_expert);` plus a two-line
`#9449` comment (`:8395-8396`).  Arguments are in the declared order (`slots`, `profile.size()` as `size_t`
`profile_pairs`, `g.n_layers`, `g.n_expert`).  `g` is declared and default-constructed at `:4779` and
`profile` at `:5696` (loaded by `read_expert_profile` at `:5699`), both long before the auto branch, so neither
is an uninitialised read.  The diff touches ONLY this line in generate.cpp - the per-layer caps (`:8535`,
`:8675` `if (q > g.n_expert) q = g.n_expert;`), Metal's `kMetalAutoCacheSlots` (`:8403`), the explicit-size
multi-GPU warning (`:8498`) and the #831 profile-as-cap shape are all outside the hunk and untouched, exactly as
the plan required.

**`g` is the real model at the call site.**  The auto branch is gated `if (o.expert_cache < 0)` (`:8283`, i.e.
`--expert-cache auto`, set at `:3555`).  For a native model `geometry_from_gguf` fills `g` from the model file at
`:4799` (inside `if (!o.native_preset.empty())`, `:4792`), so `g.n_layers`/`g.n_expert` are the model's.  For a
non-native pack `g` keeps the compiled defaults (48 x 512 = 24,576) - the same `g` the rest of the engine already
uses at this site (e.g. the per-layer cap `:8535`), so the cap is consistent with the engine's own assumption and
is never zero on that path.  There is no path that reaches `:8397` with `g` uninitialised.

**Feature OFF / cap-not-binding is byte-identical.**  There is no runtime toggle - the cap is unconditional - so
the invariant is "unchanged wherever the cap does not bind".  (a) No profile + `slots <= n_layers*n_expert`:
`min(slots, cap) = slots`, unchanged.  (b) Well-formed profile (`profile.size() <= n_layers*n_expert`): `cap =
min(n_layers*n_expert, profile.size()) = profile.size()`, so `min(slots, profile.size())` - identical to the old
line.  (c) A profile larger than the pair count (reachable only via duplicate pairs or an inflated header `want`:
`read_expert_profile` checks the shape matches the model and each pair is in range - `expert_cache.cpp:108`,
`:134` - but not uniqueness, and `n_ranked <= want` at `:117` without bounding `want` by `n_layers*n_expert`):
the new cap is `n_layers*n_expert`, STRICTER than the old `profile.size()` - a defensive tightening, the case the
test names "a profile past the pair count (malformed) is still bounded by the pairs".  The only intended
behaviour change is (d) no profile + `slots > n_layers*n_expert`: now capped (the #9449 fix).  The printed
sizing line (`:8413`) reports `o.expert_cache`, so it reflects the capped value consistently.

**Fleet no-op (the report's claim, consistent).**  CHANGELOG/REPORT state T4 / P40 / RX 9070 XT / Mac all size
the auto cache under the cap today (Qwen4 40x256 = 10,240; Flash-Next 48x512 = 24,576), so on this fleet the
change is headroom for large-VRAM cards, not a behaviour change.  I could not measure card VRAM here (no GPU),
but the algebraic result above plus the caps being far above small-card sizing makes the claim plausible; and
even where the cap does bind it is correct (it caps at the true pair count, so the surplus slots are the phantom
slots #9449 removes).

**Locks / threads / stdout.**  None introduced.  The change is pure arithmetic evaluated once during single-
threaded start-up sizing; no lock is taken, no thread spawned, and no new output is printed (the existing
`:8413` fprintf is unchanged in shape, only its slot number can differ).  No stdout/stderr interleaving concern.

**Generated file.**  `serve/qfn_engine.py` and all of `serve/` are absent from the diff - the "changed only via
source + generator" constraint is moot; nothing under `serve/` moved.  (The standing rule to edit
`engines/qfn/serve/server.py` + run `tools/saguaro/extract_qfn_engine.py` is not owed: this is a C++ engine
change with no Python driver content.)

**No outside-repo paths / secrets.**  `git diff` (excluding the REPORT prose) contains no `/data`, `/tmp`,
`/opt`, `/home` path and no password/secret/token/key string.  The only external reference is the Strata GitHub
URL in the NOTICE credit and commit bodies (a public-repo attribution, not a secret).

**Attribution / plan conformance.**  NOTICE.md carries the #9449 MIT credit (`NOTICE.md:30`, beside the #9295 /
PR 9342 Strata credits, "MIT License, Copyright (c) 2026 Strata contributors"), and commit `0da021b4ca`'s body
names the same credit - the plan's "MIT credit (NOTICE.md + commit body)" is met.  The CHANGELOG line
(`CHANGELOG.md:22-24`) is one bullet under a new `### Saguaro 1.3.7 (unreleased)` section, in user words (the
phantom-slot story and the prefill headroom).  VERSION is `1.3.7-dev`, whose `split("-")[0]` = `1.3.7` matches the
topmost CHANGELOG heading - the version pin `serve/test_update.py::test_version_file_is_the_changelog_s_release`
encodes (`test_update.py:112-119`) holds (verified by hand; the plan names only the cap test, so I did not run
it).  No Co-Authored-By / Claude-Session / Assisted-by lines in any of the three commits.

## Findings (by severity)

### Low / follow-up 1 - the #496 reserve-adaptation path still caps by profile only (pre-existing, latent, out of the plan's scope)

`generate.cpp:8454-8475` (the `if (o.expert_cache < min_slots && ...)` arm) recomputes the slot count as
`s2 = fit.slots; if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());` (`:8458-8459`) -
the profile ceiling, but NOT `n_layers * n_expert`.  So on a starved start the arm can re-open the phantom-slot
hole: for a model whose `n_layers*n_expert` is below the prefill `min_slots` (`:8451-8452`), the new cap at
`:8397` sets `o.expert_cache = n_layers*n_expert < min_slots`, the arm fires, and `s2 = fit.slots` is assigned
uncapped (`:8472`) - past the pair count.  The same mechanism would give a dense model (`n_expert == 0`, cap 0 at
`:8397`, `starved` true at `:8453`) a non-zero cache via `fit.slots`.  This is **pre-existing** (the arm is
unchanged by this diff), **latent** (no fleet model qualifies - Qwen4's 10,240 and Flash-Next's 24,576 sit far
above any `min_slots`, and the arm runs only when the reserve left the tier too few slots), and **outside the
plan's explicit scope** ("one unconditional slots = min(slots, n_layers * n_experts) at :8395" - the auto-sizing
site, which this change does correctly).  REPORT §4 discloses it as a follow-up candidate.  Not a regression
(this diff strictly closes one of the two phantom-slot sites and leaves the other as it was); *suggested
(optional):* fold `cap_auto_cache_slots` (or the `n_layers*n_expert` ceiling) into the `:8458-8459` recompute as
a follow-up if a small-expert-count model ever lands.  Does not block merge.

### Low / nit 2 - `expert_cache_cap_test.cpp` has no trailing newline

The new test file ends `... return EXIT_SUCCESS;\n}` with no final newline (git reports "\ No newline at end of
file"); every sibling in `tests/core/` (residency_report_test.cpp, pcie_model_test.cpp,
expert_profile_save_test.cpp) ends with one.  Cosmetic - it compiles and runs clean, and no gate checks it
(`tools/test_repo_tidy.py` scans for stray agent task files, not newlines).  *Suggested (optional):* add the
trailing newline for consistency.

### Observation 3 - the new test is registered inside the GPU block, so a CPU-only configure does not run it

`engines/qfn/CMakeLists.txt:973-981` registers `expert_cache_cap_test` inside the
`if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)` block that opens at `:595` (confirmed by the if/endif nesting),
beside `residency_report_test` (`:966-972`) and `pcie_model_test` (`:984-990`) - the same host-only-header
pattern (`target_include_directories(... PRIVATE include)`, no link), which the CMake comment and REPORT §2 both
cite.  The consequence is real but conventional: a CPU-only configure registers and runs neither this test nor
its siblings, so the cap's CPU protection only runs in the GPU-enabled gate (sm_75 / gfx1201).  REPORT §5
discloses this and puts the ctest run on the manager's list.  Consistent with the repo's convention, so not a
defect; noted so the manager knows the test is gated.  Does not block merge.

None of the three blocks merge; the change is correct, surgical and well-tested for its stated scope.

## CPU-only tests I ran (the ones the plan names) - all pass

- **expert_cache_cap_test** - built and run standalone with the report's exact command,
  `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include engines/qfn/tests/core/expert_cache_cap_test.cpp`
  (g++ 14.2.0): **rc 0, zero warnings**, prints `expert_cache_cap_test: ok`.  It exercises the change directly -
  the no-profile below/at/over the pair count (the #9449 core), a profile tighter than the pairs and one past
  them, the 100,000-slot grant capped to 10,240, the Qwen4 40x256 and Flash-Next 48x512 shapes, dense
  `n_expert 0` => 0, `n_layers 0` => 0, and a zero / negative grant passing through for the caller's clamp.  A
  regression to the old profile-only cap would fail the "a cache over the pair count is capped" check, so the
  test really pins the new behaviour.
- **tools/check_hip_compat.py** (house venv python, CPU-only, reads sources): **rc 0** - every CUDA / cuBLAS name
  the HIP build compiles has a mapping; the change adds no CUDA names (host-only C++).  Matches REPORT §3.
- **tools/check_non_linux.py** (house venv python, CPU-only, compiles the Metal host sources twice): **rc 0**,
  30 of 31 sources checked, `core/mtp.cpp` skipped for want of a llama.cpp checkout (named, not hidden).  The
  changed header is included by `core/expert_cache.cpp` (in the Metal set) but the new function is platform-
  agnostic inline, so the Linux and non-Linux worlds still define the same `strata::` symbols.  Matches REPORT §3.
- **The version pin** - `serve/test_update.py::test_version_file_is_the_changelog_s_release` was **not run** (the
  plan names only the cap test); its logic (`test_update.py:112-119`) was verified by hand: topmost CHANGELOG
  heading `1.3.7`, VERSION `1.3.7-dev` -> `split("-")[0]` = `1.3.7`, match.
- **tools/hip_syntax_check.py** - **not run**: it drives ROCm's clang over the `.cu` HIP kernel sources and needs
  a ROCm install plus a llama.cpp checkout, neither on this box.  The change is host-only C++ (generate.cpp,
  expert_cache.hpp), not a `.cu` kernel; check_hip_compat covers the CUDA/HIP name surface and the header
  compiles clean under g++ via the test.  Matches REPORT §3.

## GPU tests left to the manager (NOT run here - no GPU on this host)

Per REPORT §5, on the sm_75 (T4) / gfx1201 (RX 9070 XT) / P40 build, in a GPU-enabled configure:

1. `expert_cache_cap_test` via ctest - the registration sits inside the CUDA/HIP block's `tests/core` host-only
   section (`CMakeLists.txt:973-981`), so a CPU-only configure does not register it; the GPU build + ctest run
   confirm the target compiles and passes there.
2. The qfn CPU suite and the serve suite, for regression (the change is one cap + one new test; nothing else
   moves - no card behaviour is expected to change, slots being a cache-capacity knob and the tokens not moving).
3. `check_hip_compat` / `check_non_linux` re-run on the merge host (both green here).
4. No card A/B is owed for correctness: on today's fleet the cap does not bind (REPORT §1), so a large-VRAM card
   (5090-class) is the only place the headroom shows, and that is the upstream measurement, not a fleet card.

## Run-rule compliance

Read-only review: no code edited, nothing committed except this `REVIEW-RESULT.md` (force-added past the shared
`info/exclude` that names `REVIEW-*.md`, the house way cf. the coder's REPORT and the prior REVIEW-RESULT
commits).  Relative paths only; no `cd ..`; no `git stash`; no `pkill`/`pgrep`.  No GPU run (no CUDA/HIP test
binary, no engine, no `nvidia-smi`).  Nothing outside the worktree read, listed or written; temp files and build
output under the gitignored `scratch/` (`scratch/review_cap_test`, `scratch/review_cap_build.log`,
`scratch/review_hip_compat.log`, `scratch/review_non_linux.log`).  Test modules run one at a time, only those
the plan names.  No sub-agents; no questions asked.