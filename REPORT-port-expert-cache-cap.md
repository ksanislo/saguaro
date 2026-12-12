# REPORT-port-expert-cache-cap - Strata #9449: cap --expert-cache auto at n_layers * n_experts when no profile is loaded (1.3.7, defensive)

Run of 2026-12-12 on branch `saguaro/q1-port-expert-cache-cap` at base `5e3df4a14f` (Saguaro 1.3.6, = saguaro/q1-rel-136),
per `PLAN-port-expert-cache-cap.md` and the task's standing rules.  The port is Strata #9449; two named-path commits
carry it (`0da021b4ca` the cap + test + NOTICE credit, `3a568d673d` the 1.3.7 line + VERSION), and this report is a
third (force-added past the shared info/exclude that names REPORT-*.md, the house way cf. 3ed8498dad).  No GPU touched
(no CUDA/HIP binaries, no engine, no nvidia-smi), no sub-agents, no questions; working data under `scratch/`
(gitignored); the PLAN stays uncommitted per the plan.

## 1. What changed and why

`engines/qfn/src/program/generate.cpp`'s `--expert-cache auto` branch sized the cache from the card's free VRAM and
capped the slot count **only when an expert profile loaded** (`if (!profile.empty()) slots = std::min(slots,
profile.size())`).  The no-profile path - native packs, any new model - therefore ran uncapped: a card with enough
free VRAM was handed one slot per (layer, expert) pair and then some, the surplus **phantom slots** - VRAM sized,
counted free, claimed by no expert.  Strata's 5090: the cache fell 23.67 -> 16.88 GiB (+6.8 GiB free) and prefill
gained +16.7-26.8% from the headroom.

The cap is now **unconditional**: a new pure inline `cap_auto_cache_slots` in
`engines/qfn/include/strata/core/expert_cache.hpp` returns the free-VRAM grant capped at `n_layers * n_expert` (one
slot per layer-expert pair), folded with a loaded profile's pair count as the tighter ceiling (#831's shape - the
profile is the ceiling on a native pack).  `generate.cpp`'s auto branch now calls it.  The per-layer caps
(`if (q > g.n_expert) q = g.n_expert;`), Metal's `kMetalAutoCacheSlots`, and the explicit-size warning's #831
profile-as-cap shape are untouched.

The arithmetic lives in a host-only header (the `residency_report.hpp` pattern) so a CPU test pins it; slots are a
cache-capacity knob, no token changes (exactness: none).

**Fleet.**  Today's cards do not trigger the condition - T4 / P40 / RX 9070 XT / Mac all size the auto cache under
the cap (Qwen4's is 40 x 256 = 10,240 slots, Flash-Next's 48 x 512 = 24,576) - so this is headroom for large-VRAM
cards or small quants, a defensive one-liner, not a live bug here.

## 2. Files

- `engines/qfn/include/strata/core/expert_cache.hpp` - `+ <algorithm>` and `cap_auto_cache_slots` (the #9449 cap,
  folding #831's profile ceiling), with a `#9449` doc comment.
- `engines/qfn/src/program/generate.cpp` - the auto branch's profile-only cap line replaced by the
  `cap_auto_cache_slots` call (+ a two-line `#9449` comment).
- `engines/qfn/tests/core/expert_cache_cap_test.cpp` - new; the CPU unit test of the sizing arithmetic.
- `engines/qfn/CMakeLists.txt` - `expert_cache_cap_test` registered beside `residency_report_test` in the GPU
  block's `tests/core` host-only section (`target_include_directories(... PRIVATE include)`, no link), the same
  pattern as the other host-only arithmetic tests.
- `NOTICE.md` - the Strata #9449 MIT credit paragraph (beside the #9295 / PR 9342 engine credits).
- `CHANGELOG.md` - the unreleased `### Saguaro 1.3.7 (unreleased)` section's one line, in user words.
- `VERSION` - `1.3.6` -> `1.3.7-dev`.

## 3. Tests and checks run, and their results (CPU only, one at a time)

- **expert_cache_cap_test** - green standalone: `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include` builds with
  no warnings and it prints `expert_cache_cap_test: ok` (rc 0).  It covers below / at / over the pair count, a
  profile tighter than the pairs and a malformed one past them, a 100,000-slot grant capped to 10,240 (the #9449
  shape), the Qwen4 40x256 and Flash-Next 48x512 shapes, dense `n_expert 0` => 0, `n_layers 0` => 0, and a
  zero / negative grant passing through.
- **tools/check_hip_compat.py** - rc 0 (every CUDA / cuBLAS name the HIP build compiles has a mapping; the change
  adds no CUDA names).
- **tools/check_non_linux.py** - rc 0, 30 of 31 Metal host sources checked (the Linux and non-Linux worlds define
  the same `strata::` symbols); `core/mtp.cpp` skipped for want of a llama.cpp checkout, named not hidden.
- **The version pin** - `serve/test_update.py`'s `test_version_file_is_the_changelog_s_release` was **not run** (the
  plan names only the CPU unit test); its logic is replicated in `scratch/check_version_pin.py`: topmost CHANGELOG
  heading `1.3.7`, `VERSION` `1.3.7-dev` -> `split("-")[0]` `1.3.7`, match.
- **tools/hip_syntax_check.py** - not run: it drives ROCm's clang over the `.cu` HIP kernel sources with
  `-fsyntax-only` and needs a ROCm install (`--rocm`, default `/opt/rocm`) plus a llama.cpp checkout; this box has
  neither (only g++ and python3).  The change is host-only C++ (`generate.cpp`, `expert_cache.hpp`), not a `.cu`
  kernel; the edited header compiles clean under g++ (via the test) and check_hip_compat covers the CUDA/HIP name
  surface.

## 4. Open questions and follow-up candidates

- **The #496 reserve-adaptation path still caps by profile only.**  `generate.cpp`'s small-card block
  (`if (o.expert_cache < min_slots && ...)`, the `reserve_fit` arm) recomputes the slot count as
  `s2 = fit.slots; if (!profile.empty()) s2 = std::min(s2, profile.size());` - the profile ceiling, but **not**
  `n_layers * n_expert`.  So on a starved start it could in principle re-open the phantom-slot hole for a model
  whose expert count is below the prefill `min_slots`.  This is outside the plan's scope (the plan scopes the
  unconditional cap to the auto-sizing site) and does not touch the fleet - Qwen4's 10,240 and Flash-Next's 24,576
  sit far above any `min_slots`, and the arm runs only when the reserve left the tier too few slots.  Noted, not
  changed; a follow-up candidate if a small-expert-count model ever lands.
- **Dense model (`n_expert == 0`).**  The cap yields 0 slots; `expert_cache_cap_test` pins that case and the
  engine's existing zero-cache handling (the `starved` flag, the "no VRAM is left for the expert cache" message,
  and the downstream `expert_cache > 0` guards) covers it.

## 5. The manager's list (what this GPU-less box could not run)

- `expert_cache_cap_test` via ctest in a **GPU-enabled** configure - the registration sits inside the
  `if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)` block's `tests/core` host-only section (beside
  `residency_report_test`), so a CPU-only configure does not register it; the sm_75 / gfx1201 build and the ctest
  run confirm the target compiles and passes there.
- The qfn CPU suite and the serve suite, for regression (the change is one cap + one new test; nothing else moves).
- `check_hip_compat` / `check_non_linux` re-run on the merge host (both green here).
- No card behavior is expected to move: slots are a cache-capacity knob and the tokens do not change.

## Boundary

No GPU touched, no sub-agents, no questions; relative paths only, temp files under `./scratch/`; named-path commits
(`0da021b4ca`, `3a568d673d`, this report) and no attribution lines.  The plan left `REPORT-port-expert-cache-cap.md`
uncommitted; the task says to write and commit it - the task wins, so it is committed with `git add -f` past the
shared info/exclude that names `REPORT-*.md` (the house way cf. 3ed8498dad), and `PLAN-port-expert-cache-cap.md`
stays uncommitted per both.