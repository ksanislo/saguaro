# REPORT-card-kv-elastic

PLAN-card-kv-elastic — *card A/B of kv-elastic-vram* (`SAGUARO_KV_ELASTIC_VRAM`, default off) on mangonel's
4× T4: Qwen4 UD-Q4_K_XL at the production config shape, off vs on — decode tok/s at 30K / 100K / 200K filled
contexts, one 100K read, solo + 2 chats, a burst of 4 new conversations (no stall), greedy tokens identical;
verdict: default-on candidate or not, with numbers.

**No GPU was run** — the cards serve other work — so the A/B itself is NOT run here; it is listed for the
manager at the end. What this run did instead: landed the feature on the card branch, built it, and ran the
CPU-only half of its checks, so the A/B has a branch to run against and a known-good build. **The headline
is a blocker the manager must see first: the feature as it stands only *reports* the borrow — it does not
grow the resident window — so the A/B would show no difference until the mechanism half lands.** Details
below.

---

## What changed

The card worktree (`saguaro/q1-card-kv-elastic`) was at dev 1.3.4 (`ec20e9978`) **without** the feature —
`SAGUARO_KV_ELASTIC_VRAM` lives on `saguaro/q1-kv-elastic-vram`. Step 1 merged that branch into the card
branch so the card has the thing it benchmarks. One merge commit, `0d8cd702b`; five files, +563, nothing
deleted:

| File | Change |
|---|---|
| `engines/qfn/include/strata/core/kv_elastic_vram.hpp` | **NEW** (from the feature branch). The pure policy: the resident K/V as the elastic pool's *lowest-priority* borrower — grow/shrink bounds, the longest-active-first order and its greedy split, the rate-limit gate, the `SAGUARO_KV_ELASTIC_VRAM` switch. Header-only, no CUDA/HIP. |
| `engines/qfn/tests/program/kv_elastic_vram_test.cpp` | **NEW** (from the feature branch). The policy's unit tests — 34 checks. |
| `engines/qfn/CMakeLists.txt` | Registers `kv_elastic_vram_test` (header-only, CPU) beside `resident_policy_test`. |
| `engines/qfn/src/program/generate.cpp` | The gated hook in `elastic_idle` (the quiet-card settle): computes the K/V's borrow and logs it, rate-limited. Default off — one branch test, then nothing. Plus the `#include`. |
| `REPORT-kv-elastic-vram.md` | The feature branch's design report (the read, the design, the mechanism spec, the A/B plan), carried in by the merge. |

`serve/qfn_engine.py` / `engines/qfn/serve/server.py` are **untouched** (the feature never touches them), so
**no engine re-extraction is owed** (`git diff --name-only ec20e9978 0d8cd702b` lists no `serve/` path).

### The merge's two conflicts, and how they were resolved

Both sides had added at the same spots; both resolutions keep **both** sides (additive, no logic change):

- `engines/qfn/CMakeLists.txt` — dev added `host_ram_plan_test` (bl30) and the feature added
  `kv_elastic_vram_test`, both between `resident_policy_test` and `vram_policy_test`. Both registrations are
  kept, in that order.
- `engines/qfn/src/program/generate.cpp` — dev added the `vram_giveway.hpp` include (qe4) and the feature
  added the `kv_elastic_vram.hpp` include, at the same spot. Both are kept. The `elastic_idle` hook **body**
  auto-merged and is **byte-identical** to the feature branch's (verified by `diff` of the extracted hook
  block); it sits after the `take_back` line in `elastic_idle`, guarded by `strata::core::kv_elastic::on()`
  (default off), so with the switch off nothing new runs and the resident window stays exactly
  `--kv-resident`.

No file outside the worktree was read, listed or written. No attribution lines.

---

## What the card benchmarks — and the blocker

`SAGUARO_KV_ELASTIC_VRAM` (default off) makes a streamed QSA layer's resident K/V window the
**lowest-priority borrower** of the card's existing elastic slot budget: it grows into the budget's spare on
a quiet settle, longest-active conversation first, and gives it straight back when a borrower ahead asks
(shrink marks cells non-resident, no copy — the pinned host copy is the authority). The decision half is
built and unit-tested (the policy header + the hook above).

**The mechanism half is NOT implemented, and that blocks the A/B.** Growing the window means more resident
*slots*, but `n_slots` is fixed at `qsa_state_init` and the captured graphs bake the residency map's extent,
so a real grow/shrink is a `qsa_state_init` design change (reserve the window's VMM range for the cap, map
the `--kv-resident` start, grow/shrink from the budget with the give-way guard). `REPORT-kv-elastic-vram`
specifies it but deliberately does not write it — it "cannot be written or checked without a card", and
guessing at it off-card would be the worst outcome. The merged hook is the integration point the mechanism
plugs into; **as it stands the hook only logs the borrow the K/V *could* take, it never maps memory or
raises `n_slots`.** Consequence, stated plainly for the manager:

> **An A/B today — switch off vs on — would show no difference**, because "on" does not change the resident
> window's size. The verdict "default-on candidate or not, with numbers" cannot be produced until the
> mechanism (the window's VMM backing) is implemented first. This is the card's headline open question.

---

## Tests run and their results

Run CPU-only (plus one CUDA *compile*, no run), one at a time, in fresh dirs under `scratch/` (gitignored),
at `nice -n 19`. Toolchain on this box: cmake 3.31.6, g++ (Debian) 14.2.0, CUDA 13.1.115 (nvcc), 40 cores.

| check | command | result |
|---|---|---|
| direct compile of the policy test | `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include kv_elastic_vram_test.cpp` | clean (exit 0, no warnings) |
| direct run | `./kv_elastic_vram_test` | **`kv_elastic_vram_test: 34 checks passed`** (exit 0) |
| CMake configure, CPU-only | `-DSAGUARO_ENABLE_CUDA=OFF -DSAGUARO_ENABLE_HIP=OFF -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_NATIVE_EXPERTS=OFF` (fresh dir; `NATIVE_EXPERTS=OFF` so configure stays self-contained — no llama.cpp fetch) | success (exit 0) |
| CMake build + ctest of the merged target | `cmake --build --target kv_elastic_vram_test` then `ctest -R "^kv_elastic_vram_test$"` | build exit 0; **1/1 passed** — confirms the CMakeLists conflict resolution produces a working target |
| CMake configure, CUDA | `-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` (T4 = sm_75; fresh dir) | success (exit 0; "Strata: CUDA enabled, arch 75", CUDAToolkit 13.1.115) |
| `generate.cpp.o` compile under CUDA (the touched engine source; **compile only, no run**) | the `strata` target's object rule, host C++ compiler under the CUDA build's flags | clean (exit 0); the **single** warning is `unused variable 'w'` at `generate.cpp:17577` — **pre-existing** dev batch-timing code (the `bt_windows` line, dev `:17535`, shifted to `:17577` by the hook's +42), ~1,600 lines from the hook (~15946–15986) and unrelated to kv_elastic; the same line the feature report recorded at `:17068` on the feature branch |

The plan names no C++ test module by name, so the module run was the one this feature adds
(`kv_elastic_vram_test`) — the same module the feature's own off-card run used. No existing test was
modified. No GPU binary was run; the only CUDA step is a compile. The 34 checks cover `grow_target` (10),
`shrink_target` (6), `order` (4), `distribute` (6), the grow/shrink round-trip (2) and `log_due` (6).

**Not run here:** `tools/hip_syntax_check.py` needs a ROCm install (absent on this box). The policy header
is vendor-neutral C++; the hook uses only the standard library + existing engine APIs already present in
`generate.cpp`, and `generate.cpp` was compile-checked under CUDA. The HIP syntax check is left for a box
with ROCm (listed below).

---

## The card A/B — NOT run here, listed for the manager

**Prerequisite (blocking):** implement the mechanism half first — `REPORT-kv-elastic-vram`'s spec (the
window's VMM backing in `qsa_state_init`: reserve the cap's range, map the `--kv-resident` start, grow from
the slot budget on a quiet settle, shrink by unmapping + marking non-resident, every give/take crossing
`slot_give_guard`). Until then the switch only reports and the A/B below would show no difference.

Then, on mangonel's 4× T4, Qwen4 UD-Q4_K_XL at the production config shape (copy
`/opt/llm/saguaro/configs/Qwen4-35B-A3B-UD-Q4_K_XL.json` via `sm.mkcfg`), via the card harness
(`.../int-134/card/harness/win3.sh`, or `win4.sh` once harness-flock lands — it CLAIMs `/tmp/gpu-status`,
stops llama-swap, clock-locks, ALWAYS restores; check `/tmp/gpu-status` first, each window ≤ 15 min with
≥ 5 min of production between, stop every server you start). Interleave the arms and rotate order
(`/data/llm/docs/BENCHMARKING.md`). Switch: `SAGUARO_KV_ELASTIC_VRAM` (off by default; `=1` on).

1. **Correctness first ("greedy tokens identical"):** with the feature **on**, re-run a fixed prompt set and
   confirm **the same tokens** as off (the VRAM cells are identical copies of the host copy's). Any
   divergence is a bug, not a tuning result.
2. **Decode tok/s, off vs on**, at **30K / 100K / 200K** contexts, solo. Expect the win to grow with context
   (more cells outside the `--kv-resident` window to stage over PCIe).
3. **One 100K read**, off vs on — the read's blocks are staged from the host copy; a grown window should cut
   the staging misses (watch the `kv_stream` counters, `kv_stream_counters`).
4. **Solo + 2 chats** (the `--batch` shape): the longest-active conversation should hold the most resident
   cells; confirm the order the hook logs matches.
5. **A burst of 4 new conversations is not delayed** (the card plan's "no stall"): admissions (new slots /
   prompt buffers) are the borrowers *ahead* of the K/V — confirm a burst is admitted at the same rate as
   off, and that the K/V gives its borrow back without stalling the request path.
6. **No slowdown at short contexts** (e.g. 2K): a short context fits in `--kv-resident`, so the window should
   not grow and the path should be byte-identical to off.
7. **Give-way safety:** run with `SAGUARO_DEBUG_SLOT_GUARD=1` and confirm no crossing line (the window is a
   new give-way on the cache).
8. **VRAM accounting:** the `KMEM`/`HMEM` lines and `VramLive` should show the window's growth; confirm the
   card's free VRAM is actually consumed and handed back.

**Verdict:** cannot be given from this run — no GPU here, and (the bigger point) the mechanism is not
implemented, so there is no "on" behaviour to measure yet. Once the mechanism lands, items 1–8 above yield
the default-on verdict with numbers.

---

## Open questions

1. **The mechanism (the blocker).** The window's VMM backing is the `qsa_state_init` design change in
   `REPORT-kv-elastic-vram`'s spec. Until it lands, the feature reports but does not grow, and the card A/B
   has nothing to measure. Should the follow-up implement the full spec, or is a smaller first cut (grow only
   the solo session's window, leave `--batch` slots carved) preferable?
2. **The cap.** `grow_target` clamps to a cap; the design does not say whether the cap is the full
   `--max-context` window or a fraction of the free VRAM. A full-context cap would let one long conversation
   crowd out the others' borrow; a free-VRAM fraction keeps the K/V a borrower, never an owner. The A/B
   (items 2/4) should settle it.
3. **The step size.** `SAGUARO_KV_ELASTIC_VRAM_STEP` defaults to 8192 cells. On a T4 at int8 (~1 KB/cell per
   layer) that is a small borrow per settle; the manager may want it larger to cut the number of map/unmap
   rounds.
4. **Interaction with `--kv-grow` (mode 0).** This feature is the mode-1 (streamed) window; `--kv-grow` is
   the mode-0 (whole-K/V-in-VRAM) pool. They should not meet (a state is one or the other), but the A/B
   should confirm a mode-0 run is unaffected.
5. **HIP.** The policy and hook are vendor-neutral, but the mechanism's VMM calls (`vmm_chunk_new`,
   `VmmRange::map_range`) have a HIP path that only a ROCm box can syntax-check.

---

## GPU / card checks for the manager

- The step-A/B batch above (correctness "same tokens", decode tok/s at 30K/100K/200K, the 100K read, solo +
  2 chats, a burst of 4 with no stall, short-context no-slowdown, `SAGUARO_DEBUG_SLOT_GUARD=1`, VRAM
  accounting) — **after** the mechanism lands; it would show no difference before then.
- `tools/hip_syntax_check.py` on the touched sources, on a box with ROCm.
- A full CUDA build + `ctest` in a fresh dir (this run compiled `generate.cpp.o` and ran the CPU test only).