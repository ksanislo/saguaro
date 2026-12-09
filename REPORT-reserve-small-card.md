# REPORT-reserve-small-card - the setup's `--vram-reserve-mib 3072` on a small desktop card left the expert pool 0 slots and serve's verify ended the start; both ends are fixed (setup sizes the reserve from the card; the engine shrinks a starved tier's reserve instead of exiting), CPU-only tests green, GPU runs listed for the manager

Plan: PLAN-reserve-small-card.md (12-09 tester report: RTX 3070 8 GB, desktop + apps on 5.00 GiB, Qwen4 UD-Q4_K_XL 32K).
Base: the plan's `saguaro/release/1.3.5 (v1.3.5-rc5)` - the worktree sat at ec20e9978 (361 commits behind), fast-forwarded
to d4762a34c (v1.3.5-rc5) before the first step, the house precedent (qfn-windows-nits did the same). Branch
`saguaro/q1-reserve-small-card`; commits de37fbc20 (step 1), 9b2156fbf (step 2), 086712b04 (CHANGELOG), this report.

## What changed

### Step 1 - setup: the reserve is sized from the card (de37fbc20, saguaro.py)

Where 3072 comes from: `gpu_reserve_mib()` (saguaro.py:1449, the display rule every writer reads - GLM, ds4, ernie,
mm3, QFN, Qwen4, Ling, the CYBER-FROST migration) returned 3072 wherever the desktop may run on a card (the default
and the unknown case), whatever the card's size. On the tester's 8 GB card with 5 GiB already in use the engine saw
~3.00 GiB free, the 3072 MiB reserve took it all, `--expert-cache auto` gave 0 slots (the report's figures: 264 slots
needed, ~688 MiB short), and serve's verify ended the start (step 2's finding).

The QFN reference for a small card's figure: the engine's own message and docs - `kSmallReserveMib = 300`
(engines/qfn/src/program/generate.cpp, "300 is enough on a small card"; docs/SETTINGS.md's `--vram-reserve-mib` row:
"`auto` lowers it as far as 300 MiB") - and the tester proved 300 by hand ("starts and serves").

- `SMALL_CARD_VRAM_GB = 12.0`, `SMALL_CARD_RESERVE_MIB = 300`, `gpu_small_card(g)` (reports its VRAM and holds
  12 GB or less; a card reporting no VRAM is not small - the unknown case keeps the desktop's room).
- `gpu_reserve_mib`: a new branch after the APU and headless branches - where EVERY card is small, the desktop's
  room scales to 300. The "all" convention mirrors the headless branch (a mixed small+large list keeps 3072; the
  engine-side rescue covers a starved card at runtime). The APU (1024) and headless (512/1024) branches are untouched
  - their figures were measured, and a headless card has no desktop to keep room for.
- `gpu_reserve_why`: the matching reason line ("... these are small cards (12 GB or less): the reserve is the
  engine's own small-card floor, 300 MiB - 3072 would leave its expert pool nothing"); every writer's `ok()` line
  carries it.
- The measured hosts keep their written values (the plan's test requirement, pinned below): T4 16 GB -> 3072,
  RX 9070 XT 16 GB -> 3072, headless P40 24 GB -> 1024 (sm_6x), APU -> 1024, unknown -> 3072, `--vram-reserve-mib`
  given -> wins above the rule. The fit planners that read the rule (`ling_memory`, the Ling `--reserve-gb`) follow
  the card with it.

### Step 2 - engine: a starved tier's reserve shrinks instead of ending the start (9b2156fbf)

Why serve exits (the plan's "read why serve's verify requires the tier first"): with 0 slots the hit hook is off
(`hit_fn = (o.no_pool || o.expert_cache <= 0) ? nullptr : ...`, generate.cpp:8809), so `graph_hits` is false and the
device residency table is never staged (`thits.d_res` stays null); serve's `Verifier::init` (verify.cpp:841) hard-
refuses a null `d_res` - "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)" -
and generate.cpp:11619's `ver.init` failure returns 1. The verify window (speculative decode) runs the hit decision
on the device, so it cannot serve without the tier: the plan's option (b), "run without the VRAM tier", would mean
rebuilding the verify window off the residency table - a decode-path change with token risk. The plan's option (a),
shrink the reserve, keeps the tier, and the engine's own comments carry the same-token guarantee ("the cache size
changes no output bit"). Chosen: (a).

- `engines/qfn/include/strata/core/vram_policy.hpp`: the pure rule, `reserve_fit()` (+ `ReserveFit`) - the #496
  block's arithmetic verbatim (the largest reserve in MiB that still leaves `min_slots`, never above the one in hand,
  floored at `floor_mib`; `{-1, -1}` when even the floor leaves no working cache). Header-only, no GPU - the home of
  the card's reserve policy next to `hip_auto_reserve_mib`.
- `engines/qfn/src/program/generate.cpp` (#496 block, ~7931): the condition gains `starved` -
  `o.expert_cache < min_slots && (starved || !o.vram_reserve_given) && o.vram_reserve_mib > kSmallReserveMib` - so a
  reserve GIVEN on the command line is kept as before EXCEPT when it leaves the tier no slot at all, which would end
  the start. The inline fit is replaced by `reserve_fit` (same numbers, same order: profile cap, `reserve_adapted`,
  the cache open machinery unchanged). The given-reserve arm says so in one line naming `--vram-reserve-mib` and the
  number that fits: "expert cache auto: --vram-reserve-mib 3072 leaves no slot for the expert cache on this card (a
  working cache needs 264): --vram-reserve-mib 2370 instead -> 264 slots". The default-reserve arm's condition and
  line are unchanged. A card too full for a working cache even at the floor still stops with the existing
  "no VRAM is left for the expert cache" line (its tip already names a smaller `--vram-reserve-mib`); `reserve_fit`
  returns -1 there and nothing moves. The ROCm/WDDM floors above the block are untouched - their own comments already
  promise the #496 line may lower a floored reserve on a too-full card, said, never silently.
- No serve-side change was needed: with the tier back, `Verifier::init` stages as designed and serve starts as
  always. serve/qfn_engine.py and serve/server.py are untouched. (The brief's "edit engines/qfn/serve/server.py and
  run tools/saguaro/extract_qfn_engine.py" is moot in this tree: 3b064de7d deleted the generator and
  engines/qfn/serve - serve/qfn_engine.py:3 says "This file is the source: edit it directly" - and the step-2 change
  is engine C++, not the driver.)

### CHANGELOG (086712b04)

One line under a new "### Saguaro 1.3.6 (unreleased)" header above rc5 (the int-136 branch's header shape): the
setup's small-card reserve and the engine's starved-tier rescue, "the cache's size changes no output bit, so no
answer moves".

## Files

- saguaro.py (step 1: the constants, `gpu_small_card`, the `gpu_reserve_mib` / `gpu_reserve_why` branches)
- engines/qfn/include/strata/core/vram_policy.hpp (step 2: `ReserveFit` / `reserve_fit`)
- engines/qfn/src/program/generate.cpp (step 2: the #496 block's condition, the `reserve_fit` call, the two message arms)
- engines/qfn/tests/program/vram_policy_test.cpp (step 2: 7 new checks; CMake already registers the target)
- tools/test_setup_amd.py, tools/test_setup_qfn.py, tools/test_setup_qwen4.py (step 1: the per-card-size tests)
- CHANGELOG.md (the line)
- scratch/reserve-small-card/ (gitignored): the test binaries, the flipped-check copy, edit_typecheck.cpp

## Tests run and their results (all CPU-only, one at a time, `CUDA_VISIBLE_DEVICES=` empty, `nice -n 19`, the repo venv)

The plan names "setup writer unit tests per card size" and "the engine-side rule as a pure function + CPU test".
The setup-writer set run (the three modules carrying the new per-card-size tests, then the other writer modules the
shared `gpu_reserve_mib` change touches - fixture-audited first: every one of them uses >= 15 GB cards, APUs, or
patches the rule, so none has an all-sub-12 GB fixture reaching it):

- tools.test_setup_amd - 38 OK (37 standing + `test_small_cards_scale_the_desktops_room`: 8/12 GB -> 300, the
  9070 XT's 16 and a T4's 15 -> 3072, mixed -> 3072, headless small -> 512, no-VRAM-fact / None / junk -> not small)
- tools.test_setup_qfn - 218 OK, 1 skip (217 standing + `ReserveRule.test_small_cards_scale_the_reserve`: the QFN
  writer per card size; the measured hosts' writer pins stand - the 9070 XT's 15.9 -> 3072, the T4's 15 -> 3072,
  the headless P40 -> 1024 added, `--vram-reserve-mib` wins)
- tools.test_setup_qwen4 - 108 OK (107 standing + `Setup.test_the_reserve_follows_the_card_size`: the Qwen4 writer -
  the tester's model - 8 GB -> 300, asked-for wins, the default T4 -> 3072, T4+P40 -> 3072, the 11+12 GB RTX pair -> 300)
- tools.test_setup_ds4 - 86 OK; tools.test_setup_mm3 - 37 OK; tools.test_maya_hip - 65 OK; tools.test_maya_prefill -
  8 OK; tools.test_setup_ling - 38 OK; tools.test_maya_quants - 26 OK (the shared rule's other writers, regression)

The engine-side rule (pure function + CPU test):

- vram_policy_test rebuilt from the committed source (`g++ -std=c++20 -Wall -Wextra -Werror -O2`, zero warnings):
  **18 checks passed, rc 0** - 11 standing + 7 new (the tester's shape 3072 -> 2544/264 slots; the floor never
  raised; a reserve under the fit kept; exactly-at 300 and one-under the floor; the draft-head/prompt-buffers
  pricing). A flipped expectation fires (rc 1) - the checks are live.
- generate.cpp's own `-fsyntax-only` was NOT run: it includes `<cuda_runtime.h>` and the CUDA/HIP toolkit lives
  outside the worktree (the HIP compat shim needs `hip/hip_runtime.h`, also outside). The edited block's wiring is
  mirrored verbatim against the real header in scratch/reserve-small-card/edit_typecheck.cpp and compiled
  `-Wall -Wextra -Werror` rc 0, run ok (the house edit_typecheck pattern).
- py_compile clean on saguaro.py and the three test modules.

Not run: the full suites (no shared Python code beyond the one rule changed); the C++ suites needing the CUDA/HIP
toolkit. The modules below were read, not run (their fixtures are >= 15 GB / APUs / patched - unaffected):
test_setup_hy4 (the hy4 writer never reads the rule), test_maya_metal (Metal writes no reserve), test_settings_doc
(no reserve pins), test_ling_fit (ling_fit's own unsupported() logic, not the rule).

## GPU / card tests left to the manager (nothing GPU was run here - no CUDA/HIP binary, no engine, no nvidia-smi)

1. The QFN engine build (CUDA and HIP) over the edited generate.cpp + vram_policy.hpp - the worktree has no toolkit
   (the house line); `vram_policy_test` under ctest in a tests-on tree.
2. The tester's reproduction on the RTX 3070 8 GB desktop: a fresh setup writes `--vram-reserve-mib 300` and serve
   starts and serves (the plan's by-hand figure); the OLD config (3072) on the same card: the engine's one line
   ("--vram-reserve-mib 3072 leaves no slot ... -> N slots"), the start continues, and the answers match the same
   config with 300 by hand (the same-tokens check for the rescue).
3. The measured hosts' written configs unchanged on a live setup re-run (the unit tests pin the rule; a T4 box, the
   RX 9070 XT and a P40 box are the card-level confirmation): 3072 / 3072 / 1024 as today.
4. The rescue's edge shapes on cards if any exist: a given reserve that still starves at the 300 floor (the card too
   full - the existing "no VRAM is left" line, exit 1 as before), and the Windows HIP 16 GB+ shape where the WDDM
   floor (2560) meets a starved given reserve (the #496 line may lower it - the floor block's comment already says
   so; said, never silently).

## Open questions

1. docs/SETTINGS.md:511 still says the AMD setup writes "3072 MiB, 1024 on a Linux APU" (now 300 on small cards
   too), and docs/SETUP.md:371 says "default 700". The plan named only the CHANGELOG line, so the docs were left
   alone - flagged for the manager (a doc-pin check found no test pinning either phrase; test_settings_doc has no
   reserve pins).
2. The threshold: the plan says "scale down on cards <= 8-12 GB"; `gpu_small_card` takes every card reporting
   0 < vram_gb <= 12.0 (GiB as the facts carry it - an 8 GiB card reports ~8, a 12 GB card ~12, the 9070 XT 15.98).
   A 12 GB card (RTX 3060 12 GB / 4070) scales down with the 8 GB ones; say the word if 12 should stay at 3072.
3. Mixed small+large desktop lists keep 3072 (the "all" convention, like the headless branch); the starved small
   card is rescued at runtime, which lowers the one config-wide reserve - the large card's desktop headroom then
   shrinks to the fit (the engine's pre-existing #496 trade-off, the line said). A per-card reserve would need the
   engine to take one (`--vram-reserve-later-mib` is per split stage, not per card) - larger than this plan.
4. The no-profile serve shape (a QFN config without `--expert-profile` - the writer omits it when no profile of the
   model's shape is on the PC) still exits at `Verifier::init` ("needs the profile-filled VRAM expert tier"): the
   residency table is staged only with a profile. Pre-existing, unchanged by this fix, and the message names the
   missing pieces; the rescue covers the reserve-starvation shape only.
5. An all-iGPU list reporting <= 12 GB (gfx1036-class, not `hip_unified_memory`) would now get 300 - unrealistic
   (no model fits such a card's pool, and the real APUs are gfx1151/`integrated`, which the APU branch answers
   first); noted for completeness.

## Hygiene

No GPU of any kind (no CUDA/HIP test binaries, no engine, no nvidia-smi); nothing outside the worktree read,
listed or written (relative paths only; the sanctioned `/opt/llm/saguaro/.venv/bin/python` for the CPU-only tests);
temp files and binaries under scratch/reserve-small-card/ (gitignored); named-path commits, `git add -A` never used;
no Co-Authored-By / Claude-Session / Assisted-by lines; the PLAN left uncommitted per the house rule; this REPORT is
force-added past the shared info/exclude that names REPORT-*.md (the house way). serve/qfn_engine.py untouched (the
brief's generator rule is moot in this tree - 3b064de7d made the file its own source - and the step-2 change is
engine C++). The branch was fast-forwarded from ec20e9978 to the plan's base d4762a34c (v1.3.5-rc5) before step 1.