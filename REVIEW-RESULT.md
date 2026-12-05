# REVIEW-RESULT — k4b: GLM HIP expert-pool grant = each grow's own span in ≤32-granule chunks

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff 903ab2c9e66991c848ec4ab065b48bd48fb16c8b..HEAD` (commits `c85064220` the branch merge of
k4's `39412f6f4`, `fdd06d940` the grant fix, `9790e636f` the report) against
PLAN-k4b-glm-hip-58-granules.md and REPORT-k4b-glm-hip-58-granules.md (plus the merged-in
REPORT-k4-glm-hip-start.md). No code edited. Files in the diff: `src/core/glm_memory.hpp`,
`src/core/glm_multi.cu`, `tests/glm_memory_test.cpp`, and the two reports.

The fix is sound and well-scoped: the grant planning is pure arithmetic in the header (checked without a
card, the house reason `glm_hip_alloc_step` lives there), the HIP `vmm_back` issues one `hipMemSetAccess`
per ≤32-granule chunk over the grow's own newly mapped span, the G16 prefix-first form and its form
learning are removed with the wall, `from_base` is taken-and-not-used exactly as the CUDA branch already
does, and the CUDA branch is untouched. The plan's two candidates ("grant each grow its own new span" /
"the prefix in chunks of ≤32") are one shape here, and the per-grow span is the shape this card has proven
(three siblings verified below). The one substantive finding is a report-accuracy one: §2's last bullet
misstates the load order, and the corrected order puts the report's stated wall hypothesis in tension with
the card batch's own evidence (M1). The code is correct under either reading of the wall, so this does not
block the merge — but the report should be corrected before the manager interprets the 10-clean-starts
batch.

## What I ran (CPU only — no GPU, no engine, no nvidia-smi, nothing outside the worktree)

- **The plan's named test, rebuilt and run**: `glm_memory_test` with the CI line verbatim
  (`.github/workflows/tests.yml:54-55`: `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude
  tests/glm_memory_test.cpp`, binary under `scratch/`): "GLM memory policy checks passed (CPU only)",
  rc 0, no warnings. Asserts are live despite `-DNDEBUG` (`tests/glm_memory_test.cpp:4` `#undef NDEBUG`
  before `<cassert>`), and the success print is main's last statement (`tests/glm_memory_test.cpp:570`),
  so the new `check_vmm_grant_plan` (`tests/glm_memory_test.cpp:226-292`, wired at `:342`) ran and passed.
  The CMake target exists (`CMakeLists.txt:1783-1785`).
- **HIP-block syntax check, re-run independently**: lines 156-345 of `src/core/glm_multi.cu` (the
  `MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM` block body, extracted verbatim to `scratch/review_hip_block.inc`)
  compiled `-fsyntax-only -Wall -Wextra -Werror -DMAYA_USE_HIP -DSAGUARO_GLM_HIP_VMM` against the minimal
  stub `scratch/stub/hip/hip_runtime.h` (the coder's stub, reviewed: it declares only the block's names):
  rc 0, no warnings. This sees a C++/type error in the edited block, not a ROCm build — the real gfx1201
  compile stays the manager's (below).
- **`tools/check_hip_compat.py` / `tools/check_pre75.py`: not re-run** — the brief limits runs to the
  plan's named test modules (the plan names the one CPU unit test, above). I read both tools' docstrings:
  they are static source readers, no GPU. The diff adds no CUDA runtime names and no sm_70+ intrinsics
  (the change is host-side arithmetic + comments), so the report §4's rc-0 claims are credible.
- **Feature OFF unchanged (byte-identical paths)**: every code hunk in `src/core/glm_multi.cu` is inside
  the `#if defined(MAYA_USE_HIP) && defined(SAGUARO_GLM_HIP_VMM)` block (`glm_multi.cu:155-346`); I
  audited all nine diff hunks — the three outside the block (file header `:33-43`, `Grow::prefix`
  `:357-358`, `ElPool::grow`'s `from_base` comment `:421-423`, `el_create`'s region comment `:771-773`)
  are comment-only, and `const bool from_base = y.off == 0;` / `bool prefix = false;` are unchanged code
  lines. The CUDA branch (`glm_multi.cu:116-141`) is byte-identical to the base `903ab2c9e` (its
  `(void) from_base` at `:120` predates the diff — verified at the base). A HIP build without
  `SAGUARO_GLM_HIP_VMM` keeps the empty `Elastic` (`glm_multi.cu:373-375`) and `el_create`'s naming error
  (`:732-738`). The `glm_memory.hpp` additions (`:433`, `:436-439`, `:447-455`) are inert pure additions
  (no existing symbol touched); the test additions are a new function plus one `main` line.
- **Locks / threads / stdout**: no locks added or held across the new code; the grant loop
  (`glm_multi.cu:283-290`) takes none and prints nothing. The diff REMOVES the only shared mutable state
  in the path — the `static std::atomic<int> g_form` form learning and the `static std::atomic<bool> said`
  one-shot (old `glm_multi.cu` grant block) — so the grant path is now stateless; an improvement, not a
  regression. k4's `SAGUARO_GLM_VMM_DEBUG` reservation line (`glm_multi.cu:218-220`) and `ElPool::grow`'s
  refusal line (`:429`) are unchanged; the removed "took the %s grant" one-shot was the learning's own
  diagnostic. No new threads. Caller lock scopes (`seq_activate`/`seq_grow` under `el_mu_`,
  `glm_multi.cu:804`, `:859`) are untouched.
- **Generated file**: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and the whole of `serve/` +
  `engines/` are absent from the diff (`git diff --name-only`: the five files above, nothing else) — no
  re-extract owed; the report's §5 claim holds.
- **No paths outside the repo, no secrets**: the code diff contains only in-repo relative references
  (`src/hy4/...`, `src/ik2/...`, `engines/qfn/...`) in comments. The only absolute-path strings in the
  diff are in the merged k4 report's prose (REPORT-k4-glm-hip-start.md:120-122, describing mortar's
  workflow rules — documentation, not code). No credentials of any kind.
- **Tests really exercise the change**: `check_vmm_grant_plan` calls the very function `vmm_back` now
  calls (`glm_multi.cu:283`): the pool's one-granule grow is one grant at its own offset
  (`tests/glm_memory_test.cpp:232-235`), the cap boundaries 31/32/33 (`:238-244`), the wall's 58 as
  32+26 (`:247-248`), a 3202-granule fixed part as 101 chunks with the coverage invariant (`:253-260`), a
  mid-reservation grow starting at its own `off` never the base (`:265-269`), the `chunk_granules`
  parameter 1/0→default/16 (`:272-274`), the empty grow and no-granule (`:276-278`), and a coverage sweep
  over granules {4 KiB, 2 MiB, 3 MiB} × sizes 1..200 × offsets (`:281-291`). What no CPU test can do is
  the `vmm_back` wiring itself (the `hipMemSetAccess` per chunk, the refusal naming, the rollback) — that
  needs the card; the report is honest about it (§4: stub syntax check only; §5: the proof is the
  manager's).
- **The merge `c85064220` is clean**: the dev side never touched these files since the merge base
  `542e56794` (empty `git diff 542e56794..903ab2c9e` for all three), and the merge result is
  byte-identical to k4's tip `8d5465e21` for `src/core/glm_multi.cu` — k4's `39412f6f4` (the post-fill
  `hipDeviceSynchronize` guard, `glm_multi.cu:309-323`, and the reservation diagnostic) came in whole,
  nothing lost or double-resolved.
- **The report's sibling citations all check out**: ik2's `map_units` — one `hipMemSetAccess` over the
  freshly mapped span, handle released at the map (`src/ik2/ik2_vmm.hpp:501-544`); QFN's `set_access` /
  `commit_run` — one grant over the run, handles kept (`engines/qfn/src/core/vmm.cpp:397-415`); hy4's G16
  prefix-first grant with the per-process form learning (`src/hy4/hy4_model.cu:4525-4609`) and the O(log)
  doubling grow that kept hy4's prefixes shallow (`src/hy4/hy4_elastic.hpp:118` `el::vram_backed`); and
  GLM's own CUDA branch, which has always granted each grow's own span (`glm_multi.cu:116-141`). The
  report's wall arithmetic also checks: `0x7200000` = 57 × 2 MiB, and under the old prefix form granule
  57's grant was `hipMemSetAccess(base, 58 × gran)` — 58 mappings, the recorded wall (REPORT-k4b:15-17,
  PLAN-k4b:4-6).
- **No attribution lines** on any of the three commits (grepped the full log body for
  Co-Authored-By/Claude/Assisted-by: none). Each commit stages only its own files.

## Findings (by severity)

### M1 (MEDIUM — report accuracy, not a code defect): §2's last bullet misstates the load order, and the corrected order puts the stated wall hypothesis in tension with the card batch's own evidence

REPORT-k4b-glm-hip-58-granules.md:55-61 claims the fixed part's ~1500-granule single grow "has not run
yet at the load (the fixed part is backed at conversation admission, `glm_model.cu:3918`, with
`back_fixed=false` at the load, `glm_multi.cu:1220`), which is why the pool hangs first". The code says
otherwise:

- `glm_model.cu:3918-3919` — both `el_create` calls in `load_pack` back the fixed part at the load:
  `:3918` passes `true` explicitly, `:3919` takes the declaration's default `back_fixed = true`
  (`include/maya/core/glm_model.hpp:964`). This is inside `load_pack` (`glm_model.cu:3258`), which calls
  `fast_setup` at its tail (`glm_model.cu:4186`) — the call that reaches `el_pool_alloc`
  (`glm_fast_path.cu:1937`).
- The pool is only allocated when the elastic state exists: `glm_fast_path.cu:1931` guards on
  `!el_.empty()`, and `el_` is only pushed after `el_create`'s `back_fixed` back succeeded
  (`glm_multi.cu:758-764` returns false on a failed back, before the `el_.push_back` at `:790`). So every
  start that reached the pool's grow — all of the 12-05 batch's starts — had ALREADY backed the first
  sequence's fixed part at the load: ~1500 granules mapped, ONE `hipMemSetAccess` over ~1500 mappings
  (old form, `from_base`/`off == 0` → the prefix branch), ONE ~2.5-3 GB `hipMemset`, one sync — all
  successful, all before the pool reservation line was ever printed.
- The `back_fixed=false` call the report means is `seq_alloc_arenas` (`glm_multi.cu:1201` at HEAD,
  `:1220` in the merge state), which creates sequences 1..n-1; THOSE are backed at conversation admission
  (`seq_activate`, `glm_multi.cu:813`). Sequence 0 is not.

The consequence matters for the diagnosis, not for the code: the fixed part's single ~1500-mapping grant
SUCCEEDED at the load, while the pool's 58-mapping prefix grant FAILED at granule 57. That contradicts the
report's stated hypothesis — "ONE whole-prefix `hipMemSetAccess` over many mappings is not applied past
some count on this ROCm" (REPORT-k4b:22-24), where the count reads as the per-call mapping count (~57-58)
— because ~1500 > 58 and the bigger grant passed. The reading that fits ALL the evidence is that the wall
tracks repeated/re-granted `hipMemSetAccess` calls on a reservation, not the per-call count: the prefix
form re-grants the whole prefix on every grow (granule 57's grant is the 58th overlapping call on the pool
reservation — 1711 cumulative grant operations over 58 mappings), while the fixed part (one call, no
re-grant), hy4 (few calls, shallow prefix — REPORT-k4b:41-45), ik2 and QFN (no re-grant) all pass on this
card.

The fix is correct under either reading — the per-grow span grants each mapping exactly once (no
re-granting) and the ≤32 cap bounds any single call — so nothing in `fdd06d940` needs to change, and the
plan's experiment is the plan's experiment. But three report passages should be corrected before the
manager reads the next batch: §2's bullet 4 (REPORT-k4b:55-61, the load-order claim above); §6.1
(REPORT-k4b:157-161, "Is the wall the per-call mapping count?" — the load-time evidence already answers
it: no, a ~1500-mapping call passed at the load; the batch would confirm "grants without re-granting
work", not "grants ≤32 mappings work"); and §6.2 (REPORT-k4b:162-164, "The wall is at ~57-58 mappings;
the cap is 32" — under the re-grant reading the cap is not the load-bearing bound, the no-re-grant shape
is; the cap is harmless defense either way).

### L1 (LOW — latent, unreachable): the planner's "whole granule" chunks are a caller precondition, not an enforced invariant

`glm_vmm_grant_plan`'s comment says each range "is a whole number of granules"
(`glm_memory.hpp:441-446`), but the function neither enforces nor rounds it: with `bytes % gran != 0` the
last chunk is `bytes % gran` — sub-granule (`glm_memory.hpp:452-453`). Unreachable from `vmm_back`: every
caller passes a granule multiple — `ElPool::grow` passes `gran` (`glm_multi.cu:427`), `el_create` /
`seq_activate` pass `fixed`, which `el_layout_impl` granule-aligns via `up()` (`glm_multi.cu:677-678`,
`:710-711`, called at `:758` / `:813`), and `seq_grow` passes `e.gran` (`glm_multi.cu:883`) — and the
test sweep only uses `n * gran` sizes (`tests/glm_memory_test.cpp:281-291`). Suggest the comment states
the input precondition ("`bytes` a granule multiple, as every caller passes") so a future caller does not
assume the rounding.

### L2 (LOW — informational, unreachable): two latent planner edges

`glm_memory.hpp:447-455`: (a) `per = chunk_granules * gran` (`:451`) overflows `size_t` for an absurd
`chunk_granules` (e.g. 2^62 with a 2 MiB granule wraps `per` to 0 → the loop at `:452` never advances).
Unreachable: production always takes the default 32 (`glm_multi.cu:283` calls the three-argument form),
the tests pass 1/0/16. (b) `gran == 0` with `bytes > 0` plans nothing (`:450`), so `vmm_back` would map
without granting — the old code granted the span form in that case. Also unreachable: both callers reject
`gran == 0` before the owning object exists (`el_pool_alloc` `glm_multi.cu:458-459`, `el_create`
`glm_multi.cu:740-744`). Noted for completeness; no action needed.

### N1 (NIT): the report's `glm_multi.cu` line citations drift across file states

REPORT-k4b:33 cites "`ElPool::grow` (`glm_multi.cu:416`)" — `grow` is at `glm_multi.cu:417` at HEAD
(436 in the merge state, 410 at the base). REPORT-k4b:56 and :60 cite `glm_multi.cu:777` and `:1220`,
which match the MERGE state `c85064220` (HEAD: 758 and 1201). The substance of both citations is right
(see M1 for what they point at); only the line numbers are state-inconsistent. Every other citation I
checked is accurate at HEAD: `glm_memory.hpp:433/436/447`, `glm_multi.cu:267-296/280/120/118-141`,
`tests/glm_memory_test.cpp:226/342`, `CMakeLists.txt:1783`, `src/hy4/hy4_model.cu:4525-4609`,
`src/hy4/hy4_elastic.hpp:118`, `src/ik2/ik2_vmm.hpp:501-544`, `engines/qfn/src/core/vmm.cpp:397-415`,
`glm_model.cu:3918`.

## The manager's GPU items (listed, not run here)

1. **The real gfx1201 HIP build** (RX 9070 XT): the syntax check above is against a stub
   `hip/hip_runtime.h`, not ROCm — the first real compile of the edited block (REPORT-k4b §5.1).
2. **The CUDA GLM build** (`maya` → `saguaro-glm`): confirms the untouched CUDA branch still compiles
   clean; this host has no nvcc (REPORT-k4b §5.1).
3. **The 10-clean-starts proof on mortar** (REPORT-k4b §5.2): each start must get past the pool's
   "reservation of 6404 MiB" line, back the expert pool to completion (no hang at granule ~57-58), admit
   a conversation (which backs the fixed part — now chunked, and which already passed ONCE as a single
   ~1500-mapping grant at the load in the 12-05 batch, per M1), and decode. With `SAGUARO_GLM_VMM_DEBUG=1`
   the reservation lines map any faulting address onto its reservation. Given M1, record for the batch:
   a pass confirms "grants without re-granting work" (the shape the fix ships); it cannot by itself
   confirm the per-call-count reading, which the load-time evidence already argues against.
4. **`tools/check_hip_compat.py` and `tools/check_pre75.py`**: static, CPU-safe, not run here per the
   brief's run limit — the manager can run them any time; the report §4's rc-0 claims are credible on
   inspection (the diff adds no CUDA names, no inline PTX, no void\* arithmetic, no device intrinsics).

## Verified clean (summary)

Correctness of the planner and the grant loop (chunks cover `[off, off + bytes)` exactly and in order,
none over the cap, refusal named at the failed chunk and rolled back — `glm_multi.cu:291-296`); feature-OFF
byte-identity (all code inside the HIP block, CUDA branch and the no-VMM shape unchanged); no new
locks/threads/stdout (the shared `g_form`/`said` state removed); the generated `serve/qfn_engine.py`
untouched (no re-extract owed); the plan's CPU test rebuilt and passing with the CI line; the merge clean
(k4's work whole, dev side untouched since the merge base); the sibling shapes and the wall arithmetic as
the report describes them; no outside paths, no secrets, no attribution lines.