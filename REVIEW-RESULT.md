# REVIEW-RESULT-gh8-glm-elastic-grow - code review of 39e2655b4f..HEAD (2cd4542a86 fix+test, e109eb862f CHANGELOG, 5947e8d22a report)

MERGE-WITH-NITS

Range reviewed: `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` - 6 files: `src/core/glm_memory.hpp`, `include/maya/core/glm_model.hpp`, `src/core/glm_multi.cu`, `tests/glm_memory_test.cpp`, `CHANGELOG.md`, `REPORT-gh8-glm-elastic-grow.md`. Read-only review; nothing edited; the only write is this file. No GPU touched (no CUDA/HIP binary, no engine, no nvidia-smi; the one build/run was the CPU-only test below).

## The change, as reviewed

The fix matches the plan and the report's §3: `glmfast::el_pool_short` (src/core/glm_memory.hpp:450-452) is the pure budget rule; `Glm5Model::el_grow_room` (src/core/glm_multi.cu:558-562) is the one helper both grow paths call - `seq_reserve_all` at src/core/glm_multi.cu:640 (the same bytes it asked `pool_give` for before, condition and amount verified equivalent to the removed `m->el_backed_ + more > m->el_budget_ && !m->pool_give(...)`), and `seq_grow`'s per-granule refusal at src/core/glm_multi.cu:887, which now borrows instead of erroring. `pool_give` has exactly one caller (the helper; grepped), its give amounts, logging (src/core/glm_multi.cu:547-548) and locking unchanged. The header declaration is at include/maya/core/glm_model.hpp:1008-1011. CHANGELOG: one bullet under the first 1.3.6 section (CHANGELOG.md:25), issue #8 credited in the title.

## Checklist (the brief's items)

- Correctness: no bug found. After a successful `pool_give(short)`, `el_budget_` has grown by at least `short` (the give loop ends only when `got >= bytes`, src/core/glm_multi.cu:544-545), so the granule backed right after fits - the check-then-back order in `seq_grow` (src/core/glm_multi.cu:883-897) is sound. `el_pool_short` cannot underflow (the 0 guard, src/core/glm_memory.hpp:451). The non-VMM build owes no stub: `el_grow_room` is defined and called only under `GLM_VMM_HERE` (src/core/glm_multi.cu:399-652 block; the `#else` at :652 defines neither caller's body that reaches it). The load-time ring-floor grow (src/core/glm_model.cu:3951) runs before the pool exists (allocated at src/core/glm_fast_path.cu:1983) but passes through `el_grow_room` untouched whenever the budget covers, as before.
- Feature OFF unchanged: elastic OFF - byte-identical (`seq_grow` early-returns on empty `el_`, src/core/glm_multi.cu:860; `seq_reserve_all` skips). Non-VMM build - byte-identical paths (early returns at src/core/glm_multi.cu:855-857; `seq_reserve_all` delegates, :666). Pool OFF (`SAGUARO_GLM_ELASTIC_POOL=0`) - see NIT-2: the ceiling refusal's text changes, outcome identical.
- Locks / threads: no nested acquire of a non-reentrant lock. The new order is `el_mu_` -> `F->mu` (seq_grow holds `el_mu_` at src/core/glm_multi.cu:865 -> `el_grow_room` -> `pool_give` -> `lend_slots` -> `F->mu` at src/core/glm_prefill.cu:1923). The reverse order does not exist: `el_mu_` is taken by `seq_activate`/`seq_grow`/`seq_release` alone (src/core/glm_multi.cu:810/:865/:1041), and none of the three is called from any `F->mu` scope (all call sites checked: src/core/glm_prefill.cu:2198/:4597, src/core/glm_fast_path.cu:8081/:8451/:10475/:10796, src/core/glm_model.cu:3951, src/program/generate.cpp:3896/:3911/:3940; `fast_boundary`'s body, src/core/glm_fast_path.cu:6785-7741, contains no `seq_*` call and no `el_mu_`). `lend_slots`' busy-wait on `F->processed`/`F->expected` (via `fast_boundary`) is fed by writers that need no `el_mu_` (src/core/glm_fast_path.cu:5846/:5862/:5960/:6308/:7968), so no deadlock. The unlocked `el_backed_`/`el_budget_` reads/writes are as shipped (disclosed, REPORT:130-136).
- stdout/stderr interleaving: no new log line; the hand-over line (src/core/glm_multi.cu:547-548) is one `fprintf` per give - atomic per call - now reachable from the decode and Reader threads as well as the scheduler; cross-line interleaving is the pre-existing pattern.
- Generated file: `serve/qfn_engine.py` not in the diff; the rule is not engaged.
- Tests exercising the change: the plan's "unit/CPU test of the budget rule if one exists" - none existed; the new `check_el_pool_short` (tests/glm_memory_test.cpp:178-200, called from main :293) tests `el_pool_short`, the rule's whole arithmetic. I re-ran it CPU-only: `g++ -std=c++20 -Wall -Wextra -I include tests/glm_memory_test.cpp` (the CMake shape, CMakeLists.txt:1956-1958), rc 0, "GLM memory policy checks passed (CPU only)". The `el_grow_room`/`seq_grow`/`seq_reserve_all` wiring itself is CUDA/HIP-VMM-only and untested on CPU - disclosed (REPORT:146-151).
- Paths / secrets: the diff names no path outside the repo and no credential. Commits: three, named paths only, no Co-Authored-By / Claude-Session / Assisted-by lines (checked the full messages); the report was force-added past the shared `info/exclude`'s `REPORT-*.md`, which I confirmed names it - the house way.

## Findings

NIT-1 - REPORT:116-118 cites "glm_prefill.cu:6861-6866" for `fast_boundary`'s sync of the read's stream; glm_prefill.cu is 5349 lines. The cited code is glm_fast_path.cu:6861-6866 (the `pf_bg`-gated `cudaStreamSynchronize(F->pf_cs)` inside `fast_boundary`). Substance correct, file name wrong.

NIT-2 - the pool-OFF ceiling path is not byte-identical: with `SAGUARO_GLM_ELASTIC_POOL=0` a grow at the ceiling now ends with pool_give's "glm elastic: the contexts' budget is used up (no elastic expert pool)" (src/core/glm_multi.cu:504) where it ended with "glm elastic: CUDA%d context budget (%d MB) is used up" (the removed src/core/glm_multi.cu:872-875 at base). Same outcome (the request fails), and the new text is the more accurate one; disclosed (REPORT:96-101, :106-108, §6.3) and a by-product of the plan's own one-helper instruction. The load-time ring-floor grow (src/core/glm_model.cu:3951) surfaces the new text in the (unreachable in practice) floor-exceeds-budget case, also disclosed.

INFO-1 - `seq_activate` still refuses a new conversation's fixed part at the budget without borrowing (src/core/glm_multi.cu:812-814). The plan asked only for `seq_grow`, and the issue's failure was a read-time grow, so the issue is fixed; but on a card whose budget is fully lent, a second conversation's first token can still end "has no room for another conversation's state". Not mentioned in the report; worth the manager's awareness, not this plan's scope.

INFO-2 - `seq_can_grow` keeps the raw budget check (src/core/glm_multi.cu:999) and so now under-reports what `seq_grow` can back (the pool). Harmless: it only gates the optional wide grow window of `seq_grow_rows`, which falls back to the exact ask (src/core/glm_multi.cu:968-971). Undisclosed in the report.

INFO-3 - REPORT:45-47's "(it only ever grows there, glm_multi.cu:545)" overstates: `pool_take_back` returns slack to the base (src/core/glm_multi.cu:592). The inference (the error naming the base budget proves `pool_give` never ran before the failure) still holds for a read in progress - give-back runs at conversation end / idle, not mid-read - but the parenthetical should say "grows there, returns at give-back".

INFO-4 - the report's nvcc-13.1 compile check of `glm_multi.cu` (REPORT:159-161) could not be independently re-run here (no `nvcc` on PATH in this session; the report's stub survives at scratch/synchk/ggml.h but there is no compiler to run on it). The change is host-only C++ in a `-c` compile; the reading above found nothing that would not compile (the helper uses only `<cstddef>`-scale types already in the file). The sm_61 and HIP builds stay with the manager.

## Left to the manager (GPU) - as the report lists them (REPORT §5), condensed

1. The issue's reproduction on the 2x P40 (Maya-S24 / Maya-L, 131072, setup's own config, no workaround env): the 35-37K prompts complete with the "layer N gives M expert slots ... to the contexts" hand-over logged; `--bench` unchanged.
2. The sm_61 (P40) build with CUDA 12.x.
3. The HIP build with `SAGUARO_GLM_HIP_VMM` and a HIP card run.
4. The two refusals that remain by design: pool OFF at the ceiling, pool at its floor.
5. Give-back after a conversation ends (`pool_take_back`/`idle_trim`) with budgets that grew by borrowing.
6. `SAGUARO_GLM_SEQS>1` background read beside a decode - the lend's retirement window (REPORT §3's last paragraph).
7. The exact-109-MB reproduction from the issue's attached report (REPORT §6.1).

## Verdict

MERGE-WITH-NITS. The fix is correct as far as reading and the CPU test can tell, the OFF paths are unchanged but for the disclosed pool-OFF error text, no lock cycle or stdout hazard is introduced, the generated-file rule is not engaged, and the report's compliance claims check out (commits, no attribution lines, worktree-only, no GPU). The nits are report-citation and wording matters (NIT-1) plus one disclosed behaviour-text change (NIT-2); nothing blocks the merge. The card runs above are the manager's.