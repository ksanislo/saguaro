# g6 card batch 8 (manager) - FIX-FIRST

**FIX-FIRST** - the code review passed (MERGE-WITH-NITS, below in git history); the mortar card run did not: see CARD-RESULT-batch8.md (the 1M ceiling shrinks the prompt chunk 1536 -> 1024, so the read takes 16 PCIe passes instead of 11 = 1.46x). Fix that one thing; also take the review's nits if cheap.

# REVIEW-RESULT — G6 GLM elastic-defaults + prefill fix round (review of a065bb515..HEAD: PLAN/REPORT/FIX-REPORT-g6-glm-elastic-default)

MERGE-WITH-NITS

Reviewed `git diff a065bb515ecb74d5805c83ba7de04fb69644c18e..HEAD` (engine flip `b7c1cd03b`, setup/dashboard
`62a8b862b`, docs `eccd10de6`, report `aa6e0b76e`, prior review `0447c530b`, prefill fix `7106bd8cc`, FIX-REPORT
`5be0c6ee4`). No code edited. All seven plan-named test modules run one at a time and pass (below), plus the
plan's HIP syntax gate re-run clean at HEAD.

## What the diff does, and why the two risky things check out

- **The flip** (`src/core/glm_model.cu:1741-1752` split estimate, `:3686-3697` load gate): CUDA unset now means
  ON, explicit 0/false/off/no off; the two gates read the same way, both `#if defined(MAYA_USE_HIP)` branches
  keep HIP exactly at the old opt-in condition, and `elastic()` is derived from `el_` (`include/maya/core/
  glm_model.hpp:934`), so every consumer (`glm_multi.cu:821-831`, `glm_fast_path.cu:5301`, the generate.cpp
  budget) follows the first `el_create` — no second read of the variable anywhere except the two gates.
  `--kv-streaming` still wins (`glm_model.cu:3698-3699`), and a failed `el_create` falls back to the static
  carve cleanly, freeing its reservation first (`glm_multi.cu:472-477`).
- **OFF is unchanged**: explicit `0` on CUDA and any HIP run take exactly the old unset path — no elastic,
  static carve, no extra log. The only new output on the shipped default (`--kv-streaming on`) is one stderr
  line (`glm_model.cu:3698-3699`), and one more on a no-VMM CUDA card (`glm_multi.cu:458-460` then
  `glm_model.cu:3724`) that still loads the identical static state.
- **The FIX-FIRST fix** (`7106bd8cc`): the shrunken buffers are provably safe. `carve_dsa` sizes the score grid
  `T x score_pools` (`src/core/glm_prefill.cu:235-249`) with `score_pools = ceil(end/kpool)` of the read's own
  end (`:1677-1680`), and all three score kernels write only columns `< (p0+tok+1)/kpool`
  (`src/kernels/cuda/glm_batch.cu:564,566,663-664,2375-2378`); `dsa_select` reads only a row's `< n_vis`
  columns (`:673-684`); `max_vis` at the call site is `(pt+tn)/kp` and `prefill_begin` carves once with
  `pos_ + n` (`src/core/glm_prefill.cu:4520`), so every sub-batch is inside the capacity — exactly the bytes
  the old ceiling-sized buffer was touched for, stride-only change, same values. The KV stage is sized
  page-rounded to the read's end (`:1668-1674`) and the only memcpy into it is the page-rounded prefix before
  the chunk (`:2578,2588,2670`), always under it; `kPrefillPricePositions = 32768`
  (`src/core/glm_memory.hpp:230-242`) prices exactly as before at every context ≤ 32768 (price_pools ==
  max_pools, stage clamp is a no-op), so today's configs' layouts are unchanged.
- **The token-path fallback** (`src/core/glm_prefill.cu:4514-4535,4551-4557`): `false` with empty `err` is the
  pre-existing "no prompt path" convention (`prefill_begin` already returned that at `:4457`, and callers act
  on it: `src/program/generate.cpp:4484` tests `!err.empty()`, the Reader path at `:3601-3610` falls through
  to the token read, the in-thread read at `:2215-2229` carries on with `pok == false`); an error there would
  indeed have been the regression. Logging: all new lines are single `fprintf(stderr)` writes; no new stdout
  writes, no new locks, `kv_->pinned_now()` (`src/core/glm_fast_state.hpp:1058`) is the same bookkeeping the
  stat lines already call. No nested lock acquisition anywhere in the diff.
- **Setup/configs**: `CONTEXTS`/`GLM_METAL_CONTEXTS` (`saguaro.py:135-136`) with the metal pick at the one GLM
  call site (`saguaro.py:6052`, `metal` defined `:6039`; other families return earlier at `:6025-6034`);
  `recommended_context`'s 128K Maya-XS entry survives the list grow (`saguaro.py:2040`); the HIP writer's
  `SAGUARO_GLM_ELASTIC=0` sits in the `backend == "hip"` block only (`saguaro.py:4153-4162`) and a user
  `--env` still wins (`:4194`). README's 1M claim backs the menu (README.md:35, 113-138).
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/` untouched — no extractor run needed or faked.
  No absolute paths, no secrets in the diff; `serve/models.py:48` mirror keeps `serve/test_models.py:331`
  passing (it compares against the constant by name) and `context_range`/`test_models.py:346` untouched.

## Tests run (plan-named, one at a time)

`scratch/build-g6-glm2/glm_memory_test` (policy checks OK — binary postdates every source edit),
`granule_arena_test` (46 OK), `env_switch_test` (all cases OK), `glm_split_devices_test` (OK),
`split_groups_test` (ok); `python -m unittest serve.test_server` (186 OK), `serve.test_priority` (80 OK).
`tools/hip_syntax_check.py ... src/core/glm_prefill.cu src/core/glm_model.cu src/core/glm_multi.cu` re-run at
HEAD: **3 of 3 clean for gfx1201**. `scratch/build-g6-glm2.log` ends 479/479 with `saguaro-glm` linked; zero
warning lines name the three touched files. No server, no GPU.

## Findings

**Medium 1 — neither behaviour change has an automated test; the named modules all passed before the flip.**
None of the seven modules references `SAGUARO_GLM_ELASTIC`, `kPrefillPricePositions`, `price_pools` or
`score_pools` (grep over `tests/`): `env_switch_test` (`tests/env_switch_test.cpp`) exercises the untouched
`env_switch` helper only, `glm_memory_test` the policy rows of `glm_memory.hpp` only. The off-reading
(`getenv` + `atoi` at `glm_model.cu:1746-1749` and `:3690-3696`) is hand-inlined instead of the house
`maya::platform::env_switch` (`include/maya/platform/env_switch.hpp`), so it is not even reachable from a CPU
test; and the pricing math (`src/core/glm_memory.hpp:230-242` + the `price_pools`/stage caps at
`glm_prefill.cu:1168-1169,1641-1643`) is host-side and testable without a card. The §5 card gates cover the
behaviour, but the fix round repeated the prior review's "the flip itself has no unit test" without adding one.

**Low 2 — the off-words read: `SAGUARO_GLM_ELASTIC=on`/`yes`/`true` means OFF.** `atoi("on") == 0` at
`glm_model.cu:1747` and `:3696`; consistent with the variable's own pre-flip explicit-value
reading and with `SAGUARO_GLM_ELASTIC_POOL` (`glm_model.cu:3717`), but the opposite of `env_switch.hpp` and of
the QFN pattern the report cites — `engines/qfn/src/program/generate.cpp:224` reads `v[0] != '0'`, so QFN's
`=on` stays ON while GLM's turns the feature off. REPORT §1.1 ("the house pattern SAGUARO_KV_VRAM_ELASTIC uses
on QFN") is therefore inaccurate; a user writing `=on` on a HIP box gets a silent no-op (no "not on HIP" line
either, since `el_want` is false). Docs (`docs/SETTINGS.md:136`) only promise `0: off`, which is what atoi gives.

**Low 3 — split search still prices elastic where the load falls back to static (no-VMM CUDA).**
`glm_model.cu:1741-1752` prices the elastic state from the environment alone; `el_create` fails on a
no-VMM driver (`glm_multi.cu:458-460`) and the load builds the larger static carve, so the search can call a
placement startable that loads with less expert room than priced. Carried from the prior review, unaddressed;
sm_75-and-newer drivers have VMM, so it is theoretical.

**Low 4 — the dashboard mirror gives Maya-Metal configs the 1M menu.** `serve/models.py:967-968` hands every
`glm` config the grown `CONTEXTS` regardless of `backend: "metal"`, and `apply` accepts up to 1048576
(`serve/models.py:543`), while the setup deliberately caps metal at 131072 (`saguaro.py:6052`, measured 128K —
REPORT open question 2) and the GLM slider stays `tested: 262144` (`serve/models.py:63-65`). A Mac config's
Models page therefore offers chips for sizes its engine has never been run at. Carried from the prior review,
unaddressed.

**Low 5 — stale comment + inaccurate nit-closure.** The comment at `serve/test_models.py:330` still says
"GLM's 128K" after the constant grew (the assert compares against `M.CONTEXTS`, so it passes, but it mis-states
the value). FIX-REPORT "Not changed, on purpose — Nits: the review lists none beyond the finding" is not true
of the review it answers: `0447c530b` lists five nits (no unit test for the flip, the atoi off-words, the QFN
comparison, the no-VMM pricing, the metal menu mirror); none was addressed by `7106bd8cc`. Say so, or fix them.

**Nit 6 — split fallback log attributes the wrong part.** `glm_prefill.cu:4525-4529` prints this part's
`pf_->stage_bytes / score_pools / region_bytes` (`dev_`), but the layout that failed may be another part's
(`:4518-4521` loops the chain; the per-part "layout needs N bytes" line at `:1719-1722` is the true
attribution). Log accuracy only.

**Nit 7 — `glm_prefill_lend_bytes` stage cap uses fp16 row size.** `glm_prefill.cu:1643` caps the price at
`price * kv_lora * 2` while a `lat_q8` stream's rows are `lat8_rec_bytes(kv_lora)` (`glm_model.cu:942`), unlike
the setup line which uses the real `kv_->row_bytes` (`glm_prefill.cu:1499-1501`). Conservative (over-prices at
worst); split-search startability only.

## Card-gate note

FIX-REPORT §5's gate is the right one and the diff's log lines feed it (`chunks of N` must appear at 1M, the
priced-caches section equal at both phases, ≤ 1.30x, per-chunk `read cache:` fields at the 20K-read's own
sizes). One addition: the gate should also confirm a *long* read (past 32768 positions) at 1M — that is the
case that now grows the layout per read and, when the pool's tail cannot stage it, takes the token path with
the named line (`glm_prefill.cu:4525-4529`) instead of failing the request.
