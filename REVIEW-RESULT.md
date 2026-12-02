# Review - L8 (Ling menu to 1M past the trained 262,144), diff ae090f7e9..HEAD

**MERGE-WITH-NITS**

Plan (PLAN-l8-ling-1m.md) and report (REPORT-l8-ling-1m.md) were both followed; every load-bearing factual claim
was re-checked against this tree's sources, the two CPU test modules the plan names pass exactly as reported, and
the static/OFF path is faithful. Nothing blocking. Findings by severity below, all minor or nits.

## Verified (the brief's checklist)

- **Feature OFF / static path unchanged.** `plan/verdict/smaller_quant_hint` with `elastic=False`
  (tools/ling_fit.py:193, 377-396, 399-408) reproduce the old arithmetic (`kv_ctx = ctx`, :208) and the old verdict
  and hint strings verbatim (`kv_word`'s else-branch :405; hint fallthrough :394-396); `set_up_ling` passes the old
  fail-hint on AMD (saguaro.py:10703-10706). serve/models.py's diff is comment-only, so the dashboard is untouched.
- **Engine claims are true.** `ctx_train` default 262,144 (src/ling/ling_model.cu:202); elastic-KV gate default-on
  where the card has VMM (:1201-1220); start backs `std::min(o_.ctx, 4096)` with a halve-on-failure loop
  (:1323-1331); `yarn_elastic_`/`yarn_factor_` re-derived at load with no config flag (ling_model.cu:1221-1222);
  the MemGetInfo budget already counts the start-backed K/V (:1664); HIP has no VMM - every stub reports
  unavailable (src/ling/ling_vmm.hpp:4-5, `available(int) { return false; }` :122) - so `elastic=not amd`
  (saguaro.py:10701) matches the engine's gate on both backends. Report's numbers reproduce exactly:
  32K and 1M load alike at 24 GB (5.78 GiB non-expert / 6680 slots), the two-number verdict line, 1M refused on an
  8 GB static card.
- **Locks / threads / stdout.** No new locks, threads, or nested acquires; the only new output is one single-line
  `ok()` in the sequential setup step 2 (saguaro.py:10693-10699) - no interleaving exposure.
- **Generated file rule.** `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are absent from the diff - rule
  trivially satisfied.
- **Tests exercise the change.** Re-ran, CPU-only, one at a time: `tools/test_ling_fit.py` 13 OK,
  `tools/test_setup_ling.py` 37 OK (matches the report). The new tests hit the new code directly: menu list,
  `kv_committed`, 32K==1M load equality, the verdict's two-number line, HIP static refuse/accept
  (tools/test_ling_fit.py:155-178); end-to-end NVIDIA/AMD/at-trained wording and 1M into the config
  (tools/test_setup_ling.py:675-720).
- **Off-worktree source handled correctly.** The plan's step-0 copy path was off-limits; `ref/REPORT-a2-parity-127.md`
  is byte-identical to the same file in this repo's history at ea56ad97d (diffed).
- **Hygiene.** No secrets in the diff (absolute paths appear only as quoted text in the reports); commits are
  step-by-step with no Co-Authored-By/Claude/Assisted-by footers; worktree clean.
- **Docs parity.** The line-wrapped "Its context menu: 8192 to 1048576 tokens" (docs/MODELS.md:255-258) satisfies
  tools/test_models_doc.py's MENU regex because `section()` flattens wraps (tools/test_models_doc.py:33-39);
  simulated its ling assertion (not run - module not named by the plan): one hit, (8192, 1048576) ==
  (min,max of `ling_fit.CONTEXTS`).

## Findings

1. **Minor - NVIDIA cards where the engine still falls back to static caches see an optimistic fit.**
   `set_up_ling` decides `elastic=not amd` (saguaro.py:10701), but the engine's gate also disables the elastic K/V
   on CUDA when the driver entry points fail or the GPU is `integrated` (ling_model.cu:1203-1219). On such a card
   a 512K/1M ceiling is carved whole at the load while the setup charged only the 4,096-position span. Niche
   (every >= sm_61 discrete card the check admits should have VMM), but the offer sentence has no caveat for it -
   same family as the report's AMD open question.
2. **Nit - `kv_gib` means two things in one `plan()` result.** Top level it is the ceiling written full
   (tools/ling_fit.py:290); in `per_gpu` it is the committed-span KV (ling_fit.py:251, via `state_kv_g` :229).
   Internal only today (nothing in serve/saguaro reads `per_gpu`), but a rename of the per-GPU key would prevent a
   future misread.
3. **Nit - elastic hint drops `--kv q8` along with the shorter-context advice** (tools/ling_fit.py:391-393); q8
   does shrink the load charge (the start span's rows), just trivially. The docstring at :380 still advertises
   both suggestions unconditionally.
4. **Nit - `recommended_context` stays conservative** (ling_fit.py:316-329): with an elastic K/V a 1M ceiling
   costs a start nothing - its own docstring says so - yet it still caps the recommendation at 131072. Defensible
   (a lower ceiling limits how far a chat can push experts out before the granule-map edge, report's open
   question 4), but worth a deliberate decision after the card run.
5. **Nit - coverage gaps:** the elastic "does not fit"/"runs slowly" hint strings and the new NVIDIA fail-advice
   (saguaro.py:10703-10706) are untested; `test_models_doc.py` was not run (report open question 3 - parity
   confirmed by inspection here, should join the next CI pass).
6. **Nit - the step-2 `context:` line is new for every Ling setup**, including at/below the trained reach
   (saguaro.py:10693). This reuses set_up_ernie's format (saguaro.py:7587-7590) as the plan required, and the
   test pins that no extrapolation/elastic clause appears at 262144 (tools/test_setup_ling.py:710-713), so
   intended - noted only because it adds one line to previously-existing flows.

## Left to the manager (GPU, unchanged from the REPORT's list)

- Ling run past 262,144 on NVIDIA (elastic YaRN + `ling elastic: kv=on yarn=on`, crossing re-rotation at
  ling_model.cu:595-613), ideally one answer crossing 262,144.
- The 1M menu on AMD (static ~7.9 GiB f16 KV at the load) before anyone chats there.
- Only after a measured row: grow `LING_CONTEXTS`/`CONTEXT_TESTED["ling"]` (serve/models.py:71-79).
- No GPU test binaries exist in this diff's scope; no engine was built or started here.
