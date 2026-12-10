# REVIEW-RESULT-port-ds4-part-copy

Verdict: MERGE-WITH-NITS

Reviewed `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (5 commits: 200d9277c2, c491f2bb1a, e32bcacc62,
ae3bd8a0d3, b7179796ef) against PLAN-port-ds4-part-copy.md and REPORT-port-ds4-part-copy.md. Read-only review;
the only file written is this one (plus gitignored scratch/ checks). No GPU of any kind was run.

## What was verified (and how)

- **Fidelity to the source.** `scratch/pr1649.diff` (the PR 1649 diff the coder fetched) compared hunk by hunk:
  `copy_part_auto` + `kAutoPartMin` (src/ds4/ds4_prompt_mem.hpp:88-92) and the test block
  (tests/ds4_prompt_mem_test.cpp:92-105) are byte-identical to the PR's; the engine wiring (src/ds4/ds4_model.cu:9747-9768)
  matches the PR's `copy_experts` hunk line for line, with the one disclosed deviation - the default-off gate
  `tri_of(saguaro_env("DS4_COPY_PART")) == 1` (ds4_model.cu:9752) that upstream does not have - plus this tree's
  naming (`saguaro_env`, "saguaro ds4:" prefix). The `flow_push` change (ds4_model.cu:7303-7307) swaps the function-local
  `static` getenv for the member, exactly as the PR does; the branch condition itself is pre-existing and untouched.
- **Feature OFF = unchanged behaviour, proven, not just read.** I re-ran the coder's replica
  (scratch/part_copy_logic_check.cpp, rebuilt with `-I.`: "part-copy decision logic: ok") and wrote an extended one
  (scratch/review_off_reduction.cpp, gitignored): the ported decision block vs the pre-port budget expression
  (budget_orig) and the pre-port `direct` semantics (`getenv != nullptr && atoi != 0`) over 1920 combinations -
  6 off-switch shapes (unset/""/"0"/junk/"0.5"/"e", every `tri_of != 1`) x 8 `SAGUARO_DS4_FLOW_DIRECT` shapes
  (unset/""/"0"/"1"/"2"/"-3"/junk/"yes") x mmap_experts {-1,0,1} x strict x integrated x 5 all/can sizes:
  `auto_part` never true, `budget == budget_orig`, `flow_copy_dma == direct_orig` at every input. "review
  off-reduction: ok" at c++17 -Wall -Wextra -Werror. The early-return paths agree too: ds4_model.cu:9667
  (`--mmap-experts on` / empty lane) and :9778-9783 (budget <= 0) leave `copy_mode` false, and the direct branch
  (ds4_model.cu:7307) requires `copy_mode`, so the old static's value could never have fired there either.
- **The plan's test module, run.** tests/ds4_prompt_mem_test.cpp built with g++ 14.2 -std=c++17 and -std=c++20,
  -Wall -Wextra -Werror: zero warnings, "ds4 prompt / memory rules: ok" on both (the new eleven checks among them).
  The CMake target is registered as claimed (CMakeLists.txt:613-616).
- **Threads / locks / stdout.** No lock added, no lock nested. `flow_copy_dma` (member, ds4_model.cu:10304-10305) is
  written once in `copy_experts` (:9759) on the load thread, before any worker exists: `load_experts` runs at
  ds4_model.cu:5677 and every thread spawn (:5682 cs_th, :5880 helper, :5884 service, :5888 pf_th, :5889 xp_th)
  comes after - thread creation is the happens-before edge, so no race with `flow_push`'s reads (:7306). Inside
  `copy_experts` the assignment (:9759) precedes `copy_mode = true` (:9948), which is itself after all copy threads
  are joined, so the direct branch can only fire with the member already set. The RAM tier (fills `l.ram` at
  :9477) and the store (`init_store` :9541, file reads only, never `l.ram`) do not set `copy_mode` - the report's
  §3 safety claim checks out against the code. The new start line (ds4_model.cu:9764-9768) is stderr on the load
  thread before the workers start: no interleaving; its four conversions take four arguments, and `100.0 * can / all`
  cannot divide by zero because `copy_part_auto` rejects `all <= 0` (ds4_prompt_mem.hpp:90).
- **Generated file / engines.** `serve/qfn_engine.py` and `engines/` are not in the diff (0 files) - the
  generated-file rule is not engaged, as the report says.
- **Balance / compile shape.** On the edited ds4_model.cu: braces 3970/3970 (base identical), parens delta +18/+18
  (balanced), `#if*`/`#endif` 57/57 (base identical). The new code is host C++ outside any `#if` (the
  `MAYA_USE_HIP` block ends at :9744), so the Windows and HIP builds see the same pure C++ as the CUDA one; no
  nvcc/hipcc in this worktree, the real builds stay with the manager as the plan requires. Mac owes nothing:
  cmake/metal_backend.cmake has no ds4 reference.
- **Env naming / docs shape.** The new reads are `saguaro_env("DS4_COPY_PART")` / `("DS4_COPY_PART_MIN")` /
  `("DS4_FLOW_DIRECT")` - the sanctioned shape; tools/test_engine_env_names.py's four BAD patterns (bare
  `getenv("DS4_...` etc.) cannot match them, and the change removes one bare `std::getenv("SAGUARO_DS4_FLOW_DIRECT")`
  read. The two SETTINGS.md rows (docs/SETTINGS.md:1879-1880) are well-formed and sit beside `SAGUARO_DS4_COPY_ALL`;
  tools/test_settings_doc.py's ENGINE_CHECKED list lives in the tool (untouched by the diff), so the report's
  "additive rows" claim holds. The only `SAGUARO_DS4_FLOW_DIRECT` env read left in the tree is ds4_model.cu:9758 -
  no orphaned reader.
- **Housekeeping.** One named-path commit per step (verified per-commit `--stat`: header / test / .cu / docs),
  no `git add -A`, no Co-Authored-By / Claude-Session / Assisted-by trailers, credit in NOTICE.md (NOTICE.md:26-31,
  MIT + Copyright (c) the Project Maya contributors + router0mail + the deviation) and in the step-1 and step-3
  commit bodies. No path outside the worktree in any committed file (the one `/data/...` mention is the report's
  statement that it was not read); no secrets. The duplicate "### Saguaro 1.3.6 (unreleased)" heading is
  pre-existing at the base commit (verified with `git show 39e2655b4f:CHANGELOG.md`) and the new bullet went under
  the first, with content, as disclosed.

## Findings, by severity

1. **LOW - "above 1: never a part" is promised but not enforced (upstream's shape, faithfully ported).**
   src/ds4/ds4_prompt_mem.hpp:85 ("part_min above 1 turns it off"), ds4_model.cu:9750 ("above 1 never a part") and
   docs/SETTINGS.md:1880 ("above `1`: never a part, all or none as before") all promise the guard, but
   `copy_part_auto` (ds4_prompt_mem.hpp:89-92) never tests `part_min > 1`: in the window
   `all <= can < all + spare` (experts fit, but not with the 8 GiB `kAutoCopyRoom`) a `part_min` just above 1
   satisfies `all + spare > can && can >= part_min * all` - e.g. all=117 GB, can=118.2 GB, spare=8 GiB,
   PART_MIN=1.01 - so `auto_part` fires and `budget = min(all, can) = all` copies EVERY expert where the
   pre-port code copied NONE (all-or-none's none arm). The PR's own test only exercises 1.01 where
   `all + spare <= can` (tests/ds4_prompt_mem_test.cpp:102, the first clause returns false), so the guard is
   untested. This is upstream's rule verbatim - the port could not "fix" it without deviating - and the outcome is
   answer-preserving (the same bytes, all of them). But note the consequence for the manager's A/B: the report's
   control arm `SAGUARO_DS4_COPY_PART_MIN=1.01` (REPORT §6) is an exact all-or-none control only when `can` is
   outside that ~8 GiB window; on a box whose `can` lands in it, the control copies everything. Suggested
   handling: keep the code as the PR's (house rule: verbatim port), and let the manager read the control arm with
   this window in mind - or, if the manager prefers, a follow-up could add `part_min > 1 -> false` to
   `copy_part_auto` plus a test case, as an explicit deviation.
2. **NIT - the `SAGUARO_DS4_FLOW_DIRECT` row was not updated the way upstream updated its own.** The PR's
   SETTINGS.md hunk changes `DS4_FLOW_COPY_DMA`'s default cell to "off (0); on for `--mmap-experts auto`'s part
   copy"; this port left docs/SETTINGS.md:1030 at "off (0)" and documents the new defaulting only through the
   `SAGUARO_DS4_COPY_PART` row's cross-reference (docs/SETTINGS.md:1879, "unless `SAGUARO_DS4_FLOW_DIRECT=0`").
   Adequate as it stands; matching upstream's row edit would be a one-cell doc change.
3. **NIT - the report slightly overstates the replica's OFF proof.** REPORT §4 says the replica proves
   "`flow_copy_dma` as before" for every `SAGUARO_DS4_FLOW_DIRECT` setting, but scratch/part_copy_logic_check.cpp's
   OFF matrix only varies the switch with `flow_direct = nullptr` (lines 56-71); the all-shapes equivalence rests
   on reading (and now on my scratch/review_off_reduction.cpp, which covers all 8 shapes and passes). No code
   impact - the equivalence holds - but the report's wording overclaims what the committed-elsewhere replica checks.
4. **INFO - coverage the CPU tests do not reach (disclosed).** No CPU test exercises the ds4_model.cu wiring
   itself (the budget expression, the `flow_copy_dma` assignment, the start line) - only the header rule; the
   replica that covers the decision block lives in gitignored scratch/ and is not in the suite. The plan asks for
   CPU tests + compile checks only, and the report §4-§6 leaves the real builds and the GPU A/B to the manager,
   which is the right split; noted here so the manager knows the wiring's first real exercise is the card A/B.
5. **INFO - unvalidated `SAGUARO_DS4_COPY_PART_MIN` (disclosed, REPORT §7.5, upstream's shape).**
   `std::atof` at ds4_model.cu:9751: a garbage value yields 0.0, making `can >= 0 * all` true, so an explicitly
   opted-in run with a typo'd PART_MIN copies a part at any share. Default-off + opt-in bounds the blast radius;
   a validated read would deviate from the PR, so leaving it is defensible - flagged for the manager's awareness.

## Verdict rationale

The port is faithful to PR 1649 where it claims to be, the feature-OFF path is proven byte-identical in behaviour
(by an extended matrix, not only by reading), the threading/ordering claims check out against the code, the plan's
test module passes clean at two standards, and the house rules (named-path commits, credit, no generated-file
touch, no outside paths) hold. Nothing found rises above a nit: finding 1 is upstream's own edge-case quirk,
faithfully ported and answer-preserving, but it does touch the manager's planned A/B control and so must be known
before the card runs. MERGE-WITH-NITS.