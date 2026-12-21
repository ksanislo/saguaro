VERDICT: FIX-FIRST

REVIEW-RESULT.md - gl1-7-harness review: read-only review of git diff b8ef817d3..HEAD (four commits:
08696e146 the rows, eb8ab007a the load-parity script, 8e8f7fc7b the import cleanup, 2f7e993a4 the
report; six files +2412/-0 - five new tools/glimmer/ Python files and REPORT-gl1-7-harness.md, no
existing file touched) against PLAN-gl1-7-harness.md and REPORT-gl1-7-harness.md. Every plan-named
check re-run first-hand, CPU-only or compile-only, no GPU binary run. FIX-FIRST on two coder-fixable
grounds: F1 - the load-parity script's headline read measurement is computed from the wrong usage
field and its own tested parser is never wired in (the plan's named deliverable, the manager's
release-gate figure, would be nonsense on the real run); F2 - the report's central claim about the
sibling nc-n1-8-harness branch is false at HEAD and misdirects the integration decision. Both are
fixes the coder can make on this branch; neither is a manager action, a missing tool or a scope
decision, so no BLOCKED.md. Plan conformance: all eight items done (table below) - the FIX-FIRST is
carried by F1/F2, not by a missing item.

## Findings by severity

F1 (correctness, FIX-FIRST ground). tools/glimmer/load_parity.py:338-344 - load_read_beside records
the 64K+ read's figure as {"prompt_tokens": got, "tok_s": got/wall} where got = _usage_tokens(resp)
(load_parity.py:242-246) reads usage.COMPLETION_tokens, while the read's ask carries max_tokens=16
(load_parity.py:340). On the real run the evidence would record <= 16 completion tokens over the
wall as the prompt-read speed (tok_s ~0.0): the checklist's headline "prompt-read tok/s"
(docs/NEW-MODEL-CHECKLIST.md section 1) and the LOAD row's own bar - "the read's tok/s ... recorded"
(tools/glimmer/card_rows.py:497-501) - are not measured, and the recorded figure misleads the
manager's mechanics gate (ref/PLAN-glimmer.md section 7: the test "gates GL1's release on
mechanics"). The tested parser parse_read_lines (load_parity.py:168-180, pinned at
tools/glimmer/test_load_parity.py:126-133, the same regex as tools/card_tests/ds4_w4a8_kl.py:51-52's
READ_LINE) - the engine's own read line, evidently the intended source - is defined and unit-tested
but never called by run_steps. The suite cannot catch the bug: the fake _resp (load_parity.py:256-259)
answers completion_tokens=256 so the fake figures look plausible, and the pass flow
(test_load_parity.py:176-197) pins no read figure. The decoder-side figures are correct (completion-
based decode speeds, load_parity.py:332,354-359) and the step's pass/fail rides the share, not the
read figure - so the verdict mechanics are sound and the fix is small: source the read from
usage.prompt_tokens (or the engine's read line via parse_read_lines) and pin it in a test.

F2 (report accuracy, FIX-FIRST ground). REPORT-gl1-7-harness.md:96-105 - "That job does not exist
yet: the branch saguaro/q1-nc-n1-8-harness is at c6823bbd2 (the int-nc0 tip - no harness work
committed on it, and no nc-n1-8 commit anywhere in the history; verified by log and ls-tree)" is
false at HEAD: the branch carries seven harness commits under tools/nemochonk/ - 563ece89b (15:26,
nc_cards.py core), c7531868c (nc_g2.py), 2cc90dfef (nc_g3.py), 8297527fb (nc_g4.py), 18e18cad1
(15:52, nc_parity.py), 4e6487e29 (16:43, the tests + two fixes), fab729be8 (16:52, its REPORT) - all
landed before this report's own commit (2f7e993a4, 17:35), and the branch's own review (d0d7b95f9,
17:49) came back FIX-FIRST (its F1/F2: a KL verdict that ignores --bar-ratio, a config fallback that
can gate another family's config). The report's guidance ("When nc-n1-8-harness lands, the two
families' rows should share the machinery ... is the pattern to carry over") therefore misdirects
the integration decision: the sibling harness exists, its shape is reviewable today, and its review's
verdict bears on whether that shape is the pattern. The verification may have held earlier in the
run (the branch moved during it), but the report states it in the present tense and was never
re-verified; the N1.8 row it quotes IS accurate (c793fe522:PLAN-nemochonk.md:524, verified). Fix:
correct the paragraph to the branch's actual state.

F3 (low). tools/glimmer/load_parity.py:306 - the "solo" baseline is max of the four concurrent
decode rates, not a solo run; a concurrent rate is <= the true solo rate, so share_of_solo
(load_parity.py:354-359) is systematically overstated and the checklist's ">= 50 % of their solo
speed" (docs/NEW-MODEL-CHECKLIST.md:39) is enforced leniently. The figures are recorded (the manager
sees them) and the report does not name the proxy; either add a solo ask or name the proxy in the
row's bar (card_rows.py:497-501). Whether to tighten is the manager's.

F4 (low). tools/glimmer/card_rows.py:397 - the G4 video row is mangonel + mortar only; the plan's G4
list (PLAN-gl1-7-harness.md:4, ref/PLAN-glimmer.md:391) names video with no per-host restriction,
and Paul's exclusion is justified nowhere in the report - contrast mortar's 1M exclusion (justified,
Q8/section 6, card_rows.py:209-213) and the Mac's (Q12). Paul's 256K default fits the ~150K-token
video (the rows' own note, card_rows.py:410-411). Pinned at test_card_rows.py:210-211 with an
ambiguous comment. Manager's call: add an idle-only Paul video row or record the exclusion reason.

F5 (nit). tools/glimmer/card_rows.py:642-647 - grade()'s kl per_prompt path raises KeyError on a
malformed per-prompt entry (missing kl_mean/floor_mean) instead of returning "fail"; reachable only
with a malformed figure (the dry-run figures are well-formed).

F6 (nit). tools/glimmer/load_parity.py:148-156 - idle_stretches' docstring says "a sample where no
card answered counts as idle too", but that case is unreachable (vals is never empty: n is the
longest card's sample count, load_parity.py:152); a card with fewer samples is ignored per index
(fail-safe direction - the run fails only on cards that answered). Doc/behaviour mismatch only.

F7 (nit). tools/glimmer/load_parity.py:460-462 - the 10-minute figure's tokens_per_min adds step 1's
decode tokens (sum(tokens), produced before the window) into the window total, mildly inflating the
figure.

## Plan conformance

PLAN-gl1-7-harness.md (the GL1.7 row of ref/PLAN-glimmer.md:391) item by item:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | G2 KL vs the CPU reference - both K/V formats, both activation paths, each offered file | done (08696e146; card_rows.py:171-205 the matrix + 104-121 the reference prereq; pinned test_card_rows.py:84-116) |
| 2 | Needle at 256K and 1M | done (08696e146; card_rows.py:211-240; per-host fit recorded - mortar's 1M out of fit per Q8/section 6, Paul's 1M the one-conversation case per Q11) |
| 3 | G3 PERF-3 rows per host and layout (TP4, TP2 x 2, one pair, single card + CPU rows) | done (08696e146; card_rows.py:256-333 - mangonel tp4/tp2x2/tp2_pair/tp4_q8_0, mortar q8a/q8b the CPU-slice rows, Paul single card + drafter; PERF3_ARMS card_rows.py:74-76) |
| 4 | G4 1M smoke + pictures (GPU and CPU encode) + video + drafting | done, carries F4 (08696e146; card_rows.py:341-433 - 1M smoke mangonel+Paul, pictures both paths all three hosts, video mangonel+mortar, drafting all three) |
| 5 | GM | done (08696e146; card_rows.py:443-467 - VER-4's steps + the 64/256 MiB reconcile; the seam names run.py's PENDING_WHY "P0 item 3", verified tools/gate/run.py:91-93) |
| 6 | The load-based parity test | done, carries F1/F3 (eb8ab007a; load_parity.py's seven steps + card_rows.py:475-552's LOAD rows + 22 pins) |
| 7 | Written, unit-tested on canned outputs, not run (no card) | done (31/31 + 22/22 re-run by me, CPU-only; the HIP syntax check is compile-only; no card run anywhere in the diff) |
| 8 | Commits on the local branch (the manager pushes) | done (08696e146, eb8ab007a, 8e8f7fc7b, 2f7e993a4 on saguaro/q1-gl1-7-harness; no push - the manager's, per the brief) |

## Checks re-run first-hand (CPU-only or compile-only)

- `python3 -m unittest tools.glimmer.test_card_rows` - 31/31 OK (the report's figure reproduced).
- `python3 -m unittest tools.glimmer.test_load_parity` - 22/22 OK (the report's figure reproduced).
- The HIP syntax check, the task's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16`): rc 0 - src/ 106 of 106, engines/qfn 82 of 82 clean for gfx1201
  (scratch/gl1-7/review-hip-syntax-check.log) - the report's figures, and the int-gl0a base's, to the
  digit; the diff adds no HIP/CUDA source (pure Python), so the baseline stands. Run, not deferred.
- CUDA build: not named by this plan, and the diff contains no CUDA source (six files, all Python or
  markdown) - nothing for nvcc to recompile; the base's CUDA build is the int-gl0a review's, recorded
  green at b8ef817d3. No GPU test binary, engine or nvidia-smi run.
- Every called API exists with the signature used: g2.BAR_RATIO_DEFAULT=1.5 / NAT_FLOOR=1e-3 /
  pass_rule(kl, floor, ratio) (tools/gate/g2.py:45-66), g3.TOLERANCE_DEFAULT=0.05 (g3.py:42),
  g4.SKIP_RC=77 / pass_rule (g4.py:47,126-143 - all-SKIP fails, at least one 0 passes),
  needle_bench.haystack / CHARS_PER_TOKEN=3.2 / --lengths / --depths (tools/needle_bench.py:30-33,
  72-73), ds4_w4a8_kl.py's READ_LINE the same regex (tools/card_tests/ds4_w4a8_kl.py:51-52),
  run.py's PENDING_WHY (tools/gate/run.py:91-93), release_gate.MODEL_STEPS
  (tools/release_gate.py:222), cardrun.py / p100_kl.py / maya_bench.py / maya_golden.py present; the
  bars are imported, not copied (test_card_rows.py:136,317 assert module identity).
- Rows and budgets: 62 rows (mangonel 28 / mortar 20 / paul 14); mangonel's G2+needle+G3 round
  4.5 h (the plan's 4-6 h, ref/PLAN-glimmer.md:405-408), mortar's (a)/(b)+encode round 2.08 h (2-3 h),
  Paul's G2+G3 2.0 h (2-3 h), total 19.42 h (the plan's ~15-24 h) - the report's figures reproduced.
- Additive-only verified: git diff --name-only shows exactly the five new tools/glimmer files + the
  report; no existing file moves; serve/qfn_engine.py and every generated file untouched; no
  registry/CMake/serve/engines/src path; scratch/ gitignored (.gitignore:22).
- No absolute paths outside the repo and no secrets in the new files (grep clean); the driver's
  threads never print and no lock is nested (the tests' Clock lock is single-level); the test diffs
  are pure additions - no assertion weakened.
- House citations verified at their sources: Q3/Q4/Q5 (ref/PLAN-glimmer.md:14-16), Q11/Q12/Q13/Q17
  (22-28), section 7's gates (413-434), the card-time bands (405-411), the GL1.7 row (391), R1
  (ref/DECISIONS-ken-glimmer.md:48), D-031 (25), D-011 (ref/PLAN-glimmer.md:429), D-005
  (DESIGN-glimmer-shared.md:51), GR6/GR11 (462/467), NEW-MODEL-CHECKLIST section 1 + the 50 % rule
  (docs/NEW-MODEL-CHECKLIST.md:25-39), docs/DIVERGENCE.md present.
- tools/review_lint.py run on this file: OK (rc 0).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; the diff is
tools-only Python - no runtime/engine/spec surface; the review carries VER-6's two conformance
pieces).

## GPU / card work owed to the manager (listed, never run here)

The report's section 4 list stands unchanged: the G2 CPU reference run (llama.cpp pin 6e57182938,
~3-5 h idle, below the agents); the G2 KL matrix per host once GL1.1's engine logits dump exists
(the per-arch activation default decided from the rows, Q4); the needle rounds (the ATEM
thinking-off mapping owed, Q13); the G3 rounds (mangonel 4-6 h clock-locked, mortar 2-3 h unlocked
noted, Paul 2-3 h IDLE-only); the G4 rows (the 1M read ~70 min, ESTIMATE); GM once run.py's P0 item
3 wires the steps; the load-based parity on mangonel + mortar (--tta-url against production Qwen4,
Q17). From F2: the nc-n1-8-harness branch's own card rounds and its FIX-FIRST review fixes are
separate owed work - and per its review's verdict its shape should be re-read before the two
families' harnesses are unified.

## Rules kept by this review

Read-only: REVIEW-RESULT.md the only file written and committed (force-added past the shared
exclude, the house pattern); no code, plan, config, test, fixture or generated file edited; the
plan-named test modules run one at a time; the HIP syntax check run first-hand with the task's exact
command; no GPU binary, engine or nvidia-smi; no path outside the worktree read, listed or written
(the two toolchain arguments went to the task-named tool); scratch files under scratch/ (gitignored);
relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked;
no Co-Authored-By / Claude-Session / Assisted-by lines; no push (the manager pushes).