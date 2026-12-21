VERDICT: MERGE-WITH-NITS

REVIEW-RESULT.md - gl1-7-harness RE-review (after the fix run): read-only review of git diff
b8ef817d3..HEAD, focused on e9c60ef7d..HEAD - the eight fix-run commits (a8b34ac84 F1, 6dd7527b6 F6,
ed8cf3491 F7, c9a0a1396 F3, cb770982e F4-mark, 0b81fda88 F5, d06047dec F2, c82db6c6d the
FIX-REPORT) on top of the first review's base. Every check re-run first-hand, CPU-only or
compile-only, no GPU binary run: test_card_rows 31/31 OK, test_load_parity 25/25 OK (the
FIX-REPORT's figures reproduced), the HIP syntax check with the task's exact command rc 0
(src/ 106 of 106 + engines/qfn 82 of 82 clean for gfx1201 - scratch/gl1-7/rereview-hip-syntax-check.log;
the report's, the fix run's and the base's figures to the digit). No CUDA build named by the plan and
the whole diff touches no CUDA/HIP/C++ source (pure Python under tools/glimmer/ + markdown), so the
HIP compile-only check is the applicable build check and it is run, not deferred. Both first-review
FIX-FIRST grounds are verified fixed; nothing new rises above nit; F4 remains the manager's call by
the first review's own reservation. No BLOCKED.md: no required step needed a missing tool, file,
access or model.

## The first review's findings, verified one by one

**F1 (was FIX-FIRST) - fixed, a8b34ac84, verified.** load_read_beside now sources the read's figure
from a new `_usage_prompt_tokens` (tools/glimmer/load_parity.py:266-270, used at :366) - usage.
prompt_tokens over the wall, never the max_tokens=16-capped completion - and the previously orphaned
parser is wired in: `pick_read_line` (load_parity.py:186-197) mirrors the sibling nc_parity's
pick_read closest-to-size rule (verified the sibling's fix commit 1e3ee17ab exists), and the engine's
read line rides the evidence as `engine_line` via the log_text seam (load_parity.py:372-374). The
suite now catches the class of bug it could not before: the fake ask's read answer carries the read's
own usage (test_load_parity.py:100-102 - prompt_tokens = READ_TOKENS, completion 16), the pass flow
pins the read figure and the absent engine_line (test_load_parity.py:200-205), test_pick_read_line
(:141-147) and the wiring pin (:258-268, the 67104 line wins over the 2K one) are new. The fake's
read-arm condition (max_tokens == 16 and content > 150K) cannot catch the decoder asks (max_tokens
256/1024) or the reload replays (2K-sized bodies) - checked against load_parity.py:456 and the
CONTEXTS/READ_TOKENS/DECODE_TOKENS constants (:55-58).

**F2 (was FIX-FIRST) - fixed, d06047dec, verified.** REPORT-gl1-7-harness.md:96-118 now states the
true state: the sibling branch carries the nc-n1-8 harness, its review came back FIX-FIRST, its
findings are fixed on that branch, and the integration guidance is "read both shapes, decide - not a
carry-over to take on trust". Re-verified first-hand: all seventeen hashes the paragraph pins
(563ece89b, c7531868c, 2cc90dfef, 8297527fb, 18e18cad1, 4e6487e29, fab729be8, d0d7b95f9, 45cbb00a8,
c291372ca, 5a0a98eb2, 1e3ee17ab, dc5271feb, 166f241af, 2a25a9c90, 7628c8012, c793fe522) resolve in
this repo, and saguaro/q1-nc-n1-8-harness resolves locally (tip now 96e89871a - the branch moved
again with its own re-review; the report says so and pins the state as of its commit, which is the
honest shape).

**F3 (low) - fixed as far as a fix run may, c9a0a1396, verified.** The proxy is named where the
manager reads it: card_rows.py:499-504's load_read_beside bar ("the baseline is the fastest of the
concurrent decode rates - a proxy for a solo run, so the share reads leniently; tightening is the
manager's call") and load_parity.py:70-73's STEPS table no longer calls it "the solo decode tok/s of
one conversation". The recorded figures are unchanged - the tightening (a true solo ask) was
explicitly reserved to the manager by the first review; recorded here as an open item, not a defect.

**F4 (low) - NOT fixed; the manager's decision, marked, cb770982e, verified as marked.** The Paul
video-row gap stands: the plan's G4 names video with no per-host restriction, and the exclusion is
justified nowhere. The first review reserved the fix to the manager (add an idle-only Paul video row
or record the exclusion reason); the fix run correctly refused to invent a reason (fabrication) or
pre-empt the coverage decision, and replaced the ambiguous pin comment with the true state
(test_card_rows.py:211-216 - the gap, the F4 citation and both options named at the pin). DECISION
NEELED FOR THE MANAGER, carried in FIX-REPORT.md:58-68: add the idle-only Paul video row, or record
the exclusion reason. Not a coder-fixable ground, so it does not make this review FIX-FIRST.

**F5 (nit) - fixed, 0b81fda88, verified.** grade()'s kl per_prompt path now checks each entry (a dict
with numeric kl_mean and floor_mean) and returns "fail" instead of raising KeyError/TypeError
(card_rows.py:649-652); the single-figure path is untouched. Three malformed-shape pins added inside
test_kl_kind (test_card_rows.py:306-310) - pure additions, no existing assertion weakened.

**F6 (nit) - fixed, 6dd7527b6, verified.** idle_stretches' docstring now states the actual
behaviour - a card with fewer samples is ignored at that index, the fail-safe direction
(load_parity.py:147-152); the unreachable "no card answered" case is gone. Doc-only, no behaviour
moved.

**F7 (nit) - fixed, ed8cf3491, verified.** The 10-minute figure now totals the window's own tokens
only - `total = window_tokens[0]` (load_parity.py:490-491), accumulated solely by the
keep_decoding thread started at t0 (:470-489, joined before the read at :490 - no race); step 1's
pre-window decode tokens no longer leak in. Pinned: test_load_parity.py:292-310 refuses the window's
ask and pins tokens 0 / tokens_per_min 0.0 while the step still passes on the busy figures.

## New findings (none above nit)

N1 (nit, observation). main()'s real run never passes log_text (load_parity.py:633-637), so the
engine_line cross-check the F1 fix wires in is reachable only through the test seam, never on the
manager's real run - the usage figure alone rides there. The FIX-REPORT names this and offers an
--engine-log flag as a follow-up; the headline figure is correct without it, so this is the
manager's optional follow-up, not a defect.

N2 (observation). The sibling-branch hashes in the corrected report were live when written (the
branch has since moved to 96e89871a with its own re-review). The report states this explicitly
("the branch is live ... the hashes pin the state as of this commit") - no action, noted so the
manager is not surprised by the drift.

## Checks the first review's verdicts rest on, re-confirmed at HEAD

- Additive only: the full diff b8ef817d3..HEAD is eight files - five new tools/glimmer/ Python files,
  REPORT-gl1-7-harness.md, FIX-REPORT.md, REVIEW-RESULT.md. No existing file touched: no
  serve/engines/src path, serve/qfn_engine.py untouched, no generated file, no registry/CMake, no
  tuning/*.toml. Feature-OFF behaviour is unchanged by construction.
- The bars are the gates' own, imported not copied (tools/gate's g2/g3/g4 pass_rules), pinned by
  module identity in test_card_rows.
- Test diffs across the fix run are pure additions plus the F4 comment swap - no assertion weakened,
  no test turned from answered to refused/failing; 31 + 25 pins all green at HEAD.
- Threads (keep_decoding) never print; the only shared state is window_tokens[0] under the
  start/stop/join order above; no nested lock acquire; stdout interleaving unchanged.
- No absolute paths outside the repo in any changed file, no secrets. (The HIP check's two
  toolchain arguments are the task's own command arguments, as in the first review and the fix run.)
- tools/review_lint.py: OK (rc 0) on this file.

## Plan conformance

| PLAN item (PLAN-gl1-7-harness.md) | Status |
|---|---|
| G2 KL vs the CPU reference - both K/V formats, both activation paths, each offered file | done (08696e146; card_rows.py's G2 matrix rows, the llama.cpp reference prereq named) |
| Needle at 256K and 1M | done (08696e146; per host fit - mangonel both, mortar 256K (1M out of fit, Q8), Paul both) |
| G3 PERF-3 rows per host and layout (TP4, TP2 x 2, one pair, single card + CPU rows) | done (08696e146; the layouts per host, Q5/Q6/Q8's sets, the PERF-3 arm list) |
| G4 1M smoke + pictures (GPU and CPU encode) + video + drafting | done (08696e146; video on mangonel+mortar - the Paul video row is F4's manager decision, outside the harness deliverable) |
| GM | done (08696e146; VER-4 steps on release_gate's MODEL_STEPS once wired) |
| The load-based parity test | done (eb8ab007a; load_parity.py's seven steps + test_load_parity.py) |
| Written, unit-tested on canned outputs, not run (no card) | done (this review re-ran both modules: 31/31 + 25/25 OK; the real figures are the manager's) |
| Commits on the local branch (the manager pushes) | done (08696e146, eb8ab007a, 8e8f7fc7b, 2f7e993a4 + the fix run's eight; not pushed - the manager's job by rule) |

All eight done, nothing missing or deferred by the coder. The report's open questions (section 5:
the G2 floor's two readings, the dmon column order, the owed seams, the gate wiring, the budgets,
the Mac) and the FIX-REPORT's F4 decision are manager decisions, already named in the tree.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this tree; the diff is
tools-only Python and markdown, no SPEC rule engaged).

## GPU / card work owed to the manager (listed, never run here)

The report's section 4 list stands unchanged and is the manager's plan: (1) the G2 CPU reference
(llama.cpp pin 6e57182938, ~3-5 h, idle); (2) the G2 KL matrix per host once GL1.1's engine logits
dump exists; (3) the needle rounds (the ATEM thinking-off mapping owed, Q13); (4) the G3 rounds
(mangonel 4-6 h clock-locked, mortar 2-3 h, Paul 2-3 h IDLE-only); (5) the G4 rows; (6) GM once
run.py's P0 item 3 wires the steps; (7) the load-based parity on mangonel + mortar (--tta-url
against production Qwen4, Q17). Plus, from this review: the sibling nc-n1-8-harness branch's own
card rounds, and F4's decision (the idle-only Paul video row or the recorded exclusion reason); and
the optional --engine-log flag (N1).

## Rules kept

Read-only review: REVIEW-RESULT.md is the only file written (committed with git add -f because it is
named in the shared clone's info/exclude - the house pattern, the file's own precedent). No code
edited. No GPU program, engine, nvidia-smi or CUDA/HIP test binary run - the HIP syntax check is the
task's own compile-only command. No path outside the worktree read, listed or written except the
task's two toolchain arguments; temp output under scratch/gl1-7/. Relative paths only; no cd, no git
stash, no pkill -f / pgrep -f; no sub-agents; no questions asked (unattended); named-path commit, no
git add -A; no Co-Authored-By / Claude-Session / Assisted-by lines; no push (the manager pushes).