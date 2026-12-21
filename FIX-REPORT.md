# FIX-REPORT.md - the gl1-7-harness review fixes: finding by finding, what changed and what is the manager's

Job: the fix run over REVIEW-RESULT.md (e9c60ef7d, verdict FIX-FIRST) on branch saguaro/q1-gl1-7-harness,
base e9c60ef7d, run 2026-12-21, unattended, CPU only - no card, no engine, no GPU program, no nvidia-smi,
no CUDA/HIP test binary; serve/qfn_engine.py untouched.  Both FIX-FIRST grounds are fixed; the low and nit
findings are fixed where the fix is cheap and does not pre-empt the manager; F4's row/reason decision is
the manager's by the review's own words and is named below for that decision.  One commit per finding,
in finding order: a8b34ac84 (F1), 6dd7527b6 (F6), ed8cf3491 (F7), c9a0a1396 (F3), cb770982e (F4),
0b81fda88 (F5), d06047dec (F2), and this report.  No push (the manager pushes).

## The findings, one by one

**F1 (FIX-FIRST, correctness) - fixed: a8b34ac84.**  load_parity.py's load_read_beside recorded the 64K+
read's figure as usage.completion_tokens over the wall while the read's ask carries max_tokens=16 - on the
real run the evidence would have recorded <= 16 completion tokens as the prompt-read speed (tok_s ~0.0),
leaving the checklist's headline figure (NEW-MODEL-CHECKLIST section 1) and the LOAD row's own bar
unmeasured.  The fix, as the review prescribes: the figure now comes from a new `_usage_prompt_tokens`
(usage.prompt_tokens over the wall), and the step's tested parser is wired in - a new pure `pick_read_line`
mirrors the sibling nc_parity's `pick_read` rule (its review fix 1e3ee17ab: the closest-to-size match
attributes the engine's read line to the read actually measured, never to a decoder's continuation
completing after it), and the engine's own read line rides the evidence as `engine_line` when a log is
given via the existing log_text seam.  main()'s real run carries the usage figure alone (no new CLI flag -
the review's fix is small; a --engine-log flag is available as a follow-up if the manager wants the
cross-check on the real run).  The step's pass/fail still rides the decoder share, so the verdict mechanics
are unchanged.  The suite now catches the bug where it could not before: the fake ask's read answer carries
the read's own usage (prompt_tokens = READ_TOKENS, completion capped at 16 - the old fake's completion 256
looked plausible), the pass flow pins the read figure (prompt_tokens == READ_TOKENS, tok_s consistent with
the wall, no engine_line without a log), and two new pins cover pick_read_line (closest-to-size, {} on no
line) and the wiring (READ_LOG's 67104 line wins over the 2K one).

**F2 (FIX-FIRST, report accuracy) - fixed: d06047dec.**  REPORT-gl1-7-harness.md's "as NemoChonk's
nc-n1-8-harness" note claimed the sibling job does not exist (the branch at c6823bbd2, no nc-n1-8 commit
anywhere) and that card_rows.py's shape is the pattern to carry over when it lands.  False at HEAD, and
re-verified first-hand for this fix: the branch saguaro/q1-nc-n1-8-harness carries six step commits under
tools/nemochonk/ (563ece89b nc_cards.py, c7531868c nc_g2.py, 2cc90dfef nc_g3.py, 8297527fb nc_g4.py,
18e18cad1 nc_parity.py, 4e6487e29 the tests + two fixes) plus its report (fab729be8, REPORT-nc-n1-8-harness.md
at the root); its own review (d0d7b95f9) came back FIX-FIRST (its F1: the final KL verdict ignored
--bar-ratio; its F2: a --g3-layouts-only run fell through to another family's config), and all seven of its
findings are since fixed on that branch (45cbb00a8, c291372ca, 5a0a98eb2, 1e3ee17ab, dc5271feb, 166f241af,
2a25a9c90) with its FIX-REPORT at the tip (7628c8012).  The branch is live - it moved twice during this
fix run's own verification - so the paragraph pins the state with hashes as of the commit.  The integration
guidance now says what is true: the two families' harnesses exist side by side, sharing machinery is right,
but which shape is the pattern is a decision to make by reading both (the sibling's review verdicts folded
in), not a carry-over to take on trust.  The quoted N1.8 row (c793fe522:PLAN-nemochonk.md:524) stays -
verified accurate, as the review found.

**F3 (low) - fixed as far as a fix run may: the proxy is named, c9a0a1396.**  The "solo" baseline the
read-beside share is measured against is the max of the concurrent conversations' decode rates, not a solo
run - a concurrent rate is at most the true solo rate, so share_of_solo is systematically overstated and
the checklist's ">= 50 % of their solo speed" is enforced leniently.  The review's two options: add a solo
ask (tightens the gate - the manager's call, "whether to tighten is the manager's") or name the proxy in
the row's bar.  The cheap option is taken: card_rows.py's load_read_beside bar now names the proxy ("the
baseline is the fastest of the concurrent decode rates - a proxy for a solo run, so the share reads
leniently; tightening is the manager's call") and load_parity.py's STEPS table no longer calls the
baseline "the solo decode tok/s of one conversation".  The figures recorded are unchanged - the manager
sees them, and now sees what they are.  Whether to add a true solo ask stays the manager's.

**F4 (low) - NOT fixed; the manager's decision (the pin comment marked, cb770982e).**  The G4 video row
is mangonel + mortar only; the plan's G4 names video with no per-host restriction, the exclusion is
justified nowhere (contrast mortar's 1M, Q8/section 6, and the Mac, Q12), and Paul's 256K default fits the
~150K-token video.  The review reserves the fix to the manager: "add an idle-only Paul video row or record
the exclusion reason".  Neither half is this run's to take: no exclusion reason exists in the tree or the
report to record, and inventing one would be fabrication; adding the row would pre-empt the manager's
coverage decision (and Paul's rows are idle-only, Q11 - the row's shape would need that decision too).
What is done: the ambiguous comment that pinned the gap (test_card_rows.py's "no video row: the plan's G4
names it") is replaced with the true state - the open item named, the review's F4 cited, the two options
spelled out - so the gap is honest in the tree until the manager rules.  DECISION NEEDED: add the
idle-only Paul video row, or record the exclusion reason.

**F5 (nit) - fixed: 0b81fda88.**  grade()'s kl per_prompt path raised KeyError on a per-prompt entry
missing kl_mean/floor_mean (and TypeError on a non-numeric figure, inside g2.pass_rule's comparison)
instead of returning the row's "fail".  The path now checks each entry (a dict with numeric kl_mean and
floor_mean) and returns "fail" otherwise; the single-figure path's missing-key check is untouched and the
dry-run figures are well-formed either way (reachable only with a malformed figure, per the review).
test_card_rows pins all three malformed shapes inside test_kl_kind (pure additions; the 31 pins unchanged).

**F6 (nit) - fixed: 6dd7527b6.**  idle_stretches' docstring claimed "a sample where no card answered
counts as idle too (nothing was read)" - unreachable: n is the longest card's sample count, so vals is
never empty at any index.  The docstring now states the actual behaviour: a card with fewer samples is
ignored at that index, the fail-safe direction (a stretch needs every card that answered at 0).  Doc-only;
no behaviour moved.

**F7 (nit) - fixed: ed8cf3491.**  The 10-minute figure's total added step 1's decode tokens (sum(tokens),
produced during load_4conv_decode BEFORE the window opened) into the window total, mildly inflating
tokens_per_min.  The total is now the window's own tokens (the keep-decoding thread's output between t0 and
stop).  Pinned: with the window's ask refused, the figure reads tokens 0 / tokens_per_min 0.0 while the
step still passes on the busy figures - under the old code step 1's 4 x DECODE_TOKENS leaked in.

## Tests run (the plan-named modules, one at a time; CPU only)

- `python3 -m unittest tools.glimmer.test_load_parity` - **25/25 OK** (was 22: +3 pins - pick_read_line on
  canned rows, the engine-line wiring on READ_LOG, the window-only 10-minute figure; plus the pass flow's
  read-figure pins and the fake's realistic read answer).  Run after every commit touching it; green at the
  end of the run.
- `python3 -m unittest tools.glimmer.test_card_rows` - **31/31 OK** (the F5 pins added inside test_kl_kind;
  the F4 change is comment-only, the assertions unchanged).  Run after every commit touching it; green at
  the end of the run.

## The HIP syntax check (the task's exact command; compile-only - run, never deferred)

`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **rc 0 - src/ 106 of 106, engines/qfn 82 of
82 HIP compiles clean for gfx1201** (scratch/gl1-7/fixrun-hip-syntax-check.log).  The base's, the original
report's and the review's figures to the digit - the fix run adds no HIP/CUDA source (pure Python under
tools/glimmer/ and one markdown report), so the baseline stands.  The two toolchain arguments went to the
task-named tool, as in the review's run.

## GPU / card work owed to the manager (listed, never run here)

The report's section 4 list stands unchanged: (1) the G2 CPU reference (llama.cpp pin 6e57182938, ~3-5 h
idle, below the agents, never during a timing test); (2) the G2 KL matrix per host once GL1.1's engine
logits dump exists (the per-arch activation default decided from the rows, Q4); (3) the needle rounds (the
ATEM thinking-off mapping owed, Q13); (4) the G3 rounds (mangonel 4-6 h clock-locked, mortar 2-3 h unlocked
noted, Paul 2-3 h IDLE-only); (5) the G4 rows (the 1M read ~70 min, ESTIMATE); (6) GM once run.py's P0 item
3 wires the steps; (7) the load-based parity on mangonel + mortar (--tta-url against production Qwen4, Q17)
- now with the F1 fix in place, so the real run records the prompt-read figure the checklist names.  From
the review and this run: the nc-n1-8-harness branch's own card rounds are separate owed work - its review's
FIX-FIRST fixes are now folded in on that branch (tip 7628c8012 as of this report's verification), so its
shape is reviewable and its rounds unblocked; and per the corrected report paragraph, the two families'
harness shapes should be read beside each other before they are unified (this branch's pick_read_line
already mirrors the sibling's pick_read).  Plus F4's decision (above): the idle-only Paul video row, or the
exclusion reason.

## Rules kept

CPU only; no GPU program, no engine, no nvidia-smi, no CUDA/HIP test binary run (the HIP syntax check is
the task's own compile-only command).  No path outside the worktree read, listed or written, except the
task's own two toolchain arguments to the plan-named tool.  Temp files and command output under scratch/
(gitignored).  Relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions
asked (unattended); named-path commits per finding, no git add -A; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push (the manager pushes).  This file is named in the shared clone's info/exclude
(line 43): committed with git add -f, the house pattern (the sibling branch's FIX-REPORT and the original
REPORT's own precedent).

## Blocked

Nothing blocked - no required step needed a missing tool, file, access, model or a decision only the
manager can make: both FIX-FIRST grounds and every cheap nit are fixed and committed here.  F4 is not
deferred in the blocked sense: the review itself reserves its row/reason decision to the manager, it sits
outside this job's required scope (the FIX-FIRST findings and the cheap nits), and the open item is marked
in the tree (cb770982e) and named above for the manager's decision.  No BLOCKED.md is written.