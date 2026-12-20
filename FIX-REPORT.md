# FIX-REPORT - hang-2111-stall-followups

Fixes for REVIEW-RESULT.md (d5f8c2340, verdict FIX-FIRST). One finding at a time: what changed, or why not.
Each fix is its own named-path commit, plain message, no attribution lines. No GPU / engine / nvidia-smi was run
(compiles + CPU tests only, per the no-GPU rule); the card checks are listed for the manager below.

## Findings -> what changed

### F1 (FIX-FIRST) - stale generated serve/env_switches.py
The branch added `getenv("SAGUARO_KV_HOST_PIN_STEP_MIB")` (layer.cpp `host_pin_step_pages`) without
regenerating the table that is scanned from exactly those reads, so `gen_env_switch_table.py --check` and
`serve/test_legacy_env_warn.py::test_file_is_what_the_scan_gives` failed at HEAD.
- Changed: ran `python3 tools/gen_env_switch_table.py` (never hand-edit) and committed the one-line table
  addition `"SAGUARO_KV_HOST_PIN_STEP_MIB"` (serve/env_switches.py:1363, after SAGUARO_KV_HOST_MIB).
  Commit 1682ced80.
- Verified: `gen_env_switch_table.py --check` rc 0; `serve/test_legacy_env_warn` 13/13 OK (the previously
  failing test_file_is_what_the_scan_gives now passes).

### F2 - bounded-step contract (card check, not coder-fixable)
Not changed - and not a code change. The review is explicit this is "not coder-fixable here, not a proven code
bug"; it is the plan's own interleaving design (PLAN:8-9) and the plan defers card time (PLAN:12). The
bounded-step behaviour can only be confirmed on a card. Left to the manager; the three checks (a)-(c) are under
"card work owed" below.

### N1 - pieces-mode bounded trim re-implements the helper inline
The review's nit: "call the helper or note the divergence."
- Changed (took the "note the divergence" option): added a comment at the pieces trim (layer.cpp:1823-1826)
  stating it is the bounded trim INLINE, not `kv_host_bounded_trim_pages`'s answer, why that is equivalent
  (`host_pieces`' step-up rounding, kv_host_growth.hpp:33-37), and that the inline form bounds the per-piece
  unpin loop directly. Commit 0f2b1ebc3.
- Why not call the helper: tools/test_hang_2111_bounded_steps.py source-pins the inline expression and asserts
  `kv_host_bounded_trim_pages(p.backed` appears exactly once, so switching the pieces path to the helper would
  break that test. The review already established the two forms are equivalent, so noting it is the safe fix.

### N2 - dangling REPORT-hang-2111-stall-followups reference
host_give_wait.hpp:21-22 named a report file that does not exist in the tree.
- Changed: repointed the reference to BLOCKED.md, which exists (ffe3295e9) and carries the substance - item 3
  names the cross-slot re-pin the comment describes. Commit f640fc67e.
- Why not create REPORT-hang-2111-stall-followups.md: its substance is already committed as BLOCKED.md; a
  second file would duplicate it. The review notes the manager may want the named file for the record - if so
  that is a one-line copy/rename the manager can direct; I did not want to fabricate a report file.

### N3 - missing trailing newlines
- Changed: added the trailing newline to host_give_wait.hpp and host_give_wait_test.cpp. Commit 089da8891.

## Checks re-run after the fixes (all green; no GPU used)
- HIP syntax check as the task names it (--arch gfx1201 -j 16): src 101/101, engines/qfn 82/82 = 183/183 clean,
  rc 0.
- CUDA sm_75 build (scratch/build-t4, nvcc 13.1): rc 0; a confirming re-run prints "ninja: no work to do."
- ctest host_give_wait_test + kv_host_growth_test: 2/2 passed.
- tools.test_hang_2111_give_wait 5/5 OK; tools.test_hang_2111_bounded_steps 9/9 OK (one module at a time).
- serve/test_legacy_env_warn 13/13 OK (after F1's regeneration).

## Card work owed to the manager (not run here - no-GPU rule)
- F2(a): a large re-pin under decode with the default 256 MiB step - no watchdog fire, answers keep streaming,
  the ring's kBoundFail events tell the suppression story.
- F2(b): give-back completion and host-RAM accounting under the bounded trim (one 256 MiB step per pass) in
  BOTH modes - confirm the residual does not sit pinned longer than the expert tier's needs allow.
- F2(c): the SAGUARO_KV_HOST_PIN_STEP_MIB=0 control reproduces the pre-fix path.
- elastic host K/V grow/trim under load in BOTH modes (SAGUARO_KV_HOST_ELASTIC: prefix and pieces).
- the step-3 decision per BLOCKED.md (epoch/refcount re-hand-out, a same-pool free-list ruling, or card time to
  validate a bounded per-pool free list).

## Process
- One commit per fix, named-path, plain messages, no Co-Authored-By / Assisted-by trailers, no git add -A.
- Relative paths only; no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; scratch output under the
  gitignored scratch/ only.
- Correction: I first overwrote the reviewer's REVIEW-RESULT.md with a re-review (565c6cc3f) - out of role for a
  fixer. Restored it to the reviewer's d5f8c2340 version (2828783e6); the review file is the reviewer's, and the
  reviewer re-reviews these fixes.