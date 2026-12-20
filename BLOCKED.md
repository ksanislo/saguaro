BLOCKED: the plan's final "push" step cannot be run by the coder - this job's harness denies every `git push*` command.

# BLOCKED.md - gl0-1b-bar: the one item the manager must action

Both substantive steps of PLAN-gl0-1b-bar.md are done and committed (c278dd06f step 1, a1f7cf609 step 2); the
only thing left is the push that step 2 names ("Named paths, plain messages, no attribution lines; push"), and it
is not runnable from inside this worktree.

1. **The push is refused by the harness.**
   - **Why:** this job's permission rules deny `git push*` (opencode.json: `"git push*": "deny"`), so no
     `git push` to any remote can run from here. The branch `saguaro/q1-gl0-1b-bar` has no upstream; the commits
     are local to this worktree.
   - **What I tried:** `git push -u origin saguaro/q1-gl0-1b-bar` -> refused by the harness rule (the
     `git push*` deny pattern) before it could run. There is no sanctioned push path from inside the worktree.
   - **What would unblock it:** the manager runs the push - the branch is `saguaro/q1-gl0-1b-bar`, now three
     commits ahead of the base `0662fe03b` (c278dd06f step 1, a1f7cf609 step 2, plus the REPORT/BLOCKED commit)
     - or the harness allows `git push` for this job.

The previous job's two BLOCKED.md items are both resolved and are not repeated here: the real-slice goldens now
live at the plan-named `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/` (PLAN-gl0-1b-bar.md:4, read
only), and the real-slice check bar was decided by the manager's 12-20 ruling (4.5e-2 per seam), which this job
implements (see REPORT-gl0-1b-bar.md).