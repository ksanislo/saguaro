# BLOCKED - the push

Both branches are committed and fully tested locally; the only plan step left is the push, and the
environment's permission policy denies it to me (rule: bash pattern `git push*` -> deny).

Done, waiting on the push:

- `saguaro/q1-gate-wait-cards-empty` - 3 commits on `ac3ceceec` (aa8aa7ad9, 8e7f06371, 07e2f2f08)
- `saguaro/q1-gate-wait-cards-empty-1313` - 3 adapted commits on `d878a3387` (54f76a61b,
  94c657de7, 70e2624cd)

The manager pushes (remote `saguaro` = github.com/ksanislo/saguaro.git, where every sibling
`q1-gate-*` branch lives):

    git push saguaro saguaro/q1-gate-wait-cards-empty saguaro/q1-gate-wait-cards-empty-1313

Details, test results and open questions: REPORT-gate-wait-cards-empty.md (untracked on purpose -
test_repo_tidy bans tracked REPORT-*.md; `git add -f` it if it should be in git).