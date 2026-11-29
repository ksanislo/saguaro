# u84a - manager's merge into dev (saguaro/qfn-first 7ff578d52): CONFLICTS - one reconcile round, then MERGE

Review round 4 passed (MERGE). Merging into today's dev conflicts in 3 files (dev moved since this branch's base):
- src/core/glm_fast_path.cu (1 hunk), src/core/glm_prefill.cu (2 hunks): dev's P125w fixes 29c3da43f + 705801fdd
  (the 262144 read slower in the engine; the 40 s are in the chunk) against upstream v1.1.79-84's GLM changes.
- README.md (1 hunk).
Do: `git merge saguaro/qfn-first` into this branch (NOT a rebase), resolve each hunk keeping BOTH sides' intent (P125w's
fix must survive; upstream's change must land), sm_75 build of the four engines (as round 3's gate), the GLM unit tests,
commit, FIX-REPORT.md with each hunk's resolution. Do not touch anything else.
