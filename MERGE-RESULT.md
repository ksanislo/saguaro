# g6 - manager's test merge onto today's dev: CONFLICTS - one reconcile round, then the mortar GLM 1M rerun
Review passed (MERGE-WITH-NITS). Dev now carries u84a (upstream Maya v1.1.79..v1.1.84), so merging this branch conflicts in
src/core/glm_prefill.cu (1 hunk) and tests/glm_memory_test.cpp (2 hunks).
Do: `git merge saguaro/qfn-first` into this branch (NOT a rebase); keep BOTH sides (upstream's change lands, this branch's
chunk-size-independent-of-max-context fix survives); build saguaro-glm for CUDA sm_75 in a NEW scratch/ dir + HIP syntax
check; run glm_memory_test and the other GLM test modules you ran before (one at a time); commit; FIX-REPORT.md with each
hunk's resolution. Stay inside your worktree; temp files under scratch/. Nothing else.
