# u84c - manager's merge onto today's dev: CONFLICTS - one reconcile round, then a mortar Inkling card run
Review passed (MERGE-WITH-NITS). Dev now carries p125u (Inkling's elastic K / V + give-way) and g9 (Inkling PAUSE), so this
branch conflicts with dev in serve/test_priority.py (3 hunks) and possibly in src/ik2/ (p125u rewrote kv_take / the VMM pools).
Do: `git merge saguaro/qfn-first` into this branch (NOT a rebase); keep BOTH sides (upstream's Inkling changes land; p125u's
VMM units / give-way and g9's PAUSE survive - when an upstream hunk touches the code p125u replaced, port the upstream change
onto p125u's version and say so); build saguaro-ik2 for CUDA sm_75 in a NEW scratch/ dir + HIP syntax check; run ik2_plan_test
and serve.test_priority; commit; FIX-REPORT.md with each hunk's resolution. Stay inside your worktree. Nothing else.
