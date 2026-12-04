# I1 fix round - report (written by the manager from the fix agent's log; it folded this into REPORT-i1-issue1-pascal.md)
- Blocker 1 (--isa-floor 'auto' default died at the P40 setup build): 44d891f6e.
- Blocker 2 (the arena wait never armed its own early stop): de27c5da1.
- The review's four non-blocking nits: c6abb2305.
- Report updated with the follow-up section: 62728f893.
CPU tests green on the agent's host (16 modules); generate.cpp nvcc-compiles; SAGUARO_ISA_FLOOR=avx configure clean.
GPU acceptance (P40) is the manager's, per the report's checklist.
